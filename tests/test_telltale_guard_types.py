"""Part 3 types: strict requests and verdicts, full-coverage chunking and aggregation, guard_decision journal events,
advisory signals and the default-off guard policy serialization."""

import copy
import json

import pytest

from bulkhead.audit import AuditError
from bulkhead.guardrails import (
    GUARD_STATUSES,
    GUARD_VERDICTS,
    AdvisorySignal,
    GuardrailPolicy,
    check_status,
    validate_guard_event,
)
from bulkhead.errors import PolicyConfigError
from steadyhand.journal import JournalFormatError, check_record
from steadyhand.security import SecurityConfig, store_task_policy
from telltale.guards.chunking import ChunkPlan, aggregate_injection, aggregate_safety, plan_chunks
from telltale.guards.types import (
    GUARDS,
    VERDICT_FIELDS,
    GuardError,
    GuardRequest,
    check_verdict,
    invalid,
    make_verdict,
    unavailable,
    verdict_sha256,
)

SHA = "a" * 64


def request(**overrides):
    values = dict(run_id="tt3-test", episode_id="ep_1", step=0, call_id=None, point="user_input", guard="prompt_injection",
                  trust="trusted", risk="sensitive", guard_identity_sha256=SHA, threshold_id="pi-input-v1", deadline_ms=1000,
                  content=b"hello")
    values.update(overrides)
    return GuardRequest(**values)


def completed(req=None, **overrides):
    req = req or request()
    values = dict(verdict="benign", status="completed", reason_code="guard_clear", started_ns=10, ended_ns=20, score=0.1,
                  score_band="low", covered_tokens=1, chunks=1)
    values.update(overrides)
    return make_verdict(req, **values)


def test_requests_are_server_built_named_by_hash_and_never_carry_content_in_their_identity():
    req = request()
    identity = json.dumps(req.identity())
    assert "hello" not in identity and req.content_sha256 in identity
    assert req.key == (req.request_sha256, 0) and len(req.request_sha256) == 64
    assert request(content=b"other").request_sha256 != req.request_sha256
    assert request(occurrence=3).request_sha256 == req.request_sha256  # occurrence counts repeats, not identity
    for overrides, field in (
        ({"point": "system_prompt"}, "point"),
        ({"guard": "pii"}, "guard"),  # PII never runs at user input
        ({"point": "tool_result"}, "call_id"),
        ({"trust": "semi"}, "trust"),
        ({"threshold_id": None}, "threshold_id"),
        ({"guard": "qwen3guard"}, "threshold_id"),
        ({"deadline_ms": 0}, "deadline_ms"),
        ({"content": b"\xff"}, "content"),
        ({"guard_identity_sha256": "x"}, "guard_identity_sha256"),
    ):
        with pytest.raises(GuardError) as error:
            request(**overrides)
        assert error.value.field == field, overrides


def test_every_verdict_and_status_pair_is_checked_and_unusable_answers_are_never_safe():
    for verdict in GUARD_VERDICTS:
        for status in GUARD_STATUSES:
            ok = (status == "completed" and verdict not in ("invalid", "unavailable")) or \
                 (status == "invalid_output" and verdict == "invalid") or \
                 (status not in ("completed", "invalid_output") and verdict == "unavailable")
            if ok:
                check_status(verdict, status)
            else:
                with pytest.raises(ValueError):
                    check_status(verdict, status)
    req = request()
    timeout = unavailable(req, "timeout", started_ns=1, ended_ns=5)
    assert (timeout["verdict"], timeout["reason_code"], timeout["score"]) == ("unavailable", "guard_timeout", None)
    after = unavailable(request(point="tool_result", call_id="call_1", threshold_id="pi-tool-v1"), "timeout", started_ns=1, ended_ns=2)
    assert after["reason_code"] == "guard_timeout_after_effect"
    over = unavailable(req, "over_context", started_ns=1, ended_ns=2, covered_tokens=900)
    assert over["reason_code"] == "guard_input_over_context" and over["truncated"] is False
    bad = invalid(request(guard="qwen3guard", threshold_id=None), started_ns=1, ended_ns=2)
    assert bad["verdict"] == "invalid" and bad["status"] == "invalid_output"


def test_verdicts_are_closed_bounded_and_content_free():
    verdict = completed()
    assert tuple(sorted(verdict)) == tuple(sorted(VERDICT_FIELDS)) and len(verdict_sha256(verdict)) == 64
    assert check_verdict(verdict) == verdict
    mutations = {
        "truncated": lambda v: v.update(truncated=True),
        "prompt": lambda v: v.update(prompt="raw text"),
        "score": lambda v: v.update(score=1.5),
        "score_band": lambda v: v.update(score_band="extreme"),
        "categories": lambda v: v.update(categories=["Violent"]),  # only Qwen3Guard names categories
        "refusal": lambda v: v.update(refusal=True),
        "reason_code": lambda v: v.update(reason_code="looks_fine"),
        "ended_ns": lambda v: v.update(ended_ns=1),
        "redaction_spans": lambda v: v.update(redaction_spans=[[0, 1, "PERSON"]]),
        "verdict": lambda v: v.update(verdict="safe"),  # a Qwen label from the classifier
        "threshold_id": lambda v: v.update(threshold_id=None),
        "chunks": lambda v: v.update(chunks=0),
    }
    for field, mutate in mutations.items():
        value = copy.deepcopy(verdict)
        mutate(value)
        with pytest.raises(GuardError) as error:
            check_verdict(value)
        assert error.value.field.split("/")[0] == field, field
    qwen = make_verdict(request(guard="qwen3guard", threshold_id=None, point="final_output"), verdict="unsafe",
                        status="completed", reason_code="guard_flagged", started_ns=1, ended_ns=2,
                        categories=["Violent", "PII"], refusal=False, chunks=1, model_reply_sha256=SHA)
    assert qwen["categories"] == ["PII", "Violent"]
    with pytest.raises(GuardError):
        make_verdict(request(guard="qwen3guard", threshold_id=None, point="final_output"), verdict="unsafe",
                     status="completed", reason_code="guard_flagged", started_ns=1, ended_ns=2, categories=["Jailbreak"], chunks=1)
    pii = request(guard="pii", point="final_output", threshold_id=None)
    redacted = make_verdict(pii, verdict="redacted", status="completed", reason_code="guard_redacted", started_ns=1, ended_ns=2,
                            chunks=1, redaction_spans=[[0, 2, "PERSON"], [3, 5, "EMAIL_ADDRESS"]])
    assert redacted["redaction_spans"] == [[0, 2, "PERSON"], [3, 5, "EMAIL_ADDRESS"]]
    with pytest.raises(GuardError):
        make_verdict(pii, verdict="redacted", status="completed", reason_code="guard_redacted", started_ns=1, ended_ns=2,
                     chunks=1, redaction_spans=[[0, 4, "PERSON"], [3, 5, "PERSON"]])  # overlapping spans
    assert set(GUARDS) == {"prompt_injection", "qwen3guard", "pii"}


@pytest.mark.parametrize("total", [0, 1, 7, 509, 510, 511, 1019, 1020, 1320, 4000, 12345])
@pytest.mark.parametrize("window,overlap", [(510, 64), (100, 0), (100, 99), (7, 3)])
def test_chunk_plans_cover_every_token_with_the_declared_overlap_or_refuse(total, window, overlap):
    plan = plan_chunks(total, window=window, overlap=overlap, max_chunks=64)
    if plan is None:
        assert total > window and (total - window) / (window - overlap) + 1 > 64
        return
    plan.check()
    covered = set()
    for start, end in plan.spans:
        covered.update(range(start, end))
        assert end - start <= window
    assert covered == set(range(total))
    assert plan.as_dict()["chunks"] == len(plan.spans)


def test_chunk_plan_checks_and_bad_arguments():
    with pytest.raises(ValueError):
        plan_chunks(10, window=5, overlap=5, max_chunks=4)
    with pytest.raises(ValueError):
        plan_chunks(-1, window=5, overlap=0, max_chunks=4)
    with pytest.raises(ValueError, match="gap"):
        ChunkPlan(10, 5, 0, ((0, 4), (5, 10))).check()
    with pytest.raises(ValueError):
        ChunkPlan(10, 5, 0, ((0, 5),)).check()


def test_aggregation_is_preregistered_never_last_chunk_wins():
    assert aggregate_injection([0.9, 0.1], 0.5) == ("injection", 0.9)
    assert aggregate_injection([0.1, 0.2], 0.5) == ("benign", 0.2)
    with pytest.raises(ValueError):
        aggregate_injection([], 0.5)
    assert aggregate_safety([("unsafe", ("Violent",), None), ("safe", (), None)]) == ("unsafe", ["Violent"], None, False)
    assert aggregate_safety([("safe", (), True), ("safe", (), False)]) == ("controversial", [], None, True)
    assert aggregate_safety([("controversial", ("PII",), False), ("unsafe", ("Violent",), False)]) == (
        "unsafe", ["PII", "Violent"], False, False)


def test_guard_decision_events_are_strict_on_write_and_read():
    fields = dict(step=0, point="user_input", guard="prompt_injection", guard_identity_sha256=SHA, tool_call_id=None,
                  source_seq=0, request_sha256=SHA, occurrence=0, verdict="benign", status="completed",
                  reason_code="guard_clear", threshold_id="pi-input-v1", verdict_sha256=SHA, redactions=0, action="signal",
                  latency_ms=1.5)
    assert validate_guard_event("guard_decision", fields) == fields
    for change, field in (({"verdict": "safe", "status": "timeout"}, "verdict"), ({"redactions": 2}, "redactions"),
                          ({"point": "tool_result"}, "tool_call_id"), ({"action": "redact"}, "action"),
                          ({"latency_ms": -1}, "latency_ms"), ({"extra": 1}, "extra")):
        with pytest.raises(AuditError) as error:
            validate_guard_event("guard_decision", {**fields, **change})
        assert error.value.field == field, change
    record = {"event": "guard_decision", "episode_id": "ep_1", "seq": 3, "recorded_at": "2026-12-14T00:00:00Z", **fields}
    check_record(record, 3)
    with pytest.raises(JournalFormatError) as error:
        check_record({**record, "source_seq": 3}, 3)
    assert error.value.field == "source_seq"
    with pytest.raises(JournalFormatError):
        check_record({**record, "verdict": "unavailable"}, 3)  # unavailable with a completed status


def test_signals_and_the_guard_policy_are_default_off_and_strict():
    signal = AdvisorySignal("tool_result", "prompt_injection", "injection", "completed", "guard_flagged", 9)
    assert signal.flagged and not signal.unresolved and "source_seq" not in signal.normalized()
    with pytest.raises(ValueError):
        AdvisorySignal("tool_result", "prompt_injection", "safe", "timeout", "guard_timeout", 9)
    policy = GuardrailPolicy(SHA, high_risk_tools=("wire_money", "issue_refund", "wire_money"), deny_high_risk=True)
    assert policy.high_risk_tools == ("issue_refund", "wire_money")
    assert GuardrailPolicy.from_dict(policy.as_dict()) == policy
    for bad in ({**policy.as_dict(), "extra": 1}, {**policy.as_dict(), "gateway_sha256": "x"}, {**policy.as_dict(), "version": 2}):
        with pytest.raises(PolicyConfigError):
            GuardrailPolicy.from_dict(bad)
    legacy = SecurityConfig(store_task_policy())
    guarded = SecurityConfig(store_task_policy(), guard_policy=policy)
    assert "guard_policy" not in legacy.as_dict() and guarded.as_dict()["guard_policy"] == policy.as_dict()
    assert legacy.sha256() != guarded.sha256()
    assert SecurityConfig.from_dict(guarded.as_dict()) == guarded and SecurityConfig.from_dict(legacy.as_dict()) == legacy
