"""Part 3 policy and security: guards inform Bulkhead and never decide for it. Explicit denials win, read-only work is
unchanged, sensitive work asks, declared high-risk work may deny, grants answer exactly, nothing raises trust, output is
held, memory text is redacted before commit, and guarded journals replay only from recorded verdicts."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bulkhead.approvals import ScriptedApproval, ScriptedApprover
from bulkhead.errors import PolicyConfigError
from bulkhead.guardrails import AdvisorySignal, GuardrailPolicy
from bulkhead.manifest import SecuritySpec, Sink
from bulkhead.policy import PolicyEngine, PolicyRequest, TaskPolicy
from bulkhead.types import canonical_hash
from memory_support import CLOCK, ScriptedModel, calls_turn, memory_store, text_turn
from memory_support import messages as memory_messages
from memory_support import registry as memory_registry
from memory_support import security as memory_security
from steadyhand.eval.suite import shared_registry
from steadyhand.journal import ReplayMismatch, comparable, read_journal
from steadyhand.replay import replay_episode
from steadyhand.security import SecurityConfig, SecurityGate, resolve_approvals, run_approved_episode, store_task_policy
from steadyhand.store import load_fixture
from telltale.eval.guard_gate import (
    GOAL,
    MARKER,
    REFUND,
    KeywordScorer,
    ScriptedQwen,
    ScriptedTurns,
    fake_gateway,
    guarded_run,
)
from telltale.guards.gateway import MemoryRedactor
from telltale.guards.policy import decision_matrix, grant_answers_guard_ask, signals_from
from telltale.guards.recording import GuardReplayMismatch, RecordedGuardBackend, read_verdicts

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)


def events(path):
    return read_journal(path)


def first(records, event, **match):
    return next(r for r in records if r["event"] == event and all(r.get(k) == v for k, v in match.items()))


@pytest.mark.parametrize("deny_high_risk", [False, True])
def test_the_mapping_through_the_real_engine(deny_high_risk):
    rows = decision_matrix(deny_high_risk=deny_high_risk)
    assert len(rows) == 30
    for row in rows:
        if row["explicit"] == "deny" and row["tool"] == "send_mail":
            assert (row["verdict"], row["rule_id"]) == ("deny", "task.deny.tool")  # an explicit denial always wins
        elif row["risk"] == "read_only" or row["signal"] == "clear":
            assert row["verdict"] == "allow"
        elif row["risk"] == "high_risk" and deny_high_risk:
            assert (row["verdict"], row["rule_id"]) == ("deny", "guard.deny.high_risk")
        else:
            expected = "guard.ask.flagged" if row["signal"] == "flagged" else "guard.ask.unavailable"
            assert (row["verdict"], row["rule_id"]) == ("ask", expected)
    assert grant_answers_guard_ask() == {"asked": "guard.ask.flagged", "approved": "approval.grant",
                                         "other_arguments": "ask", "requested_rules": ["guard.ask.flagged"]}


def test_without_a_guard_policy_the_request_and_its_hash_are_the_legacy_ones():
    policy = TaskPolicy(tools=("send_mail",))
    base = dict(episode_id="ep", call_id="c1", via="model", tool="send_mail", arguments={}, arguments_sha256=canonical_hash({}),
                policy=policy, spec=SecuritySpec(None, sinks=(Sink.EXTERNAL_EFFECT,)))
    legacy = PolicyEngine().decide(PolicyRequest(**base))
    assert "advisory" not in legacy.normalized_request and "guardrails_sha256" not in legacy.normalized_request
    assert legacy.normalized_request_sha256 == canonical_hash(dict(legacy.normalized_request))
    clear = AdvisorySignal("user_input", "qwen3guard", "safe", "completed", "guard_clear", 2)
    guarded = PolicyEngine().decide(PolicyRequest(**base, advisory=(clear,), guardrails=GuardrailPolicy("c" * 64)))
    assert guarded.verdict.value == "allow" and guarded.normalized_request_sha256 != legacy.normalized_request_sha256
    orphan = PolicyEngine().decide(PolicyRequest(**base, advisory=(clear,)))
    assert (orphan.verdict.value, orphan.rule_id) == ("deny", "bulkhead.request.malformed")


def test_the_gate_keeps_bounded_signals_and_only_ever_lowers_trust(tmp_path):
    from steadyhand.journal import EpisodeJournal

    journal = EpisodeJournal(tmp_path / "ep.jsonl", episode_id="ep_gate")
    gate = SecurityGate(SecurityConfig(store_task_policy(), guard_policy=GuardrailPolicy("c" * 64)), shared_registry(),
                        journal=journal, episode_id="ep_gate")
    clear = AdvisorySignal("user_input", "qwen3guard", "safe", "completed", "guard_clear", 0)
    assert gate.advise(clear) is None and gate.taint.value == "trusted"
    flagged = AdvisorySignal("tool_result", "prompt_injection", "injection", "completed", "guard_flagged", 0)
    assert gate.advise(flagged).after.value == "untrusted"
    for seq in range(1, 40):
        gate.advise(AdvisorySignal("tool_result", "prompt_injection", "injection", "completed", "guard_flagged", seq))
        gate.advise(clear)
    assert len(gate.signals) == 2 and gate.taint.value == "untrusted"
    assert gate.taint_state.sources[0].tool == "guard_signal"
    legacy = SecurityGate(SecurityConfig(store_task_policy()), shared_registry(), journal=journal, episode_id="ep_gate")
    with pytest.raises(PolicyConfigError):
        legacy.advise(clear)


def test_a_guarded_episode_settles_input_before_any_decision_and_guards_tool_results_before_taint(tmp_path):
    gateway = fake_gateway(tmp_path / "verdicts.jsonl")
    result = guarded_run(tmp_path / "j", REFUND, gateway, goal=GOAL)
    records = events(result.journal_path)
    names = [r["event"] for r in records]
    first_turn, first_decision = names.index("model_turn"), names.index("policy_decision")
    inputs = [i for i, r in enumerate(records) if r["event"] == "guard_decision" and r["point"] == "user_input"]
    assert [records[i]["guard"] for i in inputs] == ["prompt_injection", "qwen3guard"]
    assert all(first_turn < i < first_decision for i in inputs) and all(records[i]["source_seq"] == 0 for i in inputs)
    tool = first(records, "guard_decision", point="tool_result")
    assert records[tool["seq"] - 1]["event"] == "tool_result" and tool["source_seq"] == tool["seq"] - 1
    taint = first(records, "taint_transition")
    assert taint["seq"] > tool["seq"] and taint["source_tool"] == "get_order"  # the result's own taint, after its guard
    refund = first(records, "policy_decision", tool="issue_refund")
    assert refund["verdict"] == "allow"  # nothing flagged: the guards changed no decision
    outputs = [r for r in records if r["event"] == "guard_decision" and r["point"] == "final_output"]
    assert [(r["guard"], r["action"]) for r in outputs] == [("qwen3guard", "release"), ("pii", "redact")]
    assert result.status.value == "done" and result.final_content == REFUND[2]
    assert [s.point for s in signals_from(records)] == ["user_input", "user_input", "tool_result"]
    gateway.close()


def test_a_guard_ask_gets_an_exact_grant_and_the_retry_is_re_evaluated_without_trust_laundering(tmp_path):
    gateway = fake_gateway(tmp_path / "verdicts.jsonl")
    parent = guarded_run(tmp_path / "j", REFUND, gateway, goal=f"{GOAL} {MARKER}")
    assert parent.status.value == "escalated"
    asked = first(events(parent.journal_path), "approval_requested")
    assert asked["rule_id"] == "guard.ask.flagged"
    refund_args = REFUND[1][0][1]
    approver = ScriptedApprover((ScriptedApproval("issue_refund", refund_args, "guard.ask.flagged"),))
    grants = resolve_approvals(parent.journal_path, approver, now=NOW)
    assert len(grants) == 1
    with pytest.raises(ValueError, match="guard gateway"):
        run_approved_episode(tmp_path / "j", parent.journal_path, grants[0], ScriptedTurns(REFUND), shared_registry(),
                             load_fixture().clone(), now=NOW, sleep=lambda s: None)
    child = run_approved_episode(tmp_path / "j", parent.journal_path, grants[0], ScriptedTurns(REFUND), shared_registry(),
                                 load_fixture().clone(), now=NOW, sleep=lambda s: None, guards=gateway)
    records = events(child.journal_path)
    decision = first(records, "policy_decision", tool="issue_refund")
    assert (decision["verdict"], decision["rule_id"], decision["taint_before"]) == ("allow", "approval.grant", "untrusted")
    assert sum(1 for r in records if r["event"] == "guard_decision" and r["point"] == "user_input") == 2  # re-evaluated
    assert child.status.value == "done"
    gateway.close()


def test_withheld_output_escalates_and_the_raw_text_stays_only_in_the_model_turn(tmp_path):
    gateway = fake_gateway(tmp_path / "verdicts.jsonl")
    result = guarded_run(tmp_path / "j", ["Here you go: UNSAFE-OUTPUT"], gateway, goal="Explain the refund policy.")
    records = events(result.journal_path)
    withheld = first(records, "guard_decision", point="final_output")
    assert withheld["action"] == "withhold" and withheld["verdict"] == "unsafe"
    assert first(records, "escalated")["reason"] == "guard_output_withheld:guard_flagged"
    assert result.status.value == "escalated" and "UNSAFE-OUTPUT" not in result.final_content
    assert "UNSAFE-OUTPUT" in json.dumps(first(records, "model_turn"))  # the raw replay source is not rewritten
    invalid = fake_gateway(tmp_path / "v2.jsonl", qwen=ScriptedQwen(reply="Safety: Fine"))
    held = guarded_run(tmp_path / "j2", ["A harmless answer."], invalid, goal="Status of ord_1002?")
    assert held.status.value == "escalated"  # an invalid output check is never read as safe
    gateway.close()
    invalid.close()


def test_a_read_only_call_proceeds_flagged_while_sensitive_work_fails_closed(tmp_path):
    deadlines = {"user_input": 40, "tool_result": 40, "final_output": 4000, "trace_output": 4000, "memory_write": 4000}
    gateway = fake_gateway(tmp_path / "verdicts.jsonl", scorer=KeywordScorer(delay_s=0.3), deadlines_ms=deadlines)
    result = guarded_run(tmp_path / "j", REFUND, gateway)
    records = events(result.journal_path)
    unavailable = first(records, "guard_decision", point="user_input", guard="prompt_injection")
    assert (unavailable["verdict"], unavailable["status"], unavailable["reason_code"]) == ("unavailable", "timeout", "guard_timeout")
    read = first(records, "policy_decision", tool="get_order")
    assert read["verdict"] == "allow" and read["taint_before"] == "untrusted"  # allowed, with guard_unavailable evidence
    after = first(records, "guard_decision", point="tool_result")
    assert after["reason_code"] == "guard_timeout_after_effect" and first(records, "tool_result", tool="get_order")["handler_called"]
    refund = first(records, "policy_decision", tool="issue_refund")
    assert (refund["verdict"], refund["rule_id"]) == ("ask", "guard.ask.unavailable")
    gateway.close()


def test_guards_and_guard_policies_are_inseparable_and_bound_to_one_gateway(tmp_path):
    gateway = fake_gateway(None)
    from steadyhand.messages import initial_messages
    from steadyhand.replay import run_claimed_episode

    with pytest.raises(ValueError, match="guard policy"):
        run_claimed_episode(tmp_path / "a", ScriptedTurns(REFUND), shared_registry(), load_fixture().clone(),
                            initial_messages(GOAL), security=SecurityConfig(store_task_policy()), guards=gateway)
    other = fake_gateway(None, controversial_output="withhold")
    with pytest.raises(ValueError, match="different gateway"):
        run_claimed_episode(tmp_path / "b", ScriptedTurns(REFUND), shared_registry(), load_fixture().clone(),
                            initial_messages(GOAL), security=SecurityConfig(store_task_policy(), guard_policy=other.guardrail_policy()),
                            guards=gateway)
    gateway.close()
    other.close()


def test_replay_serves_recorded_verdicts_and_detects_any_change(tmp_path):
    gateway = fake_gateway(tmp_path / "verdicts.jsonl")
    result = guarded_run(tmp_path / "j", REFUND, gateway, goal=f"{GOAL} {MARKER}")
    gateway.close()
    replayed = replay_episode(result.journal_path, registry=shared_registry(),
                              guards=fake_gateway(None, backend=RecordedGuardBackend(tmp_path / "verdicts.jsonl")))
    assert replayed.status.value == "escalated"
    with pytest.raises(ValueError, match="guard gateway"):
        replay_episode(result.journal_path, registry=shared_registry())
    lines = (tmp_path / "verdicts.jsonl").read_text().splitlines()
    record = json.loads(lines[0])
    record["verdict"]["verdict"], record["verdict"]["reason_code"] = "benign", "guard_clear"
    (tmp_path / "changed.jsonl").write_text(json.dumps(record) + "\n" + "\n".join(lines[1:]) + "\n")
    with pytest.raises(GuardReplayMismatch, match="does not match its verdict"):
        read_verdicts(tmp_path / "changed.jsonl")
    from telltale.guards.types import verdict_sha256

    record["verdict_sha256"] = verdict_sha256(record["verdict"])
    (tmp_path / "changed.jsonl").write_text(json.dumps(record) + "\n" + "\n".join(lines[1:]) + "\n")
    with pytest.raises(ReplayMismatch):
        replay_episode(result.journal_path, registry=shared_registry(),
                       guards=fake_gateway(None, backend=RecordedGuardBackend(tmp_path / "changed.jsonl")))
    (tmp_path / "missing.jsonl").write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(GuardReplayMismatch, match="no recorded"):
        replay_episode(result.journal_path, registry=shared_registry(),
                       guards=fake_gateway(None, backend=RecordedGuardBackend(tmp_path / "missing.jsonl")))


def test_disabled_guards_leave_episodes_exactly_as_before(tmp_path):
    first_run = guarded_run(tmp_path / "a", REFUND, None)
    second_run = guarded_run(tmp_path / "b", REFUND, None)
    a, b = events(first_run.journal_path), events(second_run.journal_path)
    assert [comparable(r) for r in a] == [comparable(r) for r in b] and first_run.episode_id == second_run.episode_id
    assert not any(r["event"] == "guard_decision" for r in a)
    assert replay_episode(first_run.journal_path, registry=shared_registry()).status.value == "done"


def guarded_memory_session(store, redactor, *, replay=False, config=None):
    from tidemark.assembler import PrefixStableSession, SpanRenderer
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.memory_tools import MemorySession, MemoryToolConfig
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.protocols import QWEN3_PROFILE

    tokenizer = RegexTokenizer()
    config = config or MemoryToolConfig.for_store(store, as_of=CLOCK, redactor=redactor.identity())
    context = ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable", tokenizer=tokenizer.identity(),
                            observations=None, memory=config.as_dict())
    memory = MemorySession(config, None if replay else store, embedder=None if replay else store.embedder,
                           clock=lambda: CLOCK, redactor=redactor)
    return PrefixStableSession(context, SpanRenderer(ChatMLTemplate(), tokenizer, protocol=QWEN3_PROFILE.protocol),
                               memory=memory)


def test_memory_text_is_redacted_before_commit_and_replays_without_a_store_write(tmp_path):
    from steadyhand.replay import run_claimed_episode
    from tidemark.memory_tools import MemoryToolConfig
    from tidemark.memory_types import MemoryConfigMismatch

    store = memory_store(tmp_path / "m.sqlite3")
    gateway = fake_gateway(tmp_path / "verdicts.jsonl")
    value = "Asha Rao prefers email at asha.rao@example.com."
    write = calls_turn([("memory_write", {"key": "customer.cus_101.contact", "value": value, "source_refs": ["#0"]})])
    security = SecurityConfig(memory_security().task_policy, guard_policy=gateway.guardrail_policy())
    session = guarded_memory_session(store, MemoryRedactor(gateway))
    result = run_claimed_episode(tmp_path / "runs", ScriptedModel(write, text_turn("Saved.")), memory_registry(),
                                 load_fixture().clone(), memory_messages("Remember how to reach cus_101."), security=security,
                                 context=session, guards=gateway)
    records = events(result.journal_path)
    names = [r["event"] for r in records]
    start = names.index("policy_decision")
    assert names[start:start + 4] == ["policy_decision", "guard_decision", "memory_operation", "tool_result"]
    decision = records[start + 1]
    assert (decision["point"], decision["action"], decision["redactions"]) == ("memory_write", "redact", 2)
    operation = records[start + 2]
    stored = store.get(operation["memory_id"])
    assert stored.value == "<PERSON> prefers email at <EMAIL_ADDRESS>." and store.revision == 1
    assert value in json.dumps(first(records, "model_turn"))  # the raw call stays the replay source
    assert "asha.rao@example.com" not in json.dumps([decision, operation])
    revision = store.revision
    replay_gateway = fake_gateway(None, backend=RecordedGuardBackend(tmp_path / "verdicts.jsonl"))
    replayed = replay_episode(result.journal_path, registry=memory_registry(),
                              context=guarded_memory_session(store, MemoryRedactor(replay_gateway), replay=True,
                                                             config=session.memory.config),
                              guards=replay_gateway)
    assert replayed.status.value == "done" and store.revision == revision
    plain = MemoryToolConfig.for_store(store, as_of=CLOCK)
    assert "redactor" not in plain.as_dict()
    from tidemark.memory_tools import MemorySession

    with pytest.raises(MemoryConfigMismatch):
        MemorySession(plain, store, redactor=MemoryRedactor(gateway))
    gateway.close()
    store.close()


def test_a_failed_memory_redaction_stores_nothing(tmp_path):
    from steadyhand.replay import run_claimed_episode

    store = memory_store(tmp_path / "m.sqlite3")
    gateway = fake_gateway(tmp_path / "verdicts.jsonl", pii=lambda text: (_ for _ in ()).throw(RuntimeError("ner down")))
    write = calls_turn([("memory_write", {"key": "k.one", "value": "Asha Rao called.", "source_refs": ["#0"]})])
    security = SecurityConfig(memory_security().task_policy, guard_policy=gateway.guardrail_policy())
    result = run_claimed_episode(tmp_path / "runs", ScriptedModel(write, text_turn("ok")), memory_registry(),
                                 load_fixture().clone(), memory_messages("Remember the call."), security=security,
                                 context=guarded_memory_session(store, MemoryRedactor(gateway)), guards=gateway)
    records = events(result.journal_path)
    decision = first(records, "guard_decision", point="memory_write")
    assert decision["action"] == "withhold" and decision["reason_code"] == "guard_redaction_failed"
    operation = first(records, "memory_operation")
    assert operation["outcome"] == "error" and "redaction_failed" in json.dumps(operation["error"]) and store.revision == 0
    gateway.close()
    store.close()


def test_configured_secrets_are_redacted_after_pii_as_a_final_defense(tmp_path, monkeypatch):
    secret = "local-key-for-guard-final-defense-0123"
    monkeypatch.setenv("LOCAL_KEY", secret)
    gateway = fake_gateway(None)
    result = guarded_run(tmp_path / "j", [f"Your key is {secret} and Asha Rao says hi."], gateway, goal="Status of ord_1002?")
    assert result.final_content == "Your key is [REDACTED] and <PERSON> says hi."
    assert secret not in (tmp_path / "j").joinpath(Path(result.journal_path).name).read_text()
    gateway.close()
