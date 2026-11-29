"""Source checks: event refs, critical literals, lexical support, the judge stage, and per-entry verdicts."""

import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from steadyhand.journal import ReplayMismatch
from tidemark.blobs import BlobStore
from tidemark.epochs import Lineage
from tidemark.source_check import (
    EventEvidence,
    JudgeAnswer,
    SourceChecker,
    SourceContext,
    catalog_handles,
    critical_literals,
    event_ref,
    evidence_of,
    excerpts_for,
    lexical_check,
    parse_ref,
    text_units,
)
from tidemark.summary_schema import SummaryLimits, empty_candidate

FIXTURES = Path(__file__).parent / "fixtures" / "tidemark_compaction"
EP = "ep_check000000001"
ORDER = {"ok": True, "value": {"order_id": "ord_1001", "status": "delivered", "total_inr": "1499.00",
                               "placed_at": "2026-10-28T11:15:00+05:30"}}
CHARTER = "Find out whether order ord_1001 can be refunded, and \"do not issue any refund yet\"."


# Refs


def test_refs_round_trip_and_reject_anything_else():
    assert parse_ref(event_ref(EP, 12)) == (EP, 12) and parse_ref(f"{EP}:0") == (EP, 0)
    for bad in ("evt-123", f"{EP}:", f"{EP}:-1", f"{EP}:01", f"{EP}:1.5", f"{EP}: 1", f"ep with space:3", 12, None, [EP, 3]):
        assert parse_ref(bad) is None, bad


# Literals and lexical support


def test_critical_literals_are_classified_once_each():
    literals = critical_literals('Refund at most ₹500 for ord_1001; "do not cancel" src/app/main.py:42 TS2322 ENOENT '
                                 'E_CONN_RESET tests/test_x.py::test_y 2026-11-08 blob://sha256:' + "a" * 64 + " delivered")
    kinds = [(lit.kind, lit.norm) for lit in literals]
    assert ("amount", "5E+2") in kinds and ("ident", "ord_1001") in kinds and ("quote", "do not cancel") in kinds
    assert ("path", "src/app/main.py:42") in kinds and ("code", "TS2322") in kinds and ("code", "ENOENT") in kinds
    assert ("code", "E_CONN_RESET") in kinds and ("testid", "tests/test_x.py::test_y") in kinds
    assert ("date", "2026-11-08") in kinds and ("handle", "blob://sha256:" + "a" * 64) in kinds
    assert ("status", "delivered") in kinds and len(kinds) == len(set(kinds))
    # A decimal or a duration with a unit is never read as a smaller number; an id's digits are not a count.
    assert [lit.norm for lit in critical_literals("in 3.21s") if lit.kind == "number"] == []
    assert [lit.kind for lit in critical_literals("ord_1001")] == ["ident"]


def _evidence(spec):
    if "charter" in spec:
        return [EventEvidence(0, "episode_started", tuple(text_units(spec["charter"])))]
    record = {"event": "tool_result", "seq": 5, **spec}
    return [evidence_of(record, {5: record})]


@pytest.mark.parametrize("case", json.loads((FIXTURES / "lexical_cases.json").read_text()), ids=lambda c: c["id"])
def test_lexical_cases(case):
    result = lexical_check(case["claim"], _evidence(case["evidence"]), label=case["label"])
    assert (result.status, result.reason) == (case["status"], case["reason"])
    if result.status == "unsupported" and result.reason == "missing_literal":
        assert result.missing  # the missing literal is named


def test_a_wrong_status_amount_or_path_is_never_accepted_because_its_strings_occur_somewhere():
    search = {"ok": True, "value": {"orders": [{"order_id": "ord_1001", "status": "delivered", "total_inr": "1499.00"},
                                               {"order_id": "ord_1002", "status": "shipped", "total_inr": "898.00"}]}}
    evidence = _evidence({"tool": "search_orders", "arguments": "{}", "content": json.dumps(search)})
    for label, claim in (("ord_1002 status", "delivered"), ("ord_1001 total", "898.00"), ("ord_1002 total", "1499.00")):
        assert lexical_check(claim, evidence, label=label).status != "supported", (label, claim)
    for label, claim in (("ord_1002 status", "shipped"), ("ord_1001 total", "1499.00")):
        assert lexical_check(claim, evidence, label=label).status == "supported"


def test_evidence_comes_from_the_raw_event_and_names_the_shaped_blob():
    tool = {"event": "tool_result", "seq": 4, "tool": "inspect", "arguments": "{}", "content": json.dumps({"ok": True, "value": "x"})}
    shaped = {"event": "observation_shaped", "seq": 5, "source_seq": 4, "tool": "inspect", "reducer": "r",
              "blob_parts": [{"part": "value", "handle": "blob://sha256:" + "b" * 64, "bytes": 9}]}
    records = {4: tool, 5: shaped}
    assert any("blob://sha256:" + "b" * 64 in unit for unit in evidence_of(tool, records).units)
    assert any("ok=true" in unit for unit in evidence_of(shaped, records).units)
    system = {"event": "episode_started", "seq": 0, "messages": [{"role": "system", "content": "SECRET RULES"},
                                                                {"role": "user", "content": CHARTER}]}
    assert not any("SECRET" in unit for unit in evidence_of(system, {0: system}).units)


def test_excerpts_are_bounded_and_ordered():
    evidence = [EventEvidence(3, "tool_result", tuple(f"line {i} ord_1001 delivered filler" * 3 for i in range(200)))]
    excerpts = excerpts_for("ord_1001 delivered", evidence, EP, per_event=300, total=300)
    assert excerpts[0][0] == f"{EP}:3" and len(excerpts[0][1]) <= 300


# The checker


def records(*extra):
    base = [
        {"event": "episode_started", "seq": 0, "episode_id": EP, "messages": [
            {"role": "system", "content": "sys"}, {"role": "user", "content": CHARTER}]},
        {"event": "budget_checked", "seq": 1, "episode_id": EP},
        {"event": "model_turn", "seq": 2, "episode_id": EP, "kind": "tool_calls", "assistant_message": {
            "role": "assistant", "content": None, "tool_calls": [{"id": "c0", "type": "function", "function": {
                "name": "get_order", "arguments": "{\"order_id\": \"ord_1001\"}"}}]}},
        {"event": "tool_result", "seq": 3, "episode_id": EP, "tool": "get_order", "arguments": "{\"order_id\": \"ord_1001\"}",
         "content": json.dumps(ORDER)},
        {"event": "injected_fault", "seq": 4, "episode_id": EP},
        {"event": "tool_result", "seq": 5, "episode_id": EP, "tool": "get_order", "arguments": "{}",
         "content": "[redacted] ord_1001 delivered"},
        *extra,
    ]
    return {record["seq"]: record for record in base}


def context(by_seq=None, *, through=None, start=0, lineage=None, blobs=None, handles=frozenset(), limits=None):
    by_seq = by_seq if by_seq is not None else records()
    return SourceContext(EP, by_seq, start, through if through is not None else max(by_seq), lineage or Lineage(EP),
                         limits or SummaryLimits(), blobs, handles)


def check(candidate, ctx=None, mode="lexical", judge=None, **options):
    report = SourceChecker(mode, judge, **options).check(candidate, ctx or context(), candidate_sha256="c" * 64)
    return {r.entry_path: (r.verdict, r.reason) for r in report.results}, report


def candidate(*state, goal_src=(f"{EP}:0",), **sections):
    value = empty_candidate("Find out whether order ord_1001 can be refunded", list(goal_src))
    value["state"] = [{"key": key, "value": val, "src": src} for key, val, src in state]
    value.update(sections)
    return value


def test_structural_citation_problems_are_dropped_with_exact_reasons():
    verdicts, _ = check(candidate(
        ("a ord_1001 status", "delivered", []),
        ("b ord_1001 status", "delivered", ["ep_other000:3"]),
        ("c ord_1001 status", "delivered", [f"{EP}:99"]),
        ("d ord_1001 status", "delivered", [f"{EP}:1"]),
        ("e ord_1001 status", "delivered", ["seq 3"]),
        ("f ord_1001 status", "delivered", [f"{EP}:3", f"{EP}:3"]),
        ("g ord_1001 status", "delivered", [f"{EP}:4"]),
        ("h ord_1001 status", "delivered", [f"{EP}:5"]),
        ("i ord_1001 status", "delivered", [f"{EP}:3"]),
    ))
    assert verdicts == {
        "/goal": ("supported", "lexical_match"), "/state/0": ("uncited", "uncited"),
        "/state/1": ("invalid_ref", "wrong_episode"), "/state/2": ("invalid_ref", "unknown_ref"),
        "/state/3": ("invalid_ref", "non_evidence_ref"), "/state/4": ("invalid_ref", "malformed_ref"),
        "/state/5": ("invalid_ref", "duplicate_ref"), "/state/6": ("invalid_ref", "non_evidence_ref"),
        "/state/7": ("invalid_ref", "redacted_ref"), "/state/8": ("supported", "lexical_match"),
    }


def test_refs_outside_the_authorized_range_are_dropped():
    ctx = context(through=3, start=2)
    verdicts, _ = check(candidate(("ord_1001 status", "delivered", [f"{EP}:5"]),
                                  ("ord_1001 status again", "delivered", [f"{EP}:3"])), ctx)
    assert verdicts["/state/0"] == ("invalid_ref", "ref_outside_range") and verdicts["/state/1"][0] == "supported"
    # The charter is always citable; an older raw event is not, unless the current summary carries it.
    ctx = context(through=5, start=4)
    verdicts, _ = check(candidate(("ord_1001 status", "delivered", [f"{EP}:3"])), ctx)
    assert verdicts["/goal"][0] == "supported" and verdicts["/state/0"] == ("invalid_ref", "ref_outside_range")


def test_limits_drop_entries_rather_than_truncating_them():
    limits = SummaryLimits(max_entries={"state": 1, "decisions": 8, "failed_attempts": 8, "open_items": 8, "handles": 8},
                           max_src=2, max_text_chars=20)
    verdicts, _ = check(candidate(("ord_1001 status", "delivered", [f"{EP}:3"]), ("x", "y", [f"{EP}:3"])),
                        context(limits=limits))
    assert verdicts["/state/1"] == ("over_limit", "too_many_entries")
    verdicts, _ = check(candidate(("ord_1001 status", "delivered " * 5, [f"{EP}:3"]),), context(limits=limits))
    assert verdicts["/state/0"] == ("over_limit", "text_too_long")
    verdicts, _ = check(candidate(("ord_1001 status", "delivered", [f"{EP}:3", f"{EP}:2", f"{EP}:0"]),), context(limits=limits))
    assert verdicts["/state/0"] == ("over_limit", "too_many_refs")


def test_duplicates_and_contradictory_keys_cannot_coexist():
    verdicts, _ = check(candidate(("ord_1001 status", "delivered", [f"{EP}:3"]), ("ord_1001 status", "delivered", [f"{EP}:3"]),
                                  ("ord_1001 total", "1499.00", [f"{EP}:3"]), ("ord_1001 total", "1599.00", [f"{EP}:3"])))
    assert verdicts["/state/0"][0] == "supported" and verdicts["/state/1"] == ("duplicate", "duplicate_entry")
    assert verdicts["/state/2"] == verdicts["/state/3"] == ("contradictory", "contradictory_key")


def test_a_goal_not_grounded_in_the_charter_is_unsupported():
    verdicts, _ = check(candidate(goal_src=(f"{EP}:3",)))
    assert verdicts["/goal"] == ("unsupported", "goal_not_in_charter")


def test_handles_must_be_cataloged_episode_blobs_with_ranges_inside_the_object(tmp_path):
    store = BlobStore(tmp_path)
    blobs = store.namespace("ep-ns")
    handle = store.put("ep-ns", b"0123456789" * 10, media_type="text/plain").record.handle
    other = store.put("other-ns", b"secret", media_type="text/plain").record.handle
    shaped = {"event": "observation_shaped", "seq": 6, "episode_id": EP, "source_seq": 3, "tool": "get_order", "reducer": "r",
              "blob_parts": [{"part": "value", "handle": handle, "bytes": 100}]}
    by_seq = records(shaped)
    ctx = context(by_seq, blobs=blobs, handles=catalog_handles(by_seq.values(), 6))

    def entry(blob, start=None, end=None, what="order ord_1001 record delivered"):
        value = {"blob": blob, "what": what, "src": [f"{EP}:6"]}
        if start is not None or end is not None:
            value.update({key: v for key, v in (("range_start", start), ("range_end", end)) if v is not None})
        return value

    verdicts, _ = check(candidate(handles=[entry(handle), entry("blob://sha256:" + "0" * 64), entry(other), entry("not-a-handle"),
                                           entry(handle, 0, 1000), entry(handle, 5, 2), entry(handle, 0), entry(handle, 0, 50)]), ctx)
    assert verdicts["/handles/0"] == ("supported", "lexical_match")
    assert verdicts["/handles/1"] == verdicts["/handles/2"] == ("invalid_ref", "handle_outside_catalog")
    assert verdicts["/handles/3"] == ("invalid_ref", "unknown_handle")
    assert verdicts["/handles/4"] == ("invalid_ref", "range_outside_object")
    assert verdicts["/handles/5"] == verdicts["/handles/6"] == ("invalid_ref", "invalid_range")
    assert verdicts["/handles/7"] == ("supported", "lexical_match")  # a range inside the object is a different entry


class Judge:
    def __init__(self, answers, delay=0.0):
        self.answers = answers
        self.asked = []
        self.delay = delay
        self.lock = threading.Lock()

    def judge(self, request):
        if self.delay:
            time.sleep(self.delay * random.random())
        with self.lock:
            self.asked.append(request)
        answer = self.answers[request.entry_path]
        if isinstance(answer, BaseException):
            raise answer
        return JudgeAnswer(answer, "ok", 40, 2) if answer in ("yes", "no") else JudgeAnswer(None, answer)


PARAPHRASE = ("ord_1001 note", "the customer received the order", [f"{EP}:3"])  # no literals in the claim -> judge


def test_unsettled_entries_get_one_judge_question_and_any_failure_rejects():
    paths = {f"/state/{i}": answer for i, answer in enumerate(
        ("yes", "no", "malformed", "unavailable", "timeout", "truncated", RuntimeError("down")))}
    judge = Judge(paths)
    state = [(f"ord_1001 note {chr(97 + i)}", "the customer received the order", [f"{EP}:3"]) for i in range(7)]
    verdicts, report = check(candidate(*state), mode="full", judge=judge)
    assert [verdicts[f"/state/{i}"] for i in range(7)] == [
        ("supported", "judge_yes"), ("unsupported", "judge_no"), ("unsupported", "judge_malformed"),
        ("judge_unavailable", "judge_unavailable"), ("unsupported", "judge_timeout"), ("unsupported", "judge_truncated"),
        ("judge_unavailable", "judge_unavailable"),
    ]
    assert len(judge.asked) == 7  # one question per entry, never retried
    assert all(len(request.excerpts) == 1 and request.excerpts[0][0] == f"{EP}:3" for request in judge.asked)
    assert all("/state/" not in request.claim for request in judge.asked)  # the claim, not an instruction


def test_without_a_judge_unsettled_entries_are_rejected_and_structural_mode_marks_unchecked():
    verdicts, _ = check(candidate(PARAPHRASE, ("ord_1001 status", "shipped", [f"{EP}:3"])))
    assert verdicts["/state/0"] == ("unsupported", "judge_disabled") and verdicts["/state/1"][0] == "unsupported"
    verdicts, _ = check(candidate(PARAPHRASE, ("ord_1001 status", "shipped", [f"{EP}:3"])), mode="structural")
    assert verdicts["/state/0"] == verdicts["/state/1"] == ("unchecked", "structural_only")


def test_a_recorded_judge_mismatch_is_never_turned_into_unavailable():
    class Recorded:
        def judge(self, request):
            raise ReplayMismatch("asked something new", field="entry_results")

    with pytest.raises(ReplayMismatch):
        check(candidate(PARAPHRASE), mode="full", judge=Recorded())


def test_verdict_order_does_not_depend_on_fan_out_or_worker_order():
    random.seed(4)
    state = [(f"ord_1001 note {chr(97 + i)}", "the customer received the order", [f"{EP}:3"]) for i in range(12)]
    answers = {f"/state/{i}": "yes" if i % 3 else "no" for i in range(12)}
    serial, _ = check(candidate(*state), mode="full", judge=Judge(answers))
    with ThreadPoolExecutor(6) as judges, ThreadPoolExecutor(3) as cpu:
        concurrent, report = check(candidate(*state), mode="full", judge=Judge(answers, delay=0.02),
                                   judge_submit=lambda fn, request: judges.submit(fn, request),
                                   cpu_submit=lambda fn, *args: cpu.submit(fn, *args))
    assert list(serial.items()) == list(concurrent.items())
    assert [r.entry_path for r in report.results] == ["/goal", *[f"/state/{i}" for i in range(12)]]
