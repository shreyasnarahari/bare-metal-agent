"""Replay and resume: the five-step golden gate, exact recorded identities, no-effect playback, the exact field for a
changed span, a missing or unrecorded span, a missing span file, inconsistent journal correlation, and a crashed
traced episode that resumes its recorded trace without duplicating a span."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from steadyhand.journal import comparable, manifest_path_for, read_journal
from telltale.eval.trace_gate import GOLDEN_PATH, golden_script, run_five_step, run_trace_gate, tree
from telltale.recording import SpanRecorder, read_spans
from telltale.replay import RecordedTelemetry, TraceReplayMismatch, journal_trace_id, replay_traced_episode
from telltale.telemetry import ManualClock


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    directory = tmp_path_factory.mktemp("telltale-replay")
    run = run_five_step(directory / "run")
    return run, read_spans(run["spans_path"]), read_journal(run["journal_path"])


def rewrite_spans(path: Path, records, *, torn: str | None = None) -> None:
    if path.exists():
        path.unlink()
    recorder = SpanRecorder(path, synchronous=True)
    for record in records:
        recorder.submit({key: value for key, value in record.items() if key != "recording_sha256"})
    recorder.close()
    if torn is not None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(torn)


def test_the_five_step_trace_gate_passes_every_check(tmp_path):
    report = run_trace_gate(tmp_path)
    assert report["passed"], report["problems"]
    assert report["evidence"] == "cpu_control" and report["live_results"] == "not_run" and report["clock"] == "manual"
    details = report["details"]
    assert details["tool_attempt_ms"] == {"get_order": [100.0, 100.0], "get_customer": [200.0, 200.0],
                                          "list_payments": [50.0, 50.0]}
    assert details["root_ms"] == 910.0 and details["attributed_fraction"] == 1.0 and details["server_spans"] == 7
    assert details["replay"]["served_from_record"] == 14 and not any(details["replay"]["effects"].values())
    assert set(report["checks"]) == {
        "episode_done", "golden_tree", "known_intervals", "retry_siblings", "repair_siblings", "server_propagation",
        "journal_correlated", "attribution_complete", "content_free", "no_effect_replay", "legacy_unchanged",
        "tamper_detected"}


def test_the_committed_golden_tree_is_the_recorded_tree(recorded):
    _, records, _ = recorded
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["nodes"] == tree(records) and golden["tolerance_ms"] == 0.0
    assert len(golden_script()) == 7


def test_replay_reproduces_every_recorded_identity_exactly(recorded):
    run, records, journal = recorded
    audit = replay_traced_episode(run["journal_path"], run["spans_path"])
    assert audit["clean"] and audit["first_mismatch"] is None
    assert audit["produced"] + audit["served_from_record"] == len(records) == audit["recorded"]
    assert audit["trace_id"] == journal[0]["trace"]["trace_id"] == records[0]["trace_id"]


def test_a_changed_span_names_the_exact_field_and_key(recorded, tmp_path):
    run, records, _ = recorded
    changed = [dict(record) for record in records]
    target = next(record for record in changed if record["source"]["key"] == "execute_tool:call_tt_04")
    target["attributes"] = {**target["attributes"], "gen_ai.tool.name": "get_ticket"}
    path = tmp_path / "changed.jsonl"
    rewrite_spans(path, changed)
    with pytest.raises(TraceReplayMismatch) as error:
        replay_traced_episode(run["journal_path"], path)
    assert error.value.field == "/attributes/gen_ai.tool.name" and error.value.key == "execute_tool:call_tt_04"
    linked = [dict(record) for record in records]
    target = next(record for record in linked if record["source"]["key"] == "chat:step=2")
    target["links"] = [{"trace_id": target["trace_id"], "span_id": "1" * 16, "attributes": {}}]
    path = tmp_path / "linked.jsonl"
    rewrite_spans(path, linked)
    with pytest.raises(TraceReplayMismatch) as error:
        replay_traced_episode(run["journal_path"], path)
    assert error.value.field == "/links" and error.value.key == "chat:step=2"


def test_a_missing_span_a_missing_span_file_and_a_torn_span_file_are_named(recorded, tmp_path):
    run, records, _ = recorded
    path = tmp_path / "missing.jsonl"
    rewrite_spans(path, [record for record in records if record["source"]["key"] != "telltale.policy#0"
                         or record["parent_span_id"] != next(r["span_id"] for r in records
                                                             if r["source"]["key"] == "execute_tool:call_tt_05")])
    with pytest.raises(TraceReplayMismatch) as error:
        replay_traced_episode(run["journal_path"], path)
    assert error.value.key == "telltale.policy#0"
    with pytest.raises(TraceReplayMismatch) as error:
        replay_traced_episode(run["journal_path"], tmp_path / "absent.jsonl")
    assert error.value.key == "invoke_agent"
    torn = tmp_path / "torn.jsonl"
    rewrite_spans(torn, records, torn='{"schema_version": 1, "tra')
    with pytest.raises(Exception, match="unterminated"):
        replay_traced_episode(run["journal_path"], torn)


def test_unrecorded_spans_are_named_and_effects_stay_zero(recorded):
    run, records, journal = recorded
    telemetry = RecordedTelemetry([], trace_id=journal[0]["trace"]["trace_id"])
    span = telemetry.start_span("invoke_agent", key="invoke_agent", parent=None)
    span.end()
    audit = telemetry.audit()
    assert audit["unrecorded"] == ["invoke_agent"] and not audit["clean"]
    assert audit["first_mismatch"] == {"field": "span_id", "key": "invoke_agent", "problem": "unrecorded span"}
    assert audit["effects"] == {"exporters": 0, "recorders": 0, "network_requests": 0, "files_written": 0}


def test_journal_correlation_must_be_all_or_nothing_and_one_trace(recorded):
    _, _, journal = recorded
    assert journal_trace_id(journal) == journal[0]["trace"]["trace_id"]
    assert journal_trace_id([{k: v for k, v in r.items() if k != "trace"} for r in journal]) is None
    mixed = [dict(r) for r in journal]
    mixed[3] = {k: v for k, v in mixed[3].items() if k != "trace"}
    with pytest.raises(TraceReplayMismatch, match="same trace"):
        journal_trace_id(mixed)
    other = [dict(r) for r in journal]
    other[5] = {**other[5], "trace": {"trace_id": "e" * 32, "span_id": "f" * 16}}
    with pytest.raises(TraceReplayMismatch):
        journal_trace_id(other)
    head = [{k: v for k, v in journal[0].items() if k != "trace"}, journal[1]]
    with pytest.raises(TraceReplayMismatch, match="every record or on none"):
        journal_trace_id(head)


def test_an_untraced_journal_is_refused_by_traced_replay(tmp_path):
    plain = run_five_step(tmp_path / "plain", traced=False)
    with pytest.raises(TraceReplayMismatch) as error:
        replay_traced_episode(plain["journal_path"], tmp_path / "none.jsonl")
    assert error.value.field == "trace"


def test_a_crashed_traced_episode_resumes_its_recorded_trace_without_duplicating_spans(tmp_path):
    original = run_five_step(tmp_path / "full")
    journal = read_journal(original["journal_path"])
    spans = read_spans(original["spans_path"])
    crashed = tmp_path / "crashed"
    crashed_journals = crashed / "journals"
    crashed_journals.mkdir(parents=True)
    path = crashed_journals / original["journal_path"].name
    first_result = next(index for index, record in enumerate(journal) if record["event"] == "tool_result")
    prefix = journal[:first_result + 1]
    path.write_text("".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in prefix)
                    + '{"event": "budget_che', encoding="utf-8")
    manifest = json.loads(manifest_path_for(original["journal_path"]).read_text())
    manifest["completed"] = False
    manifest_path_for(path).write_text(json.dumps(manifest), encoding="utf-8")
    # Spans that had ended before the crash: step 0's model turn and tool call (and their children).
    by_id = {record["span_id"]: record for record in spans}

    def under(record, keys):
        cursor = record
        while cursor is not None:
            if cursor["source"]["key"] in keys:
                return True
            cursor = by_id.get(cursor["parent_span_id"])
        return False

    ended = [record for record in spans if under(record, {"chat:step=0", "execute_tool:call_tt_01"})]
    rewrite_spans(crashed / "spans.jsonl", ended, torn='{"schema_version": 1')

    import itertools

    from steadyhand.client import SteadyhandClient
    from steadyhand.eval.suite import shared_registry
    from steadyhand.faults import FaultSpec, build_schedule
    from steadyhand.messages import initial_messages
    from steadyhand.recovery import strategy_for
    from steadyhand.replay import run_claimed_episode
    from steadyhand.security import SecurityConfig, store_task_policy
    from steadyhand.store import load_fixture
    from telltale.eval import trace_gate
    from telltale.eval.fake_server import FakeLlamaServer
    from telltale.integrations.steadyhand import SteadyhandTracing
    from telltale.integrations.toolsmith import ToolsmithTracing
    from telltale.telemetry import OtelTelemetry
    from toolsmith.api import ToolsmithService
    from toolsmith.backends import LlamaCppClient
    from toolsmith.parsing import Qwen3ToolCallParser
    from toolsmith.protocols import QWEN3_PROFILE

    clock = ManualClock()
    recorder = SpanRecorder(crashed / "spans.jsonl", synchronous=True, resume=True)
    telemetry = OtelTelemetry(recorder, clock=clock, component="steadyhand")
    server = FakeLlamaServer(golden_script()[1:], telemetry=telemetry, clock=clock)
    ids = itertools.count(2)
    service = ToolsmithService(LlamaCppClient("http://127.0.0.1:8080", "local-key-trace-gate",
                                              transport=server.transport()), trace_gate._Renderer(),
                               parser=Qwen3ToolCallParser(lambda: f"call_tt_{next(ids):02d}"), profile=QWEN3_PROFILE,
                               tracing=ToolsmithTracing(telemetry))
    result = run_claimed_episode(
        crashed_journals, SteadyhandClient(service), shared_registry(), load_fixture().clone(),
        initial_messages(trace_gate.GOAL), security=SecurityConfig(store_task_policy()),
        executor=trace_gate._timed_executor(clock),
        faults=build_schedule(20261115, [FaultSpec("get_customer", 0, "explicit_transient", "timeout")]),
        recovery=strategy_for("retry_safe"), sleep=lambda seconds: None, tracing=SteadyhandTracing(telemetry))
    recorder.close()
    assert result.status.value == "done" and server.remaining == 0
    resumed = read_journal(path)
    assert resumed[:len(prefix)] == prefix
    assert [comparable(record) for record in resumed] == [comparable(record) for record in journal]
    final = read_spans(crashed / "spans.jsonl")
    assert len({(r["trace_id"], r["span_id"]) for r in final}) == len(final) == len(spans)
    assert recorder.health()["counts"]["already_recorded"] >= len(ended) - 2  # re-verified prefix spans not rewritten
    root = next(record for record in final if record["parent_span_id"] is None)
    assert root["span_id"] == journal[0]["trace"]["span_id"] and root["clock_quality"] == "resumed_segment"
    assert tree(final) and {r["source"]["key"] for r in final} == {r["source"]["key"] for r in spans}
    audit = replay_traced_episode(path, crashed / "spans.jsonl")
    assert audit["clean"]
