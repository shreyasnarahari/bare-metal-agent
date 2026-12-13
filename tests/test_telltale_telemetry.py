"""Telemetry and recording: span lifecycle and closed records, derived ids, explicit cross-thread context, bounds,
the hash-chained span file (edits, torn tails, duplicates, resume), the bounded queue's drop evidence, exporter
degradation, fail-closed redaction, storage errors as infrastructure, and the loopback-only OTLP exporter."""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest

from telltale import semconv
from telltale.context import SpanContext, derive_span_id
from telltale.recording import (
    OtlpJsonExporter,
    RedactionError,
    SpanFormatError,
    SpanRecorder,
    check_loopback,
    check_redaction,
    otlp_json,
    read_spans,
)
from telltale.telemetry import CURRENT, ManualClock, MonotonicClock, NoopTelemetry, OtelTelemetry, enabled, error_code
from telltale.types import TelltaleError, check_span_record, reason_outcome, semantic_span


def telemetry(tmp_path, **options):
    recorder = SpanRecorder(tmp_path / "spans.jsonl", synchronous=True)
    return OtelTelemetry(recorder, clock=ManualClock(), keep_spans=True, **options), recorder


def test_a_span_tree_has_derived_ids_closed_records_and_manual_clock_durations(tmp_path):
    tel, recorder = telemetry(tmp_path, run_id="tt1-test")
    with tel.span("invoke_agent", key="invoke_agent", parent=None) as root:
        with tel.span("execute_tool", key="execute_tool:c1", attributes={"gen_ai.tool.name": "get_order"}) as tool:
            tel.clock.advance(100)
            tool.ok()
        root.ok()
    child, parent = tel.spans
    assert check_span_record(child) is None and check_span_record(parent) is None
    assert parent["parent_span_id"] is None and child["parent_span_id"] == parent["span_id"]
    assert child["trace_id"] == parent["trace_id"]
    assert parent["span_id"] == derive_span_id(parent["trace_id"], None, "invoke_agent")
    assert child["span_id"] == derive_span_id(parent["trace_id"], parent["span_id"], "execute_tool:c1")
    assert child["duration_ns"] == 100_000_000 and parent["duration_ns"] == 100_000_000
    assert child["clock_quality"] == "manual" and child["attributes"]["gen_ai.operation.name"] == "execute_tool"
    assert child["source"] == {"run_id": "tt1-test", "episode_id": None, "team_id": None, "component": "telltale",
                               "key": "execute_tool:c1"}
    assert [record["span_id"] for record in read_spans(recorder.path)] == [child["span_id"], parent["span_id"]]
    assert tel.health()["spans_open"] == 0 and tel.health()["status"] == "ok"


def test_errors_auto_keys_duplicate_keys_and_double_end(tmp_path):
    tel, _ = telemetry(tmp_path)
    with pytest.raises(ValueError):
        with tel.span("invoke_agent", key="root", parent=None):
            raise ValueError("boom")
    assert tel.spans[-1]["status"] == "error" and tel.spans[-1]["error_type"] == "exception:value_error"
    root = tel.start_span("invoke_agent", key="root2", parent=None)
    first = tel.start_span("chat", parent=root, kind="client")
    second = tel.start_span("chat", parent=root, kind="client")
    assert (first.key, second.key) == ("chat#0", "chat#1")
    with pytest.raises(ValueError, match="used twice"):
        tel.start_span("chat", key="chat#0", parent=root, kind="client")
    first.end()
    assert first.end() is None  # a second end is ignored
    assert error_code(KeyError("x")) == "exception:key_error"


def test_attribute_and_event_bounds_are_counted_not_silent(tmp_path):
    tel, _ = telemetry(tmp_path)
    span = tel.start_span("invoke_agent", key="bounded", parent=None)
    with pytest.raises(semconv.SemconvError):
        span.set_attribute("prompt", "never")
    with pytest.raises(semconv.SemconvError):
        span.set_attribute("gen_ai.operation.name", "chat")
    for index in range(semconv.MAX_EVENTS + 3):
        span.add_event("telltale.retry", {"telltale.attempt": index})
    for index in range(semconv.MAX_LINKS + 2):
        span.add_link(SpanContext("a" * 32, f"{index + 1:016x}"))
    record = span.end()
    assert record["dropped"] == {"attributes": 0, "events": 3, "links": 2}
    assert len(record["events"]) == semconv.MAX_EVENTS and len(record["links"]) == semconv.MAX_LINKS
    assert check_span_record(record) is None


def test_worker_threads_start_without_an_active_span_and_take_their_parent_explicitly(tmp_path):
    tel, _ = telemetry(tmp_path)
    seen = {}
    with tel.span("invoke_agent", key="root", parent=None) as root:
        def worker():
            seen["inherited"] = tel.current()
            with tel.use(root):
                seen["explicit"] = tel.current().context
            child = tel.start_span("execute_tool", key="worker", parent=root.context)
            seen["parent"] = child.parent_span_id
            child.end()

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
    assert seen == {"inherited": None, "explicit": root.context, "parent": root.context.span_id}


def test_noop_telemetry_is_disabled_and_inert():
    noop = NoopTelemetry()
    assert not enabled(noop) and not enabled(None)
    span = noop.start_span("chat")
    span.set_attribute("anything", "x")
    span.error("x")
    assert span.end() is None and noop.current() is None and noop.inject(None) == {}
    with noop.use(None):
        pass
    with pytest.raises(ValueError, match="100% sampling"):
        OtelTelemetry(None, sampling=0.5)


def test_a_root_can_continue_a_fixed_trace_and_spans_can_be_marked_resumed(tmp_path):
    tel, _ = telemetry(tmp_path, trace_id="c" * 32)
    span = tel.start_span("invoke_agent", key="invoke_agent", parent=None, resumed=True)
    record = span.end()
    assert record["trace_id"] == "c" * 32 and record["clock_quality"] == "resumed_segment"
    assert record["attributes"]["telltale.resumed"] is True
    assert "telltale.resumed" not in semantic_span(record)["attributes"]


def test_the_span_file_is_hash_chained_and_edits_torn_tails_and_duplicates_are_named(tmp_path):
    tel, recorder = telemetry(tmp_path)
    for index in range(3):
        tel.start_span("execute_tool", key=f"k{index}", parent=None).end()
    lines = recorder.path.read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(read_spans(recorder.path)) == 3
    edited = tmp_path / "edited.jsonl"
    record = json.loads(lines[1])
    record["status"] = "ok"
    edited.write_text(lines[0] + json.dumps(record) + "\n" + lines[2], encoding="utf-8")
    with pytest.raises(SpanFormatError) as error:
        read_spans(edited)
    assert (error.value.line, error.value.field) == (2, "recording_sha256")
    torn = tmp_path / "torn.jsonl"
    torn.write_text("".join(lines) + lines[0][:20], encoding="utf-8")
    with pytest.raises(SpanFormatError, match="unterminated"):
        read_spans(torn)
    assert len(read_spans(torn, allow_torn_tail=True)) == 3
    reordered = tmp_path / "reordered.jsonl"
    reordered.write_text(lines[1] + lines[0] + lines[2], encoding="utf-8")
    with pytest.raises(SpanFormatError, match="chain"):
        read_spans(reordered)
    bad = tmp_path / "bad.jsonl"
    record = json.loads(lines[0])
    record["operation"] = "made_up"
    bad.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(SpanFormatError) as error:
        read_spans(bad)
    assert error.value.field == "operation"


def test_resume_drops_a_torn_tail_continues_the_chain_and_never_duplicates_a_span(tmp_path):
    tel, recorder = telemetry(tmp_path, trace_id="d" * 32)
    first = tel.start_span("invoke_agent", key="invoke_agent", parent=None)
    tel.start_span("execute_tool", key="done-before-crash", parent=first).end()
    with recorder.path.open("a", encoding="utf-8") as handle:
        handle.write('{"torn": ')
    resumed = SpanRecorder(recorder.path, synchronous=True, resume=True)
    again = OtelTelemetry(resumed, clock=ManualClock(), trace_id="d" * 32)
    root = again.start_span("invoke_agent", key="invoke_agent", parent=None, resumed=True)
    again.start_span("execute_tool", key="done-before-crash", parent=root).end()  # re-verified prefix: not rewritten
    again.start_span("execute_tool", key="after-resume", parent=root).end()
    root.end()
    records = read_spans(recorder.path)
    assert [record["source"]["key"] for record in records] == ["done-before-crash", "after-resume", "invoke_agent"]
    assert resumed.health()["counts"]["already_recorded"] == 1
    assert records[-1]["clock_quality"] == "resumed_segment"


def test_a_full_queue_drops_with_oldest_wait_evidence_and_never_blocks_the_caller(tmp_path):
    gate = threading.Event()

    class SlowExporter:
        def export(self, records):
            gate.wait(5)

    recorder = SpanRecorder(tmp_path / "spans.jsonl", capacity=2, exporter=SlowExporter())
    tel = OtelTelemetry(recorder, clock=ManualClock())
    started = time.monotonic()
    for index in range(10):
        tel.start_span("execute_tool", key=f"q{index}", parent=None).end()
    assert time.monotonic() - started < 2.0
    gate.set()
    recorder.close()
    health = recorder.health()
    assert health["status"] == "telemetry_dropped" and "telemetry_dropped:queue_full" in health["reasons"]
    assert health["counts"]["dropped"] >= 1 and health["oldest_wait_ms"] is not None
    assert health["counts"]["written"] + health["counts"]["dropped"] == 10
    assert len(read_spans(recorder.path)) == health["counts"]["written"]


def test_an_exporter_outage_degrades_telemetry_but_keeps_the_local_file(tmp_path):
    class Down:
        def export(self, records):
            raise ConnectionError("collector unreachable")

    recorder = SpanRecorder(tmp_path / "spans.jsonl", exporter=Down(), synchronous=True)
    tel = OtelTelemetry(recorder, clock=ManualClock())
    tel.start_span("execute_tool", key="x", parent=None).end()
    health = recorder.health()
    assert health["status"] == "telemetry_degraded" and health["reasons"] == ["telemetry_degraded:exporter_unavailable"]
    assert len(read_spans(recorder.path)) == 1


def test_redaction_failure_fails_closed_before_writing_or_exporting(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_KEY", "local-key-value-that-is-secret")
    exported = []

    class Collect:
        def export(self, records):
            exported.extend(records)

    recorder = SpanRecorder(tmp_path / "spans.jsonl", exporter=Collect(), synchronous=True)
    tel = OtelTelemetry(recorder, clock=ManualClock())
    for name, value in (("gen_ai.tool.name", "local-key-value-that-is-secret"),
                        ("gen_ai.request.model", "hf_" + "A" * 34)):
        tel.start_span("execute_tool", key=f"secret-{name}", parent=None, attributes={name: value}).end()
    assert recorder.health()["counts"]["redaction_failures"] == 2 and not exported
    assert read_spans(recorder.path) == []
    with pytest.raises(RedactionError, match="forbidden key"):
        check_redaction({"attributes": {"Authorization": "x"}}, ())
    with pytest.raises(RedactionError, match="known secret"):
        check_redaction({"value": "abc-secret-xyz"}, ("secret-xyz",))


def test_a_storage_error_is_infrastructure_not_a_timing_result(tmp_path):
    target = tmp_path / "spans.jsonl"
    recorder = SpanRecorder(target, synchronous=True)
    target.mkdir()  # the file cannot be opened for appending any more
    tel = OtelTelemetry(recorder, clock=ManualClock())
    tel.start_span("execute_tool", key="x", parent=None).end()
    assert recorder.health()["reasons"][0] == "infrastructure:span_storage"
    with pytest.raises(TelltaleError) as error:
        recorder.raise_for_storage()
    assert error.value.reason_code == "infrastructure:span_storage"
    assert reason_outcome("infrastructure:span_storage") == "infrastructure"


def test_the_otlp_exporter_is_loopback_only_and_posts_closed_json():
    for endpoint in ("https://127.0.0.1:4318", "http://collector.example.com:4318", "http://10.0.0.5:4318"):
        with pytest.raises(ValueError, match="loopback"):
            check_loopback(endpoint)
    posted = []

    def handler(request: httpx.Request) -> httpx.Response:
        posted.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={})

    exporter = OtlpJsonExporter("http://127.0.0.1:4318", transport=httpx.MockTransport(handler))
    tel = OtelTelemetry(None, clock=ManualClock(), keep_spans=True)
    root = tel.start_span("invoke_agent", key="root", parent=None)
    tel.start_span("chat", key="c", parent=root, kind="client", attributes={"telltale.step": 1}).end()
    root.ok()
    root.end()
    exporter.export(tel.spans)
    path, body = posted[0]
    assert path == "/v1/traces"
    spans = body["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert [span["name"] for span in spans] == ["chat", "invoke_agent"]
    assert spans[0]["parentSpanId"] == spans[1]["spanId"] and spans[0]["kind"] == 3 and spans[1]["status"]["code"] == 1
    assert {"key": "telltale.step", "value": {"intValue": "1"}} in spans[0]["attributes"]
    assert otlp_json([]) == {"resourceSpans": []}


def test_monotonic_clock_names_its_process():
    clock = MonotonicClock()
    assert clock.quality == "monotonic" and clock.process.startswith("pid")
    tel = OtelTelemetry(None, keep_spans=True)
    span = tel.start_span("execute_tool", key="real", parent=CURRENT)
    time.sleep(0.01)
    record = span.end()
    assert record["clock_quality"] == "monotonic" and record["duration_ns"] >= 5_000_000
    assert check_span_record(record) is None
