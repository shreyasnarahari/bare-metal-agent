"""Integrations: default-off Steadyhand/Toolsmith/Waypoint/Switchboard/Plumbline hooks, one existing Plumbline task
traced end to end through the real stack (invoke_agent, N chat, M execute_tool, Bulkhead policy spans, parallel reads
with explicit parents, server children linked by real W3C propagation), streaming and repair, memory spans, actor
fan-out/fan-in links, and byte-compatible legacy behavior when tracing is off."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from steadyhand.client import SteadyhandClient
from steadyhand.journal import EpisodeJournal, JournalFormatError, comparable, read_journal
from steadyhand.messages import initial_messages
from steadyhand.replay import replay_episode, run_claimed_episode
from steadyhand.security import SecurityConfig, store_task_policy
from telltale.context import SpanContext, inject
from telltale.eval.fake_server import FakeLlamaServer
from telltale.eval.trace_gate import network_refused
from telltale.integrations.steadyhand import SteadyhandTracing
from telltale.integrations.switchboard import SwitchboardTracing, envelope_context
from telltale.integrations.toolsmith import ToolsmithTracing
from telltale.integrations.waypoint import TracedPlannerModel, TracedPurposeClient, WaypointTracing
from telltale.recording import SpanRecorder, read_spans
from telltale.replay import RecordedTelemetry, replay_traced_episode
from telltale.telemetry import ManualClock, OtelTelemetry
from telltale.types import check_span_record
from toolsmith.api import ChatCompletionRequest, ToolsmithService
from toolsmith.backends import LlamaCppClient, trace_headers
from toolsmith.parsing import Qwen3ToolCallParser
from toolsmith.protocols import QWEN3_PROFILE

ROOT = Path(__file__).resolve().parent.parent
GOOD = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"


class Renderer:
    def render(self, messages, tools=(), *, enable_thinking=None):
        return f"<|{len(messages)} messages|>"


def call(name, arguments):
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}, separators=(",", ":")) + "</tool_call>"


def traced_stack(tmp_path, script, *, clock=None):
    recorder = SpanRecorder(tmp_path / "spans.jsonl", synchronous=True)
    tel = OtelTelemetry(recorder, clock=clock, keep_spans=True, component="steadyhand")
    server = FakeLlamaServer(script, telemetry=tel, clock=clock)
    ids = iter(range(1, 1000))
    service = ToolsmithService(LlamaCppClient("http://127.0.0.1:8080", "k" * 20, transport=server.transport()),
                               Renderer(), parser=Qwen3ToolCallParser(lambda: f"call_it_{next(ids):03d}"),
                               profile=QWEN3_PROFILE, tracing=ToolsmithTracing(tel))
    return tel, recorder, server, service


# Raw clients


def test_llama_cpp_requests_carry_trace_headers_only_when_given_and_only_w3c_names():
    seen = []

    def handler(request):
        seen.append({name: value for name, value in request.headers.items() if name in ("traceparent", "tracestate")})
        return httpx.Response(200, json={"content": "ok", "stop": True})

    client = LlamaCppClient("http://127.0.0.1:1", "key", transport=httpx.MockTransport(handler))
    client.complete("p")
    client.complete("p", headers={"traceparent": GOOD, "tracestate": "a=1"})
    assert seen == [{}, {"traceparent": GOOD, "tracestate": "a=1"}]
    for bad in ({"authorization": "x", "traceparent": GOOD}, {"tracestate": "a=1"}, {"traceparent": "00-bad"},
                {"traceparent": "00-" + "0" * 32 + "-" + "b" * 16 + "-01"}):
        with pytest.raises(ValueError):
            client.complete("p", headers=bad)
    assert trace_headers(None) is None


def test_the_vllm_client_carries_trace_headers_only_when_given():
    from whetstone.serving import VllmCompletionClient

    seen = []

    def handler(request):
        seen.append(request.headers.get("traceparent"))
        return httpx.Response(200, json={"model": "alias", "choices": [{"text": "ok", "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    client = VllmCompletionClient("http://127.0.0.1:1", "key", "alias", transport=httpx.MockTransport(handler))
    client.complete("p")
    client.complete("p", headers={"traceparent": GOOD})
    assert seen == [None, GOOD]
    with pytest.raises(ValueError):
        client.complete("p", headers={"x-other": "1", "traceparent": GOOD})


def test_an_untraced_toolsmith_service_passes_exactly_the_legacy_settings():
    calls = []

    class Raw:
        def complete(self, prompt, **settings):
            calls.append(settings)
            return {"content": "plain answer", "timings": {"prompt_n": 1, "predicted_n": 1}}

    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=8, temperature=0.0, seed=1,
                                    chat_template_kwargs={"enable_thinking": False})
    plain = ToolsmithService(Raw(), Renderer(), profile=QWEN3_PROFILE)
    plain.chat(request)
    assert calls == [{"max_tokens": 8, "temperature": 0.0, "seed": 1}]
    tel = OtelTelemetry(None, keep_spans=True)
    traced = ToolsmithService(Raw(), Renderer(), profile=QWEN3_PROFILE, tracing=ToolsmithTracing(tel))
    response = traced.chat(request)
    assert set(calls[1]) == {"max_tokens", "temperature", "seed", "headers"} and list(calls[1]["headers"]) == ["traceparent"]
    assert response["choices"][0]["message"]["content"] == "plain answer"
    chat, attempt = sorted(tel.spans, key=lambda record: record["parent_span_id"] is not None)
    assert chat["operation"] == attempt["operation"] == "chat" and attempt["parent_span_id"] == chat["span_id"]
    assert calls[1]["headers"]["traceparent"] == f"00-{attempt['trace_id']}-{attempt['span_id']}-01"


# One existing Plumbline task, end to end


@pytest.fixture(scope="module")
def plumbline_task():
    from waypoint.tasks import load_suite

    suite = load_suite()
    task = suite.by_id()["wp_fan_largest_note_01"]
    return suite, task


def test_one_plumbline_task_is_traced_through_the_real_stack_and_replays_without_effects(tmp_path, plumbline_task):
    from waypoint.tasks import store_registry

    suite, task = plumbline_task
    script = ["".join(call(item["name"], item["arguments"]) for item in step) for step in task.reference_steps]
    script.append("Done: the note was added to the largest order.")
    tel, recorder, server, service = traced_stack(tmp_path, script)
    result = run_claimed_episode(tmp_path / "journals", SteadyhandClient(service), store_registry(),
                                 suite.fixtures.store(task.fixture_id), initial_messages(task.goal),
                                 security=SecurityConfig(store_task_policy()), tracing=SteadyhandTracing(tel))
    recorder.close()
    assert result.status.value == "done"
    records = read_spans(recorder.path)
    assert all(check_span_record(record) is None for record in records)
    operations = [record["operation"] for record in records]
    calls = sum(len(step) for step in task.reference_steps)
    turns = len(task.reference_steps) + 1
    assert operations.count("invoke_agent") == 1
    tool_calls = [r for r in records if r["source"]["key"].startswith("execute_tool:")]
    attempts = [r for r in records if r["source"]["key"].startswith("attempt:call_")]
    assert len(tool_calls) == calls and len(attempts) == calls
    assert operations.count("telltale.policy") == calls
    steadyhand_chats = [r for r in records if r["source"]["key"].startswith("chat:step=")]
    toolsmith_attempts = [r for r in records if r["source"]["component"] == "toolsmith"]
    servers = [r for r in records if r["span_kind"] == "server"]
    assert len(steadyhand_chats) == turns and len(toolsmith_attempts) == turns and len(servers) == turns
    by_id = {r["span_id"]: r for r in records}
    # Parallel reads ran on worker threads; each attempt still has its own call span as parent (explicit context).
    for attempt in attempts:
        parent = by_id[attempt["parent_span_id"]]
        assert parent["source"]["key"] == f"execute_tool:{attempt['attributes']['gen_ai.tool.call.id']}"
    for server_span in servers:
        assert by_id[server_span["parent_span_id"]]["source"]["component"] == "toolsmith"
    assert [request["traceparent_context"]["span_id"] for request in server.requests] == [
        record["span_id"] for record in toolsmith_attempts]
    journal = read_journal(result.journal_path)
    assert all(record["trace"]["span_id"] in by_id for record in journal)
    text = recorder.path.read_text(encoding="utf-8")
    assert task.goal not in text and "ord_" not in text  # no goal, argument, or result content on spans
    with network_refused() as attempts_made:
        audit = replay_traced_episode(result.journal_path, recorder.path, store=suite.fixtures.store(task.fixture_id),
                                      registry=store_registry())
    assert audit["clean"] and not attempts_made and audit["served_from_record"] == 2 * turns
    assert not any(audit["effects"].values())


def test_tracing_off_leaves_the_same_episode_byte_compatible(tmp_path, plumbline_task):
    from waypoint.tasks import store_registry

    suite, task = plumbline_task
    script = ["".join(call(item["name"], item["arguments"]) for item in step) for step in task.reference_steps]
    script.append("Done.")
    results = {}
    for traced in (True, False):
        server = FakeLlamaServer(script)
        ids = iter(range(1, 1000))
        tel = OtelTelemetry(SpanRecorder(tmp_path / f"{traced}.jsonl", synchronous=True)) if traced else None
        service = ToolsmithService(LlamaCppClient("http://127.0.0.1:8080", "k" * 20, transport=server.transport()),
                                   Renderer(), parser=Qwen3ToolCallParser(lambda: f"call_it_{next(ids):03d}"),
                                   profile=QWEN3_PROFILE, tracing=ToolsmithTracing(tel) if traced else None)
        result = run_claimed_episode(tmp_path / f"journals-{traced}", SteadyhandClient(service), store_registry(),
                                     suite.fixtures.store(task.fixture_id), initial_messages(task.goal),
                                     security=SecurityConfig(store_task_policy()),
                                     tracing=SteadyhandTracing(tel) if traced else None)
        results[traced] = (result, read_journal(result.journal_path), server)
    traced_result, traced_journal, traced_server = results[True]
    plain_result, plain_journal, plain_server = results[False]
    assert traced_result.episode_id == plain_result.episode_id
    assert not any("trace" in record for record in plain_journal)
    assert [comparable({k: v for k, v in r.items() if k != "trace"}) for r in traced_journal] == [
        comparable(r) for r in plain_journal]
    assert all(request["trace_headers"] == [] for request in plain_server.requests)
    assert all(request["trace_headers"] == ["traceparent"] for request in traced_server.requests)
    replay_episode(plain_result.journal_path, store=suite.fixtures.store(task.fixture_id), registry=store_registry())
    with pytest.raises(Exception, match="traced"):
        replay_episode(traced_result.journal_path, store=suite.fixtures.store(task.fixture_id),
                       registry=store_registry())


def test_existing_golden_journals_still_replay_unchanged_and_carry_no_trace():
    paths = sorted((ROOT / "tests" / "fixtures" / "steadyhand_episodes").glob("*.jsonl"))
    assert len(paths) == 3
    for path in paths:
        assert not any("trace" in record for record in read_journal(path))
        replay_episode(path)


def test_the_journal_refuses_malformed_correlation_and_late_binding(tmp_path):
    journal = EpisodeJournal(tmp_path / "ep_x.jsonl", episode_id="ep_x")
    journal.append("escalated", step=0, reason="r")
    with pytest.raises(ValueError, match="before the first record"):
        journal.bind_correlation(lambda: None)
    bad = EpisodeJournal(tmp_path / "ep_y.jsonl", episode_id="ep_y", correlation=lambda: {"trace_id": "x"})
    with pytest.raises(ValueError, match="invalid trace block"):
        bad.append("escalated", step=0, reason="r")
    good = EpisodeJournal(tmp_path / "ep_z.jsonl", episode_id="ep_z",
                          correlation=lambda: {"trace_id": "a" * 32, "span_id": "b" * 16})
    record = good.append("escalated", step=0, reason="r")
    assert record["trace"] == {"trace_id": "a" * 32, "span_id": "b" * 16}
    from steadyhand.journal import check_record

    for value in ({"trace_id": "a" * 32}, {"trace_id": "A" * 32, "span_id": "b" * 16},
                  {"trace_id": "0" * 32, "span_id": "b" * 16}, {"trace_id": "a" * 32, "span_id": "b" * 16, "x": 1}):
        with pytest.raises(JournalFormatError) as error:
            check_record({**record, "trace": value}, 0)
        assert error.value.field == "trace"


# Streaming and repair


def _strip(lines):
    out = []
    for line in lines:
        payload = line[len("data: "):].strip()
        if payload in ("", "[DONE]"):
            out.append(payload)
            continue
        event = json.loads(payload)
        event.pop("id", None)
        event.pop("created", None)
        out.append(event)
    return out


def test_a_traced_stream_keeps_every_sse_line_and_records_success_errors_and_cancellation(tmp_path):
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}], max_tokens=32, temperature=0.0,
                                    stream=True, chat_template_kwargs={"enable_thinking": False})
    # The cancelled stream closes after the role chunk, before its upstream request starts: it consumes no script.
    tel, recorder, server, service = traced_stack(tmp_path, ["Streaming answer text.", "<tool_call>{\"name\":\"x\","])
    plain_server = FakeLlamaServer(["Streaming answer text."])
    plain = ToolsmithService(LlamaCppClient("http://127.0.0.1:8080", "k" * 20, transport=plain_server.transport()),
                             Renderer(), profile=QWEN3_PROFILE)
    traced_lines = list(service.chat_stream(request))
    assert _strip(traced_lines) == _strip(list(plain.chat_stream(request)))
    stream = service.chat_stream(request)
    next(stream)
    stream.close()  # the client disconnects after the first chunk
    error_lines = list(service.chat_stream(request))
    assert any('"error"' in line for line in error_lines)
    spans = [record for record in tel.spans if record["source"]["component"] == "toolsmith"]
    assert [(record["status"], record["error_type"]) for record in spans][:2] == [("ok", None), ("error", "cancelled")]
    assert spans[2]["status"] == "error" and spans[2]["error_type"].startswith("stream:")
    assert all(record["attributes"]["telltale.stream"] is True for record in spans)
    assert any(event["name"] == "telltale.stream_cancelled" for event in spans[1]["events"])
    assert [request["trace_headers"] for request in server.requests] == [["traceparent"]] * 2
    assert plain_server.requests[0]["trace_headers"] == []


def test_a_buffered_stream_attempt_records_client_ttft_and_a_repair_is_a_sibling(tmp_path):
    tel, recorder, server, _ = traced_stack(tmp_path, [])
    server.script = ['<tool_call>{"name":"get_order","arguments":{"order_id":}</tool_call>',
                     call("get_order", {"order_id": "ord_1001"})]
    service = ToolsmithService(LlamaCppClient("http://127.0.0.1:8080", "k" * 20, transport=server.transport()),
                               Renderer(), profile=QWEN3_PROFILE, generation_path="buffered_stream",
                               tracing=ToolsmithTracing(tel))
    from steadyhand.tools import build_registry

    request = ChatCompletionRequest(messages=[{"role": "user", "content": "order?"}], tools=build_registry().schemas(),
                                    max_tokens=64, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
    response = service.chat(request)
    assert response["toolsmith"]["repair_attempts"] == 1
    attempts = sorted((r for r in tel.spans if r["source"]["key"].startswith("attempt:")),
                      key=lambda r: r["attributes"]["telltale.attempt"])
    chat = next(r for r in tel.spans if r["source"]["component"] == "toolsmith" and r["parent_span_id"] is None)
    assert [a["parent_span_id"] for a in attempts] == [chat["span_id"]] * 2
    assert [(a["status"], a["attributes"]["telltale.attempt_outcome"]) for a in attempts] == [("error", "retry"),
                                                                                              ("ok", "repaired")]
    assert all(a["attributes"]["telltale.measurement_path"] == "buffered_stream" for a in attempts)
    assert all("telltale.client_ttft_ms" in a["attributes"] for a in attempts)
    assert chat["attributes"]["telltale.repair_attempts"] == 1 and chat["status"] == "ok"


# Memory spans


def test_memory_operations_and_retrievals_become_memory_spans_over_their_measured_interval():
    tel = OtelTelemetry(None, clock=ManualClock(), keep_spans=True)
    tracing = SteadyhandTracing(tel)
    root = tel.start_span("invoke_agent", key="invoke_agent", parent=None)
    with tel.use(root):
        attempt = tel.start_span("execute_tool", key="attempt:call_1:0", parent=root)
        tel.clock.advance(40)
        tracing.attempt_finished("call_1", attempt.end())
        tracing.memory_operations("call_1", [{"operation": "write", "outcome": "ok"},
                                             {"operation": "search", "outcome": "rejected"}])
        tracing.memory_retrieval({"purpose": "session_start"})
    root.end()
    memory = [record for record in tel.spans if record["category"] == "memory"]
    assert [(r["operation"], r["status"], r["duration_ns"]) for r in memory] == [
        ("create_memory", "ok", 40_000_000), ("search_memory", "error", 40_000_000), ("search_memory", "ok", 0)]
    assert memory[0]["attributes"]["telltale.interval_source"] == "enclosing_tool_attempt"
    assert memory[2]["attributes"]["telltale.interval_source"] == "journal_instant"


# Waypoint


def test_waypoint_planner_calls_are_plan_spans_over_traced_toolsmith_attempts():
    from waypoint.planner import CallKey, ScriptedLlamaClient, ToolsmithPlannerModel

    tel = OtelTelemetry(None, clock=ManualClock(), keep_spans=True)
    service = ToolsmithService(ScriptedLlamaClient([{"content": "a plan in words"}]), Renderer(), profile=QWEN3_PROFILE,
                               tracing=ToolsmithTracing(tel))
    model = TracedPlannerModel(ToolsmithPlannerModel(service), tel)
    key = CallKey("plan-1", "plan", 0, "dag", "a" * 64, "b" * 64, None)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "plan"}], max_tokens=32, temperature=0.0,
                                    chat_template_kwargs={"enable_thinking": False})
    with WaypointTracing(tel).workflow("wp_task", "dag"):
        reply = model.call(request, key=key, id_slot=None, stream=False)
    assert reply.status == "ok"
    by_key = {record["source"]["key"]: record for record in tel.spans}
    workflow, plan = by_key["invoke_workflow:wp_task:dag"], by_key["plan:plan:0"]
    attempt = by_key["attempt:0"]
    chat = next(record for record in tel.spans if record["span_id"] == attempt["parent_span_id"])
    assert plan["parent_span_id"] == workflow["span_id"] and chat["parent_span_id"] == plan["span_id"]
    assert workflow["category"] == "workflow" and plan["category"] == "planning"

    class Turn:
        kind = "fatal_error"
        error_code = "backend_timeout"

    class Client:
        def settings(self):
            return {}

        def complete(self, messages, tools=(), **options):
            return Turn()

    judge = TracedPurposeClient(Client(), tel, purpose="judge")
    judge.complete([{"role": "user", "content": "x"}])
    assert tel.spans[-1]["operation"] == "plan" and tel.spans[-1]["error_type"] == "fatal_error:backend_timeout"


# Switchboard


def test_switchboard_envelopes_carry_context_outside_ids_and_actor_spans_fan_out_and_link_fan_in(tmp_path):
    from switchboard.replay import JOURNAL_FILE, replay_team, run_team
    from switchboard_support import journal_events, lead_team, manifest_for, registry

    reg = registry()
    spec = lead_team(2)
    run_team(tmp_path / "plain", manifest_for(spec, registry=reg), reg, timeout=60)
    recorder = SpanRecorder(tmp_path / "spans.jsonl", synchronous=True)
    tel = OtelTelemetry(recorder, keep_spans=True, component="switchboard")
    tracing = SwitchboardTracing(tel)
    result = run_team(tmp_path / "traced", manifest_for(spec, registry=reg), reg, timeout=60,
                      on_kernel=tracing.instrument)
    tracing.end_team(result)
    plain = [e for e in journal_events(tmp_path / "plain" / JOURNAL_FILE) if e["event"] == "message_enqueued"]
    traced = [e for e in journal_events(tmp_path / "traced" / JOURNAL_FILE) if e["event"] == "message_enqueued"]
    non_ack = [(e["message_id"], e["kind"]) for e in plain if e["kind"] != "ack"]
    assert non_ack == [(e["message_id"], e["kind"]) for e in traced if e["kind"] != "ack"]
    assert all(a["message_sha256"] != b["message_sha256"] for a, b in zip(plain, traced) if a["kind"] != "ack")
    records = tel.spans
    by_id = {record["span_id"]: record for record in records}
    team = next(r for r in records if r["operation"] == "invoke_workflow")
    lead_spans = [r for r in records if r["attributes"].get("gen_ai.agent.id") == "lead"]
    workers = [r for r in records if r["attributes"].get("gen_ai.agent.id") in ("w0", "w1")
               and r["attributes"].get("telltale.message_kind") == "brief"]
    assert lead_spans[0]["parent_span_id"] == team["span_id"]
    assert {by_id[w["parent_span_id"]]["attributes"]["gen_ai.agent.id"] for w in workers} == {"lead"}
    results = [r for r in lead_spans if r["attributes"]["telltale.message_kind"] == "result"]
    assert len(results) == 2 and all(by_id[r["parent_span_id"]]["attributes"]["gen_ai.agent.id"] in ("w0", "w1")
                                     for r in results)
    assert all(r["links"] and r["links"][0]["span_id"] in by_id for r in results)
    for record in records:  # the parent relation is acyclic: every chain reaches the root
        seen, cursor = set(), record
        while cursor["parent_span_id"] is not None:
            assert cursor["span_id"] not in seen
            seen.add(cursor["span_id"])
            cursor = by_id[cursor["parent_span_id"]]
    recorded = read_spans(recorder.path)
    replay = replay_team(tmp_path / "traced", reg,
                         on_kernel=SwitchboardTracing(RecordedTelemetry(recorded, trace_id=team["trace_id"],
                                                                        component="switchboard")).instrument)
    assert replay.ok, replay.first_difference
    assert not replay_team(tmp_path / "traced", reg).ok  # without the recorded context the hashes differ


def test_envelope_context_is_parsed_strictly():
    from switchboard.messages import MessageError, MessageKind, build_message

    context = SpanContext("a" * 32, "b" * 16)
    message = build_message("team_" + "0" * 24, "lead", "worker", MessageKind.BRIEF, {}, sender_seq=0,
                            trace_context={"version": 1, **inject(context)})
    assert envelope_context(message) == SpanContext("a" * 32, "b" * 16, remote=True)
    for bad in ({"version": 2, "traceparent": GOOD}, {"traceparent": GOOD}, {"version": 1, "traceparent": "x"},
                {"version": 1, "traceparent": GOOD, "baggage": "x"}):
        with pytest.raises(MessageError):
            build_message("team_" + "0" * 24, "lead", "worker", MessageKind.BRIEF, {}, sender_seq=0, trace_context=bad)


# Plumbline evidence hook


def test_the_plumbline_runner_evidence_hook_is_absent_by_default():
    import inspect

    from plumbline.runner import EpisodeRunner

    parameter = inspect.signature(EpisodeRunner.__init__).parameters["evidence_hook"]
    assert parameter.default is None
