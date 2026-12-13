"""The five-step golden trace gate (CPU control evidence, never a model result).

One real Steadyhand episode runs through the real stack on CPU: ``run_claimed_episode`` with Bulkhead's policy gate,
a seeded fault schedule, the ``retry_safe`` recovery policy, a real ``SteadyhandClient`` over a real
``ToolsmithService`` (Qwen3 native parsing, validation, and its single repair) over a real ``LlamaCppClient``, whose
HTTP requests go to ``FakeLlamaServer`` (a scripted llama-server that reads W3C headers and records its server span).
Time is a manual clock: each scripted tool attempt advances it by its declared interval (``get_order`` 100 ms,
``get_customer`` 200 ms, ``list_payments`` 50 ms) and each generation by 30 ms, so the recovered durations are exact
and the declared tolerance is 0 ms. The five steps are:

    0  get_order(ord_1001)                                     100 ms
    1  get_customer(cus_101): a malformed first generation repaired by Toolsmith (sibling attempt spans), then
       an injected transient timeout retried by the retry_safe policy (sibling attempt spans), 200 ms each
    2  list_payments(ord_1001)                                  50 ms
    3  get_order(ord_1002)                                     100 ms
    4  list_payments(ord_1002)                                  50 ms
    final answer

``run_trace_gate`` checks the tree against the committed golden structure, the exact intervals, retry and repair
siblings, real header propagation to the server, journal correlation of every record (Bulkhead decisions and the
injected fault included), complete attribution of the root interval, content-free spans, no-effect ordinary replay
with the network refused, byte-compatible legacy behavior (the same episode untraced, existing golden journals, no
header without tracing), and tamper/torn-file detection naming the exact field.
"""

from __future__ import annotations

import itertools
import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ..recording import SpanFormatError, SpanRecorder, read_spans
from ..replay import TraceReplayMismatch, replay_traced_episode
from ..telemetry import ManualClock, OtelTelemetry
from .fake_server import FakeLlamaServer

ROOT = Path(__file__).resolve().parents[3]
GOLDEN_PATH = ROOT / "tests" / "fixtures" / "telltale" / "traces" / "golden_five_step.json"
INTERVALS_MS = {"get_order": 100.0, "get_customer": 200.0, "list_payments": 50.0}
SERVER_LATENCY_MS = 30.0
TOLERANCE_MS = 0.0
GOAL = "Is order ord_1001 delivered and paid? Check the customer and both of their orders."
FINAL_ANSWER = "Order ord_1001 was delivered and is paid; order ord_1002 is shipped."
CONTENT_MARKERS = ("ord_1001", "ord_1002", "cus_101", "delivered and is paid", "Check the customer")


def _call(name: str, **arguments: Any) -> str:
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}, separators=(",", ":")) + "</tool_call>"


def golden_script() -> list[str]:
    return [
        _call("get_order", order_id="ord_1001"),
        '<tool_call>{"name":"get_customer","arguments":{"customer_id":}</tool_call>',
        _call("get_customer", customer_id="cus_101"),
        _call("list_payments", order_id="ord_1001"),
        _call("get_order", order_id="ord_1002"),
        _call("list_payments", order_id="ord_1002"),
        FINAL_ANSWER,
    ]


class _Renderer:
    """A content-free stand-in for the chat template (the prompt is never recorded on a span anyway)."""

    def render(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Any] = (), *,
               enable_thinking: bool | None = None) -> str:
        return f"<|rendered {len(messages)} messages, {len(tools)} tools|>"


def _timed_executor(clock: ManualClock) -> Any:
    from steadyhand.executor import SequentialExecutor

    class TimedExecutor(SequentialExecutor):
        """Each run of a scripted tool takes exactly its declared interval on the manual clock."""

        def run(self, call: Any, registry: Any, store: Any, **options: Any) -> Any:
            clock.advance(INTERVALS_MS.get(call.name, 0.0))
            return super().run(call, registry, store, **options)

    return TimedExecutor()


def run_five_step(directory: str | Path, *, traced: bool = True, clock: ManualClock | None = None) -> dict[str, Any]:
    """Run the golden episode once in ``directory`` (traced or not); returns its paths, server, and telemetry."""
    from steadyhand.client import SteadyhandClient
    from steadyhand.eval.suite import shared_registry
    from steadyhand.faults import FaultSpec, build_schedule
    from steadyhand.messages import initial_messages
    from steadyhand.recovery import strategy_for
    from steadyhand.replay import run_claimed_episode
    from steadyhand.security import SecurityConfig, store_task_policy
    from steadyhand.store import load_fixture
    from toolsmith.api import ToolsmithService
    from toolsmith.backends import LlamaCppClient
    from toolsmith.parsing import Qwen3ToolCallParser
    from toolsmith.protocols import QWEN3_PROFILE

    from ..integrations.steadyhand import SteadyhandTracing
    from ..integrations.toolsmith import ToolsmithTracing

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    clock = clock or ManualClock()
    telemetry = recorder = None
    if traced:
        recorder = SpanRecorder(directory / "spans.jsonl", synchronous=True)
        telemetry = OtelTelemetry(recorder, clock=clock, component="steadyhand", run_id="tt1-trace-gate")
    server = FakeLlamaServer(golden_script(), telemetry=telemetry, clock=clock, latency_ms=SERVER_LATENCY_MS)
    ids = itertools.count(1)
    service = ToolsmithService(
        LlamaCppClient("http://127.0.0.1:8080", "local-key-trace-gate", transport=server.transport()), _Renderer(),
        parser=Qwen3ToolCallParser(lambda: f"call_tt_{next(ids):02d}"), profile=QWEN3_PROFILE,
        tracing=ToolsmithTracing(telemetry) if traced else None)
    faults = build_schedule(20261115, [FaultSpec("get_customer", 0, "explicit_transient", "timeout")])
    result = run_claimed_episode(
        directory / "journals", SteadyhandClient(service), shared_registry(), load_fixture().clone(),
        initial_messages(GOAL), security=SecurityConfig(store_task_policy()), executor=_timed_executor(clock),
        faults=faults, recovery=strategy_for("retry_safe"), sleep=lambda seconds: None,
        tracing=SteadyhandTracing(telemetry) if traced else None)
    if recorder is not None:
        recorder.close()
    return {"result": result, "journal_path": Path(result.journal_path), "spans_path": directory / "spans.jsonl",
            "server": server, "telemetry": telemetry, "clock": clock}


# Tree and attribution


def _paths(records: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    by_id = {record["span_id"]: record for record in records}
    paths: dict[str, str] = {}

    def path(span_id: str) -> str:
        if span_id in paths:
            return paths[span_id]
        record = by_id[span_id]
        parent = record["parent_span_id"]
        prefix = path(parent) + "/" if parent in by_id else ""
        paths[span_id] = prefix + record["source"]["key"]
        return paths[span_id]

    for span_id in by_id:
        path(span_id)
    return paths


def tree(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The normalized tree: one node per span, by structural path (ids and wall times dropped)."""
    paths = _paths(records)
    nodes = [{"path": paths[record["span_id"]], "operation": record["operation"], "kind": record["span_kind"],
              "category": record["category"], "status": record["status"], "error_type": record["error_type"],
              "duration_ms": round(record["duration_ns"] / 1e6, 3)} for record in records]
    return sorted(nodes, key=lambda node: node["path"])


def attributed_fraction(records: Sequence[Mapping[str, Any]], root_id: str) -> float:
    """The share of the root's monotonic interval covered by the union of its direct children's intervals."""
    root = next(record for record in records if record["span_id"] == root_id)
    start, end = root["monotonic_start_ns"], root["monotonic_end_ns"]
    intervals = sorted((max(start, r["monotonic_start_ns"]), min(end, r["monotonic_end_ns"])) for r in records
                       if r["parent_span_id"] == root_id and r["monotonic_process"] == root["monotonic_process"])
    covered, cursor = 0, start
    for left, right in intervals:
        if right <= cursor:
            continue
        covered += right - max(left, cursor)
        cursor = right
    total = end - start
    return 1.0 if total == 0 else covered / total


def write_golden(path: str | Path = GOLDEN_PATH, directory: str | Path | None = None) -> list[dict[str, Any]]:
    """Regenerate the committed golden tree (a deliberate review step, never part of the gate)."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="telltale-golden-") as scratch:
        run = run_five_step(Path(directory or scratch) / "golden")
        nodes = tree(read_spans(run["spans_path"]))
    document = {"note": "The golden five-step tree: structural paths, kinds, statuses, and manual-clock durations of "
                        "the CPU trace gate. CPU control evidence only, never a model result.",
                "intervals_ms": INTERVALS_MS, "server_latency_ms": SERVER_LATENCY_MS, "tolerance_ms": TOLERANCE_MS,
                "nodes": nodes}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return nodes


@contextmanager
def network_refused() -> Any:
    """Refuse every new socket and HTTP send for the block (the no-effect replay barrier)."""
    import socket

    import httpx

    attempts: list[str] = []
    original_socket = socket.socket
    original_send = httpx.Client.send

    class RefusingSocket(original_socket):  # type: ignore[misc, valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            attempts.append("socket")
            raise OSError("network is refused during ordinary replay")

    def refusing_send(self: Any, *args: Any, **kwargs: Any) -> Any:
        attempts.append("http")
        raise OSError("network is refused during ordinary replay")

    socket.socket = RefusingSocket  # type: ignore[misc]
    httpx.Client.send = refusing_send  # type: ignore[method-assign]
    try:
        yield attempts
    finally:
        socket.socket = original_socket  # type: ignore[misc]
        httpx.Client.send = original_send  # type: ignore[method-assign]


def _check(checks: dict[str, bool], name: str, test: Callable[[], bool], problems: dict[str, str]) -> None:
    try:
        checks[name] = bool(test())
    except Exception as exc:  # a failed check is recorded with its reason, never hidden
        checks[name] = False
        problems[name] = f"{type(exc).__name__}: {exc}"[:300]


def _expect_raises(action: Callable[[], Any], error: type[BaseException] | tuple[type[BaseException], ...],
                   field: str | None = None) -> bool:
    try:
        action()
    except error as exc:
        return field is None or field in str(getattr(exc, "field", None) or "") or field in str(exc)
    return False


def run_trace_gate(directory: str | Path, *, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Run the gate in ``directory`` (module docstring); returns checks, details, and the evidence class."""
    from steadyhand.journal import ReplayMismatch, comparable, read_journal
    from steadyhand.replay import replay_episode

    directory = Path(directory)
    project = Path(project_dir) if project_dir is not None else ROOT
    checks: dict[str, bool] = {}
    problems: dict[str, str] = {}
    run = run_five_step(directory / "traced")
    records = read_spans(run["spans_path"])
    journal = read_journal(run["journal_path"])
    by_id = {record["span_id"]: record for record in records}
    by_key = {record["source"]["key"]: record for record in records}
    nodes = tree(records)
    root = next(record for record in records if record["parent_span_id"] is None)
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8")) if GOLDEN_PATH.is_file() else None

    def children(span: Mapping[str, Any]) -> list[dict[str, Any]]:
        return [record for record in records if record["parent_span_id"] == span["span_id"]]

    def tool_calls(name: str) -> list[dict[str, Any]]:
        return [record for record in records if record["source"]["key"].startswith("execute_tool:")
                and record["attributes"].get("gen_ai.tool.name") == name]

    result = run["result"]
    _check(checks, "episode_done", lambda: result.status.value == "done" and result.steps == 5, problems)
    _check(checks, "golden_tree", lambda: golden is not None and golden["nodes"] == nodes, problems)

    def intervals() -> bool:
        attempts = [record for record in records if record["source"]["key"].startswith("attempt:call_")]
        return len(attempts) == 6 and all(
            abs(record["duration_ns"] / 1e6 - INTERVALS_MS[record["attributes"]["gen_ai.tool.name"]]) <= TOLERANCE_MS
            for record in attempts)

    _check(checks, "known_intervals", intervals, problems)

    def retry_siblings() -> bool:
        (call,) = tool_calls("get_customer")
        attempts = sorted((record for record in children(call) if record["operation"] == "execute_tool"),
                          key=lambda record: record["attributes"]["telltale.attempt"])
        return ([(a["attributes"]["telltale.via"], a["status"], a["error_type"]) for a in attempts]
                == [("model", "error", "tool:timeout"), ("policy", "ok", None)]
                and any(event["name"] == "telltale.fault_injected" for event in attempts[0]["events"])
                and any(event["name"] == "telltale.retry" for event in attempts[1]["events"])
                and call["status"] == "ok")

    _check(checks, "retry_siblings", retry_siblings, problems)

    def repair_siblings() -> bool:
        chat = by_key["chat:step=1"]
        attempts = sorted((record for record in children(chat) if record["source"]["key"].startswith("attempt:")),
                          key=lambda record: record["attributes"]["telltale.attempt"])
        return ([(a["status"], a["attributes"].get("telltale.attempt_outcome")) for a in attempts]
                == [("error", "retry"), ("ok", "repaired")]
                and attempts[0]["error_type"].startswith("model_output:")
                and chat["attributes"].get("telltale.repair_attempts") == 1)

    _check(checks, "repair_siblings", repair_siblings, problems)

    def propagation() -> bool:
        attempts = [record for record in records if record["source"]["component"] == "toolsmith"]
        seen = [request["traceparent_context"] for request in run["server"].requests]
        servers = [record for record in records if record["span_kind"] == "server"]
        return (len(attempts) == 7 and len(servers) == 7 and len(seen) == 7
                and [item["span_id"] for item in seen] == [record["span_id"] for record in attempts]
                and all(by_id[record["parent_span_id"]]["source"]["component"] == "toolsmith" for record in servers)
                and all(request["trace_headers"] == ["traceparent"] for request in run["server"].requests)
                and all(request["authorization_present"] for request in run["server"].requests))

    _check(checks, "server_propagation", propagation, problems)

    def correlated() -> bool:
        traces = {record["trace"]["trace_id"] for record in journal}
        expected = {"model_turn": "chat", "tool_result": "execute_tool", "policy_decision": "telltale.policy",
                    "injected_fault": "execute_tool", "episode_started": "invoke_agent",
                    "episode_finished": "invoke_agent", "budget_checked": "invoke_agent",
                    "policy_attempt": "execute_tool", "recovery": "execute_tool"}
        for record in journal:
            span = by_id.get(record["trace"]["span_id"])
            if span is None:
                return False
            operation = expected.get(record["event"])
            if operation is not None and span["operation"] != operation:
                return False
            if record["event"] in ("tool_result", "injected_fault", "policy_attempt") and (
                    span["source"]["key"] != f"execute_tool:{record['tool_call_id']}"):
                return False
        events = {record["event"] for record in journal}
        return traces == {root["trace_id"]} and {"policy_decision", "injected_fault", "policy_attempt"} <= events

    _check(checks, "journal_correlated", correlated, problems)
    fraction = attributed_fraction(records, root["span_id"])
    health = run["telemetry"].health()
    _check(checks, "attribution_complete",
           lambda: fraction == 1.0 and health["status"] == "ok" and health["spans_open"] == 0, problems)

    def content_free() -> bool:
        text = run["spans_path"].read_text(encoding="utf-8")
        return not any(marker in text for marker in CONTENT_MARKERS) and "local-key-trace-gate" not in text

    _check(checks, "content_free", content_free, problems)
    audit: dict[str, Any] = {}

    def replay_clean() -> bool:
        with network_refused() as attempts:
            audit.update(replay_traced_episode(run["journal_path"], run["spans_path"]))
        return (audit["clean"] and not attempts and audit["served_from_record"] == 14
                and audit["produced"] == len(records) - 14 and not any(audit["effects"].values()))

    _check(checks, "no_effect_replay", replay_clean, problems)

    def legacy() -> bool:
        plain = run_five_step(directory / "untraced", traced=False)
        untraced = read_journal(plain["journal_path"])
        stripped = [{key: value for key, value in record.items() if key != "trace"} for record in journal]
        replay_episode(plain["journal_path"])
        fixtures = sorted((project / "tests" / "fixtures" / "steadyhand_episodes").glob("*.jsonl"))
        for path in fixtures:
            replay_episode(path)
        return (plain["result"].episode_id == result.episode_id and not any("trace" in r for r in untraced)
                and [comparable(r) for r in untraced] == [comparable(r) for r in stripped]
                and all(not request["trace_headers"] for request in plain["server"].requests)
                and not (directory / "untraced" / "spans.jsonl").exists() and len(fixtures) == 3
                and _expect_raises(lambda: replay_episode(run["journal_path"]), ReplayMismatch, "trace"))

    _check(checks, "legacy_unchanged", legacy, problems)

    def tamper() -> bool:
        scratch = directory / "tamper"
        scratch.mkdir(parents=True, exist_ok=True)
        lines = run["spans_path"].read_text(encoding="utf-8").splitlines(keepends=True)
        edited = scratch / "edited.jsonl"
        record = json.loads(lines[0])
        record["attributes"]["telltale.step"] = 99
        edited.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" + "".join(lines[1:]),
                          encoding="utf-8")
        torn = scratch / "torn.jsonl"
        torn.write_text("".join(lines) + lines[0][:40], encoding="utf-8")
        missing = scratch / "missing.jsonl"
        recorder = SpanRecorder(missing, synchronous=True)
        for line in lines:
            item = json.loads(line)
            if item["source"]["key"] != "execute_tool:call_tt_03":
                recorder.submit({key: value for key, value in item.items() if key != "recording_sha256"})
        recorder.close()
        changed_journal = scratch / run["journal_path"].name
        shutil.copy(run["journal_path"].with_name(run["journal_path"].stem + ".manifest.json"),
                    scratch / (run["journal_path"].stem + ".manifest.json"))
        journal_lines = run["journal_path"].read_text(encoding="utf-8").splitlines(keepends=True)
        index = next(i for i, line in enumerate(journal_lines) if '"event": "tool_result"' in line)
        item = json.loads(journal_lines[index])
        item["trace"]["span_id"] = "f" * 16
        journal_lines[index] = json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
        changed_journal.write_text("".join(journal_lines), encoding="utf-8")
        return (_expect_raises(lambda: read_spans(edited), SpanFormatError, "recording_sha256")
                and _expect_raises(lambda: read_spans(torn), SpanFormatError, "line")
                and _expect_raises(lambda: replay_traced_episode(run["journal_path"], missing), TraceReplayMismatch,
                                   "span_id")
                and _expect_raises(lambda: replay_traced_episode(changed_journal, run["spans_path"]),
                                   (ReplayMismatch, TraceReplayMismatch), "trace"))

    _check(checks, "tamper_detected", tamper, problems)
    attempts = {record["attributes"]["gen_ai.tool.name"]: [] for record in records
                if record["source"]["key"].startswith("attempt:call_")}
    for record in records:
        if record["source"]["key"].startswith("attempt:call_"):
            attempts[record["attributes"]["gen_ai.tool.name"]].append(round(record["duration_ns"] / 1e6, 3))
    return {
        "passed": all(checks.values()), "checks": checks, "problems": problems,
        "details": {"spans": len(records), "journal_records": len(journal),
                    "root_ms": round(root["duration_ns"] / 1e6, 3), "attributed_fraction": fraction,
                    "tool_attempt_ms": attempts, "tolerance_ms": TOLERANCE_MS, "server_spans": sum(
                        1 for record in records if record["span_kind"] == "server"),
                    "replay": {key: audit.get(key) for key in ("produced", "served_from_record", "effects", "clean")},
                    "telemetry": {key: health.get(key) for key in ("status", "reasons", "spans_open", "content")},
                    "episode_id": result.episode_id},
        "evidence": "cpu_control", "clock": "manual", "live_results": "not_run",
    }


__all__ = ["GOLDEN_PATH", "INTERVALS_MS", "TOLERANCE_MS", "attributed_fraction", "golden_script", "network_refused",
           "run_five_step", "run_trace_gate", "tree", "write_golden"]
