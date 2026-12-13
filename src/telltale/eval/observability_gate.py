"""CPU controls, using the actual five-step fixture and in-memory HTTP transports."""

import json
import tempfile
from pathlib import Path

import httpx

from ..analyzer import analyze
from ..jaeger import Jaeger
from ..locks import ROOT
from ..nvml import sample
from ..processes import digest
from ..prometheus import query_range
from ..recording import OtlpJsonExporter, read_spans
from ..telemetry import OtelTelemetry
from ..trace_store import TraceStore
from .trace_gate import network_refused, run_five_step


def result(checks):
    if not all(checks.values()):
        raise RuntimeError(str(checks))
    return dict(passed=True, checks=checks, evidence="cpu_control", live_results="not_run")


def analyzer_gate():
    with tempfile.TemporaryDirectory() as tmp:
        source = run_five_step(tmp)["spans_path"]
        store = TraceStore(Path(tmp) / "trace.sqlite")
        store.ingest(source, run_id="tt1-trace-gate", manifest_sha256="1" * 64, source_sha256=digest(source))
        with network_refused() as attempted:
            records, _, _ = store.read("1" * 64)
            budget = analyze(records)
            skew = analyze([{**r, "clock_quality": "resumed_segment"} for r in records])
        try:
            store.read("2" * 64)
        except ValueError:
            refused = True
        else:
            refused = False
        return result(
            dict(
                sqlite=records == read_spans(source),
                union=budget["category_ns"]["tool"] == 700_000_000,
                wall=budget["task_wall_ns"] == 910_000_000,
                clock=skew["status"] == "clock_unaligned",
                missing=budget["attributed_fraction"] is None,
                tamper=refused,
                replay=not attempted,
            )
        )


def backend_gate():
    memory = {}

    def handle(request):
        if request.url.path == "/v1/traces":
            memory.update(json.loads(request.content))
            return httpx.Response(200, json={})
        if request.url.path.startswith("/api/v3/traces/"):
            return httpx.Response(200, json={"result": memory})
        if request.url.path == "/api/v1/query_range":
            return httpx.Response(
                200, json=json.loads((ROOT / "tests/fixtures/telltale/observability/matrix.json").read_text())
            )
        raise AssertionError(request.url.path)

    transport = httpx.MockTransport(handle)
    telemetry = OtelTelemetry(keep_spans=True)
    with telemetry.span("invoke_agent"):
        with telemetry.span("chat"):
            pass
    url = "http://127.0.0.1:4318"
    exporter = OtlpJsonExporter(url, transport=transport)
    try:
        exporter.export(telemetry.spans)
        spans = Jaeger(url, transport).wait(telemetry.spans, timeout=0)
        rows = query_range(url, "vllm:num_requests_waiting", 10, 11, transport=transport)
    finally:
        exporter.close()
    gpu = sample(None, None)
    return result(
        dict(
            otlp=len(spans) == 2,
            jaeger=any(r["parent_span_id"] for r in spans.values()),
            prometheus=[r["value"] for r in rows] == [1, 2],
            nvml=len(gpu["gaps"]) == 6 and gpu["sm_percent"] is None,
        )
    )
