"""The optional native cells and the Python ``BatchSpanProcessor`` comparison (M9; never core acceptance).

Every cell is ``not_run:native_disabled`` unless ``TELLTALE_NATIVE=1``. The gate probes the toolchain, builds into a
new local directory keyed by the source and toolchain digests, and runs the conservation, drop, read-back,
calibration and histogram checks. The probe and overhead cells compare per-span cost and tails of the native rings
with the OpenTelemetry SDK's ``BatchSpanProcessor`` (from the explicit live environment; absent here it is
``unsupported:otel_sdk_missing``) at the same producer count. Agent-level p99 impact is ``not_run`` because the native
rings are not wired into agent telemetry; lower cost and no added p99 tail are targets, never outcomes. A skip or
failure leaves Python telemetry enabled and never weakens core coverage.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from plumbline.runner import write_json_durably
from toolsmith.evaluation.models import canonical_hash

from ..native import SOURCE_DIR, SOURCES, enabled

TARGETS = {"native_cost_below_python": "target", "no_added_p99_tail": "target"}


def _nearest(values: list[int], q: float) -> int | None:
    import math

    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def python_batch_cost(*, spans: int = 20_000, producers: int = 4) -> dict[str, Any]:
    """Per-span start/end cost through the OTel SDK BatchSpanProcessor with a no-op exporter (raw samples)."""
    try:
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
    except ImportError:
        return {"status": "unsupported:otel_sdk_missing"}

    class NullExporter(SpanExporter):
        def export(self, items):
            return SpanExportResult.SUCCESS

        def shutdown(self):
            return None

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(NullExporter(), max_queue_size=4096, max_export_batch_size=512))
    tracer = provider.get_tracer("telltale.native.compare")
    latencies: list[list[int]] = [[] for _ in range(producers)]

    def work(index):
        for _ in range(spans // producers):
            started = time.perf_counter_ns()
            tracer.start_span("chat").end()
            latencies[index].append(time.perf_counter_ns() - started)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(producers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    provider.shutdown()
    values = [value for items in latencies for value in items]
    return {"status": "measured", "producers": producers, "spans": len(values),
            "ns_per_span": {"p50": _nearest(values, 0.5), "p99": _nearest(values, 0.99),
                            "p999": _nearest(values, 0.999), "max": max(values)}}


def _paths(ns: Mapping[str, Any]) -> tuple[Path, Path]:
    affinity = "" if ns.get("TELLTALE_AFFINITY", "pinned") == "pinned" else "-wc"
    suffix = f"{ns['DRIVE_RECORDS'].name}-{ns['TELLTALE_SHAPE']}{affinity}"
    return Path(ns["TELLTALE_LOCAL"]) / "native", Path(ns["TELLTALE_RECORDS"]) / f"tt5-native-{suffix}"


def _write(target: Path, record: dict[str, Any]) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    write_json_durably(target, record)
    return record


def native_gate(ns: Mapping[str, Any]) -> dict[str, Any]:
    from ..native.driver import build, gate, toolchain
    from ..processes import digest

    base = {"version": 1, "core_acceptance": False, "evidence_class": "native_control"}
    if not enabled():
        return dict(base, status="not_run:native_disabled")
    local, drive = _paths(ns)
    tools = toolchain()
    if tools["status"] != "ok":
        return _write(drive / "gate.json", dict(base, status=tools["status"], toolchain=tools))
    key = canonical_hash({"sources": {name: digest(SOURCE_DIR / name) for name in SOURCES}, "toolchain": tools,
                          "hdr": os.getenv("TELLTALE_HDR_SOURCE")})
    directory = local / f"build-{key[:16]}"
    manifest_path = directory / "build.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
    if manifest is None or any(digest(directory / name) != sha for name, sha in manifest["outputs"].items()):
        if directory.exists():
            directory = local / f"build-{key[:16]}-{int(time.time())}"
        manifest = build(directory, tools, hdr_source=os.getenv("TELLTALE_HDR_SOURCE"))
        if manifest.get("directory"):
            write_json_durably(Path(manifest["directory"]) / "build.json", manifest)
    result = gate(manifest)
    return _write(drive / "gate.json", dict(base, status=result["status"], build=manifest, gate=result))


def native_probe(ns: Mapping[str, Any]) -> dict[str, Any]:
    from ..native.driver import bench

    base = {"version": 1, "core_acceptance": False, "evidence_class": "native_microbenchmark"}
    gate = ns.get("TELLTALE_NATIVE_GATE") or {}
    if not enabled():
        return dict(base, status="not_run:native_disabled")
    if gate.get("status") != "ok":
        return dict(base, status="not_run:native_gate_" + str(gate.get("status", "missing")).split(":")[0])
    _, drive = _paths(ns)
    native = bench(gate["build"], producers=1, per_producer=50_000)
    python = python_batch_cost(spans=50_000, producers=1)
    return _write(drive / "probe.json", dict(base, status="measured", native=native, python=python,
                                             targets=TARGETS, target_met=None))


def native_overhead(ns: Mapping[str, Any]) -> dict[str, Any]:
    from ..native.driver import bench

    base = {"version": 1, "core_acceptance": False, "evidence_class": "native_microbenchmark"}
    probe = ns.get("TELLTALE_NATIVE_PROBE") or {}
    if not enabled():
        return dict(base, status="not_run:native_disabled")
    if probe.get("status") != "measured":
        return dict(base, status="not_run:native_probe")
    _, drive = _paths(ns)
    plan = ns.get("TELLTALE_PLAN")
    producers = max(1, int(getattr(plan, "episode_workers", 4) or 4))
    native = bench(ns["TELLTALE_NATIVE_GATE"]["build"], producers=producers, per_producer=25_000)
    python = python_batch_cost(spans=25_000 * producers, producers=producers)
    return _write(drive / "overhead.json", dict(
        base, status="measured", producers=producers, native=native, python=python,
        agent_p99_impact="not_run:native_telemetry_not_integrated", targets=TARGETS, target_met=None,
        note="microbenchmarks at the frozen worker count; never an agent tail or throughput result"))


__all__ = ["native_gate", "native_overhead", "native_probe", "python_batch_cost"]
