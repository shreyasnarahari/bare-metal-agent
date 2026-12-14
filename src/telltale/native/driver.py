"""Isolated build, ABI probe, read-back gate and microbenchmarks for the optional native track.

``toolchain`` is the explicit compiler/platform probe (only with ``TELLTALE_NATIVE=1``). ``build`` compiles into a new
directory outside the source tree with fixed flags and records every source and output digest; HdrHistogram_c is
compiled only from a checkout whose header and license digests equal the lock's pins. ``load_ring`` refuses an ABI
or record-size mismatch. ``gate`` checks concurrent conservation and drop counters, a non-blocking full ring, exact
byte read-back, clock calibration against the monotonic/wall contract and, when built, histogram merge against raw
samples (never averaged window percentiles). Every failure is a status, never an exception that disables Python
telemetry.
"""

from __future__ import annotations

import ctypes
import math
import os
import platform
import re
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from . import NATIVE_VERSION, SOURCE_DIR, SOURCES, enabled

FLAGS = ("-O2", "-std=c++17", "-fPIC", "-pthread", "-Wall", "-Wextra")
C_FLAGS = ("-O2", "-std=gnu11", "-fPIC")
MINIMUM = {"gcc": 11, "clang": 14}
MAX_SKEW_NS = 5_000_000
STDERR_TAIL = 2000


class NativeUnavailable(RuntimeError):
    def __init__(self, status: str) -> None:
        super().__init__(status)
        self.status = status


class SpanRecord(ctypes.Structure):
    _fields_ = [("trace_id", ctypes.c_uint8 * 16), ("span_id", ctypes.c_uint8 * 8),
                ("parent_span_id", ctypes.c_uint8 * 8), ("start_ticks", ctypes.c_uint64),
                ("end_ticks", ctypes.c_uint64), ("operation", ctypes.c_uint32), ("status", ctypes.c_uint32),
                ("values", ctypes.c_int64 * 4)]


class RingStats(ctypes.Structure):
    _fields_ = [(name, ctypes.c_uint64) for name in ("pushed", "dropped", "drained", "capacity", "producers")]


class ClockSample(ctypes.Structure):
    _fields_ = [("ticks", ctypes.c_uint64), ("monotonic_raw_ns", ctypes.c_int64), ("wall_ns", ctypes.c_int64),
                ("source", ctypes.c_int32)]


def _sha256(path: Path) -> str:
    from ..processes import digest

    return digest(path)


def tsc_status(cpuinfo: str | None = None, machine: str | None = None) -> str:
    if (machine or platform.machine()) not in ("x86_64", "AMD64"):
        return "unsupported:architecture"
    if cpuinfo is None:
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "unsupported:cpuinfo"
    flags = next((line.split(":", 1)[1].split() for line in cpuinfo.splitlines() if line.startswith("flags")), [])
    return "invariant" if {"constant_tsc", "nonstop_tsc", "rdtscp"} <= set(flags) else "unsupported:tsc_not_invariant"


def toolchain(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The explicit compiler and platform probe; ``ok`` only for a supported Linux toolchain."""
    environ = os.environ if environ is None else environ
    if not enabled(environ):
        return {"status": "not_run:native_disabled"}
    if platform.system() != "Linux":
        return {"status": "unsupported:platform", "system": platform.system()}
    missing = [name for name in SOURCES if not (SOURCE_DIR / name).is_file()]
    if missing:
        return {"status": "unsupported:native_sources_missing", "missing": missing}
    cxx = environ.get("CXX") or shutil.which("g++") or shutil.which("c++")
    cc = environ.get("CC") or shutil.which("gcc") or shutil.which("cc")
    if not cxx or not cc:
        return {"status": "unsupported:compiler_missing"}
    try:
        version = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=30,
                                 check=True).stdout.splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return {"status": "unsupported:compiler_probe_failed", "compiler": cxx}
    family = "clang" if "clang" in version.lower() else "gcc"
    found = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", version)
    major = int(found.group(1)) if found else 0
    if major < MINIMUM[family]:
        return {"status": "unsupported:compiler_version", "compiler": cxx, "version": version}
    return {"status": "ok", "compiler": cxx, "c_compiler": cc, "family": family, "major": major, "version": version,
            "machine": platform.machine(), "tsc": tsc_status()}


def verify_hdr_source(path: str | Path | None, lock: Any = None) -> dict[str, Any]:
    """The HdrHistogram_c checkout must match the lock's header and license pins exactly."""
    if not path:
        return {"status": "not_run:hdr_source_missing"}
    from ..locks import load_lock

    pins = (lock or load_lock()).document["native"]["hdrhistogram_c"]
    root = Path(path)
    header, license_file = root / pins["header_path"], root / pins["license_path"]
    if not header.is_file() or not license_file.is_file() or not (root / "src" / "hdr_histogram.c").is_file():
        return {"status": "unsupported:hdr_source_incomplete"}
    if _sha256(header) != pins["header_sha256"] or _sha256(license_file) != pins["license_sha256"]:
        return {"status": "unsupported:hdr_identity_mismatch"}
    return {"status": "verified", "commit": pins["commit"], "version": pins["version"], "licenses": pins["licenses"]}


def _compile(command: Sequence[str], name: str) -> str | None:
    try:
        result = subprocess.run(list(command), capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unsupported:build_failed:{name}:{type(exc).__name__}"
    return None if result.returncode == 0 else f"unsupported:build_failed:{name}:{result.stderr[-STDERR_TAIL:]}"


def build(out: str | Path, tools: Mapping[str, Any], *, hdr_source: str | Path | None = None) -> dict[str, Any]:
    """Compile into a new directory outside the source tree; every source and output is digested."""
    if tools.get("status") != "ok":
        return {"status": tools.get("status", "not_run:toolchain"), "toolchain": dict(tools)}
    out = Path(out).resolve()
    if out.is_relative_to(SOURCE_DIR) or (out.exists() and any(out.iterdir())):
        raise ValueError("a native build goes into a new directory outside the source tree")
    out.mkdir(parents=True, exist_ok=True)
    cxx, cc = tools["compiler"], tools["c_compiler"]
    outputs: dict[str, str] = {}
    problems = []
    steps = {"ring": [cxx, *FLAGS, "-shared", "-o", str(out / "libtelltale_ring.so"), str(SOURCE_DIR / "ring.cpp")],
             "open_loop": [cxx, *FLAGS, "-o", str(out / "telltale_open_loop"), str(SOURCE_DIR / "open_loop.cpp")]}
    hdr = verify_hdr_source(hdr_source)
    if hdr["status"] == "verified":
        root = Path(hdr_source)
        includes = ["-I", str(root / "include"), "-I", str(root / "src")]
        obj = out / "hdr_histogram.o"
        problem = _compile([cc, *C_FLAGS, *includes, "-c", str(root / "src" / "hdr_histogram.c"), "-o", str(obj)],
                           "hdr_histogram")
        if problem:
            problems.append(problem)
        else:
            steps["hdr"] = [cxx, *FLAGS, "-shared", *includes, "-o", str(out / "libtelltale_hdr.so"),
                            str(SOURCE_DIR / "hdr.cpp"), str(obj), "-lm"]
    for name, command in steps.items():
        problem = _compile(command, name)
        if problem:
            problems.append(problem)
    for path in sorted(out.iterdir()):
        if path.suffix in (".so", "") and path.is_file():
            outputs[path.name] = _sha256(path)
    ring_ok = "libtelltale_ring.so" in outputs
    return {"version": NATIVE_VERSION, "status": "ok" if ring_ok else (problems[0] if problems else "failed"),
            "toolchain": dict(tools), "flags": list(FLAGS), "c_flags": list(C_FLAGS), "directory": str(out),
            "sources": {name: _sha256(SOURCE_DIR / name) for name in SOURCES}, "outputs": outputs, "hdr": hdr,
            "problems": problems}


def load_ring(path: str | Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    library.tt_abi_version.restype = ctypes.c_int
    library.tt_record_size.restype = ctypes.c_size_t
    if library.tt_abi_version() != 1 or library.tt_record_size() != ctypes.sizeof(SpanRecord):
        raise NativeUnavailable("unsupported:abi_mismatch")
    library.tt_rings_create.restype = ctypes.c_void_p
    library.tt_rings_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    library.tt_rings_destroy.argtypes = [ctypes.c_void_p]
    library.tt_ring_push.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(SpanRecord)]
    library.tt_rings_drain.restype = ctypes.c_size_t
    library.tt_rings_drain.argtypes = [ctypes.c_void_p, ctypes.POINTER(SpanRecord), ctypes.c_size_t]
    library.tt_rings_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(RingStats)]
    library.tt_clock_sample_now.argtypes = [ctypes.c_int, ctypes.POINTER(ClockSample)]
    library.tt_stress.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(RingStats),
                                  ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
    library.tt_bench.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64),
                                 ctypes.c_size_t, ctypes.POINTER(RingStats)]
    return library


def load_hdr(path: str | Path) -> ctypes.CDLL:
    library = ctypes.CDLL(str(path))
    if library.tt_hdr_abi_version() != 1:
        raise NativeUnavailable("unsupported:abi_mismatch")
    library.tt_hdr_create.restype = ctypes.c_void_p
    library.tt_hdr_create.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    library.tt_hdr_destroy.argtypes = [ctypes.c_void_p]
    library.tt_hdr_record.argtypes = [ctypes.c_void_p, ctypes.c_int64]
    library.tt_hdr_merge.restype = ctypes.c_int64
    library.tt_hdr_merge.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    library.tt_hdr_value_at.restype = ctypes.c_int64
    library.tt_hdr_value_at.argtypes = [ctypes.c_void_p, ctypes.c_double]
    library.tt_hdr_count.restype = ctypes.c_int64
    library.tt_hdr_count.argtypes = [ctypes.c_void_p]
    library.tt_hdr_equivalent.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64]
    return library


def record(index: int, *, operation: int = 1) -> SpanRecord:
    item = SpanRecord()
    item.trace_id[0] = index & 0xFF
    item.span_id[0] = (index >> 8) & 0xFF
    item.start_ticks, item.end_ticks, item.operation, item.status = index, index + 5, operation, 0
    item.values[0] = index + 1
    return item


def calibrate(library: ctypes.CDLL, tsc: str, *, interval_s: float = 0.05) -> dict[str, Any]:
    """Ticks per nanosecond from two samples, validated on a third against the monotonic/wall contract."""
    use_tsc = 1 if tsc == "invariant" else 0
    samples = []
    for _ in range(3):
        sample = ClockSample()
        if library.tt_clock_sample_now(use_tsc, ctypes.byref(sample)) < 0:
            return {"status": "unsupported:architecture", "source": None}
        samples.append(sample)
        time.sleep(interval_s)
    a, b, c = samples
    span_ns = b.monotonic_raw_ns - a.monotonic_raw_ns
    if span_ns <= 0 or b.ticks <= a.ticks:
        return {"status": "insufficient_evidence:clock", "source": a.source}
    rate = (b.ticks - a.ticks) / span_ns
    predicted = a.monotonic_raw_ns + (c.ticks - a.ticks) / rate
    error_ns = abs(predicted - c.monotonic_raw_ns)
    offsets = [s.wall_ns - s.monotonic_raw_ns for s in samples]
    skew = max(offsets) - min(offsets)
    ok = error_ns <= max(50_000, 0.005 * (c.monotonic_raw_ns - a.monotonic_raw_ns)) and skew <= MAX_SKEW_NS
    return {"status": "ok" if ok else "insufficient_evidence:clock_mismatch",
            "source": "rdtscp" if a.source == 1 else "clock_monotonic_raw", "ticks_per_ns": rate,
            "prediction_error_ns": error_ns, "wall_monotonic_skew_ns": skew, "tsc": tsc}


def _nearest(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def hdr_merge_check(library: ctypes.CDLL) -> dict[str, Any]:
    windows = [[1000] * 90 + [50_000] * 10, [1000] * 100]
    histograms = [library.tt_hdr_create(1, 10_000_000_000, 3) for _ in windows]
    merged = library.tt_hdr_create(1, 10_000_000_000, 3)
    try:
        for histogram, values in zip(histograms, windows):
            for value in values:
                library.tt_hdr_record(histogram, value)
            library.tt_hdr_merge(merged, histogram)
        raw = _nearest(windows[0] + windows[1], 0.95)
        averaged = (_nearest(windows[0], 0.95) + _nearest(windows[1], 0.95)) / 2
        value = library.tt_hdr_value_at(merged, 95.0)
        ok = library.tt_hdr_count(merged) == 200 and library.tt_hdr_equivalent(merged, value, int(raw)) \
            and raw != averaged
        return {"status": "ok" if ok else "failed", "merged_p95": value, "raw_p95": raw, "averaged_window_p95": averaged,
                "note": "window percentiles are never averaged; merged raw histograms keep bounded relative error"}
    finally:
        for histogram in (*histograms, merged):
            library.tt_hdr_destroy(histogram)


def gate(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Native conservation, drop, read-back, calibration and histogram checks (module docstring)."""
    if manifest.get("status") != "ok":
        return {"version": NATIVE_VERSION, "status": manifest.get("status", "not_run"), "checks": {}}
    directory = Path(manifest["directory"])
    try:
        library = load_ring(directory / "libtelltale_ring.so")
    except (OSError, NativeUnavailable) as exc:
        return {"version": NATIVE_VERSION, "status": getattr(exc, "status", "unsupported:abi_mismatch"),
                "checks": {}}
    checks: dict[str, Any] = {}
    stress, pushed, drained = RingStats(), ctypes.c_uint64(), ctypes.c_uint64()
    conserved = library.tt_stress(4, 20_000, 1024, ctypes.byref(stress), ctypes.byref(pushed), ctypes.byref(drained))
    checks["concurrent_conservation"] = conserved == 1 and pushed.value == drained.value and \
        stress.pushed + stress.dropped == 80_000 and stress.pushed == stress.drained
    stats = RingStats()
    rings = library.tt_rings_create(1, 4)
    try:
        sent = [record(index) for index in range(6)]
        results = [library.tt_ring_push(rings, 0, ctypes.byref(item)) for item in sent]
        out = (SpanRecord * 8)()
        count = library.tt_rings_drain(rings, out, 8)
        library.tt_rings_stats(rings, ctypes.byref(stats))
        checks["full_ring_drops_without_blocking"] = results == [1, 1, 1, 1, 0, 0] and stats.dropped == 2
        checks["exact_read_back"] = count == 4 and all(
            ctypes.string_at(ctypes.byref(out[i]), ctypes.sizeof(SpanRecord)) ==
            ctypes.string_at(ctypes.byref(sent[i]), ctypes.sizeof(SpanRecord)) for i in range(4))
        checks["counters"] = stats.pushed == 4 and stats.drained == 4 and stats.capacity == 4
        checks["bad_producer_refused"] = library.tt_ring_push(rings, 5, ctypes.byref(sent[0])) == -1
    finally:
        library.tt_rings_destroy(rings)
    checks["invalid_capacity_refused"] = library.tt_rings_create(1, 3) is None
    clock = calibrate(library, manifest["toolchain"].get("tsc", "unsupported:architecture"))
    checks["clock_calibration"] = clock["status"] == "ok"
    hdr = {"status": "not_run:hdr_not_built"}
    if "libtelltale_hdr.so" in manifest.get("outputs", {}):
        try:
            hdr = hdr_merge_check(load_hdr(directory / "libtelltale_hdr.so"))
            checks["hdr_merge_not_averaged"] = hdr["status"] == "ok"
        except (OSError, NativeUnavailable) as exc:
            hdr = {"status": getattr(exc, "status", "unsupported:abi_mismatch")}
            checks["hdr_merge_not_averaged"] = False
    passed = all(bool(value) for value in checks.values())
    return {"version": NATIVE_VERSION, "status": "ok" if passed else "failed", "checks": checks,
            "stress": {"producers": 4, "attempts": 80_000, "pushed": stress.pushed, "dropped": stress.dropped,
                       "drained": stress.drained}, "clock": clock, "hdr": hdr,
            "evidence": "native_control", "core_acceptance": False}


def bench(manifest: Mapping[str, Any], *, producers: int = 4, per_producer: int = 50_000,
          capacity: int = 4096) -> dict[str, Any]:
    """Per-push latency under concurrent producers and a live drainer (raw samples, no averaged percentiles)."""
    library = load_ring(Path(manifest["directory"]) / "libtelltale_ring.so")
    slots = producers * per_producer
    latencies = (ctypes.c_uint64 * slots)()
    stats = RingStats()
    ok = library.tt_bench(producers, per_producer, capacity, latencies, slots, ctypes.byref(stats))
    values = list(latencies)
    return {"status": "measured" if ok == 1 else "failed", "producers": producers, "spans": slots,
            "pushed": stats.pushed, "dropped": stats.dropped,
            "ns_per_span": {"p50": _nearest(values, 0.5), "p99": _nearest(values, 0.99),
                            "p999": _nearest(values, 0.999), "max": max(values)},
            "note": "includes two CLOCK_MONOTONIC_RAW reads per push; a microbenchmark, never an agent result"}


def open_loop(manifest: Mapping[str, Any], port: int, path: str, body: bytes, offsets_ns: Sequence[int], *,
              timeout_ms: int = 10_000, auth: str | None = None, work: str | Path) -> dict[str, Any]:
    """Run the optional epoll open-loop probe against a loopback endpoint and parse its CSV."""
    binary = Path(manifest["directory"]) / "telltale_open_loop"
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "body.json").write_bytes(body)
    (work / "schedule.txt").write_text("\n".join(str(int(v)) for v in offsets_ns) + "\n", encoding="utf-8")
    environ = {"PATH": os.environ.get("PATH", "")}
    if auth:
        environ["TELLTALE_OPEN_LOOP_AUTH"] = auth
    result = subprocess.run([str(binary), "--port", str(port), "--path", path, "--body", str(work / "body.json"),
                             "--schedule", str(work / "schedule.txt"), "--timeout-ms", str(timeout_ms)],
                            capture_output=True, text=True, timeout=timeout_ms / 1000 + 60, env=environ)
    if result.returncode != 0:
        return {"status": "failed", "stderr": result.stderr[-STDERR_TAIL:]}
    lines = result.stdout.strip().splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, map(int, line.split(",")))) for line in lines[1:]]
    return {"status": "measured", "rows": rows, "io_uring": "unsupported:not_implemented",
            "scheduled_vs_sent_ns": [row["sent_ns"] - row["scheduled_ns"] for row in rows if row["sent_ns"] >= 0]}


__all__ = ["ClockSample", "FLAGS", "NativeUnavailable", "RingStats", "SpanRecord", "bench", "build", "calibrate",
           "gate", "load_hdr", "load_ring", "open_loop", "record", "toolchain", "tsc_status", "verify_hdr_source"]
