"""Optional M9 native track: opt-in, no import side effects, pinned sources, ABI and compiler-backed controls.

Compiler-backed cases run only with ``TELLTALE_NATIVE=1`` and a supported compiler; the HdrHistogram_c case also
needs ``TELLTALE_HDR_SOURCE`` (the lock-pinned checkout). Otherwise they skip and core coverage is unaffected.
"""

import ctypes
import http.server
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

FIXTURES = Path(__file__).parent / "fixtures" / "telltale" / "native"


def test_importing_the_package_has_no_side_effects_and_native_is_off_by_default():
    code = ("import subprocess, ctypes, sys\n"
            "calls = []\n"
            "subprocess.run = lambda *a, **k: calls.append(a)\n"
            "ctypes.CDLL = lambda *a, **k: calls.append(a)\n"
            "import telltale.native as n\n"
            "assert calls == [] and 'telltale.native.driver' not in sys.modules\n"
            "assert n.enabled({}) is False and n.enabled({'TELLTALE_NATIVE': '1'}) is True\n")
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "TELLTALE_NATIVE": "0"})


def test_disabled_cells_and_probes_are_not_run(monkeypatch, tmp_path):
    from telltale.eval.native import native_gate, native_overhead, native_probe
    from telltale.native.driver import build, toolchain

    monkeypatch.delenv("TELLTALE_NATIVE", raising=False)
    assert toolchain()["status"] == "not_run:native_disabled"
    assert build(tmp_path / "b", toolchain())["status"] == "not_run:native_disabled"
    ns = {"DRIVE_RECORDS": tmp_path / "t4", "TELLTALE_SHAPE": "wide", "TELLTALE_LOCAL": tmp_path / "local",
          "TELLTALE_RECORDS": tmp_path / "records"}
    for cell in (native_gate, native_probe, native_overhead):
        record = cell(ns)
        assert record["status"] == "not_run:native_disabled" and record["core_acceptance"] is False
    assert not (tmp_path / "records").exists()


def test_tsc_record_layout_and_pinned_hdr_source_rules(tmp_path):
    from telltale.locks import load_lock
    from telltale.native.driver import SpanRecord, tsc_status, verify_hdr_source

    assert tsc_status((FIXTURES / "cpuinfo-invariant.txt").read_text(), "x86_64") == "invariant"
    assert tsc_status((FIXTURES / "cpuinfo-plain.txt").read_text(), "x86_64") == "unsupported:tsc_not_invariant"
    assert tsc_status("", "aarch64") == "unsupported:architecture"
    assert ctypes.sizeof(SpanRecord) == 88
    assert verify_hdr_source(None)["status"] == "not_run:hdr_source_missing"
    fake = tmp_path / "hdr"
    (fake / "include" / "hdr").mkdir(parents=True)
    (fake / "src").mkdir()
    (fake / "include" / "hdr" / "hdr_histogram.h").write_text("// not the pinned header\n")
    (fake / "LICENSE.txt").write_text("not the pinned license\n")
    assert verify_hdr_source(fake)["status"] == "unsupported:hdr_source_incomplete"
    (fake / "src" / "hdr_histogram.c").write_text("int x;\n")
    assert verify_hdr_source(fake)["status"] == "unsupported:hdr_identity_mismatch"
    pins = load_lock().document["native"]
    assert pins["opentelemetry_cpp"]["semantics"] == "multiple_producers_single_consumer"
    assert pins["hdrhistogram_c"]["commit"] == "30e9ce6ef5dcdc60f9270e1ca03c0966eaaf71d0"


def test_builds_never_write_into_the_source_tree():
    from telltale.native import SOURCE_DIR
    from telltale.native.driver import build

    with pytest.raises(ValueError, match="outside the source tree"):
        build(SOURCE_DIR / "build", {"status": "ok", "compiler": "c++", "c_compiler": "cc"})


def test_python_comparison_is_unsupported_without_the_live_otel_sdk():
    from telltale.eval.native import python_batch_cost

    try:
        import opentelemetry.sdk  # noqa: F401
    except ImportError:
        assert python_batch_cost(spans=4, producers=1) == {"status": "unsupported:otel_sdk_missing"}
    else:
        assert python_batch_cost(spans=40, producers=2)["status"] == "measured"


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from telltale.native.driver import build, toolchain

    if os.environ.get("TELLTALE_NATIVE") != "1":
        pytest.skip("optional native track: set TELLTALE_NATIVE=1 with a supported compiler")
    tools = toolchain()
    if tools["status"] != "ok":
        pytest.skip(f"native toolchain {tools['status']}")
    manifest = build(tmp_path_factory.mktemp("native") / "build", tools,
                     hdr_source=os.environ.get("TELLTALE_HDR_SOURCE"))
    assert manifest["status"] == "ok", manifest["problems"]
    return manifest


def test_native_gate_conserves_drops_reads_back_and_calibrates(built):
    from telltale.native.driver import gate

    result = gate(built)
    assert result["status"] == "ok", result["checks"]
    assert result["stress"]["pushed"] + result["stress"]["dropped"] == result["stress"]["attempts"]
    assert result["clock"]["status"] == "ok" and result["core_acceptance"] is False
    if os.environ.get("TELLTALE_HDR_SOURCE"):
        assert result["hdr"]["raw_p95"] != result["hdr"]["averaged_window_p95"]
        assert result["checks"]["hdr_merge_not_averaged"]


def test_the_fixture_span_stream_round_trips_byte_for_byte(built):
    from telltale.native.driver import RingStats, SpanRecord, load_ring

    library = load_ring(Path(built["directory"]) / "libtelltale_ring.so")
    stream = json.loads((FIXTURES / "spans.json").read_text())["records"]
    sent = []
    for item in stream:
        record = SpanRecord()
        record.span_id[0] = item["index"]
        record.operation, record.start_ticks, record.end_ticks = item["operation"], item["start_ticks"], item["end_ticks"]
        for index, value in enumerate(item["values"]):
            record.values[index] = value
        sent.append(record)
    rings = library.tt_rings_create(2, 8)
    try:
        for index, record in enumerate(sent):
            assert library.tt_ring_push(rings, index % 2, ctypes.byref(record)) == 1
        out = (SpanRecord * 8)()
        drained = []
        while (count := library.tt_rings_drain(rings, out, 8)):
            drained += [bytes(ctypes.string_at(ctypes.byref(out[i]), ctypes.sizeof(SpanRecord))) for i in range(count)]
        stats = RingStats()
        library.tt_rings_stats(rings, ctypes.byref(stats))
    finally:
        library.tt_rings_destroy(rings)
    expected = sorted(bytes(ctypes.string_at(ctypes.byref(r), ctypes.sizeof(SpanRecord))) for r in sent)
    assert sorted(drained) == expected and (stats.pushed, stats.dropped, stats.drained) == (5, 0, 5)


def test_bench_reports_raw_tails_and_the_open_loop_probe_records_schedules(built, tmp_path):
    from telltale.native.driver import bench, open_loop

    result = bench(built, producers=2, per_producer=2000)
    assert result["status"] == "measured" and result["pushed"] + result["dropped"] == 4000
    assert result["ns_per_span"]["p99"] >= result["ns_per_span"]["p50"]

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            assert self.headers["Authorization"] == "Bearer local-test"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *args):
            return None

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        probe = open_loop(built, server.server_address[1], "/v1/chat/completions", b"{}", [0, 20_000_000, 40_000_000],
                          auth="local-test", work=tmp_path / "open-loop")
    finally:
        server.shutdown()
    assert probe["status"] == "measured" and [row["status"] for row in probe["rows"]] == [200, 200, 200]
    assert [row["scheduled_ns"] for row in probe["rows"]] == [0, 20_000_000, 40_000_000]
    assert all(row["sent_ns"] >= row["scheduled_ns"] for row in probe["rows"])
    assert probe["io_uring"] == "unsupported:not_implemented"


def test_enabled_cells_record_the_gate_probe_and_overhead(built, tmp_path, monkeypatch):
    from telltale.eval.native import native_gate, native_overhead, native_probe

    ns = {"DRIVE_RECORDS": tmp_path / "t4", "TELLTALE_SHAPE": "wide", "TELLTALE_LOCAL": tmp_path / "local",
          "TELLTALE_RECORDS": tmp_path / "records", "TELLTALE_PLAN": SimpleNamespace(episode_workers=2)}
    ns["TELLTALE_NATIVE_GATE"] = native_gate(ns)
    assert ns["TELLTALE_NATIVE_GATE"]["status"] == "ok"
    again = native_gate(ns)
    assert again["build"]["directory"] == ns["TELLTALE_NATIVE_GATE"]["build"]["directory"]
    ns["TELLTALE_NATIVE_PROBE"] = native_probe(ns)
    overhead = native_overhead(ns)
    assert overhead["agent_p99_impact"] == "not_run:native_telemetry_not_integrated" and overhead["target_met"] is None
    records = tmp_path / "records" / "tt5-native-t4-wide"
    assert sorted(path.name for path in records.iterdir()) == ["gate.json", "overhead.json", "probe.json"]
