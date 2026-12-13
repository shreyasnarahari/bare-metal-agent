import os
from pathlib import Path

import pytest

from telltale import collector
from telltale.backends import Backends, provision
from telltale.eval.observability_gate import backend_gate
from telltale.locks import load_lock
from telltale.processes import ServiceSpec, digest


def test_config_and_control():
    assert backend_gate()["passed"]
    cfg = collector.collector(13133, 4317, 4318, 14317)
    assert list(cfg["processors"]) == ["transform", "tail_sampling", "batch"]
    assert cfg["processors"]["tail_sampling"]["policies"][-1]["probabilistic"]["sampling_percentage"] == 10
    assert cfg["exporters"]["otlp_grpc"]["sending_queue"]["queue_size"] == 128
    with pytest.raises(ValueError):
        collector.prometheus({"remote": "example.org"})


def test_refuse_archive_executable_and_secret(tmp_path):
    assets = load_lock().document["observability"]["assets"]
    asset = assets["jaeger"]
    (tmp_path / Path(asset["url"]).name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="archive"):
        provision(tmp_path, "jaeger", asset)
    binary = tmp_path / "jaeger"
    binary.write_bytes(b"wrong binary")
    with pytest.raises(ValueError, match="executable"):
        provision(tmp_path, "jaeger", asset)
    with pytest.raises(ValueError, match="unsafe"):
        ServiceSpec("bad", binary, digest(binary), ("--api-key",), (12345,), "/", "ok", tmp_path).verify()


def test_locked_processes(tmp_path):
    directory = os.getenv("TELLTALE_BIN_DIR")
    if not directory:
        pytest.skip("TELLTALE_BIN_DIR unset")
    (tmp_path / "bin").symlink_to(directory)
    import time
    from types import SimpleNamespace

    from telltale.nvml import Sampler
    from telltale.prometheus import query_range

    sampler = Sampler(SimpleNamespace(nvmlDeviceGetUtilizationRates=lambda device: SimpleNamespace(gpu=42)), 0)
    stack = Backends(tmp_path, {"nvml": sampler.start()})
    try:
        stack.start()
        assert len(stack.probe()) == 2
        now = time.time()
        rows = query_range(stack.url("metrics"), "telltale_gpu_sm_percent", now - 5, now)
        assert rows and all(row["value"] == 42 for row in rows)
        assert len(stack.supervisor.running) == 3
    finally:
        stack.stop()
        sampler.stop()
    assert not stack.supervisor.running


def test_jaeger_instant_requires_exact_start_and_at_most_one_extra_nanosecond(monkeypatch):
    from telltale.jaeger import Jaeger

    adapter = Jaeger("http://127.0.0.1:16686")
    record = dict(trace_id="1" * 32, span_id="2" * 16, start_wall_ns=7, end_wall_ns=7)
    observed = dict(start_wall_ns=7, end_wall_ns=8)
    monkeypatch.setattr(adapter, "fetch", lambda trace_id: {record["span_id"]: observed})
    assert adapter.wait([record])[record["span_id"]]["end_wall_ns"] == 8
    assert record["end_wall_ns"] == 7
    observed["end_wall_ns"] = 9
    with pytest.raises(ValueError, match="end_wall_ns"):
        adapter.wait([record])


def test_nvml_isolated_import_without_driver(tmp_path):
    from telltale.eval.live import load_nvml

    (tmp_path / "pynvml.py").write_text("import sys\nregistered = sys.modules[__name__]\n")
    api = load_nvml(tmp_path)
    assert api.registered is api
