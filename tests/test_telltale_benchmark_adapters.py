import json
import os
import sys

import pytest

from telltale.eval.load_gate import FIXTURES
from telltale.load import ArrivalSpec, cli, guidellm, vllm_auto_tune, vllm_bench
from telltale.locks import load_lock


def test_vllm():
    args = vllm_bench.argv(
        "http://127.0.0.1:1", "m", ArrivalSpec(1, 4, 1), dict(ttft=500, tpot=20, e2el=2000)
    )
    assert args[args.index("--goodput") + 1 :][:3] == ["ttft:500", "tpot:20", "e2el:2000"]
    raw = (FIXTURES / "load/bench.json").read_text()
    record = vllm_bench.parse(raw)
    assert record["requests"][0]["e2el_including_client_queue"] == pytest.approx(0.215)
    assert record["spec_decode_accepted_tokens"] == 4
    with pytest.raises(ValueError):
        vllm_bench.parse(raw, version="0.1")
    with pytest.raises(ValueError):
        vllm_bench.parse(json.dumps(dict(json.loads(raw), queue_times=[])))


def test_sweep():
    args = guidellm.argv("http://127.0.0.1:1")
    assert args[0] == "run" and args.count("--constraint") == 3
    assert guidellm.parse((FIXTURES / "load/guide.json").read_text())[0]["rate"] == 2
    assert (
        guidellm.parse(
            "Timings,Request Counts,Request Counts\nDuration,Successful,Errored\nSec,,\n5,20,0",
            csv_format=True,
        )[0]["rate"]
        == 4
    )


@pytest.mark.parametrize("adapter", [guidellm, vllm_bench, vllm_auto_tune])
def test_malformed(adapter):
    with pytest.raises(ValueError, match="upstream_output_invalid"):
        adapter.parse("{}")


def test_timeout_and_no_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "never pass this")
    monkeypatch.setattr(cli, "environment", lambda *a: (tmp_path / "python", tmp_path))
    script = tmp_path / "python"
    script.write_text(
        f"#!{sys.executable}\nimport os,time\nassert 'HF_TOKEN' not in os.environ\ntime.sleep(10)\n"
    )
    script.chmod(0o700)
    with pytest.raises(TimeoutError):
        guidellm.run(script, "http://127.0.0.1:1", timeout=0.25)


@pytest.mark.parametrize("package", ["vllm", "guidellm"])
def test_installed_driver(package, tmp_path):
    python = os.getenv("TELLTALE_" + package.upper() + "_PYTHON")
    if not python or not os.getenv("TELLTALE_EVAL_CACHE"):
        pytest.skip("isolated interpreter or evaluation cache missing")
    _, site = cli.environment(package, tmp_path, python)
    assert site.exists() and load_lock().document["benchmarks"]
