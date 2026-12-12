"""Export: exact converter argv, isolated secret-free drivers, every row through the real orchestration on fake
converters, forbidden quantized merge, torn/partial/resumed artifacts, changed identities, and the real driver
script on CPU. Environment-gated checks verify the pinned llama.cpp converters when they are provided."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from whetstone.artifacts import LLAMA_CPP_PIN, MANIFEST, ArtifactError, export_name, verify_artifact
from whetstone.eval.drivers import converter_argv, driver_argv, driver_environment, driver_path, quantize_argv
from whetstone.eval.export_gate import (FAKE_SECRET, FakeConverters, base_model, toolchain, training_run,
                                        write_adapter)
from whetstone.export import Exporter, rows_for, run_export, toolchain_from_env
from whetstone.training.config import digest

ROWS = ("lora-q4km", "merged-q4km", "merged-q8_0", "vllm-peft")


def test_converter_and_quantize_argv_are_exact():
    assert converter_argv("lora_dry_run", script="/c/convert_lora_to_gguf.py", base="/hf", peft="/p", out="/o.gguf") == [
        "/c/convert_lora_to_gguf.py", "--base", "/hf", "--outtype", "f16", "--outfile", "/o.gguf", "--dry-run", "/p"]
    assert converter_argv("hf", script="/c/convert_hf_to_gguf.py", merged="/m", out="/m.gguf") == [
        "/c/convert_hf_to_gguf.py", "/m", "--outtype", "bf16", "--outfile", "/m.gguf"]
    assert quantize_argv("/b/llama-quantize", "/in", "/out", "Q8_0") == ["/b/llama-quantize", "/in", "/out", "Q8_0"]
    with pytest.raises(ValueError):
        quantize_argv("/b/q", "/in", "/out", "Q2_K")
    with pytest.raises(ValueError):
        converter_argv("merge", script="/c", out="/o")
    assert driver_argv("/py", "/r.json") == ["/py", "-s", "-P", str(driver_path()), "/r.json"]


def test_driver_environment_is_offline_cpu_only_and_secret_free():
    env = driver_environment(home="/h", threads=3)
    assert env["HF_HUB_OFFLINE"] == "1" and env["CUDA_VISIBLE_DEVICES"] == "" and env["OMP_NUM_THREADS"] == "3"
    assert "PYTHONPATH" not in env
    for name in ("HF_TOKEN", "LOCAL_KEY", "VLLM_API_KEY", "MY_SECRET"):
        with pytest.raises(ValueError):
            driver_environment(home="/h", threads=1, extra={name: "x"})


@pytest.fixture
def fixture(tmp_path):
    local, records = tmp_path / "local", tmp_path / "drive"
    model_dir, pin = base_model(tmp_path / "hf")
    run = training_run(local, write_adapter(tmp_path / "adapter"), gpu="t4")
    tools, gguf_pins = toolchain(tmp_path, model_dir, pin)
    converters = FakeConverters(model_dir)

    def exporter(**changes):
        options = dict(local=local, records=records, gpu="t4", tools=tools, source_pin=pin, gguf_pins=gguf_pins,
                       runner=converters)
        options.update(changes)
        return Exporter(run, **options)

    return {"local": local, "records": records, "run": run, "tools": tools, "pin": pin, "gguf": gguf_pins,
            "converters": converters, "exporter": exporter, "tmp": tmp_path}


def test_every_row_exports_from_its_own_path_with_one_full_precision_merge(fixture):
    result = fixture["exporter"]().run(ROWS)
    assert result["status"] == "exported" and set(result["rows"]) == {"peft", *ROWS}
    steps = [step for step, _ in fixture["converters"].calls]
    assert steps.count("merge") == 1 and steps.count("lora_dry_run") == 1 and steps.count("hf_dry_run") == 1
    assert [q for step, q in fixture["converters"].calls if step == "quantize"] == ["Q4_K_M", "Q8_0"]
    local = fixture["local"]
    manifests = {row: verify_artifact(local / export_name("smoke-qlora", row, "t4")) for row in ("peft", *ROWS)}
    assert set(manifests["peft"]["files"]) == {"adapter_config.json", "adapter_model.safetensors"}
    assert manifests["peft"]["semantic"]["conversion"]["rewritten"] is False
    lora = manifests["lora-q4km"]
    assert lora["semantic"]["base"]["gguf"]["quantization"] == "Q4_K_M" and lora["semantic"]["conversion"]["outtype"] == "f16"
    assert lora["derived_from"]["artifact_id"] == manifests["peft"]["artifact_id"]
    assert {"adapter.f16.gguf", "logs/lora_dry_run.log", "logs/lora.log"} <= set(lora["files"])
    for row, quant in (("merged-q4km", "Q4_K_M"), ("merged-q8_0", "Q8_0")):
        merged = manifests[row]
        conversion = merged["semantic"]["conversion"]
        assert conversion["merge_dtype"] == "bf16" and conversion["quantization"] == quant
        assert conversion["arithmetic"] == f"qlora_adapter_merged_into_bf16_then_{quant}"
        assert merged["intermediate"]["bf16_gguf_facts"]["file_type"] == 32 and f"model.{quant}.gguf" in merged["files"]
    assert manifests["merged-q4km"]["intermediate"] == manifests["merged-q8_0"]["intermediate"]
    vllm = manifests["vllm-peft"]
    assert {"chat_template.jinja", "adapter_config.json", "adapter_model.safetensors"} == set(vllm["files"])
    assert vllm["semantic"]["conversion"]["runtime_lora_updating"] is False and vllm["serving"]["engine"] == "vllm"
    assert len({m["artifact_id"] for m in manifests.values()}) == 5
    for manifest in manifests.values():
        text = json.dumps(manifest)
        assert str(fixture["tmp"]) not in text and FAKE_SECRET not in text
        assert (fixture["records"] / export_name("smoke-qlora", manifest["semantic"]["row"], "t4") / MANIFEST).is_file()
    assert not list(local.glob("ws5-scratch-*")) and not list(local.glob(".*partial"))


def test_a_quantized_merge_is_refused_and_recorded_without_blocking_other_rows(fixture):
    converters = fixture["converters"]
    original = converters.__call__

    class Refusing(FakeConverters):
        def __call__(self, argv, *, log, env, cwd):
            if argv[-1].endswith("merge.request.json"):
                request = json.loads(Path(argv[-1]).read_text())
                Path(request["result"]).write_text(json.dumps({"status": "merge_into_quantized_refused"}))
                return 2
            return original(argv, log=log, env=env, cwd=cwd)

    result = fixture["exporter"](runner=Refusing(fixture["pin"])).run(ROWS)
    assert result["status"] == "blocked"
    assert result["rows"]["merged-q4km"]["status"] == "merge_into_quantized_refused"
    assert result["rows"]["lora-q4km"]["status"] == result["rows"]["vllm-peft"]["status"] == "exported"
    local = fixture["local"]
    assert not (local / export_name("smoke-qlora", "merged-q4km", "t4")).exists()
    failure = json.loads((local / f"{export_name('smoke-qlora', 'merged-q4km', 't4')}.failure.json").read_text())
    assert failure["code"] == "merge_into_quantized_refused" and failure["commands"]
    assert (fixture["records"] / f"{export_name('smoke-qlora', 'merged-q4km', 't4')}.failure.json").is_file()


def test_a_converter_that_is_not_the_pinned_script_blocks_before_any_conversion(fixture):
    script = fixture["tools"].llama_cpp / "convert_lora_to_gguf.py"
    script.write_text("# edited converter\n")
    result = fixture["exporter"]().run(ROWS)
    assert result["failure"]["code"] == "unsupported:converter" and fixture["converters"].calls == []


def test_a_changed_base_file_or_missing_gguf_is_refused(fixture):
    (fixture["tools"].model_dir / "tokenizer.json").write_text('{"edited": true}')
    assert fixture["exporter"]().run(ROWS)["failure"]["code"] == "adapter_identity_mismatch"


def test_a_dry_run_that_writes_output_is_a_conversion_failure(fixture):
    converters = fixture["converters"]
    original = converters.__call__

    class Writing(FakeConverters):
        def __call__(self, argv, *, log, env, cwd):
            code = original(argv, log=log, env=env, cwd=cwd)
            if argv[-1].endswith("lora_dry_run.request.json"):
                request = json.loads(Path(argv[-1]).read_text())
                Path(request["argv"][request["argv"].index("--outfile") + 1]).write_bytes(b"GGUF")
            return code

    result = fixture["exporter"](runner=Writing(fixture["pin"])).run(("lora-q4km",))
    assert result["rows"]["lora-q4km"]["status"] == "conversion_failed"


def test_resume_reuses_verified_outputs_removes_partials_and_restores_from_drive(fixture):
    first = fixture["exporter"]().run(ROWS)
    local, calls = fixture["local"], len(fixture["converters"].calls)
    name = export_name("smoke-qlora", "lora-q4km", "t4")
    shutil.rmtree(local / name)
    (local / f".{export_name('smoke-qlora', 'merged-q8_0', 't4')}.partial").mkdir()
    (local / export_name("smoke-qlora", "vllm-peft", "t4") / MANIFEST).unlink()  # a directory without its manifest
    again = fixture["exporter"]().run(ROWS)
    assert again["status"] == "exported" and len(fixture["converters"].calls) == calls
    assert again["rows"]["lora-q4km"]["sha256"] == first["rows"]["lora-q4km"]["sha256"]
    assert not list(local.glob(".*partial"))
    torn = fixture["records"] / name / "adapter.f16.gguf"
    torn.write_bytes(b"torn")
    shutil.rmtree(local / name)
    blocked = fixture["exporter"]().run(ROWS)
    assert blocked["rows"]["lora-q4km"]["status"] == "artifact_hash_mismatch"


def test_an_artifact_from_another_training_identity_is_refused(fixture, tmp_path):
    fixture["exporter"]().run(("lora-q4km",))
    other = training_run(tmp_path / "other", write_adapter(tmp_path / "adapter2", options={"lora_dropout": 0.1}), gpu="t4")
    moved = fixture["local"] / other.name
    shutil.rmtree(moved)
    shutil.copytree(other, moved)
    result = fixture["exporter"]().run(("lora-q4km",))
    assert result["rows"]["peft"]["status"] == "adapter_identity_mismatch"


def test_the_phase_is_not_run_without_its_toolchain_and_refuses_active_serving(tmp_path):
    params = dict(local=tmp_path, records=tmp_path / "drive", gpu="t4", affinity="pinned")
    assert run_export(env={}, **params) == {"status": "not_run", "reason": "WHETSTONE_CONVERT_PYTHON required"}
    with pytest.raises(ArtifactError, match="serving_active"):
        run_export(env={}, serving=True, **params)
    env = {"WHETSTONE_CONVERT_PYTHON": sys.executable, "WHETSTONE_LLAMA_CPP_DIR": "/l", "WHETSTONE_MODEL_DIR": "/m"}
    assert "isolated" in toolchain_from_env(env)
    tools = toolchain_from_env(dict(env, WHETSTONE_CONVERT_PYTHON="/iso/python", LOCAL_KEY=FAKE_SECRET),
                               defaults={"WHETSTONE_BASE_Q4_GGUF": "/b.gguf"})
    assert tools.secrets == (FAKE_SECRET,) and tools.base_ggufs == {"Q4_K_M": Path("/b.gguf")}
    assert tools.pins == LLAMA_CPP_PIN and FAKE_SECRET not in repr(tools.pins)
    assert rows_for("smoke-qlora", {}) == ("lora-q4km", "vllm-peft")
    assert rows_for("main-qlora-r32", {}) == ROWS
    with pytest.raises(ArtifactError):
        rows_for("main-qlora-r32", {"WHETSTONE_ARTIFACT_ROWS": "peft"})


def test_the_phase_exports_trained_adapters_and_leaves_untrained_ones_not_run(fixture, monkeypatch):
    from whetstone import export

    class FakeLock:
        def source(self, profile):
            return fixture["pin"]

        def gguf(self, profile):
            q4, q8 = fixture["gguf"]["Q4_K_M"], fixture["gguf"]["Q8_0"]
            return {"repo": q4["repo"], "revision": q4["revision"], "quantization": "Q4_K_M", "serving_file": q4["file"],
                    "alternates": {"Q8_0": q8["file"]}, "files": {p["file"]: {"bytes": p["bytes"], "sha256": p["sha256"]}
                                                                  for p in (q4, q8)}}

    tools = fixture["tools"]
    monkeypatch.setattr(export, "LLAMA_CPP_PIN", dict(tools.pins))
    env = {"WHETSTONE_CONVERT_PYTHON": str(tools.convert_python), "WHETSTONE_LLAMA_CPP_DIR": str(tools.llama_cpp),
           "WHETSTONE_MODEL_DIR": str(tools.model_dir), "WHETSTONE_BASE_Q4_GGUF": str(tools.base_ggufs["Q4_K_M"]),
           "LOCAL_KEY": FAKE_SECRET}
    result = run_export(local=fixture["local"], records=fixture["records"], gpu="t4", affinity="pinned", env=env,
                        lock=FakeLock(), runner=fixture["converters"])
    assert result["status"] == "exported"
    assert result["adapters"]["main-qlora-r32"] == {"status": "not_run", "reason": "training_report_required"}
    assert set(result["adapters"]["smoke-qlora"]["rows"]) == {"peft", "lora-q4km", "vllm-peft"}
    summary = (fixture["records"] / "ws5-export-t4.json").read_text()
    assert FAKE_SECRET not in summary and json.loads(summary)["scored"] is False


def _driver(tmp_path, request):
    path = tmp_path / "request.json"
    request = dict(request, version=1, result=str(tmp_path / "result.json"))
    path.write_text(json.dumps(request))
    code = subprocess.run([sys.executable, "-s", "-P", str(driver_path()), str(path)], cwd=tmp_path,
                          env={"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)}, capture_output=True).returncode
    return code, json.loads((tmp_path / "result.json").read_text())


def test_the_real_driver_runs_the_pinned_script_as_main_and_refuses_another(tmp_path):
    script = tmp_path / "convert_lora_to_gguf.py"
    script.write_text("import sys\nfrom pathlib import Path\n"
                      "if __name__ == '__main__':\n"
                      "    out = Path(sys.argv[sys.argv.index('--outfile') + 1])\n"
                      "    if '--dry-run' not in sys.argv:\n        out.write_bytes(b'GGUF')\n"
                      "    sys.exit(3 if 'fail' in sys.argv else 0)\n")
    argv = converter_argv("lora", script=script, base=tmp_path, peft=tmp_path, out=tmp_path / "a.gguf")
    code, result = _driver(tmp_path, {"step": "lora", "script": str(script), "script_sha256": digest(script),
                                      "argv": argv})
    assert code == 0 and result["status"] == "completed" and (tmp_path / "a.gguf").read_bytes() == b"GGUF"
    code, result = _driver(tmp_path, {"step": "lora", "script": str(script), "script_sha256": "0" * 64, "argv": argv})
    assert code == 2 and result["status"] == "unsupported:converter"
    code, result = _driver(tmp_path, {"step": "lora", "script": str(script), "script_sha256": digest(script),
                                      "argv": argv + ["fail"]})
    assert code == 2 and result["status"] == "conversion_failed"


def test_the_real_driver_refuses_a_quantized_source_before_importing_a_learning_library(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps({"quantization_config": {"load_in_4bit": True}}))
    code, result = _driver(tmp_path, {"step": "merge", "base": str(base), "peft": str(tmp_path), "out": str(tmp_path / "m"),
                                      "copy": [], "expected_modules": 1})
    assert code == 2 and result["status"] == "merge_into_quantized_refused" and not (tmp_path / "m").exists()


@pytest.mark.skipif(not os.environ.get("WHETSTONE_LLAMA_CPP_DIR"), reason="WHETSTONE_LLAMA_CPP_DIR (pinned checkout) unset")
def test_the_provided_llama_cpp_checkout_has_the_pinned_converters():
    root = Path(os.environ["WHETSTONE_LLAMA_CPP_DIR"])
    for name in ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py", "tools/server/README.md"):
        assert digest(root / name) == LLAMA_CPP_PIN[name], name
    python = os.environ.get("WHETSTONE_CONVERT_PYTHON")
    if python:
        for name in ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py"):
            run = subprocess.run([python, "-s", "-P", str(root / name), "--help"], capture_output=True, text=True,
                                 env=driver_environment(home="/tmp", threads=1))
            assert run.returncode == 0 and "--dry-run" in run.stdout and "--outtype" in run.stdout
