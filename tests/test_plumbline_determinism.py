"""Probe-gated vLLM determinism: the documented/source capability conflict, KV-based fit estimates, the eight-way
``did_not_fit`` rule without context reduction, the support decision from probe records only, the balanced factorial,
serving-versus-sampling variance tables, and the isolated driver on a CPU stand-in ``vllm`` (never a GPU result)."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from plumbline.eval.datasets import load_lock
from plumbline.eval.determinism import (
    EXPERIMENT_IDENTITY,
    capability_evidence,
    concurrency_cells,
    edit_distance,
    factorial_design,
    fit_estimate,
    kv_bytes_per_token,
    run_design,
    run_vllm,
    support_status,
    variance_table,
    vllm_environment,
)
from plumbline_public_support import DETERMINISM

PROMPTS = json.loads((DETERMINISM / "prompts.json").read_text(encoding="utf-8"))
STANDIN = str((DETERMINISM / "standin").resolve())


def standin_run(extra=None):
    def run(argv, env, **options):
        return subprocess.run(argv, env={**env, "PYTHONPATH": STANDIN, **(extra or {})}, **options)
    return run


def test_the_capability_conflict_is_recorded_and_never_decides_support():
    lock = load_lock()
    evidence = capability_evidence(lock)
    assert evidence["documented_minimum"] == "8.0" and evidence["source_minimum"] == "9.0" and evidence["conflict"]
    assert "no GPU name or document" in evidence["decision_rule"]
    assert lock["vllm"]["source"]["module"]["file"] == "vllm/model_executor/determinism/batch_invariant.py"
    assert support_status(None)["status"] == "inconclusive"


def test_fit_estimates_use_the_awq_config_and_list_the_eight_way_cell_did_not_fit_without_shrinking_context():
    lock = load_lock()
    config, weights = lock["vllm"]["model"]["config"], sum(lock["vllm"]["model"]["file_bytes"].values())
    assert kv_bytes_per_token(config) == 2 * 36 * 8 * 128 * 2
    estimate = {n: fit_estimate(vram_total_mib=23034, vram_free_mib=22500, config=config, weight_bytes=weights,
                                per_slot_context=16384, concurrency=n) for n in (1, 2, 4, 8)}
    assert [estimate[n]["fits"] for n in (1, 2, 4, 8)] == [True, True, True, False]
    assert all(item["per_slot_context"] == 16384 and item["estimate_only"] for item in estimate.values())
    cells = concurrency_cells(estimate)
    assert cells["cells"] == {"single": 1, "candidate": 4} and cells["labels"]["candidate"] == "concurrency_4"
    assert cells["listed"][0]["cell"] == "concurrency_8" and cells["listed"][0]["status"] == "did_not_fit"
    measured = concurrency_cells(estimate, {8: {"started": True}, 4: {"started": False}})
    assert measured["cells"] == {"single": 1, "requested": 8} and measured["listed"] == []
    assert fit_estimate(vram_total_mib=80000, vram_free_mib=80000, config=config, weight_bytes=weights,
                        per_slot_context=65536, concurrency=1)["reason"] == "did_not_fit:context_exceeds_model_maximum"


def test_support_is_decided_by_probe_records_only():
    records = json.loads((DETERMINISM / "capability_records.json").read_text(encoding="utf-8"))
    assert {name: support_status(record)["status"] for name, record in records["records"].items()} == records["expected"]


def test_the_factorial_design_is_balanced_identical_across_cells_and_validated():
    design = factorial_design(PROMPTS["prompts"], seeds=PROMPTS["seeds"], repeats=PROMPTS["repeats"],
                              concurrency={"single": 1, "candidate": 2}, order_seed=5)
    assert len(design["cells"]) == 2 * 2 * 2 and design["identity"] == EXPERIMENT_IDENTITY
    keys = {tuple(sorted((r["prompt_id"], r["seed"], r["repeat"]) for r in cell["requests"])) for cell in design["cells"]}
    assert len(keys) == 1  # identical prompts, seeds, and repeats in every cell
    assert {cell["temperature"] for cell in design["cells"]} == {0.0, 0.7}
    assert set(design["process_groups"]) == {False, True} and sorted(design["order"]) == sorted(c["cell_id"] for c in design["cells"])
    assert factorial_design(PROMPTS["prompts"], seeds=PROMPTS["seeds"], repeats=2, concurrency={"single": 1, "candidate": 2},
                            order_seed=5)["design_sha256"] == design["design_sha256"]
    for options, message in (({"repeats": 1}, "two repeats"), ({"seeds": [1]}, "two seeds")):
        with pytest.raises(ValueError, match=message):
            factorial_design(PROMPTS["prompts"], **{"seeds": PROMPTS["seeds"], "repeats": 2, "concurrency": {"single": 1},
                                                    **options})


def record(on, temperature, concurrency, prompt, seed, repeat, tokens, **extra):
    from plumbline.eval.determinism import output_sha256

    return {"status": "ok", "batch_invariant": on, "temperature": temperature, "concurrency": concurrency,
            "prompt_id": prompt, "seed": seed, "repeat": repeat, "token_ids": tokens, "output_sha256": output_sha256(tokens),
            "parse_valid": extra.get("parse_valid"), "success": extra.get("success")}


def test_variance_tables_separate_serving_from_sampling_and_claim_nothing_without_records():
    empty = variance_table([], support={"status": "unsupported"}, listed=[{"cell": "concurrency_8", "status": "did_not_fit"}])
    assert empty["status"] == "not_run" and empty["rows"] == [] and empty["listed"][0]["status"] == "did_not_fit"
    rows = [record(False, 0.0, 1, "p", 1, 0, [1, 2, 3]), record(False, 0.0, 4, "p", 1, 0, [1, 2, 4], success=False),
            record(False, 0.0, 1, "p", 1, 1, [1, 2, 3]), record(False, 0.7, 1, "p", 1, 0, [5, 6]),
            record(False, 0.7, 1, "p", 2, 0, [7, 8]), {"status": "error", "error": "boom"}]
    table = variance_table(rows)
    serving = next(row for row in table["rows"] if row["source"] == "serving" and row["temperature"] == 0.0)
    sampling = next(row for row in table["rows"] if row["source"] == "sampling" and row["temperature"] == 0.7)
    assert serving["exact_match"] == 0.0 and serving["groups"] == 1 and serving["semantic_disagreement"] == 1.0
    assert 0 < serving["mean_edit_distance"] < 1 and sampling["exact_match"] == 0.0 and sampling["mean_edit_distance"] == 1.0
    assert table["errors"] == 1 and table["status"] == "measured" and edit_distance([1, 2, 3], [1, 3]) == 1


def test_the_driver_environment_carries_no_secret_and_pins_the_invariance_flag(tmp_path):
    env = vllm_environment(home=str(tmp_path), threads=2, batch_invariant=True)
    assert env["VLLM_BATCH_INVARIANT"] == "1" and env["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    assert not any(name in env for name in ("HF_TOKEN", "LOCAL_KEY")) and env["HF_HUB_OFFLINE"] == "1"


def test_the_isolated_driver_probes_and_runs_the_design_on_the_cpu_stand_in(tmp_path):
    request = {"model_dir": "/standin", "per_slot_context": 16384, "concurrency": 2, "prompts": PROMPTS["prompts"]}
    on = run_vllm(sys.executable, "probe", request, work_dir=tmp_path, batch_invariant=True, run=standin_run())
    off = run_vllm(sys.executable, "probe", request, work_dir=tmp_path, batch_invariant=False, run=standin_run())
    refused = run_vllm(sys.executable, "probe", request, work_dir=tmp_path, batch_invariant=True,
                       run=standin_run({"STANDIN_NO_INVARIANCE": "1"}))
    oom = run_vllm(sys.executable, "probe", {**request, "concurrency": 8}, work_dir=tmp_path, batch_invariant=True,
                   run=standin_run({"STANDIN_KV_TOKENS": str(16384 * 4)}))
    assert support_status(on)["status"] == "supported" and on["cross_batch_identical"] is True
    assert off["batch_invariant_active"] is False and support_status(off)["status"] == "unsupported"
    assert support_status(refused)["reason"] == "batch_invariant_mode_not_active"
    assert oom["startup_ok"] is False and oom["oom"] is True and support_status(oom)["status"] == "unsupported"
    design = factorial_design(PROMPTS["prompts"], seeds=PROMPTS["seeds"], repeats=2, concurrency={"single": 1, "candidate": 2})
    result = run_design(sys.executable, design, model_dir="/standin", per_slot_context=16384, memory_fraction=0.9,
                        work_dir=tmp_path, run=standin_run(), max_tokens=8)
    assert set(result["processes"]) == {"False", "True"} and all(p["startup_ok"] for p in result["processes"].values())
    assert len(result["records"]) == sum(len(cell["requests"]) for cell in design["cells"])
    table = variance_table(result["records"], design=design, support=support_status(on))
    serving = {row["batch_invariant"]: row for row in table["rows"] if row["source"] == "serving" and row["temperature"] == 0.0}
    assert serving[True]["exact_match"] == 1.0 and serving[False]["exact_match"] < 1.0  # the stand-in's batch variance
    assert len(table["declared_cells"]) == 8 and "no AWQ/vLLM row joins" in table["interpretation"]
    crashed = run_vllm(sys.executable, "run", request, work_dir=tmp_path, batch_invariant=False,
                       run=lambda argv, **options: subprocess.CompletedProcess(argv, 1, "", "Segmentation fault"))
    assert crashed["startup_ok"] is False and crashed["error"] == "driver_exit:1"
