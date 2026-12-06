"""The final record-only report: the live-evidence barrier, the eleven files, the ten RESULTS.md sections, public and
determinism sections from retained records, explicit not_run cells, and no live report from CPU or stand-in records.

The "live" run here is a scripted fake labeled live exactly as the notebook's fake-backed tests do; it checks report
wiring, never a model result."""

from __future__ import annotations

import json
import xml.dom.minidom

import pytest

from plumbline.eval.report import FINAL_FILES, NoLiveEvidence, failure_taxonomy_svg, utilization_svg, write_final_report
from plumbline_support import ROOT, core_suite


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def fake_live_run(tmp_path):
    from plumbline.eval.runner import SCRIPTED_MODEL, SEED_RULE, gate_manifests, gate_run, scripted_broker_factory
    from plumbline.grid import RunConfig, TrialSpec, build_experiment

    suite = core_suite()
    config = RunConfig("pl5-report-fake", ("wp_lin_status_01", "wp_trap_wrong_owner_01"), TrialSpec(2), block_size=2,
                       modes=("react",))
    experiment = build_experiment(config, suite, model=SCRIPTED_MODEL, generation={"agent": {"temperature": 0.0},
                                                                                  "seed_rule": SEED_RULE},
                                  evidence_class="live", code={"identity": "report-test"}, local_root_slug="report")
    gate_run(tmp_path, suite, config, experiment, gate_manifests(suite, tmp_path, config), scripted_broker_factory(ROOT),
             workers=2)
    return tmp_path / "exp"


def gpu_records(root, *, live):
    write(root / "capacity" / "wide-abcdef012345.json", {"serving": {"per_slot_context": 16384, "total_slots": 2,
                                                                     "total_context": 32768}})
    write(root / "parity" / "run.json", {"passed": True})
    write(root / "full-matrix" / "pl5-summary.json", {"status": "complete", "passed": True,
                                                      "evidence_class": "live" if live else "cpu_control"})
    write(root / "bfcl" / "b-summary.json", {"benchmark": "bfcl", "status": "unsupported", "passed": False,
                                             "reason": "unsupported:no_isolated_environment"})
    return root


PUBLIC = {"tau2-l4": {"benchmark": "tau2_bench", "status": "complete", "evidence_class": "live",
                      "scope": {"kind": "requested_scope_subset", "official": False, "selected": 6, "eligible_population": 98,
                                "population": 100, "seed": 0, "rule": "deterministic"},
                      "interpretation": "requested-scope public subset: not an official benchmark score",
                      "cohorts": {"tau2_bench/model": {"passed": 3, "failed": 2, "harness_failure": 1}},
                      "agent_denominator": 5, "raw_passed": 3, "listed": {"harness_failure": [{"item_id": "x"}]},
                      "model_calls_by_purpose": {"live:agent": 20, "live:judge": 4}, "replay": {"ok": True}}}
DETERMINISM = {"status": "not_run", "identity": "vllm_awq_separate_profile_never_q4_k_m",
               "support": {"status": "unsupported", "reason": "batch_invariant_mode_not_active"},
               "capability": {"documented_minimum": "8.0", "source_minimum": "9.0", "conflict": True},
               "listed": [{"cell": "concurrency_8", "status": "did_not_fit"}], "rows": [], "records": 0, "errors": 0}


def test_no_results_md_without_fitted_capacity_parity_and_a_live_scored_phase(tmp_path):
    gpu = gpu_records(tmp_path / "records" / "t4" / "plumbline", live=False)
    with pytest.raises(NoLiveEvidence, match="no RESULTS.md"):
        write_final_report(tmp_path / "out", core_suite(), own_runs={}, gpu_dir=gpu, gpu="t4", pins={})
    assert not (tmp_path / "out").exists()


def test_the_final_report_writes_every_file_and_section_from_retained_records(tmp_path):
    run = fake_live_run(tmp_path / "run")
    gpu = gpu_records(tmp_path / "records" / "l4" / "plumbline", live=True)
    summary = {"throughput": {"raw_correct": 4, "whole_phase_wall_s": 120.0}, "policy": "pinned",
               "utilization": {"gpu_slot_occupancy_median": 0.71, "cpu_ready_utilization_median": None}}
    result = write_final_report(tmp_path / "out", core_suite(), own_runs={"matrix": run}, gpu_dir=gpu, gpu="l4",
                                pins={"model": "Qwen3-8B Q4_K_M"}, public=PUBLIC, determinism=DETERMINISM,
                                summaries={"matrix": summary}, bootstrap_iterations=200)
    out = tmp_path / "out"
    assert sorted(path.name for path in out.iterdir()) == sorted(FINAL_FILES)
    assert result["live"]["phases"] == ["full_matrix"]
    text = (out / "RESULTS.md").read_text(encoding="utf-8")
    for heading in ("## 1. Scope and architecture", "## 2. Coverage, pins, and every not-run cell", "## 3-6. Own suite",
                    "## 7. Public benchmarks", "## 8. Determinism", "## 9. Cost, throughput, and resources",
                    "## 10. Limitations and handoff"):
        assert heading in text
    assert "requested_scope_subset (official: False)" in text and "never official full-frame scores" in text
    assert "| bfcl | unsupported | unsupported:no_isolated_environment |" in text
    assert "| tau2 | not_run |" in text and "concurrency_8: did_not_fit" in text and "conflict True" in text
    assert "untested public/bfcl: not_run" in text  # no retained BFCL record: never zero
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["public"]["tau2-l4"]["agent_denominator"] == 5 and metrics["determinism"]["status"] == "not_run"
    assert metrics["coverage"]["full_matrix"]["status"] == "complete"
    for name in ("pass_k.svg", "robustness.svg", "failure_taxonomy.svg", "utilization.svg"):
        xml.dom.minidom.parseString((out / name).read_text(encoding="utf-8"))
    assert "tuning target" in (out / "utilization.svg").read_text(encoding="utf-8")
    assert (out / "determinism.csv").read_text(encoding="utf-8").startswith("source,batch_invariant,temperature")


def test_charts_show_not_run_text_instead_of_zero_bars():
    empty = utilization_svg({"phase": {}})
    assert "not measured" in empty and "<rect x=" not in empty.split("</text>", 2)[2].split("not measured")[0][-200:]
    taxonomy = failure_taxonomy_svg([], {})
    assert "Failure taxonomy" in taxonomy
