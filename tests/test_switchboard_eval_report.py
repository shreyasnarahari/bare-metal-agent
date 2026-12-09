"""The record-only report: the live barrier, the ten RESULTS.md sections, tables, charts, and the CPU control report."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from switchboard.eval.report import (
    CONTROL_FILES,
    REPORT_FILES,
    NoLiveEvidence,
    mast_svg,
    success_svg,
    tokens_svg,
    write_control_report,
    write_final_report,
)
from switchboard.types import TOPOLOGIES


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture(scope="module")
def cohort(tmp_path_factory):
    """Scripted control records under a test-only live label, with planted capacity, parity, and matrix records."""
    from tidemark.scheduler import SchedulerPlan
    from toolsmith.evaluation.models import canonical_hash

    from switchboard.eval.matrix import declare_matrix, matrix_summary, power_plan
    from switchboard.eval.runner import TopologyRunner
    from switchboard.eval.topology_gate import WORKLOAD, ScriptedTopologyBackend, make_control_runner
    from switchboard.runtime import SwitchboardRuntime
    from switchboard.tasks import load_suite

    root = tmp_path_factory.mktemp("report")
    suite = load_suite()
    plan = power_plan(assumptions={"iterations": 10}, approved_scope={"task_ids": [WORKLOAD], "trials": 1},
                      approved_by="test")
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=2, affinity="work_conserving")) as runtime:
        base = make_control_runner(root / "control", runtime, script=ScriptedTopologyBackend())
        declaration, grid = declare_matrix(suite, model=dict(base.grid.model), frozen_sha256=canonical_hash(runtime.record()),
                                           policy="pinned", trials=1, task_ids=[WORKLOAD], evidence_class="live",
                                           power_plan=plan)
        records = TopologyRunner(root / "run", suite, grid, runtime, base.client, base.tokenizer, retries=0).run()
    summary = matrix_summary(records, declaration, grid=grid, phase_wall_s=60.0, iterations=100,
                             utilization={"gpu_slot_occupancy_median": 0.5, "cpu_ready_utilization_median": 0.4})
    gpu = root / "records"
    write(gpu / "capacity" / "wide-abc.json", {"serving": {"per_slot_context": 16384, "total_slots": 2, "total_context": 32768}})
    write(gpu / "parity" / "sb1.json", {"passed": True, "pins": {"gguf_sha256": {"matches": True}, "size": {"matches": True}}})
    write(gpu / "matrix" / "sb5-matrix-t4-wide" / "summary.json", json.loads(json.dumps(summary, default=str)))
    return SimpleNamespace(root=root, gpu=gpu, records=records, summary=summary)


def judgments():
    from switchboard.eval.mast import canonical_keys, load_crosswalk

    keys = canonical_keys(load_crosswalk())
    valid = {"status": "valid", "trace_id": "a", "topology": "sas", "task_completed": "no",
             "modes": {key: {"present": key == "step_repetition", "evidence_refs": ["L1"] if key == "step_repetition" else []}
                       for key in keys}}
    return [valid, {"status": "judge_invalid", "trace_id": "b", "topology": "pipeline", "modes": None}]


def test_nothing_is_written_without_live_evidence(tmp_path, cohort):
    with pytest.raises(NoLiveEvidence):
        write_final_report(tmp_path / "out", gpu_dir=tmp_path / "empty", gpu="t4", pins={},
                           matrices={"pinned": {"records": cohort.records, "summary": cohort.summary}})
    assert not (tmp_path / "out").exists()
    cpu = {**cohort.summary, "evidence_class": "cpu_control", "scored": False}
    with pytest.raises(NoLiveEvidence, match="scored live cohort"):
        write_final_report(tmp_path / "out", gpu_dir=cohort.gpu, gpu="t4", pins={},
                           matrices={"pinned": {"records": cohort.records, "summary": cpu}})
    with pytest.raises(NoLiveEvidence):
        write_final_report(tmp_path / "out", gpu_dir=cohort.gpu, gpu="t4", pins={}, matrices={})
    assert not (tmp_path / "out").exists()


def test_the_final_report_writes_every_file_from_the_records_handed_in(tmp_path, cohort):
    router = {"frozen": {"rule": {"text": "if plan depth >= 5: pipeline; else: sas"}, "split_sha256": "s" * 64},
              "evaluation": {"success": {"successes": 1, "trials": 2, "rate": 0.5}, "regret": {"mean": 0.25}, "missing": [],
                             "comparisons": {"always_sas": {"verdict": "inconclusive", "mean_difference": 0.0,
                                                            "interval": {"interval": [-0.5, 0.5]}, "unpaired": []}}}}
    result = write_final_report(
        tmp_path / "out", gpu_dir=cohort.gpu, gpu="t4", pins={"model": "qwen3-8b-q4km"},
        matrices={"pinned": {"records": cohort.records, "summary": cohort.summary}},
        mast={"status": "complete", "judged": 2, "judgments": judgments(), "agreement": {"pairs": 0, "listed": {},
                                                                                         "per_category": {}},
              "schema_note": "per-round"},
        router=router, utilization={"matrix": cohort.summary},
        heterogeneous={"status": "not_run", "reason": "optional"})
    assert sorted(result["paths"]) == sorted(REPORT_FILES) and all(path.is_file() for path in result["paths"].values())
    text = result["paths"]["RESULTS.md"].read_text(encoding="utf-8")
    for number in range(1, 11):
        assert f"## {number}." in text or f"## {number} " in text
    assert "### Cohort `pinned` (pinned, declared_subset, complete)" in text
    assert "MARBLE" in text and "Database is unsupported:docker_sudo_required" in text
    assert "vs always_sas: inconclusive" in text and "tuning targets, never outcomes" in text
    assert "External figures kept apart from results" in text
    with result["paths"]["episodes.csv"].open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5 and {row["topology"] for row in rows} == set(TOPOLOGIES)
    assert all(row["journal"].startswith("pinned/") for row in rows)
    with result["paths"]["topology.csv"].open(encoding="utf-8") as handle:
        topology = {row["topology"]: row for row in csv.DictReader(handle)}
    assert topology["sas"]["counted"] == "1" and topology["sas"]["diff_vs_sas"] == ""
    with result["paths"]["mast.csv"].open(encoding="utf-8") as handle:
        mast = {row["topology"]: row for row in csv.DictReader(handle)}
    assert mast["sas"]["FC1"] == "1" and mast["pipeline"]["valid"] == "0" and "judge_invalid" in mast["pipeline"]["listed"]
    metrics = json.loads(result["paths"]["metrics.json"].read_text())
    assert metrics["live"]["live"] is True and "judgments" not in metrics["mast"]
    assert json.loads(result["paths"]["router.json"].read_text())["frozen"]["split_sha256"] == "s" * 64
    comparisons = json.loads(result["paths"]["comparisons.json"].read_text())["comparisons"]
    assert {item["topology"] for item in comparisons} == set(TOPOLOGIES) - {"sas"}
    for name in ("success_by_topology.svg", "tokens_vs_success.svg", "mast_failure_mix.svg", "utilization.svg"):
        svg = result["paths"][name].read_text(encoding="utf-8")
        assert svg.startswith("<svg") and "<title>" in svg and "prefers-color-scheme: dark" in svg


def test_charts_say_not_run_instead_of_drawing_zero():
    assert "not_run" in success_svg([]) and "not_run" in tokens_svg([]) and "not_run" in mast_svg({})
    rows = [{"topology": "sas", "family": "parallel", "success": True, "tokens_total": 1000},
            {"topology": "sas", "family": "parallel", "success": None, "tokens_total": 50}]
    svg = success_svg(rows)
    assert "1/1 counted trials succeeded; 1 excluded" in svg and svg.count("var(--s0)") >= 2
    assert "pipeline" in svg and "not_run: no counted trial" in svg
    assert "mean 1,000 tokens" in tokens_svg(rows)


def test_the_control_report_is_separately_named_and_never_results(tmp_path):
    result = write_control_report(tmp_path, gates={"eval_gate": {"passed": True, "evidence": "cpu"}})
    assert sorted(result["paths"]) == sorted(CONTROL_FILES) and not (tmp_path / "RESULTS.md").exists()
    assert "Not a live result" in (tmp_path / "control-report.md").read_text()
