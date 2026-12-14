"""Per-GPU coverage from retained records only, and the live-evidence barrier."""

import json

import pytest

from plumbline.runner import write_json_durably
from telltale.eval.coverage import (CELLS, STATUSES, NoLiveEvidence, classify, live_evidence, phase_coverage,
                                    read_record, require_live)
from telltale.processes import digest
from toolsmith.evaluation.models import canonical_hash


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json_durably(path, value)
    return path


def checkpoint(result):
    return {"version": 1, "identity": "i", "result": result, "sha256": canonical_hash(result)}


@pytest.mark.parametrize("value, expected", [
    ({"estimate": {"status": "fits"}, "plan_sha256": "p"}, "complete"),
    ({"estimate": {"status": "did_not_fit"}}, "did_not_fit"),
    ({"estimate": {"status": "fits"}, "fit": {"fits": False}}, "did_not_fit"),
    ({"pins": {"sha256": {"matches": True}}, "parity": {"passed": True}}, "complete"),
    ({"pins": {"sha256": {"matches": False}}, "parity": {"passed": True}}, "failed"),
    ({"status": "ok", "evidence_class": "cpu_control"}, "not_run"),
    ({"status": "not_run:slo_not_approved"}, "not_run"),
    ({"reason_code": "not_run:slo_not_approved"}, "not_run"),
    ({"status": "unsupported:engine"}, "unsupported"),
    ({"status": "did_not_fit"}, "did_not_fit"),
    ({"status": "infrastructure_retries_exhausted"}, "infrastructure_retries_exhausted"),
    ({"status": "telemetry_incomplete"}, "insufficient_evidence"),
    ({"status": "pending:fresh_session"}, "not_run"),
    ({"status": "measured"}, "complete"),
    ({"passed": True, "evidence": "live"}, "complete"),
    ({"status": "infrastructure"}, "failed"),
    ([], "insufficient_evidence"),
    ({"version": 1, "evidence_class": "live", "goodput": {"status": "computed"}}, "complete"),
    ({"version": 1, "plumbline": {}, "identity": {}, "sha256": "f"}, "complete"),
    ({"version": 1, "stage": "unscored", "candidates": {}, "selected": None}, "insufficient_evidence"),
    ({"version": 1, "synthetic_spans": 1, "gaps": []}, "complete"),
    ({"version": 1, "decode_tps": None}, "failed"),
    ({"qwen3-8b-fp8": {"status": "not_run:missing_model"}, "awq": {"status": "unsupported:kernel"}}, "unsupported"),
    ({"tracing": {"off": {"status": "ok"}}, "guards": {"off": {"status": "unsupported"}}}, "complete"),
    ({"a": {"status": "not_run:missing_model"}}, "not_run"),
])
def test_record_statuses_map_to_the_closed_coverage_set(value, expected):
    status, _ = classify(value)
    assert status == expected and status in STATUSES


def test_coverage_reads_records_never_report_files_and_rejects_torn_checkpoints(tmp_path):
    root = tmp_path / "records" / "l4" / "telltale"
    write(root / "capacity" / "wide-abc.json", {"estimate": {"status": "fits"}, "plan_sha256": "abc"})
    write(root / "capacity" / "tall-did-not-fit.json", {"estimate": {"status": "did_not_fit"}})
    write(root / "tt4-tuning-l4-wide" / "matrix.json", {**checkpoint({"status": "ok"}), "sha256": "0" * 64})
    write(root / "tt5-report-l4" / "RESULTS.md", {"anything": True})
    coverage = phase_coverage(root)
    cells = coverage["cells"]
    assert coverage["gpu"] == "l4" and set(cells) == {cell for _, cell, _ in CELLS}
    assert cells["telltale-capacity-probe"]["status"] == "complete"
    assert cells["telltale-capacity-probe"]["records"] == ["capacity/tall-did-not-fit.json", "capacity/wide-abc.json"]
    assert cells["telltale-tuning-matrix"] == {"part": 4, "status": "insufficient_evidence",
                                               "reason": "insufficient_evidence:torn_checkpoint",
                                               "first_record": "tt4-tuning-l4-wide/matrix.json",
                                               "records": ["tt4-tuning-l4-wide/matrix.json"]}
    assert cells["telltale-final-gate"]["status"] == "not_run" and cells["telltale-final-gate"]["reason"] == "no_record"
    assert sum(coverage["counts"].values()) == len(CELLS)
    assert read_record(root / "missing.json") == (None, "insufficient_evidence:unreadable")


def live_tree(tmp_path):
    root = tmp_path / "drive" / "l4" / "telltale"
    write(root / "capacity" / "wide-abc.json", {"estimate": {"status": "fits"}, "plan_sha256": "abc"})
    write(root / "parity" / "run.json", {"pins": {"sha256": {"matches": True}}, "parity": {"passed": True}})
    write(root / "tt2-m0-l4-wide.json", {"status": "ok", "goodput": {"status": "computed"}})
    unit = write(root / "tt5-final-l4-wide" / "units" / "baseline-medium-1.json", {"result": "unit"})
    final = {"status": "ok", "evidence_class": "live", "verdict": {"status": "inconclusive"},
             "units": [{"unit": "medium/1", "status": "ok",
                        "records": [{"path": "units/baseline-medium-1.json", "sha256": digest(unit)}]}]}
    drive = write(root / "tt5-final-l4-wide" / "final.json", checkpoint(final))
    local = tmp_path / "local" / "final.json"
    local.parent.mkdir(parents=True)
    local.write_bytes(drive.read_bytes())
    return root, drive, local, unit


def test_the_barrier_requires_every_live_input(tmp_path):
    root, drive, local, unit = live_tree(tmp_path)
    evidence = require_live(root, drive, local_final=local)
    assert evidence["live"] and all(evidence["checks"].values())
    assert live_evidence(root, drive)["reasons"] == ["missing_or_invalid:drive_mirror"]
    assert live_evidence(root, None, local_final=local)["checks"]["final_phase"] is False
    unit.write_text(json.dumps({"result": "edited"}))
    assert live_evidence(root, drive, local_final=local)["reasons"] == ["missing_or_invalid:raw_records"]
    (root / "parity" / "run.json").unlink()
    with pytest.raises(NoLiveEvidence, match="parity"):
        require_live(root, drive, local_final=local)


def test_a_cpu_control_final_record_is_never_live(tmp_path):
    root, drive, local, _ = live_tree(tmp_path)
    value = json.loads(drive.read_text())["result"]
    control = write(drive, checkpoint({**value, "evidence_class": "cpu_control"}))
    local.write_bytes(control.read_bytes())
    evidence = live_evidence(root, drive, local_final=local)
    assert not evidence["live"] and "missing_or_invalid:final_phase" in evidence["reasons"]
    assert phase_coverage(root)["cells"]["telltale-final-gate"]["status"] == "not_run"
