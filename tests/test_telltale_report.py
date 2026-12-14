"""The record-only report: refusal without live evidence, every file, safe HTML/CSV and values read from records."""

import csv
import json

import pytest

from plumbline.runner import write_json_durably
from plumbline.suite import load_suite
from telltale.eval.coverage import NoLiveEvidence
from telltale.eval.final_gate import FinalGateDeclaration
from telltale.eval.gate_runner import control_final, control_slo
from telltale.eval.report import RESULT_FILES, write_control_report, write_results
from telltale.processes import digest
from toolsmith.evaluation.models import canonical_hash


def checkpoint(result):
    return {"version": 1, "identity": "i", "result": result, "sha256": canonical_hash(result)}


@pytest.fixture(scope="module")
def final(tmp_path_factory):
    return control_final(tmp_path_factory.mktemp("runs"), load_suite(), control_slo(), FinalGateDeclaration.load(),
                         units_count=1)


def tree(tmp_path, final, *, live=True):
    root = tmp_path / "drive" / "l4" / "telltale"
    for path, value in {
        "capacity/wide-abc.json": {"estimate": {"status": "fits"}, "plan_sha256": "abc"},
        "parity/run.json": {"pins": {"sha256": {"matches": True}}, "parity": {"passed": True}},
        "tt2-m0-l4-wide.json": {"version": 1, "evidence_class": "live", "goodput": {"status": "computed"}},
        "tt4-tuning-l4-wide/matrix.json": checkpoint({"version": 1, "stage": "unscored", "selected": "abc",
                                                      "metric": "slo_tasks_per_minute", "factorial": {},
                                                      "goodput_winner": "abc", "candidates": {
                                                          "abc": {"stage": "baseline", "settings": {"guards": "off"},
                                                                  "score": {"status": "eligible", "eligible": True,
                                                                            "rate": 1.5, "wall_s": 60}},
                                                          "def": {"stage": "one_factor", "settings": {"guards": "all"},
                                                                  "score": {"status": "guard_invalid"}}}}),
        "tt3-guards-l4-wide/eval.json": {"status": "measured", "pi": {"tp": 9, "fp": 1, "tn": 8, "fn": 2,
                                                                      "invalid": 0, "unavailable": 1}},
    }.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        write_json_durably(root / path, value)
    analysis = {"version": 1, "status": "ok", "fractions": {"model": 0.7, "tool": 0.2, "unexplained": 0.1},
                "category_ns": {"model": 7, "tool": 2, "unexplained": 1}, "attributed_fraction": 0.9,
                "unexplained_ns": 1, "excluded": []}
    data = json.dumps(analysis).encode()
    objects = root / "analysis" / "run" / "objects"
    objects.mkdir(parents=True)
    sha = __import__("hashlib").sha256(data).hexdigest()
    (objects / sha).write_bytes(data)
    write_json_durably(root / "analysis" / "run" / "checkpoint.json",
                       {"version": 1, "entries": {"analysis.json": {"sha256": sha, "bytes": len(data)}}})
    unit_file = root / "tt5-final-l4-wide" / "units" / "baseline-medium-101.json"
    unit_file.parent.mkdir(parents=True)
    unit_file.write_text('{"unit": true}')
    value = json.loads(json.dumps(final))
    value.update(evidence_class="live" if live else "cpu_control", gpu="l4", shape="wide")
    value["units"][0]["records"] = [{"path": "units/baseline-medium-101.json", "sha256": digest(unit_file)}]
    value["verdict"]["reasons"] = ["<script>alert('x')</script>"]
    value["episodes"][0]["first_failing"] = "=HYPERLINK(\"http://example.invalid\")"
    drive = root / "tt5-final-l4-wide" / "final.json"
    write_json_durably(drive, checkpoint(value))
    local = tmp_path / "local" / "final.json"
    local.parent.mkdir(parents=True)
    local.write_bytes(drive.read_bytes())
    return root, drive, local, value


def test_results_are_refused_without_live_evidence_and_nothing_is_written(tmp_path, final):
    root, drive, local, _ = tree(tmp_path, final, live=False)
    with pytest.raises(NoLiveEvidence, match="final_phase"):
        write_results(tmp_path / "out", records=root, final=drive, local_final=local)
    assert not (tmp_path / "out").exists()
    root2, drive2, _, _ = tree(tmp_path / "second", final)
    with pytest.raises(NoLiveEvidence, match="drive_mirror"):
        write_results(tmp_path / "out", records=root2, final=drive2)


def test_the_live_report_set_reads_every_value_from_records(tmp_path, final):
    root, drive, local, value = tree(tmp_path, final)
    written = write_results(tmp_path / "out", records=root, final=drive, local_final=local)
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == sorted(RESULT_FILES)
    assert written["live"]["live"] and not written["control"]
    metrics = json.loads(written["paths"]["metrics.json"].read_text())
    assert metrics["verdict"] == value["verdict"] and metrics["timing"]["decision"] == value["timing"]["decision"]
    results = written["paths"]["RESULTS.md"].read_text()
    for section in range(1, 11):
        assert f"## {section}. " in results
    assert "Telltale results (from retained live records)" in results and "CPU CONTROL" not in results
    assert "telltale-final-gate | 5 | complete" in results and "attributed fraction 0.9" in results
    assert "target ≥ 0.95, never asserted without records" in results and "1.5x goodput" in results
    goodput = written["paths"]["goodput.svg"].read_text()
    assert ">96<" in goodput and ">162<" in goodput  # 60 * 16 / 10 min and 60 * 18 / (400 s) for the unit
    assert "model" in written["paths"]["where_time_goes.svg"].read_text()
    html = written["paths"]["report.html"].read_text()
    assert "<script>alert" not in html and "&lt;script&gt;alert" in html
    assert "<link" not in html and "src=" not in html and "<script src" not in html
    data = html.split('<script type="application/json" id="telltale-data">')[1].split("</script>")[0]
    assert "<" not in data and json.loads(data)["verdict"]["status"] == value["verdict"]["status"]
    with written["paths"]["episodes.csv"].open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(value["episodes"]) and rows[0]["first_failing"].startswith("'=")
    with written["paths"]["timing_pairs.csv"].open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == len(value["timing_pairs"])
    with written["paths"]["candidates.csv"].open(newline="") as stream:
        candidates = {row["config_sha256"]: row for row in csv.DictReader(stream)}
    assert candidates["def"]["status"] == "guard_invalid" and candidates["abc"]["rate"] == "1.5"
    with written["paths"]["guards.csv"].open(newline="") as stream:
        guards = list(csv.DictReader(stream))
    assert guards == [{"record": "tt3-guards-l4-wide/eval.json", "path": "/pi", "tp": "9", "fp": "1", "tn": "8",
                       "fn": "2", "invalid": "0", "unavailable": "1"}]
    coverage = json.loads(written["paths"]["coverage.json"].read_text())
    assert coverage["cells"]["telltale-tuning-matrix"]["status"] == "complete"


def test_control_reports_have_control_names_and_refuse_live_records(tmp_path, final):
    root, drive, _, _ = tree(tmp_path, final, live=False)
    written = write_control_report(tmp_path / "control", records=root, final=drive)
    names = sorted(path.name for path in (tmp_path / "control").iterdir())
    assert "RESULTS.md" not in names and "CONTROL_REPORT.md" in names and all(n.startswith("CONTROL_") for n in names)
    assert "No number below is a measurement" in written["paths"]["RESULTS.md"].read_text()
    live_root, live_drive, _, _ = tree(tmp_path / "live", final)
    with pytest.raises(ValueError, match="write_results"):
        write_control_report(tmp_path / "nope", records=live_root, final=live_drive)
