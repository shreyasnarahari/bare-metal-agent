"""The part 5 report: written from retained records only, never from CPU fixtures alone; every cell kept."""

import csv
import json
from pathlib import Path

import pytest

from waypoint.eval import report as rp
from waypoint.eval.live import unsupported_summary
from waypoint.eval.runner import run_matrix
from waypoint_support import matrix_run_mode, six_mode_matrix, suite


def write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return path


def gpu_folder(root: Path, *, evidence: str) -> Path:
    """A GPU's Waypoint folder: capacity/parity records and a matrix summary over real CPU six-mode runs."""
    gpu = root / "t4" / "waypoint"
    matrix_root = gpu / "matrix" / "m5-matrix"
    manifests, _, matrix, mirror = six_mode_matrix(matrix_root, evidence=evidence)
    run_matrix(matrix, run_dir=matrix_root, suite=suite(), mode_manifests=manifests,
               run_mode=matrix_run_mode(matrix_root, manifests), mirror=mirror)
    write(gpu / "capacity" / "wide-abc123.json", {"serving": {"per_slot_context": 16384, "total_slots": 2,
                                                              "total_context": 32768, "kv_cache": "q8_0", "flash_attn": True}})
    write(gpu / "parity" / "run.json", {"passed": True, "model": {"repo": "Qwen/Qwen3-8B-GGUF", "file": "Qwen3-8B-Q4_K_M.gguf",
                                                                  "revision": "r" * 40, "gguf_sha256": "g" * 64}})
    write(gpu / "matrix" / "t4-wide-pinned.json", {
        "status": "complete", "evidence": evidence, "policy": "pinned", "matrix_run_id": "m5-matrix",
        "matrix_dir": "matrix/m5-matrix", "mode_runs": {mode: f"matrix/m5-matrix/{mode}" for mode in manifests},
        "phase_wall_s": {mode: 60.0 for mode in manifests},
        "utilization": {"dag": {"gpu_slot_occupancy_median": 0.8, "gpu_slot_occupancy_samples": 12,
                                "cpu_ready_utilization_median": 0.5, "cpu_ready_samples": 9}, "react": None}})
    write(gpu / "textcraft" / "t4-wide.json", {"status": "complete", "evidence": evidence, "selection": "seeds",
                                               "curve": {"seeds": [0, 1], "points": [
                                                   {"max_depth": 1, "successes": 0, "scored": 2, "interval": [0, 0.66],
                                                    "decomposed": 0, "model_calls": 6},
                                                   {"max_depth": 2, "successes": 1, "scored": 2, "interval": [0.09, 0.9],
                                                    "decomposed": 1, "model_calls": 11}]}})
    write(gpu / "travelplanner" / "t4-wide.json", unsupported_summary("travelplanner", "unsupported:no_isolated_evaluation_environment"))
    return gpu


def test_no_results_file_is_written_from_cpu_records_or_missing_folders(tmp_path):
    gpu = gpu_folder(tmp_path, evidence="cpu_scripted_control_plane")
    out = tmp_path / "results"
    with pytest.raises(rp.NoLiveRecords):
        rp.write_results({"t4": gpu, "l4": None}, out)
    with pytest.raises(rp.NoLiveRecords):
        rp.write_results({"t4": None, "l4": tmp_path / "nowhere"}, out)
    assert not (out / "RESULTS.md").exists()


def test_the_report_is_generated_from_records_with_every_cell_and_gpu_coverage(tmp_path):
    gpu = gpu_folder(tmp_path, evidence="live")
    out = tmp_path / "results"
    written = rp.write_results({"t4": gpu, "l4": None}, out)
    assert written["live_gpus"] == ["t4"]
    for name in ("RESULTS.md", "units.csv", "nodes.csv", "plan_versions.csv", "metrics.json", "utilization.svg",
                 "success_vs_calls.svg"):
        assert (out / name).exists(), name
    units = list(csv.DictReader((out / "units.csv").open()))
    assert len(units) == 8 and {u["mode"] for u in units} == {"react", "plan_solve", "rewoo", "dag", "adapt", "waypoint"}
    assert {u["variant"] for u in units if u["mode"] == "react"} == {"clean", "explicit_transient", "implicit_transient"}
    nodes = list(csv.DictReader((out / "nodes.csv").open()))
    assert nodes and all(n["mode"] != "react" for n in nodes) and {n["node_id"] for n in nodes} >= {"n1", "task"}
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["gpus"]["l4"]["status"] == "not_run"
    block = metrics["gpus"]["t4"]["matrix"][0]
    assert block["unsupported_cells"] == 10 and block["quality"]["by_mode"]["waypoint"]["successes"] == 1
    assert block["pairs_vs_waypoint"]["dag"]["pairs"] == 1 and len(block["pairs_vs_waypoint"]["dag"]["unpaired"]) == 2
    assert block["cost"]["dag"]["correct_per_minute"] == pytest.approx(1.0)

    text = (out / "RESULTS.md").read_text()
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {i}" for i in range(1, 10)]
    assert "| own_matrix | `waypoint-own-matrix` | complete |" in text.replace(" | not_run |", " |")
    assert "travelplanner**: `unsupported` (unsupported:no_isolated_evaluation_environment)" in text
    assert "worfbench**: `not_run`" in text and "**l4**: no live records (`not_run`)" in text
    assert "depth 2: 1/2" in text and "16384 x 2 slots = total 32768" in text
    references = text.split("## 9.")[1]
    assert "github.com/archiki/ADaPT" in references and "github.com" not in text.split("## 9.")[0]

    utilization = (out / "utilization.svg").read_text()
    assert utilization.startswith("<svg") and "95% slot target" in utilization and "no samples" in utilization
    assert "prefers-color-scheme: dark" in utilization and "<title>" in utilization
    scatter = (out / "success_vs_calls.svg").read_text()
    assert scatter.count("<circle") == 6
    assert "calls/unit" in scatter


def test_the_svg_helpers_never_draw_a_missing_value_as_zero():
    svg = rp.utilization_svg([{"label": "t4 pinned dag", "slot": None, "cpu": 0.0, "cpu_samples": 3}])
    assert "no samples" in svg and "median 0.000 over 3 samples" in svg
    assert rp.success_calls_svg([{"gpu": "t4", "mode": "dag", "series": 0, "rate": None, "interval": None,
                                  "successes": 0, "denominator": 0, "calls_per_unit": None}]).count("<circle") == 0


def test_the_scatter_legend_follows_each_gpus_series():
    points = [{"gpu": gpu, "mode": "dag", "series": series, "rate": 0.5, "interval": [0.2, 0.8], "successes": 1,
               "denominator": 2, "calls_per_unit": 3.0} for gpu, series in (("t4", 0), ("l4", 1))]
    svg = rp.success_calls_svg(points)
    legend = svg.split("</text>", 1)[1]
    assert legend.index('class="s1"') < legend.index(">t4<") < legend.index('class="s2"') < legend.index(">l4<")
