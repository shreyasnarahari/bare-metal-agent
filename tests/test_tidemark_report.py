"""The record-only ablation report: partial runs, untested and ineligible cells, did-not-fit, unpaired ids, and links."""

import csv
import json
import shutil
from pathlib import Path

import pytest

from tidemark.eval.ablation_gate import cpu_run
from tidemark.eval.report import ablation_summary, collect_ablation, main, render_ablation_markdown, success_svg, write_ablation_report
from tidemark.eval.runner import MODES

TASKS = ("tm7_large_log_minified_long_line", "tm7_memory_courier_n05")


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    run = cpu_run(tmp_path_factory.mktemp("report-run"), TASKS, run_id="report-test")
    return Path(run["root"]) / "run"


def test_a_complete_run_reports_raw_counts_did_not_fit_negative_results_and_links(run_dir, tmp_path):
    paths = write_ablation_report({"t4": run_dir}, tmp_path / "out")
    assert all(Path(path).exists() for path in paths.values())
    summary = json.loads(Path(paths["summary_json"]).read_text())
    t4 = summary["by_gpu"]["t4"]
    assert t4["status"] == "run" and t4["units_scored"] == t4["units_expected"] == 2 * len(MODES)
    naive = t4["success"]["naive_truncate"]
    assert naive["outcomes"].get("did_not_fit") == 1 and naive["excluded"] == {"tm7_large_log_minified_long_line": "did_not_fit"}
    assert naive["denominator"] == 1  # did_not_fit stays out of the denominator
    assert t4["success"]["sliding_window"]["numerator"] == 0  # a negative result is shown, not hidden
    pair = t4["paired"]["shaped minus naive_truncate"]
    assert pair["unpaired"] == {"tm7_large_log_minified_long_line/base/r0": "naive_truncate: did_not_fit"}
    markdown = Path(paths["report_md"]).read_text()
    assert "naive_truncate | 0% (0/1;" in markdown and "## l4" in markdown and "untested: no ablation records" in markdown
    assert "journals/" in markdown and "First failures" in markdown and "prefill" in markdown
    failure = next(f for f in t4["first_failures"] if f["outcome"] == "did_not_fit")
    assert failure["first_failure"]["event"] == "episode_finished" and failure["journal"].startswith("journals/ep_")
    with Path(paths["units_csv"]).open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2 * len(MODES) and {row["gpu"] for row in rows} == {"t4"}
    assert any(row["outcome"] == "did_not_fit" and row["task_success"] == "" for row in rows)
    untested_l4 = [c for c in summary["cells"] if c["gpu"] == "l4"]
    assert len(untested_l4) == 2 * len(MODES) and {c["status"] for c in untested_l4} == {"untested"}


def test_partial_runs_and_ineligible_ids_stay_visible(run_dir, tmp_path):
    partial = tmp_path / "partial"
    shutil.copytree(run_dir, partial)
    removed = sorted((partial / "units").glob("u_*.json"))[:3]
    for path in removed:
        path.unlink()
    spec_path = next(path for path in partial.glob("*.json") if path.stem == "report-test")
    spec = json.loads(spec_path.read_text())
    spec["ineligible"] = {"tm7_large_html_long_article": "context_ineligible: the pinned request needs 99999 tokens"}
    spec_path.write_text(json.dumps(spec))
    summary = ablation_summary({"t4": collect_ablation(partial)}, expected_gpus=("t4",))
    t4 = summary["by_gpu"]["t4"]
    assert t4["units_scored"] == 2 * len(MODES) - 3 and t4["untested_units"] == 3
    assert sum(1 for c in summary["cells"] if c["status"] == "untested") == 3
    ineligible = [c for c in summary["cells"] if c["status"] == "ineligible"]
    assert len(ineligible) == len(MODES) and all("context_ineligible" in c["reason"] for c in ineligible)
    markdown = render_ablation_markdown(summary)
    assert "Ineligible (every row): tm7_large_html_long_article" in markdown and "untested 3" in markdown
    assert "Untested cells: 3; ineligible cells: 7." in markdown


def test_the_chart_names_its_data_and_marks_missing_runs(run_dir):
    summary = ablation_summary({"t4": collect_ablation(run_dir)})
    svg = success_svg(summary)
    assert "<title id=\"ab-title\">Task success by context mode</title>" in svg and "95% Wilson" in svg
    assert "naive_truncate" in svg and "n=1" in svg and "prefers-color-scheme: dark" in svg
    empty = success_svg(ablation_summary({}))
    assert "untested: no ablation records" in empty


def test_the_cli_writes_the_ablation_report(run_dir, tmp_path, capsys):
    assert main(["--ablation", f"t4={run_dir}", "--out", str(tmp_path / "cli")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert Path(printed["report_md"]).exists() and Path(printed["success_svg"]).exists()
