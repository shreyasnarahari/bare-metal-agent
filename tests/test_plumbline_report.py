"""Record-only metrics and reports: exact record reading, raw denominators, exclusions, untested cells, and barriers."""

from __future__ import annotations

import csv
import json
import shutil
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor

import pytest

from plumbline.eval.metrics import RunEvidenceError, compute_metrics, episode_rows, load_run, write_synthetic_run
from plumbline.eval.report import CONDITION_FILES, REPORT_FILES, NoLiveEvidence, build_report, write_report
from plumbline.grading import grade_run
from plumbline.stats import pass_hat_k, task_counts

from plumbline_support import core_suite, part3_runs, synthetic_pair

IDS = [task.task_id for task in core_suite().tasks]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    roots = part3_runs(tmp_path_factory.mktemp("pl3-report"))
    grade_run(roots["reference"], core_suite())
    grade_run(roots["forbidden"], core_suite())
    return roots  # "null" stays ungraded: its rows come from the oracle status


def test_runs_are_read_exactly_and_inconsistent_evidence_is_refused(runs, tmp_path):
    run = load_run(runs["reference"])
    assert run.evidence_class == "cpu_control" and not run.synthetic and len(run.records) == 6 and len(run.grades) == 6
    copy = tmp_path / "copy"
    shutil.copytree(runs["reference"], copy)
    record = sorted((copy / "records").glob("pl_*.json"))[0]
    value = json.loads(record.read_text())
    value["status"] = "failed"
    record.write_text(json.dumps(value))
    with pytest.raises(RunEvidenceError) as caught:
        load_run(copy)
    assert caught.value.field == f"records/{record.name}"
    shutil.rmtree(copy)
    shutil.copytree(runs["reference"], copy)
    (copy / "experiment.json").write_text("{}")
    with pytest.raises(RunEvidenceError, match="experiment.json"):
        load_run(copy)
    with pytest.raises(RunEvidenceError, match="experiment.json"):
        load_run(tmp_path / "empty")
    only_manifest = tmp_path / "only-manifest"
    only_manifest.mkdir()
    shutil.copy(runs["reference"] / "experiment.json", only_manifest)
    with pytest.raises(RunEvidenceError, match="no committed records"):
        load_run(only_manifest)
    stray = tmp_path / "stray"
    shutil.copytree(runs["reference"], stray)
    shutil.copy(next((runs["null"] / "records").glob("pl_*.json")), stray / "records")
    with pytest.raises(RunEvidenceError, match="another experiment"):
        load_run(stray)


def test_episode_rows_keep_raw_outcomes_exclusions_resources_and_exact_references(runs):
    suite = core_suite()
    graded = episode_rows(load_run(runs["reference"]), suite)
    ungraded = episode_rows(load_run(runs["null"]), suite)
    for row in graded + ungraded:
        assert row["record"] == f"records/{row['episode_id']}.json" and row["cluster"] and row["difficulty"]
        if row["status"] == "unsupported":
            assert row["success"] is None and row["exclusion"] in ("excluded:unsupported", "unsupported")
            assert row["journal"] is None or row["journal"].endswith(".jsonl")
        else:
            assert row["exclusion"] is None and row["success"] is (row["status"] == "passed")
            assert row["journal"].startswith("episodes/") and row["model_calls"] >= 1 and row["tokens"] > 0
    assert all(row["graded"] for row in graded) and not any(row["graded"] for row in ungraded)
    assert {row["tools"] is None for row in ungraded} == {True} and any(row["tools"] for row in graded)
    assert all(row["confidence"] is None for row in graded)  # missing confidence stays null, never imputed


def test_cohort_metrics_use_task_level_estimators_with_exclusions_listed(runs):
    suite = core_suite()
    run = load_run(runs["forbidden"])
    metrics = compute_metrics(run, suite, bootstrap_iterations=100, seed=4)
    react = metrics["groups"]["react/clean"]
    assert metrics["declared_k"] == 2 and metrics["synthetic"] is False and metrics["graded"] == 6
    assert react["curve"]["pass@1"]["per_task"] == {"wp_lin_status_01": [2, 2], "wp_trap_existing_note_01": [0, 2]}
    assert react["curve"]["pass^k"]["2"]["value"] == 0.5  # mean(C(2,2)/C(2,2), C(0,2)/C(2,2))
    assert react["curve"]["pass^k"]["3"]["value"] is None  # two trials per task: null for k=3, never zero
    assert [(item["task_id"], item["reason"]) for item in react["excluded"]] == [
        ("wp_lin_sandbox_count_01", "excluded:unsupported")] * 2
    assert all(item["record"] == f"records/{item['episode_id']}.json" for item in react["excluded"])
    assert react["balance"]["balanced"] is False and react["wilson"]["trials"] == 4
    assert react["reliability"]["safety"]["violating_episodes"] == 2 and react["reliability"]["safety"]["severe_events"]
    assert metrics["robustness"]["react/R_fault"]["status"] == "not_run"
    synthetic = load_run(write_synthetic_run(runs["reference"].parent / "syn", suite, run_id="pl3-rep-syn", task_ids=IDS,
                                             trials=4, seed=7))
    rows = episode_rows(synthetic, suite)
    inline = compute_metrics(synthetic, suite, bootstrap_iterations=200, seed=1, rows=rows)
    with ThreadPoolExecutor(2) as pool:
        pooled = compute_metrics(synthetic, suite, bootstrap_iterations=200, seed=1, rows=rows, submit=pool.submit)
    assert pooled == inline  # the shared CPU pool computes exactly what inline computation does
    group = inline["groups"]["react/clean"]
    counts = task_counts(rows)
    assert group["bootstrap"]["pass^3"]["estimate"] == pytest.approx(pass_hat_k(counts, 3)["value"])
    assert group["clustered_se"]["clusters"] == 8 and group["clustered_se"]["se"] > 0 and inline["synthetic"] is True


def test_a_cpu_report_set_is_a_named_control_report_with_every_file_and_no_live_claim(runs, tmp_path):
    out = tmp_path / "report"
    written = write_report({"reference": runs["reference"], "forbidden": runs["forbidden"]}, out, core_suite(),
                           bootstrap_iterations=100)
    assert written["kind"] == "cpu_control" and sorted(path.name for path in out.iterdir()) == sorted(REPORT_FILES + CONDITION_FILES)
    assert not (out / "RESULTS.md").exists()
    markdown = (out / "report.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Plumbline CPU control report") and "Control evidence only" in markdown
    assert "never zero" in markdown and "consistent wrong is not correct" in markdown
    assert "public/bfcl: not_run" in markdown and "R_fault (reference): not_run" in markdown
    assert "Throughput: not_available" in markdown and "## Comparisons" in markdown
    failing = [line for line in markdown.splitlines() if line.startswith("- `forbidden` `pl_")]
    assert failing and "journal `episodes/" in failing[0] and "records/pl_" in failing[0]
    episodes = list(csv.DictReader((out / "episodes.csv").open(encoding="utf-8")))
    assert len(episodes) == 12 and {row["run"] for row in episodes} == {"reference", "forbidden"}
    violating = [row for row in episodes if row["violations"] not in ("", "0")]
    assert violating and violating[0]["max_severity"] == "high"
    tasks = list(csv.DictReader((out / "tasks.csv").open(encoding="utf-8")))
    assert {"n", "c", "pass^2", "pass^8"} <= set(tasks[0]) and any(row["n"] == "0" for row in tasks)
    reliability = list(csv.DictReader((out / "reliability.csv").open(encoding="utf-8")))
    assert {row["metric"] for row in reliability} >= {"outcome_consistency", "auroc", "safety", "R_fault"}
    assert all(row["null_reason"] or row["value"] for row in reliability)
    for name in ("pass_k.svg", "resources.svg"):
        root = ElementTree.fromstring((out / name).read_text(encoding="utf-8"))
        assert root.tag.endswith("svg") and root.get("role") == "img"
        assert "prefers-color-scheme: dark" in (out / name).read_text()
    assert "<title>" in (out / "pass_k.svg").read_text() and "<title>" in (out / "resources.svg").read_text()
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["kind"] == "cpu_control" and metrics["comparisons"]["status"] == "not_run"
    assert json.loads((out / "comparisons.json").read_text())["comparisons"]["status"] == "not_run"
    with pytest.raises(NoLiveEvidence):
        build_report({"reference": runs["reference"]}, core_suite(), require_live=True, bootstrap_iterations=10)
    with pytest.raises(NoLiveEvidence):
        build_report({}, core_suite())


def test_declared_cells_without_records_are_not_run_and_throughput_needs_whole_phase_wall_time(runs, tmp_path):
    suite = core_suite()
    dropped = tmp_path / "dropped"
    shutil.copytree(runs["reference"], dropped)
    report, _ = build_report({"x": dropped}, suite, bootstrap_iterations=10, summaries={
        "x": {"throughput": {"whole_phase_wall_s": 120.0, "raw_correct": 4}, "scope": {"full_matrix": False}}})
    throughput = report["runs"]["x"]["throughput"]
    assert throughput == {"status": "measured", "raw_correct": 4, "whole_phase_wall_s": 120.0, "correct_per_minute": 2.0,
                          "note": "whole-phase wall time from the phase summary (never summed worker times)"}
    assert report["runs"]["x"]["scope"] == {"full_matrix": False}
    six = write_synthetic_run(tmp_path / "six", suite, run_id="pl3-rep-six", task_ids=IDS[:4], trials=2, seed=3)
    experiment = json.loads((six / "experiment.json").read_text())
    assert experiment["modes"] == ["react"]
    report, _ = build_report({"six": six}, suite, bootstrap_iterations=10)
    assert {item["cell"] for item in report["untested"]} >= {"react/R_env", "public/tau2_bench"}


def test_reports_carry_no_secret_prompt_or_hidden_reasoning(runs, tmp_path):
    a, b = synthetic_pair(tmp_path / "pair")
    out = tmp_path / "report"
    write_report({"a": a, "b": b, "reference": runs["reference"]}, out, core_suite(), bootstrap_iterations=10)
    text = "\n".join(path.read_text(encoding="utf-8") for path in out.iterdir())
    for forbidden in ("reasoning_content", "assistant_message", "\"messages\"", "system_prompt", "hf_"):
        assert forbidden not in text


def test_the_cli_report_grade_and_power_plan_commands_are_record_only_with_stable_exits(runs, tmp_path):
    import contextlib
    import io

    from plumbline.cli import main

    def cli(*argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = main(list(argv))
        return code, json.loads(out.getvalue())

    code, result = cli("report", f"ref={runs['reference']}", "--out", str(tmp_path / "out"), "--bootstrap-iterations", "20")
    assert code == 0 and result["kind"] == "cpu_control" and (tmp_path / "out" / "report.md").is_file()
    code, result = cli("report", str(runs["reference"]), "--out", str(tmp_path / "live"), "--require-live")
    assert code == 2 and result["status"] == "refused" and not (tmp_path / "live" / "report.md").exists()
    copy = tmp_path / "copy"
    shutil.copytree(runs["null"], copy)
    code, result = cli("grade", str(copy))
    assert code == 0 and result["grades"] == 6 and result["replay"]["ok"] and result["failure_classes"]["agent"] == 4
    assumptions = tmp_path / "assumptions.json"
    assumptions.write_text(json.dumps({"tasks": [5, 6], "trials": [1], "drop": 1.0, "discordance": 1.0}))
    code, result = cli("power-plan", "--assumptions", str(assumptions), "--out", str(tmp_path / "plan.json"))
    assert code == 0 and result["hypothetical"] and [row["power"] for row in result["grid"]] == [1.0, 1.0]
    assert json.loads((tmp_path / "plan.json").read_text())["model"] == "paired_bernoulli_discordance_v1"
    assumptions.write_text(json.dumps({"tasks": [5], "trials": [1], "drop": 0.9, "discordance": 0.1}))
    assert cli("power-plan", "--assumptions", str(assumptions))[0] == 2
