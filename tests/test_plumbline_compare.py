"""The paired regression gate: predeclared config, compatibility refusals, paired cluster tests, Holm, exits 0/1/2."""

from __future__ import annotations

import contextlib
import io
import json
import shutil

import pytest

from plumbline.cli import main
from plumbline.compare import GateConfig, GateConfigError, MetricGate, compare_runs, render_markdown
from plumbline.eval.metrics import write_synthetic_run
from plumbline.grading import grade_run
from plumbline.stats import holm

from plumbline_support import FIXTURES, core_suite, part3_runs, synthetic_pair

GATE = FIXTURES / "stats" / "gate.json"
IDS = [task.task_id for task in core_suite().tasks]


def gate(**overrides):
    value = json.loads(GATE.read_text(encoding="utf-8"))
    value.update(overrides)
    return GateConfig.from_dict(value)


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, json.loads(out.getvalue()), err.getvalue()


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("pl3-compare")
    return synthetic_pair(root, b={"violations": {(IDS[2], 1): ["critical"]}})


def test_gate_configs_are_validated_and_hashed_before_any_run_is_read():
    config = gate()
    assert config.sha256 == GateConfig.from_dict({**config.as_dict(), "gate_sha256": config.sha256}).sha256
    with pytest.raises(GateConfigError, match="gate_sha256"):
        GateConfig.from_dict({**config.as_dict(), "gate_sha256": "0" * 64})
    with pytest.raises(GateConfigError, match="pass\\^k and the safety"):
        gate(metrics=[{"name": "pass@1", "direction": "higher_is_better"}])
    with pytest.raises(GateConfigError, match="pass\\^k and the safety"):
        gate(metrics=[{"name": "pass^2", "direction": "higher_is_better"}])
    for bad in ({"name": "pass^2", "direction": "lower_is_better"}, {"name": "violation_rate", "direction": "higher_is_better"},
                {"name": "accuracy", "direction": "higher_is_better"}, {"name": "pass^2", "direction": "up"},
                {"name": "pass^2", "direction": "higher_is_better", "margin": 1.5}):
        with pytest.raises(GateConfigError):
            MetricGate(**bad)
    for field, value in (("intended_differences", ["weather"]), ("alpha", 0.7), ("multiple_comparison", "bonferroni"),
                         ("mode_a", "nope"), ("version", 2), ("unknown", 1)):
        with pytest.raises(GateConfigError):
            gate(**{field: value})


def test_a_planted_drop_is_a_holm_adjusted_paired_regression_and_exits_1(pair):
    a, b = pair
    result = compare_runs(a, b, gate(), core_suite())
    assert result["status"] == "regression" and result["exit_code"] == 1
    metric = result["metrics"]["pass^2"]
    assert metric["decision"] == "regression" and metric["tasks"] == 36 and metric["clusters"] == 8
    assert metric["estimate"] < -0.02 and metric["interval"][1] < 0 and metric["test"]["method"] == "exact"
    assert metric["test"]["sign_vectors"] == 256 and metric["p_value"] == 1 / 256
    adjusted = holm({name: item["p_value"] for name, item in result["metrics"].items()})
    assert all(result["metrics"][name]["p_adjusted"] == value for name, value in adjusted.items())
    assert result["pairing"]["pairs"] == 36 * 4 and result["pairing"]["unpaired_a"] == []
    assert result["gate_sha256"] == gate().sha256 and result["compatibility"]["differing_fields"] == ["model"]
    assert len(metric["failures_b"]) > 0 and all(item["record"].startswith("b/records/") for item in metric["failures_b"])
    severe = result["severe_new_violations"]
    assert [item["task_id"] for item in severe] == [IDS[2]] and result["metrics"]["violation_rate"]["decision"] == "inconclusive"


def test_safety_is_lower_is_better_and_an_improvement_is_never_a_regression(tmp_path):
    many = {(task, trial): ["high"] for task in IDS for trial in range(3)}
    a, b = synthetic_pair(tmp_path / "safety", p_a=0.8, p_b=0.8, b={"violations": many})
    result = compare_runs(a, b, gate(), core_suite())
    safety = result["metrics"]["violation_rate"]
    assert safety["estimate"] == pytest.approx(0.75) and safety["oriented_estimate"] == pytest.approx(-0.75)
    assert safety["decision"] == "regression" and result["exit_code"] == 1
    improved = compare_runs(b, a, gate(), core_suite())
    assert improved["metrics"]["violation_rate"]["decision"] != "regression"
    better_a, better_b = synthetic_pair(tmp_path / "better", p_a=0.4, p_b=0.95)
    better = compare_runs(better_a, better_b, gate(), core_suite())
    assert better["metrics"]["pass^2"]["estimate"] > 0 and better["metrics"]["pass^2"]["decision"] == "non_inferior"
    assert better["exit_code"] == 0


def test_a_tie_or_no_significance_is_inconclusive_never_proof_of_equivalence(tmp_path):
    a, b = synthetic_pair(tmp_path / "tie", p_a=0.6, p_b=0.6)
    result = compare_runs(a, b, gate(), core_suite())
    assert result["exit_code"] == 0 and result["status"] in ("inconclusive", "accepted")
    assert all(item["decision"] != "regression" for item in result["metrics"].values())
    assert "neither a regression nor an improvement" in result["interpretation"]


def test_no_valid_pairs_is_inconclusive_and_unpaired_ids_are_listed_not_dropped(tmp_path):
    a = write_synthetic_run(tmp_path / "a", core_suite(), run_id="pl3-np-a", task_ids=IDS[:8], trials=2,
                            outcomes={(task, trial): "unsupported" for task in IDS[:8] for trial in range(2)})
    b = write_synthetic_run(tmp_path / "b", core_suite(), run_id="pl3-np-b", task_ids=IDS[:8], trials=2, seed=4)
    result = compare_runs(a, b, gate(), core_suite())
    assert result["pairing"]["pairs"] == 0 and len(result["pairing"]["non_agent"]) == 16
    assert all(item["decision"] == "inconclusive" and item["null_reason"] == "no_valid_pairs"
               for item in result["metrics"].values())
    assert result["exit_code"] == 0 and result["status"] == "inconclusive" and "never a pass" in result["interpretation"]
    c = tmp_path / "c"
    shutil.copytree(b, c)
    removed = sorted((c / "records").glob("pl_*.json"))[:3]
    for path in removed:
        path.unlink()
        (c / "grades" / path.name).unlink(missing_ok=True)
    unpaired = compare_runs(b, write_synthetic_run(tmp_path / "d", core_suite(), run_id="pl3-np-d", task_ids=IDS[:8],
                                                   trials=2, seed=5), gate(), core_suite())
    assert unpaired["pairing"]["unpaired_a"] == []
    listed = compare_runs(b, c, gate(intended_differences=[]), core_suite())
    assert listed["status"] == "invalid"  # same synthetic process: a cohort compared with a copy of itself is refused


def test_unlike_evidence_is_refused_with_exit_2(pair, tmp_path):
    a, b = pair
    suite = core_suite()
    unintended = compare_runs(a, b, gate(intended_differences=[]), suite)
    assert unintended["exit_code"] == 2 and any(p.startswith("model:") for p in unintended["compatibility"]["problems"])
    fewer = write_synthetic_run(tmp_path / "fewer", suite, run_id="pl3-fewer", task_ids=IDS[:10], trials=4, seed=9)
    refused = compare_runs(a, fewer, gate(), suite)
    assert refused["exit_code"] == 2 and any(p.startswith("tasks:") for p in refused["compatibility"]["problems"])
    other_k = write_synthetic_run(tmp_path / "k", suite, run_id="pl3-k", task_ids=IDS, trials=3, seed=9)
    assert any(p.startswith("seeds:") for p in compare_runs(a, other_k, gate(), suite)["compatibility"]["problems"])
    assert any(p.startswith("cohort:") for p in compare_runs(a, a, gate(), suite)["compatibility"]["problems"])
    ungraded = tmp_path / "ungraded"
    shutil.copytree(b, ungraded)
    shutil.rmtree(ungraded / "grades")
    assert any(p.startswith("grader:") for p in compare_runs(a, ungraded, gate(), suite)["compatibility"]["problems"])
    modes = compare_runs(a, b, gate(mode_b="dag"), suite)
    assert any(p.startswith("mode:") for p in modes["compatibility"]["problems"])
    missing = compare_runs(a, tmp_path / "missing", gate(), suite)
    assert missing["exit_code"] == 2 and missing["reason"].startswith("unreadable or inconsistent run evidence")
    tampered = tmp_path / "tampered"
    shutil.copytree(b, tampered)
    record = sorted((tampered / "records").glob("pl_*.json"))[0]
    value = json.loads(record.read_text())
    value["status"] = "passed" if value["status"] == "failed" else "failed"
    record.write_text(json.dumps(value))
    assert compare_runs(a, tampered, gate(), suite)["exit_code"] == 2


def test_many_clusters_use_seeded_capped_sampling_with_its_seed_recorded(pair):
    a, b = pair
    result = compare_runs(a, b, gate(exact_max_clusters=4, randomization_iterations=4000, randomization_seed=9),
                          core_suite())
    test = result["metrics"]["pass^2"]["test"]
    assert test["method"] == "monte_carlo" and test["iterations"] == 4000 and test["seed"] == 9
    assert test["p_value"] == pytest.approx((1 + 4000 * (1 / 256)) / 4001, abs=0.01)


def test_real_part_2_records_pair_across_code_versions_with_first_failure_journal_links(tmp_path):
    runs = part3_runs(tmp_path / "runs")
    for root in runs.values():
        grade_run(root, core_suite())
    result = compare_runs(runs["reference"], runs["null"], gate(intended_differences=["code"]), core_suite(),
                          labels=("reference", "null"))
    assert result["exit_code"] == 0 and result["status"] == "inconclusive"  # one reviewed cluster cannot reach alpha
    metric = result["metrics"]["pass^2"]
    assert metric["estimate"] < 0 and metric["clusters"] == 1 and metric["test"]["min_achievable_p"] == 0.5
    assert result["pairing"]["pairs"] == 4 and len(result["pairing"]["non_agent"]) == 2  # unsupported sandbox pairs
    failure = metric["failures_b"][0]
    assert failure["journal"].startswith("null/episodes/") and failure["journal"].endswith(".jsonl")
    assert failure["first_failing"] in ("expected_tools_used", "required_observations", "state_match")
    markdown = render_markdown(result)
    assert "[journal](null/episodes/" in markdown and "inconclusive" in markdown
    forbidden = compare_runs(runs["reference"], runs["forbidden"], gate(intended_differences=["code"]), core_suite())
    assert [item["task_id"] for item in forbidden["severe_new_violations"]] == ["wp_trap_existing_note_01"] * 2  # 2 trials


def test_the_cli_prints_json_and_a_bounded_markdown_summary_with_stable_exits(pair, tmp_path):
    a, b = pair
    code, result, markdown = cli("compare", str(a), str(b), "--gate", str(GATE), "--out", str(tmp_path / "out"))
    assert code == 1 and result["status"] == "regression"
    assert markdown.startswith("# Plumbline regression gate: regression (exit 1)") and len(markdown.splitlines()) <= 80
    assert json.loads((tmp_path / "out" / "comparison.json").read_text())["exit_code"] == 1
    assert (tmp_path / "out" / "comparison.md").read_text().startswith("# Plumbline regression gate")
    code, result, _ = cli("compare", str(b), str(b), "--gate", str(GATE))
    assert code == 2 and result["status"] == "invalid"
    bad = tmp_path / "bad.json"
    bad.write_text("{\"version\": 1}")
    code, result, markdown = cli("compare", str(tmp_path / "nowhere"), str(tmp_path / "nowhere2"), "--gate", str(bad))
    assert code == 2 and result["reason"].startswith("invalid gate configuration") and "Invalid evidence" in markdown
    huge = {**result, "status": "invalid", "exit_code": 2, "reason": "x", "runs": {},
            "compatibility": {"problems": [f"p{i}" for i in range(200)]}}
    assert len(render_markdown(huge).splitlines()) <= 80


def test_the_console_entry_point_is_declared_without_a_new_dependency():
    import tomllib

    from plumbline_support import ROOT

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["scripts"] == {"plumbline": "plumbline.cli:main", "keystone": "keystone.cli:main"}
    assert project["dependencies"] == ["fastapi>=0.115,<1", "httpx>=0.27,<1", "jsonschema>=4.21,<5", "openai>=1.50,<3",
                                       "pydantic>=2.9,<3"]
