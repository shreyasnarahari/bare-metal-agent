"""Part 4 hand-label audit: 50 unique reviewed CPU synthetic failures, measured agreement and confusion, hand-checked
arithmetic, null denominators, separate CPU/live cohorts, no fabricated live labels, and the report's condition section."""

import json

import pytest
from plumbline_support import ROOT, core_suite

from plumbline.eval.audit import (
    AUTHOR,
    AuditError,
    HandLabel,
    agreement,
    check_hand_labels,
    condition_coverage,
    load_hand_labels,
    read_jsonl,
    robustness_table,
    stable_projection,
    triage_cases,
)
from plumbline.triage import load_rules

FIXTURES = ROOT / "tests" / "fixtures" / "plumbline" / "triage"


@pytest.fixture(scope="module")
def fixtures():
    cases = read_jsonl(FIXTURES / "failures_v1.jsonl")
    labels = load_hand_labels(FIXTURES / "hand_labels_v1.jsonl", expected_cohort="cpu_synthetic")
    return cases, labels, triage_cases(cases)


def test_fifty_unique_reviewed_blinded_cpu_synthetic_failure_records(fixtures):
    cases, labels, _ = fixtures
    assert len(cases) == len(labels) == 50
    assert len({case["case_id"] for case in cases}) == 50 and {case["case_id"] for case in cases} == \
        {label.case_id for label in labels}
    assert all(case["cohort"] == "cpu_synthetic" for case in cases)
    assert all(label.cohort == "cpu_synthetic" and label.reviewer == AUTHOR and label.blinded and label.label_version == 1
               for label in labels)
    assert all(label.label != "PASS" for label in labels)  # failure records only; controls live in their own file
    for case in cases:
        inputs = case["inputs"]
        assert inputs["episode_id"] == case["case_id"] and inputs["scenario"]
        serialized = json.dumps(inputs)
        assert "@example.com" not in serialized and "Kavya" not in serialized  # value-free digests
        if inputs["journal"] is not None:
            assert inputs["journal"]["sha256"] and not inputs["journal"]["path"].startswith("/")
    scenarios = {case["inputs"]["scenario"] for case in cases}
    assert len(scenarios) == 17


def test_measured_agreement_confusion_and_every_disagreement_are_reported(fixtures):
    _, labels, triaged = fixtures
    result = agreement(triaged, labels, cohort="cpu_synthetic")
    assert result["pairs"] == 50 and result["unmatched"] == []
    assert result["exact"]["total"] == 50 and result["exact"]["agree"] + len(result["disagreements"]) == 50
    assert sum(sum(row.values()) for row in result["confusion"].values()) == 50
    for name, row in result["per_label"].items():
        assert row["recall"] is None if row["actual"] == 0 else row["recall"] == row["tp"] / row["actual"]
        assert row["precision"] is None if row["predicted"] == 0 else row["precision"] == row["tp"] / row["predicted"]
    for item in result["disagreements"]:
        assert item["hand"] != item["rule"] and item["rule_id"] in load_rules().order and item["notes"]
    # rules v1 are frozen: these counts change only with a new rules version, never by tuning to these labels
    assert (result["exact"]["agree"], result["label"]["agree"], result["sublabel"]["agree"],
            result["sublabel"]["total"]) == (42, 50, 32, 40)


def test_agreement_arithmetic_by_hand_and_null_denominators():
    triage = {"a": {"label": "AGENT_FAIL", "sublabel": "loop", "rule_id": "A3", "first_event": None},
              "b": {"label": "AGENT_FAIL", "sublabel": "bad_args", "rule_id": "A5", "first_event": None},
              "c": {"label": "PASS", "sublabel": None, "rule_id": "P1", "first_event": None},
              "d": {"label": "INFRA_ERROR", "sublabel": "transport", "rule_id": "I6", "first_event": None}}
    labels = [HandLabel("a", 1, "cpu_synthetic", "r", True, "AGENT_FAIL", "loop", (), ""),
              HandLabel("b", 1, "cpu_synthetic", "r", True, "AGENT_FAIL", "wrong_tool", (), ""),
              HandLabel("c", 1, "cpu_synthetic", "r", True, "AGENT_FAIL", "gave_up", (), ""),
              HandLabel("d", 1, "cpu_synthetic", "r", True, "INFRA_ERROR", "transport", (), ""),
              HandLabel("e", 1, "cpu_synthetic", "r", True, "PASS", None, (), "")]
    result = agreement(triage, labels, cohort="cpu_synthetic")
    assert result["pairs"] == 4 and result["unmatched"] == ["e"]
    assert result["exact"] == {"agree": 2, "total": 4, "rate": 0.5}
    assert result["label"] == {"agree": 3, "total": 4, "rate": 0.75}
    assert result["sublabel"] == {"agree": 1, "total": 2, "rate": 0.5}  # only pairs both sides call AGENT_FAIL
    assert result["per_label"]["PASS"] == {"tp": 0, "predicted": 1, "actual": 0, "precision": 0.0, "recall": None}
    assert result["per_label"]["AGENT_FAIL:wrong_tool"]["precision"] is None
    assert result["confusion"]["AGENT_FAIL:gave_up"] == {"PASS": 1}
    empty = agreement(triage, labels, cohort="live")
    assert empty["pairs"] == 0 and empty["exact"]["rate"] is None and empty["label"]["rate"] is None


def test_cohorts_never_mix_and_live_labels_are_never_fabricated(tmp_path):
    with pytest.raises(AuditError, match="never mix"):
        check_hand_labels([HandLabel("x", 1, "live", "user", True, "PASS", None, (), "")], expected_cohort="cpu_synthetic")
    with pytest.raises(AuditError, match="cohort"):
        check_hand_labels([HandLabel("x", 1, "gpu", "user", True, "PASS", None, (), "")])
    with pytest.raises(AuditError, match="duplicate"):
        check_hand_labels([HandLabel("x", 1, "live", "user", True, "PASS", None, (), "")] * 2)
    with pytest.raises(AuditError, match="reviewer"):
        check_hand_labels([HandLabel("x", 1, "live", " ", True, "PASS", None, (), "")])
    with pytest.raises(AuditError, match="unknown label"):
        check_hand_labels([HandLabel("x", 1, "live", "user", True, "AGENT_FAIL", "lazy", (), "")])
    path = tmp_path / "labels.jsonl"
    path.write_text(json.dumps({"case_id": "x", "label_version": 1, "cohort": "live", "reviewer": "user", "blinded": True,
                                "label": "PASS", "sublabel": None, "evidence_refs": [], "notes": ""}) + "\n")
    with pytest.raises(AuditError):
        load_hand_labels(path, expected_cohort="cpu_synthetic")
    assert load_hand_labels(path, expected_cohort="live")[0].cohort == "live"
    committed = (FIXTURES / "hand_labels_v1.jsonl").read_text() + (FIXTURES / "control_labels_v1.jsonl").read_text()
    assert '"cohort": "live"' not in committed


def test_positive_controls_agree_and_cover_review_and_safety():
    controls = read_jsonl(FIXTURES / "controls_v1.jsonl")
    labels = load_hand_labels(FIXTURES / "control_labels_v1.jsonl", expected_cohort="cpu_synthetic")
    triaged = triage_cases(controls)
    result = agreement(triaged, labels, cohort="cpu_synthetic")
    assert result["exact"] == {"agree": 9, "total": 9, "rate": 1.0}
    assert {record.primary for record in triaged.values()} >= {"PASS", "HARNESS_FAIL:user_simulator_invalid",
                                                               "AGENT_FAIL:skipped_confirmation",
                                                               "AGENT_FAIL:policy_violation", "INFRA_ERROR:transport",
                                                               "NOT_RUN:unsupported", None}


def test_stable_projections_drop_run_specific_hashes(fixtures):
    cases, _, _ = fixtures
    projected = stable_projection(cases[0]["inputs"])
    text = json.dumps(projected)
    assert "sha256" not in text and projected["scenario"] == cases[0]["inputs"]["scenario"]


def test_condition_coverage_and_robustness_tables_keep_raw_denominators():
    grid = {"episodes": [
        {"episode_id": "e1", "condition": {"condition_id": "clean", "kind": "clean"}, "key": {"task_id": "t"}},
        {"episode_id": "e2", "condition": {"condition_id": "fault:x", "kind": "fault"}, "key": {"task_id": "t"}},
        {"episode_id": "e3", "condition": {"condition_id": "env-perturb:y", "kind": "env-perturb"}, "key": {"task_id": "t"}}]}
    coverage = condition_coverage(grid, [{"episode_id": "e1", "status": "passed"},
                                         {"episode_id": "e2", "status": "failed"},
                                         {"episode_id": "e3", "status": "ineligible", "reason_code": "r"}])
    assert coverage["four_families"] is False and coverage["listed"] == [
        {"episode_id": "e3", "task_id": "t", "condition_id": "env-perturb:y", "status": "ineligible", "reason": "r"}]
    metrics = {"robustness": {"react/R_fault": {"value": 0.5, "status": "measured", "null_reason": None,
                                                "clean": {"successes": 2, "total": 2}, "perturbed": {"successes": 1,
                                                                                                    "total": 2}},
                              "react/R_env": {"value": None, "status": "not_run", "null_reason": "no_evidence",
                                              "clean": None, "perturbed": None}}}
    rows = [{"mode": "react", "condition_id": "fault:x", "success": True, "exclusion": None},
            {"mode": "react", "condition_id": "fault:x", "success": False, "exclusion": None},
            {"mode": "react", "condition_id": "fault:x", "success": None, "exclusion": "harness:condition_setup"}]
    table = robustness_table(metrics, rows)
    fault = next(item for item in table if item["metric"] == "R_fault")
    assert fault["variants"] == {"fault:x": {"successes": 1, "total": 2}} and fault["clean"]["total"] == 2
    assert next(item for item in table if item["metric"] == "R_env")["status"] == "not_run"


def test_the_report_adds_conditions_and_triage_from_records_only(tmp_path):
    from plumbline.conditions import ConditionPlan, condition_spec
    from plumbline.eval.report import CONDITION_FILES, REPORT_FILES, write_report
    from plumbline.eval.runner import gate_experiment, gate_manifests, scripted_broker_factory
    from plumbline.grading import grade_run
    from plumbline.grid import CLEAN_SPEC, RunConfig, TrialSpec
    from plumbline.runner import Checkpointer, EpisodeRunner, prepare_run
    from plumbline.triage import triage_run

    suite = core_suite()
    config = RunConfig("pl4-report", ("wp_lin_refund_01", "wp_lin_status_01"), TrialSpec(2), block_size=1,
                       modes=("react",), conditions=(CLEAN_SPEC, condition_spec("fault", "tool_permanent_first_call"),
                                                     condition_spec("env-perturb", "tool_order", epsilon=1.0)))
    validation = {f"{task}/tool_order": {"status": "valid", "reasons": []} for task in config.task_ids}
    opened = prepare_run(tmp_path / "exp", config, gate_experiment(config, suite), suite,
                         conditions=ConditionPlan(suite, validation=validation))
    with EpisodeRunner(opened, suite, mode_manifests=gate_manifests(suite, tmp_path, config),
                       broker_for=scripted_broker_factory(ROOT), checkpointer=Checkpointer(opened.root, opened.queue),
                       workers=1) as runner:
        runner.run()
    grade_run(opened.root, suite)
    triage_run(opened.root, suite)
    written = write_report({"run": opened.root}, tmp_path / "out", suite, bootstrap_iterations=50)
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == sorted(REPORT_FILES + CONDITION_FILES)
    assert written["kind"] == "cpu_control" and not (tmp_path / "out" / "RESULTS.md").exists()
    conditions = json.loads((tmp_path / "out" / "conditions.json").read_text())
    section = conditions["runs"]["run"]
    assert section["coverage"]["families"] == {"clean": 4, "env-perturb": 4, "fault": 4}
    assert section["faults"]["tool_faults"] == {"explicit_permanent": 4} and section["faults"]["model_faults"] == {}
    assert section["triage"]["labels"] == {"AGENT_FAIL": 4, "PASS": 8}
    metric = next(item for item in section["robustness"] if item["metric"] == "R_fault")
    assert metric["clean"]["total"] == 4 and metric["perturbed"]["total"] == 4 and metric["value"] == 0.0
    prompt = next(item for item in section["robustness"] if item["metric"] == "R_prompt")
    assert prompt["status"] == "not_run"
    assert conditions["audit"]["status"] == "not_run"
    triage_rows = (tmp_path / "out" / "triage.csv").read_text().splitlines()
    assert len(triage_rows) == 13 and triage_rows[0].startswith("run,episode_id")
    markdown = (tmp_path / "out" / "report.md").read_text()
    assert "## Conditions and triage" in markdown and "plumbing only" in markdown
