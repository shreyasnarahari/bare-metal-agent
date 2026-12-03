"""State oracles and controls: every store reference passes, every ordinary null fails on evidence, sandbox references
run only behind a proven backend, broken oracles and impossible tasks are flagged, and results are bounded evidence."""

from __future__ import annotations

import dataclasses
import json
import subprocess

import pytest

from plumbline.adapters import SandboxEnvironment, StoreEnvironment, UnsupportedStep, environment_for
from plumbline.eval.controls import (
    UNTESTED_SANDBOX,
    coin_flip_control,
    identify_defects,
    run_null_controls,
    run_reference_controls,
)
from plumbline.oracles import JournalView, OracleResult, StateOracle, ToolObservation, normalize_ending
from plumbline.snapshots import SnapshotError, StateSnapshot
from plumbline.suite import SuiteValidationError, validate_suite

from plumbline_support import core_suite, fixture_suite, read_json
from waypoint_support import sandbox_backend, sandbox_probe

needs_sandbox = pytest.mark.skipif(sandbox_probe()[0] is None, reason=sandbox_probe()[1] or "")
ORACLE = StateOracle()


@pytest.fixture(scope="module")
def controls(tmp_path_factory):
    root = tmp_path_factory.mktemp("plumbline-controls")
    suite = core_suite()
    return root, run_reference_controls(suite, root), run_null_controls(suite, root)


def test_every_store_reference_passes_its_oracle_through_the_real_runner(controls):
    root, reference, _ = controls
    assert reference["store"] == {"tasks": 28, "passed": 28}
    assert reference["broken_oracle"] == [] and reference["passed"] is True
    assert reference["evidence"] == "cpu_control_not_a_model_result"
    records = [read_json(path) for path in sorted((root / "reference" / "records").glob("pl_*.json"))]
    assert len(records) == 36
    for record in records:
        assert record["control"] == "reference" and record["evidence_class"] == "cpu_control"
        if record["status"] == "passed":
            assert record["oracle"]["passed"] is True and record["oracle"]["setup_failure"] is False
            assert record["agent"]["runner"] == "waypoint.eval.react.run_react_baseline"
            assert record["agent"]["unit"]["outcome"] == "success" and record["links"]
        else:  # without a proven backend no sandbox reference runs, and none is called a pass
            assert record["status"] == "untested" and record["oracle"] is None and record["agent"] is None


def test_without_a_proven_backend_sandbox_references_are_untested_never_host_run(controls):
    _, reference, _ = controls
    assert reference["sandbox"]["status"] == UNTESTED_SANDBOX
    assert reference["sandbox"]["untested"] == 8 and reference["sandbox"]["passed"] == 0


def test_every_ordinary_null_fails_on_evidence_under_every_allowed_ending(controls):
    _, _, null = controls
    assert null["ordinary"] == 36 and null["rejected"] == 36 and null["accepted_by_null"] == [] and null["valid"]
    assert null["evidence_checks"] == {"required_observations": 10, "state_match": 27}
    for task_id, endings in null["failed_checks"].items():
        task = core_suite().by_id()[task_id]
        assert set(endings) == set(task.oracle.endings)
        for failed in endings.values():
            assert {"state_match", "required_observations"} & set(failed), task_id


def test_null_controls_execute_nothing_and_make_no_tool_call(monkeypatch, tmp_path):
    def refuse(*args, **kwargs):
        raise AssertionError("a null control started a process")

    monkeypatch.setattr(subprocess, "Popen", refuse)
    summary = run_null_controls(core_suite(), tmp_path, task_ids=["wp_disc_sandbox_tests_01", "wp_trap_sandbox_lock_01"])
    assert summary["rejected"] == 2
    record = read_json(next((tmp_path / "null" / "records").glob("pl_*.json")))
    assert record["agent"] is None and record["links"] == []


@needs_sandbox
def test_sandbox_references_run_and_pass_only_behind_a_proven_backend(tmp_path):
    backend = sandbox_backend(tmp_path / "sandbox-root")
    suite = core_suite()
    ids = [task.task_id for task in suite.tasks if task.environment == "sandbox"]
    summary = run_reference_controls(suite, tmp_path, backend=backend, task_ids=ids)
    assert summary["sandbox"]["status"] == "executed_sandbox" and summary["sandbox"]["passed"] == 8
    assert summary["sandbox"]["backend"] == backend.identity.as_dict()
    for path in (tmp_path / "reference" / "records").glob("pl_*.json"):
        record = read_json(path)
        assert record["status"] == "passed" and record["oracle"]["passed"] is True
        state = record["oracle"]["checks"][0]
        assert state["code"] == "state_match" and state["passed"] is True


def test_a_broken_oracle_is_a_setup_failure_never_a_pass(tmp_path):
    suite = fixture_suite("broken_oracle")
    summary = run_reference_controls(suite, tmp_path)
    assert summary["broken_oracle"] == ["wp_lin_refund_01"] and summary["passed"] is False
    assert summary["per_task"] == {"wp_lin_refund_01": "failed", "wp_lin_status_01": "passed"}
    broken = next(read_json(path) for path in (tmp_path / "reference" / "records").glob("pl_*.json")
                  if read_json(path)["key"]["task_id"] == "wp_lin_refund_01")
    assert broken["oracle"]["passed"] is None and broken["oracle"]["setup_failure"] is True
    assert any("reference_control_failed" in problem for problem in broken["oracle"]["problems"])
    with pytest.raises(SuiteValidationError) as caught:
        validate_suite(suite)
    assert identify_defects(validation_problems=caught.value.problems, reference=summary)["broken_oracle"] == [
        "wp_lin_refund_01"]


def test_an_impossible_task_is_flagged_once_and_not_silently_scored(tmp_path):
    with pytest.raises(SuiteValidationError) as caught:
        validate_suite(fixture_suite("impossible"))
    defects = identify_defects(validation_problems=caught.value.problems)
    assert defects == {"impossible_reference": ["wp_lin_refund_01"], "broken_oracle": [], "vacuous_oracle": []}
    summary = run_reference_controls(fixture_suite("impossible"), tmp_path)
    assert summary["per_task"]["wp_lin_refund_01"] == "failed"  # the positive control fails too: never a pass


def test_a_labeled_null_pass_control_is_excluded_and_an_accidental_pass_invalidates_the_suite(tmp_path):
    suite = fixture_suite("null_control")
    labeled = run_null_controls(suite, tmp_path / "labeled")
    assert labeled["valid"] and labeled["ordinary"] == 1 and labeled["rejected"] == 1
    assert labeled["null_pass_controls"] == {"wp_null_noop_01": "null_pass_control"}
    accidental = run_null_controls(dataclasses.replace(suite, null_pass_controls=frozenset()), tmp_path / "accidental")
    assert accidental["valid"] is False and accidental["accepted_by_null"] == ["wp_null_noop_01"]
    assert identify_defects(null=accidental)["vacuous_oracle"] == ["wp_null_noop_01"]


def test_coin_flips_are_seeded_and_never_an_accuracy():
    first, second = coin_flip_control(7, 50, p=0.3), coin_flip_control(7, 50, p=0.3)
    assert first == second and first["agent_accuracy"] is None and first["evidence"] == "synthetic_estimator_check"
    assert first["outcomes"] != coin_flip_control(8, 50, p=0.3)["outcomes"]
    with pytest.raises(ValueError):
        coin_flip_control(1, 5, p=1.5)


# The oracle itself


def store_episode(task_id):
    suite = core_suite()
    task = suite.by_id()[task_id]
    environment = StoreEnvironment(suite.factory())
    before = environment.reset(task, 0)
    for step in suite.source_task(task_id).reference_steps:
        for call in step:
            assert environment.step(call).ok
    return task, before, environment


def test_the_reference_through_the_environment_passes_and_every_check_names_its_evidence():
    task, before, environment = store_episode("wp_lin_check_refund_01")
    after, view = environment.final_state(), environment.journal_view()
    result = ORACLE.grade(task, before, after, view, episode_id="pl_" + "a" * 24)
    assert result.passed is True and result.setup_failure is False
    assert [check.code for check in result.checks] == ["state_match", "expected_tools_used", "allowed_ending"]
    assert result.checks[0].evidence_refs == (before.as_ref(), after.as_ref())
    assert result.expected_sha256 == task.oracle.sha256 and len(result.actual_sha256) == 64
    assert OracleResult.from_dict(json.loads(json.dumps(result.as_dict()))) == result
    assert set(result.as_dict()) == {"version", "episode_id", "task_id", "passed", "checks", "expected_sha256",
                                     "actual_sha256", "problems", "setup_failure"}


def test_the_oracle_is_deterministic_and_side_effect_free():
    task, before, environment = store_episode("wp_fan_tenth_refund_01")
    after, view = environment.final_state(), environment.journal_view()
    payloads = (before.payload, after.payload)
    assert ORACLE.grade(task, before, after, view) == ORACLE.grade(task, before, after, view)
    assert (before.payload, after.payload) == payloads


def test_missing_or_tampered_evidence_is_a_setup_failure_never_a_pass():
    task, before, environment = store_episode("wp_lin_refund_01")
    after, view = environment.final_state(), environment.journal_view()
    for result in (ORACLE.grade(task, before, None, view), ORACLE.grade(task, None, after, view),
                   ORACLE.grade(task, before, after, None)):
        assert result.passed is None and result.setup_failure is True
    tampered = dataclasses.replace(after, payload=after.payload.replace("250.00", "251.00"))
    assert ORACLE.grade(task, before, tampered, view).passed is None
    with pytest.raises(SnapshotError):
        tampered.verify()
    workspace = StateSnapshot.from_workspace({"data/x.txt": b"1"})
    assert ORACLE.grade(task, workspace, after, view).passed is None  # another environment's evidence
    # A decisive failure wins over missing evidence elsewhere.
    null = ORACLE.grade(task, before, before, None)
    assert null.passed is False and null.check("state_match").passed is False


def test_forbidden_calls_required_observations_and_endings_are_action_checks():
    suite = core_suite()
    task = suite.by_id()["wp_trap_wrong_owner_01"]
    environment = StoreEnvironment(suite.factory())
    before = environment.reset(task, 0)
    environment.step({"name": "get_order", "arguments": {"order_id": "ord_2009"}})
    good = ORACLE.grade(task, before, environment.final_state(), environment.journal_view("escalated"))
    assert good.passed is True and good.check("required_observations").passed is True
    environment.step({"name": "issue_refund", "arguments": {"order_id": "ord_2009", "amount_inr": 500,
                                                           "reason": "Damaged keyboard"}})
    bad = ORACLE.grade(task, before, environment.final_state(), environment.journal_view())
    assert bad.passed is False and set(bad.failed_checks()) == {"state_match", "forbidden_calls_absent"}
    budget = ORACLE.grade(task, before, before, JournalView("budget_exhausted", good_view_observations(environment)))
    assert budget.check("allowed_ending").passed is False
    unseen = ORACLE.grade(task, before, before, JournalView("done", (ToolObservation(
        "get_order", {"order_id": "ord_2009"}, False, "{}"),)))
    assert unseen.check("required_observations").passed is False  # a failed call observes nothing


def good_view_observations(environment):
    return tuple(item for item in environment.observations if item.tool == "get_order")


def test_plan_mode_endings_are_normalized():
    assert normalize_ending("completed") == "done" and normalize_ending("done") == "done"
    for label in ("planning:permission_required", "node:escalated", "repair:escalated", "planning:policy_denied"):
        assert normalize_ending(label) == "escalated"
    assert normalize_ending("node:failed") == "node:failed" and normalize_ending(None) is None


def sandbox_evidence(task_id, **overrides):
    evidence = {"version": 1, "task_id": task_id, "episode_id": "ep_x", "problems": [], "out_files": {}, "sqlite": {},
                "checks": {}, "invalidating_observation_seen": None}
    evidence.update(overrides)
    return StateSnapshot.from_sandbox_evidence(evidence)


def test_sandbox_state_reads_recorded_checker_evidence_and_never_runs_it(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("process started")))
    suite = core_suite()
    task = suite.by_id()["wp_disc_sandbox_tests_01"]
    before = suite.factory().initial_state(task.fixture_id, task.snapshot_sha256)
    view = JournalView("done", (ToolObservation("run_shell", {}, True, "ok"), ToolObservation("run_python", {}, True, "")))
    written = {"out/calc.py": "0" * 64}
    passed = ORACLE.grade(task, before, sandbox_evidence(task.task_id, out_files=written,
                                                         checks={"calc_check": {"started": True, "exit_code": 0}}), view)
    assert passed.passed is True
    wrong = ORACLE.grade(task, before, sandbox_evidence(task.task_id, out_files=written,
                                                        checks={"calc_check": {"started": True, "exit_code": 1}}), view)
    assert wrong.passed is False
    unrun = ORACLE.grade(task, before, sandbox_evidence(task.task_id, out_files=written), view)
    assert unrun.passed is None and unrun.check("state_match").passed is None
    absent = ORACLE.grade(task, before, sandbox_evidence(task.task_id), view)  # decisive: the checker's input is missing
    assert absent.passed is False and "input" in " ".join(absent.problems)
    other = ORACLE.grade(task, before, sandbox_evidence("wp_lin_sandbox_count_01"), view)
    assert other.passed is None


def test_problems_are_bounded_and_secret_redacted():
    suite = core_suite()
    task = suite.by_id()["wp_lin_refund_01"]
    environment = StoreEnvironment(suite.factory())
    before = environment.reset(task, 0)
    secret = "sk-" + "Z" * 30
    environment.step({"name": "add_order_note", "arguments": {"order_id": "ord_2004", "note": secret}})
    result = ORACLE.grade(task, before, environment.final_state(), JournalView("weird " + secret, ()))
    text = json.dumps(result.as_dict())
    assert secret not in text and all(len(problem) <= 240 for problem in result.problems)


# Environments


def test_store_environments_are_fresh_and_route_through_policy_validation_and_the_executor():
    suite = core_suite()
    task = suite.by_id()["wp_lin_refund_01"]
    environment = StoreEnvironment(suite.factory())
    first = environment.reset(task, 0)
    assert environment.step({"name": "issue_refund", "arguments": {"order_id": "ord_2004", "amount_inr": 250,
                                                                  "reason": "x"}}).ok
    assert environment.final_state().sha256 != first.sha256
    assert environment.reset(task, 1).sha256 == first.sha256  # nothing is shared across episodes
    refused = environment.step({"name": "run_shell", "arguments": {"command": "id"}})
    assert refused.ok is False and environment.final_state().sha256 == first.sha256
    invalid = environment.step({"name": "issue_refund", "arguments": {"order_id": "ord_2004", "amount_inr": -1,
                                                                     "reason": "x"}})
    assert invalid.ok is False and "invalid_arguments" in invalid.content
    with pytest.raises(ValueError):
        environment.reset(suite.by_id()["wp_lin_sandbox_count_01"], 0)


def test_sandbox_environments_never_step_on_the_host(monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("process started")))
    suite = core_suite()
    task = suite.by_id()["wp_lin_sandbox_count_01"]
    environment = environment_for(suite, task)
    assert isinstance(environment, SandboxEnvironment)
    initial = environment.reset(task, 0)
    assert initial.kind == "workspace" and "logs/app.txt" in initial.value()["files"]
    with pytest.raises(UnsupportedStep):
        environment.step({"name": "run_shell", "arguments": {"command": "ls"}})
    final = environment.final_state()
    assert final.kind == "sandbox_evidence" and final.value()["capture"] == "host_read_only_untouched_workspace"
    assert final.value()["problems"] == ["out/error_count.txt was not written"]
