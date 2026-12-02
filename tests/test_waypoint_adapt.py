"""``adapt``: direct first, failure-only recursion, the depth ceiling, AND/OR short circuits, and the depth curve."""

import copy
import json

import pytest

from waypoint.adapt import ADAPT_DIRECT_NODE, AdaptConfig, adapt_budget, direct_plan
from waypoint.check import PlanCheck
from waypoint.eval.report import depth_curve, paired_trap_report
from waypoint.modes import mode_config
from waypoint.replay import replay_run
from waypoint.repair import RepairConfig

from waypoint_support import planning_inputs, repair_case, run_records, run_repair, suite


def events(run, name):
    return [record for record in run_records(run) if record["event"] == name]


def adapt_repair(depth):
    return RepairConfig(rungs=("R0", "R1", "R2", "R5"), max_depth=depth)


def test_the_direct_plan_is_one_checked_monitored_subtask_with_a_declared_budget_rule():
    task, registry, context, _ = planning_inputs("wp_lin_status_01")
    budget = adapt_budget(4, max_depth=1)
    plan = direct_plan("Report ord_2002's status", budget)
    (node,) = plan.nodes
    assert node.id == ADAPT_DIRECT_NODE and node.kind == "subtask" and node.effect == "write"
    assert node.post.check == "equals" and node.post.pointer == "/done" and node.alternatives == ("decompose",)
    assert budget.subtask_max_steps == 3 and budget.max_llm_calls == 10  # depth 1 is exactly one ReAct budget
    assert adapt_budget(4, max_depth=3).max_llm_calls == 26
    assert PlanCheck.check(plan, registry, context, budget).accepted
    judged = direct_plan("x", budget, AdaptConfig(direct_post="judge"))
    assert judged.nodes[0].post.check == "judge"
    with pytest.raises(ValueError):
        mode_config("adapt", repair=RepairConfig())  # adapt never patches or replans


def test_a_direct_success_finishes_without_any_planner_call(tmp_path):
    run = run_repair(tmp_path, "adapt", ["adapt_direct"])
    result = run.results[0]
    assert result.outcome == "success" and "planner" not in result.purposes
    assert result.purposes == {"node_agent": 2, "solver": 1}
    (planning,) = events(run, "planning_finished")
    assert planning["model_calls"] == 0 and planning["outcome"] == "committed"
    (started,) = events(run, "planning_started")
    assert started["profile"] == "adapt_direct" and not events(run, "planner_attempt")
    assert not events(run, "repair_decision") and not events(run, "repair_call")
    assert replay_run(run.run_dir, suite()).ok


def test_a_direct_failure_recurses_into_children_and_succeeds(tmp_path):
    run = run_repair(tmp_path, "adapt", ["adapt_decompose"])
    result = run.results[0]
    assert result.outcome == "success" and result.purposes["planner"] == 1  # the one decomposition call
    (decision,) = events(run, "repair_decision")
    assert decision["rung"] == "R2" and decision["node_id"] == "task" and decision["excluded"]["R3"] == "disabled"
    (call,) = events(run, "repair_call")
    assert call["stage"] == "decompose"
    (version,) = events(run, "plan_version")
    assert version["group"]["combinator"] == "and" and version["group"]["depth"] == 2
    assert [r["node_id"] for r in events(run, "node_started")] == ["task", "task_v2c0", "task_v2c1"]
    assert replay_run(run.run_dir, suite()).ok


def test_at_the_depth_limit_the_last_monitored_failure_is_the_result(tmp_path):
    run = run_repair(tmp_path, "adapt", ["adapt_decompose"], repair=adapt_repair(1))
    result = run.results[0]
    assert result.outcome == "failure" and result.status == "repair:depth_limit"
    (decision,) = events(run, "repair_decision")
    assert decision["rung"] == "R5" and decision["excluded"]["R2"] == "depth_limit"
    assert not events(run, "repair_call") and "planner" not in result.purposes
    assert replay_run(run.run_dir, suite()).ok


def test_and_stops_scheduling_required_descendants_after_a_failure(tmp_path):
    case = repair_case("adapt_decompose")
    case["repairs"][0]["children"][0]["args"][0]["literal_json"] = '"ord_9999"'  # the first child's read fails
    run = run_repair(tmp_path, "adapt", ["broken"], cases={"broken": case})
    finished = {r["node_id"]: r for r in events(run, "node_finished") if r["node_id"].startswith("task_v2")}
    assert finished["task_v2c0"]["outcome"] == "failed"
    assert finished["task_v2c1"]["outcome"] == "skipped" and finished["task_v2c1"]["reason_code"] == "dependency_not_done"
    assert "task_v2c1" not in {r["node_id"] for r in events(run, "node_started")}
    assert events(run, "repair_decision")[-1]["rung"] == "R5" and run.results[0].outcome == "failure"
    assert replay_run(run.run_dir, suite()).ok


def test_or_never_runs_a_later_alternative_after_an_effectful_failed_branch(tmp_path):
    case = repair_case("adapt_decompose")
    writing = {"calls": [[{"name": "create_ticket", "arguments": {"customer_id": "cus_206", "order_id": "ord_2013",
                                                                   "subject": "Gold tier courtesy check"}}]],
               "answer": {"done": False, "summary": "unsure"}}
    branch = copy.deepcopy(case["repairs"][0]["children"][1])
    branch["args"], branch["deps"] = [], []
    case["repairs"] = [{"parent_node": "task", "reason_code": "two_ways", "combinator": "or",
                        "children": [dict(branch, id="first"), dict(branch, id="second")]}]
    case["subtasks"] = {"task": case["subtasks"]["task"], "task_v2c0": writing, "task_v2c1": writing}
    run = run_repair(tmp_path, "adapt", ["effectful_or"], cases={"effectful_or": case})
    decisions = events(run, "repair_decision")
    assert [(d["rung"], d["reason_code"]) for d in decisions] == [("R2", "decompose_failed_subtask"),
                                                                   ("R5", "unknown_effects")]
    (skipped,) = events(run, "branch_skipped")
    assert skipped["node_id"] == "task_v2c1" and skipped["reason"] == "unknown_effects"
    assert "task_v2c1" not in {r["node_id"] for r in events(run, "node_started")}  # no second effectful alternative
    assert run.results[0].outcome == "failure" and replay_run(run.run_dir, suite()).ok


def test_the_depth_curve_uses_identical_ids_and_controls_at_every_depth(tmp_path):
    names = ["adapt_direct", "adapt_decompose"]
    runs = {depth: run_repair(tmp_path / f"d{depth}", "adapt", names, repair=adapt_repair(depth),
                              run_id=f"wp4-adapt-d{depth}").run_dir for depth in (1, 2)}
    curve = depth_curve(runs)
    assert curve["task_ids"] == ["wp_disc_gold_escalate_01", "wp_lin_status_01"]
    one, two = curve["points"]
    assert (one["max_depth"], one["successes"], one["direct_successes"]) == (1, 1, 1)
    assert (two["max_depth"], two["successes"], two["direct_successes"], two["decomposed_units"]) == (2, 2, 1, 1)
    assert one["evidence"] == "cpu_scripted_control_plane" and two["model_calls"] > one["model_calls"]
    mismatched = {1: runs[1], 2: run_repair(tmp_path / "other", "adapt", ["adapt_direct"], repair=adapt_repair(2),
                                            run_id="wp4-adapt-other").run_dir}
    with pytest.raises(ValueError):
        depth_curve(mismatched)


def test_the_paired_report_lists_differences_and_unpaired_ids_from_records(tmp_path):
    dag = run_repair(tmp_path / "dag", "dag", ["trap_wrong_owner", "trap_resolved_ticket"], dag_answers=True)
    waypoint = run_repair(tmp_path / "waypoint", "waypoint", ["trap_wrong_owner"])
    report = paired_trap_report(dag.run_dir, waypoint.run_dir)
    assert report["pairs"] == 1 and report["unpaired"] == [{"task_id": "wp_trap_resolved_ticket_01", "repeat": 0,
                                                           "reason": "missing_waypoint"}]
    (row,) = report["rows"]
    assert row["difference"] == 1 and row["baseline_violations"] == 1 and row["waypoint_violations"] == 0
    assert report["control_plane"] and report["violations"] == {"baseline": 1, "waypoint": 0}
    json.dumps(report)
