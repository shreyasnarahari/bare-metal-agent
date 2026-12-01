"""PlanCheck: every planted defect gets its exact diagnostic; valid plans pass; the check is pure and deterministic."""

import builtins
import json
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from tidemark.scheduler import SchedulerPlan
from waypoint.check import (
    MAX_RECORDED_DIAGNOSTICS,
    PlanCheck,
    Spent,
    TaskBudget,
    evaluate_plan_fixture,
    load_plan_fixtures,
    task_budget_for,
)
from waypoint.planir import DIAGNOSTIC_CODES, PASSES
from waypoint.preflight import planning_task_policy
from waypoint.runtime import WaypointRuntime
from waypoint.tasks import store_registry
from waypoint_support import PLAN_FIXTURES, plan_fixture, suite

FIXTURES = load_plan_fixtures(PLAN_FIXTURES)
REQUIRED_CODES = {
    "cycle", "forward_ref", "dangling_ref", "unknown_output", "bad_pointer", "type_mismatch", "unknown_tool", "invalid_literal",
    "effect_mismatch", "missing_resource", "irreversible_before_verify", "policy_deny", "policy_ask", "deferred_ref_invalid",
    "budget_exceeded",
}


@pytest.mark.parametrize("fixture", FIXTURES, ids=[fixture["name"] for fixture in FIXTURES])
def test_every_fixture_gets_exactly_its_declared_diagnostics(fixture):
    outcome = evaluate_plan_fixture(fixture)
    assert outcome.matched, (outcome.expected, outcome.actual, [d.message for d in outcome.result.diagnostics])
    assert outcome.accepted == (not fixture["expect"])
    for diagnostic in outcome.result.diagnostics:
        assert diagnostic.plan_sha256 in (None, outcome.result.plan_sha256) and diagnostic.round == 0
        assert len(diagnostic.message) <= 240


def test_the_fixtures_plant_every_required_code_and_include_valid_plans():
    planted = {item["code"] for fixture in FIXTURES for item in fixture["expect"]}
    assert REQUIRED_CODES <= planted, REQUIRED_CODES - planted
    assert planted <= set(DIAGNOSTIC_CODES)
    valid = [fixture["name"] for fixture in FIXTURES if not fixture["expect"]]
    assert len(valid) >= 4 and len(FIXTURES) >= 50
    # every defect fixture is a single concern: its codes come from at most two passes
    for fixture in FIXTURES:
        passes = {DIAGNOSTIC_CODES[item["code"]] for item in fixture["expect"]}
        assert len(passes) <= 2, fixture["name"]


def test_valid_plans_report_a_deterministic_topological_order_and_orphans():
    registry, policy, budget = store_registry(), planning_task_policy(), TaskBudget.for_steps(8)
    result = PlanCheck.check(plan_fixture("valid_parallel_reads")["plan"], registry, policy, budget)
    assert result.accepted and result.topo_order == ("n1", "n2", "n3") and result.orphans == ()
    assert result.estimates["executor_llm_calls"] == 1 + 4 and result.estimates["tool_calls"] == 2 + 16
    unrelated = plan_fixture("valid_linear_read")["plan"]
    unrelated["nodes"].append({**unrelated["nodes"][0], "id": "n2"})
    result = PlanCheck.check(unrelated, registry, policy, budget)
    assert result.accepted and result.orphans == ("n1", "n2")  # reported, not a rejection
    preflight = {node.node_id: node.status for node in result.preflight.nodes}
    assert preflight == {"n1": "allow", "n2": "allow"}


def test_diagnostics_are_sorted_by_pass_then_node_then_field():
    plan = plan_fixture("defect_irreversible_before_verify")["plan"]
    plan["nodes"][0]["tool"] = "list_paymentz"  # add a types-pass problem on node 0
    result = PlanCheck.check(plan, store_registry(), planning_task_policy(), TaskBudget.for_steps(8))
    order = [(PASSES.index(d.pass_name), d.field) for d in result.diagnostics]
    assert order == sorted(order)
    # the unknown tool is the root cause; its unknown output type is not re-reported for its postcondition
    assert result.codes() == ["unknown_tool", "check_not_applicable", "irreversible_before_verify", "policy_ask"]


def test_raw_text_candidates_are_checked_strictly():
    registry, policy, budget = store_registry(), planning_task_policy(), TaskBudget.for_steps(8)
    text = json.dumps(plan_fixture("valid_linear_read")["plan"])
    assert PlanCheck.check(text, registry, policy, budget).accepted
    for bad, field in (("not json", ""), ('{"plan_version": 1, "plan_version": 1}', ""), ("[]", "")):
        result = PlanCheck.check(bad, registry, policy, budget)
        assert not result.accepted and result.plan is None and result.diagnostics[0].code == "envelope_invalid"
        assert result.diagnostics[0].field == field
    result = PlanCheck.check("x" * (70 * 1024), registry, policy, budget)
    assert result.codes() == ["bounds_exceeded"]


def test_budget_counts_spent_planning_and_bounds_unknown_fan_out():
    registry, policy = store_registry(), planning_task_policy()
    plan = plan_fixture("valid_linear_read")["plan"]
    budget = TaskBudget.for_steps(4)
    assert PlanCheck.check(plan, registry, policy, budget).accepted
    assert PlanCheck.check(plan, registry, policy, budget, spent=Spent(llm_calls=budget.max_llm_calls - 1)).accepted  # exactly fits
    spent = Spent(llm_calls=budget.max_llm_calls, prompt_tokens=10, completion_tokens=10)
    result = PlanCheck.check(plan, registry, policy, budget, spent=spent)
    assert "budget_exceeded" in result.codes() and result.estimates["spent"]["llm_calls"] == spent.llm_calls
    fanout = plan_fixture("valid_fanout_subtask")
    small = PlanCheck.check(fanout["plan"], registry, policy, TaskBudget.for_steps(8))
    assert not small.accepted and set(small.codes()) == {"budget_exceeded"}  # rejected, never trimmed
    assert small.estimates["fanout_bound"] == 8 and small.estimates["executor_llm_calls"] == 8 * 4 + 4 + 1


def test_task_budget_follows_the_part_1_unit_caps():
    task = suite().by_id()["wp_lin_status_01"]
    budget = task_budget_for(task)
    assert budget.max_llm_calls == 2 * task.max_steps + 2 and budget.max_tool_calls == task.max_steps * 4
    assert TaskBudget.from_dict(budget.as_dict()) == budget
    with pytest.raises(ValueError):
        TaskBudget.from_dict({**budget.as_dict(), "extra": 1})


def test_check_records_are_bounded():
    plan = plan_fixture("valid_linear_read")["plan"]
    node = plan["nodes"][0]
    plan["nodes"] = [{**node, "id": f"n{i}", "tool": "made_up", "deps": ["zz"]} for i in range(32)]
    result = PlanCheck.check(plan, store_registry(), planning_task_policy(), TaskBudget.for_steps(8))
    record = result.record()
    assert record["diagnostic_count"] == len(result.diagnostics)
    assert len(record["diagnostics"]) == min(len(result.diagnostics), MAX_RECORDED_DIAGNOSTICS)


def test_plan_check_is_pure(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("PlanCheck performed I/O")

    registry, policy, budget = store_registry(), planning_task_policy(), TaskBudget.for_steps(8)
    plans = [fixture["plan"] for fixture in FIXTURES if fixture.get("environment", "store") == "store"]
    PlanCheck.check(plans[0], registry, policy, budget)  # warm caches (validators, grammar compiler)
    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    for plan in plans:
        PlanCheck.check(plan, registry, policy, budget)


def _signature(fixture):
    outcome = evaluate_plan_fixture(fixture)
    return outcome.name, outcome.actual, outcome.result.plan_sha256, outcome.result.topo_order


def test_checks_are_deterministic_under_shared_pool_concurrency():
    sequential = [_signature(fixture) for fixture in FIXTURES]
    runtime = WaypointRuntime(SchedulerPlan(agent_slots=1, cpu_workers=4, io_threads=1),
                              cpu_executor=lambda: ThreadPoolExecutor(4))
    with runtime:
        futures = [runtime.submit_cpu(_signature, fixture) for fixture in FIXTURES * 2]
        concurrent = [future.result() for future in futures]
    assert concurrent == sequential * 2
