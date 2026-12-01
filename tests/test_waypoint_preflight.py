"""Whole-plan Bulkhead preflight: known DENY/ASK before any handler, deferral, exact grants, trust lineage, no I/O."""

import builtins
import copy
import json
import socket
import subprocess

import pytest

from bulkhead.approvals import Grant
from bulkhead.manifest import SecuritySpec
from bulkhead.taint import Trust
from bulkhead.types import SandboxTier
from steadyhand.policy import Effect, ToolPolicy
from steadyhand.registry import SteadyhandRegistry
from steadyhand.security import decode_for_policy, store_task_policy
from steadyhand.types import ToolCall
from toolsmith.evaluation.models import canonical_hash
from waypoint.check import POLICY_PRESETS, PlanCheck, TaskBudget
from waypoint.planir import Plan
from waypoint.preflight import PreflightContext, planning_task_policy, preflight, taint_lineage
from waypoint.replay import handler_counting_registry
from waypoint.tasks import exec_registry, store_registry
from waypoint.tool_contracts import IRREVERSIBLE_TOOLS, TOOL_CONTRACTS, WaypointToolContract, check_contracts, contract_problems
from waypoint_support import plan_fixture

BUDGET = TaskBudget.for_steps(8)


def check(name, policy=None, registry=None, **options):
    fixture = plan_fixture(name)
    context = policy if isinstance(policy, PreflightContext) else PreflightContext(policy or POLICY_PRESETS[fixture["policy"]]())
    return PlanCheck.check(fixture["plan"], registry or store_registry(), context, BUDGET, **options)


def statuses(result):
    return {node.node_id: node.status for node in result.preflight.nodes}


def test_contracts_agree_with_the_registry_and_a_false_read_contract_is_caught():
    assert all(problems == [] for problems in check_contracts(exec_registry()).values())
    assert IRREVERSIBLE_TOOLS == {"issue_refund", "cancel_order"}
    lie = WaypointToolContract("add_order_note", "read", None)
    assert any("reviewed as a read" in problem for problem in contract_problems(lie, store_registry()))
    exec_as_irreversible = WaypointToolContract("run_python", "irreversible", "workspace", resource_key="out", check_tools=("get_order",))
    assert any("exec" in problem for problem in contract_problems(exec_as_irreversible, exec_registry()))
    assert TOOL_CONTRACTS["run_shell"].max_concurrency == 1 and TOOL_CONTRACTS["get_order"].max_calls_per_s is None


def test_known_deny_and_ask_stop_the_plan_before_any_handler():
    registry, counts = handler_counting_registry("store")
    denied = check("defect_policy_deny", registry=registry)
    asked = check("defect_policy_ask", registry=registry)
    assert statuses(denied) == {"n1": "allow", "n2": "deny"} and denied.codes() == ["policy_deny"]
    assert statuses(asked) == {"n1": "allow", "n2": "ask"} and asked.codes() == ["policy_ask"]
    assert sum(counts.values()) == 0
    ask = asked.preflight.by_status("ask")[0]
    assert ask.decision.rule_id == "task.ask.tool" and ask.decision.requested_grant["tool"] == "issue_refund"
    assert asked.preflight.requested_grants() == [dict(ask.decision.requested_grant)]
    record = ask.as_dict()
    assert record["decision"]["requested_grant_summary"].startswith("issue_refund with arguments ")
    assert "Loose basket handle" not in json.dumps(record) and "Loose basket handle" not in asked.diagnostics[0].message


def test_a_false_read_label_is_rejected_before_preflight():
    result = check("defect_effect_mismatch")
    assert statuses(result) == {"n1": "skipped"} and "effect_mismatch" in result.codes()
    downgrade = check("defect_irreversible_downgrade")
    assert statuses(downgrade)["n2"] == "skipped" and "policy_ask" not in downgrade.codes()


def test_irreversible_tools_must_be_gated_by_the_task_policy():
    result = check("defect_irreversible_not_gated")
    assert result.codes() == ["irreversible_not_gated"] and statuses(result)["n2"] == "allow"
    assert set(planning_task_policy().ask_tools) == IRREVERSIBLE_TOOLS


def test_symbolic_refs_are_deferred_and_the_hash_names_what_is_known():
    result = check("valid_ref_write")
    assert result.accepted and statuses(result) == {"n1": "allow", "n2": "deferred"}
    node = result.preflight.nodes[1]
    assert node.deferred_arguments == ("order_id",)
    assert node.arguments_sha256 == canonical_hash({"known": {"note": "Customer requested gift wrap"}, "deferred": ["order_id"]})
    # Once part 3 substitutes the real value, the full arguments hash differently: a preflight grant cannot cover it.
    full = {"order_id": "ord_2003", "note": "Customer requested gift wrap"}
    assert canonical_hash(full) != node.arguments_sha256


def test_known_arguments_hash_exactly_like_the_runtime_gate():
    result = check("valid_linear_read")
    node = result.preflight.nodes[0]
    call = ToolCall("call_1", "get_order", json.dumps({"order_id": "ord_2002"}))
    assert node.arguments_sha256 == decode_for_policy(call)[1]
    assert node.decision.normalized_request["via"] == "policy"


def refund_grant(result, *, episode="parent-episode"):
    ask = result.preflight.by_status("ask")[0]
    return Grant(approval_id="apr_0123456789abcdef", episode_id=episode, policy_sha256=ask.decision.policy_sha256,
                 tool="issue_refund", arguments_sha256=ask.decision.requested_grant["arguments_sha256"],
                 normalized_grant=dict(ask.decision.requested_grant), expires_at="2099-01-01T00:00:00Z")


def test_an_exact_grant_allows_only_the_identical_call():
    asked = check("defect_policy_ask")
    grant = refund_grant(asked)
    context = PreflightContext(planning_task_policy(), grants=(grant,), parent_episode_id="parent-episode")
    allowed = check("defect_policy_ask", context)
    assert allowed.accepted and statuses(allowed)["n2"] == "allow"
    assert allowed.preflight.nodes[1].decision.rule_id == "approval.grant"
    assert allowed.preflight.nodes[1].decision.grant_id == grant.approval_id
    other = copy.deepcopy(plan_fixture("defect_policy_ask")["plan"])
    other["nodes"][1]["args"][1]["literal_json"] = "300"
    mismatch = PlanCheck.check(other, store_registry(), context, BUDGET)
    assert statuses(mismatch)["n2"] == "ask" and mismatch.codes() == ["policy_ask"]  # never a similar-call match
    wrong_parent = PreflightContext(planning_task_policy(), grants=(grant,), parent_episode_id="another-episode")
    assert statuses(check("defect_policy_ask", wrong_parent))["n2"] == "ask"
    assert PreflightContext.from_dict(context.as_dict()) == context


def test_untrusted_outputs_propagate_along_refs_into_later_decisions():
    plan = plan_fixture("valid_ref_write")["plan"]
    lineage = taint_lineage(Plan.from_dict(plan), store_registry())
    assert lineage["n1"] == (Trust.TRUSTED, ()) and lineage["n2"] == (Trust.UNTRUSTED, ("n1",))  # get_order output is untrusted
    sensitive = PreflightContext(planning_task_policy(taint_sensitive_tools=("add_order_note",)))
    result = PlanCheck.check(plan, store_registry(), sensitive, BUDGET)
    node = result.preflight.nodes[1]
    assert node.status == "ask" and node.decision.rule_id == "bulkhead.taint.sensitive_sink"
    assert node.taint_before is Trust.UNTRUSTED and node.taint_sources == ("n1",)
    literal = plan_fixture("defect_resource_mismatch")["plan"]
    literal["nodes"][0]["resource"] = "order:ord_2003"
    assert statuses(PlanCheck.check(literal, store_registry(), sensitive, BUDGET)) == {"n1": "allow"}  # trusted literal inputs
    trusted = plan_fixture("valid_fanout_subtask")["plan"]
    assert taint_lineage(Plan.from_dict(trusted), store_registry())["n2"] == (Trust.TRUSTED, ())  # search_orders is trusted
    assert taint_lineage(Plan.from_dict(trusted), store_registry())["n3"] == (Trust.UNTRUSTED, ("n2",))  # subtask output
    started_untrusted = taint_lineage(Plan.from_dict(plan), store_registry(), Trust.UNTRUSTED)
    assert all(trust is Trust.UNTRUSTED for trust, _ in started_untrusted.values())


def test_missing_specs_and_unproven_tiers_are_bulkhead_denials():
    registry = SteadyhandRegistry()
    source = store_registry()
    registry.register(source.get("get_order").handler, source.policy("get_order"), None, source.result_schema("get_order"),
                      security=None)
    registry.freeze()
    result = PlanCheck.check(plan_fixture("valid_linear_read")["plan"], registry, store_task_policy(), BUDGET)
    assert "contract_mismatch" in result.codes() and "policy_deny" in result.codes()
    assert result.preflight.nodes[0].decision.rule_id == "bulkhead.spec.missing"

    from waypoint.eval.react import sandbox_policy

    plan = {"plan_version": 1, "goal": "Count lines", "budget": {"max_llm_calls": 2, "max_tool_calls": 2, "max_wall_s": 120, "max_replans": 0},
            "nodes": [{"id": "n1", "goal": "Count", "kind": "tool", "tool": "run_shell",
                       "args": [{"name": "command", "literal_json": json.dumps("wc -l data.txt"), "ref": None}], "deps": [],
                       "effect": "write", "resource": "workspace:out", "checks": [], "outputs": [], "post": None, "alternatives": []}]}
    policy = sandbox_policy(SandboxTier.T2)
    unproven = PlanCheck.check(plan, exec_registry(), PreflightContext(policy), BUDGET)
    assert unproven.codes() == ["policy_deny"] and unproven.preflight.nodes[0].decision.rule_id == "bulkhead.tier.unavailable"
    proven = PlanCheck.check(plan, exec_registry(), PreflightContext(policy, available_tiers=(SandboxTier.T2,)), BUDGET)
    assert proven.accepted and statuses(proven) == {"n1": "allow"}


def test_deferred_refs_get_only_the_checks_their_static_types_allow():
    result = check("defect_deferred_ref_invalid")
    assert result.codes() == ["deferred_ref_invalid", "policy_ask"]
    fixture = plan_fixture("defect_deferred_ref_invalid")
    plan = copy.deepcopy(fixture["plan"])
    plan["nodes"][0]["outputs"][0]["schema_json"] = json.dumps({"type": "number", "enum": [100, 900]})
    some_within = PlanCheck.check(plan, store_registry(), POLICY_PRESETS["store_bounded_refund"](), BUDGET)
    assert some_within.codes() == ["policy_ask"]  # one member is inside the bound: the real value decides at runtime
    plan["nodes"][0]["outputs"][0]["schema_json"] = json.dumps({"type": "number"})
    plain = PlanCheck.check(plan, store_registry(), POLICY_PRESETS["store_bounded_refund"](), BUDGET)
    assert plain.codes() == ["policy_ask"] and plain.preflight.nodes[1].deferred_arguments == ("amount_inr",)


def test_subtasks_are_authorized_at_runtime():
    result = check("valid_parallel_reads")
    assert statuses(result) == {"n1": "allow", "n2": "allow", "n3": "subtask"}
    assert result.preflight.nodes[2].decision is None


def test_preflight_itself_performs_no_io(monkeypatch):
    plans = [Plan.from_dict(plan_fixture(name)["plan"]) for name in ("valid_ref_write", "defect_policy_ask", "valid_parallel_reads")]
    contexts = [PreflightContext(planning_task_policy()), PreflightContext(store_task_policy())]
    preflight(plans[0], store_registry(), contexts[0])

    def refuse(*args, **kwargs):
        raise AssertionError("preflight performed I/O")

    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    for plan in plans:
        for context in contexts:
            assert preflight(plan, store_registry(), context).nodes


def test_exec_effects_are_reviewed_as_workspace_writes():
    policy = ToolPolicy(Effect.EXEC, 5.0, idempotent=False)
    assert TOOL_CONTRACTS["run_python"].effect.value == "write" and policy.effect is Effect.EXEC
    assert TOOL_CONTRACTS["run_python"].expected_resource({}) == "workspace:out"
    assert isinstance(exec_registry().security("run_python"), SecuritySpec)
    with pytest.raises(ValueError):
        WaypointToolContract("x", "write", "order", resource_arg="a", resource_key="b")
