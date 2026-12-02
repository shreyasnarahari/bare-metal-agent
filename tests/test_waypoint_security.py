"""Part 3 security: typed ref substitution, dependency trust, runtime re-authorization, initial child taint, approvals."""

import json

import pytest

from bulkhead.approvals import DenyAll, ScriptedApproval, ScriptedApprover
from bulkhead.policy import Verdict
from bulkhead.taint import Trust
from steadyhand.journal import read_journal
from steadyhand.replay import replay_episode, run_claimed_episode
from steadyhand.security import SecurityConfig, decode_for_policy, store_task_policy
from steadyhand.store import load_fixture
from waypoint.check import POLICY_PRESETS, PlanCheck, TaskBudget
from waypoint.execution import ToolCallClient
from waypoint.planir import Plan
from waypoint.preflight import PreflightContext, planning_task_policy
from waypoint.refs import RefResolutionError, SourceOutput, output_schemas, resolve, select_value
from waypoint.security import (
    TRUSTED,
    NodeTrust,
    approve_plan,
    child_ended_untrusted,
    input_trust,
    output_trust,
    preflight_by_node,
    reauthorize,
)
from waypoint.tasks import store_registry

from waypoint_support import execution_case, suite

REGISTRY = store_registry()


def plan_of(name: str) -> Plan:
    return Plan.from_dict(execution_case(name)["plan"])


def source(plan: Plan, node_id: str, outputs) -> SourceOutput:
    node = next(node for node in plan.nodes if node.id == node_id)
    return SourceOutput(node_id, "a" * 64, outputs, output_schemas(plan, REGISTRY, node))


def payments_schema_value():
    """A list_payments result the registry's schema accepts (built from the Waypoint store fixture)."""
    from steadyhand.tools import list_payments

    return list_payments(suite().fixtures.store("store_v1"), order_id="ord_2011")


# Selection and substitution


def test_rfc6901_selection_distinguishes_missing_out_of_range_and_wrong_type():
    value = {"a": [{"b": 1}], "c": "x"}
    assert select_value(value, ("a", "0", "b")) == 1
    with pytest.raises(LookupError, match="missing"):
        select_value(value, ("z",))
    with pytest.raises(LookupError, match="out_of_range"):
        select_value(value, ("a", "3"))
    with pytest.raises(TypeError, match="wrong_type"):
        select_value(value, ("c", "d"))
    with pytest.raises(TypeError, match="wrong_type"):
        select_value(value, ("a", "01"))


def test_a_ref_resolves_to_a_typed_argument_whose_hash_is_the_runtime_gate_hash():
    plan = plan_of("refund_ref_approval")
    value = payments_schema_value()
    resolution = resolve(plan, plan.nodes[1], {"n1": source(plan, "n1", {"result": value})}, REGISTRY, max_fanout=8)
    (instance,) = resolution.instances
    assert instance.arguments == {"order_id": "ord_2011", "amount_inr": 200, "reason": "Smaller than listed"}
    call = ToolCallClient("issue_refund", instance.arguments, "wp_n2").call
    assert decode_for_policy(call)[1] == instance.arguments_sha256  # the decision names exactly the call that runs
    (record,) = resolution.refs
    assert record.source_node == "n1" and record.pointer == "/result/order_id" and len(record.value_sha256) == 64
    assert "ord_2011" not in json.dumps(record.as_dict())  # values never enter the record


def test_a_value_off_the_source_schema_or_the_target_schema_fails_before_any_handler():
    plan = plan_of("refund_ref_approval")
    broken = dict(payments_schema_value(), order_id=17)  # the tool returned something off its declared type
    with pytest.raises(RefResolutionError) as error:
        resolve(plan, plan.nodes[1], {"n1": source(plan, "n1", {"result": broken})}, REGISTRY, max_fanout=8)
    assert error.value.reason == "source_schema" and error.value.code == "ref_resolution_failed"
    with pytest.raises(RefResolutionError) as error:
        resolve(plan, plan.nodes[1], {}, REGISTRY, max_fanout=8)
    assert error.value.reason == "not_done"


def test_fan_out_instances_are_ordered_explicit_when_empty_and_bounded():
    plan = plan_of("fanout_notes")
    n5 = plan.nodes[4]
    resolution = resolve(plan, n5, {"n4": source(plan, "n4", {"targets": ["ord_2007", "ord_2001"]})}, REGISTRY, max_fanout=8)
    assert [i.instance_id for i in resolution.instances] == ["n5.0", "n5.1"]
    assert [i.arguments["order_id"] for i in resolution.instances] == ["ord_2007", "ord_2001"]
    assert resolution.refs[0].items == 2
    empty = resolve(plan, n5, {"n4": source(plan, "n4", {"targets": []})}, REGISTRY, max_fanout=8)
    assert empty.empty_fanout and empty.instances == ()
    with pytest.raises(RefResolutionError) as error:
        resolve(plan, n5, {"n4": source(plan, "n4", {"targets": ["ord_1"] * 9})}, REGISTRY, max_fanout=8)
    assert error.value.reason == "fanout_exceeded"
    with pytest.raises(RefResolutionError) as error:
        resolve(plan, n5, {"n4": source(plan, "n4", {"targets": [5]})}, REGISTRY, max_fanout=8)
    assert error.value.reason == "source_schema"  # a declared array of strings that holds a number


def test_structured_values_are_passed_as_they_are_and_byte_bounds_hold():
    plan = plan_of("open_tickets_subtask")
    ticket = {"ticket_id": "tkt_9101", "customer_id": "cus_201", "order_id": None, "subject": "s", "status": "open",
              "created_at": "2026-01-01T00:00:00Z", "transitions": [], "idempotency_key": None}
    sources = {node_id: source(plan, node_id, {"result": dict(ticket, ticket_id=f"tkt_910{i}")})
               for i, node_id in enumerate(("n1", "n2", "n3"), start=1)}
    resolution = resolve(plan, plan.nodes[3], sources, REGISTRY, max_fanout=8)
    assert resolution.instances[0].arguments["first"] == dict(ticket, ticket_id="tkt_9101")  # an object, not a string
    with pytest.raises(RefResolutionError) as error:
        resolve(plan, plan.nodes[3], sources, REGISTRY, max_fanout=8, max_bytes=64)
    assert error.value.reason == "too_large"


def test_a_resolved_argument_the_tool_schema_rejects_is_target_schema():
    plan = plan_of("refund_ref_approval")
    data = plan.as_dict()
    data["nodes"][1]["args"][1] = {"name": "amount_inr", "literal_json": None,
                                   "ref": {"node": "n1", "pointer": "/result/order_id", "many": False}}
    swapped = Plan.from_dict(data)  # PlanCheck would refuse this (type_mismatch); runtime still validates again
    with pytest.raises(RefResolutionError) as error:
        resolve(swapped, swapped.nodes[1], {"n1": source(swapped, "n1", {"result": payments_schema_value()})}, REGISTRY,
                max_fanout=8)
    assert error.value.reason == "target_schema"


# Trust


def test_trust_follows_consumed_refs_reviewed_output_trust_and_child_evidence():
    cancel = plan_of("cancel_fanin_approval")
    n1, n2, n3 = cancel.nodes
    search = output_trust(n1, REGISTRY, input_trust(n1, {}))
    assert search == TRUSTED  # search_orders output is reviewed trusted
    read = output_trust(n2, REGISTRY, input_trust(n2, {"n1": search}))
    assert read.untrusted and read.sources == ("n2",)  # get_order output is untrusted
    consumer = input_trust(n3, {"n1": search, "n2": read})
    assert consumer.untrusted and consumer.sources == ("n2",)
    assert input_trust(n1, {}, Trust.UNTRUSTED).untrusted  # an untrusted run starts untrusted everywhere
    gold = plan_of("gold_ticket_subtask")
    assert output_trust(gold.nodes[2], REGISTRY, TRUSTED).untrusted  # model-authored output is never trusted
    assert output_trust(n1, REGISTRY, TRUSTED, child_untrusted=True).untrusted  # child evidence wins
    assert child_ended_untrusted([{"event": "episode_started", "bulkhead": {"initial_taint": "untrusted"}}])
    assert not child_ended_untrusted([{"event": "episode_started", "bulkhead": {}}])
    with pytest.raises(ValueError):
        NodeTrust(Trust.TRUSTED, ("n1",))


# Runtime re-authorization


def test_a_deferred_preflight_is_decided_again_with_the_substituted_value_and_actual_trust():
    plan = plan_of("refund_ref_approval")
    context = PreflightContext(planning_task_policy())
    check = PlanCheck.check(plan, REGISTRY, context, TaskBudget.for_steps(5))
    preflight = preflight_by_node(check.preflight)
    assert preflight["n2"].status == "ask" and preflight["n2"].deferred_arguments == ("order_id",)
    resolution = resolve(plan, plan.nodes[1], {"n1": source(plan, "n1", {"result": payments_schema_value()})}, REGISTRY,
                         max_fanout=8)
    decision = reauthorize(plan.nodes[1], resolution.instances[0], registry=REGISTRY, context=context,
                           trust=NodeTrust(Trust.UNTRUSTED, ("n1",)), preflight=preflight["n2"])
    assert decision.verdict is Verdict.ASK and decision.changed  # the preflight could not have seen this request
    assert decision.arguments_sha256 != preflight["n2"].arguments_sha256  # a preflight grant never covers it
    record = decision.record()
    assert record["taint_before"] == "untrusted" and record["requested_grant_sha256"] is not None
    denied = PreflightContext(POLICY_PRESETS["store_deny_refund"]())
    assert reauthorize(plan.nodes[1], resolution.instances[0], registry=REGISTRY, context=denied, trust=TRUSTED,
                       preflight=None).verdict is Verdict.DENY
    with pytest.raises(ValueError):
        reauthorize(plan_of("gold_ticket_subtask").nodes[2], resolution.instances[0], registry=REGISTRY, context=context,
                    trust=TRUSTED, preflight=None)


def test_plan_level_approval_needs_the_declared_approver_for_every_known_ask():
    context = PreflightContext(planning_task_policy())
    literal = execution_case("refund_ref_approval")["plan"]
    literal["nodes"][1]["args"][0] = {"name": "order_id", "literal_json": '"ord_2011"', "ref": None}
    literal["nodes"][1]["resource"] = "order:ord_2011"
    report = PlanCheck.check(literal, REGISTRY, context, TaskBudget.for_steps(5)).preflight
    entry = {"tool": "issue_refund", "arguments": {"order_id": "ord_2011", "amount_inr": 200, "reason": "Smaller than listed"}}
    approved, answers = approve_plan(report, ScriptedApprover((ScriptedApproval(entry["tool"], entry["arguments"]),)))
    assert approved and [a.status for a in answers] == ["approved"] and answers[0].request_sha256 is not None
    assert approve_plan(report, DenyAll()) == (False, approve_plan(report, DenyAll())[1])
    assert not approve_plan(report, ScriptedApprover(()))[0]  # anything unlisted is declined
    deferred = PlanCheck.check(execution_case("refund_ref_approval")["plan"], REGISTRY, context, TaskBudget.for_steps(5))
    ok, answers = approve_plan(deferred.preflight, ScriptedApprover(()))
    assert ok and answers[0].status == "deferred_to_runtime"  # decided later, on the concrete request
    assert not approve_plan(deferred.preflight, DenyAll())[0]


# SecurityConfig.initial_taint (Steadyhand) through a real child episode


def tool_episode(tmp_path, config: SecurityConfig, tool="get_order", arguments=None, label="child"):
    client = ToolCallClient(tool, arguments or {"order_id": "ord_1001"}, "wp_n1")
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    result = run_claimed_episode(tmp_path, client, store_registry(), load_fixture().clone(), messages, security=config,
                                 run_label=label)
    return result, read_journal(result.journal_path)


def test_an_untrusted_child_starts_untrusted_asks_at_a_sensitive_sink_and_replays(tmp_path):
    policy = store_task_policy(taint_sensitive_tools=("issue_refund",))
    arguments = {"order_id": "ord_1001", "amount_inr": 10, "reason": "test"}
    trusted, trusted_records = tool_episode(tmp_path, SecurityConfig(policy), "issue_refund", arguments, "trusted")
    decision = next(r for r in trusted_records if r["event"] == "policy_decision")
    assert decision["verdict"] == "allow" and decision["taint_before"] == "trusted"
    untrusted, records = tool_episode(tmp_path, SecurityConfig(policy, initial_taint=Trust.UNTRUSTED), "issue_refund",
                                      arguments, "untrusted")
    decision = next(r for r in records if r["event"] == "policy_decision")
    assert decision["verdict"] == "ask" and decision["taint_before"] == "untrusted"
    assert records[0]["bulkhead"]["initial_taint"] == "untrusted" and untrusted.status.value == "escalated"
    assert not any(r["event"] == "tool_result" and r["handler_called"] for r in records)
    replay_episode(untrusted.journal_path, store=load_fixture().clone(), registry=store_registry())
    assert untrusted.episode_id != trusted.episode_id  # the initial trust is part of the identity


def test_the_default_initial_taint_is_absent_from_every_serialization():
    config = SecurityConfig(store_task_policy())
    assert set(config.as_dict()) == {"version", "task_policy", "approval_mode", "grants", "available_tiers"}
    assert SecurityConfig.from_dict(config.as_dict()) == config and config.initial_taint is Trust.TRUSTED
    untrusted = SecurityConfig(store_task_policy(), initial_taint="untrusted")
    assert untrusted.as_dict()["initial_taint"] == "untrusted" and untrusted.sha256() != config.sha256()
    assert SecurityConfig.from_dict(untrusted.as_dict()) == untrusted
    with pytest.raises(Exception, match="only when it is untrusted"):
        SecurityConfig.from_dict({**config.as_dict(), "initial_taint": "trusted"})
