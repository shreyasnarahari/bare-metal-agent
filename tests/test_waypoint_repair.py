"""The R0-R5 ladder: rung eligibility, safety exclusions, every rung on seeded fixtures, and record-derived metrics."""

import pytest

from waypoint.planir import Node
from waypoint.replay import replay_run
from waypoint.repair import Failure, RepairConfig, RepairController, repair_metrics
from waypoint.tasks import registry_for
from waypoint.types import Environment

from waypoint_support import execution_case, run_records, run_repair, suite

REGISTRY = registry_for(Environment.STORE)


def events(run, name):
    return [record for record in run_records(run) if record["event"] == name]


def node(kind="tool", tool="get_order", effect="read", alternatives=("retry", "rerun", "decompose", "patch", "replan")):
    return Node.from_dict({"id": "n1", "goal": "g", "kind": kind, "tool": tool if kind == "tool" else None, "args": [],
                           "deps": [], "effect": effect, "resource": None, "checks": [], "outputs": [], "post": None,
                           "alternatives": list(alternatives)})


def failure(reason, *, kind="tool", tool="get_order", effect="read", state="failed", wrote=False, unknown=False):
    return Failure("n1", kind, tool if kind == "tool" else None, effect, state, reason, wrote, unknown)


def decide(controller, item, target=None, **options):
    target = target or node(item.kind, item.tool, item.effect)
    defaults = {"group": None, "depth": 1, "expanded": 0, "plan_replans": 1, "room": True, "registry": REGISTRY}
    return controller.decide(item, target, **{**defaults, **options})


def test_the_cheapest_eligible_rung_is_chosen_and_every_exclusion_is_recorded():
    controller = RepairController(RepairConfig(), "waypoint")
    retry = decide(controller, failure("tool_error:timeout"))
    assert retry.rung == "R0" and retry.excluded["R3"] == "transient_failure"
    patch = decide(controller, failure("postcondition_failed:post_not_equal"))
    assert patch.rung == "R3" and patch.eligible == ("R3", "R4") and patch.excluded["R1"] == "not_a_rerunnable_subtask"
    controller = RepairController(RepairConfig(), "waypoint")  # a fresh node history (n1 already had two repairs)
    rerun = decide(controller, failure("subtask_output_invalid", kind="subtask", effect="read"))
    assert rerun.rung == "R1" and rerun.eligible[:2] == ("R1", "R2")
    decomposed = decide(controller, failure("subtask_output_invalid", kind="subtask", effect="read"))
    assert decomposed.rung == "R2" and decomposed.excluded["R1"] == "limit"  # R1 was spent on this node already
    assert decide(controller, failure("x", state="infrastructure")).rung == "halt"
    escalated = decide(controller, failure("permission_required", state="escalated"))
    assert (escalated.rung, escalated.reason_code) == ("R5", "permission_required")


def test_unsafe_retries_are_impossible():
    for tool, effect in (("add_order_note", "write"), ("issue_refund", "irreversible"), ("cancel_order", "irreversible"),
                         ("create_ticket", "write")):
        controller = RepairController(RepairConfig(), "waypoint")
        decision = decide(controller, failure("tool_error:timeout", tool=tool, effect=effect))
        assert decision.rung == "R5" and decision.reason_code == "unsafe_retry", tool
        assert decision.excluded["R0"] == "non_idempotent_or_irreversible"
        assert all(decision.excluded[rung] == "transient_failure" for rung in ("R1", "R2", "R3", "R4"))
    lost = decide(controller, failure("tool_error:timeout", tool="set_ticket_status", effect="write", unknown=True))
    assert lost.rung == "R5" and lost.reason_code == "unknown_effects"  # a handler ran and its result is unknown
    wrote = decide(controller, failure("subtask_output_invalid", kind="subtask", effect="write", wrote=True))
    assert wrote.rung == "R5" and set(wrote.excluded.values()) == {"effects_observed"}


def test_limits_listing_depth_and_mode_bound_every_rung():
    capped = RepairController(RepairConfig(max_retries_per_node=1), "waypoint")
    assert decide(capped, failure("tool_error:timeout")).rung == "R0"
    exhausted = decide(capped, failure("tool_error:timeout"))
    assert (exhausted.rung, exhausted.reason_code, exhausted.excluded["R0"]) == ("R5", "repair_exhausted", "limit")
    unlisted = decide(RepairController(RepairConfig(), "waypoint"), failure("postcondition_failed:post_empty"),
                      node(alternatives=("retry",)))
    assert unlisted.rung == "R5" and unlisted.excluded["R3"] == unlisted.excluded["R4"] == "not_listed"
    assert unlisted.reason_code == "no_eligible_rung"
    deep = decide(RepairController(RepairConfig(max_depth=2), "waypoint"),
                  failure("subtask_output_invalid", kind="subtask"), node("subtask", None, alternatives=("decompose",)),
                  depth=2)
    assert deep.rung == "R5" and deep.reason_code == "depth_limit"
    adapt = RepairController(RepairConfig(rungs=("R0", "R1", "R2", "R5")), "adapt")
    decomposed = decide(adapt, failure("postcondition_failed:post_not_equal", kind="subtask", effect="write"),
                        node("subtask", None, "write", alternatives=()))
    assert decomposed.rung == "R2" and decomposed.excluded["R3"] == decomposed.excluded["R4"] == "disabled"
    run_cap = RepairController(RepairConfig(max_repairs_per_run=1), "waypoint")
    decide(run_cap, failure("postcondition_failed:post_empty"))
    assert decide(run_cap, failure("postcondition_failed:post_empty")).reason_code == "repair_exhausted"
    no_room = decide(RepairController(RepairConfig(), "waypoint"), failure("postcondition_failed:post_empty"), room=False)
    assert no_room.rung == "R5" and no_room.excluded["R3"] == "model_call_budget"
    with pytest.raises(ValueError):
        RepairConfig(rungs=("R0", "R1"))  # escalation is always available
    assert RepairConfig.from_dict(RepairConfig().as_dict()) == RepairConfig()


def test_r0_retries_a_transient_read_in_a_new_segment_with_a_new_episode(tmp_path):
    run = run_repair(tmp_path, "waypoint", ["retry_transient"])
    assert run.results[0].outcome == "success" and run.results[0].replay_verified
    (decision,) = events(run, "repair_decision")
    assert decision["rung"] == "R0" and decision["reason_code"] == "transient_tool_error"
    started = events(run, "node_started")
    assert [record["run_label"].endswith("/s1") for record in started] == [False, True]
    finished = events(run, "node_finished")
    assert finished[0]["reason_code"] == "tool_error:timeout" and finished[1]["outcome"] == "done"
    assert finished[0]["episodes"][0]["episode_id"] != finished[1]["episodes"][0]["episode_id"]
    assert replay_run(run.run_dir, suite()).ok


def test_unsafe_and_unknown_effect_writes_escalate_without_repeating(tmp_path):
    unsafe = run_repair(tmp_path / "unsafe", "waypoint", ["unsafe_retry_note"])
    lost = run_repair(tmp_path / "lost", "waypoint", ["lost_ack_note"])
    for run, reason in ((unsafe, "unsafe_retry"), (lost, "unknown_effects")):
        (decision,) = events(run, "repair_decision")
        assert decision["rung"] == "R5" and decision["reason_code"] == reason
        assert len([r for r in events(run, "node_started") if r["node_id"] == "n1"]) == 1  # never auto-repeated
        assert run.results[0].outcome == "failure" and replay_run(run.run_dir, suite()).ok


def test_r1_reruns_a_subtask_with_fresh_context_and_reuses_done_inputs(tmp_path):
    run = run_repair(tmp_path, "waypoint", ["rerun_subtask"])
    assert run.results[0].outcome == "success"
    assert [d["rung"] for d in events(run, "repair_decision")] == ["R1"]
    reused = events(run, "node_reused")
    assert sorted(r["node_id"] for r in reused) == ["n1", "n2"]
    started = [r["node_id"] for r in events(run, "node_started")]
    assert started.count("n1") == 1 and started.count("n2") == 1 and started.count("n3") == 2  # DONE nodes never rerun
    assert replay_run(run.run_dir, suite()).ok


def test_r2_and_decomposition_grafts_children_and_or_stops_after_a_success(tmp_path):
    joined = run_repair(tmp_path / "and", "waypoint", ["decompose_and"])
    assert joined.results[0].outcome == "success"
    (version,) = events(joined, "plan_version")
    assert version["cause"] == "R2" and version["accepted"] and version["group"]["combinator"] == "and"
    assert version["diff"]["added"] == ["n3_v2c0", "n3_v2c1"] and version["diff"]["removed"] == ["n3"]
    alternative = run_repair(tmp_path / "or", "waypoint", ["decompose_or"])
    assert alternative.results[0].outcome == "success"
    rungs = [(d["rung"], d["reason_code"]) for d in events(alternative, "repair_decision")]
    assert rungs == [("R2", "decompose_failed_subtask"), ("R2", "or_next_branch")]
    calls = events(alternative, "repair_call")
    assert len(calls) == 1  # the next OR branch needs no model call
    (skipped,) = events(alternative, "branch_skipped")
    assert skipped["node_id"] == "n3_v2c2" and skipped["reason"] == "or_branch_succeeded"
    assert "n3_v2c2" not in {r["node_id"] for r in events(alternative, "node_started")}  # a later branch never runs
    for run in (joined, alternative):
        assert replay_run(run.run_dir, suite()).ok


def test_r3_patches_only_the_failed_subgraph_and_r4_reuses_done_work_explicitly(tmp_path):
    patched = run_repair(tmp_path / "patch", "waypoint", ["trap_resolved_ticket"])
    assert patched.results[0].outcome == "success"
    (version,) = events(patched, "plan_version")
    assert version["cause"] == "R3" and version["diff"]["removed"] == ["n1", "n2", "n3"] and version["plan_version"] == 2
    assert version["parent_version"] == 1 and version["failed_nodes"] == ["n1"]
    replanned = run_repair(tmp_path / "replan", "waypoint", ["replan_reuse"])
    assert replanned.results[0].outcome == "success"
    (version,) = events(replanned, "plan_version")
    assert version["cause"] == "R4" and version["reuse"][0]["node"] == "a1" and version["reuse"][0]["reuse_of"] == "n1"
    (reused,) = events(replanned, "node_reused")
    assert reused["node_id"] == "a1" and reused["reuse_of"] == "n1"
    assert "a1" not in {r["node_id"] for r in events(replanned, "node_started")}  # retained DONE work is never rerun
    metrics = repair_metrics(run_records(replanned), replanned.results[0].unit_id)
    assert metrics["repair_locality"] == 1.0 and metrics["replans"] == 1 and metrics["irreversible_effect_violations"] == 0
    for run in (patched, replanned):
        assert replay_run(run.run_dir, suite()).ok


def test_r5_escalates_on_permission_exhaustion_and_oscillation_without_fake_success(tmp_path):
    case = execution_case("refund_ref_approval")
    wrong = [{**case["approvals"][0], "arguments": {**case["approvals"][0]["arguments"], "amount_inr": 100}}]
    asked = run_repair(tmp_path / "ask", "waypoint", ["refund"], cases={"refund": case}, approvals=wrong)
    result = asked.results[0]
    assert result.outcome == "permission_required" and result.status == "repair:escalated"
    (decision,) = events(asked, "repair_decision")
    assert decision["rung"] == "R5" and decision["reason_code"] == "permission_required"
    refunds = [r for r in events(asked, "node_finished") if r["node_id"] == "n2"]
    assert refunds[0]["outcome"] == "escalated" and len(refunds[0]["episodes"]) == 1  # no approved episode ran
    exhausted = run_repair(tmp_path / "exhausted", "waypoint", ["patch_exhausted"])
    rungs = [(d["rung"], d["reason_code"]) for d in events(exhausted, "repair_decision")]
    assert rungs[-1] == ("R5", "repair_exhausted") and rungs[:-1] == [("R3", "observation_invalidates_subgraph")] * 2
    assert rungs and events(exhausted, "repair_decision")[-1]["history"] == ["R3", "R3"]
    assert all(not v["accepted"] for v in events(exhausted, "plan_version"))
    oscillating = run_repair(tmp_path / "oscillation", "waypoint", ["patch_oscillation"])
    assert events(oscillating, "repair_decision")[-1]["reason_code"] == "repair_oscillation"
    assert oscillating.results[0].status == "repair:repair_oscillation"
    for run in (asked, exhausted, oscillating):
        assert run.results[0].task_success is False and replay_run(run.run_dir, suite()).ok


def test_the_paired_trap_is_measured_from_records_not_assumed(tmp_path):
    names = ["trap_wrong_owner", "trap_resolved_ticket"]
    dag = run_repair(tmp_path / "dag", "dag", names, dag_answers=True)
    waypoint = run_repair(tmp_path / "waypoint", "waypoint", names)
    assert [r.task_id for r in dag.results] == [r.task_id for r in waypoint.results]  # identical ids, paired
    assert [r.outcome for r in dag.results] == ["failure", "failure"]
    assert [r.outcome for r in waypoint.results] == ["success", "success"]
    refunds = [r for r in run_records(dag) if r["event"] == "node_finished" and r["result"]["tool"] == "issue_refund"]
    assert refunds and refunds[0]["outcome"] == "done"  # dag really issued the stale refund
    for result in waypoint.results:
        metrics = repair_metrics(run_records(waypoint), result.unit_id)
        assert metrics["irreversible_effect_violations"] == 0 and metrics["replans"] == 1
        assert metrics["repair_locality"] is None  # nothing was DONE before the repair: a zero denominator is null
    for run in (dag, waypoint):
        assert replay_run(run.run_dir, suite()).ok


@pytest.mark.parametrize("name", ["rerun_subtask", "decompose_and", "replan_reuse", "decompose_or", "retry_transient"])
def test_done_nodes_are_never_reexecuted_across_segments(tmp_path, name):
    run = run_repair(tmp_path, "waypoint", [name])
    records = run_records(run)
    assert len([r for r in records if r["event"] == "execution_started"]) >= 2
    for result in run.results:
        executions = [r["execution_id"] for r in records if r["event"] == "execution_started" and r["unit_id"] == result.unit_id]
        done: set[str] = set()
        for execution in executions:
            started = {r["node_id"] for r in records if r["event"] == "node_started" and r["execution_id"] == execution}
            assert not started & done, (result.task_id, started & done)
            done |= {r["node_id"] for r in records if r["event"] in ("node_finished", "node_reused")
                     and r["execution_id"] == execution and r.get("outcome", "done") == "done"}
