"""The three explicit execution modes: intended paths only, eligibility, approvals, the finalizer, resume, and ReAct."""

import json

import pytest

from waypoint.eval.react import run_react_baseline
from waypoint.execution import FinalizerConfig, scripted_subtask_factory, solver_request
from waypoint.manifest import manifest_difference
from waypoint.modes import (
    MODE_STYLES,
    PLAN_MODES,
    build_plan_run_manifest,
    eligibility,
    mode_config,
    mode_config_from_manifest,
)
from waypoint.planir import Plan
from waypoint.replay import replay_run
from waypoint.types import IMPLEMENTED_MODES, Mode

from waypoint_support import execution_case, manifest, run_mode, run_records, suite


def events(run, name):
    return [record for record in run_records(run) if record["event"] == name]


def test_dag_runs_reads_writes_subtasks_and_answers_with_citations(tmp_path):
    run = run_mode(tmp_path, "dag", ["status_read", "note_ticket_parallel", "gold_ticket_subtask"])
    assert [r.outcome for r in run.results] == ["success"] * 3 and all(r.replay_verified for r in run.results)
    gold = next(r for r in run.results if r.task_id == "wp_disc_gold_escalate_01")
    assert gold.purposes == {"planner": 1, "node_agent": 2, "solver": 1} and gold.status == "completed"
    status = next(r for r in run.results if r.task_id == "wp_lin_status_01")
    assert status.purposes == {"planner": 1, "solver": 1}  # a tool-only node never calls a model
    for attempt in events(run, "solver_attempt"):
        assert attempt["status"] == "answered" and attempt["citations"]
    finished = events(run, "node_finished")
    assert all(r["completion_rule"] == "execution_completion" for r in finished if r["outcome"] == "done")
    assert all(r["result"]["monitor_ref"] is None for r in finished)  # never a Waypoint monitor pass
    assert replay_run(run.run_dir, suite()).ok


def test_the_finalizer_sees_only_done_outputs_and_cannot_call_tools():
    plan = Plan.from_dict(execution_case("status_read")["plan"])
    request = solver_request(FinalizerConfig(), "goal", ["- n1 (Read order ord_2002): {}"], ["n1"])
    assert request.tools == [] and request.tool_choice is None
    assert request.response_format["json_schema"]["schema"]["properties"]["citations"]["items"]["enum"] == ["n1"]
    assert plan.nodes[0].id == "n1"


def test_an_uncited_or_foreign_citation_is_not_an_answer(tmp_path):
    bad = {"status_read": {"answer": "ord_2002 is shipped.", "citations": []}}
    run = run_mode(tmp_path, "dag", ["status_read"], answers=bad)
    assert run.results[0].outcome == "failure" and run.results[0].status == "solver:solver_citation_invalid"
    assert replay_run(run.run_dir, suite()).ok


def test_a_failed_node_means_missing_evidence_and_no_solver_call(tmp_path):
    calls = []
    plan = execution_case("status_read")["plan"]
    plan["nodes"][0]["args"][0]["literal_json"] = '"ord_9999"'  # the order does not exist: the tool fails
    run = run_mode(tmp_path, "dag", ["status_read"], plan_turns={"status_read": [{"content": json.dumps(plan)}]},
                   calls=calls)
    result = run.results[0]
    assert result.outcome == "failure" and result.status == "node:failed"
    (attempt,) = events(run, "solver_attempt")
    assert attempt["status"] == "solver_evidence_missing" and attempt["request_sha256"] is None
    solver_calls = [llama for task, owner, llama in calls if owner.endswith("/solver")]
    assert all(len(llama) == 0 for llama in solver_calls)  # the finalizer never invented an answer
    assert replay_run(run.run_dir, suite()).ok


def test_plan_solve_runs_one_instance_at_a_time_and_needs_a_chain(tmp_path):
    run = run_mode(tmp_path / "chain", "plan_solve", ["note_ticket_chain", "status_read"])
    assert [r.outcome for r in run.results] == ["success", "success"]
    for finished in events(run, "execution_finished"):
        assert finished["timings"]["max_running"] <= 1
    parallel = run_mode(tmp_path / "parallel", "plan_solve", ["not_linear"])
    assert parallel.results[0].outcome == "ineligible" and parallel.results[0].reason_code == "ineligible:plan_solve_not_linear"
    assert parallel.results[0].task_success is None and not events(parallel, "execution_started")
    assert replay_run(parallel.run_dir, suite()).ok


def test_rewoo_runs_tool_workers_without_models_and_refuses_subtasks(tmp_path):
    run = run_mode(tmp_path / "ok", "rewoo", ["note_ticket_parallel"])
    assert run.results[0].outcome == "success" and run.results[0].purposes == {"planner": 1, "solver": 1}
    refused = run_mode(tmp_path / "refused", "rewoo", ["gold_ticket_subtask"])
    result = refused.results[0]
    assert result.outcome == "ineligible" and result.reason_code == "ineligible:rewoo_subtask"
    assert not events(refused, "node_started") and result.purposes == {"planner": 1}
    assert eligibility("dag", Plan.from_dict(execution_case("gold_ticket_subtask")["plan"])) is None


def test_irreversible_nodes_take_the_exact_approval_path(tmp_path):
    approvals = execution_case("refund_ref_approval")["approvals"] + execution_case("cancel_fanin_approval")["approvals"]
    run = run_mode(tmp_path, "dag", ["refund_ref_approval", "cancel_fanin_approval"], approvals=approvals)
    assert [r.outcome for r in run.results] == ["success", "success"]
    started = events(run, "execution_started")
    assert all(entry["status"] == "deferred_to_runtime" for record in started for entry in record["approval"])
    decisions = [r for r in events(run, "runtime_policy_decision") if r["tool"] in ("issue_refund", "cancel_order")]
    assert [r["verdict"] for r in decisions] == ["ask", "ask"] and all(r["changed"] for r in decisions)
    irreversible = [r for r in events(run, "node_finished") if r["node_id"] in ("n2", "n3") and len(r["episodes"]) == 2]
    assert len(irreversible) == 2 and all(r["episodes"][1]["approved_from"] == r["episodes"][0]["episode_id"]
                                          for r in irreversible)
    assert replay_run(run.run_dir, suite()).ok


def test_under_deny_all_an_irreversible_plan_runs_nothing(tmp_path):
    run = run_mode(tmp_path, "dag", ["refund_ref_approval"])
    result = run.results[0]
    assert result.outcome == "permission_required" and result.status == "planning:permission_required"
    assert not events(run, "execution_started") and not (run.run_dir / "journals").exists()


def test_modes_differ_only_in_their_intended_controls(tmp_path):
    manifests = {}
    for mode in PLAN_MODES:
        config = mode_config(mode)
        assert config.planner.style == MODE_STYLES[mode] and mode_config_from_manifest(build_plan_run_manifest(
            "m", suite(), config=config, task_ids=["wp_lin_status_01"], model={"m": 1}, generation={}, serving={},
            scheduler={}, evidence="cpu_scripted_control_plane", local_artifact_root=tmp_path)) == config
        manifests[mode] = build_plan_run_manifest(
            "m", suite(), config=config, task_ids=["wp_lin_status_01"], model={"m": 1}, generation={"t": 0}, serving={},
            scheduler={}, evidence="cpu_scripted_control_plane", local_artifact_root=tmp_path).identity()
    base = manifests[Mode.DAG]
    for mode in (Mode.PLAN_SOLVE, Mode.REWOO):
        differing = {key for key in base if base[key] != manifests[mode][key]}
        assert differing <= {"mode", "plan_ir", "prompt", "scheduler"}, differing
        for same in ("suite", "task_ids", "model", "generation", "registry", "task_policy", "approval_mode", "budgets",
                     "fixtures", "recovery_policy"):
            assert base[same] == manifests[mode][same]
    assert mode_config("plan_solve", max_parallel=8).scheduler.max_parallel == 1
    with pytest.raises(ValueError):
        mode_config("react")


def test_react_is_unchanged_and_refuses_plan_modes(tmp_path):
    assert {Mode.REACT, Mode.PLAN_SOLVE, Mode.REWOO, Mode.DAG} <= IMPLEMENTED_MODES
    plan_manifest = build_plan_run_manifest("r", suite(), config=mode_config("dag"), task_ids=["wp_lin_status_01"],
                                            model={"m": 1}, generation={}, serving={}, scheduler={},
                                            evidence="cpu_scripted_control_plane", local_artifact_root=tmp_path)
    with pytest.raises(ValueError, match="react"):
        run_react_baseline(suite(), plan_manifest, run_dir=tmp_path / "r", client_factory=lambda *a: None)
    react = manifest("react-check", tmp_path, task_ids=["wp_lin_status_01"])
    assert react.mode == "react" and react.plan_ir is None
    assert manifest_difference(react.identity(), react.identity()) is None


def test_an_interrupted_execution_resumes_from_its_done_nodes_without_rerunning_them(tmp_path, monkeypatch):
    from waypoint import execution as execution_module

    names = ["note_ticket_chain"]
    original = execution_module.GraphExecution.started

    def crash_on_second(self, item, statuses):
        if item.node_id == "n2":  # the process dies on the scheduler thread right before n2 would start
            raise KeyboardInterrupt("simulated crash")
        return original(self, item, statuses)

    monkeypatch.setattr(execution_module.GraphExecution, "started", crash_on_second)
    with pytest.raises(KeyboardInterrupt):
        run_mode(tmp_path, "dag", names, run_id="wp3-resume")
    monkeypatch.setattr(execution_module.GraphExecution, "started", original)
    for claim in (tmp_path / "run" / "claims").glob("*.claim"):
        claim.unlink()  # a crash leaves the unit claim behind; the operator removes it before resuming
    journals_before = {path.name for path in (tmp_path / "run" / "journals").glob("*.jsonl")}
    run = run_mode(tmp_path, "dag", names, run_id="wp3-resume")
    assert run.resumed and run.results[0].outcome == "success" and run.results[0].replay_verified
    records = run_records(run)
    assert [r["node_id"] for r in records if r["event"] == "node_reused"] == ["n1"]
    second = [r for r in records if r["event"] == "execution_started"][-1]
    assert second["resumed_from"] is not None
    starts = [r["node_id"] for r in records if r["event"] == "node_started" and r["execution_id"] == second["execution_id"]]
    assert starts == ["n2"]  # n1 was never rerun
    journals_after = {path.name for path in (tmp_path / "run" / "journals").glob("*.jsonl")}
    assert len(journals_after - journals_before) == 1
    store_notes = sum(1 for r in records if r["event"] == "node_finished" and r["node_id"] == "n1")
    assert store_notes == 1
    assert replay_run(run.run_dir, suite()).ok


def test_a_completed_run_is_verified_and_never_rerun(tmp_path):
    first = run_mode(tmp_path, "dag", ["status_read"], run_id="wp3-done")
    again = run_mode(tmp_path, "dag", ["status_read"], run_id="wp3-done")
    assert again.resumed and again.attempts == 0 and again.results == first.results


def test_subtask_clients_are_built_per_instance_with_their_own_owner(tmp_path):
    owners = []
    scripts = {"wp_disc_gold_escalate_01": execution_case("gold_ticket_subtask")["subtasks"]}
    base = scripted_subtask_factory(scripts)

    def factory(task, node, instance, owner):
        owners.append(owner)
        return base(task, node, instance, owner)

    factory.pass_slot = False
    run = run_mode(tmp_path, "dag", ["gold_ticket_subtask"], subtask_factory=factory)
    assert run.results[0].outcome == "success" and owners and all(owner.endswith("/n3") for owner in owners)


# Part 4: waypoint and adapt are new rows; every earlier row keeps its exact configuration and hash

PART3_HASHES = {
    "plan_solve": "7307272758da2df040b8b071878defde94519af60db59a19a5e2de2e34c6c606",
    "rewoo": "32701b64295560416b80cfdd476fed4f8c661025816f19349e71fb86b425d749",
    "dag": "35bc8a29f6fb317c95d98ccd8ce275bb6d4bf32add9d83c35e88bc0819ec1a2a",
}


def test_earlier_mode_configurations_are_byte_identical_and_refuse_repair_controls():
    from waypoint.repair import RepairConfig

    for mode, digest in PART3_HASHES.items():
        config = mode_config(mode)
        assert config.sha256 == digest and config.as_dict()["postconditions"] == "off" and config.repair is None
        assert "monitor" not in config.as_dict()
    with pytest.raises(ValueError):
        mode_config("dag").__class__(Mode.DAG, mode_config("dag").planner, mode_config("dag").finalizer,
                                     mode_config("dag").scheduler, repair=RepairConfig())
    with pytest.raises(ValueError):
        mode_config("dag").__class__(Mode.DAG, mode_config("dag").planner, mode_config("dag").finalizer,
                                     mode_config("dag").scheduler, faults=({"task_id": "wp_lin_status_01"},))
    assert IMPLEMENTED_MODES == set(Mode)


def test_waypoint_and_adapt_differ_from_dag_only_in_their_intended_controls(tmp_path):
    from waypoint.repair import RepairConfig

    manifests = {}
    for mode in ("dag", "waypoint", "adapt"):
        config = mode_config(mode)
        built = build_plan_run_manifest("m", suite(), config=config, task_ids=["wp_lin_status_01"], model={"m": 1},
                                        generation={"t": 0}, serving={}, scheduler={}, evidence="cpu_scripted_control_plane",
                                        local_artifact_root=tmp_path)
        assert mode_config_from_manifest(built) == config
        manifests[mode] = built.identity()
    for mode in ("waypoint", "adapt"):
        differing = {key for key in manifests["dag"] if manifests["dag"][key] != manifests[mode][key]}
        assert differing <= {"mode", "plan_ir", "scheduler"}, differing  # same prompt, tools, policy, budgets rule, gold
        execution = manifests[mode]["plan_ir"]["execution"]
        assert execution["postconditions"] == "monitor" and execution["repair"]["version"] == 1
        assert execution["decomposition_schema_version"] == 1 and set(execution["repair_prompts"]) == {
            "decompose", "patch", "replan"}
    assert manifests["dag"]["plan_ir"]["planner"] == manifests["waypoint"]["plan_ir"]["planner"]  # the same planner
    adapt = manifests["adapt"]["plan_ir"]["execution"]
    assert adapt["repair"]["rungs"] == ["R0", "R1", "R2", "R5"] and adapt["adapt"]["direct_node"] == "task"
    assert mode_config("waypoint", repair=RepairConfig(max_patches=1)).sha256 != mode_config("waypoint").sha256


def test_waypoint_refuses_an_irreversible_action_gated_only_by_a_judge():
    plan = execution_case("cancel_fanin_approval")["plan"]
    assert eligibility("waypoint", Plan.from_dict(plan)) is None
    plan["nodes"][1]["post"] = {"check": "judge", "pointer": "", "value_json": None, "description": "not shipped"}
    assert eligibility("waypoint", Plan.from_dict(plan)) == "ineligible:waypoint_judge_gates_irreversible"
    assert eligibility("dag", Plan.from_dict(plan)) is None  # dag keeps its part 3 eligibility
