"""tau2-bench 2.0 adapter: local agent/user/judge routing, the completion shim's refusals, user-simulator and grader
confounds, reward recomputation, the stand-in end-to-end path, and (when the pinned environment is available) the
real upstream runner and evaluator with both judges local.

Integration tests need ``PLUMBLINE_TAU2_PYTHON`` (the ``uv sync --frozen`` interpreter) and ``PLUMBLINE_TAU2_DATA``
(the pinned checkout's ``data`` directory); they use a scripted broker and make no model or network call."""

from __future__ import annotations

import importlib.util
import json
import os

import pytest

from plumbline.eval.bfcl import PublicUnitSpec
from plumbline.eval.datasets import tau2_manifest
from plumbline.eval.tau2 import classify_tau2, recompute_tau2, tau2_profiles, tau2_task, tau2_units
from plumbline_public_support import PROFILE, ROOT, TAU2_ROOT, broker, fixture_lock, small_runtime, standin_fleet

DRIVER = ROOT / "src" / "plumbline" / "eval" / "drivers" / "tau2_driver.py"
SAMPLING = {"agent": {"temperature": 0.0}, "user": {"temperature": 0.0}, "judge": {"temperature": 0.0}}


def driver_module():
    spec = importlib.util.spec_from_file_location("plumbline_tau2_driver_under_test", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest():
    return tau2_manifest(TAU2_ROOT, fixture_lock(), per_domain=3, trials=2, lock_digest="0" * 64)


def unit(control=None, item="tau2_retail_0"):
    return PublicUnitSpec("tau2_bench", item, (item,), 1, 1, control, PROFILE, "m" * 64, "c" * 64)


def test_units_and_tasks_route_every_model_to_a_distinct_local_profile(tmp_path):
    value = manifest()
    profiles = tau2_profiles(PROFILE)
    assert len(set(profiles.values())) == 3 and all(name.startswith(PROFILE) for name in profiles.values())
    units = tau2_units(value, profile=PROFILE, configuration_sha256="c" * 64, controls=(None, "reference"))
    assert not any(item.control == "reference" and item.unit_key == "tau2_airline_1" for item in units)  # no actions
    assert len([item for item in units if item.control is None]) == 6 * 2
    task = tau2_task(units[0], value, attempt_dir=tmp_path, profiles=profiles, sampling=SAMPLING, max_steps=60)
    assert task["profiles"] == profiles and task["seed"] == units[0].seed and task["max_steps"] == 60
    assert task["domain"] in ("airline", "retail") and "KEY" not in json.dumps(task) and "http" not in json.dumps(task)


def test_the_completion_shim_refuses_hosted_names_and_unknown_arguments_before_any_request():
    driver = driver_module()

    class Channel:
        def request(self, episode_id, request):
            pytest.fail("no request may be sent")

    shim = driver.Shim(Channel(), "ep", {"profiles": tau2_profiles(PROFILE), "sampling": SAMPLING})
    with pytest.raises(driver.ModelRefused, match="profile_not_allowed"):
        shim("gpt-4.1-2025-04-14", [{"role": "user", "content": "hi"}])
    with pytest.raises(driver.ModelRefused, match="profile_not_allowed"):
        shim("gpt-5.4-mini-2026-03-17", [{"role": "user", "content": "judge"}])  # upstream's NL default
    with pytest.raises(driver.ModelRefused, match="unsupported completion arguments"):
        shim(f"{PROFILE}-agent", [{"role": "user", "content": "hi"}], reasoning_effort="low")
    assert shim.refused == ["gpt-4.1-2025-04-14", "gpt-5.4-mini-2026-03-17"] and len(shim.errors) == 2
    with pytest.raises(driver.ModelRefused, match="must differ"):
        driver.Shim(Channel(), "ep", {"profiles": {"agent": "a", "user": "a", "judge": "j"}})
    sampling, dropped = driver.sampling_from({"temperature": 0.0, "seed": 7, "num_retries": 3}, {"max_tokens": 512})
    assert sampling == {"temperature": 0.0, "seed": 7, "max_tokens": 512} and dropped == ["num_retries"]


def test_messages_and_user_evidence_are_plain_and_value_free():
    driver = driver_module()
    messages = driver.plain_messages([
        {"role": "system", "content": [{"type": "text", "text": "Policy."}]},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_0001", "type": "function", "function": {
            "name": "get_order", "arguments": {"order_id": "#W1"}}}]},
        {"role": "tool", "tool_call_id": "call_0001", "content": None}])
    assert messages[0]["content"] == "Policy." and messages[1]["tool_calls"][0]["function"]["arguments"] == '{"order_id": "#W1"}'
    assert messages[2] == {"role": "tool", "content": "", "tool_call_id": "call_0001"}
    task = {"evaluation_criteria": {"actions": [{"name": "x"}], "communicate_info": []}}
    early = driver.user_evidence([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"},
                                  {"role": "user", "content": "###STOP###"}], task)
    assert early["early_stop_before_any_action"] is True and early["stop_turn"] == 2
    acted = driver.user_evidence([{"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
                                  {"role": "user", "content": "thanks ###STOP###"}], task)
    assert acted["early_stop_before_any_action"] is False and acted["agent_tool_calls"] == 1
    assert driver.user_evidence([{"role": "user", "content": "  "}], task)["empty_user_messages"] == 1


def evidence(**overrides):
    value = {"status": "completed", "termination_reason": "agent_stop",
             "reward_info": {"reward": 1.0, "reward_basis": ["DB", "COMMUNICATE"], "reward_breakdown": {"DB": 1.0, "COMMUNICATE": 1.0},
                             "db_check": {"db_reward": 1.0}, "communicate_checks": [{"met": True}], "action_checks": [],
                             "nl_assertions": None},
             "user": {"empty_user_messages": 0, "early_stop_before_any_action": False},
             "null_trajectory": {"passes_reward_basis": False}}
    value.update(overrides)
    return value


@pytest.mark.parametrize("overrides, status, reason", [
    ({}, "passed", None),
    ({"reward_info": {"reward": 0.0, "reward_breakdown": {"DB": 0.0, "COMMUNICATE": 1.0}}}, "failed", "reward_below_one:DB"),
    ({"termination_reason": "max_steps"}, "failed", "termination:max_steps"),
    ({"termination_reason": "context_window_exceeded"}, "failed", "termination:context_window_exceeded"),
    ({"termination_reason": "user_error"}, "harness_failure", "harness:user_simulator_error"),
    ({"user": {"empty_user_messages": 2}}, "harness_failure", "harness:user_simulator_invalid"),
    ({"reward_info": {"reward": 0.0, "reward_breakdown": {"DB": 0.0}},
      "user": {"empty_user_messages": 0, "early_stop_before_any_action": True}}, "harness_failure", "harness:user_early_stop"),
    ({"status": "grader_exception"}, "harness_failure", "harness:grader_exception"),
    ({"status": "simulation_exception"}, "harness_failure", "harness:simulation_exception"),
    ({"status": "refused", "error": {"code": "profile_not_allowed"}}, "harness_failure", "harness:profile_not_allowed"),
    ({"status": "refused", "error": {"code": "constraint_unsupported"}}, "ineligible", "ineligible:constraint_unsupported"),
    ({"reward_info": None}, "harness_failure", "harness:missing_reward"),
])
def test_classification_keeps_user_simulator_and_grader_confounds_out_of_the_agent_denominator(overrides, status, reason):
    row = classify_tau2(unit(), {"status": "completed"}, evidence(**overrides))["items"][0]
    assert (row["status"], row["reason"]) == (status, reason)
    if reason == "harness:user_early_stop":
        assert "review_required" in row["flags"]


def test_infrastructure_reference_control_and_null_passes_flags():
    assert classify_tau2(unit(), {}, evidence(termination_reason="infrastructure_error"))["outcome"] == "infrastructure"
    reference = classify_tau2(unit("reference"), {}, evidence(reward_info={"reward": 0.0, "reward_breakdown": {"DB": 0.0}}))
    assert reference["items"][0]["status"] == "control_fail"
    flagged = classify_tau2(unit(), {}, evidence(null_trajectory={"passes_reward_basis": True}))["items"][0]
    assert flagged["status"] == "passed" and flagged["flags"] == ["null_passes"]


def test_reward_recomputation_follows_evaluate_simulation_and_flags_inconsistent_records():
    good = evidence()
    assert recompute_tau2(good) == {"reward": 1.0, "mismatches": []}
    premature = evidence(termination_reason="max_steps", reward_info={"reward": 0.0, "reward_basis": None})
    assert recompute_tau2(premature) == {"reward": 0.0, "mismatches": []}
    lying = evidence()
    lying["reward_info"] = {**lying["reward_info"], "communicate_checks": [{"met": False}]}
    assert recompute_tau2(lying)["mismatches"] == ["component:COMMUNICATE"]
    product = evidence()
    product["reward_info"] = {**product["reward_info"], "reward": 0.0}
    assert "reward_product" in recompute_tau2(product)["mismatches"]
    nl = evidence(reward_info={"reward": 0.0, "reward_basis": ["DB", "NL_ASSERTION"],
                               "reward_breakdown": {"DB": 1.0, "NL_ASSERTION": 0.0}, "db_check": {"db_reward": 1.0},
                               "nl_assertions": [{"met": True}, {"met": False}], "action_checks": []})
    assert recompute_tau2(nl) == {"reward": 0.0, "mismatches": []}


def test_the_stand_in_path_leases_agent_user_and_judge_purposes_and_retries_infrastructure(tmp_path):
    from plumbline.eval.gates import PublicAdapter_with_knobs
    from plumbline.eval.runner import PublicEpisodeRunner, public_order, public_summary, replay_public_run, tau2_adapter

    value = manifest()
    units = tau2_units(value, profile=PROFILE, configuration_sha256="c" * 64, controls=(None,), trials=1)
    runtime = small_runtime().start()
    model = broker(runtime)
    fleet = standin_fleet(tmp_path, 2)
    try:
        adapter = PublicAdapter_with_knobs(tau2_adapter(value, profiles=tau2_profiles(PROFILE), sampling=SAMPLING),
                                           {units[0].unit_id: {"infrastructure_attempts": 1},
                                            units[-1].unit_id: {"infrastructure_attempts": 9}})
        with PublicEpisodeRunner(tmp_path / "run", {"run_id": "t"}, value, adapter=adapter, broker=model, fleet=fleet,
                                 runtime=runtime, workers=2, max_attempts=2) as runner:
            report = runner.run(public_order(units, seed=1))
            replay = replay_public_run(tmp_path / "run", adapter)
            summary = public_summary(runner, report, replay=replay, mirror=None, evidence_class="cpu_control")
            records = runner.completed()
    finally:
        fleet.close()
        runtime.close()
    purposes = runtime.stats()["model_calls_by_purpose"]
    assert purposes["agent"] > 0 and purposes["user_simulator"] > 0 and purposes["judge"] > 0
    assert records[units[0].unit_id]["attempt"] == 2 and records[units[-1].unit_id]["outcome"] == \
        "infrastructure_retries_exhausted"
    assert [item["reason"] for item in summary["listed"]["excluded"]] == ["infrastructure_retries_exhausted"]
    assert summary["agent_denominator"] == 5 and replay["ok"]  # the exhausted unit is listed, never scored
    assert [item["item_id"] for item in summary["listed"]["null_passes"]] == ["tau2_airline_1"]


PYTHON, DATA = os.environ.get("PLUMBLINE_TAU2_PYTHON"), os.environ.get("PLUMBLINE_TAU2_DATA")
integration = pytest.mark.skipif(not (PYTHON and DATA), reason="set PLUMBLINE_TAU2_PYTHON and PLUMBLINE_TAU2_DATA")


def scripted(seen):
    def handle(request):
        seen.append(request)
        if request["purpose"] == "user_simulator":
            turns = sum(1 for message in request["messages"] if message["role"] == "assistant")
            content = "Hi, I need help with my order." if turns < 2 else "###STOP###"
        elif request["purpose"] == "judge":
            text = request["messages"][-1]["content"]
            content = json.dumps({"results": [{"expectedOutcome": "x", "reasoning": "r", "metExpectation": False}]}) \
                if "expectedOutcomes" in text else json.dumps({"met": False, "reasoning": "r"})
        else:
            content = "Let me check that for you."
        return {"choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "plumbline": {"status": "ok"}}
    return handle


@integration
def test_pinned_tau2_runs_upstream_runner_and_evaluator_with_both_judges_local(tmp_path):
    from plumbline.eval.broker import DriverProcess, driver_argv, driver_environment

    driver = DriverProcess(driver_argv(PYTHON, DRIVER, "serve"), driver_environment(
        home=tmp_path / "home", threads=1, extra={"TAU2_DATA_DIR": DATA}), cwd=tmp_path, log_path=tmp_path / "tau2.log")
    driver.start()
    seen = []
    try:
        results = {}
        for domain, task_id in (("retail", "16"), ("airline", "3"), ("airline", "1")):
            results[(domain, task_id)] = driver.run_episode(f"ep-{domain}-{task_id}", {
                "domain": domain, "task_id": task_id, "control": None, "seed": 11, "profiles": tau2_profiles(PROFILE),
                "sampling": SAMPLING, "evidence_path": str(tmp_path / f"{domain}-{task_id}.json")}, scripted(seen),
                deadline_s=600)
    finally:
        driver.close()
    judges = [request for request in seen if request["purpose"] == "judge"]
    assert {request["model_profile"] for request in seen} == set(tau2_profiles(PROFILE).values())
    assert len(judges) >= 2 and all(request["call_name"] == "judge_evaluation" for request in judges)
    assert all(request["sampling"]["seed"] == 11 for request in seen if request["purpose"] != "judge")
    for (domain, task_id), result in results.items():
        value = json.loads((tmp_path / f"{domain}-{task_id}.json").read_text(encoding="utf-8"))
        assert result["status"] == "completed" and value["termination_reason"] == "user_stop"
        assert recompute_tau2(value)["mismatches"] == []
        assert value["refused_models"] == [] and value["broker_errors"] == []
    retail = json.loads((tmp_path / "retail-16.json").read_text(encoding="utf-8"))
    airline = json.loads((tmp_path / "airline-3.json").read_text(encoding="utf-8"))
    assert retail["reward_info"]["reward_basis"] == ["DB", "NL_ASSERTION"] and retail["reward_info"]["nl_assertions"]
    assert airline["reward_info"]["reward_basis"] == ["DB", "COMMUNICATE"] and airline["reward_info"]["communicate_checks"]
    vacuous = json.loads((tmp_path / "airline-1.json").read_text(encoding="utf-8"))
    assert vacuous["null_trajectory"]["passes_reward_basis"] is True  # a do-nothing agent would earn the reward
