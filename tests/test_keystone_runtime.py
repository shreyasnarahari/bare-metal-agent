"""Keystone part 1 runtime: exactly one SwitchboardRuntime/PlumblineRuntime, stage roles on existing Switchboard roles,
slots leased only for generation, fake T4/L4/tall/impossible capacity with total-context arithmetic and slot-preserving
shrink, the two-stage frozen guard and autotune selection arithmetic."""

import json
import threading
from pathlib import Path

import pytest

from keystone.eval.gate import autotune_arithmetic
from keystone.runtime import STAGE_ROLES, KeystoneRuntime, LeasedClient, fit_capacity
from keystone.types import Stage
from plumbline.runtime import PlumblineRuntime
from switchboard.runtime import SwitchboardRuntime
from switchboard.types import Role
from tidemark.runtime import HardwareEnvelope, LlamaCapabilities, ResourceBudget
from toolsmith.hardware import Hardware
from waypoint.eval.tuning import FrozenShapeViolation

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "keystone" / "envelopes.json").read_text())


def envelope(name):
    item = FIXTURE["envelopes"][name]
    hardware = Hardware(item["gpu"], item["compute_cap"], item["vram_mib"], item["cpus"], item["ram_mib"], item["disk_mib"])
    return HardwareEnvelope.from_hardware(hardware, vram_free=item["vram_free_mib"], ram_free=item["ram_free_mib"],
                                          llama=LlamaCapabilities.from_help(FIXTURE["help"], build=FIXTURE["build"]))


def test_the_runtime_wraps_exactly_one_switchboard_and_plumbline_runtime():
    runtime = KeystoneRuntime.declared(slots=1, episode_workers=1)
    assert isinstance(runtime.switchboard, SwitchboardRuntime) and isinstance(runtime.plumbline, PlumblineRuntime)
    identity = runtime.identity()
    assert identity["runtimes"] == {"switchboard": 1, "plumbline": 1, "telltale": 0}
    assert identity["stage_roles"] == {"triage": "lead", "investigator": "worker", "scribe": "verifier"}
    assert STAGE_ROLES == {"triage": Role.LEAD, "investigator": Role.WORKER, "scribe": Role.VERIFIER}
    with pytest.raises(TypeError):
        KeystoneRuntime(object())  # type: ignore[arg-type]


def test_every_stage_leases_through_the_one_admission_path_and_only_during_generation():
    runtime = KeystoneRuntime.declared(slots=1, episode_workers=2)
    seen = {}

    class Inner:
        def settings(self):
            return {"model": "fake"}

        def complete(self, messages, tools, *, tool_choice="auto"):
            seen["busy"] = runtime.switchboard.scheduler.slots.stats()["leases"]
            return "turn"

    with runtime:
        for stage in STAGE_ROLES:
            client = runtime.client(Inner(), f"unit:{stage}", stage)
            assert isinstance(client, LeasedClient) and client.complete([], []) == "turn" and client.calls == 1
            runtime.end_owner(f"unit:{stage}")
        stats = runtime.stats()
    assert stats["switchboard"]["calls_by_role"] == {"lead": 1, "worker": 1, "verifier": 1}
    assert stats["slots"]["leases"] == 3 and stats["model_calls_by_purpose"] == {"agent": 2, "judge": 1}
    with pytest.raises(Exception):
        with runtime.leased("x", "planner"):
            pass


@pytest.mark.parametrize("name", ["t4", "l4", "tight_t4", "no_vram"])
def test_capacity_fits_detected_envelopes_preserving_per_slot_context_or_records_did_not_fit(name):
    env = envelope(name)
    for shape in ("wide", "tall"):
        record, plan = fit_capacity(env, shape=shape, help_text=FIXTURE["help"], budget=ResourceBudget.from_envelope(env))
        status, per_slot, slots = FIXTURE["expected"][name][shape]
        assert record["status"] == status
        if status == "fits":
            assert plan.per_slot_context == per_slot and plan.agent_slots == slots
            assert plan.total_context == plan.per_slot_context * plan.total_slots
            serving = record["serving"]
            assert serving["total_context"] == serving["per_slot_context"] * serving["total_slots"]
            smaller = plan.shrink() if plan.agent_slots > 1 else None
            if smaller is not None:
                assert smaller.per_slot_context == plan.per_slot_context and smaller.agent_slots == plan.agent_slots - 1
        else:
            assert plan is None and record["reason"] == "did_not_fit" and record["candidates"]


def test_detected_capacity_builds_one_runtime_from_the_fitted_plan():
    env = envelope("l4")
    record, plan = fit_capacity(env, shape="wide", help_text=FIXTURE["help"], budget=ResourceBudget.from_envelope(env))
    runtime = KeystoneRuntime.from_capacity(plan, capacity=record)
    assert runtime.scheduler_plan.agent_slots == 4 and runtime.identity()["capacity"]["status"] == "fits"


def test_scored_work_needs_a_frozen_record_and_a_resource_change_opens_a_new_segment():
    env = envelope("t4")
    record, plan = fit_capacity(env, shape="wide", help_text=FIXTURE["help"], budget=ResourceBudget.from_envelope(env))
    runtime = KeystoneRuntime.from_capacity(plan, capacity=record)
    assert runtime.stage is Stage.TUNING
    with pytest.raises(FrozenShapeViolation):
        runtime.require_scored()

    class Frozen:
        sha256 = "f" * 64

        def __init__(self, plan):
            self.plan = plan

        def require(self, other):
            if other.sha256() != self.plan.sha256():
                raise FrozenShapeViolation("not the frozen plan")

    runtime.freeze(Frozen(plan))
    assert runtime.stage is Stage.SCORED and runtime.identity()["frozen_sha256"] == "f" * 64
    runtime.require_scored(plan)
    with pytest.raises(FrozenShapeViolation):
        runtime.require_scored(plan.shrink())
    with pytest.raises(FrozenShapeViolation):
        runtime.freeze(Frozen(plan))
    segment = runtime.open_segment(plan.shrink(), reason="oom_lower_concurrency")
    assert segment == {"segment": 1, "reason": "oom_lower_concurrency", "plan_sha256": plan.shrink().sha256(),
                       "compatible_with_frozen": False}


def test_autotune_selects_correct_replay_clean_throughput_never_the_fastest_ineligible_candidate():
    result = autotune_arithmetic()
    assert result["passed"] and result["selected"] == 2 and result["ineligible"] == [1, 3]
    assert result["correct_per_minute"] == pytest.approx(3 / 0.5)


def test_freeze_reuses_plumblines_frozen_record_and_join_refuses_mixed_policies():
    from keystone.eval.tuning import (PlumblineFrozen, freeze_keystone, join_policy_records, measure_units,
                                      run_keystone_autotune)
    from waypoint.eval.tuning import PolicyMixError

    env = envelope("t4")
    budget = ResourceBudget.from_envelope(env)
    _, plan = fit_capacity(env, shape="wide", help_text=FIXTURE["help"], budget=budget)
    walls = iter([60.0, 30.0, 90.0, 90.0, 90.0, 90.0])

    def evaluate(candidate, index, dimension, value):
        return measure_units([{"outcome": "success"}] * 3, units=3, wall_s=next(walls), replay_ok=True, index=index,
                             plan_sha256=candidate.sha256(), dimension=dimension, value=value)

    result = run_keystone_autotune(plan, env, budget, evaluate, max_candidates=3, log=lambda message: None)
    eligible = [item for item in result.measurements if item.eligible]
    assert len(result.measurements) <= 3 and eligible
    assert result.selected_measurement.correct_per_minute == max(item.correct_per_minute for item in eligible)
    frozen = freeze_keystone(result, runtime_record={"workers": 2}, hardware_key={"gpu": "fake"}, build="b5401",
                             model={"gguf": "Qwen3-8B-Q4_K_M.gguf"}, llama_cpp=None, packages={}, data={},
                             workload={"task_ids": ["ks_kb_vpn_token_01"]})
    assert isinstance(frozen, PlumblineFrozen) and frozen.policy == "pinned"
    serving = frozen.frozen_shape.serving
    assert serving["total_context"] == serving["per_slot_context"] * serving["total_slots"]
    with pytest.raises(PolicyMixError):
        join_policy_records({"policy": "pinned"}, {"policy": "work_conserving"})
