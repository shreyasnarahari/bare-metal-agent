"""Switchboard part 1 shared runtime: one admission path over exactly one PlumblineRuntime, role leases, lead/verifier
priority with arrival aging, the reserved control-slot configuration, bounded executors and pools, detected-capacity
fitting on fake T4/L4/tall/impossible envelopes, the unscored autotune and frozen scored shape, and unchanged legacy
behavior."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from plumbline.runtime import PlumblineRuntime
from steadyhand.eval.serving import FittedServer, ServerPreset
from switchboard.eval.kernel_gate import ScriptedSmokeClient, run_smoke_teams
from switchboard.eval.tuning import (
    SELECTION_METRIC,
    SwitchboardFrozen,
    autotune_record,
    control_slot_values,
    evaluate_switchboard_candidate,
    freeze_switchboard,
    measure_teams,
    run_switchboard_autotune,
    switchboard_dimensions,
    tune_control_slot,
)
from switchboard.runtime import ROLE_PURPOSE, SwitchboardRuntime, capacity_summary, team_capacity
from switchboard.types import Role
from tidemark.eval.serving import QWEN3_8B
from tidemark.runtime import HardwareEnvelope, LlamaCapabilities, ResourceBudget
from tidemark.scheduler import SchedulerPlan
from toolsmith.hardware import Hardware
from waypoint.eval.tuning import FrozenShapeViolation, PolicyMixError, join_policy_records
from waypoint.runtime import NestedPoolError, WaypointRuntime
from waypoint.types import Mode, Purpose

HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"


def runtime(slots=1, **options):
    return SwitchboardRuntime(SchedulerPlan(agent_slots=slots, **options.pop("plan", {})),
                              cpu_executor=lambda: ThreadPoolExecutor(1), **options)


def envelope(name, vram, cpus, ram, *, vram_free=None, ram_free=None):
    hardware = Hardware(name, "75" if "T4" in name else "89", vram, cpus, ram, 200000)
    return HardwareEnvelope.from_hardware(hardware, vram_free=vram - 512 if vram_free is None else vram_free,
                                          ram_free=ram - 1024 if ram_free is None else ram_free,
                                          llama=LlamaCapabilities.from_help(HELP, build="b5401"))


T4 = ("Tesla T4", 15360, 2, 13000)
L4 = ("NVIDIA L4", 23034, 8, 54000)


def test_every_role_is_slot_leased_through_one_plumbline_admission_path():
    rt = runtime(1)
    assert isinstance(rt.plumbline, PlumblineRuntime) and isinstance(rt.plumbline.waypoint, WaypointRuntime)
    assert {role: purpose for role, purpose in ROLE_PURPOSE.items()} == {
        Role.LEAD: Purpose.AGENT, Role.WORKER: Purpose.AGENT, Role.SINGLE: Purpose.AGENT, Role.ROUTER: Purpose.AGENT,
        Role.VOTE: Purpose.AGENT, Role.VERIFIER: Purpose.JUDGE, Role.JUDGE: Purpose.JUDGE,
        Role.COMPACTOR: Purpose.COMPACTOR}
    with rt:
        for role in Role:
            with rt.leased(f"team:{role.value}", role) as lease:
                assert lease.slot_id == 0 and lease.kind == {"agent": "agent", "judge": "judge",
                                                             "compactor": "compactor"}[ROLE_PURPOSE[role].value]
            rt.end_owner(f"team:{role.value}")
        stats = rt.stats()
    assert stats["switchboard"]["calls_by_role"] == {role.value: 1 for role in Role}
    assert stats["model_calls_by_purpose"] == {"agent": 5, "compactor": 1, "judge": 2}
    assert stats["slots"]["leases"] == 8 and stats["switchboard"]["priority_grants"] == 2  # lead and verifier
    assert set(Purpose) == {Purpose(value) for value in ("agent", "planner", "solver", "node_agent", "monitor",
                                                         "compactor", "judge")}  # no Switchboard value added


def _hold_then_race(rt, *, aging_s_sleep):
    order, ready = [], threading.Event()
    release = threading.Event()

    def holder():
        with rt.leased("holder", Role.WORKER):
            ready.set()
            release.wait(5)
        rt.end_owner("holder")  # pinned affinity keeps a slot until its owner ends

    def caller(owner, role):
        with rt.leased(owner, role):
            order.append(owner)
        rt.end_owner(owner)

    threads = [threading.Thread(target=holder)]
    threads[0].start()
    ready.wait(5)
    worker = threading.Thread(target=caller, args=("worker", Role.WORKER))
    worker.start()
    time.sleep(aging_s_sleep)
    lead = threading.Thread(target=caller, args=("lead", Role.LEAD))
    lead.start()
    time.sleep(0.1)
    release.set()
    for thread in (threads[0], worker, lead):
        thread.join(5)
    return order


def test_lead_priority_overtakes_and_arrival_aging_prevents_starvation():
    with runtime(1, aging_s=5.0) as rt:
        order = _hold_then_race(rt, aging_s_sleep=0.1)
        stats = rt.stats()
    assert order == ["lead", "worker"] and stats["admission"]["overtakes"] >= 1
    assert stats["switchboard"]["aging_demotions"] == 0
    with runtime(1, aging_s=0.05) as rt:
        order = _hold_then_race(rt, aging_s_sleep=0.2)
        stats = rt.stats()
    assert order == ["worker", "lead"] and stats["switchboard"]["aging_demotions"] == 1


def test_a_reserved_control_slot_keeps_one_slot_for_lead_and_verifier_work():
    with pytest.raises(ValueError, match="at least two agent slots"):
        runtime(1, control_slot="reserved")
    with pytest.raises(ValueError, match="control_slot"):
        runtime(2, control_slot="dedicated")
    with runtime(2, control_slot="reserved") as rt:
        entered, release = threading.Event(), threading.Event()
        second_started = []

        def worker(owner, flag):
            with rt.leased(owner, Role.WORKER):
                flag.append(owner)
                entered.set()
                release.wait(5)
            rt.end_owner(owner)

        first = threading.Thread(target=worker, args=("w1", second_started))
        first.start()
        entered.wait(5)
        second = threading.Thread(target=worker, args=("w2", second_started))
        second.start()
        time.sleep(0.15)
        assert second_started == ["w1"]  # ordinary calls are capped at agent_slots - 1
        with rt.leased("lead", Role.LEAD) as lease:  # the reserved slot serves lead work at once
            assert lease.slot_id in (0, 1)
        rt.end_owner("lead")
        release.set()
        first.join(5)
        second.join(5)
        assert second_started == ["w1", "w2"]
        assert rt.record()["switchboard"]["control_slot"] == "reserved"


def test_executors_and_pools_are_bounded_shared_and_never_nested(monkeypatch):
    with runtime(2) as rt:
        executor = rt.episode_executor
        assert executor is rt.episode_executor and executor._max_workers == rt.plan.workers == 3
        assert rt.submit_cpu(sum, [1, 2]).result(5) == 3 and rt.submit_io(len, "abc").result(5) == 3
    with pytest.raises(RuntimeError, match="closed"):
        rt.episode_executor
    import waypoint.runtime as waypoint_runtime

    monkeypatch.setattr(waypoint_runtime, "_IN_POOL_WORKER", True)
    with pytest.raises(NestedPoolError):
        runtime(1)


def test_capacity_is_fitted_from_detected_resources_slots_shrink_before_context():
    for name, vram, cpus, ram in (T4, L4):
        env = envelope(name, vram, cpus, ram)
        wide_gate, wide, _ = team_capacity(env, QWEN3_8B, shape="wide", help_text=HELP,
                                           budget=ResourceBudget.from_envelope(env))
        tall_gate, tall, _ = team_capacity(env, QWEN3_8B, shape="tall", help_text=HELP,
                                           budget=ResourceBudget.from_envelope(env))
        assert wide_gate.fits and tall_gate.fits
        assert wide.per_slot_context == 16384 and tall.per_slot_context == 32768
        assert (wide.agent_slots, tall.agent_slots) == ((2, 1) if "T4" in name else (4, 2))
        for plan in (wide, tall):
            summary = capacity_summary(wide_gate, plan)
            assert summary["serving"]["total_context"] == plan.per_slot_context * plan.total_slots
        smaller = wide.shrink()
        assert smaller.per_slot_context == wide.per_slot_context and smaller.agent_slots == wide.agent_slots - 1
        fitted = FittedServer(None, ServerPreset("T4", "qwen3", "wide", 8192 * wide.total_slots, wide.total_slots,
                                                 "tidemark"), {"kv_cache": "q8_0", "flash_attn": True}, [], {}, None)
        with pytest.raises(ValueError, match="per-slot context"):
            wide.with_fit(fitted)  # a fit may cost slots, never per-slot context
    # A tighter card: the same per-slot context with fewer slots, never a shorter context.
    tight = envelope("Tesla T4", 15360, 2, 13000, vram_free=9000)
    gate, plan, _ = team_capacity(tight, QWEN3_8B, shape="wide", help_text=HELP)
    assert gate.fits and plan.agent_slots == 1 and plan.per_slot_context == 16384
    impossible = envelope("Tesla T4", 15360, 2, 13000, vram_free=0)
    gate, plan, decisions = team_capacity(impossible, QWEN3_8B, shape="wide", help_text=HELP)
    assert not gate.fits and gate.reason == "did_not_fit" and plan is None
    assert capacity_summary(gate, None)["status"] == "did_not_fit" and all(d.status == "did_not_fit" for d in decisions)


def fake_plan_and_dims():
    env = envelope(*L4)
    budget = ResourceBudget.from_envelope(env)
    _, plan, _ = team_capacity(env, QWEN3_8B, shape="wide", help_text=HELP, budget=budget)
    dims, fixed = switchboard_dimensions(plan, env, budget)
    return env, plan, dims, fixed


def test_autotune_selects_correct_replay_clean_throughput_and_never_rewards_incorrect_speed():
    _, plan, dims, fixed = fake_plan_and_dims()
    assert fixed["control_slot"]["value"] == "tuned after the shape" and "user_judge_slot_policy" not in fixed
    walls = iter([60.0, 20.0, 30.0, 40.0, 50.0, 50.0])

    def evaluate(candidate, index, dimension, value):
        wall = next(walls)
        correct = index != 1  # candidate 1 is the fastest but fails replay: never selected
        summaries = [{"outcome": "success", "correct": correct, "replay_ok": correct} for _ in range(4)]
        return measure_teams(summaries, units=4, wall_s=wall, index=index, plan_sha256=candidate.sha256(),
                             dimension=dimension, value=value)

    result = run_switchboard_autotune(plan, dims, evaluate, restart=lambda candidate: {"ok": True}, fixed=fixed,
                                      max_candidates=4, log=lambda message: None)
    measurements = result.measurements
    assert len(measurements) == 4 and not measurements[1].eligible
    assert result.selected_measurement.index == 2 and result.selected.per_slot_context == plan.per_slot_context
    infra = measure_teams([{"outcome": "infrastructure", "replay_ok": True}], units=1, wall_s=1.0, index=9,
                          plan_sha256="x")
    assert not infra.eligible and infra.infrastructure == 1
    control = tune_control_slot(result.selected, lambda policy, index: measure_teams(
        [{"outcome": "success", "correct": True, "replay_ok": True}] * 4, units=4, wall_s=60.0 if policy == "shared"
        else 59.0, index=index, plan_sha256=result.selected.sha256()), log=lambda message: None)
    assert control["selected"] == "shared"  # a 1.7% gain is inside min_gain: ties keep shared
    assert control_slot_values(replace(plan, agent_slots=1)) == ("shared",)


def test_the_frozen_shape_refuses_mutation_segments_forced_changes_and_never_mixes_policies():
    _, plan, dims, fixed = fake_plan_and_dims()

    def evaluate(candidate, index, dimension, value):
        return measure_teams([{"outcome": "success", "correct": True, "replay_ok": True}], units=1, wall_s=10.0 + index,
                             index=index, plan_sha256=candidate.sha256(), dimension=dimension, value=value)

    result = run_switchboard_autotune(plan, dims, evaluate, restart=lambda candidate: {"ok": True}, fixed=fixed,
                                      max_candidates=2, log=lambda message: None)
    control = {"selected": "shared", "measurements": []}
    with runtime(plan.agent_slots) as rt:
        record = rt.record(result.selected)
    frozen = freeze_switchboard(result, control, runtime_record=record, hardware_key={"gpu": "L4"}, build="b5401",
                                model={"profile": "qwen3"}, llama_cpp=None, packages={"switchboard": "0.1.0"},
                                data={"suite": "kernel"}, workload={"teams": 1})
    assert SwitchboardFrozen.from_dict(frozen.as_dict()).sha256 == frozen.sha256
    frozen.require(result.selected, control_slot="shared")
    with pytest.raises(FrozenShapeViolation):
        frozen.require(result.selected.shrink())
    with pytest.raises(FrozenShapeViolation, match="control slot"):
        frozen.require(result.selected, control_slot="reserved")
    segment = frozen.segment_for(result.selected.shrink(), reason="fit_failure")
    assert segment["segment"] == 1 and segment["comparable_with_frozen"] is False
    tampered = {**frozen.as_dict(), "control_slot": "reserved"}
    with pytest.raises(FrozenShapeViolation):
        SwitchboardFrozen.from_dict(tampered)
    summary = autotune_record(frozen, capacity=None, resumed=False)
    assert summary["scored"] is False and summary["selection_rule"]["metric"] == SELECTION_METRIC
    assert summary["serving"]["total_context"] == summary["serving"]["per_slot_context"] * summary["serving"]["total_slots"]
    with pytest.raises(PolicyMixError):
        join_policy_records({"policy": "pinned", "segment": 0, "shape_sha256": "a"},
                            {"policy": "work_conserving", "segment": 0, "shape_sha256": "a"})


def test_a_real_candidate_runs_fresh_smoke_teams_and_refuses_a_reused_directory(tmp_path):
    client = ScriptedSmokeClient()
    plan = SchedulerPlan(agent_slots=2)

    class Plan:
        def sha256(self):
            return plan.sha256()

    def runtime_factory(candidate, directory, control_slot):
        return SwitchboardRuntime(plan, control_slot=control_slot, cpu_executor=lambda: ThreadPoolExecutor(1))

    def team_runner(rt, directory, workload):
        return run_smoke_teams(rt, directory, client_for=lambda agent, role: client, teams=workload["teams"],
                               evidence_class="cpu_control")["teams"]

    for policy in ("shared", "reserved"):
        measurement = evaluate_switchboard_candidate(Plan(), 0, "base", None, run_root=tmp_path, workload={"teams": 2},
                                                     team_runner=team_runner, runtime_factory=runtime_factory,
                                                     control_slot=policy)
        assert measurement.eligible and measurement.correct == 2 and measurement.correct_per_minute > 0
    again = evaluate_switchboard_candidate(Plan(), 0, "base", None, run_root=tmp_path, workload={"teams": 2},
                                           team_runner=team_runner, runtime_factory=runtime_factory)
    assert not again.eligible and "refused" in again.problems[0]
    assert all(options.get("id_slot") in (0, 1) for options in client.options)


def test_runtime_identity_and_telemetry_carry_switchboard_roles_without_timings(tmp_path):
    with SwitchboardRuntime(SchedulerPlan(agent_slots=2), sampler_path=tmp_path / "samples.jsonl",
                            cpu_executor=lambda: ThreadPoolExecutor(1), disk_path=str(tmp_path)) as rt:
        record = rt.record()
        snapshot = rt.snapshot()
    assert record == runtime(2).record()
    assert record["switchboard"]["roles"]["verifier"] == "judge" and record["switchboard"]["control_slot"] == "shared"
    assert {"role_waiting", "role_priority_grants", "role_demotions", "slots_busy", "admission_overtakes"} <= set(snapshot)


def test_legacy_enums_admission_and_golden_replays_are_unchanged():
    from pathlib import Path

    from plumbline.grid import PLUMBLINE_MODES
    from steadyhand.replay import replay_episode

    assert [mode.value for mode in Mode] == ["react", "plan_solve", "rewoo", "dag", "adapt", "waypoint"]
    assert tuple(PLUMBLINE_MODES) == ("react", "plan_solve", "rewoo", "dag", "adapt", "waypoint")
    goldens = sorted((Path(__file__).parent / "fixtures" / "steadyhand_episodes").glob("*.jsonl"))
    assert len(goldens) == 3
    for path in goldens:
        replay_episode(path)
    legacy = WaypointRuntime(SchedulerPlan(agent_slots=1), cpu_executor=lambda: ThreadPoolExecutor(1))
    try:
        seen = []
        original = legacy.scheduler.slots.lease

        def spy(owner, kind="agent", *, priority=1):
            seen.append(priority)
            return original(owner, kind, priority=priority)

        legacy.scheduler.slots.lease = spy
        with legacy.leased("unit", Purpose.PLANNER):
            pass
        assert seen == [1]  # callers that do not ask for priority keep the old default
    finally:
        legacy.close()
