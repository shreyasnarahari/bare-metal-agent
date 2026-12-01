"""Hardware-adaptive capacity, the shared runtime (slot leases, caps, bounded preparation, pools, mirrors, telemetry),
and the two-stage autotune/freeze timing controls. Every envelope here is fake; nothing is a measurement."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from steadyhand.eval.serving import FittedServer, ServerPreset
from tidemark.eval.live import GridDimension
from tidemark.eval.serving import QWEN3_8B, ModelSpec
from tidemark.runtime import HardwareEnvelope, ResourceBudget
from tidemark.scheduler import PREFETCH, REQUIRED, SchedulerPlan
from toolsmith.hardware import Hardware
from waypoint.eval.tuning import (
    CandidateMeasurement,
    FrozenShape,
    FrozenShapeViolation,
    PolicyMixError,
    ScoredShapeGuard,
    autotune_dimensions,
    autotune_task_ids,
    better,
    evaluate_candidate,
    freeze,
    join_policy_records,
    measure_candidate,
    rank,
    run_autotune,
)
from waypoint.runtime import (
    MODEL_CALL_CAP_CODE,
    NestedPoolError,
    OversizedItem,
    REQUIRED_CONTEXT,
    WaypointRuntime,
    capability_record,
    capacity_decisions,
    capacity_gate,
    cpu_thread_caps,
    fit_waypoint_server,
    model_spec_for,
    scheduler_record,
    serving_record,
    utilization_summary,
)
from waypoint.types import UnitResult

from waypoint_support import manifest, suite

HELP = "--flash-attn on|off|auto --cache-type-k f16 q8_0 q4_0 --slot-save-path --parallel"
FAKES = {
    "t4": Hardware("Tesla T4", "75", 15360, 2, 12982, 80000),
    "l4": Hardware("NVIDIA L4", "89", 23034, 8, 54000, 150000),
    "a100": Hardware("NVIDIA A100-SXM4-40GB", "80", 40960, 12, 85000, 150000),
    "small": Hardware("NVIDIA T1000 8GB", "75", 8192, 4, 16000, 50000),
}


def envelope(name: str, *, vram_free: int | None = None, ram_free: int | None = None) -> HardwareEnvelope:
    hw = FAKES[name]
    return HardwareEnvelope.from_hardware(hw, vram_free=hw.vram_mib - 400 if vram_free is None else vram_free,
                                          ram_free=hw.ram_mib - 1500 if ram_free is None else ram_free)


def plan_for(name: str, shape: str = "wide", **kwargs):
    gate, plan = capacity_gate(capacity_decisions(envelope(name, **kwargs), model_spec_for("qwen3"), shape=shape, help_text=HELP),
                               shape=shape)
    return gate, plan


# Capacity


@pytest.mark.parametrize("gpu, shape, slots", [("t4", "wide", 2), ("t4", "tall", 1), ("l4", "wide", 4), ("l4", "tall", 2),
                                                ("a100", "wide", 4)])
def test_starting_candidates_fit_with_their_per_slot_context(gpu, shape, slots):
    gate, plan = plan_for(gpu, shape)
    assert gate.fits and plan.agent_slots == slots and plan.compactor_slots == 0
    assert plan.per_slot_context == REQUIRED_CONTEXT[shape]
    assert plan.total_context == plan.per_slot_context * plan.total_slots
    assert plan.kv_cache == "q8_0" and plan.flash_attn
    assert gate.evidence["required_per_slot_context"] == REQUIRED_CONTEXT[shape]


def test_kv_sizing_uses_the_model_configuration():
    assert QWEN3_8B.kv_bytes_per_token("f16") == 2 * 36 * 8 * 128 * 2
    assert QWEN3_8B.kv_bytes_per_token("q8_0") == round(2 * 36 * 8 * 128 * 34 / 32)
    _, plan = plan_for("l4")
    assert plan.kv_mib == -(-plan.kv_bytes_per_token * plan.total_context // (1024 * 1024))
    assert plan.vram_estimate_mib == plan.weights_mib + plan.runtime_overhead_mib + plan.kv_mib
    bigger = model_spec_for("qwen3", gguf_size=6 * 1024**3)
    assert bigger.weights_mib == 6 * 1024


def test_tight_vram_shrinks_slots_never_context():
    _, roomy = plan_for("l4")
    squeezed = envelope("l4", vram_free=roomy.weights_mib + roomy.runtime_overhead_mib + 1024 + 2 * (roomy.kv_mib // 4) + 300)
    gate, plan = capacity_gate(capacity_decisions(squeezed, model_spec_for("qwen3"), shape="wide", help_text=HELP), shape="wide")
    assert gate.fits and plan.per_slot_context == 16384 and plan.agent_slots < roomy.agent_slots


@pytest.mark.parametrize("name, kwargs", [("t4", {"vram_free": 0}), ("small", {}), ("t4", {"ram_free": 100})])
def test_impossible_configurations_are_did_not_fit_with_evidence(name, kwargs):
    gate, plan = plan_for(name, **kwargs)
    assert not gate.fits and plan is None and gate.reason == "did_not_fit"
    assert gate.evidence["decisions"] and all(d["status"] == "did_not_fit" for d in gate.evidence["decisions"])
    assert all(d["reasons"] for d in gate.evidence["decisions"])


def test_another_model_needs_its_own_explicit_spec():
    with pytest.raises(ValueError, match="never a silent substitute"):
        model_spec_for("qwen35")
    spec = ModelSpec("Qwen3.5-9B-Q4_K_M", "qwen35", n_layer=32, n_kv_head=4, head_dim=256, weights_mib=5600)
    assert model_spec_for("qwen35", spec=spec) is spec
    with pytest.raises(ValueError):
        model_spec_for("qwen3", spec=spec)


class FakeServer:
    def __init__(self, preset, args):
        self.preset, self.args, self.stopped = preset, args, False

    def stop(self, timeout=30):
        self.stopped = True


def test_fitting_sheds_slots_on_out_of_memory_and_records_did_not_fit():
    _, plan = plan_for("l4")
    starts = []

    def start(preset, args):
        starts.append(preset.parallel)
        if preset.parallel > 2:
            raise RuntimeError("CUDA error: out of memory")
        return FakeServer(preset, args)

    fitted, fitted_plan, gate = fit_waypoint_server(
        plan, help_text=HELP, start=start, query_gpu=lambda: {"memory_total_mib": 23034, "memory_used_mib": 15000},
        probe=lambda server: 40.0, log=lambda _: None,
    )
    assert gate.fits and starts == [4, 3, 2] and fitted_plan.agent_slots == 2
    assert fitted_plan.per_slot_context == 16384 and fitted_plan.total_context == 32768

    def never(preset, args):
        raise RuntimeError("CUDA error: out of memory")

    _, nothing, gate = fit_waypoint_server(plan, help_text=HELP, start=never, query_gpu=lambda: {}, probe=lambda s: 40.0,
                                           log=lambda _: None)
    assert nothing is None and not gate.fits and gate.reason == "did_not_fit" and "out of memory" in gate.evidence["error"]


def test_with_fit_still_refuses_a_changed_per_slot_context():
    _, plan = plan_for("t4")
    other = ServerPreset("T4", "qwen3", "wide", 8192 * 2, 2, "waypoint")
    with pytest.raises(ValueError, match="per-slot context"):
        plan.with_fit(FittedServer(None, other, {"kv_cache": "q8_0", "flash_attn": True}, [], {}, 40.0))


def test_capability_and_frozen_records():
    record = capability_record(HELP, build="b5401", slots_endpoint=True, id_slot=False)
    assert record["build"] == "b5401" and record["flash_attn"] == "value" and record["slot_save"]
    assert record["slots_endpoint"] is True and record["id_slot"] is False and "q8_0" in record["kv_cache_types"]
    _, plan = plan_for("t4")
    serving = serving_record(plan)
    assert serving["total_context"] == serving["per_slot_context"] * serving["total_slots"] == 32768
    scheduler = scheduler_record(plan, prepared_bytes_limit=1024)
    assert scheduler["agent_slots"] == 2 and scheduler["affinity"] == "pinned" and len(scheduler["scheduler_sha256"]) == 64


# The runtime


class TimedModel:
    def __init__(self, delay=0.02):
        self.delay, self.active, self.peak, self.calls = delay, 0, 0, []
        self.lock = threading.Lock()

    def settings(self):
        return {}

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.calls.append(options)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return "ok"


def runtime(**plan):
    return WaypointRuntime(SchedulerPlan(**{"agent_slots": 2, **plan}), cpu_executor=lambda: ThreadPoolExecutor(2))


def test_every_purpose_is_slot_leased_and_capped_across_purposes():
    model = TimedModel()
    with runtime(agent_slots=2, compactor_slots=1, episode_workers=8) as rt:
        def work(unit, owner, prepared):
            purpose = ("agent", "planner", "solver", "node_agent", "monitor", "judge", "compactor")[unit % 7]
            client = rt.client(model, owner, purpose=purpose, cap=3)
            return [client.complete([], []) for _ in range(4)]

        results = rt.run_units(range(14), work, key=lambda unit: f"o{unit}")
        stats = rt.stats()
    assert model.peak <= 3  # two agent slots and one dedicated compactor slot, never more requests in flight
    assert all(r[:3] == ["ok"] * 3 and r[3].error_code == MODEL_CALL_CAP_CODE for r in results)
    assert sum(stats["model_calls_by_purpose"].values()) == 14 * 3 == stats["slots"]["leases"]
    assert stats["slots"]["kind_leases"]["compactor"] == 6 and stats["slots"]["kind_leases"]["judge"] == 6
    assert all("id_slot" in options for options in model.calls)


def test_preparation_respects_depth_and_byte_ceilings_and_releases_after_work():
    seen = []
    rt = WaypointRuntime(SchedulerPlan(agent_slots=1, episode_workers=2, prefetch_depth=2), cpu_executor=lambda: ThreadPoolExecutor(1),
                         prepared_bytes_limit=1000)

    def work(unit, owner, prepared):
        snap = rt.snapshot()
        seen.append((snap["prepared_bytes"], snap["units_ready"]))
        time.sleep(0.01)
        return unit

    with rt:
        results = rt.run_units(range(12), work, key=str, prepare=lambda unit: b"x" * 300, size_of=len)
        after = rt.snapshot()
        peak = rt.stats()["prepared_peak_bytes"]
    assert results == list(range(12))
    assert all(held <= 1000 and ready <= 2 for held, ready in seen) and peak <= 1000
    assert after["prepared_bytes"] == 0 and after["prepared_items"] == 0


def test_an_oversized_item_runs_alone_or_is_refused():
    active, peak = [0], [0]
    lock = threading.Lock()
    rt = WaypointRuntime(SchedulerPlan(agent_slots=1, episode_workers=3), cpu_executor=lambda: ThreadPoolExecutor(1),
                         prepared_bytes_limit=100)

    def work(unit, owner, prepared):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0]) if unit == 1 else peak[0]
        time.sleep(0.02)
        with lock:
            active[0] -= 1
        return unit

    sizes = {0: 40, 1: 500, 2: 40, 3: 40}
    with rt:
        assert rt.run_units(range(4), work, key=str, prepare=lambda unit: unit, size_of=lambda unit: sizes[unit]) == [0, 1, 2, 3]
    assert peak[0] == 1  # nothing else was held while the oversized unit ran
    refusing = WaypointRuntime(SchedulerPlan(agent_slots=1), cpu_executor=lambda: ThreadPoolExecutor(1), prepared_bytes_limit=100,
                               oversized="refuse")
    with refusing, pytest.raises(OversizedItem):
        refusing.run_units(range(2), work, key=str, prepare=lambda unit: unit, size_of=lambda unit: 500)


def test_required_work_runs_before_prefetch_and_fifo_within_a_priority():
    order = []
    gate = threading.Event()
    rt = WaypointRuntime(SchedulerPlan(agent_slots=1, io_threads=1), cpu_executor=lambda: ThreadPoolExecutor(1))
    with rt:
        blocker = rt.submit_io(gate.wait)
        time.sleep(0.05)
        futures = [rt.submit_io(order.append, f"p{i}", priority=PREFETCH) for i in range(3)]
        futures += [rt.submit_io(order.append, f"r{i}", priority=REQUIRED) for i in range(3)]
        gate.set()
        for future in [blocker, *futures]:
            future.result(timeout=5)
    assert order == ["r0", "r1", "r2", "p0", "p1", "p2"]


def _nested_submit(runtime_holder):
    return runtime_holder[0].submit_cpu(sum, [1, 2])


def _build_runtime():
    WaypointRuntime(SchedulerPlan(agent_slots=1))


def test_pools_never_nest_on_threads_or_processes():
    rt = runtime()
    holder = [rt]
    with rt:
        with pytest.raises(NestedPoolError):
            rt.submit_cpu(_nested_submit, holder).result(timeout=10)
        with pytest.raises(NestedPoolError):
            rt.submit_cpu(_build_runtime).result(timeout=10)
        assert rt.submit_cpu(sum, [1, 2]).result(timeout=10) == 3  # the guard is per task, never left set
    spawned = WaypointRuntime(SchedulerPlan(agent_slots=1, cpu_workers=1))  # the real spawn-context process pool
    with spawned:
        with pytest.raises(NestedPoolError):
            spawned.submit_cpu(_build_runtime).result(timeout=120)


def test_drive_mirrors_run_in_the_background_and_report_lag_and_errors(tmp_path):
    source = tmp_path / "local" / "a.jsonl"
    source.parent.mkdir()
    source.write_text('{"a": 1}\n{"b": 2}\n{"partial')
    with runtime() as rt:
        rt.mirror(source, tmp_path / "drive" / "a.jsonl")
        rt.mirror(tmp_path / "local" / "missing.jsonl", tmp_path / "drive" / "missing.jsonl")
        errors = rt.drain_mirrors(timeout=10)
        lag = rt.drive_lag()
    assert (tmp_path / "drive" / "a.jsonl").read_text() == '{"a": 1}\n{"b": 2}\n'  # whole lines only
    assert len(errors) == 1 and "missing.jsonl" in errors[0] and lag == 0.0


def test_samples_carry_waypoint_counters_and_ready_windows_are_distinguished(tmp_path):
    with WaypointRuntime(SchedulerPlan(agent_slots=1), sampler_path=tmp_path / "samples.jsonl", sampler_interval=0.05,
                         cpu_executor=lambda: ThreadPoolExecutor(1), disk_path=tmp_path) as rt:
        rt.set_phase("scored")
        rt.run_units(range(3), lambda unit, owner, prepared: time.sleep(0.05), key=str)
        rt.sampler.sample()
    summary = rt.utilization(phases=("scored",), warmup_s=0.0)
    assert summary["measured_samples"] >= 1 and summary["waypoint"]["targets_are_tuning_targets"] is True
    samples = [
        {"t": 20, "phase": "scored", "slots_busy": 2, "slots_usable": 2, "model_waiting": 1, "cpu_running": 1, "cpu_waiting": 0,
         "cpu_capacity": 2, "drive_lag_s": 1.5, "prepared_bytes": 10},
        {"t": 21, "phase": "scored", "slots_busy": 1, "slots_usable": 2, "model_waiting": 2, "cpu_running": 0, "cpu_waiting": 0,
         "cpu_capacity": 2, "drive_lag_s": 0.0},
        {"t": 22, "phase": "scored", "slots_busy": 0, "slots_usable": 2, "model_waiting": 0, "cpu_running": 0, "cpu_waiting": 0,
         "cpu_capacity": 2},
    ]
    summary = utilization_summary(samples, warmup_s=0.0)
    assert summary["window_counts"] == {"model_idle": 1, "model_ready": 2}
    assert summary["gpu_slot_occupancy_median"] == 0.75 and summary["waypoint"]["max_drive_lag_s"] == 1.5
    assert summary["meets_gpu_target"] is False  # reported, never hardcoded as an outcome


def test_cpu_thread_caps():
    caps = cpu_thread_caps(2)
    assert caps["OMP_NUM_THREADS"] == caps["MKL_NUM_THREADS"] == "2" and caps["TOKENIZERS_PARALLELISM"] == "false"


# Autotune and the frozen shape


def result(outcome="success", success=True, verified=True):
    return UnitResult(run_id="r", unit_id="u_" + "0" * 24, task_id="wp_lin_status_01", shape="linear", environment="store",
                      variant="clean", mode="react", repeat=0, attempt=1, outcome=outcome,
                      task_success=success if outcome != "infrastructure" else None, reason_code=None, status="done", steps=1,
                      model_calls=2, prompt_tokens=1, completion_tokens=1, wall_s=0.1, duplicate_effects=0,
                      replay_verified=verified)


def test_candidates_are_ranked_by_correct_replay_clean_tasks_per_minute():
    fast_wrong = measure_candidate([result(), result("failure", False), result("failure", False)], units=3, wall_s=30,
                                   replay_ok=True, index=0, plan_sha256="a" * 64)
    slow_right = measure_candidate([result(), result(), result()], units=3, wall_s=45, replay_ok=True, index=1,
                                   plan_sha256="b" * 64)
    assert fast_wrong.completed_per_minute > slow_right.completed_per_minute
    assert rank([fast_wrong, slow_right])[0].index == 1 and better(slow_right, fast_wrong)
    unreplayed = measure_candidate([result(verified=False)] * 3, units=3, wall_s=10, replay_ok=False, index=2, plan_sha256="c" * 64)
    infra = measure_candidate([result(), result("infrastructure")], units=2, wall_s=10, replay_ok=True, index=3, plan_sha256="d" * 64)
    short = measure_candidate([result()], units=3, wall_s=1, replay_ok=True, index=4, plan_sha256="e" * 64)
    assert not unreplayed.eligible and not infra.eligible and not short.eligible
    tie = replace(slow_right, index=5, plan_sha256="f" * 64, wall_s=40.0)
    assert rank([slow_right, tie])[0].index == 5  # equal correct rate: the shorter whole-candidate wall time ranks first
    assert not better(replace(slow_right, correct_per_minute=4.05), slow_right)  # within min_gain keeps the incumbent


def test_autotune_is_bounded_keeps_context_and_ends_in_the_winner_shape():
    envelope_t4, budget = envelope("l4"), ResourceBudget.from_envelope(envelope("l4"))
    _, base = plan_for("l4")
    dims, fixed = autotune_dimensions(base, envelope_t4, budget)
    assert all(int(value[1]) == 0 for dim in dims if dim.name == "slots" for value in dim.values)
    assert fixed["compactor"]["value"] == "none" and fixed["per_slot_context"]["value"] == 16384
    restarts, evaluated = [], []

    def evaluate(plan, index, dimension, value):
        evaluated.append(plan)
        correct = 6 if plan.batch_size == base.batch_size else 9  # the second batch rung is "better"
        return CandidateMeasurement(index, plan.sha256(), dimension, value, True, units=10, completed=10, correct=correct,
                                    replay_clean=True, wall_s=60.0, correct_per_minute=float(correct))

    def restart(plan):
        restarts.append(plan)
        return {"ok": plan.agent_slots != 3, "reason": "out of memory" if plan.agent_slots == 3 else None}

    result_ = run_autotune(base, dims, evaluate, restart=restart, fixed=fixed, max_candidates=4, log=lambda _: None)
    assert 2 <= len(result_.measurements) <= 4 and result_.untuned
    assert all(p.per_slot_context == 16384 for p in evaluated)
    assert result_.selected.batch_size != base.batch_size
    assert restarts and restarts[-1].sha256() == result_.selected.sha256()  # the server ends in the winner's shape
    assert result_.as_dict()["selection_rule"]["metric"].startswith("completed correct replay-clean")
    failing = run_autotune(base, [GridDimension("slots", ((4, 0), (3, 0)))], evaluate, restart=restart, log=lambda _: None)
    assert [m.fits for m in failing.measurements] == [True, False] and "did_not_fit" in failing.measurements[1].problems[0]


def test_scored_shapes_are_frozen_segmented_and_never_mixed_across_policies():
    envelope_l4, budget = envelope("l4"), ResourceBudget.from_envelope(envelope("l4"))
    _, base = plan_for("l4")
    dims, fixed = autotune_dimensions(base, envelope_l4, budget)
    tuned = run_autotune(base, dims, lambda plan, i, d, v: CandidateMeasurement(
        i, plan.sha256(), d, v, True, units=1, completed=1, correct=1, replay_clean=True, wall_s=1.0, correct_per_minute=60.0),
        restart=lambda plan: {"ok": True}, max_candidates=2, log=lambda _: None)
    frozen = freeze(tuned, serving=serving_record(tuned.selected), scheduler=scheduler_record(tuned.selected),
                    hardware_key=envelope_l4.hardware_key(), build="b5401", model={"profile": "qwen3"})
    assert FrozenShape.from_dict(frozen.as_dict()).sha256 == frozen.sha256
    tampered = {**frozen.as_dict(), "build": "b9999"}
    with pytest.raises(FrozenShapeViolation):
        FrozenShape.from_dict(tampered)
    guard = ScoredShapeGuard(frozen)
    guard.require(tuned.selected)
    shrunk = tuned.selected.shrink()
    with pytest.raises(FrozenShapeViolation, match="Never change a resource setting"):
        guard.require(shrunk)
    with pytest.raises(FrozenShapeViolation):
        guard.require(replace(tuned.selected, affinity="work_conserving"))
    segment = guard.segment_for(shrunk, reason="oom_shrink")
    assert segment["segment"] == 1 and not segment["comparable_with_frozen"]
    assert [s["reason"] for s in guard.segments] == ["frozen", "oom_shrink"]
    pinned = {"policy": "pinned", "segment": 0, "shape_sha256": "x"}
    assert join_policy_records(pinned, dict(pinned)) == [pinned, pinned]
    with pytest.raises(PolicyMixError, match="policies"):
        join_policy_records(pinned, {**pinned, "policy": "work_conserving"})
    with pytest.raises(PolicyMixError, match="segments"):
        join_policy_records(pinned, {**pinned, "segment": 1})


def test_evaluate_candidate_runs_the_unscored_workload_and_measures_it(tmp_path):
    from waypoint.eval.react import scripted_client_factory

    _, plan = plan_for("t4")
    ids = autotune_task_ids(suite(), per_shape=1)
    assert len(ids) == 4
    measurement = evaluate_candidate(
        plan, 0, "base", None, suite=suite(), task_ids=ids, run_dir=tmp_path,
        manifest_factory=lambda run_id, p: manifest(run_id, tmp_path, task_ids=ids, variants=("clean",),
                                                    scheduler=scheduler_record(p), serving=serving_record(p)),
        runtime_factory=lambda p, d: WaypointRuntime(p.scheduler_plan(), sampler_path=Path(d) / "samples.jsonl",
                                                     sampler_interval=0.05, cpu_executor=lambda: ThreadPoolExecutor(1),
                                                     disk_path=tmp_path),
        client_factory=scripted_client_factory(),
    )
    assert measurement.eligible and measurement.correct == 4 and measurement.units == 4 and measurement.replay_clean
    assert measurement.slot_stats["leases"] > 0 and (tmp_path / "candidate-00" / "samples.jsonl").exists()
