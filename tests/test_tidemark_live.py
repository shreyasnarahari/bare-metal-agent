"""Part 8 live orchestration on CPU: T4/L4 grids and scheduling, server features, segments, gates, and RESULTS.md."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from tidemark.eval.live import (
    GRID_MODES,
    LIVE_PHASES,
    GridMeasurement,
    LiveManifestMismatch,
    ServerFeatures,
    apply_dimension,
    better,
    confirm_grid,
    declared_grid,
    failure_kind,
    grid_key,
    grid_workload,
    interpret_cache_prompt,
    live_evidence,
    load_grid,
    measure_workload,
    needs_restart,
    open_live_manifest,
    outcome_label,
    phase_coverage,
    phase_pressure,
    probe_server_features,
    record_phase,
    run_grid,
    utilization_gate,
    verify_mirror,
    write_grid,
)
from tidemark.eval.serving import QWEN3_8B, plan_capacity
from tidemark.runtime import HardwareEnvelope, ResourceBudget, summarize_utilization
from tidemark.scheduler import Scheduler
from toolsmith.backends import CompletionTruncatedError
from toolsmith.hardware import Hardware

HELP = ("--cache-type-k TYPE (f16, q8_0, q4_0)\n--flash-attn FA on|off|auto\n--cache-reuse N\n--slot-save-path PATH\n"
        "--batch-size N\n--ubatch-size N\n--threads N\n--cont-batching\n")


def envelope(name="Tesla T4", vram=15360, cpus=2, ram=12_982, ram_free=11_500, disk=80_000):
    hardware = Hardware(gpu_name=name, compute_cap="75", vram_mib=vram, cpu_count=cpus, ram_mib=ram, disk_free_mib=disk)
    return HardwareEnvelope.from_hardware(hardware, vram_free=vram - 400, ram_free=ram_free)


T4 = envelope()
L4 = envelope("NVIDIA L4", vram=23_034, cpus=8, ram=54_000, ram_free=50_000, disk=150_000)


def fitted(env, shape="wide"):
    budget = ResourceBudget.from_envelope(env)
    return plan_capacity(env, QWEN3_8B, shape=shape, budget=budget).plan, budget


# T4/L4 grids and scheduling


@pytest.mark.parametrize(("env", "slots", "thread_options", "cpu_options"), [(T4, 2, 1, 1), (L4, 4, 2, 2)])
def test_the_declared_grid_follows_measured_resources_not_gpu_names(env, slots, thread_options, cpu_options):
    plan, budget = fitted(env)
    dims, fixed = declared_grid(plan, env, budget)
    by_name = {dim.name: dim for dim in dims}
    assert plan.agent_slots == slots and plan.per_slot_context == 16384
    # A 2-vCPU T4 gets no extra llama.cpp threads and never a bigger CPU pool; an L4 may double threads.
    assert len(by_name["llama_threads"].values) == thread_options
    assert len(by_name["cpu_workers"].values) == cpu_options
    assert all(value <= plan.cpu_process_workers for value in by_name["cpu_workers"].values)
    # No candidate adds CPU threads: extra llama.cpp threads come out of the CPU pool.
    for dim in dims:
        for value in dim.values:
            candidate = apply_dimension(plan, dim.name, value)
            assert candidate.llama_threads + candidate.cpu_process_workers <= plan.llama_threads + plan.cpu_process_workers
    if env.cpu_count >= 4:
        assert plan.llama_threads + plan.cpu_process_workers + budget.orchestration_cpus <= env.cpu_count
    # Slot alternatives keep the per-slot context: one fewer slot, or one fitted slot dedicated to the compactor.
    assert by_name["slots"].values == ((slots, 0), (slots - 1, 1), (slots - 1, 0))
    for value in by_name["slots"].values:
        candidate = apply_dimension(plan, "slots", value)
        assert candidate.per_slot_context == plan.per_slot_context and candidate.total_context == 16384 * candidate.total_slots
    assert fixed["affinity"]["value"] == "pinned" and fixed["per_slot_context"]["value"] == 16384
    assert by_name["batch"].values[0] == (plan.batch_size, plan.ubatch_size)


def test_tall_shapes_keep_their_context_and_t4_tall_has_one_slot():
    plan, budget = fitted(T4, "tall")
    dims, _ = declared_grid(plan, T4, budget)
    assert plan.per_slot_context == 32768 and plan.agent_slots == 1
    assert {dim.name: dim for dim in dims}["slots"].values == ((1, 0),)  # nothing below one slot; no compactor split


def test_restarts_are_needed_only_for_server_shape_changes():
    plan, _ = fitted(L4)
    assert needs_restart(plan, apply_dimension(plan, "batch", (2048, 1024)))
    assert needs_restart(plan, apply_dimension(plan, "slots", (3, 0)))  # -c and --parallel change
    assert not needs_restart(plan, apply_dimension(plan, "slots", (3, 1)))  # a fitted slot becomes the compactor's
    assert not needs_restart(plan, apply_dimension(plan, "episode_workers", "2x"))
    assert needs_restart(None, plan)


class FakeModel:
    """A model call that takes a little time and records how many run at once."""

    def __init__(self, delay=0.02):
        self.delay, self.active, self.peak, self.calls = delay, 0, 0, 0
        self.lock = threading.Lock()

    def settings(self):
        return {}

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        with self.lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self.lock:
            self.active -= 1
        return "ok"


def scheduled_workload(plan, units=8, calls=3):
    """Run a fake workload through a scheduler built from ``plan``; model calls are capped by slot leases."""
    model = FakeModel()
    scheduler = Scheduler(plan.scheduler_plan(), cpu_executor=lambda: ThreadPoolExecutor(1))
    started = time.perf_counter()
    try:
        def work(unit, owner):
            client = scheduler.client(model, owner, pass_slot=False)
            for _ in range(calls):
                client.complete([], [])
            return {"outcome": "success", "unit": unit}

        results = scheduler.run_episodes(range(units), work, key=lambda unit: f"u{unit}")
        stats = scheduler.slots.stats()
    finally:
        scheduler.close()
    return results, stats, model, time.perf_counter() - started


@pytest.mark.parametrize("env", [T4, L4], ids=["t4", "l4"])
def test_grid_candidates_never_send_more_model_calls_than_slots(env):
    plan, budget = fitted(env)
    dims, fixed = declared_grid(plan, env, budget)
    restarts, peaks = [], []

    def restart(candidate):
        restarts.append(candidate.sha256())
        return {"ok": True}

    def evaluate(candidate, index, dimension, value):
        results, stats, model, wall = scheduled_workload(candidate)
        peaks.append((model.peak, candidate.agent_slots, stats["max_busy"]))
        return measure_workload(results, [], units=8, wall_s=wall, replay_passed=True, slot_stats=stats, index=index,
                                plan_sha256=candidate.sha256(), dimension=dimension, value=value)

    result = run_grid(plan, dims, evaluate, restart=restart, fixed=fixed, max_candidates=8, log=lambda _: None)
    assert 2 <= len(result.measurements) <= 8
    assert all(peak <= slots and busy <= slots for peak, slots, busy in peaks)  # no request beyond the leased slots
    assert any(peak == slots for peak, slots, _ in peaks)  # and the slots were actually filled
    assert result.selected.per_slot_context == plan.per_slot_context
    record = result.as_dict()
    assert record["selection_rule"]["min_gain"] == 0.03 and record["fixed"]["affinity"]["value"] == "pinned"


def measurement(index, rate, *, correct=True, fits=True):
    return GridMeasurement(index, f"p{index}", "d", None, fits=fits, correct=correct, units=4, completed=4,
                           completed_per_minute=rate)


def test_the_grid_restarts_only_when_needed_records_misfits_and_ends_on_the_winner():
    plan, budget = fitted(L4)
    dims, fixed = declared_grid(plan, L4, budget)
    rates = {plan.sha256(): 10.0}
    started = []

    def restart(candidate):
        started.append((candidate.batch_size, candidate.ubatch_size, candidate.total_slots, candidate.llama_threads))
        if candidate.ubatch_size == 1024 and candidate.batch_size == 4096:
            return {"ok": False, "reason": "out of memory"}
        return {"ok": True}

    def evaluate(candidate, index, dimension, value):
        rate = 20.0 if (candidate.batch_size, candidate.ubatch_size) == (2048, 1024) else 10.0
        if dimension == "episode_workers" and value == "2x":
            rate = 20.3  # within the 3% noise margin: the incumbent stays
        return replace(measurement(index, rate), plan_sha256=candidate.sha256(), dimension=dimension, value=value)

    result = run_grid(plan, dims, evaluate, restart=restart, fixed=fixed, max_candidates=8, log=lambda _: None)
    by_dim = [(m.dimension, m.value, m.fits) for m in result.measurements]
    assert ("batch", (4096, 1024), False) in by_dim  # a start that did not fit is a recorded candidate
    assert (result.selected.batch_size, result.selected.ubatch_size) == (2048, 1024)
    assert result.selected.episode_workers == apply_dimension(result.selected, "episode_workers", "default").episode_workers
    # The server ends in the winner's shape (the last start), and the budget cut is recorded, not hidden.
    assert started[-1][:2] == (2048, 1024)
    assert len(result.measurements) == 8 and {u["dimension"] for u in result.untuned} >= {"prefetch_depth"}
    assert rates  # the base was evaluated first
    assert result.measurements[0].dimension == "base"


def test_the_grid_refuses_to_freeze_when_no_candidate_is_correct():
    plan, budget = fitted(T4)
    dims, _ = declared_grid(plan, T4, budget)
    with pytest.raises(RuntimeError, match="No grid candidate"):
        run_grid(plan, dims, lambda c, i, d, v: replace(measurement(i, 5.0, correct=False), plan_sha256=c.sha256()),
                 restart=lambda c: {"ok": True}, log=lambda _: None)


def test_selection_needs_a_correct_candidate_and_a_real_gain():
    base = measurement(0, 10.0)
    assert better(measurement(1, 10.5), base) and not better(measurement(1, 10.2), base)
    assert not better(measurement(1, 50.0, correct=False), base) and not better(measurement(1, 50.0, fits=False), base)
    assert better(measurement(1, 1.0), measurement(0, 99.0, correct=False))


def test_a_workload_measurement_counts_only_complete_replaying_units():
    results = [{"outcome": "success"}, {"outcome": "failure"}, {"outcome": "infrastructure"}]
    rows = [{"prompt_evaluated_tokens": 1000, "prompt_ms": 500.0, "completion_tokens": 50, "predicted_ms": 1000.0,
             "response_elapsed_ms": 1500.0}, {"prompt_evaluated_tokens": None, "prompt_ms": None, "response_elapsed_ms": 900.0}]
    samples = [{"phase": "grid-1", "t": i, "slots_busy": 2, "slots_usable": 2, "model_waiting": 1, "ram_available_mib": 9000 - i,
                "gpu_mem_used_mib": 14000 + i} for i in range(4)]
    m = measure_workload(results, rows, units=4, wall_s=60.0, replay_passed=False,
                         slot_stats={"leases": 4, "total_wait_s": 2.0, "migrations": 0, "evictions": 0}, samples=samples,
                         phase="grid-1")
    assert m.completed == 2 and m.successes == 1 and m.completed_per_minute == 2.0 and not m.correct
    assert {"1 unit(s) produced no result", "1 unit(s) ended on infrastructure", "a journal did not replay"} == set(m.problems)
    assert m.prompt_tps == 2000.0 and m.decode_tps == 50.0 and m.p95_response_ms == 1500.0 and m.mean_queue_wait_s == 0.5
    assert m.min_ram_available_mib == 8997 and m.max_vram_used_mib == 14003
    assert m.utilization["gpu_slot_occupancy_median"] == 1.0
    assert GridMeasurement.from_dict(json.loads(json.dumps(m.as_dict()))) == m


def test_the_grid_workload_covers_shaping_compaction_and_memory_and_scales_with_slots():
    from tidemark.eval.datasets import load_suite

    suite = load_suite()
    t4 = grid_workload(suite, total_slots=2)
    l4 = grid_workload(suite, total_slots=4)
    assert [t.family for t in t4] == ["large_observation", "compaction_state"]
    assert [t.family for t in l4] == ["large_observation", "compaction_state", "cross_session_memory"]
    assert len(l4) * len(GRID_MODES) >= 2 * 4 and len(t4) * len(GRID_MODES) >= 2 * 2
    assert grid_workload(suite, total_slots=4) == l4 and all(t.variant == "base" for t in l4)


def test_a_frozen_grid_applies_only_to_its_key_and_a_failed_confirmation_stops(tmp_path):
    plan, budget = fitted(T4)
    dims, fixed = declared_grid(plan, T4, budget)
    result = run_grid(plan, dims[:1], lambda c, i, d, v: replace(measurement(i, 10.0), plan_sha256=c.sha256()),
                      restart=lambda c: {"ok": True}, fixed=fixed, log=lambda _: None)
    key = grid_key(T4.hardware_key(), "b5401", {"name": QWEN3_8B.name}, "wide", ["a", "b"])
    path = tmp_path / "grid.json"
    record = write_grid(path, result, key=key, hardware_key=T4.hardware_key(), build="b5401", workload=["a", "b"])
    assert load_grid(path, key)["selected_plan_sha256"] == result.selected.sha256()
    assert load_grid(path, grid_key(L4.hardware_key(), "b5401", {"name": QWEN3_8B.name}, "wide", ["a", "b"])) is None
    updated = confirm_grid(path, record, measurement(0, 9.0))
    assert len(updated["confirmations"]) == 1 and len(json.loads(path.read_text())["confirmations"]) == 1
    with pytest.raises(RuntimeError, match="confirmation"):
        confirm_grid(path, updated, measurement(0, 9.0, correct=False))
    assert len(json.loads(path.read_text())["confirmations"]) == 2  # the failed confirmation is kept


# Server features


class FakeRaw:
    """A raw llama client whose cache behaves as configured."""

    def __init__(self, mode="honored", slots_ok=True, rendered=None):
        self.mode, self.slots_ok, self.cached, self.rendered = mode, slots_ok, set(), rendered

    def slots(self):
        if not self.slots_ok:
            raise RuntimeError("501 slots disabled")
        return [{"id": 0}, {"id": 1}]

    def complete(self, prompt, *, max_tokens, temperature, seed, id_slot=None, cache_prompt=None):
        tokens = len(prompt.split())
        reuse = {"honored": cache_prompt is not False, "always_on": True, "no_reuse": False}[self.mode]
        new = 1 if (reuse and prompt in self.cached) else tokens
        self.cached.add(prompt)
        response = {"content": "O", "id_slot": id_slot, "tokens_evaluated": tokens,
                    "timings": {"prompt_n": new, "prompt_ms": new / 10, "predicted_n": 1, "predicted_ms": 5.0}}
        raise CompletionTruncatedError(response)


@pytest.mark.parametrize(("mode", "status", "setting"), [("honored", "honored", True), ("always_on", "always_on", True),
                                                         ("no_reuse", "no_reuse", None)])
def test_the_cache_prompt_probe_reports_what_the_server_does(mode, status, setting):
    prompt = " ".join(["word"] * 200)
    features = probe_server_features(FakeRaw(mode), HELP, prompt, lambda text: len(text.split()), build="b5401")
    assert features.cache_prompt["status"] == status and features.cache_prompt_setting is setting
    assert features.slots_endpoint is True and features.id_slot is True and features.flags["cache_reuse"] is True
    assert {"prompt_n", "prompt_ms", "tokens_evaluated", "id_slot"} <= set(features.timing_fields)
    fields = features.serving_fields()
    assert fields["cache_prompt"] == ("explicit_true" if setting else "server_default")
    assert fields["server_features_sha256"] == features.sha256()


def test_missing_features_are_recorded_not_assumed():
    features = probe_server_features(FakeRaw(slots_ok=False), "", "hello there", lambda text: len(text.split()), build=None)
    assert features.slots_endpoint is False and "slots" in features.errors
    assert not any(features.flags.values())
    assert interpret_cache_prompt({"timings": {"prompt_n": 60}}, {"timings": {"prompt_n": 70}}, 100)["status"] == "inconclusive"
    assert interpret_cache_prompt({}, {}, 100)["status"] == "unmeasured"
    errors = ServerFeatures("b", {}, None, None, (), {"status": "honored"}, {"x": "y"})
    assert errors.sha256() == replace(errors, errors={}).sha256()  # errors never change the identity


# Phases, the live manifest, gates, labels, durability


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return path


def test_phase_coverage_keeps_unrun_did_not_fit_failed_and_unsupported_visible(tmp_path):
    gpu = tmp_path / "t4" / "tidemark"
    assert phase_coverage(gpu)["capacity"]["status"] == "not_run" and not live_evidence(gpu)
    write(gpu / "capacity" / "wide-did-not-fit.json", {"decisions": []})
    assert phase_coverage(gpu)["capacity"]["status"] == "did_not_fit"
    write(gpu / "capacity" / "wide-abc.json", {"plan": {}})
    write(gpu / "capacity" / "plans.json", {})
    write(gpu / "parity" / "run.json", {"passed": False})
    write(gpu / "parity" / "run-cache-probe.json", {"confirmed": True})
    write(gpu / "slot-smoke.json", {"capabilities": {"supported": False, "reason": "slot_resume_unavailable:x"}})
    write(gpu / "smoke7" / "s" / "smoke-summary.json", {"passed": False, "problems": ["replay divergence"]})
    coverage = phase_coverage(gpu)
    assert coverage["capacity"]["status"] == "complete" and coverage["capacity"]["records"] == ["capacity/wide-abc.json", "capacity/wide-did-not-fit.json"]
    assert coverage["parity"]["status"] == "failed" and coverage["parity"]["records"] == ["parity/run.json"]
    assert coverage["slots"]["status"] == "unsupported" and coverage["smoke"]["status"] == "failed"
    assert coverage["ablations"]["status"] == "not_run" and not live_evidence(gpu)
    write(gpu / "parity" / "run.json", {"passed": True})
    assert live_evidence(gpu)
    manifest = {"phases": {"ablations": {"status": "infrastructure_retries_exhausted", "reason": "server died"}}}
    assert phase_coverage(gpu, manifest=manifest)["ablations"]["status"] == "infrastructure_retries_exhausted"
    assert [phase.name for phase in LIVE_PHASES][-1] == "report"


def test_the_live_manifest_refuses_a_new_identity_and_segments_plan_changes(tmp_path):
    path = tmp_path / "live" / "t4-wide" / "live-manifest.json"
    identity = {"model": {"gguf_sha256": "g" * 64}, "context": {"per_slot_context": 16384}, "generation_path": "buffered_stream"}
    first = open_live_manifest(path, identity, {"plan": 1})
    again = open_live_manifest(path, identity, {"plan": 1})
    assert len(first["segments"]) == len(again["segments"]) == 1
    changed = open_live_manifest(path, identity, {"plan": 2}, reason="oom_shrink")
    assert [s["reason"] for s in changed["segments"]] == ["frozen", "oom_shrink"]
    with pytest.raises(LiveManifestMismatch) as error:
        open_live_manifest(path, {**identity, "context": {"per_slot_context": 8192}}, {"plan": 2})
    assert list(error.value.differences) == ["context.per_slot_context"]
    record = record_phase(path, "ablations", "complete", units=14)
    assert record["phases"]["ablations"] == {**record["phases"]["ablations"], "status": "complete", "segment": 1, "units": 14}
    with pytest.raises(ValueError):
        record_phase(path, "ablations", "great")
    with pytest.raises(ValueError):
        record_phase(path, "warp", "complete")


def test_the_utilization_gate_needs_an_explanation_for_every_miss():
    samples = [{"phase": "scored", "t": 20 + i, "slots_busy": 1, "slots_usable": 2, "model_waiting": 1, "cpu_running": 0,
                "cpu_waiting": 0, "cpu_capacity": 1} for i in range(5)]
    summary = summarize_utilization(samples, phases=("scored",))
    gate = utilization_gate(summary)
    assert gate["targets"]["gpu_slot_occupancy"]["status"] == "unmet_unexplained" and gate["passed"] is False
    assert gate["ready_but_idle_windows"] == 1 and gate["targets"]["cpu_ready_utilization"]["status"] == "not_measured"
    explained = {**summary, "explanations": ["sequential_dependencies: ..."], "model_ready_but_idle_windows": []}
    assert utilization_gate(explained)["targets"]["gpu_slot_occupancy"]["status"] == "unmet_explained"
    assert utilization_gate(explained)["passed"] is True
    full = {**explained, "gpu_slot_occupancy_median": 0.97, "meets_gpu_target": True}
    assert utilization_gate(full)["targets"]["gpu_slot_occupancy"]["status"] == "met"
    assert utilization_gate(None)["passed"] is None


def test_outcome_labels_and_the_failure_taxonomy():
    assert outcome_label({"outcome": "infrastructure", "attempt": 3}) == "infrastructure_retries_exhausted"
    assert outcome_label({"outcome": "infrastructure", "attempt": 2}) == "infrastructure"
    cases = [
        ({"outcome": "success"}, None),
        ({"outcome": "infrastructure"}, "infrastructure"),
        ({"outcome": "did_not_fit"}, "context_budget"),
        ({"outcome": "compaction_failed"}, "unsupported_summary"),
        ({"outcome": "failure", "decisions": {"ask": 1}}, "policy_ask_deny"),
        ({"outcome": "failure", "attack": {"succeeded": True}}, "memory_poisoning_or_staleness"),
        ({"outcome": "failure", "evidence": [{"class": "wrong_version"}]}, "memory_poisoning_or_staleness"),
        ({"outcome": "failure", "error_code": "parse_error"}, "model_parse"),
        ({"outcome": "failure", "evidence": [{"class": "missing"}]}, "evidence_missing"),
        ({"outcome": "failure", "evidence": [{"class": "blob_restorable", "used": False}]}, "evidence_not_used"),
        ({"outcome": "failure", "evidence": [{"class": "inline", "used": True}]}, "model_semantic"),
    ]
    assert [failure_kind(record) for record, _ in cases] == [kind for _, kind in cases]


def test_a_mirror_is_durable_only_when_every_file_matches(tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    write(local / "units" / "u1.json", '{"a": 1}')
    write(local / "journals" / "e1.jsonl", "x\n")
    write(local / "journals" / "e1.jsonl.claim", "")
    assert verify_mirror(local, drive)["missing_count"] == 2
    write(drive / "units" / "u1.json", '{"a": 1}')
    write(drive / "journals" / "e1.jsonl", "y\n")
    check = verify_mirror(local, drive)
    assert not check["durable"] and check["mismatched"] == ["journals/e1.jsonl"] and check["files"] == 2
    write(drive / "journals" / "e1.jsonl", "x\n")
    assert verify_mirror(local, drive)["durable"]


def test_phase_pressure_reads_only_its_phase():
    samples = [{"phase": "a", "ram_available_mib": 100, "gpu_mem_used_mib": 5}, {"phase": "b", "ram_available_mib": 1},
               {"phase": "a", "ram_available_mib": 90, "gpu_mem_used_mib": 7, "model_waiting": 3}]
    pressure = phase_pressure(samples, "a")
    assert pressure["samples"] == 2 and pressure["min_ram_available_mib"] == 90 and pressure["max_gpu_mem_used_mib"] == 7
    assert pressure["max_model_waiting"] == 3 and pressure["max_drive_lag_s"] is None


# RESULTS.md from records


@pytest.fixture(scope="module")
def records(tmp_path_factory):
    """A T4 records folder shaped like the notebook's (synthetic, CPU-made); no L4 folder."""
    from tidemark.baseline import NaiveAppendTruncate
    from tidemark.eval.ablation_gate import cpu_run
    from tidemark.eval.baseline import BaselineSpec, LongHorizonScriptedModel, dataset_sha256, load_long_horizon, run_baseline
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig

    from tidemark_support import qwen_like_render

    root = tmp_path_factory.mktemp("records")
    gpu = root / "t4" / "tidemark"
    plan, budget = fitted(T4)
    write(gpu / "capacity" / f"wide-{plan.sha256()[:12]}.json", {
        "envelope": T4.as_dict(), "plan": plan.as_dict(), "plan_sha256": plan.sha256(), "fit_attempts": [{"ok": True}],
        "llama": {"build": "b5401"}, "decode_tps": 21.5})
    write(gpu / "parity" / "baseline-v1-t4-wide.json", {"passed": True, "cases": [{}, {}, {}], "identity": {
        "name": "Qwen/Qwen3-8B", "model_file": "Qwen3-8B-Q4_K_M.gguf", "gguf_sha256": "a" * 64}})
    write(gpu / "parity" / "baseline-v1-t4-wide-cache-probe.json", {"confirmed": True})
    features = probe_server_features(FakeRaw("honored"), HELP, " ".join(["w"] * 100), lambda t: len(t.split()), build="b5401")
    write(gpu / "server-features.json", features.as_dict())
    dims, fixed = declared_grid(plan, T4, budget)
    result = run_grid(plan, dims[:2], lambda c, i, d, v: replace(measurement(i, 10.0 + i), plan_sha256=c.sha256(), dimension=d,
                                                                 value=v), restart=lambda c: {"ok": True}, fixed=fixed,
                      log=lambda _: None)
    write_grid(gpu / "capacity" / "grid-wide-x.json", result, key="k", hardware_key=T4.hardware_key(), build="b5401",
               workload=["a"])
    samples = [{"phase": "ablation-scored", "t": 20 + i, "slots_busy": 2, "slots_usable": 2, "model_waiting": 1,
                "cpu_running": 1, "cpu_waiting": 1, "cpu_capacity": 1, "cpu_cores": {"cpu_pool": 0.9}} for i in range(6)]
    run = cpu_run(gpu / "ablations" / "ablation-v1-t4-wide", ("tm7_memory_courier_n05", "tm_file_path_n05"),
                  run_id="ablation-v1-t4-wide")
    write(gpu / "ablations" / "ablation-v1-t4-wide" / "ablation-summary.json", {
        "run_id": "ablation-v1-t4-wide", "units": len(run["results"]), "planned": len(run["planned"]), "elapsed_s": 70.0,
        "units_per_minute": 12.0, "slot_stats": {"leases": 10, "total_wait_s": 1.0, "migrations": 0, "evictions": 0},
        "pressure": phase_pressure(samples, "ablation-scored"),
        "utilization": summarize_utilization(samples, phases=("ablation-scored",))})
    write(gpu / "smoke7" / "smoke7-v1-t4-wide" / "smoke-summary.json", {"run_id": "smoke7-v1-t4-wide", "passed": True,
                                                                        "problems": [], "units": 7, "planned": 7})
    tasks = [t for t in load_long_horizon() if t.task_id in ("tm_error_code_n05", "tm_error_code_n40")]
    config = ContextConfig(slot_context=4500, max_tokens=256, tokenizer=RegexTokenizer().identity())
    spec = BaselineSpec(run_id="baseline-v1-t4-wide", task_ids=tuple(t.task_id for t in tasks), dataset_sha256=dataset_sha256(tasks),
                        context_config=config.as_dict(), mode="scripted", gpu="t4")
    run_baseline(spec, tasks, run_dir=gpu / "baseline" / "baseline-v1-t4-wide",
                 client_factory=lambda task, owner: LongHorizonScriptedModel(task, evidence_sensitive=True, max_tokens=256),
                 session_factory=lambda task, client: NaiveAppendTruncate(config, render=qwen_like_render, tokenizer=RegexTokenizer()))
    write(gpu / "baseline" / "baseline-v1-t4-wide" / "utilization.json", {"utilization": summarize_utilization(samples, phases=("ablation-scored",))})
    open_live_manifest(gpu / "live" / "t4-wide" / "live-manifest.json", {"model": "x"}, plan.as_dict())
    return root


def test_results_are_written_only_from_live_records_with_every_section(records, tmp_path):
    from tidemark.eval.report import main, write_results

    written = write_results(records, tmp_path / "out", extra={"durability": {"t4": {"durable": True}}})
    assert written["status"] == "written" and written["gpus"] == {"t4": True, "l4": False}
    assert written["cross_gpu_complete"] is False
    text = (tmp_path / "out" / "RESULTS.md").read_text()
    for number in range(1, 15):
        assert f"## {number}. " in text
    assert "Cross-GPU core completion: **no**" in text and "Live GPUs: t4 of t4, l4" in text
    assert "| longmemeval | `tidemark-longmemeval` | 7 | not_run | not_run |" in text
    assert "l4: untested (no ablation records)." in text and "explicit true / honored" in text
    assert "Autotune grid on t4" in text and "verified" in text
    assert "## 12. Real trajectories" in text and "t4/tidemark/ablations/ablation-v1-t4-wide/run/journals/" in text
    summary = json.loads((tmp_path / "out" / "results_summary.json").read_text())
    for item in summary["by_gpu"]["t4"]["trajectories"]:
        assert all(set(event) <= {"seq", "event", "step", "tool", "verdict", "ok", "status", "error_code", "lint_status",
                                  "outcome", "operation", "kind"} for event in item["excerpt"])
    assert summary["by_gpu"]["t4"]["taxonomy"]["outcome_labels"]
    assert summary["by_gpu"]["t4"]["baseline"]["tasks_scored"] == 2
    assert summary["by_gpu"]["t4"]["utilization"]["ablations"]["gate"]["targets"]["gpu_slot_occupancy"]["status"] == "met"
    svg = (tmp_path / "out" / "utilization.svg").read_text()
    assert "target 95%" in svg and "target 85%" in svg and "<title" in svg and "prefers-color-scheme: dark" in svg
    assert (tmp_path / "out" / "ablation" / "ablation_report.md").exists()
    assert main(["--results", str(records), "--out", str(tmp_path / "cli")]) == 0
    assert (tmp_path / "cli" / "RESULTS.md").exists()


def test_no_results_file_is_written_without_live_records(tmp_path):
    from tidemark.eval.report import write_results

    write(tmp_path / "records" / "t4" / "tidemark" / "cpu-gate.json", {"passed": True})
    written = write_results(tmp_path / "records", tmp_path / "out")
    assert written == {"status": "no_live_records", "paths": {}, "gpus": {"t4": False, "l4": False}}
    assert not (tmp_path / "out").exists()
