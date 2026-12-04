"""Live helpers on CPU fakes: the phase map and live-evidence rule, capacity/parity evidence, verified Drive restore,
bounded correct-task autotune, the complete frozen record and its guard, cache confirmation, policy separation, and the
resumable clean baseline's raw summary (whole-phase wall time, ready-window utilization, verified mirror)."""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial

import pytest

from plumbline.eval.live import (
    PLUMBLINE_PHASES,
    RestoreRefused,
    capacity_evidence,
    live_evidence,
    parity_evidence,
    phase_coverage,
    restore_checkpoint,
)
from plumbline.eval.runner import (
    SEED_RULE,
    build_mode_manifests,
    gate_experiment,
    gate_manifests,
    gate_run,
    run_clean_baseline,
    runner_fixture,
    scripted_broker_factory,
)
from plumbline.eval.tuning import (
    PlumblineFrozen,
    autotune_record,
    autotune_workload,
    confirm_frozen,
    evaluate_plumbline_candidate,
    freeze_plumbline,
    measure_run,
    plumbline_dimensions,
    reusable,
    run_plumbline_autotune,
)
from plumbline.grid import RunConfig, TrialSpec, build_experiment
from plumbline.queue import SQLiteQueue
from plumbline.replay import replay_queue
from plumbline.runner import Checkpointer, prepare_run
from plumbline.runtime import PlumblineRuntime
from tidemark.eval.serving import QWEN3_8B, plan_capacity
from tidemark.runtime import HardwareEnvelope, LlamaCapabilities, ResourceBudget
from toolsmith.hardware import Hardware
from waypoint.eval.tuning import FrozenShapeViolation, PolicyMixError, join_policy_records
from waypoint.runtime import scheduler_record, serving_record

from plumbline_support import ROOT, core_suite

FAKES = runner_fixture(ROOT, "fake_servers.json")
MODEL = {"profile": "scripted", "model": "synthetic/plumbline-live"}
WORKLOAD = {"task_ids": ["wp_lin_status_01"], "modes": ["react", "dag"], "per_shape": 1, "episodes": 2}


def t4():
    item = FAKES["envelopes"]["t4"]
    hardware = Hardware(item["gpu"], item["compute_cap"], item["vram_mib"], item["cpus"], item["ram_mib"], item["disk_mib"])
    return HardwareEnvelope.from_hardware(hardware, vram_free=item["vram_free_mib"], ram_free=item["ram_free_mib"],
                                          llama=LlamaCapabilities.from_help(FAKES["server"]["help"], build="b5401"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


# Phase map and evidence


def test_phase_map_and_live_evidence_need_live_scored_records(tmp_path):
    gpu = tmp_path / "t4" / "plumbline"
    assert [phase.cell for phase in PLUMBLINE_PHASES] == ["plumbline-capacity-probe", "plumbline-tokenizer-probe",
                                                          "plumbline-agent-smoke", "plumbline-autotune",
                                                          "plumbline-clean-baseline"]
    assert {name: item["status"] for name, item in phase_coverage(gpu).items()}["clean_baseline"] == "not_run"
    write(gpu / "capacity" / "wide-did-not-fit.json", {"gate": {"fits": False}})
    assert phase_coverage(gpu)["capacity"]["status"] == "did_not_fit"
    write(gpu / "capacity" / "wide-abcdef012345.json", {"serving": {"per_slot_context": 16384, "total_slots": 2,
                                                                    "total_context": 32768}})
    write(gpu / "parity" / "pl1-clean-t4-wide.json", {"passed": True})
    write(gpu / "clean-baseline" / "pl2-a-summary.json", {"status": "complete", "passed": True,
                                                          "evidence_class": "cpu_control"})
    assert not live_evidence(gpu)  # copied CPU control records never become live evidence
    write(gpu / "clean-baseline" / "pl2-b-summary.json", {"status": "complete", "passed": True, "evidence_class": "live"})
    assert live_evidence(gpu)
    write(gpu / "runner-gate.json", {"passed": True})
    coverage = phase_coverage(gpu)
    assert coverage["runner_gate"] == {"status": "complete", "reason": None, "cell": "plumbline-runner-gate", "part": 2,
                                       "records": ["runner-gate.json"], "evidence": "cpu_control"}


def test_capacity_and_parity_evidence(tmp_path):
    gpu = tmp_path / "gpu"
    with pytest.raises(FileNotFoundError):
        capacity_evidence(gpu, "wide")
    write(gpu / "capacity" / "wide-aaaaaaaaaaaa.json", {"plan_sha256": "a" * 64, "serving": {
        "per_slot_context": 16384, "total_slots": 2, "total_context": 32768}})
    assert capacity_evidence(gpu, "wide", plan_sha256="a" * 64)["serving"]["total_context"] == 32768
    write(gpu / "capacity" / "wide-bbbbbbbbbbbb.json", {"serving": {"per_slot_context": 16384, "total_slots": 2,
                                                                    "total_context": 16384}})
    with pytest.raises(ValueError, match="per_slot_context"):
        capacity_evidence(gpu, "wide", plan_sha256="b" * 64)
    write(gpu / "parity" / "run.json", {"passed": True, "pins": {"gguf_sha256": {"matches": True},
                                                                 "size": {"matches": True}}, "model": MODEL})
    assert parity_evidence(gpu, "run") == {"record": "run.json", "passed": True, "pins_match": True, "model": MODEL}


# Restore


@pytest.fixture
def mirrored(tmp_path):
    suite = core_suite()
    config = RunConfig("pl2-restore", ("wp_lin_status_01", "wp_lin_refund_01"), TrialSpec(1), block_size=1,
                       modes=("react",))
    experiment = gate_experiment(config, suite)
    manifests = gate_manifests(suite, tmp_path, config)
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted_broker_factory(ROOT),
                   drive_dir=tmp_path / "drive")
    assert run["drained"]["durable"]
    return tmp_path, suite, config, experiment, manifests


def test_restore_copies_a_durable_checkpoint_into_a_fresh_directory_and_replays(mirrored):
    root, suite, config, experiment, manifests = mirrored
    restored = root / "restored"
    result = restore_checkpoint(root / "drive", restored)
    assert result["committed"] == 2 and result["released_claims"] == [] and result["republished"] == 2
    assert replay_queue(restored, suite).ok
    with pytest.raises(RestoreRefused, match="fresh directory"):
        restore_checkpoint(root / "drive", restored)


def test_restore_refuses_changed_missing_or_torn_files(mirrored):
    root, suite, *_ = mirrored
    manifest = json.loads((root / "drive" / "checkpoints" / "checkpoint.json").read_text())
    changed = root / "drive-changed"
    shutil.copytree(root / "drive", changed)
    artifact = changed / manifest["artifacts"][0]["relative_path"]
    artifact.write_bytes(artifact.read_bytes() + b"x")
    with pytest.raises(RestoreRefused, match="differs"):
        restore_checkpoint(changed, root / "r1")
    torn = root / "drive-torn"
    shutil.copytree(root / "drive", torn)
    backup = torn / manifest["queue_backup"]["relative_path"]
    backup.write_bytes(backup.read_bytes()[:1024])
    with pytest.raises(RestoreRefused):
        restore_checkpoint(torn, root / "r2")
    with pytest.raises(RestoreRefused, match="manifest"):
        restore_checkpoint(root / "nothing", root / "r3")
    assert not (root / "r1" / "queue").exists() and not (root / "r2" / "queue").exists()


def test_restore_never_restores_live_claim_ownership(tmp_path):
    suite = core_suite()
    config = RunConfig("pl2-claims", ("wp_lin_status_01",), TrialSpec(2), block_size=1, modes=("react",))
    opened = prepare_run(tmp_path / "exp", config, gate_experiment(config, suite), suite)
    opened.queue.lock()
    claim = opened.queue.claim()
    checkpoint = Checkpointer(opened.root, opened.queue, drive_dir=tmp_path / "drive").checkpoint()
    opened.queue.close()
    assert checkpoint["durable"]
    result = restore_checkpoint(tmp_path / "drive", tmp_path / "restored")
    assert result["released_claims"] == [claim.attempt_id] and result["episodes"]["pending"] == 2
    queue = SQLiteQueue(tmp_path / "restored" / "queue" / "queue.sqlite", experiment_sha256=opened.experiment.sha256,
                        grid_sha256=opened.grid.sha256)
    try:
        attempt = queue.attempts(claim.episode_id)[0]
        assert attempt["state"] == "abandoned" and attempt["reason_code"] == "restored_without_claim"
    finally:
        queue.close()


# Autotune, freeze, guard, and policies


def cpu_runtime(plan, directory):
    return PlumblineRuntime.from_capacity(plan, cpu_executor=lambda: ThreadPoolExecutor(1),
                                          sampler_path=directory / "resource_samples.jsonl", sampler_interval=0.05)


def experiment_for(config, plan):
    return build_experiment(config, core_suite(), model=MODEL, generation={"agent": {}, "seed_rule": SEED_RULE},
                            serving=serving_record(plan), scheduler=scheduler_record(plan), evidence_class="cpu_control",
                            code={"identity": "live-tests"})


def manifests_for(plan, directory, workload=WORKLOAD):
    return build_mode_manifests(core_suite(), run_id=f"pl2-tune-{plan.sha256()[:8]}", task_ids=workload["task_ids"],
                                repeats=1, model=MODEL, generation={"seed_rule": SEED_RULE}, serving=serving_record(plan),
                                scheduler=scheduler_record(plan), evidence="cpu_scripted_control_plane",
                                local_root=directory / "wp", modes=workload["modes"])


def evaluator(root, workload=WORKLOAD):
    return partial(evaluate_plumbline_candidate, suite=core_suite(), run_root=root, workload=workload,
                   experiment_for=experiment_for, manifests_for=partial(manifests_for, workload=workload),
                   broker_factory=lambda runtime, plan: scripted_broker_factory(ROOT, runtime=runtime),
                   runtime_factory=cpu_runtime)


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    root = tmp_path_factory.mktemp("plumbline-autotune")
    envelope = t4()
    budget = ResourceBudget.from_envelope(envelope)
    base = plan_capacity(envelope, QWEN3_8B, shape="wide", budget=budget).plan
    dims, fixed = plumbline_dimensions(base, envelope, budget)
    restarts = []

    def restart(plan):
        restarts.append(plan.sha256())
        if plan.batch_size != base.batch_size:
            return {"ok": False, "reason": "fake OOM at this batch"}
        return {"ok": True}

    result = run_plumbline_autotune(base, dims, evaluator(root / "autotune"), restart=restart, fixed=fixed,
                                    max_candidates=3, log=lambda message: None)
    frozen = freeze_plumbline(result, runtime_record={"workers": result.selected.episode_workers},
                              hardware_key=envelope.hardware_key(), build="b5401", model=MODEL, llama_cpp=None,
                              packages={"identity": "live-tests"}, data={"suite": core_suite().sha256}, workload=WORKLOAD)
    return root, envelope, base, result, frozen, restarts, fixed


def test_autotune_is_bounded_unscored_and_selects_correct_replay_clean_throughput(tuned):
    root, envelope, base, result, frozen, restarts, fixed = tuned
    measurements = result.measurements
    assert len(measurements) <= 3 and measurements[0].dimension == "base" and measurements[0].eligible
    assert measurements[0].units == 2 and measurements[0].correct == 2 and measurements[0].replay_clean
    assert any(not item.fits and "did_not_fit" in item.problems[0] for item in measurements)  # a failed restart
    assert result.selected.per_slot_context == base.per_slot_context
    assert all(item.correct <= item.completed for item in measurements)
    record = autotune_record(frozen, capacity=serving_record(base), resumed=False)
    assert record["scored"] is False and record["did_not_fit"] and record["untuned"]
    assert {"user_judge_slot_policy", "node_workers", "prepared_bytes", "per_slot_context"} <= set(record["fixed"])
    assert record["selection_rule"]["metric"].startswith("completed correct")
    assert (root / "autotune" / "candidate-00" / "queue" / "queue.sqlite").is_file()  # every candidate's records are kept


def test_autotune_candidates_always_start_fresh(tuned):
    root, envelope, base, result, frozen, restarts, fixed = tuned
    again = evaluator(root / "autotune")(base, 0, "base", None)  # candidate-00 already holds a run
    assert not again.eligible and again.problems[0].startswith("refused: candidate-00 already holds a run")


def test_completed_is_never_counted_as_correct():
    failing = measure_run(["failed", "failed"], units=2, wall_s=60, replay_ok=True, index=1, plan_sha256="a" * 64)
    assert failing.eligible and failing.correct == 0 and failing.completed == 2 and failing.correct_per_minute == 0
    unreplayed = measure_run(["passed"], units=1, wall_s=60, replay_ok=False, index=2, plan_sha256="b" * 64)
    assert not unreplayed.eligible and unreplayed.correct == 0
    infra = measure_run(["passed", "infrastructure_retries_exhausted"], units=2, wall_s=60, replay_ok=True, index=3,
                        plan_sha256="c" * 64)
    assert not infra.eligible and infra.infrastructure == 1
    short = measure_run(["passed"], units=2, wall_s=60, replay_ok=True, index=4, plan_sha256="d" * 64)
    assert not short.eligible and "produced no committed result" in short.problems[0]


def test_the_frozen_record_is_complete_hashed_and_guards_scored_shapes(tuned):
    root, envelope, base, result, frozen, restarts, fixed = tuned
    again = PlumblineFrozen.from_dict(json.loads(json.dumps(frozen.as_dict())))
    assert again.sha256 == frozen.sha256 and again.plan_sha256 == result.selected.sha256()
    assert frozen.with_confirmation({"confirmed": True}).sha256 == frozen.sha256  # evidence is not identity
    assert replace(frozen, initial_cache_state="warm").sha256 != frozen.sha256
    serving = frozen.frozen_shape.serving
    assert serving["total_context"] == serving["per_slot_context"] * serving["total_slots"]
    identity = frozen.scheduler_identity()
    assert identity["frozen_sha256"] == frozen.sha256 and identity["policy"] == "pinned"
    frozen.require(result.selected)
    with pytest.raises(FrozenShapeViolation, match="Never change a resource setting"):
        frozen.require(replace(result.selected, prefetch_depth=result.selected.prefetch_depth + 3))
    guard = frozen.guard()
    segment = guard.segment_for(replace(result.selected, agent_slots=1, episode_workers=2), reason="fit_failure")
    assert segment["segment"] == 1 and segment["comparable_with_frozen"] is False
    tampered = {**frozen.as_dict(), "initial_cache_state": "warm"}
    with pytest.raises(FrozenShapeViolation, match="hash"):
        PlumblineFrozen.from_dict(tampered)


def test_cached_frozen_records_are_reused_only_after_a_measured_confirmation(tuned, tmp_path):
    root, envelope, base, result, frozen, restarts, fixed = tuned
    common = dict(hardware_key=envelope.hardware_key(), build="b5401", model=MODEL, workload=WORKLOAD,
                  packages={"identity": "live-tests"}, data={"suite": core_suite().sha256}, plan=base)
    assert reusable(frozen, **common) and reusable(frozen, **{**common, "plan": result.selected})  # fitted or frozen
    assert not reusable(frozen, **{**common, "plan": replace(base, per_slot_context=32768, shape="tall")})
    assert not reusable(frozen, **{**common, "plan": replace(base, affinity="work_conserving")})
    assert not reusable(frozen, **{**common, "model": {**MODEL, "model": "other"}})
    assert not reusable(frozen, **{**common, "build": "b9999"})
    confirmation = confirm_frozen(frozen, evaluator(tmp_path / "confirm", {**WORKLOAD, "modes": ["react"]}),
                                  result.selected)
    assert confirmation["confirmed"] and confirmation["measurement"]["infrastructure"] == 0

    def broken(plan, index, dimension, value):
        return measure_run(["infrastructure_retries_exhausted"], units=1, wall_s=1, replay_ok=True, index=0,
                           plan_sha256=plan.sha256())

    with pytest.raises(FrozenShapeViolation, match="did not confirm"):
        confirm_frozen(frozen, broken, result.selected)


def test_pinned_and_work_conserving_evidence_never_join():
    pinned = {"policy": "pinned", "segment": 0, "shape_sha256": "a"}
    assert join_policy_records(pinned, dict(pinned)) == [pinned, pinned]
    with pytest.raises(PolicyMixError, match="across policies"):
        join_policy_records(pinned, {**pinned, "policy": "work_conserving"})
    with pytest.raises(PolicyMixError, match="segments"):
        join_policy_records(pinned, {**pinned, "segment": 1})


def test_the_autotune_workload_is_representative_and_eligible():
    workload = autotune_workload(core_suite(), per_shape=1)
    assert len(workload["task_ids"]) == 4 and workload["episodes"] == 24
    assert {core_suite().by_id()[task].shape for task in workload["task_ids"]} == {
        "linear", "fan_out_fan_in", "needs_discovery", "trap"}
    with pytest.raises(ValueError, match="eligible"):
        autotune_workload(replace(core_suite(), tasks=tuple(t for t in core_suite().tasks if t.environment == "sandbox")),
                          per_shape=1)


# The clean baseline


def slow_react(calls, delay=0.25):
    from waypoint.eval.react import scripted_client_factory

    inner = scripted_client_factory()

    class Slow:
        def __init__(self, client):
            self.client = client

        def __getattr__(self, name):
            return getattr(self.client, name)

        def complete(self, *args, **kwargs):
            time.sleep(delay)
            return self.client.complete(*args, **kwargs)

    def factory(task, variant, owner):
        calls[task.task_id] += 1
        return Slow(inner(task, variant, owner))

    factory.pass_slot = False  # the scripted model takes no id_slot (every call is still slot-leased)
    return factory


def test_the_clean_baseline_is_frozen_resumable_replayed_mirrored_and_summarized(tuned, tmp_path):
    root, envelope, base, result, frozen, restarts, fixed = tuned
    plan = result.selected
    suite = core_suite()
    tasks = ("wp_lin_status_01", "wp_lin_refund_01", "wp_lin_sandbox_count_01")
    config = RunConfig("pl2-baseline", tasks, TrialSpec(2), block_size=plan.episode_workers, modes=("react", "dag"))
    experiment = build_experiment(config, suite, model=MODEL, generation={"agent": {}, "seed_rule": SEED_RULE},
                                  serving=serving_record(plan), scheduler=frozen.scheduler_identity(),
                                  evidence_class="cpu_control", code={"identity": "live-tests"})
    manifests = build_mode_manifests(suite, run_id="pl2-baseline", task_ids=tasks, repeats=2, model=MODEL,
                                     generation={"seed_rule": SEED_RULE}, serving=serving_record(plan),
                                     scheduler=scheduler_record(plan), evidence="cpu_scripted_control_plane",
                                     local_root=tmp_path / "wp", modes=("react", "dag"))
    calls: Counter = Counter()

    def run(runtime, **options):
        return run_clean_baseline(tmp_path / "exp", suite=suite, config=config, experiment=experiment,
                                  mode_manifests=manifests, runtime=runtime, plan=options.pop("plan", plan), frozen=frozen,
                                  broker_for=scripted_broker_factory(ROOT, runtime=runtime, react_factory=slow_react(calls)),
                                  drive_dir=tmp_path / "drive", log=lambda message: None, **options)

    with cpu_runtime(plan, tmp_path) as runtime:
        with pytest.raises(FrozenShapeViolation):
            run(runtime, plan=replace(plan, batch_size=plan.batch_size * 2))
        summary = run(runtime)
    assert summary["passed"] and summary["status"] == "complete" and summary["evidence_class"] == "cpu_control"
    assert summary["frozen_sha256"] == frozen.sha256 and summary["policy"] == "pinned"
    assert summary["episodes"] == {"declared": 12, "committed": 12, "pending": 0}
    # The scripted dag case is the status-read plan: on the refund task it fails the state oracle (a semantic failure,
    # counted in the denominator and never retried), while the sandbox task is unsupported in both modes.
    assert summary["statuses"] == {"failed": 2, "passed": 6, "unsupported": 4}
    assert summary["per_mode"]["react"]["raw_correct"] == 4 and summary["per_mode"]["react"]["agent_denominator"] == 4
    assert summary["per_mode"]["dag"]["statuses"] == {"failed": 2, "passed": 2, "unsupported": 2}
    assert summary["per_mode"]["dag"]["raw_correct"] == 2 and summary["per_mode"]["dag"]["agent_denominator"] == 4
    assert summary["attempts"]["infrastructure_retried"] == 0 and summary["attempts"]["total"] == 12
    assert len(summary["listed"]["unsupported"]) == 4 and len(summary["listed"]["ineligible_declared"]) == 2
    assert summary["scope"]["full_matrix"] is False and summary["replay"]["ok"] and summary["mirror"]["durable"]
    throughput = summary["throughput"]
    assert throughput["raw_correct"] == 6 and throughput["segment_correct"] == 6 and not throughput["resumed"]
    unit_walls = sum(json.loads(path.read_text())["agent"]["unit"]["wall_s"] or 0
                     for path in (tmp_path / "exp" / "records").glob("pl_*.json"))
    assert 0 < throughput["whole_phase_wall_s"] < unit_walls  # whole-phase wall time, never summed worker time
    assert summary["utilization"] is not None and set(summary["utilization_targets"]["targets"]) == {
        "gpu_slot_occupancy", "cpu_ready_utilization"}
    assert summary["targets_are_tuning_targets"] == {"model_ready_slot_occupancy_median": 0.95,
                                                     "allocated_cpu_utilization": 0.85}
    assert summary["runtime"]["admission"]["calls_by_purpose"]["agent"] > 0
    first_calls = sum(calls.values())
    with cpu_runtime(plan, tmp_path / "again") as runtime:
        resumed = run(runtime)
    assert resumed["passed"] and resumed["throughput"]["resumed"] and resumed["run"]["claims"] == 0
    assert sum(calls.values()) == first_calls  # completed work is never rerun


def test_the_clean_baseline_refuses_unpinned_experiments_and_wrong_blocks(tuned, tmp_path):
    root, envelope, base, result, frozen, restarts, fixed = tuned
    plan = result.selected
    suite = core_suite()
    config = RunConfig("pl2-refuse", ("wp_lin_status_01",), TrialSpec(1), block_size=plan.episode_workers, modes=("react",))
    unpinned = build_experiment(config, suite, model=MODEL, generation={}, serving=serving_record(plan),
                                scheduler=scheduler_record(plan), evidence_class="cpu_control")
    common = dict(suite=suite, config=config, mode_manifests={}, broker_for=lambda spec: None, plan=plan, frozen=frozen)
    with cpu_runtime(plan, tmp_path) as runtime:
        with pytest.raises(FrozenShapeViolation, match="does not pin"):
            run_clean_baseline(tmp_path / "a", experiment=unpinned, runtime=runtime, **common)
        wrong = RunConfig("pl2-refuse", ("wp_lin_status_01",), TrialSpec(1), block_size=plan.episode_workers + 1,
                          modes=("react",))
        pinned = build_experiment(wrong, suite, model=MODEL, generation={}, scheduler=frozen.scheduler_identity(),
                                  evidence_class="cpu_control")
        with pytest.raises(ValueError, match="frozen episode-worker count"):
            run_clean_baseline(tmp_path / "b", experiment=pinned, runtime=runtime,
                               **{**common, "config": wrong})
