"""Runtime: fake T4/L4/tight/impossible fits for student and teacher, total-context arithmetic, slots before context,
model positions, every purpose leased through one admission path, no nested pools, Drive off the model-ready path,
frozen-shape enforcement, and the bounded unscored per-profile autotune with freeze, reuse, and policy separation."""

from __future__ import annotations

import copy
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

from tidemark.eval.serving import plan_capacity
from tidemark.runtime import ResourceBudget
from tidemark.scheduler import SchedulerPlan
from waypoint.eval.tuning import FrozenShapeViolation, PolicyMixError
from waypoint.runtime import NestedPoolError
from waypoint.types import Purpose
from whetstone.eval.contract_gate import fake_envelope
from whetstone.profiles import Lock, load_lock
from whetstone.runtime import (
    MODEL_PURPOSES,
    TEACHER,
    WhetstoneRuntime,
    capacity_matrix,
    capacity_summary,
    profile_capacity,
)

ROOT = Path(__file__).resolve().parent.parent
ENVELOPES = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "contract" / "envelopes.json").read_text())
LOCK = load_lock()
WORKLOAD = {"task_ids": ["wp_lin_status_01"], "modes": ["react", "dag"], "per_shape": None, "episodes": 2}


@lru_cache(maxsize=1)
def suite():
    from plumbline.suite import load_suite

    return load_suite()


def small_runtime(**options):
    plan = SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=2, episode_workers=3, prefetch_depth=2)
    return WhetstoneRuntime(plan, cpu_executor=lambda: ThreadPoolExecutor(2), **options)


@pytest.mark.parametrize("name", sorted(ENVELOPES["expected"]))
def test_fake_envelopes_fit_student_and_teacher_at_wide_and_tall_shapes(name):
    envelope = fake_envelope(ROOT, name)
    matrix = capacity_matrix(envelope, LOCK, profiles=("base4b", "base8b"), help_text=ENVELOPES["help"],
                             budget=ResourceBudget.from_envelope(envelope))
    summary = capacity_summary(matrix)
    for profile_key, shapes in ENVELOPES["expected"][name].items():
        for shape, (status, context, slots) in shapes.items():
            got = summary[profile_key][shape]
            assert (got["status"], got["per_slot_context"], got["total_slots"]) == (status, context, slots), (profile_key, shape)
            assert got["total_context"] == got["per_slot_context"] * got["total_slots"]
            item = matrix[profile_key][shape]
            if status == "did_not_fit":
                assert item.reason == "did_not_fit" and item.plan is None and item.evidence["envelope"] is not None
                assert item.evidence["model_spec"]["weights_mib"] == LOCK.model_spec(profile_key).weights_mib


def test_slots_shrink_before_context_and_never_change_the_per_slot_context():
    envelope = fake_envelope(ROOT, "tight_t4")
    student = profile_capacity(envelope, LOCK, "base4b", shape="wide", help_text=ENVELOPES["help"])
    assert student.fits and student.plan.agent_slots == 1 and student.plan.per_slot_context == 16384
    assert any("shrank to 1 agent slots" in reason for decision in student.evidence["decisions"]
               for reason in decision["reasons"])
    roomy = profile_capacity(fake_envelope(ROOT, "l4"), LOCK, "base4b", shape="wide", help_text=ENVELOPES["help"]).plan
    smaller = roomy.shrink()
    assert smaller.per_slot_context == roomy.per_slot_context and smaller.total_slots == roomy.total_slots - 1
    assert smaller.total_context == smaller.per_slot_context * smaller.total_slots
    record = student.as_dict()
    assert record["total_context_rule"] == "total_context = per_slot_context * total_slots"


def test_a_shape_beyond_the_model_positions_is_did_not_fit_never_shortened():
    document = copy.deepcopy(dict(LOCK.document))
    document["models"]["student_hf"]["config"]["max_position_embeddings"] = 20000
    lock = Lock(document, LOCK.file_sha256)
    tall = profile_capacity(fake_envelope(ROOT, "l4"), lock, "base4b", shape="tall", help_text=ENVELOPES["help"])
    assert not tall.fits and tall.plan is None and "20000 positions" in tall.evidence["reason"]
    assert tall.as_dict()["per_slot_context"] == 32768  # recorded at the required context, never lowered
    assert profile_capacity(fake_envelope(ROOT, "l4"), lock, "base4b", shape="wide", help_text=ENVELOPES["help"]).fits


def test_every_model_purpose_is_leased_through_one_admission_path():
    with small_runtime() as runtime:
        for purpose in MODEL_PURPOSES:  # one episode's calls; under pinned affinity its slot stays pinned to it
            with runtime.leased("episode-1", purpose) as lease:
                assert lease.slot_id in (0, 1)
        runtime.scheduler.slots.end_owner("episode-1")
        with pytest.raises(ValueError, match="not declared"):
            with runtime.leased("owner", "web_search"):
                pass
        stats = runtime.stats()
    calls = stats["model_calls_by_purpose"]
    assert sum(calls.values()) == len(MODEL_PURPOSES)
    assert calls["agent"] == 2  # the agent call and the teacher call both hold an agent slot
    assert stats["whetstone_calls_by_purpose"] == {TEACHER: 1} and stats["stage"] == "control"
    assert stats["slots"]["leases"] >= len(MODEL_PURPOSES)


def test_teacher_clients_hold_a_slot_and_pass_its_id():
    class Inner:
        def __init__(self):
            self.options = []

        def complete(self, messages, tools=(), **options):
            self.options.append(options)
            return "ok"

    inner = Inner()
    with small_runtime() as runtime:
        client = runtime.client(inner, "episode-1", purpose=TEACHER)
        assert client.complete([{"role": "user", "content": "x"}]) == "ok"
        agent = runtime.client(inner, "episode-1", purpose=Purpose.AGENT)
        agent.complete([{"role": "user", "content": "y"}], [])
        stats = runtime.stats()
    assert inner.options[0]["id_slot"] in (0, 1) and stats["whetstone_calls_by_purpose"] == {TEACHER: 1}


def test_pools_never_nest_and_cpu_work_uses_the_one_shared_pool():
    with small_runtime() as runtime:
        assert runtime.submit_cpu(sum, [1, 2, 3]).result() == 6
        nested = runtime.submit_cpu(runtime.submit_cpu, sum, [1])
        with pytest.raises(NestedPoolError):
            nested.result()
        assert runtime.submit_io(len, "abc").result() == 3


def test_drive_copies_run_on_the_io_pool_and_never_block_a_model_ready_worker(tmp_path, monkeypatch):
    import plumbline.runner

    release, started = threading.Event(), threading.Event()
    original = plumbline.runner.copy_verified

    def slow_copy(source, destination):
        started.set()
        release.wait(10)
        return original(source, destination)

    monkeypatch.setattr(plumbline.runner, "copy_verified", slow_copy)
    source = tmp_path / "record.json"
    source.write_text("{}")
    with small_runtime() as runtime:
        future = runtime.drive_copy(source, tmp_path / "drive" / "record.json")
        assert started.wait(5) and not future.done()
        with runtime.leased("episode", Purpose.AGENT) as lease:  # the model-ready worker proceeds immediately
            assert lease.slot_id in (0, 1)
        release.set()
        assert future.result(10)["sha256"]
    assert (tmp_path / "drive" / "record.json").read_text() == "{}"


def test_the_runtime_record_has_no_stage_and_a_scored_runtime_needs_the_frozen_record():
    plan = plan_capacity(fake_envelope(ROOT, "t4"), LOCK.model_spec("base4b"), shape="wide").plan
    control = WhetstoneRuntime.from_capacity(plan, cpu_executor=lambda: ThreadPoolExecutor(1))
    autotune = WhetstoneRuntime.from_capacity(plan, stage="autotune", cpu_executor=lambda: ThreadPoolExecutor(1))
    try:
        assert control.record() == autotune.record() and "stage" not in control.record()
        assert control.record()["whetstone_purposes"] == {TEACHER: "agent_slot_lease_via_plumbline_admission"}
    finally:
        control.close()
        autotune.close()
    with pytest.raises(FrozenShapeViolation, match="needs the frozen record"):
        WhetstoneRuntime.from_capacity(plan, stage="scored", cpu_executor=lambda: ThreadPoolExecutor(1))
    with pytest.raises(ValueError, match="stage"):
        WhetstoneRuntime(plan.scheduler_plan(), stage="training")


# The bounded unscored per-profile autotune


@pytest.fixture(scope="module")
def tuned(tmp_path_factory):
    from whetstone.eval.baselines import cpu_broker_factory
    from whetstone.eval.tuning import (
        evaluate_profile,
        freeze_profile,
        profile_factories,
        profile_identity,
        tune_profile,
    )
    from whetstone.holdouts import load_gate, load_holdout

    root = tmp_path_factory.mktemp("whetstone-autotune")
    envelope = fake_envelope(ROOT, "t4")
    budget = ResourceBudget.from_envelope(envelope)
    base = plan_capacity(envelope, LOCK.model_spec("base4b"), shape="wide", budget=budget).plan
    holdout, gate = load_holdout(), load_gate()

    def runtime_factory(plan, directory):
        return WhetstoneRuntime.from_capacity(plan, stage="autotune", cpu_executor=lambda: ThreadPoolExecutor(1),
                                              sampler_path=Path(directory) / "resource_samples.jsonl",
                                              sampler_interval=0.05)

    factories = profile_factories(
        "base4b", suite=suite(), lock=LOCK, workload=WORKLOAD, generation_max_tokens=512, evidence_class="cpu_control",
        runtime_factory=runtime_factory, code={"identity": "whetstone-runtime-tests"},
        broker_factory=lambda runtime, plan: cpu_broker_factory("base4b-grammar", ROOT, suite=suite(), max_tokens=512,
                                                                runtime=runtime))
    restarts = []

    def restart(plan):
        restarts.append(plan.sha256())
        return {"ok": False, "reason": "fake OOM"} if plan.batch_size != base.batch_size else {"ok": True}

    evaluate = evaluate_profile("base4b", suite=suite(), run_root=root / "autotune", workload=WORKLOAD,
                                factories=factories)
    result = tune_profile("base4b", base, envelope, budget, evaluate, restart=restart, max_candidates=3,
                          log=lambda message: None)
    identity = profile_identity("base4b", suite=suite(), holdout=holdout, gate=gate, lock=LOCK,
                                hardware_key=envelope.hardware_key(), build="b5401", workload=WORKLOAD,
                                packages={"identity": "whetstone-runtime-tests"})
    recorder = runtime_factory(result.selected, root / "record")
    try:
        runtime_record = recorder.record(result.selected)
    finally:
        recorder.close()
    frozen = freeze_profile(result, runtime_record=runtime_record, identity=identity, llama_cpp=None)
    return root, envelope, budget, base, result, frozen, identity, factories, runtime_factory


def test_the_profile_autotune_is_bounded_unscored_and_keeps_every_candidate(tuned):
    from whetstone.eval.tuning import profile_autotune_record

    root, envelope, budget, base, result, frozen, identity, factories, runtime_factory = tuned
    measurements = result.measurements
    assert len(measurements) <= 3 and measurements[0].dimension == "base" and measurements[0].eligible
    assert measurements[0].units == 2 and measurements[0].correct == 2 and measurements[0].replay_clean
    assert all(item.correct <= item.completed for item in measurements)
    assert result.selected.per_slot_context == base.per_slot_context
    record = profile_autotune_record(frozen, "base4b", capacity={"total_context": base.total_context}, resumed=False)
    assert record["scored"] is False and record["profile"] == "base4b" and record["autotune_cohort"] == "base4b-grammar"
    assert record["cohorts_sharing_shape"] == ["base4b-grammar", "base4b-nogrammar"]
    assert {"model_profile", "teacher_slot_policy", "per_slot_context"} <= set(record["fixed"])
    assert record["selection_rule"]["metric"].startswith("completed correct")
    assert (root / "autotune" / "candidate-00" / "experiment.json").is_file()
    assert frozen.model["profile"] == "qwen3-4b-instruct-2507" and frozen.data["holdout_file_sha256"]


def test_the_frozen_profile_shape_guards_scored_runtimes_and_refuses_other_profiles_or_policies(tuned):
    from whetstone.eval.tuning import require_profile_frozen, tune_profile

    root, envelope, budget, base, result, frozen, identity, factories, runtime_factory = tuned
    selected = result.selected
    require_profile_frozen(frozen, selected, "base4b", LOCK, policy="pinned")
    with pytest.raises(FrozenShapeViolation, match="another model identity"):
        require_profile_frozen(frozen, selected, "base8b", LOCK, policy="pinned")
    with pytest.raises(FrozenShapeViolation, match="never mixed"):
        require_profile_frozen(frozen, selected, "base4b", LOCK, policy="work_conserving")
    with pytest.raises(FrozenShapeViolation):
        require_profile_frozen(frozen, replace(selected, prefetch_depth=selected.prefetch_depth + 1), "base4b", LOCK,
                               policy="pinned")
    scored = WhetstoneRuntime.from_capacity(selected, stage="scored", frozen=frozen,
                                            cpu_executor=lambda: ThreadPoolExecutor(1))
    scored.close()
    with pytest.raises(FrozenShapeViolation, match="frozen runtime record"):
        WhetstoneRuntime.from_capacity(selected, stage="scored", frozen=frozen, prefetch_depth=7,
                                       cpu_executor=lambda: ThreadPoolExecutor(1))
    with pytest.raises(FrozenShapeViolation, match="not the frozen plan"):
        WhetstoneRuntime.from_capacity(replace(selected, batch_size=selected.batch_size * 2), stage="scored",
                                       frozen=frozen, cpu_executor=lambda: ThreadPoolExecutor(1))
    with pytest.raises(FrozenShapeViolation, match="belongs to"):
        tune_profile("base8b", base, envelope, budget, lambda *args: None)


def test_frozen_profile_records_are_reused_only_after_a_measured_confirmation(tuned, tmp_path):
    from whetstone.eval.tuning import confirm_frozen, evaluate_profile, reusable

    root, envelope, budget, base, result, frozen, identity, factories, runtime_factory = tuned
    common = {key: identity[key] for key in ("hardware_key", "build", "model", "workload", "packages", "data")}
    assert reusable(frozen, plan=base, **common) and reusable(frozen, plan=result.selected, **common)
    assert not reusable(frozen, plan=base, **{**common, "data": {**common["data"], "holdout_file_sha256": "0" * 64}})
    assert not reusable(frozen, plan=replace(base, affinity="work_conserving"), **common)
    confirm = evaluate_profile("base4b", suite=suite(), run_root=tmp_path / "confirm",
                               workload={**WORKLOAD, "modes": ["react"]}, factories=factories)
    confirmation = confirm_frozen(frozen, confirm, result.selected)
    assert confirmation["confirmed"] and confirmation["measurement"]["units"] == 1


def test_pinned_and_work_conserving_evidence_never_join():
    from whetstone.eval.tuning import join_policy_records

    pinned = {"policy": "pinned", "segment": 0, "shape_sha256": "a"}
    with pytest.raises(PolicyMixError, match="across policies"):
        join_policy_records(pinned, {**pinned, "policy": "work_conserving"})
