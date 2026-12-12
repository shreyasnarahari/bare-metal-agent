"""Bounded unscored autotune and one frozen shape per profile, GPU, shape, and affinity policy.

Each profile (base-4B student, base-8B teacher) runs on its own llama-server, so each gets its own measured fit, its
own bounded unscored autotune, and its own frozen record; the cohorts of one profile (grammar on/off, and for the
teacher thinking) share that profile's frozen shape. Every mechanism is Plumbline's:

- ``profile_dimensions`` is ``plumbline_dimensions`` (batch/ubatch, llama.cpp threads, slots at the unchanged
  per-slot context, episode workers, prefetch depth, shared CPU workers, I/O threads inside the measured envelope),
  with every fixed and untuned field and its reason kept.
- ``profile_factories`` builds the four callables ``evaluate_plumbline_candidate`` needs from Whetstone primitives:
  the candidate experiment (the profile's representative grammar-on cohort, ``evidence_class`` as declared), its mode
  manifests, the cohort broker (or the CPU stand-in), and a fresh ``WhetstoneRuntime`` (``stage="autotune"``) per
  candidate. Candidates are ranked by completed, correct (state-oracle passed), replay-clean episodes per minute of
  whole-candidate wall time; a restart that fails is ``did_not_fit`` and stays in the record.
- ``freeze_profile`` is ``freeze_plumbline`` with the profile's Plumbline model identity, Whetstone's code identity,
  and a data identity that pins the suite, holdout, gate, and lock file hashes, so a changed holdout, gate, or lock
  can never reuse a frozen record. The runtime record is ``WhetstoneRuntime.record`` (a scored ``WhetstoneRuntime``
  refuses any other). ``require_profile_frozen`` refuses a frozen record of another profile or policy.
- ``profile_autotune_record`` is Plumbline's complete unscored grid record plus the profile and the cohorts that share
  the shape. Cached records are reused only after Plumbline's measured ``confirm_frozen``; ``pinned`` and
  ``work_conserving`` stay separate (``join_policy_records``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from plumbline.eval.tuning import (
    PlumblineFrozen,
    autotune_record,
    autotune_workload,
    confirm_frozen,
    freeze_plumbline,
    join_policy_records,
    plumbline_dimensions,
    reusable,
    run_plumbline_autotune,
)
from waypoint.eval.tuning import FrozenShapeViolation

from ..profiles import cohort, cohorts_for, profile

TUNING_VERSION = 1
AUTOTUNE_COHORT = {"base4b": "base4b-grammar", "base8b": "base8b-nothink-grammar"}


def autotune_cohort(profile_key: str) -> str:
    """The representative grammar-on cohort a profile's unscored autotune runs."""
    profile(profile_key)
    return AUTOTUNE_COHORT[profile_key]


def profile_dimensions(plan: Any, envelope: Any, budget: Any) -> tuple[list[Any], dict[str, Any]]:
    """Plumbline's declared grid and fixed fields for ``plan`` (one profile's fitted plan)."""
    dims, fixed = plumbline_dimensions(plan, envelope, budget)
    fixed = dict(fixed)
    fixed["model_profile"] = {"value": plan.profile, "reason": "each profile is fitted, tuned, and frozen separately"}
    fixed["teacher_slot_policy"] = {"value": "shared agent slots, no reservation",
                                    "reason": "M0 makes no teacher call; part 3 tunes its own rejection-sampling phase"}
    return dims, fixed


def profile_data_identity(suite: Any, holdout: Any, gate: Any, lock: Any) -> dict[str, Any]:
    return {"suite_sha256": suite.sha256, "index_file_sha256": suite.index_file_sha256,
            "holdout_file_sha256": holdout.file_sha256, "gate_file_sha256": gate.file_sha256,
            "lock_file_sha256": lock.file_sha256}


def profile_identity(profile_key: str, *, suite: Any, holdout: Any, gate: Any, lock: Any, hardware_key: Mapping[str, Any],
                     build: str | None, workload: Mapping[str, Any], packages: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """What a profile's frozen record is keyed and reused by (hardware, build, model, workload, packages, data)."""
    from ..manifest import code_identity
    from .baselines import plumbline_model

    return {"hardware_key": dict(hardware_key), "build": build, "model": plumbline_model(lock, profile_key),
            "workload": dict(workload), "packages": dict(packages) if packages is not None else code_identity(),
            "data": profile_data_identity(suite, holdout, gate, lock)}


def profile_factories(profile_key: str, *, suite: Any, lock: Any, workload: Mapping[str, Any], generation_max_tokens: int,
                      evidence_class: str, runtime_factory: Callable[[Any, Path], Any],
                      broker_factory: Callable[[Any, Any], Any],
                      llama_cpp: Mapping[str, Any] | None = None, code: Mapping[str, Any] | None = None,
                      mode_configs: Mapping[str, Any] | None = None, backend: Any = None) -> dict[str, Callable[..., Any]]:
    """``experiment_for``, ``manifests_for``, ``broker_factory``, ``runtime_factory`` for one profile's candidates."""
    from plumbline.eval.runner import build_mode_manifests
    from plumbline.grid import build_experiment
    from plumbline.manifest import security_identity
    from waypoint.runtime import scheduler_record, serving_record

    from ..manifest import code_identity
    from .baselines import plumbline_model

    item = cohort(autotune_cohort(profile_key))
    model = plumbline_model(lock, profile_key)
    generation = item.generation(max_tokens=generation_max_tokens)
    identity = dict(code) if code is not None else code_identity()
    waypoint_evidence = "live" if evidence_class == "live" else "cpu_scripted_control_plane"

    def experiment_for(config: Any, plan: Any) -> Any:
        return build_experiment(config, suite, model=model, llama_cpp=llama_cpp, generation=generation,
                                security=security_identity(backend), serving=serving_record(plan),
                                scheduler={**scheduler_record(plan), "phase": "autotune"}, code=identity,
                                evidence_class=evidence_class, local_root_slug=f"autotune/{config.run_id}")

    declared = dict(workload)

    def manifests_for(plan: Any, directory: Path, chosen: Mapping[str, Any] | None = None) -> Any:
        chosen = chosen or declared
        return build_mode_manifests(suite, run_id=f"ws1-at-{profile_key}-{plan.sha256()[:10]}",
                                    task_ids=chosen["task_ids"], repeats=1, model=model, generation=generation["agent"],
                                    serving=serving_record(plan), scheduler=scheduler_record(plan),
                                    evidence=waypoint_evidence, local_root=Path(directory), modes=chosen["modes"],
                                    llama_cpp=llama_cpp, backend=backend, max_tokens=generation_max_tokens,
                                    mode_configs=mode_configs)

    return {"experiment_for": experiment_for, "manifests_for": manifests_for, "broker_factory": broker_factory,
            "runtime_factory": runtime_factory, "cohort": item.cohort_id, "model": model, "workload": declared}


def evaluate_profile(profile_key: str, *, suite: Any, run_root: str | Path, workload: Mapping[str, Any],
                     factories: Mapping[str, Callable[..., Any]], backend: Any = None,
                     secrets: Sequence[str] = ()) -> Callable[..., Any]:
    """The candidate evaluator (Plumbline's ``evaluate_plumbline_candidate``) bound to one profile; ``workload`` may be
    smaller than the declared one (the reuse confirmation)."""
    from functools import partial

    from plumbline.eval.tuning import evaluate_plumbline_candidate

    def manifests_for(plan: Any, directory: Path) -> Any:
        return factories["manifests_for"](plan, directory, workload)

    def evaluate(plan: Any, index: int, dimension: str, value: Any) -> Any:
        return partial(evaluate_plumbline_candidate, suite=suite, run_root=run_root, workload=workload,
                       experiment_for=factories["experiment_for"], manifests_for=manifests_for,
                       broker_factory=factories["broker_factory"], runtime_factory=factories["runtime_factory"],
                       backend=backend, secrets=secrets,
                       run_id=f"ws1-at-{profile_key}-c{index:02d}-{plan.sha256()[:10]}")(plan, index, dimension, value)

    return evaluate


def tune_profile(profile_key: str, base: Any, envelope: Any, budget: Any, evaluate: Callable[..., Any], *,
                 restart: Callable[[Any], Mapping[str, Any]] | None = None, max_candidates: int = 4,
                 log: Callable[[str], None] = print) -> Any:
    """Plumbline's bounded coordinate descent over one profile's fitted plan (unscored)."""
    if base.profile != profile(profile_key).name:
        raise FrozenShapeViolation(f"the fitted plan belongs to {base.profile}, not {profile(profile_key).name}")
    dims, fixed = profile_dimensions(base, envelope, budget)
    return run_plumbline_autotune(base, dims, evaluate, restart=restart, fixed=fixed, max_candidates=max_candidates,
                                  log=log)


def freeze_profile(result: Any, *, runtime_record: Mapping[str, Any], identity: Mapping[str, Any],
                   llama_cpp: Mapping[str, Any] | None, initial_cache_state: str = "cold") -> PlumblineFrozen:
    """The profile's complete frozen scored configuration (module docstring)."""
    return freeze_plumbline(result, runtime_record=runtime_record, llama_cpp=llama_cpp,
                            initial_cache_state=initial_cache_state,
                            **{key: identity[key] for key in ("hardware_key", "build", "model", "workload", "packages",
                                                              "data")})


def require_profile_frozen(frozen: PlumblineFrozen, plan: Any, profile_key: str, lock: Any, *, policy: str) -> None:
    """Refuse a frozen record of another profile, model identity, or policy, or a plan other than the frozen one."""
    from .baselines import plumbline_model

    if dict(frozen.model) != plumbline_model(lock, profile_key):
        raise FrozenShapeViolation(f"the frozen record belongs to another model identity than {profile_key}")
    if frozen.policy != policy:
        raise FrozenShapeViolation(f"the frozen record is {frozen.policy}; this run is {policy} (never mixed)")
    frozen.require(plan)


def frozen_path(records: str | Path, profile_key: str, shape: str, policy: str) -> Path:
    return Path(records) / "autotune" / f"{profile_key}-{shape}-{policy}-frozen.json"


def profile_autotune_record(frozen: PlumblineFrozen, profile_key: str, *, capacity: Mapping[str, Any] | None,
                            resumed: bool) -> dict[str, Any]:
    """Plumbline's unscored grid record plus the profile and the cohorts sharing its frozen shape."""
    record = autotune_record(frozen, capacity=capacity, resumed=resumed)
    return {**record, "version": TUNING_VERSION, "profile": profile_key, "model_profile": profile(profile_key).name,
            "autotune_cohort": autotune_cohort(profile_key),
            "cohorts_sharing_shape": [item.cohort_id for item in cohorts_for(profile_key)],
            "interpretation": "unscored capacity and plumbing evidence; never accuracy or throughput results"}


__all__ = [
    "AUTOTUNE_COHORT",
    "PlumblineFrozen",
    "TUNING_VERSION",
    "autotune_cohort",
    "autotune_workload",
    "confirm_frozen",
    "evaluate_profile",
    "freeze_profile",
    "frozen_path",
    "join_policy_records",
    "profile_autotune_record",
    "profile_data_identity",
    "profile_dimensions",
    "profile_factories",
    "profile_identity",
    "require_profile_frozen",
    "reusable",
    "tune_profile",
]
