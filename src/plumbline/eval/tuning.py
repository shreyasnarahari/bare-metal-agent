"""Bounded, unscored autotune over Plumbline episodes, then one complete frozen record for scored phases.

**Autotune (unscored).** Starting from the fitted plan that is already serving,
Waypoint's ``run_autotune`` performs a capped coordinate grid over the declared
dimensions (``plumbline_dimensions``: batch/ubatch, llama.cpp threads, slots at
the unchanged per-slot context, episode workers, prefetch depth, shared CPU
workers, I/O threads; every alternative inside the measured RAM/vCPU envelope).
Each candidate runs the same representative episodes (store tasks of every
shape, through the declared modes) as a fresh, unscored Plumbline run under its
own ``PlumblineRuntime`` (``evaluate_plumbline_candidate``) and is measured by
**completed, correct (state-oracle passed), replay-clean episodes per minute of
whole-candidate wall time**, then by shorter wall time. A candidate is eligible
only if every episode committed with an agent outcome, none ended on
infrastructure (or unsupported/did-not-fit), and the queue replay is clean;
completed episodes are never counted as correct ones. A restart that fails is a
``did_not_fit`` candidate with its reason. Every candidate, the fixed and untuned
dimensions with reasons, and the restart evidence are kept.

**Fixed dimensions.** The clean own-suite baseline makes no user-simulator or
judge call, so the user/judge slot policy is fixed (shared agent slots, no
reservation); node workers follow the episode-worker rule
(``WaypointRuntime``'s default); prepared bytes are fixed by the measured RAM
budget; per-slot context, KV/flash rung, model, and affinity are fixed by the
capacity probe and the declared policy.

**Freeze.** ``freeze_plumbline`` records the complete scored configuration:
Waypoint's ``FrozenShape`` (plan, serving with ``total_context =
per_slot_context * total_slots``, scheduler), the ``PlumblineRuntime`` record
(purpose limits, aging, prefetch depth and bytes, node workers), the model,
GGUF, tokenizer/template, llama.cpp capabilities, package and data identity,
initial cache state, and the representative workload. Its ``sha256`` (which
excludes the selection evidence) goes into the scored experiment manifest; the
``guard`` (Waypoint's ``ScoredShapeGuard``) refuses any other shape, and a
forced resource change opens a new, incompatible segment.

**Reuse.** A frozen record is cached by hardware key, build, model, workload,
and configuration hash (``cache_key``). On resume it is reused only after a
short measured confirmation (``confirm_frozen``: one representative episode
must complete without infrastructure and replay), never blindly. ``pinned`` and
``work_conserving`` are tuned, frozen, and reported separately;
``join_policy_records`` refuses to combine them.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from waypoint.eval.tuning import (
    DEFAULT_MIN_GAIN,
    AutotuneResult,
    CandidateMeasurement,
    FrozenShape,
    FrozenShapeViolation,
    ScoredShapeGuard,
    autotune_dimensions,
    freeze,
    join_policy_records,
    run_autotune,
)
from waypoint.types import Shape

TUNING_VERSION = 1
DEFAULT_MAX_CANDIDATES = 4
SELECTION_METRIC = "completed correct (state-oracle passed) replay-clean episodes per minute of whole-candidate wall time"
AGENT_STATUSES = ("passed", "failed", "setup_failure")
UNTUNED = (
    "user_simulator/judge slot policy (no such calls in the clean own-suite baseline; shared agent slots, no reservation)",
    "node workers (follow the episode-worker rule; WaypointRuntime default)",
    "prepared-byte ceiling (fixed by the measured RAM budget: RAM ceiling / 8, at most 256 MiB)",
    "per-slot context, KV/flash rung, model, tokenizer/template, llama.cpp build, affinity (fixed by capacity and policy)",
)


def plumbline_dimensions(plan: Any, envelope: Any, budget: Any) -> tuple[list[Any], dict[str, Any]]:
    """The declared grid for ``plan`` (Waypoint's, compactor slots removed) and every fixed field with its reason."""
    dims, fixed = autotune_dimensions(plan, envelope, budget)
    fixed = dict(fixed)
    fixed["user_judge_slot_policy"] = {"value": "shared agent slots, no reservation",
                                       "reason": "the clean own-suite baseline makes no user-simulator or judge call"}
    fixed["node_workers"] = {"value": "episode workers", "reason": "WaypointRuntime default; tuned with episode_workers"}
    fixed["prepared_bytes"] = {"value": "ram_ceiling/8 capped at 256 MiB",
                               "reason": "fixed by the measured RAM budget (PlumblineRuntime.from_capacity)"}
    return dims, fixed


def autotune_workload(suite: Any, *, per_shape: int = 1, modes: Sequence[str] | None = None) -> dict[str, Any]:
    """Representative unscored episodes: the first ``per_shape`` store tasks of each shape, through ``modes``."""
    from ..grid import PLUMBLINE_MODES

    tasks: list[str] = []
    for shape in Shape:
        tasks += [task.task_id for task in suite.tasks if task.shape == shape.value and task.environment == "store"][:per_shape]
    chosen = tuple(modes or PLUMBLINE_MODES)
    if not tasks:
        raise ValueError("the autotune workload needs store tasks eligible in every declared mode; the suite has none")
    by_id = suite.by_id()
    blocked = [(task_id, mode) for task_id in tasks for mode in chosen if not by_id[task_id].eligible(mode)]
    if blocked:
        raise ValueError(f"the autotune workload must be eligible in every declared mode; not {blocked[:3]}")
    return {"task_ids": tasks, "modes": list(chosen), "per_shape": per_shape, "episodes": len(tasks) * len(chosen)}


def measure_run(statuses: Sequence[str], *, units: int, wall_s: float, replay_ok: bool, index: int, plan_sha256: str,
                dimension: str = "base", value: Any = None, retried: int = 0, slot_stats: Mapping[str, Any] | None = None,
                utilization: Mapping[str, Any] | None = None, problems: Sequence[str] = ()) -> CandidateMeasurement:
    """Waypoint's ``CandidateMeasurement`` from committed Plumbline statuses (correct = oracle passed and replayed)."""
    completed = sum(1 for status in statuses if status in AGENT_STATUSES)
    correct = sum(1 for status in statuses if status == "passed") if replay_ok else 0
    infrastructure = len(statuses) - completed
    notes = list(problems)
    if len(statuses) < units:
        notes.append(f"{units - len(statuses)} episode(s) produced no committed result")
    if infrastructure:
        notes.append(f"{infrastructure} episode(s) ended on infrastructure, unsupported, or did_not_fit")
    if not replay_ok:
        notes.append("the queue replay was not clean")
    if retried:
        notes.append(f"{retried} infrastructure attempt(s) were retried (diagnostic; final outcomes decide eligibility)")
    minutes = wall_s / 60 if wall_s > 0 else None
    return CandidateMeasurement(
        index=index, plan_sha256=plan_sha256, dimension=dimension, value=value, fits=True, units=units,
        completed=completed, correct=correct, infrastructure=infrastructure, replay_clean=replay_ok,
        wall_s=round(wall_s, 3), correct_per_minute=correct / minutes if minutes else None,
        completed_per_minute=completed / minutes if minutes else None,
        slot_stats=dict(slot_stats) if slot_stats else None, utilization=dict(utilization) if utilization else None,
        problems=tuple(notes),
    )


def evaluate_plumbline_candidate(plan: Any, index: int, dimension: str, value: Any, *, suite: Any, run_root: str | Path,
                                 workload: Mapping[str, Any], experiment_for: Callable[[Any, Any], Any],
                                 manifests_for: Callable[[Any, Path], Mapping[str, Any]],
                                 broker_factory: Callable[[Any, Any], Callable[[Any], Any]],
                                 runtime_factory: Callable[[Any, Path], Any], backend: Any = None,
                                 phase: str = "autotune", secrets: Sequence[str] = (),
                                 run_id: str | None = None) -> CandidateMeasurement:
    """Run the unscored workload as a fresh Plumbline run on ``plan`` (its own runtime) and measure it.

    ``experiment_for(config, plan)`` builds the candidate's experiment manifest, ``manifests_for(plan, directory)``
    its per-mode Waypoint run manifests, ``broker_factory(runtime, plan)`` its ``broker_for(spec)``, and
    ``runtime_factory(plan, directory)`` its ``PlumblineRuntime``. Records are kept under ``candidate-NN``."""
    from ..grid import RunConfig, TrialSpec
    from ..replay import replay_queue
    from ..runner import Checkpointer, EpisodeRunner, RunnerInterrupted, prepare_run

    directory = Path(run_root) / f"candidate-{index:02d}"
    run_id = run_id or f"pl2-autotune-c{index:02d}-{plan.sha256()[:10]}"
    if directory.exists() and any(directory.iterdir()):
        # A resumed candidate would be "measured" at almost no wall time: candidates always start fresh.
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"refused: {directory.name} already holds a run; use a fresh run_root",))
    problems: list[str] = []
    statuses: list[str] = []
    retried = 0
    try:
        config = RunConfig(run_id, tuple(workload["task_ids"]), TrialSpec(1), block_size=int(plan.episode_workers),
                           modes=tuple(workload["modes"]))
        runtime = runtime_factory(plan, directory)
        with runtime:
            runtime.set_phase(phase)
            started = time.monotonic()
            opened = prepare_run(directory, config, experiment_for(config, plan), suite, secrets=secrets)
            checkpointer = Checkpointer(directory, opened.queue, submit=runtime.submit_io)
            with EpisodeRunner(opened, suite, mode_manifests=manifests_for(plan, directory),
                               broker_for=broker_factory(runtime, plan), runtime=runtime, backend=backend,
                               checkpointer=checkpointer) as runner:
                try:
                    report = runner.run()
                    retried = len(report.retried)
                except RunnerInterrupted as exc:
                    problems.append(str(exc))
                wall = time.monotonic() - started
                runtime.set_phase("drain")
                checkpointer.drain()
                statuses = [row["status"] for row in opened.queue.committed()]
                units = len(opened.grid.episodes)
            slot_stats = runtime.scheduler.slots.stats()
        utilization = runtime.utilization(phases=(phase,), warmup_s=0.0)
        replay = replay_queue(directory, suite)
    except Exception as exc:  # a crashed candidate is ineligible, never silently dropped
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"crashed: {type(exc).__name__}: {str(exc)[:500]}",))
    return measure_run(statuses, units=units, wall_s=wall, replay_ok=replay.ok, index=index, plan_sha256=plan.sha256(),
                       dimension=dimension, value=value, retried=retried, slot_stats=slot_stats,
                       utilization=utilization, problems=problems)


def run_plumbline_autotune(base: Any, dimensions: Sequence[Any], evaluate: Callable[..., CandidateMeasurement], *,
                           restart: Callable[[Any], Mapping[str, Any]] | None = None, fixed: Mapping[str, Any] | None = None,
                           max_candidates: int = DEFAULT_MAX_CANDIDATES, min_gain: float = DEFAULT_MIN_GAIN,
                           log: Callable[[str], None] = print) -> AutotuneResult:
    """Waypoint's bounded coordinate descent with Plumbline's evaluator (the server ends in the winner's shape)."""
    return run_autotune(base, dimensions, evaluate, restart=restart, fixed=fixed, max_candidates=max_candidates,
                        min_gain=min_gain, log=log)


def cache_key(*, hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any],
              workload: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    """The frozen record's cache identity: hardware, build, model, workload, and configuration (packages, data,
    policy, shape, per-slot context). The fitted plan's own hash is not part of it: a reused shape must restart and
    pass ``confirm_frozen`` on this session's server, which is the measured check."""
    return canonical_hash({"hardware": dict(hardware_key), "build": build, "model": dict(model),
                           "workload": dict(workload), "config": dict(config)})


IDENTITY_FIELDS = ("version", "policy", "shape", "runtime", "model", "llama_cpp", "packages", "data",
                   "initial_cache_state", "workload", "cache_key")


@dataclass(frozen=True)
class PlumblineFrozen:
    """The complete frozen scored configuration for one GPU, shape, and affinity policy (module docstring)."""

    policy: str
    shape: Mapping[str, Any]
    runtime: Mapping[str, Any]
    model: Mapping[str, Any]
    llama_cpp: Mapping[str, Any] | None
    packages: Mapping[str, Any]
    data: Mapping[str, Any]
    initial_cache_state: str
    workload: Mapping[str, Any]
    cache_key: str
    selection: Mapping[str, Any] = field(default_factory=dict)
    confirmation: Mapping[str, Any] | None = None
    version: int = TUNING_VERSION

    def __post_init__(self) -> None:
        frozen = self.frozen_shape
        if frozen.policy != self.policy:
            raise FrozenShapeViolation("the frozen record's policy differs from its shape's policy")
        serving = frozen.serving
        if serving.get("total_context") != serving.get("per_slot_context", 0) * serving.get("total_slots", 0):
            raise ValueError("total_context must equal per_slot_context * total_slots")
        if self.initial_cache_state not in ("cold", "warm"):
            raise ValueError("initial_cache_state is cold or warm")

    @property
    def frozen_shape(self) -> FrozenShape:
        return FrozenShape.from_dict(dict(self.shape))

    @property
    def plan_sha256(self) -> str:
        return self.frozen_shape.plan_sha256

    def identity(self) -> dict[str, Any]:
        value = self.as_dict(include_hash=False)
        return {name: value[name] for name in IDENTITY_FIELDS}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.identity())

    def guard(self) -> ScoredShapeGuard:
        return ScoredShapeGuard(self.frozen_shape)

    def require(self, plan: Any) -> None:
        """Refuse any scored plan other than the frozen one (``FrozenShapeViolation``)."""
        self.guard().require(plan)

    def scheduler_identity(self) -> dict[str, Any]:
        """What a scored experiment manifest pins as its scheduler: the frozen hash and the complete runtime record."""
        return {"frozen_sha256": self.sha256, "shape_sha256": self.frozen_shape.sha256, "plan_sha256": self.plan_sha256,
                "policy": self.policy, "runtime": dict(self.runtime), "initial_cache_state": self.initial_cache_state}

    def with_confirmation(self, confirmation: Mapping[str, Any]) -> PlumblineFrozen:
        return replace(self, confirmation=dict(confirmation))

    def as_dict(self, include_hash: bool = True) -> dict[str, Any]:
        value = asdict(self)
        value["shape"] = dict(self.shape)
        if include_hash:
            value["sha256"] = canonical_hash({name: value[name] for name in IDENTITY_FIELDS})
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PlumblineFrozen:
        names = set(cls.__dataclass_fields__)
        frozen = cls(**{key: item for key, item in value.items() if key in names})
        if "sha256" in value and value["sha256"] != frozen.sha256:
            raise FrozenShapeViolation("the frozen record does not match its hash")
        return frozen


def freeze_plumbline(result: AutotuneResult, *, runtime_record: Mapping[str, Any], hardware_key: Mapping[str, Any],
                     build: str | None, model: Mapping[str, Any], llama_cpp: Mapping[str, Any] | None,
                     packages: Mapping[str, Any], data: Mapping[str, Any], workload: Mapping[str, Any],
                     initial_cache_state: str = "cold") -> PlumblineFrozen:
    """Freeze the autotune winner with everything scored phases must hold constant (module docstring)."""
    from waypoint.runtime import scheduler_record, serving_record

    shape = freeze(result, serving=serving_record(result.selected), scheduler=scheduler_record(result.selected),
                   hardware_key=hardware_key, build=build, model=model)
    key = cache_key(hardware_key=hardware_key, build=build, model=model, workload=workload,
                    config=_cache_config(packages, data, result.base))
    selection = {**result.as_dict(), "selection_metric": SELECTION_METRIC, "untuned": list(UNTUNED), "scored": False}
    return PlumblineFrozen(shape.policy, shape.as_dict(), dict(runtime_record), dict(model),
                           dict(llama_cpp) if llama_cpp is not None else None, dict(packages), dict(data),
                           initial_cache_state, dict(workload), key, selection)


def _cache_config(packages: Mapping[str, Any], data: Mapping[str, Any], plan: Any) -> dict[str, Any]:
    return {"packages": dict(packages), "data": dict(data), "policy": plan.affinity, "shape": plan.shape,
            "per_slot_context": plan.per_slot_context}


def reusable(frozen: PlumblineFrozen, *, hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any],
             workload: Mapping[str, Any], packages: Mapping[str, Any], data: Mapping[str, Any], plan: Any) -> bool:
    """Whether a cached frozen record matches this session's hardware, build, model, workload, and configuration
    (``plan``: this session's fitted or frozen plan, which fixes the policy, shape, and per-slot context)."""
    key = cache_key(hardware_key=hardware_key, build=build, model=model, workload=workload,
                    config=_cache_config(packages, data, plan))
    return key == frozen.cache_key and frozen.policy == plan.affinity


def confirm_frozen(frozen: PlumblineFrozen, evaluate: Callable[..., CandidateMeasurement], plan: Any) -> dict[str, Any]:
    """A short measured confirmation before reuse: the frozen plan's confirmation run must complete without
    infrastructure and replay (correctness is recorded, not required). Raises ``FrozenShapeViolation`` otherwise."""
    frozen.require(plan)
    measurement = evaluate(plan, 0, "confirmation", None)
    confirmed = (measurement.fits and measurement.replay_clean and measurement.infrastructure == 0
                 and measurement.completed == measurement.units and measurement.units > 0)
    result = {"confirmed": confirmed, "measurement": measurement.as_dict(), "frozen_sha256": frozen.sha256}
    if not confirmed:
        raise FrozenShapeViolation(f"the cached frozen shape did not confirm: {list(measurement.problems)}; "
                                   "run a new labeled autotune instead of reusing it")
    return result


def autotune_record(frozen: PlumblineFrozen, *, capacity: Mapping[str, Any] | None, resumed: bool) -> dict[str, Any]:
    """The complete bounded grid's evidence for one GPU/shape/policy (unscored; nothing here is a result)."""
    measurements = list(frozen.selection.get("measurements") or [])
    return {"version": TUNING_VERSION, "status": "complete", "scored": False, "policy": frozen.policy,
            "frozen_sha256": frozen.sha256, "plan_sha256": frozen.plan_sha256, "serving": dict(frozen.frozen_shape.serving),
            "runtime": dict(frozen.runtime), "workload": dict(frozen.workload), "candidates": measurements,
            "did_not_fit": [item for item in measurements if not item.get("fits", True)],
            "ineligible": [item for item in measurements if item.get("fits", True) and not item.get("eligible")],
            "fixed": dict(frozen.selection.get("fixed") or {}), "untuned": list(UNTUNED),
            "selection_rule": {"metric": SELECTION_METRIC, "ties": "keep the incumbent (the fitted plan first)",
                               "eligible": "every episode committed with an agent outcome, none infrastructure, queue "
                                           "replay clean"},
            "capacity": dict(capacity) if capacity is not None else None, "resumed": resumed,
            "confirmation": dict(frozen.confirmation) if frozen.confirmation is not None else None}


__all__ = [
    "AGENT_STATUSES",
    "DEFAULT_MAX_CANDIDATES",
    "PlumblineFrozen",
    "SELECTION_METRIC",
    "TUNING_VERSION",
    "UNTUNED",
    "autotune_record",
    "autotune_workload",
    "cache_key",
    "confirm_frozen",
    "evaluate_plumbline_candidate",
    "freeze_plumbline",
    "join_policy_records",
    "measure_run",
    "plumbline_dimensions",
    "reusable",
    "run_plumbline_autotune",
]
