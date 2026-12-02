"""Two stages: bounded, unscored autotune selected by correct tasks per minute; then a frozen scored shape.

**Autotune.** Starting from the fitted plan (already running), coordinate
descent tries at most ``max_candidates`` declared alternatives (batch,
llama.cpp threads, slots at the same per-slot context, episode workers,
prefetch depth, CPU workers, I/O threads; Tidemark's ``declared_grid`` keeps
each inside the measured RAM/vCPU envelope). Each candidate runs the same
representative units as an unscored ReAct run and is ranked by **completed,
correct, replay-clean tasks per minute** of whole-candidate wall time, then by
shorter wall time. A candidate is eligible only if every unit produced a result,
none ended on infrastructure, and every journal replayed. Tidemark's
``run_grid`` optimizes completed units; this selector deliberately counts only
correct ones, so completion is never mistaken for correctness. A candidate must
beat the incumbent by ``min_gain``; ties keep the incumbent.

**Scored.** ``freeze`` records the selected model/KV/cache/slot/batch/thread/
worker/scheduler/affinity/prefetch configuration with every measurement; its
``sha256`` goes into the scored run manifest. ``ScoredShapeGuard.require``
refuses any other shape during a paired comparison, and ``segment_for`` opens a
new, incompatible segment when a failed fit forces a change. ``pinned`` (cache
measurement) and ``work_conserving`` (throughput) are tuned and frozen
separately; ``join_policy_records`` refuses to combine evidence across them.

**Planner concurrency (part 2).** After the ReAct shape is chosen, an
unscored pass tries ``planner_concurrency_dimension`` values (planner calls may
hold every agent slot, or one at a time) on the same frozen server shape. Each
candidate plans the same representative tasks under a ``WaypointRuntime`` with
``purpose_limits={"planner": value}`` and is ranked by semantic planner
outcomes per minute; it is eligible only if every planning finished without an
infrastructure outcome and every recorded planning replays. Ties keep the
default. ``freeze_planner`` writes a separate ``PlannerFrozen`` record that
names the base ``FrozenShape`` hash, so the ReAct frozen hash never changes and
no paired comparison can start before both are frozen.

**Graph execution (part 3).** On the frozen server shape and planner
concurrency, ``execution_dimension`` tries a bounded set of (node workers,
per-graph parallelism) pairs for one plan mode (``plan_solve`` is always one at
a time) on representative linear and fan-out tasks. Candidates are ranked by
correct, replay-clean tasks per minute; a candidate is eligible only when every
unit produced a result, none ended on infrastructure, and the run replays. Ties
keep the default. ``freeze_execution`` writes one ``ExecutionFrozen`` record
per scored mode naming the base shape and planner records, so every scored mode
runs with its own frozen, recorded graph controls.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from tidemark.eval.live import GRID_PRIORITY, GridDimension, apply_dimension, declared_grid, needs_restart
from tidemark.eval.serving import ShapeGuard
from tidemark.scheduler import AFFINITIES
from toolsmith.evaluation.models import canonical_hash

from ..types import INFRASTRUCTURE_ONLY, Outcome, Shape, UnitResult

DEFAULT_MAX_CANDIDATES = 6
DEFAULT_MIN_GAIN = 0.03
SELECTION_METRIC = "completed correct replay-clean tasks per minute of whole-candidate wall time"


class FrozenShapeViolation(RuntimeError):
    """A scored or paired run tried to use a resource shape other than the frozen one."""


class PolicyMixError(ValueError):
    """Evidence from the pinned and work-conserving policies (or from different segments) was combined."""


@dataclass(frozen=True)
class CandidateMeasurement:
    """One candidate on the unscored workload: the selection metric and its raw parts, plus diagnostics."""

    index: int
    plan_sha256: str
    dimension: str
    value: Any
    fits: bool
    units: int = 0
    completed: int = 0
    correct: int = 0
    infrastructure: int = 0
    replay_clean: bool = False
    wall_s: float | None = None
    correct_per_minute: float | None = None
    completed_per_minute: float | None = None
    slot_stats: dict[str, Any] | None = None
    utilization: dict[str, Any] | None = None
    restart: dict[str, Any] | None = None
    problems: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return (self.fits and self.replay_clean and self.infrastructure == 0 and self.completed == self.units
                and self.units > 0 and self.correct_per_minute is not None)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["value"] = list(self.value) if isinstance(self.value, tuple) else self.value
        value["problems"] = list(self.problems)
        value["eligible"] = self.eligible
        return value


def measure_candidate(results: Sequence[UnitResult], *, units: int, wall_s: float, replay_ok: bool, index: int,
                      plan_sha256: str, dimension: str = "base", value: Any = None,
                      slot_stats: Mapping[str, Any] | None = None,
                      utilization: Mapping[str, Any] | None = None) -> CandidateMeasurement:
    """The measurement for one candidate's unit results (latest attempt per unit) and whole-candidate wall time."""
    completed = [r for r in results if Outcome(r.outcome) not in INFRASTRUCTURE_ONLY]
    correct = sum(1 for r in completed if r.task_success is True and r.replay_verified)
    infrastructure = sum(1 for r in results if Outcome(r.outcome) in INFRASTRUCTURE_ONLY)
    problems = []
    if len(results) < units:
        problems.append(f"{units - len(results)} unit(s) produced no result")
    if infrastructure:
        problems.append(f"{infrastructure} unit(s) ended on infrastructure or were not run")
    if not replay_ok or not all(r.replay_verified for r in results):
        problems.append("a journal did not replay")
    minutes = wall_s / 60 if wall_s > 0 else None
    return CandidateMeasurement(
        index=index, plan_sha256=plan_sha256, dimension=dimension, value=value, fits=True, units=units,
        completed=len(completed), correct=correct, infrastructure=infrastructure,
        replay_clean=replay_ok and all(r.replay_verified for r in results), wall_s=round(wall_s, 3),
        correct_per_minute=correct / minutes if minutes else None,
        completed_per_minute=len(completed) / minutes if minutes else None,
        slot_stats=dict(slot_stats) if slot_stats else None, utilization=dict(utilization) if utilization else None,
        problems=tuple(problems),
    )


def not_fitted(index: int, plan_sha256: str, dimension: str, value: Any, reason: str,
               restart: Mapping[str, Any] | None = None) -> CandidateMeasurement:
    return CandidateMeasurement(index, plan_sha256, dimension, value, fits=False, restart=dict(restart or {}),
                                problems=(f"did_not_fit: {reason}",))


def better(candidate: CandidateMeasurement, incumbent: CandidateMeasurement | None, *,
           min_gain: float = DEFAULT_MIN_GAIN) -> bool:
    """Whether ``candidate`` replaces ``incumbent``: it is eligible and beats the incumbent's correct tasks/minute by
    ``min_gain``. Anything closer keeps the incumbent."""
    if not candidate.eligible:
        return False
    if incumbent is None or not incumbent.eligible:
        return True
    assert candidate.correct_per_minute is not None and incumbent.correct_per_minute is not None
    return candidate.correct_per_minute > incumbent.correct_per_minute * (1 + min_gain)


def rank(measurements: Sequence[CandidateMeasurement]) -> list[CandidateMeasurement]:
    """Eligible candidates, best first: correct tasks/minute, then shorter wall time, then plan hash."""
    eligible = [m for m in measurements if m.eligible]
    return sorted(eligible, key=lambda m: (-(m.correct_per_minute or 0.0), m.wall_s or float("inf"), m.plan_sha256))


@dataclass
class AutotuneResult:
    base: Any
    selected: Any
    selected_measurement: CandidateMeasurement
    measurements: list[CandidateMeasurement]
    dimensions: list[GridDimension]
    fixed: dict[str, Any]
    untuned: list[dict[str, Any]]
    max_candidates: int
    min_gain: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "base_plan": self.base.as_dict(), "base_plan_sha256": self.base.sha256(),
            "selected_plan": self.selected.as_dict(), "selected_plan_sha256": self.selected.sha256(),
            "selected_index": self.selected_measurement.index,
            "measurements": [m.as_dict() for m in self.measurements],
            "dimensions": [d.as_dict() for d in self.dimensions], "fixed": self.fixed, "untuned": self.untuned,
            "max_candidates": self.max_candidates,
            "selection_rule": {"metric": SELECTION_METRIC,
                               "eligible": "every unit has a result, none is infrastructure-only, every journal replays",
                               "min_gain": self.min_gain, "ties": "keep the incumbent (the fitted plan first)",
                               "search": "coordinate descent in priority order " + " > ".join(GRID_PRIORITY)},
        }


def run_autotune(base: Any, dimensions: Sequence[GridDimension],
                 evaluate: Callable[[Any, int, str, Any], CandidateMeasurement], *,
                 restart: Callable[[Any], Mapping[str, Any]] | None = None, fixed: Mapping[str, Any] | None = None,
                 max_candidates: int = DEFAULT_MAX_CANDIDATES, min_gain: float = DEFAULT_MIN_GAIN,
                 log: Callable[[str], None] = print) -> AutotuneResult:
    """Coordinate descent from ``base`` (already serving) with Waypoint's correct-task selector.

    ``evaluate(plan, index, dimension, value)`` runs the unscored workload with the server already in ``plan``'s
    shape. ``restart(plan)`` restarts the server in a new server shape and returns ``{"ok": bool, "reason": ...}``;
    a failed restart is a ``did_not_fit`` candidate. Duplicate plans do not use the budget. The server ends in the
    winner's shape.
    """
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1")
    order = {name: index for index, name in enumerate(GRID_PRIORITY)}
    dims = sorted(dimensions, key=lambda d: order.get(d.name, len(order)))
    best, running = base, base
    best_measurement = evaluate(base, 0, "base", None)
    measurements = [best_measurement]
    seen = {base.sha256()}
    untuned: list[dict[str, Any]] = []
    for dim in dims:
        for value in dim.values[1:]:
            candidate = apply_dimension(best, dim.name, value)
            if candidate.per_slot_context != base.per_slot_context:
                raise FrozenShapeViolation("an autotune candidate changed the per-slot context")
            if candidate.sha256() in seen:
                continue
            if len(measurements) >= max_candidates:
                untuned.append({"dimension": dim.name, "value": list(value) if isinstance(value, tuple) else value,
                                "reason": "candidate budget reached"})
                continue
            seen.add(candidate.sha256())
            index = len(measurements)
            restart_detail = None
            if needs_restart(running, candidate):
                if restart is None:
                    measurements.append(not_fitted(index, candidate.sha256(), dim.name, value, "restart unavailable"))
                    continue
                restart_detail = dict(restart(candidate))
                if not restart_detail.get("ok"):
                    running = None
                    measurements.append(not_fitted(index, candidate.sha256(), dim.name, value,
                                                   str(restart_detail.get("reason")), restart_detail))
                    log(f"autotune candidate {index} ({dim.name}={value}) did not fit: {restart_detail.get('reason')}")
                    continue
                running = candidate
            measurement = evaluate(candidate, index, dim.name, value)
            if restart_detail is not None:
                measurement = replace(measurement, restart=restart_detail)
            measurements.append(measurement)
            log(f"autotune candidate {index} ({dim.name}={value}): {measurement.correct}/{measurement.units} correct, "
                f"{measurement.correct_per_minute} correct/min, eligible={measurement.eligible}")
            if better(measurement, best_measurement, min_gain=min_gain):
                best, best_measurement = candidate, measurement
    if not best_measurement.eligible:
        raise RuntimeError(f"No autotune candidate completed the workload correctly: {[m.problems for m in measurements]}")
    if needs_restart(running, best):
        if restart is None:
            raise RuntimeError("the autotune winner needs a server restart, but no restart function was given")
        detail = dict(restart(best))
        if not detail.get("ok"):
            raise RuntimeError(f"the autotune winner no longer starts: {detail.get('reason')}")
    return AutotuneResult(base, best, best_measurement, measurements, list(dims), dict(fixed or {}), untuned,
                          max_candidates, min_gain)


def autotune_dimensions(plan: Any, envelope: Any, budget: Any, **options: Any) -> tuple[list[GridDimension], dict[str, Any]]:
    """Tidemark's declared grid for ``plan`` (every alternative inside the measured envelope), compactor slots removed:
    part 1 runs no compactor, so a dedicated-compactor alternative would waste a slot."""
    dims, fixed = declared_grid(plan, envelope, budget, **options)
    adjusted = []
    for dim in dims:
        if dim.name == "slots":
            values = tuple(dict.fromkeys(value for value in dim.values if int(value[1]) == 0))
            adjusted.append(replace(dim, values=values, note="agent slots at the same per-slot context (no compactor slot)"))
        else:
            adjusted.append(dim)
    fixed = {key: value for key, value in fixed.items() if key not in ("compactor_model", "torch_threads", "embedding_device")}
    fixed["compactor"] = {"value": "none", "reason": "part 1 runs no compactor or judge"}
    return adjusted, fixed


def autotune_task_ids(suite: Any, *, per_shape: int = 2, environment: str = "store") -> list[str]:
    """A representative unscored workload: the first ``per_shape`` tasks of each shape in one environment."""
    chosen = []
    for shape in Shape:
        chosen += [t.task_id for t in suite.tasks if t.shape is shape and t.environment.value == environment][:per_shape]
    return chosen


def evaluate_candidate(plan: Any, index: int, dimension: str, value: Any, *, suite: Any, task_ids: Sequence[str],
                       run_dir: str | Path, manifest_factory: Callable[[str, Any], Any],
                       runtime_factory: Callable[[Any, Path], Any], client_factory: Callable[..., Any],
                       backend: Any = None, phase: str = "autotune", secrets: Sequence[str] = ()) -> CandidateMeasurement:
    """Run the unscored workload on ``plan`` (a fresh runtime with its scheduler shape) and measure it.

    ``manifest_factory(run_id, plan)`` builds the candidate's run manifest; ``runtime_factory(plan, directory)``
    builds its ``WaypointRuntime`` (sampling into the candidate's directory). The candidate's records are kept.
    """
    from ..replay import replay_run
    from .react import RunInterrupted, run_react_baseline

    directory = Path(run_dir) / f"candidate-{index:02d}"
    manifest = manifest_factory(f"autotune-c{index:02d}-{plan.sha256()[:10]}", plan)
    runtime = runtime_factory(plan, directory)
    started = time.monotonic()
    replay_ok = False
    results: list[UnitResult] = []
    problems: list[str] = []
    try:
        with runtime:
            runtime.set_phase(phase)
            try:
                run = run_react_baseline(suite, manifest, run_dir=directory, client_factory=client_factory,
                                         runtime=runtime, backend=backend, secrets=secrets)
                results = run.results
            except RunInterrupted as exc:
                problems.append(str(exc))
            wall = time.monotonic() - started
            runtime.set_phase("drain")
            slot_stats = runtime.scheduler.slots.stats()
        utilization = runtime.utilization(phases=(phase,), warmup_s=0.0)
        if results:
            replay_ok = replay_run(directory, suite, raise_on_mismatch=False).ok
    except Exception as exc:  # a candidate that crashes is ineligible, never silently dropped
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"crashed: {type(exc).__name__}: {str(exc)[:500]}",))
    measurement = measure_candidate(results, units=len(manifest.task_ids) * manifest.repeats, wall_s=wall,
                                    replay_ok=replay_ok, index=index, plan_sha256=plan.sha256(), dimension=dimension,
                                    value=value, slot_stats=slot_stats, utilization=utilization)
    return replace(measurement, problems=(*measurement.problems, *problems)) if problems else measurement


@dataclass(frozen=True)
class FrozenShape:
    """The selected complete configuration for scored runs under one affinity policy."""

    policy: str
    plan: dict[str, Any]
    plan_sha256: str
    serving: dict[str, Any]
    scheduler: dict[str, Any]
    hardware_key: dict[str, Any]
    build: str | None
    model: dict[str, Any]
    selection: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy not in AFFINITIES:
            raise ValueError(f"policy must be one of {AFFINITIES}")
        if self.serving.get("total_context") != self.serving.get("per_slot_context", 0) * self.serving.get("total_slots", 0):
            raise ValueError("total_context must equal per_slot_context * total_slots")

    @property
    def sha256(self) -> str:
        return canonical_hash({"policy": self.policy, "plan_sha256": self.plan_sha256, "serving": self.serving,
                               "scheduler": self.scheduler, "hardware_key": self.hardware_key, "build": self.build,
                               "model": self.model})

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "sha256": self.sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> FrozenShape:
        data = {key: item for key, item in value.items() if key != "sha256"}
        frozen = cls(**data)
        if "sha256" in value and value["sha256"] != frozen.sha256:
            raise FrozenShapeViolation("the frozen shape record does not match its hash")
        return frozen


def freeze(result: AutotuneResult, *, serving: Mapping[str, Any], scheduler: Mapping[str, Any],
           hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any]) -> FrozenShape:
    plan = result.selected
    if serving.get("plan_sha256") not in (None, plan.sha256()):
        raise FrozenShapeViolation("the serving record describes a different plan than the autotune winner")
    return FrozenShape(policy=plan.affinity, plan=plan.as_dict(), plan_sha256=plan.sha256(), serving=dict(serving),
                       scheduler=dict(scheduler), hardware_key=dict(hardware_key), build=build, model=dict(model),
                       selection=result.as_dict())


class ScoredShapeGuard:
    """Holds scored records to one frozen shape: ``require`` refuses another; ``segment_for`` opens a new segment."""

    def __init__(self, frozen: FrozenShape) -> None:
        self.frozen = frozen
        self._guard = ShapeGuard(frozen.plan_sha256)

    def require(self, plan: Any) -> None:
        if plan.sha256() != self.frozen.plan_sha256 or plan.affinity != self.frozen.policy:
            raise FrozenShapeViolation(
                f"the scored shape is frozen at {self.frozen.plan_sha256[:12]} ({self.frozen.policy}); "
                f"got {plan.sha256()[:12]} ({plan.affinity}). Never change a resource setting during a paired comparison."
            )

    def segment_for(self, plan: Any, *, reason: str = "fit_failure") -> dict[str, Any]:
        segment = self._guard.observe(plan.sha256(), reason=reason)
        return {"segment": segment, "shape_sha256": plan.sha256(), "policy": plan.affinity,
                "comparable_with_frozen": segment == 0}

    @property
    def segments(self) -> list[dict[str, Any]]:
        return list(self._guard.segments)


PLANNER_CONCURRENCY = "planner_concurrency"
PLANNER_SELECTION_METRIC = "semantic planner outcomes per minute of whole-candidate wall time (unscored)"


def planner_concurrency_dimension(plan: Any) -> GridDimension:
    """Planner calls may hold every agent slot (the default, ``values[0]``) or one at a time; never more than the slots."""
    return GridDimension(PLANNER_CONCURRENCY, tuple(dict.fromkeys((int(plan.agent_slots), 1))),
                         "concurrent planner calls (a runtime purpose limit) on the frozen server shape; unscored")


@dataclass(frozen=True)
class PlannerMeasurement:
    """One planner-concurrency candidate on the unscored planning workload."""

    index: int
    value: int
    plannings: int = 0
    semantic: int = 0
    infrastructure: int = 0
    committed: int = 0
    first_plan_valid: int = 0
    replay_clean: bool = False
    wall_s: float | None = None
    plannings_per_minute: float | None = None
    max_planner_busy: int | None = None
    problems: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return (self.plannings > 0 and self.infrastructure == 0 and self.semantic == self.plannings
                and self.replay_clean and self.plannings_per_minute is not None)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["problems"] = list(self.problems)
        value["eligible"] = self.eligible
        return value


def tune_planner_concurrency(dimension: GridDimension, evaluate: Callable[[int, int], PlannerMeasurement], *,
                             min_gain: float = DEFAULT_MIN_GAIN, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Evaluate every value (the default first) and keep the default unless another beats it by ``min_gain``."""
    measurements = []
    best: PlannerMeasurement | None = None
    for index, value in enumerate(dimension.values):
        measurement = evaluate(int(value), index)
        measurements.append(measurement)
        log(f"planner concurrency {value}: {measurement.semantic}/{measurement.plannings} semantic, "
            f"{measurement.plannings_per_minute} per minute, eligible={measurement.eligible}")
        if best is None or (measurement.eligible and (not best.eligible or (
                measurement.plannings_per_minute or 0.0) > (best.plannings_per_minute or 0.0) * (1 + min_gain))):
            best = measurement
    if best is None or not best.eligible:
        raise RuntimeError(f"No planner-concurrency candidate finished cleanly: {[m.problems for m in measurements]}")
    return {"dimension": dimension.as_dict(), "selected": best.value, "selected_index": best.index,
            "measurements": [m.as_dict() for m in measurements],
            "selection_rule": {"metric": PLANNER_SELECTION_METRIC, "min_gain": min_gain, "ties": "keep the default",
                               "eligible": "every planning finished, none infrastructure, every planning replays"}}


def evaluate_planner_candidate(value: int, index: int, *, suite: Any, task_ids: Sequence[str], run_dir: str | Path,
                               plan: Any, runtime_factory: Callable[[Any, Path, Mapping[str, int]], Any],
                               planner_factory: Callable[[Any], Any], manifest_factory: Callable[[str], Any],
                               context_for: Callable[[Any], Any], budget_for: Callable[[Any], Any],
                               secrets: Sequence[str] = (), phase: str = "planning") -> PlannerMeasurement:
    """Plan every task concurrently under ``purpose_limits={"planner": value}`` and measure (records are kept)."""
    from ..planner import PlanningRun, PlanningTask, RuntimeLeaser, planning_summary
    from ..replay import replay_planning_run
    from ..tasks import registry_for

    directory = Path(run_dir) / f"planner-{index:02d}-c{value}"
    tasks = suite.select(task_ids)
    try:
        manifest = manifest_factory(f"autotune-planner-c{value}-{plan.sha256()[:10]}")
        run = PlanningRun(directory, manifest, secrets=secrets)
        runtime = runtime_factory(plan, directory, {"planner": int(value)})
        started = time.monotonic()
        with runtime:
            runtime.set_phase(phase)
            planner = planner_factory(RuntimeLeaser(runtime))

            def work(task: Any, owner: str, prepared: Any) -> Any:
                return run.plan(planner, PlanningTask.from_task(task), registry=registry_for(task.environment),
                                context=context_for(task), budget=budget_for(task), owner=owner)

            results = runtime.run_units(tasks, work, key=lambda task: f"plan-{task.task_id}")
            wall = time.monotonic() - started
            busy = runtime.stats()["max_slot_busy"]
        run.finish()
        replay = replay_planning_run(directory, suite, raise_on_mismatch=False)
    except Exception as exc:  # a crashed candidate is ineligible, never dropped
        return PlannerMeasurement(index, int(value), problems=(f"crashed: {type(exc).__name__}: {str(exc)[:500]}",))
    summary = planning_summary(results)
    minutes = wall / 60 if wall > 0 else None
    problems = [] if replay.ok else [f"replay mismatch: {replay.mismatches[:1]}"]
    if summary["infrastructure"]:
        problems.append(f"{summary['infrastructure']} planning(s) ended planner_unavailable")
    return PlannerMeasurement(index, int(value), plannings=summary["plannings"], semantic=summary["semantic"],
                              infrastructure=summary["infrastructure"], committed=summary["committed"],
                              first_plan_valid=summary["first_plan_valid"], replay_clean=replay.ok, wall_s=round(wall, 3),
                              plannings_per_minute=summary["semantic"] / minutes if minutes else None,
                              max_planner_busy=busy, problems=tuple(problems))


@dataclass(frozen=True)
class PlannerFrozen:
    """The frozen planner concurrency for one frozen ReAct shape (a separate record; the shape hash is unchanged)."""

    base_sha256: str
    policy: str
    planner_concurrency: int
    selection: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.policy not in AFFINITIES:
            raise ValueError(f"policy must be one of {AFFINITIES}")
        if not isinstance(self.planner_concurrency, int) or self.planner_concurrency < 1:
            raise ValueError("planner_concurrency is a positive integer")

    @property
    def purpose_limits(self) -> dict[str, int]:
        return {"planner": self.planner_concurrency}

    @property
    def sha256(self) -> str:
        return canonical_hash({"base_sha256": self.base_sha256, "policy": self.policy,
                               "planner_concurrency": self.planner_concurrency})

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "sha256": self.sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PlannerFrozen:
        frozen = cls(**{key: item for key, item in value.items() if key != "sha256"})
        if "sha256" in value and value["sha256"] != frozen.sha256:
            raise FrozenShapeViolation("the frozen planner record does not match its hash")
        return frozen


def freeze_planner(frozen: FrozenShape, selection: Mapping[str, Any]) -> PlannerFrozen:
    if frozen.plan.get("agent_slots") is not None and int(selection["selected"]) > int(frozen.plan["agent_slots"]):
        raise FrozenShapeViolation("planner concurrency cannot exceed the frozen agent slots")
    return PlannerFrozen(frozen.sha256, frozen.policy, int(selection["selected"]), dict(selection))


EXECUTION_DIMENSION = "graph_execution"
EXECUTION_SELECTION_METRIC = "correct replay-clean plan-mode tasks per minute of whole-candidate wall time"


def execution_dimension(plan: Any, mode: str) -> GridDimension:
    """Bounded (node_workers, max_parallel) candidates for one mode; the first is the default. ``plan`` is a capacity
    plan (its scheduler plan's workers are the default node workers) or a scheduler plan."""
    scheduler = plan.scheduler_plan() if hasattr(plan, "scheduler_plan") else plan
    workers = int(scheduler.workers)
    slots = int(plan.agent_slots)
    if mode == "plan_solve":
        values: tuple[Any, ...] = ((workers, 1),)
    else:
        values = tuple(dict.fromkeys(((workers, 4), (workers, 2), (max(1, slots), 2))))
    return GridDimension(EXECUTION_DIMENSION, values, f"node workers and per-graph parallelism for {mode}; unscored")


def execution_task_ids(suite: Any, *, per_shape: int = 1) -> list[str]:
    """Representative linear and fan-out store tasks (in suite order)."""
    picked: list[str] = []
    for shape in (Shape.LINEAR, Shape.FAN_OUT_FAN_IN):
        picked += [task.task_id for task in suite.tasks if task.shape is shape and task.environment.value == "store"][:per_shape]
    return picked


@dataclass(frozen=True)
class ExecutionMeasurement:
    index: int
    mode: str
    node_workers: int
    max_parallel: int
    units: int = 0
    correct: int = 0
    infrastructure: int = 0
    replay_clean: bool = False
    wall_s: float | None = None
    correct_per_minute: float | None = None
    max_nodes_running: int | None = None
    problems: tuple[str, ...] = ()

    @property
    def eligible(self) -> bool:
        return self.units > 0 and self.infrastructure == 0 and self.replay_clean and self.correct_per_minute is not None

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["problems"] = list(self.problems)
        value["eligible"] = self.eligible
        return value


def tune_execution(dimension: GridDimension, evaluate: Callable[[tuple[int, int], int], ExecutionMeasurement], *,
                   min_gain: float = DEFAULT_MIN_GAIN, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Evaluate every candidate (the default first) and keep the default unless another beats it by ``min_gain``."""
    measurements: list[ExecutionMeasurement] = []
    best: ExecutionMeasurement | None = None
    for index, value in enumerate(dimension.values):
        measurement = evaluate(tuple(value), index)
        measurements.append(measurement)
        log(f"execution {value}: {measurement.correct}/{measurement.units} correct, {measurement.correct_per_minute} per "
            f"minute, eligible={measurement.eligible}")
        if best is None or (measurement.eligible and (not best.eligible or (
                measurement.correct_per_minute or 0.0) > (best.correct_per_minute or 0.0) * (1 + min_gain))):
            best = measurement
    if best is None or not best.eligible:
        raise RuntimeError(f"No execution candidate finished cleanly: {[m.problems for m in measurements]}")
    return {"dimension": dimension.as_dict(), "selected": [best.node_workers, best.max_parallel],
            "selected_index": best.index, "measurements": [m.as_dict() for m in measurements],
            "selection_rule": {"metric": EXECUTION_SELECTION_METRIC, "min_gain": min_gain, "ties": "keep the default",
                               "eligible": "every unit finished, none infrastructure, the run replays"}}


def evaluate_execution_candidate(value: tuple[int, int], index: int, *, mode: str, suite: Any, task_ids: Sequence[str],
                                 run_dir: str | Path, plan: Any, runtime_factory: Callable[[Any, Path, int], Any],
                                 manifest_factory: Callable[[str, Any], Any], service_factory: Callable[..., Any],
                                 subtask_client_factory: Callable[..., Any] | None, context_factory: Any = None,
                                 secrets: Sequence[str] = (), max_tokens: int = 512,
                                 config_factory: Callable[[int], Any] | None = None) -> ExecutionMeasurement:
    """Run one unscored plan-mode candidate under its own runtime and measure it (records are kept).

    ``config_factory(max_parallel)`` (part 5) builds the mode configuration when the mode needs more than the
    defaults (``waypoint``/``adapt`` with the pinned judge model and their repair controls)."""
    from ..modes import mode_config, run_plan_mode
    from ..replay import replay_run

    node_workers, max_parallel = int(value[0]), int(value[1])
    directory = Path(run_dir) / f"execution-{mode}-{index:02d}-w{node_workers}-p{max_parallel}"
    try:
        config = (config_factory(max_parallel) if config_factory is not None
                  else mode_config(mode, max_parallel=max_parallel, node_context=context_factory is not None))
        manifest = manifest_factory(f"autotune-{mode}-w{node_workers}-p{max_parallel}-{plan.sha256()[:10]}", config)
        runtime = runtime_factory(plan, directory, node_workers)
        started = time.monotonic()
        with runtime:
            runtime.set_phase("scored")
            run = run_plan_mode(suite, manifest, run_dir=directory, service_factory=service_factory,
                                subtask_client_factory=subtask_client_factory, context_factory=context_factory,
                                runtime=runtime, secrets=secrets, max_tokens=max_tokens)
            wall = time.monotonic() - started
            busy = (runtime.stats().get("node_pool") or {}).get("peak")
        replay = replay_run(directory, suite, raise_on_mismatch=False) if context_factory is None else None
    except Exception as exc:  # a crashed candidate is ineligible, never dropped
        return ExecutionMeasurement(index, mode, node_workers, max_parallel,
                                    problems=(f"crashed: {type(exc).__name__}: {str(exc)[:500]}",))
    correct = sum(1 for result in run.results if result.task_success is True)
    infrastructure = sum(1 for result in run.results if result.outcome in (Outcome.INFRASTRUCTURE.value,
                                                                           Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value))
    replay_ok = replay.ok if replay is not None else all(result.replay_verified for result in run.results)
    minutes = wall / 60 if wall > 0 else None
    return ExecutionMeasurement(index, mode, node_workers, max_parallel, units=len(run.results), correct=correct,
                                infrastructure=infrastructure, replay_clean=replay_ok, wall_s=round(wall, 3),
                                correct_per_minute=correct / minutes if minutes else None, max_nodes_running=busy,
                                problems=() if replay_ok else ("replay mismatch",))


@dataclass(frozen=True)
class ExecutionFrozen:
    """One scored mode's frozen graph controls on a frozen shape and planner record."""

    base_sha256: str
    planner_sha256: str
    mode: str
    node_workers: int
    max_parallel: int
    selection: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("plan_solve", "rewoo", "dag", "waypoint", "adapt"):
            raise ValueError("an execution record freezes one plan mode")
        if self.node_workers < 1 or self.max_parallel < 1 or (self.mode == "plan_solve" and self.max_parallel != 1):
            raise ValueError("node_workers and max_parallel are positive (plan_solve runs one at a time)")

    @property
    def sha256(self) -> str:
        return canonical_hash({"base_sha256": self.base_sha256, "planner_sha256": self.planner_sha256, "mode": self.mode,
                               "node_workers": self.node_workers, "max_parallel": self.max_parallel})

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "sha256": self.sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExecutionFrozen:
        frozen = cls(**{key: item for key, item in value.items() if key != "sha256"})
        if "sha256" in value and value["sha256"] != frozen.sha256:
            raise FrozenShapeViolation("the frozen execution record does not match its hash")
        return frozen


def freeze_execution(frozen: FrozenShape, planner: PlannerFrozen, mode: str, selection: Mapping[str, Any]) -> ExecutionFrozen:
    node_workers, max_parallel = (int(item) for item in selection["selected"])
    return ExecutionFrozen(frozen.sha256, planner.sha256, mode, node_workers, max_parallel, dict(selection))


def join_policy_records(*records: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Return the records if they share one policy and one segment; refuse pinned/work-conserving or segment mixes."""
    policies = {record.get("policy") for record in records}
    segments = {(record.get("segment"), record.get("shape_sha256")) for record in records}
    if len(policies) > 1:
        raise PolicyMixError(f"cannot combine evidence across policies {sorted(map(str, policies))}")
    if len(segments) > 1:
        raise PolicyMixError("cannot combine evidence across shape segments")
    return list(records)


__all__ = [
    "EXECUTION_DIMENSION",
    "EXECUTION_SELECTION_METRIC",
    "ExecutionFrozen",
    "ExecutionMeasurement",
    "evaluate_execution_candidate",
    "execution_dimension",
    "execution_task_ids",
    "freeze_execution",
    "tune_execution",
    "PLANNER_CONCURRENCY",
    "PLANNER_SELECTION_METRIC",
    "PlannerFrozen",
    "PlannerMeasurement",
    "evaluate_planner_candidate",
    "freeze_planner",
    "planner_concurrency_dimension",
    "tune_planner_concurrency",
    "AutotuneResult",
    "CandidateMeasurement",
    "DEFAULT_MAX_CANDIDATES",
    "DEFAULT_MIN_GAIN",
    "FrozenShape",
    "FrozenShapeViolation",
    "PolicyMixError",
    "SELECTION_METRIC",
    "ScoredShapeGuard",
    "autotune_dimensions",
    "autotune_task_ids",
    "better",
    "evaluate_candidate",
    "freeze",
    "join_policy_records",
    "measure_candidate",
    "not_fitted",
    "rank",
    "run_autotune",
]
