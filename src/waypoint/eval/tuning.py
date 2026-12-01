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
