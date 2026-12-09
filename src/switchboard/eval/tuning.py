"""Two stages: a bounded, unscored autotune on team workloads; then one complete frozen record for scored phases.

**Autotune (unscored).** From the fitted plan already serving, Waypoint's
``run_autotune`` performs a capped coordinate grid over the declared plan
dimensions (``switchboard_dimensions``: batch/ubatch, llama.cpp threads, slots
at the unchanged per-slot context, episode workers, prefetch depth, shared CPU
workers, I/O threads; each inside the measured RAM/vCPU envelope). Each
candidate runs the same representative unscored team workload as a fresh run
under its own ``SwitchboardRuntime`` (``evaluate_switchboard_candidate``) and is
ranked by **completed, correct, replay-clean team tasks per minute of
whole-candidate wall time**, then by shorter wall time. A candidate is eligible
only if every team ended with an agent outcome, none ended on infrastructure,
and every team replays; completed teams are never counted as correct ones.
Then, on the selected shape, the control-slot policy (``shared`` first, then
``reserved`` when there are at least two agent slots) is measured the same way
(``tune_control_slot``); ties keep ``shared``. Every candidate, the
``did_not_fit`` restarts, ineligible runs, and fixed/untuned dimensions with
reasons are kept.

**Freeze.** ``freeze_switchboard`` records model/GGUF/tokenizer/template/
protocol, llama.cpp, KV/cache, per-slot and total context, slots, batch,
threads, workers, scheduler/affinity, prefetch, control slot, the runtime
record, packages/data, and the initial cache state. Its ``sha256`` (which
excludes the selection evidence) goes into scored manifests; ``require``
refuses any other plan or control-slot policy, and ``segment_for`` opens a new,
incompatible segment when a forced change happens. No resource setting changes
during a paired timing comparison. ``pinned`` (cache affinity) and
``work_conserving`` (throughput) are tuned, frozen, and reported separately;
``join_policy_records`` refuses to combine them. No artificial work: a
candidate's wall time is the workload's.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from plumbline.eval.tuning import plumbline_dimensions
from toolsmith.evaluation.models import canonical_hash
from waypoint.eval.tuning import (
    DEFAULT_MIN_GAIN,
    AutotuneResult,
    CandidateMeasurement,
    FrozenShape,
    FrozenShapeViolation,
    ScoredShapeGuard,
    freeze,
    join_policy_records,
    run_autotune,
)

from ..runtime import CONTROL_SLOT_POLICIES
from ..types import AGENT_OUTCOMES, TeamOutcome

TUNING_VERSION = 1
DEFAULT_MAX_CANDIDATES = 4
SELECTION_METRIC = "completed correct replay-clean team tasks per minute of whole-candidate wall time"
UNTUNED = (
    "per-slot context, KV/flash rung, model, tokenizer/template, llama.cpp build, affinity (fixed by capacity and policy)",
    "node workers and dedicated judge/compactor slot counts (the orchestrator leases shared serving slots)",
    "prepared-byte ceiling (fixed by the measured RAM budget: RAM ceiling / 8, at most 256 MiB)",
    "kernel max_running (part of the team spec, not a resource setting)",
)
IDENTITY_FIELDS = ("version", "policy", "control_slot", "shape", "runtime", "model", "llama_cpp", "packages", "data",
                   "initial_cache_state", "workload", "cache_key")


def switchboard_dimensions(plan: Any, envelope: Any, budget: Any) -> tuple[list[Any], dict[str, Any]]:
    """The declared plan grid (Plumbline's, compactor slots removed) and the fixed fields with reasons; the
    control-slot policy is a separate pass on the selected shape."""
    dims, fixed = plumbline_dimensions(plan, envelope, budget)
    fixed = dict(fixed)
    fixed.pop("user_judge_slot_policy", None)
    fixed["budget_broker"] = {"value": "equal, fixed by the topology workload",
                              "reason": "the episode-worker and control-slot candidates keep equal task caps"}
    fixed["control_slot"] = {"value": "tuned after the shape", "reason": "measured by tune_control_slot on the "
                             "selected plan (shared first, reserved only with two or more agent slots)"}
    return dims, fixed


def control_slot_values(plan: Any) -> tuple[str, ...]:
    return CONTROL_SLOT_POLICIES if int(plan.agent_slots) >= 2 else ("shared",)


def measure_teams(summaries: Sequence[Mapping[str, Any]], *, units: int, wall_s: float, index: int, plan_sha256: str,
                  dimension: str = "base", value: Any = None, slot_stats: Mapping[str, Any] | None = None,
                  utilization: Mapping[str, Any] | None = None, problems: Sequence[str] = ()) -> CandidateMeasurement:
    """Waypoint's ``CandidateMeasurement`` from team summaries: correct = success, replay clean, every call ok."""
    completed = [summary for summary in summaries if TeamOutcome(summary["outcome"]) in AGENT_OUTCOMES]
    correct = sum(1 for summary in completed if summary.get("correct") is True)
    infrastructure = len(summaries) - len(completed)
    replay_ok = all(summary.get("replay_ok") for summary in summaries)
    notes = list(problems)
    if len(summaries) < units:
        notes.append(f"{units - len(summaries)} team(s) produced no result")
    if infrastructure:
        notes.append(f"{infrastructure} team(s) ended on infrastructure, unsupported, or did_not_fit")
    if not replay_ok:
        notes.append("a team did not replay")
    minutes = wall_s / 60 if wall_s > 0 else None
    return CandidateMeasurement(
        index=index, plan_sha256=plan_sha256, dimension=dimension, value=value, fits=True, units=units,
        completed=len(completed), correct=correct, infrastructure=infrastructure, replay_clean=replay_ok,
        wall_s=round(wall_s, 3), correct_per_minute=correct / minutes if minutes else None,
        completed_per_minute=len(completed) / minutes if minutes else None,
        slot_stats=dict(slot_stats) if slot_stats else None, utilization=dict(utilization) if utilization else None,
        problems=tuple(notes))


def evaluate_switchboard_candidate(plan: Any, index: int, dimension: str, value: Any, *, run_root: str | Path,
                                   workload: Mapping[str, Any],
                                   team_runner: Callable[[Any, Path, Mapping[str, Any]], Sequence[Mapping[str, Any]]],
                                   runtime_factory: Callable[..., Any], control_slot: str = "shared",
                                   phase: str = "autotune") -> CandidateMeasurement:
    """Run the unscored team workload as a fresh run on ``plan`` (its own runtime) and measure it. Candidates always
    start fresh: a directory that already holds a run is refused (a resumed candidate would cost almost no time)."""
    directory = Path(run_root) / f"candidate-{index:02d}-{control_slot}"
    if directory.exists() and any(directory.iterdir()):
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"refused: {directory.name} already holds a run; use a fresh run_root",))
    try:
        runtime = runtime_factory(plan, directory, control_slot)
        with runtime:
            runtime.set_phase(phase)
            started = time.monotonic()
            summaries = list(team_runner(runtime, directory, workload))
            wall = time.monotonic() - started
            runtime.set_phase("drain")
            slot_stats = runtime.scheduler.slots.stats()
        utilization = runtime.utilization(phases=(phase,), warmup_s=0.0)
    except Exception as exc:  # a crashed candidate is ineligible, never silently dropped
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"crashed: {type(exc).__name__}: {str(exc)[:500]}",))
    return measure_teams(summaries, units=int(workload["teams"]), wall_s=wall, index=index, plan_sha256=plan.sha256(),
                         dimension=dimension, value=value, slot_stats=slot_stats, utilization=utilization)


def run_switchboard_autotune(base: Any, dimensions: Sequence[Any], evaluate: Callable[..., CandidateMeasurement], *,
                             restart: Callable[[Any], Mapping[str, Any]] | None = None,
                             fixed: Mapping[str, Any] | None = None, max_candidates: int = DEFAULT_MAX_CANDIDATES,
                             min_gain: float = DEFAULT_MIN_GAIN, log: Callable[[str], None] = print) -> AutotuneResult:
    """Waypoint's bounded coordinate descent with Switchboard's team evaluator (the server ends in the winner's shape)."""
    return run_autotune(base, dimensions, evaluate, restart=restart, fixed=fixed, max_candidates=max_candidates,
                        min_gain=min_gain, log=log)


def tune_control_slot(plan: Any, evaluate: Callable[[str, int], CandidateMeasurement], *,
                      min_gain: float = DEFAULT_MIN_GAIN, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Measure each control-slot policy on the selected shape; ``reserved`` replaces ``shared`` only by beating it by
    ``min_gain`` (an idle reserved slot is never assumed useful)."""
    measurements: list[CandidateMeasurement] = []
    best: tuple[str, CandidateMeasurement] | None = None
    for index, policy in enumerate(control_slot_values(plan)):
        measurement = evaluate(policy, index)
        measurements.append(measurement)
        log(f"control slot {policy}: {measurement.correct}/{measurement.units} correct, "
            f"{measurement.correct_per_minute} per minute, eligible={measurement.eligible}")
        if best is None:
            best = (policy, measurement)
        elif measurement.eligible and (not best[1].eligible or (measurement.correct_per_minute or 0.0)
                                       > (best[1].correct_per_minute or 0.0) * (1 + min_gain)):
            best = (policy, measurement)
    if best is None or not best[1].eligible:
        raise RuntimeError(f"No control-slot policy completed the workload correctly: {[m.problems for m in measurements]}")
    return {"selected": best[0], "measurements": [{**m.as_dict(), "policy": policy} for policy, m in
                                                  zip(control_slot_values(plan), measurements)],
            "selection_rule": {"metric": SELECTION_METRIC, "min_gain": min_gain, "ties": "keep shared"}}


def cache_key(*, hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any],
              workload: Mapping[str, Any], config: Mapping[str, Any]) -> str:
    return canonical_hash({"hardware": dict(hardware_key), "build": build, "model": dict(model),
                           "workload": dict(workload), "config": dict(config)})


def _cache_config(packages: Mapping[str, Any], data: Mapping[str, Any], plan: Any) -> dict[str, Any]:
    return {"packages": dict(packages), "data": dict(data), "policy": plan.affinity, "shape": plan.shape,
            "per_slot_context": plan.per_slot_context}


@dataclass(frozen=True)
class SwitchboardFrozen:
    """The complete frozen scored configuration for one GPU, shape, and affinity policy (module docstring)."""

    policy: str
    control_slot: str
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
        if self.control_slot not in CONTROL_SLOT_POLICIES:
            raise ValueError(f"control_slot must be one of {CONTROL_SLOT_POLICIES}")
        serving = frozen.serving
        if serving.get("total_context") != serving.get("per_slot_context", 0) * serving.get("total_slots", 0):
            raise ValueError("total_context must equal per_slot_context * total_slots")
        if self.initial_cache_state not in ("cold", "warm"):
            raise ValueError("initial_cache_state is cold or warm")
        if (self.runtime.get("switchboard") or {}).get("control_slot", self.control_slot) != self.control_slot:
            raise FrozenShapeViolation("the runtime record names another control-slot policy")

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

    def require(self, plan: Any, *, control_slot: str | None = None) -> None:
        """Refuse any scored plan or control-slot policy other than the frozen ones (``FrozenShapeViolation``)."""
        self.guard().require(plan)
        if control_slot is not None and control_slot != self.control_slot:
            raise FrozenShapeViolation(f"the scored control slot is frozen at {self.control_slot}; got {control_slot}")

    def segment_for(self, plan: Any, *, reason: str = "fit_failure") -> dict[str, Any]:
        return self.guard().segment_for(plan, reason=reason)

    def scheduler_identity(self) -> dict[str, Any]:
        return {"frozen_sha256": self.sha256, "shape_sha256": self.frozen_shape.sha256, "plan_sha256": self.plan_sha256,
                "policy": self.policy, "control_slot": self.control_slot, "runtime": dict(self.runtime),
                "initial_cache_state": self.initial_cache_state}

    def with_confirmation(self, confirmation: Mapping[str, Any]) -> SwitchboardFrozen:
        return replace(self, confirmation=dict(confirmation))

    def as_dict(self, include_hash: bool = True) -> dict[str, Any]:
        value = asdict(self)
        value["shape"] = dict(self.shape)
        if include_hash:
            value["sha256"] = canonical_hash({name: value[name] for name in IDENTITY_FIELDS})
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SwitchboardFrozen:
        names = set(cls.__dataclass_fields__)
        frozen = cls(**{key: item for key, item in value.items() if key in names})
        if "sha256" in value and value["sha256"] != frozen.sha256:
            raise FrozenShapeViolation("the frozen record does not match its hash")
        return frozen


def freeze_switchboard(result: AutotuneResult, control: Mapping[str, Any], *, runtime_record: Mapping[str, Any],
                       hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any],
                       llama_cpp: Mapping[str, Any] | None, packages: Mapping[str, Any], data: Mapping[str, Any],
                       workload: Mapping[str, Any], initial_cache_state: str = "cold") -> SwitchboardFrozen:
    """Freeze the autotune winner and the selected control-slot policy with everything scored phases hold constant."""
    from waypoint.runtime import scheduler_record, serving_record

    shape = freeze(result, serving=serving_record(result.selected), scheduler=scheduler_record(result.selected),
                   hardware_key=hardware_key, build=build, model=model)
    key = cache_key(hardware_key=hardware_key, build=build, model=model, workload=workload,
                    config=_cache_config(packages, data, result.base))
    selection = {**result.as_dict(), "control_slot": dict(control), "selection_metric": SELECTION_METRIC,
                 "untuned": list(UNTUNED), "scored": False}
    return SwitchboardFrozen(shape.policy, str(control["selected"]), shape.as_dict(), dict(runtime_record), dict(model),
                             dict(llama_cpp) if llama_cpp is not None else None, dict(packages), dict(data),
                             initial_cache_state, dict(workload), key, selection)


def reusable(frozen: SwitchboardFrozen, *, hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any],
             workload: Mapping[str, Any], packages: Mapping[str, Any], data: Mapping[str, Any], plan: Any) -> bool:
    key = cache_key(hardware_key=hardware_key, build=build, model=model, workload=workload,
                    config=_cache_config(packages, data, plan))
    return key == frozen.cache_key and frozen.policy == plan.affinity


def confirm_frozen(frozen: SwitchboardFrozen, evaluate: Callable[..., CandidateMeasurement], plan: Any) -> dict[str, Any]:
    """A short measured confirmation before reuse: the frozen plan must complete its confirmation workload without
    infrastructure and replay (correctness is recorded, not required)."""
    frozen.require(plan)
    measurement = evaluate(plan, 0, "confirmation", None)
    confirmed = (measurement.fits and measurement.replay_clean and measurement.infrastructure == 0
                 and measurement.completed == measurement.units and measurement.units > 0)
    result = {"confirmed": confirmed, "measurement": measurement.as_dict(), "frozen_sha256": frozen.sha256}
    if not confirmed:
        raise FrozenShapeViolation(f"the cached frozen shape did not confirm: {list(measurement.problems)}; "
                                   "run a new labeled autotune instead of reusing it")
    return result


def autotune_record(frozen: SwitchboardFrozen, *, capacity: Mapping[str, Any] | None, resumed: bool) -> dict[str, Any]:
    """The bounded grid's evidence for one GPU/shape/policy (unscored; nothing here is a result)."""
    measurements = list(frozen.selection.get("measurements") or [])
    control = dict(frozen.selection.get("control_slot") or {})
    return {"version": TUNING_VERSION, "status": "complete", "scored": False, "policy": frozen.policy,
            "control_slot": frozen.control_slot, "frozen_sha256": frozen.sha256, "plan_sha256": frozen.plan_sha256,
            "serving": dict(frozen.frozen_shape.serving), "runtime": dict(frozen.runtime),
            "workload": dict(frozen.workload), "candidates": measurements,
            "control_slot_candidates": list(control.get("measurements") or []),
            "did_not_fit": [item for item in measurements if not item.get("fits", True)],
            "ineligible": [item for item in measurements if item.get("fits", True) and not item.get("eligible")],
            "fixed": dict(frozen.selection.get("fixed") or {}), "untuned": list(UNTUNED),
            "selection_rule": {"metric": SELECTION_METRIC, "ties": "keep the incumbent (the fitted plan first)",
                               "eligible": "every team ended with an agent outcome, none infrastructure, every team "
                                           "replays"},
            "capacity": dict(capacity) if capacity is not None else None, "resumed": resumed,
            "confirmation": dict(frozen.confirmation) if frozen.confirmation is not None else None}


__all__ = [
    "DEFAULT_MAX_CANDIDATES",
    "SELECTION_METRIC",
    "SwitchboardFrozen",
    "TUNING_VERSION",
    "UNTUNED",
    "autotune_record",
    "cache_key",
    "confirm_frozen",
    "control_slot_values",
    "evaluate_switchboard_candidate",
    "freeze_switchboard",
    "join_policy_records",
    "measure_teams",
    "reusable",
    "run_switchboard_autotune",
    "switchboard_dimensions",
    "tune_control_slot",
]
