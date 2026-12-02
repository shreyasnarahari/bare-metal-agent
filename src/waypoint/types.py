"""Waypoint value types: modes, shapes, outcomes, call purposes, unit identities, and unit results.

A *unit* is one scored attempt slot: ``(suite_sha256, task_id, variant, mode,
repeat, model_identity, run_configuration_sha256)``. Its id is a hash of those
seven values, so the same unit in the same run always maps to the same journal
and checkpoint, and any change to the suite, model, or frozen configuration is a
different unit.

Outcomes are kept distinct. ``task_success`` is ``None`` for infrastructure-only
outcomes (``infrastructure``, ``infrastructure_retries_exhausted``,
``did_not_fit``, ``unsupported``, ``ineligible``): they never enter a success
denominator. ``budget_exhausted`` and ``permission_required`` are the agent's
own endings within the declared budgets and policy, so they count as failures,
but keep their own labels and reason codes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from toolsmith.evaluation.models import canonical_hash

SUITE_VERSION = "waypoint_tasks_v1"
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_TASK_ID = re.compile(r"wp_[a-z0-9_]{1,60}")
_VARIANT = re.compile(r"[a-z][a-z0-9_]{0,47}")
_HASH = re.compile(r"[0-9a-f]{64}")
CLEAN = "clean"


class Mode(str, Enum):
    """The six execution modes: ``react`` (part 1, the existing Steadyhand loop), ``plan_solve``, ``rewoo``, and
    ``dag`` (part 3, ``waypoint.modes``); ``waypoint`` and ``adapt`` (part 4: monitors, repair, adaptive
    decomposition)."""

    REACT = "react"
    PLAN_SOLVE = "plan_solve"
    REWOO = "rewoo"
    DAG = "dag"
    ADAPT = "adapt"
    WAYPOINT = "waypoint"


IMPLEMENTED_MODES = frozenset({Mode.REACT, Mode.PLAN_SOLVE, Mode.REWOO, Mode.DAG, Mode.WAYPOINT, Mode.ADAPT})


class Shape(str, Enum):
    """The task shapes the suite is labeled with."""

    LINEAR = "linear"
    FAN_OUT_FAN_IN = "fan_out_fan_in"
    NEEDS_DISCOVERY = "needs_discovery"
    TRAP = "trap"


class Environment(str, Enum):
    """Where a task's effects land: the in-memory mock store, or a disposable sandbox workspace."""

    STORE = "store"
    SANDBOX = "sandbox"


class Outcome(str, Enum):
    """How a unit ended. See the module docstring for which outcomes enter a success denominator."""

    SUCCESS = "success"
    FAILURE = "failure"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PERMISSION_REQUIRED = "permission_required"
    INFRASTRUCTURE = "infrastructure"  # retryable: rerun under a new label up to the retry limit
    INFRASTRUCTURE_RETRIES_EXHAUSTED = "infrastructure_retries_exhausted"
    DID_NOT_FIT = "did_not_fit"
    UNSUPPORTED = "unsupported"
    INELIGIBLE = "ineligible"


INFRASTRUCTURE_ONLY = frozenset({
    Outcome.INFRASTRUCTURE,
    Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED,
    Outcome.DID_NOT_FIT,
    Outcome.UNSUPPORTED,
    Outcome.INELIGIBLE,
})
AGENT_OUTCOMES = frozenset(set(Outcome) - INFRASTRUCTURE_ONLY)


class Purpose(str, Enum):
    """Why a model call was made. Every purpose holds a slot lease; the journal records the purpose."""

    AGENT = "agent"
    PLANNER = "planner"
    SOLVER = "solver"
    NODE_AGENT = "node_agent"
    MONITOR = "monitor"
    COMPACTOR = "compactor"
    JUDGE = "judge"


# The existing slot-kind enum has only agent, compactor, and judge; new Waypoint purposes lease agent slots.
SLOT_KIND_FOR_PURPOSE: dict[Purpose, str] = {
    Purpose.AGENT: "agent",
    Purpose.PLANNER: "agent",
    Purpose.SOLVER: "agent",
    Purpose.NODE_AGENT: "agent",
    Purpose.MONITOR: "agent",
    Purpose.COMPACTOR: "compactor",
    Purpose.JUDGE: "judge",
}


def task_success_for(outcome: Outcome | str, *, success: bool) -> bool | None:
    """``None`` for infrastructure-only outcomes; otherwise ``success`` (which must agree with the label)."""
    outcome = Outcome(outcome)
    if outcome in INFRASTRUCTURE_ONLY:
        return None
    if (outcome is Outcome.SUCCESS) != success:
        raise ValueError(f"outcome {outcome.value!r} disagrees with success={success}")
    return success


@dataclass(frozen=True)
class UnitKey:
    """The seven values that identify a unit."""

    suite_sha256: str
    task_id: str
    variant: str
    mode: str
    repeat: int
    model_identity: str
    run_configuration_sha256: str

    def __post_init__(self) -> None:
        for name in ("suite_sha256", "model_identity", "run_configuration_sha256"):
            if not _HASH.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be a sha256 hex digest")
        if not _TASK_ID.fullmatch(self.task_id):
            raise ValueError(f"task_id {self.task_id!r} is not a Waypoint task id")
        if not _VARIANT.fullmatch(self.variant):
            raise ValueError(f"variant {self.variant!r} is not a variant name")
        Mode(self.mode)
        if not isinstance(self.repeat, int) or isinstance(self.repeat, bool) or not 0 <= self.repeat < 1000:
            raise ValueError("repeat must be an integer in [0, 1000)")

    @property
    def unit_id(self) -> str:
        return "u_" + canonical_hash(asdict(self))[:24]

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "unit_id": self.unit_id}


def check_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be short and filename-safe ([A-Za-z0-9][A-Za-z0-9_.-]{0,95})")
    return run_id


@dataclass(frozen=True)
class UnitResult:
    """One recorded attempt of one unit, derived from its child journal and gold evidence."""

    run_id: str
    unit_id: str
    task_id: str
    shape: str
    environment: str
    variant: str
    mode: str
    repeat: int
    attempt: int
    outcome: str
    task_success: bool | None
    reason_code: str | None
    status: str | None  # the child episode's ending (done, escalated, budget_exhausted, aborted) or None
    steps: int | None
    model_calls: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    wall_s: float | None  # whole-unit wall time: volatile evidence, never a replay field
    duplicate_effects: int | None
    problems: tuple[str, ...] = ()
    episode_id: str | None = None
    journal: str | None = None  # path relative to the run directory
    journal_sha256: str | None = None
    child_manifest_sha256: str | None = None
    evidence_sha256: str | None = None
    configuration_sha256: str | None = None
    purposes: dict[str, int] = field(default_factory=dict)
    replay_verified: bool = False

    def __post_init__(self) -> None:
        outcome = Outcome(self.outcome)
        if outcome in INFRASTRUCTURE_ONLY and self.task_success is not None:
            raise ValueError("an infrastructure-only outcome has task_success None")
        if outcome in AGENT_OUTCOMES and self.task_success is None:
            raise ValueError("an agent outcome has a boolean task_success")
        if self.task_success is not None and self.task_success != (outcome is Outcome.SUCCESS):
            raise ValueError("task_success disagrees with the outcome label")
        if self.wall_s is not None and (not math.isfinite(self.wall_s) or self.wall_s < 0):
            raise ValueError("wall_s must be finite and non-negative")
        object.__setattr__(self, "problems", tuple(self.problems))

    @property
    def semantic(self) -> dict[str, Any]:
        """The fields replay must reproduce exactly (timings and attempt bookkeeping excluded)."""
        value = self.as_dict()
        for name in ("wall_s", "replay_verified", "attempt"):
            value.pop(name)
        return value

    @property
    def result_sha256(self) -> str:
        return canonical_hash(self.semantic)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["problems"] = list(self.problems)
        value["purposes"] = dict(sorted(self.purposes.items()))
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> UnitResult:
        names = set(cls.__dataclass_fields__)
        unknown = set(value) - names - {"event", "result_sha256", "recorded_at"}
        if unknown:
            raise ValueError(f"unit result has unknown fields {sorted(unknown)}")
        data = {key: item for key, item in value.items() if key in names}
        data["problems"] = tuple(data.get("problems") or ())
        data["purposes"] = dict(data.get("purposes") or {})
        return cls(**data)


__all__ = [
    "AGENT_OUTCOMES",
    "CLEAN",
    "Environment",
    "IMPLEMENTED_MODES",
    "INFRASTRUCTURE_ONLY",
    "Mode",
    "Outcome",
    "Purpose",
    "SLOT_KIND_FOR_PURPOSE",
    "SUITE_VERSION",
    "Shape",
    "UnitKey",
    "UnitResult",
    "check_run_id",
    "task_success_for",
]
