"""Keystone's shared vocabulary: errors with JSON Pointers, outcomes, evidence classes, unit identity, and the graph.

**Outcomes.** Every unit ends with exactly one ``Outcome`` and a stable reason code plus the first evidence link.
Only ``AGENT_OUTCOMES`` (``success``, ``failure``, ``budget_exhausted``) enter quality denominators. Everything else
(``permission_required`` awaiting an approver, infrastructure, setup failures, unknown effects, did-not-fit,
unsupported and ineligible cells) stays visible with its reason and never becomes a model failure or pass. Safety
violations are recorded separately and are counted even when the task otherwise fails.

**Unit identity.** ``KeystoneUnitKey`` hashes suite, snapshot, task, variant, mode, trial, seed, model, configuration,
evidence class and comparison arm. It is deliberately separate from Plumbline's Waypoint-only ``EpisodeKey`` and
Switchboard's ``TeamEpisodeKey``; neither legacy enum is widened. ``pair_key`` omits only the comparison arm and the
model/configuration hashes that a paired comparison is allowed to change (those are checked at the manifest level).

**Component graph.** ``ComponentGraph`` is what ``keystone.composer.compose`` returns: every component is a plain
attribute built from explicit parameters. ``component_types`` lets two profiles be checked for the same component
types and task semantics.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from toolsmith.evaluation.models import canonical_hash

UNIT_ID = re.compile(r"ksu_[0-9a-f]{24}")
SHA256 = re.compile(r"[0-9a-f]{64}")


class KeystoneError(ValueError):
    """A Keystone input or record is invalid. ``pointer`` is a JSON Pointer (or record field) naming the place."""

    def __init__(self, message: str, *, pointer: str | None = None, code: str = "invalid") -> None:
        location = f" at {pointer}" if pointer is not None else ""
        super().__init__(f"{code}{location}: {message}")
        self.pointer = pointer
        self.code = code
        self.detail = message


class ConfigError(KeystoneError):
    """The configuration, a profile overlay, or a composition input is invalid."""


class Outcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PERMISSION_REQUIRED = "permission_required"
    INFRASTRUCTURE = "infrastructure"
    INFRASTRUCTURE_RETRIES_EXHAUSTED = "infrastructure_retries_exhausted"
    SETUP_FAILURE = "setup_failure"
    UNKNOWN_EFFECTS = "unknown_effects"
    DID_NOT_FIT = "did_not_fit"
    UNSUPPORTED = "unsupported"
    INELIGIBLE = "ineligible"


AGENT_OUTCOMES = frozenset({Outcome.SUCCESS, Outcome.FAILURE, Outcome.BUDGET_EXHAUSTED})
# Outcomes a bounded infrastructure retry may rerun (only when no effect is pending or committed).
RETRYABLE_OUTCOMES = frozenset({Outcome.INFRASTRUCTURE})


class EvidenceClass(str, Enum):
    CPU_CONTROL = "cpu_control"
    LIVE_UNSCORED = "live_unscored"
    LIVE = "live"


class Stage(str, Enum):
    """The two runtime stages: bounded unscored tuning, then frozen scored execution."""

    TUNING = "tuning"
    SCORED = "scored"


def stable_reason(text: str) -> str:
    """A reason code: lowercase, ``[a-z0-9_.:-]`` only, at most 96 characters."""
    return re.sub(r"[^a-z0-9_.:-]", "_", str(text).lower())[:96] or "unspecified"


@dataclass(frozen=True)
class OutcomeDetail:
    """One unit's outcome with its stable reason and the first evidence link (a relative path and record)."""

    outcome: Outcome
    reason: str
    evidence: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome", Outcome(self.outcome))
        if not isinstance(self.reason, str) or not re.fullmatch(r"[a-z0-9_.:-]{1,96}", self.reason):
            raise KeystoneError("an outcome reason is a short stable code", pointer="reason")

    @property
    def agent(self) -> bool:
        return self.outcome in AGENT_OUTCOMES

    def as_dict(self) -> dict[str, Any]:
        return {"outcome": self.outcome.value, "reason": self.reason, "evidence": self.evidence}


PAIR_FIELDS = ("suite_sha256", "snapshot_sha256", "task_id", "variant", "trial", "seed")
UNIT_KEY_FIELDS = (
    "suite_sha256", "snapshot_sha256", "task_id", "variant", "mode", "trial", "seed", "model_sha256",
    "config_sha256", "evidence_class", "arm",
)


@dataclass(frozen=True)
class KeystoneUnitKey:
    """A Keystone unit's identity (module docstring). Separate from every legacy episode/team key."""

    suite_sha256: str
    snapshot_sha256: str
    task_id: str
    variant: str
    mode: str
    trial: int
    seed: int
    model_sha256: str
    config_sha256: str
    evidence_class: str
    arm: str = "base"

    def __post_init__(self) -> None:
        for name in ("suite_sha256", "snapshot_sha256", "model_sha256", "config_sha256"):
            if not SHA256.fullmatch(str(getattr(self, name))):
                raise KeystoneError(f"{name} must be a sha256 hex digest", pointer=name)
        if type(self.trial) is not int or self.trial < 0 or type(self.seed) is not int:
            raise KeystoneError("trial and seed are non-negative integers", pointer="trial")
        object.__setattr__(self, "evidence_class", EvidenceClass(self.evidence_class).value)
        for name in ("task_id", "variant", "mode", "arm"):
            if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]{0,95}", str(getattr(self, name))):
                raise KeystoneError(f"{name} is a short lowercase identifier", pointer=name)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in UNIT_KEY_FIELDS}

    @property
    def unit_id(self) -> str:
        return "ksu_" + canonical_hash({"keystone_unit": 1, **self.as_dict()})[:24]

    def pair_key(self) -> tuple[Any, ...]:
        """The pairing identity: the key without the comparison arm, mode, model, configuration and evidence class."""
        return tuple(getattr(self, name) for name in PAIR_FIELDS)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> KeystoneUnitKey:
        if set(value) != set(UNIT_KEY_FIELDS):
            raise KeystoneError("a unit key has exactly the declared fields", pointer="key")
        return cls(**dict(value))


@dataclass
class ComponentGraph:
    """Every composed component, built from explicit parameters (``keystone.composer``). Nothing here is global."""

    config: Any
    registry: Any
    policies: Any
    pipeline: Any
    runtime: Any
    model: Mapping[str, Any]
    toolsmith: Mapping[str, Any]
    steadyhand: Mapping[str, Any]
    tidemark: Mapping[str, Any]
    waypoint: Mapping[str, Any]
    switchboard: Mapping[str, Any]
    telltale: Mapping[str, Any]
    whetstone: Mapping[str, Any]
    plumbline: Mapping[str, Any]
    knowledge_base: Any
    lab: Any
    embedding: Any
    evidence_class: str
    secrets: Any = field(default=None, repr=False)

    def component_types(self) -> dict[str, str]:
        """The concrete type of every component (profiles must agree on these)."""
        def name(value: Any) -> str:
            kind = type(value)
            return f"{kind.__module__}.{kind.__qualname__}"

        return {
            "registry": name(self.registry), "policies": name(self.policies), "pipeline": name(self.pipeline),
            "runtime": name(self.runtime), "knowledge_base": name(self.knowledge_base), "lab": name(self.lab),
            "embedding": name(self.embedding),
        }

    def semantics(self) -> dict[str, Any]:
        """What must be identical across profiles: tools, schemas, policies, pipeline, suite, lab and oracles."""
        return {
            "tools": list(self.registry.names()), "schema_sha256": self.registry.schemas_sha256(),
            "policy_sha256": self.registry.policies_sha256(), "security_sha256": self.registry.security_spec_sha256(),
            "task_policy_sha256": self.policies.base.sha256(), "pipeline": self.pipeline.as_dict(),
            "lab": self.lab.identity(), "knowledge_base": self.knowledge_base.corpus_identity(),
        }

    def identity(self) -> dict[str, Any]:
        """The redacted, value-free identity recorded in manifests (never secrets or machine paths)."""
        return {
            "config_sha256": self.config.config_hash, "profile": self.config.profile,
            "component_types": self.component_types(), "semantics": self.semantics(),
            "model": dict(self.model), "toolsmith": dict(self.toolsmith), "steadyhand": dict(self.steadyhand),
            "tidemark": dict(self.tidemark), "waypoint": dict(self.waypoint), "switchboard": dict(self.switchboard),
            "telltale": dict(self.telltale), "whetstone": dict(self.whetstone), "plumbline": dict(self.plumbline),
            "runtime": self.runtime.identity(), "evidence_class": self.evidence_class,
        }


def stable_identity(value: Any) -> str:
    """The canonical sha256 of a JSON value (Keystone's one identity hash)."""
    return canonical_hash(value)


def json_safe(value: Any) -> Any:
    """A dataclass or mapping as plain JSON (helper for records)."""
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    return value


__all__ = [
    "AGENT_OUTCOMES",
    "ComponentGraph",
    "ConfigError",
    "EvidenceClass",
    "KeystoneError",
    "KeystoneUnitKey",
    "Outcome",
    "OutcomeDetail",
    "PAIR_FIELDS",
    "RETRYABLE_OUTCOMES",
    "SHA256",
    "Stage",
    "UNIT_ID",
    "UNIT_KEY_FIELDS",
    "json_safe",
    "stable_identity",
    "stable_reason",
]
