"""Plumbline value types: condition kinds, episode identity, episode records, evidence classes, and diagnostics.

An *episode* is one scored attempt slot of an experiment:
``(suite_sha256, task_id, mode, condition_id, condition_hash, trial, seed,
model_sha256, experiment_config_sha256)``. Its id is ``pl_`` plus a hash of
those nine values, so the same episode in the same experiment always maps to
the same records, and any change to the suite, condition, model, or frozen
configuration is a different episode. Plumbline keeps its own key because it
adds condition and trial; Waypoint's ``UnitKey`` and ``variant`` are never
overloaded.

Part 1 executed only the ``clean`` condition; part 4 executes all four kinds.
A non-clean condition is executable only when its parameters carry a sealed,
reviewed profile (built by ``plumbline.conditions.condition_spec``); anything
else is refused, never treated as clean.

``EpisodeRecord`` is the versioned evidence for one episode or control: its key,
the evidence class (``cpu_control`` or ``live``), the agent run (if any), the
oracle result, and every linked child record by path and hash. Local paths and
timestamps are operational fields, never semantic identity.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from waypoint.types import Mode

PLUMBLINE_MANIFEST_VERSION = 1
PLUMBLINE_EPISODE_VERSION = 1
CORE_SUITE_VERSION = "plumbline_core_v1"
_HASH = re.compile(r"[0-9a-f]{64}")
_TASK_ID = re.compile(r"wp_[a-z0-9_]{1,60}")
_VARIANT = re.compile(r"[a-z][a-z0-9_-]{0,47}")
_EPISODE_ID = re.compile(r"pl_[0-9a-f]{24}")
MAX_TRIALS = 1000
MAX_MESSAGE_CHARS = 240


class ConditionKind(str, Enum):
    """The four high-level condition kinds (part 4 executes all four through reviewed profiles)."""

    CLEAN = "clean"
    FAULT = "fault"
    ENV_PERTURB = "env-perturb"
    PROMPT_PERTURB = "prompt-perturb"


EXECUTABLE_CONDITION_KINDS = frozenset(ConditionKind)


def sealed_profile(value: Any) -> bool:
    """Whether ``value`` is a reviewed condition profile whose ``profile_sha256`` matches its content."""
    if not isinstance(value, Mapping) or not isinstance(value.get("profile_sha256"), str):
        return False
    body = {key: item for key, item in value.items() if key != "profile_sha256"}
    return canonical_hash(body) == value["profile_sha256"]


class EvidenceClass(str, Enum):
    """Where evidence came from. CPU controls never become live evidence by being copied."""

    CPU_CONTROL = "cpu_control"
    LIVE = "live"


class ControlKind(str, Enum):
    """Harness controls. None of them is a model accuracy result."""

    REFERENCE = "reference"  # the source reference trajectory: proves the task is solvable
    NULL = "null"  # no model call and no tool effect: proves the oracle is not vacuous
    COIN_FLIP = "coin_flip"  # seeded Bernoulli outcomes: checks part 3's estimators only


@dataclass(frozen=True)
class Problem:
    """One diagnostic: which task (or ``None`` for the suite), which field, a stable code, and a value-free message."""

    task_id: str | None
    field: str
    code: str
    message: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "message", str(self.message)[:MAX_MESSAGE_CHARS])

    def as_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "field": self.field, "code": self.code, "message": self.message}

    def __str__(self) -> str:
        return f"{self.task_id or '-'}:{self.field}: {self.code}: {self.message}"


@dataclass(frozen=True)
class Condition:
    """One executable condition: a kind, a variant within it, and its declared parameters (hashed)."""

    kind: str
    variant: str
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        kind = ConditionKind(self.kind)
        object.__setattr__(self, "kind", kind.value)
        if not isinstance(self.variant, str) or not _VARIANT.fullmatch(self.variant):
            raise ValueError("a condition variant is a short lowercase label")
        if kind is ConditionKind.CLEAN and (self.variant != "clean" or self.parameters):
            raise ValueError("the clean condition is exactly kind=clean, variant=clean, no parameters")
        object.__setattr__(self, "parameters", dict(self.parameters))

    @property
    def condition_id(self) -> str:
        return "clean" if self.kind == ConditionKind.CLEAN.value else f"{self.kind}:{self.variant}"

    @property
    def condition_hash(self) -> str:
        return canonical_hash({"version": 1, "kind": self.kind, "variant": self.variant,
                               "parameters": dict(self.parameters)})

    @property
    def executable(self) -> bool:
        """Clean, or a non-clean kind whose parameters embed a sealed reviewed profile (``condition_spec``)."""
        if ConditionKind(self.kind) not in EXECUTABLE_CONDITION_KINDS:
            return False
        return self.kind == ConditionKind.CLEAN.value or sealed_profile(self.parameters.get("profile"))

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "variant": self.variant, "parameters": dict(self.parameters),
                "condition_id": self.condition_id, "condition_hash": self.condition_hash}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Condition:
        if not isinstance(value, Mapping) or set(value) - {"kind", "variant", "parameters", "condition_id", "condition_hash"}:
            raise ValueError("a condition has kind, variant, and parameters")
        condition = cls(value["kind"], value["variant"], dict(value.get("parameters") or {}))
        for name in ("condition_id", "condition_hash"):
            if name in value and value[name] != getattr(condition, name):
                raise ValueError(f"condition {name} does not match its kind, variant, and parameters")
        return condition


CLEAN_CONDITION = Condition(ConditionKind.CLEAN.value, "clean")


@dataclass(frozen=True)
class EpisodeKey:
    """The nine values that identify an episode (see the module docstring)."""

    suite_sha256: str
    task_id: str
    mode: str
    condition_id: str
    condition_hash: str
    trial: int
    seed: int
    model_sha256: str
    experiment_config_sha256: str

    def __post_init__(self) -> None:
        for name in ("suite_sha256", "condition_hash", "model_sha256", "experiment_config_sha256"):
            if not isinstance(getattr(self, name), str) or not _HASH.fullmatch(getattr(self, name)):
                raise ValueError(f"{name} must be a sha256 hex digest")
        if not isinstance(self.task_id, str) or not _TASK_ID.fullmatch(self.task_id):
            raise ValueError("task_id is not a Plumbline-core task id")
        Mode(self.mode)
        if not isinstance(self.condition_id, str) or not self.condition_id or len(self.condition_id) > 64:
            raise ValueError("condition_id must be a short label")
        for name, upper in (("trial", MAX_TRIALS), ("seed", 2**63)):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < upper:
                raise ValueError(f"{name} must be a non-negative integer below {upper}")

    @property
    def episode_id(self) -> str:
        return "pl_" + canonical_hash(asdict(self))[:24]

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "episode_id": self.episode_id}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EpisodeKey:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) - names - {"episode_id"} or names - set(value):
            raise ValueError("an episode key has exactly its nine fields (and its episode_id)")
        key = cls(**{name: value[name] for name in names})
        if "episode_id" in value and value["episode_id"] != key.episode_id:
            raise ValueError("episode_id does not match the key")
        return key


def check_episode_id(episode_id: str) -> str:
    if not isinstance(episode_id, str) or not _EPISODE_ID.fullmatch(episode_id):
        raise ValueError("an episode id is pl_ followed by 24 hex digits")
    return episode_id


LINK_KINDS = ("file", "jsonl_prefix")


@dataclass(frozen=True)
class LinkedRecord:
    """A child record (Waypoint/Steadyhand manifest, journal, evidence, or artifact) by root-relative path and hash.

    ``file``: the whole file has exactly ``bytes`` bytes and this hash. ``jsonl_prefix``: an append-only run-level
    JSONL file (``run.jsonl``, ``units.jsonl``, recorded calls) whose first ``bytes`` bytes have this hash; later
    appends by other episodes keep the link valid, while any edit of the linked prefix breaks it."""

    kind: str
    path: str
    sha256: str
    bytes: int

    def __post_init__(self) -> None:
        if self.kind not in LINK_KINDS:
            raise ValueError(f"a link kind is one of {LINK_KINDS}")
        if not isinstance(self.bytes, int) or isinstance(self.bytes, bool) or self.bytes < 0:
            raise ValueError("a linked record has a non-negative byte count")
        if not _HASH.fullmatch(self.sha256):
            raise ValueError("a linked record has a sha256 hex digest")
        if not isinstance(self.path, str) or not self.path or self.path.startswith("/") or ".." in self.path.split("/"):
            raise ValueError("a linked record path is relative to the experiment root")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> LinkedRecord:
        if not isinstance(value, Mapping) or set(value) != {"kind", "path", "sha256", "bytes"}:
            raise ValueError("a linked record has exactly kind, path, sha256, bytes")
        return cls(**dict(value))


EPISODE_RECORD_FIELDS = ("version", "run_id", "episode_id", "key", "evidence_class", "control", "status",
                         "agent", "oracle", "links", "manifest_sha256")


@dataclass(frozen=True)
class EpisodeRecord:
    """Versioned evidence for one episode or control (see the module docstring).

    ``status`` is the control/episode verdict label (for example ``passed``, ``rejected``, ``untested``,
    ``unsupported``), never a model score. ``oracle`` is an ``OracleResult`` dict (``None`` when no oracle applies,
    such as an untested or unsupported cell), or for a null control the per-ending results."""

    run_id: str
    episode_id: str
    key: Mapping[str, Any]
    evidence_class: str
    control: str | None
    status: str
    agent: Mapping[str, Any] | None
    oracle: Mapping[str, Any] | None
    links: Sequence[LinkedRecord]
    manifest_sha256: str
    version: int = PLUMBLINE_EPISODE_VERSION

    def __post_init__(self) -> None:
        check_episode_id(self.episode_id)
        EvidenceClass(self.evidence_class)
        if self.control is not None:
            ControlKind(self.control)
        if EpisodeKey.from_dict(self.key).episode_id != self.episode_id:
            raise ValueError("the record's key does not hash to its episode_id")
        if not _HASH.fullmatch(self.manifest_sha256):
            raise ValueError("manifest_sha256 must be a sha256 hex digest")
        object.__setattr__(self, "links", tuple(self.links))

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "run_id": self.run_id, "episode_id": self.episode_id, "key": dict(self.key),
                "evidence_class": self.evidence_class, "control": self.control, "status": self.status,
                "agent": dict(self.agent) if self.agent is not None else None,
                "oracle": dict(self.oracle) if self.oracle is not None else None,
                "links": [link.as_dict() for link in self.links], "manifest_sha256": self.manifest_sha256}

    @property
    def record_sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EpisodeRecord:
        if not isinstance(value, Mapping):
            raise ValueError("an episode record is an object")
        unknown = set(value) - set(EPISODE_RECORD_FIELDS) - {"record_sha256"}
        missing = set(EPISODE_RECORD_FIELDS) - set(value)
        if unknown or missing:
            raise ValueError(f"episode record fields missing {sorted(missing)} unexpected {sorted(unknown)}")
        if value["version"] != PLUMBLINE_EPISODE_VERSION:
            raise ValueError(f"episode record version {value['version']!r} is not {PLUMBLINE_EPISODE_VERSION}")
        record = cls(
            run_id=value["run_id"], episode_id=value["episode_id"], key=dict(value["key"]),
            evidence_class=value["evidence_class"], control=value["control"], status=value["status"],
            agent=value["agent"], oracle=value["oracle"], links=tuple(LinkedRecord.from_dict(item) for item in value["links"]),
            manifest_sha256=value["manifest_sha256"],
        )
        if "record_sha256" in value and value["record_sha256"] != record.record_sha256:
            raise ValueError("record_sha256 does not match the record")
        return record


__all__ = [
    "CLEAN_CONDITION",
    "CORE_SUITE_VERSION",
    "Condition",
    "ConditionKind",
    "ControlKind",
    "EPISODE_RECORD_FIELDS",
    "EXECUTABLE_CONDITION_KINDS",
    "EpisodeKey",
    "EpisodeRecord",
    "EvidenceClass",
    "LINK_KINDS",
    "LinkedRecord",
    "PLUMBLINE_EPISODE_VERSION",
    "PLUMBLINE_MANIFEST_VERSION",
    "Problem",
    "check_episode_id",
    "sealed_profile",
]
