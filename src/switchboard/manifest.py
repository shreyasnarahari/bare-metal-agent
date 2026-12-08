"""Team identity: the team spec, the immutable team manifest, and the team episode key.

``team.json`` is written atomically, exactly once, before any work. It pins the
run id; the suite (version and hash), task, topology, trial, and seed; code,
schema, and adapter (actor source) hashes; the model, GGUF, tokenizer,
template, and protocol; llama.cpp capabilities; generation settings and the
equal-token budget; registry/policy/security hashes; per-slot and total context
with KV/flash/batch settings (``total_context = per_slot_context *
total_slots`` whenever declared); the complete frozen runtime record; the team
spec (agents, roles, parents, actor kinds and configs, budgets, mailbox bounds,
payload cap, concurrency, checkpoint cadence, deadlines, and task input);
message/journal/manifest/checkpoint versions and the artifact/ledger versions
once introduced (``None`` in part 1); the evidence class; and the local and
Drive slugs.

Reopening compares every semantic field and raises ``TeamManifestMismatch``
naming the first differing field (as a ``/``-separated path): a changed
identity refuses resume and needs a new run id. ``created_at`` and the local
root slug are recorded but are not identity.

``model_sha256`` hashes the model identity and ``team_config_sha256``
everything else that can change behavior; with the suite hash, task, topology,
trial, and seed they form the ``TeamEpisodeKey``, whose hash names the team id.
Part 1 admits only the ``kernel_control`` topology.
"""

from __future__ import annotations

import json
import math
import os
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from .agents import AgentBudget, agent_manifest_sha256
from .mailbox import MailboxBounds
from .messages import MAX_PAYLOAD_BYTES, check_payload
from .types import (
    CHECKPOINT_VERSION,
    MESSAGE_VERSION,
    ROLE_NAME,
    TASK_ID,
    TEAM_JOURNAL_VERSION,
    TEAM_MANIFEST_VERSION,
    MessageKind,
    SwitchboardError,
    TeamEpisodeKey,
    check_agent_id,
    check_count,
    check_run_id,
    check_topology,
)

EVIDENCE_CLASSES = ("cpu_control", "live_unscored", "live")
NON_IDENTITY_FIELDS = ("created_at", "local_root_slug")
CONFIG_FIELDS = ("code", "adapters", "llama_cpp", "generation", "security", "serving", "runtime", "team", "versions",
                 "evidence_class")
MAX_AGENTS = 1024
MAX_RUNNING = 64
INITIAL_KINDS = (MessageKind.BRIEF.value, MessageKind.QUESTION.value)
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,159}")


def schema_versions(*, orchestrator: bool = False) -> dict[str, Any]:
    return {"manifest": TEAM_MANIFEST_VERSION, "journal": TEAM_JOURNAL_VERSION, "message": MESSAGE_VERSION,
            "checkpoint": CHECKPOINT_VERSION, "artifact": 1 if orchestrator else None,
            "ledger": 1 if orchestrator else None}


def _slug(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _SLUG.fullmatch(value) or ".." in value.split("/") or value.startswith("/"):
        raise SwitchboardError(f"{name} is a short relative slug, never an absolute or host path", field=name)
    return value


def _timeout(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 86400:
        raise SwitchboardError("a deadline is a positive number of seconds (at most a day) or null", field=name)
    return float(value)


@dataclass(frozen=True)
class AgentSpec:
    """One agent of a team spec: identity, role, parent, actor kind and its JSON config, and budget."""

    agent_id: str
    role: str
    parent_id: str | None
    actor: str
    config: Mapping[str, Any] = field(default_factory=dict)
    budget: AgentBudget = field(default_factory=AgentBudget)

    def __post_init__(self) -> None:
        check_agent_id(self.agent_id)
        if not isinstance(self.role, str) or not ROLE_NAME.fullmatch(self.role):
            raise SwitchboardError("role is a lowercase identifier", field="role")
        if self.parent_id is not None:
            check_agent_id(self.parent_id, field="parent_id")
        if not isinstance(self.actor, str) or not ROLE_NAME.fullmatch(self.actor):
            raise SwitchboardError("actor is a registered actor kind name", field="actor")
        check_payload(self.config)  # bounded JSON without secrets or forbidden keys
        object.__setattr__(self, "config", json.loads(json.dumps(dict(self.config), sort_keys=True)))
        if isinstance(self.budget, Mapping):
            object.__setattr__(self, "budget", AgentBudget.from_dict(self.budget))

    def as_dict(self) -> dict[str, Any]:
        return {"agent_id": self.agent_id, "role": self.role, "parent_id": self.parent_id, "actor": self.actor,
                "config": dict(self.config), "budget": self.budget.as_dict()}

    @property
    def manifest_sha256(self) -> str:
        return agent_manifest_sha256(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentSpec:
        names = {"agent_id", "role", "parent_id", "actor", "config", "budget"}
        if not isinstance(value, Mapping) or set(value) != names:
            raise SwitchboardError(f"an agent spec is exactly {sorted(names)}", field="agents")
        return cls(value["agent_id"], value["role"], value["parent_id"], value["actor"], value["config"],
                   AgentBudget.from_dict(value["budget"]))


@dataclass(frozen=True)
class InitialMessage:
    """Task input the kernel sends (trusted) when the team starts."""

    recipient: str
    kind: str
    payload: Mapping[str, Any]
    correlation_id: str | None = None

    def __post_init__(self) -> None:
        check_agent_id(self.recipient, field="initial/recipient")
        if self.kind not in INITIAL_KINDS:
            raise SwitchboardError(f"initial messages are one of {INITIAL_KINDS}", field="initial/kind")
        check_payload(self.payload)
        object.__setattr__(self, "payload", json.loads(json.dumps(dict(self.payload), sort_keys=True)))

    def as_dict(self) -> dict[str, Any]:
        return {"recipient": self.recipient, "kind": self.kind, "payload": dict(self.payload),
                "correlation_id": self.correlation_id}


@dataclass(frozen=True)
class TeamSpec:
    """Everything the kernel needs to (re)build a team (module docstring). Semantic: part of the manifest."""

    agents: tuple[AgentSpec, ...]
    initial: tuple[InitialMessage, ...]
    mailbox: MailboxBounds = field(default_factory=MailboxBounds)
    payload_limit: int = MAX_PAYLOAD_BYTES
    max_running: int = 1
    checkpoint_every: int = 0
    send_timeout_s: float | None = None
    team_timeout_s: float | None = None

    def __post_init__(self) -> None:
        agents = tuple(AgentSpec.from_dict(agent) if isinstance(agent, Mapping) else agent for agent in self.agents)
        initial = tuple(InitialMessage(**item) if isinstance(item, Mapping) else item for item in self.initial)
        object.__setattr__(self, "agents", agents)
        object.__setattr__(self, "initial", initial)
        if isinstance(self.mailbox, Mapping):
            object.__setattr__(self, "mailbox", MailboxBounds.from_dict(self.mailbox))
        if not 1 <= len(agents) <= MAX_AGENTS:
            raise SwitchboardError(f"a team has 1 to {MAX_AGENTS} agents", field="agents")
        seen: set[str] = set()
        roots = 0
        for agent in agents:
            if agent.agent_id in seen:
                raise SwitchboardError(f"agent {agent.agent_id} appears twice", field="agents")
            if agent.parent_id is None:
                roots += 1
            elif agent.parent_id not in seen:
                raise SwitchboardError(f"parent {agent.parent_id} must precede {agent.agent_id}", field="agents")
            seen.add(agent.agent_id)
        if roots != 1:
            raise SwitchboardError("a team has exactly one root", field="agents")
        if not initial or any(item.recipient not in seen for item in initial):
            raise SwitchboardError("task input goes to registered agents (at least one message)", field="initial")
        if not 1 <= check_count(self.payload_limit, "payload_limit", minimum=1) <= MAX_PAYLOAD_BYTES:
            raise SwitchboardError(f"payload_limit is at most {MAX_PAYLOAD_BYTES}", field="payload_limit")
        if not 1 <= check_count(self.max_running, "max_running", minimum=1) <= MAX_RUNNING:
            raise SwitchboardError(f"max_running is at most {MAX_RUNNING}", field="max_running")
        check_count(self.checkpoint_every, "checkpoint_every")
        object.__setattr__(self, "send_timeout_s", _timeout(self.send_timeout_s, "send_timeout_s"))
        object.__setattr__(self, "team_timeout_s", _timeout(self.team_timeout_s, "team_timeout_s"))

    @property
    def root_id(self) -> str:
        return next(agent.agent_id for agent in self.agents if agent.parent_id is None)

    def agent(self, agent_id: str) -> AgentSpec:
        return next(agent for agent in self.agents if agent.agent_id == agent_id)

    def as_dict(self) -> dict[str, Any]:
        return {"agents": [agent.as_dict() for agent in self.agents], "initial": [item.as_dict() for item in self.initial],
                "mailbox": self.mailbox.as_dict(), "payload_limit": self.payload_limit, "max_running": self.max_running,
                "checkpoint_every": self.checkpoint_every, "send_timeout_s": self.send_timeout_s,
                "team_timeout_s": self.team_timeout_s}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TeamSpec:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) != names:
            raise SwitchboardError(f"a team spec is exactly {sorted(names)}", field="team")
        return cls(**{name: value[name] for name in names})


class TeamManifestMismatch(RuntimeError):
    """A run directory belongs to a different team run: resume is refused (names the first differing field)."""

    def __init__(self, field: str, recorded: Any, current: Any) -> None:
        super().__init__(f"Team manifest field {field!r} was {_short(recorded)}; this run has {_short(current)}. "
                         "Use a new run id instead of resuming.")
        self.field = field
        self.recorded = recorded
        self.current = current


def _short(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= 160 else text[:157] + "..."


def first_mismatch(left: Any, right: Any, path: str = "") -> tuple[str, Any, Any] | None:
    """The first differing path between two JSON values (sorted keys, ``/``-separated), with both values."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}/{key}".lstrip("/"), left.get(key), right.get(key)
            found = first_mismatch(left[key], right[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        for index in range(max(len(left), len(right))):
            if index >= len(left) or index >= len(right):
                return f"{path}/{index}".lstrip("/"), left[index] if index < len(left) else None, \
                    right[index] if index < len(right) else None
            found = first_mismatch(left[index], right[index], f"{path}/{index}")
            if found is not None:
                return found
        return None
    if left != right or type(left) is not type(right):
        return path.lstrip("/") or "manifest", left, right
    return None


@dataclass(frozen=True)
class TeamManifest:
    """One team run's identity (module docstring)."""

    run_id: str
    suite: Mapping[str, Any]
    task_id: str
    topology: str
    trial: int
    seed: int
    code: Mapping[str, Any]
    adapters: Mapping[str, Any]
    model: Mapping[str, Any]
    llama_cpp: Mapping[str, Any] | None
    generation: Mapping[str, Any]
    security: Mapping[str, Any]
    serving: Mapping[str, Any]
    runtime: Mapping[str, Any]
    team: Mapping[str, Any]
    versions: Mapping[str, Any]
    evidence_class: str
    local_root_slug: str | None
    drive_record_slug: str | None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: int = TEAM_MANIFEST_VERSION

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        if not isinstance(self.suite, Mapping) or not {"version", "sha256"} <= set(self.suite):
            raise SwitchboardError("suite names at least its version and sha256", field="suite")
        if not isinstance(self.task_id, str) or not TASK_ID.fullmatch(self.task_id):
            raise SwitchboardError("task_id is a lowercase identifier", field="task_id")
        check_topology(self.topology)
        check_count(self.trial, "trial")
        check_count(self.seed, "seed")
        if self.evidence_class not in EVIDENCE_CLASSES:
            raise SwitchboardError(f"evidence_class is one of {EVIDENCE_CLASSES}", field="evidence_class")
        if self.version != TEAM_MANIFEST_VERSION:
            raise SwitchboardError(f"team manifest version {self.version!r} is not {TEAM_MANIFEST_VERSION}",
                                   field="version")
        orchestration = self.security.get("switchboard_orchestrator")
        if self.topology == "orchestrator":
            from .orchestrator import orchestration_security

            if orchestration != orchestration_security() or self.security.get("switchboard_worker") is None:
                from .types import Unsupported
                raise Unsupported("orchestrator requires a pinned supervised configuration", field="topology")
        elif orchestration is not None:
            raise SwitchboardError("orchestration security requires the orchestrator topology", field="security")
        expected_versions = schema_versions(orchestrator=orchestration is not None)
        if dict(self.versions) != expected_versions:
            raise SwitchboardError(f"versions must be {expected_versions}", field="versions")
        serving = self.serving
        if serving.get("per_slot_context") is not None and serving.get("total_slots") is not None:
            if serving.get("total_context") != serving["per_slot_context"] * serving["total_slots"]:
                raise SwitchboardError("serving.total_context must equal per_slot_context * total_slots",
                                       field="serving/total_context")
        TeamSpec.from_dict(self.team)
        _slug(self.local_root_slug, "local_root_slug")
        _slug(self.drive_record_slug, "drive_record_slug")
        canonical_hash(self.as_dict())  # canonical JSON only (finite numbers, string keys)

    def as_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), allow_nan=False))

    def identity(self) -> dict[str, Any]:
        value = self.as_dict()
        for name in NON_IDENTITY_FIELDS:
            value.pop(name)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.identity())

    @property
    def model_sha256(self) -> str:
        return canonical_hash(dict(self.model))

    @property
    def team_config_sha256(self) -> str:
        identity = self.identity()
        return canonical_hash({name: identity[name] for name in CONFIG_FIELDS})

    @property
    def episode_key(self) -> TeamEpisodeKey:
        return TeamEpisodeKey(str(self.suite["sha256"]), self.task_id, self.topology, self.trial, self.seed,
                              self.model_sha256, self.team_config_sha256)

    @property
    def team_id(self) -> str:
        return self.episode_key.team_id

    @property
    def team_spec(self) -> TeamSpec:
        return TeamSpec.from_dict(self.team)

    @property
    def runtime_sha256(self) -> str:
        return canonical_hash(dict(self.runtime))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TeamManifest:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) != names:
            missing = sorted(names - set(value)) if isinstance(value, Mapping) else sorted(names)
            unexpected = sorted(set(value) - names) if isinstance(value, Mapping) else []
            raise SwitchboardError(f"team manifest fields missing {missing} unexpected {unexpected}", field="manifest")
        return cls(**{name: value[name] for name in names})


def build_team_manifest(run_id: str, *, suite: Mapping[str, Any], task_id: str, team: TeamSpec,
                        adapters: Mapping[str, Any], topology: str = "kernel_control", trial: int = 0, seed: int = 0,
                        code: Mapping[str, Any] | None = None, model: Mapping[str, Any] | None = None,
                        llama_cpp: Mapping[str, Any] | None = None, generation: Mapping[str, Any] | None = None,
                        security: Mapping[str, Any] | None = None, serving: Mapping[str, Any] | None = None,
                        runtime: Mapping[str, Any] | None = None, evidence_class: str = "cpu_control",
                        local_root_slug: str | None = None, drive_record_slug: str | None = None) -> TeamManifest:
    """A manifest with part 1 defaults: scripted replay-stub model, no serving, no runtime (CPU control)."""
    return TeamManifest(
        run_id=run_id, suite=dict(suite), task_id=task_id, topology=topology, trial=trial, seed=seed,
        code=dict(code if code is not None else code_identity()), adapters=dict(adapters),
        model=dict(model if model is not None else {"profile": "replay_stub", "model": "scripted"}),
        llama_cpp=dict(llama_cpp) if llama_cpp is not None else None,
        generation=dict(generation if generation is not None else {"equal_token_budget": None}),
        security=dict(security if security is not None else {}), serving=dict(serving or {}),
        runtime=dict(runtime or {}), team=team.as_dict(), versions=schema_versions(orchestrator=topology == "orchestrator"), evidence_class=evidence_class,
        local_root_slug=local_root_slug, drive_record_slug=drive_record_slug,
    )


def code_identity(commit: str | None = None) -> dict[str, Any]:
    """Package and schema versions plus the harness commit (Plumbline's identity with Switchboard's added)."""
    import switchboard
    from plumbline.manifest import code_identity as plumbline_code_identity

    return {**plumbline_code_identity(commit), "switchboard": switchboard.__version__,
            "switchboard_schemas": schema_versions()}


def _write_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(value), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def load_team_manifest(path: str | Path) -> TeamManifest:
    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:  # a torn or edited manifest refuses everything after it
        raise SwitchboardError(f"the team manifest is not strict JSON: {type(exc).__name__}", field="manifest") from None
    return TeamManifest.from_dict(value)


def open_team_manifest(path: str | Path, manifest: TeamManifest) -> TeamManifest:
    """Write ``manifest`` if the run is new; otherwise require identical identity and return the recorded one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _write_atomic(path, manifest.as_dict())
        return manifest
    recorded = load_team_manifest(path)
    found = first_mismatch(recorded.identity(), manifest.identity())
    if found is not None:
        raise TeamManifestMismatch(*found)
    return recorded


def suite_identity(name: str, scenarios: Sequence[Mapping[str, Any]] | Mapping[str, Any]) -> dict[str, Any]:
    """A control suite's identity: its version name and the hash of its scenario definitions."""
    return {"version": name, "sha256": canonical_hash(scenarios)}


__all__ = [
    "AgentSpec",
    "CONFIG_FIELDS",
    "EVIDENCE_CLASSES",
    "InitialMessage",
    "MAX_AGENTS",
    "NON_IDENTITY_FIELDS",
    "TeamManifest",
    "TeamManifestMismatch",
    "TeamSpec",
    "build_team_manifest",
    "code_identity",
    "first_mismatch",
    "load_team_manifest",
    "open_team_manifest",
    "schema_versions",
    "suite_identity",
]
