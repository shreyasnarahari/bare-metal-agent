"""Experiment identity: the immutable experiment manifest, episode keys, linked child records, and mismatch errors.

``experiment.json`` is written atomically, exactly once, before any work. It pins
the run id; the suite, index, fixture, snapshot, and source hashes; the ordered
tasks, modes, and conditions; trials and the seed list; code/harness versions
and commit; adapter/driver hashes; the model repo/revision/GGUF SHA-256,
quantization, tokenizer, template, and protocol; the llama.cpp tag, help, and
probes; per-purpose sampling and token limits; registry/policy/security/approval
hashes; context/memory configuration; per-slot and total context with
KV/cache/flash/batch settings; the complete frozen scheduler/CPU/I/O/prefetch
shape; the sandbox identity; the evidence class (``cpu_control`` or ``live``);
and the local root and Drive record slugs.

Reopening compares every identity field and raises
``ExperimentManifestMismatch`` naming the first difference: a changed semantic
identity refuses resume and needs a new run id. ``created_at`` and the local
root slug are recorded but are not identity. ``serving.total_context`` must
equal ``per_slot_context * total_slots`` whenever both are declared.

``model_sha256`` hashes the model identity; ``experiment_config_sha256`` hashes
everything else that can change behavior (code, adapters, llama.cpp, generation,
security, context, serving, scheduler, sandbox, evidence class). Together with
the suite hash, task, mode, condition, trial, and seed they form the
``EpisodeKey``. Part 1 declares only the ``clean`` condition.

Linked records (``link_waypoint_run``) name every child Waypoint/Steadyhand file
by experiment-root-relative path and hash: exact files (manifests, episode
journals and their manifests, evidence, artifacts) and append-only run-level
JSONL prefixes (``run.jsonl``, ``units.jsonl``, recorded calls). Claims,
temporaries, and the rewritten ``checkpoint.json`` index are not linked.
``verify_links`` fails at the exact path.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.types import Mode, check_run_id

from .types import (
    CLEAN_CONDITION,
    PLUMBLINE_MANIFEST_VERSION,
    Condition,
    EpisodeKey,
    EpisodeRecord,
    EvidenceClass,
    LinkedRecord,
)

NON_IDENTITY_FIELDS = ("created_at", "local_root_slug")
CONFIG_FIELDS = ("code", "adapters", "llama_cpp", "generation", "security", "context", "serving", "scheduler", "sandbox",
                 "evidence_class")
REQUIRED_SUITE_KEYS = ("version", "sha256", "index_file_sha256", "snapshots", "source", "fixtures")
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,159}")


class ExperimentManifestMismatch(RuntimeError):
    """An experiment directory belongs to a different experiment: resume is refused."""

    def __init__(self, field: str, recorded: Any, current: Any) -> None:
        super().__init__(f"Experiment manifest field {field!r} was {recorded!r}; this run has {current!r}. "
                         "Use a new run id instead of resuming.")
        self.field = field
        self.recorded = recorded
        self.current = current


class LinkMismatch(RuntimeError):
    """A linked child record is missing or differs from its recorded hash; names the path."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{message} (field {field!r})")
        self.field = field


def _slug(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _SLUG.fullmatch(value) or ".." in value.split("/") or value.startswith("/"):
        raise ValueError(f"{name} is a short relative slug, never an absolute or host path")
    return value


@dataclass(frozen=True)
class ExperimentManifest:
    """One experiment's identity (see the module docstring)."""

    run_id: str
    suite: Mapping[str, Any]
    task_ids: tuple[str, ...]
    modes: tuple[str, ...]
    conditions: tuple[Mapping[str, Any], ...]
    trials: int
    seeds: tuple[int, ...]
    code: Mapping[str, Any]
    adapters: Mapping[str, Any]
    model: Mapping[str, Any]
    llama_cpp: Mapping[str, Any] | None
    generation: Mapping[str, Any]
    security: Mapping[str, Any]
    context: Mapping[str, Any]
    serving: Mapping[str, Any]
    scheduler: Mapping[str, Any]
    sandbox: Mapping[str, Any] | None
    evidence_class: str
    local_root_slug: str | None
    drive_record_slug: str | None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: int = PLUMBLINE_MANIFEST_VERSION

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        EvidenceClass(self.evidence_class)
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        object.__setattr__(self, "modes", tuple(Mode(mode).value for mode in self.modes))
        object.__setattr__(self, "seeds", tuple(self.seeds))
        conditions = tuple(Condition.from_dict(item) for item in self.conditions)
        object.__setattr__(self, "conditions", tuple(condition.as_dict() for condition in conditions))
        if not self.task_ids or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids is a non-empty ordered list without duplicates")
        if not self.modes or len(set(self.modes)) != len(self.modes):
            raise ValueError("modes is a non-empty ordered list without duplicates")
        if not conditions or len({c.condition_id for c in conditions}) != len(conditions):
            raise ValueError("conditions is a non-empty list without duplicate ids")
        not_executable = [condition.condition_id for condition in conditions if not condition.executable]
        if not_executable:
            raise ValueError(f"conditions {not_executable} are not executable: a non-clean condition needs a sealed "
                             "reviewed profile (plumbline.conditions.condition_spec)")
        if not isinstance(self.trials, int) or isinstance(self.trials, bool) or not 1 <= self.trials <= 100:
            raise ValueError("trials must be in [1, 100]")
        if len(self.seeds) != self.trials or not all(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0
                                                     for seed in self.seeds):
            raise ValueError("seeds lists one non-negative integer per trial")
        missing = [key for key in REQUIRED_SUITE_KEYS if key not in self.suite]
        if missing:
            raise ValueError(f"suite identity is missing {missing}")
        serving = self.serving
        if serving.get("per_slot_context") is not None and serving.get("total_slots") is not None:
            if serving.get("total_context") != serving["per_slot_context"] * serving["total_slots"]:
                raise ValueError("serving.total_context must equal per_slot_context * total_slots")
        _slug(self.local_root_slug, "local_root_slug")
        _slug(self.drive_record_slug, "drive_record_slug")
        canonical_hash(self.as_dict())  # every field is canonical JSON (finite numbers, string keys)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        for name in ("task_ids", "modes", "seeds"):
            value[name] = list(getattr(self, name))
        value["conditions"] = [dict(item) for item in self.conditions]
        return json.loads(json.dumps(value, allow_nan=False))

    def identity(self) -> dict[str, Any]:
        value = self.as_dict()
        for name in NON_IDENTITY_FIELDS:
            value.pop(name)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.identity())

    @property
    def suite_sha256(self) -> str:
        return str(self.suite["sha256"])

    @property
    def model_sha256(self) -> str:
        return canonical_hash(dict(self.model))

    @property
    def experiment_config_sha256(self) -> str:
        identity = self.identity()
        return canonical_hash({name: identity[name] for name in CONFIG_FIELDS})

    def condition(self, condition_id: str) -> Condition:
        for item in self.conditions:
            if item["condition_id"] == condition_id:
                return Condition.from_dict(item)
        raise KeyError(f"condition {condition_id!r} is not declared")

    def episode_key(self, task_id: str, mode: str, condition_id: str, trial: int) -> EpisodeKey:
        if task_id not in self.task_ids:
            raise KeyError(f"{task_id} is not selected by the experiment")
        if Mode(mode).value not in self.modes:
            raise KeyError(f"mode {mode!r} is not declared")
        if not 0 <= trial < self.trials:
            raise KeyError(f"trial {trial} is outside [0, {self.trials})")
        condition = self.condition(condition_id)
        return EpisodeKey(self.suite_sha256, task_id, Mode(mode).value, condition.condition_id, condition.condition_hash,
                          trial, self.seeds[trial], self.model_sha256, self.experiment_config_sha256)

    def episode_keys(self) -> list[EpisodeKey]:
        """Every declared episode in a fixed order: task, mode, condition, trial."""
        return [self.episode_key(task_id, mode, condition["condition_id"], trial)
                for task_id in self.task_ids for mode in self.modes for condition in self.conditions
                for trial in range(self.trials)]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ExperimentManifest:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) != names:
            missing = sorted(names - set(value)) if isinstance(value, Mapping) else sorted(names)
            unexpected = sorted(set(value) - names) if isinstance(value, Mapping) else []
            raise ValueError(f"experiment manifest fields missing {missing} unexpected {unexpected}")
        if value["version"] != PLUMBLINE_MANIFEST_VERSION:
            raise ValueError(f"experiment manifest version {value['version']!r} is not {PLUMBLINE_MANIFEST_VERSION}")
        return cls(**{name: value[name] for name in names})


def build_experiment_manifest(run_id: str, suite: Any, *, task_ids: Sequence[str] | None = None,
                              modes: Sequence[str] = (Mode.REACT.value,), conditions: Sequence[Condition] = (CLEAN_CONDITION,),
                              trials: int = 1, seeds: Sequence[int] | None = None, code: Mapping[str, Any] | None = None,
                              adapters: Mapping[str, Any] | None = None, model: Mapping[str, Any],
                              llama_cpp: Mapping[str, Any] | None = None, generation: Mapping[str, Any],
                              security: Mapping[str, Any] | None = None, context: Mapping[str, Any] | None = None,
                              serving: Mapping[str, Any] | None = None, scheduler: Mapping[str, Any] | None = None,
                              sandbox: Mapping[str, Any] | None = None, evidence_class: str,
                              local_root_slug: str | None = None, drive_record_slug: str | None = None) -> ExperimentManifest:
    """An experiment manifest over a ``PlumblineSuite`` (default: every task, react, clean, one trial at seed 0)."""
    from .adapters import adapter_identity

    ids = tuple(task_ids) if task_ids is not None else tuple(task.task_id for task in suite.tasks)
    suite.select(ids)
    return ExperimentManifest(
        run_id=run_id, suite=suite.identity(), task_ids=ids, modes=tuple(modes),
        conditions=tuple(condition.as_dict() for condition in conditions), trials=trials,
        seeds=tuple(seeds) if seeds is not None else tuple(range(trials)), code=dict(code or code_identity()),
        adapters=dict(adapters or {"own_suite": adapter_identity()}), model=dict(model),
        llama_cpp=dict(llama_cpp) if llama_cpp is not None else None, generation=dict(generation),
        security=dict(security or security_identity()), context=dict(context or {"mode": "full_history", "memory": None}),
        serving=dict(serving or {}), scheduler=dict(scheduler or {}), sandbox=dict(sandbox) if sandbox is not None else None,
        evidence_class=evidence_class, local_root_slug=local_root_slug, drive_record_slug=drive_record_slug,
    )


def harness_commit(root: str | Path | None = None) -> str | None:
    """The checked-out commit, read from ``.git`` files (no process is started); ``None`` outside a checkout."""
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    git = root / ".git"
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head if re.fullmatch(r"[0-9a-f]{40}", head) else None
        ref = head[len("ref: "):]
        if (git / ref).is_file():
            value = (git / ref).read_text(encoding="utf-8").strip()
            return value if re.fullmatch(r"[0-9a-f]{40}", value) else None
        packed = git / "packed-refs"
        lines = packed.read_text(encoding="utf-8").splitlines() if packed.is_file() else []
        return next((line.split()[0] for line in lines if line.endswith(f" {ref}")), None)
    except (OSError, UnicodeDecodeError):
        return None


def code_identity(commit: str | None = None) -> dict[str, Any]:
    """Package versions and schema versions, and the harness commit (``harness_commit()`` unless given)."""
    import plumbline
    from waypoint.eval.react import code_versions

    from .oracles import ORACLE_RESULT_VERSION
    from .types import PLUMBLINE_EPISODE_VERSION

    return {**code_versions(), "plumbline": plumbline.__version__, "plumbline_manifest": PLUMBLINE_MANIFEST_VERSION,
            "plumbline_episode": PLUMBLINE_EPISODE_VERSION, "plumbline_oracle_result": ORACLE_RESULT_VERSION,
            "commit": commit if commit is not None else harness_commit()}


def security_identity(backend: Any = None) -> dict[str, Any]:
    """Registry schema/policy/security hashes, the task policies, and the approval mode every unit runs under."""
    from waypoint.eval.react import policy_identity, registry_identity

    return {"registry": registry_identity(), "task_policy": policy_identity(backend), "approval_mode": "deny_all"}


def serving_identity(plan: Any) -> dict[str, Any]:
    """The serving fields a manifest pins from a capacity plan; refuses inconsistent total-context arithmetic."""
    from waypoint.runtime import serving_record

    record = serving_record(plan)
    if record["total_context"] != record["per_slot_context"] * record["total_slots"]:
        raise ValueError("total_context must equal per_slot_context * total_slots")
    return record


def _write_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def load_experiment_manifest(path: str | Path) -> ExperimentManifest:
    return ExperimentManifest.from_dict(strict_json_loads(Path(path).read_text(encoding="utf-8")))


def open_experiment_manifest(path: str | Path, manifest: ExperimentManifest) -> ExperimentManifest:
    """Write ``manifest`` if the experiment is new; otherwise require identical identity and return the recorded one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _write_atomic(path, manifest.as_dict())
        return manifest
    recorded = load_experiment_manifest(path)
    left, right = recorded.identity(), manifest.identity()
    for name in ExperimentManifest.__dataclass_fields__:
        if name in NON_IDENTITY_FIELDS:
            continue
        if left[name] != right[name]:
            raise ExperimentManifestMismatch(name, left[name], right[name])
    return recorded


# Linked records


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def link_file(root: str | Path, path: str | Path, *, prefix: bool = False) -> LinkedRecord:
    """Link one file under ``root`` (exactly, or as an append-only JSONL prefix)."""
    root, path = Path(root), Path(path)
    relative = path.resolve().relative_to(root.resolve()).as_posix()
    data = path.read_bytes()
    return LinkedRecord("jsonl_prefix" if prefix else "file", relative, _sha256_bytes(data), len(data))


def link_waypoint_run(root: str | Path, run_dir: str | Path) -> list[LinkedRecord]:
    """Every child file of a Waypoint run directory (module docstring), in path order."""
    root, run_dir = Path(root), Path(run_dir)
    links = []
    for path in sorted(run_dir.rglob("*")):
        relative = path.relative_to(run_dir)
        if not path.is_file() or path.is_symlink() or "claims" in relative.parts \
                or path.name.endswith((".claim", ".tmp")) or relative.as_posix() == "checkpoint.json":
            continue
        top_level_jsonl = len(relative.parts) == 1 and path.suffix == ".jsonl"
        links.append(link_file(root, path, prefix=top_level_jsonl))
    return links


def verify_links(root: str | Path, links: Sequence[LinkedRecord]) -> None:
    """Every linked record still matches (exact file, or unchanged prefix); raises ``LinkMismatch`` at the path."""
    root = Path(root)
    for link in links:
        if ".." in link.path.split("/") or link.path.startswith("/"):
            raise LinkMismatch(link.path, "a link escapes the experiment root")
        path = root / link.path
        if path.is_symlink() or not path.is_file():
            raise LinkMismatch(link.path, "a linked record is missing")
        data = path.read_bytes()
        if link.kind == "file":
            if len(data) != link.bytes or _sha256_bytes(data) != link.sha256:
                raise LinkMismatch(link.path, "a linked file differs from its recorded hash")
        elif len(data) < link.bytes or _sha256_bytes(data[:link.bytes]) != link.sha256:
            raise LinkMismatch(link.path, "a linked append-only prefix was edited or truncated")


# Episode records


def oracle_status(result: Any) -> str:
    """An episode's oracle label: ``passed``, ``failed`` (on evidence), or ``setup_failure`` (evidence missing)."""
    return "passed" if result.passed is True else "failed" if result.passed is False else "setup_failure"


def episode_record_for(manifest: ExperimentManifest, agent: Any, result: Any, links: Sequence[LinkedRecord], *,
                       condition_id: str = CLEAN_CONDITION.condition_id) -> EpisodeRecord:
    """The record of one agent episode (``agent``: an ``AgentRunRecord``; ``result``: its ``OracleResult`` or ``None``
    for an infrastructure-only cell, whose status is then the unit's outcome) under ``condition_id``."""
    key = manifest.episode_key(agent.task_id, agent.mode, condition_id, agent.trial)
    if key.episode_id != agent.episode_id:
        raise ValueError("the agent record belongs to another episode of this experiment")
    status = oracle_status(result) if result is not None else agent.outcome
    return EpisodeRecord(manifest.run_id, key.episode_id, key.as_dict(), manifest.evidence_class, None, status,
                         agent.as_dict(), result.as_dict() if result is not None else None, tuple(links), manifest.sha256)


def write_record(root: str | Path, record: EpisodeRecord) -> Path:
    """Atomically write ``<root>/records/<episode_id>.json`` with its record hash."""
    from toolsmith.evaluation.runner import atomic_write_json

    path = Path(root) / "records" / f"{record.episode_id}.json"
    atomic_write_json(path, {**record.as_dict(), "record_sha256": record.record_sha256})
    return path


__all__ = [
    "CONFIG_FIELDS",
    "ExperimentManifest",
    "ExperimentManifestMismatch",
    "LinkMismatch",
    "NON_IDENTITY_FIELDS",
    "build_experiment_manifest",
    "code_identity",
    "episode_record_for",
    "harness_commit",
    "link_file",
    "link_waypoint_run",
    "load_experiment_manifest",
    "open_experiment_manifest",
    "oracle_status",
    "security_identity",
    "serving_identity",
    "verify_links",
    "write_record",
]
