"""Run identity: the run manifest, exclusive unit claims, and atomically updated unit checkpoints.

``manifest.json`` is written (atomically, exactly once) before any work. It
holds everything a run's records depend on: the suite path/hash and fixture
hashes, the selected task ids in order, mode, variants, repeats, code
versions, PlanIR/prompt/schema versions where they apply, the model
repo/revision/GGUF sha256, tokenizer/template/protocol, the llama.cpp tag and
capability probe, seed/temperature/max tokens, registry schema/policy/security
hashes, task policy and approval mode, per-slot and total context, KV/cache/
flash/batch settings, the complete frozen scheduler/CPU/I/O/prefetch
configuration, the sandbox backend identity (or none), the evidence kind, the
local artifact root, and the Drive record-root slug.

Reopening a run compares every identity field and raises
``RunManifestMismatch`` naming the first difference: a changed manifest
refuses resume rather than merging. ``created_at`` and the local artifact root
are recorded but are not identity.

A unit is claimed with an exclusive file (``claims/<unit_id>.claim``) so two
workers never run it. Each finished attempt is appended (fsynced) to
``units.jsonl``; ``checkpoint.json`` is an atomically rewritten index of the
latest attempt per unit with a revision counter. A unit counts as complete only
when its record exists, its child journal is finished and hash-identical, its
child manifest is completed and hash-identical, its evidence artifact (if any)
is hash-identical, and its replay was verified.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.json_utils import strict_json_loads
from toolsmith.recording import JsonlRecorder

from .types import UnitResult, check_run_id

WAYPOINT_MANIFEST_VERSION = 1
NON_IDENTITY_FIELDS = ("created_at", "local_artifact_root")
# Fields of the "run configuration": everything that can change a unit's behavior except the model and suite.
CONFIGURATION_FIELDS = (
    "mode", "code", "plan_ir", "prompt", "generation", "registry", "task_policy", "approval_mode", "recovery_policy",
    "budgets", "serving", "scheduler", "sandbox", "evidence",
)
EVIDENCE_KINDS = ("cpu_scripted_control_plane", "live")


class RunManifestMismatch(RuntimeError):
    """A run directory belongs to a different run: resume is refused."""

    def __init__(self, field: str, recorded: Any, current: Any) -> None:
        super().__init__(f"Run manifest field {field!r} was {recorded!r}; this run has {current!r}. "
                         "Use a new run id (a new labeled segment) instead of resuming.")
        self.field = field
        self.recorded = recorded
        self.current = current


class CheckpointError(RuntimeError):
    """A recorded unit's evidence is missing or differs from its record; names the unit and field."""

    def __init__(self, unit_id: str, field: str, message: str) -> None:
        super().__init__(f"unit {unit_id}: {message} (field {field!r})")
        self.unit_id = unit_id
        self.field = field


@dataclass(frozen=True)
class RunManifest:
    """One run's identity (see the module docstring)."""

    run_id: str
    suite: dict[str, Any]
    task_ids: tuple[str, ...]
    mode: str
    variants: tuple[str, ...] | None  # None: clean plus every declared fault variant
    repeats: int
    code: dict[str, Any]
    plan_ir: dict[str, Any] | None
    prompt: dict[str, Any]
    model: dict[str, Any]
    llama_cpp: dict[str, Any] | None
    generation: dict[str, Any]
    registry: dict[str, Any]
    task_policy: dict[str, Any]
    approval_mode: str
    recovery_policy: str
    budgets: dict[str, Any]
    serving: dict[str, Any]
    scheduler: dict[str, Any]
    sandbox: dict[str, Any] | None
    evidence: str
    fixtures: dict[str, Any]
    drive_record_root: str | None
    local_artifact_root: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: int = WAYPOINT_MANIFEST_VERSION

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        if self.evidence not in EVIDENCE_KINDS:
            raise ValueError(f"evidence must be one of {EVIDENCE_KINDS}")
        if not isinstance(self.repeats, int) or isinstance(self.repeats, bool) or not 1 <= self.repeats <= 100:
            raise ValueError("repeats must be in [1, 100]")
        if len(set(self.task_ids)) != len(self.task_ids) or not self.task_ids:
            raise ValueError("task_ids must be a non-empty list without duplicates")
        serving = self.serving
        if serving.get("per_slot_context") is not None and serving.get("total_slots") is not None:
            if serving.get("total_context") != serving["per_slot_context"] * serving["total_slots"]:
                raise ValueError("serving.total_context must equal per_slot_context * total_slots")
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        if self.variants is not None:
            object.__setattr__(self, "variants", tuple(self.variants))

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["task_ids"] = list(self.task_ids)
        value["variants"] = list(self.variants) if self.variants is not None else None
        return value

    def identity(self) -> dict[str, Any]:
        value = self.as_dict()
        for name in NON_IDENTITY_FIELDS:
            value.pop(name)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.identity())

    @property
    def model_identity(self) -> str:
        return canonical_hash(self.model)

    @property
    def configuration_sha256(self) -> str:
        value = self.as_dict()
        return canonical_hash({name: value[name] for name in CONFIGURATION_FIELDS})

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RunManifest:
        names = set(cls.__dataclass_fields__)
        unknown, missing = set(value) - names, names - set(value)
        if unknown or missing:
            raise ValueError(f"run manifest fields unknown {sorted(unknown)} missing {sorted(missing)}")
        data = dict(value)
        data["task_ids"] = tuple(data["task_ids"])
        if data["variants"] is not None:
            data["variants"] = tuple(data["variants"])
        if data["version"] != WAYPOINT_MANIFEST_VERSION:
            raise ValueError(f"run manifest version {data['version']!r} is not {WAYPOINT_MANIFEST_VERSION}")
        return cls(**data)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping) and value:
        flat: dict[str, Any] = {}
        for key, item in value.items():
            flat.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return flat
    return {prefix: value}


def manifest_difference(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> tuple[str, Any, Any] | None:
    """The first identity field (dotted path) where two manifests differ, or ``None``."""
    left, right = _flatten(dict(recorded)), _flatten(dict(current))
    for key in sorted(set(left) | set(right)):
        if left.get(key, "<absent>") != right.get(key, "<absent>"):
            return key, left.get(key, "<absent>"), right.get(key, "<absent>")
    return None


def load_run_manifest(path: str | Path) -> RunManifest:
    return RunManifest.from_dict(strict_json_loads(Path(path).read_text(encoding="utf-8")))


def open_run_manifest(path: str | Path, manifest: RunManifest) -> RunManifest:
    """Write ``manifest`` if the run is new; otherwise require identical identity and return the recorded one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(manifest.as_dict(), ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                             encoding="utf-8")
        try:
            os.link(temporary, path)  # exactly one creator wins
            return manifest
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)
    recorded = load_run_manifest(path)
    difference = manifest_difference(recorded.identity(), manifest.identity())
    if difference is not None:
        raise RunManifestMismatch(*difference)
    return recorded


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# Claims


def try_claim(path: str | Path) -> bool:
    """Create a claim marker exclusively. False means another worker holds it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(descriptor, "w", encoding="utf-8") as marker:
        marker.write(f"{os.getpid()}\n")
    return True


@contextmanager
def unit_claim(run_dir: str | Path, unit_id: str) -> Iterator[bool]:
    """Hold ``claims/<unit_id>.claim`` for the block; yields False (and holds nothing) when another worker has it."""
    path = Path(run_dir) / "claims" / f"{unit_id}.claim"
    held = try_claim(path)
    try:
        yield held
    finally:
        if held:
            path.unlink(missing_ok=True)


# Checkpoints


class CheckpointStore:
    """``units.jsonl`` (every attempt, fsynced) and ``checkpoint.json`` (latest attempt per unit, atomic)."""

    def __init__(self, run_dir: str | Path, manifest_sha256: str, *, secrets: Sequence[str] = ()) -> None:
        self.run_dir = Path(run_dir)
        self.units_path = self.run_dir / "units.jsonl"
        self.checkpoint_path = self.run_dir / "checkpoint.json"
        self.manifest_sha256 = manifest_sha256
        self._recorder = JsonlRecorder(self.units_path, secrets=secrets)
        self._lock = threading.Lock()
        self.history: dict[str, list[UnitResult]] = {}
        self.revision = 0
        self._load()

    def _load(self) -> None:
        if self.units_path.exists():
            data = self.units_path.read_bytes()
            if data and not data.endswith(b"\n"):  # a crash mid-append: the attempt is redone
                self.units_path.write_bytes(data[: data.rfind(b"\n") + 1])
            for number, line in enumerate(self.units_path.read_text(encoding="utf-8").splitlines(), start=1):
                record = strict_json_loads(line)
                if record.get("event") != "unit_result":
                    raise CheckpointError("?", "event", f"units.jsonl line {number} is not a unit_result")
                result = UnitResult.from_dict(record)
                if record.get("result_sha256") != result.result_sha256:
                    raise CheckpointError(result.unit_id, "result_sha256", "the recorded result hash does not match its fields")
                self.history.setdefault(result.unit_id, []).append(result)
        if self.checkpoint_path.exists():
            checkpoint = strict_json_loads(self.checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint.get("manifest_sha256") != self.manifest_sha256:
                raise CheckpointError("?", "manifest_sha256", "checkpoint.json belongs to another manifest")
            self.revision = int(checkpoint.get("revision", 0))
            for unit_id, entry in checkpoint.get("completed", {}).items():
                attempts = self.history.get(unit_id)
                if not attempts:
                    raise CheckpointError(unit_id, "units.jsonl", "checkpoint names a unit with no recorded result")
                if not any(a.result_sha256 == entry["result_sha256"] and a.attempt == entry["attempt"] for a in attempts):
                    raise CheckpointError(unit_id, "result_sha256", "checkpoint and units.jsonl disagree")
        self._write_checkpoint()  # records appended after the last checkpoint (a crash in between) are indexed now

    def latest(self) -> dict[str, UnitResult]:
        return {unit_id: attempts[-1] for unit_id, attempts in self.history.items()}

    def record(self, result: UnitResult) -> None:
        with self._lock:
            snapshot = self._recorder.snapshot({"event": "unit_result", **result.as_dict(), "result_sha256": result.result_sha256})
            line = json.dumps(snapshot, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            self.units_path.parent.mkdir(parents=True, exist_ok=True)
            with self.units_path.open("a", encoding="utf-8") as output:
                output.write(line)
                output.flush()
                os.fsync(output.fileno())
            self.history.setdefault(result.unit_id, []).append(result)
            self._write_checkpoint()

    def _write_checkpoint(self) -> None:
        self.revision += 1
        atomic_write_json(self.checkpoint_path, {
            "manifest_sha256": self.manifest_sha256,
            "revision": self.revision,
            "completed": {unit_id: {"attempt": result.attempt, "result_sha256": result.result_sha256,
                                    "outcome": result.outcome}
                          for unit_id, result in sorted(self.latest().items())},
        })


def verify_unit_artifacts(run_dir: str | Path, result: UnitResult) -> None:
    """Raise ``CheckpointError`` unless a recorded unit's files are present, finished, and hash-identical."""
    run_dir = Path(run_dir)
    if result.journal is None:
        return
    from steadyhand.journal import manifest_path_for
    from steadyhand.manifest import load_manifest

    journal = run_dir / result.journal
    if not journal.is_file():
        raise CheckpointError(result.unit_id, "journal", f"{result.journal} is missing")
    if file_sha256(journal) != result.journal_sha256:
        raise CheckpointError(result.unit_id, "journal_sha256", "the child journal changed")
    child = manifest_path_for(journal)
    if not child.is_file() or file_sha256(child) != result.child_manifest_sha256:
        raise CheckpointError(result.unit_id, "child_manifest_sha256", "the child manifest is missing or changed")
    if not load_manifest(child).completed:
        raise CheckpointError(result.unit_id, "completed", "the child manifest is not completed")
    last = journal.read_bytes().rstrip(b"\n").rsplit(b"\n", 1)[-1]
    if json.loads(last).get("event") != "episode_finished":
        raise CheckpointError(result.unit_id, "episode_finished", "the child journal is not finished")
    if result.evidence_sha256 is not None:
        evidence = run_dir / "evidence" / f"{result.unit_id}.json"
        if not evidence.is_file() or file_sha256(evidence) != result.evidence_sha256:
            raise CheckpointError(result.unit_id, "evidence_sha256", "the evidence artifact is missing or changed")
    if not result.replay_verified:
        raise CheckpointError(result.unit_id, "replay_verified", "the unit's replay was not verified")


def with_attempt(result: UnitResult, attempt: int) -> UnitResult:
    return replace(result, attempt=attempt)


__all__ = [
    "CONFIGURATION_FIELDS",
    "CheckpointError",
    "CheckpointStore",
    "EVIDENCE_KINDS",
    "NON_IDENTITY_FIELDS",
    "RunManifest",
    "RunManifestMismatch",
    "WAYPOINT_MANIFEST_VERSION",
    "file_sha256",
    "load_run_manifest",
    "manifest_difference",
    "open_run_manifest",
    "try_claim",
    "unit_claim",
    "verify_unit_artifacts",
    "with_attempt",
]
