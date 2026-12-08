"""Safe-point checkpoints, local-first durability, verified Drive copies, and restore validation.

A checkpoint is taken only at a recorded safe point (no handler running, no slot
held, no ack in flight): the kernel records a ``checkpoint`` scheduler decision,
snapshots its state, and the store writes it. The snapshot holds the manifest
hash, the exact semantic journal prefix hash and length it follows, the next
decision step, the agent table, every mailbox (queued envelopes), the accepted
message index and pending set, held outboxes and continuations, budgets used,
model-call occurrences, actor private state, child links, the ledger/artifact
revisions once they exist (``None`` in part 1), and the frozen runtime identity
hash. It contains no wall time, so its hash is reproducible by replay.

The file is the snapshot's canonical JSON, so its SHA-256 *is* the checkpoint
hash. Local append/fsync comes first: the file is written to a temporary,
fsynced, renamed, and its directory fsynced before the journal's ``checkpoint``
record (itself fsynced) names it. Drive copies are atomic and asynchronous
(``schedule_mirror`` on the runtime's I/O pool, off the critical path) and are
durable only after ``verify_mirror`` matches every file's size and SHA-256.

``load_checkpoint`` refuses a missing, torn, edited, or foreign checkpoint and a
journal prefix mismatch, naming the exact field. Replay and resume never write
a checkpoint: ``VerifyingCheckpoints`` recomputes each recorded checkpoint's
hash and checks the recorded file read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from toolsmith.json_utils import strict_json_loads

from .types import CHECKPOINT_VERSION, SwitchboardError

CHECKPOINT_DIR = "checkpoints"
MIRROR_SKIP_SUFFIXES = (".tmp", ".claim")


class CheckpointError(SwitchboardError):
    """A checkpoint is missing, torn, edited, foreign, or does not follow the journal prefix it names."""


def checkpoint_bytes(snapshot: Mapping[str, Any]) -> bytes:
    return json.dumps(dict(snapshot), ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def checkpoint_sha256(snapshot: Mapping[str, Any]) -> str:
    return hashlib.sha256(checkpoint_bytes(snapshot)).hexdigest()


def checkpoint_path(index: int) -> str:
    return f"{CHECKPOINT_DIR}/checkpoint-{index:06d}.json"


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


class CheckpointStore:
    """Writes checkpoints under ``<run>/checkpoints/`` (temporary, fsync, rename, directory fsync)."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)

    def write(self, index: int, snapshot: Mapping[str, Any]) -> tuple[str, str]:
        relative = checkpoint_path(index)
        path = self.run_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        data = checkpoint_bytes(snapshot)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        _fsync_directory(path.parent)
        return hashlib.sha256(data).hexdigest(), relative


class VerifyingCheckpoints:
    """Replay/resume stand-in for the store: recomputes the hash and checks the recorded file read-only."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.verified: list[str] = []

    def write(self, index: int, snapshot: Mapping[str, Any]) -> tuple[str, str]:
        relative = checkpoint_path(index)
        sha256 = checkpoint_sha256(snapshot)
        path = self.run_dir / relative
        if not path.is_file():
            raise CheckpointError(f"checkpoint {relative} is missing", field="path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
            raise CheckpointError(f"checkpoint {relative} differs from the re-derived state", field="checkpoint_sha256")
        self.verified.append(relative)
        return sha256, relative


def load_checkpoint(run_dir: str | Path, record: Mapping[str, Any], *, manifest_sha256: str,
                    team_id: str) -> dict[str, Any]:
    """The snapshot a journal ``checkpoint`` record names, verified (module docstring)."""
    relative = record["path"]
    if relative != checkpoint_path(int(record["checkpoint_index"])):
        raise CheckpointError("a checkpoint record names its canonical path", field="path")
    path = Path(run_dir) / relative
    if not path.is_file():
        raise CheckpointError(f"checkpoint {relative} is missing", field="path")
    data = path.read_bytes()
    try:
        snapshot = strict_json_loads(data.decode("utf-8"))
    except Exception:
        raise CheckpointError(f"checkpoint {relative} is torn or not strict JSON", field="checkpoint") from None
    if not isinstance(snapshot, dict):
        raise CheckpointError("a checkpoint is a JSON object", field="checkpoint")
    if hashlib.sha256(data).hexdigest() != record["checkpoint_sha256"]:
        raise CheckpointError(f"checkpoint {relative} does not match its recorded hash", field="checkpoint_sha256")
    if snapshot.get("version") != CHECKPOINT_VERSION:
        raise CheckpointError(f"checkpoint version {snapshot.get('version')!r} is not {CHECKPOINT_VERSION}",
                              field="version")
    if snapshot.get("manifest_sha256") != manifest_sha256:
        raise CheckpointError("the checkpoint belongs to another manifest", field="manifest_sha256")
    if snapshot.get("team_id") != team_id:
        raise CheckpointError("the checkpoint belongs to another team", field="team_id")
    if snapshot.get("journal_prefix_sha256") != record["journal_prefix_sha256"]:
        raise CheckpointError("the checkpoint names another journal prefix", field="journal_prefix_sha256")
    if snapshot.get("journal_seq") != record["journal_seq"]:
        raise CheckpointError("the checkpoint names another journal length", field="journal_seq")
    if snapshot.get("step") != record["step"]:
        raise CheckpointError("the checkpoint names another decision step", field="step")
    return snapshot


def _mirror_files(run_dir: Path) -> list[Path]:
    return sorted(path for path in run_dir.rglob("*") if path.is_file()
                  and not path.name.endswith(MIRROR_SKIP_SUFFIXES) and not path.name.startswith("."))


def schedule_mirror(run_dir: str | Path, drive_dir: str | Path,
                    submit: Callable[..., Future[Any]] | None = None) -> list[Future[Any]]:
    """Copy every run file to Drive atomically (whole lines for growing JSONL). With ``submit`` (the runtime's
    ``submit_io``) the copies run in the background at prefetch priority; a model-ready worker never waits on them."""
    from tidemark.scheduler import PREFETCH
    from toolsmith.artifacts import copy_snapshot

    run_dir, drive_dir = Path(run_dir), Path(drive_dir)
    futures: list[Future[Any]] = []
    for path in _mirror_files(run_dir):
        target = drive_dir / path.relative_to(run_dir)
        if submit is None:
            future: Future[Any] = Future()
            try:
                future.set_result(copy_snapshot(path, target))
            except OSError as exc:
                future.set_exception(exc)
            futures.append(future)
        else:
            futures.append(submit(copy_snapshot, path, target, priority=PREFETCH))
    return futures


def verify_mirror(run_dir: str | Path, drive_dir: str | Path) -> dict[str, Any]:
    """Durable only when every local run file exists on Drive with the same size and SHA-256."""
    from tidemark.eval.live import verify_mirror as tidemark_verify

    return tidemark_verify(run_dir, drive_dir, ignore_suffixes=MIRROR_SKIP_SUFFIXES)


def mirror_team_run(run_dir: str | Path, drive_dir: str | Path,
                    submit: Callable[..., Future[Any]] | None = None, *, timeout: float | None = None) -> dict[str, Any]:
    """Schedule the copies, wait for them, then verify (the verification decides durability, never the copy)."""
    errors = []
    for future in schedule_mirror(run_dir, drive_dir, submit):
        try:
            future.result(timeout=timeout)
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {str(exc)[:200]}")
    result = verify_mirror(run_dir, drive_dir)
    result["copy_errors"] = errors
    result["durable"] = bool(result["durable"]) and not errors
    return result


def mirror_orchestration_prefix(run_dir: Path, drive_dir: Path) -> None:
    """Copy a durable prefix, publishing its journal after the files it references."""
    from tempfile import TemporaryDirectory

    from tidemark.blobs import CATALOG_DIR, CATALOG_FILE
    from toolsmith.artifacts import copy_file_atomic, copy_snapshot

    journal = run_dir / "team.jsonl"
    catalog = run_dir / "team_artifacts" / CATALOG_DIR / CATALOG_FILE
    if not journal.is_file():
        return
    with TemporaryDirectory(prefix="switchboard-mirror-", dir=run_dir.parent) as staging:
        pinned_journal = copy_snapshot(journal, Path(staging) / journal.name)
        pinned_catalog = copy_snapshot(catalog, Path(staging) / catalog.name) if catalog.is_file() else None
        for path in _mirror_files(run_dir):
            if path not in (journal, catalog):
                copy_snapshot(path, drive_dir / path.relative_to(run_dir))
        if pinned_catalog is not None:
            copy_file_atomic(pinned_catalog, drive_dir / catalog.relative_to(run_dir))
        copy_file_atomic(pinned_journal, drive_dir / journal.name)


def restore_team_run(run_dir: str | Path, drive_dir: str | Path) -> bool:
    """Copy a team run back from Drive when the local SSD has none (never over active local state)."""
    run_dir, drive_dir = Path(run_dir), Path(drive_dir)
    if (run_dir / "team.json").exists() or not (drive_dir / "team.json").exists():
        return False
    shutil.copytree(drive_dir, run_dir, dirs_exist_ok=True)
    return True


__all__ = [
    "CHECKPOINT_DIR",
    "CheckpointError",
    "CheckpointStore",
    "VerifyingCheckpoints",
    "checkpoint_bytes",
    "checkpoint_path",
    "checkpoint_sha256",
    "load_checkpoint",
    "mirror_team_run",
    "restore_team_run",
    "schedule_mirror",
    "verify_mirror",
]
