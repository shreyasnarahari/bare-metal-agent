"""Logical session checkpoints, durable checkpoint sets, validated resume, and the session scheduling policy.

The journal is the source of truth for a session. ``run_claimed_episode``
already resumes an interrupted episode by replaying its recorded prefix (the
context session re-renders every request on CPU) and then continuing live. A
checkpoint makes that resume checkable and durable:

- ``SessionCheckpointer`` writes a ``SessionCheckpoint`` at a safe step
  boundary (the seam's ``safe_boundary`` hook: every call of the previous turn
  answered and journaled, after any compaction, before the render). It names
  the journal prefix (last seq and an exact hash of those records), the
  context configuration, the logical context state (epoch, state hash,
  summary hash, history seqs, recitation, the previous prompt's hash and
  stable-prefix length), the blob catalog revision and required digests, the
  memory store's revision and state hash, and the model, tokenizer, template,
  and server identity. It holds no secret, environment, reasoning, token ids,
  or connection. The local write is the short, synchronous commit; the
  related artifacts (the journal's whole-line snapshot, a memory snapshot,
  blob copies, then the checkpoint itself, last) go to Drive on one
  background worker that coalesces to the newest checkpoint, so a slow copy
  never holds the model and never piles up. A checkpoint is ``durable`` only
  after its whole set was copied.
- While a resume replays its recorded prefix, the same hook checks instead of
  writing: when the journal reaches the expected checkpoint's seq (the moment
  the recorded prefix has been reproduced) the reconstructed state must equal
  the recorded one (``ReplayMismatch`` otherwise).
- ``validate_resume`` runs before a resume: the journal must contain the
  checkpoint's prefix unchanged, every referenced blob must verify, the
  memory store must reconcile with the journal (``tidemark.memory_replay``),
  and the identities must match. Missing logical state stops the resume;
  missing optional KV state only means a cold prefill (``cache_restored`` is
  false unless a slot restore was verified and measured; see
  ``tidemark.slots``).

``SessionPolicy`` and ``autotune_session_policy`` cover the scheduling side:
``pinned`` versus ``work_conserving`` slot affinity, I/O depth, and snapshot
batching are measured by whole-phase throughput with correctness checks, then
frozen; a policy never changes mid-run.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

from steadyhand.context import CompactionCall, history_seqs
from steadyhand.journal import ReplayMismatch, read_journal
from toolsmith.artifacts import copy_file_atomic, copy_snapshot

from .memory_types import canonical_sha256, utc_now

CHECKPOINT_VERSION = 1
CHECKPOINT_KIND = "tidemark-session-checkpoint"
# Compared at the checkpoint's seq while a resume replays its prefix.
STATE_FIELDS = ("journal_prefix_sha256", "context_config_sha256", "next_step", "epoch", "epoch_start_seq",
                "state_sha256", "summary_sha256", "history_seqs_sha256", "recitation_sha256", "previous_prompt_sha256",
                "previous_stable_prefix_tokens")


class ResumeRefused(RuntimeError):
    """A required (logical) artifact is missing or does not match; the resume must not continue."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(f"{message} ({field})" if field else message)
        self.field = field


def records_sha256(records: Sequence[Mapping[str, Any]]) -> str:
    """An exact hash of journal records as stored (timestamps included): edits and truncation both change it."""
    return canonical_sha256([dict(record) for record in records])


@dataclass(frozen=True)
class SessionCheckpoint:
    episode_id: str
    journal_last_seq: int
    journal_prefix_sha256: str
    context_config_sha256: str
    next_step: int
    epoch: int
    epoch_start_seq: int
    state_sha256: str
    summary_sha256: str | None
    compacted_through_seq: int | None
    history_seqs_sha256: str
    recitation_sha256: str | None
    previous_prompt_sha256: str | None
    previous_stable_prefix_tokens: int | None
    blobs: dict[str, Any] | None
    memory: dict[str, Any] | None
    identity: dict[str, Any]
    slot: dict[str, Any] | None
    created_at: str
    version: int = CHECKPOINT_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {"kind": CHECKPOINT_KIND, **asdict(self)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SessionCheckpoint:
        data = dict(value)
        if data.pop("kind", None) != CHECKPOINT_KIND or data.get("version") != CHECKPOINT_VERSION:
            raise ResumeRefused("not a Tidemark session checkpoint of this version", field="kind")
        names = {item.name for item in fields(cls)}
        if set(data) != names:
            raise ResumeRefused(f"checkpoint fields differ from {sorted(names)}", field="fields")
        return cls(**data)

    def sha256(self) -> str:
        return canonical_sha256(self.as_dict())


def checkpoint_path(directory: str | Path, episode_id: str, seq: int) -> Path:
    return Path(directory) / episode_id / f"checkpoint-{seq:08d}.json"


def list_checkpoints(directory: str | Path, episode_id: str) -> list[Path]:
    folder = Path(directory) / episode_id
    return sorted(folder.glob("checkpoint-*.json")) if folder.is_dir() else []


def load_checkpoint(path: str | Path) -> SessionCheckpoint:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ResumeRefused(f"checkpoint {path} cannot be read: {exc}", field="checkpoint") from None
    return SessionCheckpoint.from_dict(value)


def latest_checkpoint(directory: str | Path, episode_id: str) -> SessionCheckpoint | None:
    """The newest readable checkpoint (a torn or unreadable newest file falls back to the one before it)."""
    for path in reversed(list_checkpoints(directory, episode_id)):
        try:
            return load_checkpoint(path)
        except ResumeRefused:
            continue
    return None


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class SessionCheckpointer:
    """Writes (or, while a resume verifies its prefix, checks) logical checkpoints at safe boundaries.

    ``identity`` names the model, tokenizer, template, and server shape. ``journal_dir`` is where the
    episode's journal lives (its whole-line snapshot joins each checkpoint set). Optional resources:
    ``memory_store`` (its revision and state hash are recorded), ``memory_snapshotter`` (a snapshot joins
    each set), ``blob_store``/``blob_namespace`` (catalog revision and required digests), and
    ``blob_mirror`` (drained before the set is durable). ``every`` checkpoints every n-th step.
    """

    def __init__(self, directory: str | Path, *, identity: Mapping[str, Any], journal_dir: str | Path | None = None,
                 drive_dir: str | Path | None = None, memory_store: Any = None, memory_snapshotter: Any = None,
                 blob_store: Any = None, blob_namespace: str | None = None, blob_mirror: Any = None, every: int = 1,
                 clock: Callable[[], str] = utc_now, copy: Callable[[Path, Path], Any] = copy_file_atomic,
                 slot: Callable[[str, int], Mapping[str, Any] | None] | None = None) -> None:
        self.directory = Path(directory)
        self.identity = dict(identity)
        self.journal_dir = Path(journal_dir) if journal_dir is not None else None
        self.drive_dir = Path(drive_dir) if drive_dir is not None else None
        self.memory_store = memory_store
        self.memory_snapshotter = memory_snapshotter
        self.blob_store = blob_store
        self.blob_namespace = blob_namespace
        self.blob_mirror = blob_mirror
        self.every = max(1, every)
        self.clock = clock
        self._copy = copy
        self._slot = slot
        self.expected: SessionCheckpoint | None = None
        self.verified: SessionCheckpoint | None = None
        self.written: list[SessionCheckpoint] = []
        self.durable_seq: int | None = None
        self.failures: list[str] = []
        self.timings = {"build_s": 0.0, "write_s": 0.0, "mirror_s": 0.0}
        self._lock = threading.Lock()
        self._pending: SessionCheckpoint | None = None
        self._worker: threading.Thread | None = None
        self._idle = threading.Event()
        self._idle.set()

    def expect(self, checkpoint: SessionCheckpoint) -> None:
        """A resume: check this checkpoint when the replayed prefix reaches its seq."""
        self.expected = checkpoint

    # The hook

    def boundary(self, session: Any, call: CompactionCall) -> None:
        if session.state is None:
            return  # nothing has been rendered yet: the episode start is its own checkpoint
        started = time.perf_counter()
        records = list(call.journal)
        checkpoint = self.build(session, call, records)
        self.timings["build_s"] += time.perf_counter() - started
        expected = self.expected
        # A resume reaches its checkpoint's seq exactly when the recorded prefix has been reproduced.
        if expected is not None and expected.journal_last_seq == checkpoint.journal_last_seq:
            for name in STATE_FIELDS:
                if getattr(expected, name) != getattr(checkpoint, name):
                    raise ReplayMismatch("The resumed session differs from its checkpoint", seq=checkpoint.journal_last_seq,
                                         field=name)
            self.verified = checkpoint
            return
        if call.verifying:
            return
        if call.step % self.every:
            return
        self.write(checkpoint)

    def build(self, session: Any, call: CompactionCall, records: Sequence[Mapping[str, Any]]) -> SessionCheckpoint:
        from .blobs import checkpoint as blob_checkpoint

        state = session.state
        last_seq = int(records[-1]["seq"])
        previous = state.previous
        compactions = [record for record in records if record.get("event") == "compaction" and record["outcome"] == "committed"]
        blobs = None
        if self.blob_store is not None:
            refs = blob_checkpoint(records)
            blobs = {"catalog_id": self.blob_store.catalog_id, "namespace": self.blob_namespace, **refs}
        memory = None
        if self.memory_store is not None:
            memory = {"namespace": self.memory_store.namespace, **self.memory_store.state()}
        slot = dict(self._slot(call.episode_id, last_seq) or {}) if self._slot is not None else None
        return SessionCheckpoint(
            episode_id=call.episode_id, journal_last_seq=last_seq, journal_prefix_sha256=records_sha256(records),
            context_config_sha256=_context_sha(session),
            next_step=call.step, epoch=state.epoch, epoch_start_seq=getattr(session, "_epoch_start_seq", 0),
            state_sha256=state.sha256(),
            summary_sha256=canonical_sha256(state.summary) if state.summary is not None else None,
            compacted_through_seq=compactions[-1]["compacted_through_seq"] if compactions else None,
            history_seqs_sha256=canonical_sha256(history_seqs(records)),
            recitation_sha256=state.recitation.sha256() if state.recitation is not None else None,
            previous_prompt_sha256=previous.prompt_sha256 if previous is not None else None,
            previous_stable_prefix_tokens=previous.stable_prefix_tokens if previous is not None else None,
            blobs=blobs, memory=memory, identity=dict(self.identity), slot=slot, created_at=self.clock(),
        )

    # Durability

    def write(self, checkpoint: SessionCheckpoint) -> Path:
        """The synchronous part: an fsynced local file. The related artifacts follow in the background."""
        started = time.perf_counter()
        path = checkpoint_path(self.directory, checkpoint.episode_id, checkpoint.journal_last_seq)
        _write_json(path, checkpoint.as_dict())
        self.timings["write_s"] += time.perf_counter() - started
        self.written.append(checkpoint)
        if self.drive_dir is not None:
            with self._lock:
                self._pending = checkpoint  # coalesce: only the newest waiting checkpoint is copied
                self._idle.clear()
                if self._worker is None or not self._worker.is_alive():
                    self._worker = threading.Thread(target=self._mirror_loop, name="tidemark-checkpoint-mirror", daemon=True)
                    self._worker.start()
        else:
            self.durable_seq = checkpoint.journal_last_seq
        return path

    def _mirror_loop(self) -> None:
        while True:
            with self._lock:
                checkpoint, self._pending = self._pending, None
                if checkpoint is None:
                    self._idle.set()
                    self._worker = None
                    return
            started = time.perf_counter()
            try:
                self._mirror(checkpoint)
                self.durable_seq = max(self.durable_seq or -1, checkpoint.journal_last_seq)
            except Exception as exc:  # recorded as durability lag, never raised into the episode
                with self._lock:
                    self.failures.append(f"checkpoint {checkpoint.journal_last_seq}: {exc}")
            finally:
                self.timings["mirror_s"] += time.perf_counter() - started

    def _mirror(self, checkpoint: SessionCheckpoint) -> None:
        assert self.drive_dir is not None
        episode = checkpoint.episode_id
        if self.journal_dir is not None:
            journal = self.journal_dir / f"{episode}.jsonl"
            target = self.drive_dir / "journals" / journal.name
            copy_snapshot(journal, target)
            manifest = journal.with_name(f"{episode}.manifest.json")
            if manifest.exists():
                self._copy(manifest, self.drive_dir / "journals" / manifest.name)
        if self.memory_snapshotter is not None:
            self.memory_snapshotter.force("checkpoint", journal={"episode_id": episode, "seq": checkpoint.journal_last_seq})
            status = self.memory_snapshotter.status()
            if status["failures"]:
                raise RuntimeError(f"memory snapshot: {status['failures'][-1]}")
        if self.blob_mirror is not None:
            drained = self.blob_mirror.drain()
            if drained["failures"]:
                raise RuntimeError(f"blob copies: {drained['failures'][-1]}")
        local = checkpoint_path(self.directory, episode, checkpoint.journal_last_seq)
        self._copy(local, checkpoint_path(self.drive_dir, episode, checkpoint.journal_last_seq))  # the commit marker

    def drain(self, timeout: float | None = None) -> dict[str, Any]:
        """Wait for the copy queue (call before declaring a checkpoint durable or disconnecting)."""
        self._idle.wait(timeout)
        return self.status()

    def status(self) -> dict[str, Any]:
        latest = self.written[-1].journal_last_seq if self.written else None
        return {"written": len(self.written), "latest_seq": latest, "durable_seq": self.durable_seq,
                "durable": latest is not None and self.durable_seq == latest, "failures": list(self.failures),
                "verified_seq": self.verified.journal_last_seq if self.verified is not None else None,
                "timings": {key: round(value, 6) for key, value in self.timings.items()}}


def _context_sha(session: Any) -> str:
    from steadyhand.context import context_config_sha256

    return context_config_sha256(session.identity())


def restore_checkpoint_set(drive_dir: str | Path, local_dir: str | Path, journal_dir: str | Path,
                           episode_id: str) -> dict[str, Any]:
    """A fresh runtime: copy the newest durable checkpoint and the journal (with its manifest) back from Drive.

    A local journal is never overwritten; the Drive copy is used only when the local one is missing.
    """
    drive_dir, local_dir, journal_dir = Path(drive_dir), Path(local_dir), Path(journal_dir)
    restored = {"checkpoint": None, "journal": False, "manifest": False}
    for path in reversed(list_checkpoints(drive_dir, episode_id)):
        try:
            checkpoint = load_checkpoint(path)
        except ResumeRefused:
            continue
        target = checkpoint_path(local_dir, episode_id, checkpoint.journal_last_seq)
        if not target.exists():
            copy_file_atomic(path, target)
        restored["checkpoint"] = checkpoint.journal_last_seq
        break
    for name, key in ((f"{episode_id}.jsonl", "journal"), (f"{episode_id}.manifest.json", "manifest")):
        source, target = drive_dir / "journals" / name, journal_dir / name
        if source.exists() and not target.exists():
            copy_file_atomic(source, target)
            restored[key] = True
    return restored


def prepare_memory_for_resume(store_path: str | Path, *, config: Any, records: Sequence[Mapping[str, Any]],
                              memory_config: Any, embedder: Any = None, snapshots_dir: str | Path | None = None,
                              ledger: Any = None) -> tuple[Any, dict[str, Any]]:
    """The run-owned memory store a resume continues with: the local database if it reconciles with the
    journal, else a verified snapshot restored into a new path and brought forward by re-executing the
    journal's recorded operations. Another writer's operations stop the resume (nothing is rolled back).

    The snapshot is the newest one between the episode's starting revision and the revision the journal
    reaches (plus the one unanswered write a cut journal may end inside); one further ahead is refused,
    as is one older than the episode. The ledger's
    tombstones are re-applied except those of forgets this journal records or stops inside: re-executing
    the journal forgets those again at their recorded sequence (the resumed run re-executes an unanswered
    one), and applying them first would refuse the write that precedes the forget. Any other ledger
    tombstone for a memory the journal writes stops the resume: forgotten text is never brought back. A
    restored copy that fails recovery is deleted, so a half-recovered database (which may briefly hold a
    fact the journal later forgets) is never left behind.
    """
    from .memory_backup import list_snapshots, restore_snapshot
    from .memory_replay import (
        reconcile_store,
        recorded_forgotten_ids,
        recorded_revision,
        recover_store,
        stops_inside_write,
        unanswered_forget_ids,
    )
    from .memory_store import MemoryStore
    from .memory_types import MemoryConflict, MemoryStoreError

    store_path = Path(store_path)
    report: dict[str, Any] = {"restored_from_snapshot": None, "replayed_operations": 0}
    restored = False
    if store_path.exists():
        store = MemoryStore(store_path, config, embedder=embedder)
    else:
        # A snapshot taken just after the unanswered write committed is one ahead; reconcile accepts that too.
        target = recorded_revision(records, memory_config) + (1 if stops_inside_write(records) else 0)
        snapshots = list_snapshots(snapshots_dir, config.namespace) if snapshots_dir is not None else []
        usable = [path for revision, path in snapshots if memory_config.initial_revision <= revision <= target]
        if not usable:
            reason = "no snapshot exists" if not snapshots else (
                f"no snapshot lies between the episode's start (revision {memory_config.initial_revision}) and the "
                f"journal's revision {target} (found {[revision for revision, _ in snapshots]})")
            raise ResumeRefused(f"the memory store is missing and {reason}", field="memory")
        # The snapshotter appends a forget's tombstone at commit, before the journal records it, so an unanswered
        # forget's tombstone may be in the ledger too; the resumed run re-executes that forget.
        own = recorded_forgotten_ids(records) | unanswered_forget_ids(records)
        entries = ledger.entries(config.namespace) if ledger is not None else []
        tombstones = [entry for entry in entries if entry["memory_id"] not in own]
        try:
            restore = restore_snapshot(usable[-1], store_path, config=config, tombstones=tombstones,
                                       expected_revision=target)
        except MemoryStoreError as exc:
            raise ResumeRefused(f"memory snapshot: {exc}", field="memory") from None
        report["restored_from_snapshot"] = {"revision": restore["snapshot_revision"],
                                            "tombstones_reapplied": restore["tombstones_reapplied"],
                                            "episode_tombstones_deferred": len(entries) - len(tombstones)}
        restored = True
        store = MemoryStore(store_path, config, embedder=embedder)
    try:
        try:
            report["reconciled"] = reconcile_store(store, records, memory_config)
        except MemoryConflict as exc:
            if "behind" not in str(exc):
                raise
            report["replayed_operations"] = recover_store(store, records, memory_config)["replayed_operations"]
            report["reconciled"] = reconcile_store(store, records, memory_config)
    except (MemoryStoreError, ReplayMismatch) as exc:
        store.close()
        if restored:
            for path in (store_path, Path(f"{store_path}-wal"), Path(f"{store_path}-shm")):
                path.unlink(missing_ok=True)
        raise ResumeRefused(f"memory: {exc}", field="memory") from None
    return store, report


def validate_resume(checkpoint: SessionCheckpoint, *, journal_path: str | Path, context_config_sha256: str,
                    identity: Mapping[str, Any], blob_store: Any = None, memory_store: Any = None) -> dict[str, Any]:
    """Check every required artifact before a resume (see the module docstring). Raises ``ResumeRefused``."""
    from .blobs import verify_references

    journal_path = Path(journal_path)
    if not journal_path.exists():
        raise ResumeRefused("the journal is missing", field="journal")
    records = read_journal(journal_path, allow_torn_tail=True)
    if records[0]["episode_id"] != checkpoint.episode_id:
        raise ResumeRefused("the journal belongs to another episode", field="episode_id")
    if len(records) <= checkpoint.journal_last_seq:
        raise ResumeRefused(f"the journal ends at seq {len(records) - 1}, before the checkpoint's {checkpoint.journal_last_seq}",
                            field="journal_last_seq")
    if records_sha256(records[: checkpoint.journal_last_seq + 1]) != checkpoint.journal_prefix_sha256:
        raise ResumeRefused("the journal prefix differs from the checkpoint", field="journal_prefix_sha256")
    if context_config_sha256 != checkpoint.context_config_sha256:
        raise ResumeRefused("the context configuration differs from the checkpoint", field="context_config_sha256")
    for key, value in checkpoint.identity.items():
        if identity.get(key) != value:
            raise ResumeRefused(f"{key} differs from the checkpoint ({identity.get(key)!r} != {value!r})", field=key)
    report: dict[str, Any] = {"journal_records": len(records), "checkpoint_seq": checkpoint.journal_last_seq,
                              "blobs": None, "memory": None, "cache_restored": False, "prefill": "cold"}
    if checkpoint.blobs is not None:
        if blob_store is None:
            raise ResumeRefused("the checkpoint needs its blob store", field="blobs")
        if blob_store.catalog_id != checkpoint.blobs["catalog_id"]:
            raise ResumeRefused("the blob catalog differs from the checkpoint's", field="catalog_id")
        try:
            verified = verify_references(blob_store, checkpoint.blobs["namespace"], records)
        except Exception as exc:  # BlobNotFound or BlobIntegrityError: a required artifact is gone or corrupt
            raise ResumeRefused(f"referenced blobs failed verification: {exc}", field="blobs") from None
        report["blobs"] = {"verified_objects": verified["verified_objects"], "catalog_revision": verified["catalog_revision"]}
    if checkpoint.memory is not None:
        if memory_store is None:
            raise ResumeRefused("the checkpoint needs its memory store", field="memory")
        state = memory_store.state()
        if state["revision"] < checkpoint.memory["revision"]:
            raise ResumeRefused("the memory store is behind the checkpoint", field="memory")
        report["memory"] = {"revision": state["revision"], "checkpoint_revision": checkpoint.memory["revision"]}
    return report


# Scheduling policy: autotune, then freeze


@dataclass(frozen=True)
class SessionPolicy:
    """How a run schedules model slots and checkpoint I/O. Never changed mid-run."""

    affinity: str = "pinned"
    io_depth: int = 2
    snapshot_interval_s: float = 60.0

    def __post_init__(self) -> None:
        if self.affinity not in ("pinned", "work_conserving"):
            raise ValueError("affinity must be pinned or work_conserving")
        if self.io_depth < 1 or self.snapshot_interval_s < 0:
            raise ValueError("io_depth must be positive and snapshot_interval_s non-negative")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def session_policy_candidates(io_threads: int, *, intervals: Sequence[float] = (0.0, 30.0)) -> list[SessionPolicy]:
    """Both affinities x I/O depths up to the budget's I/O threads x snapshot batching intervals."""
    depths = sorted({1, max(1, min(4, io_threads))})
    return [SessionPolicy(affinity, depth, interval) for affinity in ("pinned", "work_conserving")
            for depth in depths for interval in intervals]


def autotune_session_policy(candidates: Sequence[SessionPolicy], run: Callable[[SessionPolicy], Mapping[str, Any]]
                            ) -> dict[str, Any]:
    """Measure each candidate (``run`` returns ``tasks_per_minute``, ``correct``, and any evidence) and freeze the
    fastest correct one. Ties keep ``pinned``, then the smaller I/O depth, then the longer snapshot interval."""
    measurements = []
    for policy in candidates:
        result = dict(run(policy))
        measurements.append({"policy": policy.as_dict(), **result})
    correct = [item for item in measurements if item.get("correct")]
    rank = {"pinned": 0, "work_conserving": 1}
    selected = min(correct, key=lambda item: (-float(item.get("tasks_per_minute", 0.0)), rank[item["policy"]["affinity"]],
                                              item["policy"]["io_depth"], -item["policy"]["snapshot_interval_s"]),
                   default=None)
    return {"selected": selected["policy"] if selected else None, "measurements": measurements,
            "selected_by": "fastest_correct" if selected else None}


__all__ = [
    "CHECKPOINT_VERSION",
    "ResumeRefused",
    "SessionCheckpoint",
    "SessionCheckpointer",
    "SessionPolicy",
    "autotune_session_policy",
    "checkpoint_path",
    "latest_checkpoint",
    "list_checkpoints",
    "load_checkpoint",
    "prepare_memory_for_resume",
    "records_sha256",
    "restore_checkpoint_set",
    "session_policy_candidates",
    "validate_resume",
]
