"""The transactional local episode queue: SQLite schema v1, exclusive claims, commits, strict events, and backups.

The active queue lives on local SSD (``PLUMBLINE_QUEUE_VERSION = 1``): opened
with ``PRAGMA foreign_keys=ON``, WAL, ``synchronous=FULL``, and a bounded busy
timeout; every write is one short ``BEGIN IMMEDIATE`` transaction. WAL is
never enabled on Drive (``QueueError``); Drive receives consistent online
backups only.

Tables::

    schema_meta(version, experiment_sha256, grid_sha256)
    episodes(episode_id PK, task_id, mode, condition_id, trial, seed, episode_json, state,
             committed_attempt, result_sha256, created_seq)
    attempts(attempt_id PK, episode_id FK, attempt, claim_token_hash, state, started_at, finished_at,
             outcome, reason_code, evidence_json, journal_sha256, child_manifest_sha256, replay_sha256,
             owner_json, UNIQUE(episode_id, attempt))
    artifacts(attempt_id FK, logical_name, relative_path, sha256, bytes, required, durable,
              PRIMARY KEY(attempt_id, logical_name))
    run_events(seq PK, event, attempt_id, payload_json, record_sha256)
    checkpoints(revision PK, local_manifest_sha256, drive_manifest_sha256, queue_backup_sha256, created_at)

Partial unique indexes allow at most one ``running`` and at most one
``committed`` attempt per episode, so a duplicate committed result is
impossible even if a caller misbehaves.

**Claims.** ``claim`` takes the next pending episode in declared order inside
``BEGIN IMMEDIATE``, numbers a new attempt, stores only the SHA-256 of a fresh
claim token (the token itself lives in process memory), and commits before any
work. Every later write for that attempt must present the token
(``ClaimLost`` otherwise). ``commit`` appends the attempt's artifact index and
events, sets the episode ``committed``, and releases the claim, all in one
transaction. ``retry`` ends an infrastructure attempt and returns the episode to
``pending`` under a new attempt id next time.

**One runner.** ``lock()`` takes an exclusive ``flock`` on ``<queue>.lock``;
two runners (in any process) cannot share an active queue. The kernel drops the
lock when its process dies, so holding it proves every ``running`` attempt owned
by another runner is stale: its runner is gone, and no commit is in flight
(a commit is one transaction). ``stale_attempts`` lists them with that proof and
the recorded owner's liveness; the runner decides between ``abandon`` (fresh
in-memory or disposable state: repeat under a new attempt id) and adopting the
attempt to commit ``unknown_effects`` (never repeated).

**Events.** ``run_events`` is contiguous from 1 and hash-chained: each
``record_sha256`` covers the sequence number, event, attempt, canonical payload,
and the previous record's hash. Events are ``run_started``, ``episode_claimed``,
``attempt_started``, ``environment_ready``, ``agent_finished``,
``oracle_finished``, ``replay_verified``, ``attempt_finished``,
``episode_committed``, ``mirror_verified``, ``run_resumed``, and
``run_finished``. Payloads are canonical and secret-redacted; claim tokens,
absolute paths, process identities, and timestamps are operational columns,
never payload or semantic fields.

**Backups.** ``backup`` writes a consistent single-file copy with SQLite's
online backup API (journal mode DELETE), checks ``PRAGMA integrity_check``, and
returns its SHA-256. ``verify_backup`` refuses a torn or foreign copy
(``BackupRefused``); nothing is repaired into invented state.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import secrets as _secrets
import socket
import sqlite3
import threading
import uuid
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from toolsmith.evaluation.models import canonical_hash

from .grid import EpisodeSpec

PLUMBLINE_QUEUE_VERSION = 1
EVENTS = ("run_started", "episode_claimed", "attempt_started", "environment_ready", "agent_finished", "oracle_finished",
          "replay_verified", "attempt_finished", "episode_committed", "mirror_verified", "run_resumed", "run_finished")
EPISODE_STATES = ("pending", "claimed", "committed")
ATTEMPT_STATES = ("running", "failed", "abandoned", "committed")
DEFAULT_BUSY_TIMEOUT_MS = 5000
MAX_PAYLOAD_STRING = 2000
REDACTED = "[REDACTED]"
DRIVE_MARKERS = ("/content/drive/", "/MyDrive/", "/My Drive/")
SCHEMA = (
    """CREATE TABLE schema_meta (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        version INTEGER NOT NULL, experiment_sha256 TEXT NOT NULL, grid_sha256 TEXT NOT NULL)""",
    """CREATE TABLE episodes (
        episode_id TEXT PRIMARY KEY, task_id TEXT NOT NULL, mode TEXT NOT NULL, condition_id TEXT NOT NULL,
        trial INTEGER NOT NULL, seed INTEGER NOT NULL, episode_json TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('pending', 'claimed', 'committed')),
        committed_attempt INTEGER, result_sha256 TEXT, created_seq INTEGER NOT NULL UNIQUE)""",
    """CREATE TABLE attempts (
        attempt_id TEXT PRIMARY KEY, episode_id TEXT NOT NULL REFERENCES episodes(episode_id),
        attempt INTEGER NOT NULL CHECK (attempt >= 1), claim_token_hash TEXT,
        state TEXT NOT NULL CHECK (state IN ('running', 'failed', 'abandoned', 'committed')),
        started_at TEXT NOT NULL, finished_at TEXT, outcome TEXT, reason_code TEXT, evidence_json TEXT,
        journal_sha256 TEXT, child_manifest_sha256 TEXT, replay_sha256 TEXT, owner_json TEXT,
        UNIQUE (episode_id, attempt))""",
    "CREATE UNIQUE INDEX one_committed_attempt ON attempts(episode_id) WHERE state = 'committed'",
    "CREATE UNIQUE INDEX one_running_attempt ON attempts(episode_id) WHERE state = 'running'",
    """CREATE TABLE artifacts (
        attempt_id TEXT NOT NULL REFERENCES attempts(attempt_id), logical_name TEXT NOT NULL,
        relative_path TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL CHECK (bytes >= 0),
        required INTEGER NOT NULL, durable INTEGER NOT NULL DEFAULT 0, PRIMARY KEY (attempt_id, logical_name))""",
    """CREATE TABLE run_events (
        seq INTEGER PRIMARY KEY, event TEXT NOT NULL, attempt_id TEXT REFERENCES attempts(attempt_id),
        payload_json TEXT NOT NULL, record_sha256 TEXT NOT NULL)""",
    """CREATE TABLE checkpoints (
        revision INTEGER PRIMARY KEY, local_manifest_sha256 TEXT NOT NULL, drive_manifest_sha256 TEXT,
        queue_backup_sha256 TEXT NOT NULL, created_at TEXT NOT NULL)""",
)


class QueueError(RuntimeError):
    """A queue operation failed (SQLite error, disk full, refused location); the transaction was rolled back."""


class QueueMismatch(QueueError):
    """The queue belongs to another experiment, grid, or schema version: resume is refused (use a new run id)."""


class QueueLocked(QueueError):
    """Another runner holds this queue; two runners never share an active local queue."""


class ClaimLost(QueueError):
    """The attempt is no longer held by this claim token (recovered, committed, or never claimed)."""


class BackupRefused(QueueError):
    """A queue backup is torn, fails ``integrity_check``, or belongs to another experiment; it is never repaired."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def fsync_path(path: str | Path) -> None:
    """Flush a file (or directory) to stable storage; directories that cannot be opened are skipped."""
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


def on_drive(path: str | Path) -> bool:
    text = str(Path(path).resolve())
    return any(marker in text + "/" for marker in DRIVE_MARKERS)


def redact(value: Any, secrets: Sequence[str]) -> Any:
    """Replace every secret (longest first) in nested strings; bound string length."""
    if isinstance(value, Mapping):
        return {str(key): redact(item, secrets) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in secrets:
            value = value.replace(secret, REDACTED)
        return value[:MAX_PAYLOAD_STRING]
    return value


def _environment_secrets() -> list[str]:
    from steadyhand.journal import ENVIRONMENT_SECRETS

    return [os.environ.get(name, "") for name in ENVIRONMENT_SECRETS]


def event_hash(seq: int, event: str, attempt_id: str | None, payload: Mapping[str, Any], previous: str | None) -> str:
    return canonical_hash({"seq": seq, "event": event, "attempt_id": attempt_id, "payload": dict(payload),
                           "previous": previous})


def attempt_id_for(episode_id: str, attempt: int) -> str:
    return f"{episode_id}-a{attempt:02d}"


def _boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return None


def _process_start(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8").rsplit(")", 1)[1].split()
        return fields[19]
    except (OSError, IndexError):
        return None


def process_identity(runner_id: str) -> dict[str, Any]:
    """Operational owner identity of a claim (never semantic): runner instance, pid, host, boot, pid start time."""
    pid = os.getpid()
    return {"runner": runner_id, "pid": pid, "host": socket.gethostname(), "boot_id": _boot_id(),
            "pid_start": _process_start(pid)}


def owner_alive(owner: Mapping[str, Any]) -> bool:
    """Whether the recorded owner process still exists on this host and boot (same pid start time)."""
    if owner.get("host") != socket.gethostname() or owner.get("boot_id") != _boot_id():
        return False
    pid = owner.get("pid")
    if not isinstance(pid, int):
        return False
    start = _process_start(pid)
    return start is not None and start == owner.get("pid_start")


@dataclass(frozen=True)
class Claim:
    """One claimed attempt: the episode, its attempt number and id, and the in-memory claim token."""

    episode: EpisodeSpec
    attempt: int
    attempt_id: str
    token: str = field(repr=False)

    @property
    def episode_id(self) -> str:
        return self.episode.episode_id


@dataclass(frozen=True)
class ArtifactRef:
    """One file an attempt's committed result depends on (path relative to the experiment root)."""

    logical_name: str
    relative_path: str
    sha256: str
    bytes: int
    required: bool = True

    def __post_init__(self) -> None:
        if self.relative_path.startswith("/") or ".." in self.relative_path.split("/"):
            raise ValueError("an artifact path is relative to the experiment root")


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class SQLiteQueue:
    """The local episode queue (module docstring). Thread-safe: one connection guarded by a lock."""

    def __init__(self, path: str | Path, *, experiment_sha256: str, grid_sha256: str, secrets: Sequence[str] = (),
                 busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS, clock: Any = utc_now) -> None:
        self.path = Path(path)
        if on_drive(self.path):
            raise QueueError("the active queue never uses SQLite WAL on Drive; keep it on local SSD and mirror backups")
        if not 1 <= busy_timeout_ms <= 60_000:
            raise ValueError("busy_timeout_ms must be in [1, 60000]")
        self.experiment_sha256 = experiment_sha256
        self.grid_sha256 = grid_sha256
        self.secrets = tuple(sorted({item for item in (*secrets, *_environment_secrets()) if item}, key=len, reverse=True))
        self.clock = clock
        self.runner_id = uuid.uuid4().hex
        self._lock = threading.RLock()
        self._lock_handle: Any = None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        try:
            self._conn = sqlite3.connect(str(self.path), isolation_level=None, check_same_thread=False,
                                         timeout=busy_timeout_ms / 1000)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys=ON")
            mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise QueueError(f"the queue needs WAL on local SSD (got journal_mode={mode})")
            self._conn.execute("PRAGMA synchronous=FULL")
            self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        except sqlite3.Error as exc:
            raise QueueError(f"cannot open the queue: {type(exc).__name__}: {exc}") from None
        if new or not self._table_exists("schema_meta"):
            self._create()
        self._check_meta()

    # Setup

    def _table_exists(self, name: str) -> bool:
        return self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone() is not None

    def _create(self) -> None:
        with self._transaction():
            for statement in SCHEMA:
                self._conn.execute(statement)
            self._conn.execute("INSERT INTO schema_meta (singleton, version, experiment_sha256, grid_sha256) VALUES (1, ?, ?, ?)",
                               (PLUMBLINE_QUEUE_VERSION, self.experiment_sha256, self.grid_sha256))

    def _check_meta(self) -> None:
        row = self._conn.execute("SELECT version, experiment_sha256, grid_sha256 FROM schema_meta").fetchone()
        if row is None:
            raise QueueMismatch("the queue has no schema_meta row")
        if row["version"] != PLUMBLINE_QUEUE_VERSION:
            raise QueueMismatch(f"queue schema version {row['version']} is not {PLUMBLINE_QUEUE_VERSION}; never migrated")
        if row["experiment_sha256"] != self.experiment_sha256:
            raise QueueMismatch("the queue belongs to a different experiment manifest; use a new run id or segment")
        if row["grid_sha256"] != self.grid_sha256:
            raise QueueMismatch("the queue belongs to a different grid; use a new run id or segment")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                self._conn.execute("BEGIN IMMEDIATE")
            except sqlite3.Error as exc:
                raise QueueError(f"cannot begin a queue transaction: {type(exc).__name__}: {exc}") from None
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except BaseException as exc:
                try:
                    self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                if isinstance(exc, sqlite3.Error):
                    raise QueueError(f"queue transaction rolled back: {type(exc).__name__}: {exc}") from None
                raise

    # The runner lock

    def lock(self) -> SQLiteQueue:
        """Hold the exclusive runner lock (``QueueLocked`` if another runner, in any process, holds it)."""
        with self._lock:
            if self._lock_handle is not None:
                return self
            handle = open(self.path.with_name(self.path.name + ".lock"), "a+")  # noqa: SIM115 - held for the runner's life
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                handle.close()
                raise QueueLocked("another runner holds this queue; two runners never share an active queue") from None
            self._lock_handle = handle
            return self

    @property
    def locked(self) -> bool:
        return self._lock_handle is not None

    def _require_lock(self) -> None:
        if self._lock_handle is None:
            raise QueueError("hold the runner lock (queue.lock()) before claiming or recovering")

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            if self._lock_handle is not None:
                try:
                    fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_UN)
                finally:
                    self._lock_handle.close()
                    self._lock_handle = None

    def __enter__(self) -> SQLiteQueue:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # Events

    def _append(self, event: str, attempt_id: str | None, payload: Mapping[str, Any]) -> dict[str, Any]:
        if event not in EVENTS:
            raise ValueError(f"unknown run event {event!r}")
        clean = redact(dict(payload), self.secrets)
        last = self._conn.execute("SELECT seq, record_sha256 FROM run_events ORDER BY seq DESC LIMIT 1").fetchone()
        seq = (last["seq"] + 1) if last is not None else 1
        digest = event_hash(seq, event, attempt_id, clean, last["record_sha256"] if last is not None else None)
        self._conn.execute("INSERT INTO run_events (seq, event, attempt_id, payload_json, record_sha256) VALUES (?, ?, ?, ?, ?)",
                           (seq, event, attempt_id, _canonical(clean), digest))
        return {"seq": seq, "event": event, "attempt_id": attempt_id, "payload": clean, "record_sha256": digest}

    def events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM run_events ORDER BY seq").fetchall()
        return [{"seq": row["seq"], "event": row["event"], "attempt_id": row["attempt_id"],
                 "payload": json.loads(row["payload_json"]), "record_sha256": row["record_sha256"]} for row in rows]

    # Episodes

    def enqueue(self, specs: Iterable[EpisodeSpec]) -> int:
        """Insert declared episodes (idempotent); an existing id must carry identical episode JSON. Returns new count."""
        added = 0
        with self._transaction() as conn:
            seq = conn.execute("SELECT coalesce(max(created_seq), -1) FROM episodes").fetchone()[0]
            for spec in specs:
                text = _canonical(spec.as_dict())
                row = conn.execute("SELECT episode_json FROM episodes WHERE episode_id = ?", (spec.episode_id,)).fetchone()
                if row is not None:
                    if row["episode_json"] != text:
                        raise QueueMismatch(f"{spec.episode_id} is queued with a different declaration")
                    continue
                seq += 1
                conn.execute(
                    "INSERT INTO episodes (episode_id, task_id, mode, condition_id, trial, seed, episode_json, state, created_seq) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)",
                    (spec.episode_id, spec.task_id, spec.mode, spec.key.condition_id, spec.trial, spec.seed, text, seq))
                added += 1
        return added

    def spec(self, episode_id: str) -> EpisodeSpec:
        with self._lock:
            row = self._conn.execute("SELECT episode_json FROM episodes WHERE episode_id = ?", (episode_id,)).fetchone()
        if row is None:
            raise KeyError(f"{episode_id} is not queued")
        return EpisodeSpec.from_dict(json.loads(row["episode_json"]))

    def start_run(self, *, run_id: str, recovered: Sequence[str] = ()) -> dict[str, Any]:
        """``run_started`` the first time, ``run_resumed`` (with its segment) afterwards."""
        self._require_lock()
        with self._transaction() as conn:
            counts = self._state_counts(conn)
            started = conn.execute("SELECT count(*) FROM run_events WHERE event = 'run_started'").fetchone()[0]
            if not started:
                return self._append("run_started", None, {"run_id": run_id, "version": PLUMBLINE_QUEUE_VERSION,
                                                          "experiment_sha256": self.experiment_sha256,
                                                          "grid_sha256": self.grid_sha256,
                                                          "episodes": sum(counts.values())})
            segment = conn.execute("SELECT count(*) FROM run_events WHERE event = 'run_resumed'").fetchone()[0] + 1
            return self._append("run_resumed", None, {"run_id": run_id, "segment": segment, "pending": counts["pending"],
                                                      "claimed": counts["claimed"], "committed": counts["committed"],
                                                      "recovered": list(recovered)})

    def finish_run(self, *, run_id: str) -> dict[str, Any] | None:
        """``run_finished`` once every queued episode is committed (``None`` while any is pending or claimed)."""
        with self._transaction() as conn:
            counts = self._state_counts(conn)
            if counts["pending"] or counts["claimed"]:
                return None
            last = conn.execute("SELECT event FROM run_events ORDER BY seq DESC LIMIT 1").fetchone()
            if last is not None and last["event"] == "run_finished":
                return None
            statuses = {row["status"]: row["n"] for row in conn.execute(
                "SELECT json_extract(a.evidence_json, '$.status') AS status, count(*) AS n FROM episodes e "
                "JOIN attempts a ON a.episode_id = e.episode_id AND a.attempt = e.committed_attempt GROUP BY status")}
            return self._append("run_finished", None, {"run_id": run_id, "committed": counts["committed"],
                                                       "statuses": dict(sorted(statuses.items()))})

    @staticmethod
    def _state_counts(conn: sqlite3.Connection) -> dict[str, int]:
        counts = {state: 0 for state in EPISODE_STATES}
        for row in conn.execute("SELECT state, count(*) AS n FROM episodes GROUP BY state"):
            counts[row["state"]] = row["n"]
        return counts

    # Claims

    def claim(self, *, only: Collection[str] | None = None, attempt_dir: Any = None) -> Claim | None:
        """Claim the next pending episode in declared order (restricted to ``only``) and commit the claim at once."""
        self._require_lock()
        token = _secrets.token_hex(32)
        with self._transaction() as conn:
            if only is None:
                row = conn.execute("SELECT episode_id, episode_json FROM episodes WHERE state = 'pending' "
                                   "ORDER BY created_seq LIMIT 1").fetchone()
            else:
                rows = conn.execute("SELECT episode_id, episode_json FROM episodes WHERE state = 'pending' "
                                    "ORDER BY created_seq").fetchall()
                row = next((item for item in rows if item["episode_id"] in only), None)
            if row is None:
                return None
            episode_id = row["episode_id"]
            attempt = conn.execute("SELECT coalesce(max(attempt), 0) FROM attempts WHERE episode_id = ?",
                                   (episode_id,)).fetchone()[0] + 1
            attempt_id = attempt_id_for(episode_id, attempt)
            conn.execute(
                "INSERT INTO attempts (attempt_id, episode_id, attempt, claim_token_hash, state, started_at, owner_json) "
                "VALUES (?, ?, ?, ?, 'running', ?, ?)",
                (attempt_id, episode_id, attempt, token_hash(token), self.clock(), _canonical(process_identity(self.runner_id))))
            updated = conn.execute("UPDATE episodes SET state = 'claimed' WHERE episode_id = ? AND state = 'pending'",
                                   (episode_id,)).rowcount
            if updated != 1:
                raise QueueError(f"{episode_id} changed state while being claimed")
            self._append("episode_claimed", attempt_id, {"episode_id": episode_id, "attempt": attempt})
            self._append("attempt_started", attempt_id, {"episode_id": episode_id, "attempt": attempt,
                                                         "attempt_dir": attempt_dir(episode_id, attempt) if attempt_dir else None})
        return Claim(EpisodeSpec.from_dict(json.loads(row["episode_json"])), attempt, attempt_id, token)

    def _check_claim(self, conn: sqlite3.Connection, claim: Claim) -> None:
        row = conn.execute("SELECT state, claim_token_hash FROM attempts WHERE attempt_id = ?", (claim.attempt_id,)).fetchone()
        if row is None or row["state"] != "running" or row["claim_token_hash"] != token_hash(claim.token):
            raise ClaimLost(f"attempt {claim.attempt_id} is not held by this claim")
        state = conn.execute("SELECT state FROM episodes WHERE episode_id = ?", (claim.episode_id,)).fetchone()["state"]
        if state != "claimed":
            raise ClaimLost(f"{claim.episode_id} is {state}, not claimed")

    def event(self, claim: Claim, event: str, **payload: Any) -> dict[str, Any]:
        """A progress event for a held attempt (short transaction; the claim token is checked)."""
        if event in ("run_started", "run_resumed", "run_finished", "episode_claimed", "episode_committed",
                     "attempt_finished", "mirror_verified"):
            raise ValueError(f"{event} is written by the queue itself")
        with self._transaction() as conn:
            self._check_claim(conn, claim)
            return self._append(event, claim.attempt_id, {"episode_id": claim.episode_id, **payload})

    def retry(self, claim: Claim, *, outcome: str, reason_code: str | None, evidence: Mapping[str, Any] | None = None) -> None:
        """End a held attempt without a result (infrastructure); the episode is pending again for a new attempt."""
        with self._transaction() as conn:
            self._check_claim(conn, claim)
            conn.execute("UPDATE attempts SET state = 'failed', claim_token_hash = NULL, finished_at = ?, outcome = ?, "
                         "reason_code = ?, evidence_json = ? WHERE attempt_id = ?",
                         (self.clock(), outcome, reason_code, _canonical(redact(dict(evidence or {}), self.secrets)),
                          claim.attempt_id))
            conn.execute("UPDATE episodes SET state = 'pending' WHERE episode_id = ?", (claim.episode_id,))
            self._append("attempt_finished", claim.attempt_id, {"episode_id": claim.episode_id, "attempt": claim.attempt,
                                                                "state": "failed", "outcome": outcome,
                                                                "reason_code": reason_code, "retry": True})

    def commit(self, claim: Claim, *, status: str, outcome: str, reason_code: str | None, result_sha256: str,
               artifacts: Sequence[ArtifactRef], evidence: Mapping[str, Any] | None = None,
               journal_sha256: str | None = None, child_manifest_sha256: str | None = None,
               replay_sha256: str | None = None) -> dict[str, Any]:
        """Commit the attempt's result in one transaction: artifact index, events, episode committed, claim released."""
        names = [artifact.logical_name for artifact in artifacts]
        if len(set(names)) != len(names):
            raise ValueError("artifact logical names are unique within an attempt")
        with self._transaction() as conn:
            self._check_claim(conn, claim)
            for artifact in artifacts:
                conn.execute("INSERT INTO artifacts (attempt_id, logical_name, relative_path, sha256, bytes, required, durable) "
                             "VALUES (?, ?, ?, ?, ?, ?, 0)",
                             (claim.attempt_id, artifact.logical_name, artifact.relative_path, artifact.sha256,
                              artifact.bytes, int(artifact.required)))
            conn.execute(
                "UPDATE attempts SET state = 'committed', claim_token_hash = NULL, finished_at = ?, outcome = ?, "
                "reason_code = ?, evidence_json = ?, journal_sha256 = ?, child_manifest_sha256 = ?, replay_sha256 = ? "
                "WHERE attempt_id = ?",
                (self.clock(), outcome, reason_code, _canonical(redact({**dict(evidence or {}), "status": status}, self.secrets)),
                 journal_sha256, child_manifest_sha256, replay_sha256, claim.attempt_id))
            conn.execute("UPDATE episodes SET state = 'committed', committed_attempt = ?, result_sha256 = ? WHERE episode_id = ?",
                         (claim.attempt, result_sha256, claim.episode_id))
            self._append("attempt_finished", claim.attempt_id, {"episode_id": claim.episode_id, "attempt": claim.attempt,
                                                                "state": "committed", "outcome": outcome,
                                                                "reason_code": reason_code, "retry": False})
            return self._append("episode_committed", claim.attempt_id, {"episode_id": claim.episode_id,
                                                                        "attempt": claim.attempt, "status": status,
                                                                        "result_sha256": result_sha256})

    # Recovery

    def stale_attempts(self) -> list[dict[str, Any]]:
        """Running attempts not owned by this runner, with the proof that their runner is gone (module docstring)."""
        self._require_lock()
        with self._lock:
            rows = self._conn.execute("SELECT attempt_id, episode_id, attempt, owner_json FROM attempts WHERE state = 'running' "
                                      "ORDER BY attempt_id").fetchall()
        stale = []
        for row in rows:
            owner = json.loads(row["owner_json"] or "{}")
            if owner.get("runner") == self.runner_id:
                continue
            stale.append({"attempt_id": row["attempt_id"], "episode_id": row["episode_id"], "attempt": row["attempt"],
                          "proof": {"runner_lock": "held_exclusively_by_this_runner",
                                    "owner_runner_detached": True, "owner_process_alive": owner_alive(owner),
                                    "commit_in_flight": False}})
        return stale

    def abandon(self, attempt_id: str, *, reason_code: str, evidence: Mapping[str, Any] | None = None) -> None:
        """End a stale attempt whose environment was discarded; its episode is pending again (a new attempt id)."""
        self._require_lock()
        with self._transaction() as conn:
            row = conn.execute("SELECT episode_id, attempt, state, owner_json FROM attempts WHERE attempt_id = ?",
                               (attempt_id,)).fetchone()
            if row is None or row["state"] != "running":
                raise ClaimLost(f"attempt {attempt_id} is not running")
            if json.loads(row["owner_json"] or "{}").get("runner") == self.runner_id:
                raise QueueError("this runner's own live attempt is not stale")
            conn.execute("UPDATE attempts SET state = 'abandoned', claim_token_hash = NULL, finished_at = ?, outcome = 'abandoned', "
                         "reason_code = ?, evidence_json = ? WHERE attempt_id = ?",
                         (self.clock(), reason_code, _canonical(redact(dict(evidence or {}), self.secrets)), attempt_id))
            conn.execute("UPDATE episodes SET state = 'pending' WHERE episode_id = ? AND state = 'claimed'", (row["episode_id"],))
            self._append("attempt_finished", attempt_id, {"episode_id": row["episode_id"], "attempt": row["attempt"],
                                                          "state": "abandoned", "outcome": "abandoned",
                                                          "reason_code": reason_code, "retry": True})

    def adopt(self, attempt_id: str) -> Claim:
        """Take over a stale attempt with a fresh token (to commit ``unknown_effects`` for it; nothing is rerun)."""
        self._require_lock()
        token = _secrets.token_hex(32)
        with self._transaction() as conn:
            row = conn.execute("SELECT a.episode_id, a.attempt, a.state, a.owner_json, e.episode_json FROM attempts a "
                               "JOIN episodes e ON e.episode_id = a.episode_id WHERE a.attempt_id = ?",
                               (attempt_id,)).fetchone()
            if row is None or row["state"] != "running":
                raise ClaimLost(f"attempt {attempt_id} is not running")
            if json.loads(row["owner_json"] or "{}").get("runner") == self.runner_id:
                raise QueueError("this runner's own live attempt is not stale")
            conn.execute("UPDATE attempts SET claim_token_hash = ?, owner_json = ? WHERE attempt_id = ?",
                         (token_hash(token), _canonical(process_identity(self.runner_id)), attempt_id))
        return Claim(EpisodeSpec.from_dict(json.loads(row["episode_json"])), row["attempt"], attempt_id, token)

    def release_restored_claims(self) -> list[str]:
        """After a Drive restore: no live claim ownership survives. Every running attempt is marked abandoned."""
        self._require_lock()
        released = []
        with self._transaction() as conn:
            for row in conn.execute("SELECT attempt_id, episode_id, attempt FROM attempts WHERE state = 'running'").fetchall():
                conn.execute("UPDATE attempts SET state = 'abandoned', claim_token_hash = NULL, finished_at = ?, "
                             "outcome = 'abandoned', reason_code = 'restored_without_claim' WHERE attempt_id = ?",
                             (self.clock(), row["attempt_id"]))
                conn.execute("UPDATE episodes SET state = 'pending' WHERE episode_id = ? AND state = 'claimed'",
                             (row["episode_id"],))
                self._append("attempt_finished", row["attempt_id"], {"episode_id": row["episode_id"], "attempt": row["attempt"],
                                                                     "state": "abandoned", "outcome": "abandoned",
                                                                     "reason_code": "restored_without_claim", "retry": True})
                released.append(row["attempt_id"])
        return released

    # Reads

    def attempts(self, episode_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if episode_id is None:
                rows = self._conn.execute("SELECT * FROM attempts ORDER BY episode_id, attempt").fetchall()
            else:
                rows = self._conn.execute("SELECT * FROM attempts WHERE episode_id = ? ORDER BY attempt", (episode_id,)).fetchall()
        out = []
        for row in rows:
            value = dict(row)
            value.pop("claim_token_hash", None)
            value["evidence"] = json.loads(value.pop("evidence_json") or "null")
            value["owner"] = json.loads(value.pop("owner_json") or "null")
            out.append(value)
        return out

    def episodes(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT episode_id, task_id, mode, condition_id, trial, seed, state, committed_attempt, "
                                      "result_sha256, created_seq FROM episodes ORDER BY created_seq").fetchall()
        return [dict(row) for row in rows]

    def pending_ids(self, limit: int, *, only: Collection[str] | None = None) -> list[str]:
        """The next ``limit`` pending episode ids in declared order (read-only; for look-ahead preparation)."""
        with self._lock:
            if only is None:
                rows = self._conn.execute("SELECT episode_id FROM episodes WHERE state = 'pending' ORDER BY created_seq "
                                          "LIMIT ?", (int(limit),)).fetchall()
                return [row["episode_id"] for row in rows]
            rows = self._conn.execute("SELECT episode_id FROM episodes WHERE state = 'pending' ORDER BY created_seq").fetchall()
        return [row["episode_id"] for row in rows if row["episode_id"] in only][:limit]

    def committed(self) -> list[dict[str, Any]]:
        """Every committed episode with its committed attempt's outcome, status, and artifacts."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT e.episode_id, e.task_id, e.mode, e.condition_id, e.trial, e.seed, e.committed_attempt, e.result_sha256, "
                "a.attempt_id, a.outcome, a.reason_code, a.evidence_json, a.replay_sha256 FROM episodes e JOIN attempts a "
                "ON a.episode_id = e.episode_id AND a.attempt = e.committed_attempt WHERE e.state = 'committed' "
                "ORDER BY e.created_seq").fetchall()
            artifacts = self._conn.execute("SELECT * FROM artifacts ORDER BY attempt_id, logical_name").fetchall()
        by_attempt: dict[str, list[dict[str, Any]]] = {}
        for artifact in artifacts:
            by_attempt.setdefault(artifact["attempt_id"], []).append(dict(artifact))
        out = []
        for row in rows:
            value = dict(row)
            value["evidence"] = json.loads(value.pop("evidence_json") or "null")
            value["status"] = (value["evidence"] or {}).get("status")
            value["artifacts"] = by_attempt.get(row["attempt_id"], [])
            out.append(value)
        return out

    def counts(self) -> dict[str, Any]:
        with self._lock:
            states = self._state_counts(self._conn)
            attempts = {row["state"]: row["n"] for row in self._conn.execute(
                "SELECT state, count(*) AS n FROM attempts GROUP BY state")}
            claims = self._conn.execute("SELECT count(*) FROM attempts WHERE state = 'running'").fetchone()[0]
            undurable = self._conn.execute("SELECT count(*) FROM artifacts WHERE required = 1 AND durable = 0").fetchone()[0]
        return {"episodes": states, "attempts": attempts, "claims_active": claims, "artifacts_not_durable": undurable}

    # Checkpoints

    def backup(self, destination: str | Path) -> dict[str, Any]:
        """A consistent online backup (journal mode DELETE) checked by ``integrity_check``; returns path, bytes, SHA-256."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
        try:
            target = sqlite3.connect(str(temporary), isolation_level=None)
            try:
                with self._lock:
                    self._conn.backup(target)
                target.execute("PRAGMA journal_mode=DELETE")
                integrity = [row[0] for row in target.execute("PRAGMA integrity_check")]
            finally:
                target.close()
            if integrity != ["ok"]:
                raise BackupRefused(f"the new backup failed integrity_check: {integrity[:3]}")
            fsync_path(temporary)
            os.replace(temporary, destination)
            fsync_path(destination.parent)
        except sqlite3.Error as exc:
            raise QueueError(f"queue backup failed: {type(exc).__name__}: {exc}") from None
        finally:
            temporary.unlink(missing_ok=True)
        return {"path": str(destination), "bytes": destination.stat().st_size, "sha256": sha256_file(destination)}

    def record_checkpoint(self, *, local_manifest_sha256: str, queue_backup_sha256: str) -> int:
        with self._transaction() as conn:
            revision = conn.execute("SELECT coalesce(max(revision), 0) FROM checkpoints").fetchone()[0] + 1
            conn.execute("INSERT INTO checkpoints (revision, local_manifest_sha256, queue_backup_sha256, created_at) "
                         "VALUES (?, ?, ?, ?)", (revision, local_manifest_sha256, queue_backup_sha256, self.clock()))
            return revision

    def next_revision(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT coalesce(max(revision), 0) FROM checkpoints").fetchone()[0] + 1

    def mark_durable(self, revision: int, *, drive_manifest_sha256: str, artifacts: Sequence[tuple[str, str]],
                     files: int) -> dict[str, Any]:
        """A Drive checkpoint verified every byte count and hash: mark it and its artifacts durable."""
        with self._transaction() as conn:
            updated = conn.execute("UPDATE checkpoints SET drive_manifest_sha256 = ? WHERE revision = ?",
                                   (drive_manifest_sha256, revision)).rowcount
            if updated != 1:
                raise QueueError(f"checkpoint revision {revision} is not recorded")
            for attempt_id, logical_name in artifacts:
                conn.execute("UPDATE artifacts SET durable = 1 WHERE attempt_id = ? AND logical_name = ?",
                             (attempt_id, logical_name))
            backup = conn.execute("SELECT queue_backup_sha256 FROM checkpoints WHERE revision = ?", (revision,)).fetchone()[0]
            return self._append("mirror_verified", None, {"revision": revision, "files": files,
                                                          "queue_backup_sha256": backup,
                                                          "drive_manifest_sha256": drive_manifest_sha256})

    def checkpoints(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._conn.execute("SELECT * FROM checkpoints ORDER BY revision")]


def open_readonly(path: str | Path) -> sqlite3.Connection:
    """An immutable read-only connection to a snapshot file (never a live, writable queue)."""
    connection = sqlite3.connect(f"file:{quote(str(Path(path).resolve()))}?mode=ro&immutable=1", uri=True,
                                 isolation_level=None)
    connection.row_factory = sqlite3.Row
    return connection


def verify_backup(path: str | Path, *, experiment_sha256: str | None = None, sha256: str | None = None) -> dict[str, Any]:
    """Check a queue backup: its hash (if given), ``integrity_check``, schema version, and experiment. Refuses otherwise."""
    path = Path(path)
    if not path.is_file():
        raise BackupRefused(f"{path.name} is missing")
    actual = sha256_file(path)
    if sha256 is not None and actual != sha256:
        raise BackupRefused(f"{path.name} does not match its recorded SHA-256 (torn or replaced)")
    try:
        connection = open_readonly(path)
        try:
            integrity = [row[0] for row in connection.execute("PRAGMA integrity_check")]
            meta = connection.execute("SELECT version, experiment_sha256, grid_sha256 FROM schema_meta").fetchone()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        raise BackupRefused(f"{path.name} is not a readable queue backup ({type(exc).__name__}); it is never repaired") from None
    if integrity != ["ok"]:
        raise BackupRefused(f"{path.name} failed integrity_check: {integrity[:3]}")
    if meta is None or meta["version"] != PLUMBLINE_QUEUE_VERSION:
        raise BackupRefused(f"{path.name} is not a version {PLUMBLINE_QUEUE_VERSION} Plumbline queue")
    if experiment_sha256 is not None and meta["experiment_sha256"] != experiment_sha256:
        raise BackupRefused(f"{path.name} belongs to another experiment")
    return {"sha256": actual, "bytes": path.stat().st_size, "experiment_sha256": meta["experiment_sha256"],
            "grid_sha256": meta["grid_sha256"], "integrity": "ok"}


__all__ = [
    "ATTEMPT_STATES",
    "ArtifactRef",
    "BackupRefused",
    "Claim",
    "ClaimLost",
    "EPISODE_STATES",
    "EVENTS",
    "PLUMBLINE_QUEUE_VERSION",
    "QueueError",
    "QueueLocked",
    "QueueMismatch",
    "SQLiteQueue",
    "attempt_id_for",
    "event_hash",
    "fsync_path",
    "on_drive",
    "open_readonly",
    "owner_alive",
    "process_identity",
    "redact",
    "sha256_file",
    "token_hash",
    "utc_now",
    "verify_backup",
]
