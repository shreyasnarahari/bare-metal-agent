"""Local WAL queue for topology keys and sealed evaluation evidence."""

from __future__ import annotations

import fcntl
import hashlib
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from plumbline.queue import event_hash, on_drive
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from ..messages import canonical_bytes
from .grid import Grid
from .records import TeamEpisodeRecord

QUEUE_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), version INTEGER NOT NULL, grid TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS units (
  id TEXT PRIMARY KEY, ordinal INTEGER UNIQUE NOT NULL, spec_hash TEXT NOT NULL,
  status TEXT NOT NULL CHECK(status IN ('pending','running','committed')),
  attempt INTEGER NOT NULL DEFAULT 0, record TEXT, record_hash TEXT,
  CHECK((status='committed')=(record IS NOT NULL AND record_hash IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS events (
  seq INTEGER PRIMARY KEY, event TEXT NOT NULL, unit_id TEXT REFERENCES units(id),
  payload TEXT NOT NULL, previous TEXT, sha256 TEXT NOT NULL
);
"""


class QueueError(RuntimeError):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"invalid Switchboard queue at {field}")


def _json(value: Any) -> str:
    return canonical_bytes(value).decode()


def verify_events(conn: sqlite3.Connection) -> str | None:
    previous = None
    states: dict[str, tuple[str, int, str | None]] = {}
    for expected, (seq, event, unit_id, payload, prior, digest) in enumerate(
            conn.execute("SELECT seq,event,unit_id,payload,previous,sha256 FROM events ORDER BY seq")):
        data = strict_json_loads(payload)
        if seq != expected or prior != previous or event_hash(seq, event, unit_id, data, prior) != digest:
            raise QueueError(f"events/{expected}/sha256")
        state, attempt, recorded = states.get(unit_id, ("pending", 0, None))
        if event == "claim" and state == "pending" and data == {"attempt": attempt + 1}:
            states[unit_id] = "running", attempt + 1, None
        elif event == "resume" and state == "running" and data == {"attempt": attempt}:
            pass
        elif event == "retry" and state == "running" and data.get("attempt") == attempt and set(data) == {"attempt", "reason"}:
            states[unit_id] = "pending", attempt, None
        elif (event == "commit" and state == "running" and data.get("attempt") == attempt
              and set(data) == {"attempt", "record_sha256"}):
            states[unit_id] = "committed", attempt, data["record_sha256"]
        else:
            raise QueueError(f"events/{expected}/transition")
        previous = digest
    for unit_id, state, attempt, recorded in conn.execute("SELECT id,status,attempt,record_hash FROM units"):
        if (state, attempt, recorded) != states.get(unit_id, ("pending", 0, None)):
            raise QueueError(f"units/{unit_id}/state")
    return previous


class TeamQueue:
    def __init__(self, path: Path, grid: Grid) -> None:
        if on_drive(path):
            raise QueueError("local_ssd")
        self.path, self.grid = Path(path), grid
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = self.path.with_suffix(".lock").open("a+b")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.conn = sqlite3.connect(self.path, isolation_level=None, timeout=5)
        except BaseException:
            self.lock.close()
            raise
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=FULL")
            self.conn.execute("PRAGMA foreign_keys=ON")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.executescript(SCHEMA)
            with self.transaction():
                self.conn.execute("INSERT OR IGNORE INTO meta VALUES (1,?,?)", (QUEUE_VERSION, grid.sha256))
                if self.conn.execute("SELECT version,grid FROM meta WHERE id=1").fetchone() != (QUEUE_VERSION, grid.sha256):
                    raise QueueError("meta/grid")
                for ordinal, unit in enumerate(grid.units):
                    self.conn.execute("INSERT OR IGNORE INTO units(id,ordinal,spec_hash,status) VALUES (?,?,?,'pending')",
                                      (unit.key.team_id, ordinal, canonical_hash(unit.as_dict())))
            self._verify()
        except BaseException:
            self.close()
            raise

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.conn.execute("COMMIT")
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise

    def _verify(self) -> None:
        verify_events(self.conn)
        rows = self.conn.execute("SELECT id,spec_hash FROM units ORDER BY ordinal").fetchall()
        if rows != [(u.key.team_id, canonical_hash(u.as_dict())) for u in self.grid.units]:
            raise QueueError("units/spec_hash")
        for _ in self.records():
            pass

    def _event(self, name: str, unit_id: str, payload: dict[str, Any]) -> None:
        last = self.conn.execute("SELECT seq,sha256 FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        seq, previous = (last[0] + 1, last[1]) if last else (0, None)
        digest = event_hash(seq, name, unit_id, payload, previous)
        self.conn.execute("INSERT INTO events VALUES (?,?,?,?,?,?)",
                          (seq, name, unit_id, _json(payload), previous, digest))

    def claim(self, episode_id: str) -> tuple[int, bool] | None:
        with self.transaction():
            row = self.conn.execute("SELECT status,attempt FROM units WHERE id=?", (episode_id,)).fetchone()
            if row is None:
                raise QueueError("claim/id")
            status, attempt = row
            if status == "committed":
                return None
            if status == "running":
                self._event("resume", episode_id, {"attempt": attempt})
                return attempt, True
            attempt += 1
            self.conn.execute("UPDATE units SET status='running',attempt=? WHERE id=?", (attempt, episode_id))
            self._event("claim", episode_id, {"attempt": attempt})
            return attempt, False

    def retry(self, episode_id: str, attempt: int, reason: str) -> None:
        with self.transaction():
            changed = self.conn.execute("UPDATE units SET status='pending' WHERE id=? AND attempt=? AND status='running'",
                                        (episode_id, attempt)).rowcount
            if not changed:
                raise QueueError("retry/claim")
            self._event("retry", episode_id, {"attempt": attempt, "reason": reason})

    def commit(self, record: TeamEpisodeRecord, attempt: int) -> None:
        with self.transaction():
            changed = self.conn.execute(
                "UPDATE units SET status='committed',record=?,record_hash=? WHERE id=? AND attempt=? AND status='running'",
                (_json(record.as_dict()), record.sha256, record.episode_id, attempt)).rowcount
            if not changed:
                raise QueueError("commit/claim")
            self._event("commit", record.episode_id, {"attempt": attempt, "record_sha256": record.sha256})

    def records(self) -> Iterator[TeamEpisodeRecord]:
        for episode_id, payload, digest in self.conn.execute(
                "SELECT id,record,record_hash FROM units WHERE status='committed' ORDER BY ordinal"):
            record = TeamEpisodeRecord.from_dict(strict_json_loads(payload))
            if record.episode_id != episode_id or record.sha256 != digest:
                raise QueueError(f"units/{episode_id}/record_hash")
            yield record

    def backup(self, destination: Path) -> dict[str, Any]:
        temporary = destination.with_suffix(".tmp")
        try:
            with sqlite3.connect(temporary) as target:
                self.conn.backup(target)
                target.execute("PRAGMA journal_mode=DELETE")
                if target.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                    raise QueueError("backup/integrity")
                chain = verify_events(target)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return {"grid_sha256": self.grid.sha256, "chain": chain, "sha256": hashlib.sha256(destination.read_bytes()).hexdigest()}

    def close(self) -> None:
        self.conn.close()
        self.lock.close()

    def __enter__(self) -> TeamQueue:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def verify_backup(path: Path, note: dict[str, Any]) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != note["sha256"]:
        raise QueueError("backup/sha256")
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        if conn.execute("SELECT version,grid FROM meta WHERE id=1").fetchone() != (QUEUE_VERSION, note["grid_sha256"]):
            raise QueueError("backup/grid")
        if conn.execute("PRAGMA integrity_check").fetchone() != ("ok",) or verify_events(conn) != note["chain"]:
            raise QueueError("backup/events")
        for identifier, raw, digest in conn.execute("SELECT id,record,record_hash FROM units WHERE status='committed'"):
            if TeamEpisodeRecord.from_dict(strict_json_loads(raw)).sha256 != digest:
                raise QueueError(f"backup/{identifier}/record_hash")
