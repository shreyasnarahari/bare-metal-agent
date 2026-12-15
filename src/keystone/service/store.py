from __future__ import annotations

import json
import os
import re
import secrets
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..bundle.manifest import safe_relative_path
from ..types import KeystoneError, SHA256, stable_identity

TASK_STORE_VERSION = 1
TASK_STATES = frozenset(
    {
        "accepted",
        "running",
        "awaiting_approval",
        "done",
        "failed",
        "cancelled",
        "unknown_effects",
        "infrastructure_retries_exhausted",
    }
)
TERMINAL_STATES = frozenset({"done", "failed", "cancelled", "unknown_effects", "infrastructure_retries_exhausted"})
LEGAL_TRANSITIONS = {
    "accepted": {"running", "cancelled", "unknown_effects", "infrastructure_retries_exhausted"},
    "running": {
        "accepted",
        "awaiting_approval",
        "done",
        "failed",
        "cancelled",
        "unknown_effects",
        "infrastructure_retries_exhausted",
    },
    "awaiting_approval": {"cancelled", "unknown_effects"},
    "done": set(),
    "failed": set(),
    "cancelled": set(),
    "unknown_effects": set(),
    "infrastructure_retries_exhausted": set(),
}
IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9_-]{8,128}")
ASK_ID = re.compile(r"ask_[0-9a-f]{24}")
TASK_ID = re.compile(r"kst_[0-9a-f]{24}")
SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tasks (
    task_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    state TEXT NOT NULL,
    route TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    request_json TEXT NOT NULL,
    result_json TEXT,
    failure_reason TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 0,
    owner TEXT,
    retry_of TEXT REFERENCES tasks(task_id),
    checkpoint_json TEXT
);
CREATE INDEX IF NOT EXISTS tasks_tenant_state ON tasks(tenant_id, state);
CREATE TABLE IF NOT EXISTS idempotency (
    tenant_id TEXT NOT NULL,
    route TEXT NOT NULL,
    key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    created_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, route, key)
);
CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    tenant_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    public_json TEXT NOT NULL,
    committed_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS events_task_id ON events(task_id, event_id);
CREATE TABLE IF NOT EXISTS approvals (
    ask_id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    tenant_id TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    request_json TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    consumed_by TEXT
);
CREATE INDEX IF NOT EXISTS approvals_task ON approvals(task_id, state);
CREATE TABLE IF NOT EXISTS grants (
    tenant_id TEXT NOT NULL,
    ask_id TEXT NOT NULL REFERENCES approvals(ask_id),
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    decision TEXT NOT NULL,
    grant_id TEXT NOT NULL UNIQUE,
    retry_task_id TEXT REFERENCES tasks(task_id),
    created_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, ask_id, idempotency_key)
);
CREATE TABLE IF NOT EXISTS effects (
    tenant_id TEXT NOT NULL,
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    step_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    arguments_sha256 TEXT NOT NULL,
    state TEXT NOT NULL,
    intent_json TEXT NOT NULL,
    receipt_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, task_id, step_id, tool, arguments_sha256)
);
CREATE TABLE IF NOT EXISTS checkpoints (
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    sequence INTEGER NOT NULL,
    checkpoint_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (task_id, sequence)
);
CREATE TABLE IF NOT EXISTS artifact_links (
    task_id TEXT NOT NULL REFERENCES tasks(task_id),
    kind TEXT NOT NULL,
    path TEXT NOT NULL,
    size INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    PRIMARY KEY (task_id, kind, path)
);
"""


class TaskStoreError(KeystoneError):
    pass


class IdempotencyConflict(TaskStoreError):
    def __init__(self) -> None:
        super().__init__("idempotency key was used for a different request", code="idempotency_conflict")


class IllegalTransition(TaskStoreError):
    def __init__(self, current: str, target: str) -> None:
        super().__init__(f"illegal task transition {current} -> {target}", code="illegal_transition")
        self.current, self.target = current, target


class ApprovalConflict(TaskStoreError):
    def __init__(self, reason: str = "approval_conflict") -> None:
        super().__init__("approval is expired, consumed, or does not match", code=reason)


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def _decode(value: str | None) -> Any:
    return json.loads(value) if value is not None else None


def _public_data(data: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "task_id",
        "state",
        "attempt",
        "reason",
        "code",
        "ask_id",
        "retry_task_id",
        "grant_id",
        "expires_at",
        "request_hash",
        "checkpoint_sequence",
        "effect_state",
    }
    if not set(data) <= allowed:
        raise TaskStoreError("event contains a non-public field", code="private_event_refused")
    result: dict[str, Any] = {}
    for key, value in data.items():
        if not isinstance(value, (str, int, float, bool, type(None))) or len(str(value)) > 256:
            raise TaskStoreError("event values must be bounded scalars", code="private_event_refused")
        result[key] = value
    return result


class TaskStore:
    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 250) -> None:
        if not 1 <= busy_timeout_ms <= 5000:
            raise TaskStoreError("SQLite busy timeout must be in [1, 5000] ms", pointer="busy_timeout_ms")
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            str(path), timeout=busy_timeout_ms / 1000, isolation_level=None, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute(f"PRAGMA busy_timeout={busy_timeout_ms}")
        self._connection.execute("PRAGMA foreign_keys=ON")
        self._connection.execute("PRAGMA synchronous=FULL")
        self._connection.execute("PRAGMA journal_mode=WAL")
        existing = self._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone()
        if existing:
            row = self._connection.execute("SELECT value FROM metadata WHERE key='task_store_version'").fetchone()
            if row is None or row["value"] != str(TASK_STORE_VERSION):
                self._connection.close()
                raise TaskStoreError("unknown or torn task store schema", code="unknown_task_store_schema")
        else:
            if self._connection.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
                self._connection.close()
                raise TaskStoreError("database has tables but no Keystone schema marker", code="unknown_task_store_schema")
            try:
                self._connection.executescript(
                    "BEGIN IMMEDIATE;\n"
                    + SCHEMA
                    + f"\nINSERT INTO metadata(key,value) VALUES('task_store_version','{TASK_STORE_VERSION}');"
                    + f"\nPRAGMA user_version={TASK_STORE_VERSION};\nCOMMIT;"
                )
            except BaseException:
                self._connection.execute("ROLLBACK")
                self._connection.close()
                raise

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                yield self._connection
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise
            else:
                self._connection.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self._connection.execute("PRAGMA wal_checkpoint(FULL)")
            self._connection.close()

    def flush(self) -> None:
        with self._lock:
            self._connection.execute("PRAGMA wal_checkpoint(FULL)")

    def _task(self, connection: sqlite3.Connection, tenant_id: str, task_id: str) -> sqlite3.Row | None:
        return connection.execute(
            "SELECT * FROM tasks WHERE tenant_id=? AND task_id=?", (tenant_id, task_id)
        ).fetchone()

    @staticmethod
    def _task_dict(row: sqlite3.Row, *, include_request: bool = False) -> dict[str, Any]:
        result = {
            "task_id": row["task_id"],
            "tenant_id": row["tenant_id"],
            "state": row["state"],
            "route": row["route"],
            "request_hash": row["request_hash"],
            "result": _decode(row["result_json"]),
            "failure_reason": row["failure_reason"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "attempt": row["attempt"],
            "retry_of": row["retry_of"],
            "event_url": f"/v1/tasks/{row['task_id']}/events",
        }
        if row["state"] == "awaiting_approval" and row["checkpoint_json"]:
            checkpoint = _decode(row["checkpoint_json"])
            result["approval"] = {"ask_id": checkpoint["ask_id"], "request_hash": checkpoint["request_hash"]}
        if include_request:
            result["request"] = _decode(row["request_json"])
            result["checkpoint"] = _decode(row["checkpoint_json"])
        return result

    def get_task(self, tenant_id: str, task_id: str, *, include_request: bool = False) -> dict[str, Any] | None:
        if not TASK_ID.fullmatch(task_id):
            return None
        with self._lock:
            row = self._task(self._connection, tenant_id, task_id)
            return self._task_dict(row, include_request=include_request) if row is not None else None

    def create_task(
        self,
        tenant_id: str,
        route: str,
        idempotency_key: str,
        request: Mapping[str, Any],
        *,
        now: float | None = None,
        task_id: str | None = None,
    ) -> tuple[dict[str, Any], bool]:
        if not IDEMPOTENCY_KEY.fullmatch(idempotency_key):
            raise TaskStoreError("invalid Idempotency-Key", code="invalid_idempotency_key")
        request_json = _json(request)
        if len(request_json.encode("utf-8")) > 1024 * 1024:
            raise TaskStoreError("task request exceeds the store bound", code="request_too_large")
        request_hash = stable_identity(request)
        created_at = time.time() if now is None else float(now)
        identifier = task_id or "kst_" + secrets.token_hex(12)
        if not TASK_ID.fullmatch(identifier):
            raise TaskStoreError("invalid task id", code="invalid_task_id")
        with self._transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM idempotency WHERE tenant_id=? AND route=? AND key=?",
                (tenant_id, route, idempotency_key),
            ).fetchone()
            if existing:
                if existing["request_hash"] != request_hash:
                    raise IdempotencyConflict()
                row = self._task(connection, tenant_id, existing["task_id"])
                if row is None:
                    raise TaskStoreError("idempotency record has no task", code="torn_store")
                return self._task_dict(row), False
            connection.execute(
                """INSERT INTO tasks(task_id,tenant_id,state,route,request_hash,request_json,created_at,updated_at)
                   VALUES(?,?,'accepted',?,?,?,?,?)""",
                (identifier, tenant_id, route, request_hash, request_json, created_at, created_at),
            )
            connection.execute(
                "INSERT INTO idempotency(tenant_id,route,key,request_hash,task_id,created_at) VALUES(?,?,?,?,?,?)",
                (tenant_id, route, idempotency_key, request_hash, identifier, created_at),
            )
            self._event(connection, tenant_id, identifier, "accepted", {"task_id": identifier, "state": "accepted"}, created_at)
            row = self._task(connection, tenant_id, identifier)
            return self._task_dict(row), True

    @staticmethod
    def _event(
        connection: sqlite3.Connection,
        tenant_id: str,
        task_id: str,
        kind: str,
        data: Mapping[str, Any],
        now: float,
    ) -> int:
        public = _public_data(data)
        cursor = connection.execute(
            "INSERT INTO events(task_id,tenant_id,kind,public_json,committed_at) VALUES(?,?,?,?,?)",
            (task_id, tenant_id, kind, _json(public), now),
        )
        return int(cursor.lastrowid)

    def append_event(self, tenant_id: str, task_id: str, kind: str, data: Mapping[str, Any], *, now: float | None = None) -> int:
        with self._transaction() as connection:
            if self._task(connection, tenant_id, task_id) is None:
                raise TaskStoreError("task is not visible to this tenant", code="task_not_found")
            return self._event(connection, tenant_id, task_id, kind, data, time.time() if now is None else now)

    def events(self, tenant_id: str, task_id: str, *, after: int = 0, limit: int = 100) -> list[dict[str, Any]]:
        if type(after) is not int or after < 0 or not 1 <= limit <= 200:
            raise TaskStoreError("invalid event replay bounds", code="invalid_event_bounds")
        with self._lock:
            if self._task(self._connection, tenant_id, task_id) is None:
                return []
            rows = self._connection.execute(
                "SELECT * FROM events WHERE tenant_id=? AND task_id=? AND event_id>? ORDER BY event_id LIMIT ?",
                (tenant_id, task_id, after, limit),
            ).fetchall()
        return [
            {
                "event_id": row["event_id"],
                "task_id": row["task_id"],
                "kind": row["kind"],
                "data": _decode(row["public_json"]),
                "committed_at": row["committed_at"],
            }
            for row in rows
        ]

    def transition(
        self,
        tenant_id: str,
        task_id: str,
        target: str,
        *,
        result: Mapping[str, Any] | None = None,
        reason: str | None = None,
        owner: str | None = None,
        checkpoint: Mapping[str, Any] | None = None,
        increment_attempt: bool = False,
        now: float | None = None,
    ) -> dict[str, Any]:
        if target not in TASK_STATES:
            raise TaskStoreError("unknown task state", code="illegal_transition")
        changed_at = time.time() if now is None else float(now)
        with self._transaction() as connection:
            row = self._task(connection, tenant_id, task_id)
            if row is None:
                raise TaskStoreError("task is not visible to this tenant", code="task_not_found")
            current = row["state"]
            if target not in LEGAL_TRANSITIONS[current]:
                raise IllegalTransition(current, target)
            attempt = row["attempt"] + (1 if increment_attempt else 0)
            connection.execute(
                """UPDATE tasks SET state=?,result_json=COALESCE(?,result_json),failure_reason=?,
                   updated_at=?,attempt=?,owner=?,checkpoint_json=COALESCE(?,checkpoint_json) WHERE task_id=?""",
                (
                    target,
                    _json(result) if result is not None else None,
                    reason,
                    changed_at,
                    attempt,
                    owner,
                    _json(checkpoint) if checkpoint is not None else None,
                    task_id,
                ),
            )
            data = {
                "task_id": task_id,
                "state": target,
                "attempt": attempt,
                "reason": reason,
            }
            self._event(connection, tenant_id, task_id, target, data, changed_at)
            updated = self._task(connection, tenant_id, task_id)
            return self._task_dict(updated)

    def request_approval(
        self,
        tenant_id: str,
        task_id: str,
        ask_id: str,
        request: Mapping[str, Any],
        *,
        request_hash: str,
        expires_at: float,
        checkpoint: Mapping[str, Any],
        now: float | None = None,
    ) -> None:
        if not ASK_ID.fullmatch(ask_id) or not SHA256.fullmatch(request_hash) or stable_identity(request) != request_hash:
            raise TaskStoreError("ASK id or exact request hash is invalid", code="invalid_approval_request")
        created = time.time() if now is None else float(now)
        if expires_at <= created:
            raise TaskStoreError("ASK expiry must be in the future", code="invalid_approval_request")
        with self._transaction() as connection:
            row = self._task(connection, tenant_id, task_id)
            if row is None:
                raise TaskStoreError("task is not visible to this tenant", code="task_not_found")
            if row["state"] != "running":
                raise IllegalTransition(row["state"], "awaiting_approval")
            sequence_row = connection.execute(
                "SELECT COALESCE(MAX(sequence),0)+1 AS sequence FROM checkpoints WHERE task_id=?", (task_id,)
            ).fetchone()
            sequence = sequence_row["sequence"]
            checkpoint_document = {"checkpoint": dict(checkpoint), "ask_id": ask_id, "request_hash": request_hash}
            connection.execute(
                "INSERT INTO checkpoints(task_id,sequence,checkpoint_json,created_at) VALUES(?,?,?,?)",
                (task_id, sequence, _json(checkpoint_document), created),
            )
            connection.execute(
                """INSERT INTO approvals(ask_id,task_id,tenant_id,request_hash,request_json,state,created_at,expires_at)
                   VALUES(?,?,?,?,?,'open',?,?)""",
                (ask_id, task_id, tenant_id, request_hash, _json(request), created, expires_at),
            )
            connection.execute(
                "UPDATE tasks SET state='awaiting_approval',checkpoint_json=?,updated_at=?,owner=NULL WHERE task_id=?",
                (_json(checkpoint_document), created, task_id),
            )
            self._event(
                connection,
                tenant_id,
                task_id,
                "awaiting_approval",
                {"task_id": task_id, "state": "awaiting_approval", "ask_id": ask_id, "request_hash": request_hash, "expires_at": expires_at, "checkpoint_sequence": sequence},
                created,
            )

    def approval(self, tenant_id: str, task_id: str, ask_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._connection.execute(
                "SELECT * FROM approvals WHERE tenant_id=? AND task_id=? AND ask_id=?", (tenant_id, task_id, ask_id)
            ).fetchone()
        if row is None:
            return None
        return {
            "ask_id": ask_id,
            "task_id": task_id,
            "request_hash": row["request_hash"],
            "request": _decode(row["request_json"]),
            "state": row["state"],
            "expires_at": row["expires_at"],
            "retry_task_id": row["consumed_by"],
        }

    def decide_approval(
        self,
        tenant_id: str,
        task_id: str,
        ask_id: str,
        *,
        decision: str,
        request_hash: str,
        idempotency_key: str,
        now: float | None = None,
    ) -> dict[str, Any]:
        if decision not in ("approve", "deny") or not IDEMPOTENCY_KEY.fullmatch(idempotency_key):
            raise ApprovalConflict("invalid_approval_decision")
        decided = time.time() if now is None else float(now)
        grant_id = "grt_" + secrets.token_hex(12)
        with self._transaction() as connection:
            ask = connection.execute(
                "SELECT * FROM approvals WHERE tenant_id=? AND task_id=? AND ask_id=?", (tenant_id, task_id, ask_id)
            ).fetchone()
            if ask is None:
                raise ApprovalConflict("approval_not_found")
            existing = connection.execute(
                "SELECT * FROM grants WHERE tenant_id=? AND ask_id=? AND idempotency_key=?",
                (tenant_id, ask_id, idempotency_key),
            ).fetchone()
            if existing:
                if existing["request_hash"] != request_hash or existing["decision"] != decision:
                    raise ApprovalConflict("approval_idempotency_conflict")
                return {
                    "ask_id": ask_id,
                    "decision": decision,
                    "grant_id": existing["grant_id"],
                    "retry_task_id": existing["retry_task_id"],
                    "idempotent": True,
                }
            if ask["state"] != "open" or ask["expires_at"] <= decided:
                raise ApprovalConflict("approval_expired_or_consumed")
            if ask["request_hash"] != request_hash:
                raise ApprovalConflict("approval_request_mismatch")
            original = self._task(connection, tenant_id, task_id)
            if original is None or original["state"] != "awaiting_approval":
                raise ApprovalConflict("approval_task_not_waiting")
            retry_id: str | None = None
            if decision == "approve":
                retry_id = "kst_" + secrets.token_hex(12)
                connection.execute(
                    """INSERT INTO tasks(task_id,tenant_id,state,route,request_hash,request_json,created_at,updated_at,retry_of)
                       VALUES(?,?,'accepted',?,?,?,?,?,?)""",
                    (
                        retry_id,
                        tenant_id,
                        original["route"],
                        original["request_hash"],
                        original["request_json"],
                        decided,
                        decided,
                        task_id,
                    ),
                )
                self._event(
                    connection,
                    tenant_id,
                    retry_id,
                    "approved_retry",
                    {"task_id": retry_id, "state": "accepted", "ask_id": ask_id, "grant_id": grant_id},
                    decided,
                )
            connection.execute("UPDATE approvals SET state='consumed',consumed_by=? WHERE ask_id=?", (retry_id, ask_id))
            connection.execute(
                """INSERT INTO grants(tenant_id,ask_id,idempotency_key,request_hash,decision,grant_id,retry_task_id,created_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (tenant_id, ask_id, idempotency_key, request_hash, decision, grant_id, retry_id, decided),
            )
            reason = "approved_retry" if retry_id else "approval_denied"
            connection.execute(
                "UPDATE tasks SET state='cancelled',failure_reason=?,updated_at=?,owner=NULL WHERE task_id=?",
                (reason, decided, task_id),
            )
            self._event(
                connection,
                tenant_id,
                task_id,
                reason,
                {"task_id": task_id, "state": "cancelled", "reason": reason, "ask_id": ask_id, "retry_task_id": retry_id, "grant_id": grant_id},
                decided,
            )
            return {"ask_id": ask_id, "decision": decision, "grant_id": grant_id, "retry_task_id": retry_id, "idempotent": False}

    def effect_intent(
        self,
        tenant_id: str,
        task_id: str,
        step_id: str,
        tool: str,
        arguments: Mapping[str, Any],
        *,
        intent: Mapping[str, Any],
        now: float | None = None,
    ) -> dict[str, Any]:
        arguments_sha256 = stable_identity(arguments)
        created = time.time() if now is None else float(now)
        with self._transaction() as connection:
            key = (tenant_id, task_id, step_id, tool, arguments_sha256)
            existing = connection.execute(
                "SELECT * FROM effects WHERE tenant_id=? AND task_id=? AND step_id=? AND tool=? AND arguments_sha256=?", key
            ).fetchone()
            if existing:
                if existing["intent_json"] != _json(intent):
                    raise TaskStoreError("effect key was used for a different intent", code="effect_idempotency_conflict")
                return self._effect_dict(existing)
            if self._task(connection, tenant_id, task_id) is None:
                raise TaskStoreError("task is not visible to this tenant", code="task_not_found")
            connection.execute(
                """INSERT INTO effects(tenant_id,task_id,step_id,tool,arguments_sha256,state,intent_json,created_at,updated_at)
                   VALUES(?,?,?,?,?,'intended',?,?,?)""",
                (*key, _json(intent), created, created),
            )
            self._event(connection, tenant_id, task_id, "effect_intent", {"task_id": task_id, "effect_state": "intended"}, created)
            row = connection.execute(
                "SELECT * FROM effects WHERE tenant_id=? AND task_id=? AND step_id=? AND tool=? AND arguments_sha256=?", key
            ).fetchone()
            return self._effect_dict(row)

    @staticmethod
    def _effect_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "tenant_id": row["tenant_id"],
            "task_id": row["task_id"],
            "step_id": row["step_id"],
            "tool": row["tool"],
            "arguments_sha256": row["arguments_sha256"],
            "state": row["state"],
            "intent": _decode(row["intent_json"]),
            "receipt": _decode(row["receipt_json"]),
        }

    def record_effect_receipt(
        self,
        tenant_id: str,
        task_id: str,
        step_id: str,
        tool: str,
        arguments_sha256: str,
        receipt: Mapping[str, Any],
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        key = (tenant_id, task_id, step_id, tool, arguments_sha256)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT * FROM effects WHERE tenant_id=? AND task_id=? AND step_id=? AND tool=? AND arguments_sha256=?", key
            ).fetchone()
            if row is None:
                raise TaskStoreError("receipt has no recorded intent", code="effect_intent_missing")
            if row["state"] == "committed":
                if row["receipt_json"] != _json(receipt):
                    raise TaskStoreError("effect receipt differs from the committed receipt", code="effect_receipt_conflict")
                return self._effect_dict(row)
            connection.execute(
                "UPDATE effects SET state='committed',receipt_json=?,updated_at=? WHERE tenant_id=? AND task_id=? AND step_id=? AND tool=? AND arguments_sha256=?",
                (_json(receipt), time.time() if now is None else now, *key),
            )
            self._event(connection, tenant_id, task_id, "effect_committed", {"task_id": task_id, "effect_state": "committed"}, time.time() if now is None else now)
            updated = connection.execute(
                "SELECT * FROM effects WHERE tenant_id=? AND task_id=? AND step_id=? AND tool=? AND arguments_sha256=?", key
            ).fetchone()
            return self._effect_dict(updated)

    def pending_effects(self, tenant_id: str, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute(
                "SELECT * FROM effects WHERE tenant_id=? AND task_id=? AND state!='committed' ORDER BY created_at,step_id",
                (tenant_id, task_id),
            ).fetchall()
            return [self._effect_dict(row) for row in rows]

    def recoverable_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM tasks WHERE state='running' ORDER BY created_at").fetchall()
            return [self._task_dict(row, include_request=True) for row in rows]

    def accepted_tasks(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._connection.execute("SELECT * FROM tasks WHERE state='accepted' ORDER BY created_at").fetchall()
            return [self._task_dict(row, include_request=True) for row in rows]

    def link_artifact(self, tenant_id: str, task_id: str, kind: str, path: str, size: int, sha256: str) -> None:
        relative = safe_relative_path(path)
        if not SHA256.fullmatch(sha256) or type(size) is not int or size < 0:
            raise TaskStoreError("artifact identity is invalid", code="invalid_artifact")
        with self._transaction() as connection:
            if self._task(connection, tenant_id, task_id) is None:
                raise TaskStoreError("task is not visible to this tenant", code="task_not_found")
            connection.execute(
                "INSERT OR REPLACE INTO artifact_links(task_id,kind,path,size,sha256) VALUES(?,?,?,?,?)",
                (task_id, kind, relative, size, sha256),
            )

    def backup(self, destination: str | Path) -> Path:
        target = Path(destination)
        if target.exists():
            raise TaskStoreError("backup destination must not exist", code="backup_exists")
        target.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            backup = sqlite3.connect(target)
            try:
                self._connection.backup(backup)
                backup.execute("PRAGMA synchronous=FULL")
                backup.close()
            except BaseException:
                backup.close()
                target.unlink(missing_ok=True)
                raise
        with target.open("rb") as stream:
            os.fsync(stream.fileno())
        return target

    @classmethod
    def restore(cls, backup: str | Path, destination_directory: str | Path) -> TaskStore:
        source, directory = Path(backup), Path(destination_directory)
        if directory.exists():
            raise TaskStoreError("restore must target a new directory", code="restore_exists")
        directory.mkdir(parents=True)
        destination = directory / "tasks.sqlite"
        try:
            shutil_copy(source, destination)
            connection = sqlite3.connect(destination)
            try:
                if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise TaskStoreError("restored store failed integrity_check", code="restore_invalid")
                if connection.execute("PRAGMA foreign_key_check").fetchone():
                    raise TaskStoreError("restored store has broken foreign keys", code="restore_invalid")
                row = connection.execute("SELECT value FROM metadata WHERE key='task_store_version'").fetchone()
                if row is None or row[0] != str(TASK_STORE_VERSION):
                    raise TaskStoreError("restored store schema is unknown", code="restore_invalid")
                connection.execute("UPDATE tasks SET owner=NULL")
                connection.commit()
            finally:
                connection.close()
        except BaseException:
            import shutil

            shutil.rmtree(directory, ignore_errors=True)
            raise
        return cls(destination)


def shutil_copy(source: Path, destination: Path) -> None:
    import shutil

    with source.open("rb") as input_file, destination.open("xb") as output_file:
        shutil.copyfileobj(input_file, output_file, length=1024 * 1024)
        output_file.flush()
        os.fsync(output_file.fileno())


__all__ = [
    "ApprovalConflict",
    "IdempotencyConflict",
    "IllegalTransition",
    "LEGAL_TRANSITIONS",
    "TASK_STATES",
    "TASK_STORE_VERSION",
    "TERMINAL_STATES",
    "TaskStore",
    "TaskStoreError",
]
