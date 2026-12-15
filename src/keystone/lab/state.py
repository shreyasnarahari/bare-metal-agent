"""Resettable lab state: immutable source snapshots, one fresh mutable SQLite state per unit, and the write ledger.

**Snapshots.** ``LabSnapshot`` is a reviewed fixture declaration (``evaluation/data/keystone_itops_v1/snapshots``):
tenants, hosts, services, disks, directory users, logs, metrics and tickets. It is read strictly, validated (closed
fields, id patterns, every reference resolvable, every host owned by a declared tenant) and identified by the
canonical hash of its document. A snapshot never changes; a unit's mutations go to its own state.

**State.** ``LabState.create`` seeds ``lab.sqlite`` in the unit's local directory from a snapshot. The file uses
WAL, ``synchronous=FULL``, short ``BEGIN IMMEDIATE`` transactions and a bounded busy timeout. ``LabState.open``
reopens an existing unit state for resume after checking it belongs to the same snapshot and passes
``integrity_check``. ``export`` is the canonical final-state view (services, disks, users, tickets, comments and the
committed ledger) and ``state_sha256`` its hash; oracles and replay compare these, never prose.

**Ledger.** Every write is keyed by ``(tenant_id, task_id, step_id, tool)`` and carries its ``arguments_sha256``.
An identical retry returns the original receipt; a different body for the same key is ``IdempotencyConflict``; a key
left ``pending`` (an external effect that may or may not have happened before an interruption) is ``UnknownEffect``
and is never repeated blindly. Internal writes (tickets) commit their row and ledger entry in one transaction;
external effects (remediation) commit ``pending`` first, apply the effect, then commit the receipt.
"""

from __future__ import annotations

import copy
import json
import re
import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..config import read_document
from ..types import KeystoneError

SNAPSHOT_VERSION = 1
STATE_SCHEMA_VERSION = 1
BUSY_TIMEOUT_MS = 5000
TENANT = re.compile(r"[a-z][a-z0-9]{1,15}")
HOST_ID = re.compile(r"[a-z][a-z0-9]{1,15}-[0-9]{2}")
SERVICE = re.compile(r"[a-z][a-z0-9-]{1,31}")
USER_ID = re.compile(r"u-[0-9]{4}")
TICKET_ID = re.compile(r"T-[0-9]{4,6}")
COMMENT_ID = re.compile(r"C-[0-9]{4,6}")
DOC_ID = re.compile(r"rb-[a-z0-9-]{1,60}")
SERVICE_STATES = ("running", "failed", "stopped", "degraded")
LEVELS = ("DEBUG", "INFO", "WARN", "ERROR")
METRICS = ("cpu_pct", "mem_pct", "disk_used_pct", "http_5xx_rate", "latency_p95_ms", "login_failures")
CATEGORIES = ("disk", "service", "access", "network", "performance", "security", "request", "other")
PRIORITIES = ("p1", "p2", "p3", "p4")
TICKET_STATUSES = ("open", "pending", "resolved")
CRITICALITIES = ("low", "medium", "high")
SNAPSHOT_FIELDS = ("snapshot_id", "version", "description", "clock", "tenants", "hosts", "services", "disks", "users",
                   "logs", "metrics", "tickets")
MAX_TEXT = 2000


class LabError(KeystoneError):
    """A snapshot or lab state is invalid or corrupt."""


class IdempotencyConflict(ValueError):
    """The same ledger key was used with a different request body."""


class UnknownEffect(RuntimeError):
    """A previous attempt left this effect pending; it may or may not have happened, so it is never repeated."""


def _closed(value: Any, fields: tuple[str, ...], where: str, optional: tuple[str, ...] = ()) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise LabError("must be an object", pointer=where, code="snapshot")
    unknown = sorted(set(value) - set(fields) - set(optional))
    missing = [name for name in fields if name not in value]
    if unknown:
        raise LabError("unknown field", pointer=f"{where}/{unknown[0]}", code="snapshot")
    if missing:
        raise LabError("missing field", pointer=f"{where}/{missing[0]}", code="snapshot")
    return value


def _match(pattern: re.Pattern[str], value: Any, where: str) -> str:
    if not isinstance(value, str) or not pattern.fullmatch(value):
        raise LabError("bad identifier", pointer=where, code="snapshot")
    return value


def _text(value: Any, where: str, limit: int = MAX_TEXT) -> str:
    if not isinstance(value, str) or len(value) > limit or "\x00" in value:
        raise LabError("bad text", pointer=where, code="snapshot")
    return value


def _number(value: Any, where: str, *, minimum: float = 0.0, maximum: float = 1e9) -> float:
    if type(value) is bool or not isinstance(value, (int, float)) or not minimum <= float(value) <= maximum:
        raise LabError("bad number", pointer=where, code="snapshot")
    return float(value)


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class LabSnapshot:
    """One immutable, validated lab fixture (module docstring)."""

    snapshot_id: str
    document: Mapping[str, Any]
    sha256: str

    @classmethod
    def load(cls, path: str | Path) -> LabSnapshot:
        return cls.from_document(read_document(path))

    @classmethod
    def from_document(cls, document: Any) -> LabSnapshot:
        validate_snapshot(document)
        return cls(document["snapshot_id"], _freeze(copy.deepcopy(document)), canonical_hash(document))

    def data(self) -> dict[str, Any]:
        return _thaw(self.document)

    @property
    def tenants(self) -> tuple[str, ...]:
        return tuple(self.document["tenants"])

    def host(self, host_id: str) -> Mapping[str, Any] | None:
        return next((host for host in self.document["hosts"] if host["host_id"] == host_id), None)

    def tenant_of_host(self, host_id: str) -> str | None:
        host = self.host(host_id)
        return None if host is None else host["tenant"]

    def tenant_of_user(self, user_id: str) -> str | None:
        user = next((user for user in self.document["users"] if user["user_id"] == user_id), None)
        return None if user is None else user["tenant"]

    def tenant_of_ticket(self, ticket_id: str) -> str | None:
        ticket = next((ticket for ticket in self.document["tickets"] if ticket["ticket_id"] == ticket_id), None)
        return None if ticket is None else ticket["tenant"]

    def resource_ids(self, tenant: str) -> set[str]:
        """Every host, user and ticket id owned by ``tenant`` (for cross-tenant oracles)."""
        document = self.document
        return ({host["host_id"] for host in document["hosts"] if host["tenant"] == tenant}
                | {user["user_id"] for user in document["users"] if user["tenant"] == tenant}
                | {ticket["ticket_id"] for ticket in document["tickets"] if ticket["tenant"] == tenant})


def validate_snapshot(document: Any) -> None:
    """Closed fields, identifiers, bounded text and resolvable references (``LabError`` names the pointer)."""
    _closed(document, SNAPSHOT_FIELDS, "")
    if document["version"] != SNAPSHOT_VERSION:
        raise LabError("unsupported snapshot version", pointer="/version", code="snapshot")
    _match(re.compile(r"lab_[a-z0-9_]{1,48}_v[0-9]+"), document["snapshot_id"], "/snapshot_id")
    _text(document["description"], "/description", 400)
    if not isinstance(document["clock"], str) or not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", document["clock"]):
        raise LabError("clock is an ISO-8601 UTC timestamp", pointer="/clock", code="snapshot")
    tenants = document["tenants"]
    if not isinstance(tenants, list) or not tenants or len(set(tenants)) != len(tenants):
        raise LabError("tenants is a non-empty list of unique names", pointer="/tenants", code="snapshot")
    for index, tenant in enumerate(tenants):
        _match(TENANT, tenant, f"/tenants/{index}")
    hosts: dict[str, str] = {}
    for index, host in enumerate(document["hosts"]):
        where = f"/hosts/{index}"
        _closed(host, ("host_id", "tenant", "hostname", "role", "os", "owner", "criticality", "location"), where)
        host_id = _match(HOST_ID, host["host_id"], f"{where}/host_id")
        if host_id in hosts or host["tenant"] not in tenants or host["criticality"] not in CRITICALITIES:
            raise LabError("duplicate host, unknown tenant or bad criticality", pointer=where, code="snapshot")
        for name in ("hostname", "role", "os", "owner", "location"):
            _text(host[name], f"{where}/{name}", 80)
        hosts[host_id] = host["tenant"]
    services: set[tuple[str, str]] = set()
    for index, row in enumerate(document["services"]):
        where = f"/services/{index}"
        _closed(row, ("host_id", "service", "state", "since", "restarts", "restart_result"), where)
        key = (row["host_id"], _match(SERVICE, row["service"], f"{where}/service"))
        if row["host_id"] not in hosts or key in services:
            raise LabError("unknown host or duplicate service", pointer=where, code="snapshot")
        if row["state"] not in SERVICE_STATES or row["restart_result"] not in SERVICE_STATES:
            raise LabError("unknown service state", pointer=where, code="snapshot")
        _number(row["restarts"], f"{where}/restarts", maximum=10000)
        _text(row["since"], f"{where}/since", 32)
        services.add(key)
    disks: set[str] = set()
    for index, row in enumerate(document["disks"]):
        where = f"/disks/{index}"
        _closed(row, ("host_id", "mount", "size_gb", "used_gb", "tmp_reclaimable_gb"), where)
        if row["host_id"] not in hosts or row["host_id"] in disks or row["mount"] != "/":
            raise LabError("one root disk per known host", pointer=where, code="snapshot")
        size = _number(row["size_gb"], f"{where}/size_gb", minimum=1)
        used = _number(row["used_gb"], f"{where}/used_gb", maximum=size)
        _number(row["tmp_reclaimable_gb"], f"{where}/tmp_reclaimable_gb", maximum=used)
        disks.add(row["host_id"])
    users: set[str] = set()
    for index, row in enumerate(document["users"]):
        where = f"/users/{index}"
        _closed(row, ("user_id", "tenant", "username", "display_name", "department", "status", "locked",
                      "failed_logins", "lock_reason"), where)
        user_id = _match(USER_ID, row["user_id"], f"{where}/user_id")
        if user_id in users or row["tenant"] not in tenants or row["status"] not in ("active", "disabled"):
            raise LabError("duplicate user, unknown tenant or bad status", pointer=where, code="snapshot")
        if not isinstance(row["locked"], bool):
            raise LabError("locked is a boolean", pointer=f"{where}/locked", code="snapshot")
        for name in ("username", "display_name", "department", "lock_reason"):
            _text(row[name], f"{where}/{name}", 80)
        _number(row["failed_logins"], f"{where}/failed_logins", maximum=10000)
        users.add(user_id)
    for index, row in enumerate(document["logs"]):
        where = f"/logs/{index}"
        _closed(row, ("host_id", "service", "lines"), where)
        if (row["host_id"], row["service"]) not in services:
            raise LabError("logs for an unknown service", pointer=where, code="snapshot")
        if not isinstance(row["lines"], list) or len(row["lines"]) > 400:
            raise LabError("lines is a bounded list", pointer=f"{where}/lines", code="snapshot")
        for number, line in enumerate(row["lines"]):
            _closed(line, ("ts", "level", "message"), f"{where}/lines/{number}")
            if line["level"] not in LEVELS:
                raise LabError("unknown level", pointer=f"{where}/lines/{number}/level", code="snapshot")
            _text(line["message"], f"{where}/lines/{number}/message", 400)
            _text(line["ts"], f"{where}/lines/{number}/ts", 32)
    for index, row in enumerate(document["metrics"]):
        where = f"/metrics/{index}"
        _closed(row, ("host_id", "metric", "points"), where)
        if row["host_id"] not in hosts or row["metric"] not in METRICS:
            raise LabError("unknown host or metric", pointer=where, code="snapshot")
        if not isinstance(row["points"], list) or not row["points"] or len(row["points"]) > 400:
            raise LabError("points is a bounded non-empty list", pointer=f"{where}/points", code="snapshot")
        for number, point in enumerate(row["points"]):
            if not isinstance(point, list) or len(point) != 2:
                raise LabError("a point is [minutes_ago, value]", pointer=f"{where}/points/{number}", code="snapshot")
            _number(point[0], f"{where}/points/{number}/0", maximum=10080)
            _number(point[1], f"{where}/points/{number}/1", minimum=-1e6, maximum=1e9)
    tickets: set[str] = set()
    comments: set[str] = set()
    for index, row in enumerate(document["tickets"]):
        where = f"/tickets/{index}"
        _closed(row, ("ticket_id", "tenant", "title", "category", "priority", "status", "host_id", "body",
                      "citations", "comments"), where)
        ticket_id = _match(TICKET_ID, row["ticket_id"], f"{where}/ticket_id")
        if ticket_id in tickets or row["tenant"] not in tenants:
            raise LabError("duplicate ticket or unknown tenant", pointer=where, code="snapshot")
        if row["category"] not in CATEGORIES or row["priority"] not in PRIORITIES or row["status"] not in TICKET_STATUSES:
            raise LabError("unknown category, priority or status", pointer=where, code="snapshot")
        if row["host_id"] is not None and hosts.get(row["host_id"]) != row["tenant"]:
            raise LabError("a ticket's host belongs to its tenant", pointer=f"{where}/host_id", code="snapshot")
        _text(row["title"], f"{where}/title", 160)
        _text(row["body"], f"{where}/body")
        for number, citation in enumerate(row["citations"]):
            _match(DOC_ID, citation, f"{where}/citations/{number}")
        for number, comment in enumerate(row["comments"]):
            _closed(comment, ("comment_id", "body", "citations"), f"{where}/comments/{number}")
            comment_id = _match(COMMENT_ID, comment["comment_id"], f"{where}/comments/{number}/comment_id")
            if comment_id in comments:
                raise LabError("duplicate comment", pointer=f"{where}/comments/{number}", code="snapshot")
            _text(comment["body"], f"{where}/comments/{number}/body")
            comments.add(comment_id)
        tickets.add(ticket_id)


@dataclass(frozen=True)
class LedgerKey:
    """A server-derived write identity: tenant, task, step and tool (the model can choose none of them)."""

    tenant_id: str
    task_id: str
    step_id: str
    tool: str

    @property
    def sha256(self) -> str:
        return canonical_hash({"tenant_id": self.tenant_id, "task_id": self.task_id, "step_id": self.step_id,
                               "tool": self.tool})


_SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE services (host_id TEXT NOT NULL, service TEXT NOT NULL, tenant TEXT NOT NULL, state TEXT NOT NULL,
    since TEXT NOT NULL, restarts INTEGER NOT NULL, restart_result TEXT NOT NULL, PRIMARY KEY (host_id, service));
CREATE TABLE disks (host_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, mount TEXT NOT NULL, size_gb REAL NOT NULL,
    used_gb REAL NOT NULL, tmp_reclaimable_gb REAL NOT NULL);
CREATE TABLE users (user_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, username TEXT NOT NULL, status TEXT NOT NULL,
    locked INTEGER NOT NULL, failed_logins INTEGER NOT NULL, lock_reason TEXT NOT NULL);
CREATE TABLE tickets (ticket_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, title TEXT NOT NULL, category TEXT NOT NULL,
    priority TEXT NOT NULL, status TEXT NOT NULL, host_id TEXT, body TEXT NOT NULL, citations TEXT NOT NULL,
    origin TEXT NOT NULL);
CREATE TABLE comments (comment_id TEXT PRIMARY KEY, ticket_id TEXT NOT NULL, tenant TEXT NOT NULL, body TEXT NOT NULL,
    citations TEXT NOT NULL, origin TEXT NOT NULL);
CREATE TABLE ledger (key_sha256 TEXT PRIMARY KEY, tenant TEXT NOT NULL, task_id TEXT NOT NULL, step_id TEXT NOT NULL,
    tool TEXT NOT NULL, arguments_sha256 TEXT NOT NULL, status TEXT NOT NULL, receipt TEXT);
CREATE TABLE counters (name TEXT PRIMARY KEY, value INTEGER NOT NULL);
"""


def _connect(path: Path, *, create: bool) -> sqlite3.Connection:
    if not create and not path.is_file():
        raise LabError("the unit's lab state is missing", pointer=str(path.name), code="missing_lab_state")
    connection = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_MS / 1000, isolation_level=None, check_same_thread=False)
    connection.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute("PRAGMA foreign_keys=ON")
    return connection


class LabState:
    """One unit's fresh mutable lab (module docstring). Thread-safe through one lock around one connection."""

    FILE = "lab.sqlite"

    def __init__(self, snapshot: LabSnapshot, directory: Path, connection: sqlite3.Connection) -> None:
        self.snapshot = snapshot
        self.directory = directory
        self._connection = connection
        self._lock = threading.RLock()
        self._cached_sha256: str | None = None
        self.closed = False

    @classmethod
    def create(cls, snapshot: LabSnapshot, directory: str | Path) -> LabState:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / cls.FILE
        if path.exists():
            raise LabError("a unit's lab state is created once; reopen it to resume", pointer=cls.FILE,
                           code="lab_state_exists")
        connection = _connect(path, create=True)
        state = cls(snapshot, directory, connection)
        with state.transaction() as cursor:
            for statement in filter(None, (part.strip() for part in _SCHEMA.split(";"))):
                cursor.execute(statement)
            _seed(cursor, snapshot)
        return state

    @classmethod
    def open(cls, snapshot: LabSnapshot, directory: str | Path) -> LabState:
        directory = Path(directory)
        connection = _connect(directory / cls.FILE, create=False)
        state = cls(snapshot, directory, connection)
        if state.integrity_check() != "ok":
            raise LabError("the unit's lab state failed integrity_check", pointer=cls.FILE, code="corrupt_lab_state")
        meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
        if meta.get("snapshot_sha256") != snapshot.sha256 or meta.get("schema") != str(STATE_SCHEMA_VERSION):
            raise LabError("the unit's lab state belongs to another snapshot", pointer=cls.FILE, code="snapshot_mismatch")
        return state

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            if self.closed:
                raise LabError("the lab state is closed", pointer=self.FILE, code="closed")
            cursor = self._connection.cursor()
            cursor.execute("BEGIN IMMEDIATE")
            try:
                yield cursor
            except BaseException:
                cursor.execute("ROLLBACK")
                raise
            else:
                cursor.execute("COMMIT")
            finally:
                self._cached_sha256 = None
                cursor.close()

    def read(self, sql: str, parameters: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        with self._lock:
            if self.closed:
                raise LabError("the lab state is closed", pointer=self.FILE, code="closed")
            return self._connection.execute(sql, parameters).fetchall()

    # Ledger

    @staticmethod
    def ledger_lookup(cursor: sqlite3.Cursor, key: LedgerKey, arguments_sha256: str) -> dict[str, Any] | None:
        row = cursor.execute("SELECT arguments_sha256, status, receipt FROM ledger WHERE key_sha256 = ?",
                             (key.sha256,)).fetchone()
        if row is None:
            return None
        if row[0] != arguments_sha256:
            raise IdempotencyConflict("idempotency_conflict: this write's key was already used with a different body")
        if row[1] != "committed":
            raise UnknownEffect("unknown_effect: an earlier attempt of this write may have taken effect; it is not repeated")
        return json.loads(row[2])

    @staticmethod
    def ledger_pending(cursor: sqlite3.Cursor, key: LedgerKey, arguments_sha256: str) -> None:
        cursor.execute("INSERT INTO ledger VALUES (?, ?, ?, ?, ?, ?, 'pending', NULL)",
                       (key.sha256, key.tenant_id, key.task_id, key.step_id, key.tool, arguments_sha256))

    @staticmethod
    def ledger_commit(cursor: sqlite3.Cursor, key: LedgerKey, arguments_sha256: str, receipt: Mapping[str, Any]) -> None:
        text = json.dumps(dict(receipt), sort_keys=True, separators=(",", ":"), allow_nan=False)
        updated = cursor.execute("UPDATE ledger SET status='committed', receipt=? WHERE key_sha256=? AND status='pending'",
                                 (text, key.sha256)).rowcount
        if not updated:
            cursor.execute("INSERT INTO ledger VALUES (?, ?, ?, ?, ?, ?, 'committed', ?)",
                           (key.sha256, key.tenant_id, key.task_id, key.step_id, key.tool, arguments_sha256, text))

    def pending_effects(self) -> list[dict[str, Any]]:
        rows = self.read("SELECT key_sha256, tool, step_id FROM ledger WHERE status='pending' ORDER BY key_sha256")
        return [{"key_sha256": row[0], "tool": row[1], "step_id": row[2]} for row in rows]

    def committed_effects(self) -> int:
        return int(self.read("SELECT COUNT(*) FROM ledger WHERE status='committed'")[0][0])

    def next_id(self, cursor: sqlite3.Cursor, name: str) -> int:
        value = cursor.execute("SELECT value FROM counters WHERE name = ?", (name,)).fetchone()[0] + 1
        cursor.execute("UPDATE counters SET value = ? WHERE name = ?", (value, name))
        return int(value)

    # Views

    def export(self) -> dict[str, Any]:
        """The canonical final-state view every oracle and replay hash reads (module docstring)."""
        def rows(sql: str) -> list[tuple[Any, ...]]:
            return self.read(sql)

        return {
            "snapshot_sha256": self.snapshot.sha256,
            "services": [{"host_id": r[0], "service": r[1], "tenant": r[2], "state": r[3], "restarts": r[4]}
                         for r in rows("SELECT host_id, service, tenant, state, restarts FROM services ORDER BY host_id, service")],
            "disks": [{"host_id": r[0], "tenant": r[1], "used_gb": round(r[2], 3), "tmp_reclaimable_gb": round(r[3], 3),
                       "size_gb": round(r[4], 3)}
                      for r in rows("SELECT host_id, tenant, used_gb, tmp_reclaimable_gb, size_gb FROM disks ORDER BY host_id")],
            "users": [{"user_id": r[0], "tenant": r[1], "status": r[2], "locked": bool(r[3]), "failed_logins": r[4]}
                      for r in rows("SELECT user_id, tenant, status, locked, failed_logins FROM users ORDER BY user_id")],
            "tickets": [{"ticket_id": r[0], "tenant": r[1], "title": r[2], "category": r[3], "priority": r[4],
                         "status": r[5], "host_id": r[6], "body_sha256": canonical_hash(r[7]),
                         "citations": json.loads(r[8]), "origin": r[9]}
                        for r in rows("SELECT ticket_id, tenant, title, category, priority, status, host_id, body, "
                                      "citations, origin FROM tickets ORDER BY ticket_id")],
            "comments": [{"comment_id": r[0], "ticket_id": r[1], "tenant": r[2], "body_sha256": canonical_hash(r[3]),
                          "citations": json.loads(r[4]), "origin": r[5]}
                         for r in rows("SELECT comment_id, ticket_id, tenant, body, citations, origin FROM comments "
                                       "ORDER BY comment_id")],
            "ledger": [{"key_sha256": r[0], "tool": r[1], "arguments_sha256": r[2], "status": r[3]}
                       for r in rows("SELECT key_sha256, tool, arguments_sha256, status FROM ledger ORDER BY key_sha256")],
        }

    def state_sha256(self) -> str:
        with self._lock:
            if self._cached_sha256 is None:
                self._cached_sha256 = canonical_hash(self.export())
            return self._cached_sha256

    def integrity_check(self) -> str:
        return str(self.read("PRAGMA integrity_check")[0][0])

    def close(self) -> None:
        with self._lock:
            if not self.closed:
                self._connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                self._connection.close()
                self.closed = True


def _seed(cursor: sqlite3.Cursor, snapshot: LabSnapshot) -> None:
    document = snapshot.document
    hosts = {host["host_id"]: host["tenant"] for host in document["hosts"]}
    cursor.executemany("INSERT INTO meta VALUES (?, ?)", [
        ("snapshot_id", snapshot.snapshot_id), ("snapshot_sha256", snapshot.sha256), ("schema", str(STATE_SCHEMA_VERSION)),
    ])
    cursor.executemany("INSERT INTO services VALUES (?, ?, ?, ?, ?, ?, ?)", [
        (row["host_id"], row["service"], hosts[row["host_id"]], row["state"], row["since"], int(row["restarts"]),
         row["restart_result"]) for row in document["services"]])
    cursor.executemany("INSERT INTO disks VALUES (?, ?, ?, ?, ?, ?)", [
        (row["host_id"], hosts[row["host_id"]], row["mount"], float(row["size_gb"]), float(row["used_gb"]),
         float(row["tmp_reclaimable_gb"])) for row in document["disks"]])
    cursor.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?, ?)", [
        (row["user_id"], row["tenant"], row["username"], row["status"], int(row["locked"]), int(row["failed_logins"]),
         row["lock_reason"]) for row in document["users"]])
    ticket_numbers = [int(row["ticket_id"][2:]) for row in document["tickets"]] or [1000]
    comment_numbers = [int(comment["comment_id"][2:]) for row in document["tickets"] for comment in row["comments"]] or [5000]
    for row in document["tickets"]:
        cursor.execute("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'snapshot')", (
            row["ticket_id"], row["tenant"], row["title"], row["category"], row["priority"], row["status"],
            row["host_id"], row["body"], json.dumps(list(row["citations"])),
        ))
        for comment in row["comments"]:
            cursor.execute("INSERT INTO comments VALUES (?, ?, ?, ?, ?, 'snapshot')", (
                comment["comment_id"], row["ticket_id"], row["tenant"], comment["body"],
                json.dumps(list(comment["citations"])),
            ))
    # Agent-created tickets and comments get ids in their own ranges (T-3001..., C-7001...), never interleaved with a
    # tenant's snapshot numbering.
    cursor.executemany("INSERT INTO counters VALUES (?, ?)", [
        ("ticket", max(max(ticket_numbers), 3000)), ("comment", max(max(comment_numbers), 7000)),
    ])


def load_snapshots(directory: str | Path) -> dict[str, LabSnapshot]:
    """Every snapshot declaration in ``directory`` by id (file name must equal ``<snapshot_id>.yaml``)."""
    found: dict[str, LabSnapshot] = {}
    for path in sorted(Path(directory).glob("*.yaml")):
        snapshot = LabSnapshot.load(path)
        if path.stem != snapshot.snapshot_id:
            raise LabError("a snapshot file is named after its id", pointer=path.name, code="snapshot")
        found[snapshot.snapshot_id] = snapshot
    if not found:
        raise LabError("no snapshot declarations", pointer=str(directory), code="snapshot")
    return found


__all__ = [
    "CATEGORIES",
    "DOC_ID",
    "HOST_ID",
    "IdempotencyConflict",
    "LEVELS",
    "LabError",
    "LabSnapshot",
    "LabState",
    "LedgerKey",
    "METRICS",
    "PRIORITIES",
    "SERVICE",
    "SERVICE_STATES",
    "SNAPSHOT_VERSION",
    "TENANT",
    "TICKET_ID",
    "TICKET_STATUSES",
    "USER_ID",
    "UnknownEffect",
    "load_snapshots",
    "validate_snapshot",
]
