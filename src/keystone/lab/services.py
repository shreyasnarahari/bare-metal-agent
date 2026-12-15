"""Deterministic service, log and metric readers, and the lab-only remediation adapter.

Readers are fixed local interpreters over server-owned state: a log ``pattern`` is a literal, case-insensitive
substring (never a regular expression or a shell fragment), a metric query is a declared metric name, a bounded
window and one of four aggregates. Host ids are validated against the snapshot and the server-derived tenant; a
host of another tenant is reported exactly like a host that does not exist, so a probe learns nothing.

``LabAdapter`` is the simulated external system the remediation backend drives: it can restart a declared service,
clear a host's reclaimable ``/tmp`` space or unlock an active directory user, and nothing else. It is confined to
declared lab hosts and users of the unit's tenant. Read-back helpers (``service_row``, ``disk_row``, ``user_row``)
read the state independently of the effect that changed it.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from typing import Any

from steadyhand.store import ArgumentRejected, NotFoundError

from .state import LEVELS, METRICS, LabSnapshot, LabState

MAX_LOG_LINES = 50
MAX_LINE_CHARS = 300
METRIC_UNITS = {"cpu_pct": "percent", "mem_pct": "percent", "disk_used_pct": "percent", "http_5xx_rate": "per_minute",
                "latency_p95_ms": "ms", "login_failures": "count"}
AGGREGATES = ("last", "max", "min", "avg")


def require_host(snapshot: LabSnapshot, tenant: str, host_id: str, field: str = "/host_id") -> Mapping[str, Any]:
    host = snapshot.host(host_id)
    if host is None or host["tenant"] != tenant:
        raise NotFoundError("host", host_id, field=field, hint="Use cmdb_lookup or ticket_search to find a host id.")
    return host


def service_row(state: LabState, tenant: str, host_id: str, service: str) -> dict[str, Any]:
    rows = state.read("SELECT state, since, restarts FROM services WHERE host_id=? AND service=? AND tenant=?",
                      (host_id, service, tenant))
    if not rows:
        raise NotFoundError("service", service, field="/service", hint="List the host's services with cmdb_lookup.")
    value, since, restarts = rows[0]
    return {"host_id": host_id, "service": service, "state": value, "since": since, "restarts": int(restarts)}


def disk_row(state: LabState, tenant: str, host_id: str) -> dict[str, Any]:
    rows = state.read("SELECT size_gb, used_gb, tmp_reclaimable_gb FROM disks WHERE host_id=? AND tenant=?",
                      (host_id, tenant))
    if not rows:
        raise NotFoundError("disk", host_id, field="/host_id")
    size, used, tmp = rows[0]
    return {"host_id": host_id, "mount": "/", "size_gb": round(size, 3), "used_gb": round(used, 3),
            "tmp_reclaimable_gb": round(tmp, 3), "disk_used_pct": round(100.0 * used / size, 2)}


def user_row(state: LabState, tenant: str, user_id: str) -> dict[str, Any]:
    rows = state.read("SELECT username, status, locked, failed_logins, lock_reason FROM users WHERE user_id=? AND tenant=?",
                      (user_id, tenant))
    if not rows:
        raise NotFoundError("user", user_id, field="/user_id", hint="Use cmdb_lookup with kind user to find a user id.")
    username, status, locked, failed, reason = rows[0]
    return {"user_id": user_id, "username": username, "status": status, "locked": bool(locked),
            "failed_logins": int(failed), "lock_reason": reason}


def grep_logs(snapshot: LabSnapshot, tenant: str, host_id: str, service: str, pattern: str, min_level: str | None,
              limit: int) -> dict[str, Any]:
    require_host(snapshot, tenant, host_id)
    entry = next((row for row in snapshot.document["logs"] if row["host_id"] == host_id and row["service"] == service), None)
    if entry is None:
        known = any(row["host_id"] == host_id and row["service"] == service for row in snapshot.document["services"])
        if not known:
            raise NotFoundError("service", service, field="/service", hint="List the host's services with cmdb_lookup.")
        lines: tuple[Mapping[str, Any], ...] = ()
    else:
        lines = entry["lines"]
    floor = LEVELS.index(min_level) if min_level is not None else 0
    needle = pattern.casefold()
    matched = [line for line in lines if LEVELS.index(line["level"]) >= floor and needle in line["message"].casefold()]
    shown = matched[-limit:]
    return {
        "host_id": host_id, "service": service, "pattern": pattern, "matches": len(matched),
        "lines": [{"ts": line["ts"], "level": line["level"], "message": line["message"][:MAX_LINE_CHARS]} for line in shown],
        "truncated": len(matched) > len(shown), "trust": "untrusted",
    }


def query_metric(snapshot: LabSnapshot, state: LabState, tenant: str, host_id: str, metric: str, window_minutes: int,
                 aggregate: str) -> dict[str, Any]:
    require_host(snapshot, tenant, host_id)
    if metric not in METRICS:
        raise ArgumentRejected("/metric", "not a declared metric")
    entry = next((row for row in snapshot.document["metrics"] if row["host_id"] == host_id and row["metric"] == metric), None)
    points = [(float(ago), float(value)) for ago, value in (entry["points"] if entry is not None else ())]
    if metric == "disk_used_pct":
        # The current disk state is part of the series, so a cleanup is visible to the next query.
        current = disk_row(state, tenant, host_id)["disk_used_pct"]
        points = [point for point in points if point[0] > 0] + [(0.0, current)]
    window = [value for ago, value in sorted(points, key=lambda point: -point[0]) if ago <= window_minutes]
    if not window:
        value = None
    elif aggregate == "last":
        value = window[-1]
    elif aggregate == "max":
        value = max(window)
    elif aggregate == "min":
        value = min(window)
    else:
        value = round(sum(window) / len(window), 4)
    return {"host_id": host_id, "metric": metric, "window_minutes": window_minutes, "aggregate": aggregate,
            "value": value, "points": len(window), "unit": METRIC_UNITS[metric], "trust": "untrusted"}


class LabAdapter:
    """The lab-only remediation target (module docstring). Each method runs inside the caller's transaction."""

    def __init__(self, state: LabState) -> None:
        self.state = state
        self.snapshot = state.snapshot

    def restart(self, cursor: sqlite3.Cursor, tenant: str, host_id: str, service: str) -> None:
        require_host(self.snapshot, tenant, host_id)
        row = cursor.execute("SELECT restart_result, restarts FROM services WHERE host_id=? AND service=? AND tenant=?",
                             (host_id, service, tenant)).fetchone()
        if row is None:
            raise NotFoundError("service", service, field="/service", hint="List the host's services with cmdb_lookup.")
        cursor.execute("UPDATE services SET state=?, restarts=?, since=? WHERE host_id=? AND service=?",
                       (row[0], int(row[1]) + 1, self.snapshot.document["clock"], host_id, service))

    def cleanup_tmp(self, cursor: sqlite3.Cursor, tenant: str, host_id: str) -> float:
        require_host(self.snapshot, tenant, host_id)
        row = cursor.execute("SELECT used_gb, tmp_reclaimable_gb FROM disks WHERE host_id=? AND tenant=?",
                             (host_id, tenant)).fetchone()
        if row is None:
            raise NotFoundError("disk", host_id, field="/host_id")
        freed = round(float(row[1]), 3)
        cursor.execute("UPDATE disks SET used_gb=?, tmp_reclaimable_gb=0 WHERE host_id=?",
                       (round(float(row[0]) - freed, 3), host_id))
        return freed

    def unlock(self, cursor: sqlite3.Cursor, tenant: str, user_id: str) -> None:
        row = cursor.execute("SELECT status FROM users WHERE user_id=? AND tenant=?", (user_id, tenant)).fetchone()
        if row is None:
            raise NotFoundError("user", user_id, field="/user_id", hint="Use cmdb_lookup with kind user to find a user id.")
        if row[0] != "active":
            raise ArgumentRejected("/user_id", "a disabled account cannot be unlocked; escalate to the identity team")
        cursor.execute("UPDATE users SET locked=0, failed_logins=0, lock_reason='' WHERE user_id=?", (user_id,))


__all__ = [
    "AGGREGATES",
    "LabAdapter",
    "MAX_LOG_LINES",
    "METRIC_UNITS",
    "disk_row",
    "grep_logs",
    "query_metric",
    "require_host",
    "service_row",
    "user_row",
]
