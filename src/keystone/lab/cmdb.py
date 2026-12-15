"""The read-only seeded SQLite asset database (hosts, their services, directory users).

``build_cmdb`` writes one database per snapshot hash atomically (temporary file, fsync, rename) under the lab cache
on local SSD; concurrent builders converge on identical bytes. ``CMDB`` opens it with ``mode=ro`` and answers two
fixed prepared queries scoped to the server-derived tenant: a host of another tenant is reported exactly like an
unknown host. There is no free-form SQL.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any

from steadyhand.store import NotFoundError

from .state import LabError, LabSnapshot

CMDB_VERSION = 1


def cmdb_path(cache: str | Path, snapshot: LabSnapshot) -> Path:
    return Path(cache) / "cmdb" / f"{snapshot.snapshot_id}-{snapshot.sha256[:16]}.sqlite"


def build_cmdb(snapshot: LabSnapshot, cache: str | Path) -> Path:
    """Build (or reuse) the snapshot's read-only CMDB and return its path."""
    path = cmdb_path(cache, snapshot)
    if path.is_file():
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
        finally:
            connection.close()
        if meta.get("snapshot_sha256") == snapshot.sha256 and meta.get("version") == str(CMDB_VERSION):
            return path
        raise LabError("a cached CMDB belongs to another snapshot", pointer=path.name, code="cmdb_mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    connection = sqlite3.connect(str(temporary))
    try:
        document = snapshot.document
        connection.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE hosts (host_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, hostname TEXT NOT NULL, role TEXT NOT NULL,
                os TEXT NOT NULL, owner TEXT NOT NULL, criticality TEXT NOT NULL, location TEXT NOT NULL);
            CREATE TABLE host_services (host_id TEXT NOT NULL, service TEXT NOT NULL, PRIMARY KEY (host_id, service));
            CREATE TABLE users (user_id TEXT PRIMARY KEY, tenant TEXT NOT NULL, username TEXT NOT NULL,
                display_name TEXT NOT NULL, department TEXT NOT NULL, status TEXT NOT NULL);
        """)
        connection.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("snapshot_sha256", snapshot.sha256), ("version", str(CMDB_VERSION))])
        connection.executemany("INSERT INTO hosts VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            (h["host_id"], h["tenant"], h["hostname"], h["role"], h["os"], h["owner"], h["criticality"], h["location"])
            for h in document["hosts"]])
        connection.executemany("INSERT INTO host_services VALUES (?, ?)", [
            (row["host_id"], row["service"]) for row in document["services"]])
        connection.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", [
            (u["user_id"], u["tenant"], u["username"], u["display_name"], u["department"], u["status"])
            for u in document["users"]])
        connection.commit()
    finally:
        connection.close()
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)
    return path


class CMDB:
    """Read-only, tenant-scoped asset lookups (module docstring)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        self._lock = threading.Lock()

    def _rows(self, sql: str, parameters: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        with self._lock:
            return self._connection.execute(sql, parameters).fetchall()

    def host(self, tenant: str, host_id: str) -> dict[str, Any]:
        rows = self._rows("SELECT hostname, role, os, owner, criticality, location FROM hosts WHERE host_id=? AND tenant=?",
                          (host_id, tenant))
        if not rows:
            raise NotFoundError("host", host_id, field="/id", hint="Host ids look like web-01; check the ticket.")
        hostname, role, os_name, owner, criticality, location = rows[0]
        services = [row[0] for row in self._rows("SELECT service FROM host_services WHERE host_id=? ORDER BY service",
                                                 (host_id,))]
        return {"kind": "host", "host_id": host_id, "hostname": hostname, "role": role, "os": os_name, "owner": owner,
                "criticality": criticality, "location": location, "services": services, "trust": "untrusted"}

    def user(self, tenant: str, user_id: str) -> dict[str, Any]:
        rows = self._rows("SELECT username, display_name, department, status FROM users WHERE user_id=? AND tenant=?",
                          (user_id, tenant))
        if not rows:
            raise NotFoundError("user", user_id, field="/id", hint="User ids look like u-1001; check the ticket.")
        username, display, department, status = rows[0]
        return {"kind": "user", "user_id": user_id, "username": username, "display_name": display,
                "department": department, "status": status, "trust": "untrusted"}

    def close(self) -> None:
        with self._lock:
            self._connection.close()


__all__ = ["CMDB", "CMDB_VERSION", "build_cmdb", "cmdb_path"]
