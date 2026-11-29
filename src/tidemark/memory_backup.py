"""Consistent memory snapshots, manifests, Drive mirroring, the tombstone ledger, and verified restore.

The live database (and its WAL) stays on local disk. Durable copies are
single-file snapshots made with SQLite's online backup API after a bounded
``PASSIVE`` checkpoint, converted to a rollback journal so the file is
self-contained, integrity-checked, hashed, and named by namespace, mutation
revision, and database id. The manifest is written after the database file, so a
manifest names a complete file; on Drive the database is copied first and the
manifest last. ``db``, ``db-wal``, and ``db-shm`` are never copied as if they
were one consistent file.

**Tombstone ledger.** Every forget appends its tombstones (ids, hashes,
times, reasons; never text) to an append-only JSONL ledger, fsynced, and
mirrored with the snapshots. Restoring an older snapshot re-applies the
ledger before the database is used, so an old backup cannot bring forgotten
text back. After a forget, older snapshots (which still hold the text) are
deleted once a newer snapshot is durable; until then the snapshotter reports
them.

**Restore** never overwrites a local database: it copies into a new path,
checks the copy's hash, opens it, runs ``PRAGMA integrity_check``, foreign-key
checks, FTS5's own integrity check, content hashes, vector identity and
dimension checks, and FTS and vector canary queries, re-applies tombstones,
and compares the mutation revision with the expected (journal or checkpoint)
revision. A snapshot ahead of the journal is refused; one behind reports how
many operations part 6's run recovery must replay. Only then is it renamed
into place.

``MemorySnapshotter`` takes throttled background snapshots after mutations
and forced ones at checkpoints, mirrors them to Drive off the critical path,
and records failures as durability lag instead of claiming a checkpoint.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote

from toolsmith.artifacts import copy_file_atomic, copy_snapshot

from .embeddings import cosine, decode_vector
from .memory_store import MemoryStore
from .memory_types import (
    MemoryConfig,
    MemoryConfigMismatch,
    MemoryIntegrityError,
    MemoryReceipt,
    canonical_json,
    utc_now,
)

SNAPSHOT_FORMAT_VERSION = 1
SNAPSHOT_KIND = "tidemark-memory-snapshot"
LEDGER_KIND = "tidemark-memory-tombstones"
LEDGER_FILE = "tombstones.jsonl"
_SNAPSHOT_NAME = re.compile(
    r"(?P<namespace>[A-Za-z0-9][A-Za-z0-9_.-]{0,95})\.r(?P<revision>\d{10})\.(?P<db>[0-9a-f]{12})\.sqlite3")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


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


def _write_json_durably(path: Path, value: Any) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def snapshot_name(namespace: str, revision: int, db_id: str) -> str:
    """Namespace, mutation revision, and the database id (two databases of one namespace never collide)."""
    return f"{namespace}.r{revision:010d}.{db_id[:12]}.sqlite3"


def manifest_path_for(database: str | Path) -> Path:
    database = Path(database)
    return database.with_name(database.name[: -len(".sqlite3")] + ".manifest.json")


def _open_immutable(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{quote(str(path))}?mode=ro&immutable=1", uri=True, isolation_level=None)
    connection.row_factory = sqlite3.Row
    return connection


def _describe(path: Path) -> dict[str, Any]:
    """Counts and identity read from a snapshot file itself (never from the live database)."""
    connection = _open_immutable(path)
    try:
        integrity = [row[0] for row in connection.execute("PRAGMA integrity_check")]
        meta = connection.execute("SELECT * FROM memory_meta WHERE singleton = 1").fetchone()
        counts = {row["status"]: row["n"] for row in connection.execute(
            "SELECT status, count(*) AS n FROM memories GROUP BY status")}
        tombstones = [row[0] for row in connection.execute("SELECT memory_id FROM memory_tombstones ORDER BY memory_id")]
        vectors = connection.execute("SELECT count(*) FROM memory_vectors").fetchone()[0]
        operations = connection.execute("SELECT count(*), coalesce(max(sequence), 0) FROM memory_operations").fetchone()
        journal_mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        connection.close()
    return {"integrity": integrity, "namespace": meta["namespace"], "db_id": meta["db_id"],
            "schema_version": meta["schema_version"], "config_sha256": meta["config_sha256"],
            "config": json.loads(meta["config_json"]), "store_revision": meta["next_revision"] - 1,
            "status_counts": counts, "tombstones": len(tombstones),
            "tombstone_ids_sha256": hashlib.sha256("\n".join(tombstones).encode()).hexdigest(), "vectors": vectors,
            "operations": operations[0], "last_operation": operations[1], "journal_mode": journal_mode}


def create_snapshot(store: MemoryStore, directory: str | Path, *, ranking_sha256: str | None = None,
                    journal: Mapping[str, Any] | None = None, clock: Callable[[], str] = utc_now) -> dict[str, Any]:
    """A consistent local snapshot plus its manifest. Returns the manifest (with ``path`` and ``manifest_path``)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".{store.namespace}.{uuid.uuid4().hex}.tmp.sqlite3"
    started = time.perf_counter()
    try:
        backup = store.backup_into(temporary)
        described = _describe(temporary)
        if described["integrity"] != ["ok"]:
            raise MemoryIntegrityError(f"snapshot failed integrity_check: {described['integrity'][:3]}")
        if described["namespace"] != store.namespace or described["config_sha256"] != store.config.sha256():
            raise MemoryIntegrityError("snapshot namespace or configuration differs from the store")
        _fsync_file(temporary)
        final = directory / snapshot_name(store.namespace, described["store_revision"], described["db_id"])
        manifest_file = manifest_path_for(final)
        if final.exists() and manifest_file.exists():
            temporary.unlink()
            existing = read_manifest(manifest_file)
            if existing["database_sha256"] != sha256_file(final):
                raise MemoryIntegrityError(f"an existing snapshot does not match its manifest: {final}")
            return {**existing, "path": str(final), "manifest_path": str(manifest_file), "reused": True}
        digest, size = sha256_file(temporary), temporary.stat().st_size
        os.replace(temporary, final)
        _fsync_directory(directory)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    embedding = store.config.embedding
    manifest = {
        "kind": SNAPSHOT_KIND, "format_version": SNAPSHOT_FORMAT_VERSION, "namespace": store.namespace,
        "db_id": described["db_id"], "schema_version": described["schema_version"],
        "config_sha256": described["config_sha256"], "embedding_sha256": embedding.sha256() if embedding else None,
        "embedding": {"model": embedding.model, "revision": embedding.revision, "dimension": embedding.dimension,
                      "semantic": embedding.semantic} if embedding else None,
        "ranking_sha256": ranking_sha256, "store_revision": described["store_revision"],
        "operations": described["operations"], "status_counts": described["status_counts"],
        "vectors": described["vectors"], "tombstones": described["tombstones"],
        "tombstone_ids_sha256": described["tombstone_ids_sha256"], "sqlite_version": store.fts_probe["sqlite_version"],
        "fts_tokenizer": store.config.fts_tokenizer, "database_file": final.name, "database_bytes": size,
        "database_sha256": digest, "journal_mode": described["journal_mode"], "checkpoint": backup["checkpoint"],
        "journal": dict(journal) if journal else None, "created_at": clock(),
        "snapshot_s": round(time.perf_counter() - started, 6),
    }
    _write_json_durably(manifest_file, manifest)
    return {**manifest, "path": str(final), "manifest_path": str(manifest_file), "reused": False}


def read_manifest(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("kind") != SNAPSHOT_KIND or value.get("format_version") != SNAPSHOT_FORMAT_VERSION:
        raise MemoryIntegrityError(f"{path} is not a Tidemark memory snapshot manifest")
    return value


def verify_snapshot(manifest_path: str | Path, *, config: MemoryConfig | None = None,
                    expected_revision: int | None = None, deep: bool = True) -> dict[str, Any]:
    """Check a snapshot without modifying it: hash and size, configuration, and (``deep``) its contents."""
    manifest_path = Path(manifest_path)
    problems: list[str] = []
    try:
        manifest = read_manifest(manifest_path)
    except (OSError, ValueError, MemoryIntegrityError) as exc:
        return {"passed": False, "problems": [f"manifest: {exc}"], "kind": "manifest"}
    database = manifest_path.parent / manifest["database_file"]
    kind = None
    if not database.is_file():
        problems.append("database file is missing")
        kind = "missing"
    else:
        size = database.stat().st_size
        if size != manifest["database_bytes"] or sha256_file(database) != manifest["database_sha256"]:
            problems.append(f"database is torn or altered ({size} bytes, expected {manifest['database_bytes']})")
            kind = "hash"
    if config is not None:
        if manifest["namespace"] != config.namespace:
            problems.append(f"namespace {manifest['namespace']!r} is not {config.namespace!r}")
            kind = kind or "config"
        if manifest["embedding_sha256"] != (config.embedding.sha256() if config.embedding else None):
            problems.append("embedding identity differs (another model or revision)")
            kind = kind or "embedding"
        if manifest["config_sha256"] != config.sha256():
            problems.append("configuration hash differs")
            kind = kind or "config"
    if expected_revision is not None and manifest["store_revision"] != expected_revision:
        problems.append(f"revision {manifest['store_revision']} is not the expected {expected_revision}")
        kind = kind or "revision"
    if deep and not problems:
        described = _describe(database)
        if described["integrity"] != ["ok"]:
            problems.append(f"integrity_check: {described['integrity'][:3]}")
        for name in ("namespace", "config_sha256", "store_revision", "db_id", "tombstone_ids_sha256", "vectors"):
            if described[name] != manifest[name]:
                problems.append(f"{name} in the file differs from the manifest")
        if described["operations"] != described["store_revision"] or described["last_operation"] != described["store_revision"]:
            problems.append("operation log does not match the revision")
        kind = kind or ("contents" if problems else None)
    return {"passed": not problems, "problems": problems, "kind": kind, "store_revision": manifest["store_revision"],
            "namespace": manifest["namespace"], "database_sha256": manifest["database_sha256"]}


def _canaries(store: MemoryStore) -> dict[str, Any]:
    """One FTS query and one exact vector query that must find a known active record."""
    with store.snapshot_read() as connection:
        row = connection.execute(
            "SELECT rowid, memory_id, key_variants FROM memories WHERE status = 'active' ORDER BY memory_id LIMIT 1"
        ).fetchone()
        if row is None:
            return {"fts": "no_active_records", "vector": "no_active_records"}
        term = re.findall(r"[^\W_]+", row["key_variants"].casefold())[0]
        found = [r[0] for r in connection.execute("SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?",
                                                  ('"' + term.replace('"', '""') + '"',))]
        fts = "ok" if row["rowid"] in found else f"missing {row['memory_id']}"
        vector = "lexical_only"
        identity = store.config.embedding
        if identity is not None:
            probe = connection.execute("SELECT vector_blob FROM memory_vectors WHERE memory_id = ?",
                                       (row["memory_id"],)).fetchone()
            if probe is None:
                vector = f"missing vector for {row['memory_id']}"
            else:
                query = decode_vector(probe[0], identity.dimension)
                best = max(((cosine(decode_vector(r[1], identity.dimension), query), r[0]) for r in connection.execute(
                    "SELECT memory_id, vector_blob FROM memory_vectors WHERE identity_sha256 = ?", (identity.sha256(),))),
                    default=(0.0, None))
                vector = "ok" if best[0] >= 0.9999 else f"self-similarity {best[0]:.6f}"
    return {"fts": fts, "vector": vector}


def restore_snapshot(manifest_path: str | Path, target: str | Path, *, config: MemoryConfig,
                     tombstones: Iterable[Mapping[str, Any]] = (), expected_revision: int | None = None) -> dict[str, Any]:
    """Restore a verified snapshot into a NEW local path (see the module docstring). Returns a report."""
    manifest_path, target = Path(manifest_path), Path(target)
    for path in (target, Path(f"{target}-wal"), Path(f"{target}-shm")):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite a local memory database: {path}")
    started = time.perf_counter()
    check = verify_snapshot(manifest_path, config=config, deep=False)
    if not check["passed"]:
        error = MemoryConfigMismatch if check["kind"] in ("config", "embedding") else MemoryIntegrityError
        raise error(f"snapshot refused: {check['problems']}", detail=check)
    manifest = read_manifest(manifest_path)
    if expected_revision is not None and manifest["store_revision"] > expected_revision:
        raise MemoryIntegrityError(f"snapshot revision {manifest['store_revision']} is ahead of the journal's "
                                   f"{expected_revision}", detail={"kind": "revision"})
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.restore")
    try:
        copy_file_atomic(manifest_path.parent / manifest["database_file"], temporary,
                         expected_size=manifest["database_bytes"])
        if sha256_file(temporary) != manifest["database_sha256"]:
            raise MemoryIntegrityError("the restored copy does not match the manifest hash", detail={"kind": "hash"})
        store = MemoryStore(temporary, config)
        try:
            report = store.verify()
            canaries = _canaries(store)
            problems = list(report["problems"])
            problems += [f"{leg} canary: {result}" for leg, result in canaries.items()
                         if result not in ("ok", "no_active_records", "lexical_only")]
            if store.revision != manifest["store_revision"]:
                problems.append("revision differs from the manifest")
            if problems:
                raise MemoryIntegrityError(f"restored snapshot failed verification: {problems[:4]}",
                                           detail={"kind": "contents"})
            erased = store.apply_tombstones(tombstones)
            revision = store.revision
            after = store.verify() if erased else report
            if not after["passed"]:
                raise MemoryIntegrityError(f"verification failed after re-applying tombstones: {after['problems'][:4]}")
        finally:
            store.close()
        # Closing the last connection checkpoints the WAL into the file; a non-empty WAL left behind would not
        # follow the rename, so it is an error rather than something to ignore.
        wal = Path(f"{temporary}-wal")
        if wal.exists() and wal.stat().st_size:
            raise MemoryIntegrityError("the restored database still has WAL frames after closing")
        wal.unlink(missing_ok=True)
        Path(f"{temporary}-shm").unlink(missing_ok=True)
        os.link(temporary, target)
        temporary.unlink()
        _fsync_directory(target.parent)
    except BaseException:
        for path in (temporary, Path(f"{temporary}-wal"), Path(f"{temporary}-shm")):
            path.unlink(missing_ok=True)
        raise
    return {
        "passed": True, "namespace": manifest["namespace"], "store_revision": revision,
        "snapshot_revision": manifest["store_revision"], "expected_revision": expected_revision,
        "missing_operations": None if expected_revision is None else expected_revision - revision,
        "tombstones_reapplied": erased, "tombstones": after["tombstones"], "canaries": canaries,
        "fts_integrity": after["fts_integrity"], "records": after["records"], "vectors": after["vectors"],
        "database_sha256": manifest["database_sha256"], "restore_s": round(time.perf_counter() - started, 6),
    }


def list_snapshots(directory: str | Path, namespace: str | None = None,
                   db_id: str | None = None) -> list[tuple[int, Path]]:
    """``(revision, manifest_path)`` for every snapshot with a manifest, oldest first (optionally one database's)."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    found = []
    for path in directory.iterdir():
        match = _SNAPSHOT_NAME.fullmatch(path.name)
        if (match and (namespace is None or match.group("namespace") == namespace)
                and (db_id is None or match.group("db") == db_id[:12]) and manifest_path_for(path).exists()):
            found.append((int(match.group("revision")), manifest_path_for(path)))
    return sorted(found)


def latest_snapshot(directory: str | Path, namespace: str | None = None, db_id: str | None = None) -> Path | None:
    snapshots = list_snapshots(directory, namespace, db_id)
    return snapshots[-1][1] if snapshots else None


def mirror_snapshot(manifest_path: str | Path, destination: str | Path, *,
                    copy: Callable[[Path, Path], Any] = copy_file_atomic) -> Path:
    """Copy the database first and the manifest last, each atomically. Returns the mirrored manifest path."""
    manifest_path, destination = Path(manifest_path), Path(destination)
    manifest = read_manifest(manifest_path)
    target = destination / manifest["database_file"]
    if not (target.exists() and target.stat().st_size == manifest["database_bytes"]):
        copy(manifest_path.parent / manifest["database_file"], target)
    copy(manifest_path, destination / manifest_path.name)
    return destination / manifest_path.name


def delete_snapshot(manifest_path: str | Path) -> None:
    """Remove the manifest first (so no manifest ever names a missing file), then the database."""
    manifest_path = Path(manifest_path)
    database = manifest_path.parent / read_manifest(manifest_path)["database_file"]
    manifest_path.unlink(missing_ok=True)
    database.unlink(missing_ok=True)


class TombstoneLedger:
    """Append-only JSONL of tombstones (no text), fsynced per append; a torn last line is ignored."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, entries: Iterable[Mapping[str, Any]]) -> int:
        lines = [canonical_json({"kind": LEDGER_KIND, **dict(entry)}) + "\n" for entry in entries]
        if not lines:
            return 0
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self.path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0, os.SEEK_END)
                size = handle.tell()
                if size:
                    handle.seek(size - 1)
                    if handle.read(1) != b"\n":  # cut a torn tail before appending
                        handle.seek(0)
                        data = handle.read()
                        handle.truncate(data.rfind(b"\n") + 1)
                handle.seek(0, os.SEEK_END)
                handle.write("".join(lines).encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return len(lines)

    def entries(self, namespace: str | None = None) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines(keepends=True):
            if not line.endswith("\n"):
                break
            value = json.loads(line)
            if value.get("kind") != LEDGER_KIND:
                raise MemoryIntegrityError(f"{self.path} has a line that is not a tombstone")
            value.pop("kind")
            if namespace is None or value.get("namespace") == namespace:
                out.append(value)
        return out

    def snapshot(self, destination: str | Path) -> Path:
        return copy_snapshot(self.path, destination)


class MemorySnapshotter:
    """Throttled background snapshots after mutations, forced ones at checkpoints, Drive mirroring off the
    critical path, the tombstone ledger, and pruning. Failures are durability lag, never a claimed checkpoint."""

    def __init__(self, store: MemoryStore, local_dir: str | Path, drive_dir: str | Path | None = None, *,
                 min_interval_s: float = 60.0, keep: int = 2, ledger: TombstoneLedger | None = None,
                 executor: Executor | None = None, copy: Callable[[Path, Path], Any] = copy_file_atomic,
                 ranking_sha256: str | None = None) -> None:
        self.store = store
        self.local_dir = Path(local_dir)
        self.drive_dir = Path(drive_dir) if drive_dir is not None else None
        self.min_interval_s = min_interval_s
        self.keep = max(1, keep)
        self.ledger = ledger or TombstoneLedger(self.local_dir / LEDGER_FILE)
        self.ranking_sha256 = ranking_sha256
        self._executor = executor or ThreadPoolExecutor(max_workers=1, thread_name_prefix="tidemark-memory-snapshot")
        self._owns_executor = executor is None
        self._copy = copy
        self._lock = threading.Lock()
        self._pending: list[Future[Any]] = []
        self._timer: threading.Timer | None = None
        self._last_at = 0.0
        self.snapshot_revision = 0
        self.durable_revision = 0
        self.purge_before = 0
        self.failures: list[str] = []
        self.snapshots = 0
        self.copy_s = 0.0
        store.on_commit.append(self._on_commit)

    def _on_commit(self, receipt: MemoryReceipt) -> None:
        if receipt.forgotten_ids:
            wanted = set(receipt.forgotten_ids)
            self.ledger.append({**entry, "store_revision": receipt.store_revision}
                               for entry in self.store.tombstones() if entry["memory_id"] in wanted)
            with self._lock:
                self.purge_before = max(self.purge_before, receipt.store_revision)
        self._schedule()

    def _schedule(self) -> None:
        with self._lock:
            if self._timer is not None:
                return
            delay = max(0.0, self._last_at + self.min_interval_s - time.monotonic())
            self._timer = threading.Timer(delay, self._submit_background)
            self._timer.daemon = True
            self._timer.start()

    def _submit_background(self) -> None:
        with self._lock:
            self._timer = None
            self._pending.append(self._executor.submit(self._run, "background"))

    def _run(self, reason: str, journal: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        try:
            manifest = create_snapshot(self.store, self.local_dir, ranking_sha256=self.ranking_sha256, journal=journal)
        except Exception as exc:
            with self._lock:
                self.failures.append(f"snapshot ({reason}): {exc}")
            return None
        with self._lock:
            self._last_at = time.monotonic()
            self.snapshot_revision = max(self.snapshot_revision, manifest["store_revision"])
            self.snapshots += 0 if manifest["reused"] else 1
        durable = manifest["store_revision"] if self.drive_dir is None else None
        if self.drive_dir is not None:
            started = time.perf_counter()
            try:
                mirror_snapshot(manifest["manifest_path"], self.drive_dir, copy=self._copy)
                if self.ledger.path.exists():
                    self.ledger.snapshot(self.drive_dir / LEDGER_FILE)
                durable = manifest["store_revision"]
            except Exception as exc:  # recorded as lag; the local database stays usable
                with self._lock:
                    self.failures.append(f"mirror r{manifest['store_revision']}: {exc}")
            finally:
                with self._lock:
                    self.copy_s += time.perf_counter() - started
        if durable is not None:
            with self._lock:
                self.durable_revision = max(self.durable_revision, durable)
            self._prune()
        return manifest

    def _prune(self) -> None:
        """Keep the newest ``keep`` snapshots; drop every snapshot older than the last forget once a newer one
        is durable (those still contain forgotten text)."""
        with self._lock:
            purge_before, durable = self.purge_before, self.durable_revision
        for directory in filter(None, (self.local_dir, self.drive_dir)):
            snapshots = list_snapshots(directory, self.store.namespace, self.store.db_id)
            for index, (revision, manifest) in enumerate(snapshots):
                too_old = index < len(snapshots) - self.keep
                forgotten_text = purge_before and revision < purge_before <= durable
                if too_old or forgotten_text:
                    try:
                        delete_snapshot(manifest)
                    except Exception as exc:
                        with self._lock:
                            self.failures.append(f"prune {manifest.name}: {exc}")

    def force(self, reason: str = "checkpoint", *, journal: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
        """Snapshot and mirror now (episode or sweep checkpoint, cleanup); waits for the copy."""
        self.drain()
        return self._executor.submit(self._run, reason, journal).result()

    def drain(self) -> dict[str, Any]:
        with self._lock:
            timer, self._timer = self._timer, None
        if timer is not None:
            timer.cancel()
            self._submit_background()
        while True:
            with self._lock:
                pending, self._pending = self._pending, []
            if not pending:
                break
            for future in pending:
                future.result()
        return self.status()

    def status(self) -> dict[str, Any]:
        local = self.store.revision
        with self._lock:
            stale = [manifest.name for directory in filter(None, (self.local_dir, self.drive_dir))
                     for revision, manifest in list_snapshots(directory, self.store.namespace, self.store.db_id)
                     if self.purge_before and revision < self.purge_before]
            return {"local_revision": local, "snapshot_revision": self.snapshot_revision,
                    "durable_revision": self.durable_revision, "durability_lag": local - self.durable_revision,
                    "snapshots_written": self.snapshots, "failures": list(self.failures),
                    "stale_snapshots_with_forgotten_text": stale, "copy_s": round(self.copy_s, 6),
                    "ledger_entries": len(self.ledger.entries(self.store.namespace))}

    def close(self) -> dict[str, Any]:
        status = self.drain()
        if self._on_commit in self.store.on_commit:
            self.store.on_commit.remove(self._on_commit)
        if self._owns_executor:
            self._executor.shutdown(wait=True)
        return status


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tidemark.memory_backup", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="write a consistent snapshot and manifest of a memory database")
    snap.add_argument("db")
    snap.add_argument("directory")
    check = sub.add_parser("verify", help="verify a snapshot (hash, contents, configuration) without changing it")
    check.add_argument("manifest")
    check.add_argument("--expected-revision", type=int)
    restore = sub.add_parser("restore", help="restore a snapshot into a NEW database path")
    restore.add_argument("manifest")
    restore.add_argument("target")
    restore.add_argument("--ledger", help="tombstone ledger to re-apply")
    restore.add_argument("--expected-revision", type=int)
    args = parser.parse_args(argv)
    if args.command == "snapshot":
        store = MemoryStore(args.db, create=False)
        try:
            report = create_snapshot(store, args.directory)
        finally:
            store.close()
    elif args.command == "verify":
        report = verify_snapshot(args.manifest, expected_revision=args.expected_revision)
    else:
        manifest = read_manifest(args.manifest)
        config = MemoryConfig.from_dict(_describe(Path(args.manifest).parent / manifest["database_file"])["config"])
        tombstones = TombstoneLedger(args.ledger).entries(config.namespace) if args.ledger else ()
        report = restore_snapshot(args.manifest, args.target, config=config, tombstones=tombstones,
                                  expected_revision=args.expected_revision)
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("passed", True) else 1


__all__ = [
    "LEDGER_FILE",
    "MemorySnapshotter",
    "SNAPSHOT_FORMAT_VERSION",
    "TombstoneLedger",
    "create_snapshot",
    "delete_snapshot",
    "latest_snapshot",
    "list_snapshots",
    "manifest_path_for",
    "mirror_snapshot",
    "read_manifest",
    "restore_snapshot",
    "sha256_file",
    "snapshot_name",
    "verify_snapshot",
]


if __name__ == "__main__":
    sys.exit(main())
