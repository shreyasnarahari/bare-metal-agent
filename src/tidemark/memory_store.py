"""The SQLite memory store: schema, transactions, reads, verification, retention, and maintenance.

**One namespace per database.** ``memory_meta`` names the namespace and the
configuration hash; opening the file with another namespace or configuration
is refused. Every query also filters on the namespace column.

**FTS5 is required.** Opening a store runs a real probe (create a temporary
FTS5 table with the configured tokenizer, insert, match, delete). A failure is
``memory_unavailable:fts5``; there is no silent table-scan fallback.

**Writes** run in one short ``BEGIN IMMEDIATE`` transaction on the single
writer connection (serialized by a lock). Validation, id derivation, and the
embedding happen before it (``prepare``), never while it is open. A write
inserts the record, its source links, its FTS row, and its vector, appends one
``memory_operations`` row (the store's gapless mutation log: sequence ==
store revision), and bumps ``memory_meta.next_revision``, all or nothing.

- An identical retry (same derived ``memory_id``) returns the stored receipt
  with ``replayed=True`` and adds nothing.
- A root write for a key that already has an active record is refused
  (``active_key_exists``): updates are explicit supersessions, never
  last-writer-wins.
- A supersession requires the predecessor to still be active, in this
  namespace, under the same canonical key. Two workers superseding the same
  record: the second finds it superseded and gets ``predecessor_not_active``.
- At most one record per key is active (a partial unique index) and a record
  has at most one successor (another), so a chain never forks.

**Forget** blanks the key, variants, value, validity, and refs; deletes the FTS
entry (with the original text, as external-content FTS5 requires), the vector,
and the source links; writes a tombstone (id, family, revision, old content
hash, time, reason, authorizing refs; no text); and records the operation.
``secure_delete`` zeroes freed pages and the FTS index is merged
(``optimize``) inside the same transaction, so the text is not left in index
segments or free pages. After the commit a ``TRUNCATE`` checkpoint clears the
WAL when no reader holds it (reported as ``wal_purged``). A forgotten id can
never be written again.

**Readers** use their own connections from a bounded pool (``reader()``),
never the writer's; WAL lets them read a consistent snapshot while a write
commits.
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .embeddings import EmbeddingProvider, decode_vector, encode_vector, norm
from .memory_types import (
    ACTIVE,
    DEFAULT_FTS_TOKENIZER,
    FORGOTTEN,
    MEMORY_SCHEMA_VERSION,
    SUPERSEDED,
    MemoryConfig,
    MemoryConfigMismatch,
    MemoryConflict,
    MemoryForgottenError,
    MemoryIntegrityError,
    MemoryNotFound,
    MemoryReadOnlyError,
    MemoryReceipt,
    MemoryRecord,
    MemoryRequestError,
    MemoryStoreError,
    MemoryUnavailable,
    MemoryWrite,
    PreparedWrite,
    _clean_text,
    canonical_json,
    canonical_key,
    canonical_refs,
    canonical_sha256,
    canonical_time,
    check_memory_id,
    check_reason_code,
    check_trust,
    content_sha256,
    derive_memory_id,
    family_for_root,
    key_variants,
    parse_time,
    format_time,
    utc_now,
)

OPERATIONS = ("write", "supersede", "forget", "retention_forget", "purge")
FORGET_OPERATIONS = ("forget", "retention_forget", "purge")
DEFAULT_BUSY_TIMEOUT_MS = 5000
_TOKENIZER = re.compile(r"[a-z0-9_ ]{1,64}")

MIGRATIONS: dict[int, tuple[str, tuple[str, ...]]] = {
    1: ("initial memory schema", (
        """CREATE TABLE memory_migrations (
            version INTEGER PRIMARY KEY, description TEXT NOT NULL, applied_at TEXT NOT NULL)""",
        """CREATE TABLE memory_meta (
            singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
            schema_version INTEGER NOT NULL, namespace TEXT NOT NULL, config_sha256 TEXT NOT NULL,
            config_json TEXT NOT NULL, next_revision INTEGER NOT NULL CHECK (next_revision >= 1),
            updated_at TEXT NOT NULL, db_id TEXT NOT NULL, created_at TEXT NOT NULL)""",
        """CREATE TABLE memories (
            rowid INTEGER PRIMARY KEY,
            memory_id TEXT NOT NULL UNIQUE, namespace TEXT NOT NULL, family_id TEXT NOT NULL,
            revision INTEGER NOT NULL CHECK (revision >= 1),
            key TEXT, key_variants TEXT, value TEXT,
            created_at TEXT NOT NULL, valid_from TEXT, valid_to TEXT, source_refs TEXT,
            trust TEXT NOT NULL CHECK (trust IN ('trusted', 'untrusted')),
            supersedes TEXT REFERENCES memories(memory_id),
            superseded_by TEXT REFERENCES memories(memory_id),
            superseded_at TEXT,
            status TEXT NOT NULL CHECK (status IN ('active', 'superseded', 'forgotten')),
            schema_version INTEGER NOT NULL, embedding_model TEXT, embedding_revision TEXT,
            content_sha256 TEXT NOT NULL, mutation_revision INTEGER NOT NULL,
            UNIQUE (family_id, revision),
            CHECK (status != 'forgotten' OR (key IS NULL AND key_variants IS NULL AND value IS NULL
                                             AND source_refs IS NULL AND valid_from IS NULL AND valid_to IS NULL)),
            CHECK (status = 'forgotten' OR (key IS NOT NULL AND value IS NOT NULL AND source_refs IS NOT NULL)))""",
        "CREATE UNIQUE INDEX memories_one_active_key ON memories(namespace, key) WHERE status = 'active'",
        "CREATE UNIQUE INDEX memories_one_successor ON memories(supersedes) WHERE supersedes IS NOT NULL",
        "CREATE INDEX memories_by_status ON memories(namespace, status, created_at)",
        """CREATE TABLE memory_sources (
            memory_id TEXT NOT NULL REFERENCES memories(memory_id), episode_id TEXT NOT NULL,
            seq INTEGER NOT NULL CHECK (seq >= 0), relation TEXT NOT NULL CHECK (relation IN ('evidence')),
            PRIMARY KEY (memory_id, episode_id, seq))""",
        "CREATE INDEX memory_sources_by_event ON memory_sources(episode_id, seq)",
        # FTS5 reads external content through this view, so a forgotten row (kept as a blank tombstone row)
        # is not content at all: FTS5's own integrity check and full scans agree with the index.
        """CREATE VIEW memory_fts_content AS
            SELECT rowid, key_variants, value FROM memories WHERE status != 'forgotten'""",
        "FTS",
        """CREATE TABLE memory_vectors (
            memory_id TEXT PRIMARY KEY REFERENCES memories(memory_id),
            dimension INTEGER NOT NULL CHECK (dimension >= 1), dtype TEXT NOT NULL CHECK (dtype = 'float32le'),
            model_revision TEXT NOT NULL, identity_sha256 TEXT NOT NULL, vector_blob BLOB NOT NULL,
            CHECK (length(vector_blob) = 4 * dimension))""",
        """CREATE TABLE memory_tombstones (
            memory_id TEXT PRIMARY KEY, namespace TEXT NOT NULL, family_id TEXT NOT NULL, revision INTEGER NOT NULL,
            content_sha256 TEXT NOT NULL, forgotten_at TEXT NOT NULL, reason_code TEXT NOT NULL,
            source_refs TEXT NOT NULL, mutation_revision INTEGER)""",
        """CREATE TABLE memory_operations (
            sequence INTEGER PRIMARY KEY CHECK (sequence >= 1),
            operation TEXT NOT NULL CHECK (operation IN ('write', 'supersede', 'forget', 'retention_forget', 'purge')),
            namespace TEXT NOT NULL, memory_id TEXT NOT NULL, family_id TEXT NOT NULL, revision INTEGER NOT NULL,
            request_sha256 TEXT NOT NULL, result_sha256 TEXT NOT NULL, receipt TEXT NOT NULL,
            source_refs TEXT NOT NULL, trust TEXT, created_at TEXT NOT NULL)""",
        "CREATE INDEX memory_operations_by_memory ON memory_operations(memory_id, operation)",
    )),
}


def fts_ddl(tokenizer: str) -> str:
    if not _TOKENIZER.fullmatch(tokenizer):
        raise MemoryConfigMismatch(f"unsupported FTS tokenizer setting {tokenizer!r}")
    return ("CREATE VIRTUAL TABLE memory_fts USING fts5(key_variants, value, content='memory_fts_content', "
            f"content_rowid='rowid', tokenize='{tokenizer}')")


def probe_fts5(tokenizer: str = DEFAULT_FTS_TOKENIZER) -> dict[str, Any]:
    """Create, fill, match, and empty a real temporary FTS5 table. Failure is ``memory_unavailable:fts5``."""
    if not _TOKENIZER.fullmatch(tokenizer):
        raise MemoryUnavailable(f"unsupported FTS tokenizer setting {tokenizer!r}", code="memory_unavailable:fts5")
    connection = sqlite3.connect(":memory:")
    try:
        connection.execute(f"CREATE VIRTUAL TABLE temp.tidemark_fts_probe USING fts5(body, tokenize='{tokenizer}')")
        connection.execute("INSERT INTO temp.tidemark_fts_probe(rowid, body) VALUES (1, ?)",
                           ("Tidemark canary: the café opens at nine",))
        hits = connection.execute(
            "SELECT rowid, bm25(tidemark_fts_probe) FROM temp.tidemark_fts_probe WHERE tidemark_fts_probe MATCH ?",
            ('"cafe" OR "canary"',)).fetchall()
        connection.execute("DELETE FROM temp.tidemark_fts_probe WHERE rowid = 1")
        after = connection.execute("SELECT count(*) FROM temp.tidemark_fts_probe WHERE tidemark_fts_probe MATCH ?",
                                   ('"canary"',)).fetchone()[0]
        tokenizers = {}
        for name in ("unicode61", "porter", "trigram", "ascii"):
            try:
                connection.execute(f"CREATE VIRTUAL TABLE temp.tok_{name} USING fts5(body, tokenize='{name}')")
                tokenizers[name] = True
            except sqlite3.Error:
                tokenizers[name] = False
        options = [row[0] for row in connection.execute("PRAGMA compile_options")]
    except sqlite3.Error as exc:
        raise MemoryUnavailable(f"FTS5 is not usable here: {exc}", code="memory_unavailable:fts5",
                                detail={"sqlite_version": sqlite3.sqlite_version}) from None
    finally:
        connection.close()
    if [row[0] for row in hits] != [1] or after != 0:
        raise MemoryUnavailable("the FTS5 canary did not round-trip", code="memory_unavailable:fts5",
                                detail={"sqlite_version": sqlite3.sqlite_version})
    return {"sqlite_version": sqlite3.sqlite_version, "fts5": True, "tokenizer": tokenizer, "bm25": True,
            "remove_diacritics_match": True, "tokenizers": tokenizers,
            "compile_options": sorted(option for option in options if "FTS" in option or "THREAD" in option)}


def _connect(path: Path, *, read_only: bool, busy_timeout_ms: int) -> sqlite3.Connection:
    if read_only:
        connection = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, isolation_level=None,
                                     check_same_thread=False)
    else:
        connection = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
    connection.row_factory = sqlite3.Row
    connection.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA trusted_schema = OFF")
    return connection


def _json_list(text: str | None) -> tuple[str, ...]:
    return tuple(json.loads(text)) if text else ()


def record_from_row(row: Mapping[str, Any]) -> MemoryRecord:
    variants = row["key_variants"]
    return MemoryRecord(
        memory_id=row["memory_id"], namespace=row["namespace"], family_id=row["family_id"], revision=row["revision"],
        key=row["key"], key_variants=tuple(variants.split("\n")) if variants else (), value=row["value"],
        created_at=row["created_at"], valid_from=row["valid_from"], valid_to=row["valid_to"],
        source_refs=_json_list(row["source_refs"]), trust=row["trust"], supersedes=row["supersedes"],
        superseded_by=row["superseded_by"], superseded_at=row["superseded_at"], status=row["status"],
        schema_version=row["schema_version"], embedding_model=row["embedding_model"],
        embedding_revision=row["embedding_revision"], content_sha256=row["content_sha256"],
        mutation_revision=row["mutation_revision"],
    )


@dataclass(frozen=True)
class RetentionPolicy:
    """Declared retention. Scans run only when a maintenance caller asks; never during render or search."""

    superseded_older_than_days: int | None = None
    expired_older_than_days: int | None = None
    version: int = 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class MemoryStore:
    """One namespace's memory database (see the module docstring)."""

    def __init__(
        self,
        path: str | Path,
        config: MemoryConfig | None = None,
        *,
        create: bool = True,
        read_only: bool = False,
        embedder: EmbeddingProvider | None = None,
        clock: Callable[[], str] = utc_now,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
        lock_timeout_s: float = 30.0,
        max_readers: int = 4,
    ) -> None:
        self.path = Path(path)
        self.read_only = read_only
        self.clock = clock
        self.busy_timeout_ms = busy_timeout_ms
        self.lock_timeout_s = lock_timeout_s
        exists = self.path.exists()
        if not exists and (read_only or not create):
            raise FileNotFoundError(f"no memory database at {self.path}")
        if not exists and config is None:
            raise MemoryConfigMismatch("a new memory database needs a configuration")
        self.fts_probe = probe_fts5(config.fts_tokenizer if config else DEFAULT_FTS_TOKENIZER)
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = None if read_only else _connect(self.path, read_only=False, busy_timeout_ms=busy_timeout_ms)
        if self._writer is not None:
            mode = self._writer.execute("PRAGMA journal_mode = WAL").fetchone()[0]
            if mode.lower() != "wal":
                raise MemoryStoreError(f"could not enable WAL (journal_mode={mode})", code="memory_wal_unavailable")
            self._writer.execute("PRAGMA synchronous = FULL")
            self._writer.execute("PRAGMA secure_delete = ON")
            self._migrate(config)
        if self._writer is not None:
            stored = self._read_meta(self._writer)
        else:
            probe = _connect(self.path, read_only=True, busy_timeout_ms=busy_timeout_ms)
            try:
                stored = self._read_meta(probe)
            finally:
                probe.close()
        stored_config = MemoryConfig.from_dict(json.loads(stored["config_json"]))
        if config is not None and (config.namespace != stored["namespace"] or config.sha256() != stored["config_sha256"]):
            raise MemoryConfigMismatch(
                f"{self.path} belongs to namespace {stored['namespace']!r} with configuration "
                f"{stored['config_sha256'][:12]}, not {config.namespace!r}/{config.sha256()[:12]}",
                detail={"stored_namespace": stored["namespace"], "stored_config_sha256": stored["config_sha256"]})
        if stored_config.sha256() != stored["config_sha256"]:
            raise MemoryIntegrityError("memory_meta config_json does not match config_sha256")
        self.config = config or stored_config
        self.namespace = self.config.namespace
        self.db_id = stored["db_id"]
        if self.config.fts_tokenizer != self.fts_probe["tokenizer"]:
            self.fts_probe = probe_fts5(self.config.fts_tokenizer)
        self.embedder = embedder
        if embedder is not None:
            self.check_embedder(embedder)
        self._write_lock = threading.RLock()
        self._readers: queue.LifoQueue[sqlite3.Connection] = queue.LifoQueue()
        self._reader_slots = threading.BoundedSemaphore(max(1, max_readers))
        self._all_readers: list[sqlite3.Connection] = []
        self._readers_lock = threading.Lock()
        self.on_commit: list[Callable[[MemoryReceipt], None]] = []
        self.callback_failures: list[str] = []
        self.fault_hook: Callable[[str], None] | None = None  # tests only: raise inside a transaction at a named stage
        self.counters = {"commits": 0, "replayed": 0, "conflicts": 0, "write_s": 0.0, "lock_wait_s": 0.0,
                         "read_s": 0.0, "reads": 0}
        self._closed = False

    # Setup

    def _migrate(self, config: MemoryConfig | None) -> None:
        connection = self._writer
        assert connection is not None
        current = connection.execute("PRAGMA user_version").fetchone()[0]
        if current > MEMORY_SCHEMA_VERSION:
            raise MemoryConfigMismatch(f"database schema {current} is newer than {MEMORY_SCHEMA_VERSION}")
        if current == 0 and config is None:
            raise MemoryConfigMismatch("an empty database needs a configuration")
        for version in range(current + 1, MEMORY_SCHEMA_VERSION + 1):
            description, statements = MIGRATIONS[version]
            connection.execute("BEGIN IMMEDIATE")
            try:
                for statement in statements:
                    connection.execute(fts_ddl(config.fts_tokenizer) if statement == "FTS" else statement)
                now = self.clock()
                connection.execute("INSERT INTO memory_migrations VALUES (?, ?, ?)", (version, description, now))
                if version == 1:
                    connection.execute(
                        "INSERT INTO memory_meta VALUES (1, ?, ?, ?, ?, 1, ?, ?, ?)",
                        (MEMORY_SCHEMA_VERSION, config.namespace, config.sha256(), canonical_json(config.as_dict()),
                         now, uuid.uuid4().hex, now))
                connection.execute(f"PRAGMA user_version = {version}")
                connection.execute("COMMIT")
            except BaseException:
                connection.execute("ROLLBACK")
                raise

    @staticmethod
    def _read_meta(connection: sqlite3.Connection) -> sqlite3.Row:
        try:
            row = connection.execute("SELECT * FROM memory_meta WHERE singleton = 1").fetchone()
        except sqlite3.Error as exc:
            raise MemoryIntegrityError(f"not a Tidemark memory database: {exc}") from None
        if row is None:
            raise MemoryIntegrityError("memory_meta is empty")
        return row

    def check_embedder(self, embedder: EmbeddingProvider) -> None:
        if self.config.embedding is None:
            raise MemoryConfigMismatch("this store is lexical-only; it pins no embedding identity")
        if embedder.identity.sha256() != self.config.embedding.sha256():
            raise MemoryConfigMismatch(
                f"embedding identity {embedder.identity.model}@{embedder.identity.revision[:12]} "
                f"is not the store's {self.config.embedding.model}@{self.config.embedding.revision[:12]}",
                code="memory_config_mismatch:embedding")

    def identity(self) -> dict[str, Any]:
        """What a manifest records about this store (no paths, no content)."""
        return {"namespace": self.namespace, "db_id": self.db_id, "schema_version": MEMORY_SCHEMA_VERSION,
                "config_sha256": self.config.sha256(),
                "embedding_sha256": self.config.embedding.sha256() if self.config.embedding else None,
                "sqlite_version": self.fts_probe["sqlite_version"], "fts_tokenizer": self.config.fts_tokenizer,
                "revision": self.revision}

    # Connections

    @contextmanager
    def reader(self) -> Iterator[sqlite3.Connection]:
        """An exclusive read connection (never the writer's), returned to the bounded pool afterwards."""
        self._reader_slots.acquire()
        try:
            try:
                connection = self._readers.get_nowait()
            except queue.Empty:
                connection = _connect(self.path, read_only=self.read_only, busy_timeout_ms=self.busy_timeout_ms)
                connection.execute("PRAGMA query_only = ON")
                with self._readers_lock:
                    self._all_readers.append(connection)
            try:
                yield connection
            finally:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                self._readers.put(connection)
        finally:
            self._reader_slots.release()

    @contextmanager
    def snapshot_read(self) -> Iterator[sqlite3.Connection]:
        """A reader inside one read transaction: every query sees the same committed state."""
        started = time.perf_counter()
        with self.reader() as connection:
            connection.execute("BEGIN")
            try:
                yield connection
            finally:
                if connection.in_transaction:
                    connection.execute("COMMIT")
                self.counters["reads"] += 1
                self.counters["read_s"] += time.perf_counter() - started

    @contextmanager
    def fresh_read(self) -> Iterator[sqlite3.Connection]:
        """A new, unpooled connection inside one read transaction (closed afterwards).

        Used by ``verify``: SQLite's ``PRAGMA integrity_check`` checks FTS5
        through the connection's cached index structure without refreshing it,
        so on a long-lived reader it can report corruption after another
        connection merged the index (ordinary MATCH queries do refresh it).
        """
        connection = _connect(self.path, read_only=self.read_only, busy_timeout_ms=self.busy_timeout_ms)
        try:
            connection.execute("PRAGMA query_only = ON")
            connection.execute("BEGIN")
            yield connection
        finally:
            if connection.in_transaction:
                connection.execute("COMMIT")
            connection.close()

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        if self.read_only or self._writer is None:
            raise MemoryReadOnlyError("this memory store is read-only")
        waited = time.perf_counter()
        if not self._write_lock.acquire(timeout=self.lock_timeout_s):
            raise MemoryStoreError("timed out waiting for the memory writer", code="memory_busy")
        try:
            self.counters["lock_wait_s"] += time.perf_counter() - waited
            started = time.perf_counter()
            connection = self._writer
            try:
                connection.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise MemoryStoreError(f"the memory database is busy: {exc}", code="memory_busy") from None
            try:
                yield connection
                self._fault("before_commit")
                connection.execute("COMMIT")
            except BaseException:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            finally:
                self.counters["write_s"] += time.perf_counter() - started
        finally:
            self._write_lock.release()

    def _fault(self, stage: str) -> None:
        if self.fault_hook is not None:
            self.fault_hook(stage)

    def _notify(self, receipt: MemoryReceipt) -> None:
        for callback in list(self.on_commit):
            try:
                callback(receipt)
            except Exception as exc:  # the commit happened; a failed hook is recorded, not raised
                self.callback_failures.append(f"{receipt.operation} r{receipt.store_revision}: {exc}")

    @property
    def revision(self) -> int:
        """The store's mutation revision (the last ``memory_operations`` sequence; 0 when empty)."""
        with self.reader() as connection:
            return self._read_meta(connection)["next_revision"] - 1

    def state(self) -> dict[str, Any]:
        """The store's logical state: its revision and a hash of the whole operation log (sequence, request
        hash, result hash), read in one snapshot. Two stores with equal states hold the same mutations."""
        with self.snapshot_read() as connection:
            revision = self._read_meta(connection)["next_revision"] - 1
            log = [[row[0], row[1], row[2]] for row in connection.execute(
                "SELECT sequence, request_sha256, result_sha256 FROM memory_operations ORDER BY sequence")]
        return {"revision": revision, "state_sha256": canonical_sha256({"namespace": self.namespace,
                                                                         "config_sha256": self.config.sha256(),
                                                                         "operations": log})}

    # Writes

    def prepare(self, write: MemoryWrite, *, families: Mapping[str, str] | None = None,
                embed: bool = True) -> PreparedWrite:
        """Validate and canonicalize a write, derive its ids, and (outside any transaction) embed it.

        ``families`` maps predecessor ids prepared earlier in the same batch to
        their family ids, so a batch may contain a chain.
        """
        limits = self.config.limits
        key = canonical_key(write.key, max_chars=limits.max_key_chars)
        if isinstance(write.aliases, (str, bytes)) or not isinstance(write.aliases, Sequence):
            raise MemoryRequestError("/aliases", "must be a list of strings", write.aliases)
        if len(write.aliases) > limits.max_aliases:
            raise MemoryRequestError("/aliases", f"must have at most {limits.max_aliases} aliases", len(write.aliases))
        aliases = [canonical_key(alias, field_name=f"/aliases/{index}", max_chars=limits.max_key_chars)
                   for index, alias in enumerate(write.aliases)]
        variants = key_variants(key, aliases, max_variants=limits.max_variants)
        value = _clean_text(write.value, "/value", max_chars=limits.max_value_chars, allow_newlines=True)
        refs = canonical_refs(write.source_refs, max_refs=limits.max_source_refs)
        trust = check_trust(write.trust)
        valid_from = canonical_time(write.valid_from, "/valid_from")
        valid_to = canonical_time(write.valid_to, "/valid_to")
        if valid_from is not None and valid_to is not None and valid_to <= valid_from:
            raise MemoryRequestError("/valid_to", "must be after valid_from", valid_to)
        created_at = canonical_time(write.created_at, "/created_at")
        expected = write.expected_revision
        if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int) or expected < 0):
            raise MemoryRequestError("/expected_revision", "must be a non-negative integer", expected)
        content = content_sha256(key, variants, value, refs, valid_from, valid_to)
        if write.supersedes is not None:
            predecessor = check_memory_id(write.supersedes, "/supersedes")
            family = (families or {}).get(predecessor)
            if family is None:
                with self.reader() as connection:
                    row = connection.execute("SELECT family_id FROM memories WHERE memory_id = ? AND namespace = ?",
                                             (predecessor, self.namespace)).fetchone()
                if row is None:
                    error = MemoryNotFound(predecessor)
                    error.field = "/supersedes"
                    raise error
                family = row["family_id"]
            memory_id, operation = derive_memory_id(self.namespace, content, family, predecessor), "supersede"
        else:
            predecessor, operation = None, "write"
            memory_id = derive_memory_id(self.namespace, content, None, None)
            family = family_for_root(memory_id)
        request = canonical_sha256({"operation": operation, "namespace": self.namespace, "memory_id": memory_id,
                                    "content_sha256": content, "supersedes": predecessor, "trust": trust})
        prepared = PreparedWrite(
            namespace=self.namespace, operation=operation, memory_id=memory_id, family_id=family, key=key,
            key_variants=variants, value=value, source_refs=refs, trust=trust, valid_from=valid_from,
            valid_to=valid_to, supersedes=predecessor, created_at=created_at, expected_revision=expected,
            content_sha256=content, request_sha256=request,
        )
        if embed and self.embedder is not None and self.config.embedding is not None:
            prepared = prepared.with_vector(self.embedder.embed_documents([self.document_text(prepared)])[0])
        return prepared

    def document_text(self, prepared: PreparedWrite) -> str:
        return self.config.document_text(prepared.key, prepared.value)

    def write(self, write: MemoryWrite) -> MemoryReceipt:
        """``prepare`` (validation and embedding, no transaction) then ``commit`` (one short transaction)."""
        return self.commit(self.prepare(write))

    def commit(self, prepared: PreparedWrite) -> MemoryReceipt:
        if self.read_only:
            raise MemoryReadOnlyError("this memory store is read-only")
        if prepared.namespace != self.namespace:
            raise MemoryConfigMismatch(f"write for namespace {prepared.namespace!r} sent to {self.namespace!r}")
        identity = self.config.embedding
        blob = None
        if identity is not None:
            if prepared.vector is None:
                raise MemoryStoreError("this store needs a vector with every write", code="memory_vector_missing")
            blob = encode_vector(prepared.vector, identity.dimension)
        elif prepared.vector is not None:
            raise MemoryConfigMismatch("a lexical-only store takes no vectors")
        replayed: MemoryReceipt | None = None
        with self._transaction() as connection:
            meta = self._read_meta(connection)
            if prepared.expected_revision is not None and meta["next_revision"] - 1 != prepared.expected_revision:
                self.counters["conflicts"] += 1
                raise MemoryConflict("revision_mismatch", "the store revision changed",
                                     expected=prepared.expected_revision, actual=meta["next_revision"] - 1)
            existing = connection.execute("SELECT * FROM memories WHERE memory_id = ?", (prepared.memory_id,)).fetchone()
            tomb = connection.execute("SELECT 1 FROM memory_tombstones WHERE memory_id = ?",
                                      (prepared.memory_id,)).fetchone()
            if tomb is not None or (existing is not None and existing["status"] == FORGOTTEN):
                raise MemoryForgottenError(prepared.memory_id)
            if existing is not None:
                replayed = self._replayed_receipt(connection, prepared, existing)
            else:
                receipt = self._insert(connection, prepared, meta, blob)
        if replayed is not None:
            self.counters["replayed"] += 1
            return replayed
        self.counters["commits"] += 1
        self._notify(receipt)
        return receipt

    def _replayed_receipt(self, connection: sqlite3.Connection, prepared: PreparedWrite,
                          existing: sqlite3.Row) -> MemoryReceipt:
        if existing["namespace"] != self.namespace or existing["content_sha256"] != prepared.content_sha256:
            raise MemoryIntegrityError(f"{prepared.memory_id} exists with different content")
        operation = connection.execute(
            "SELECT * FROM memory_operations WHERE memory_id = ? AND operation IN ('write', 'supersede')",
            (prepared.memory_id,)).fetchone()
        if operation is None:
            raise MemoryIntegrityError(f"{prepared.memory_id} has no recorded write operation")
        if operation["request_sha256"] != prepared.request_sha256:
            self.counters["conflicts"] += 1
            raise MemoryConflict("trust_mismatch", "the same fact was stored with a different trust label",
                                 memory_id=prepared.memory_id, stored_trust=existing["trust"])
        return MemoryReceipt.from_canonical(json.loads(operation["receipt"]), replayed=True)

    def _insert(self, connection: sqlite3.Connection, prepared: PreparedWrite, meta: sqlite3.Row,
                blob: bytes | None) -> MemoryReceipt:
        revision_after = meta["next_revision"]
        created_at = prepared.created_at or self.clock()
        record_revision = 1
        if prepared.supersedes is not None:
            predecessor = connection.execute("SELECT * FROM memories WHERE memory_id = ? AND namespace = ?",
                                             (prepared.supersedes, self.namespace)).fetchone()
            if predecessor is None:
                error = MemoryNotFound(prepared.supersedes)
                error.field = "/supersedes"
                raise error
            if predecessor["status"] != ACTIVE:
                self.counters["conflicts"] += 1
                raise MemoryConflict("predecessor_not_active", f"{prepared.supersedes} is {predecessor['status']}",
                                     memory_id=prepared.supersedes, status=predecessor["status"],
                                     superseded_by=predecessor["superseded_by"])
            if predecessor["family_id"] != prepared.family_id or predecessor["key"] != prepared.key:
                self.counters["conflicts"] += 1
                raise MemoryConflict("cross_family_supersede", "a supersession must keep the predecessor's key",
                                     memory_id=prepared.supersedes)
            if created_at < predecessor["created_at"]:
                raise MemoryRequestError("/created_at", "must not precede the predecessor's created_at", created_at)
            record_revision = predecessor["revision"] + 1
        else:
            active = connection.execute(
                "SELECT memory_id, revision FROM memories WHERE namespace = ? AND key = ? AND status = 'active'",
                (self.namespace, prepared.key)).fetchone()
            if active is not None:
                self.counters["conflicts"] += 1
                raise MemoryConflict("active_key_exists", "an active memory already holds this key; supersede it",
                                     memory_id=active["memory_id"], revision=active["revision"])
        if prepared.supersedes is not None:
            # Retire the predecessor first (the one-active-key index), link it to its successor after the insert.
            updated = connection.execute(
                "UPDATE memories SET status = 'superseded', superseded_at = ? WHERE memory_id = ? AND status = 'active'",
                (created_at, prepared.supersedes)).rowcount
            if updated != 1:
                raise MemoryConflict("predecessor_not_active", f"{prepared.supersedes} changed during the write",
                                     memory_id=prepared.supersedes)
        identity = self.config.embedding
        cursor = connection.execute(
            """INSERT INTO memories (memory_id, namespace, family_id, revision, key, key_variants, value, created_at,
                   valid_from, valid_to, source_refs, trust, supersedes, superseded_by, superseded_at, status,
                   schema_version, embedding_model, embedding_revision, content_sha256, mutation_revision)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 'active', ?, ?, ?, ?, ?)""",
            (prepared.memory_id, self.namespace, prepared.family_id, record_revision, prepared.key,
             "\n".join(prepared.key_variants), prepared.value, created_at, prepared.valid_from, prepared.valid_to,
             json.dumps(list(prepared.source_refs)), prepared.trust, prepared.supersedes, MEMORY_SCHEMA_VERSION,
             identity.model if identity else None, identity.revision if identity else None, prepared.content_sha256,
             revision_after))
        rowid = cursor.lastrowid
        for ref in prepared.source_refs:
            episode, seq = ref.rsplit(":", 1)
            connection.execute("INSERT INTO memory_sources VALUES (?, ?, ?, 'evidence')",
                               (prepared.memory_id, episode, int(seq)))
        connection.execute("INSERT INTO memory_fts(rowid, key_variants, value) VALUES (?, ?, ?)",
                           (rowid, "\n".join(prepared.key_variants), prepared.value))
        if blob is not None and identity is not None:
            connection.execute("INSERT INTO memory_vectors VALUES (?, ?, 'float32le', ?, ?, ?)",
                               (prepared.memory_id, identity.dimension, identity.revision, identity.sha256(), blob))
        self._fault("after_insert")
        if prepared.supersedes is not None:
            connection.execute("UPDATE memories SET superseded_by = ? WHERE memory_id = ?",
                               (prepared.memory_id, prepared.supersedes))
        receipt = MemoryReceipt(
            operation=prepared.operation, namespace=self.namespace, memory_id=prepared.memory_id,
            family_id=prepared.family_id, revision=record_revision, status=ACTIVE, supersedes=prepared.supersedes,
            store_revision=revision_after, content_sha256=prepared.content_sha256, trust=prepared.trust,
            request_sha256=prepared.request_sha256,
        )
        self._record_operation(connection, receipt, prepared.source_refs, created_at)
        return receipt

    def _record_operation(self, connection: sqlite3.Connection, receipt: MemoryReceipt, refs: Sequence[str],
                          created_at: str) -> None:
        connection.execute(
            "INSERT INTO memory_operations VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (receipt.store_revision, receipt.operation, self.namespace, receipt.memory_id, receipt.family_id,
             receipt.revision, receipt.request_sha256, receipt.result_sha256(), canonical_json(receipt.canonical()),
             json.dumps(list(refs)), receipt.trust, created_at))
        connection.execute("UPDATE memory_meta SET next_revision = ?, updated_at = ? WHERE singleton = 1",
                           (receipt.store_revision + 1, created_at))

    # Forget, retention, purge

    def forget(self, memory_id: str, reason_code: str, source_refs: Sequence[str] = (), *, scope: str = "record",
               at: str | None = None, expected_revision: int | None = None,
               operation: str = "forget") -> MemoryReceipt:
        """Remove a record's text from every index and leave a tombstone (see the module docstring).

        ``scope="family"`` forgets every remaining record of the chain in the
        same transaction. Repeating an identical forget returns its receipt
        without a new effect. The predecessor of a forgotten active record is
        never made active again.
        """
        memory_id = check_memory_id(memory_id)
        reason_code = check_reason_code(reason_code)
        if scope not in ("record", "family"):
            raise MemoryRequestError("/scope", "must be record or family", scope)
        if operation not in FORGET_OPERATIONS:
            raise MemoryRequestError("/operation", f"must be one of {FORGET_OPERATIONS}", operation)
        refs = canonical_refs(source_refs, max_refs=self.config.limits.max_source_refs, required=operation == "forget")
        at = canonical_time(at, "/at")
        request = canonical_sha256({"operation": operation, "namespace": self.namespace, "memory_id": memory_id,
                                    "reason_code": reason_code, "source_refs": list(refs), "scope": scope})
        replayed = None
        with self._transaction() as connection:
            meta = self._read_meta(connection)
            if expected_revision is not None and meta["next_revision"] - 1 != expected_revision:
                raise MemoryConflict("revision_mismatch", "the store revision changed", expected=expected_revision,
                                     actual=meta["next_revision"] - 1)
            row = connection.execute("SELECT * FROM memories WHERE memory_id = ? AND namespace = ?",
                                     (memory_id, self.namespace)).fetchone()
            if row is None:
                raise MemoryNotFound(memory_id)
            if row["status"] == FORGOTTEN:
                previous = [op for op in connection.execute(
                    f"SELECT * FROM memory_operations WHERE operation IN {FORGET_OPERATIONS} ORDER BY sequence")
                    if memory_id in json.loads(op["receipt"])["forgotten_ids"]]
                if previous and previous[0]["request_sha256"] == request:
                    replayed = MemoryReceipt.from_canonical(json.loads(previous[0]["receipt"]), replayed=True)
                elif previous:
                    raise MemoryConflict("already_forgotten", f"{memory_id} was already forgotten",
                                         memory_id=memory_id, store_revision=previous[0]["sequence"])
            if replayed is None:
                receipt = self._forget_rows(connection, row, meta, reason_code, refs, scope, at or self.clock(),
                                            request, operation)
        if replayed is not None:
            return replayed
        receipt_extra = self._purge_wal()
        self.counters["commits"] += 1
        self.last_forget = {"store_revision": receipt.store_revision, **receipt_extra}
        self._notify(receipt)
        return receipt

    def _forget_rows(self, connection: sqlite3.Connection, row: sqlite3.Row, meta: sqlite3.Row, reason_code: str,
                     refs: Sequence[str], scope: str, at: str, request: str, operation: str) -> MemoryReceipt:
        if scope == "family":
            rows = connection.execute(
                "SELECT * FROM memories WHERE family_id = ? AND namespace = ? AND status != 'forgotten' ORDER BY revision",
                (row["family_id"], self.namespace)).fetchall()
        else:
            rows = [row] if row["status"] != FORGOTTEN else []
        revision_after = meta["next_revision"]
        for target in rows:
            self._erase(connection, target, reason_code, refs, at, revision_after)
        # A tombstone re-applied from the ledger during a restore has no operation yet; recovery records it now.
        forgotten_ids = tuple(target["memory_id"] for target in rows) or (row["memory_id"],)
        if not rows:
            connection.execute("UPDATE memory_tombstones SET mutation_revision = ? WHERE memory_id = ?",
                               (revision_after, row["memory_id"]))
        self._fault("after_insert")
        connection.execute("INSERT INTO memory_fts(memory_fts) VALUES ('optimize')")
        receipt = MemoryReceipt(
            operation=operation, namespace=self.namespace, memory_id=row["memory_id"], family_id=row["family_id"],
            revision=row["revision"], status=FORGOTTEN, supersedes=row["supersedes"], store_revision=revision_after,
            content_sha256=row["content_sha256"], trust=row["trust"], request_sha256=request,
            forgotten_ids=forgotten_ids, reason_code=reason_code,
        )
        self._record_operation(connection, receipt, refs, at)
        return receipt

    def _erase(self, connection: sqlite3.Connection, target: Mapping[str, Any], reason_code: str, refs: Sequence[str],
               at: str, revision: int | None) -> None:
        connection.execute("INSERT INTO memory_fts(memory_fts, rowid, key_variants, value) VALUES ('delete', ?, ?, ?)",
                           (target["rowid"], target["key_variants"], target["value"]))
        connection.execute("DELETE FROM memory_vectors WHERE memory_id = ?", (target["memory_id"],))
        connection.execute("DELETE FROM memory_sources WHERE memory_id = ?", (target["memory_id"],))
        connection.execute(
            "INSERT OR REPLACE INTO memory_tombstones VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (target["memory_id"], self.namespace, target["family_id"], target["revision"], target["content_sha256"],
             at, reason_code, json.dumps(list(refs)), revision))
        connection.execute(
            """UPDATE memories SET key = NULL, key_variants = NULL, value = NULL, valid_from = NULL, valid_to = NULL,
                   source_refs = NULL, status = 'forgotten', embedding_model = NULL, embedding_revision = NULL
               WHERE memory_id = ?""", (target["memory_id"],))

    def _purge_wal(self) -> dict[str, Any]:
        """After a forget: checkpoint and truncate the WAL so no old page with the text stays in it."""
        try:
            with self._write_lock:
                busy, log, done = self._writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            return {"wal_purged": busy == 0, "wal_frames": log, "wal_checkpointed": done}
        except sqlite3.Error as exc:
            return {"wal_purged": False, "wal_error": str(exc)}

    def apply_tombstones(self, tombstones: Iterable[Mapping[str, Any]]) -> list[str]:
        """Re-apply tombstones from a durable ledger (restore of an older snapshot): erase any row that still
        has text and record the tombstone. No operation is recorded and the revision does not change; the
        run-recovery procedure (part 6) replays the recorded operations. Returns the ids whose text was erased."""
        erased = []
        with self._transaction() as connection:
            for entry in tombstones:
                memory_id = check_memory_id(entry["memory_id"])
                if entry.get("namespace") != self.namespace:
                    raise MemoryConfigMismatch(f"tombstone {memory_id} belongs to {entry.get('namespace')!r}")
                row = connection.execute("SELECT * FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
                if row is not None and row["status"] != FORGOTTEN:
                    self._erase(connection, row, entry["reason_code"], entry.get("source_refs", ()),
                                entry["forgotten_at"], None)
                    erased.append(memory_id)
                elif row is None:
                    connection.execute(
                        "INSERT OR IGNORE INTO memory_tombstones VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                        (memory_id, self.namespace, entry["family_id"], entry["revision"], entry["content_sha256"],
                         entry["forgotten_at"], entry["reason_code"], json.dumps(list(entry.get("source_refs", ())))))
            if erased:
                connection.execute("INSERT INTO memory_fts(memory_fts) VALUES ('optimize')")
        if erased:
            self._purge_wal()
        return erased

    def retention_candidates(self, policy: RetentionPolicy, now: str,
                             protected: Iterable[str] = ()) -> dict[str, Any]:
        """Records the policy would forget at ``now``, minus ids an open episode or checkpoint still references."""
        now = canonical_time(now, "/now")
        protected = set(protected)
        selected: dict[str, str] = {}
        with self.snapshot_read() as connection:
            if policy.superseded_older_than_days is not None:
                cutoff = format_time(parse_time(now) - timedelta(days=policy.superseded_older_than_days))
                for row in connection.execute(
                        "SELECT memory_id FROM memories WHERE namespace = ? AND status = 'superseded' AND superseded_at < ?"
                        " ORDER BY memory_id", (self.namespace, cutoff)):
                    selected.setdefault(row["memory_id"], "superseded_retention")
            if policy.expired_older_than_days is not None:
                cutoff = format_time(parse_time(now) - timedelta(days=policy.expired_older_than_days))
                for row in connection.execute(
                        "SELECT memory_id FROM memories WHERE namespace = ? AND status != 'forgotten' AND valid_to < ?"
                        " ORDER BY memory_id", (self.namespace, cutoff)):
                    selected.setdefault(row["memory_id"], "validity_retention")
        candidates = {key: value for key, value in sorted(selected.items()) if key not in protected}
        return {"policy": policy.as_dict(), "now": now, "candidates": candidates,
                "protected_skipped": sorted(set(selected) & protected)}

    def apply_retention(self, policy: RetentionPolicy, now: str, protected: Iterable[str] = (), *,
                        apply: bool = False) -> dict[str, Any]:
        """Dry run by default. With ``apply=True`` each candidate is forgotten (operation ``retention_forget``)."""
        report = self.retention_candidates(policy, now, protected)
        receipts = []
        if apply:
            for memory_id, reason in report["candidates"].items():
                receipts.append(self.forget(memory_id, reason, (), at=report["now"],
                                            operation="retention_forget").as_dict())
        return {**report, "applied": apply, "receipts": receipts}

    def purge(self, *, approval: str, reason_code: str = "namespace_purge", at: str | None = None) -> dict[str, Any]:
        """Privileged maintenance (never a model tool): forget every record. ``approval`` must repeat the namespace."""
        if approval != self.namespace:
            raise MemoryRequestError("/approval", "a namespace purge needs the namespace repeated as approval")
        receipts = []
        with self.snapshot_read() as connection:
            roots = [row["memory_id"] for row in connection.execute(
                "SELECT min(memory_id) AS memory_id FROM memories WHERE namespace = ? AND status != 'forgotten' "
                "GROUP BY family_id ORDER BY 1", (self.namespace,))]
        for memory_id in roots:
            receipts.append(self.forget(memory_id, reason_code, (), scope="family", at=at, operation="purge").as_dict())
        return {"namespace": self.namespace, "families": len(roots), "receipts": receipts}

    # Reads

    def get(self, memory_id: str) -> MemoryRecord:
        memory_id = check_memory_id(memory_id)
        with self.reader() as connection:
            row = connection.execute("SELECT * FROM memories WHERE memory_id = ? AND namespace = ?",
                                     (memory_id, self.namespace)).fetchone()
        if row is None:
            raise MemoryNotFound(memory_id)
        return record_from_row(row)

    def history(self, memory_id: str) -> tuple[MemoryRecord, ...]:
        """The whole supersession chain (oldest first) for an audit caller. Forgotten entries carry no text."""
        record = self.get(memory_id)
        with self.reader() as connection:
            rows = connection.execute("SELECT * FROM memories WHERE family_id = ? AND namespace = ? ORDER BY revision",
                                      (record.family_id, self.namespace)).fetchall()
        return tuple(record_from_row(row) for row in rows)

    def get_memory(self, memory_id: str, *, include_history: bool = False) -> dict[str, Any]:
        record = self.get(memory_id)
        value = {"record": record.as_dict()}
        if include_history:
            value["history"] = [item.as_dict() for item in self.history(memory_id)]
        return value

    def records(self, *, status: str | None = None) -> list[MemoryRecord]:
        sql, params = "SELECT * FROM memories WHERE namespace = ?", [self.namespace]
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        with self.reader() as connection:
            return [record_from_row(row) for row in connection.execute(sql + " ORDER BY memory_id", params)]

    def tombstones(self) -> list[dict[str, Any]]:
        with self.reader() as connection:
            rows = connection.execute("SELECT * FROM memory_tombstones WHERE namespace = ? ORDER BY memory_id",
                                      (self.namespace,)).fetchall()
        return [{**dict(row), "source_refs": json.loads(row["source_refs"])} for row in rows]

    def operations(self, *, after: int = 0) -> list[dict[str, Any]]:
        """The mutation log after ``after`` (hashes, ids, revisions, refs; never values)."""
        with self.reader() as connection:
            rows = connection.execute("SELECT * FROM memory_operations WHERE sequence > ? ORDER BY sequence",
                                      (after,)).fetchall()
        return [{**dict(row), "receipt": json.loads(row["receipt"]), "source_refs": json.loads(row["source_refs"])}
                for row in rows]

    def vector(self, memory_id: str) -> tuple[float, ...] | None:
        with self.reader() as connection:
            row = connection.execute("SELECT dimension, vector_blob FROM memory_vectors WHERE memory_id = ?",
                                     (memory_id,)).fetchone()
        return None if row is None else decode_vector(row["vector_blob"], row["dimension"])

    # Verification and statistics

    def verify(self, *, check_hashes: bool = True) -> dict[str, Any]:
        """Integrity, foreign keys, FTS consistency, content hashes, vectors, chains, tombstones, and the op log."""
        problems: list[str] = []
        with self.fresh_read() as connection:
            integrity = [row[0] for row in connection.execute("PRAGMA integrity_check")]
            if integrity != ["ok"]:
                problems.append(f"integrity_check: {integrity[:3]}")
            foreign = connection.execute("PRAGMA foreign_key_check").fetchall()
            if foreign:
                problems.append(f"foreign_key_check: {len(foreign)} violations")
            meta = self._read_meta(connection)
            if meta["namespace"] != self.namespace or meta["config_sha256"] != self.config.sha256():
                problems.append("memory_meta namespace or configuration differs")
            foreign_rows = connection.execute("SELECT count(*) FROM memories WHERE namespace != ?",
                                              (self.namespace,)).fetchone()[0]
            if foreign_rows:
                problems.append(f"{foreign_rows} rows from another namespace")
            rows = connection.execute("SELECT * FROM memories WHERE namespace = ? ORDER BY memory_id",
                                      (self.namespace,)).fetchall()
            by_id = {row["memory_id"]: row for row in rows}
            vectors = {row["memory_id"]: row for row in connection.execute("SELECT * FROM memory_vectors")}
            tombstones = {row["memory_id"]: row for row in connection.execute("SELECT * FROM memory_tombstones")}
            identity = self.config.embedding
            fts_rows = {row[0] for row in connection.execute("SELECT rowid FROM memory_fts")}
            fts_integrity = self._fts_integrity()
            if fts_integrity not in ("ok", "skipped_read_only"):
                problems.append(f"fts integrity-check: {fts_integrity}")
            for row in rows:
                memory_id = row["memory_id"]
                if row["status"] == FORGOTTEN:
                    if memory_id not in tombstones:
                        problems.append(f"{memory_id}: forgotten without a tombstone")
                    if memory_id in vectors:
                        problems.append(f"{memory_id}: forgotten but still has a vector")
                    continue
                if check_hashes:
                    variants = tuple(row["key_variants"].split("\n")) if row["key_variants"] else ()
                    actual = content_sha256(row["key"], variants, row["value"], _json_list(row["source_refs"]),
                                            row["valid_from"], row["valid_to"])
                    if actual != row["content_sha256"]:
                        problems.append(f"{memory_id}: content_sha256 drift")
                if row["status"] == SUPERSEDED:
                    successor = by_id.get(row["superseded_by"])
                    if successor is None or successor["supersedes"] != memory_id:
                        problems.append(f"{memory_id}: superseded without a matching successor")
                if identity is not None:
                    vector = vectors.get(memory_id)
                    if vector is None:
                        problems.append(f"{memory_id}: missing vector")
                    elif vector["identity_sha256"] != identity.sha256() or vector["dimension"] != identity.dimension:
                        problems.append(f"{memory_id}: vector identity or dimension differs")
                    elif not norm(decode_vector(vector["vector_blob"], vector["dimension"])) >= 0.0:
                        problems.append(f"{memory_id}: vector is not finite")
            if identity is None and vectors:
                problems.append("a lexical-only store holds vectors")
            if len(fts_rows) != sum(1 for row in rows if row["status"] != FORGOTTEN):
                problems.append(f"FTS holds {len(fts_rows)} rows for "
                                f"{sum(1 for row in rows if row['status'] != FORGOTTEN)} records with text")
            active_keys = [row["key"] for row in rows if row["status"] == ACTIVE]
            if len(active_keys) != len(set(active_keys)):
                problems.append("two active records share a key")
            sequences = [row[0] for row in connection.execute("SELECT sequence FROM memory_operations ORDER BY sequence")]
            if sequences != list(range(1, len(sequences) + 1)) or meta["next_revision"] != len(sequences) + 1:
                problems.append(f"operation log is not gapless 1..{meta['next_revision'] - 1}")
        return {"passed": not problems, "problems": problems, "revision": meta["next_revision"] - 1,
                "records": len(rows), "tombstones": len(tombstones), "vectors": len(vectors),
                "fts_integrity": fts_integrity}

    def _fts_integrity(self) -> str:
        """FTS5's own index-versus-content check. It is an INSERT command, so it needs the writer connection."""
        if self._writer is None:
            return "skipped_read_only"
        try:
            with self._write_lock:
                self._writer.execute("INSERT INTO memory_fts(memory_fts, rank) VALUES ('integrity-check', 1)")
            return "ok"
        except sqlite3.Error as exc:
            return str(exc)

    def stats(self) -> dict[str, Any]:
        with self.snapshot_read() as connection:
            counts = {row["status"]: row["n"] for row in connection.execute(
                "SELECT status, count(*) AS n FROM memories WHERE namespace = ? GROUP BY status", (self.namespace,))}
            vectors = connection.execute("SELECT count(*) FROM memory_vectors").fetchone()[0]
            tombstones = connection.execute("SELECT count(*) FROM memory_tombstones").fetchone()[0]
            revision = self._read_meta(connection)["next_revision"] - 1
        size = sum(path.stat().st_size for path in (self.path, Path(f"{self.path}-wal")) if path.exists())
        return {"namespace": self.namespace, "revision": revision, "status_counts": counts, "vectors": vectors,
                "tombstones": tombstones, "bytes": size, "counters": {k: (round(v, 6) if isinstance(v, float) else v)
                                                                       for k, v in self.counters.items()}}

    def backup_into(self, destination: str | Path, *, checkpoint: bool = True) -> dict[str, Any]:
        """A consistent copy through SQLite's online backup API (from a reader, so writers are not blocked).

        A bounded ``PASSIVE`` checkpoint runs first. The copy is switched to a
        rollback journal so it is one self-contained file.
        """
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(f"backup destination exists: {destination}")
        checkpointed = None
        if checkpoint and self._writer is not None:
            with self._write_lock:
                checkpointed = list(self._writer.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone())
        target = sqlite3.connect(str(destination), isolation_level=None)
        try:
            with self.reader() as connection:
                connection.backup(target)
            target.execute("PRAGMA journal_mode = DELETE")
            revision = target.execute("SELECT next_revision FROM memory_meta").fetchone()[0] - 1
        finally:
            target.close()
        return {"revision": revision, "checkpoint": checkpointed}

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with self._readers_lock:
            for connection in self._all_readers:
                connection.close()
            self._all_readers.clear()
        if self._writer is not None:
            with self._write_lock:
                self._writer.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tidemark.memory_store", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("probe", help="run the FTS5 capability probe")
    for name, text in (("verify", "verify integrity, FTS, hashes, vectors, chains, and the operation log"),
                       ("stats", "print counts and the mutation revision")):
        command = sub.add_parser(name, help=text)
        command.add_argument("db")
    retention = sub.add_parser("retention", help="list (or with --apply forget) records the policy selects")
    retention.add_argument("db")
    retention.add_argument("--now", required=True)
    retention.add_argument("--superseded-older-than-days", type=int)
    retention.add_argument("--expired-older-than-days", type=int)
    retention.add_argument("--protected", nargs="*", default=(), help="memory ids open episodes still reference")
    retention.add_argument("--apply", action="store_true")
    purge = sub.add_parser("purge", help="privileged: forget every record of the database's namespace")
    purge.add_argument("db")
    purge.add_argument("--approve", required=True, help="repeat the namespace to approve")
    args = parser.parse_args(argv)
    if args.command == "probe":
        print(json.dumps(probe_fts5(), indent=2))
        return 0
    store = MemoryStore(args.db, read_only=args.command in ("verify", "stats"))
    try:
        if args.command == "verify":
            report = store.verify()
        elif args.command == "stats":
            report = store.stats()
        elif args.command == "retention":
            report = store.apply_retention(
                RetentionPolicy(args.superseded_older_than_days, args.expired_older_than_days), args.now,
                args.protected, apply=args.apply)
        else:
            report = store.purge(approval=args.approve)
    finally:
        store.close()
    print(json.dumps(report, indent=2, default=str))
    return 0 if report.get("passed", True) else 1


__all__ = [
    "MIGRATIONS",
    "MemoryStore",
    "OPERATIONS",
    "RetentionPolicy",
    "fts_ddl",
    "probe_fts5",
    "record_from_row",
]


if __name__ == "__main__":
    sys.exit(main())
