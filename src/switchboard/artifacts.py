"""Bounded team JSON artifacts and server-owned read grants."""

from __future__ import annotations

import hashlib
import os
import threading
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from steadyhand.store import ArgumentRejected
from tidemark.blobs import (
    CATALOG_DIR, CATALOG_FILE, BlobError, BlobNotFound, BlobRecord, BlobStore, check_namespace,
    parse_handle,
)
from toolsmith.artifacts import copy_file_atomic
from toolsmith.json_utils import strict_json_loads
from waypoint.tasks import find_secrets

from .messages import canonical_bytes
from .types import Trust, check_agent_id, check_sha256

ARTIFACT_VERSION = 1
MAX_ARTIFACT_BYTES = 1024 * 1024
REDUCER = "switchboard_artifact_v1"


class ArtifactError(ArgumentRejected):
    def __init__(self, code: str) -> None:
        super().__init__("/handle", code, None)
        self.code = code


@dataclass(frozen=True)
class ArtifactGrant:
    handle: str
    source_agent: str
    authorized_readers: tuple[str, ...]
    trust: Trust
    brief_hash: str
    evidence_refs: tuple[str, ...]

    def __post_init__(self) -> None:
        parse_handle(self.handle)
        check_agent_id(self.source_agent)
        readers = tuple(sorted(set(self.authorized_readers)))
        if not readers or len(readers) > 64 or len(self.evidence_refs) > 32:
            raise ValueError("artifact grant requires bounded readers and evidence")
        for reader in readers:
            check_agent_id(reader)
        for digest in (self.brief_hash, *self.evidence_refs):
            check_sha256(digest, "/artifact_grant")
        object.__setattr__(self, "trust", Trust(self.trust))
        object.__setattr__(self, "authorized_readers", readers)
        object.__setattr__(self, "evidence_refs", tuple(self.evidence_refs))

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "trust": self.trust.value,
                "authorized_readers": list(self.authorized_readers), "evidence_refs": list(self.evidence_refs)}


class TeamArtifactStore:
    def __init__(self, root: str | Path, namespace: str, *, read_only: bool = False,
                 secrets: Iterable[str] = (), mirror: str | Path | None = None,
                 submit_io: Callable[..., Future[Any]] | None = None,
                 on_durable: Callable[[], None] | None = None) -> None:
        if mirror is not None and (submit_io is None or read_only):
            raise ValueError("an artifact mirror requires the phase I/O executor")
        self.namespace = check_namespace(namespace)
        self._lock = threading.RLock()
        self._secrets = tuple(secret for secret in secrets if secret)
        self._mirror = Path(mirror) if mirror is not None else None
        self._submit_io = submit_io
        self._pending: Future[Any] | None = None
        self._dirty = mirror is not None
        self._generation = 0
        self._grants: set[ArtifactGrant] = set()
        self._revision = 0  # only grants published at this point in the journal
        def on_write(record: BlobRecord, path: Path) -> None:
            if mirror is not None:
                self._queue_mirror(record, path)
            if on_durable is not None:
                on_durable()

        self._store = BlobStore(root, read_only=read_only, max_object_bytes=MAX_ARTIFACT_BYTES,
                                on_write=on_write if mirror is not None or on_durable is not None else None)

    def put(self, value: Any, *, episode_id: str, event_seq: int,
            ceiling: int = MAX_ARTIFACT_BYTES) -> BlobRecord:
        data = self.encode(value, ceiling)
        return self.put_encoded(data, episode_id=episode_id, event_seq=event_seq)

    def encode(self, value: Any, ceiling: int = MAX_ARTIFACT_BYTES) -> bytes:
        data = canonical_bytes(value)
        if len(data) > min(ceiling, MAX_ARTIFACT_BYTES):
            raise ArtifactError("artifact_too_large")
        text = data.decode()
        if find_secrets(text) or any(secret in text for secret in self._secrets):
            raise ArtifactError("artifact_redacted")
        return data

    def verify_value(self, value: Any, handle: str) -> BlobRecord:
        record = self._verify(handle)
        if hashlib.sha256(canonical_bytes(value)).hexdigest() != record.sha256:
            raise ArtifactError("artifact_corrupt")
        return self._store.verify_put(self.namespace, canonical_bytes(value), media_type="application/json")

    def put_encoded(self, data: bytes, *, episode_id: str, event_seq: int) -> BlobRecord:
        """Publish bytes prepared by encode after the caller charges its artifact budget."""
        with self._lock:
            if self._store.read_only:
                return self._store.verify_put(self.namespace, data, media_type="application/json")
            info = self._store.put(self.namespace, data, media_type="application/json",
                                   source_episode_id=episode_id, source_event_seq=event_seq,
                                   source_tool="switchboard_result", reducer_version=REDUCER)
            return self._verify(info.record.handle)

    def _verify(self, handle: str) -> BlobRecord:
        try:
            entry = self._store.resolve(self.namespace, handle)
            if entry.byte_length > MAX_ARTIFACT_BYTES:
                raise ArtifactError("artifact_too_large")
            if not self._store.object_path(self.namespace, entry.sha256).exists():
                raise ArtifactError("artifact_missing")
            entry = self._store.verify(self.namespace, handle)
        except (BlobNotFound, FileNotFoundError):
            raise ArtifactError("artifact_missing") from None
        except (BlobError, OSError):
            raise ArtifactError("artifact_corrupt") from None
        if (entry.media_type, entry.source_tool, entry.reducer_version) != (
                "application/json", "switchboard_result", REDUCER):
            raise ArtifactError("artifact_corrupt")
        return entry

    def grant(self, grant: ArtifactGrant) -> BlobRecord:
        with self._lock:
            record = self._verify(grant.handle)
            self._grants.add(grant)
            self._revision = max(self._revision, record.catalog_revision)
            return record

    def view(self, reader: str) -> ArtifactView:
        check_agent_id(reader)
        return ArtifactView(self, reader)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"version": ARTIFACT_VERSION, "catalog_revision": self._revision,
                    "grants": [g.as_dict() for g in sorted(self._grants, key=lambda g: canonical_bytes(g.as_dict()))]}

    def load_snapshot(self, value: dict[str, Any]) -> None:
        with self._lock:
            if self._grants:
                raise ValueError("restoring grants requires a fresh artifact view")
            for item in value["grants"]:
                self.grant(ArtifactGrant(**item))
            if self.snapshot() != value:
                raise ArtifactError("artifact_corrupt")

    @classmethod
    def restore(cls, source: str | Path, destination: str | Path, namespace: str,
                snapshot: dict[str, Any]) -> TeamArtifactStore:
        """Restore a verified grant snapshot to an empty local directory."""
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        recorded = cls(source, namespace, read_only=True)
        recorded.load_snapshot(snapshot)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".artifact-restore-", dir=destination.parent) as temp:
            staged = Path(temp) / "objects"
            catalog = Path(CATALOG_DIR) / CATALOG_FILE
            for entry in recorded._store.catalog.entries():
                if entry.namespace != namespace:
                    raise ArtifactError("artifact_corrupt")
                recorded._verify(entry.handle)
                path = recorded._store.object_path(namespace, entry.sha256)
                copy_file_atomic(path, staged / path.relative_to(recorded._store.root))
            copy_file_atomic(recorded._store.root / catalog, staged / catalog)
            cls(staged, namespace, read_only=True).load_snapshot(snapshot)
            os.rename(staged, destination)
        restored = cls(destination, namespace)
        restored.load_snapshot(snapshot)
        return restored

    def _queue_mirror(self, record: BlobRecord, path: Path) -> None:
        self._dirty = True
        self._generation += 1
        if self._pending is None or self._pending.done():
            self._pending = self._submit_io(self._copy_catalog)

    def _copy_catalog(self) -> None:
        temporary = self._store.root / f".mirror-{uuid.uuid4().hex}.jsonl"
        try:
            with self._lock:
                generation = self._generation
                entries = self._store.catalog.entries()
                self._store.snapshot_catalog(temporary)
            for entry in entries:
                source = self._store.object_path(entry.namespace, entry.sha256)
                target = self._mirror / source.relative_to(self._store.root)
                if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != entry.sha256:
                    copy_file_atomic(source, target, expected_size=entry.byte_length)
            copy_file_atomic(temporary, self._mirror / CATALOG_DIR / CATALOG_FILE)
            with self._lock:
                self._dirty = self._generation != generation
        except (OSError, ValueError):
            with self._lock:
                self._dirty = True
        finally:
            temporary.unlink(missing_ok=True)

    def drain(self) -> dict[str, Any]:
        if self._mirror is not None:
            # Join an in-flight snapshot, then flush work added during that copy.
            pending = self._pending
            if pending is not None:
                pending.result()
            with self._lock:
                if self._dirty:
                    self._pending = self._submit_io(self._copy_catalog)
                    pending = self._pending
                else:
                    pending = None
            if pending is not None:
                pending.result()
        return {"durable": not self._dirty, "code": "mirror_lag" if self._dirty else None}


class ArtifactView:
    """The only artifact resource passed to a worker or verifier."""

    def __init__(self, team: TeamArtifactStore, reader: str) -> None:
        self._team = team
        self._reader = reader

    def grants(self, handle: str) -> tuple[ArtifactGrant, ...]:
        with self._team._lock:
            grants = tuple(g for g in self._team._grants
                           if g.handle == handle and self._reader in g.authorized_readers)
        if not grants:
            raise ArtifactError("artifact_not_granted")
        return grants

    def verify(self, handle: str) -> BlobRecord:
        self.grants(handle)
        return self._team._verify(handle)

    def read(self, handle: str, *, offset: Any = 0, max_bytes: Any = None) -> dict[str, Any]:
        self.verify(handle)
        return self._team._store.read(self._team.namespace, handle, offset=offset, max_bytes=max_bytes)

    def read_bytes(self, handle: str) -> bytes:
        self.verify(handle)
        return self._team._store.read_bytes(self._team.namespace, handle)

    @property
    def max_read_bytes(self) -> int:
        return self._team._store.max_read_bytes

    def json(self, handle: str) -> Any:
        raw = self.read_bytes(handle)
        try:
            value = strict_json_loads(raw.decode())
            if canonical_bytes(value) != raw:
                raise ValueError
        except (ValueError, RecursionError):
            raise ArtifactError("artifact_corrupt") from None
        return value
