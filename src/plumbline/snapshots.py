"""Immutable snapshot manifests, hash-checked state snapshots, and fresh-environment factories.

A *snapshot manifest* (``evaluation/data/plumbline_core_v1/snapshots/<id>.yaml``)
names one committed Waypoint fixture: its environment, every file it seeds
(fixture-directory-relative path and SHA-256), the total byte count, the
fixture hash (exactly Waypoint's ``Fixture.sha256``), the agent-visible root,
and derived inputs (``*.sql`` is built into ``*.db`` per workspace). Paths are
relative POSIX paths; absolute paths, ``..``, symlinks, oversized inputs, and
any file under ``checks/`` (ground truth, never agent-visible) are refused. No
binary SQLite fixture and no host path is ever committed.

``SnapshotFactory`` copies a snapshot into a *new* store or workspace for every
episode, re-checking every byte against the manifest first. Nothing is shared
across episodes.

``StateSnapshot`` is an immutable, hash-checked view of one state: a store
(``kind="store"``, whose hash is exactly ``Store.snapshot_sha256()``), an
initial sandbox workspace (``kind="workspace"``: file hashes, with the bytes
kept read-only), or captured sandbox evidence (``kind="sandbox_evidence"``:
files and rows under ``out/`` and checker outcomes, captured in the proven
sandbox by Waypoint, or read on the host from an untouched workspace for the
null control). ``verify()`` recomputes the hash; a tampered payload fails.

``workspace_evidence`` reads an *untouched* workspace on the host: it writes the
committed bytes to a private temporary directory and scores ``out/`` with
Waypoint's own read-only rules (SQLite opened immutable). It never executes a
fixture file, a checker, or a program; a ``check`` gold stays unrun there.
"""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from steadyhand.store import Store
from toolsmith.evaluation.models import canonical_hash
from waypoint.tasks import FIXTURES_VERSION, FixtureIndex, WaypointTask, safe_relative, score_sandbox_files
from waypoint.types import Environment

from .types import Problem

SNAPSHOT_SCHEMA = "plumbline_snapshot"
SNAPSHOT_VERSION = 1
SNAPSHOT_FIELDS = frozenset({"schema", "version", "snapshot_id", "environment", "fixtures", "fixture_id", "files",
                             "bytes", "sha256", "agent_visible", "derived"})
GROUND_TRUTH_PREFIXES = ("checks/",)
STATE_KINDS = ("store", "workspace", "sandbox_evidence")


class SnapshotError(RuntimeError):
    """A snapshot or state payload does not match its recorded hash or manifest."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{message} (field {field!r})")
        self.field = field


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class SnapshotManifest:
    """One committed initial state (see the module docstring)."""

    snapshot_id: str
    environment: str
    fixtures: str
    fixture_id: str
    files: Mapping[str, str]
    bytes: int
    sha256: str
    agent_visible: str | None
    derived: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "files", MappingProxyType(dict(sorted(self.files.items()))))
        object.__setattr__(self, "derived", tuple(self.derived))

    def as_dict(self) -> dict[str, Any]:
        return {"schema": SNAPSHOT_SCHEMA, "version": SNAPSHOT_VERSION, "snapshot_id": self.snapshot_id,
                "environment": self.environment, "fixtures": self.fixtures, "fixture_id": self.fixture_id,
                "files": dict(self.files), "bytes": self.bytes, "sha256": self.sha256,
                "agent_visible": self.agent_visible, "derived": list(self.derived)}

    @classmethod
    def parse(cls, value: Any, *, where: str) -> tuple[SnapshotManifest | None, list[Problem]]:
        """Strictly parse a manifest document (``where`` names it in diagnostics)."""
        field_name = f"snapshots/{where}"
        if not isinstance(value, Mapping):
            return None, [Problem(None, field_name, "not_an_object", "a snapshot manifest is a JSON object")]
        problems: list[Problem] = []
        missing, unexpected = SNAPSHOT_FIELDS - set(value), set(value) - SNAPSHOT_FIELDS
        if missing:
            problems.append(Problem(None, field_name, "missing_field", f"missing fields {sorted(missing)}"))
        if unexpected:
            problems.append(Problem(None, field_name, "unexpected_field", f"unexpected fields {sorted(unexpected)}"))
        if problems:
            return None, problems
        if value["schema"] != SNAPSHOT_SCHEMA:
            problems.append(Problem(None, f"{field_name}/schema", "unsupported_schema", f"schema is not {SNAPSHOT_SCHEMA}"))
        if value["version"] != SNAPSHOT_VERSION:
            problems.append(Problem(None, f"{field_name}/version", "unsupported_version",
                                    f"version is not {SNAPSHOT_VERSION}"))
        types = (("snapshot_id", str), ("environment", str), ("fixtures", str), ("fixture_id", str), ("files", Mapping),
                 ("bytes", int), ("sha256", str), ("derived", list))
        for name, kind in types:
            if not isinstance(value[name], kind) or (kind is int and isinstance(value[name], bool)):
                problems.append(Problem(None, f"{field_name}/{name}", "wrong_type", f"{name} has the wrong type"))
        if value["agent_visible"] is not None and not isinstance(value["agent_visible"], str):
            problems.append(Problem(None, f"{field_name}/agent_visible", "wrong_type", "agent_visible is a folder or null"))
        if problems:
            return None, problems
        if value["snapshot_id"] != where:
            problems.append(Problem(None, f"{field_name}/snapshot_id", "invalid_id", "snapshot_id must match its index key"))
        if value["environment"] not in {item.value for item in Environment}:
            problems.append(Problem(None, f"{field_name}/environment", "unknown_environment", "unknown environment"))
        for relative, digest in value["files"].items():
            if not safe_relative(relative):
                problems.append(Problem(None, f"{field_name}/files", "unsafe_path", "a snapshot path is not a safe relative path"))
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                problems.append(Problem(None, f"{field_name}/files", "invalid_value", "a file hash is not a sha256 digest"))
        if not all(isinstance(item, str) for item in value["derived"]):
            problems.append(Problem(None, f"{field_name}/derived", "wrong_type", "derived entries are text"))
        if problems:
            return None, problems
        return cls(value["snapshot_id"], value["environment"], value["fixtures"], value["fixture_id"], dict(value["files"]),
                   value["bytes"], value["sha256"], value["agent_visible"], tuple(value["derived"])), []


def snapshot_document(fixtures: FixtureIndex, fixture_id: str) -> dict[str, Any]:
    """The manifest document for one committed fixture (used to convert the suite; never edited by hand)."""
    fixture = fixtures.fixtures[fixture_id]
    files = {relative: _sha256(fixtures._bytes(relative)) for relative in fixture.source_files}  # noqa: SLF001
    total = sum(len(fixtures._bytes(relative)) for relative in fixture.source_files)  # noqa: SLF001
    sandbox = fixture.environment is Environment.SANDBOX
    root = fixture.source_files[0].split("/")[0] if sandbox else None
    names = [str(PurePosixPath(*PurePosixPath(path).parts[1:])) for path in fixture.source_files] if sandbox else []
    derived = [f"{name} -> {name[:-4]}.db" for name in names if name.endswith(".sql")]
    return SnapshotManifest(fixture_id, fixture.environment.value, FIXTURES_VERSION, fixture_id, files, total,
                            fixture.sha256, root, tuple(derived)).as_dict()


def verify_snapshot(manifest: SnapshotManifest, fixtures: FixtureIndex) -> list[Problem]:
    """Every rule a snapshot manifest must satisfy against the committed fixture index (hashes recomputed)."""
    where = f"snapshots/{manifest.snapshot_id}"
    if manifest.fixtures != FIXTURES_VERSION:
        return [Problem(None, f"{where}/fixtures", "unsupported_version", f"snapshots name only {FIXTURES_VERSION}")]
    fixture = fixtures.fixtures.get(manifest.fixture_id)
    if fixture is None:
        return [Problem(None, f"{where}/fixture_id", "snapshot_unknown", "the fixture is not in the committed index")]
    problems: list[Problem] = []
    if fixture.environment.value != manifest.environment:
        problems.append(Problem(None, f"{where}/environment", "invalid_value", "the environment differs from the fixture's"))
    if sorted(manifest.files) != sorted(fixture.source_files):
        problems.append(Problem(None, f"{where}/files", "snapshot_hash_mismatch", "the file list differs from the fixture"))
        return problems
    total = 0
    for relative, digest in manifest.files.items():
        if relative.startswith(GROUND_TRUTH_PREFIXES):
            problems.append(Problem(None, f"{where}/files", "ground_truth_visible", "a checker file is in a snapshot"))
        data = fixtures._bytes(relative)  # noqa: SLF001 - bytes the index read once, bounded by its limits
        total += len(data)
        if _sha256(data) != digest:
            problems.append(Problem(None, f"{where}/files", "snapshot_hash_mismatch", "a file's bytes differ from its hash"))
    if total != manifest.bytes:
        problems.append(Problem(None, f"{where}/bytes", "snapshot_hash_mismatch", "the byte count differs from the files"))
    if total > fixtures.max_fixture_bytes:
        problems.append(Problem(None, f"{where}/bytes", "oversized_fixture", "the snapshot exceeds the fixture byte limit"))
    if canonical_hash(dict(manifest.files)) != manifest.sha256 or manifest.sha256 != fixture.sha256:
        problems.append(Problem(None, f"{where}/sha256", "snapshot_hash_mismatch", "the snapshot hash differs"))
    if fixture.environment is Environment.SANDBOX:
        root = manifest.agent_visible
        if not isinstance(root, str) or "/" in root or not all(path.startswith(f"{root}/") for path in manifest.files):
            problems.append(Problem(None, f"{where}/agent_visible", "invalid_value",
                                    "a sandbox snapshot's files all live under its agent-visible root"))
    elif manifest.agent_visible is not None:
        problems.append(Problem(None, f"{where}/agent_visible", "invalid_value",
                                "a store snapshot is reached only through tools (agent_visible is null)"))
    expected = snapshot_document(fixtures, manifest.fixture_id)["derived"]
    if list(manifest.derived) != expected:
        problems.append(Problem(None, f"{where}/derived", "invalid_value", "derived inputs differ from the fixture's"))
    return problems


# State snapshots


@dataclass(frozen=True)
class StateSnapshot:
    """An immutable, hash-checked state (see the module docstring)."""

    environment: str
    kind: str
    payload: str  # canonical JSON
    sha256: str
    blobs: Mapping[str, bytes] = field(default_factory=lambda: MappingProxyType({}), compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in STATE_KINDS:
            raise ValueError(f"state kind must be one of {STATE_KINDS}")
        Environment(self.environment)
        object.__setattr__(self, "blobs", MappingProxyType(dict(self.blobs)))

    @staticmethod
    def _encode(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_store(cls, store: Store) -> StateSnapshot:
        value = store.to_dict()
        snapshot = cls(Environment.STORE.value, "store", cls._encode(value), store.snapshot_sha256())
        snapshot.verify()
        return snapshot

    @classmethod
    def from_workspace(cls, files: Mapping[str, bytes]) -> StateSnapshot:
        for name in files:
            if not safe_relative(name):
                raise SnapshotError("files", "a workspace path is not a safe relative path")
        value = {"files": {name: _sha256(data) for name, data in sorted(files.items())}}
        return cls(Environment.SANDBOX.value, "workspace", cls._encode(value), canonical_hash(value), dict(files))

    @classmethod
    def from_sandbox_evidence(cls, evidence: Mapping[str, Any]) -> StateSnapshot:
        value = copy.deepcopy(dict(evidence))
        return cls(Environment.SANDBOX.value, "sandbox_evidence", cls._encode(value), canonical_hash(value))

    def value(self) -> Any:
        """A deep copy of the payload: mutating it never changes the snapshot."""
        return json.loads(self.payload)

    def verify(self) -> None:
        """Recompute the hash (and the blob hashes of a workspace); raise ``SnapshotError`` on any difference."""
        try:
            value = json.loads(self.payload)
        except ValueError:
            raise SnapshotError("payload", "the state payload is not JSON") from None
        if canonical_hash(value) != self.sha256:
            raise SnapshotError("sha256", "the state payload does not match its hash")
        if self.kind == "workspace":
            if {name: _sha256(data) for name, data in sorted(self.blobs.items())} != value.get("files"):
                raise SnapshotError("files", "the workspace bytes do not match their hashes")

    def store(self) -> Store:
        """A fresh ``Store`` rebuilt from this snapshot (store kind only; hash-checked first)."""
        if self.kind != "store":
            raise SnapshotError("kind", "only a store snapshot rebuilds a store")
        self.verify()
        store = Store.from_dict(self.value())
        if store.snapshot_sha256() != self.sha256:
            raise SnapshotError("sha256", "the rebuilt store does not match the snapshot")
        return store

    def as_ref(self) -> str:
        return f"sha256:{self.sha256}"


def workspace_evidence(task: WaypointTask, files: Mapping[str, bytes]) -> dict[str, Any]:
    """Waypoint's read-only ``out/`` evidence for an *untouched* workspace, read on the host (module docstring)."""
    with tempfile.TemporaryDirectory(prefix="plumbline-untouched-") as directory:
        root = Path(directory)
        for name, data in files.items():
            if not safe_relative(name):
                raise SnapshotError("files", "a workspace path is not a safe relative path")
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        problems, captured = score_sandbox_files(task, root / "out")
    return {"version": 1, "task_id": task.task_id, "episode_id": None, "problems": problems, **captured, "checks": {},
            "invalidating_observation_seen": None, "capture": "host_read_only_untouched_workspace"}


class SnapshotFactory:
    """Fresh, hash-checked copies of a suite's snapshots: one new store or workspace per episode."""

    def __init__(self, snapshots: Mapping[str, SnapshotManifest], fixtures: FixtureIndex) -> None:
        self.snapshots = dict(snapshots)
        self.fixtures = fixtures

    def _manifest(self, snapshot_id: str, snapshot_sha256: str | None) -> SnapshotManifest:
        manifest = self.snapshots.get(snapshot_id)
        if manifest is None:
            raise SnapshotError("init_state.fixture_id", f"no snapshot named {snapshot_id!r}")
        if snapshot_sha256 is not None and manifest.sha256 != snapshot_sha256:
            raise SnapshotError("init_state.snapshot_sha256", "the task names a different snapshot hash")
        problems = verify_snapshot(manifest, self.fixtures)
        if problems:
            raise SnapshotError(problems[0].field, problems[0].message)
        return manifest

    def fresh_store(self, snapshot_id: str, snapshot_sha256: str | None = None) -> Store:
        manifest = self._manifest(snapshot_id, snapshot_sha256)
        if manifest.environment != Environment.STORE.value:
            raise SnapshotError("environment", f"{snapshot_id} is not a store snapshot")
        return self.fixtures.store(manifest.fixture_id)

    def fresh_workspace(self, snapshot_id: str, snapshot_sha256: str | None = None) -> dict[str, bytes]:
        manifest = self._manifest(snapshot_id, snapshot_sha256)
        if manifest.environment != Environment.SANDBOX.value:
            raise SnapshotError("environment", f"{snapshot_id} is not a sandbox snapshot")
        return self.fixtures.workspace_files(manifest.fixture_id)

    def initial_state(self, snapshot_id: str, snapshot_sha256: str | None = None) -> StateSnapshot:
        manifest = self._manifest(snapshot_id, snapshot_sha256)
        if manifest.environment == Environment.STORE.value:
            return StateSnapshot.from_store(self.fixtures.store(manifest.fixture_id))
        return StateSnapshot.from_workspace(self.fixtures.workspace_files(manifest.fixture_id))


__all__ = [
    "GROUND_TRUTH_PREFIXES",
    "SNAPSHOT_SCHEMA",
    "SNAPSHOT_VERSION",
    "SnapshotError",
    "SnapshotFactory",
    "SnapshotManifest",
    "StateSnapshot",
    "snapshot_document",
    "verify_snapshot",
    "workspace_evidence",
]
