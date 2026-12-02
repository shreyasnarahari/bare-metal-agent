"""Run-owned, content-addressed output artifacts and read-only replay views.

A node's full output never goes into ``run.jsonl``: the journal carries its
hash, size, trust, and bounded provenance, and the value lives here, under the
run directory::

    <run_dir>/artifacts/<sha256[:2]>/<sha256>.json

Each file is the canonical JSON of ``{"version", "kind", "redacted", "value"}``
and its name is the sha256 of exactly those bytes, so a handle names one
immutable value. ``put`` redacts every known secret string (the run's secrets
and the ``HF_TOKEN``/``LOCAL_KEY`` environment values) the same way child
journals are redacted and records that it did; a redacted artifact can never
replay exactly, so ``get(..., for_replay=True)`` refuses it, like Steadyhand
refuses a redacted journal. Values must be plain finite JSON within
``max_bytes``.

``get`` checks the file's size and sha256 against the handle and the envelope's
kind before returning a fresh copy; a missing or corrupt artifact is an
``ArtifactError`` naming the handle and the field, raised before any caller
acts on the value. ``ArtifactView`` is the read-only form replay uses: it never
creates a directory or writes a byte.

Writes are atomic (a temporary file in the same directory, fsynced, then
renamed) and idempotent: putting the same value twice returns the same handle
and leaves one file. Generated artifacts live under the run directory, which is
never committed to Git.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from steadyhand.journal import ENVIRONMENT_SECRETS
from toolsmith.json_utils import StrictJSONError, strict_json_loads

ARTIFACT_VERSION = 1
ARTIFACT_KINDS = ("node_output", "instance_output", "dependency", "solver_inputs", "execution_evidence")
DEFAULT_MAX_ARTIFACT_BYTES = 8 * 1024 * 1024
REDACTED = "[redacted]"
ARTIFACT_DIR = "artifacts"
_HEX = frozenset("0123456789abcdef")


class ArtifactError(RuntimeError):
    """An artifact is missing, corrupt, oversized, redacted where replay needs it exact, or not plain JSON."""

    def __init__(self, message: str, *, sha256: str | None = None, field: str | None = None) -> None:
        where = ", ".join(part for part in (f"artifact {sha256[:16]}" if sha256 else "", f"field {field!r}" if field else "")
                          if part)
        super().__init__(f"{message} ({where})" if where else message)
        self.sha256 = sha256
        self.field = field


def _is_hash(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


@dataclass(frozen=True)
class ArtifactHandle:
    """The identity of one stored value: its file's sha256 and byte size, and the artifact kind."""

    sha256: str
    bytes: int
    kind: str

    def __post_init__(self) -> None:
        if not _is_hash(self.sha256):
            raise ArtifactError("an artifact handle names a sha256 hex digest", field="sha256")
        if not isinstance(self.bytes, int) or isinstance(self.bytes, bool) or self.bytes < 1:
            raise ArtifactError("an artifact handle has a positive byte size", sha256=self.sha256, field="bytes")
        if self.kind not in ARTIFACT_KINDS:
            raise ArtifactError(f"unknown artifact kind {self.kind!r}", sha256=self.sha256, field="kind")

    @property
    def ref(self) -> str:
        """The handle as a short, model-visible reference (``artifact:<sha256>``)."""
        return f"artifact:{self.sha256}"

    def relative_path(self) -> str:
        return f"{ARTIFACT_DIR}/{self.sha256[:2]}/{self.sha256}.json"

    def as_dict(self) -> dict[str, Any]:
        return {"sha256": self.sha256, "bytes": self.bytes, "kind": self.kind}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ArtifactHandle:
        if not isinstance(value, Mapping) or set(value) != {"sha256", "bytes", "kind"}:
            raise ArtifactError("an artifact handle has exactly sha256, bytes, and kind", field="handle")
        return cls(value["sha256"], value["bytes"], value["kind"])


def check_plain_json(value: Any, *, path: str = "") -> None:
    """Plain, finite JSON: dicts with string keys, lists, strings, finite numbers, booleans, and null."""
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ArtifactError("an artifact value holds a non-finite number", field=path or "/")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            check_plain_json(item, path=f"{path}/{index}")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArtifactError("an artifact object has a non-string key", field=path or "/")
            check_plain_json(item, path=f"{path}/{key}")
        return
    raise ArtifactError(f"an artifact value holds a {type(value).__name__}", field=path or "/")


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def value_sha256(value: Any) -> str:
    """The sha256 of a value's canonical JSON (what refs and records name; never the value itself)."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def value_bytes(value: Any) -> int:
    return len(canonical_bytes(value))


def _redact(value: Any, secrets: tuple[str, ...]) -> tuple[Any, bool]:
    if isinstance(value, str):
        redacted = value
        for secret in secrets:
            redacted = redacted.replace(secret, REDACTED)
        return redacted, redacted != value
    if isinstance(value, list):
        items = [_redact(item, secrets) for item in value]
        return [item for item, _ in items], any(changed for _, changed in items)
    if isinstance(value, Mapping):
        pairs = {key: _redact(item, secrets) for key, item in value.items()}
        return {key: item for key, (item, _) in pairs.items()}, any(changed for _, changed in pairs.values())
    return value, False


class ArtifactView:
    """Read-only access to a run's artifacts (replay and reports): verifies every read, never writes."""

    def __init__(self, run_dir: str | Path, *, max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES) -> None:
        self.run_dir = Path(run_dir)
        self.max_bytes = max_bytes

    def path(self, handle: ArtifactHandle) -> Path:
        return self.run_dir / handle.relative_path()

    def exists(self, handle: ArtifactHandle) -> bool:
        return self.path(handle).is_file()

    @staticmethod
    def handle_for(value: Any, *, kind: str) -> ArtifactHandle:
        """The handle an unredacted ``value`` is stored under (computed, never written): replay checks it exists."""
        check_plain_json(value)
        data = canonical_bytes({"version": ARTIFACT_VERSION, "kind": kind, "redacted": False, "value": value})
        return ArtifactHandle(hashlib.sha256(data).hexdigest(), len(data), kind)

    def verify(self, handle: ArtifactHandle) -> None:
        self.get(handle)

    def get(self, handle: ArtifactHandle, *, for_replay: bool = False) -> Any:
        """The stored value (a fresh copy) after checking size, hash, version, and kind."""
        path = self.path(handle)
        if not path.is_file():
            raise ArtifactError("the artifact is missing", sha256=handle.sha256, field="path")
        data = path.read_bytes()
        if len(data) != handle.bytes:
            raise ArtifactError("the artifact's size differs from its handle", sha256=handle.sha256, field="bytes")
        if hashlib.sha256(data).hexdigest() != handle.sha256:
            raise ArtifactError("the artifact's bytes do not match its hash", sha256=handle.sha256, field="sha256")
        try:
            envelope = strict_json_loads(data.decode("utf-8"))
        except (StrictJSONError, UnicodeDecodeError):
            raise ArtifactError("the artifact is not strict JSON", sha256=handle.sha256, field="value") from None
        if not isinstance(envelope, dict) or set(envelope) != {"version", "kind", "redacted", "value"}:
            raise ArtifactError("the artifact envelope is malformed", sha256=handle.sha256, field="envelope")
        if envelope["version"] != ARTIFACT_VERSION or envelope["kind"] != handle.kind:
            raise ArtifactError("the artifact's version or kind differs", sha256=handle.sha256, field="kind")
        if envelope["redacted"] and for_replay:
            raise ArtifactError("the artifact was redacted, so it cannot replay exactly", sha256=handle.sha256,
                                field="redacted")
        return copy.deepcopy(envelope["value"])

    def redacted(self, handle: ArtifactHandle) -> bool:
        self.get(handle)
        return bool(strict_json_loads(self.path(handle).read_text(encoding="utf-8"))["redacted"])


class ArtifactStore(ArtifactView):
    """Writes run-owned artifacts atomically (see the module docstring). One per run directory; thread-safe."""

    def __init__(self, run_dir: str | Path, *, secrets: Iterable[str] = (),
                 max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES) -> None:
        super().__init__(run_dir, max_bytes=max_bytes)
        environment = [os.environ.get(name, "") for name in ENVIRONMENT_SECRETS]
        self._secrets = tuple(sorted({secret for secret in (*secrets, *environment) if secret}, key=len, reverse=True))

    def put(self, value: Any, *, kind: str) -> ArtifactHandle:
        if kind not in ARTIFACT_KINDS:
            raise ArtifactError(f"unknown artifact kind {kind!r}", field="kind")
        check_plain_json(value)
        stored, redacted = _redact(value, self._secrets)
        data = canonical_bytes({"version": ARTIFACT_VERSION, "kind": kind, "redacted": redacted, "value": stored})
        if len(data) > self.max_bytes:
            raise ArtifactError(f"the artifact is larger than {self.max_bytes} bytes", field="bytes")
        handle = ArtifactHandle(hashlib.sha256(data).hexdigest(), len(data), kind)
        path = self.path(handle)
        if path.is_file() and path.read_bytes() == data:
            return handle
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{id(data)}.tmp")
        with temporary.open("wb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
        return handle


__all__ = [
    "ARTIFACT_KINDS",
    "ARTIFACT_VERSION",
    "ArtifactError",
    "ArtifactHandle",
    "ArtifactStore",
    "ArtifactView",
    "DEFAULT_MAX_ARTIFACT_BYTES",
    "REDACTED",
    "canonical_bytes",
    "check_plain_json",
    "value_bytes",
    "value_sha256",
]
