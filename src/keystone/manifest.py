"""``KEYSTONE_MANIFEST_VERSION = 1``: the run manifest every Keystone run pins, and first-difference diagnostics.

A run manifest pins the code version, configuration hash and profile, targets/suite/snapshot/lock hashes, the model,
artifact, tokenizer, template and engine identities, the registry and policy hashes, the runtime and frozen shape,
the evidence class, the approval mode and the ordered unit ids. It contains no secret value and no machine path.
``open_manifest`` writes it once (atomically) or, when one exists, compares the stored manifest with the current one
and raises ``ManifestMismatch`` naming the first differing field (a JSON Pointer), so a changed configuration,
suite, model or unit list is never silently resumed.
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from . import PHASE, __version__
from .config import escape
from .types import KeystoneError

KEYSTONE_MANIFEST_VERSION = 1
MANIFEST_FILE = "manifest.json"


class ManifestMismatch(KeystoneError):
    """A stored manifest differs from the current run's (``pointer`` is the first differing field)."""


def first_difference(left: Any, right: Any, path: str = "") -> str | None:
    """The JSON Pointer of the first difference (keys in sorted order, lists by index), or ``None``."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}/{escape(key)}"
            found = first_difference(left[key], right[key], f"{path}/{escape(key)}")
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        for index, (a, b) in enumerate(zip(left, right)):
            found = first_difference(a, b, f"{path}/{index}")
            if found is not None:
                return found
        return None if len(left) == len(right) else f"{path}/{min(len(left), len(right))}"
    return None if left == right else (path or "/")


def build_manifest(graph: Any, *, run_id: str, suite: Any, unit_ids: Sequence[str], targets_sha256: str,
                   lock_sha256: str, evidence_class: str, approval_mode: str, split: str,
                   extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    runtime = graph.runtime.identity()
    return {
        "version": KEYSTONE_MANIFEST_VERSION,
        "run_id": run_id,
        "code": {"keystone": __version__, "phase": PHASE},
        "config_sha256": graph.config.config_hash,
        "profile": graph.config.profile,
        "targets_sha256": targets_sha256,
        "suite": suite.identity(),
        "snapshots": {name: snapshot.sha256 for name, snapshot in sorted(suite.snapshots.items())},
        "lock_sha256": lock_sha256,
        "model": dict(graph.model),
        "registry": dict(graph.steadyhand["registry"]),
        "policy": graph.policies.identity(),
        "pipeline": graph.pipeline.as_dict(),
        "knowledge_base": graph.knowledge_base.corpus_identity(),
        "embedding": {"configured": graph.tidemark["embedding"], "active": graph.tidemark["active_embedding"],
                      "status": graph.tidemark["embedding_status"]},
        "runtime": {"stage": runtime["stage"], "frozen_sha256": runtime["frozen_sha256"],
                    "scheduler": runtime["switchboard"]},
        "evidence_class": evidence_class,
        "approval_mode": approval_mode,
        "split": split,
        "units": list(unit_ids),
        "extra": dict(extra or {}),
    }


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return canonical_hash(dict(manifest))


def atomic_write_json(path: str | Path, value: Any) -> Path:
    """Temporary file, fsync, rename, fsync the directory: readers never see half a file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        descriptor = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def open_manifest(run_dir: str | Path, manifest: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """``(manifest, created)``; an existing manifest must equal ``manifest`` exactly."""
    path = Path(run_dir) / MANIFEST_FILE
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        difference = first_difference(stored, dict(manifest))
        if difference is not None:
            raise ManifestMismatch("the stored run manifest differs from this run", pointer=difference,
                                   code="manifest_mismatch")
        return stored, False
    atomic_write_json(path, dict(manifest))
    return dict(manifest), True


def load_manifest(run_dir: str | Path) -> dict[str, Any]:
    path = Path(run_dir) / MANIFEST_FILE
    if not path.is_file():
        raise ManifestMismatch("the run has no manifest", pointer=MANIFEST_FILE, code="missing_manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("version") != KEYSTONE_MANIFEST_VERSION:
        raise ManifestMismatch("unknown manifest version", pointer="/version", code="manifest_version")
    return manifest


__all__ = [
    "KEYSTONE_MANIFEST_VERSION",
    "MANIFEST_FILE",
    "ManifestMismatch",
    "atomic_write_json",
    "build_manifest",
    "first_difference",
    "load_manifest",
    "manifest_sha256",
    "open_manifest",
]
