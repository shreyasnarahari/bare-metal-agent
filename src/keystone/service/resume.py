from __future__ import annotations

import asyncio
import copy
import inspect
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence

from ..bundle.copy import BundleCopier, sha256_file
from ..bundle.manifest import canonical_json, safe_relative_path
from ..types import KeystoneError, stable_identity
from .store import TaskStore, TaskStoreError

MIRROR_MANIFEST_VERSION = 1


class ResumeError(KeystoneError):
    pass


class ResumeManager:
    def __init__(self, store: TaskStore) -> None:
        self.store = store

    async def recover(
        self,
        reconciler: Callable[[Mapping[str, Any]], Awaitable[Mapping[str, Any] | None] | Mapping[str, Any] | None],
    ) -> list[dict[str, Any]]:
        outcomes: list[dict[str, Any]] = []
        for task in self.store.recoverable_tasks():
            tenant_id, task_id = task["tenant_id"], task["task_id"]
            unresolved = False
            for effect in self.store.pending_effects(tenant_id, task_id):
                try:
                    receipt = reconciler(effect)
                    if inspect.isawaitable(receipt):
                        receipt = await receipt
                except Exception:
                    receipt = None
                if receipt is None:
                    unresolved = True
                    continue
                try:
                    self.store.record_effect_receipt(
                        tenant_id,
                        task_id,
                        effect["step_id"],
                        effect["tool"],
                        effect["arguments_sha256"],
                        receipt,
                    )
                except TaskStoreError:
                    unresolved = True
            target = "unknown_effects" if unresolved else "accepted"
            self.store.transition(
                tenant_id,
                task_id,
                target,
                reason="effect_reconciliation_failed" if unresolved else "recorded_prefix_recovered",
                now=None,
            )
            outcomes.append({"task_id": task_id, "tenant_id": tenant_id, "state": target})
        return outcomes


class RecordedFirst:
    def __init__(self, records: Sequence[Mapping[str, Any]]) -> None:
        self.records = [dict(record) for record in records]
        self.position = 0
        for index, record in enumerate(self.records):
            if set(record) != {"kind", "request", "response"}:
                raise ResumeError("recorded prefix rows have exactly kind, request and response", pointer=str(index))

    def call(
        self,
        kind: str,
        request: Mapping[str, Any],
        live: Callable[[], Mapping[str, Any]] | None = None,
        *,
        replay: bool = False,
    ) -> Mapping[str, Any]:
        if self.position < len(self.records):
            record = self.records[self.position]
            if record["kind"] != kind or stable_identity(record["request"]) != stable_identity(request):
                raise ResumeError(
                    "recorded prefix differs at the next request",
                    pointer=f"/records/{self.position}/request",
                    code="recorded_prefix_mismatch",
                )
            self.position += 1
            return copy.deepcopy(record["response"])
        if replay or live is None:
            raise ResumeError("ordinary replay forbids a live call", code="replay_effect_refused")
        return live()

    def finish(self) -> None:
        if self.position != len(self.records):
            raise ResumeError("not all recorded prefix records were consumed", code="recorded_prefix_incomplete")


class VerifiedMirror:
    def __init__(self, mirror_root: str | Path, *, copier: BundleCopier | None = None, io_threads: int = 2) -> None:
        if not 1 <= io_threads <= 4:
            raise ValueError("mirror I/O threads must be in [1, 4]")
        self.mirror_root = Path(mirror_root)
        self.copier = copier or BundleCopier()
        self._pool = ThreadPoolExecutor(max_workers=io_threads, thread_name_prefix="keystone-mirror")

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=False)

    def submit(self, files: Mapping[str, Path]) -> asyncio.Future:
        loop = asyncio.get_running_loop()
        return loop.run_in_executor(self._pool, self.mirror, files)

    def mirror(self, files: Mapping[str, Path | str]) -> dict[str, Any]:
        if not files or len(files) > 4096:
            raise ResumeError("a mirror set must contain 1..4096 objects", code="invalid_mirror_set")
        rows: list[dict[str, Any]] = []
        self.mirror_root.mkdir(parents=True, exist_ok=True)
        for name, source in sorted(files.items()):
            relative = safe_relative_path(name)
            source_path = Path(source)
            size = source_path.stat().st_size
            digest = sha256_file(source_path)
            object_name = f"objects/{digest}/{relative}"
            destination = self.mirror_root / object_name
            receipt = self.copier.copy(source_path, destination, expected_size=size, expected_sha256=digest)
            if sha256_file(destination) != digest:
                raise ResumeError("mirror object verification failed", pointer=relative)
            rows.append({"path": relative, "size": receipt.size, "sha256": receipt.sha256, "object": object_name})
        manifest = {"version": MIRROR_MANIFEST_VERSION, "files": rows}
        self._atomic(self.mirror_root / "MIRROR_MANIFEST.json", canonical_json(manifest))
        return {
            "status": "durable",
            "manifest": "MIRROR_MANIFEST.json",
            "manifest_sha256": sha256_file(self.mirror_root / "MIRROR_MANIFEST.json"),
            "objects": len(rows),
        }

    def restore(self, destination: str | Path) -> Path:
        import json

        target = Path(destination)
        if target.exists():
            raise ResumeError("restore target must be a new directory", code="restore_exists")
        try:
            manifest = json.loads((self.mirror_root / "MIRROR_MANIFEST.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ResumeError("mirror manifest is missing or invalid", code="restore_invalid") from exc
        if not isinstance(manifest, dict) or set(manifest) != {"version", "files"} or manifest["version"] != MIRROR_MANIFEST_VERSION:
            raise ResumeError("unknown mirror manifest", code="restore_invalid")
        rows = manifest["files"]
        if not isinstance(rows, list) or not rows:
            raise ResumeError("mirror has no objects", code="restore_invalid")
        target.mkdir(parents=True)
        try:
            expected: set[str] = set()
            for row in rows:
                if not isinstance(row, dict) or set(row) != {"path", "size", "sha256", "object"}:
                    raise ResumeError("invalid mirror object row", code="restore_invalid")
                relative = safe_relative_path(row["path"])
                if relative in expected:
                    raise ResumeError("duplicate mirror object", pointer=relative)
                expected.add(relative)
                object_name = safe_relative_path(row["object"])
                if object_name != f"objects/{row['sha256']}/{relative}":
                    raise ResumeError("mirror object is not content addressed", pointer=relative)
                source = self.mirror_root / object_name
                self.copier.copy(source, target / relative, expected_size=row["size"], expected_sha256=row["sha256"])
            actual = {
                str(path.relative_to(target).as_posix())
                for path in target.rglob("*")
                if path.is_file()
            }
            if actual != expected:
                raise ResumeError("restored object set is incomplete or has extras", code="restore_invalid")
        except BaseException:
            import shutil

            shutil.rmtree(target, ignore_errors=True)
            raise
        return target

    @staticmethod
    def _atomic(path: Path, content: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as output:
                output.write(content)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


__all__ = ["MIRROR_MANIFEST_VERSION", "RecordedFirst", "ResumeError", "ResumeManager", "VerifiedMirror"]
