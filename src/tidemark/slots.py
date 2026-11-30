"""Optional llama.cpp slot save/restore: a performance shortcut behind a probe, never the source of truth.

Logical state (journal, context, memory, blobs) is what a session resumes
from. A saved slot can only skip a cold prefill, and only when everything it
was computed from is unchanged. So:

- ``probe_slot_capabilities`` checks the **running, pinned** server: the
  ``--slot-save-path`` and ``--cache-reuse`` flags in its ``--help``, whether
  ``GET /slots`` answers, and whether a probe save and restore round-trip (on a
  slot first filled by a one-token completion, so an empty slot is not
  mistaken for an unsupported build). The
  save path must be local disk (a Drive FUSE path is refused). Anything less
  is ``slot_resume_unavailable`` with the reason; nothing pretends to work.
- ``SlotSnapshots.save`` saves the episode's slot under a deterministic name
  at a safe boundary, checks the file is complete (size reported by the
  server, non-empty), hashes it, writes a manifest with the slot's
  ``SlotFingerprint`` (GGUF digest, build, per-slot context, KV types, flash
  attention, template and tokenizer identity, and the prompt the slot holds:
  episode, epoch, prompt hash, token count), and copies file then manifest to
  Drive off the critical path.
- ``SlotSnapshots.restore`` restores only into a server whose fingerprint
  matches field for field, after re-checking the file's size and hash
  (copying it back from Drive into the local save path if needed). A mismatch
  or a partial file discards the snapshot (``status="discarded"``): the
  session continues from logical state with a measured cold prefill.
- A restore is not a cache hit. ``measure_restore`` compares the next
  prompt's evaluated-token count with a cold-resume control; only a measured
  saving counts as a warm resume.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from toolsmith.artifacts import copy_file_atomic

from .memory_types import canonical_sha256, utc_now

SLOT_SNAPSHOT_VERSION = 1
SLOT_MANIFEST_KIND = "tidemark-slot-snapshot"
UNAVAILABLE = "slot_resume_unavailable"
DRIVE_ROOTS = ("/content/drive",)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def parse_help(help_text: str) -> dict[str, bool]:
    """Which slot and cache flags a llama-server ``--help`` lists."""
    return {
        "slot_save_path": "--slot-save-path" in help_text,
        "cache_reuse": "--cache-reuse" in help_text,
        "no_slots": "--no-slots" in help_text,
        "cache_type_k": "--cache-type-k" in help_text or "-ctk" in help_text,
    }


@dataclass(frozen=True)
class SlotCapabilities:
    build: str | None
    flags: dict[str, bool]
    slot_save_path: str | None
    slots_endpoint: bool | None
    save_restore: bool | None
    reason: str | None
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def supported(self) -> bool:
        return self.reason is None and bool(self.save_restore)

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "supported": self.supported}


def _under_drive(path: str, roots: Sequence[str]) -> bool:
    resolved = os.path.abspath(path)
    return any(resolved == root or resolved.startswith(root.rstrip("/") + "/") for root in roots)


def probe_slot_capabilities(client: Any, help_text: str, *, build: str | None, slot_save_path: str | Path | None,
                            probe_slot: int = 0, drive_roots: Sequence[str] = DRIVE_ROOTS) -> SlotCapabilities:
    """Probe the running server (see the module docstring). Never raises for an unsupported build."""
    flags = parse_help(help_text)
    path = str(slot_save_path) if slot_save_path is not None else None

    def result(reason: str | None, endpoint: bool | None = None, save_restore: bool | None = None,
               **detail: Any) -> SlotCapabilities:
        return SlotCapabilities(build, flags, path, endpoint, save_restore, reason, detail)

    if not flags["slot_save_path"]:
        return result(f"{UNAVAILABLE}:no_slot_save_path_flag")
    if path is None:
        return result(f"{UNAVAILABLE}:server_started_without_slot_save_path")
    if _under_drive(path, drive_roots):
        return result(f"{UNAVAILABLE}:slot_save_path_on_drive")
    try:
        slots = client.slots()
        endpoint = True
    except Exception as exc:
        return result(f"{UNAVAILABLE}:slots_endpoint", False, None, error=f"{type(exc).__name__}: {exc}"[:200])
    # Fill the probe slot first (a one-token completion), so an empty-slot save or restore is not mistaken for an
    # unsupported build. The completion stops at its token limit; any error here is left for the save to report.
    primed = False
    complete = getattr(client, "complete", None)
    if complete is not None:
        try:
            complete("Say OK.", max_tokens=1, temperature=0.0, seed=0, id_slot=probe_slot)
            primed = True
        except Exception as exc:
            primed = type(exc).__name__ == "CompletionTruncatedError"
    name = f"tidemark-probe-{uuid.uuid4().hex[:8]}.bin"
    try:
        saved = client.slot_action(probe_slot, "save", name)
        restored = client.slot_action(probe_slot, "restore", name)
    except Exception as exc:
        return result(f"{UNAVAILABLE}:save_restore", endpoint, False, slots=len(slots), primed=primed,
                      error=f"{type(exc).__name__}: {exc}"[:200])
    finally:
        (Path(path) / name).unlink(missing_ok=True)
    ok = isinstance(saved, dict) and isinstance(restored, dict) and "n_saved" in saved and "n_restored" in restored
    return result(None if ok else f"{UNAVAILABLE}:unexpected_save_restore_response", endpoint, ok, slots=len(slots),
                  primed=primed, save_keys=sorted(saved) if isinstance(saved, dict) else None,
                  restore_keys=sorted(restored) if isinstance(restored, dict) else None)


@dataclass(frozen=True)
class SlotFingerprint:
    """Everything a slot's KV cache depends on. A restore needs every field equal."""

    model_sha256: str
    build: str
    slot_context: int
    cache_type_k: str
    cache_type_v: str
    flash_attn: bool
    template_sha256: str | None
    tokenizer_sha256: str
    episode_id: str
    epoch: int
    prompt_sha256: str
    prompt_tokens: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        return canonical_sha256(self.as_dict())

    def mismatch(self, other: SlotFingerprint) -> str | None:
        for item in fields(self):
            if getattr(self, item.name) != getattr(other, item.name):
                return item.name
        return None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


class SlotSnapshots:
    """Save, mirror, validate, restore, and prune slot snapshots for one server (see the module docstring)."""

    def __init__(self, client: Any, capabilities: SlotCapabilities, *, drive_dir: str | Path | None = None,
                 copy: Callable[[Path, Path], Any] = copy_file_atomic, clock: Callable[[], str] = utc_now) -> None:
        self.client = client
        self.capabilities = capabilities
        self.local_dir = Path(capabilities.slot_save_path) if capabilities.slot_save_path else None
        self.drive_dir = Path(drive_dir) if drive_dir is not None else None
        self._copy = copy
        self.clock = clock
        self.failures: list[str] = []

    def name_for(self, fingerprint: SlotFingerprint, seq: int) -> str:
        return f"{fingerprint.episode_id}-s{seq:08d}-{fingerprint.sha256()[:12]}.bin"

    def save(self, slot_id: int, fingerprint: SlotFingerprint, *, seq: int) -> dict[str, Any]:
        if not self.capabilities.supported or self.local_dir is None:
            return {"status": UNAVAILABLE, "reason": self.capabilities.reason}
        name = self.name_for(fingerprint, seq)
        started = time.perf_counter()
        try:
            response = self.client.slot_action(slot_id, "save", name)
        except Exception as exc:
            return {"status": "save_failed", "reason": f"{type(exc).__name__}: {exc}"[:200]}
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        path = self.local_dir / name
        size = path.stat().st_size if path.is_file() else 0
        written = response.get("n_written") if isinstance(response, dict) else None
        if size == 0 or (isinstance(written, int) and written != size):
            path.unlink(missing_ok=True)
            return {"status": "save_failed", "reason": f"incomplete slot file ({size} bytes, server wrote {written})"}
        manifest = {
            "kind": SLOT_MANIFEST_KIND, "version": SLOT_SNAPSHOT_VERSION, "name": name, "slot_id": slot_id, "seq": seq,
            "fingerprint": fingerprint.as_dict(), "fingerprint_sha256": fingerprint.sha256(), "bytes": size,
            "sha256": sha256_file(path), "n_saved": response.get("n_saved"), "save_ms": round(elapsed_ms, 3),
            "created_at": self.clock(),
        }
        manifest_path = path.with_suffix(".json")
        _write_json(manifest_path, manifest)
        if self.drive_dir is not None:
            try:
                self._copy(path, self.drive_dir / name)
                self._copy(manifest_path, self.drive_dir / manifest_path.name)
            except Exception as exc:  # durability lag, not a failure of the session
                self.failures.append(f"mirror {name}: {exc}")
        return {"status": "saved", **manifest, "manifest_path": str(manifest_path)}

    def restore(self, slot_id: int, fingerprint: SlotFingerprint, manifest_path: str | Path) -> dict[str, Any]:
        """Restore a compatible snapshot, or discard it with the reason (never a fake restored flag)."""
        if not self.capabilities.supported or self.local_dir is None:
            return {"status": UNAVAILABLE, "reason": self.capabilities.reason, "cache_restored": False}
        try:
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return {"status": "discarded", "reason": f"manifest: {exc}"[:200], "cache_restored": False}
        if manifest.get("kind") != SLOT_MANIFEST_KIND or manifest.get("version") != SLOT_SNAPSHOT_VERSION:
            return {"status": "discarded", "reason": "not a slot snapshot manifest", "cache_restored": False}
        recorded = SlotFingerprint(**manifest["fingerprint"])
        mismatch = recorded.mismatch(fingerprint)
        if mismatch is not None:
            return {"status": "discarded", "reason": f"fingerprint_mismatch:{mismatch}", "cache_restored": False}
        name = manifest["name"]
        if not _NAME.fullmatch(name):
            return {"status": "discarded", "reason": "bad snapshot name", "cache_restored": False}
        path = self.local_dir / name
        if not path.is_file() and self.drive_dir is not None and (self.drive_dir / name).is_file():
            self._copy(self.drive_dir / name, path)  # back onto local disk; the server never reads Drive
        if not path.is_file() or path.stat().st_size != manifest["bytes"] or sha256_file(path) != manifest["sha256"]:
            return {"status": "discarded", "reason": "partial_or_altered_file", "cache_restored": False}
        started = time.perf_counter()
        try:
            response = self.client.slot_action(slot_id, "restore", name)
        except Exception as exc:
            return {"status": "discarded", "reason": f"restore failed: {type(exc).__name__}: {exc}"[:200],
                    "cache_restored": False}
        restored = response.get("n_restored") if isinstance(response, dict) else None
        if not isinstance(restored, int) or restored <= 0:
            return {"status": "discarded", "reason": "the server restored no tokens", "cache_restored": False}
        return {"status": "restored", "name": name, "n_restored": restored,
                "restore_ms": round((time.perf_counter() - started) * 1000.0, 3),
                # A restored file is not evidence of a warm resume until the next prompt's timings show it.
                "cache_restored": False, "fingerprint_sha256": manifest["fingerprint_sha256"]}

    def prune(self, keep: Sequence[str], *, durable: bool) -> list[str]:
        """Delete superseded local and Drive snapshots, only once newer logical checkpoints are durable."""
        if not durable or self.local_dir is None:
            return []
        removed = []
        for directory in filter(None, (self.local_dir, self.drive_dir)):
            for path in sorted(directory.glob("*.bin")):
                if path.name not in keep and not path.name.startswith("tidemark-probe-"):
                    path.unlink(missing_ok=True)
                    path.with_suffix(".json").unlink(missing_ok=True)
                    removed.append(f"{directory.name}/{path.name}")
        return removed


def measure_restore(*, restored_evaluated: int | None, cold_evaluated: int | None, rendered: int | None,
                    min_saving: float = 0.5) -> dict[str, Any]:
    """Whether a restore measurably saved prefill against a cold-resume control (missing counts: unknown)."""
    if restored_evaluated is None or cold_evaluated is None or rendered is None or cold_evaluated <= 0:
        return {"warm": None, "reason": "counts unavailable", "restored_evaluated": restored_evaluated,
                "cold_evaluated": cold_evaluated, "rendered": rendered}
    saving = 1.0 - restored_evaluated / cold_evaluated
    warm = saving >= min_saving and restored_evaluated < rendered
    return {"warm": warm, "saving": round(saving, 6), "restored_evaluated": restored_evaluated,
            "cold_evaluated": cold_evaluated, "rendered": rendered, "min_saving": min_saving}


__all__ = [
    "SLOT_SNAPSHOT_VERSION",
    "SlotCapabilities",
    "SlotFingerprint",
    "SlotSnapshots",
    "UNAVAILABLE",
    "measure_restore",
    "parse_help",
    "probe_slot_capabilities",
]
