"""Recorded persistent-tool evidence: the lab evidence log, recorded serving, and effect-free remediation replay.

**Evidence log.** Every lab call a unit makes (in-process handler or remediation backend) appends one fsynced line
to ``lab_evidence.jsonl`` *before* the result returns to the agent: episode label, tool, ``via``, canonical
``arguments_sha256``, per-label occurrence, the server-derived ``step_id``, the outcome (the JSON value, or a typed
raise specification for ``not_found``/``invalid_arguments``/``idempotency_conflict``/``unknown_effect``) and the lab
state hash before and after. Lines form a hash chain (``prev_sha256``/``entry_sha256``); ``EvidenceLog.read`` names
the first line and field that breaks it. A torn final line (an interrupted append) is dropped only when resuming.

**Serving.** Because a line is durable before the agent sees the result, the log is a superset of what the journals
recorded. ``keystone.toolhost.registry.LabDispatcher`` serves a call from an unconsumed line with the same
``(label, tool, arguments_sha256, occurrence)`` instead of executing it: resume serves the recorded prefix (reads see
the state they saw then; a committed write returns its original receipt), and ordinary replay serves everything and
refuses any call the log does not hold. Parallel reads of one message may be logged in either order; matching is by
occurrence, not position.

**Remediation replay.** ``RecordedRemediationBackend`` first checks the replayed backend request against the
journal's ``sandbox_execution`` record (Bulkhead's ``RecordedExecutionBackend``), then consumes the matching lab
evidence line so the state hash advances exactly as it did live. No process, socket or database is opened.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bulkhead.backends.base import BackendIdentity, ExecutionOutcome, ExecutionRequest
from bulkhead.replay import RecordedExecutionBackend
from steadyhand.idempotency import idempotency_key
from steadyhand.store import ArgumentRejected, NotFoundError
from toolsmith.evaluation.models import canonical_hash

from ..lab.state import IdempotencyConflict, UnknownEffect
from ..types import KeystoneError

EVIDENCE_VERSION = 1
EVIDENCE_FIELDS = ("version", "seq", "label", "tool", "via", "arguments_sha256", "occurrence", "step_id", "outcome",
                   "state_before", "state_after", "prev_sha256", "entry_sha256")
SERVED_FIELDS = ("label", "tool", "via", "arguments_sha256", "occurrence", "step_id")


class EvidenceError(KeystoneError):
    """The lab evidence log is torn, tampered, or does not hold a replayed call."""


def raise_spec(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, NotFoundError):
        return {"kind": "not_found", "entity": exc.entity, "entity_id": exc.entity_id, "field": exc.field, "hint": exc.hint}
    if isinstance(exc, ArgumentRejected):
        return {"kind": "rejected", "field": exc.field, "problem": exc.problem, "got": exc.got}
    if isinstance(exc, IdempotencyConflict):
        return {"kind": "conflict", "message": str(exc)}
    if isinstance(exc, UnknownEffect):
        return {"kind": "unknown_effect", "message": str(exc)}
    raise TypeError(f"{type(exc).__name__} is not a recordable lab outcome")


def rebuild(spec: Mapping[str, Any]) -> BaseException:
    kind = spec.get("kind")
    if kind == "not_found":
        return NotFoundError(spec["entity"], spec["entity_id"], field=spec["field"], hint=spec["hint"])
    if kind == "rejected":
        return ArgumentRejected(spec["field"], spec["problem"], spec["got"])
    if kind == "conflict":
        return IdempotencyConflict(spec["message"])
    if kind == "unknown_effect":
        return UnknownEffect(spec["message"])
    raise EvidenceError("unknown recorded outcome kind", pointer="outcome/raise/kind", code="evidence_format")


def entry_hash(entry: Mapping[str, Any]) -> str:
    return canonical_hash({key: value for key, value in entry.items() if key != "entry_sha256"})


def _fsync_append(path: Path, line: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


class EvidenceLog:
    """The unit's append-only lab evidence (module docstring)."""

    FILE = "lab_evidence.jsonl"

    def __init__(self, path: str | Path, *, write: bool = True, allow_torn_tail: bool = False) -> None:
        self.path = Path(path)
        self.write = write
        self.entries = self.read(self.path, allow_torn_tail=allow_torn_tail) if self.path.exists() else []
        if allow_torn_tail and write and self.path.exists():
            self._rewrite_if_torn()
        self._index = {(e["label"], e["tool"], e["arguments_sha256"], e["occurrence"]): e for e in self.entries}
        self._consumed: set[int] = set()
        self._counts: dict[tuple[str, str, str], int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def read(path: str | Path, *, allow_torn_tail: bool = False) -> list[dict[str, Any]]:
        path = Path(path)
        lines = path.read_text(encoding="utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        entries: list[dict[str, Any]] = []
        previous: str | None = None
        for number, line in enumerate(lines):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                if allow_torn_tail and number == len(lines) - 1:
                    break
                raise EvidenceError("an evidence line is not JSON", pointer=f"line {number}", code="evidence_torn") from None
            if not isinstance(entry, dict) or set(entry) != set(EVIDENCE_FIELDS):
                raise EvidenceError("an evidence line has the wrong fields", pointer=f"line {number}", code="evidence_format")
            if entry["version"] != EVIDENCE_VERSION or entry["seq"] != number:
                raise EvidenceError("version or sequence is wrong", pointer=f"line {number}/seq", code="evidence_format")
            if entry["prev_sha256"] != previous:
                raise EvidenceError("the hash chain is broken", pointer=f"line {number}/prev_sha256", code="evidence_tampered")
            if entry_hash(entry) != entry["entry_sha256"]:
                differing = _first_tampered_field(entry)
                raise EvidenceError("the line does not match its hash", pointer=f"line {number}/{differing}",
                                    code="evidence_tampered")
            previous = entry["entry_sha256"]
            entries.append(entry)
        return entries

    def _rewrite_if_torn(self) -> None:
        text = self.path.read_text(encoding="utf-8")
        intact = "".join(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n" for entry in self.entries)
        if text != intact:
            temporary = self.path.with_name(f".{self.path.name}.tmp")
            temporary.write_text(intact, encoding="utf-8")
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)

    def occurrence(self, label: str, tool: str, arguments_sha256: str) -> int:
        with self._lock:
            key = (label, tool, arguments_sha256)
            value = self._counts.get(key, 0)
            self._counts[key] = value + 1
            return value

    def consume(self, label: str, tool: str, arguments_sha256: str, occurrence: int) -> dict[str, Any] | None:
        with self._lock:
            entry = self._index.get((label, tool, arguments_sha256, occurrence))
            if entry is None or entry["seq"] in self._consumed:
                return None
            self._consumed.add(entry["seq"])
            return entry

    def append(self, fields: Mapping[str, Any]) -> dict[str, Any]:
        if not self.write:
            raise EvidenceError("this evidence log is read-only (replay)", pointer=self.FILE, code="replay_write_refused")
        with self._lock:
            entry = {"version": EVIDENCE_VERSION, "seq": len(self.entries), **dict(fields),
                     "prev_sha256": self.entries[-1]["entry_sha256"] if self.entries else None}
            entry["entry_sha256"] = entry_hash(entry)
            _fsync_append(self.path, json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False))
            self.entries.append(entry)
            self._index[(entry["label"], entry["tool"], entry["arguments_sha256"], entry["occurrence"])] = entry
            self._consumed.add(entry["seq"])
            return entry

    def unconsumed(self, label: str | None = None) -> list[dict[str, Any]]:
        return [entry for entry in self.entries if entry["seq"] not in self._consumed
                and (label is None or entry["label"] == label)]

    def labels(self) -> list[str]:
        seen: list[str] = []
        for entry in self.entries:
            if entry["label"] not in seen:
                seen.append(entry["label"])
        return seen


def _first_tampered_field(entry: Mapping[str, Any]) -> str:
    # The hash covers every field, so name the first one in declared order whose type is implausible, else "entry".
    for name in EVIDENCE_FIELDS:
        value = entry.get(name)
        if name in ("state_before", "state_after", "arguments_sha256") and not (isinstance(value, str) and len(value) == 64):
            return name
    return "entry_sha256"


class RecordedRemediationBackend:
    """Replay's remediation backend: journal-checked request, then the recorded lab evidence (no effect)."""

    def __init__(self, records: Sequence[Mapping[str, Any]], identity: BackendIdentity, store: Any) -> None:
        self.identity = identity
        self._journal = RecordedExecutionBackend(records, identity)
        self.store = store

    def execute(self, request: ExecutionRequest, arguments: Mapping[str, Any]) -> ExecutionOutcome:
        outcome = self._journal.execute(request, arguments)
        step_id = idempotency_key(request.episode_id, request.tool, dict(arguments))
        try:
            self.store.invoke(request.tool, dict(arguments), idempotency_key=step_id, via="backend")
        except (NotFoundError, ArgumentRejected, IdempotencyConflict, UnknownEffect):
            pass  # the recorded failure is already in the journal's typed result; the evidence was consumed
        return outcome


__all__ = [
    "EVIDENCE_FIELDS",
    "EVIDENCE_VERSION",
    "EvidenceError",
    "EvidenceLog",
    "RecordedRemediationBackend",
    "SERVED_FIELDS",
    "entry_hash",
    "raise_spec",
    "rebuild",
]
