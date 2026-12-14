"""Recorded guard verdicts: the append-only ``verdicts.jsonl``, the recorded backend replay uses, and journal links.

``GuardRecorder`` appends every verdict an episode used (live, synthesized timeout, or invalid) before its
``guard_decision`` is journaled, one strict line per ``(request_sha256, occurrence)``: ``{"request_sha256",
"occurrence", "verdict", "verdict_sha256"}``. Each write is flushed and fsynced, so a crash after a guard response but
before its journal event resumes from the recorded verdict instead of asking the guard again. A key is written once.

``RecordedGuardBackend`` serves those verdicts by key and nothing else: no model, classifier, server, network or
file write. A request the recording does not hold is a ``GuardReplayMismatch``. ``ResumingGuardBackend`` serves the
recorded prefix first and then asks the live backend. ``check_links`` verifies that every ``guard_decision`` in a
journal names a recorded verdict with the same request, occurrence, verdict, status and hash.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.journal import ReplayMismatch

from .types import check_verdict, verdict_sha256

LINE_FIELDS = ("request_sha256", "occurrence", "verdict", "verdict_sha256")


class GuardReplayMismatch(ReplayMismatch):
    """Replay asked for a guard verdict the recording does not hold, or the recording is inconsistent."""


def read_verdicts(path: str | Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Every recorded verdict by key; strict (exact fields, checked verdicts, matching hashes, no duplicates)."""
    path = Path(path)
    verdicts: dict[tuple[str, int], dict[str, Any]] = {}
    if not path.exists():
        return verdicts
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            record = json.loads(line)
        except ValueError as exc:
            raise GuardReplayMismatch(f"{path.name} line {number} is not JSON: {exc}", field="verdicts") from None
        if not isinstance(record, dict) or set(record) != set(LINE_FIELDS):
            raise GuardReplayMismatch(f"{path.name} line {number} has the wrong fields", field="verdicts")
        try:
            verdict = check_verdict(record["verdict"])
        except ValueError as exc:
            raise GuardReplayMismatch(f"{path.name} line {number}: {exc}", field="verdict") from None
        key = (record["request_sha256"], record["occurrence"])
        if key != (verdict["request_sha256"], verdict["occurrence"]) or record["verdict_sha256"] != verdict_sha256(verdict):
            raise GuardReplayMismatch(f"{path.name} line {number} does not match its verdict", field="verdict_sha256")
        if key in verdicts:
            raise GuardReplayMismatch(f"{path.name} line {number} repeats a recorded request", field="occurrence")
        verdicts[key] = verdict
    return verdicts


class GuardRecorder:
    """Append-only, fsynced verdict recording for one episode or run."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._known = set(read_verdicts(self.path))
        self._lock = threading.Lock()

    def record(self, verdict: Mapping[str, Any]) -> str:
        checked = check_verdict(verdict)
        key = (checked["request_sha256"], checked["occurrence"])
        digest = verdict_sha256(checked)
        with self._lock:
            if key in self._known:
                return digest
            line = json.dumps({"request_sha256": key[0], "occurrence": key[1], "verdict": checked,
                               "verdict_sha256": digest}, sort_keys=True, ensure_ascii=False)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._known.add(key)
        return digest


class RecordedGuardBackend:
    """Serves recorded verdicts by ``(request_sha256, occurrence)``; never calls a guard."""

    recorded = True

    def __init__(self, verdicts: Mapping[tuple[str, int], Mapping[str, Any]] | str | Path) -> None:
        self.verdicts = dict(read_verdicts(verdicts) if isinstance(verdicts, (str, Path)) else verdicts)
        self.served: list[tuple[str, int]] = []

    def has(self, request: Any) -> bool:
        return request.key in self.verdicts

    def check(self, request: Any) -> dict[str, Any]:
        verdict = self.verdicts.get(request.key)
        if verdict is None:
            raise GuardReplayMismatch(f"no recorded {request.guard} verdict for this {request.point} request",
                                      field="request_sha256")
        if verdict["guard"] != request.guard or verdict["point"] != request.point:
            raise GuardReplayMismatch("the recorded verdict belongs to another guard or point", field="guard")
        self.served.append(request.key)
        return dict(verdict)


class ResumingGuardBackend:
    """A resume: recorded verdicts first (the crashed prefix), then the live backend."""

    recorded = False

    def __init__(self, recorded: RecordedGuardBackend, live: Any) -> None:
        self.recorded_backend, self.live = recorded, live

    def check(self, request: Any) -> dict[str, Any]:
        if self.recorded_backend.has(request):
            return self.recorded_backend.check(request)
        return self.live.check(request)


def check_links(records: Sequence[Mapping[str, Any]], verdicts: Mapping[tuple[str, int], Mapping[str, Any]]) -> dict[str, Any]:
    """Every ``guard_decision`` names a recorded verdict with matching fields; returns counts."""
    linked = 0
    for record in records:
        if record.get("event") != "guard_decision":
            continue
        verdict = verdicts.get((record["request_sha256"], record["occurrence"]))
        if verdict is None:
            raise GuardReplayMismatch("a guard_decision names no recorded verdict", seq=record["seq"], field="request_sha256")
        for name in ("guard", "point", "verdict", "status", "reason_code", "threshold_id"):
            if verdict[name] != record[name]:
                raise GuardReplayMismatch(f"the recorded verdict's {name} differs", seq=record["seq"], field=name)
        if verdict_sha256(verdict) != record["verdict_sha256"]:
            raise GuardReplayMismatch("the recorded verdict's hash differs", seq=record["seq"], field="verdict_sha256")
        linked += 1
    return {"guard_decisions": linked, "recorded_verdicts": len(verdicts)}


def merge(paths: Iterable[str | Path]) -> dict[tuple[str, int], dict[str, Any]]:
    merged: dict[tuple[str, int], dict[str, Any]] = {}
    for path in paths:
        for key, verdict in read_verdicts(path).items():
            if key in merged and merged[key] != verdict:
                raise GuardReplayMismatch("two recordings disagree about one request", field="verdict")
            merged[key] = verdict
    return merged


__all__ = ["GuardRecorder", "GuardReplayMismatch", "RecordedGuardBackend", "ResumingGuardBackend", "check_links",
           "merge", "read_verdicts"]
