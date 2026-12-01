"""The run-level journal: one strict, contiguous ``run.jsonl`` per Waypoint run.

Multi-unit state never goes into a Steadyhand episode journal as if it were one
model history. Each unit's episode keeps its ordinary Steadyhand journal and
manifest under ``journals/``; ``run.jsonl`` links them by episode id and file
hashes. Events (version ``WAYPOINT_JOURNAL_VERSION``, independent of
Steadyhand's ``JOURNAL_VERSION``)::

    run_started    run_id, version, manifest_sha256, mode, units
    run_resumed    run_id, manifest_sha256, segment, pending, done
    unit_started   unit_id, task_id, variant, repeat, attempt, run_label, episode_id
    episode_ref    unit_id, episode_id, journal, journal_sha256, child_manifest_sha256, completed
    unit_finished  unit_id, attempt, outcome, task_success, reason_code, result_sha256, purposes, replay_verified
    run_finished   run_id, units, finished, outcomes

plus ``event``, ``seq`` (0, 1, 2, ... with no gap or duplicate), and
``recorded_at`` on every record; ``unit_finished`` may carry ``wall_s``.
``recorded_at`` and ``wall_s`` are volatile evidence and never compared in
replay; every other field is semantic. A unit that never starts an episode
(``did_not_fit``, ``unsupported``) has ``episode_id: null`` and no
``episode_ref``.

Secret values, authorization headers, environment dumps, raw reasoning, and
prompts are forbidden: records are redacted like every journal, the reader
refuses forbidden keys anywhere in a record, and secret-like values fail the
check. Each append is fsynced. A torn last line (a crash mid-write) is trimmed
only when the file is reopened for appending; a strict read refuses it.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.journal import ENVIRONMENT_SECRETS
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.recording import JsonlRecorder

from .tasks import find_secrets
from .types import INFRASTRUCTURE_ONLY, Outcome, Purpose, check_run_id

WAYPOINT_JOURNAL_VERSION = 1
COMMON_FIELDS = frozenset({"event", "seq", "recorded_at"})
VOLATILE_FIELDS = frozenset({"recorded_at", "wall_s"})
EVENT_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "run_started": (frozenset({"run_id", "version", "manifest_sha256", "mode", "units"}), frozenset()),
    "run_resumed": (frozenset({"run_id", "manifest_sha256", "segment", "pending", "done"}), frozenset()),
    "unit_started": (frozenset({"unit_id", "task_id", "variant", "repeat", "attempt", "run_label", "episode_id"}), frozenset()),
    "episode_ref": (frozenset({"unit_id", "episode_id", "journal", "journal_sha256", "child_manifest_sha256", "completed"}),
                    frozenset()),
    "unit_finished": (frozenset({"unit_id", "attempt", "outcome", "task_success", "reason_code", "result_sha256",
                                 "purposes", "replay_verified"}), frozenset({"wall_s"})),
    "run_finished": (frozenset({"run_id", "units", "finished", "outcomes"}), frozenset()),
}
# Keys that must never appear anywhere in a run record.
FORBIDDEN_KEYS = frozenset({
    "authorization", "api_key", "hf_token", "local_key", "environ", "environment_variables", "env",
    "reasoning", "reasoning_content", "messages", "prompt", "raw_prompt", "system_prompt", "headers",
})
_HASH = re.compile(r"[0-9a-f]{64}")
_UNIT_ID = re.compile(r"u_[0-9a-f]{24}")
_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_JOURNAL_PATH = re.compile(r"journals/[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.jsonl")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)")


class RunJournalError(RuntimeError):
    """A run journal breaks a rule, or differs from its replay; names the record and field."""

    def __init__(self, message: str, *, seq: int | None = None, field: str | None = None) -> None:
        where = ", ".join(part for part in (f"seq {seq}" if seq is not None else "", f"field {field!r}" if field else "") if part)
        super().__init__(f"{message} ({where})" if where else message)
        self.seq = seq
        self.field = field


def _walk_keys(value: Any, path: str = "") -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield f"{path}/{key}"
            yield from _walk_keys(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_keys(item, f"{path}/{index}")


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class RunState:
    """Incremental checker for one run journal's events (shared by the writer and the reader)."""

    def __init__(self) -> None:
        self.seq = 0
        self.run_id: str | None = None
        self.manifest_sha256: str | None = None
        self.open_units: dict[str, int] = {}  # unit_id -> attempt
        self.refs: set[str] = set()
        self.finished = False
        self.segments = 0

    def check(self, record: Mapping[str, Any]) -> None:
        if not isinstance(record, Mapping):
            raise RunJournalError("a record must be an object", seq=self.seq)
        seq = record.get("seq")
        event = record.get("event")
        if seq != self.seq:
            raise RunJournalError(f"expected seq {self.seq}, found {seq!r}", seq=self.seq, field="seq")
        if self.finished:
            raise RunJournalError("records after run_finished", seq=seq, field="event")
        if event not in EVENT_FIELDS:
            raise RunJournalError(f"unknown event {event!r}", seq=seq, field="event")
        required, optional = EVENT_FIELDS[event]
        fields = set(record)
        missing = (required | {"event", "seq", "recorded_at"}) - fields
        unexpected = fields - required - optional - COMMON_FIELDS
        if missing:
            raise RunJournalError(f"{event} is missing {sorted(missing)}", seq=seq, field=sorted(missing)[0])
        if unexpected:
            raise RunJournalError(f"{event} has unexpected {sorted(unexpected)}", seq=seq, field=sorted(unexpected)[0])
        for path in _walk_keys(dict(record)):
            if path.rsplit("/", 1)[-1].lower() in FORBIDDEN_KEYS:
                raise RunJournalError("forbidden key in a run record", seq=seq, field=path)
        if find_secrets(json.dumps(dict(record), ensure_ascii=False, sort_keys=True)):
            raise RunJournalError("secret-like value in a run record", seq=seq, field="value")
        if not isinstance(record["recorded_at"], str) or not _TIME.fullmatch(record["recorded_at"]):
            raise RunJournalError("recorded_at must be a UTC ISO time", seq=seq, field="recorded_at")
        getattr(self, f"_{event}")(record, seq)
        self.seq += 1

    def _hash(self, record: Mapping[str, Any], name: str, seq: int, *, nullable: bool = False) -> None:
        value = record[name]
        if value is None and nullable:
            return
        if not isinstance(value, str) or not _HASH.fullmatch(value):
            raise RunJournalError(f"{name} must be a sha256 hex digest", seq=seq, field=name)

    def _unit(self, record: Mapping[str, Any], seq: int, *, open_required: bool = True) -> str:
        unit_id = record["unit_id"]
        if not isinstance(unit_id, str) or not _UNIT_ID.fullmatch(unit_id):
            raise RunJournalError("unit_id must be u_ and 24 hex digits", seq=seq, field="unit_id")
        if open_required and unit_id not in self.open_units:
            raise RunJournalError(f"{record['event']} for a unit that is not running", seq=seq, field="unit_id")
        return unit_id

    def _run_started(self, record: Mapping[str, Any], seq: int) -> None:
        if seq != 0:
            raise RunJournalError("run_started must be the first record", seq=seq, field="event")
        try:
            self.run_id = check_run_id(record["run_id"])
        except ValueError:
            raise RunJournalError("bad run_id", seq=seq, field="run_id") from None
        if record["version"] != WAYPOINT_JOURNAL_VERSION:
            raise RunJournalError(f"journal version {record['version']!r} is not {WAYPOINT_JOURNAL_VERSION}", seq=seq, field="version")
        self._hash(record, "manifest_sha256", seq)
        self.manifest_sha256 = record["manifest_sha256"]
        if not isinstance(record["mode"], str) or not _is_count(record["units"]):
            raise RunJournalError("mode is text and units is a count", seq=seq, field="units")

    def _same_run(self, record: Mapping[str, Any], seq: int) -> None:
        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        if record["run_id"] != self.run_id:
            raise RunJournalError("run_id changed within the journal", seq=seq, field="run_id")

    def _run_resumed(self, record: Mapping[str, Any], seq: int) -> None:
        self._same_run(record, seq)
        if record["manifest_sha256"] != self.manifest_sha256:
            raise RunJournalError("a resumed segment names another manifest", seq=seq, field="manifest_sha256")
        self.segments += 1
        if record["segment"] != self.segments or not _is_count(record["pending"]) or not _is_count(record["done"]):
            raise RunJournalError("segments count up from 1 with pending/done counts", seq=seq, field="segment")
        self.open_units.clear()  # units interrupted by the crash are abandoned, not finished

    def _unit_started(self, record: Mapping[str, Any], seq: int) -> None:
        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        unit_id = self._unit(record, seq, open_required=False)
        if unit_id in self.open_units:
            raise RunJournalError("a unit started twice without finishing", seq=seq, field="unit_id")
        if not _is_count(record["attempt"]) or record["attempt"] < 1 or not _is_count(record["repeat"]):
            raise RunJournalError("attempt counts from 1 and repeat is a count", seq=seq, field="attempt")
        episode = record["episode_id"]
        if episode is not None and (not isinstance(episode, str) or not _EPISODE_ID.fullmatch(episode)):
            raise RunJournalError("episode_id must be an episode id or null", seq=seq, field="episode_id")
        for name in ("task_id", "variant", "run_label"):
            if not isinstance(record[name], str) or not record[name]:
                raise RunJournalError(f"{name} must be text", seq=seq, field=name)
        self.open_units[unit_id] = record["attempt"]

    def _episode_ref(self, record: Mapping[str, Any], seq: int) -> None:
        unit_id = self._unit(record, seq)
        if not isinstance(record["journal"], str) or not _JOURNAL_PATH.fullmatch(record["journal"]):
            raise RunJournalError("journal must be journals/<episode_id>.jsonl", seq=seq, field="journal")
        if record["journal"] != f"journals/{record['episode_id']}.jsonl":
            raise RunJournalError("journal path and episode_id disagree", seq=seq, field="journal")
        self._hash(record, "journal_sha256", seq)
        self._hash(record, "child_manifest_sha256", seq)
        if not isinstance(record["completed"], bool):
            raise RunJournalError("completed is a boolean", seq=seq, field="completed")
        self.refs.add(unit_id)

    def _unit_finished(self, record: Mapping[str, Any], seq: int) -> None:
        unit_id = self._unit(record, seq)
        if record["attempt"] != self.open_units[unit_id]:
            raise RunJournalError("unit_finished attempt differs from unit_started", seq=seq, field="attempt")
        try:
            outcome = Outcome(record["outcome"])
        except ValueError:
            raise RunJournalError(f"unknown outcome {record['outcome']!r}", seq=seq, field="outcome") from None
        success = record["task_success"]
        if outcome in INFRASTRUCTURE_ONLY:
            if success is not None:
                raise RunJournalError("an infrastructure-only outcome has task_success null", seq=seq, field="task_success")
        elif success is not (outcome is Outcome.SUCCESS):
            raise RunJournalError("task_success disagrees with the outcome", seq=seq, field="task_success")
        self._hash(record, "result_sha256", seq)
        purposes = record["purposes"]
        if not isinstance(purposes, Mapping) or not all(key in {p.value for p in Purpose} and _is_count(value)
                                                        for key, value in purposes.items()):
            raise RunJournalError("purposes maps known call purposes to counts", seq=seq, field="purposes")
        if not isinstance(record["replay_verified"], bool):
            raise RunJournalError("replay_verified is a boolean", seq=seq, field="replay_verified")
        reason = record["reason_code"]
        if reason is not None and (not isinstance(reason, str) or not reason or len(reason) > 120):
            raise RunJournalError("reason_code is short text or null", seq=seq, field="reason_code")
        wall = record.get("wall_s")
        if wall is not None and (not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall < 0):
            raise RunJournalError("wall_s is a non-negative number", seq=seq, field="wall_s")
        del self.open_units[unit_id]

    def _run_finished(self, record: Mapping[str, Any], seq: int) -> None:
        self._same_run(record, seq)
        if self.open_units:
            raise RunJournalError(f"run_finished with units still running: {sorted(self.open_units)}", seq=seq, field="event")
        if not _is_count(record["units"]) or not _is_count(record["finished"]) or not isinstance(record["outcomes"], Mapping):
            raise RunJournalError("units/finished are counts and outcomes a mapping", seq=seq, field="outcomes")
        self.finished = True


def read_run_journal(path: str | Path) -> list[dict[str, Any]]:
    """Every record, strictly checked (unknown events or fields, seq gaps, forbidden keys, torn lines all fail)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise RunJournalError("the journal ends in a torn line; reopen it for appending to trim it",
                              seq=text.count("\n"), field="line")
    state = RunState()
    records = []
    for line in text.splitlines():
        try:
            record = strict_json_loads(line)
        except StrictJSONError as exc:
            raise RunJournalError(f"not strict JSON: {exc}", seq=state.seq, field="line") from None
        if not isinstance(record, dict):
            raise RunJournalError("a record must be an object", seq=state.seq, field="line")
        state.check(record)
        records.append(record)
    return records


def semantic(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record without its volatile fields."""
    return {key: value for key, value in record.items() if key not in VOLATILE_FIELDS}


def first_difference(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> str | None:
    """The first semantic field where two records differ (volatile fields ignored)."""
    left, right = semantic(expected), semantic(actual)
    for key in sorted(set(left) | set(right)):
        if left.get(key) != right.get(key):
            return key
    return None


def trim_torn_tail(path: str | Path) -> bool:
    """Drop an unterminated last line (a crash mid-append). Returns whether the file changed."""
    path = Path(path)
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    path.write_bytes(data[: data.rfind(b"\n") + 1])
    return True


class WaypointRunJournal:
    """Appends checked, redacted, fsynced records to ``run.jsonl``. Reopening resumes at the next ``seq``."""

    def __init__(self, path: str | Path, *, secrets: Sequence[str] = ()) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        environment = [os.environ.get(name, "") for name in ENVIRONMENT_SECRETS]
        self._recorder = JsonlRecorder(self.path, secrets=[*secrets, *environment])
        self._lock = threading.Lock()
        trim_torn_tail(self.path)
        self.state = RunState()
        self.records: list[dict[str, Any]] = []
        if self.path.exists():
            for record in read_run_journal(self.path):
                self.state.check(record)
                self.records.append(record)

    @property
    def started(self) -> bool:
        return bool(self.records)

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        """Check, redact, and durably append one record (thread-safe: episode workers share one run journal)."""
        with self._lock:
            record = self._recorder.snapshot({"event": event, "seq": self.state.seq, **fields})
            if record["recorded_at"].endswith("+00:00"):
                record["recorded_at"] = record["recorded_at"][: -len("+00:00")] + "Z"
            self.state.check(record)
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            with self.path.open("a", encoding="utf-8") as output:
                output.write(line)
                output.flush()
                os.fsync(output.fileno())
            self.records.append(record)
            return record


__all__ = [
    "COMMON_FIELDS",
    "EVENT_FIELDS",
    "FORBIDDEN_KEYS",
    "RunJournalError",
    "RunState",
    "VOLATILE_FIELDS",
    "WAYPOINT_JOURNAL_VERSION",
    "WaypointRunJournal",
    "first_difference",
    "read_run_journal",
    "semantic",
    "trim_torn_tail",
]
