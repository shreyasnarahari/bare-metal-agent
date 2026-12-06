"""Read-only recorded-state oracle replay of Plumbline episode and control records.

``replay_record`` re-derives one record from its evidence alone:

1. the record parses strictly and its ``record_sha256`` (when stored) matches;
2. the experiment manifest at the root hashes to the record's
   ``manifest_sha256`` and names the same suite;
3. the episode key re-derives from the manifest (a changed task, mode,
   condition, trial, seed, model, or configuration fails at that key field);
4. every linked child record still matches (exact files and append-only
   prefixes), failing at the exact path;
5. a non-clean episode's condition re-derives (part 4,
   ``plumbline.conditions.verify_condition_record``): the resolved condition from
   the manifest's condition and the run's validation table, the derived suite,
   and the condition trace against the journal, failing at ``condition.<field>``;
6. the state oracle is recomputed: a null control from fresh snapshots and an
   empty journal view; an agent or reference record from its Waypoint unit,
   re-derived by ``capture_unit`` (recorded model turns and sandbox results,
   a fresh in-memory store, the hash-checked evidence artifact for sandbox
   units), then graded again; the result must equal the recorded one in every
   field, or the first differing field is named.

Replay starts no server, opens no network socket, launches no sandbox or tool
process, writes no file or persistent memory, and repeats no external effect.
Timing, resource, queue, and Drive-lag samples are never part of a record's
semantic fields.

**Queue replay (part 2).** ``replay_queue`` reads a validated queue snapshot (a
checkpoint backup whose SHA-256 and ``integrity_check`` pass) into a temporary
local copy, never the live queue, and checks: the schema version and
experiment; the contiguous, hash-chained ``run_events`` and every attempt's
event lifecycle; one committed attempt per committed episode whose committed
record file and every required artifact match their recorded hashes; the
record's hash equals the episode's ``result_sha256``; and ``replay_record``
re-derives every committed result (``replay_sha256`` recomputed). It invokes no
model, user, or judge, repeats no tool, sandbox, or network execution, opens no
persistent memory store, and writes nothing under the experiment root.
``verify_record_file`` is the picklable per-record barrier the runner submits to
the shared CPU pool before a commit. CPU control records stay
``cpu_control``; copying them to Drive never makes them live evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from waypoint.manifest import load_run_manifest

from .adapters import AgentRunRecord, CaptureMismatch, capture_unit, environment_for
from .manifest import LinkMismatch, load_experiment_manifest, oracle_status, verify_links
from .oracles import JournalView, OracleResult, StateOracle, first_difference
from .suite import PlumblineSuite
from .types import ControlKind, EpisodeKey, EpisodeRecord

REFERENCE_FAILURE = "reference_control_failed: the positive control did not pass its oracle"
NO_ORACLE_STATUSES = ("untested", "unsupported", "ineligible", "did_not_fit", "infrastructure",
                      "infrastructure_retries_exhausted", "unknown_effects", "invalid_perturbation", "invalid_paraphrase",
                      "condition_setup_failure")
CONDITION_STATUSES = ("invalid_perturbation", "invalid_paraphrase", "condition_setup_failure")


class ReplayMismatch(RuntimeError):
    """A record does not re-derive from its evidence; names the field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{message} (field {field!r})")
        self.field = field


def read_record(path: str | Path) -> EpisodeRecord:
    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
        return EpisodeRecord.from_dict(value)
    except (OSError, StrictJSONError) as exc:
        raise ReplayMismatch("record", f"the record is unreadable: {type(exc).__name__}") from None
    except (ValueError, KeyError, TypeError) as exc:
        raise ReplayMismatch("record", f"the record is malformed: {str(exc)[:200]}") from None


def reference_oracle(result: OracleResult) -> tuple[str, OracleResult]:
    """A reference control's status and recorded result: a failed positive control is a setup failure, never a pass."""
    if result.passed is True:
        return "passed", result
    return "failed", result.with_setup_failure(REFERENCE_FAILURE)


def null_status(results: Mapping[str, OracleResult], *, ordinary: bool) -> str:
    """``rejected`` when every allowed ending fails on evidence (state or a required observation); else the label."""
    evidence = all(any(check.passed is False for check in result.checks
                       if check.code in ("state_match", "required_observations")) for result in results.values())
    failed = all(result.passed is False for result in results.values())
    if ordinary:
        return "rejected" if failed and evidence else "accepted_by_null"
    return "null_pass_control" if all(result.passed is True for result in results.values()) else "null_pass_control_failed"


def grade_null(suite: PlumblineSuite, task_id: str, episode_id: str, oracle: StateOracle | None = None) -> dict[str, OracleResult]:
    """The null agent's grade under every allowed ending: fresh initial state, no effect, no call."""
    oracle = oracle or StateOracle()
    task = suite.by_id()[task_id]
    environment = environment_for(suite, task)
    before = environment.reset(task, 0)
    after = environment.final_state()
    return {ending: oracle.grade(task, before, after, JournalView.null(ending), episode_id=episode_id)
            for ending in task.oracle.endings}


@dataclass
class ReplayReport:
    root: str
    records: int = 0
    replayed: int = 0
    skipped: int = 0
    ok: bool = True
    mismatches: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"root": self.root, "records": self.records, "replayed": self.replayed, "skipped": self.skipped,
                "ok": self.ok, "mismatches": list(self.mismatches)}


def replay_record(root: str | Path, record: EpisodeRecord | str | Path, suite: PlumblineSuite, *,
                  context_factory: Any = None) -> dict[str, Any]:
    """Re-derive one record (module docstring); raises ``ReplayMismatch`` naming the first differing field."""
    root = Path(root)
    if not isinstance(record, EpisodeRecord):
        record = read_record(record)
    try:
        manifest = load_experiment_manifest(root / "experiment.json")
    except (OSError, ValueError, StrictJSONError) as exc:
        raise ReplayMismatch("experiment.json", f"the experiment manifest is unreadable: {type(exc).__name__}") from None
    if manifest.sha256 != record.manifest_sha256:
        raise ReplayMismatch("manifest_sha256", "the record names a different experiment manifest")
    if manifest.suite_sha256 != suite.sha256:
        raise ReplayMismatch("suite.sha256", "the experiment was recorded on a different suite")
    key = EpisodeKey.from_dict(record.key)
    try:
        expected = manifest.episode_key(key.task_id, key.mode, key.condition_id, key.trial)
    except KeyError:
        raise ReplayMismatch("key", "the experiment does not declare this episode") from None
    for name in EpisodeKey.__dataclass_fields__:
        if getattr(expected, name) != getattr(key, name):
            raise ReplayMismatch(f"key.{name}", "the episode key does not re-derive from the manifest")
    if record.evidence_class != manifest.evidence_class:
        raise ReplayMismatch("evidence_class", "the record's evidence class differs from the experiment's")
    try:
        verify_links(root, record.links)
    except LinkMismatch as exc:
        raise ReplayMismatch(f"links:{exc.field}", str(exc)) from None
    task = suite.by_id().get(key.task_id)
    if task is None:
        raise ReplayMismatch("key.task_id", "the task is not in the suite")
    from .conditions import ConditionMismatch, episode_source, verify_condition_record

    try:
        verify_condition_record(root, record, suite, manifest)
    except ConditionMismatch as exc:
        raise ReplayMismatch(exc.field, str(exc)) from None
    if record.status in CONDITION_STATUSES and (record.agent is not None or record.oracle is not None):
        raise ReplayMismatch("status", f"an {record.status} record never ran an agent or an oracle")
    if record.control == ControlKind.NULL.value:
        results = grade_null(suite, task.task_id, record.episode_id)
        derived: Mapping[str, Any] = {"endings": {ending: result.as_dict() for ending, result in results.items()}}
        status = null_status(results, ordinary=suite.ordinary(task))
    elif record.status in NO_ORACLE_STATUSES:
        if record.oracle is not None:
            raise ReplayMismatch("oracle", f"an {record.status} record has no oracle result")
        if record.agent is not None and record.agent.get("unit", {}).get("outcome") not in NO_ORACLE_STATUSES:
            raise ReplayMismatch("agent.unit.outcome", f"an {record.status} record's unit ended otherwise")
        return {"episode_id": record.episode_id, "status": record.status, "replayed": False}
    else:
        if record.agent is None:
            raise ReplayMismatch("agent", "an agent or reference record names its Waypoint unit")
        try:
            agent = AgentRunRecord.from_dict(record.agent)
        except (ValueError, TypeError) as exc:
            raise ReplayMismatch("agent", f"the agent record is malformed: {str(exc)[:200]}") from None
        if agent.episode_id != record.episode_id or agent.task_id != key.task_id or agent.mode != key.mode:
            raise ReplayMismatch("agent.episode_id", "the agent record belongs to another episode")
        run_dir = root / agent.run_dir
        run_manifest = load_run_manifest(run_dir / "manifest.json")
        if run_manifest.sha256 != agent.waypoint_manifest_sha256:
            raise ReplayMismatch("agent.waypoint_manifest_sha256", "the Waypoint run manifest changed")
        try:
            capture = capture_unit(suite, run_dir, agent.unit_result(), run_manifest, context_factory=context_factory,
                                   source=episode_source(root, record, suite))
        except CaptureMismatch as exc:
            raise ReplayMismatch(f"agent.unit.{exc.field}", str(exc)) from None
        result = StateOracle().grade(task, capture.before, capture.after, capture.view, episode_id=record.episode_id)
        if record.control == ControlKind.REFERENCE.value:
            status, result = reference_oracle(result)
        else:
            status = oracle_status(result)
        derived = result.as_dict()
    recorded = dict(record.oracle or {})
    difference = first_difference(recorded, dict(derived))
    if difference is not None:
        raise ReplayMismatch(difference, "replay re-derived a different oracle result")
    if status != record.status:
        raise ReplayMismatch("status", "replay re-derived a different control status")
    return {"episode_id": record.episode_id, "status": record.status, "replayed": True}


def replay_experiment(root: str | Path, suite: PlumblineSuite, *, raise_on_mismatch: bool = False,
                      context_factory: Any = None) -> ReplayReport:
    """Replay every record under ``root/records`` (read-only); collects or raises mismatches."""
    root = Path(root)
    report = ReplayReport(str(root.name))
    for path in sorted((root / "records").glob("pl_*.json")):
        report.records += 1
        try:
            outcome = replay_record(root, path, suite, context_factory=context_factory)
        except ReplayMismatch as exc:
            report.ok = False
            report.mismatches.append({"record": path.name, "field": exc.field, "error": str(exc)[:500]})
            if raise_on_mismatch:
                raise
            continue
        if outcome["replayed"]:
            report.replayed += 1
        else:
            report.skipped += 1
    if report.records == 0:
        report.ok = False
        report.mismatches.append({"record": None, "field": "records", "error": "no records to replay"})
    return report


# Queue replay (part 2)

_SUITES: dict[str, PlumblineSuite] = {}


def _suite_at(index: str) -> PlumblineSuite:
    from .suite import load_suite

    if index not in _SUITES:
        _SUITES[index] = load_suite(index)
    return _SUITES[index]


def verify_record_file(root: str, record_path: str, suite_index: str) -> dict[str, Any]:
    """Replay one record file read-only (picklable: paths in, a small dict out) for the shared CPU pool."""
    outcome = replay_record(root, record_path, _suite_at(suite_index))
    return {"episode_id": outcome["episode_id"], "status": outcome["status"], "replayed": outcome["replayed"]}


LIFECYCLE = ("episode_claimed", "attempt_started", "environment_ready", "agent_finished", "oracle_finished",
             "replay_verified", "attempt_finished", "episode_committed")


@dataclass
class QueueReplayReport:
    root: str
    backup_sha256: str | None = None
    events: int = 0
    committed: int = 0
    replayed: int = 0
    skipped: int = 0
    pending: int = 0
    running: int = 0
    statuses: dict[str, int] = field(default_factory=dict)
    evidence_class: str | None = None
    ok: bool = True
    mismatches: list[dict[str, Any]] = field(default_factory=list)

    def fail(self, field_name: str, message: str, episode_id: str | None = None) -> None:
        self.ok = False
        self.mismatches.append({"episode_id": episode_id, "field": field_name, "error": message[:500]})

    def as_dict(self) -> dict[str, Any]:
        return {"root": self.root, "backup_sha256": self.backup_sha256, "events": self.events,
                "committed": self.committed, "replayed": self.replayed, "skipped": self.skipped,
                "pending": self.pending, "running": self.running, "statuses": dict(sorted(self.statuses.items())),
                "evidence_class": self.evidence_class, "ok": self.ok, "mismatches": list(self.mismatches)}


def check_events(rows: Sequence[Mapping[str, Any]], attempts: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, str]]:
    """Problems in the event log: contiguity, the hash chain, known names, and each attempt's lifecycle order."""
    import json

    from .queue import EVENTS, event_hash

    problems: list[tuple[str, str]] = []
    previous: str | None = None
    per_attempt: dict[str, list[str]] = {}
    for index, row in enumerate(rows, start=1):
        if row["seq"] != index:
            problems.append(("run_events.seq", f"event {row['seq']} breaks the contiguous sequence at {index}"))
            break
        payload = json.loads(row["payload_json"])
        if row["event"] not in EVENTS:
            problems.append(("run_events.event", f"unknown event {row['event']!r} at {index}"))
        if event_hash(row["seq"], row["event"], row["attempt_id"], payload, previous) != row["record_sha256"]:
            problems.append(("run_events.record_sha256", f"event {index} does not match the hash chain"))
            break
        previous = row["record_sha256"]
        if row["attempt_id"] is not None:
            per_attempt.setdefault(row["attempt_id"], []).append(row["event"])
    if rows and rows[0]["event"] != "run_started":
        problems.append(("run_events.run_started", "the log does not begin with run_started"))
    for attempt_id, attempt in attempts.items():
        events = per_attempt.get(attempt_id, [])
        positions = [LIFECYCLE.index(name) for name in events if name in LIFECYCLE]
        if events[:2] != ["episode_claimed", "attempt_started"]:
            problems.append((f"attempt:{attempt_id}", "an attempt starts with episode_claimed and attempt_started"))
        elif positions != sorted(positions) or len(set(events)) != len(events):
            problems.append((f"attempt:{attempt_id}", f"events out of lifecycle order: {events}"))
        finished = events.count("attempt_finished")
        committed = events.count("episode_committed")
        if attempt["state"] == "running" and (finished or committed):
            problems.append((f"attempt:{attempt_id}", "a running attempt has a finishing event"))
        if attempt["state"] != "running" and finished != 1:
            problems.append((f"attempt:{attempt_id}", "a finished attempt has exactly one attempt_finished"))
        if (attempt["state"] == "committed") != (committed == 1):
            problems.append((f"attempt:{attempt_id}", "episode_committed is written exactly for the committed attempt"))
    return problems


def replay_queue(root: str | Path, suite: PlumblineSuite, *, backup: str | Path | None = None,
                 backup_sha256: str | None = None, context_factory: Any = None) -> QueueReplayReport:
    """Replay every committed episode from a validated queue snapshot (module docstring). Read-only."""
    import json
    import shutil
    import tempfile

    from .queue import BackupRefused, open_readonly, sha256_file, verify_backup

    root = Path(root)
    report = QueueReplayReport(root.name)
    try:
        experiment = load_experiment_manifest(root / "experiment.json")
    except (OSError, ValueError, StrictJSONError) as exc:
        report.fail("experiment.json", f"the experiment manifest is unreadable: {type(exc).__name__}")
        return report
    report.evidence_class = experiment.evidence_class
    if backup is None:
        try:
            checkpoint = strict_json_loads((root / "checkpoints" / "checkpoint.json").read_text(encoding="utf-8"))
            backup = root / checkpoint["queue_backup"]["relative_path"]
            backup_sha256 = checkpoint["queue_backup"]["sha256"]
        except (OSError, KeyError, TypeError, StrictJSONError):
            report.fail("checkpoint.json", "no local checkpoint names a queue backup to replay")
            return report
    try:
        verified = verify_backup(backup, experiment_sha256=experiment.sha256, sha256=backup_sha256)
    except BackupRefused as exc:
        report.fail("queue_backup", str(exc))
        return report
    report.backup_sha256 = verified["sha256"]
    with tempfile.TemporaryDirectory(prefix="plumbline-replay-") as temporary:
        copy = Path(temporary) / "queue.sqlite"
        shutil.copyfile(backup, copy)
        connection = open_readonly(copy)
        try:
            rows = connection.execute("SELECT * FROM run_events ORDER BY seq").fetchall()
            attempts = {row["attempt_id"]: dict(row) for row in connection.execute("SELECT * FROM attempts")}
            episodes = [dict(row) for row in connection.execute("SELECT * FROM episodes ORDER BY created_seq")]
            artifacts: dict[str, list[dict[str, Any]]] = {}
            for row in connection.execute("SELECT * FROM artifacts ORDER BY attempt_id, logical_name"):
                artifacts.setdefault(row["attempt_id"], []).append(dict(row))
        finally:
            connection.close()
    report.events = len(rows)
    for field_name, message in check_events(rows, attempts):
        report.fail(field_name, message)
    committed_events = {json.loads(row["payload_json"])["episode_id"]: json.loads(row["payload_json"])
                        for row in rows if row["event"] == "episode_committed"}
    report.running = sum(1 for attempt in attempts.values() if attempt["state"] == "running")
    for episode in episodes:
        episode_id = episode["episode_id"]
        if episode["state"] != "committed":
            report.pending += 1
            continue
        report.committed += 1
        chosen = [attempt for attempt in attempts.values() if attempt["episode_id"] == episode_id
                  and attempt["state"] == "committed"]
        if len(chosen) != 1 or chosen[0]["attempt"] != episode["committed_attempt"]:
            report.fail("attempts.committed", "a committed episode has exactly one committed attempt", episode_id)
            continue
        attempt = chosen[0]
        status = json.loads(attempt["evidence_json"] or "{}").get("status")
        report.statuses[status] = report.statuses.get(status, 0) + 1
        event = committed_events.get(episode_id)
        if event is None or event.get("result_sha256") != episode["result_sha256"]:
            report.fail("run_events.episode_committed", "the commit event does not name the committed result", episode_id)
        files = artifacts.get(attempt["attempt_id"], [])
        record_entry = next((item for item in files if item["logical_name"] == "record"), None)
        if record_entry is None:
            report.fail("artifacts.record", "the committed attempt indexes no record", episode_id)
            continue
        problem = None
        for item in files:
            path = root / item["relative_path"]
            if not path.is_file() or path.stat().st_size != item["bytes"] or sha256_file(path) != item["sha256"]:
                problem = item["relative_path"]
                break
        if problem is not None:
            report.fail(f"artifacts:{problem}", "a committed artifact is missing or differs from its hash", episode_id)
            continue
        record_path = root / record_entry["relative_path"]
        try:
            record = read_record(record_path)
        except ReplayMismatch as exc:
            report.fail(exc.field, str(exc), episode_id)
            continue
        if record.record_sha256 != episode["result_sha256"] or record.episode_id != episode_id:
            report.fail("result_sha256", "the committed record does not hash to the episode's result", episode_id)
            continue
        if record.status != status:
            report.fail("status", "the record's status differs from the committed attempt's", episode_id)
            continue
        published = root / "records" / f"{episode_id}.json"
        if not published.is_file() or sha256_file(published) != record_entry["sha256"]:
            report.fail(f"records:{episode_id}", "the published record is missing or differs from the committed one",
                        episode_id)
        try:
            outcome = replay_record(root, record, suite, context_factory=context_factory)
        except ReplayMismatch as exc:
            report.fail(exc.field, str(exc), episode_id)
            continue
        replay_sha = canonical_hash({"record_sha256": record.record_sha256, "status": outcome["status"],
                                     "replayed": outcome["replayed"]})
        if replay_sha != attempt["replay_sha256"]:
            report.fail("replay_sha256", "replay re-derived a different verification result", episode_id)
            continue
        if outcome["replayed"]:
            report.replayed += 1
        else:
            report.skipped += 1
    if report.committed == 0 and not report.mismatches:
        report.fail("episodes", "no committed episode to replay")
    return report


__all__ = [
    "LIFECYCLE",
    "QueueReplayReport",
    "check_events",
    "replay_queue",
    "verify_record_file",
    "REFERENCE_FAILURE",
    "ReplayMismatch",
    "ReplayReport",
    "grade_null",
    "null_status",
    "read_record",
    "reference_oracle",
    "replay_experiment",
    "replay_record",
]
