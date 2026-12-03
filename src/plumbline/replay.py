"""Read-only recorded-state oracle replay of Plumbline episode and control records.

``replay_record`` re-derives one record from its evidence alone:

1. the record parses strictly and its ``record_sha256`` (when stored) matches;
2. the experiment manifest at the root hashes to the record's
   ``manifest_sha256`` and names the same suite;
3. the episode key re-derives from the manifest (a changed task, mode,
   condition, trial, seed, model, or configuration fails at that key field);
4. every linked child record still matches (exact files and append-only
   prefixes), failing at the exact path;
5. the state oracle is recomputed: a null control from fresh snapshots and an
   empty journal view; an agent or reference record from its Waypoint unit,
   re-derived by ``capture_unit`` (recorded model turns and sandbox results,
   a fresh in-memory store, the hash-checked evidence artifact for sandbox
   units), then graded again; the result must equal the recorded one in every
   field, or the first differing field is named.

Replay starts no server, opens no network socket, launches no sandbox or tool
process, writes no file or persistent memory, and repeats no external effect.
Timing, resource, queue, and Drive-lag samples are never part of a record's
semantic fields.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.json_utils import StrictJSONError, strict_json_loads
from waypoint.manifest import load_run_manifest

from .adapters import AgentRunRecord, CaptureMismatch, capture_unit, environment_for
from .manifest import LinkMismatch, load_experiment_manifest, oracle_status, verify_links
from .oracles import JournalView, OracleResult, StateOracle, first_difference
from .suite import PlumblineSuite
from .types import ControlKind, EpisodeKey, EpisodeRecord

REFERENCE_FAILURE = "reference_control_failed: the positive control did not pass its oracle"
NO_ORACLE_STATUSES = ("untested", "unsupported", "ineligible", "did_not_fit", "infrastructure",
                      "infrastructure_retries_exhausted")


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
            capture = capture_unit(suite, run_dir, agent.unit_result(), run_manifest, context_factory=context_factory)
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


__all__ = [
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
