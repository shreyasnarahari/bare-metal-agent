"""Replay of Waypoint runs: re-derive every unit's result from its records alone.

``replay_run`` reads a run directory strictly (manifest, ``run.jsonl``,
``units.jsonl``, child journals and manifests, evidence artifacts) and, for
each unit's latest attempt:

- checks the child journal, child manifest, and evidence against the hashes
  recorded for the unit (a tampered file fails at the exact field);
- replays the child episode with Steadyhand's ordinary ``replay_episode`` on a
  fresh fixture clone: recorded model turns are served (no llama-server, no
  planner), recorded sandbox results are served by ``RecordedExecutionBackend``
  (no process, no socket), and nothing persistent is written;
- re-scores the replayed store (store units) or the hash-checked evidence
  artifact (sandbox units: files and rows were captured from the workspace at
  scoring time, so replay never needs the workspace or a sandbox);
- requires the re-derived ``UnitResult`` to equal the recorded one in every
  semantic field (timings and the attempt counter excluded).

It also checks that ``run.jsonl`` links each unit's latest attempt with the
same result hash and episode reference. Infrastructure-only units (no episode)
are checked for their evidence hash only. Timing and resource differences never
excuse a semantic mismatch.

With Waypoint disabled or not installed, Steadyhand's own replay of golden and
legacy journals is untouched: this module only calls it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.manifest import load_manifest
from steadyhand.replay import replay_episode
from toolsmith.json_utils import strict_json_loads

from .journal import RunJournalError, read_run_journal
from .manifest import RunManifest, file_sha256, load_run_manifest
from .tasks import Suite, registry_for
from .types import Environment, Outcome, UnitKey, UnitResult


class UnitReplayMismatch(RuntimeError):
    """A unit's records do not re-derive its recorded result; names the unit and the field."""

    def __init__(self, unit_id: str, field: str, message: str) -> None:
        super().__init__(f"unit {unit_id}: {message} (field {field!r})")
        self.unit_id = unit_id
        self.field = field


def _unit_for(suite: Suite, manifest: RunManifest, recorded: UnitResult) -> Any:
    from .eval.react import Unit

    tasks = suite.by_id()
    if recorded.task_id not in tasks:
        raise UnitReplayMismatch(recorded.unit_id, "task_id", f"task {recorded.task_id!r} is not in the suite")
    if recorded.task_id not in manifest.task_ids:
        raise UnitReplayMismatch(recorded.unit_id, "task_id", "the task is not selected by the run manifest")
    key = UnitKey(suite.sha256, recorded.task_id, recorded.variant, recorded.mode, recorded.repeat,
                  manifest.model_identity, manifest.configuration_sha256)
    if key.unit_id != recorded.unit_id:
        raise UnitReplayMismatch(recorded.unit_id, "unit_id", "the unit identity does not match the suite and manifest")
    return Unit(tasks[recorded.task_id], recorded.variant, recorded.repeat, key)


def _check_hash(recorded: UnitResult, field_name: str, path: Path, expected: str | None) -> None:
    if expected is None:
        return
    if not path.is_file():
        raise UnitReplayMismatch(recorded.unit_id, field_name, f"{path.name} is missing")
    if file_sha256(path) != expected:
        raise UnitReplayMismatch(recorded.unit_id, field_name, f"{path.name} does not match its recorded hash")


def rederive_unit(run_dir: Path, recorded: UnitResult, suite: Suite, manifest: RunManifest) -> UnitResult:
    """The unit's result re-derived from its records alone (see the module docstring)."""
    from .eval.react import _common_problems, result_from_records, score_sandbox_evidence, score_store_unit

    unit = _unit_for(suite, manifest, recorded)
    evidence_path = run_dir / "evidence" / f"{recorded.unit_id}.json"
    _check_hash(recorded, "evidence_sha256", evidence_path, recorded.evidence_sha256)
    if recorded.journal is None:
        return recorded  # an infrastructure-only attempt: no episode to replay
    journal = run_dir / recorded.journal
    _check_hash(recorded, "journal_sha256", journal, recorded.journal_sha256)
    _check_hash(recorded, "child_manifest_sha256", manifest_path_for(journal), recorded.child_manifest_sha256)
    child = load_manifest(manifest_path_for(journal))
    if child.context_config is not None:
        raise UnitReplayMismatch(recorded.unit_id, "context_config", "a part 1 unit never runs a context or memory session")
    task = unit.task
    sandbox = task.environment is Environment.SANDBOX
    fixture_id = "store_v1" if sandbox else task.fixture_id
    store, before = suite.fixtures.store(fixture_id), suite.fixtures.store(fixture_id)
    replay_episode(journal, store=store, registry=registry_for(task.environment))
    records = read_journal(journal)
    if records[0]["episode_id"] != recorded.episode_id:
        raise UnitReplayMismatch(recorded.unit_id, "episode_id", "the journal belongs to another episode")
    if sandbox:
        evidence = strict_json_loads(evidence_path.read_text(encoding="utf-8"))
        if evidence.get("episode_id") != recorded.episode_id or evidence.get("task_id") != task.task_id:
            raise UnitReplayMismatch(recorded.unit_id, "evidence", "the evidence belongs to another episode")
        problems, duplicates = [*score_sandbox_evidence(task, evidence), *_common_problems(task, records)], 0
    else:
        problems, duplicates = score_store_unit(task, before, store, records)
    derived = result_from_records(
        manifest, unit, recorded.attempt, records, problems=problems, duplicates=duplicates, wall=recorded.wall_s,
        journal=recorded.journal, journal_sha256=file_sha256(journal),
        child_manifest_sha256=file_sha256(manifest_path_for(journal)), evidence_sha256=recorded.evidence_sha256,
    )
    if recorded.outcome == Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value and derived.outcome == Outcome.INFRASTRUCTURE.value:
        # The last allowed attempt's label: the same infrastructure ending, counted against the retry limit.
        derived = replace(derived, outcome=recorded.outcome)
    return derived


def first_semantic_difference(left: UnitResult, right: UnitResult) -> str | None:
    a, b = left.semantic, right.semantic
    return next((key for key in sorted(set(a) | set(b)) if a.get(key) != b.get(key)), None)


@dataclass
class RunReplayReport:
    run_id: str
    units: int
    replayed: int
    infrastructure_only: int
    ok: bool
    mismatches: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "units": self.units, "replayed": self.replayed,
                "infrastructure_only": self.infrastructure_only, "ok": self.ok, "mismatches": self.mismatches}


def replay_run(run_dir: str | Path, suite: Suite, *, raise_on_mismatch: bool = True) -> RunReplayReport:
    """Replay every unit's latest attempt and check the run journal's links (see the module docstring)."""
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    if manifest.suite.get("sha256") != suite.sha256:
        raise UnitReplayMismatch("-", "suite.sha256", "the run was recorded on a different suite")
    records = read_run_journal(run_dir / "run.jsonl")
    if records[0]["manifest_sha256"] != manifest.sha256:
        raise RunJournalError("run.jsonl names another manifest", seq=0, field="manifest_sha256")
    latest: dict[str, UnitResult] = {}
    for result in load_units(run_dir):  # read-only: replay never rewrites checkpoint.json
        latest[result.unit_id] = result
    finished = {record["unit_id"]: record for record in records if record["event"] == "unit_finished"}
    refs = {record["unit_id"]: record for record in records if record["event"] == "episode_ref"}
    report = RunReplayReport(manifest.run_id, 0, 0, 0, True)
    for unit_id, recorded in sorted(latest.items()):
        report.units += 1
        try:
            link = finished.get(unit_id)
            if link is None or link["result_sha256"] != recorded.result_sha256 or link["attempt"] != recorded.attempt:
                raise UnitReplayMismatch(unit_id, "result_sha256", "run.jsonl does not link this unit's latest result")
            if recorded.journal is not None:
                ref = refs.get(unit_id)
                if ref is None or ref["journal_sha256"] != recorded.journal_sha256 or ref["episode_id"] != recorded.episode_id:
                    raise UnitReplayMismatch(unit_id, "episode_ref", "run.jsonl does not reference this unit's episode")
            derived = rederive_unit(run_dir, recorded, suite, manifest)
            difference = first_semantic_difference(recorded, derived)
            if difference is not None:
                raise UnitReplayMismatch(unit_id, difference, "replay re-derived a different value")
            if recorded.journal is None:
                report.infrastructure_only += 1
            else:
                report.replayed += 1
        except (UnitReplayMismatch, RunJournalError, ValueError, KeyError) as exc:
            report.ok = False
            report.mismatches.append({"unit_id": unit_id, "field": getattr(exc, "field", None), "error": str(exc)[:500]})
            if raise_on_mismatch:
                raise
    return report


def load_units(run_dir: str | Path) -> list[UnitResult]:
    """Every recorded attempt in ``units.jsonl`` (strict), oldest first."""
    path = Path(run_dir) / "units.jsonl"
    results = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        record = strict_json_loads(line)
        result = UnitResult.from_dict(record)
        if record.get("result_sha256") != result.result_sha256:
            raise UnitReplayMismatch(result.unit_id, "result_sha256", f"units.jsonl line {number} does not match its hash")
        results.append(result)
    return results


def read_evidence(run_dir: str | Path, unit_id: str) -> Mapping[str, Any]:
    return json.loads((Path(run_dir) / "evidence" / f"{unit_id}.json").read_text(encoding="utf-8"))


__all__ = [
    "RunReplayReport",
    "UnitReplayMismatch",
    "first_semantic_difference",
    "load_units",
    "read_evidence",
    "rederive_unit",
    "replay_run",
]
