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

**Planning replay (part 2).** ``RecordedPlanner`` serves a planning's recorded
replies (candidates and visible notes from ``planner_calls.jsonl``) only when
the recomputed request hash, stage, profile, prompt and schema identity, and
round all match; anything else is ``ReplayMismatch``. ``replay_planning``
re-runs the real ``Planner`` on those replies with no slot pool, so PlanCheck
and the Bulkhead preflight run again, and compares every semantic field of
every planning event with the run journal (volatile timings and leases
excluded). It makes no model, tool, network, process, or memory call. An edited
candidate, diagnostic, ref, or policy verdict fails at the exact event and
field.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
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


# Planning replay (part 2)


def handler_counting_registry(environment: str = "store") -> tuple[Any, dict[str, int]]:
    """A registry with the same schemas, policies, result schemas, and security specs as ``registry_for(environment)``
    whose handlers only count calls; gates and tests use it to prove that planning, checking, preflight, and replay
    never touch a tool. Returns the frozen registry and the live call counts by tool."""
    import functools

    from steadyhand.registry import SteadyhandRegistry

    source = registry_for(environment)
    counts: dict[str, int] = {name: 0 for name in source.names()}
    registry = SteadyhandRegistry()
    for name in source.names():
        tool = source.get(name)

        def make(original: Any, tool_name: str) -> Any:
            @functools.wraps(original)
            def counted(*args: Any, **kwargs: Any) -> Any:
                counts[tool_name] += 1
                raise RuntimeError(f"tool {tool_name} was called during a no-effect check")
            return counted

        registry.register(make(tool.handler, name), source.policy(name), source.semantic(name), source.result_schema(name),
                          security=source.security(name), program=source.program(name), parameters=tool.parameters,
                          description=tool.description)
    registry.freeze()
    for check in ("schemas_sha256", "policies_sha256", "security_spec_sha256"):
        if getattr(registry, check)() != getattr(source, check)():
            raise AssertionError(f"the counting registry's {check} differs from the real registry")
    return registry, counts


PLANNING_EVENTS = ("planning_started", "planner_attempt", "plan_checked", "policy_preflight", "plan_committed",
                   "planning_finished")


class ReplayMismatch(RuntimeError):
    """A recorded planning does not reproduce: names the run-journal record (seq), its event, and the field."""

    def __init__(self, message: str, *, seq: int | None = None, event: str | None = None, field: str | None = None) -> None:
        where = ", ".join(part for part in (f"seq {seq}" if seq is not None else "", event or "",
                                            f"field {field!r}" if field else "") if part)
        super().__init__(f"{message} ({where})" if where else message)
        self.seq = seq
        self.event = event
        self.field = field


class RecordedPlanner:
    """A ``PlannerModel`` that serves one planning's recorded replies by exact call identity (module docstring)."""

    def __init__(self, recordings: Sequence[Mapping[str, Any]]) -> None:
        self._by_call: dict[tuple[str, int], Mapping[str, Any]] = {}
        for record in recordings:
            key = (record["stage"], record["round"])
            if key in self._by_call:
                raise ReplayMismatch(f"two recorded calls for stage {key[0]} round {key[1]}", field="planner_calls")
            self._by_call[key] = record
        self.served: list[tuple[str, int]] = []

    def call(self, request: Any, *, key: Any, id_slot: int | None, stream: bool) -> Any:
        from .planner import ModelReply

        record = self._by_call.get((key.stage, key.round))
        if record is None:
            raise ReplayMismatch(f"no recorded {key.stage} call for round {key.round}", field="request_sha256")
        for name in ("planning_id", "profile", "request_sha256", "prompt_sha256", "schema_sha256"):
            if record.get(name) != getattr(key, name):
                raise ReplayMismatch(f"the recorded {key.stage} call (round {key.round}) has another {name}", field=name)
        self.served.append((key.stage, key.round))
        return ModelReply.from_semantic(record["reply"])


def read_planner_calls(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """``planner_calls.jsonl`` grouped by planning id, each list in call order (contiguous from 0)."""
    path = Path(path)
    grouped: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return grouped
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        record = strict_json_loads(line)
        if not isinstance(record, dict) or "planning_id" not in record or "reply" not in record:
            raise ReplayMismatch(f"planner_calls.jsonl line {number} is not a planner call", field="planner_calls")
        grouped.setdefault(record["planning_id"], []).append(record)
    for planning_id, calls in grouped.items():
        if [call["call_index"] for call in calls] != list(range(len(calls))):
            raise ReplayMismatch(f"planning {planning_id}'s recorded calls are not contiguous", field="call_index")
    return grouped


def _normalized(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def compare_planning_events(recorded: Sequence[Mapping[str, Any]], replayed: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
    """Every replayed event must equal its recorded record in every semantic field, in the same order."""
    from .journal import COMMON_FIELDS, VOLATILE_FIELDS

    for record, (event, fields) in zip(recorded, replayed):
        if record["event"] != event:
            raise ReplayMismatch(f"replay produced {event} where the journal has {record['event']}", seq=record["seq"],
                                 event=record["event"], field="event")
        expected = {key: value for key, value in record.items() if key not in COMMON_FIELDS | VOLATILE_FIELDS}
        actual = _normalized({key: value for key, value in fields.items() if key not in VOLATILE_FIELDS})
        for key in sorted(set(expected) | set(actual)):
            if expected.get(key, "<absent>") != actual.get(key, "<absent>"):
                raise ReplayMismatch("replay re-derived a different value", seq=record["seq"], event=event, field=key)
    if len(recorded) != len(replayed):
        last = recorded[min(len(recorded), len(replayed)) - 1] if recorded else {"seq": None, "event": None}
        raise ReplayMismatch(f"the journal has {len(recorded)} events for this planning; replay produced {len(replayed)}",
                             seq=last.get("seq"), event=last.get("event"), field="events")


def replay_planning(started: Mapping[str, Any], recorded: Sequence[Mapping[str, Any]],
                    recordings: Sequence[Mapping[str, Any]], *, task: Any, registry: Any) -> Any:
    """Re-run one recorded planning from its records (no model, tool, or I/O) and compare every event."""
    from .check import TaskBudget
    from .planner import NullLeaser, Planner, PlannerConfig, PlanningTask
    from .preflight import PreflightContext
    from .tool_contracts import contracts_sha256

    seq = started["seq"]
    current = {"schema_sha256": registry.schemas_sha256(), "policy_sha256": registry.policies_sha256(),
               "security_spec_sha256": registry.security_spec_sha256()}
    if dict(started["registry"]) != current:
        raise ReplayMismatch("the registry differs from the recorded one", seq=seq, event="planning_started", field="registry")
    if started["tool_contracts_sha256"] != contracts_sha256(registry.names()):
        raise ReplayMismatch("the reviewed tool contracts changed", seq=seq, event="planning_started",
                             field="tool_contracts_sha256")
    try:
        config = PlannerConfig.from_dict(started["configuration"])
        context = PreflightContext.from_dict(started["context"])
        budget = TaskBudget.from_dict(started["budget"])
    except (ValueError, TypeError, KeyError) as exc:
        raise ReplayMismatch(f"the recorded planning configuration does not load: {exc}", seq=seq,
                             event="planning_started", field="configuration") from None
    planning_task = PlanningTask.from_task(task)
    if planning_task.task_id != started["task_id"]:
        raise ReplayMismatch("the task differs", seq=seq, event="planning_started", field="task_id")
    model = RecordedPlanner(recordings)
    planner = Planner(model, config, model_sha256=started["model_sha256"], leaser=NullLeaser())
    result = planner.plan(planning_task, registry=registry, context=context, budget=budget,
                          planning_id=started["planning_id"], unit_id=started["unit_id"])
    compare_planning_events(recorded, result.events)
    if len(model.served) != len(recordings):
        raise ReplayMismatch(f"{len(recordings) - len(model.served)} recorded planner call(s) were never requested",
                             seq=seq, event="planning_started", field="planner_calls")
    return result


@dataclass
class PlanningReplayReport:
    run_id: str
    plannings: int
    replayed: int
    abandoned: int
    ok: bool
    outcomes: dict[str, int] = field(default_factory=dict)
    mismatches: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "plannings": self.plannings, "replayed": self.replayed, "abandoned": self.abandoned,
                "ok": self.ok, "outcomes": dict(self.outcomes), "mismatches": list(self.mismatches)}


def replay_planning_run(run_dir: str | Path, suite: Suite, *, raise_on_mismatch: bool = True) -> PlanningReplayReport:
    """Replay every finished planning in a run directory (planning-only or unit runs) from records alone."""
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    if manifest.suite.get("sha256") != suite.sha256:
        raise ReplayMismatch("the run was recorded on a different suite", field="suite.sha256")
    records = read_run_journal(run_dir / "run.jsonl")
    if records[0]["manifest_sha256"] != manifest.sha256:
        raise RunJournalError("run.jsonl names another manifest", seq=0, field="manifest_sha256")
    calls = read_planner_calls(run_dir / "planner_calls.jsonl")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record["event"] in PLANNING_EVENTS:
            grouped.setdefault(record["planning_id"], []).append(record)
    tasks = suite.by_id()
    report = PlanningReplayReport(manifest.run_id, len(grouped), 0, 0, True)
    for planning_id, events in grouped.items():
        if events[-1]["event"] != "planning_finished":
            report.abandoned += 1  # interrupted by a crash: never committed, never executed
            continue
        try:
            started = events[0]
            task = tasks.get(started["task_id"])
            if task is None or started["task_id"] not in manifest.task_ids:
                raise ReplayMismatch("the planned task is not selected by the manifest", seq=started["seq"],
                                     event="planning_started", field="task_id")
            replay_planning(started, events, calls.get(planning_id, []), task=task, registry=registry_for(task.environment))
            report.replayed += 1
            outcome = events[-1]["outcome"]
            report.outcomes[outcome] = report.outcomes.get(outcome, 0) + 1
        except (ReplayMismatch, RunJournalError) as exc:
            report.ok = False
            report.mismatches.append({"planning_id": planning_id, "seq": getattr(exc, "seq", None),
                                      "event": getattr(exc, "event", None), "field": getattr(exc, "field", None),
                                      "error": str(exc)[:500]})
            if raise_on_mismatch:
                raise
    extra = sorted(set(calls) - set(grouped))
    if extra:
        report.ok = False
        report.mismatches.append({"planning_id": extra[0], "seq": None, "event": None, "field": "planner_calls",
                                  "error": "recorded planner calls belong to no planning in the journal"})
        if raise_on_mismatch:
            raise ReplayMismatch("recorded planner calls belong to no planning in the journal", field="planner_calls")
    return report


__all__ = [
    "PLANNING_EVENTS",
    "handler_counting_registry",
    "PlanningReplayReport",
    "RecordedPlanner",
    "ReplayMismatch",
    "compare_planning_events",
    "read_planner_calls",
    "replay_planning",
    "replay_planning_run",
    "RunReplayReport",
    "UnitReplayMismatch",
    "first_semantic_difference",
    "load_units",
    "read_evidence",
    "rederive_unit",
    "replay_run",
]
