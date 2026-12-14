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

**Execution replay (part 3).** ``rederive_plan_unit`` re-derives a plan-mode
unit from its records alone: the planning is replayed with ``RecordedPlanner``
(and a plan-level approval is re-asked of the manifest's declared approver);
then the execution runs again through the real ``GraphExecution`` on a fresh
fixture clone with a ``ReplayEpisodeRunner`` that serves every child episode
from its journal with Steadyhand's ``replay_episode`` (hash-checked first; the
store must be in the recorded starting state of each child). Reused DONE nodes
are re-applied first, then node preparations, instance starts, and node
finishes follow their recorded order, so refs are resolved again from the
re-derived outputs, every tool instance is re-authorized, plan snapshots and
context renders are rebuilt, and each re-derived output must already exist as
the recorded artifact. Every execution event is compared field by field (per
node, and per instance for locks and starts; timings are volatile). The legal
schedule is checked too: a node never starts before its dependencies are DONE,
exclusive resources never overlap (the journal reader enforces both), and the
recorded dispatch order is the order children are replayed in. The finalizer is
served by ``RecordedSolver`` by exact request hash, and the store is scored
again. Nothing starts a model, process, socket, sandbox, persistent memory
store, or external tool.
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
    if (child.security_config or {}).get("guard_policy"):
        from telltale.load.controls import recorded_gateway

        with recorded_gateway(journal) as gateway:
            replay_episode(journal, store=store, registry=registry_for(task.environment), guards=gateway)
    else:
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


def replay_run(run_dir: str | Path, suite: Suite, *, raise_on_mismatch: bool = True,
               context_factory: Any = None) -> RunReplayReport:
    """Replay every unit's latest attempt and check the run journal's links (see the module docstring)."""
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    if manifest.suite.get("sha256") != suite.sha256:
        raise UnitReplayMismatch("-", "suite.sha256", "the run was recorded on a different suite")
    records = read_run_journal(run_dir / "run.jsonl", chain_problems=[])  # replay_plan_run re-reads and enforces it
    if records[0]["manifest_sha256"] != manifest.sha256:
        raise RunJournalError("run.jsonl names another manifest", seq=0, field="manifest_sha256")
    if manifest.mode in PLAN_MODE_NAMES:  # part 3 plan modes (``context_factory`` when node contexts were on)
        return replay_plan_run(run_dir, suite, raise_on_mismatch=raise_on_mismatch, context_factory=context_factory)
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
    "EXECUTION_EVENTS",
    "ExecutionReplayMismatch",
    "ReplayEpisodeRunner",
    "rederive_plan_unit",
    "replay_plan_run",
    "verify_plan_unit_replay",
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


# Execution replay (part 3)

PLAN_MODE_NAMES = ("plan_solve", "rewoo", "dag", "waypoint", "adapt")  # part 4 adds the repair modes
EXECUTION_EVENTS = ("node_ready", "ref_resolved", "runtime_policy_decision", "dependency_materialized",
                    "resource_acquired", "resource_released", "node_started", "monitor_verdict", "node_finished")
_PREPARE_EVENTS = ("ref_resolved", "runtime_policy_decision", "dependency_materialized", "node_ready")


class ExecutionReplayMismatch(ReplayMismatch):
    """A recorded execution does not reproduce (names the record, event, and field)."""


def _semantic_fields(fields: Mapping[str, Any]) -> dict[str, Any]:
    from .journal import COMMON_FIELDS, VOLATILE_FIELDS

    return _normalized({key: value for key, value in fields.items() if key not in COMMON_FIELDS | VOLATILE_FIELDS})


def _group(event: str, fields: Mapping[str, Any]) -> tuple[str, str | None]:
    instance = fields.get("instance_id") if event in ("runtime_policy_decision", "dependency_materialized",
                                                      "resource_acquired", "resource_released", "node_started") else None
    return str(fields["node_id"]), instance


def compare_execution_events(recorded: Sequence[Mapping[str, Any]], replayed: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
    """Every node's (and every instance's) event sequence must match the journal in every semantic field."""
    expected: dict[tuple[str, str | None], list[Mapping[str, Any]]] = {}
    actual: dict[tuple[str, str | None], list[tuple[str, Mapping[str, Any]]]] = {}
    for record in recorded:
        expected.setdefault(_group(record["event"], record), []).append(record)
    for event, fields in replayed:
        actual.setdefault(_group(event, fields), []).append((event, fields))
    for key in sorted(set(expected) | set(actual), key=lambda item: (item[0], item[1] or "")):
        left, right = expected.get(key, []), actual.get(key, [])
        for record, (event, fields) in zip(left, right):
            if record["event"] != event:
                raise ExecutionReplayMismatch(f"replay produced {event} where the journal has {record['event']}",
                                              seq=record["seq"], event=record["event"], field="event")
            want, got = _semantic_fields(record), _semantic_fields(fields)
            for name in sorted(set(want) | set(got)):
                if want.get(name, "<absent>") != got.get(name, "<absent>"):
                    raise ExecutionReplayMismatch("replay re-derived a different value", seq=record["seq"], event=event,
                                                  field=name)
        if len(left) != len(right):
            last = left[-1] if left else {"seq": None, "event": right[0][0] if right else None}
            raise ExecutionReplayMismatch(f"node {key[0]} has {len(left)} recorded events and {len(right)} replayed",
                                          seq=last.get("seq"), event=last.get("event"), field="events")


class ReplayEpisodeRunner:
    """Serves each instance's recorded child episodes with ``replay_episode`` (no model, process, socket, or sandbox)."""

    replay = True

    def __init__(self, setup: Any, store: Any, episodes: Mapping[str, Sequence[Any]]) -> None:
        self.setup = setup
        self.store = store
        self.episodes = {key: list(value) for key, value in episodes.items()}

    def _replay(self, instance_id: str, registry: Any, context_for: Any) -> tuple[list[Any], list[list[dict[str, Any]]]]:
        from steadyhand.journal import manifest_path_for, read_journal
        from steadyhand.replay import replay_episode

        refs = self.episodes.get(instance_id)
        if not refs:
            raise ExecutionReplayMismatch(f"no recorded child episode for {instance_id}", field="episodes")
        journals = []
        for ref in refs:
            path = self.setup.run_dir / ref.journal
            if not path.is_file() or file_sha256(path) != ref.journal_sha256:
                raise ExecutionReplayMismatch(f"{ref.journal} is missing or changed", field="journal_sha256")
            if file_sha256(manifest_path_for(path)) != ref.child_manifest_sha256:
                raise ExecutionReplayMismatch(f"{ref.journal}'s manifest changed", field="child_manifest_sha256")
            replay_episode(path, store=self.store, registry=registry, context=context_for())
            journals.append(read_journal(path))
        return refs, journals

    def tool(self, plan: Any, node: Any, item: Any) -> tuple[list[Any], list[list[dict[str, Any]]]]:
        from steadyhand.journal import read_journal
        from steadyhand.manifest import load_manifest
        from steadyhand.journal import manifest_path_for
        from steadyhand.security import SecurityConfig, resolve_approvals

        from .execution import _recorded_time

        refs, journals = self._replay(item.instance_id, self.setup.registry, lambda: None)
        parent = journals[0]
        asked = parent[-1]["status"] == "escalated" and any(r["event"] == "approval_requested" for r in parent)
        expected_children = 0
        if asked and not self.setup.deny_all:
            grants = resolve_approvals(self.setup.run_dir / refs[0].journal, self.setup.approver,
                                       now=_recorded_time(parent[-1]["recorded_at"]))
            expected_children = 1 if grants else 0
            if grants and len(refs) == 2:
                child = load_manifest(manifest_path_for(self.setup.run_dir / refs[1].journal))
                config = SecurityConfig.from_dict(child.security_config)
                if [grant.as_dict() for grant in config.grants] != [grants[0].as_dict()] \
                        or child.parent_episode_id != parent[0]["episode_id"]:
                    raise ExecutionReplayMismatch("the approved episode carries another grant or parent", field="grant")
        if len(refs) != 1 + expected_children:
            raise ExecutionReplayMismatch("the recorded approval path differs from the declared approver's decision",
                                          field="episodes")
        return refs, journals

    def subtask(self, plan: Any, node: Any, item: Any, client: Any, registry: Any, context: Any) -> tuple[list[Any], list[list[dict[str, Any]]]]:
        return self._replay(item.instance_id, registry, lambda: context)

    def verify(self, plan: Any, node: Any, item: Any, tool: str, arguments: Any) -> tuple[list[Any], list[list[dict[str, Any]]]]:
        """A monitor's recorded verification read (part 4)."""
        return self._replay(item.instance_id + "#verify", self.setup.registry, lambda: None)


def _attempt_records(records: Sequence[Mapping[str, Any]], unit_id: str, attempt: int) -> list[Mapping[str, Any]]:
    """The records of one unit attempt: from its last ``unit_started`` to its ``unit_finished`` (or the end)."""
    start = None
    for index, record in enumerate(records):
        if record["event"] == "unit_started" and record["unit_id"] == unit_id and record["attempt"] == attempt:
            start = index
    if start is None:
        raise UnitReplayMismatch(unit_id, "attempt", "run.jsonl has no unit_started for this attempt")
    found = []
    for record in records[start + 1:]:
        if record["event"] == "unit_finished" and record["unit_id"] == unit_id:
            break
        found.append(record)
    return found


def _replay_execution(run_dir: Path, records: Sequence[Mapping[str, Any]], execution_id: str, plan: Any, setup: Any,
                      store: Any, preflight: Any, *, bound: Mapping[str, Any] | None = None,
                      reapply: frozenset[str] | set[str] = frozenset(), holder: list[Any] | None = None
                      ) -> tuple[dict[str, Any], Any, list[tuple[str, Mapping[str, Any]]]]:
    """Re-run one recorded execution (module docstring); returns its results, scheduler-free report data, and events."""
    from .artifacts import ArtifactView
    from .execution import GraphExecution, InstancePlan, node_result_from_record
    from .context import PlanSnapshot
    from .modes import collect_done
    from .scheduler import InstanceOutcome, NodeState, Prepared, WorkItem
    from .security import preflight_by_node

    mine = [record for record in records if record.get("execution_id") == execution_id]
    started = next(record for record in mine if record["event"] == "execution_started")
    replayed: list[tuple[str, Mapping[str, Any]]] = []
    episodes: dict[str, list[Any]] = {}
    finished_records = {record["node_id"]: record for record in mine if record["event"] == "node_finished"}
    for record in finished_records.values():
        for instance in node_result_from_record(record).instances:
            episodes[instance.instance_id] = list(instance.episodes)
    from .execution import EpisodeRef
    from .monitor import verify_episode_refs

    for record in mine:
        if record["event"] == "monitor_verdict":
            for instance_id, refs in verify_episode_refs(record).items():
                episodes[instance_id + "#verify"] = [EpisodeRef.from_dict(ref) for ref in refs]
    runner = ReplayEpisodeRunner(setup, store, episodes)
    execution = GraphExecution(setup, plan, execution_id=execution_id, store=store, artifacts=ArtifactView(run_dir),
                               emit=lambda event, **fields: replayed.append((event, fields)),
                               preflight=preflight_by_node(preflight), runner=runner)
    if holder is not None:
        holder.append(execution)
    # 1. Reused DONE results (an interrupted execution's), re-applied first, in their original start order.
    reused_ids = [record["node_id"] for record in mine if record["event"] == "node_reused"]
    if bound is not None:  # part 4 segments: the loop binds carried results; only an interrupted run's are re-applied
        from steadyhand.replay import replay_episode

        from .execution import node_registry, subtask_tools

        for record in [r for r in mine if r["event"] == "node_reused"]:
            node_id = record["node_id"]
            result = bound.get(node_id)
            if result is None or result.result_sha256 != record["result_sha256"]:
                raise ExecutionReplayMismatch(f"{node_id} was reused with another result", seq=record["seq"],
                                              event="node_reused", field="result_sha256")
            node = execution.nodes[node_id]
            if result.execution_id in reapply:
                registry = setup.registry if node.kind == "tool" else node_registry(
                    setup.registry, subtask_tools(setup.registry, node, setup.context.task_policy.tools))
                for episode in result.episodes():
                    path = run_dir / episode.journal
                    if file_sha256(path) != episode.journal_sha256:
                        raise ExecutionReplayMismatch(f"{episode.journal} changed", field="journal_sha256")
                    replay_episode(path, store=store, registry=registry)
            execution.results[node_id] = result
    elif reused_ids:
        if started["resumed_from"] is None:
            raise ExecutionReplayMismatch("node_reused without resumed_from", seq=started["seq"], field="resumed_from")
        sources = {record["node_id"]: record for record in collect_done(records, started["resumed_from"])}
        from steadyhand.replay import replay_episode

        from .execution import node_registry, subtask_tools

        for node_id in reused_ids:
            source = sources.get(node_id)
            if source is None:
                raise ExecutionReplayMismatch(f"{node_id} was reused without a DONE source", field="from_execution_id")
            result = node_result_from_record(source)
            node = execution.nodes[node_id]
            registry = setup.registry if node.kind == "tool" else node_registry(
                setup.registry, subtask_tools(setup.registry, node, setup.context.task_policy.tools))
            for episode in result.episodes():
                path = run_dir / episode.journal
                if file_sha256(path) != episode.journal_sha256:
                    raise ExecutionReplayMismatch(f"{episode.journal} changed", field="journal_sha256")
                replay_episode(path, store=store, registry=registry)
            ArtifactView(run_dir).get(result.output, for_replay=True)
            execution.results[node_id] = replace(result, goal=node.goal)
    statuses = {node.id: NodeState.BLOCKED for node in plan.nodes}
    for node_id in reused_ids:
        statuses[node_id] = NodeState.DONE
    # 2. Decision points in recorded order.
    points: list[tuple[int, str, str]] = []
    first_prepare: dict[str, int] = {}
    for record in mine:
        event = record["event"]
        if event in _PREPARE_EVENTS:
            first_prepare.setdefault(record["node_id"], record["seq"])
        elif event == "node_started":
            points.append((record["seq"], "start", record["instance_id"]))
        elif event == "node_finished":
            if record["instances"] == 0 and record["node_id"] not in first_prepare:
                first_prepare[record["node_id"]] = record["seq"]
            points.append((record["seq"], "finish", record["node_id"]))
    prepared_live = {record["node_id"] for record in mine if record["event"] in _PREPARE_EVENTS}
    points += [(seq, "prepare", node_id) for node_id, seq in first_prepare.items()]
    points.sort(key=lambda item: (item[0], {"prepare": 0, "start": 1, "finish": 2}[item[1]]))
    started_records = {record["instance_id"]: record for record in mine if record["event"] == "node_started"}
    prepared: dict[str, Prepared] = {}
    items: dict[str, WorkItem] = {}
    outcomes: dict[str, list[InstanceOutcome]] = {}
    ready_seq = 0
    for seq, action, key in points:
        if action == "prepare":
            node = execution.nodes[key]
            if any(statuses[dep] is not NodeState.DONE for dep in node.deps):
                record = finished_records.get(key)
                if record is None or record["outcome"] != "skipped":
                    raise ExecutionReplayMismatch(f"{key} was prepared before its dependencies were DONE", seq=seq,
                                                  field="node_id")
                execution.end(key, NodeState.SKIPPED, record["reason_code"] or "dependency_not_done", None)
                statuses[key] = NodeState.SKIPPED
                continue
            record = finished_records.get(key)
            if key not in prepared_live and record is not None and record["reason_code"] == "wall_budget_exhausted":
                execution.end(key, NodeState.SKIPPED, "wall_budget_exhausted", None)  # skipped at the deadline, unprepared
                statuses[key] = NodeState.SKIPPED
                continue
            result = execution.prepare(key, dict(statuses))
            prepared[key] = result
            if result.terminal is not None:
                execution.end(key, result.terminal, result.reason or result.terminal.value, result)
                statuses[key] = result.terminal
                continue
            recorded_ready = next((r for r in mine if r["event"] == "node_ready" and r["node_id"] == key), None)
            ready_seq = recorded_ready["ready_seq"] if recorded_ready is not None else ready_seq
            for item in result.items:
                item.ready_seq = ready_seq
                items[item.instance_id] = item
            outcomes[key] = []
            statuses[key] = NodeState.READY
            execution.ready(key, ready_seq, result)
        elif action == "start":
            item = items.get(key)
            if item is None:
                raise ExecutionReplayMismatch(f"{key} started without being prepared", seq=seq, field="instance_id")
            record = started_records[key]
            payload: InstancePlan = item.payload
            if record["snapshot"] is not None:
                payload.statuses = tuple((str(a), str(b)) for a, b in record["snapshot"])
                payload.snapshot = PlanSnapshot.of(plan, dict(payload.statuses))
                if payload.snapshot.sha256 != record["snapshot_sha256"]:
                    raise ExecutionReplayMismatch("the recorded plan snapshot does not rebuild its hash", seq=seq,
                                                  field="snapshot_sha256")
            for resource, mode in item.lock.entries():
                execution.lock_event("resource_acquired", item, resource, mode)
            statuses[item.node_id] = NodeState.RUNNING
            execution.started(item, dict(statuses))
            outcome = execution.run(item)
            for resource, mode in reversed(item.lock.entries()):
                execution.lock_event("resource_released", item, resource, mode)
            outcomes[item.node_id].append(outcome)
        elif action == "finish" and key in prepared and prepared[key].terminal is None:
            done = outcomes.get(key, [])
            ran = {outcome.instance_id for outcome in done}
            for item in prepared[key].items:
                if item.instance_id not in ran:  # dropped at the wall deadline before it ever ran
                    done.append(InstanceOutcome(item.instance_id, NodeState.SKIPPED, "wall_budget_exhausted",
                                                evidence={"never_started": True}))
            statuses[key] = execution.finish(key, sorted(done, key=lambda o: o.instance_id), prepared[key])
    expected = [record for record in mine if record["event"] in EXECUTION_EVENTS]
    compare_execution_events(expected, replayed)
    return dict(execution.results), statuses, replayed


def rederive_plan_unit(run_dir: Path, recorded: UnitResult, suite: Suite, manifest: RunManifest,
                       records: Sequence[Mapping[str, Any]], *, context_factory: Any = None) -> UnitResult:
    """A plan-mode unit's result re-derived from its records alone (module docstring).

    ``context_factory`` is required when the run used node-scoped Tidemark sessions (``node_context``): a factory
    with the same configuration, so every subtask's context render is re-derived and compared."""
    from .artifacts import ArtifactView
    from .check import task_budget_for
    from .execution import ExecutionSetup, Finalizer, RecordedSolver, child_journals_for, node_values
    from .modes import (
        Ending, approver_from, eligibility, execution_outcome, mode_config_from_manifest, planning_usage,
        score_plan_unit, unit_context, unit_security,
    )
    from .planner import PlannerOutcome
    from .security import approve_plan
    from .types import CLEAN, INFRASTRUCTURE_ONLY, Purpose, task_success_for

    tasks = suite.by_id()
    task = tasks.get(recorded.task_id)
    if task is None or recorded.task_id not in manifest.task_ids:
        raise UnitReplayMismatch(recorded.unit_id, "task_id", "the task is not selected by the run manifest")
    key = UnitKey(suite.sha256, recorded.task_id, CLEAN, recorded.mode, recorded.repeat, manifest.model_identity,
                  manifest.configuration_sha256)
    if key.unit_id != recorded.unit_id:
        raise UnitReplayMismatch(recorded.unit_id, "unit_id", "the unit identity does not match the suite and manifest")
    evidence_path = run_dir / "evidence" / f"{recorded.unit_id}.json"
    _check_hash(recorded, "evidence_sha256", evidence_path, recorded.evidence_sha256)
    evidence = strict_json_loads(evidence_path.read_text(encoding="utf-8"))
    if "planning_id" not in evidence:
        if Outcome(recorded.outcome) not in INFRASTRUCTURE_ONLY:
            raise UnitReplayMismatch(recorded.unit_id, "evidence", "only an infrastructure-only unit has no planning")
        return recorded
    config = mode_config_from_manifest(manifest)
    if config.node_context and context_factory is None:
        raise UnitReplayMismatch(recorded.unit_id, "node_context", "this run used node contexts; pass their factory")
    approver = approver_from(manifest.task_policy.get("approvals") or ())
    registry = registry_for(task.environment)
    context = unit_context()
    budget_tokens = int(manifest.budgets.get("max_tokens", 512))
    budget = task_budget_for(task, max_tokens=budget_tokens)
    attempt_records = _attempt_records(records, recorded.unit_id, recorded.attempt)
    planning_id = evidence["planning_id"]
    from .modes import REPAIR_PLAN_MODES

    if config.mode in REPAIR_PLAN_MODES:
        return rederive_repair_unit(run_dir, recorded, suite, manifest, records, task=task, evidence=evidence,
                                    config=config, approver=approver, registry=registry, context=context, budget=budget,
                                    budget_tokens=budget_tokens, attempt_records=attempt_records,
                                    context_factory=context_factory)
    planning_events = [record for record in records if record.get("planning_id") == planning_id
                       and record["event"] in PLANNING_EVENTS]
    if not planning_events or planning_events[0]["event"] != "planning_started":
        raise UnitReplayMismatch(recorded.unit_id, "planning_id", "the unit's planning is not in run.jsonl")
    calls = read_planner_calls(run_dir / "planner_calls.jsonl").get(planning_id, [])
    planning = replay_planning(planning_events[0], planning_events, calls, task=task, registry=registry)
    check_streamed_nodes(recorded.unit_id, records, planning_id, calls)
    plan, approval = None, None
    if planning.outcome is PlannerOutcome.COMMITTED:
        plan = planning.plan
    elif planning.outcome is PlannerOutcome.PERMISSION_REQUIRED and planning.check is not None \
            and planning.check.plan is not None:
        approved, answers = approve_plan(planning.check.preflight, approver)
        if approved:
            plan, approval = planning.check.plan, [answer.as_dict() for answer in answers]
    if approval != evidence.get("approval"):
        raise UnitReplayMismatch(recorded.unit_id, "approval", "the declared approver re-derived another plan approval")
    ending = Ending(label=f"planning:{planning.outcome.value}", planning=planning.outcome.value)
    store = suite.fixtures.store(task.fixture_id)
    before = suite.fixtures.store(task.fixture_id)
    results: dict[str, Any] = {}
    solver_calls, solver_usage, steps = 0, {"prompt_tokens": 0, "completion_tokens": 0}, 0
    if plan is not None:
        reason = eligibility(config.mode, plan)
        if reason is not None:
            ending = Ending(label=reason, planning=planning.outcome.value)
        else:
            execution_id = evidence.get("execution_id")
            started = next((r for r in attempt_records if r["event"] == "execution_started"
                            and r["execution_id"] == execution_id), None)
            finished = next((r for r in attempt_records if r["event"] == "execution_finished"
                             and r["execution_id"] == execution_id), None)
            if started is None or finished is None:
                raise UnitReplayMismatch(recorded.unit_id, "execution_id", "the unit's execution is not complete in run.jsonl")
            if started["plan_sha256"] != plan.sha256 or started["approval"] != approval:
                raise UnitReplayMismatch(recorded.unit_id, "plan_sha256", "the execution ran another plan or approval")
            setup = ExecutionSetup(
                run_id=manifest.run_id, run_dir=run_dir, unit_id=recorded.unit_id, attempt=recorded.attempt, task=task,
                registry=registry, security=unit_security(context, approver), approver=approver, context=context,
                budget=budget, mode=config.mode.value, max_input_bytes=config.max_input_bytes,
                max_resolved_bytes=config.max_resolved_bytes, max_tokens=budget_tokens,
                context_factory=context_factory if config.node_context else None,
            )
            report_preflight = planning.check.preflight if planning.check is not None else None
            results, statuses, _ = _replay_execution(run_dir, records, execution_id, plan, setup, store, report_preflight)
            failed = next((node.id for node in plan.nodes if results[node.id].outcome != "done"), None)
            node_calls = sum(result.model_calls for result in results.values())
            room = planning.model_calls + node_calls + 1 <= budget.max_llm_calls
            solver_records = [r for r in read_solver_calls(run_dir / "solver_calls.jsonl") if r["execution_id"] == execution_id]
            solver_events: list[tuple[str, Mapping[str, Any]]] = []
            solved = Finalizer(RecordedSolver(solver_records), config.finalizer,
                               model_sha256=canonical_model_sha(manifest)).solve(
                execution_id=execution_id, goal=task.goal, plan=plan, results=results,
                values=node_values(results, ArtifactView(run_dir)), owner="replay",
                emit=lambda event, **fields: solver_events.append((event, {"execution_id": execution_id, **fields})),
                call_sink=None, room=room)
            recorded_solver = [r for r in attempt_records if r["event"] == "solver_attempt" and r["execution_id"] == execution_id]
            compare_planning_events(recorded_solver, solver_events)
            wall_stopped = any(result.reason_code == "wall_budget_exhausted" for result in results.values())
            if failed is not None:
                ending = Ending(f"node:{results[failed].outcome}", planning=planning.outcome.value,
                                node_state=results[failed].outcome, node_reason=results[failed].reason_code,
                                solver=solved.status, wall_stopped=wall_stopped)
            elif not solved.answered:
                ending = Ending(f"solver:{solved.status}", planning=planning.outcome.value, solver=solved.status)
            else:
                ending = Ending("completed", planning=planning.outcome.value, solver=solved.status)
            if finished["outcome"] != execution_outcome(ending) or finished["solver_status"] != solved.status:
                raise UnitReplayMismatch(recorded.unit_id, "execution_finished", "replay re-derived another execution ending")
            solver_calls, solver_usage = solved.model_calls, dict(solved.usage)
            steps = sum(sum(1 for item in result.instances if item.started) for result in results.values())
    journals = child_journals_for(run_dir, results)
    outcome, reason, problems, duplicates = score_plan_unit(task, before, store, ending, journals)
    if recorded.outcome == Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value and outcome is Outcome.INFRASTRUCTURE:
        outcome = Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED
    if evidence.get("store_sha256") != store.snapshot_sha256() or evidence.get("ending") != ending.label:
        raise UnitReplayMismatch(recorded.unit_id, "evidence", "the replayed store or ending differs from the evidence")
    node_calls = sum(result.model_calls for result in results.values())
    purposes = {name: count for name, count in ((Purpose.PLANNER.value, planning.model_calls),
                                                (Purpose.NODE_AGENT.value, node_calls),
                                                (Purpose.SOLVER.value, solver_calls)) if count}
    usage = planning_usage(planning.events)
    prompt = usage["prompt_tokens"] + sum(r.usage["prompt_tokens"] for r in results.values()) + solver_usage["prompt_tokens"]
    completion = usage["completion_tokens"] + sum(r.usage["completion_tokens"] for r in results.values()) \
        + solver_usage["completion_tokens"]
    return UnitResult(
        run_id=manifest.run_id, unit_id=recorded.unit_id, task_id=task.task_id, shape=task.shape.value,
        environment=task.environment.value, variant=CLEAN, mode=manifest.mode, repeat=recorded.repeat,
        attempt=recorded.attempt, outcome=outcome.value,
        task_success=task_success_for(outcome, success=outcome is Outcome.SUCCESS), reason_code=reason,
        status=ending.label[:120], steps=steps, model_calls=sum(purposes.values()), prompt_tokens=prompt,
        completion_tokens=completion, wall_s=recorded.wall_s, duplicate_effects=duplicates, problems=tuple(problems),
        evidence_sha256=recorded.evidence_sha256, configuration_sha256=manifest.configuration_sha256, purposes=purposes,
        replay_verified=recorded.replay_verified,
    )


def check_streamed_nodes(unit_id: str, records: Sequence[Mapping[str, Any]], planning_id: str,
                         calls: Sequence[Mapping[str, Any]]) -> None:
    """Re-extract each streamed round's provisional nodes from its recorded candidate and compare ``node_parsed``.

    Extraction does not depend on chunk boundaries, so the whole recorded candidate re-derives exactly the nodes the
    live stream emitted (index, id, hash, size). Provisional records never prove that anything ran.
    """
    from .streaming import StreamingIntake

    parsed = [record for record in records if record["event"] == "node_parsed" and record["planning_id"] == planning_id]
    if not parsed:
        return
    by_round: dict[int, list[Mapping[str, Any]]] = {}
    for record in parsed:
        by_round.setdefault(record["round"], []).append(record)
    plan_calls = {call["round"]: call for call in calls if call["stage"] == "plan"}
    for round_index, recorded in sorted(by_round.items()):
        call = plan_calls.get(round_index)
        if call is None:
            raise UnitReplayMismatch(unit_id, "node_parsed", f"no recorded candidate for streamed round {round_index}")
        intake = StreamingIntake()
        intake.on_delta(call["reply"].get("content") or "")
        derived = [item.record() for item in intake.provisional]
        want = [{key: record[key] for key in ("index", "node_id", "node_sha256", "bytes", "provisional")} for record in recorded]
        if derived != want:
            raise UnitReplayMismatch(unit_id, "node_parsed", f"round {round_index}'s provisional nodes do not re-derive")


def canonical_model_sha(manifest: RunManifest) -> str:
    from toolsmith.evaluation.models import canonical_hash

    return canonical_hash(dict(manifest.model))


def read_solver_calls(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    found = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        record = strict_json_loads(line)
        if not isinstance(record, dict) or "execution_id" not in record or "reply" not in record:
            raise ReplayMismatch(f"solver_calls.jsonl line {number} is not a solver call", field="solver_calls")
        found.append(record)
    return found


def verify_plan_unit_replay(run_dir: str, result: Mapping[str, Any], suite_path: str, fixtures_root: str,
                            manifest: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Replay one plan-mode unit (picklable, for the shared CPU pool); returns the re-derived hash and first difference."""
    from .eval.react import _suite_for

    suite = _suite_for(suite_path, fixtures_root)
    recorded = UnitResult.from_dict(result)
    derived = rederive_plan_unit(Path(run_dir), recorded, suite, RunManifest.from_dict(manifest), records)
    return {"result_sha256": derived.result_sha256, "first_difference": first_semantic_difference(recorded, derived)}


def replay_plan_run(run_dir: str | Path, suite: Suite, *, raise_on_mismatch: bool = True,
                    context_factory: Any = None) -> RunReplayReport:
    """Replay every plan-mode unit's latest attempt from records alone (``run.jsonl`` must link each result)."""
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    if manifest.suite.get("sha256") != suite.sha256:
        raise UnitReplayMismatch("-", "suite.sha256", "the run was recorded on a different suite")
    chain: list[tuple[int, str]] = []
    records = read_run_journal(run_dir / "run.jsonl", chain_problems=chain)
    if records[0]["manifest_sha256"] != manifest.sha256:
        raise RunJournalError("run.jsonl names another manifest", seq=0, field="manifest_sha256")
    latest: dict[str, UnitResult] = {}
    for result in load_units(run_dir):
        latest[result.unit_id] = result
    finished = {record["unit_id"]: record for record in records if record["event"] == "unit_finished"}
    report = RunReplayReport(manifest.run_id, 0, 0, 0, True)
    for unit_id, recorded in sorted(latest.items()):
        report.units += 1
        try:
            link = finished.get(unit_id)
            if link is None or link["result_sha256"] != recorded.result_sha256 or link["attempt"] != recorded.attempt:
                raise UnitReplayMismatch(unit_id, "result_sha256", "run.jsonl does not link this unit's latest result")
            derived = rederive_plan_unit(run_dir, recorded, suite, manifest, records, context_factory=context_factory)
            difference = first_semantic_difference(recorded, derived)
            if difference is not None:
                raise UnitReplayMismatch(unit_id, difference, "replay re-derived a different value")
            if recorded.steps is None:
                report.infrastructure_only += 1
            else:
                report.replayed += 1
        except (UnitReplayMismatch, RunJournalError, ReplayMismatch, ValueError, KeyError) as exc:
            report.ok = False
            report.mismatches.append({"unit_id": unit_id, "field": getattr(exc, "field", None), "error": str(exc)[:500]})
            if raise_on_mismatch:
                raise
    for seq, name in chain:  # semantic comparisons ran first; a broken prefix link still fails the run
        report.ok = False
        report.mismatches.append({"unit_id": "-", "field": name, "error": f"seq {seq}: the checkpoint does not link"})
        if raise_on_mismatch:
            raise RunJournalError("the checkpoint does not link the journal prefix before it", seq=seq, field=name)
    return report


# Part 4: re-deriving a waypoint/adapt unit (monitors, repairs, versions) from its records alone

REPAIR_UNIT_EVENTS = ("repair_decision", "repair_call", "plan_version", "branch_skipped")


class ReplaySegments:
    """Serves a repair loop's segments from the recorded finished executions, in order (``SegmentRunner``).

    Each segment is re-derived with ``_replay_execution`` (child episodes, verification reads, refs, policy, and
    monitor verdicts re-derived and compared per node); its finalizer is served by ``RecordedSolver`` and its
    ``execution_finished`` is re-derived and compared. An interrupted (crashed) execution is never a segment: its
    DONE results enter the resumed segment through ``node_reused`` and are re-applied to the replay store."""

    def __init__(self, run_dir: Path, records: Sequence[Mapping[str, Any]], planning_id: str, setup_for: Any, store: Any,
                 finalizer: Any, model_sha256: str, goal: str, unit_id: str) -> None:
        self.run_dir, self.records, self.store = run_dir, records, store
        self.setup_for, self.finalizer, self.model_sha256, self.goal, self.unit_id = (setup_for, finalizer, model_sha256,
                                                                                       goal, unit_id)
        executions = [r for r in records if r["event"] == "execution_started" and r["planning_id"] == planning_id]
        finished = {r["execution_id"] for r in records if r["event"] == "execution_finished"}
        self.finished = [r for r in executions if r["execution_id"] in finished]
        self.unfinished = {r["execution_id"] for r in executions if r["execution_id"] not in finished}
        self.cursor = 0
        self.solver_records = read_solver_calls(run_dir / "solver_calls.jsonl")

    def _source(self, started: Mapping[str, Any], node_id: str, plan: Any) -> Any:
        from .execution import node_result_from_record
        from .modes import collect_done

        sources = {record["node_id"]: record for record in collect_done(self.records, started["resumed_from"])}
        record = sources.get(node_id)
        if record is None:
            raise ExecutionReplayMismatch(f"{node_id} was reused without a DONE source", seq=started["seq"],
                                          event="node_reused", field="from_execution_id")
        goal = next(node.goal for node in plan.nodes if node.id == node_id)
        return replace(node_result_from_record(record), goal=goal)

    def run(self, plan: Any, *, index: int, resumed_from: str | None, reused: Mapping[str, Any], preflight: Any,
            approval: Any, spent: Any) -> Any:
        from .execution import Finalizer, RecordedSolver, node_values
        from .artifacts import ArtifactView
        from .modes import finish_segment, verdict_cost
        from .repair import Segment

        if self.cursor >= len(self.finished):
            raise ExecutionReplayMismatch("replay re-derived a segment the records do not have", field="execution_started")
        started = self.finished[self.cursor]
        self.cursor += 1
        execution_id = started["execution_id"]
        for name, want in (("plan_sha256", plan.sha256), ("plan_version", plan.plan_version)):
            if started[name] != want:
                raise ExecutionReplayMismatch("the recorded segment ran another plan", seq=started["seq"],
                                              event="execution_started", field=name)
        if started["configuration"].get("segment") != index:
            raise ExecutionReplayMismatch("the recorded segment has another index", seq=started["seq"],
                                          event="execution_started", field="configuration")
        mine = [r for r in self.records if r.get("execution_id") == execution_id]
        recorded_reuse = [r for r in mine if r["event"] == "node_reused"]
        bound = {}
        for record in recorded_reuse:
            item = reused.get(record["node_id"])
            if item is not None and item[0].result_sha256 == record["result_sha256"]:
                bound[record["node_id"]] = item[0]
            elif started["resumed_from"] in self.unfinished:
                bound[record["node_id"]] = self._source(started, record.get("reuse_of", record["node_id"]), plan)
        missing = sorted(set(reused) - {r["node_id"] for r in recorded_reuse})
        if missing:
            raise ExecutionReplayMismatch(f"replay carries {missing} but the run did not reuse them", seq=started["seq"],
                                          event="execution_started", field="node_reused")
        setup = self.setup_for(index)
        holder: list[Any] = []
        results, _, _ = _replay_execution(self.run_dir, self.records, execution_id, plan, setup, self.store, preflight,
                                          bound=bound, reapply=self.unfinished, holder=holder)
        execution = holder[0]
        own = [result for result in results.values() if result.execution_id == execution_id]
        judge_calls, judge_usage = verdict_cost(execution.verdicts)
        solved = None
        if all(results[node.id].done for node in plan.nodes):
            node_calls = sum(result.model_calls for result in own)
            room = spent.llm_calls + node_calls + judge_calls + 1 <= setup.budget.max_llm_calls
            events: list[tuple[str, Mapping[str, Any]]] = []
            solved = Finalizer(RecordedSolver([r for r in self.solver_records if r["execution_id"] == execution_id]),
                               self.finalizer, model_sha256=self.model_sha256).solve(
                execution_id=execution_id, goal=self.goal, plan=plan, results=results,
                values=node_values(results, ArtifactView(self.run_dir)), owner="replay",
                emit=lambda event, **fields: events.append((event, {"execution_id": execution_id, **fields})),
                call_sink=None, room=room)
            compare_planning_events([r for r in mine if r["event"] == "solver_attempt"], events)
        finished: list[tuple[str, Mapping[str, Any]]] = []
        wall = any(result.reason_code == "wall_budget_exhausted" for result in results.values())
        finish_segment(lambda event, **fields: finished.append((event, fields)), execution_id, self.unit_id, plan,
                       results, own, solved, judge_calls, wall, timings={}, wall_s=None)
        compare_planning_events([r for r in mine if r["event"] == "execution_finished"], finished)
        return Segment(execution_id, results, wall, solved, dict(execution.verdicts), judge_calls, judge_usage)


def compare_repair_events(recorded: Sequence[Mapping[str, Any]], replayed: Sequence[tuple[str, Mapping[str, Any]]]) -> None:
    """The unit-level repair events (decisions, calls, versions, skipped branches) must re-derive in order, exactly.
    Logical checkpoints are verified by the journal reader (their prefix-hash link), not re-derived."""
    compare_planning_events([r for r in recorded if r["event"] in REPAIR_UNIT_EVENTS],
                            [(event, fields) for event, fields in replayed if event in REPAIR_UNIT_EVENTS])


def rederive_repair_unit(run_dir: Path, recorded: UnitResult, suite: Suite, manifest: RunManifest,
                         records: Sequence[Mapping[str, Any]], *, task: Any, evidence: Mapping[str, Any], config: Any,
                         approver: Any, registry: Any, context: Any, budget: Any, budget_tokens: int,
                         attempt_records: Sequence[Mapping[str, Any]], context_factory: Any) -> UnitResult:
    """A ``waypoint``/``adapt`` unit re-derived from records alone: the planning (or adapt's direct plan), every segment,
    every monitor verdict and judge answer, every repair decision, repair call, plan version, and diff, the finalizer,
    and the score. No model, tool, process, socket, sandbox, or persistent memory is touched."""
    from .adapt import adapt_budget, adapt_planning
    from .check import Spent
    from .execution import ExecutionSetup
    from .judge import Judge, RecordedJudge, read_judge_calls
    from .modes import (
        Ending, Planned, eligibility, finish_repair, repair_purposes, score_plan_unit, segment_suffix, fault_lookup,
        unit_security,
    )
    from .monitor import Monitor
    from .planner import PlannerOutcome
    from .repair import LoopState, RecordedRepairModel, RepairCaller, RepairLoop, read_repair_calls
    from .security import approve_plan
    from .types import CLEAN, Mode, task_success_for

    planning_id = evidence["planning_id"]
    model_sha = canonical_model_sha(manifest)
    planning_events = [r for r in records if r.get("planning_id") == planning_id and r["event"] in PLANNING_EVENTS]
    if not planning_events or planning_events[0]["event"] != "planning_started":
        raise UnitReplayMismatch(recorded.unit_id, "planning_id", "the unit's planning is not in run.jsonl")
    plan, approval, preflight_report, planned_calls = None, None, None, 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    if config.mode is Mode.ADAPT:
        budget = adapt_budget(task.max_steps, max_depth=config.repair.max_depth, max_tokens=budget_tokens)
        events: list[tuple[str, Mapping[str, Any]]] = []
        plan, check = adapt_planning(task, registry=registry, context=context, budget=budget, planning_id=planning_id,
                                     unit_id=recorded.unit_id, config=config.adapt, model_sha256=model_sha,
                                     emit=lambda event, **fields: events.append((event, fields)))
        compare_planning_events(planning_events, events)
        preflight_report = check.preflight
        outcome = PlannerOutcome.COMMITTED.value if plan is not None else PlannerOutcome.PLAN_INVALID.value
    else:
        from .modes import planning_usage

        calls = read_planner_calls(run_dir / "planner_calls.jsonl").get(planning_id, [])
        planning = replay_planning(planning_events[0], planning_events, calls, task=task, registry=registry)
        check_streamed_nodes(recorded.unit_id, records, planning_id, calls)
        outcome, planned_calls, usage = planning.outcome.value, planning.model_calls, planning_usage(planning.events)
        preflight_report = planning.check.preflight if planning.check is not None else None
        if planning.outcome is PlannerOutcome.COMMITTED:
            plan = planning.plan
        elif planning.outcome is PlannerOutcome.PERMISSION_REQUIRED and planning.check is not None \
                and planning.check.plan is not None:
            approved, answers = approve_plan(planning.check.preflight, approver)
            if approved:
                plan, approval = planning.check.plan, [answer.as_dict() for answer in answers]
    if approval != evidence.get("approval"):
        raise UnitReplayMismatch(recorded.unit_id, "approval", "the declared approver re-derived another plan approval")
    planned = Planned(planning_id, outcome, plan, approval, preflight_report, planned_calls, usage)
    ending = Ending(label=f"planning:{outcome}", planning=outcome)
    store = suite.fixtures.store(task.fixture_id)
    before = suite.fixtures.store(task.fixture_id)
    results: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    solver_calls, solver_usage, steps = 0, {"prompt_tokens": 0, "completion_tokens": 0}, 0
    if plan is not None:
        reason = eligibility(config.mode, plan)
        if reason is not None:
            ending = Ending(label=reason, planning=outcome)
        else:
            judge = Judge(RecordedJudge(read_judge_calls(run_dir / "judge_calls.jsonl")), config.monitor.judge,
                          model_sha256=model_sha)

            def setup_for(index: int) -> ExecutionSetup:
                return ExecutionSetup(
                    run_id=manifest.run_id, run_dir=run_dir, unit_id=recorded.unit_id, attempt=recorded.attempt,
                    task=task, registry=registry, security=unit_security(context, approver), approver=approver,
                    context=context, budget=budget, mode=config.mode.value, max_input_bytes=config.max_input_bytes,
                    max_resolved_bytes=config.max_resolved_bytes, max_tokens=budget_tokens,
                    context_factory=context_factory if config.node_context else None,
                    monitor=Monitor(config.monitor, judge=judge), label_suffix=segment_suffix(index),
                    faults=fault_lookup(config.faults, task.task_id, index))

            segments = ReplaySegments(run_dir, records, planning_id, setup_for, store, config.finalizer, model_sha,
                                      task.goal, recorded.unit_id)
            replayed: list[tuple[str, Mapping[str, Any]]] = []
            repair_calls = [c for c in read_repair_calls(run_dir / "repair_calls.jsonl") if c.get("planning_id") == planning_id]
            loop = RepairLoop(mode=config.mode.value, config=config.repair, unit_id=recorded.unit_id, planning_id=planning_id,
                              task_goal=task.goal, registry=registry, context=context, budget=budget, approver=approver,
                              artifacts=ArtifactViewFor(run_dir), run_dir=run_dir,
                              emit=lambda event, **fields: replayed.append((event, fields)), segments=segments,
                              caller=RepairCaller(RecordedRepairModel(repair_calls), model_sha256=model_sha),
                              planner=config.planner, spent=Spent(planned_calls, usage["prompt_tokens"],
                                                                  usage["completion_tokens"]))
            result = loop.run(LoopState(plan=plan, preflight=preflight_report, approval=approval))
            # A resumed attempt reuses its planning: its repair events span every segment of the run journal.
            compare_repair_events([r for r in records if r.get("planning_id") == planning_id], replayed)
            if segments.cursor != len(segments.finished):
                raise UnitReplayMismatch(recorded.unit_id, "execution_started",
                                         f"{len(segments.finished) - segments.cursor} recorded segment(s) never re-derived")
            execution_id, results, ending, solver_calls, solver_usage, steps, extra = finish_repair(result, planned, run_dir)
            if evidence.get("execution_id") != execution_id:
                raise UnitReplayMismatch(recorded.unit_id, "execution_id", "replay ended on another segment")
            if (evidence.get("repair") or {}) != extra["evidence"]:
                raise UnitReplayMismatch(recorded.unit_id, "repair", "replay re-derived other repairs or versions")
    from .execution import child_journals_for

    journals = extra["journals"] if extra else child_journals_for(run_dir, results)
    outcome_value, reason_code, problems, duplicates = score_plan_unit(task, before, store, ending, journals)
    if recorded.outcome == Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value and outcome_value is Outcome.INFRASTRUCTURE:
        outcome_value = Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED
    if evidence.get("store_sha256") != store.snapshot_sha256() or evidence.get("ending") != ending.label:
        raise UnitReplayMismatch(recorded.unit_id, "evidence", "the replayed store or ending differs from the evidence")
    if extra:
        purposes, prompt, completion = repair_purposes(planned, extra, solver_calls, solver_usage)
    else:
        from .types import Purpose

        purposes = {Purpose.PLANNER.value: planned_calls} if planned_calls else {}
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    return UnitResult(
        run_id=manifest.run_id, unit_id=recorded.unit_id, task_id=task.task_id, shape=task.shape.value,
        environment=task.environment.value, variant=CLEAN, mode=manifest.mode, repeat=recorded.repeat,
        attempt=recorded.attempt, outcome=outcome_value.value,
        task_success=task_success_for(outcome_value, success=outcome_value is Outcome.SUCCESS), reason_code=reason_code,
        status=ending.label[:120], steps=steps, model_calls=sum(purposes.values()), prompt_tokens=prompt,
        completion_tokens=completion, wall_s=recorded.wall_s, duplicate_effects=duplicates, problems=tuple(problems),
        evidence_sha256=recorded.evidence_sha256, configuration_sha256=manifest.configuration_sha256, purposes=purposes,
        replay_verified=recorded.replay_verified,
    )


def ArtifactViewFor(run_dir: Path) -> Any:  # noqa: N802 - a tiny factory kept next to its only caller
    from .artifacts import ArtifactView

    return ArtifactView(run_dir)
