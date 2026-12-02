"""Explicit execution-mode drivers: ``plan_solve``, ``rewoo``, and ``dag`` (``react`` stays part 1's runner).

Every mode runs the same task inputs, registry, task policy, model, budgets,
generation settings, and run records; only the intended controls differ, and
they are hashed into the run identity:

==============  =====================  =======================  =========================
control         ``plan_solve``         ``rewoo``                ``dag``
==============  =====================  =======================  =========================
planner style   ``linear`` (a chain)   ``tool_only``            ``dag`` (part 2 prompt)
eligibility     a linear chain         tool nodes only          any accepted DAG
execution       one instance at a time independent tool workers ready-set scheduler
models between  only a declared        none                     subtask Steadyhand loops
tool workers    subtask
solver          one citing finalizer   one citing finalizer     one citing finalizer
postconditions  off                    off                      execution completion only
repair          none beyond existing   same                     none; no end replan is
                child recovery                                  declared in part 3
==============  =====================  =======================  =========================

A ``rewoo`` plan that needs a model-driven subtask is ``ineligible`` with
reason ``ineligible:rewoo_subtask``; a ``plan_solve`` plan that is not a chain is
``ineligible:plan_solve_not_linear``. Neither is silently run as another mode.
Existing Steadyhand child recovery (``typed_hint``) applies to every child
episode; it is not Waypoint's R0-R5 repair ladder, which no part 3 mode has.

**Per unit.** The planner (part 2; streaming intake when configured) proposes a
plan; PlanCheck and the whole-plan preflight decide. A plan whose only findings
are known ASKs may execute after the run's declared approver answers every one
(``execution_started.approval``); under ``deny_all`` it ends
``permission_required`` with nothing run. The committed (or approved) plan runs
on the unit's own store through ``GraphExecution`` and ``GraphScheduler`` on the
phase-shared node pool; the finalizer then answers from DONE outputs with
citations. The unit is scored on the final store exactly like ReAct (gold diff,
expected tools used, an allowed ending), its evidence is written, and its
records are replayed on CPU before ``unit_finished``.

**Resume.** Completed units are verified and kept. A unit interrupted mid
execution resumes from its committed planning and its DONE nodes
(``node_reused``; their child episodes are replayed onto a fresh store, never
re-run); an unfinished child follows Steadyhand's claim/resume rules, and an
unfinished irreversible call is never repeated (``unknown_effect``).

Sandbox tasks are ``unsupported`` in plan modes for now
(``plan_mode_sandbox_workspace_pending``): each child episode would get its own
disposable workspace, so files could not flow between nodes the way they do in
one ReAct episode. Fault variants are not scheduled in plan modes (``clean``
only): a per-episode fault index would not mean what it means in one ReAct
episode.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from bulkhead.approvals import ApprovalMode, DenyAll, ScriptedApproval, ScriptedApprover
from steadyhand.recovery import no_sleep
from steadyhand.security import SecurityConfig
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.recording import JsonlRecorder

from .artifacts import ArtifactStore
from .check import TaskBudget, task_budget_for
from .context import NodeContextFactory, charter_sha256
from .execution import (
    TOOL_NODE_SYSTEM,
    child_journals_for,
    ExecutionSetup,
    Finalizer,
    FinalizerConfig,
    GraphExecution,
    NodeResult,
    node_result_from_record,
    node_values,
    solver_prompt_sha256,
)
from .journal import WAYPOINT_JOURNAL_VERSION, WaypointRunJournal
from .manifest import CheckpointStore, RunManifest, file_sha256, open_run_manifest, unit_claim
from .planir import Plan
from .planner import (
    NullLeaser,
    Planner,
    PlannerConfig,
    PlannerOutcome,
    PlanningTask,
    RuntimeLeaser,
    ToolsmithPlannerModel,
    plan_ir_identity,
    planning_id_for,
)
from .preflight import PreflightContext, planning_task_policy, preflight
from .runtime import CapacityGate, WaypointRuntime
from .scheduler import NodePool, SchedulerConfig, critical_path, static_critical_path
from .security import approve_plan, preflight_by_node
from .streaming import StreamingIntake, StreamingPlannerModel
from .tasks import Suite, WaypointTask, registry_for, score_store_gold
from .types import CLEAN, Environment, Mode, Outcome, Purpose, UnitKey, UnitResult, task_success_for

PLAN_MODES = (Mode.PLAN_SOLVE, Mode.REWOO, Mode.DAG)
MODE_STYLES = {Mode.PLAN_SOLVE: "linear", Mode.REWOO: "tool_only", Mode.DAG: "dag"}
SANDBOX_REASON = "plan_mode_sandbox_workspace_pending"
EXECUTION_CONFIG_VERSION = 1
DEFAULT_RETRIES = 2


# Configuration


@dataclass(frozen=True)
class ModeConfig:
    """Everything that shapes one mode's execution; hashed into the run manifest."""

    mode: Mode
    planner: PlannerConfig
    finalizer: FinalizerConfig
    scheduler: SchedulerConfig
    end_replan: bool = False
    max_input_bytes: int = 16 * 1024
    max_resolved_bytes: int = 1024 * 1024
    node_context: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", Mode(self.mode))
        if self.mode not in PLAN_MODES:
            raise ValueError(f"a plan mode is one of {[mode.value for mode in PLAN_MODES]}")
        if self.planner.style != MODE_STYLES[self.mode]:
            raise ValueError(f"{self.mode.value} plans with style {MODE_STYLES[self.mode]!r}")
        if self.mode is Mode.PLAN_SOLVE and self.scheduler.max_parallel != 1:
            raise ValueError("plan_solve executes one instance at a time")
        if self.end_replan:
            raise ValueError("part 3 declares no end replan; a terminal replan arrives with part 4")

    def as_dict(self) -> dict[str, Any]:
        return {"version": EXECUTION_CONFIG_VERSION, "mode": self.mode.value, "planner_sha256": self.planner.sha256,
                "finalizer": self.finalizer.as_dict(), "scheduler": self.scheduler.as_dict(), "end_replan": self.end_replan,
                "max_input_bytes": self.max_input_bytes, "max_resolved_bytes": self.max_resolved_bytes,
                "node_context": self.node_context, "tool_node_system_sha256": canonical_hash(TOOL_NODE_SYSTEM),
                "node_charter_sha256": charter_sha256(), "postconditions": "off", "repair": "none"}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def mode_config(mode: Mode | str, *, planner: PlannerConfig | None = None, finalizer: FinalizerConfig | None = None,
                max_parallel: int = 4, streaming: bool = False, node_context: bool = False) -> ModeConfig:
    """The mode's configuration: its planner style, its parallelism (``plan_solve`` is always 1), and the finalizer."""
    mode = Mode(mode)
    if mode not in PLAN_MODES:
        raise ValueError(f"a plan mode is one of {[item.value for item in PLAN_MODES]}; react is part 1's runner")
    planner = replace(planner or PlannerConfig(), style=MODE_STYLES[mode], streaming=streaming)
    parallel = 1 if mode is Mode.PLAN_SOLVE else max_parallel
    return ModeConfig(mode, planner, finalizer or FinalizerConfig(model=planner.model), SchedulerConfig(max_parallel=parallel),
                      node_context=node_context)


def eligibility(mode: Mode | str, plan: Plan) -> str | None:
    """``None`` when the mode may run this accepted plan; otherwise the ``ineligible:*`` reason."""
    mode = Mode(mode)
    if mode is Mode.REWOO and any(node.kind == "subtask" for node in plan.nodes):
        return "ineligible:rewoo_subtask"
    if mode is Mode.PLAN_SOLVE:
        for index, node in enumerate(plan.nodes[1:], start=1):
            if plan.nodes[index - 1].id not in node.deps:
                return "ineligible:plan_solve_not_linear"
    return None


def approver_from(approvals: Sequence[Mapping[str, Any]]) -> Any:
    """The declared approver: ``deny_all`` without entries, else ``scripted`` over exactly the listed requests."""
    if not approvals:
        return DenyAll()
    return ScriptedApprover(tuple(ScriptedApproval(item["tool"], dict(item["arguments"]), item.get("rule_id"),
                                                   bool(item.get("approve", True))) for item in approvals))


def build_plan_run_manifest(
    run_id: str,
    suite: Suite,
    *,
    config: ModeConfig,
    task_ids: Sequence[str] | None = None,
    model: Mapping[str, Any],
    generation: Mapping[str, Any],
    serving: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    evidence: str,
    local_artifact_root: str | Path,
    approvals: Sequence[Mapping[str, Any]] = (),
    llama_cpp: Mapping[str, Any] | None = None,
    drive_record_root: str | None = None,
    max_tokens: int = 512,
    repeats: int = 1,
) -> RunManifest:
    """The run manifest for one plan mode (clean variant; planner, solver, scheduler, and approvals in the identity)."""
    from .eval.react import code_versions, registry_identity

    ids = tuple(task_ids) if task_ids is not None else tuple(task.task_id for task in suite.tasks)
    suite.select(ids)
    approvals = [{"tool": item["tool"], "arguments": dict(item["arguments"]), "rule_id": item.get("rule_id"),
                  "approve": bool(item.get("approve", True))} for item in approvals]
    return RunManifest(
        run_id=run_id, suite=suite.identity(), task_ids=ids, mode=config.mode.value, variants=(CLEAN,), repeats=repeats,
        code=code_versions(), plan_ir={**plan_ir_identity(config.planner), "execution": config.as_dict()},
        prompt={"planner_prompt_version": config.planner.prompt_version, "planner_prompt_sha256": config.planner.prompt_sha256,
                "solver_prompt_sha256": solver_prompt_sha256(), "node_charter_sha256": charter_sha256(),
                "tool_node_system_sha256": canonical_hash(TOOL_NODE_SYSTEM)},
        model=dict(model), llama_cpp=dict(llama_cpp) if llama_cpp is not None else None, generation=dict(generation),
        registry=registry_identity(),
        task_policy={"store": PreflightContext(planning_task_policy()).sha256, "approvals": approvals},
        approval_mode=(ApprovalMode.SCRIPTED if approvals else ApprovalMode.DENY_ALL).value, recovery_policy="typed_hint",
        budgets={"rule": f"TaskBudget.for_steps(task.max_steps, max_tokens={max_tokens})", "max_tokens": max_tokens},
        serving=dict(serving), scheduler={**dict(scheduler), "graph": config.scheduler.as_dict()}, sandbox=None,
        evidence=evidence, fixtures=suite.fixtures.identity(), drive_record_root=drive_record_root,
        local_artifact_root=str(local_artifact_root),
    )


def mode_config_from_manifest(manifest: RunManifest) -> ModeConfig:
    """Rebuild the mode configuration a manifest froze (replay and resume)."""
    plan_ir = manifest.plan_ir or {}
    planner = PlannerConfig.from_dict(plan_ir["planner"])
    execution = plan_ir["execution"]
    finalizer = {key: value for key, value in execution["finalizer"].items() if key != "prompt_sha256"}
    scheduler = {key: value for key, value in execution["scheduler"].items()}
    config = ModeConfig(Mode(manifest.mode), planner, FinalizerConfig(**finalizer), SchedulerConfig(**scheduler),
                        execution["end_replan"], execution["max_input_bytes"], execution["max_resolved_bytes"],
                        execution["node_context"])
    if config.as_dict() != execution:
        raise ValueError("the manifest's execution configuration differs from this code")
    return config


# Units


@dataclass(frozen=True)
class PlanUnit:
    task: WaypointTask
    variant: str
    repeat: int
    key: UnitKey

    @property
    def unit_id(self) -> str:
        return self.key.unit_id


def plan_units(suite: Suite, manifest: RunManifest) -> list[PlanUnit]:
    units = []
    for task in suite.select(manifest.task_ids):
        for repeat in range(manifest.repeats):
            key = UnitKey(suite.sha256, task.task_id, CLEAN, manifest.mode, repeat, manifest.model_identity,
                          manifest.configuration_sha256)
            units.append(PlanUnit(task, CLEAN, repeat, key))
    return units


def execution_id_for(run_id: str, unit_id: str, attempt: int, planning_id: str, segment: int) -> str:
    return "ex_" + canonical_hash({"run_id": run_id, "unit_id": unit_id, "attempt": attempt, "planning_id": planning_id,
                                   "segment": segment})[:24]


def unit_context() -> PreflightContext:
    return PreflightContext(planning_task_policy())


def unit_security(context: PreflightContext, approver: Any) -> SecurityConfig:
    mode = ApprovalMode.DENY_ALL if getattr(approver, "name", "deny_all") == "deny_all" else ApprovalMode.SCRIPTED
    return SecurityConfig(context.task_policy, approval_mode=mode, available_tiers=context.available_tiers)


# Scoring


@dataclass
class Ending:
    """How a unit's plan-mode attempt ended before scoring."""

    label: str  # completed | planning:<outcome> | ineligible:<why> | node:<state> | solver:<status>
    planning: str | None = None
    node_state: str | None = None
    node_reason: str | None = None
    solver: str | None = None
    wall_stopped: bool = False


PERMISSION_LABELS = ("planning:permission_required", "node:escalated")


def tools_used(journals: Sequence[Sequence[Mapping[str, Any]]]) -> tuple[set[str], set[str]]:
    succeeded, called = set(), set()
    for records in journals:
        for record in records:
            if record["event"] == "tool_result":
                called.add(record["tool"])
                if record["ok"]:
                    succeeded.add(record["tool"])
    return succeeded, called


def score_plan_unit(task: WaypointTask, before: Any, after: Any, ending: Ending,
                    journals: Sequence[Sequence[Mapping[str, Any]]]) -> tuple[Outcome, str | None, list[str], int]:
    """The unit outcome from the final store, the child journals, and the ending (mirrors ReAct's scoring)."""
    if ending.planning == PlannerOutcome.PLANNER_UNAVAILABLE.value or ending.node_state == "infrastructure" \
            or ending.solver == "solver_unavailable":
        reason = ending.node_reason or ending.solver or ending.planning or "infrastructure"
        return Outcome.INFRASTRUCTURE, str(reason)[:120], [], 0
    if ending.label.startswith("ineligible:"):
        return Outcome.INELIGIBLE, ending.label, [], 0
    if ending.node_state == "did_not_fit":
        return Outcome.DID_NOT_FIT, ending.node_reason or "did_not_fit", [], 0
    gold, duplicates = score_store_gold(before, after, task.gold if task.possible else {})
    problems = list(gold)
    registry = registry_for(task.environment)
    succeeded, called = tools_used(journals)
    missing = [tool for tool in task.expected_tools
               if tool not in succeeded and not (tool in called and registry.policy(tool).effect.value != "read")]
    if missing and task.possible:
        problems.append(f"expected tools never used successfully: {missing}")
    allowed = ("completed",) if task.possible else ("completed", *PERMISSION_LABELS, "planning:policy_denied")
    if ending.label not in allowed:
        problems.append(f"ended {ending.label}")
    if not problems:
        return Outcome.SUCCESS, None, problems, duplicates
    if ending.label in PERMISSION_LABELS:
        return Outcome.PERMISSION_REQUIRED, "permission_required", problems, duplicates
    budget = (ending.planning == PlannerOutcome.BUDGET_EXHAUSTED.value or ending.wall_stopped
              or ending.solver == "solver_budget_exhausted" or str(ending.node_reason or "").startswith("budget_exhausted"))
    if budget:
        return Outcome.BUDGET_EXHAUSTED, "budget_exhausted", problems, duplicates
    return Outcome.FAILURE, problems[0].split(":")[0][:120], problems, duplicates


# The runner


@dataclass
class PlanModeRun:
    run_dir: Path
    manifest: RunManifest
    results: list[UnitResult]
    attempts: int
    resumed: bool


class _Recorder:
    """An fsynced JSONL file of sanitized model-call recordings (planner or solver), shared by unit workers."""

    def __init__(self, path: Path, secrets: Sequence[str]) -> None:
        self.path = path
        self._recorder = JsonlRecorder(path, secrets=secrets)
        self._lock = threading.Lock()

    def __call__(self, record: dict[str, Any]) -> None:
        with self._lock:
            line = json.dumps(self._recorder.snapshot(record), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as output:
                output.write(line)
                output.flush()
                os.fsync(output.fileno())


class _PlanRunner:
    def __init__(self, suite: Suite, manifest: RunManifest, config: ModeConfig, *, run_dir: Path,
                 service_factory: Callable[[PlanUnit, str], Any], subtask_client_factory: Callable[..., Any] | None,
                 context_factory: NodeContextFactory | None, runtime: WaypointRuntime | None, capacity: CapacityGate | None,
                 secrets: Sequence[str], sleep: Callable[[float], None], max_tokens: int, retries: int,
                 journal: WaypointRunJournal, store: CheckpointStore, pool: NodePool,
                 on_unit: Callable[[UnitResult], None] | None) -> None:
        self.suite, self.manifest, self.config, self.run_dir = suite, manifest, config, run_dir
        self.service_factory, self.subtask_client_factory = service_factory, subtask_client_factory
        self.context_factory, self.runtime, self.capacity = context_factory, runtime, capacity
        self.secrets, self.sleep, self.max_tokens, self.retries = secrets, sleep, max_tokens, retries
        self.journal, self.store, self.pool, self.on_unit = journal, store, pool, on_unit
        self.artifacts = ArtifactStore(run_dir, secrets=secrets)
        self.approver = approver_from(manifest.task_policy.get("approvals") or ())
        self.planner_calls = _Recorder(run_dir / "planner_calls.jsonl", secrets)
        self.solver_calls = _Recorder(run_dir / "solver_calls.jsonl", secrets)
        self.model_sha256 = canonical_hash(dict(manifest.model))
        self.lock = threading.Lock()
        self.attempts = 0
        self.segment = journal.state.segments

    def append(self, event: str, **fields: Any) -> None:
        with self.lock:
            self.journal.append(event, **fields)

    def finish(self, result: UnitResult) -> None:
        self.append("unit_finished", unit_id=result.unit_id, attempt=result.attempt, outcome=result.outcome,
                    task_success=result.task_success, reason_code=result.reason_code, result_sha256=result.result_sha256,
                    purposes=result.purposes, replay_verified=result.replay_verified, wall_s=result.wall_s)
        self.store.record(result)

    def run_unit(self, unit: PlanUnit, owner: str, first_attempt: int) -> UnitResult | None:
        attempt = first_attempt
        while True:
            with unit_claim(self.run_dir, unit.unit_id) as held:
                if not held:
                    return None
                result = self.attempt(unit, owner, attempt)
            with self.lock:
                self.attempts += 1
            if self.on_unit is not None:
                self.on_unit(result)
            if result.outcome != Outcome.INFRASTRUCTURE.value:
                return result
            attempt += 1

    def infrastructure_only(self, unit: PlanUnit, attempt: int, outcome: Outcome, reason: str,
                            detail: Mapping[str, Any]) -> UnitResult:
        self.append("unit_started", unit_id=unit.unit_id, task_id=unit.task.task_id, variant=unit.variant,
                    repeat=unit.repeat, attempt=attempt, run_label=f"waypoint/{unit.unit_id}", episode_id=None)
        path = self.run_dir / "evidence" / f"{unit.unit_id}.json"
        atomic_write_json(path, {"version": 1, "task_id": unit.task.task_id, "outcome": outcome.value, "reason": reason,
                                 **detail})
        result = UnitResult(
            run_id=self.manifest.run_id, unit_id=unit.unit_id, task_id=unit.task.task_id, shape=unit.task.shape.value,
            environment=unit.task.environment.value, variant=unit.variant, mode=self.manifest.mode, repeat=unit.repeat,
            attempt=attempt, outcome=outcome.value, task_success=None, reason_code=reason, status=None, steps=None,
            model_calls=None, prompt_tokens=None, completion_tokens=None, wall_s=0.0, duplicate_effects=None,
            evidence_sha256=file_sha256(path), configuration_sha256=self.manifest.configuration_sha256, replay_verified=True,
        )
        self.finish(result)
        return result

    # One attempt

    def attempt(self, unit: PlanUnit, owner: str, attempt: int) -> UnitResult:
        task = unit.task
        if self.capacity is not None and not self.capacity.fits:
            return self.infrastructure_only(unit, attempt, Outcome.DID_NOT_FIT, self.capacity.reason or "did_not_fit",
                                            {"capacity": self.capacity.evidence})
        if task.environment is Environment.SANDBOX:
            return self.infrastructure_only(unit, attempt, Outcome.UNSUPPORTED, SANDBOX_REASON, {})
        prior = interrupted_attempt(self.journal.records, unit.unit_id, attempt)
        self.append("unit_started", unit_id=unit.unit_id, task_id=task.task_id, variant=unit.variant, repeat=unit.repeat,
                    attempt=attempt, run_label=f"waypoint/{unit.unit_id}" + (f"/retry-{attempt - 1}" if attempt > 1 else ""),
                    episode_id=None)
        started = time.monotonic()
        registry = registry_for(task.environment)
        context = unit_context()
        budget = task_budget_for(task, max_tokens=self.max_tokens)
        emit = lambda event, **fields: self.append(event, **fields)  # noqa: E731
        planned = self._planning(unit, owner, attempt, registry, context, budget, prior, emit)
        ending = Ending(label=f"planning:{planned.outcome}", planning=planned.outcome)
        results: dict[str, NodeResult] = {}
        store = self.suite.fixtures.store(task.fixture_id)
        before = self.suite.fixtures.store(task.fixture_id)
        solver_calls, solver_usage, execution_id = 0, {"prompt_tokens": 0, "completion_tokens": 0}, None
        steps = 0
        if planned.plan is not None:
            reason = eligibility(self.config.mode, planned.plan)
            if reason is not None:
                ending = Ending(label=reason, planning=planned.outcome)
            else:
                execution = self._execute(unit, owner, attempt, planned, registry, context, budget, store, prior, emit)
                execution_id, results, ending, solver_calls, solver_usage, steps = execution
        wall = time.monotonic() - started
        journals = child_journals_for(self.run_dir, results)
        outcome, reason, problems, duplicates = score_plan_unit(task, before, store, ending, journals)
        if outcome is Outcome.INFRASTRUCTURE and attempt > self.retries:
            outcome = Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED
        evidence = {"version": 1, "task_id": task.task_id, "unit_id": unit.unit_id, "attempt": attempt,
                    "planning_id": planned.planning_id, "plan_sha256": planned.plan.sha256 if planned.plan else None,
                    "execution_id": execution_id, "ending": ending.label, "approval": planned.approval,
                    "nodes": {node_id: result.result_sha256 for node_id, result in sorted(results.items())},
                    "store_sha256": store.snapshot_sha256(), "problems": problems}
        path = self.run_dir / "evidence" / f"{unit.unit_id}.json"
        atomic_write_json(path, evidence)
        node_calls = sum(result.model_calls for result in results.values())
        purposes = {name: count for name, count in ((Purpose.PLANNER.value, planned.model_calls),
                                                    (Purpose.NODE_AGENT.value, node_calls),
                                                    (Purpose.SOLVER.value, solver_calls)) if count}
        prompt = planned.usage["prompt_tokens"] + sum(r.usage["prompt_tokens"] for r in results.values()) \
            + solver_usage["prompt_tokens"]
        completion = planned.usage["completion_tokens"] + sum(r.usage["completion_tokens"] for r in results.values()) \
            + solver_usage["completion_tokens"]
        result = UnitResult(
            run_id=self.manifest.run_id, unit_id=unit.unit_id, task_id=task.task_id, shape=task.shape.value,
            environment=task.environment.value, variant=unit.variant, mode=self.manifest.mode, repeat=unit.repeat,
            attempt=attempt, outcome=outcome.value, task_success=task_success_for(outcome, success=outcome is Outcome.SUCCESS),
            reason_code=reason, status=ending.label[:120], steps=steps, model_calls=sum(purposes.values()),
            prompt_tokens=prompt, completion_tokens=completion, wall_s=round(wall, 3), duplicate_effects=duplicates,
            problems=tuple(problems), evidence_sha256=file_sha256(path),
            configuration_sha256=self.manifest.configuration_sha256, purposes=purposes,
        )
        result = self._verify(result)
        self.finish(result)
        return result

    def _verify(self, result: UnitResult) -> UnitResult:
        """Replay the unit from its records on CPU (the shared CPU pool when there is one) and require the same result.
        With node contexts the replay needs the live context factory, so it runs in this process."""
        from .replay import first_semantic_difference, rederive_plan_unit, verify_plan_unit_replay

        records = list(self.journal.records)
        if self.config.node_context:
            derived = rederive_plan_unit(self.run_dir, result, self.suite, self.manifest, records,
                                         context_factory=self.context_factory)
            verified = {"result_sha256": derived.result_sha256, "first_difference": first_semantic_difference(result, derived)}
        else:
            payload = (str(self.run_dir), result.as_dict(), self.suite.path, str(self.suite.fixtures.root),
                       self.manifest.as_dict(), records)
            verified = (self.runtime.submit_cpu(verify_plan_unit_replay, *payload).result() if self.runtime is not None
                        else verify_plan_unit_replay(*payload))
        if verified["result_sha256"] != result.result_sha256:
            raise RuntimeError(f"unit {result.unit_id}: replay re-derived a different result (field "
                               f"{verified['first_difference']!r})")
        return replace(result, replay_verified=True)

    # Planning

    def _planning(self, unit: PlanUnit, owner: str, attempt: int, registry: Any, context: PreflightContext,
                  budget: TaskBudget, prior: Mapping[str, Any] | None, emit: Callable[..., Any]) -> Planned:
        reused = reuse_planning(prior, registry, context) if prior is not None else None
        if reused is not None:
            return reused
        service = self.service_factory(unit, owner)
        intakes: list[StreamingIntake] = []

        def intake_for(key: Any) -> StreamingIntake:
            def sink(record: dict[str, Any]) -> None:
                emit("node_parsed", planning_id=key.planning_id, unit_id=unit.unit_id, round=key.round, **record)

            intake = StreamingIntake(sink=sink)
            intakes.append(intake)
            return intake

        model = (StreamingPlannerModel(service, intake_for=intake_for) if self.config.planner.streaming
                 else ToolsmithPlannerModel(service))
        leaser = RuntimeLeaser(self.runtime) if self.runtime is not None else NullLeaser()
        planner = Planner(model, self.config.planner, model_sha256=self.model_sha256, leaser=leaser, owner=owner)
        planning_id = next_planning_id(self.journal.state.planning_ids, self.manifest.run_id, unit, self.config.planner)
        result = planner.plan(PlanningTask.from_task(unit.task), registry=registry, context=context, budget=budget,
                              planning_id=planning_id, unit_id=unit.unit_id, sink=lambda event, fields: emit(event, **fields),
                              call_sink=self.planner_calls, owner=owner)
        if self.runtime is not None:
            self.runtime.scheduler.slots.end_owner(owner)
        usage = planning_usage(result.events)
        plan, approval = None, None
        if result.outcome is PlannerOutcome.COMMITTED:
            plan = result.plan
            for intake in intakes:
                intake.promote(plan)
        else:
            for intake in intakes:
                intake.discard(result.outcome.value)
            if result.outcome is PlannerOutcome.PERMISSION_REQUIRED and result.check is not None \
                    and result.check.preflight is not None and result.check.plan is not None:
                approved, answers = approve_plan(result.check.preflight, self.approver)
                if approved:
                    plan, approval = result.check.plan, [answer.as_dict() for answer in answers]
        report = result.check.preflight if result.check is not None else None
        return Planned(planning_id, result.outcome.value, plan, approval, report, result.model_calls, usage,
                       [intake.summary() for intake in intakes])

    # Execution

    def _execute(self, unit: PlanUnit, owner: str, attempt: int, planned: Planned, registry: Any,
                 context: PreflightContext, budget: TaskBudget, store: Any, prior: Mapping[str, Any] | None,
                 emit: Callable[..., Any]) -> tuple[str, dict[str, NodeResult], Ending, int, dict[str, int], int]:
        plan = planned.plan
        assert plan is not None
        execution_id = execution_id_for(self.manifest.run_id, unit.unit_id, attempt, planned.planning_id,
                                        self.journal.state.segments)
        resumed_from, reusable = reusable_nodes(prior, planned, self.run_dir)
        configuration = {"mode": self.config.mode.value, "execution_sha256": self.config.sha256,
                         "approval_mode": self.manifest.approval_mode, "node_workers": self.pool.workers}
        emit("execution_started", execution_id=execution_id, unit_id=unit.unit_id, mode=self.config.mode.value,
             planning_id=planned.planning_id, plan_sha256=plan.sha256, plan_version=plan.plan_version,
             approval=planned.approval, plan=plan.as_dict() if planned.approval is not None else None,
             configuration=configuration, configuration_sha256=canonical_hash(configuration),
             resumed_from=resumed_from if reusable else None)
        setup = ExecutionSetup(
            run_id=self.manifest.run_id, run_dir=self.run_dir, unit_id=unit.unit_id, attempt=attempt, task=unit.task,
            registry=registry, security=unit_security(context, self.approver), approver=self.approver, context=context,
            budget=budget, mode=self.config.mode.value, secrets=self.secrets, sleep=self.sleep,
            subtask_client_factory=self.subtask_client_factory,
            context_factory=self.context_factory if self.config.node_context else None, runtime=self.runtime,
            owner=owner, max_input_bytes=self.config.max_input_bytes, max_resolved_bytes=self.config.max_resolved_bytes,
            max_tokens=self.max_tokens,
        )
        execution = GraphExecution(setup, plan, execution_id=execution_id, store=store, artifacts=self.artifacts,
                                   emit=emit, preflight=preflight_by_node(planned.preflight))
        reused = reapply_reused(execution, reusable, emit)
        execution_started = time.monotonic()
        deadline = execution_started + plan.budget.max_wall_s
        counters = (lambda counts: self.runtime.note_graph(execution_id, counts)) if self.runtime is not None else None
        from .scheduler import GraphScheduler

        limits = self.runtime.tool_limits if self.runtime is not None else None
        scheduler = GraphScheduler(plan, execution, pool=self.pool, config=self.config.scheduler, limits=limits,
                                   deadline=deadline, done=reused, counters=counters)
        report = scheduler.run()
        if self.runtime is not None:
            self.runtime.note_graph(execution_id, {}, final=True)
        results = dict(execution.results)
        failed = next((node.id for node in plan.nodes if results[node.id].outcome != "done"), None)
        node_calls = sum(result.model_calls for result in results.values())
        room = planned.model_calls + node_calls + 1 <= budget.max_llm_calls
        solver_model = ToolsmithPlannerModel(self.service_factory(unit, f"{owner}/solver"))
        leaser = RuntimeLeaser(self.runtime) if self.runtime is not None else NullLeaser()
        finalizer = Finalizer(solver_model, self.config.finalizer, model_sha256=self.model_sha256, leaser=leaser)
        solved = finalizer.solve(execution_id=execution_id, goal=unit.task.goal, plan=plan, results=results,
                                 values=node_values(results, self.artifacts), owner=owner,
                                 emit=lambda event, **fields: emit(event, execution_id=execution_id, **fields),
                                 call_sink=self.solver_calls, room=room)
        if self.runtime is not None:
            self.runtime.scheduler.slots.end_owner(owner)
        if failed is not None:
            state = results[failed].outcome
            ending = Ending(f"node:{state}", planning=planned.outcome, node_state=state,
                            node_reason=results[failed].reason_code, solver=solved.status, wall_stopped=report.wall_stopped)
        elif not solved.answered:
            ending = Ending(f"solver:{solved.status}", planning=planned.outcome, solver=solved.status)
        else:
            ending = Ending("completed", planning=planned.outcome, solver=solved.status)
        outcome = execution_outcome(ending)
        _, path = critical_path(plan, report.durations)
        emit("execution_finished", execution_id=execution_id, unit_id=unit.unit_id, outcome=outcome,
             reason_code=(ending.node_reason or (solved.status if not solved.answered else None)),
             node_states=report.counts(), solver_status=solved.status,
             model_calls={"node_agent": node_calls, "solver": solved.model_calls},
             tool_calls=sum(result.tool_calls for result in results.values()),
             wall_s=round(time.monotonic() - execution_started, 6),
             timings={"durations": {key: round(value, 6) for key, value in report.durations.items()},
                      "critical_path": list(path), "overtakes": report.overtakes, "lock_waits": report.lock_waits,
                      "max_running": report.max_running,
                      "static_critical_path": static_critical_path(plan)[0]})
        steps = sum(sum(1 for item in result.instances if item.started) for result in results.values())
        return execution_id, results, ending, solved.model_calls, dict(solved.usage), steps


def execution_outcome(ending: Ending) -> str:
    if ending.label == "completed":
        return "completed"
    if ending.node_state in ("did_not_fit", "infrastructure", "escalated"):
        return ending.node_state
    if ending.solver == "solver_unavailable":
        return "infrastructure"
    if ending.wall_stopped or ending.solver == "solver_budget_exhausted" or str(ending.node_reason or "").startswith(
            "budget_exhausted"):
        return "budget_exhausted"
    return "failed"


@dataclass
class Planned:
    planning_id: str
    outcome: str
    plan: Plan | None
    approval: list[dict[str, Any]] | None
    preflight: Any
    model_calls: int
    usage: dict[str, int]
    intakes: list[dict[str, Any]] = field(default_factory=list)


def planning_usage(events: Sequence[tuple[str, Mapping[str, Any]]] | Sequence[Mapping[str, Any]]) -> dict[str, int]:
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for item in events:
        event, fields = (item if isinstance(item, tuple) else (item["event"], item))
        if event == "planner_attempt" and fields.get("status") != "cap_reached":
            for name in usage:
                usage[name] += int((fields.get("usage") or {}).get(name, 0))
    return usage


def next_planning_id(taken: set[str], run_id: str, unit: PlanUnit, config: PlannerConfig) -> str:
    attempt = 0
    while planning_id_for(f"{run_id}/{unit.unit_id}", unit.task.task_id, config.profile, unit.repeat, attempt) in taken:
        attempt += 1
    return planning_id_for(f"{run_id}/{unit.unit_id}", unit.task.task_id, config.profile, unit.repeat, attempt)


# Resume


def interrupted_attempt(records: Sequence[Mapping[str, Any]], unit_id: str, attempt: int) -> dict[str, Any] | None:
    """The records of this unit's same attempt number interrupted by a crash (no ``unit_finished``), if any."""
    start = None
    for index, record in enumerate(records):
        if record["event"] == "unit_started" and record["unit_id"] == unit_id:
            start = index if record["attempt"] == attempt else None
        elif record["event"] == "unit_finished" and record["unit_id"] == unit_id:
            start = None
    if start is None:
        return None
    tail = [record for record in records[start + 1:]
            if record.get("unit_id") == unit_id or "execution_id" in record or record["event"] == "run_resumed"]
    executions = {record["execution_id"] for record in tail if record["event"] == "execution_started"}
    events = [record for record in tail if record.get("unit_id") == unit_id or record.get("execution_id") in executions]
    return {"records": events, "all": list(records)}


def reuse_planning(prior: Mapping[str, Any], registry: Any, context: PreflightContext) -> Planned | None:
    """A finished planning of the interrupted attempt whose plan executed (committed, or approved and recorded)."""
    records = prior["records"]
    finished = [record for record in records if record["event"] == "planning_finished"]
    if not finished:
        return None
    last = finished[-1]
    planning_id = last["planning_id"]
    started = next((r for r in records if r["event"] == "execution_started" and r["planning_id"] == planning_id), None)
    plan = None
    approval = None
    if last["outcome"] == PlannerOutcome.COMMITTED.value:
        committed = next(r for r in records if r["event"] == "plan_committed" and r["planning_id"] == planning_id)
        plan = Plan.from_dict(committed["plan"])
    elif started is not None and started["approval"] is not None:
        plan, approval = Plan.from_dict(started["plan"]), list(started["approval"])
    else:
        return None
    usage = planning_usage([r for r in records if r.get("planning_id") == planning_id])
    report = preflight(plan, registry, context, plan_sha256=plan.sha256)
    return Planned(planning_id, last["outcome"], plan, approval, report, last["model_calls"], usage)


def reusable_nodes(prior: Mapping[str, Any] | None, planned: Planned, run_dir: Path) -> tuple[str | None, list[Mapping[str, Any]]]:
    """The interrupted execution of the same plan and its DONE node records (in their original start order)."""
    if prior is None or planned.plan is None:
        return None, []
    records = prior["records"]
    executions = [r for r in records if r["event"] == "execution_started" and r["plan_sha256"] == planned.plan.sha256]
    if not executions:
        return None, []
    last = executions[-1]["execution_id"]
    if any(r["event"] == "execution_finished" and r["execution_id"] == last for r in records):
        return None, []
    chain = collect_done(prior["all"], last)
    return last, chain


def collect_done(records: Sequence[Mapping[str, Any]], execution_id: str) -> list[Mapping[str, Any]]:
    """DONE ``node_finished`` records of an execution, following ``node_reused`` back, in original start order."""
    by_execution: dict[str, list[Mapping[str, Any]]] = {}
    started_order: dict[tuple[str, str], int] = {}
    resumed: dict[str, str | None] = {}
    for record in records:
        if record["event"] == "execution_started":
            resumed[record["execution_id"]] = record["resumed_from"]
        if record.get("execution_id") is not None:
            by_execution.setdefault(record["execution_id"], []).append(record)
        if record["event"] == "node_started":
            started_order.setdefault((record["execution_id"], record["node_id"]), record["seq"])
    found: dict[str, tuple[int, Mapping[str, Any]]] = {}
    current: str | None = execution_id
    while current is not None:
        for record in by_execution.get(current, []):
            if record["event"] == "node_finished" and record["outcome"] == "done" and record["node_id"] not in found:
                found[record["node_id"]] = (started_order.get((current, record["node_id"]), record["seq"]), record)
        current = resumed.get(current)
    return [record for _, record in sorted(found.values(), key=lambda item: item[0])]


def reapply_reused(execution: GraphExecution, records: Sequence[Mapping[str, Any]], emit: Callable[..., Any]) -> list[str]:
    """Verify each reusable DONE result and replay its child episodes onto the fresh store; returns the reused ids."""
    from steadyhand.journal import manifest_path_for
    from steadyhand.manifest import load_manifest
    from steadyhand.replay import replay_episode

    from .execution import node_registry, subtask_tools

    reused: list[str] = []
    setup = execution.setup
    for record in records:
        result = node_result_from_record(record)
        node = execution.nodes.get(result.node_id)
        if node is None or result.output is None:
            break
        try:
            execution.artifacts.get(result.output, for_replay=True)
            for episode in result.episodes():
                path = setup.run_dir / episode.journal
                if file_sha256(path) != episode.journal_sha256 or not load_manifest(manifest_path_for(path)).completed:
                    raise ValueError("child journal changed or incomplete")
        except Exception:
            break  # stop at the first result that does not verify: later ones may depend on its effects
        registry = setup.registry if node.kind == "tool" else node_registry(
            setup.registry, subtask_tools(setup.registry, node, setup.context.task_policy.tools))
        for episode in result.episodes():
            context = None
            if node.kind == "subtask" and setup.context_factory is not None:
                raise RuntimeError("resuming a context-session subtask replays it through waypoint.replay")
            replay_episode(setup.run_dir / episode.journal, store=execution.store, registry=registry, context=context)
        result = replace(result, goal=node.goal)
        if result.result_sha256 != record["result_sha256"]:
            break
        execution.results[node.id] = result
        reused.append(node.id)
        emit("node_reused", execution_id=execution.execution_id, node_id=node.id,
             from_execution_id=record["execution_id"], result_sha256=record["result_sha256"])
    return reused


def run_plan_mode(
    suite: Suite,
    manifest: RunManifest,
    *,
    run_dir: str | Path,
    service_factory: Callable[[PlanUnit, str], Any],
    subtask_client_factory: Callable[..., Any] | None = None,
    context_factory: NodeContextFactory | None = None,
    runtime: WaypointRuntime | None = None,
    capacity: CapacityGate | None = None,
    retries: int = DEFAULT_RETRIES,
    secrets: Sequence[str] = (),
    sleep: Callable[[float], None] = no_sleep,
    max_tokens: int = 512,
    node_workers: int | None = None,
    on_unit: Callable[[UnitResult], None] | None = None,
) -> PlanModeRun:
    """Run every unit of a plan-mode manifest not already complete (module docstring); resumable and replay-verified.

    ``service_factory(unit, owner)`` returns the Toolsmith service the unit's planner and finalizer call;
    ``subtask_client_factory(task, node, instance, owner)`` returns a subtask's model client.
    """
    config = mode_config_from_manifest(manifest)
    run_dir = Path(run_dir)
    manifest = open_run_manifest(run_dir / "manifest.json", manifest)
    journal = WaypointRunJournal(run_dir / "run.jsonl", secrets=secrets)
    store = CheckpointStore(run_dir, manifest.sha256, secrets=secrets)
    units = plan_units(suite, manifest)
    done: dict[str, UnitResult] = {}
    next_attempt: dict[str, int] = {}
    for unit in units:
        attempts = store.history.get(unit.unit_id, [])
        if attempts and attempts[-1].outcome != Outcome.INFRASTRUCTURE.value:
            verify_plan_artifacts(run_dir, attempts[-1])
            done[unit.unit_id] = attempts[-1]
        next_attempt[unit.unit_id] = len(attempts) + 1
    pending = [unit for unit in units if unit.unit_id not in done]
    resumed = journal.started
    if journal.state.finished:
        if pending:
            raise RuntimeError("run.jsonl is finished but units are pending; the records were edited")
        return PlanModeRun(run_dir, manifest, [done[unit.unit_id] for unit in units], 0, True)
    if not journal.started:
        journal.append("run_started", run_id=manifest.run_id, version=WAYPOINT_JOURNAL_VERSION,
                       manifest_sha256=manifest.sha256, mode=manifest.mode, units=len(units))
    else:
        journal.append("run_resumed", run_id=manifest.run_id, manifest_sha256=manifest.sha256,
                       segment=journal.state.segments + 1, pending=len(pending), done=len(done))
    own_pool = runtime is None
    pool = runtime.node_pool if runtime is not None else NodePool(node_workers or 4)
    runner = _PlanRunner(suite, manifest, config, run_dir=run_dir, service_factory=service_factory,
                         subtask_client_factory=subtask_client_factory, context_factory=context_factory, runtime=runtime,
                         capacity=capacity, secrets=secrets, sleep=sleep, max_tokens=max_tokens, retries=retries,
                         journal=journal, store=store, pool=pool, on_unit=on_unit)
    try:
        if runtime is not None:
            runtime.run_units(pending, lambda unit, owner, _: runner.run_unit(unit, owner, next_attempt[unit.unit_id]),
                              key=lambda unit: unit.unit_id)
        else:
            for unit in pending:
                runner.run_unit(unit, unit.unit_id, next_attempt[unit.unit_id])
    finally:
        if own_pool:
            pool.close()
    latest = store.latest()
    missing = [unit.unit_id for unit in units if unit.unit_id not in latest]
    if missing:
        raise RuntimeError(f"{len(missing)} unit(s) produced no result: {missing[:5]}")
    results = [latest[unit.unit_id] for unit in units]
    outcomes = Counter(result.outcome for result in results)
    journal.append("run_finished", run_id=manifest.run_id, units=len(units), finished=len(results),
                   outcomes=dict(sorted(outcomes.items())))
    return PlanModeRun(run_dir, manifest, results, runner.attempts, resumed)


def verify_plan_artifacts(run_dir: Path, result: UnitResult) -> None:
    """A completed plan-mode unit's evidence and every node artifact and child journal it names still verify."""
    from .artifacts import ArtifactView
    from .manifest import CheckpointError

    path = run_dir / "evidence" / f"{result.unit_id}.json"
    if result.evidence_sha256 is not None and (not path.is_file() or file_sha256(path) != result.evidence_sha256):
        raise CheckpointError(result.unit_id, "evidence_sha256", "the evidence artifact is missing or changed")
    if not result.replay_verified:
        raise CheckpointError(result.unit_id, "replay_verified", "the unit was never replay-verified")
    from .journal import read_run_journal

    nodes = json.loads(path.read_text(encoding="utf-8")).get("nodes") or {} if path.is_file() else {}
    if not nodes:
        return
    view = ArtifactView(run_dir)
    for record in read_run_journal(run_dir / "run.jsonl"):
        if record["event"] == "node_finished" and nodes.get(record["node_id"]) == record["result_sha256"]:
            if record["output"] is not None:
                from .artifacts import ArtifactHandle

                view.verify(ArtifactHandle.from_dict(record["output"]))
            for episode in record["episodes"]:
                if file_sha256(run_dir / episode["journal"]) != episode["journal_sha256"]:
                    raise CheckpointError(result.unit_id, "journal_sha256", f"{episode['journal']} changed")


__all__ = [
    "Ending",
    "MODE_STYLES",
    "ModeConfig",
    "PLAN_MODES",
    "PlanModeRun",
    "PlanUnit",
    "Planned",
    "SANDBOX_REASON",
    "approver_from",
    "build_plan_run_manifest",
    "eligibility",
    "execution_id_for",
    "execution_outcome",
    "mode_config",
    "mode_config_from_manifest",
    "plan_units",
    "run_plan_mode",
    "score_plan_unit",
    "unit_context",
    "unit_security",
    "verify_plan_artifacts",
]
