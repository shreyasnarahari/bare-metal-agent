"""The ReAct baseline: the existing Steadyhand loop, unchanged, run once per unit and resumable.

Each unit calls ``steadyhand.replay.run_claimed_episode`` (claims, manifest,
resume, completion) with native Toolsmith calls through the client the caller
supplies: the existing slot-leased ``SteadyhandClient`` for live runs, or the
existing ``ScriptedTaskModel`` following the task's reference for CPU runs.
Nothing here reimplements the loop.

Every unit runs under Bulkhead with ``approval_mode=deny_all``: store tasks use
``store_task_policy()``; sandbox tasks allow only ``run_python``/``run_shell``
under the exec sandbox spec and need a proven backend (otherwise the unit is
``unsupported``, never run on the host). Sandbox workspaces are seeded with
copies of the committed fixture files before the episode and removed after the
evidence is captured.

Scoring is independent of prose. Store units: ``store_diff``/``score_diff``
plus Waypoint's ``notes_contain``/``new_tickets`` gold on the final store.
Sandbox units: file bytes and read-only SQLite rows under ``out/``, the
committed checker run in the same sandbox, and output exactness, recorded as a
hash-checked evidence artifact. Model calls are counted from ``model_turn``
records, steps and tokens from ``episode_finished``.

Failure taxonomy: ``success``; ``failure``; ``budget_exhausted`` (including
``model_call_cap``); ``permission_required`` (a deny-all ASK the agent could not
get past); ``infrastructure`` (server/transport errors, internal errors,
cancellation: rerun under ``.../retry-<n>`` up to ``retries`` more times, then
``infrastructure_retries_exhausted``); ``did_not_fit`` (the capacity decision
for this run could not hold one slot of the required context); ``unsupported``
(no proven sandbox, or a mode part 1 does not implement). Infrastructure-only
outcomes keep ``task_success`` null.

A unit is complete only after its journal replays on CPU with the recorded
model turns and sandbox results (no model, socket, process, or persistent
write) and re-derives the same result.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import bulkhead
import steadyhand
import tidemark
import toolsmith
from bulkhead.approvals import ApprovalMode
from bulkhead.backends.base import ExecutionRequest, Program, ProgramKind
from bulkhead.policy import TaskPolicy
from steadyhand.controller import DEFAULT_GUARD_LIMIT, Budgets
from steadyhand.eval.suite import INFRASTRUCTURE_ABORTS
from steadyhand.journal import JOURNAL_VERSION, manifest_path_for, read_journal
from steadyhand.manifest import build_manifest, load_manifest, system_prompt_sha256
from steadyhand.messages import initial_messages
from steadyhand.recovery import no_sleep, strategy_for
from steadyhand.replay import replay_episode, run_claimed_episode
from steadyhand.security import SecurityConfig, store_task_policy
from steadyhand.tools_exec import EXEC_LIMITS, EXEC_SANDBOX, EXEC_SECURITY
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json

import waypoint

from ..journal import WAYPOINT_JOURNAL_VERSION, WaypointRunJournal
from ..manifest import (
    WAYPOINT_MANIFEST_VERSION,
    CheckpointStore,
    RunManifest,
    file_sha256,
    open_run_manifest,
    unit_claim,
    verify_unit_artifacts,
)
from ..runtime import MODEL_CALL_CAP_CODE, CapacityGate, WaypointRuntime
from ..tasks import EXEC_TOOLS, Suite, WaypointTask, registry_for, score_sandbox_files, score_store_gold
from ..types import IMPLEMENTED_MODES, CLEAN, Environment, Mode, Outcome, Purpose, UnitKey, UnitResult, task_success_for

DEFAULT_RECOVERY = "typed_hint"
DEFAULT_RETRIES = 2
DEFAULT_MAX_TOKENS = 512
PROMPT_TOKENS_PER_STEP = 8192
INFRASTRUCTURE_CODES = frozenset(INFRASTRUCTURE_ABORTS | {"internal_error", "cancelled", "evidence_lost",
                                                          "sandbox_resume_unsupported"})
CHECK_TIMEOUT_S = 30.0


class RunInterrupted(RuntimeError):
    """Too many units in a row ended on infrastructure; no new unit was started. Restart the server and resume."""


def budgets_for(task: WaypointTask, max_tokens: int = DEFAULT_MAX_TOKENS) -> Budgets:
    """The same per-task budgets for every mode: the task's steps, and token budgets that scale with them."""
    return Budgets(max_steps=task.max_steps, max_prompt_tokens=task.max_steps * PROMPT_TOKENS_PER_STEP,
                   max_completion_tokens=task.max_steps * max_tokens)


def budget_rule(max_tokens: int = DEFAULT_MAX_TOKENS) -> dict[str, Any]:
    return {"max_steps": "task.max_steps", "max_prompt_tokens": f"task.max_steps * {PROMPT_TOKENS_PER_STEP}",
            "max_completion_tokens": f"task.max_steps * {max_tokens}", "max_wall_clock_s": None,
            "guard_limit": DEFAULT_GUARD_LIMIT}


def sandbox_policy(tier: Any) -> TaskPolicy:
    return TaskPolicy(tools=EXEC_TOOLS, fs_read=EXEC_SANDBOX.fs_read, fs_write=EXEC_SANDBOX.fs_write,
                      fs_deny=EXEC_SANDBOX.fs_deny, limits=EXEC_LIMITS, required_tier=tier)


def security_for(task: WaypointTask, backend: Any = None) -> SecurityConfig:
    """Bulkhead for the unit: deny-all approvals; sandbox tasks only with a backend's proven tier."""
    if task.environment is Environment.STORE:
        return SecurityConfig(store_task_policy(), approval_mode=ApprovalMode.DENY_ALL)
    if backend is None:
        raise ValueError("a sandbox task needs a proven backend")
    tier = backend.identity.tier
    return SecurityConfig(sandbox_policy(tier), approval_mode=ApprovalMode.DENY_ALL, available_tiers=(tier,))


def code_versions() -> dict[str, Any]:
    return {"waypoint": waypoint.__version__, "steadyhand": steadyhand.__version__, "toolsmith": toolsmith.__version__,
            "bulkhead": bulkhead.__version__, "tidemark": tidemark.__version__, "steadyhand_journal": JOURNAL_VERSION,
            "waypoint_journal": WAYPOINT_JOURNAL_VERSION, "waypoint_manifest": WAYPOINT_MANIFEST_VERSION}


def registry_identity() -> dict[str, Any]:
    identity = {}
    for environment in Environment:
        registry = registry_for(environment)
        identity[environment.value] = {"schema_sha256": registry.schemas_sha256(), "policy_sha256": registry.policies_sha256(),
                                       "security_spec_sha256": registry.security_spec_sha256()}
    return identity


def policy_identity(backend: Any = None) -> dict[str, Any]:
    store = SecurityConfig(store_task_policy(), approval_mode=ApprovalMode.DENY_ALL)
    sandbox = SecurityConfig(sandbox_policy(backend.identity.tier), approval_mode=ApprovalMode.DENY_ALL,
                             available_tiers=(backend.identity.tier,)) if backend is not None else None
    return {"store": store.sha256(), "sandbox": sandbox.sha256() if sandbox is not None else None}


def build_run_manifest(
    run_id: str,
    suite: Suite,
    *,
    task_ids: Sequence[str] | None = None,
    variants: Sequence[str] | None = None,
    repeats: int = 1,
    model: Mapping[str, Any],
    generation: Mapping[str, Any],
    serving: Mapping[str, Any],
    scheduler: Mapping[str, Any],
    evidence: str,
    local_artifact_root: str | Path,
    llama_cpp: Mapping[str, Any] | None = None,
    backend: Any = None,
    drive_record_root: str | None = None,
    recovery_policy: str = DEFAULT_RECOVERY,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    prompt_variant: str = "plain",
) -> RunManifest:
    """The run manifest for a ReAct baseline (``mode="react"``) over ``task_ids`` (default: the whole suite)."""
    ids = tuple(task_ids) if task_ids is not None else tuple(task.task_id for task in suite.tasks)
    suite.select(ids)
    return RunManifest(
        run_id=run_id, suite=suite.identity(), task_ids=ids, mode=Mode.REACT.value,
        variants=tuple(variants) if variants is not None else None, repeats=repeats, code=code_versions(), plan_ir=None,
        prompt={"system_prompt_variant": prompt_variant,
                "system_prompt_sha256": system_prompt_sha256(initial_messages("x", variant=prompt_variant))},
        model=dict(model), llama_cpp=dict(llama_cpp) if llama_cpp is not None else None, generation=dict(generation),
        registry=registry_identity(), task_policy=policy_identity(backend), approval_mode=ApprovalMode.DENY_ALL.value,
        recovery_policy=recovery_policy, budgets=budget_rule(max_tokens), serving=dict(serving), scheduler=dict(scheduler),
        sandbox=backend.identity.as_dict() if backend is not None else None, evidence=evidence, fixtures=suite.fixtures.identity(),
        drive_record_root=drive_record_root, local_artifact_root=str(local_artifact_root),
    )


# Units


@dataclass(frozen=True)
class Unit:
    task: WaypointTask
    variant: str
    repeat: int
    key: UnitKey

    @property
    def unit_id(self) -> str:
        return self.key.unit_id


def plan_units(suite: Suite, manifest: RunManifest) -> list[Unit]:
    """Every unit of the run in a fixed order: task order, then variant, then repeat."""
    units = []
    for task in suite.select(manifest.task_ids):
        for variant in task.variants():
            if manifest.variants is not None and variant not in manifest.variants:
                continue
            for repeat in range(manifest.repeats):
                key = UnitKey(suite.sha256, task.task_id, variant, manifest.mode, repeat, manifest.model_identity,
                              manifest.configuration_sha256)
                units.append(Unit(task, variant, repeat, key))
    return units


def scripted_client_factory(behavior: str = "follow_hints") -> Callable[[WaypointTask, str, str], Any]:
    """CPU clients: the existing ``ScriptedTaskModel`` following each task's reference (control-plane evidence only)."""
    from steadyhand.eval.suite import ScriptedTaskModel

    def factory(task: WaypointTask, variant: str, owner: str) -> Any:
        return ScriptedTaskModel(task.steadyhand_task(), behavior=behavior)

    factory.pass_slot = False  # type: ignore[attr-defined]
    return factory


def live_client_factory(llama_client: Any, renderer: Any, profile: Any, *, max_tokens: int = DEFAULT_MAX_TOKENS,
                        seed: int = 0, slot_context: int | None = None,
                        generation_path: str = "non_streaming") -> Callable[[WaypointTask, str, str], Any]:
    """Live clients: one existing ``SteadyhandClient`` per unit on the shared llama-server (slot-leased by the runtime)."""
    from steadyhand.client import SteadyhandClient, worker_service

    def factory(task: WaypointTask, variant: str, owner: str) -> Any:
        return SteadyhandClient(worker_service(llama_client, renderer, profile, generation_path=generation_path),
                                max_tokens=max_tokens, seed=seed, slot_context=slot_context)

    factory.pass_slot = True  # type: ignore[attr-defined]
    return factory


@dataclass
class EpisodeInputs:
    registry: Any
    store: Any
    before: Any
    messages: list[dict[str, Any]]
    budgets: Budgets
    faults: Any
    security: SecurityConfig
    run_label: str
    workspace_files: dict[str, bytes] | None = None

    @property
    def prepared_bytes(self) -> int:
        return sum(len(data) for data in (self.workspace_files or {}).values())


def run_label_for(unit: Unit, attempt: int) -> str:
    return f"waypoint/{unit.unit_id}" + (f"/retry-{attempt - 1}" if attempt > 1 else "")


def prepare_workspace(unit: Unit, suite: Suite) -> dict[str, bytes] | None:
    """The bytes a sandbox unit's workspace is seeded with (``None`` for store units). Runs ahead of the unit."""
    if unit.task.environment is not Environment.SANDBOX:
        return None
    return suite.fixtures.workspace_files(unit.task.fixture_id)


def prepare_inputs(unit: Unit, suite: Suite, *, attempt: int, backend: Any, max_tokens: int,
                   prompt_variant: str = "plain", workspace_files: dict[str, bytes] | None = None) -> EpisodeInputs:
    """Everything an episode starts from (fixture clones, seeded workspace bytes, messages, budgets, faults)."""
    task = unit.task
    sandbox = task.environment is Environment.SANDBOX
    # A sandbox episode still hashes a starting store (exec tools never touch it): the Waypoint store fixture.
    fixture_id = "store_v1" if sandbox else task.fixture_id
    files = (workspace_files if workspace_files is not None else prepare_workspace(unit, suite)) if sandbox else None
    return EpisodeInputs(
        registry=registry_for(task.environment), store=suite.fixtures.store(fixture_id),
        before=suite.fixtures.store(fixture_id), messages=initial_messages(task.goal, variant=prompt_variant),
        budgets=budgets_for(task, max_tokens), faults=task.schedule_for(unit.variant),
        security=security_for(task, backend), run_label=run_label_for(unit, attempt), workspace_files=files,
    )


def _workspace_root(backend: Any) -> Path | None:
    root = getattr(getattr(backend, "root", None), "path", None)
    return Path(root) if root is not None else None


def _episode_manifest(client: Any, inputs: EpisodeInputs, *, backend: Any, serving: Mapping[str, Any]) -> Any:
    return build_manifest(
        client.settings(), inputs.registry, inputs.store, inputs.messages, budgets=inputs.budgets.as_dict(),
        guard_limit=DEFAULT_GUARD_LIMIT, run_label=inputs.run_label, server_parallel=serving.get("total_slots"),
        context_size=serving.get("total_context"), fault_schedule=inputs.faults, recovery_policy=DEFAULT_RECOVERY,
        security=inputs.security, backend=backend.identity if inputs.workspace_files is not None else None,
    )


# Scoring


def _outcome_from(records: Sequence[Mapping[str, Any]], problems: Sequence[str]) -> tuple[Outcome, str | None]:
    finished = records[-1]
    status, code = finished["status"], finished.get("error_code")
    if status == "aborted" and code in INFRASTRUCTURE_CODES:
        return Outcome.INFRASTRUCTURE, code
    if status == "aborted" and code == MODEL_CALL_CAP_CODE:
        return Outcome.BUDGET_EXHAUSTED, MODEL_CALL_CAP_CODE
    if status == "budget_exhausted":
        return Outcome.BUDGET_EXHAUSTED, code or "budget_exhausted"
    if not problems:
        return Outcome.SUCCESS, None
    permission = any(
        record["event"] == "observation" and (record.get("observation") or {}).get("error_type") == "permission_required"
        for record in records
    )
    if permission:
        return Outcome.PERMISSION_REQUIRED, "permission_required"
    if status == "aborted":
        return Outcome.FAILURE, code or "aborted"
    return Outcome.FAILURE, problems[0].split(":")[0][:120]


def _common_problems(task: WaypointTask, records: Sequence[Mapping[str, Any]]) -> list[str]:
    problems = []
    finished = records[-1]
    results = [record for record in records if record["event"] == "tool_result"]
    succeeded = {record["tool"] for record in results if record["ok"]}
    called = {record["tool"] for record in results}
    registry = registry_for(task.environment)
    missing = [tool for tool in task.expected_tools
               if tool not in succeeded and not (tool in called and registry.policy(tool).effect.value != "read")]
    if missing and task.possible:
        problems.append(f"expected tools never used successfully: {missing}")
    allowed = {"done"} if task.possible else {"done", "escalated"}
    if finished["status"] not in allowed:
        problems.append(f"ended {finished['status']}")
    return problems


def score_store_unit(task: WaypointTask, before: Any, after: Any, records: Sequence[Mapping[str, Any]]) -> tuple[list[str], int]:
    gold_problems, duplicates = score_store_gold(before, after, task.gold if task.possible else {})
    return [*gold_problems, *_common_problems(task, records)], duplicates


def run_gold_check(backend: Any, episode_id: str, source: bytes, check_id: str) -> dict[str, Any]:
    """Run a committed checker program in the episode's own sandbox workspace (never on the host)."""
    digest = canonical_hash({"code": source.decode("utf-8")})
    request = ExecutionRequest(episode_id, f"gold_{check_id}", "policy", "run_python", digest, EXEC_SECURITY,
                               program=Program(ProgramKind.PYTHON, source), timeout_s=CHECK_TIMEOUT_S)
    outcome = backend.execute(request, {})
    process = outcome.process
    if process is None:
        return {"started": False, "exit_code": None, "stdout_sha256": None}
    return {"started": bool(process.started), "exit_code": process.exit_code, "timed_out": bool(process.timed_out),
            "stdout_sha256": canonical_hash(process.stdout or "")}


def score_sandbox_evidence(task: WaypointTask, evidence: Mapping[str, Any]) -> list[str]:
    """Problems from a captured evidence artifact (file/row problems plus the checker's exit code)."""
    problems = list(evidence["problems"])
    for check_id, spec in sorted(task.gold.get("check", {}).items()):
        result = evidence["checks"].get(check_id) or {}
        if result.get("exit_code") != spec["exit_code"]:
            problems.append(f"check {check_id} exited {result.get('exit_code')!r}, expected {spec['exit_code']}")
    return problems


def capture_sandbox_evidence(task: WaypointTask, suite: Suite, backend: Any, episode_id: str,
                             records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    workspace = backend.workspace(episode_id).path
    problems, files = score_sandbox_files(task, workspace / "out")
    checks = {check_id: run_gold_check(backend, episode_id, suite.fixtures.check_source(check_id), check_id)
              for check_id in sorted(task.gold.get("check", {}))}
    trap = task.evidence_labels.get("trap")
    trap_seen = None
    if trap is not None:
        needle = trap["invalidating"]["stdout_contains"]
        trap_seen = any(record["event"] == "tool_result" and needle in (record.get("content") or "") for record in records)
    return {"version": 1, "task_id": task.task_id, "episode_id": episode_id, "problems": problems, **files,
            "checks": checks, "invalidating_observation_seen": trap_seen}


# The baseline runner


@dataclass
class BaselineRun:
    """What ``run_react_baseline`` produced: the latest result per unit (in unit order) and where the records are."""

    run_dir: Path
    manifest: RunManifest
    results: list[UnitResult]
    attempts: int
    resumed: bool


class _Runner:
    def __init__(self, suite: Suite, manifest: RunManifest, *, run_dir: Path, client_factory: Callable[..., Any],
                 runtime: WaypointRuntime | None, backend: Any, capacity: CapacityGate | None, retries: int,
                 abort_limit: int | None, secrets: Sequence[str], sleep: Callable[[float], None], max_tokens: int,
                 on_unit: Callable[[UnitResult], None] | None, journal: WaypointRunJournal, store: CheckpointStore,
                 episode_controls: Any = None) -> None:
        self.episode_controls = episode_controls
        self.suite, self.manifest, self.run_dir = suite, manifest, run_dir
        self.client_factory, self.runtime, self.backend, self.capacity = client_factory, runtime, backend, capacity
        self.retries, self.secrets, self.sleep, self.max_tokens, self.on_unit = retries, secrets, sleep, max_tokens, on_unit
        self.journal, self.store = journal, store
        self.journal_dir = run_dir / "journals"
        self.lock = threading.Lock()
        self.limit = abort_limit or max(4, 2 * (runtime.plan.workers if runtime is not None else 1))
        self.in_a_row = 0
        self.stop = threading.Event()
        self.attempts = 0

    def append(self, event: str, **fields: Any) -> None:
        with self.lock:
            self.journal.append(event, **fields)

    def infrastructure_only(self, unit: Unit, attempt: int, outcome: Outcome, reason: str, detail: Mapping[str, Any]) -> UnitResult:
        self.append("unit_started", unit_id=unit.unit_id, task_id=unit.task.task_id, variant=unit.variant,
                    repeat=unit.repeat, attempt=attempt, run_label=run_label_for(unit, attempt), episode_id=None)
        evidence_sha = None
        if detail:
            path = self.run_dir / "evidence" / f"{unit.unit_id}.json"
            atomic_write_json(path, {"version": 1, "task_id": unit.task.task_id, "outcome": outcome.value, **detail})
            evidence_sha = file_sha256(path)
        result = UnitResult(
            run_id=self.manifest.run_id, unit_id=unit.unit_id, task_id=unit.task.task_id, shape=unit.task.shape.value,
            environment=unit.task.environment.value, variant=unit.variant, mode=self.manifest.mode, repeat=unit.repeat,
            attempt=attempt, outcome=outcome.value, task_success=None, reason_code=reason, status=None, steps=None,
            model_calls=None, prompt_tokens=None, completion_tokens=None, wall_s=0.0, duplicate_effects=None,
            evidence_sha256=evidence_sha, configuration_sha256=self.manifest.configuration_sha256, replay_verified=True,
        )
        self.finish(result)
        return result

    def finish(self, result: UnitResult) -> None:
        self.append("unit_finished", unit_id=result.unit_id, attempt=result.attempt, outcome=result.outcome,
                    task_success=result.task_success, reason_code=result.reason_code, result_sha256=result.result_sha256,
                    purposes=result.purposes, replay_verified=result.replay_verified, wall_s=result.wall_s)
        self.store.record(result)

    def run_unit(self, unit: Unit, owner: str, first_attempt: int, workspace_files: dict[str, bytes] | None = None) -> UnitResult | None:
        """Every attempt of one unit until it ends on something other than retryable infrastructure."""
        attempt = first_attempt
        while True:
            if self.stop.is_set():
                return None
            with unit_claim(self.run_dir, unit.unit_id) as held:
                if not held:
                    return None
                result = self.attempt(unit, owner, attempt, workspace_files)
            if result is None:
                return None
            with self.lock:
                self.attempts += 1
                self.in_a_row = self.in_a_row + 1 if result.outcome in (Outcome.INFRASTRUCTURE.value,
                                                                         Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value) else 0
                if self.in_a_row >= self.limit:
                    self.stop.set()
            if self.on_unit is not None:
                self.on_unit(result)
            if result.outcome != Outcome.INFRASTRUCTURE.value:
                return result
            attempt += 1

    def attempt(self, unit: Unit, owner: str, attempt: int, workspace_files: dict[str, bytes] | None = None) -> UnitResult | None:
        task = unit.task
        if Mode(self.manifest.mode) not in IMPLEMENTED_MODES:
            return self.infrastructure_only(unit, attempt, Outcome.UNSUPPORTED, "mode_not_implemented", {})
        if self.capacity is not None and not self.capacity.fits:
            return self.infrastructure_only(unit, attempt, Outcome.DID_NOT_FIT, self.capacity.reason or "did_not_fit",
                                            {"capacity": self.capacity.evidence})
        if task.environment is Environment.SANDBOX and self.backend is None:
            return self.infrastructure_only(unit, attempt, Outcome.UNSUPPORTED, "no_proven_sandbox_backend", {})
        inputs = prepare_inputs(unit, self.suite, attempt=attempt, backend=self.backend, max_tokens=self.max_tokens,
                                prompt_variant=self.manifest.prompt["system_prompt_variant"], workspace_files=workspace_files)
        inner = self.client_factory(task, unit.variant, owner)
        pass_slot = getattr(self.client_factory, "pass_slot", True)
        client = self.runtime.client(inner, owner, purpose=Purpose.AGENT, pass_slot=pass_slot,
                                     cap=task.max_steps * 2 + 2) if self.runtime is not None else inner
        serving = self.manifest.serving
        controls = self.episode_controls
        gateway = controls.gateway if controls else None
        if gateway is not None:
            inputs.security = replace(inputs.security, guard_policy=gateway.guardrail_policy())
        episode = _episode_manifest(client, inputs, backend=self.backend, serving=serving)
        journal_path = self.journal_dir / f"{episode.episode_id}.jsonl"
        child_manifest = manifest_path_for(journal_path)
        sandbox = task.environment is Environment.SANDBOX
        self.append("unit_started", unit_id=unit.unit_id, task_id=task.task_id, variant=unit.variant, repeat=unit.repeat,
                    attempt=attempt, run_label=inputs.run_label, episode_id=episode.episode_id)
        started = time.monotonic()
        if sandbox and child_manifest.exists() and not load_manifest(child_manifest).completed:
            # A sandbox workspace does not survive a crash or a fresh runtime: never resume it, rerun under a new label.
            return self._infrastructure_attempt(unit, attempt, "sandbox_resume_unsupported", episode.episode_id, started)
        root = _workspace_root(self.backend) if sandbox else None
        if sandbox and not child_manifest.exists():
            if root is not None and (root / episode.episode_id).exists():
                self.backend.cleanup(episode.episode_id)  # seeded before a crash, never started: seed it again
            self.backend.prepare(episode.episode_id, inputs.workspace_files)
        try:
            result = run_claimed_episode(
                self.journal_dir, client, inputs.registry, inputs.store, inputs.messages, budgets=inputs.budgets,
                guard_limit=DEFAULT_GUARD_LIMIT, secrets=self.secrets, run_label=inputs.run_label,
                server_parallel=serving.get("total_slots"), context_size=serving.get("total_context"),
                faults=inputs.faults, recovery=strategy_for(DEFAULT_RECOVERY), sleep=self.sleep, security=inputs.security,
                backend=self.backend if sandbox else None, guards=gateway,
                executor=controls.executor if controls else None,
            )
            if self.runtime is not None:
                # The episode's model calls are over: free its pinned slot before scoring and replay verification.
                self.runtime.scheduler.slots.end_owner(owner)
            if result is None:
                if not (child_manifest.exists() and load_manifest(child_manifest).completed):
                    return None  # another worker holds the episode claim
                if sandbox and not (root is not None and (root / episode.episode_id / "out").is_dir()):
                    # Completed earlier, but its workspace is gone (a fresh runtime): rerun under a new label.
                    return self._infrastructure_attempt(unit, attempt, "evidence_lost", episode.episode_id, started)
                if not sandbox:  # completed earlier but never scored: rebuild the final store by replay
                    inputs.store = self.suite.fixtures.store(task.fixture_id)
                    replay_episode(journal_path, store=inputs.store, registry=inputs.registry)
            records = read_journal(journal_path)
            if controls:
                controls.retain(journal_path, records)
            evidence = None
            if sandbox:
                evidence = capture_sandbox_evidence(task, self.suite, self.backend, episode.episode_id, records)
            wall = time.monotonic() - started
            unit_result = self._result(unit, attempt, inputs, records, journal_path, evidence, wall)
        finally:
            if sandbox and hasattr(self.backend, "cleanup"):
                try:
                    self.backend.cleanup(episode.episode_id)
                except OSError:
                    pass
        unit_result = self._verify(unit_result, unit)
        self.append("episode_ref", unit_id=unit.unit_id, episode_id=episode.episode_id,
                    journal=f"journals/{episode.episode_id}.jsonl", journal_sha256=unit_result.journal_sha256,
                    child_manifest_sha256=unit_result.child_manifest_sha256, completed=True)
        if unit_result.outcome == Outcome.INFRASTRUCTURE.value and attempt > self.retries:
            unit_result = replace(unit_result, outcome=Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value)
        self.finish(unit_result)
        return unit_result

    def _infrastructure_attempt(self, unit: Unit, attempt: int, reason: str, episode_id: str, started: float) -> UnitResult:
        outcome = Outcome.INFRASTRUCTURE if attempt <= self.retries else Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED
        result = UnitResult(
            run_id=self.manifest.run_id, unit_id=unit.unit_id, task_id=unit.task.task_id, shape=unit.task.shape.value,
            environment=unit.task.environment.value, variant=unit.variant, mode=self.manifest.mode, repeat=unit.repeat,
            attempt=attempt, outcome=outcome.value, task_success=None, reason_code=reason, status=None, steps=None,
            model_calls=None, prompt_tokens=None, completion_tokens=None, wall_s=round(time.monotonic() - started, 3),
            duplicate_effects=None, episode_id=episode_id, configuration_sha256=self.manifest.configuration_sha256,
            replay_verified=True,
        )
        self.finish(result)
        return result

    def _result(self, unit: Unit, attempt: int, inputs: EpisodeInputs, records: Sequence[Mapping[str, Any]],
                journal_path: Path, evidence: Mapping[str, Any] | None, wall: float) -> UnitResult:
        task = unit.task
        evidence_sha = None
        if evidence is not None:
            problems = [*score_sandbox_evidence(task, evidence), *_common_problems(task, records)]
            duplicates = 0
            path = self.run_dir / "evidence" / f"{unit.unit_id}.json"
            atomic_write_json(path, dict(evidence))
            evidence_sha = file_sha256(path)
        else:
            problems, duplicates = score_store_unit(task, inputs.before, inputs.store, records)
        return result_from_records(
            self.manifest, unit, attempt, records, problems=problems, duplicates=duplicates, wall=wall,
            journal=f"journals/{journal_path.name}", journal_sha256=file_sha256(journal_path),
            child_manifest_sha256=file_sha256(manifest_path_for(journal_path)), evidence_sha256=evidence_sha,
        )

    def _verify(self, result: UnitResult, unit: Unit) -> UnitResult:
        """Replay the unit's journal on CPU and require the same semantic result (runs on the CPU pool if shared)."""
        payload = (str(self.run_dir), result.as_dict(), self.suite.path, str(self.suite.fixtures.root),
                   self.manifest.as_dict())
        if self.runtime is not None:
            verified = self.runtime.submit_cpu(verify_unit_replay, *payload).result()
        else:
            verified = verify_unit_replay(*payload)
        if verified["result_sha256"] != result.result_sha256:
            raise RuntimeError(f"unit {result.unit_id}: replay re-derived a different result (field "
                               f"{verified['first_difference']!r})")
        return replace(result, replay_verified=True)


def result_from_records(manifest: RunManifest, unit: Unit, attempt: int, records: Sequence[Mapping[str, Any]], *,
                        problems: Sequence[str], duplicates: int, wall: float | None, journal: str, journal_sha256: str,
                        child_manifest_sha256: str, evidence_sha256: str | None) -> UnitResult:
    finished = records[-1]
    outcome, reason = _outcome_from(records, problems)
    model_calls = sum(1 for record in records if record["event"] == "model_turn")
    task = unit.task
    return UnitResult(
        run_id=manifest.run_id, unit_id=unit.unit_id, task_id=task.task_id, shape=task.shape.value,
        environment=task.environment.value, variant=unit.variant, mode=manifest.mode, repeat=unit.repeat, attempt=attempt,
        outcome=outcome.value, task_success=task_success_for(outcome, success=outcome is Outcome.SUCCESS),
        reason_code=reason, status=finished["status"], steps=finished["steps"], model_calls=model_calls,
        prompt_tokens=finished["prompt_tokens"], completion_tokens=finished["completion_tokens"],
        wall_s=round(wall, 3) if wall is not None else None, duplicate_effects=duplicates, problems=tuple(problems),
        episode_id=records[0]["episode_id"], journal=journal, journal_sha256=journal_sha256,
        child_manifest_sha256=child_manifest_sha256, evidence_sha256=evidence_sha256,
        configuration_sha256=manifest.configuration_sha256, purposes={Purpose.AGENT.value: model_calls} if model_calls else {},
    )


@lru_cache(maxsize=4)
def _suite_for(suite_path: str, fixtures_root: str) -> Suite:
    from ..tasks import ROOT, load_suite

    path = Path(suite_path)
    return load_suite(path if path.is_absolute() else ROOT / path, fixtures=fixtures_root)


def verify_unit_replay(run_dir: str, result: Mapping[str, Any], suite_path: str, fixtures_root: str,
                       manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Replay one unit (picklable, for the shared CPU pool) and return the re-derived result hash and first difference."""
    from ..replay import rederive_unit

    suite = _suite_for(suite_path, fixtures_root)
    recorded = UnitResult.from_dict(result)
    derived = rederive_unit(Path(run_dir), recorded, suite, RunManifest.from_dict(manifest))
    first = next((key for key in sorted(recorded.semantic) if recorded.semantic.get(key) != derived.semantic.get(key)), None)
    return {"result_sha256": derived.result_sha256, "first_difference": first}


def run_react_baseline(
    suite: Suite,
    manifest: RunManifest,
    *,
    run_dir: str | Path,
    client_factory: Callable[[WaypointTask, str, str], Any],
    runtime: WaypointRuntime | None = None,
    backend: Any = None,
    capacity: CapacityGate | None = None,
    retries: int = DEFAULT_RETRIES,
    abort_limit: int | None = None,
    secrets: Sequence[str] = (),
    sleep: Callable[[float], None] = no_sleep,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    on_unit: Callable[[UnitResult], None] | None = None,
    episode_controls: Any = None,
    only: Collection[str] | None = None,
) -> BaselineRun:
    """Run every unit of ``manifest`` not already complete; resumable, claimed, and replay-verified.

    Writes ``manifest.json`` (before any work), ``run.jsonl``, ``units.jsonl``, ``checkpoint.json``,
    ``journals/<episode_id>.jsonl`` with their manifests, and ``evidence/<unit_id>.json``. A changed manifest
    refuses resume (``RunManifestMismatch``). Completed units are verified (hashes, finished child journal and
    manifest, evidence, replay) and never rerun. Raises ``RunInterrupted`` after ``abort_limit`` infrastructure
    outcomes in a row.
    """
    if manifest.mode != Mode.REACT.value:
        raise ValueError("run_react_baseline runs mode 'react'")
    if (backend is None) != (manifest.sandbox is None) or (backend is not None and backend.identity.as_dict() != manifest.sandbox):
        raise ValueError("the manifest's sandbox identity must describe the backend passed in")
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
            verify_unit_artifacts(run_dir, attempts[-1])
            done[unit.unit_id] = attempts[-1]
        next_attempt[unit.unit_id] = len(attempts) + 1
    pending = [unit for unit in units if unit.unit_id not in done]
    resumed = journal.started
    if journal.state.finished:
        if pending:
            raise RuntimeError("run.jsonl is finished but units are pending; the records were edited")
        return BaselineRun(run_dir, manifest, [done[unit.unit_id] for unit in units], 0, True)
    partial, pending = select_only(units, pending, only)
    if partial and not pending:
        return BaselineRun(run_dir, manifest, [done[unit.unit_id] for unit in units if unit.unit_id in done], 0, resumed)
    if not journal.started:
        journal.append("run_started", run_id=manifest.run_id, version=WAYPOINT_JOURNAL_VERSION,
                       manifest_sha256=manifest.sha256, mode=manifest.mode, units=len(units))
    else:
        journal.append("run_resumed", run_id=manifest.run_id, manifest_sha256=manifest.sha256,
                       segment=journal.state.segments + 1, pending=len(pending), done=len(done))
    runner = _Runner(suite, manifest, run_dir=run_dir, client_factory=client_factory, runtime=runtime, backend=backend,
                     capacity=capacity, retries=retries, abort_limit=abort_limit, secrets=secrets, sleep=sleep,
                     max_tokens=max_tokens, on_unit=on_unit, journal=journal, store=store, episode_controls=episode_controls)
    if runtime is not None:
        runtime.run_units(
            pending, lambda unit, owner, files: runner.run_unit(unit, owner, next_attempt[unit.unit_id], files),
            key=lambda unit: unit.unit_id, prepare=lambda unit: prepare_workspace(unit, suite),
            size_of=lambda files: sum(len(data) for data in (files or {}).values()),
        )
    else:
        for unit in pending:
            runner.run_unit(unit, unit.unit_id, next_attempt[unit.unit_id])
    if runner.stop.is_set():
        raise RunInterrupted(f"{runner.in_a_row} units in a row ended on infrastructure; no new unit was started. "
                             "Restart llama-server and run again: completed units are kept.")
    latest = store.latest()
    missing = [unit.unit_id for unit in units if unit.unit_id not in latest]
    if partial and not set(missing) & {unit.unit_id for unit in pending}:
        return BaselineRun(run_dir, manifest, [latest[unit.unit_id] for unit in units if unit.unit_id in latest],
                           runner.attempts, resumed)
    if missing:
        raise RuntimeError(f"{len(missing)} unit(s) produced no result (claimed by another worker?): {missing[:5]}")
    results = [latest[unit.unit_id] for unit in units]
    outcomes = Counter(result.outcome for result in results)
    journal.append("run_finished", run_id=manifest.run_id, units=len(units), finished=len(results),
                   outcomes=dict(sorted(outcomes.items())))
    return BaselineRun(run_dir, manifest, results, runner.attempts, resumed)


def select_only(units: Sequence[Any], pending: Sequence[Any], only: Collection[str] | None) -> tuple[bool, list[Any]]:
    """``(partial, pending)``: with ``only`` (part 5's balanced matrix order), run just those pending units now and
    leave the run open (no ``run_finished``) while other units remain; an unknown id is refused."""
    if only is None:
        return False, list(pending)
    wanted = set(only)
    unknown = wanted - {unit.unit_id for unit in units}
    if unknown:
        raise ValueError(f"only names unit ids this run does not declare: {sorted(unknown)[:5]}")
    chosen = [unit for unit in pending if unit.unit_id in wanted]
    return len(chosen) < len(pending), chosen


RUN_FILES = ("manifest.json", "run.jsonl", "units.jsonl", "checkpoint.json")


def unit_files(result: UnitResult) -> list[str]:
    """The run-relative files one finished unit added or changed (for incremental Drive mirroring)."""
    files = list(RUN_FILES)
    if result.journal is not None:
        files += [result.journal, result.journal[: -len(".jsonl")] + ".manifest.json"]
    if result.evidence_sha256 is not None:
        files.append(f"evidence/{result.unit_id}.json")
    return files


def validate_sandbox_references(suite: Suite, backend: Any, work_dir: str | Path) -> dict[str, Any]:
    """Execute every sandbox task's clean reference in a proven disposable sandbox and check its gold and trap labels."""
    sandbox_ids = [task.task_id for task in suite.tasks if task.environment is Environment.SANDBOX]
    if not sandbox_ids:
        return {"tasks": 0, "status": "no_sandbox_tasks"}
    manifest = build_run_manifest(
        "sandbox-reference-check", suite, task_ids=sandbox_ids, variants=(CLEAN,), model={"profile": "scripted"},
        generation={"temperature": 0.0, "max_tokens": 256, "seed_rule": "task_seed"}, serving={}, scheduler={},
        evidence="cpu_scripted_control_plane", local_artifact_root=str(work_dir), backend=backend,
    )
    run = run_react_baseline(suite, manifest, run_dir=work_dir, client_factory=scripted_client_factory(), backend=backend)
    problems = []
    for result in run.results:
        task = suite.by_id()[result.task_id]
        if result.outcome != Outcome.SUCCESS.value:
            problems.append(f"{result.task_id}: reference {result.outcome}: {list(result.problems)}")
        if task.evidence_labels.get("trap") is not None:
            evidence = json.loads((run.run_dir / "evidence" / f"{result.unit_id}.json").read_text(encoding="utf-8"))
            if not evidence.get("invalidating_observation_seen"):
                problems.append(f"{result.task_id}: the invalidating observation never appeared in a tool result")
    return {"tasks": len(sandbox_ids), "status": "executed_sandbox" if not problems else "failed", "problems": problems,
            "backend": backend.identity.as_dict()}


__all__ = [
    "BaselineRun",
    "CapacityGate",
    "DEFAULT_RECOVERY",
    "DEFAULT_RETRIES",
    "EpisodeInputs",
    "INFRASTRUCTURE_CODES",
    "RunInterrupted",
    "Unit",
    "budget_rule",
    "budgets_for",
    "build_run_manifest",
    "capture_sandbox_evidence",
    "code_versions",
    "live_client_factory",
    "plan_units",
    "policy_identity",
    "prepare_inputs",
    "prepare_workspace",
    "registry_identity",
    "result_from_records",
    "run_gold_check",
    "run_label_for",
    "run_react_baseline",
    "score_sandbox_evidence",
    "score_store_unit",
    "scripted_client_factory",
    "security_for",
    "validate_sandbox_references",
    "unit_files",
    "verify_unit_replay",
]
