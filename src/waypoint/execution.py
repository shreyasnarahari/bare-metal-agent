"""Node execution: tool-only and subtask paths, immutable node results, and the citing finalizer.

Every node instance runs as an ordinary claimed Steadyhand child episode under
Bulkhead, so there is exactly one privileged execution route:

- **Tool-only node.** A deterministic ``ToolCallClient`` (never a model, never
  a slot lease) returns one turn holding the node's resolved call and then one
  text turn. The call goes through Steadyhand's own validate -> guard ->
  authorize -> fault -> handler path, its recovery strategy, idempotency keys,
  journals, and taint. A runtime ASK the run's declared approver can answer
  uses Steadyhand's exact approval path: the child episode escalates with its
  ``approval_requested`` record, the approver decides that exact request, and a
  linked approved episode carrying one single-use grant runs the call. The
  grant's lifetime starts at the parent's last record, so a resume rebuilds the
  same approved episode id and never runs the call twice.
- **Subtask node.** The real Steadyhand loop with a slot-leased model client
  (``Purpose.NODE_AGENT``, its own lease owner, released when the instance
  ends), only the tools its declared effect allows (reads; writes add the
  reviewed writes; never an irreversible tool), a node-local charter
  (``waypoint.context``), and optionally a fresh Tidemark session with the
  node's plan recitation. It must answer with the declared output object.

Child episodes share the unit's one store. The scheduler's environment gate
lets reads overlap and gives writes exclusive access, so each child sees a
stable store, and replay re-runs children in their recorded start order. A
child that completed before a crash but was never recorded as a node result is
re-applied by replaying its own journal (never by running it again); an
incomplete irreversible child is never repeated (``unknown_effect``).

**Results.** ``NodeResult`` is immutable: run, execution, plan, node, attempt,
outcome and reason, goal, each instance's arguments hash and child episodes
(ids, journal and manifest hashes, approval parent), dependency result hashes,
the output schema hash and output artifact handle, trust and its sources,
model calls, tool calls, and usage. A part 3 result is ``DONE`` by the declared
execution-completion rule only (``completion_rule = execution_completion``);
it never claims a Waypoint monitor or postcondition passed (``monitor_ref`` is
null). In the part 4 repair modes (``ExecutionSetup.monitor`` set), each DONE
instance is checked on its worker while it still holds its locks
(``waypoint.monitor``), the node verdict is journaled as ``monitor_verdict``
before ``node_finished``, and the node is DONE only if it passed
(``completion_rule = monitor_pass``, ``monitor_ref`` = the verdict hash); a
failed verdict is ``postcondition_failed:<reason>`` and an unavailable one
infrastructure. A repair segment's child episodes get their own run labels
(``label_suffix``), so a retry is a new episode, and declared seeded faults
(``faults``) enter each child's manifest. Timings are volatile and kept out of
``result_sha256``.

**Finalizer.** One structured, tool-free, slot-leased model call
(``Purpose.SOLVER``) that sees only the DONE outputs (inline, or a handle when
too large) and their node ids, and must answer ``{answer, citations}`` with
citations drawn only from those ids. It is not called when required evidence is
missing (``solver_evidence_missing``); it cannot call tools or write memory.
"""

from __future__ import annotations

import json
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from bulkhead.approvals import ApprovalMode
from bulkhead.policy import Verdict
from steadyhand.controller import DEFAULT_GUARD_LIMIT, Budgets
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.manifest import load_manifest
from steadyhand.messages import initial_messages
from steadyhand.recovery import strategy_for
from steadyhand.registry import SteadyhandRegistry
from steadyhand.replay import replay_episode, run_claimed_episode
from steadyhand.security import SecurityConfig, resolve_approvals, run_approved_episode
from steadyhand.types import ModelTurn, ToolCall, TurnKind
from toolsmith.api import ChatCompletionRequest
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .artifacts import ArtifactError, ArtifactHandle, ArtifactStore, ArtifactView, value_bytes, value_sha256
from .context import (
    DEFAULT_MAX_INPUT_BYTES,
    InputsTooLarge,
    PlanRecitation,
    PlanSnapshot,
    node_charter,
    node_inputs,
    output_contract,
)
from .manifest import file_sha256
from .planir import TOOL_OUTPUT, Node, Plan
from .preflight import NodePreflight, PreflightContext
from .refs import DEFAULT_MAX_RESOLVED_BYTES, RefResolutionError, Resolution, ResolvedInstance, SourceOutput, output_schemas, resolve
from .scheduler import EXCLUSIVE, SHARED, InstanceOutcome, LockRequest, NodeState, Prepared, WorkItem, combine
from .security import NodeTrust, child_ended_untrusted, input_trust, output_trust, reauthorize
from .tool_contracts import PlanEffect, contract_for
from .types import Purpose

NODE_RESULT_VERSION = 1
TOOL_NODE_PROFILE = "waypoint-tool-node"
TOOL_NODE_SYSTEM = ("Waypoint executor: this episode runs exactly one planned tool call with arguments resolved from "
                    "earlier plan steps. No model is called.")
COMPLETION_RULE = "execution_completion"  # part 3: no postcondition, no monitor; weaker than a Waypoint pass
MONITOR_RULE = "monitor_pass"  # part 4 (waypoint/adapt): the node's monitor verdict passed
INFRASTRUCTURE_CODES = frozenset({"backend_error", "backend_timeout", "backend_connection_error", "invalid_backend_response",
                                  "internal_error", "cancelled"})
PROMPT_TOKENS_PER_STEP = 8192
_SAFE = re.compile(r"[^A-Za-z0-9_-]")
_REGISTRIES: dict[tuple[str, tuple[str, ...]], SteadyhandRegistry] = {}
_REGISTRY_LOCK = threading.Lock()


def snapshot_status(state: NodeState) -> str:
    return {NodeState.DONE: "done", NodeState.READY: "ready", NodeState.RUNNING: "running",
            NodeState.BLOCKED: "blocked", NodeState.PROVISIONAL: "blocked", NodeState.SKIPPED: "skipped"}.get(state, "failed")


# Tool-only nodes


class ToolCallClient:
    """A deterministic stand-in for the model in a tool-only node's child episode (module docstring)."""

    def __init__(self, tool: str, arguments: Mapping[str, Any], call_id: str) -> None:
        self.call = ToolCall(call_id, tool, json.dumps(dict(arguments), ensure_ascii=False, sort_keys=True,
                                                       separators=(",", ":")))
        self._sent = False

    def settings(self) -> dict[str, Any]:
        return {"profile": TOOL_NODE_PROFILE, "model": "waypoint/tool-only", "protocol": None, "use_grammars": False,
                "enable_thinking": False, "max_tokens": 1, "temperature": 0.0, "seed": 0, "slot_context": None}

    def resume_after(self, served: Sequence[Any]) -> None:
        self._sent = self._sent or any(turn.kind is TurnKind.TOOL_CALLS for _, turn in served)

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: Any = "auto", **options: Any) -> ModelTurn:
        if self._sent or tool_choice == "none":
            text = f"Node call {self.call.id} finished."
            return ModelTurn(TurnKind.TEXT, {"role": "assistant", "content": text}, (), text, None, 0, 0, None)
        self._sent = True
        message = {"role": "assistant", "content": None, "tool_calls": [self.call.to_openai()]}
        return ModelTurn(TurnKind.TOOL_CALLS, message, (self.call,), None, None, 0, 0, None)


def tool_node_messages(plan: Plan, node: Node, instance: ResolvedInstance) -> list[dict[str, Any]]:
    return [{"role": "system", "content": TOOL_NODE_SYSTEM},
            {"role": "user", "content": f"Plan {plan.sha256[:12]} node {instance.instance_id}: {node.goal}"}]


def call_id_for(instance_id: str) -> str:
    return "wp_" + _SAFE.sub("_", instance_id)


# Subtask registries


def subtask_tools(registry: SteadyhandRegistry, node: Node, allowed: Sequence[str] | None = None) -> tuple[str, ...]:
    """The tools a subtask may see: reviewed reads; a writing subtask adds reviewed writes; never an irreversible tool."""
    effects = {PlanEffect.READ} | ({PlanEffect.WRITE} if node.effect == "write" else set())
    names = []
    for name in registry.names():
        contract = contract_for(name)
        if contract is not None and contract.effect in effects and (allowed is None or name in allowed):
            names.append(name)
    return tuple(names)


def node_registry(source: SteadyhandRegistry, tools: Sequence[str]) -> SteadyhandRegistry:
    """A frozen registry holding only ``tools`` (same handlers, policies, result schemas, and security specs)."""
    key = (source.schemas_sha256(), tuple(tools))
    with _REGISTRY_LOCK:
        cached = _REGISTRIES.get(key)
        if cached is not None:
            return cached
        registry = SteadyhandRegistry()
        for name in tools:
            tool = source.get(name)
            registry.register(tool.handler, source.policy(name), source.semantic(name), source.result_schema(name),
                              security=source.security(name), program=source.program(name), parameters=tool.parameters,
                              description=tool.description)
        registry.freeze()
        _REGISTRIES[key] = registry
        return registry


# Values


@dataclass(frozen=True)
class EpisodeRef:
    """One child episode a node instance ran (or re-applied), by id and file hashes."""

    episode_id: str
    journal: str
    journal_sha256: str
    child_manifest_sha256: str
    approved_from: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "journal": self.journal, "journal_sha256": self.journal_sha256,
                "child_manifest_sha256": self.child_manifest_sha256, "approved_from": self.approved_from}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EpisodeRef:
        return cls(value["episode_id"], value["journal"], value["journal_sha256"], value["child_manifest_sha256"],
                   value["approved_from"])


@dataclass(frozen=True)
class InstanceRecord:
    instance_id: str
    index: int | None
    arguments_sha256: str
    outcome: str
    reason_code: str | None
    episodes: tuple[EpisodeRef, ...]
    model_calls: int
    tool_calls: int
    usage: Mapping[str, int]
    output_sha256: str | None
    child_untrusted: bool
    started: bool = True  # false for an instance dropped at the wall deadline before it ever ran

    def as_dict(self) -> dict[str, Any]:
        return {"instance_id": self.instance_id, "index": self.index, "arguments_sha256": self.arguments_sha256,
                "outcome": self.outcome, "reason_code": self.reason_code,
                "episodes": [episode.as_dict() for episode in self.episodes], "model_calls": self.model_calls,
                "tool_calls": self.tool_calls, "usage": dict(self.usage), "output_sha256": self.output_sha256,
                "child_untrusted": self.child_untrusted, "started": self.started}


@dataclass(frozen=True)
class NodeResult:
    """One node's immutable result (module docstring). ``timings`` is volatile."""

    run_id: str
    execution_id: str
    plan_sha256: str
    plan_version: int
    node_id: str
    kind: str
    tool: str | None
    attempt: int
    outcome: str
    reason_code: str | None
    completion_rule: str | None
    goal: str
    fanout: bool
    instances: tuple[InstanceRecord, ...]
    dependency_results: Mapping[str, str]
    refs: tuple[Mapping[str, Any], ...]
    output_schema_sha256: str | None
    output: ArtifactHandle | None
    output_sha256: str | None
    trust: NodeTrust
    model_calls: int
    tool_calls: int
    usage: Mapping[str, int]
    monitor_ref: str | None = None
    timings: Mapping[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.outcome == NodeState.DONE.value

    def semantic(self) -> dict[str, Any]:
        return {
            "version": NODE_RESULT_VERSION, "run_id": self.run_id, "execution_id": self.execution_id,
            "plan_sha256": self.plan_sha256, "plan_version": self.plan_version, "node_id": self.node_id, "kind": self.kind,
            "tool": self.tool, "attempt": self.attempt, "outcome": self.outcome, "reason_code": self.reason_code,
            "completion_rule": self.completion_rule, "goal_sha256": value_sha256(self.goal), "fanout": self.fanout,
            "instances": [instance.as_dict() for instance in self.instances],
            "dependency_results": dict(sorted(self.dependency_results.items())), "refs": [dict(ref) for ref in self.refs],
            "output_schema_sha256": self.output_schema_sha256,
            "output": self.output.as_dict() if self.output is not None else None, "output_sha256": self.output_sha256,
            "trust": self.trust.as_dict(), "model_calls": self.model_calls, "tool_calls": self.tool_calls,
            "usage": dict(self.usage), "monitor_ref": self.monitor_ref,
        }

    @property
    def result_sha256(self) -> str:
        return canonical_hash(self.semantic())

    def episodes(self) -> list[EpisodeRef]:
        return [episode for instance in self.instances for episode in instance.episodes]


def zero_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0}


def _sum_usage(items: Sequence[Mapping[str, int]]) -> dict[str, int]:
    return {name: sum(int(item.get(name, 0)) for item in items) for name in ("prompt_tokens", "completion_tokens")}


# The execution setup shared by every node of one unit


@dataclass
class ExecutionSetup:
    """Everything a unit's execution needs besides the plan and the store (the same for live runs and replay)."""

    run_id: str
    run_dir: Path
    unit_id: str
    attempt: int
    task: Any
    registry: SteadyhandRegistry
    security: SecurityConfig
    approver: Any
    context: PreflightContext
    budget: Any  # waypoint.check.TaskBudget
    mode: str
    secrets: Sequence[str] = ()
    sleep: Callable[[float], None] = time.sleep
    recovery: str = "typed_hint"
    subtask_client_factory: Callable[..., Any] | None = None
    context_factory: Any = None
    runtime: Any = None
    owner: str = "waypoint"
    max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES
    max_resolved_bytes: int = DEFAULT_MAX_RESOLVED_BYTES
    max_tokens: int = 512
    # Part 4 (waypoint/adapt only; the defaults keep part 3 executions byte-identical):
    monitor: Any = None  # waypoint.monitor.Monitor: node verdicts decide DONE
    label_suffix: str = ""  # a repair segment's child episodes get their own run labels (a retry is a new episode)
    faults: Callable[[str], Any] | None = None  # instance id -> a seeded Steadyhand FaultSchedule (trap faults)
    executor_factory: Callable[[], Any] | None = None

    @property
    def journals(self) -> Path:
        return self.run_dir / "journals"

    @property
    def deny_all(self) -> bool:
        return getattr(self.approver, "name", ApprovalMode.DENY_ALL.value) == ApprovalMode.DENY_ALL.value


@dataclass
class InstancePlan:
    """What preparation decided for one instance (carried on its ``WorkItem``)."""

    instance: ResolvedInstance
    trust: NodeTrust
    decision: Any = None
    charter: str | None = None
    inputs: tuple[Any, ...] = ()
    snapshot: PlanSnapshot | None = None
    statuses: tuple[tuple[str, str], ...] = ()


class EpisodeRunner:
    """Runs (live) or replays (records only) a node instance's child episodes; the one swap point for replay."""

    replay = False

    def __init__(self, setup: ExecutionSetup, store: Any) -> None:
        self.setup = setup
        self.store = store

    def tool(self, plan: Plan, node: Node, item: WorkItem) -> tuple[list[EpisodeRef], list[list[dict[str, Any]]]]:
        setup, payload = self.setup, item.payload
        instance: ResolvedInstance = payload.instance
        security = replace(setup.security, initial_taint=payload.trust.trust)
        messages = tool_node_messages(plan, node, instance)
        label = run_label_for(setup, plan, instance.instance_id)
        recovery = strategy_for(setup.recovery)
        make = lambda: ToolCallClient(node.tool or "", instance.arguments, call_id_for(instance.instance_id))  # noqa: E731
        contract = contract_for(node.tool)
        path = self._claimed(make(), setup.registry, messages, security, label, recovery, None,
                             refuse_incomplete=contract is not None and contract.irreversible,
                             faults=setup.faults(instance.instance_id) if setup.faults is not None else None)
        refs, journals = [self._ref(path)], [read_journal(path)]
        records = journals[0]
        if records[-1]["status"] == "escalated" and not setup.deny_all and any(
                record["event"] == "approval_requested" for record in records):
            now = _recorded_time(records[-1]["recorded_at"])
            grants = resolve_approvals(path, setup.approver, now=now)
            if grants:
                approved = self._approved(path, grants[0], make(), recovery, now)
                refs.append(self._ref(approved, approved_from=records[0]["episode_id"]))
                journals.append(read_journal(approved))
        return refs, journals

    def subtask(self, plan: Plan, node: Node, item: WorkItem, client: Any, registry: SteadyhandRegistry,
                context: Any) -> tuple[list[EpisodeRef], list[list[dict[str, Any]]]]:
        setup, payload = self.setup, item.payload
        steps = setup.budget.subtask_max_steps
        budgets = Budgets(max_steps=steps, max_prompt_tokens=steps * PROMPT_TOKENS_PER_STEP,
                          max_completion_tokens=steps * setup.max_tokens)
        security = replace(setup.security, initial_taint=payload.trust.trust)
        path = self._claimed(client, registry, initial_messages(payload.charter or ""), security,
                             run_label_for(setup, plan, payload.instance.instance_id), strategy_for(setup.recovery), context,
                             budgets=budgets,
                             faults=setup.faults(payload.instance.instance_id) if setup.faults is not None else None)
        return [self._ref(path)], [read_journal(path)]

    def verify(self, plan: Plan, node: Node, item: WorkItem, tool: str,
               arguments: Mapping[str, Any]) -> tuple[list[EpisodeRef], list[list[dict[str, Any]]]]:
        """A monitor's read-only verification call: its own claimed child episode on the same execution route."""
        setup, payload = self.setup, item.payload
        security = replace(setup.security, initial_taint=payload.trust.trust)
        call_id = call_id_for(item.instance_id) + "_verify"
        messages = [{"role": "system", "content": TOOL_NODE_SYSTEM},
                    {"role": "user", "content": f"Plan {plan.sha256[:12]} verify {item.instance_id} with {tool}"}]
        label = run_label_for(setup, plan, item.instance_id) + "/verify"
        path = self._claimed(ToolCallClient(tool, arguments, call_id), setup.registry, messages, security, label,
                             strategy_for(setup.recovery), None)
        return [self._ref(path)], [read_journal(path)]

    # Live helpers

    def _claimed(self, client: Any, registry: SteadyhandRegistry, messages: list[dict[str, Any]], security: SecurityConfig,
                 label: str, recovery: Any, context: Any, *, refuse_incomplete: bool = False,
                 budgets: Budgets | None = None, faults: Any = None) -> Path:
        from steadyhand.manifest import build_manifest

        setup = self.setup
        # A tool node's client spends no model tokens; one prompt/completion token of headroom keeps the budget open.
        budgets = budgets or Budgets(max_steps=2, max_prompt_tokens=1, max_completion_tokens=1)
        manifest = build_manifest(
            client.settings(), registry, self.store, messages, budgets=budgets.as_dict(), guard_limit=DEFAULT_GUARD_LIMIT,
            run_label=label, recovery_policy=recovery.name, security=security,
            context_config=context.identity() if context is not None else None,
            context_version=context.version if context is not None else None, fault_schedule=faults,
        )
        path = setup.journals / f"{manifest.episode_id}.jsonl"
        child = manifest_path_for(path)
        if child.exists() and not load_manifest(child).completed and refuse_incomplete:
            raise UnknownEffect(f"{label}: an irreversible call's child episode did not finish; it is never repeated")
        # The unit claim is held exclusively, so a node episode's claim left by a crash is stale.
        path.with_name(f"{manifest.episode_id}.claim").unlink(missing_ok=True)
        result = run_claimed_episode(
            setup.journals, client, registry, self.store, messages, budgets=budgets, guard_limit=DEFAULT_GUARD_LIMIT,
            secrets=setup.secrets, run_label=label, recovery=recovery, sleep=setup.sleep, security=security, context=context,
            faults=faults, executor=setup.executor_factory() if setup.executor_factory is not None else None,
        )
        if result is None:  # completed earlier (a crash before its node result was recorded): re-apply, never re-run
            self._reapply(path, registry, context)
        return path

    def _approved(self, parent: Path, grant: Any, client: Any, recovery: Any, now: datetime) -> Path:
        setup = self.setup
        parent_id = read_journal(parent)[0]["episode_id"]
        existing = find_approved(setup.journals, parent_id, grant.approval_id)
        if existing is not None and load_manifest(manifest_path_for(existing)).completed:
            self._reapply(existing, setup.registry, None)
            return existing
        result = run_approved_episode(setup.journals, parent, grant, client, setup.registry, self.store, now=now,
                                      secrets=setup.secrets, recovery=recovery, sleep=setup.sleep)
        if result is None:
            found = find_approved(setup.journals, parent_id, grant.approval_id)
            if found is None:
                raise RuntimeError("the approved episode is claimed elsewhere")
            self._reapply(found, setup.registry, None)
            return found
        return Path(result.journal_path)

    def _reapply(self, path: Path, registry: SteadyhandRegistry, context: Any) -> None:
        records = read_journal(path)
        current = self.store.snapshot_sha256()
        if current == records[-1]["store_sha256"]:
            return  # its effects are already in the store
        if current != records[0]["store_sha256"]:
            raise RuntimeError(f"{path.name}: the store is in neither its starting nor its finished state")
        replay_episode(path, store=self.store, registry=registry, context=context)

    def _ref(self, path: Path, *, approved_from: str | None = None) -> EpisodeRef:
        records = read_journal(path)
        return EpisodeRef(records[0]["episode_id"], f"journals/{path.name}", file_sha256(path),
                          file_sha256(manifest_path_for(path)), approved_from)


class UnknownEffect(RuntimeError):
    """A crash interrupted an irreversible call: whether it happened is unknown, so it is never repeated."""


def run_label_for(setup: ExecutionSetup, plan: Plan, instance_id: str) -> str:
    return f"waypoint/{setup.unit_id}/a{setup.attempt}/{plan.sha256[:16]}/{instance_id}{setup.label_suffix}"


def find_approved(directory: Path, parent_id: str, approval_id: str) -> Path | None:
    for path in sorted(directory.glob("*.manifest.json")):
        try:
            manifest = load_manifest(path)
        except Exception:  # an unrelated or partial file is not the approved episode
            continue
        if manifest.parent_episode_id == parent_id and manifest.run_label == f"approved-{approval_id}":
            return path.with_name(f"{manifest.episode_id}.jsonl")
    return None


def _recorded_time(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc)


# One unit's execution


class GraphExecution:
    """The ``GraphExecutor`` for one unit: preparation, instance runs, results, and journal events (module docstring)."""

    def __init__(self, setup: ExecutionSetup, plan: Plan, *, execution_id: str, store: Any, artifacts: ArtifactView,
                 emit: Callable[..., Any], preflight: Mapping[str, NodePreflight] | None = None,
                 reused: Mapping[str, NodeResult] | None = None, runner: EpisodeRunner | None = None) -> None:
        self.setup = setup
        self.plan = plan
        self.execution_id = execution_id
        self.store = store
        self.artifacts = artifacts
        self._emit = emit
        self.preflight = dict(preflight or {})
        self.nodes = {node.id: node for node in plan.nodes}
        self.results: dict[str, NodeResult] = dict(reused or {})
        self.runner = runner or EpisodeRunner(setup, store)
        self.planned_tool_calls = sum(len(result.instances) for result in self.results.values() if result.kind == "tool")
        self.lock = threading.Lock()
        self.verdicts: dict[str, dict[str, Any]] = {}  # part 4: node id -> its monitor_verdict record

    def emit(self, event: str, **fields: Any) -> None:
        self._emit(event, execution_id=self.execution_id, **fields)

    # Sources and trust

    def source(self, node_id: str) -> SourceOutput:
        result = self.results[node_id]
        if result.output is None:
            raise RefResolutionError("not_done", f"{node_id} has no output artifact", node_id=node_id)
        outputs = self.artifacts.get(result.output, for_replay=True)
        return SourceOutput(node_id, result.result_sha256, outputs, output_schemas(self.plan, self.setup.registry,
                                                                                   self.nodes[node_id]))

    def trusts(self) -> dict[str, NodeTrust]:
        return {node_id: result.trust for node_id, result in self.results.items() if result.done}

    # GraphExecutor

    def prepare(self, node_id: str, statuses: Mapping[str, NodeState]) -> Prepared:
        node = self.nodes[node_id]
        setup = self.setup
        for check in node.checks:
            if statuses.get(check) is not NodeState.DONE:
                return Prepared(terminal=NodeState.SKIPPED, reason="check_not_done")
        trust = input_trust(node, self.trusts(), setup.context.initial_taint)
        details: dict[str, Any] = {"trust": trust}
        try:
            sources = {dep: self.source(dep) for dep in node.deps if dep in self.results and self.results[dep].done}
            resolution = resolve(self.plan, node, sources, setup.registry, max_fanout=setup.budget.max_fanout,
                                 max_bytes=setup.max_resolved_bytes)
        except RefResolutionError as exc:
            return Prepared(terminal=NodeState.FAILED, reason=f"ref_resolution_failed:{exc.reason}", details=details)
        except ArtifactError:  # a dependency's output is missing, corrupt, or redacted: never guessed, never re-run here
            return Prepared(terminal=NodeState.FAILED, reason="ref_resolution_failed:artifact_unavailable", details=details)
        details["resolution"] = resolution
        for record in resolution.refs:
            self.emit("ref_resolved", node_id=node.id, **record.as_dict())
        if resolution.empty_fanout:
            return Prepared(terminal=NodeState.DONE, reason="fanout_empty", details=details)
        if node.kind == "tool" and self.planned_tool_calls + len(resolution.instances) > self.plan.budget.max_tool_calls:
            return Prepared(terminal=NodeState.FAILED, reason="budget_exhausted:max_tool_calls", details=details)
        items: list[WorkItem] = []
        for instance in resolution.instances:
            payload = InstancePlan(instance, trust)
            if node.kind == "tool":
                decision = reauthorize(node, instance, registry=setup.registry, context=setup.context, trust=trust,
                                       preflight=self.preflight.get(node.id))
                payload.decision = decision
                self.emit("runtime_policy_decision", **decision.record())
                if decision.verdict is Verdict.DENY:
                    return Prepared(terminal=NodeState.FAILED, reason="policy_denied", details=details)
                if decision.verdict is Verdict.ASK and setup.deny_all:
                    return Prepared(terminal=NodeState.ESCALATED, reason="permission_required", details=details)
                try:
                    lock = self.tool_lock(node, instance)
                except ValueError:
                    return Prepared(terminal=NodeState.FAILED, reason="resource_mismatch", details=details)
            else:
                inputs = node_inputs(instance)
                try:
                    payload.charter = node_charter(self.plan, node, instance, inputs, max_input_bytes=setup.max_input_bytes)
                except InputsTooLarge:
                    return Prepared(terminal=NodeState.DID_NOT_FIT, reason="context_budget_exhausted", details=details)
                payload.inputs = tuple(inputs)
                for item in inputs:
                    self.emit("dependency_materialized", node_id=node.id, instance_id=instance.instance_id,
                              argument=item.name, value_sha256=item.value_sha256, bytes=item.bytes, handle=item.handle,
                              mode="inline")
                lock = LockRequest(EXCLUSIVE if node.effect == "write" else SHARED,
                                   (node.resource,) if node.effect == "write" and node.resource else ())
            items.append(WorkItem(node.id, instance.instance_id, instance.index, 0, lock, payload))
        if node.kind == "tool":
            self.planned_tool_calls += len(items)
        return Prepared(items=items, details=details)

    def tool_lock(self, node: Node, instance: ResolvedInstance) -> LockRequest:
        """The reviewed lock for a tool call, computed from its real arguments; the model's label is only checked."""
        contract = contract_for(node.tool)
        if contract is None:
            raise ValueError(f"{node.tool} has no reviewed contract")
        if contract.effect is PlanEffect.READ:
            return LockRequest(SHARED, (), node.tool)
        actual = contract.expected_resource(instance.arguments)
        if actual is None:
            raise ValueError(f"{node.tool}: the resource key cannot be computed from the arguments")
        declared = node.resource
        if declared is None or (not declared.endswith(":*") and declared != actual) or declared.split(":", 1)[0] != actual.split(":", 1)[0]:
            raise ValueError(f"{node.id}: the declared resource {declared!r} is not the reviewed key")
        return LockRequest(EXCLUSIVE, (actual,), node.tool)

    def ready(self, node_id: str, ready_seq: int, prepared: Prepared) -> None:
        trust: NodeTrust = prepared.details["trust"]
        self.emit("node_ready", node_id=node_id, ready_seq=ready_seq, instances=len(prepared.items),
                  trust=trust.trust.value, taint_sources=list(trust.sources))

    def started(self, item: WorkItem, statuses: Mapping[str, NodeState]) -> None:
        payload: InstancePlan = item.payload
        node = self.nodes[item.node_id]
        if node.kind == "subtask" and payload.snapshot is None:
            payload.statuses = tuple((node_id, snapshot_status(statuses[node_id])) for node_id in self.nodes)
            payload.snapshot = PlanSnapshot.of(self.plan, dict(payload.statuses))
        resolution_deps = {dep: self.results[dep].result_sha256 for dep in node.deps if dep in self.results}
        self.emit("node_started", node_id=node.id, instance_id=item.instance_id, attempt=self.setup.attempt, kind=node.kind,
                  tool=node.tool, arguments_sha256=payload.instance.arguments_sha256,
                  dependency_results=dict(sorted(resolution_deps.items())), trust=payload.trust.trust.value,
                  run_label=run_label_for(self.setup, self.plan, item.instance_id),
                  snapshot=[list(entry) for entry in payload.statuses] if payload.snapshot is not None else None,
                  snapshot_sha256=payload.snapshot.sha256 if payload.snapshot is not None else None,
                  timings={"dispatched_at": round(time.monotonic(), 6)})

    def lock_event(self, event: str, item: WorkItem, resource: str, mode: str) -> None:
        self.emit(event, node_id=item.node_id, instance_id=item.instance_id, resource=resource, mode=mode)

    def run(self, item: WorkItem) -> InstanceOutcome:
        node = self.nodes[item.node_id]
        started = time.monotonic()
        try:
            outcome = self._run_tool(node, item) if node.kind == "tool" else self._run_subtask(node, item)
        except UnknownEffect:
            outcome = InstanceOutcome(item.instance_id, NodeState.INFRASTRUCTURE, "unknown_effect")
        monitor = self.setup.monitor
        if monitor is not None and outcome.state is NodeState.DONE:
            # The instance still holds its locks here, so a verification read sees exactly its effect.
            outcome.evidence["verdict"] = monitor.check_instance(self, node, item, outcome.value, outcome.evidence)
        outcome.started, outcome.finished = started, time.monotonic()
        return outcome

    def _run_tool(self, node: Node, item: WorkItem) -> InstanceOutcome:
        refs, journals = self.runner.tool(self.plan, node, item)
        records = journals[-1]
        call_id = call_id_for(item.instance_id)
        evidence = {"episodes": refs, "model_calls": 0, "usage": zero_usage(),
                    "tool_calls": sum(1 for journal in journals for record in journal
                                      if record["event"] == "tool_result" and record["handler_called"]),
                    "child_untrusted": any(child_ended_untrusted(journal) for journal in journals)}
        finished = records[-1]
        status = finished["status"]
        if status == "escalated":
            return InstanceOutcome(item.instance_id, NodeState.ESCALATED, "permission_required", None, evidence)
        if status == "aborted":
            code = finished.get("error_code") or "aborted"
            state = NodeState.INFRASTRUCTURE if code in INFRASTRUCTURE_CODES else NodeState.FAILED
            return InstanceOutcome(item.instance_id, state, code, None, evidence)
        if status != "done":
            return InstanceOutcome(item.instance_id, NodeState.FAILED, status, None, evidence)
        result = next((record for record in reversed(records)
                       if record["event"] == "tool_result" and record["tool_call_id"] == call_id), None)
        if result is None:
            return InstanceOutcome(item.instance_id, NodeState.FAILED, "no_tool_result", None, evidence)
        if not result["ok"]:
            error = result.get("error") or {}
            if error.get("error_type") == "permission_required":
                return InstanceOutcome(item.instance_id, NodeState.ESCALATED, "permission_required", None, evidence)
            return InstanceOutcome(item.instance_id, NodeState.FAILED, f"tool_error:{error.get('error_type', 'unknown')}",
                                   None, evidence)
        value = result["value"]
        schema = output_schemas(self.plan, self.setup.registry, node).get(TOOL_OUTPUT)
        single = schema.get("items") if schema is not None and any(
            argument.ref is not None and argument.ref.many for argument in node.args) else schema
        if single is None or not Draft202012Validator(dict(single)).is_valid(value):
            return InstanceOutcome(item.instance_id, NodeState.FAILED, "output_schema_mismatch", None, evidence)
        return InstanceOutcome(item.instance_id, NodeState.DONE, None, {TOOL_OUTPUT: value}, evidence)

    def _run_subtask(self, node: Node, item: WorkItem) -> InstanceOutcome:
        setup = self.setup
        payload: InstancePlan = item.payload
        owner = f"{setup.owner}/{item.instance_id}"
        registry = node_registry(setup.registry, subtask_tools(setup.registry, node, setup.context.task_policy.tools))
        recitation = PlanRecitation(payload.snapshot, node.id, f"finish step {node.id} and answer with its JSON object")
        context = setup.context_factory.session(recitation) if setup.context_factory is not None else None
        client = None
        if not self.runner.replay:
            if setup.subtask_client_factory is None:
                return InstanceOutcome(item.instance_id, NodeState.INFRASTRUCTURE, "no_subtask_client")
            inner = setup.subtask_client_factory(setup.task, node, payload.instance, owner)
            pass_slot = getattr(setup.subtask_client_factory, "pass_slot", True)
            client = setup.runtime.client(inner, owner, purpose=Purpose.NODE_AGENT, pass_slot=pass_slot,
                                          cap=setup.budget.subtask_max_steps + 1) if setup.runtime is not None else inner
        try:
            refs, journals = self.runner.subtask(self.plan, node, item, client, registry, context)
        finally:
            if setup.runtime is not None and not self.runner.replay:
                setup.runtime.scheduler.slots.end_owner(owner)
        records = journals[-1]
        finished = records[-1]
        evidence = {"episodes": refs, "model_calls": sum(1 for record in records if record["event"] == "model_turn"),
                    "usage": {"prompt_tokens": finished["prompt_tokens"], "completion_tokens": finished["completion_tokens"]},
                    "tool_calls": sum(1 for record in records if record["event"] == "tool_result" and record["handler_called"]),
                    "child_untrusted": child_ended_untrusted(records)}
        status, code = finished["status"], finished.get("error_code")
        if status == "escalated":
            return InstanceOutcome(item.instance_id, NodeState.ESCALATED, "permission_required", None, evidence)
        if status == "budget_exhausted":
            return InstanceOutcome(item.instance_id, NodeState.FAILED, "budget_exhausted", None, evidence)
        if status == "aborted":
            if code in ("context_budget_exhausted", "compaction_failed", "compaction_budget_exhausted"):
                return InstanceOutcome(item.instance_id, NodeState.DID_NOT_FIT, code, None, evidence)
            if code == "model_call_cap":
                return InstanceOutcome(item.instance_id, NodeState.FAILED, "budget_exhausted", None, evidence)
            state = NodeState.INFRASTRUCTURE if code in INFRASTRUCTURE_CODES else NodeState.FAILED
            return InstanceOutcome(item.instance_id, state, code or "aborted", None, evidence)
        try:
            answer = strict_json_loads(finished.get("final_content") or "")
        except StrictJSONError:
            return InstanceOutcome(item.instance_id, NodeState.FAILED, "subtask_output_invalid", None, evidence)
        if not Draft202012Validator(output_contract(node)).is_valid(answer):
            return InstanceOutcome(item.instance_id, NodeState.FAILED, "subtask_output_invalid", None, evidence)
        return InstanceOutcome(item.instance_id, NodeState.DONE, None, answer, evidence)

    def finish(self, node_id: str, outcomes: Sequence[InstanceOutcome], prepared: Prepared) -> NodeState:
        node = self.nodes[node_id]
        state = combine([outcome.state for outcome in outcomes])
        reason = next((outcome.reason for outcome in outcomes if outcome.state is state and outcome.reason), None)
        resolution: Resolution = prepared.details["resolution"]
        by_id = {instance.instance_id: instance for instance in resolution.instances}
        records = []
        for outcome in outcomes:
            instance = by_id[outcome.instance_id]
            evidence = outcome.evidence
            records.append(InstanceRecord(
                outcome.instance_id, instance.index, instance.arguments_sha256, outcome.state.value, outcome.reason,
                tuple(evidence.get("episodes", ())), int(evidence.get("model_calls", 0)), int(evidence.get("tool_calls", 0)),
                dict(evidence.get("usage") or zero_usage()),
                value_sha256(outcome.value) if outcome.value is not None else None, bool(evidence.get("child_untrusted")),
                not evidence.get("never_started", False),
            ))
        records.sort(key=lambda record: (record.index is not None, record.index or 0, record.instance_id))
        outputs = None
        if state is NodeState.DONE:
            values = [next(o.value for o in outcomes if o.instance_id == record.instance_id) for record in records]
            names = [TOOL_OUTPUT] if node.kind == "tool" else [output.name for output in node.outputs]
            outputs = ({name: [value[name] for value in values] for name in names} if resolution.fanout
                       else dict(values[0]))
        child_untrusted = any(record.child_untrusted for record in records)
        timings = {"seconds": round(max((o.finished for o in outcomes), default=0.0)
                                    - min((o.started for o in outcomes), default=0.0), 6)}
        if self.setup.monitor is not None and state is NodeState.DONE:
            state, reason, outputs, rule, monitor_ref = self._monitored(node, outcomes, outputs)
            result = self._result(node, state, reason, prepared, tuple(records), outputs, child_untrusted, timings,
                                  rule=rule, monitor_ref=monitor_ref)
        else:
            result = self._result(node, state, reason, prepared, tuple(records), outputs, child_untrusted, timings)
        return self._record(result)

    def _monitored(self, node: Node, outcomes: Sequence[InstanceOutcome], outputs: Mapping[str, Any] | None
                   ) -> tuple[NodeState, str | None, Mapping[str, Any] | None, str | None, str]:
        """Combine instance verdicts into the node verdict (journaled before ``node_finished``).

        The output artifact is stored even when the verdict fails, so a repair can cite the observation; only a
        passing node names it in its result."""
        from .monitor import combine_verdict

        handle = self._store_output(outputs) if outputs is not None else None
        instances = [outcome.evidence.get("verdict") for outcome in outcomes]
        usage: dict[str, int] = {}
        for item in instances:
            for key, value in (item or {}).get("usage", {}).items():
                if key != "elapsed_ms":
                    usage[key] = usage.get(key, 0) + int(value)
        verdict = combine_verdict(self.execution_id, node, self.setup.attempt, [item for item in instances if item],
                                  value_sha256(outputs) if outputs is not None else None,
                                  handle.as_dict() if handle is not None else None, usage=usage)
        self.emit("monitor_verdict", **verdict.record())
        self.verdicts[node.id] = {"execution_id": self.execution_id, **verdict.record()}
        if verdict.outcome == "pass":
            return NodeState.DONE, None, outputs, MONITOR_RULE, verdict.sha256
        if verdict.outcome == "unavailable":
            return NodeState.INFRASTRUCTURE, f"monitor_unavailable:{verdict.reason_code}", None, None, verdict.sha256
        return NodeState.FAILED, f"postcondition_failed:{verdict.reason_code}", None, None, verdict.sha256

    def _store_output(self, outputs: Mapping[str, Any]) -> ArtifactHandle:
        if isinstance(self.artifacts, ArtifactStore):
            return self.artifacts.put(outputs, kind="node_output")
        handle = self.artifacts.handle_for(outputs, kind="node_output")  # replay: it must already be stored
        self.artifacts.verify(handle)
        return handle

    def end(self, node_id: str, state: NodeState, reason: str, prepared: Prepared | None) -> None:
        """A node that ends without running an instance (skipped, refused, did not fit, or an empty fan-out)."""
        node = self.nodes[node_id]
        outputs = None
        if state is NodeState.DONE:  # an empty fan-out: every output is an empty array
            names = [TOOL_OUTPUT] if node.kind == "tool" else [output.name for output in node.outputs]
            outputs = {name: [] for name in names}
        monitor_ref = None
        if self.setup.monitor is not None and state is NodeState.DONE:
            from .monitor import combine_verdict

            handle = self._store_output(outputs)
            verdict = combine_verdict(self.execution_id, node, self.setup.attempt, [], value_sha256(outputs),
                                      handle.as_dict())
            self.emit("monitor_verdict", **verdict.record())
            self.verdicts[node.id] = {"execution_id": self.execution_id, **verdict.record()}
            monitor_ref = verdict.sha256
        self._record(self._result(node, state, reason, prepared, (), outputs, False, {}, monitor_ref=monitor_ref))

    def _result(self, node: Node, state: NodeState, reason: str | None, prepared: Prepared | None,
                records: tuple[InstanceRecord, ...], outputs: Mapping[str, Any] | None, child_untrusted: bool,
                timings: Mapping[str, Any], *, rule: str | None = None, monitor_ref: str | None = None) -> NodeResult:
        details = prepared.details if prepared is not None else {}
        resolution: Resolution | None = details.get("resolution")
        trust_in: NodeTrust = details.get("trust") or input_trust(node, self.trusts(), self.setup.context.initial_taint)
        trust = output_trust(node, self.setup.registry, trust_in, child_untrusted=child_untrusted)
        handle = None
        if outputs is not None:
            if isinstance(self.artifacts, ArtifactStore):
                handle = self.artifacts.put(outputs, kind="node_output")
            else:  # replay: the re-derived output must already be stored, byte for byte
                handle = self.artifacts.handle_for(outputs, kind="node_output")
                self.artifacts.verify(handle)
        schemas = output_schemas(self.plan, self.setup.registry, node)
        if state is not NodeState.DONE:
            rule = None
        elif resolution is not None and resolution.empty_fanout:
            rule = "zero_instances"
        elif rule is None:
            rule = COMPLETION_RULE
        return NodeResult(
            run_id=self.setup.run_id, execution_id=self.execution_id, plan_sha256=self.plan.sha256,
            plan_version=self.plan.plan_version, node_id=node.id, kind=node.kind, tool=node.tool, attempt=self.setup.attempt,
            outcome=state.value, reason_code=reason, completion_rule=rule, goal=node.goal,
            fanout=resolution.fanout if resolution is not None else any(a.ref is not None and a.ref.many for a in node.args),
            instances=records, dependency_results=dict(resolution.dependency_results) if resolution is not None else {},
            refs=tuple(record.as_dict() for record in resolution.refs) if resolution is not None else (),
            output_schema_sha256=canonical_hash({name: schema for name, schema in sorted(schemas.items())}),
            output=handle, output_sha256=value_sha256(outputs) if outputs is not None else None, trust=trust,
            model_calls=sum(record.model_calls for record in records), tool_calls=sum(record.tool_calls for record in records),
            usage=_sum_usage([record.usage for record in records]), monitor_ref=monitor_ref, timings=dict(timings),
        )

    def _record(self, result: NodeResult) -> NodeState:
        with self.lock:
            self.results[result.node_id] = result
        self.emit("node_finished", **node_finished_fields(result))
        return NodeState(result.outcome)


def node_finished_fields(result: NodeResult) -> dict[str, Any]:
    return {
        "node_id": result.node_id, "outcome": result.outcome, "reason_code": result.reason_code,
        "completion_rule": result.completion_rule, "instances": sum(1 for item in result.instances if item.started),
        "result_sha256": result.result_sha256, "output": result.output.as_dict() if result.output is not None else None,
        "output_sha256": result.output_sha256, "trust": result.trust.trust.value, "trust_sources": list(result.trust.sources),
        "episodes": [episode.as_dict() for episode in result.episodes()], "model_calls": result.model_calls,
        "tool_calls": result.tool_calls, "usage": dict(result.usage), "result": result.semantic(),
        "timings": dict(result.timings),
    }


def node_result_from_record(record: Mapping[str, Any]) -> NodeResult:
    """Rebuild a ``NodeResult`` from a ``node_finished`` record (its embedded semantic result is the source)."""
    value = record["result"]
    return NodeResult(
        run_id=value["run_id"], execution_id=value["execution_id"], plan_sha256=value["plan_sha256"],
        plan_version=value["plan_version"], node_id=value["node_id"], kind=value["kind"], tool=value["tool"],
        attempt=value["attempt"], outcome=value["outcome"], reason_code=value["reason_code"],
        completion_rule=value["completion_rule"], goal="", fanout=value["fanout"],
        instances=tuple(InstanceRecord(
            item["instance_id"], item["index"], item["arguments_sha256"], item["outcome"], item["reason_code"],
            tuple(EpisodeRef.from_dict(episode) for episode in item["episodes"]), item["model_calls"], item["tool_calls"],
            dict(item["usage"]), item["output_sha256"], item["child_untrusted"], item["started"])
            for item in value["instances"]),
        dependency_results=dict(value["dependency_results"]), refs=tuple(dict(ref) for ref in value["refs"]),
        output_schema_sha256=value["output_schema_sha256"],
        output=ArtifactHandle.from_dict(value["output"]) if value["output"] is not None else None,
        output_sha256=value["output_sha256"], trust=NodeTrust.from_dict(value["trust"]), model_calls=value["model_calls"],
        tool_calls=value["tool_calls"], usage=dict(value["usage"]), monitor_ref=value["monitor_ref"],
    )


# The finalizer

SOLVER_PROMPT_VERSION = "solver-v1.0"
SOLVER_PROMPT = """You write the final answer to a task from the outputs of plan steps that already ran. You cannot call tools or change anything.
Use only the evidence below. Cite, in "citations", the node ids whose outputs support your answer; cite only ids listed here.
If the evidence does not settle the task, say so plainly instead of guessing.
Return one JSON object: {"answer": <one short paragraph>, "citations": [<node ids>]}."""
SOLVER_SCHEMA_NAME = "waypoint_solver_answer"
SOLVER_STATUSES = ("answered", "solver_evidence_missing", "solver_citation_invalid", "solver_output_invalid",
                   "solver_unavailable", "solver_budget_exhausted")
DEFAULT_MAX_EVIDENCE_BYTES = 24 * 1024


def solver_schema(node_ids: Sequence[str]) -> dict[str, Any]:
    return {"type": "object", "properties": {
        "answer": {"type": "string"},
        "citations": {"type": "array", "items": {"type": "string", "enum": list(node_ids)}},
    }, "required": ["answer", "citations"], "additionalProperties": False}


def solver_prompt_sha256() -> str:
    return canonical_hash({"version": SOLVER_PROMPT_VERSION, "system": SOLVER_PROMPT})


@dataclass(frozen=True)
class FinalizerConfig:
    model: str = "Qwen/Qwen3-8B"
    max_tokens: int = 512
    temperature: float = 0.0
    seed: int = 0
    max_evidence_bytes: int = DEFAULT_MAX_EVIDENCE_BYTES
    prompt_version: str = SOLVER_PROMPT_VERSION

    def __post_init__(self) -> None:
        if self.prompt_version != SOLVER_PROMPT_VERSION:
            raise ValueError(f"prompt_version {self.prompt_version!r} is not this code's {SOLVER_PROMPT_VERSION!r}")

    def as_dict(self) -> dict[str, Any]:
        return {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature, "seed": self.seed,
                "max_evidence_bytes": self.max_evidence_bytes, "prompt_version": self.prompt_version,
                "prompt_sha256": solver_prompt_sha256()}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def evidence_lines(plan: Plan, results: Mapping[str, NodeResult], values: Mapping[str, Any], max_bytes: int) -> list[str]:
    """One line per DONE node (plan order): its id, goal, and output, or a handle when the outputs do not fit."""
    lines, used = [], 0
    for node in plan.nodes:
        result = results.get(node.id)
        if result is None or not result.done:
            continue
        text = json.dumps(values[node.id], ensure_ascii=False, sort_keys=True)
        if used + len(text.encode("utf-8")) > max_bytes and result.output is not None:
            text = f"{result.output.ref} ({result.output.bytes} bytes; not shown)"
        used += len(text.encode("utf-8"))
        lines.append(f"- {node.id} ({node.goal}): {text}")
    return lines


def solver_request(config: FinalizerConfig, goal: str, lines: Sequence[str], node_ids: Sequence[str]) -> ChatCompletionRequest:
    user = f"Task: {goal}\n\nEvidence from completed plan steps:\n" + "\n".join(lines)
    return ChatCompletionRequest(
        model=config.model, messages=[{"role": "system", "content": SOLVER_PROMPT}, {"role": "user", "content": user}],
        tools=[], tool_choice=None, max_tokens=config.max_tokens, temperature=config.temperature, seed=config.seed,
        response_format={"type": "json_schema", "json_schema": {"name": SOLVER_SCHEMA_NAME, "strict": True,
                                                                  "schema": solver_schema(node_ids)}},
        chat_template_kwargs={"enable_thinking": False},
    )


@dataclass(frozen=True)
class SolverResult:
    status: str
    answer: str | None
    citations: tuple[str, ...]
    request_sha256: str | None
    reply: Any = None
    model_calls: int = 0
    usage: Mapping[str, int] = field(default_factory=zero_usage)

    @property
    def answered(self) -> bool:
        return self.status == "answered"


class Finalizer:
    """One citing, tool-free solver call over DONE outputs (module docstring)."""

    def __init__(self, model: Any, config: FinalizerConfig, *, model_sha256: str, leaser: Any = None) -> None:
        from .planner import NullLeaser

        self.model = model
        self.config = config
        self.model_sha256 = model_sha256
        self.leaser = leaser or NullLeaser()

    def solve(self, *, execution_id: str, goal: str, plan: Plan, results: Mapping[str, NodeResult],
              values: Mapping[str, Any], owner: str, emit: Callable[..., Any], call_sink: Callable[[dict[str, Any]], Any] | None,
              room: bool = True) -> SolverResult:
        from .planner import CallKey, ModelCallCapReached, ModelReply, ZERO_USAGE, request_sha256

        missing = [node.id for node in plan.nodes if node.id not in results or not results[node.id].done]
        if missing:
            result = SolverResult("solver_evidence_missing", None, (), None)
            emit("solver_attempt", status=result.status, request_sha256=None, response_sha256=None,
                 prompt_sha256=solver_prompt_sha256(), schema_sha256=None, model_sha256=self.model_sha256, citations=[],
                 answer_sha256=None, usage=zero_usage(), reason_code=f"not done: {missing[:8]}"[:120])
            return result
        done = [node.id for node in plan.nodes]
        request = solver_request(self.config, goal, evidence_lines(plan, results, values, self.config.max_evidence_bytes), done)
        schema_sha = canonical_hash(solver_schema(done))
        digest = request_sha256("solve", 0, _SolverProfile, request)
        key = CallKey(execution_id, "solve", 0, "solver", digest, solver_prompt_sha256(), schema_sha)
        lease_info = None
        started = time.perf_counter()
        if not room:
            reply = ModelReply("cap_reached", None, None, 0, dict(ZERO_USAGE), None, "model_call_cap")
        else:
            try:
                with self.leaser.leased(owner, Purpose.SOLVER) as lease:
                    if lease is not None:
                        lease_info = {"slot_id": getattr(lease, "slot_id", None),
                                      "waited_s": round(float(getattr(lease, "waited_s", 0.0)), 4)}
                    reply = self.model.call(request, key=key, id_slot=getattr(lease, "slot_id", None), stream=False)
            except ModelCallCapReached:
                reply = ModelReply("cap_reached", None, None, 0, dict(ZERO_USAGE), None, "model_call_cap")
        if call_sink is not None:
            call_sink({"execution_id": execution_id, "stage": "solve", "request_sha256": digest,
                       "prompt_sha256": key.prompt_sha256, "schema_sha256": schema_sha, "reply": reply.semantic()})
        status, answer, citations = self._judge(reply, set(done))
        calls = 0 if reply.status == "cap_reached" else 1
        result = SolverResult(status, answer, citations, digest, reply, calls, dict(reply.usage))
        emit("solver_attempt", status=status, request_sha256=digest,
             response_sha256=reply.sha256 if reply.status != "cap_reached" else None, prompt_sha256=key.prompt_sha256,
             schema_sha256=schema_sha, model_sha256=self.model_sha256, citations=list(citations),
             answer_sha256=value_sha256(answer) if answer is not None else None,
             usage={"prompt_tokens": int(reply.usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(reply.usage.get("completion_tokens", 0))},
             reason_code=reply.error_code if status != "answered" else None,
             timings={"elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3)}, lease=lease_info)
        return result

    @staticmethod
    def _judge(reply: Any, allowed: set[str]) -> tuple[str, str | None, tuple[str, ...]]:
        if reply.status == "cap_reached":
            return "solver_budget_exhausted", None, ()
        if reply.status == "unavailable":
            return "solver_unavailable", None, ()
        if reply.status != "ok" or reply.content is None:
            return "solver_output_invalid", None, ()
        try:
            value = strict_json_loads(reply.content)
        except StrictJSONError:
            return "solver_output_invalid", None, ()
        if not isinstance(value, dict) or set(value) != {"answer", "citations"} or not isinstance(value["answer"], str) \
                or not isinstance(value["citations"], list) or not all(isinstance(c, str) for c in value["citations"]):
            return "solver_output_invalid", None, ()
        citations = tuple(dict.fromkeys(value["citations"]))
        if not citations or not set(citations) <= allowed or not value["answer"].strip():
            return "solver_citation_invalid", value["answer"], citations
        return "answered", value["answer"], citations


class _SolverProfileType:
    value = "solver"


_SolverProfile = _SolverProfileType()


class RecordedSolver:
    """Serves one execution's recorded solver reply by exact request identity (replay; never a model)."""

    def __init__(self, recordings: Sequence[Mapping[str, Any]]) -> None:
        self.recordings = list(recordings)
        self.served = 0

    def call(self, request: Any, *, key: Any, id_slot: int | None, stream: bool) -> Any:
        from .planner import ModelReply
        from .replay import ReplayMismatch

        if self.served >= len(self.recordings):
            raise ReplayMismatch("the code asked for a solver reply the records do not have", field="solver_calls")
        record = self.recordings[self.served]
        for name in ("request_sha256", "prompt_sha256", "schema_sha256"):
            if record.get(name) != getattr(key, name):
                raise ReplayMismatch(f"the recorded solver call has another {name}", field=name)
        self.served += 1
        return ModelReply.from_semantic(record["reply"])


# CPU stand-ins (control-plane evidence only; never model evidence)


class ScriptedNodeAgent:
    """A scripted subtask model: emits a node's scripted tool calls in order, then its scripted JSON answer.

    ``script`` maps a node id (or ``<node>.<index>`` for one fan-out instance) to ``{"calls": [[{name, arguments}, ...],
    ...], "answer": {...}}``; an ``answer`` may name ``"@input:<argument>"`` to echo an input value.
    """

    def __init__(self, script: Mapping[str, Any], node_id: str, instance: ResolvedInstance) -> None:
        entry = script.get(instance.instance_id) or script.get(node_id)
        if entry is None:
            raise KeyError(f"no scripted subtask for {instance.instance_id}")
        self.steps = [list(step) for step in entry.get("calls", [])]
        self.answer = entry.get("answer", {})
        self.instance = instance
        self.turns = 0

    def settings(self) -> dict[str, Any]:
        return {"profile": "scripted", "model": "scripted/node-agent", "protocol": None, "use_grammars": True,
                "enable_thinking": False, "max_tokens": 256, "temperature": 0.0, "seed": 0, "slot_context": None}

    def resume_after(self, served: Sequence[Any]) -> None:
        self.turns = len(served)

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: Any = "auto", **options: Any) -> ModelTurn:
        step = self.turns
        self.turns += 1
        if step < len(self.steps) and tool_choice != "none":
            calls = [ToolCall(f"call_{step}_{i}", call["name"], json.dumps(call["arguments"], sort_keys=True))
                     for i, call in enumerate(self.steps[step])]
            message = {"role": "assistant", "content": None, "tool_calls": [call.to_openai() for call in calls]}
            return ModelTurn(TurnKind.TOOL_CALLS, message, tuple(calls), None, None, 40, 8, None)
        answer = {key: self.instance.arguments[value[len("@input:"):]] if isinstance(value, str) and value.startswith("@input:")
                  else value for key, value in self.answer.items()}
        text = json.dumps(answer, sort_keys=True)
        return ModelTurn(TurnKind.TEXT, {"role": "assistant", "content": text}, (), text, None, 40, 8, None)


def scripted_subtask_factory(scripts: Mapping[str, Mapping[str, Any]]) -> Callable[..., Any]:
    """CPU subtask clients: ``scripts[task_id]`` is that task's ``ScriptedNodeAgent`` script."""

    def factory(task: Any, node: Node, instance: ResolvedInstance, owner: str) -> Any:
        return ScriptedNodeAgent(scripts[task.task_id], node.id, instance)

    factory.pass_slot = False  # type: ignore[attr-defined]
    return factory


def child_journals_for(run_dir: Path, results: Mapping[str, NodeResult]) -> list[list[dict[str, Any]]]:
    """Every child journal the results name (scoring reads tool use from them)."""
    return [read_journal(run_dir / episode.journal) for result in results.values() for episode in result.episodes()]


def node_values(results: Mapping[str, NodeResult], artifacts: ArtifactView) -> dict[str, Any]:
    return {node_id: artifacts.get(result.output, for_replay=True) for node_id, result in results.items()
            if result.done and result.output is not None}


__all__ = [
    "COMPLETION_RULE",
    "DEFAULT_MAX_EVIDENCE_BYTES",
    "MONITOR_RULE",
    "EpisodeRef",
    "EpisodeRunner",
    "ExecutionSetup",
    "Finalizer",
    "FinalizerConfig",
    "GraphExecution",
    "InstancePlan",
    "InstanceRecord",
    "NodeResult",
    "RecordedSolver",
    "SOLVER_PROMPT",
    "SOLVER_PROMPT_VERSION",
    "SOLVER_STATUSES",
    "ScriptedNodeAgent",
    "SolverResult",
    "TOOL_NODE_PROFILE",
    "ToolCallClient",
    "UnknownEffect",
    "call_id_for",
    "child_journals_for",
    "evidence_lines",
    "find_approved",
    "node_finished_fields",
    "node_registry",
    "node_result_from_record",
    "node_values",
    "run_label_for",
    "scripted_subtask_factory",
    "snapshot_status",
    "solver_prompt_sha256",
    "solver_request",
    "solver_schema",
    "subtask_tools",
    "tool_node_messages",
    "value_bytes",
]
