"""Claimed Steadyhand attempts, physical-call admission, and durable evidence."""

from __future__ import annotations

import fcntl
import hashlib
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from bulkhead.backends.base import ExecutionBackend
from bulkhead.policy import TaskPolicy
from bulkhead.replay import requires_backend
from bulkhead.taint import Trust
from steadyhand.client import SteadyhandClient
from steadyhand.controller import Budgets
from steadyhand.executor import SequentialExecutor
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.manifest import load_manifest
from steadyhand.policy import Effect
from steadyhand.registry import SteadyhandRegistry
from steadyhand.replay import run_claimed_episode
from steadyhand.store import Store, load_fixture
from steadyhand.types import ModelTurn, ToolCall, ToolResult, TurnKind
from tidemark.assembler import PrefixStableSession, SpanRenderer
from tidemark.tokenizer import Tokenizer
from tidemark.types import ContextConfig
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.runtime import ModelCallCap

from .artifacts import ArtifactError, TeamArtifactStore
from .context import FROZEN_SYSTEM, RoleContext
from .briefs import RESULT_SCHEMA_VERSION, Brief, BriefError, Result, ResultStatus, check_artifact_handle
from .budgets import Admission, AgentBudget, Exhausted, TeamBudget
from .checkpoint import _fsync_directory
from .kernel import Actor, Step
from .messages import canonical_bytes
from .recovery import Effects, interrupted_status, recorded_effects
from .runtime import SwitchboardRuntime
from .schema import BriefCompiler, check_predicates, compile_output
from .security import Delegation, preflight
from .supervision import Action, AttemptCancelled, RetryDecision, SupervisionPolicy, boundary, check_refinement
from .types import CODE, Role, check_agent_id

RECEIPT_VERSION = 1


class WorkerEvidenceError(RuntimeError):
    def __init__(self, field: str) -> None:
        super().__init__(field)
        self.field = field


class AttemptBusy(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkerReport:
    result: Result
    effects: Effects
    directory: str
    receipt_sha256: str
    child_manifest_sha256: str | None
    child_journal_sha256: str | None
    budget_decisions: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class CheckedBrief:
    brief: Brief
    delegation: Delegation
    compiler: BriefCompiler
    output_grammar_sha256: str

    def identity(self) -> dict[str, Any]:
        return {
            "brief_sha256": self.brief.sha256,
            "brief_grammar_sha256": self.compiler.brief_grammar.sha256,
            "result_grammar_sha256": self.compiler.result_grammar.sha256,
            "output_grammar_sha256": self.output_grammar_sha256,
            **self.delegation.identity(),
        }


def attempt_directory(agent: str, brief: Brief, attempt: int) -> str:
    check_agent_id(agent)
    if type(attempt) is not int or not 1 <= attempt <= 2**31 - 1:
        raise ValueError("attempt must be a positive integer")
    return f"workers/{agent}-{brief.sha256[:24]}-{attempt}"


def _atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(canonical_bytes(value) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


class AttemptTrace:
    """Fsynced intent before dispatch, paired evidence after return."""

    def __init__(self, directory: Path, on_durable: Callable[[], None] | None = None) -> None:
        self.on_durable = on_durable
        self.path = directory / "attempt.jsonl"
        self.lock = threading.Lock()
        self.records = self.read(self.path)
        if self.path.exists():
            # A killed process can leave a partial append. The preceding durable intent remains.
            length = sum(len(canonical_bytes(record)) + 1 for record in self.records)
            with self.path.open("r+b") as handle:
                handle.truncate(length)

    @staticmethod
    def read(path: Path, *, complete: bool = False) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        records = []
        previous = None
        with path.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n") and not complete:
                    break
                try:
                    value = strict_json_loads(line.decode("utf-8"))
                    if (line != canonical_bytes(value) + b"\n" or value["seq"] != len(records)
                            or value["previous"] != previous):
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    raise WorkerEvidenceError(f"attempt.jsonl/{len(records)}") from None
                records.append(value)
                previous = canonical_hash(value)
        return records

    def emit(self, event: str, **fields: Any) -> int:
        with self.lock:
            index = len(self.records)
            record = dict(event=event, seq=index, previous=canonical_hash(self.records[-1]) if index else None,
                          **fields)
            with self.path.open("ab") as handle:
                handle.write(canonical_bytes(record) + b"\n")
                handle.flush()
                os.fsync(handle.fileno())
            if index == 0:
                _fsync_directory(self.path.parent)
            self.records.append(record)
        if self.on_durable is not None and event in {"worker_started", "model_started", "tool_started", "tool_finished"}:
            self.on_durable()
        return index


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _receipt_field(data: Mapping[str, Any], name: str, expected: Any) -> None:
    if data.get(name) != expected:
        raise WorkerEvidenceError(f"receipt.json/{name}")


def read_worker_report(run_dir: Path, brief: Brief, agent: str, attempt: int, *,
                       expected_sha256: str | None = None) -> WorkerReport:
    """Read-only replay of a completed attempt, including the complete child evidence chain."""
    relative = attempt_directory(agent, brief, attempt)
    directory = run_dir / relative
    try:
        raw = (directory / "receipt.json").read_bytes()
    except FileNotFoundError:
        raise WorkerEvidenceError(f"{relative}/receipt.json") from None
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = strict_json_loads(raw.decode("utf-8"))
        if raw != canonical_bytes(data) + b"\n":
            raise ValueError
        result = Result(data["result"])
    except (ValueError, KeyError, TypeError, BriefError):
        raise WorkerEvidenceError(f"{relative}/receipt.json") from None
    _receipt_field(data, "version", RECEIPT_VERSION)
    _receipt_field(data, "brief_sha256", brief.sha256)
    _receipt_field(data, "result_sha256", result.sha256)
    trace_path = directory / "attempt.jsonl"
    trace = AttemptTrace.read(trace_path, complete=True)
    if not trace:
        raise WorkerEvidenceError(f"{relative}/attempt.jsonl")
    _receipt_field(data, "trace_sha256", _sha(trace_path))
    effects = recorded_effects(trace)
    _receipt_field(data, "effects", effects.value)
    for name, expected in (("agent_id", agent), ("attempt", attempt), ("brief_id", brief.as_dict()["brief_id"])):
        if result.as_dict()[name] != expected:
            raise WorkerEvidenceError(f"receipt.json/result/{name}")
    child = data["episode_id"]
    journal = manifest = None
    if child is not None:
        if not isinstance(child, str) or not child.startswith("ep_") or not child.removeprefix("ep_").isalnum():
            raise WorkerEvidenceError("receipt.json/episode_id")
        path = directory / f"{child}.jsonl"
        try:
            manifest = _sha(manifest_path_for(path))
            journal = _sha(path)
            _receipt_field(data, "child_manifest_sha256", manifest)
            _receipt_field(data, "child_journal_sha256", journal)
            records = {record["seq"]: record for record in read_journal(path, allow_torn_tail=True)}
        except FileNotFoundError as exc:
            raise WorkerEvidenceError(Path(exc.filename).name) from None
        for index, ref in enumerate(result.as_dict()["evidence_refs"]):
            if ref["seq"] is not None and (ref["seq"] not in records or
                                          ref["sha256"] != canonical_hash(records[ref["seq"]])):
                raise WorkerEvidenceError(f"receipt.json/result/evidence_refs/{index}/sha256")
    if expected_sha256 is not None and digest != expected_sha256:
        raise WorkerEvidenceError("receipt.json/sha256")
    return WorkerReport(result, effects, relative, digest, manifest, journal, tuple(data["budget_decisions"]))


class BudgetedClient:
    """Use the one shared runtime and one admission per physical generation, including repairs."""

    def __init__(self, client: SteadyhandClient, runtime: SwitchboardRuntime, admission: Admission,
                 cancel: threading.Event, trace: AttemptTrace, tokenizer: Tokenizer, *,
                 allowed: tuple[str, ...], final_schema: Mapping[str, Any] | None, identity: Mapping[str, Any],
                 request_timeout_s: float, owner: str, on_model_dispatch: Callable[[], None] | None = None,
                 logical_role: str | None = None, occurrence: int | None = None) -> None:
        self.client = client
        self.runtime = runtime
        self.admission = admission
        self.cancel = cancel
        self.trace = trace
        self.tokenizer = tokenizer
        self.allowed = allowed
        self.final_schema = final_schema
        self.identity = dict(identity)
        self.request_timeout_s = request_timeout_s
        self.on_model_dispatch = on_model_dispatch
        self.owner = owner
        self.timings: dict[str, Any] = {}
        self.logical_role = logical_role
        self.occurrence = occurrence

    def settings(self) -> dict[str, Any]:
        return {**self.client.settings(), "switchboard": self.identity}

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]],
                 **options: Any) -> ModelTurn:
        options["generate"] = self.generate
        if self.allowed or self.final_schema is not None:
            options.update(allowed_tool_names=self.allowed, final_schema=self.final_schema)
        return self.client.complete(messages, tools, **options)

    def generate(self, prompt: str, requested: int, run: Callable[..., Any]) -> Any:
        def check() -> float:
            return boundary(self.cancel, self.admission.boundary)

        check()
        count = len(self.tokenizer.encode(prompt))
        context = self.client.slot_context
        if context is not None:
            requested = min(requested, context - count)
        if requested < 1:
            raise Exhausted("context")
        reservation = self.admission.model(count, requested)
        dispatched = False
        usage = None
        index = None
        try:
            with self.runtime.leased(self.owner, self.admission.role, boundary=check) as lease:
                now = check()
                from toolsmith.timings import sanitize_backend_fields
                measured = self.logical_role is not None or "team_event_seq" in self.trace.records[0] or self.trace.records[0].get("brokered_run", False)
                if measured:
                    self.trace.emit("slot_lease", slot_id=lease.slot_id, began=now, queue_s=lease.waited_s)
                index = self.trace.emit("model_started", prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                                        prompt_tokens=count, completion_cap=reservation.cap,
                                        **({"logical_role": self.logical_role, "occurrence": self.occurrence,
                                            "slot_id": lease.slot_id} if self.logical_role is not None else {}))
                timeout = min(self.request_timeout_s, self.admission.deadline - now)
                if self.on_model_dispatch is not None:
                    self.on_model_dispatch()
                dispatched = True
                began = time.monotonic()
                try:
                    generation = run(reservation.cap, lease.slot_id, timeout)
                finally:
                    self.timings = {"slot_id": lease.slot_id, "wait_s": round(lease.waited_s, 6),
                                    "migrated": lease.migrated, "priority": getattr(lease, "priority", 1),
                                    "held_s": round(time.monotonic() - began, 6)}
                response = generation.response
                reported = self.client.service._usage(response)
                # Use the exact admitted prompt, including cached tokens that may be absent from server telemetry.
                # A larger server count indicates a parity error and cannot produce a successful worker result.
                usage = (max(count, reported["prompt_tokens"]), reported["completion_tokens"])
                self.trace.emit("model_finished", index=index, prompt_tokens=usage[0], completion_tokens=usage[1],
                                response_sha256=canonical_hash(response.get("content")),
                                **({"ended": time.monotonic(), "cache": sanitize_backend_fields(response)}
                                   if measured else {}))
            check()
            return generation
        except ModelCallCap:
            raise Exhausted("model_calls") from None
        finally:
            self.runtime.end_owner(self.owner)
            reservation.settle(usage, dispatched=dispatched)


class _WorkerExecutor(SequentialExecutor):
    def __init__(self, admission: Admission, cancel: threading.Event, trace: AttemptTrace) -> None:
        self.admission = admission
        self.cancel = cancel
        self.trace = trace

    def run(self, call: ToolCall, registry: SteadyhandRegistry, store: Store, **options: Any) -> ToolResult:
        boundary(self.cancel, self.admission.boundary)
        if recorded_effects(self.trace.records) is Effects.UNKNOWN:
            # Parallel read batches never carry external effects. A prior uncertain write stops all future work.
            raise _UnknownEffects
        self.admission.charge("tool_calls")
        policy = registry.policy(call.name)
        possible = policy.effect is not Effect.READ or requires_backend(
            registry.security(call.name), exec_effect=policy.effect is Effect.EXEC,
        )
        index = self.trace.emit("tool_started", possible_effect=possible, tool=call.name)
        result = super().run(call, registry, store, **options)
        effects = Effects.NONE
        if possible:
            if result.ok:
                effects = Effects.COMPLETED
            elif result.handler_called or requires_backend(registry.security(call.name), exec_effect=policy.effect is Effect.EXEC):
                effects = Effects.UNKNOWN
        self.trace.emit("tool_finished", index=index, effects=effects.value)
        return result

    @staticmethod
    def _call_with_timeout(handler: Any, store: Store, arguments: dict[str, Any],
                           timeout_s: float) -> tuple[bool, Any, BaseException | None]:
        # These are registered, trusted in-process handlers. Join their work at the safe boundary
        # instead of leaving Steadyhand's daemon handler alive after a timeout.
        started = time.monotonic()
        try:
            with store.lock:
                value = handler(store, **arguments)
        except Exception as exc:
            return True, None, exc
        return (True, value, None) if time.monotonic() - started < timeout_s else (False, None, None)


class _UnknownEffects(RuntimeError):
    pass


@dataclass(frozen=True)
class _BoundedBackend:
    inner: ExecutionBackend
    admission: Admission
    cancel: threading.Event

    @property
    def identity(self):
        return self.inner.identity

    def execute(self, request: Any, arguments: Mapping[str, Any]) -> Any:
        now = boundary(self.cancel, self.admission.boundary)
        bounded = replace(request, timeout_s=min(request.effective_timeout_s, self.admission.deadline - now))
        return self.inner.execute(bounded, arguments)


class WorkerRunner:
    def __init__(
        self,
        run_dir: str | Path,
        runtime: SwitchboardRuntime,
        team_budget: TeamBudget,
        client: SteadyhandClient,
        tokenizer: Tokenizer,
        parent_registry: SteadyhandRegistry,
        parent_policy: TaskPolicy,
        *,
        backend: ExecutionBackend | None = None,
        store_factory: Callable[[], Store] = load_fixture,
        recitation_hook: Callable[..., Any] | None = None,
        predicates: frozenset[str] = frozenset(),
        secrets: Sequence[str] = (),
        request_timeout_s: float = 30.0,
        artifact_bytes: Callable[[str], int] | None = None,
        on_model_dispatch: Callable[[], None] | None = None,
        capture_final_state: bool = False,
        brokered_run: bool = False,
    ) -> None:
        if client.slot_context is None or not client.service.use_grammars or request_timeout_s <= 0:
            raise ValueError("workers require a bounded grammar-enabled Steadyhand client")
        if client.service.recorder is not None:
            raise ValueError("workers require a client without raw Toolsmith recording")
        self.run_dir = Path(run_dir)
        self.runtime = runtime
        self.budget = team_budget
        self.client = client
        self.tokenizer = tokenizer
        self.parent_registry = parent_registry
        self.parent_policy = parent_policy
        self.compiler = BriefCompiler.for_parent(parent_registry, parent_policy)
        self.backend = backend
        self.store_factory = store_factory
        self.recitation_hook = recitation_hook
        self.predicates = frozenset(predicates)
        self.secrets = tuple(secrets)
        self.request_timeout_s = request_timeout_s
        self.artifact_bytes = artifact_bytes
        self.team_artifacts: TeamArtifactStore | None = None
        self.on_model_dispatch = on_model_dispatch
        self.on_durable: Callable[[], None] | None = None
        self.capture_final_state = capture_final_state
        self.brokered_run = brokered_run
        self.runtime_owner = canonical_hash(self.run_dir.resolve().as_posix())[:24]
        self.restore_budget()

    def restore_budget(self) -> None:
        for subtree in ("workers", "control_calls"):
            for path in sorted(self.run_dir.glob(f"{subtree}/*/attempt.jsonl")):
                self._charge_trace(path.parent, AttemptTrace.read(path))

    def _charge_trace(self, directory: Path, records: Sequence[Mapping[str, Any]]) -> None:
        if not records:
            return
        usage = _recorded_usage(records)
        completed = {record["index"] for record in records if record["event"] == "model_finished"}
        tokens = usage["prompt_tokens"] + usage["completion_tokens"] + sum(
            record["prompt_tokens"] + record["completion_cap"] for record in records
            if record["event"] == "model_started" and record["seq"] not in completed
        )
        self.budget.restore(directory.relative_to(self.run_dir).as_posix(), records[0]["role"],
                            charged_tokens=tokens, usage=usage,
                            artifact_bytes=sum(record["bytes"] for record in records if record["event"] == "artifact_return"))

    def check(self, brief: Brief, *, parent: str, candidate: TaskPolicy | None = None,
              trust: Trust = Trust.UNTRUSTED, shared_parent_schema: bool = False,
              check_budget: bool = True) -> CheckedBrief:
        data = brief.as_dict()
        if any(secret and secret in canonical_bytes(data).decode() for secret in self.secrets):
            raise BriefError("invalid_envelope", "/", "Brief contains protected content")
        if data["parent"] != parent:
            raise BriefError("parent_mismatch", "/parent", "delegation belongs to a different parent")
        if data["role"] != Role.WORKER.value and data["tools"]:
            raise BriefError("unknown_tool", "/tools", "only leaf workers can receive tools")
        if data["required_context_tokens"] > self.client.slot_context:
            raise BriefError("did_not_fit", "/required_context_tokens", "worker requires a larger frozen slot")
        if data["return"] == "artifact_handle" and self.artifact_bytes is None and self.team_artifacts is None:
            raise BriefError("unsupported_return", "/return", "task has no reviewed artifact resolver")
        check_predicates(brief, self.predicates)
        schema, grammar = compile_output(brief)
        delegation = preflight(brief, self.parent_registry, self.parent_policy, candidate=candidate,
                               backend=self.backend.identity if self.backend is not None else None,
                               input_trust=trust, shared_parent_schema=shared_parent_schema or self.team_artifacts is not None)
        try:
            self.client.service.grammar_compiler.compile_tools(
                tuple(delegation.registry.get(name) for name in delegation.allowed), final_schema=schema)
        except ValueError:
            raise BriefError("unsupported_schema", "/tools", "child tool and output grammar cannot be compiled") from None
        if check_budget:
            self.budget.check(AgentBudget.from_brief(brief), data["role"])
        return CheckedBrief(brief, delegation, self.compiler, grammar.sha256)

    def run(self, brief: Brief, *, parent: str, agent: str, attempt: int, ledger_version: int = 0,
            cancel: threading.Event | None = None, checked: CheckedBrief | None = None,
            admission: Admission | None = None, team_event_seq: int | None = None,
            decisions: Sequence[Mapping[str, Any]] = ()) -> WorkerReport:
        # Check issues before any attempt directory exists. A verified receipt takes precedence over live work.
        checked = checked or self.check(brief, parent=parent, check_budget=False)
        if checked.brief.sha256 != brief.sha256 or brief.as_dict()["parent"] != parent:
            raise ValueError("checked Brief mismatch")
        relative = attempt_directory(agent, brief, attempt)
        directory = self.run_dir / relative
        if (directory / "receipt.json").is_file():
            return read_worker_report(self.run_dir, brief, agent, attempt)
        cap = AgentBudget.from_brief(brief)
        role = brief.as_dict()["role"]
        if not directory.exists() and admission is None:
            self.budget.check(cap, role)
        directory.mkdir(parents=True, exist_ok=True)
        _fsync_directory(directory.parent)
        cancel = cancel if cancel is not None else threading.Event()
        with (directory / ".attempt.lock").open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise AttemptBusy(relative) from None
            if (directory / "receipt.json").is_file():
                return read_worker_report(self.run_dir, brief, agent, attempt)
            trace = AttemptTrace(directory, self.on_durable)
            if trace.records:
                return self._recover(checked, directory, agent, attempt, ledger_version, trace)
            admission = admission or self.budget.start(relative, role, cap)
            try:
                trace.emit("worker_started", identity=checked.identity(), agent_id=agent, attempt=attempt,
                           ledger_version=ledger_version, role=role,
                           **({"team_event_seq": team_event_seq} if self.team_artifacts is not None else {}),
                           **({"brokered_run": True} if self.brokered_run else {}))
                status, code = self._execute(checked, directory, admission, cap, cancel, trace, agent, decisions)
                return self._finish(checked, directory, agent, attempt, ledger_version, trace, status, code,
                                    admission.usage(), admission=admission)
            finally:
                admission.close()

    def control_turn(
        self, client: SteadyhandClient, agent: str, role: str, occurrence: int, request: Mapping[str, Any],
        request_sha256: str, cancel: threading.Event,
    ) -> tuple[ModelTurn, dict[str, Any], tuple[dict[str, Any], ...]]:
        """A model-only lead or verifier turn on the team's ordinary slot and budget path."""
        if request["tools"]:
            raise ValueError("control roles have no leaf tool handlers")
        relative = f"control_calls/{agent}-{request_sha256[:24]}-{occurrence}"
        directory = self.run_dir / relative
        if (directory / "attempt.jsonl").exists():
            return ModelTurn.failure(TurnKind.FATAL_ERROR, "infrastructure", "control turn was interrupted"), {}, ()
        try:
            admission = self.budget.start_control(relative, role)
        except Exhausted as exc:
            code = "timeout" if exc.resource == "wall_s" else "budget_exhausted"
            return ModelTurn.failure(TurnKind.FATAL_ERROR, code, "control turn admission denied"), {}, ()
        try:
            directory.mkdir(parents=True, exist_ok=True)
            _fsync_directory(directory.parent)
            trace = AttemptTrace(directory, self.on_durable)
            trace.emit("worker_started", role=role, agent_id=agent, request_sha256=request_sha256,
                       **({"team_event_seq": None, "brokered_run": True} if self.brokered_run else {}))
            options = dict(request["options"])
            schema = options.pop("final_schema", None)
            if self.team_artifacts is not None and role == Role.VERIFIER.value:
                # An invalid first verdict is final. Other roles keep their repair policy.
                client = copy(client)
                client.service = copy(client.service)
                client.service.repair_policy = replace(client.service.repair_policy, max_repairs=0)
            wrapped = BudgetedClient(client, self.runtime, admission, cancel, trace, self.tokenizer,
                                     allowed=(), final_schema=schema, identity={}, request_timeout_s=self.request_timeout_s,
                                     owner=f"{self.runtime_owner}:{agent}")
            try:
                turn = wrapped.complete(request["messages"], (), **options)
            except Exhausted as exc:
                code = "timeout" if exc.resource == "wall_s" else "budget_exhausted"
                turn = ModelTurn.failure(TurnKind.FATAL_ERROR, code, "control turn admission denied")
            except AttemptCancelled:
                turn = ModelTurn.failure(TurnKind.FATAL_ERROR, "cancelled", "control turn cancelled")
            except Exception:
                turn = ModelTurn.failure(TurnKind.FATAL_ERROR, "infrastructure", "control turn failed")
            usage = admission.usage()
            turn = replace(turn, prompt_tokens=usage["prompt_tokens"], completion_tokens=usage["completion_tokens"])
            return turn, wrapped.timings, tuple(asdict(decision) for decision in admission.decisions)
        finally:
            admission.close()

    def prepare_retry(
        self, prior: Brief, previous: WorkerReport, refined: Brief, *, parent: str,
        policy: SupervisionPolicy, reassign: bool = False, idempotent: bool = False,
        emit: Callable[..., Any] | None = None,
    ) -> tuple[RetryDecision, CheckedBrief | None]:
        """Validate a parent's next attempt against the recorded failure and original privilege."""
        data = previous.result.as_dict()
        agent, attempt = data["agent_id"], data["attempt"]
        recorded = read_worker_report(self.run_dir, prior, agent, attempt, expected_sha256=previous.receipt_sha256)
        decision = policy.decide(recorded.result, effects=recorded.effects, idempotent=idempotent,
                                 retries=attempt - 1, infrastructure_retries=attempt - 1, reassign=reassign)
        checked = None
        if decision.action is not Action.ESCALATE:
            old = self.check(prior, parent=parent, check_budget=False)
            checked = self.check(refined, parent=parent)
            same_privilege = old.delegation.identity() == checked.delegation.identity()
            if recorded.result.as_dict()["status"] != "infrastructure" or prior.sha256 != refined.sha256:
                check_refinement(prior, refined, same_privilege=same_privilege)
            elif not same_privilege:
                raise ValueError("retry must preserve the original privilege")
            trace = AttemptTrace.read(self.run_dir / recorded.directory / "attempt.jsonl", complete=True)
            for key, value in old.delegation.identity().items():
                if trace[0]["identity"][key] != value:
                    raise WorkerEvidenceError(f"attempt.jsonl/0/identity/{key}")
        if emit is not None:
            emit("retry_decision", agent_id=agent, brief_sha256=prior.sha256, attempt=attempt,
                 action=decision.action.value, reason=decision.reason, supervision_sha256=policy.sha256)
        return decision, checked

    def _execute(self, checked: CheckedBrief, directory: Path, admission: Admission, cap: AgentBudget,
                 cancel: threading.Event, trace: AttemptTrace, agent: str,
                 decisions: Sequence[Mapping[str, Any]]) -> tuple[ResultStatus | None, str | None]:
        brief, delegation = checked.brief, checked.delegation
        data = brief.as_dict()
        schema, _ = compile_output(brief)
        final_schema = schema if data["return"] == "value_json" or self.team_artifacts else {"type": "string"}
        options = {"work": "Return only JSON matching the supplied schema.", "output_schema": final_schema}
        messages = [{"role": "system", "content": canonical_bytes(options).decode()},
                    {"role": "user", "content": data["objective"]}]
        if self.team_artifacts is not None:
            messages = [{"role": "system", "content": FROZEN_SYSTEM},
                        {"role": "user", "content": canonical_bytes(
                            {"role": "worker", "objective": data["objective"], "instructions": options,
                             "decisions": list(decisions)}).decode()}]
        client = BudgetedClient(self.client, self.runtime, admission, cancel, trace, self.tokenizer,
                                allowed=delegation.allowed, final_schema=final_schema, identity=checked.identity(),
                                request_timeout_s=self.request_timeout_s, owner=f"{self.runtime_owner}:{admission.owner}",
                                on_model_dispatch=self.on_model_dispatch)
        config = ContextConfig(self.client.slot_context, self.client.max_tokens, strategy="prefix_stable",
                               tokenizer=self.tokenizer.identity(), generation_path=self.client.generation_path,
                               allowed_tool_names=delegation.allowed or None)
        context_type = RoleContext if self.team_artifacts is not None else PrefixStableSession
        context = context_type(
            config, SpanRenderer(self.client.service.renderer, self.tokenizer, protocol=self.client.profile.protocol),
            recitation_hook=self.recitation_hook,
            **({"artifacts": self.team_artifacts.view(agent)} if self.team_artifacts is not None else {}),
        )
        backend = _BoundedBackend(self.backend, admission, cancel) if self.backend is not None else None
        try:
            boundary(cancel, admission.boundary)
            store = self.store_factory()
            episode = run_claimed_episode(
                directory, client, delegation.registry, store, messages,
                budgets=Budgets(cap.max_calls, cap.max_tokens, cap.max_tokens),
                cancel=cancel, secrets=self.secrets, run_label=admission.owner, security=delegation.security,
                backend=backend, executor=_WorkerExecutor(admission, cancel, trace), context=context,
                server_parallel=self.runtime.plan.usable_slots, context_size=self.client.slot_context,
            )
            if episode is None:
                return ResultStatus.INFRASTRUCTURE, "worker_claim_unavailable"
            if self.capture_final_state:
                _atomic(directory / "final_store.json", store.to_dict())
            boundary(cancel, admission.boundary)
            return None, None
        except AttemptCancelled:
            return ResultStatus.CANCELLED, "cancelled"
        except Exhausted as exc:
            if exc.resource == "wall_s":
                return ResultStatus.TIMEOUT, "timeout"
            return ResultStatus.BUDGET_EXHAUSTED, "budget_exhausted"
        except _UnknownEffects:
            return ResultStatus.UNKNOWN_EFFECTS, "unknown_effects"
        except (ConnectionError, TimeoutError):
            return ResultStatus.INFRASTRUCTURE, "worker_transport"
        except OSError:
            raise
        except Exception:
            return ResultStatus.INFRASTRUCTURE, "worker_internal_error"

    def _recover(self, checked: CheckedBrief, directory: Path, agent: str, attempt: int, ledger_version: int,
                 trace: AttemptTrace) -> WorkerReport:
        start = trace.records[0]
        for name, expected in (("identity", checked.identity()), ("agent_id", agent),
                               ("attempt", attempt), ("ledger_version", ledger_version)):
            if start.get(name) != expected:
                raise WorkerEvidenceError(f"attempt.jsonl/0/{name}")
        for claim in directory.glob("*.claim"):
            # The exclusive attempt lock confirms that the original owner is gone.
            claim.unlink()
        _, records = _child_journal(directory)
        terminal = records[-1] if records and records[-1]["event"] == "episode_finished" else None
        effects = recorded_effects(trace.records)
        status = None if terminal is not None and terminal["error_code"] != "internal_error" else interrupted_status(effects)
        code = status.value if status is not None else None
        usage = _recorded_usage(trace.records)
        self._charge_trace(directory, trace.records)
        return self._finish(checked, directory, agent, attempt, ledger_version, trace, status, code, usage)

    def _finish(self, checked: CheckedBrief, directory: Path, agent: str, attempt: int, ledger_version: int,
                trace: AttemptTrace, status: ResultStatus | None, code: str | None,
                usage: dict[str, Any], *, admission: Admission | None = None) -> WorkerReport:
        journal, records = _child_journal(directory)
        effects = recorded_effects(trace.records)
        if effects is Effects.UNKNOWN or (effects is Effects.COMPLETED and status is ResultStatus.TIMEOUT):
            status, code = ResultStatus.UNKNOWN_EFFECTS, "unknown_effects"
        output = None
        if status is None:
            status, code, output = _child_outcome(records)
        brief = checked.brief.as_dict()
        if self.team_artifacts is not None:
            recorded = next((r["usage"] for r in trace.records if r["event"] == "worker_usage"), None)
            if recorded is None:
                trace.emit("worker_usage", usage=usage)
            else:
                usage = recorded
        result_data = {
            "version": RESULT_SCHEMA_VERSION, "brief_id": brief["brief_id"], "agent_id": agent,
            "attempt": attempt, "status": status.value, "ledger_version": ledger_version, "trust": "untrusted",
            "summary": status.value.replace("_", " "), "value_json": None, "artifact_handle": None,
            "error_code": code, "usage": usage,
            "evidence_refs": [{"seq": record["seq"], "sha256": canonical_hash(record), "artifact_handle": None}
                              for record in records[-8:]],
        }
        if output is not None:
            try:
                if any(secret and secret in output for secret in self.secrets):
                    if self.team_artifacts is not None and brief["return"] == "artifact_handle":
                        raise ArtifactError("artifact_redacted")
                    raise ValueError("protected output")
                if brief["return"] == "artifact_handle":
                    payload = None
                    if self.team_artifacts is not None:
                        if journal is None:
                            raise ValueError("artifact requires a completed child journal")
                        payload = self.team_artifacts.encode(strict_json_loads(output),
                                                             brief["budget"]["max_artifact_bytes"])
                        size = len(payload)
                    else:
                        handle = check_artifact_handle(strict_json_loads(output))
                        if self.artifact_bytes is None:
                            raise ValueError("no artifact resolver")
                        size = self.artifact_bytes(handle)
                    if type(size) is not int or not 0 <= size <= brief["budget"]["max_artifact_bytes"]:
                        raise Exhausted("artifact_bytes")
                    returns = [r for r in trace.records if r["event"] == "artifact_return"]
                    if not returns:
                        if admission is not None:
                            admission.charge("artifact_bytes", size)
                        elif self.team_artifacts is None:
                            raise Exhausted("artifact_bytes")
                        else:
                            self.budget.recover_artifact(checked.brief.as_dict()["role"], size)
                        trace.emit("artifact_return", bytes=size)
                    elif len(returns) != 1 or returns[0]["bytes"] != size:
                        raise WorkerEvidenceError("attempt.jsonl/artifact_return")
                    if payload is not None:
                        record = self.team_artifacts.put_encoded(payload, episode_id=journal.stem,
                                                                 event_seq=trace.records[0]["team_event_seq"])
                        handle = record.handle
                        result_data.update(artifact_bytes=size, artifact_sha256=record.sha256)
                    result_data["artifact_handle"] = handle
                else:
                    result_data["value_json"] = canonical_bytes(strict_json_loads(output)).decode()
                result = checked.compiler.parse_result(canonical_bytes(result_data).decode(), checked.brief)
            except (ValueError, BriefError, Exhausted, LookupError, ArtifactError) as exc:
                status = ResultStatus.BUDGET_EXHAUSTED if isinstance(exc, Exhausted) else ResultStatus.FAILED
                code = "budget_exhausted" if isinstance(exc, Exhausted) else "invalid_output"
                if isinstance(exc, ArtifactError):
                    code = exc.code
                result_data.pop("artifact_bytes", None)
                result_data.pop("artifact_sha256", None)
                result_data.update(status=status.value, error_code=code, summary=status.value.replace("_", " "),
                                   artifact_handle=None, value_json=None)
                result = Result(result_data)
        else:
            result = Result(result_data)
        if journal is not None:
            with journal.open("rb") as handle:
                os.fsync(handle.fileno())
        payload = {
            "version": RECEIPT_VERSION, "brief_sha256": checked.brief.sha256, "result": result.as_dict(),
            "result_sha256": result.sha256, "effects": effects.value, "trace_sha256": _sha(trace.path),
            "episode_id": journal.stem if journal is not None else None,
            "child_manifest_sha256": _sha(manifest_path_for(journal)) if journal is not None else None,
            "child_journal_sha256": _sha(journal) if journal is not None else None,
            "budget_decisions": [asdict(decision) for decision in admission.decisions] if admission else [],
        }
        _atomic(directory / "receipt.json", payload)
        if self.on_durable is not None:
            self.on_durable()
        return read_worker_report(self.run_dir, checked.brief, agent, attempt)


def _child_journal(directory: Path) -> tuple[Path | None, list[dict[str, Any]]]:
    paths = sorted(directory.glob("ep_*.jsonl"))
    if len(paths) > 1:
        raise WorkerEvidenceError("episode_id")
    if not paths:
        return None, []
    path = paths[0]
    try:
        load_manifest(manifest_path_for(path))
        return path, read_journal(path, allow_torn_tail=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise WorkerEvidenceError(f"{path.name}/{getattr(exc, 'field', 'journal')}") from None


def _recorded_usage(trace: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    models = [r for r in trace if r["event"] == "model_finished"]
    return {
        "prompt_tokens": sum(r["prompt_tokens"] for r in models),
        "completion_tokens": sum(r["completion_tokens"] for r in models),
        "model_calls": sum(r["event"] == "model_started" for r in trace),
        "tool_calls": sum(r["event"] == "tool_started" for r in trace),
        "wall_s": 0,
    }


def _child_outcome(records: Sequence[Mapping[str, Any]]) -> tuple[ResultStatus, str | None, str | None]:
    if not records or records[-1]["event"] != "episode_finished":
        return ResultStatus.INFRASTRUCTURE, "worker_interrupted", None
    last = records[-1]
    code = last["error_code"]
    if any(record["event"] == "policy_decision" and record["verdict"] in {"ask", "deny"} for record in records):
        return ResultStatus.PERMISSION_REQUIRED, "permission_required", None
    if last["status"] == "done" and last["final_content"] is not None:
        return ResultStatus.COMPLETED, None, last["final_content"]
    if last["status"] == "budget_exhausted" or code in {"completion_truncated", "context_budget_exhausted"}:
        return ResultStatus.BUDGET_EXHAUSTED, "budget_exhausted", None
    if code == "cancelled":
        return ResultStatus.CANCELLED, "cancelled", None
    if code in {"backend_timeout", "timeout"}:
        return ResultStatus.TIMEOUT, "timeout", None
    if code in {"backend_error", "backend_connection_error", "invalid_backend_response", "internal_error"}:
        return ResultStatus.INFRASTRUCTURE, code, None
    return ResultStatus.FAILED, code if isinstance(code, str) and CODE.fullmatch(code) else "worker_failed", None


class WorkerPort:
    """Bridge the actor kernel to live attempts or verified, read-only receipt playback."""

    def __init__(self, run_dir: str | Path, *, runner: WorkerRunner | None = None,
                 recorded: Mapping[tuple[str, str, int], Mapping[str, Any]] | None = None,
                 allowed_tools: Sequence[str] = ()) -> None:
        from .supervision import CancellationTree

        self.run_dir = Path(run_dir)
        self.runner = runner
        self.recorded = dict(recorded or {})
        self.allowed_tools = tuple(allowed_tools)
        self.tree = CancellationTree()
        self.events: dict[str, threading.Event] = {}

    def bind(self, spec: Any) -> None:
        for agent in spec.agents:
            self.events[agent.agent_id] = self.tree.register(agent.agent_id, agent.parent_id)

    def cancel(self, agent: str) -> None:
        self.tree.cancel(agent)

    def authorize_outgoing(self, sink: Any, parent: str, child: str, role: str, attempt: int,
                           payload: Mapping[str, Any]) -> None:
        """Refuse invalid delegations at the sending edge, before creating worker work."""
        brief = Brief(payload)
        next_record = getattr(sink, "expected", lambda: None)()
        key = dict(agent_id=child, brief_sha256=brief.sha256, attempt=max(1, attempt))
        if next_record is not None and (next_record["event"] != "brief_proposed"
                                        or any(next_record.get(name) != value for name, value in key.items())):
            return
        if next_record is None and self.runner is None:
            return
        rejection = None
        if next_record is not None:
            sink.emit("brief_proposed", **key)
            check = sink.expected()
            if check is not None and check["event"] == "brief_checked":
                rejection = check["code"]
        if rejection is None and self.runner is not None:
            try:
                if role != brief.as_dict()["role"]:
                    raise BriefError("role_mismatch", "/role", "Brief role differs from its registered recipient")
                self.runner.check(brief, parent=parent, check_budget=False)
            except BriefError as exc:
                rejection = exc.code
        if rejection is not None:
            if next_record is None:
                sink.emit("brief_proposed", **key)
            sink.emit("brief_checked", **key, valid=False, code=rejection, delegation_sha256=None)
            raise BriefError(rejection, "/tools", "Brief failed delegation preflight")

    def prepare(self, ctx: Any, brief: Brief, ledger_version: int, trust: Trust) -> Any:
        agent = ctx.agent_id
        attempt = max(1, ctx.attempt)
        parent = ctx.parent_id
        key = dict(agent_id=agent, brief_sha256=brief.sha256, attempt=attempt)
        sink = ctx.kernel.sink
        sink.emit("brief_proposed", **key)
        expected = getattr(sink, "expected", lambda: None)()
        checked = None
        admission = None
        if expected is not None and expected["event"] == "brief_checked":
            valid, code, identity = expected["valid"], expected["code"], expected["delegation_sha256"]
        else:
            if self.runner is None:
                raise WorkerEvidenceError("brief_checked")
            try:
                checked = self.runner.check(brief, parent=parent, trust=trust, check_budget=False)
                # A crash or completed receipt must be resolved under the recorded budget admission.
                if not (self.run_dir / attempt_directory(agent, brief, attempt) / "attempt.jsonl").is_file():
                    admission = self.runner.budget.start(attempt_directory(agent, brief, attempt),
                                                         brief.as_dict()["role"], AgentBudget.from_brief(brief))
                identity = canonical_hash(checked.identity())
                valid, code = True, None
            except BriefError as exc:
                valid, code, identity = False, exc.code, None
        sink.emit("brief_checked", **key, valid=valid, code=code, delegation_sha256=identity)
        if not valid:
            return None, code
        sink.emit("brief_committed", **key, delegation_sha256=identity)
        relative = attempt_directory(agent, brief, attempt)
        started = sink.emit("worker_started", **key, path=relative, ledger_version=ledger_version)
        sink.sync()
        ctx.worker_attempt = key
        old = self.recorded.get((agent, brief.sha256, attempt))

        async def finish() -> WorkerReport:
            import asyncio
            from functools import partial

            if old is not None or self.runner is None or (self.run_dir / relative / "receipt.json").is_file():
                try:
                    report = read_worker_report(self.run_dir, brief, agent, attempt,
                                                expected_sha256=old["receipt_sha256"] if old else None)
                except WorkerEvidenceError as exc:
                    exc.seq = old["seq"] if old else sink.seq
                    raise
            else:
                coordinator = ctx.kernel.orchestrator
                decisions = coordinator.bindings(brief, ledger_version) if coordinator is not None else ()
                work = partial(self.runner.run, brief, parent=parent, agent=agent, attempt=attempt,
                               ledger_version=ledger_version, cancel=self.events[agent], checked=checked,
                               admission=admission, team_event_seq=started["seq"], decisions=decisions)
                report = await asyncio.get_running_loop().run_in_executor(self.runner.runtime.episode_executor, work)
            trace = AttemptTrace.read(self.run_dir / relative / "attempt.jsonl", complete=True)
            if not trace or canonical_hash(trace[0]["identity"]) != identity:
                raise WorkerEvidenceError(f"{relative}/attempt.jsonl/0/identity")
            if report.result.as_dict()["ledger_version"] != ledger_version:
                raise WorkerEvidenceError("receipt.json/result/ledger_version")
            ctx.worker_report = report
            return report

        return finish(), None


def worker_security(runner: WorkerRunner, supervision: SupervisionPolicy) -> dict[str, Any]:
    """Pin the supervised protocol in a team manifest without changing part 1 manifests."""
    from .briefs import BRIEF_SCHEMA_VERSION

    return {
        "brief_version": BRIEF_SCHEMA_VERSION, "result_version": RESULT_SCHEMA_VERSION,
        "receipt_version": RECEIPT_VERSION, "supervision_sha256": supervision.sha256,
        "parent_policy_sha256": runner.compiler.parent_policy_sha256,
        "parent_schema_sha256": runner.compiler.parent_schema_sha256,
        "brief_grammar_sha256": runner.compiler.brief_grammar.sha256,
        "result_grammar_sha256": runner.compiler.result_grammar.sha256,
        "allowed_tools": list(runner.compiler.allowed_tools),
        "client_settings_sha256": canonical_hash(runner.client.settings()),
        "tokenizer_sha256": canonical_hash(runner.tokenizer.identity()),
        "runtime_plan_sha256": runner.runtime.plan.sha256(),
        "backend_sha256": canonical_hash(runner.backend.identity.as_dict()) if runner.backend is not None else None,
        "team_budget": asdict(runner.budget.limits),
        "role_budgets": runner.budget.role_limits(),
    }


class SteadyhandWorker(Actor):
    """The worker entry point for a typed Brief delivered through the actor mailbox."""

    kind = "steadyhand_worker"
    supervised = True

    def handle(self, ctx: Any, message: Any) -> Any:
        from .types import FAILURE_CODES

        if message.kind != "brief" or message.sender != ctx.parent_id:
            return Step.fail("invalid_message", "worker requires a Brief from its parent")
        try:
            brief = Brief(message.payload)
        except BriefError as exc:
            return Step.fail("invalid_message", exc.code)
        if brief.as_dict()["role"] != ctx.role:
            return Step.fail("invalid_message", "worker role differs from its registered role")
        port = ctx.kernel.worker_port
        if port is None:
            return Step.fail("infrastructure", "worker port is unavailable")
        pending, rejection = port.prepare(ctx, brief, message.ledger_version, Trust(message.trust))
        if pending is None:
            if rejection in {"budget_overflow", "excess_fan_out"}:
                return Step.fail("budget_exhausted", rejection)
            code = {"did_not_fit": "did_not_fit", "sandbox_unavailable": "unsupported"}.get(rejection, "invalid_message")
            return Step.fail(code, rejection)

        async def reply() -> Step:
            report = await pending
            result = report.result.as_dict()
            send = ctx.send(ctx.parent_id, "result", result, correlation_id=message.correlation_id)
            status = result["status"]
            if status == "completed":
                return Step.complete(send)
            return Step((send,), "fail", failure=status if status in FAILURE_CODES else "child_failed",
                        reason=result["error_code"])

        return reply()
