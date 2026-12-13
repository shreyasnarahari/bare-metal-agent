"""The actor kernel: plain code decides which actor runs, how much work queues, and when the team stops.

Actors are plain objects. ``handle(ctx, message)`` (sync or ``async``) returns a
``Step``: the messages to send, whether to continue, wait on named agents,
complete, or fail, and any child-record links. A handler never touches a
mailbox; the kernel applies its step atomically when it *commits*, so every
journal record is written by the kernel in an order fixed by scheduler
decisions. That is what makes recorded-scheduling replay exact.

**Scheduling.** A dispatch delivers the head of one agent's mailbox (a queued
``cancel`` first, then the control lane, then the ordinary lane; FIFO within a
lane) and starts its handler; at most ``max_running`` handlers run at once.
Live runs choose the dispatchable agent whose head was accepted earliest
(control before ordinary) and commit finished handlers in dispatch order.
Replay and resume follow the recorded ``scheduler_decision`` choices
(``dispatch``, ``commit``, ``timeout``, ``cancel_team``, ``checkpoint``)
instead of racing actors again; derived decisions (``block``, ``resume``,
``deadlock``, ``stall``, ``finish``) are recomputed and compared.

**Backpressure.** A step's sends are offered in order. A full recipient lane
blocks the sender (``waiting`` with a ``mailbox`` block naming the pending
message) with its remaining sends held in a kernel outbox; the oldest blocked
sender resumes when that lane frees. A queued ``cancel`` overtakes a send
block; a send deadline produces ``timeout`` evidence. Nothing is dropped
silently: refused, discarded, or cancelled messages each get a
``failure_reported`` record, and messages left in a terminal agent's mailbox
are acknowledged with disposition ``discarded_terminal``.

**Exactly once at the actor-state edge.** A delivered message is acknowledged
by a kernel-built ``ack`` (naming its hash) when, and only when, its handler
commits; a transport retry of an accepted message is deduplicated. Waiting is
never completion.

**Terminal acknowledgements.** A parent's completion is deferred until every
child is terminal (``waiting`` with a ``children`` block). A failed child
reports to its parent through the control lane; a failed or cancelled agent's
children are cancelled. Every cancelled agent acknowledges through its own
``on_cancel`` commit. The team finishes only when every agent is terminal and
no accepted message is unacknowledged.

**Deadlock and stall.** Whenever an agent blocks, the wait-for graph is
searched from it; a cycle of waiting agents ends the team as ``deadlock`` with
the ordered agent/message witness, and every agent is cancelled. A quiescent
team with no cycle and no pending deadline is ``stalled`` (team ``failure``).

**Budgets.** Steps (handled messages), sends, and model calls are checked
against each agent's budget; a denial is recorded and fails the agent
``budget_exhausted``. Model calls go through a ``ModelPort`` (live: one
slot lease per call from the shared runtime; replay: recorded replies by
request hash and occurrence) and are journaled at commit.

The kernel's event loop runs in its own thread (``run_kernel``), refuses the
ambient unbounded ``asyncio.to_thread`` executor, and runs blocking work only on
the bounded executor it is given.

**Trace context (Telltale, opt-in).** ``trace_context`` is an optional provider
``(sender, causing_message) -> {"version": 1, "traceparent": ...} | None``. When
given, agent sends (built at commit, in scheduler-decision order) and task
inputs carry the sender's W3C context in the envelope's versioned
``trace_context`` field; it never changes a derived message id or the recorded
scheduler order. Kernel-built acks, cancels, and failure reports carry none.
Without a provider every envelope is exactly the legacy one.
"""

from __future__ import annotations

import asyncio
import inspect
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from toolsmith.evaluation.models import canonical_hash
from waypoint.tasks import find_secrets

from .agents import AgentTable, BlockedOn
from .mailbox import ACCEPTED, CONFLICT, DUPLICATE, FULL, OVERSIZED, PostOffice
from .manifest import TeamSpec
from .messages import MessageEnvelope, MessageError, ack_for, build_message
from .types import (
    FAILURE_CODES,
    KERNEL,
    TERMINAL_STATES,
    ActorState,
    Lane,
    MessageKind,
    SwitchboardError,
    TeamOutcome,
    Trust,
    check_agent_id,
    check_text,
    outcome_for_code,
)
from .waitfor import CycleWitness, find_cycle, graph_record

THEN = ("continue", "wait", "complete", "fail")
MAX_RETRIES = 3
AGENT_SEND_KINDS = frozenset({MessageKind.BRIEF, MessageKind.RESULT, MessageKind.QUESTION, MessageKind.CANCEL,
                              MessageKind.DECISION_PROPOSED, MessageKind.DECISION_COMMITTED, MessageKind.FAILURE})


class KernelError(SwitchboardError):
    """The kernel was driven against its own rules (a decision that is not legal in the current state)."""


class BudgetDenied(RuntimeError):
    """An agent asked for more than its budget allows; the commit records the denial."""

    def __init__(self, budget: str, used: int, limit: int) -> None:
        super().__init__(f"{budget} budget exhausted ({used}/{limit})")
        self.budget, self.used, self.limit = budget, used, limit


@dataclass(frozen=True)
class Outgoing:
    """One message a step sends. ``retries`` re-submits the same envelope that many times at the transport edge
    (at-least-once delivery); each re-submission is deduplicated."""

    recipient: str
    kind: str
    payload: Mapping[str, Any]
    correlation_id: str | None = None
    retries: int = 0


@dataclass(frozen=True)
class ChildLink:
    """A child record a step links by run-relative path and hash (Steadyhand/Waypoint journals in later parts)."""

    kind: str
    path: str
    sha256: str
    bytes: int
    manifest_sha256: str | None = None


@dataclass(frozen=True)
class Step:
    """What one handled message does (module docstring)."""

    sends: tuple[Outgoing, ...] = ()
    then: str = "continue"
    waiting_on: tuple[str, ...] = ()
    failure: str | None = None
    reason: str | None = None
    links: tuple[ChildLink, ...] = ()
    send_timeout_s: float | None = None

    @classmethod
    def proceed(cls, *sends: Outgoing, reason: str | None = None) -> Step:
        return cls(tuple(sends), reason=reason)

    @classmethod
    def wait(cls, on: Sequence[str], *sends: Outgoing, reason: str | None = None) -> Step:
        return cls(tuple(sends), "wait", tuple(on), reason=reason)

    @classmethod
    def complete(cls, *sends: Outgoing, reason: str | None = None) -> Step:
        return cls(tuple(sends), "complete", reason=reason)

    @classmethod
    def fail(cls, code: str, reason: str | None = None) -> Step:
        return cls((), "fail", (), code, reason)

    def deferred(self) -> dict[str, Any]:
        return {"then": self.then, "waiting_on": list(self.waiting_on), "failure": self.failure, "reason": self.reason}


@dataclass(frozen=True)
class ModelReply:
    """What a handler sees of a model call (never the raw reasoning)."""

    kind: str
    content: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error_code: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "content": self.content, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "error_code": self.error_code}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelReply:
        return cls(str(value["kind"]), value.get("content"), int(value.get("prompt_tokens") or 0),
                   int(value.get("completion_tokens") or 0), value.get("error_code"))


@dataclass(frozen=True)
class ModelCall:
    """One model call's evidence, journaled at its handler's commit (``timings`` is volatile)."""

    call_index: int
    role: str
    purpose: str
    slot_kind: str
    request_sha256: str
    response_sha256: str | None
    status: str
    timings: Mapping[str, Any] = field(default_factory=dict)
    budget_decisions: tuple[Mapping[str, Any], ...] = ()


class ModelPort(Protocol):
    async def complete(self, *, team_id: str, agent_id: str, role: str, call_index: int, occurrence: int,
                       request: Mapping[str, Any], request_sha256: str) -> tuple[ModelReply, ModelCall]: ...


class Actor:
    """Base class for actors: override ``handle``; ``on_cancel`` acknowledges a cancellation (no sends); actors
    with private state override ``snapshot``/``restore`` (JSON) so checkpoints and resume are exact."""

    kind = "actor"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config = dict(config or {})

    def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step | Awaitable[Step]:
        raise NotImplementedError

    def on_cancel(self, ctx: ActorContext, message: MessageEnvelope) -> Step | Awaitable[Step]:
        return Step()

    def snapshot(self) -> dict[str, Any]:
        return {}

    def restore(self, state: Mapping[str, Any]) -> None:
        if state:
            raise SwitchboardError(f"{self.kind} keeps no state, but a checkpoint holds some", field="actors")


class ActorRegistry:
    """Actor kinds by name. ``identity`` (source hashes) goes into the manifest's ``adapters``."""

    def __init__(self, actors: Mapping[str, type[Actor]] | None = None) -> None:
        self._actors: dict[str, type[Actor]] = {}
        for name, cls in (actors or {}).items():
            self.register(name, cls)

    def register(self, name: str, cls: type[Actor]) -> None:
        if name in self._actors:
            raise SwitchboardError(f"actor kind {name!r} is already registered", field="actor")
        self._actors[name] = cls

    def create(self, name: str, config: Mapping[str, Any]) -> Actor:
        try:
            return self._actors[name](config)
        except KeyError:
            raise SwitchboardError(f"unknown actor kind {name!r}", field="actor") from None

    def identity(self) -> dict[str, Any]:
        return {"actors": {name: canonical_hash(inspect.getsource(cls)) for name, cls in sorted(self._actors.items())},
                "kernel": canonical_hash(inspect.getsource(TeamKernel))}


class ActorContext:
    """A handler's view of the kernel: identity, message constructors, model calls, and bounded blocking work."""

    def __init__(self, kernel: TeamKernel, agent_id: str) -> None:
        record = kernel.table.get(agent_id)
        self.kernel = kernel
        self.agent_id = agent_id
        self.role = record.role
        self.parent_id = record.parent_id
        self.attempt = record.attempt
        self.team_id = kernel.team_id
        self.children = tuple(kernel.table.children(agent_id))
        self.calls: list[ModelCall] = []
        self.worker_attempt: dict[str, Any] | None = None
        self.worker_report: Any = None
        self.verification: Any = None
        self.delegation: Any = None
        self._occurrences: dict[str, int] = {}

    def send(self, recipient: str, kind: MessageKind | str, payload: Mapping[str, Any], *,
             correlation_id: str | None = None, retries: int = 0) -> Outgoing:
        return Outgoing(recipient, MessageKind(kind).value, dict(payload), correlation_id, retries)

    async def model(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (), *,
                    role: str | None = None, **options: Any) -> ModelReply:
        """One model call through the kernel's port (a slot lease per call when live; recorded when replayed)."""
        kernel = self.kernel
        if kernel.model_port is None:
            raise SwitchboardError("this team has no model port (part 1 CPU actors make no model call)", field="model")
        record = kernel.table.get(self.agent_id)
        used = kernel.calls_used.get(self.agent_id, 0) + len(self.calls)
        if used >= record.budget.max_model_calls:
            raise BudgetDenied("model_calls", used, record.budget.max_model_calls)
        call_role = role or self.role
        if kernel.worker_port is not None:
            if tools:
                raise SwitchboardError("only claimed workers may make tool calls in a supervised team", field="tools")
            if call_role != self.role:
                raise SwitchboardError("model purpose must match the registered role", field="role")
        request = {"agent_id": self.agent_id, "role": call_role, "messages": [dict(m) for m in messages],
                   "tools": [dict(t) for t in tools], "options": dict(options)}
        request_sha256 = canonical_hash(request)
        committed = kernel.occurrences.get(self.agent_id, {}).get(request_sha256, 0)
        occurrence = committed + self._occurrences.get(request_sha256, 0)
        self._occurrences[request_sha256] = self._occurrences.get(request_sha256, 0) + 1
        reply, call = await kernel.model_port.complete(
            team_id=self.team_id, agent_id=self.agent_id, role=call_role, call_index=used, occurrence=occurrence,
            request=request, request_sha256=request_sha256)
        self.calls.append(call)
        return reply

    async def propose_brief(self, messages: Sequence[Mapping[str, Any]]) -> Any:
        """Ask Toolsmith for a Brief under this team's pinned parent catalog."""
        from .briefs import Brief, BriefError, brief_schema

        port = self.kernel.worker_port
        if port is None or self.role != "lead":
            raise SwitchboardError("Brief proposals require a supervised lead", field="brief")
        reply = await self.model(messages, final_schema=brief_schema(port.allowed_tools))
        if reply.kind != "text" or reply.content is None:
            raise BriefError("invalid_envelope", "/", "model did not return a Brief")
        brief = Brief.parse(reply.content)
        proposal = brief.as_dict()
        if proposal["parent"] != self.agent_id:
            raise BriefError("parent_mismatch", "/parent", "delegation belongs to a different parent")
        if set(proposal["tools"]).difference(port.allowed_tools):
            raise BriefError("unknown_tool", "/tools", "tool is outside the parent's authorized catalog")
        return brief

    async def run_blocking(self, fn: Callable[..., Any], *args: Any) -> Any:
        """Run blocking work on the phase's bounded executor (never the ambient ``asyncio.to_thread`` pool)."""
        if self.kernel.executor is None:
            raise SwitchboardError("no bounded executor was given to this kernel", field="executor")
        return await asyncio.get_running_loop().run_in_executor(self.kernel.executor, fn, *args)


class _RefusingExecutor(ThreadPoolExecutor):
    """Installed as the loop's default executor: the ambient, unbounded pool is never used (no thread starts)."""

    def __init__(self) -> None:
        super().__init__(max_workers=1, thread_name_prefix="switchboard-refused")

    def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Future[Any]:
        raise RuntimeError("the actor loop never uses the ambient asyncio executor; use ActorContext.run_blocking")


@dataclass
class Decision:
    action: str
    agent_id: str | None = None
    message_id: str | None = None
    lane: str | None = None
    reason: str | None = None


class Sink(Protocol):
    seq: int
    raw_chain: str
    semantic_chain: str

    def emit(self, event: str, **fields: Any) -> dict[str, Any]: ...

    def sync(self) -> None: ...


class CheckpointWriter(Protocol):
    def write(self, index: int, snapshot: Mapping[str, Any]) -> tuple[str, str]: ...


class Source(Protocol):
    async def next(self, kernel: TeamKernel) -> Decision | None: ...


@dataclass
class _Running:
    entry: Any
    ctx: ActorContext
    future: asyncio.Future[Any]
    cancel: bool
    order: int


class LivePolicy:
    """Live choices (module docstring): team deadline and operator cancel, expired send deadlines, a due
    checkpoint at a safe point, finished handlers in dispatch order, then the earliest-accepted dispatchable head."""

    async def next(self, kernel: TeamKernel) -> Decision | None:
        while True:
            now = kernel.clock()
            if kernel.operator_cancel is not None and not kernel.team_cancelled:
                return Decision("cancel_team", reason=kernel.operator_cancel)
            if kernel.team_deadline is not None and now >= kernel.team_deadline and not kernel.team_cancelled:
                return Decision("cancel_team", reason="timeout")
            expired = kernel.expired_send(now)
            if expired is not None:
                record = kernel.table.get(expired)
                block = record.blocked_on
                return Decision("timeout", expired, block.message_id if block else None, block.lane if block else None,
                                "send_deadline")
            if kernel.checkpoint_due and not kernel.running:
                return Decision("checkpoint")
            done = kernel.oldest_done()
            if done is not None:
                running = kernel.running[done]
                return Decision("commit", done, running.entry.envelope.message_id, running.entry.envelope.lane.value)
            if not kernel.checkpoint_due and len(kernel.running) < kernel.max_running:
                candidate = kernel.next_dispatch()
                if candidate is not None:
                    return candidate
            delay = kernel.time_to_deadline(now)
            if kernel.running and (kernel.worker_port is not None or kernel.model_port is not None):
                # Recheck work and cancellation at a bounded interval even if a thread's
                # wakeup could not cross a restricted local socket.
                delay = 0.05 if delay is None else min(delay, 0.05)
            if not kernel.running and delay is None:
                return None
            waiter = asyncio.ensure_future(kernel.wakeup.wait()) if kernel.wakeup is not None else None
            waits = [item.future for item in kernel.running.values()] + ([waiter] if waiter is not None else [])
            try:
                await asyncio.wait(waits, timeout=delay, return_when=asyncio.FIRST_COMPLETED)
            finally:
                if waiter is not None and not waiter.done():
                    waiter.cancel()
            if kernel.wakeup is not None:
                kernel.wakeup.clear()


@dataclass
class TeamRunResult:
    run_id: str
    team_id: str
    outcome: str | None
    reason: str | None
    witness: dict[str, Any] | None
    finished: bool
    states: dict[str, int]
    messages: dict[str, Any]
    commits: int
    steps: int
    seq: int
    raw_chain: str
    semantic_chain: str

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class TeamKernel:
    """One team's kernel (module docstring). ``sink`` receives every record; ``source`` makes the choices."""

    def __init__(self, spec: TeamSpec, *, run_id: str, team_id: str, manifest_sha256: str, episode_key: Mapping[str, Any],
                 topology: str, registry: ActorRegistry, sink: Sink, source: Source | None = None,
                 model_port: ModelPort | None = None, executor: Executor | None = None,
                 checkpoints: CheckpointWriter | None = None, runtime_sha256: str | None = None,
                 clock: Callable[[], float] = time.monotonic, worker_port: Any = None,
                 worker_queue: tuple[int, int] | None = None, orchestrator: Any = None,
                 trace_context: Callable[[str, MessageEnvelope | None], Mapping[str, Any] | None] | None = None) -> None:
        self.spec = spec
        self.trace_context = trace_context
        self.run_id = run_id
        self.team_id = team_id
        self.manifest_sha256 = manifest_sha256
        self.episode_key = dict(episode_key)
        self.topology = topology
        self.registry = registry
        self.sink = sink
        self.source: Source = source or LivePolicy()
        self.model_port = model_port
        self.worker_port = worker_port
        self.orchestrator = orchestrator
        self.worker_queue = worker_queue
        self.worker_reports: list[dict[str, Any]] = []
        if worker_port is not None:
            worker_port.bind(spec)
        self.executor = executor
        self.checkpoints = checkpoints
        self.runtime_sha256 = runtime_sha256
        self.clock = clock
        self.max_running = spec.max_running
        self.table = AgentTable()
        self.post = PostOffice(spec.mailbox, ())
        self.actors: dict[str, Actor] = {}
        self.sender_seq: dict[str, int] = {}
        self.steps_used: dict[str, int] = {}
        self.sends_used: dict[str, int] = {}
        self.calls_used: dict[str, int] = {}
        self.occurrences: dict[str, dict[str, int]] = {}
        self.outbox: dict[str, deque[tuple[MessageEnvelope, int]]] = {}
        self.deferred: dict[str, dict[str, Any]] = {}
        self.deadlines: dict[str, float] = {}
        self.send_timeouts: dict[str, float | None] = {}
        self.cancel_codes: dict[str, str] = {}
        self.cancel_requested: set[str] = set()
        self.control_pending: deque[MessageEnvelope] = deque()
        self.running: dict[str, _Running] = {}
        self.step = 0
        self.commits = 0
        self.handled = 0
        self.discarded = 0
        self.checkpoint_index = 0
        self.since_checkpoint = 0
        self.outcome: str | None = None
        self.reason: str | None = None
        self.witness: dict[str, Any] | None = None
        self.started = False
        self.finished = False
        self.team_cancelled = False
        self.operator_cancel: str | None = None
        self.team_deadline: float | None = None
        self._order = 0
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self.wakeup: asyncio.Event | None = None

    # Construction and restore

    def start(self) -> None:
        """Record the run start, register every agent, accept the task input, and set initial states."""
        if self.started:
            raise KernelError("the team already started", field="event")
        self.started = True
        spec = self.spec
        self.sink.emit("run_started", run_id=self.run_id, version=1, team_id=self.team_id,
                       manifest_sha256=self.manifest_sha256, episode_key=self.episode_key, topology=self.topology,
                       agents=len(spec.agents), mailbox=spec.mailbox.as_dict(), payload_limit=spec.payload_limit,
                       max_running=spec.max_running)
        for agent in spec.agents:
            record = self.table.register(agent.agent_id, role=agent.role, parent_id=agent.parent_id,
                                         manifest_sha256=agent.manifest_sha256, budget=agent.budget)
            self.post.add(agent.agent_id)
            self.actors[agent.agent_id] = self.registry.create(agent.actor, agent.config)
            self.sink.emit("agent_registered", agent_id=record.agent_id, role=record.role, parent_id=record.parent_id,
                           attempt=record.attempt, manifest_sha256=record.manifest_sha256, mailbox_id=record.mailbox_id,
                           budget=record.budget.as_dict(), actor=agent.actor)
        for item in spec.initial:
            envelope = build_message(self.team_id, KERNEL, item.recipient, item.kind, item.payload,
                                     sender_seq=self._next_seq(KERNEL), correlation_id=item.correlation_id,
                                     trust=Trust.TRUSTED, payload_limit=spec.payload_limit,
                                     trace_context=self.trace_context(KERNEL, None) if self.trace_context else None)
            offer = self.post.offer(envelope, step=self.step)
            if offer.status != ACCEPTED:
                raise KernelError(f"task input for {item.recipient} did not fit its mailbox ({offer.status})",
                                  field="initial")
            self._emit_enqueued(envelope, offer.entry.enqueue_seq)
        for record in list(self.table):
            target = ActorState.RUNNABLE if self.post.mailboxes[record.agent_id].head() else ActorState.WAITING
            self._transition(record.agent_id, target, reason="start")
        self._arm_team_deadline()

    def _arm_team_deadline(self) -> None:
        if self.spec.team_timeout_s is not None:
            self.team_deadline = self.clock() + self.spec.team_timeout_s

    def snapshot(self) -> dict[str, Any]:
        """The checkpoint state at a safe point (no handler running): deterministic, no wall time."""
        if self.running:
            raise KernelError("a checkpoint is taken only at a safe point (no handler running)", field="checkpoint")
        return {
            "version": 1, "team_id": self.team_id, "manifest_sha256": self.manifest_sha256,
            "runtime_sha256": self.runtime_sha256, "journal_prefix_sha256": self.sink.semantic_chain,
            "journal_seq": self.sink.seq, "step": self.step,
            "agents": self.table.snapshot(), "post": self.post.snapshot(),
            "kernel": {
                "sender_seq": dict(self.sender_seq), "steps_used": dict(self.steps_used),
                "sends_used": dict(self.sends_used), "calls_used": dict(self.calls_used),
                "occurrences": {agent: dict(counts) for agent, counts in self.occurrences.items()},
                "outbox": {agent: [[env.as_dict(), retries] for env, retries in queue]
                           for agent, queue in self.outbox.items() if queue},
                "deferred": dict(self.deferred), "send_timeouts": dict(self.send_timeouts),
                "cancel_codes": dict(self.cancel_codes), "cancel_requested": sorted(self.cancel_requested),
                "control_pending": [env.as_dict() for env in self.control_pending],
                "commits": self.commits, "handled": self.handled, "discarded": self.discarded,
                "checkpoint_index": self.checkpoint_index, "outcome": self.outcome, "reason": self.reason,
                "witness": self.witness, "team_cancelled": self.team_cancelled,
            },
            "actors": {agent: self.actors[agent].snapshot() for agent in self.table.order},
            "children": list(self.worker_reports),
            "ledger": self.orchestrator.ledger.export() if self.orchestrator is not None else None,
            "artifacts": self.orchestrator.artifacts.snapshot() if self.orchestrator is not None else None,
            **({"orchestrator": self.orchestrator.snapshot()} if self.orchestrator is not None else {}),
        }

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        """Rebuild the exact safe-point state of a checkpoint (the journal prefix is verified by the caller)."""
        if self.started:
            raise KernelError("restore needs a fresh kernel", field="checkpoint")
        if snapshot["team_id"] != self.team_id or snapshot["manifest_sha256"] != self.manifest_sha256:
            raise KernelError("the checkpoint belongs to another team run", field="manifest_sha256")
        self.table = AgentTable.restore(snapshot["agents"])
        if [record.agent_id for record in self.table] != [agent.agent_id for agent in self.spec.agents]:
            raise KernelError("the checkpoint's agents differ from the team spec", field="agents")
        self.post = PostOffice.restore(self.spec.mailbox, snapshot["post"])
        state = snapshot["kernel"]
        self.sender_seq = dict(state["sender_seq"])
        self.steps_used = dict(state["steps_used"])
        self.sends_used = dict(state["sends_used"])
        self.calls_used = dict(state["calls_used"])
        self.occurrences = {agent: dict(counts) for agent, counts in state["occurrences"].items()}
        self.outbox = {agent: deque((MessageEnvelope.from_dict(env), int(retries)) for env, retries in queue)
                       for agent, queue in state["outbox"].items()}
        self.deferred = dict(state["deferred"])
        self.send_timeouts = dict(state["send_timeouts"])
        self.cancel_codes = dict(state["cancel_codes"])
        self.cancel_requested = set(state["cancel_requested"])
        self.worker_reports = list(snapshot["children"])
        if self.orchestrator is not None:
            self.orchestrator.restore(snapshot)
        if self.worker_port is not None:
            for agent in self.cancel_requested:
                self.worker_port.cancel(agent)
        self.control_pending = deque(MessageEnvelope.from_dict(env) for env in state["control_pending"])
        self.commits, self.handled, self.discarded = state["commits"], state["handled"], state["discarded"]
        self.checkpoint_index = state["checkpoint_index"] + 1  # the snapshot was taken while writing that index
        self.since_checkpoint = 0
        self.outcome, self.reason, self.witness = state["outcome"], state["reason"], state["witness"]
        self.team_cancelled = state["team_cancelled"]
        self.step = snapshot["step"]
        for agent in self.spec.agents:
            actor = self.registry.create(agent.actor, agent.config)
            actor.restore(snapshot["actors"][agent.agent_id])
            self.actors[agent.agent_id] = actor
        now = self.clock()
        for agent, timeout in self.send_timeouts.items():
            if timeout is not None and self.outbox.get(agent):
                self.deadlines[agent] = now + timeout
        self.started = True
        self._arm_team_deadline()

    # The loop

    async def run(self) -> TeamRunResult:
        self._loop = asyncio.get_running_loop()
        self._loop.set_default_executor(_RefusingExecutor())
        self.wakeup = asyncio.Event()
        if not self.started:
            self.start()
        while not self.finished:
            if not self.running and self.next_dispatch() is None:
                if self._all_done():
                    self._finish()
                    break
                if not self.deadlines and not self.checkpoint_due:
                    self._stall()
                    continue
            decision = await self.source.next(self)
            if decision is None:
                break
            await self.apply(decision)
        for running in self.running.values():
            running.future.cancel()
        self.sink.sync()
        return self.result()

    async def apply(self, decision: Decision) -> None:
        action = decision.action
        if action == "dispatch":
            self._dispatch(decision)
        elif action == "commit":
            running = self.running.get(decision.agent_id or "")
            if running is None:
                raise KernelError(f"no handler of {decision.agent_id} is running to commit", field="agent_id")
            try:
                await asyncio.shield(running.future)
            except BaseException:  # recorded by the commit
                pass
            self._commit(decision.agent_id)
        elif action == "timeout":
            self._timeout(decision)
        elif action == "cancel_team":
            self._cancel_team(decision.reason or "operator")
        elif action == "checkpoint":
            self._checkpoint()
        else:
            raise KernelError(f"{action!r} is not a choice", field="action")

    def result(self) -> TeamRunResult:
        return TeamRunResult(self.run_id, self.team_id, self.outcome, self.reason, self.witness, self.finished,
                             self.table.counts(), self._message_stats(), self.commits, self.step, self.sink.seq,
                             self.sink.raw_chain, self.sink.semantic_chain)

    # Live-policy queries

    @property
    def checkpoint_due(self) -> bool:
        every = self.spec.checkpoint_every
        return bool(every) and self.checkpoints is not None and self.since_checkpoint >= every and not self.finished

    def dispatchable(self, agent: str) -> bool:
        record = self.table.get(agent)
        if agent in self.running:
            return False
        box = self.post.mailboxes[agent]
        if record.state is ActorState.RUNNABLE:
            return box.head() is not None
        if record.state is ActorState.WAITING and record.blocked_on is not None and record.blocked_on.kind == "mailbox":
            head = box.head()
            return head is not None and head.envelope.message_kind is MessageKind.CANCEL
        return False

    def next_dispatch(self) -> Decision | None:
        best: tuple[int, int, str] | None = None
        for agent in self.table.order:
            if not self.dispatchable(agent):
                continue
            head = self.post.mailboxes[agent].head()
            key = (0 if head.envelope.lane is Lane.CONTROL else 1, head.enqueue_seq, agent)
            if best is None or key < best:
                best = key
        if best is None:
            return None
        head = self.post.mailboxes[best[2]].head()
        return Decision("dispatch", best[2], head.envelope.message_id, head.envelope.lane.value)

    def oldest_done(self) -> str | None:
        done = [(item.order, agent) for agent, item in self.running.items() if item.future.done()]
        return min(done)[1] if done else None

    def expired_send(self, now: float) -> str | None:
        expired = [(deadline, agent) for agent, deadline in self.deadlines.items() if deadline <= now]
        return min(expired)[1] if expired else None

    def time_to_deadline(self, now: float) -> float | None:
        deadlines = list(self.deadlines.values())
        if self.team_deadline is not None and not self.team_cancelled:
            deadlines.append(self.team_deadline)
        return max(0.0, min(deadlines) - now) if deadlines else None

    def request_cancel(self, reason: str = "operator") -> None:
        """Ask a live run to cancel the team (thread-safe; honoured at the next choice)."""
        with self._lock:
            self.operator_cancel = reason
            if self._loop is not None and self.wakeup is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self.wakeup.set)

    def _all_done(self) -> bool:
        return (all(record.terminal for record in self.table) and not self.post.pending and not self.control_pending
                and not self.running)

    # Records

    def _decision(self, action: str, agent: str | None = None, message_id: str | None = None, lane: str | None = None,
                  reason: str | None = None, witness: Mapping[str, Any] | None = None) -> None:
        self.sink.emit("scheduler_decision", step=self.step, action=action, agent_id=agent, message_id=message_id,
                       lane=lane, reason=reason, witness=dict(witness) if witness is not None else None)
        self.step += 1

    def _emit_enqueued(self, envelope: MessageEnvelope, enqueue_seq: int) -> None:
        self.sink.emit("message_enqueued", message_id=envelope.message_id, message_sha256=envelope.sha256,
                       kind=envelope.kind, lane=envelope.lane.value, sender=envelope.sender,
                       recipient=envelope.recipient, sender_seq=envelope.sender_seq, attempt=envelope.attempt,
                       correlation_id=envelope.correlation_id, causation_id=envelope.causation_id,
                       parent_message_id=envelope.parent_message_id, ledger_version=envelope.ledger_version,
                       trust=envelope.trust, payload_sha256=envelope.payload_sha256, bytes=envelope.size,
                       enqueue_seq=enqueue_seq)

    def _report(self, agent: str, code: str, reason: str | None = None, message_id: str | None = None) -> None:
        self.sink.emit("failure_reported", agent_id=agent, code=code, reason=reason, message_id=message_id)

    def _transition(self, agent: str, target: ActorState, *, blocked_on: BlockedOn | None = None,
                    failure: str | None = None, reason: str | None = None) -> None:
        previous, target = self.table.transition(agent, target, blocked_on=blocked_on, terminal_failure=failure)
        self.sink.emit("agent_state", agent_id=agent, **{"from": previous.value, "to": target.value},
                       blocked_on=blocked_on.as_dict() if blocked_on is not None else None, terminal_failure=failure,
                       reason=reason)
        if target is ActorState.WAITING and blocked_on is not None and (blocked_on.on or blocked_on.kind == "mailbox"):
            self._check_deadlock(agent)

    def _next_seq(self, agent: str) -> int:
        seq = self.sender_seq.get(agent, 0)
        self.sender_seq[agent] = seq + 1
        return seq

    # Message flow

    def _wake(self, agent: str) -> None:
        """A message was accepted for ``agent``: an idle or dependency/children-blocked waiter becomes runnable."""
        record = self.table.get(agent)
        if record.state is ActorState.WAITING and (record.blocked_on is None or record.blocked_on.kind != "mailbox"):
            self._transition(agent, ActorState.RUNNABLE, reason="message")

    def _offer(self, sender: str, envelope: MessageEnvelope, retries: int = 0) -> str:
        """Offer one envelope (and its transport retries). Returns ``accepted``, ``full``, or ``refused``."""
        recipient = envelope.recipient
        if self.table.get(recipient).terminal:
            self._report(sender, "recipient_terminal", f"{recipient} is terminal", envelope.message_id)
            return "refused"
        if self.worker_queue is not None and envelope.lane is Lane.ORDINARY and envelope.message_id not in self.post.accepted:
            max_count, max_bytes = self.worker_queue
            ordinary = [box.used(Lane.ORDINARY) for box in self.post.mailboxes.values()]
            count = sum(item[0] for item in ordinary)
            size = sum(item[1] for item in ordinary) + envelope.size
            resource, value, limit = ("queued_messages", count + 1, max_count) if count >= max_count else (
                "queued_bytes", size, max_bytes)
            if value > limit:
                self.sink.emit("budget_decision", agent_id=sender, budget=resource, used=value, limit=limit, decision="deny")
                self._report(sender, "budget_exhausted", resource, envelope.message_id)
                return "refused"
        offer = self.post.offer(envelope, step=self.step)
        if offer.status == FULL:
            return "full"
        if offer.status == OVERSIZED:
            self._report(sender, "invalid_message", "larger than the recipient lane's byte bound", envelope.message_id)
            return "refused"
        if offer.status == CONFLICT:
            self._report(sender, "invalid_message", "another envelope was accepted under this id", envelope.message_id)
            return "refused"
        if offer.status == DUPLICATE:
            self._emit_dedup(envelope, offer.original_enqueue_seq)
            return "accepted"
        assert offer.status == ACCEPTED and offer.entry is not None
        self._emit_enqueued(envelope, offer.entry.enqueue_seq)
        if self.worker_port is not None and envelope.message_kind is MessageKind.CANCEL:
            self.worker_port.cancel(recipient)
            if recipient not in self.cancel_requested and getattr(self.actors[recipient], "supervised", False):
                self.cancel_requested.add(recipient)
                self.cancel_codes[recipient] = "cancelled"
                self.sink.emit("cancel_requested", agent_id=recipient, code="cancelled")
        for _ in range(retries):
            again = self.post.offer(envelope, step=self.step)
            self._emit_dedup(envelope, again.original_enqueue_seq)
        self._wake(recipient)
        return "accepted"

    def _emit_dedup(self, envelope: MessageEnvelope, original: int | None) -> None:
        self.sink.emit("message_deduplicated", message_id=envelope.message_id, message_sha256=envelope.sha256,
                       sender=envelope.sender, recipient=envelope.recipient, original_enqueue_seq=original)

    def _drain(self, agent: str) -> bool:
        """Offer the agent's outbox in order; returns whether it drained (otherwise the agent is now blocked)."""
        queue = self.outbox.get(agent)
        while queue:
            envelope, retries = queue[0]
            status = self._offer(agent, envelope, retries)
            if status == "full":
                lane = envelope.lane
                record = self.table.get(agent)
                blocked = record.state is ActorState.WAITING and record.blocked_on is not None \
                    and record.blocked_on.kind == "mailbox" and record.blocked_on.message_id == envelope.message_id
                if not blocked:
                    self._decision("block", agent, envelope.message_id, lane.value, "mailbox_backpressure")
                    self.post.block(agent, envelope.recipient, lane)
                    timeout = self.send_timeouts.get(agent)
                    if timeout is not None:
                        self.deadlines[agent] = self.clock() + timeout
                    self._transition(agent, ActorState.WAITING, reason="mailbox_backpressure",
                                     blocked_on=BlockedOn("mailbox", (envelope.recipient,), envelope.message_id,
                                                          lane.value))
                return False
            queue.popleft()
        self.outbox.pop(agent, None)
        return True

    def _wake_senders(self, recipient: str, lane: Lane) -> None:
        """Room appeared in ``recipient``'s lane: resume blocked senders, oldest first, while their sends fit."""
        queue = self.post.waiting_senders(recipient, lane)
        box = self.post.mailboxes[recipient]
        while queue:
            sender = queue[0]
            outbox = self.outbox.get(sender)
            if outbox and not box.room_for(outbox[0][0]):
                return
            queue.popleft()
            self._resume(sender, outbox[0][0].message_id if outbox else None, lane, "room")

    def _resume(self, sender: str, message_id: str | None, lane: Lane, reason: str) -> None:
        """A blocked sender continues: offer the rest of its outbox, then apply its held continuation."""
        self.post.unblock(sender)
        self.deadlines.pop(sender, None)
        self._decision("resume", sender, message_id, lane.value, reason)
        if self._drain(sender):
            self._apply_then(sender, self.deferred.pop(sender))

    def _flush_control(self) -> None:
        """Kernel-built control messages waiting for lane room (failure reports), in order."""
        kept: deque[MessageEnvelope] = deque()
        while self.control_pending:
            envelope = self.control_pending.popleft()
            if self.table.get(envelope.recipient).terminal:
                self._report(envelope.sender, "recipient_terminal", f"{envelope.recipient} is terminal",
                             envelope.message_id)
                continue
            if self.post.mailboxes[envelope.recipient].room_for(envelope):
                self._offer(envelope.sender, envelope)
            else:
                kept.append(envelope)
        self.control_pending = kept

    def _kernel_send(self, envelope: MessageEnvelope) -> None:
        if self.table.get(envelope.recipient).terminal:
            self._report(envelope.sender, "recipient_terminal", f"{envelope.recipient} is terminal",
                         envelope.message_id)
            return
        if self._offer(envelope.sender, envelope) == "full":
            self.control_pending.append(envelope)

    def _cancel(self, agent: str, code: str, reason: str) -> None:
        """Ask ``agent`` to cancel (kernel-sent, one per agent, through its control lane's reserved cancel room)."""
        record = self.table.get(agent)
        if record.terminal or agent in self.cancel_requested or record.state is ActorState.CANCELLING:
            return
        self.cancel_requested.add(agent)
        self.cancel_codes[agent] = code
        if self.worker_port is not None:
            self.worker_port.cancel(agent)
            if getattr(self.actors[agent], "supervised", False):
                self.sink.emit("cancel_requested", agent_id=agent, code=code)
        envelope = build_message(self.team_id, KERNEL, agent, MessageKind.CANCEL, {"reason": reason},
                                 sender_seq=self._next_seq(KERNEL), trust=Trust.TRUSTED)
        self._kernel_send(envelope)

    def _cancel_all(self, reason: str, codes: Mapping[str, str] | None = None, default: str = "cancelled") -> None:
        for agent in self.table.nonterminal():
            self._cancel(agent, (codes or {}).get(agent, default), reason)

    def _ack(self, entry: Any, disposition: str) -> None:
        message = entry.envelope
        ack = ack_for(message, sender_seq=self._next_seq(message.recipient), disposition=disposition)
        seq = self.post.accept_ack(ack)
        self._emit_enqueued(ack, seq)
        self.sink.emit("message_delivered", message_id=ack.message_id, recipient=ack.recipient, lane=Lane.ACK.value,
                       enqueue_seq=seq, overtakes=0, aged=False)
        self.post.acknowledge(message.message_id)
        if disposition == "handled":
            self.handled += 1
        else:
            self.discarded += 1

    # Choices

    def _dispatch(self, decision: Decision) -> None:
        agent = decision.agent_id
        if agent is None or agent not in self.table or not self.dispatchable(agent):
            raise KernelError(f"{agent} is not dispatchable", field="agent_id")
        box = self.post.mailboxes[agent]
        head = box.head()
        if head.envelope.message_id != decision.message_id or head.envelope.lane.value != decision.lane:
            raise KernelError(f"{agent}'s deliverable head is {head.envelope.message_id}, not {decision.message_id}",
                              field="message_id")
        self._decision("dispatch", agent, head.envelope.message_id, head.envelope.lane.value)
        entry, overtakes = self.post.deliver(agent, step=self.step)
        aged = entry.envelope.lane is Lane.ORDINARY and self.step - entry.step > self.spec.mailbox.aging_steps
        self.sink.emit("message_delivered", message_id=entry.envelope.message_id, recipient=agent,
                       lane=entry.envelope.lane.value, enqueue_seq=entry.enqueue_seq, overtakes=overtakes, aged=aged)
        record = self.table.get(agent)
        is_cancel = entry.envelope.message_kind is MessageKind.CANCEL
        if is_cancel:
            if record.state is ActorState.WAITING:  # a cancel overtakes a send block: the held sends are cancelled
                for envelope, _ in self.outbox.pop(agent, deque()):
                    self._report(agent, "cancelled", "a held send was cancelled with its sender", envelope.message_id)
                self.post.unblock(agent)
                self.deferred.pop(agent, None)
                self.deadlines.pop(agent, None)
            self.cancel_codes.setdefault(agent, "cancelled")
            self._transition(agent, ActorState.CANCELLING, reason="cancel")
        else:
            self._transition(agent, ActorState.RUNNING, reason="dispatch")
        self._start_handler(agent, entry, cancel=is_cancel)
        self._wake_senders(agent, entry.envelope.lane)
        if entry.envelope.lane is Lane.CONTROL:
            self._flush_control()

    def _start_handler(self, agent: str, entry: Any, *, cancel: bool) -> None:
        ctx = ActorContext(self, agent)
        actor = self.actors[agent]
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any]
        try:
            value = (actor.on_cancel if cancel else actor.handle)(ctx, entry.envelope)
        except BaseException as exc:  # a synchronous handler error is committed like any other
            future = loop.create_future()
            future.set_exception(exc)
        else:
            if inspect.isawaitable(value):
                future = asyncio.ensure_future(value)
            else:
                future = loop.create_future()
                future.set_result(value)
        self._order += 1
        self.running[agent] = _Running(entry, ctx, future, cancel, self._order)

    def _commit(self, agent: str) -> None:
        running = self.running.pop(agent)
        entry, ctx = running.entry, running.ctx
        message = entry.envelope
        self._decision("commit", agent, message.message_id, message.lane.value)
        self.commits += 1
        self.since_checkpoint += 1
        for call in ctx.calls:
            for decision in call.budget_decisions:
                self._emit_worker_budget(agent, decision)
            if call.slot_kind == "none":
                continue
            self.sink.emit("slot_acquired", agent_id=agent, role=call.role, purpose=call.purpose,
                           slot_kind=call.slot_kind, call_index=call.call_index, request_sha256=call.request_sha256,
                           timings={key: value for key, value in call.timings.items()
                                    if key in ("slot_id", "wait_s", "migrated", "priority")})
            self.sink.emit("slot_released", agent_id=agent, role=call.role, call_index=call.call_index,
                           request_sha256=call.request_sha256, response_sha256=call.response_sha256, status=call.status,
                           timings={key: value for key, value in call.timings.items() if key in ("held_s",)})
        self.calls_used[agent] = self.calls_used.get(agent, 0) + len(ctx.calls)
        counts = self.occurrences.setdefault(agent, {})
        for request_sha256, count in ctx._occurrences.items():
            counts[request_sha256] = counts.get(request_sha256, 0) + count
        future = running.future
        error = future.exception() if not future.cancelled() else asyncio.CancelledError()
        if self.worker_port is not None and error is not None:
            from .replay import ReplayMismatch, StreamExhausted
            from .workers import WorkerEvidenceError

            if isinstance(error, (WorkerEvidenceError, ReplayMismatch, StreamExhausted)):
                raise error
        step: Step | None = None if error is not None else future.result()
        if ctx.worker_report is not None:
            self._commit_worker(ctx)
        if ctx.verification is not None and error is None and agent not in self.cancel_requested:
            step = self.orchestrator.commit_verification(ctx)
        if ctx.delegation is not None and error is None and agent not in self.cancel_requested:
            step = self.orchestrator.delegate(ctx, ctx.delegation)
        self._ack(entry, "handled")
        record = self.table.get(agent)
        if running.cancel:
            if error is not None:
                self._fail(agent, "handler_error", f"on_cancel raised {type(error).__name__}")
            elif not isinstance(step, Step) or step.sends or step.links:
                self._fail(agent, "invalid_message", "on_cancel returns a Step without sends or links")
            else:
                code = self.cancel_codes.pop(agent, "cancelled")
                if self.worker_port is not None and getattr(self.actors[agent], "supervised", False):
                    self.sink.emit("cancel_acknowledged", agent_id=agent, code=code)
                self._transition(agent, ActorState.CANCELLED, failure=code, reason="cancel acknowledged")
                self._on_terminal(agent)
            return
        if self.worker_port is not None and agent in self.cancel_requested:
            self._transition(agent, ActorState.RUNNABLE, reason="worker acknowledged safe boundary")
            return
        if isinstance(error, BudgetDenied):
            self.sink.emit("budget_decision", agent_id=agent, budget=error.budget, used=error.used, limit=error.limit,
                           decision="deny")
            self._fail(agent, "budget_exhausted", f"{error.budget} budget exhausted")
            return
        if error is not None:
            self._fail(agent, "handler_error", f"handler raised {type(error).__name__}")
            return
        used = self.steps_used.get(agent, 0) + 1
        self.steps_used[agent] = used
        if used > record.budget.max_steps:
            self.sink.emit("budget_decision", agent_id=agent, budget="steps", used=used, limit=record.budget.max_steps,
                           decision="deny")
            self._fail(agent, "budget_exhausted", "steps budget exhausted")
            return
        try:
            envelopes = self._validate_step(agent, step, message)
        except (SwitchboardError, MessageError, TypeError, ValueError) as exc:
            rejection = getattr(exc, "code", None)
            code = {"did_not_fit": "did_not_fit", "sandbox_unavailable": "unsupported"}.get(rejection, "invalid_message")
            if self.orchestrator is None and code == "unsupported":
                code = "invalid_message"
            self._fail(agent, code, f"invalid step: {getattr(exc, 'field', None) or type(exc).__name__}")
            return
        sends = self.sends_used.get(agent, 0) + len(envelopes)
        if sends > record.budget.max_sends:
            self.sink.emit("budget_decision", agent_id=agent, budget="sends", used=sends, limit=record.budget.max_sends,
                           decision="deny")
            self._fail(agent, "budget_exhausted", "sends budget exhausted")
            return
        self.sends_used[agent] = sends
        for link in step.links:
            self.sink.emit("child_linked", agent_id=agent, kind=link.kind, path=link.path, sha256=link.sha256,
                           bytes=link.bytes, manifest_sha256=link.manifest_sha256)
        self.send_timeouts[agent] = step.send_timeout_s if step.send_timeout_s is not None else self.spec.send_timeout_s
        self.outbox[agent] = deque(envelopes)
        if self._drain(agent):
            self._apply_then(agent, step.deferred())
        else:
            self.deferred[agent] = step.deferred()

    def _emit_worker_budget(self, agent: str, decision: Mapping[str, Any]) -> None:
        self.sink.emit("budget_decision", agent_id=agent, budget=decision["resource"],
                       used=decision["used"], limit=decision["limit"], decision=decision["decision"],
                       clock=decision["clock"])

    def _commit_worker(self, ctx: ActorContext) -> None:
        report = ctx.worker_report
        result = report.result.as_dict()
        late = ctx.agent_id in self.cancel_requested
        for decision in report.budget_decisions:
            self._emit_worker_budget(ctx.agent_id, decision)
        record = dict(**ctx.worker_attempt, path=report.directory, status=result["status"],
                      receipt_sha256=report.receipt_sha256, child_manifest_sha256=report.child_manifest_sha256,
                      child_journal_sha256=report.child_journal_sha256, result_sha256=report.result.sha256,
                      effects=report.effects.value, late=late)
        self.sink.emit("worker_finished", **record)
        self.worker_reports.append(record)
        if result["status"] != "completed":
            self.sink.emit("worker_failed", **ctx.worker_attempt, code=result["error_code"])
        if late and result["status"] == "unknown_effects":
            self.cancel_codes[ctx.agent_id] = "unknown_effects"
            self.outcome = TeamOutcome.UNKNOWN_EFFECTS.value
            self.reason = "cancelled worker has possible effects"

    def _validate_step(self, agent: str, step: Any, message: MessageEnvelope) -> list[tuple[MessageEnvelope, int]]:
        if not isinstance(step, Step):
            raise SwitchboardError("a handler returns a Step", field="step")
        if step.then not in THEN:
            raise SwitchboardError(f"then must be one of {THEN}", field="then")
        for other in step.waiting_on:
            check_agent_id(other, field="waiting_on")
            if other not in self.table or other == agent:
                raise SwitchboardError("waiting_on names other registered agents", field="waiting_on")
        if step.then == "wait" and not step.waiting_on:
            raise SwitchboardError("a wait names the agents it waits on", field="waiting_on")
        if step.then == "fail" and step.failure not in FAILURE_CODES:
            raise SwitchboardError("a failing step names a known failure code", field="failure")
        if step.reason is not None:
            check_text(step.reason, "reason")
            if find_secrets(step.reason):
                raise SwitchboardError("secret-like value in a step reason", field="reason")
        if step.send_timeout_s is not None and not 0 < float(step.send_timeout_s) <= 86400:
            raise SwitchboardError("send_timeout_s is a positive number of seconds", field="send_timeout_s")
        children = set(self.table.children(agent))
        record = self.table.get(agent)
        envelopes = []
        for out in step.sends:
            if not isinstance(out, Outgoing):
                raise SwitchboardError("sends are Outgoing values", field="sends")
            check_agent_id(out.recipient, field="recipient")
            if out.recipient not in self.table or out.recipient == agent:
                raise SwitchboardError("a send goes to another registered agent", field="recipient")
            kind = MessageKind(out.kind)
            if kind not in AGENT_SEND_KINDS:
                raise SwitchboardError(f"an agent may not send {kind.value}", field="kind")
            if (kind is MessageKind.BRIEF and self.worker_port is not None
                    and getattr(self.actors[out.recipient], "supervised", False)):
                if out.recipient not in children:
                    raise SwitchboardError("a delegation goes to one of the sender's children", field="recipient")
                target = self.table.get(out.recipient)
                self.worker_port.authorize_outgoing(self.sink, agent, target.agent_id, target.role,
                                                    target.attempt, out.payload)
            if self.orchestrator is not None and kind is MessageKind.RESULT:
                self.orchestrator.authorize_result(agent, out.recipient, out.payload)
            if kind is MessageKind.CANCEL and out.recipient not in children:
                raise SwitchboardError("an agent cancels only its own children", field="recipient")
            if not isinstance(out.retries, int) or isinstance(out.retries, bool) or not 0 <= out.retries <= MAX_RETRIES:
                raise SwitchboardError(f"retries is in [0, {MAX_RETRIES}]", field="retries")
            envelope = build_message(self.team_id, agent, out.recipient, kind, out.payload,
                                     sender_seq=self.sender_seq.get(agent, 0) + len(envelopes),
                                     attempt=record.attempt, correlation_id=out.correlation_id,
                                     causation_id=message.message_id, parent_message_id=message.message_id,
                                     ledger_version=(self.orchestrator.ledger.snapshot().version
                                                     if self.orchestrator is not None and kind is MessageKind.BRIEF
                                                     else message.ledger_version if self.worker_port is not None else 0),
                                     trust=Trust.UNTRUSTED, payload_limit=self.spec.payload_limit,
                                     trace_context=self.trace_context(agent, message) if self.trace_context else None)
            envelopes.append((envelope, out.retries))
        for link in step.links:
            if not isinstance(link, ChildLink):
                raise SwitchboardError("links are ChildLink values", field="links")
        self.sender_seq[agent] = self.sender_seq.get(agent, 0) + len(envelopes)
        return envelopes

    def _apply_then(self, agent: str, then: Mapping[str, Any]) -> None:
        """Apply a step's continuation once its sends are accepted (from running, or from a resumed send block)."""
        record = self.table.get(agent)
        has_mail = self.post.mailboxes[agent].head() is not None
        action = then["then"]
        if action == "fail":
            self._fail(agent, then["failure"], then["reason"])
            return
        if action == "complete":
            open_children = self.table.nonterminal_children(agent)
            if not open_children:
                self._transition(agent, ActorState.COMPLETED, reason=then["reason"] or "complete")
                self._on_terminal(agent)
                return
            if has_mail:
                self._transition(agent, ActorState.RUNNABLE, reason="message")
                return
            self._transition(agent, ActorState.WAITING, blocked_on=BlockedOn("children", tuple(open_children)),
                             reason="awaiting child terminal acknowledgements")
            return
        if has_mail:
            self._transition(agent, ActorState.RUNNABLE, reason="message")
            return
        if action == "wait":
            self._transition(agent, ActorState.WAITING, blocked_on=BlockedOn("dependency", tuple(then["waiting_on"])),
                             reason=then["reason"] or "waiting on agents")
        else:
            if record.state is ActorState.WAITING and record.blocked_on is None:
                return
            self._transition(agent, ActorState.WAITING, reason="idle")

    def _fail(self, agent: str, code: str, reason: str | None) -> None:
        record = self.table.get(agent)
        self._report(agent, code, reason)
        for envelope, _ in self.outbox.pop(agent, deque()):
            self._report(agent, "cancelled", "a held send was cancelled with its failed sender", envelope.message_id)
        self.post.unblock(agent)
        self.deferred.pop(agent, None)
        self.deadlines.pop(agent, None)
        if record.state is ActorState.CANCELLING:
            self.cancel_codes.pop(agent, None)
        self._transition(agent, ActorState.FAILED, failure=code, reason=reason)
        self._on_terminal(agent)

    def _on_terminal(self, agent: str) -> None:
        """Discard the terminal agent's queued messages explicitly, release senders blocked on it, cancel its
        children if it did not complete, report a failure to its parent, and complete a waiting parent."""
        record = self.table.get(agent)
        self.cancel_requested.discard(agent)
        for entry in self.post.mailboxes[agent].drain():
            self._report(agent, "discarded_terminal", f"{agent} is {record.state.value}", entry.envelope.message_id)
            self._ack(entry, "discarded_terminal")
        for lane in (Lane.CONTROL, Lane.ORDINARY):
            for sender in list(self.post.waiting_senders(agent, lane)):
                outbox = self.outbox.get(sender)
                envelope = outbox.popleft()[0] if outbox else None
                if envelope is not None:
                    self._report(sender, "recipient_terminal", f"{agent} is terminal", envelope.message_id)
                if not self.table.get(sender).terminal:
                    self._resume(sender, envelope.message_id if envelope else None, lane, "recipient_terminal")
        if record.state is not ActorState.COMPLETED:
            for child in self.table.nonterminal_children(agent):
                self._cancel(child, "cancelled", f"parent {agent} is {record.state.value}")
        parent = record.parent_id
        if parent is not None and not self.table.get(parent).terminal:
            if record.state is ActorState.FAILED:
                report = build_message(self.team_id, agent, parent, MessageKind.FAILURE,
                                       {"agent_id": agent, "code": record.terminal_failure, "reason": None},
                                       sender_seq=self._next_seq(agent), trust=Trust.TRUSTED)
                self._kernel_send(report)
            parent_record = self.table.get(parent)
            if (parent_record.state is ActorState.WAITING and parent_record.blocked_on is not None
                    and parent_record.blocked_on.kind == "children" and not self.table.nonterminal_children(parent)
                    and not any(env.recipient == parent for env in self.control_pending)):
                self._transition(parent, ActorState.COMPLETED, reason="children acknowledged terminal states")
                self._on_terminal(parent)
        if parent is None:
            if self.outcome is None:
                if record.state is ActorState.COMPLETED:
                    self.outcome = TeamOutcome.SUCCESS.value
                else:
                    self.outcome = outcome_for_code(record.terminal_failure).value
                    self.reason = self.reason or f"root {record.state.value}: {record.terminal_failure}"
            if record.state is not ActorState.COMPLETED:
                self._cancel_all(f"root {record.state.value}")

    def _timeout(self, decision: Decision) -> None:
        agent = decision.agent_id
        record = self.table.get(agent) if agent in self.table else None
        if record is None or record.blocked_on is None or record.blocked_on.kind != "mailbox":
            raise KernelError(f"{agent} has no blocked send to time out", field="agent_id")
        self._decision("timeout", agent, record.blocked_on.message_id, record.blocked_on.lane, "send_deadline")
        self._report(agent, "timeout", "a blocked send passed its deadline", record.blocked_on.message_id)
        outbox = self.outbox.get(agent)
        if outbox:
            outbox.popleft()
        self._fail(agent, "timeout", "send deadline")

    def _cancel_team(self, reason: str) -> None:
        if self.team_cancelled:
            raise KernelError("the team is already cancelled", field="action")
        self.team_cancelled = True
        self._decision("cancel_team", None, None, None, reason)
        if self.outcome is None:
            self.outcome = TeamOutcome.TIMEOUT.value if reason == "timeout" else TeamOutcome.CANCELLED.value
            self.reason = reason
        code = "timeout" if reason == "timeout" else "cancelled"
        if reason == "timeout" and self.worker_port is None:
            # Legacy scripted handlers have no worker cancellation boundary.
            for agent in sorted(self.running, key=lambda name: self.running[name].order):
                running = self.running.pop(agent)
                running.future.cancel()
                self._ack(running.entry, "cancelled")
                self._fail(agent, "timeout", "team deadline")
        self._cancel_all(reason, default=code)

    def _checkpoint(self) -> None:
        if self.running or self.checkpoints is None:
            raise KernelError("a checkpoint needs a safe point and a checkpoint writer", field="checkpoint")
        self._decision("checkpoint", None, None, None, "safe_point")
        snapshot = self.snapshot()
        sha256, path = self.checkpoints.write(self.checkpoint_index, snapshot)
        self.sink.emit("checkpoint", checkpoint_index=self.checkpoint_index, checkpoint_sha256=sha256,
                       journal_prefix_sha256=snapshot["journal_prefix_sha256"], journal_seq=snapshot["journal_seq"],
                       step=self.step, path=path)
        self.checkpoint_index += 1
        self.since_checkpoint = 0

    # Derived endings

    def _check_deadlock(self, agent: str) -> None:
        witness = find_cycle(self.table, start=agent)
        if witness is None or any(self.dispatchable(member) for member in witness.agents):
            return
        self._declare_deadlock(witness)

    def _declare_deadlock(self, witness: CycleWitness) -> None:
        if self.outcome is not None:
            return
        self.outcome = TeamOutcome.DEADLOCK.value
        self.reason = "wait_cycle"
        self.witness = witness.as_dict()
        self._decision("deadlock", witness.agents[0], None, None, "wait_cycle", self.witness)
        for member, edge in zip(witness.agents, witness.edges):
            self._report(member, "deadlock", f"waits on {edge.target} ({edge.kind})", edge.message_id)
        self._cancel_all("deadlock", {member: "deadlock" for member in witness.agents})

    def _stall(self) -> None:
        waiting = [record.agent_id for record in self.table if record.state is ActorState.WAITING]
        witness = {"kind": "stall", "waiting": waiting, **graph_record(self.table)}
        self._decision("stall", waiting[0] if waiting else None, None, None, "quiescent_without_completion", witness)
        if self.outcome is None:
            self.outcome = TeamOutcome.FAILURE.value
            self.reason = "stalled"
            self.witness = witness
        for agent in waiting:
            self._report(agent, "stalled", "quiescent and waiting without a cycle")
        self._cancel_all("stalled", {agent: "stalled" for agent in waiting})
        if not any(self.dispatchable(agent) for agent in self.table.order) and not self._all_done():
            raise KernelError("a stalled team could not deliver its cancellations", field="stall")

    def _finish(self) -> None:
        root = self.table.get(self.table.root_id)
        if self.outcome is None:
            self.outcome = TeamOutcome.SUCCESS.value if root.state is ActorState.COMPLETED \
                else outcome_for_code(root.terminal_failure).value
        self._decision("finish", root.agent_id, None, None, self.outcome)
        if self.orchestrator is not None:
            self.orchestrator.finish(self.outcome)
        self.sink.emit("run_finished", run_id=self.run_id, outcome=self.outcome, reason=self.reason,
                       root=root.state.value, states=self.table.counts(), messages=self._message_stats(),
                       witness=self.witness)
        self.finished = True
        self.sink.sync()

    def _message_stats(self) -> dict[str, Any]:
        stats = self.post.stats()
        return {"accepted": stats["accepted"], "acks": stats["acks"], "handled": self.handled,
                "discarded": self.discarded, "duplicates": stats["duplicates"], "conflicts": stats["conflicts"],
                "overtakes": stats["overtakes"], "aged": stats["aged"], "block_events": stats["block_events"],
                "pending": stats["pending"], "peak_pending": stats["peak_pending"],
                "max_queue_messages": stats["max_queue_messages"], "max_queue_bytes": stats["max_queue_bytes"],
                "max_control_messages": stats["max_control_messages"]}

    # Telemetry for the runtime's resource sampler

    def snapshot_counts(self) -> dict[str, Any]:
        depth = self.post.depth()
        return {"actors_running": len(self.running), "actor_queue_messages": depth["queued"],
                "actor_pending_messages": depth["pending"], "actor_blocked_senders": depth["blocked_senders"],
                "actors_waiting": sum(1 for record in self.table if record.state is ActorState.WAITING),
                "actors_terminal": sum(1 for record in self.table if record.state in TERMINAL_STATES)}


def run_kernel(kernel: TeamKernel, *, timeout: float | None = None,
               thread_name: str = "switchboard-kernel") -> TeamRunResult:
    """Run the kernel's event loop to completion in its own thread (safe under a notebook's running loop)."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["result"] = asyncio.run(kernel.run())
        except BaseException as exc:  # handed to the caller
            box["error"] = exc

    thread = threading.Thread(target=target, name=thread_name, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        kernel.request_cancel("timeout")
        thread.join(30)
        raise TimeoutError("the team did not finish within the caller's deadline")
    if "error" in box:
        raise box["error"]
    return box["result"]


__all__ = [
    "Actor",
    "ActorContext",
    "ActorRegistry",
    "BudgetDenied",
    "ChildLink",
    "Decision",
    "KernelError",
    "LivePolicy",
    "ModelCall",
    "ModelPort",
    "ModelReply",
    "Outgoing",
    "Step",
    "TeamKernel",
    "TeamRunResult",
    "run_kernel",
]
