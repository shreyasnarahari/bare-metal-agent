"""The effect-aware ready-set ``GraphScheduler`` for one committed plan.

It consumes only a committed (or explicitly approved) valid plan; provisional
streamed nodes never reach it. Every node follows one deterministic state
machine::

    BLOCKED -> READY -> RUNNING -> DONE
                              |-> FAILED | DID_NOT_FIT | INFRASTRUCTURE | ESCALATED
    BLOCKED/READY -> SKIPPED        (a dependency ended in anything but DONE)

(``PROVISIONAL`` is the streaming intake's state; a provisional node is never
handed to a scheduler.) No failed node unblocks a dependent. A node becomes
READY only when every dependency is DONE and its executor has prepared it:
refs resolved against immutable DONE outputs, runtime policy decided, inputs
fit. Preparation can also end a node before it runs (a ref that does not
resolve, a DENY, an unanswered ASK, inputs that do not fit, an empty fan-out).

**Dispatch.** Ready instances are kept in arrival order (``ready_seq``, then
instance index), FIFO by default; the critical path is computed for reports,
never used to reorder. An instance is dispatched when the graph is under
``max_parallel``, a worker of the phase-shared ``NodePool`` is free, and its
locks are free:

- the environment gate: reads share it, a write/irreversible node (and a
  writing subtask) holds it exclusively. The in-process store is one shared
  object, so this is what makes each child episode see a stable store and lets
  replay re-run child episodes one after another in their recorded start order;
- the reviewed canonical resource key computed from the real arguments
  (exclusive), acquired in sorted order, journaled as ``resource_acquired`` /
  ``resource_released``;
- per-tool concurrency and rate ceilings from the reviewed contract, shared by
  every graph in the phase (they apply to reads too).

A younger instance may overtake an older one that is waiting on a lock, but at
most ``max_overtakes`` times: after that nothing younger is dispatched until
the old one runs, so no task is overtaken forever. Overtakes and lock waits are
counted. Instances run on the shared pool; their results come back to the
scheduler thread, which alone changes state and writes run-journal events, so
event order never depends on a worker. Cancellation happens only between
instances (a node is never interrupted mid-call): past the wall deadline no new
instance starts and the unfinished nodes end ``SKIPPED`` with
``wall_budget_exhausted``.

``critical_path`` and ``static_critical_path`` are pure: the longest
dependency chain by measured node seconds, and by node count.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from .planir import Plan


class NodeState(str, Enum):
    BLOCKED = "blocked"
    PROVISIONAL = "provisional"
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    DID_NOT_FIT = "did_not_fit"
    INFRASTRUCTURE = "infrastructure"
    ESCALATED = "escalated"
    SKIPPED = "skipped"


TERMINAL_STATES = frozenset({NodeState.DONE, NodeState.FAILED, NodeState.DID_NOT_FIT, NodeState.INFRASTRUCTURE,
                             NodeState.ESCALATED, NodeState.SKIPPED})
NOT_DONE = TERMINAL_STATES - {NodeState.DONE}
# When instances of one node end differently, the node takes the most serious ending (infrastructure first: it says
# nothing about the plan; then an approval stop; then a fit failure; then an ordinary failure).
SEVERITY = (NodeState.INFRASTRUCTURE, NodeState.ESCALATED, NodeState.DID_NOT_FIT, NodeState.FAILED, NodeState.SKIPPED)
SHARED, EXCLUSIVE = "shared", "exclusive"
ENVIRONMENT_GATE = "environment"
DEFAULT_MAX_OVERTAKES = 8


def combine(states: Sequence[NodeState]) -> NodeState:
    """One node's state from its instances' states (all DONE, or the most serious other ending)."""
    for state in SEVERITY:
        if state in states:
            return state
    return NodeState.DONE


@dataclass(frozen=True)
class LockRequest:
    """What one instance holds while it runs: the environment gate mode, exclusive resource keys, and its tool."""

    gate: str | None = SHARED
    resources: tuple[str, ...] = ()
    tool: str | None = None

    def __post_init__(self) -> None:
        if self.gate not in (None, SHARED, EXCLUSIVE):
            raise ValueError("the environment gate is shared, exclusive, or not taken")
        object.__setattr__(self, "resources", tuple(sorted(dict.fromkeys(self.resources))))

    def entries(self) -> list[tuple[str, str]]:
        """``(resource, mode)`` in the deterministic acquisition order."""
        found = [(ENVIRONMENT_GATE, self.gate)] if self.gate is not None else []
        return found + [(resource, EXCLUSIVE) for resource in self.resources]


class ResourceTable:
    """Lock state for one graph's environment. Only the scheduler thread touches it."""

    def __init__(self) -> None:
        self.shared: dict[str, set[str]] = {}
        self.exclusive: dict[str, str] = {}

    def free(self, request: LockRequest) -> bool:
        for resource, mode in request.entries():
            if resource in self.exclusive:
                return False
            if mode == EXCLUSIVE and self.shared.get(resource):
                return False
        return True

    def acquire(self, request: LockRequest, holder: str) -> list[tuple[str, str]]:
        if not self.free(request):
            raise RuntimeError(f"{holder}: locks are not free")
        entries = request.entries()
        for resource, mode in entries:
            if mode == EXCLUSIVE:
                self.exclusive[resource] = holder
            else:
                self.shared.setdefault(resource, set()).add(holder)
        return entries

    def release(self, request: LockRequest, holder: str) -> list[tuple[str, str]]:
        entries = list(reversed(request.entries()))
        for resource, mode in entries:
            if mode == EXCLUSIVE:
                if self.exclusive.get(resource) != holder:
                    raise RuntimeError(f"{holder} does not hold {resource}")
                del self.exclusive[resource]
            else:
                holders = self.shared.get(resource, set())
                holders.discard(holder)
                if not holders:
                    self.shared.pop(resource, None)
        return entries

    def held(self) -> int:
        return len(self.exclusive) + sum(len(holders) for holders in self.shared.values())


class ToolLimits:
    """Per-tool concurrency and rate ceilings shared by every graph in a phase (``None``: unlimited)."""

    def __init__(self, limits: Mapping[str, tuple[int | None, float | None]] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limits = dict(limits or {})
        self.clock = clock
        self._lock = threading.Lock()
        self._active: dict[str, int] = {}
        self._last_start: dict[str, float] = {}

    @classmethod
    def from_contracts(cls, contracts: Mapping[str, Any], **options: Any) -> ToolLimits:
        return cls({name: (contract.max_concurrency, contract.max_calls_per_s) for name, contract in contracts.items()
                    if contract.max_concurrency is not None or contract.max_calls_per_s is not None}, **options)

    def try_acquire(self, tool: str | None) -> float:
        """0.0 when the tool may start now (and it is counted as started), else the seconds to wait."""
        if tool is None or tool not in self.limits:
            return 0.0
        concurrency, rate = self.limits[tool]
        with self._lock:
            if concurrency is not None and self._active.get(tool, 0) >= concurrency:
                return 0.05
            now = self.clock()
            if rate:
                gap = 1.0 / rate
                last = self._last_start.get(tool)
                if last is not None and now - last < gap:
                    return gap - (now - last)
            self._active[tool] = self._active.get(tool, 0) + 1
            self._last_start[tool] = now
            return 0.0

    def release(self, tool: str | None) -> None:
        if tool is None or tool not in self.limits:
            return
        with self._lock:
            self._active[tool] = max(0, self._active.get(tool, 0) - 1)

    def active(self) -> dict[str, int]:
        with self._lock:
            return {tool: count for tool, count in self._active.items() if count}


@dataclass
class WorkItem:
    """One node instance waiting for (or holding) its locks and a worker."""

    node_id: str
    instance_id: str
    index: int | None
    ready_seq: int
    lock: LockRequest
    payload: Any = None
    overtaken: int = 0
    waited_since: float = 0.0

    @property
    def order(self) -> tuple[int, int]:
        return self.ready_seq, -1 if self.index is None else self.index


@dataclass
class Prepared:
    """What preparing a node produced: work items to run, or a terminal state reached without running anything."""

    items: list[WorkItem] = field(default_factory=list)
    terminal: NodeState | None = None
    reason: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class InstanceOutcome:
    """What running one instance produced (built on a worker thread; consumed on the scheduler thread)."""

    instance_id: str
    state: NodeState
    reason: str | None = None
    value: Any = None
    evidence: dict[str, Any] = field(default_factory=dict)
    started: float = 0.0
    finished: float = 0.0


class GraphExecutor(Protocol):
    """What the scheduler needs from one execution (``waypoint.execution.GraphExecution``)."""

    def prepare(self, node_id: str, statuses: Mapping[str, NodeState]) -> Prepared: ...

    def started(self, item: WorkItem, statuses: Mapping[str, NodeState]) -> None: ...

    def run(self, item: WorkItem) -> InstanceOutcome: ...

    def finish(self, node_id: str, outcomes: Sequence[InstanceOutcome], prepared: Prepared) -> NodeState: ...

    def end(self, node_id: str, state: NodeState, reason: str, prepared: Prepared | None) -> None: ...

    def lock_event(self, event: str, item: WorkItem, resource: str, mode: str) -> None: ...

    def ready(self, node_id: str, ready_seq: int, prepared: Prepared) -> None: ...


class NodePool:
    """The bounded node-worker pool one phase shares across every graph (threads; never a process pool).

    ``try_reserve`` claims a worker before work is submitted, so queued work stays in each graph's ready queue
    (bounded by the plan) instead of an unbounded executor queue.
    """

    def __init__(self, workers: int, *, name: str = "waypoint-node") -> None:
        from concurrent.futures import ThreadPoolExecutor

        if workers < 1:
            raise ValueError("a node pool has at least one worker")
        self.workers = workers
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix=name)
        self._lock = threading.Lock()
        self._busy = 0
        self._peak = 0
        self._submitted = 0

    def try_reserve(self) -> bool:
        with self._lock:
            if self._busy >= self.workers:
                return False
            self._busy += 1
            self._peak = max(self._peak, self._busy)
            return True

    def submit(self, fn: Callable[[], Any], done: Callable[[Any, BaseException | None], None]) -> None:
        """Run ``fn`` on a reserved worker; ``done(result, error)`` is called on that worker, then the worker is freed."""
        with self._lock:
            self._submitted += 1

        def work() -> None:
            try:
                result, error = fn(), None
            except BaseException as exc:  # handed to the scheduler thread
                result, error = None, exc
            try:
                done(result, error)
            finally:
                with self._lock:
                    self._busy -= 1

        self._executor.submit(work)

    def unreserve(self) -> None:
        """Give back a reservation that was never submitted (the dispatch failed before the work started)."""
        with self._lock:
            self._busy -= 1

    def busy(self) -> int:
        with self._lock:
            return self._busy

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"workers": self.workers, "busy": self._busy, "peak": self._peak, "submitted": self._submitted}

    def close(self) -> None:
        self._executor.shutdown(wait=True)


@dataclass(frozen=True)
class SchedulerConfig:
    """A graph's scheduling controls; frozen into the run manifest."""

    max_parallel: int = 4
    max_overtakes: int = DEFAULT_MAX_OVERTAKES
    poll_s: float = 0.05
    policy: str = "fifo"

    def __post_init__(self) -> None:
        if self.max_parallel < 1 or self.max_overtakes < 0 or self.poll_s <= 0:
            raise ValueError("max_parallel >= 1, max_overtakes >= 0, poll_s > 0")
        if self.policy != "fifo":
            raise ValueError("part 3 dispatches FIFO; critical-path-first is a later stretch comparison")

    def as_dict(self) -> dict[str, Any]:
        return {"max_parallel": self.max_parallel, "max_overtakes": self.max_overtakes, "policy": self.policy}


@dataclass
class SchedulerReport:
    states: dict[str, NodeState]
    reasons: dict[str, str | None]
    dispatch_order: list[str]
    overtakes: int
    lock_waits: int
    max_running: int
    wall_stopped: bool
    durations: dict[str, float]

    def counts(self) -> dict[str, int]:
        found: dict[str, int] = {}
        for state in self.states.values():
            found[state.value] = found.get(state.value, 0) + 1
        return dict(sorted(found.items()))


class GraphScheduler:
    """Runs one plan's nodes through an executor (module docstring). One instance per execution; ``run`` once."""

    def __init__(self, plan: Plan, executor: GraphExecutor, *, pool: NodePool, config: SchedulerConfig = SchedulerConfig(),
                 limits: ToolLimits | None = None, deadline: float | None = None, done: Sequence[str] = (),
                 counters: Callable[[dict[str, int]], None] | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.plan = plan
        self.executor = executor
        self.pool = pool
        self.config = config
        self.limits = limits or ToolLimits()
        self.deadline = deadline
        self.counters = counters
        self.clock = clock
        self.table = ResourceTable()
        self.states: dict[str, NodeState] = {node.id: NodeState.BLOCKED for node in plan.nodes}
        for node_id in done:
            self.states[node_id] = NodeState.DONE  # reused DONE results from an earlier, interrupted execution
        self.reasons: dict[str, str | None] = {node_id: None for node_id in self.states}
        self.prepared: dict[str, Prepared] = {}
        self.outcomes: dict[str, list[InstanceOutcome]] = {}
        self.pending: dict[str, int] = {}
        self.ready: list[WorkItem] = []
        self.running: dict[str, WorkItem] = {}
        self.dispatch_order: list[str] = []
        self.overtakes = 0
        self.lock_waits = 0
        self.max_running = 0
        self.wall_stopped = False
        self.started_at: dict[str, float] = {}
        self.durations: dict[str, float] = {}
        self._sequence = itertools.count()
        self._completed: list[tuple[WorkItem, InstanceOutcome | None, BaseException | None]] = []
        self._cv = threading.Condition()
        self._ran = False

    # Public

    def run(self) -> SchedulerReport:
        if self._ran:
            raise RuntimeError("a GraphScheduler runs once")
        self._ran = True
        failure: BaseException | None = None
        while True:
            self._collect()
            if failure is None:
                try:
                    self._promote()
                    self._dispatch()
                except BaseException as exc:  # stop dispatching; let running work finish, then raise
                    failure = exc
            self._publish()
            if not self.running and (failure is not None or all(state in TERMINAL_STATES for state in self.states.values())):
                break
            with self._cv:
                if not self._completed:
                    self._cv.wait(self.config.poll_s)
        self._publish(final=True)
        if failure is not None:
            raise failure
        return SchedulerReport(dict(self.states), dict(self.reasons), list(self.dispatch_order), self.overtakes,
                               self.lock_waits, self.max_running, self.wall_stopped, dict(self.durations))

    # The state machine (scheduler thread only)

    def _set(self, node_id: str, state: NodeState, reason: str | None = None) -> None:
        self.states[node_id] = state
        if reason is not None:
            self.reasons[node_id] = reason

    def _promote(self) -> None:
        if self._past_deadline():
            return
        for node in self.plan.nodes:
            if self.states[node.id] is not NodeState.BLOCKED:
                continue
            dependencies = [self.states[dep] for dep in node.deps]
            if any(state in NOT_DONE for state in dependencies):
                self._set(node.id, NodeState.SKIPPED, "dependency_not_done")
                self.executor.end(node.id, NodeState.SKIPPED, "dependency_not_done", None)
                continue
            if not all(state is NodeState.DONE for state in dependencies):
                continue
            prepared = self.executor.prepare(node.id, dict(self.states))
            self.prepared[node.id] = prepared
            if prepared.terminal is not None:
                self._set(node.id, prepared.terminal, prepared.reason)
                self.executor.end(node.id, prepared.terminal, prepared.reason or prepared.terminal.value, prepared)
                continue
            sequence = next(self._sequence)
            now = self.clock()
            for item in prepared.items:
                item.ready_seq, item.waited_since = sequence, now
                self.ready.append(item)
            self.pending[node.id] = len(prepared.items)
            self.outcomes[node.id] = []
            self._set(node.id, NodeState.READY)
            self.executor.ready(node.id, sequence, prepared)

    def _past_deadline(self) -> bool:
        if self.deadline is None or self.clock() < self.deadline:
            return False
        if not self.wall_stopped:
            self.wall_stopped = True
            dropped, self.ready = self.ready, []
            for item in dropped:  # never started: no lock, no worker, no effect
                self.outcomes[item.node_id].append(InstanceOutcome(item.instance_id, NodeState.SKIPPED,
                                                                   "wall_budget_exhausted", evidence={"never_started": True}))
                self.pending[item.node_id] -= 1
            for node_id in sorted({item.node_id for item in dropped}):
                if self.pending[node_id] == 0 and not self._has_running(node_id):
                    outcomes = sorted(self.outcomes[node_id], key=lambda o: o.instance_id)
                    state = self.executor.finish(node_id, outcomes, self.prepared[node_id])
                    self._set(node_id, state, "wall_budget_exhausted")
        for node in self.plan.nodes:
            if self.states[node.id] in (NodeState.BLOCKED, NodeState.READY) and not self._has_running(node.id):
                self._set(node.id, NodeState.SKIPPED, "wall_budget_exhausted")
                self.executor.end(node.id, NodeState.SKIPPED, "wall_budget_exhausted", self.prepared.get(node.id))
        return True

    def _has_running(self, node_id: str) -> bool:
        return any(item.node_id == node_id for item in self.running.values())

    def _dispatch(self) -> None:
        if self.wall_stopped:
            return
        self.ready.sort(key=lambda item: item.order)
        blocked: list[WorkItem] = []
        dispatched: list[WorkItem] = []
        for item in list(self.ready):
            if len(self.running) >= self.config.max_parallel:
                break
            if any(old.overtaken >= self.config.max_overtakes for old in blocked):
                break  # aging: an old instance has been overtaken enough; nothing younger goes first
            if not self.table.free(item.lock) or self.limits.try_acquire(item.lock.tool) > 0.0:
                blocked.append(item)
                continue
            if not self.pool.try_reserve():
                self.limits.release(item.lock.tool)
                break
            for old in blocked:
                old.overtaken += 1
                self.overtakes += 1
            dispatched.append(item)
            self._start(item)
        if blocked and not dispatched:
            self.lock_waits += 1
        for item in dispatched:
            self.ready.remove(item)

    def _start(self, item: WorkItem) -> None:
        """Take the locks, record the start, and hand the instance to its reserved worker. If recording the start
        fails, nothing ran: the locks, the tool slot, and the worker reservation are given back before re-raising."""
        entries = self.table.acquire(item.lock, item.instance_id)
        try:
            for resource, mode in entries:
                self.executor.lock_event("resource_acquired", item, resource, mode)
            statuses = dict(self.states)
            if statuses[item.node_id] is NodeState.READY:
                statuses[item.node_id] = NodeState.RUNNING
            self.executor.started(item, statuses)
        except BaseException:
            self.table.release(item.lock, item.instance_id)
            self.limits.release(item.lock.tool)
            self.pool.unreserve()
            raise
        self.running[item.instance_id] = item
        self.max_running = max(self.max_running, len(self.running))
        self.dispatch_order.append(item.instance_id)
        if self.states[item.node_id] is NodeState.READY:
            self._set(item.node_id, NodeState.RUNNING)
            self.started_at[item.node_id] = self.clock()

        def done(outcome: Any, error: BaseException | None) -> None:
            with self._cv:
                self._completed.append((item, outcome, error))
                self._cv.notify_all()

        self.pool.submit(lambda: self.executor.run(item), done)

    def _collect(self) -> None:
        with self._cv:
            completed, self._completed = self._completed, []
        for item, outcome, error in completed:
            self.running.pop(item.instance_id, None)
            self.limits.release(item.lock.tool)
            for resource, mode in self.table.release(item.lock, item.instance_id):
                self.executor.lock_event("resource_released", item, resource, mode)
            if error is not None or outcome is None:
                outcome = InstanceOutcome(item.instance_id, NodeState.INFRASTRUCTURE,
                                          f"internal_error: {type(error).__name__}" if error else "internal_error")
            self.outcomes[item.node_id].append(outcome)
            self.pending[item.node_id] -= 1
            if self.pending[item.node_id] == 0:
                outcomes = sorted(self.outcomes[item.node_id], key=lambda o: o.instance_id)
                state = self.executor.finish(item.node_id, outcomes, self.prepared[item.node_id])
                started = self.started_at.get(item.node_id)
                if started is not None:
                    self.durations[item.node_id] = max(0.0, self.clock() - started)
                self._set(item.node_id, state, next((o.reason for o in outcomes if o.state is state and o.reason), None))

    def _publish(self, *, final: bool = False) -> None:
        if self.counters is None:
            return
        counts = {"nodes_ready": 0 if final else len(self.ready), "nodes_running": 0 if final else len(self.running),
                  "nodes_blocked": 0 if final else sum(1 for state in self.states.values() if state is NodeState.BLOCKED),
                  "resource_waits": self.lock_waits, "locks_held": self.table.held(), "overtakes": self.overtakes}
        self.counters(counts)


def critical_path(plan: Plan, durations: Mapping[str, float]) -> tuple[float, tuple[str, ...]]:
    """The longest dependency chain by measured node seconds (nodes without a duration count 0)."""
    best: dict[str, tuple[float, tuple[str, ...]]] = {}
    for node in plan.nodes:  # declaration order is a topological order (PlanCheck forbids forward deps)
        own = float(durations.get(node.id, 0.0))
        previous: tuple[float, tuple[str, ...]] = (0.0, ())
        for dep in node.deps:  # ties keep the earlier-declared dependency
            if dep in best and best[dep][0] > previous[0]:
                previous = best[dep]
        best[node.id] = (previous[0] + own, (*previous[1], node.id))
    chosen: tuple[float, tuple[str, ...]] = (0.0, ())
    for value in best.values():  # ties keep the earlier-declared end node
        if value[0] > chosen[0]:
            chosen = value
    return chosen


def static_critical_path(plan: Plan) -> tuple[int, tuple[str, ...]]:
    """The longest dependency chain by node count."""
    length, path = critical_path(plan, {node.id: 1.0 for node in plan.nodes})
    return int(length), path


__all__ = [
    "DEFAULT_MAX_OVERTAKES",
    "ENVIRONMENT_GATE",
    "EXCLUSIVE",
    "GraphExecutor",
    "GraphScheduler",
    "InstanceOutcome",
    "LockRequest",
    "NodePool",
    "NodeState",
    "Prepared",
    "ResourceTable",
    "SHARED",
    "SchedulerConfig",
    "SchedulerReport",
    "TERMINAL_STATES",
    "ToolLimits",
    "WorkItem",
    "combine",
    "critical_path",
    "static_critical_path",
]
