"""The shared Waypoint runtime: one per scored or unscored phase.

``WaypointRuntime`` owns the existing Tidemark ``Scheduler`` (model-slot pool,
the one shared spawn-context CPU process pool, bounded I/O threads), an
optional ``ResourceSampler``, a bounded preparation gate, background Drive
mirrors, and Waypoint's queue counters. It creates no process pool per task or
episode, and refuses to be built (or to submit CPU work) inside a pool worker,
so pools never nest.

- **Every model call is slot-leased.** ``client(inner, owner, purpose)`` wraps
  any model client so each upstream generation holds a ``SlotPool`` lease for
  its whole duration. New Waypoint purposes (planner, solver, node agent,
  monitor) lease ``kind="agent"`` slots; compactor and judge keep their kinds.
  The purpose is counted per owner and recorded by the run journal. Episode
  workers may outnumber slots, but never issue an unleased completion.
- **Model-call caps across all purposes.** An owner past its cap gets a
  ``fatal_error`` turn (``model_call_cap``) instead of another request, so the
  episode ends cleanly and its journal still replays. ``leased(owner,
  purpose)`` is the one admission path (cap, optional per-purpose concurrency
  limit, slot lease); ``purpose_limits`` (for example ``{"planner": 1}``, the
  frozen planner concurrency) bounds how many calls of one purpose hold slots at
  once and is off unless set.
- **RAM-bounded preparation.** ``run_units`` prepares upcoming units on one
  background thread under both an item-depth and an actual prepared-byte
  ceiling; bytes are released only when the unit's work returns. An item larger
  than the byte ceiling runs alone (``oversized="alone"``) or is refused
  (``"refuse"``); it never bypasses the limit alongside other prepared work.
- **Required before prefetch.** CPU and I/O submissions default to
  ``REQUIRED``; prefetch work uses ``PREFETCH`` and waits for queue room. FIFO
  within a priority; no busy loops and no fabricated work.
- **Drive off the critical path.** ``mirror`` copies a local file to Drive on
  the I/O pool at ``PREFETCH`` priority; pending copies and the oldest wait
  (``drive_lag_s``) are sampled. Required local reads never wait on Drive.

- **One node pool per phase (part 3).** ``node_pool`` is a single bounded
  thread pool every graph in the phase shares (its size is frozen with the
  scheduler shape); ``tool_limits`` holds the reviewed per-tool concurrency and
  rate ceilings for every graph. Graph schedulers report their ready, running,
  and dependency-blocked node counts, lock waits, and overtakes through
  ``note_graph``.

``snapshot()`` feeds the sampler: the scheduler's slot/queue counts plus
``prepared_items``, ``prepared_bytes``, ``prepare_waiting``, ``units_ready``,
``nodes_ready``, per-purpose model calls, and mirror counts; ``graph_counts``
(registered with ``ResourceSampler.add_counts``) adds ``nodes_running``,
``nodes_blocked``, ``locks_held``, ``resource_waits``, ``overtakes``,
``node_workers_busy``, and ``active_tools``.
"""

from __future__ import annotations

import multiprocessing
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

from steadyhand.types import ModelTurn, TurnKind
from tidemark.runtime import GpuSampler, ResourceSampler, read_samples, summarize_utilization
from tidemark.scheduler import PREFETCH, REQUIRED, Scheduler, SchedulerPlan, SlotLease, admission_gate
from toolsmith.artifacts import copy_snapshot

from .types import SLOT_KIND_FOR_PURPOSE, Purpose

T = TypeVar("T")
R = TypeVar("R")
MIB = 1024 * 1024
DEFAULT_PREPARED_BYTES = 256 * MIB
MODEL_CALL_CAP_CODE = "model_call_cap"
OVERSIZED_POLICIES = ("alone", "refuse")
_IN_POOL_WORKER = False  # set inside the shared CPU pool's worker processes
_POOL_THREAD = threading.local()  # set on a worker thread when tests swap in a thread executor


class NestedPoolError(RuntimeError):
    """A pool or runtime was requested from inside a pool worker; pools never nest."""


class OversizedItem(RuntimeError):
    """A prepared item exceeds the byte ceiling and the policy refuses it."""


class ModelCallCap(RuntimeError):
    """The owner reached its model-call cap across all purposes; no request was made."""


_RUNTIME_CAP = object()  # leased(): use the runtime's default cap


def in_pool_worker() -> bool:
    return _IN_POOL_WORKER or getattr(_POOL_THREAD, "active", False)


def _run_in_pool(fn: Callable[..., R], args: tuple[Any, ...]) -> R:
    # Runs on a pool worker: mark it so nothing there can build or submit to another pool. A spawned worker
    # process is marked for its lifetime; a worker thread (a test's thread executor) only while it runs.
    global _IN_POOL_WORKER
    if multiprocessing.parent_process() is not None:
        _IN_POOL_WORKER = True
        return fn(*args)
    _POOL_THREAD.active = True
    try:
        return fn(*args)
    finally:
        _POOL_THREAD.active = False


class PurposeLeasedClient:
    """A model client whose every call holds a slot lease for its whole generation, counted by purpose."""

    def __init__(self, inner: Any, runtime: WaypointRuntime, owner: str, *, purpose: Purpose | str = Purpose.AGENT,
                 pass_slot: bool = True, cap: int | None = None) -> None:
        self.inner = inner
        self.runtime = runtime
        self.owner = owner
        self.purpose = Purpose(purpose)
        self.kind = SLOT_KIND_FOR_PURPOSE[self.purpose]
        self.pass_slot = pass_slot
        self.cap = cap
        self.leases: list[SlotLease] = []

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def render_prompt(self, *args: Any, **kwargs: Any) -> str:
        return self.inner.render_prompt(*args, **kwargs)

    def resume_after(self, served: Sequence[Any]) -> None:
        hook = getattr(self.inner, "resume_after", None)
        if hook is not None:
            hook(served)

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: Any = "auto", **options: Any) -> Any:
        try:
            with self.runtime.leased(self.owner, self.purpose, cap=self.cap) as lease:
                self.leases.append(lease)
                if self.pass_slot:
                    options["id_slot"] = lease.slot_id
                return self.inner.complete(messages, tools, tool_choice=tool_choice, **options)
        except ModelCallCap:
            return ModelTurn.failure(
                TurnKind.FATAL_ERROR, MODEL_CALL_CAP_CODE,
                f"the unit reached its cap of {self.cap} model calls across all purposes",
            )


@dataclass
class _Prepared:
    item: Any
    value: Any
    size: int


class WaypointRuntime:
    """Scheduler, sampler, preparation gate, Drive mirrors, and counters for one phase (module docstring)."""

    def __init__(
        self,
        plan: SchedulerPlan,
        *,
        sampler_path: str | Path | None = None,
        sampler_interval: float = 0.5,
        gpu: GpuSampler | None = None,
        pid_groups: Callable[[], Mapping[str, Sequence[int]]] | None = None,
        disk_path: str | Path = "/content",
        cpu_executor: Callable[[], Executor] | None = None,
        prepared_bytes_limit: int = DEFAULT_PREPARED_BYTES,
        oversized: str = "alone",
        model_call_cap: int | None = None,
        phase: str = "setup",
        purpose_limits: Mapping[str, int] | None = None,
        node_workers: int | None = None,
    ) -> None:
        if in_pool_worker():
            raise NestedPoolError("a WaypointRuntime cannot be created inside a pool worker")
        if oversized not in OVERSIZED_POLICIES:
            raise ValueError(f"oversized must be one of {OVERSIZED_POLICIES}")
        if prepared_bytes_limit < 1:
            raise ValueError("prepared_bytes_limit must be positive")
        self.plan = plan
        self.scheduler = Scheduler(plan, cpu_executor=cpu_executor)
        self.prepared_bytes_limit = prepared_bytes_limit
        self.oversized = oversized
        self.model_call_cap = model_call_cap
        limits = {Purpose(name).value: int(value) for name, value in (purpose_limits or {}).items()}
        if any(value < 1 for value in limits.values()):
            raise ValueError("a purpose limit is a positive number of concurrent calls")
        self.purpose_limits = dict(sorted(limits.items()))
        self._purpose_gates = {name: threading.BoundedSemaphore(value) for name, value in self.purpose_limits.items()}
        self._lock = threading.Condition()
        self._calls: dict[str, int] = {}
        self._purposes: dict[str, int] = {purpose.value: 0 for purpose in Purpose}
        self._prepared_items = 0
        self._prepared_bytes = 0
        self._prepared_peak_bytes = 0
        self._prepare_waiting = 0
        self._units_ready = 0
        self._units_running = 0
        self._mirror_pending: dict[int, float] = {}
        self._mirror_order = 0
        self._mirror_errors: list[str] = []
        self._mirror_futures: list[Future[Any]] = []
        self._max_slot_busy = 0
        if node_workers is not None and node_workers < 1:
            raise ValueError("node_workers must be positive")
        self.node_workers = node_workers or plan.workers
        self._node_pool: Any = None
        self._graphs: dict[str, dict[str, int]] = {}
        self._graph_totals = {"resource_waits": 0, "overtakes": 0}
        from .scheduler import ToolLimits
        from .tool_contracts import TOOL_CONTRACTS

        self.tool_limits = ToolLimits.from_contracts(TOOL_CONTRACTS)
        self.sampler = ResourceSampler(
            sampler_path, interval=sampler_interval, snapshot=self.snapshot, gpu=gpu, pid_groups=pid_groups,
            drive_lag=self.drive_lag, disk_path=disk_path,
        ) if sampler_path is not None else None
        if self.sampler is not None:
            self.sampler.set_phase(phase)
            self.sampler.add_counts("waypoint_graphs", self.graph_counts)  # part 3 node/queue counters in every sample

    @classmethod
    def from_capacity(cls, plan: Any, **options: Any) -> WaypointRuntime:
        """A runtime for a ``tidemark.eval.serving.CapacityPlan`` (its scheduler plan and RAM ceiling)."""
        ram_bytes = max(1, int(plan.ram_ceiling_mib)) * MIB
        options.setdefault("prepared_bytes_limit", max(16 * MIB, min(DEFAULT_PREPARED_BYTES, ram_bytes // 8)))
        return cls(plan.scheduler_plan(), **options)

    # Lifecycle

    def start(self) -> WaypointRuntime:
        if self.sampler is not None:
            self.sampler.start()
        return self

    def set_phase(self, phase: str) -> None:
        if self.sampler is not None:
            self.sampler.set_phase(phase)

    def close(self) -> None:
        if self.sampler is not None:
            self.sampler.stop()
        if self._node_pool is not None:
            self._node_pool.close()
        self.scheduler.close()

    # Graph execution (part 3)

    @property
    def node_pool(self) -> Any:
        """The one bounded node-worker pool shared by every graph in this phase (created on first use)."""
        from .scheduler import NodePool

        if in_pool_worker():
            raise NestedPoolError("a node pool cannot be used from inside a pool worker")
        with self._lock:
            if self._node_pool is None:
                self._node_pool = NodePool(self.node_workers)
            return self._node_pool

    def note_graph(self, graph_id: str, counts: Mapping[str, int], *, final: bool = False) -> None:
        """A graph scheduler's current counts (summed over graphs in ``snapshot``); ``final`` drops the graph."""
        with self._lock:
            previous = self._graphs.get(graph_id, {})
            for name in ("resource_waits", "overtakes"):
                self._graph_totals[name] += max(0, int(counts.get(name, 0)) - int(previous.get(name, 0)))
            if final:
                self._graphs.pop(graph_id, None)
            else:
                self._graphs[graph_id] = dict(counts)

    def __enter__(self) -> WaypointRuntime:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # Model calls

    def client(self, inner: Any, owner: str, *, purpose: Purpose | str = Purpose.AGENT, pass_slot: bool = True,
               cap: int | None = None) -> PurposeLeasedClient:
        return PurposeLeasedClient(inner, self, owner, purpose=purpose, pass_slot=pass_slot,
                                   cap=cap if cap is not None else self.model_call_cap)

    def admit_call(self, owner: str, purpose: Purpose, cap: int | None) -> bool:
        with self._lock:
            used = self._calls.get(owner, 0)
            if cap is not None and used >= cap:
                return False
            self._calls[owner] = used + 1
            self._purposes[purpose.value] += 1
            return True

    @contextmanager
    def leased(self, owner: str, purpose: Purpose | str = Purpose.AGENT, *, cap: Any = _RUNTIME_CAP,
               priority: int = 1, boundary: Callable[[], object] | None = None) -> Iterator[SlotLease]:
        """Admit one model call (raising ``ModelCallCap`` past the owner's cap), wait for the purpose's concurrency
        limit if one is set, and hold a slot lease of the purpose's kind for the whole block. ``priority`` is the slot
        pool's waiter priority (0 before the default 1, arrival order within one); callers other than Switchboard's
        lead/verifier admission leave it at the default, so their behavior is unchanged."""
        purpose = Purpose(purpose)
        limit = self.model_call_cap if cap is _RUNTIME_CAP else cap
        if not self.admit_call(owner, purpose, limit):
            raise ModelCallCap(f"{owner} reached its cap of {limit} model calls across all purposes")
        gate = self._purpose_gates.get(purpose.value)
        with admission_gate(gate, boundary):
            options = {"boundary": boundary} if boundary is not None else {}
            with self.scheduler.slots.lease(owner, SLOT_KIND_FOR_PURPOSE[purpose], priority=priority,
                                            **options) as lease:
                self.note_lease(lease)
                yield lease

    def note_lease(self, lease: SlotLease) -> None:
        busy = self.scheduler.slots.snapshot()["slots_busy"]
        with self._lock:
            self._max_slot_busy = max(self._max_slot_busy, busy)

    def calls(self, owner: str) -> int:
        with self._lock:
            return self._calls.get(owner, 0)

    # Pools

    def submit_cpu(self, fn: Callable[..., R], *args: Any, priority: int = REQUIRED) -> Future[R]:
        """Run CPU-heavy work on the one shared process pool (never from inside a pool worker)."""
        if in_pool_worker():
            raise NestedPoolError("CPU work cannot be submitted from inside a pool worker")
        return self.scheduler.submit_cpu(_run_in_pool, fn, args, priority=priority)

    def submit_io(self, fn: Callable[..., R], *args: Any, priority: int = REQUIRED) -> Future[R]:
        return self.scheduler.submit_io(fn, *args, priority=priority)

    # Drive mirrors

    def mirror(self, source: str | Path, destination: str | Path) -> Future[Path]:
        """Copy a local file to Drive in the background (whole lines, atomic). Never blocks a model-ready worker."""
        with self._lock:
            self._mirror_order += 1
            ticket = self._mirror_order
            self._mirror_pending[ticket] = time.monotonic()

        def copy() -> Path:
            try:
                return copy_snapshot(source, destination)
            except OSError as exc:
                with self._lock:
                    self._mirror_errors.append(f"{Path(source).name}: {type(exc).__name__}: {exc}")
                raise
            finally:
                with self._lock:
                    self._mirror_pending.pop(ticket, None)

        future = self.scheduler.submit_io(copy, priority=PREFETCH)
        with self._lock:
            self._mirror_futures.append(future)
        return future

    def mirror_tree(self, source: str | Path, destination: str | Path, *, skip_suffixes: Sequence[str] = (".claim", ".tmp")) -> int:
        """Queue a mirror for every file under ``source`` (claims and temporaries excluded). Returns the count."""
        source, destination = Path(source), Path(destination)
        count = 0
        for path in sorted(source.rglob("*")):
            if path.is_file() and not path.name.endswith(tuple(skip_suffixes)) and not path.name.startswith("."):
                self.mirror(path, destination / path.relative_to(source))
                count += 1
        return count

    def drain_mirrors(self, timeout: float | None = None) -> list[str]:
        """Wait for queued Drive copies; returns the copy errors seen so far."""
        with self._lock:
            futures, self._mirror_futures = list(self._mirror_futures), []
        deadline = None if timeout is None else time.monotonic() + timeout
        for future in futures:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                future.result(timeout=remaining)
            except Exception:  # recorded in _mirror_errors
                continue
        with self._lock:
            return list(self._mirror_errors)

    def drive_lag(self) -> float | None:
        with self._lock:
            if not self._mirror_pending:
                return 0.0
            return round(time.monotonic() - min(self._mirror_pending.values()), 3)

    # Units

    def run_units(
        self,
        units: Iterable[T],
        work: Callable[[T, str, Any], R],
        *,
        key: Callable[[T], str],
        prepare: Callable[[T], Any] | None = None,
        size_of: Callable[[Any], int] | None = None,
    ) -> list[R]:
        """``work(unit, owner, prepared)`` for every unit on ``plan.workers`` workers, results in unit order.

        ``prepare(unit)`` runs ahead on one background thread, at most ``plan.prefetch_depth`` items and
        ``prepared_bytes_limit`` bytes (``size_of(prepared)``) held at once; a unit's bytes are released when its
        work returns. A pinned slot is released when its unit's work returns.
        """
        items = list(units)
        depth = self.plan.prefetch_depth
        ready: deque[_Prepared] = deque()
        stop = threading.Event()
        errors: list[BaseException] = []
        done_preparing = threading.Event()
        measure = size_of or (lambda value: 0)

        def produce() -> None:
            try:
                for item in items:
                    if stop.is_set():
                        return
                    value = prepare(item) if prepare is not None else item
                    size = max(0, int(measure(value)))
                    if size > self.prepared_bytes_limit and self.oversized == "refuse":
                        raise OversizedItem(f"a prepared unit needs {size} bytes; the ceiling is {self.prepared_bytes_limit}")
                    with self._lock:
                        self._prepare_waiting += 1
                        # Depth bounds the units prepared ahead of execution; bytes bound everything held (ready or
                        # running). With nothing held, an item larger than the ceiling is admitted alone.
                        while not stop.is_set() and (self._units_ready >= depth or (
                            self._prepared_items > 0 and self._prepared_bytes + size > self.prepared_bytes_limit
                        )):
                            self._lock.wait(0.5)
                        self._prepare_waiting -= 1
                        if stop.is_set():
                            return
                        self._prepared_items += 1
                        self._prepared_bytes += size
                        self._prepared_peak_bytes = max(self._prepared_peak_bytes, self._prepared_bytes)
                        self._units_ready += 1
                        ready.append(_Prepared(item, value, size))
                        self._lock.notify_all()
            except BaseException as exc:  # handed to the caller
                errors.append(exc)
            finally:
                done_preparing.set()
                with self._lock:
                    self._lock.notify_all()

        def release(prepared: _Prepared) -> None:
            with self._lock:
                self._prepared_items -= 1
                self._prepared_bytes -= prepared.size
                self._lock.notify_all()

        def run(prepared: _Prepared) -> R:
            owner = key(prepared.item)
            with self._lock:
                self._units_running += 1
            try:
                return work(prepared.item, owner, prepared.value)
            finally:
                self.scheduler.slots.end_owner(owner)
                release(prepared)
                with self._lock:
                    self._units_running -= 1

        producer = threading.Thread(target=produce, name="waypoint-prepare", daemon=True)
        producer.start()
        results: list[R] = []
        workers = self.plan.workers
        try:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="waypoint-unit") as pool:
                pending: deque[Future[R]] = deque()
                taken = 0
                while taken < len(items):
                    with self._lock:
                        while not ready and not errors and not (done_preparing.is_set() and not ready):
                            self._lock.wait(0.5)
                        if errors:
                            raise errors[0]
                        if not ready:
                            break
                        prepared = ready.popleft()
                        self._units_ready -= 1
                        self._lock.notify_all()
                    while len(pending) >= workers:
                        results.append(pending.popleft().result())
                    pending.append(pool.submit(run, prepared))
                    taken += 1
                while pending:
                    results.append(pending.popleft().result())
            if errors:
                raise errors[0]
        finally:
            stop.set()
            with self._lock:
                self._lock.notify_all()
            producer.join(timeout=5)
        return results

    # Telemetry

    def snapshot(self) -> dict[str, Any]:
        base = self.scheduler.snapshot()
        with self._lock:
            return {
                **base,
                "prepared_items": self._prepared_items,
                "prepared_bytes": self._prepared_bytes,
                "prepared_bytes_limit": self.prepared_bytes_limit,
                "prepare_waiting": self._prepare_waiting,
                "units_ready": self._units_ready,
                "units_running": self._units_running,
                "nodes_ready": sum(graph.get("nodes_ready", 0) for graph in self._graphs.values()),
                "model_calls": dict(self._purposes),
                "mirror_pending": len(self._mirror_pending),
            }

    def graph_counts(self) -> dict[str, Any]:
        """Part 3 counters merged into every resource sample (``ResourceSampler.add_counts``): running and
        dependency-blocked nodes, lock waits, overtakes, held locks, busy node workers, and active rate-limited tools."""
        with self._lock:
            graphs = list(self._graphs.values())
            totals = dict(self._graph_totals)
        return {
            "nodes_running": sum(graph.get("nodes_running", 0) for graph in graphs),
            "nodes_blocked": sum(graph.get("nodes_blocked", 0) for graph in graphs),
            "locks_held": sum(graph.get("locks_held", 0) for graph in graphs),
            "resource_waits": totals["resource_waits"],
            "overtakes": totals["overtakes"],
            "node_workers_busy": self._node_pool.busy() if self._node_pool is not None else 0,
            "active_tools": sum(self.tool_limits.active().values()),
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            purposes = {key: value for key, value in self._purposes.items() if value}
            return {
                "scheduler": self.plan.as_dict(),
                "slots": self.scheduler.slots.stats(),
                "model_calls_by_purpose": purposes,
                "max_slot_busy": self._max_slot_busy,
                "purpose_limits": dict(self.purpose_limits),
                "node_pool": self._node_pool.stats() if self._node_pool is not None else {"workers": self.node_workers},
                "graph_totals": dict(self._graph_totals),
                "prepared_peak_bytes": self._prepared_peak_bytes,
                "prepared_bytes_limit": self.prepared_bytes_limit,
                "mirror_errors": list(self._mirror_errors),
            }

    def utilization(self, phases: Sequence[str] = ("scored",), *, warmup_s: float = 10.0) -> dict[str, Any] | None:
        """The model-ready/CPU-ready utilization summary of this runtime's samples (``None`` without a sampler)."""
        if self.sampler is None or not self.sampler.path.exists():
            return None
        return utilization_summary(read_samples(self.sampler.path), phases=phases, warmup_s=warmup_s)


def utilization_summary(samples: Sequence[Mapping[str, Any]], *, phases: Sequence[str] = ("scored",),
                        warmup_s: float = 10.0) -> dict[str, Any]:
    """Tidemark's ready-window summary plus Waypoint's queue and Drive-lag evidence for the same samples.

    ``model-ready slot occupancy`` counts only model-ready windows, ``allocated-CPU utilization`` only CPU-ready
    windows, and ``ready-but-idle`` windows are kept. The 95%/85% figures are targets, never outcomes.
    """
    summary = summarize_utilization(samples, warmup_s=warmup_s, phases=phases)
    measured = [s for s in samples if s.get("phase") in phases and float(s.get("t") or 0) >= warmup_s]
    lags = [float(s["drive_lag_s"]) for s in measured if isinstance(s.get("drive_lag_s"), (int, float))]
    prepared = [int(s["prepared_bytes"]) for s in measured if isinstance(s.get("prepared_bytes"), int)]
    summary["waypoint"] = {
        "max_drive_lag_s": max(lags) if lags else None,
        "max_prepared_bytes": max(prepared) if prepared else None,
        "max_units_ready": max((int(s.get("units_ready") or 0) for s in measured), default=None),
        "max_model_waiting": max((int(s.get("model_waiting") or 0) for s in measured), default=None),
        "max_nodes_ready": max((int(s.get("nodes_ready") or 0) for s in measured), default=None),
        "max_nodes_running": max((int(s.get("nodes_running") or 0) for s in measured), default=None),
        "nodes_ready_idle_samples": sum(1 for s in measured if int(s.get("nodes_ready") or 0) > 0
                                        and int(s.get("node_workers_busy") or 0) == 0),
        "targets_are_tuning_targets": True,
    }
    return summary


# Hardware-adaptive serving and capacity

# Per-slot context each shape must hold for the task (never lowered to make a configuration fit).
REQUIRED_CONTEXT = {"wide": 16384, "tall": 32768}


@dataclass(frozen=True)
class CapacityGate:
    """Whether this run's capacity decision holds one slot of the required per-slot context, with its evidence."""

    fits: bool
    reason: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"fits": self.fits, "reason": self.reason, "evidence": dict(self.evidence)}


def model_spec_for(profile_name: str, *, spec: Any = None, gguf_size: int | None = None) -> Any:
    """The KV-sizing ``ModelSpec`` for a profile: Qwen3-8B by default; any other model only with its own explicit spec."""
    from tidemark.eval.serving import QWEN3_8B

    if profile_name == "qwen3" and spec is None:
        base = QWEN3_8B
    elif spec is not None and getattr(spec, "profile", None) == profile_name:
        base = spec
    else:
        raise ValueError(
            f"profile {profile_name!r} needs an explicit profile, a ModelSpec read from its own model configuration, and "
            "new fitting, tokenizer, and protocol probes; it is never a silent substitute for Qwen3-8B"
        )
    return base.with_gguf_size(gguf_size) if gguf_size else base


def capability_record(help_text: str, *, build: str | None, slots_endpoint: bool | None = None,
                      id_slot: bool | None = None) -> dict[str, Any]:
    """Documented llama.cpp flags (``--help``) and the measured ``/slots`` and ``id_slot`` probes."""
    from tidemark.eval.live import parse_server_help
    from tidemark.runtime import LlamaCapabilities

    capabilities = LlamaCapabilities.from_help(help_text, build=build).with_probe(slots_endpoint=slots_endpoint, id_slot=id_slot)
    return {"build": build, "flash_attn": capabilities.flash_attn, "kv_cache_types": list(capabilities.kv_cache_types),
            "slot_save": capabilities.slot_save, "slots_endpoint": capabilities.slots_endpoint,
            "id_slot": capabilities.id_slot, "documented": parse_server_help(help_text)}


def capacity_decisions(envelope: Any, model: Any, *, shape: str, help_text: str, affinity: str = "pinned",
                       budget: Any = None, per_slot_context: int | None = None) -> list[Any]:
    """One estimate per KV/flash rung the build documents (did-not-fit decisions included), shared compactor policy."""
    from steadyhand.eval.serving import kv_ladder
    from tidemark.eval.serving import plan_capacity
    from tidemark.runtime import ResourceBudget

    if shape not in REQUIRED_CONTEXT:
        raise ValueError(f"shape must be one of {sorted(REQUIRED_CONTEXT)}")
    from tidemark.eval.serving import CapacityDecision

    budget = budget or ResourceBudget.from_envelope(envelope)
    context = per_slot_context or REQUIRED_CONTEXT[shape]
    try:
        return [plan_capacity(envelope, model, shape=shape, kv_cache=rung["kv_cache"], flash_attn=rung["flash_attn"],
                              compactor="shared", affinity=affinity, budget=budget, per_slot_context=context)
                for rung in kv_ladder(help_text)]
    except LookupError as exc:  # no T4/L4 row borrows this card's VRAM: nothing to start from
        return [CapacityDecision("did_not_fit", None, (str(exc),))]


def capacity_gate(decisions: Sequence[Any], *, shape: str, envelope: Any = None) -> tuple[CapacityGate, Any]:
    """The first decision that holds the shape's per-slot context, or ``did_not_fit`` with every reason recorded."""
    required = REQUIRED_CONTEXT[shape]
    evidence = {"shape": shape, "required_per_slot_context": required,
                "decisions": [decision.as_dict() for decision in decisions],
                "envelope": envelope.as_dict() if envelope is not None else None}
    for decision in decisions:
        plan = decision.plan
        if plan is not None and plan.per_slot_context >= required:
            if plan.total_context != plan.per_slot_context * plan.total_slots:
                raise ValueError("total_context must equal per_slot_context * total_slots")
            return CapacityGate(True, None, {**evidence, "plan": plan.as_dict()}), plan
    return CapacityGate(False, "did_not_fit", evidence), None


def fit_waypoint_server(plan: Any, *, help_text: str, start: Callable[..., Any], query_gpu: Callable[[], Mapping[str, Any]],
                        probe: Callable[[Any], float | None], log: Callable[[str], None] = print) -> tuple[Any, Any, CapacityGate]:
    """Start ``plan`` with the existing ``fit_capacity`` (KV/flash ladder down from its rung, one slot fewer per OOM at
    the same per-slot context). Returns ``(fitted, fitted_plan, gate)``; nothing fitting is ``did_not_fit``, never a
    smaller context."""
    from tidemark.eval.serving import fit_capacity

    try:
        fitted, fitted_plan = fit_capacity(plan, help_text=help_text, start=start, query_gpu=query_gpu, probe=probe, log=log)
    except RuntimeError as exc:
        return None, None, CapacityGate(False, "did_not_fit", {"plan": plan.as_dict(), "error": str(exc)[:2000]})
    if fitted_plan.per_slot_context != plan.per_slot_context:
        raise ValueError("fitting changed the per-slot context")
    if fitted_plan.total_context != fitted_plan.per_slot_context * fitted_plan.total_slots:
        raise ValueError("total_context must equal per_slot_context * total_slots")
    return fitted, fitted_plan, CapacityGate(True, None, {"plan": fitted_plan.as_dict(), "attempts": fitted.attempts,
                                                          "decode_tps": fitted.decode_tps})


def serving_record(plan: Any, *, cache_prompt: str = "server_default", generation_path: str = "non_streaming") -> dict[str, Any]:
    """The serving fields a run manifest freezes (``total_context = per_slot_context * total_slots``)."""
    return {"per_slot_context": plan.per_slot_context, "total_slots": plan.total_slots, "total_context": plan.total_context,
            "agent_slots": plan.agent_slots, "compactor_slots": plan.compactor_slots, "kv_cache": plan.kv_cache,
            "flash_attn": plan.flash_attn, "batch_size": plan.batch_size, "ubatch_size": plan.ubatch_size,
            "llama_threads": plan.llama_threads, "cache_prompt": cache_prompt, "generation_path": generation_path,
            "plan_sha256": plan.sha256()}


def scheduler_record(plan: Any, *, prepared_bytes_limit: int | None = None) -> dict[str, Any]:
    """The complete scheduler/CPU/I/O/prefetch configuration a run manifest freezes."""
    scheduler = plan.scheduler_plan()
    return {**scheduler.as_dict(), "scheduler_sha256": scheduler.sha256(), "embedding_workers": plan.embedding_workers,
            "embedding_threads": plan.embedding_threads, "ram_ceiling_mib": plan.ram_ceiling_mib,
            "disk_ceiling_mib": plan.disk_ceiling_mib, "prepared_bytes_limit": prepared_bytes_limit}


def cpu_thread_caps(threads: int) -> dict[str, str]:
    """Environment caps for Torch/tokenizer/BLAS threads in a CPU-resident evaluator process (set before import)."""
    value = str(max(1, int(threads)))
    caps = {name: value for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS")}
    caps["TOKENIZERS_PARALLELISM"] = "false"
    return caps


__all__ = [
    "CapacityGate",
    "DEFAULT_PREPARED_BYTES",
    "REQUIRED_CONTEXT",
    "capacity_decisions",
    "capacity_gate",
    "capability_record",
    "fit_waypoint_server",
    "model_spec_for",
    "scheduler_record",
    "serving_record",
    "MODEL_CALL_CAP_CODE",
    "ModelCallCap",
    "NestedPoolError",
    "OVERSIZED_POLICIES",
    "OversizedItem",
    "PurposeLeasedClient",
    "WaypointRuntime",
    "cpu_thread_caps",
    "in_pool_worker",
    "utilization_summary",
]
