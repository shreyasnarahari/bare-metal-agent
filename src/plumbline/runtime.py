"""``PlumblineRuntime``: one Waypoint runtime per autotune candidate or scored phase, one admission path for every call.

It composes exactly one ``WaypointRuntime`` (the Tidemark ``Scheduler``: one
model-slot pool, one shared spawn-context CPU process pool, bounded I/O
threads, the resource sampler, and Drive mirrors), whose ``leased`` admission
path is instrumented here so that *every* model call in the phase, whichever
component makes it, is admitted, slot-leased, and counted in one place:

- **Purposes.** Agent, planner, solver, node-agent, and monitor calls keep
  their Waypoint purposes and lease agent slots; compactor and judge keep their
  kinds. User-simulator calls (``purpose="user_simulator"``) lease a
  ``Purpose.AGENT`` slot and are counted under their own Plumbline counter; no
  legacy enum value is added, and no call is unleased. Part 3's post-commit
  self-reported confidence calls (``purpose="confidence"``) likewise lease an
  agent slot under their own counter and cap. A user call made while
  the same owner holds a generation lease is refused (``LeaseOrderError``): the
  agent's lease ends before its user is asked, so no episode holds a slot while
  waiting for its own user.
- **Capacity.** Per-purpose concurrency limits (Waypoint purposes and
  ``user_simulator``) may cap a purpose; each is at most ``SlotPool.usable``,
  and physical capacity is always the slot pool's.
- **Starvation evidence.** Every admission is ticketed in arrival order. A call
  granted while an earlier arrival is still waiting counts as an overtake;
  waits are recorded per purpose, and a wait longer than ``aging_s`` counts as
  an aged call. The slot pool already serves waiters by priority then arrival;
  these counters prove it in the records.
- **Pools.** CPU work goes to the one shared process pool (``REQUIRED`` by
  default; ``PREFETCH`` for look-ahead), I/O to the bounded threads. Nested
  pools and per-episode pools are refused by the existing ``NestedPoolError``.
- **RAM-bounded prefetch.** ``Prefetcher`` prepares upcoming episodes' fresh
  environments on the I/O pool at ``PREFETCH`` priority, capped by item depth
  and by actual prepared bytes; an item larger than the byte ceiling is never
  held and is prepared inline when its episode runs (it runs alone). A ready
  worker never waits for a prefetch: an unfinished one is discarded.
- **Embeddings.** Part 2 runs no embedding evaluator (``embedding: None`` in
  the record); one added later is CPU-resident, batched, shared, and capped by
  ``waypoint.runtime.cpu_thread_caps``.

``record()`` is the runtime identity the frozen shape and experiment manifest
pin; ``stats()``/``snapshot()`` feed the sampler and phase summaries.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from typing import Any

from tidemark.scheduler import PREFETCH, REQUIRED, SchedulerPlan, SlotLease
from waypoint.runtime import (
    DEFAULT_PREPARED_BYTES,
    MIB,
    MODEL_CALL_CAP_CODE,
    ModelCallCap,
    WaypointRuntime,
    scheduler_record,
)
from waypoint.types import Purpose

USER_SIMULATOR = "user_simulator"
CONFIDENCE = "confidence"  # part 3: one post-commit self-reported confidence call per episode (agent slot)
PLUMBLINE_PURPOSES = (USER_SIMULATOR, CONFIDENCE)
DEFAULT_AGING_S = 60.0


class LeaseOrderError(RuntimeError):
    """A user-simulator call was made while the same owner still held a generation lease."""


def purpose_name(purpose: Any) -> str:
    """A purpose's counter name; ``user_simulator`` and ``confidence`` are Plumbline's, every other must be a Waypoint
    ``Purpose``."""
    value = getattr(purpose, "value", purpose)
    if value in PLUMBLINE_PURPOSES:
        return str(value)
    return Purpose(value).value


def lease_purpose(purpose: Any) -> Purpose:
    """The Waypoint purpose whose slot kind a call leases (Plumbline's purposes lease an agent slot)."""
    return Purpose.AGENT if purpose_name(purpose) in PLUMBLINE_PURPOSES else Purpose(getattr(purpose, "value", purpose))


class _AdmittedRuntime(WaypointRuntime):
    """The phase's ``WaypointRuntime``; its one admission path also serves Plumbline purposes and counts arrivals."""

    def __init__(self, plan: SchedulerPlan, *, admission: _Admission, **options: Any) -> None:
        self._admission = admission
        super().__init__(plan, **options)

    @contextmanager
    def leased(self, owner: str, purpose: Any = Purpose.AGENT, **options: Any) -> Iterator[SlotLease]:
        name = purpose_name(purpose)
        with self._admission.admit(owner, name) as ticket:
            with super().leased(owner, lease_purpose(name), **options) as lease:
                self._admission.granted(ticket, lease)
                try:
                    yield lease
                finally:
                    self._admission.released(ticket)


class _Admission:
    """Arrival tickets, overtakes, aging, per-purpose counters and gates, and the user-after-agent rule."""

    def __init__(self, usable: int, limits: Mapping[str, int], aging_s: float) -> None:
        for name, value in limits.items():
            purpose_name(name)
            if not 1 <= int(value) <= usable:
                raise ValueError(f"purpose limit {name}={value} must be in [1, {usable}] (the usable slots)")
        if aging_s <= 0:
            raise ValueError("aging_s must be positive")
        self.limits = {name: int(value) for name, value in sorted(limits.items())}
        self.aging_s = aging_s
        self._gates = {name: threading.BoundedSemaphore(value) for name, value in self.limits.items()
                       if name in PLUMBLINE_PURPOSES}
        self._lock = threading.Lock()
        self._order = itertools.count(1)
        self._waiting: dict[int, float] = {}
        self._holding: dict[str, int] = {}
        self.calls: dict[str, int] = {}
        self.wait_max: dict[str, float] = {}
        self.wait_total: dict[str, float] = {}
        self.aged = 0
        self.overtakes = 0
        self.max_waiting = 0

    @contextmanager
    def admit(self, owner: str, name: str) -> Iterator[dict[str, Any]]:
        with self._lock:
            if name == USER_SIMULATOR and self._holding.get(owner, 0) > 0:
                raise LeaseOrderError(f"{owner} asked its user while holding a generation lease; end the lease first")
            ticket = {"order": next(self._order), "owner": owner, "purpose": name, "arrived": time.monotonic(),
                      "granted": False}
            self._waiting[ticket["order"]] = ticket["arrived"]
            self.max_waiting = max(self.max_waiting, len(self._waiting))
        gate = self._gates.get(name)
        try:
            if gate is not None:
                gate.acquire()
            try:
                yield ticket
            finally:
                if gate is not None:
                    gate.release()
        finally:
            with self._lock:
                self._waiting.pop(ticket["order"], None)

    def granted(self, ticket: dict[str, Any], lease: SlotLease) -> None:
        with self._lock:
            self._waiting.pop(ticket["order"], None)
            self.overtakes += sum(1 for order in self._waiting if order < ticket["order"])
            waited = time.monotonic() - ticket["arrived"]
            name = ticket["purpose"]
            self.calls[name] = self.calls.get(name, 0) + 1
            self.wait_total[name] = self.wait_total.get(name, 0.0) + waited
            self.wait_max[name] = max(self.wait_max.get(name, 0.0), waited)
            self.aged += waited > self.aging_s
            self._holding[ticket["owner"]] = self._holding.get(ticket["owner"], 0) + 1
            ticket["granted"] = True

    def released(self, ticket: dict[str, Any]) -> None:
        with self._lock:
            if ticket.get("granted"):
                left = self._holding.get(ticket["owner"], 1) - 1
                if left > 0:
                    self._holding[ticket["owner"]] = left
                else:
                    self._holding.pop(ticket["owner"], None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            oldest = min(self._waiting.values(), default=None)
            return {"admission_waiting": len(self._waiting),
                    "admission_oldest_wait_s": round(time.monotonic() - oldest, 3) if oldest is not None else 0.0,
                    "admission_overtakes": self.overtakes, "admission_aged": self.aged}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"calls_by_purpose": dict(sorted(self.calls.items())),
                    "wait_max_s": {key: round(value, 6) for key, value in sorted(self.wait_max.items())},
                    "wait_total_s": {key: round(value, 6) for key, value in sorted(self.wait_total.items())},
                    "overtakes": self.overtakes, "aged_calls": self.aged, "aging_s": self.aging_s,
                    "max_waiting": self.max_waiting, "purpose_limits": dict(self.limits)}


class UserSimulatorClient:
    """A user-simulator model client: every call holds an agent slot lease and counts as ``user_simulator``.

    ``owner`` is the episode's own owner: under ``pinned`` affinity the user call reuses the episode's pinned slot (its
    agent is waiting for the user, and its lease has ended), exactly as a shared compactor or judge call does, so a
    user simulator never pins a slot of its own. The slot is released with the episode (``SlotPool.end_owner``)."""

    def __init__(self, inner: Any, runtime: PlumblineRuntime, owner: str, *, pass_slot: bool = True) -> None:
        self.inner = inner
        self.runtime = runtime
        self.owner = owner
        self.pass_slot = pass_slot

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (), **options: Any) -> Any:
        with self.runtime.leased(self.owner, USER_SIMULATOR) as lease:
            if self.pass_slot:
                options["id_slot"] = lease.slot_id
            return self.inner.complete(messages, tools, **options)


class Prefetcher:
    """Bounded look-ahead preparation (module docstring): item depth and actual prepared bytes are both capped."""

    def __init__(self, submit: Callable[..., Future[Any]], *, depth: int, bytes_limit: int) -> None:
        if depth < 0 or bytes_limit < 1:
            raise ValueError("prefetch depth is non-negative and the byte ceiling positive")
        self.submit = submit
        self.depth = depth
        self.bytes_limit = bytes_limit
        self._lock = threading.Lock()
        self._ready: dict[str, tuple[Any, int]] = {}
        self._inflight: set[str] = set()
        self._discard: set[str] = set()
        self.bytes = 0
        self.peak_bytes = 0
        self.prepared = 0
        self.hits = 0
        self.misses = 0
        self.dropped = 0
        self.oversized = 0

    def offer(self, key: str, prepare: Callable[[], Any], size_of: Callable[[Any], int]) -> bool:
        """Prepare ``key`` ahead (``PREFETCH``) if depth allows; returns whether a preparation was queued."""
        with self._lock:
            if key in self._ready or key in self._inflight or len(self._ready) + len(self._inflight) >= self.depth:
                return False
            self._inflight.add(key)

        def work() -> None:
            try:
                value = prepare()
                size = max(0, int(size_of(value)))
            except Exception:
                with self._lock:
                    self._inflight.discard(key)
                    self._discard.discard(key)
                    self.dropped += 1
                return
            with self._lock:
                self._inflight.discard(key)
                if key in self._discard:
                    self._discard.discard(key)
                    self.dropped += 1
                elif size > self.bytes_limit:
                    self.oversized += 1  # never held; prepared inline (alone) when its episode runs
                elif self.bytes + size > self.bytes_limit:
                    self.dropped += 1
                else:
                    self._ready[key] = (value, size)
                    self.bytes += size
                    self.peak_bytes = max(self.peak_bytes, self.bytes)
                    self.prepared += 1

        self.submit(work, priority=PREFETCH)
        return True

    def take(self, key: str) -> Any | None:
        """The prepared value (released from the byte account), or ``None``: prepare inline at ``REQUIRED``."""
        with self._lock:
            item = self._ready.pop(key, None)
            if item is None:
                if key in self._inflight:
                    self._discard.add(key)
                self.misses += 1
                return None
            self.bytes -= item[1]
            self.hits += 1
            return item[0]

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"prefetch_ready": len(self._ready), "prefetch_inflight": len(self._inflight),
                    "prefetch_bytes": self.bytes}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"depth": self.depth, "bytes_limit": self.bytes_limit, "peak_bytes": self.peak_bytes,
                    "prepared": self.prepared, "hits": self.hits, "misses": self.misses, "dropped": self.dropped,
                    "oversized": self.oversized}


class PlumblineRuntime:
    """One phase's runtime around exactly one (instrumented) ``WaypointRuntime`` (module docstring)."""

    def __init__(self, plan: SchedulerPlan, *, purpose_limits: Mapping[str, int] | None = None,
                 aging_s: float = DEFAULT_AGING_S, prefetch_depth: int | None = None, **waypoint_options: Any) -> None:
        limits = {purpose_name(name): int(value) for name, value in (purpose_limits or {}).items()}
        self._admission = _Admission(plan.usable_slots, limits, aging_s)
        waypoint_limits = {name: value for name, value in limits.items() if name not in PLUMBLINE_PURPOSES}
        self.waypoint = _AdmittedRuntime(plan, admission=self._admission, purpose_limits=waypoint_limits,
                                         **waypoint_options)
        self.plan = plan
        self.prefetcher = Prefetcher(self.waypoint.submit_io, depth=plan.prefetch_depth if prefetch_depth is None
                                     else prefetch_depth, bytes_limit=self.waypoint.prepared_bytes_limit)
        self._counts: dict[str, Callable[[], Mapping[str, Any]]] = {}
        if self.waypoint.sampler is not None:
            self.waypoint.sampler.add_counts("plumbline_runtime", self.snapshot_counts)

    @classmethod
    def from_capacity(cls, plan: Any, **options: Any) -> PlumblineRuntime:
        """A runtime for a ``CapacityPlan`` (its scheduler plan and RAM-derived prepared-byte ceiling)."""
        ram_bytes = max(1, int(plan.ram_ceiling_mib)) * MIB
        options.setdefault("prepared_bytes_limit", max(16 * MIB, min(DEFAULT_PREPARED_BYTES, ram_bytes // 8)))
        return cls(plan.scheduler_plan(), **options)

    # Lifecycle

    def start(self) -> PlumblineRuntime:
        self.waypoint.start()
        return self

    def close(self) -> None:
        self.waypoint.close()

    def __enter__(self) -> PlumblineRuntime:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def set_phase(self, phase: str) -> None:
        self.waypoint.set_phase(phase)

    @property
    def scheduler(self) -> Any:
        return self.waypoint.scheduler

    @property
    def sampler(self) -> Any:
        return self.waypoint.sampler

    @property
    def usable_slots(self) -> int:
        return self.waypoint.scheduler.slots.usable

    # Model calls (one admission path)

    @contextmanager
    def leased(self, owner: str, purpose: Any = Purpose.AGENT, **options: Any) -> Iterator[SlotLease]:
        with self.waypoint.leased(owner, purpose, **options) as lease:
            yield lease

    def client(self, inner: Any, owner: str, *, purpose: Any = Purpose.AGENT, pass_slot: bool = True,
               cap: int | None = None) -> Any:
        """A leased client for any purpose (``user_simulator`` included)."""
        if purpose_name(purpose) == USER_SIMULATOR:
            return UserSimulatorClient(inner, self, owner, pass_slot=pass_slot)
        return self.waypoint.client(inner, owner, purpose=purpose, pass_slot=pass_slot, cap=cap)

    # Pools

    def submit_cpu(self, fn: Callable[..., Any], *args: Any, priority: int = REQUIRED) -> Future[Any]:
        return self.waypoint.submit_cpu(fn, *args, priority=priority)

    def submit_io(self, fn: Callable[..., Any], *args: Any, priority: int = REQUIRED) -> Future[Any]:
        return self.waypoint.submit_io(fn, *args, priority=priority)

    # Telemetry

    def add_counts(self, name: str, counts: Callable[[], Mapping[str, Any]]) -> None:
        """Merge ``counts()`` into every resource sample (queue depth, grading, claims, Drive lag)."""
        self._counts[name] = counts
        if self.waypoint.sampler is not None:
            self.waypoint.sampler.add_counts(name, counts)

    def snapshot_counts(self) -> dict[str, Any]:
        return {**self._admission.snapshot(), **self.prefetcher.snapshot()}

    def snapshot(self) -> dict[str, Any]:
        value = {**self.waypoint.snapshot(), **self.snapshot_counts()}
        for counts in list(self._counts.values()):
            value.update(counts())
        return value

    def stats(self) -> dict[str, Any]:
        stats = self.waypoint.stats()
        admission = self._admission.stats()
        stats["model_calls_by_purpose"] = admission["calls_by_purpose"]
        stats["admission"] = admission
        stats["prefetch"] = self.prefetcher.stats()
        return stats

    def utilization(self, phases: Sequence[str] = ("scored",), *, warmup_s: float = 10.0) -> dict[str, Any] | None:
        return self.waypoint.utilization(phases, warmup_s=warmup_s)

    def record(self, capacity_plan: Any = None) -> dict[str, Any]:
        """The runtime identity a frozen shape and experiment manifest pin (no timings)."""
        base = (scheduler_record(capacity_plan, prepared_bytes_limit=self.waypoint.prepared_bytes_limit)
                if capacity_plan is not None else {**self.plan.as_dict(), "scheduler_sha256": self.plan.sha256(),
                                                   "prepared_bytes_limit": self.waypoint.prepared_bytes_limit})
        return {**base, "purpose_limits": dict(self._admission.limits), "aging_s": self._admission.aging_s,
                "prefetch_depth": self.prefetcher.depth, "node_workers": self.waypoint.node_workers,
                "usable_slots": self.plan.usable_slots, "user_simulator": "agent_slot_lease_after_agent_lease_ends",
                "embedding": None, "model_call_cap_code": MODEL_CALL_CAP_CODE}


__all__ = [
    "CONFIDENCE",
    "DEFAULT_AGING_S",
    "LeaseOrderError",
    "ModelCallCap",
    "PLUMBLINE_PURPOSES",
    "PlumblineRuntime",
    "Prefetcher",
    "USER_SIMULATOR",
    "UserSimulatorClient",
    "lease_purpose",
    "purpose_name",
]
