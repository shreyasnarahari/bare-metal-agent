"""``SwitchboardRuntime``: one phase runtime around exactly one ``PlumblineRuntime``, and the live model port.

It composes exactly one ``PlumblineRuntime`` (which composes one
``WaypointRuntime`` and Tidemark ``Scheduler``), so every model call in the
phase goes through one admission path and one physical slot pool. Logical roles
are counters, never new Waypoint ``Purpose`` values:

=====================================================  ==================  ==========================================
Logical call                                           Physical lease      Scheduling
=====================================================  ==================  ==========================================
lead, worker, single-context role, router, vote        agent slot          ``Purpose.AGENT``; ids stay in Switchboard
verifier, semantic judge                               judge slot          ``Purpose.JUDGE``
compactor (a scoped context that needs one)            compactor slot      Tidemark's existing policy
=====================================================  ==================  ==========================================

- **Priority with arrival aging.** Lead and verifier calls ask the slot pool
  for priority 0 (ordinary calls 1; arrival order within a priority). While any
  ordinary call has waited longer than ``aging_s``, a new priority call is
  demoted to arrival order, so ordinary calls cannot starve; demotions are
  counted. Overtakes, waits, and aged calls are also counted by Plumbline's
  admission.
- **Control slot.** ``control_slot="shared"`` (default) lets every role use
  every agent slot. ``"reserved"`` is a separately measured configuration that
  caps concurrent ordinary agent-slot calls at ``agent_slots - 1`` so one slot
  is always available to lead/verifier work; it is an admission limit like
  Plumbline's purpose limits, never a second semaphore, and it is chosen only
  by the unscored autotune, never claimed as useful concurrency by default.
- **Bounded executors.** ``episode_executor`` is the phase's bounded thread pool
  (``plan.workers`` threads) for blocking actor work and model calls; actors
  prepare and run tools without a slot and lease one only for a generation,
  holding it for the whole request. CPU work goes to the one shared process
  pool and I/O to the bounded threads (Plumbline's ``submit_cpu``/``submit_io``);
  pools never nest (``NestedPoolError``).
- **Telemetry.** ``attach(kernel)`` merges the kernel's actor queue counts into
  every resource sample next to slot, CPU, I/O, prefetch, and Drive-lag counts.

``LiveModelPort`` makes each model call on the episode executor under one slot
lease of the role's kind (passing ``id_slot``), records the reply in
``model_calls.jsonl`` before the handler can commit, and serves an already
recorded reply instead of calling again (exact resume). Under ``pinned``
affinity the agent's pin ends after each call: part 1 actors are long-lived and
outnumber slots, so lifetime pins would idle slots; per-episode pinning comes
with the worker episodes of later parts.
"""

from __future__ import annotations

import asyncio
import itertools
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

from plumbline.runtime import DEFAULT_AGING_S, PlumblineRuntime
from tidemark.scheduler import REQUIRED, SchedulerPlan, SlotLease, admission_gate
from toolsmith.evaluation.models import canonical_hash
from waypoint.runtime import (
    DEFAULT_PREPARED_BYTES,
    MIB,
    CapacityGate,
    capacity_decisions,
    capacity_gate,
    in_pool_worker,
    serving_record,
)
from waypoint.types import SLOT_KIND_FOR_PURPOSE, Purpose

from .kernel import ModelCall, ModelReply, TeamKernel
from .types import Role

ROLE_PURPOSE: dict[Role, Purpose] = {
    Role.LEAD: Purpose.AGENT, Role.WORKER: Purpose.AGENT, Role.SINGLE: Purpose.AGENT, Role.ROUTER: Purpose.AGENT,
    Role.VOTE: Purpose.AGENT, Role.VERIFIER: Purpose.JUDGE, Role.JUDGE: Purpose.JUDGE,
    Role.COMPACTOR: Purpose.COMPACTOR,
}
PRIORITY_ROLES = frozenset({Role.LEAD, Role.VERIFIER})
CONTROL_SLOT_POLICIES = ("shared", "reserved")


def role_purpose(role: Role | str) -> Purpose:
    return ROLE_PURPOSE[Role(role)]


class _RoleAdmission:
    """Per-role counters, priority grants, and the aging rule (module docstring)."""

    def __init__(self, aging_s: float) -> None:
        self.aging_s = aging_s
        self._lock = threading.Lock()
        self._order = itertools.count(1)
        self._ordinary_waiting: dict[int, float] = {}
        self.calls: dict[str, int] = {}
        self.wait_total: dict[str, float] = {}
        self.wait_max: dict[str, float] = {}
        self.priority_grants = 0
        self.demotions = 0
        self.max_waiting = 0
        self._waiting = 0

    def arrive(self, role: Role, wants_priority: bool) -> tuple[int, int, float]:
        now = time.monotonic()
        with self._lock:
            order = next(self._order)
            priority = 1
            if wants_priority:
                if any(now - arrived > self.aging_s for arrived in self._ordinary_waiting.values()):
                    self.demotions += 1
                else:
                    priority = 0
            else:
                self._ordinary_waiting[order] = now
            self._waiting += 1
            self.max_waiting = max(self.max_waiting, self._waiting)
            return order, priority, now

    def granted(self, role: Role, order: int, priority: int, arrived: float) -> float:
        waited = time.monotonic() - arrived
        with self._lock:
            self._ordinary_waiting.pop(order, None)
            self._waiting -= 1
            self.calls[role.value] = self.calls.get(role.value, 0) + 1
            self.wait_total[role.value] = self.wait_total.get(role.value, 0.0) + waited
            self.wait_max[role.value] = max(self.wait_max.get(role.value, 0.0), waited)
            self.priority_grants += priority == 0
        return waited

    def abandoned(self, order: int) -> None:
        with self._lock:
            self._ordinary_waiting.pop(order, None)
            self._waiting = max(0, self._waiting - 1)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"role_waiting": self._waiting, "role_priority_grants": self.priority_grants,
                    "role_demotions": self.demotions}

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"calls_by_role": dict(sorted(self.calls.items())),
                    "wait_max_s": {key: round(value, 6) for key, value in sorted(self.wait_max.items())},
                    "wait_total_s": {key: round(value, 6) for key, value in sorted(self.wait_total.items())},
                    "priority_grants": self.priority_grants, "aging_demotions": self.demotions,
                    "aging_s": self.aging_s, "max_waiting": self.max_waiting}


class SwitchboardRuntime:
    """One phase's runtime around exactly one ``PlumblineRuntime`` (module docstring)."""

    def __init__(self, plan: SchedulerPlan, *, aging_s: float = DEFAULT_AGING_S, control_slot: str = "shared",
                 priority_roles: Sequence[Role | str] = tuple(PRIORITY_ROLES), **plumbline_options: Any) -> None:
        if control_slot not in CONTROL_SLOT_POLICIES:
            raise ValueError(f"control_slot must be one of {CONTROL_SLOT_POLICIES}")
        if control_slot == "reserved" and plan.agent_slots < 2:
            raise ValueError("a reserved control slot needs at least two agent slots (one stays ordinary)")
        self.plumbline = PlumblineRuntime(plan, aging_s=aging_s, **plumbline_options)
        self.plan = plan
        self.control_slot = control_slot
        self.priority_roles = frozenset(Role(role) for role in priority_roles)
        self._roles = _RoleAdmission(aging_s)
        self._ordinary_gate = threading.BoundedSemaphore(plan.agent_slots - 1) if control_slot == "reserved" else None
        self._executor: ThreadPoolExecutor | None = None
        self._control_executor: ThreadPoolExecutor | None = None
        self._executor_lock = threading.Lock()
        self._kernels: dict[str, Callable[[], Mapping[str, Any]]] = {}
        self._closed = False
        if self.plumbline.sampler is not None:
            self.plumbline.add_counts("switchboard", self.snapshot_counts)

    @classmethod
    def from_capacity(cls, plan: Any, **options: Any) -> SwitchboardRuntime:
        """A runtime for a ``CapacityPlan`` (its scheduler plan and RAM-derived prepared-byte ceiling)."""
        ram_bytes = max(1, int(plan.ram_ceiling_mib)) * MIB
        options.setdefault("prepared_bytes_limit", max(16 * MIB, min(DEFAULT_PREPARED_BYTES, ram_bytes // 8)))
        return cls(plan.scheduler_plan(), **options)

    # Lifecycle

    def start(self) -> SwitchboardRuntime:
        self.plumbline.start()
        return self

    def close(self) -> None:
        self._closed = True
        with self._executor_lock:
            executor, self._executor = self._executor, None
            control, self._control_executor = self._control_executor, None
        if executor is not None:
            executor.shutdown(wait=True)
        if control is not None:
            control.shutdown(wait=True)
        self.plumbline.close()

    def __enter__(self) -> SwitchboardRuntime:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def set_phase(self, phase: str) -> None:
        self.plumbline.set_phase(phase)

    @property
    def scheduler(self) -> Any:
        return self.plumbline.scheduler

    @property
    def sampler(self) -> Any:
        return self.plumbline.sampler

    @property
    def episode_executor(self) -> ThreadPoolExecutor:
        """The phase's one bounded executor for blocking actor work and model calls (created on first use)."""
        if in_pool_worker():
            from waypoint.runtime import NestedPoolError

            raise NestedPoolError("the episode executor cannot be used from inside a pool worker")
        with self._executor_lock:
            if self._closed:
                raise RuntimeError("the runtime is closed")
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=self.plan.workers,
                                                    thread_name_prefix="switchboard-episode")
            return self._executor

    @property
    def control_executor(self) -> ThreadPoolExecutor:
        """Let control calls reach the shared slot queue while leaf episodes occupy their threads."""
        with self._executor_lock:
            if self._closed:
                raise RuntimeError("the runtime is closed")
            if self._control_executor is None:
                self._control_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="switchboard-control")
            return self._control_executor

    # Model calls (one admission path)

    @contextmanager
    def leased(self, owner: str, role: Role | str, *,
               boundary: Callable[[], object] | None = None) -> Iterator[SlotLease]:
        """Admit one model call for a logical role and hold a slot of its purpose's kind for the whole block."""
        role = Role(role)
        purpose = ROLE_PURPOSE[role]
        wants_priority = role in self.priority_roles
        order, priority, arrived = self._roles.arrive(role, wants_priority)
        gate = self._ordinary_gate if (self._ordinary_gate is not None and not wants_priority
                                       and purpose is Purpose.AGENT) else None
        granted = False
        try:
            options = {"boundary": boundary} if boundary is not None else {}
            with admission_gate(gate, boundary), self.plumbline.leased(owner, purpose, priority=priority,
                                                                       **options) as lease:
                self._roles.granted(role, order, priority, arrived)
                granted = True
                lease.priority = priority  # type: ignore[attr-defined]
                yield lease
        finally:
            if not granted:
                self._roles.abandoned(order)

    def end_owner(self, owner: str) -> None:
        self.plumbline.scheduler.slots.end_owner(owner)

    # Pools

    def submit_cpu(self, fn: Callable[..., Any], *args: Any, priority: int = REQUIRED) -> Future[Any]:
        return self.plumbline.submit_cpu(fn, *args, priority=priority)

    def submit_io(self, fn: Callable[..., Any], *args: Any, priority: int = REQUIRED) -> Future[Any]:
        return self.plumbline.submit_io(fn, *args, priority=priority)

    def run_units(self, units: Sequence[Any], work: Callable[[Any, str, Any], Any], *, key: Callable[[Any], str],
                  prepare: Callable[[Any], Any] | None = None, size_of: Callable[[Any], int] | None = None) -> list[Any]:
        """Waypoint's bounded unit runner (``plan.workers`` workers, depth- and byte-bounded preparation)."""
        return self.plumbline.waypoint.run_units(units, work, key=key, prepare=prepare, size_of=size_of)

    # Telemetry

    def attach(self, kernel: TeamKernel) -> None:
        """Merge a running kernel's actor queue counts into resource samples (removed when the team finishes)."""
        team = kernel.team_id

        def counts() -> Mapping[str, Any]:
            try:
                return kernel.snapshot_counts() if not kernel.finished else {}
            except RuntimeError:  # the kernel thread mutated a dict mid-read; the next sample catches up
                return {}

        self._kernels[team] = counts

    def snapshot_counts(self) -> dict[str, Any]:
        totals: dict[str, int] = {}
        for counts in list(self._kernels.values()):
            for key, value in counts().items():
                totals[key] = totals.get(key, 0) + int(value)
        executor = self._executor
        busy = len(getattr(executor, "_threads", ())) if executor is not None else 0
        return {**self._roles.snapshot(), **totals, "episode_threads": busy}

    def snapshot(self) -> dict[str, Any]:
        return {**self.plumbline.snapshot(), **self.snapshot_counts()}

    def stats(self) -> dict[str, Any]:
        stats = self.plumbline.stats()
        stats["switchboard"] = {**self._roles.stats(), "control_slot": self.control_slot,
                                "priority_roles": sorted(role.value for role in self.priority_roles),
                                "episode_executor_workers": self.plan.workers}
        return stats

    def utilization(self, phases: Sequence[str] = ("scored",), *, warmup_s: float = 10.0) -> dict[str, Any] | None:
        return self.plumbline.utilization(phases, warmup_s=warmup_s)

    def record(self, capacity_plan: Any = None) -> dict[str, Any]:
        """The runtime identity a frozen shape and team manifest pin (no timings)."""
        return {**self.plumbline.record(capacity_plan),
                "switchboard": {"roles": {role.value: purpose.value for role, purpose in ROLE_PURPOSE.items()},
                                "priority_roles": sorted(role.value for role in self.priority_roles),
                                "aging_s": self._roles.aging_s, "control_slot": self.control_slot,
                                "episode_executor_workers": self.plan.workers,
                                "pinned_scope": "per_call_in_part_1"}}


def reply_from_turn(turn: Any) -> ModelReply:
    """What an actor sees of a Steadyhand ``ModelTurn`` (content and usage; never reasoning)."""
    kind = getattr(getattr(turn, "kind", None), "value", getattr(turn, "kind", "text"))
    return ModelReply(str(kind), getattr(turn, "content", None), int(getattr(turn, "prompt_tokens", 0) or 0),
                      int(getattr(turn, "completion_tokens", 0) or 0), getattr(turn, "error_code", None))


class LiveModelPort:
    """Slot-leased live model calls with recorded replies (module docstring). ``client_for(agent_id, role)`` returns
    a Steadyhand ``ModelClient`` (the existing ``SteadyhandClient`` live; a scripted client on CPU)."""

    def __init__(self, runtime: SwitchboardRuntime, client_for: Callable[[str, str], Any], log: Any, *,
                 pass_slot: bool = True) -> None:
        self.runtime = runtime
        self.client_for = client_for
        self.log = log
        self.pass_slot = pass_slot
        self.calls = 0
        self.served_from_record = 0
        self.supervised_runner: Any = None
        self.cancel_events: Mapping[str, threading.Event] = {}

    async def complete(self, *, team_id: str, agent_id: str, role: str, call_index: int, occurrence: int,
                       request: Mapping[str, Any], request_sha256: str) -> tuple[ModelReply, ModelCall]:
        from .replay import call_record

        recorded = self.log.get(agent_id, request_sha256, occurrence)
        purpose = role_purpose(role)
        if recorded is not None:  # a resumed handler: the call already completed and is never made again
            self.served_from_record += 1
            return ModelReply.from_dict(recorded["reply"]), ModelCall(
                call_index, recorded["role"], recorded["purpose"], recorded["slot_kind"], request_sha256,
                recorded["response_sha256"], recorded["status"], {}, tuple(recorded.get("budget_decisions", ())))
        loop = asyncio.get_running_loop()
        if self.supervised_runner is not None:
            reply, call = await loop.run_in_executor(
                self.runtime.control_executor if self.supervised_runner.team_artifacts is not None
                else self.runtime.episode_executor, self._supervised_call, agent_id, role, purpose, call_index, occurrence,
                request, request_sha256)
        else:
            reply, call = await loop.run_in_executor(
                self.runtime.episode_executor, self._call, team_id, agent_id, role, purpose, call_index, request,
                request_sha256)
        self.log.append(call_record(agent_id=agent_id, call=call, occurrence=occurrence, reply=reply))
        self.calls += 1
        return reply, call

    def _supervised_call(self, agent: str, role: str, purpose: Purpose, call_index: int, occurrence: int,
                         request: Mapping[str, Any], request_sha256: str) -> tuple[ModelReply, ModelCall]:
        turn, timings, decisions = self.supervised_runner.control_turn(
            self.client_for(agent, role), agent, role, occurrence, request, request_sha256, self.cancel_events[agent],
        )
        reply = reply_from_turn(turn)
        return reply, ModelCall(
            call_index, role, purpose.value, SLOT_KIND_FOR_PURPOSE[purpose] if timings else "none", request_sha256,
            canonical_hash(reply.as_dict()), "error" if reply.kind == "fatal_error" else "ok", timings, decisions,
        )

    def _call(self, team_id: str, agent_id: str, role: str, purpose: Purpose, call_index: int,
              request: Mapping[str, Any], request_sha256: str) -> tuple[ModelReply, ModelCall]:
        owner = f"{team_id}:{agent_id}"
        client = self.client_for(agent_id, role)
        status = "ok"
        with self.runtime.leased(owner, role) as lease:
            started = time.monotonic()
            options = dict(request.get("options") or {})
            if self.pass_slot:
                options["id_slot"] = lease.slot_id
            try:
                reply = reply_from_turn(client.complete(list(request["messages"]), list(request["tools"]), **options))
                if reply.kind == "fatal_error":
                    status = "error"
            except Exception as exc:  # recorded as an error reply, never a silent loss
                reply = ModelReply("fatal_error", None, error_code=type(exc).__name__)
                status = "error"
            held = time.monotonic() - started
        if self.runtime.plan.affinity == "pinned":
            self.runtime.end_owner(owner)
        timings = {"slot_id": lease.slot_id, "wait_s": round(lease.waited_s, 6), "migrated": lease.migrated,
                   "priority": getattr(lease, "priority", 1), "held_s": round(held, 6)}
        return reply, ModelCall(call_index, Role(role).value, purpose.value, SLOT_KIND_FOR_PURPOSE[purpose],
                                request_sha256, canonical_hash(reply.as_dict()), status, timings)


# Capacity (detected resources; slots shrink before context; did_not_fit otherwise)


def team_capacity(envelope: Any, model: Any, *, shape: str, help_text: str, affinity: str = "pinned",
                  budget: Any = None) -> tuple[CapacityGate, Any, list[Any]]:
    """Every KV/flash rung's estimate for ``shape``'s per-slot context and the first that holds one slot of it, or
    ``did_not_fit`` with every reason (Waypoint's ``capacity_decisions``/``capacity_gate``; never a GPU-name
    branch, never a shorter context)."""
    decisions = capacity_decisions(envelope, model, shape=shape, help_text=help_text, affinity=affinity, budget=budget)
    gate, plan = capacity_gate(decisions, shape=shape, envelope=envelope)
    return gate, plan, decisions


def capacity_summary(gate: CapacityGate, plan: Any) -> dict[str, Any]:
    """The evidence a capacity record keeps (``total_context = per_slot_context * total_slots``)."""
    if plan is None:
        return {"status": "did_not_fit", "reason": gate.reason, "evidence": gate.as_dict()["evidence"]}
    record = serving_record(plan)
    if record["total_context"] != record["per_slot_context"] * record["total_slots"]:
        raise ValueError("total_context must equal per_slot_context * total_slots")
    return {"status": "fits", "serving": record, "plan_sha256": plan.sha256(), "agent_slots": plan.agent_slots,
            "episode_workers": plan.episode_workers}


__all__ = [
    "CONTROL_SLOT_POLICIES",
    "LiveModelPort",
    "PRIORITY_ROLES",
    "ROLE_PURPOSE",
    "SwitchboardRuntime",
    "capacity_summary",
    "reply_from_turn",
    "role_purpose",
    "team_capacity",
]
