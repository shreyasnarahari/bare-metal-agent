"""``WhetstoneRuntime``: one phase runtime around exactly one ``PlumblineRuntime``, profile capacity, and frozen shapes.

It composes exactly one ``PlumblineRuntime`` (one ``WaypointRuntime``, one Tidemark ``Scheduler``), so every model call
in a phase goes through one admission path and one physical slot pool:

- **Purposes.** Agent, planner, solver, node-agent, monitor, compactor, and judge keep their Waypoint purposes;
  user-simulator and confidence keep Plumbline's. Whetstone adds one logical purpose, ``teacher`` (part 3's local
  rejection sampling), which leases a ``Purpose.AGENT`` slot through the same admission and is counted under its own
  counter. No legacy enum value is added and no model call is unleased.
- **Pools.** CPU work goes to the one shared process pool and I/O to the bounded threads (``submit_cpu``/
  ``submit_io``); nested or per-episode pools are refused by the existing ``NestedPoolError``. Drive copies run on the
  I/O pool (``drive_copy``, size- and SHA-verified), so Drive never blocks a model-ready worker. Prefetch is
  Plumbline's item-depth and actual-byte bounded ``Prefetcher``.
- **Stages.** ``autotune`` runtimes are unscored candidates; a ``scored`` runtime must be built for the frozen plan
  and its ``record()`` must equal the frozen runtime record exactly (``FrozenShapeViolation`` otherwise), so no
  resource setting changes during a paired comparison. ``pinned`` and ``work_conserving`` are separate frozen
  records and separate run ids.

**Capacity.** ``profile_capacity`` sizes one profile at one shape from the detected envelope and the lock's
``ModelSpec`` (actual GGUF bytes, layers, KV heads, head dimension) through Waypoint's ``capacity_decisions`` and
``capacity_gate``; a per-slot context beyond the model's positions or a shape that cannot hold one slot is
``did_not_fit`` with the reasons and the free-resource evidence, never a shortened task. Slots shrink before
context, and every record states ``total_context = per_slot_context * total_slots``. GPU names select only the
starting candidate (Tidemark's table), never an outcome.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plumbline.runtime import PlumblineRuntime
from tidemark.scheduler import REQUIRED, SchedulerPlan, SlotLease
from waypoint.eval.tuning import FrozenShapeViolation
from waypoint.runtime import DEFAULT_PREPARED_BYTES, MIB, REQUIRED_CONTEXT, capacity_decisions, capacity_gate
from waypoint.types import Purpose

TEACHER = "teacher"
WHETSTONE_PURPOSES = (TEACHER,)
MODEL_PURPOSES = ("agent", "planner", "solver", "node_agent", "monitor", "compactor", "judge", "user_simulator",
                  "confidence", TEACHER)
STAGES = ("control", "autotune", "scored", "report")
RUNTIME_RECORD_VERSION = 1


def purpose_value(purpose: Any) -> str:
    return str(getattr(purpose, "value", purpose))


class TeacherClient:
    """A teacher model client: each call holds an agent slot lease of the phase's one admission path."""

    def __init__(self, inner: Any, runtime: WhetstoneRuntime, owner: str, *, pass_slot: bool = True) -> None:
        self.inner, self.runtime, self.owner, self.pass_slot = inner, runtime, owner, pass_slot

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (), **options: Any) -> Any:
        with self.runtime.leased(self.owner, TEACHER) as lease:
            if self.pass_slot:
                options["id_slot"] = lease.slot_id
            return self.inner.complete(messages, tools, **options)


class WhetstoneRuntime:
    """One phase's runtime around exactly one ``PlumblineRuntime`` (module docstring)."""

    def __init__(self, plan: SchedulerPlan, *, stage: str = "control", capacity_plan: Any = None, frozen: Any = None,
                 **plumbline_options: Any) -> None:
        if stage not in STAGES:
            raise ValueError(f"stage is one of {STAGES}")
        self.plumbline = PlumblineRuntime(plan, **plumbline_options)
        self.stage = stage
        self.capacity_plan = capacity_plan
        self.frozen = frozen
        self._lock = threading.Lock()
        self._calls: dict[str, int] = {}
        if stage == "scored":
            try:
                self.require_frozen(frozen, capacity_plan)
            except BaseException:
                self.plumbline.close()
                raise
        self.plumbline.add_counts("whetstone_runtime", self.snapshot_counts)

    @classmethod
    def from_capacity(cls, plan: Any, *, stage: str = "control", frozen: Any = None, **options: Any) -> WhetstoneRuntime:
        """A runtime for a ``CapacityPlan``: its scheduler plan and RAM-derived prepared-byte ceiling (Plumbline's rule)."""
        ram_bytes = max(1, int(plan.ram_ceiling_mib)) * MIB
        options.setdefault("prepared_bytes_limit", max(16 * MIB, min(DEFAULT_PREPARED_BYTES, ram_bytes // 8)))
        return cls(plan.scheduler_plan(), stage=stage, capacity_plan=plan, frozen=frozen, **options)

    # Frozen shapes

    def require_frozen(self, frozen: Any, capacity_plan: Any) -> None:
        """A scored runtime runs only the frozen plan with exactly the frozen runtime record."""
        if frozen is None or capacity_plan is None:
            raise FrozenShapeViolation("a scored runtime needs the frozen record and the plan the server is running")
        try:
            frozen.require(capacity_plan)
        except Exception as exc:
            raise FrozenShapeViolation(f"the scored plan is not the frozen plan: {exc}") from None
        if self.record(capacity_plan) != dict(frozen.runtime):
            from .manifest import first_difference

            field = first_difference(dict(frozen.runtime), self.record(capacity_plan))
            raise FrozenShapeViolation(f"the scored runtime differs from the frozen runtime record at {field}; never "
                                       "change a resource setting during scoring")

    # Lifecycle

    def start(self) -> WhetstoneRuntime:
        self.plumbline.start()
        return self

    def close(self) -> None:
        self.plumbline.close()

    def __enter__(self) -> WhetstoneRuntime:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def set_phase(self, phase: str) -> None:
        self.plumbline.set_phase(phase)

    # The Plumbline runtime interface (so every Plumbline runner accepts this runtime)

    @property
    def plan(self) -> SchedulerPlan:
        return self.plumbline.plan

    @property
    def waypoint(self) -> Any:
        return self.plumbline.waypoint

    @property
    def scheduler(self) -> Any:
        return self.plumbline.scheduler

    @property
    def sampler(self) -> Any:
        return self.plumbline.sampler

    @property
    def prefetcher(self) -> Any:
        return self.plumbline.prefetcher

    @property
    def usable_slots(self) -> int:
        return self.plumbline.usable_slots

    def add_counts(self, name: str, counts: Callable[[], Mapping[str, Any]]) -> None:
        self.plumbline.add_counts(name, counts)

    def submit_cpu(self, fn: Callable[..., Any], *args: Any, priority: int = REQUIRED) -> Future[Any]:
        return self.plumbline.submit_cpu(fn, *args, priority=priority)

    def submit_io(self, fn: Callable[..., Any], *args: Any, priority: int = REQUIRED) -> Future[Any]:
        return self.plumbline.submit_io(fn, *args, priority=priority)

    def drive_copy(self, source: str | Path, destination: str | Path) -> Future[Any]:
        """A verified copy (temp, fsync, rename, size and SHA-256) on the I/O pool; never on the model-ready path."""
        from plumbline.runner import copy_verified

        return self.plumbline.submit_io(copy_verified, Path(source), Path(destination))

    def utilization(self, phases: Sequence[str] = ("scored",), *, warmup_s: float = 10.0) -> dict[str, Any] | None:
        return self.plumbline.utilization(phases, warmup_s=warmup_s)

    # Model calls (one admission path)

    @contextmanager
    def leased(self, owner: str, purpose: Any = Purpose.AGENT, **options: Any) -> Iterator[SlotLease]:
        name = purpose_value(purpose)
        if name in WHETSTONE_PURPOSES:
            with self.plumbline.leased(owner, Purpose.AGENT, **options) as lease:
                with self._lock:
                    self._calls[name] = self._calls.get(name, 0) + 1
                yield lease
            return
        if name not in MODEL_PURPOSES:
            raise ValueError(f"model purpose {name!r} is not declared; every model call is leased under a known purpose")
        with self.plumbline.leased(owner, purpose, **options) as lease:
            yield lease

    def end_owner(self, owner: str) -> None:
        """An episode, teacher candidate, or paraphrase finished: free its pinned slot (``SlotPool.end_owner``)."""
        self.plumbline.scheduler.slots.end_owner(owner)

    def client(self, inner: Any, owner: str, *, purpose: Any = Purpose.AGENT, pass_slot: bool = True,
               cap: int | None = None) -> Any:
        if purpose_value(purpose) == TEACHER:
            return TeacherClient(inner, self, owner, pass_slot=pass_slot)
        return self.plumbline.client(inner, owner, purpose=purpose, pass_slot=pass_slot, cap=cap)

    # Telemetry and identity

    def snapshot_counts(self) -> dict[str, Any]:
        with self._lock:
            return {f"whetstone_{name}_calls": count for name, count in sorted(self._calls.items())}

    def snapshot(self) -> dict[str, Any]:
        return self.plumbline.snapshot()

    def stats(self) -> dict[str, Any]:
        stats = self.plumbline.stats()
        with self._lock:
            stats["whetstone_calls_by_purpose"] = dict(sorted(self._calls.items()))
        stats["stage"] = self.stage
        return stats

    def record(self, capacity_plan: Any = None) -> dict[str, Any]:
        """The runtime identity a frozen shape and the manifests pin (no timings, no stage)."""
        base = self.plumbline.record(capacity_plan if capacity_plan is not None else self.capacity_plan)
        return {**base, "whetstone_runtime": RUNTIME_RECORD_VERSION,
                "whetstone_purposes": {TEACHER: "agent_slot_lease_via_plumbline_admission"}}


# Capacity


@dataclass(frozen=True)
class ProfileCapacity:
    """One profile at one shape: the gate, the plan (if any), and the evidence."""

    profile: str
    shape: str
    fits: bool
    plan: Any
    reason: str | None
    evidence: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        plan = self.plan
        return {"profile": self.profile, "shape": self.shape, "status": "fits" if self.fits else "did_not_fit",
                "reason": self.reason, "evidence": dict(self.evidence),
                "per_slot_context": plan.per_slot_context if plan is not None else REQUIRED_CONTEXT[self.shape],
                "total_slots": plan.total_slots if plan is not None else 0,
                "total_context": plan.total_context if plan is not None else 0,
                "total_context_rule": "total_context = per_slot_context * total_slots",
                "plan_sha256": plan.sha256() if plan is not None else None}


def profile_capacity(envelope: Any, lock: Any, profile_key: str, *, shape: str, help_text: str,
                     affinity: str = "pinned", budget: Any = None, gguf_bytes: int | None = None) -> ProfileCapacity:
    """Size ``profile_key`` at ``shape`` (module docstring); never lowers the per-slot context to fit."""
    if shape not in REQUIRED_CONTEXT:
        raise ValueError(f"shape is one of {sorted(REQUIRED_CONTEXT)}")
    spec = lock.model_spec(profile_key, gguf_bytes=gguf_bytes)
    required = REQUIRED_CONTEXT[shape]
    envelope_record = envelope.as_dict() if hasattr(envelope, "as_dict") else None
    positions = lock.max_positions(profile_key)
    if required > positions:
        return ProfileCapacity(profile_key, shape, False, None, "did_not_fit", {
            "reason": f"{required}-token slots exceed the model's {positions} positions", "model_spec": spec.__dict__,
            "envelope": envelope_record})
    decisions = capacity_decisions(envelope, spec, shape=shape, help_text=help_text, affinity=affinity, budget=budget)
    gate, plan = capacity_gate(decisions, shape=shape, envelope=envelope)
    if plan is not None and plan.total_context != plan.per_slot_context * plan.total_slots:
        raise ValueError("total_context must equal per_slot_context * total_slots")
    evidence = {**gate.evidence, "model_spec": dict(spec.__dict__)}
    return ProfileCapacity(profile_key, shape, gate.fits, plan, gate.reason, evidence)


def capacity_matrix(envelope: Any, lock: Any, *, profiles: Sequence[str], shapes: Sequence[str] = ("wide", "tall"),
                    help_text: str, affinity: str = "pinned", budget: Any = None,
                    gguf_bytes: Mapping[str, int] | None = None) -> dict[str, dict[str, ProfileCapacity]]:
    """Every declared profile at every shape (student and teacher at wide and tall); did-not-fit cells included."""
    return {key: {shape: profile_capacity(envelope, lock, key, shape=shape, help_text=help_text, affinity=affinity,
                                          budget=budget, gguf_bytes=(gguf_bytes or {}).get(key))
                  for shape in shapes} for key in profiles}


def capacity_summary(matrix: Mapping[str, Mapping[str, ProfileCapacity]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, shapes in matrix.items():
        out[key] = {}
        for shape, item in shapes.items():
            value = item.as_dict()
            if value["status"] == "fits" and value["total_context"] != value["per_slot_context"] * value["total_slots"]:
                raise ValueError("total_context must equal per_slot_context * total_slots")
            out[key][shape] = {name: value[name] for name in ("status", "reason", "per_slot_context", "total_slots",
                                                              "total_context", "plan_sha256")}
    return out


__all__ = [
    "FrozenShapeViolation",
    "MODEL_PURPOSES",
    "ProfileCapacity",
    "STAGES",
    "TEACHER",
    "TeacherClient",
    "WHETSTONE_PURPOSES",
    "WhetstoneRuntime",
    "capacity_matrix",
    "capacity_summary",
    "profile_capacity",
]
