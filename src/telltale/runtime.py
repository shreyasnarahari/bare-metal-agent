"""``TelltaleRuntime``: one phase runtime around exactly one ``PlumblineRuntime`` (llama.cpp) and an optional
``VllmAdmission`` (vLLM), plus capacity/fit records.

**One admission path.** Every llama.cpp model call in a phase, whatever its purpose, is leased through the one
``PlumblineRuntime`` (one Waypoint runtime, one Tidemark slot pool): agent, planner, solver, node-agent, monitor,
compactor, judge, user-simulator, and confidence keep their existing purposes; Telltale's logical purposes (``guard``,
``verifier``, ``router``, ``other``) lease a ``Purpose.AGENT`` slot through the same admission and are counted under
their own counters, so no model call is unleased and no legacy enum value is added. A vLLM engine is admitted only
through ``VllmAdmission`` at its measured ``max_num_seqs``; its leases carry ``slot_id=None`` and ``vllm_client``
refuses an ``id_slot``, so no fake slot id or cache pinning is ever claimed. Telltale owns no nested pool: CPU work
goes to the shared process pool, I/O to the bounded threads, and Drive copies are verified on the I/O pool, never on
the model-ready path.

**Stages.** ``autotune`` is unscored; a ``scored`` runtime must be built for the frozen plan and its ``record()``
must equal the frozen record exactly (``FrozenShapeViolation`` names the first difference). ``pinned`` and
``work_conserving`` are separate frozen records and separate run ids.

**Capacity.** ``reference_capacity`` sizes the primary Qwen3-8B Q4_K_M reference at a shape from the detected envelope
and the pinned model spec and actual GGUF bytes (Whetstone's lock), through Waypoint's capacity gate: GPU names choose
only the starting candidate, slots shrink before context, a shape that cannot hold one slot is ``did_not_fit`` with
the free-resource evidence, and every record states ``total_context = per_slot_context * total_slots``.
``vllm_capacity_record`` states the vLLM form: ``max_model_len`` is the per-request context, ``max_num_seqs`` bounds
requests, and the KV estimate accounts for ``max_model_len * max_num_seqs``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from plumbline.runtime import PlumblineRuntime
from tidemark.scheduler import REQUIRED, SchedulerPlan, SlotLease
from waypoint.eval.tuning import FrozenShapeViolation
from waypoint.runtime import DEFAULT_PREPARED_BYTES, MIB
from waypoint.types import Purpose

TELLTALE_PURPOSES = ("guard", "verifier", "router", "other")
MODEL_PURPOSES = ("agent", "planner", "solver", "node_agent", "monitor", "compactor", "judge", "user_simulator",
                  "confidence", *TELLTALE_PURPOSES)
STAGES = ("control", "autotune", "scored", "report")
RUNTIME_RECORD_VERSION = 1
TOTAL_CONTEXT_RULE = "total_context = per_slot_context * total_slots"


def purpose_value(purpose: Any) -> str:
    return str(getattr(purpose, "value", purpose))


class VllmLeasedClient:
    """A raw vLLM client whose every request holds a ``VllmAdmission`` lease; ``id_slot`` is refused, never faked."""

    def __init__(self, inner: Any, admission: Any, owner: str, purpose: str,
                 count: Callable[[str], None] | None = None) -> None:
        self.inner, self.admission, self.owner, self.purpose = inner, admission, owner, purpose
        self._count = count

    def complete(self, prompt: str, **settings: Any) -> Any:
        if settings.get("id_slot") is not None:
            raise ValueError("vLLM has no llama.cpp slots; an id_slot is never forwarded")
        with self.admission.leased(self.owner, self.purpose) as lease:
            assert lease.slot_id is None
            if self._count is not None:
                self._count(f"vllm_{self.purpose}")
            return self.inner.complete(prompt, **settings)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class TelltaleRuntime:
    """One phase's runtime (module docstring)."""

    def __init__(self, plan: SchedulerPlan, *, stage: str = "control", capacity_plan: Any = None, frozen: Any = None,
                 vllm: Any = None, **plumbline_options: Any) -> None:
        if stage not in STAGES:
            raise ValueError(f"stage is one of {STAGES}")
        if vllm is not None:
            from whetstone.eval.vllm_broker import VllmAdmission

            if not isinstance(vllm, VllmAdmission):
                raise TypeError("a vLLM engine is admitted only through a VllmAdmission")
        self.plumbline = PlumblineRuntime(plan, **plumbline_options)
        self.stage = stage
        self.capacity_plan = capacity_plan
        self.frozen = frozen
        self.vllm = vllm
        self._lock = threading.Lock()
        self._calls: dict[str, int] = {}
        if stage == "scored":
            try:
                self.require_frozen(frozen, capacity_plan)
            except BaseException:
                self.plumbline.close()
                raise
        self.plumbline.add_counts("telltale_runtime", self.snapshot_counts)

    @classmethod
    def from_capacity(cls, plan: Any, *, stage: str = "control", frozen: Any = None, **options: Any) -> TelltaleRuntime:
        ram_bytes = max(1, int(plan.ram_ceiling_mib)) * MIB
        options.setdefault("prepared_bytes_limit", max(16 * MIB, min(DEFAULT_PREPARED_BYTES, ram_bytes // 8)))
        return cls(plan.scheduler_plan(), stage=stage, capacity_plan=plan, frozen=frozen, **options)

    def require_frozen(self, frozen: Any, capacity_plan: Any) -> None:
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

    def start(self) -> TelltaleRuntime:
        self.plumbline.start()
        return self

    def close(self) -> None:
        self.plumbline.close()

    def __enter__(self) -> TelltaleRuntime:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def set_phase(self, phase: str) -> None:
        self.plumbline.set_phase(phase)

    # The Plumbline runtime interface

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
        """A verified copy (size and SHA-256) on the I/O pool; Drive never blocks a model-ready worker."""
        from plumbline.runner import copy_verified

        return self.plumbline.submit_io(copy_verified, Path(source), Path(destination))

    def utilization(self, phases: Sequence[str] = ("scored",), *, warmup_s: float = 10.0) -> dict[str, Any] | None:
        return self.plumbline.utilization(phases, warmup_s=warmup_s)

    # Model calls: one admission path

    @contextmanager
    def leased(self, owner: str, purpose: Any = Purpose.AGENT, **options: Any) -> Iterator[SlotLease]:
        name = purpose_value(purpose)
        if name not in MODEL_PURPOSES:
            raise ValueError(f"model purpose {name!r} is not declared; every model call is leased under a known purpose")
        if name in TELLTALE_PURPOSES:
            with self.plumbline.leased(owner, Purpose.AGENT, **options) as lease:
                with self._lock:
                    self._calls[name] = self._calls.get(name, 0) + 1
                yield lease
            return
        with self.plumbline.leased(owner, purpose, **options) as lease:
            yield lease

    def client(self, inner: Any, owner: str, *, purpose: Any = Purpose.AGENT, pass_slot: bool = True,
               cap: int | None = None) -> Any:
        name = purpose_value(purpose)
        if name in TELLTALE_PURPOSES:
            runtime = self

            class _Leased:
                def settings(self) -> dict[str, Any]:
                    return inner.settings()

                def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (),
                             **options: Any) -> Any:
                    with runtime.leased(owner, name) as lease:
                        if pass_slot:
                            options["id_slot"] = lease.slot_id
                        return inner.complete(messages, tools, **options)

            return _Leased()
        return self.plumbline.client(inner, owner, purpose=purpose, pass_slot=pass_slot, cap=cap)

    def vllm_client(self, inner: Any, owner: str, *, purpose: Any = Purpose.AGENT) -> VllmLeasedClient:
        if self.vllm is None:
            raise ValueError("this phase has no vLLM engine")
        name = purpose_value(purpose)
        if name not in MODEL_PURPOSES:
            raise ValueError(f"model purpose {name!r} is not declared")
        return VllmLeasedClient(inner, self.vllm, owner, name, self._count)

    def _count(self, name: str) -> None:
        with self._lock:
            self._calls[name] = self._calls.get(name, 0) + 1

    def end_owner(self, owner: str) -> None:
        self.plumbline.scheduler.slots.end_owner(owner)

    # Telemetry and identity

    def snapshot_counts(self) -> dict[str, Any]:
        with self._lock:
            counts = {f"telltale_{name}_calls": count for name, count in sorted(self._calls.items())}
        if self.vllm is not None:
            counts["telltale_vllm"] = self.vllm.stats()
        return counts

    def snapshot(self) -> dict[str, Any]:
        return self.plumbline.snapshot()

    def stats(self) -> dict[str, Any]:
        stats = self.plumbline.stats()
        with self._lock:
            stats["telltale_calls_by_purpose"] = dict(sorted(self._calls.items()))
        stats["stage"] = self.stage
        if self.vllm is not None:
            stats["vllm"] = self.vllm.stats()
        return stats

    def record(self, capacity_plan: Any = None) -> dict[str, Any]:
        """The runtime identity a frozen shape and the manifests pin (no timings, no stage)."""
        base = self.plumbline.record(capacity_plan if capacity_plan is not None else self.capacity_plan)
        vllm = None if self.vllm is None else {"server_id": self.vllm.server_id, "max_num_seqs": self.vllm.max_num_seqs,
                                               "slot_ids": None, "affinity": "work_conserving"}
        return {**base, "telltale_runtime": RUNTIME_RECORD_VERSION,
                "telltale_purposes": {name: "agent_slot_lease_via_plumbline_admission" for name in TELLTALE_PURPOSES},
                "vllm": vllm}


# Capacity


def reference_capacity(envelope: Any, *, shape: str, help_text: str, affinity: str = "pinned", budget: Any = None,
                       gguf_bytes: int | None = None, lock: Any = None) -> Any:
    """The primary Qwen3-8B Q4_K_M reference at ``shape`` (Whetstone's ``base8b`` pins); never lowers per-slot context."""
    from whetstone.profiles import load_lock
    from whetstone.runtime import profile_capacity

    return profile_capacity(envelope, lock or load_lock(), "base8b", shape=shape, help_text=help_text,
                            affinity=affinity, budget=budget, gguf_bytes=gguf_bytes)


def capacity_record(capacity: Any) -> dict[str, Any]:
    """A llama.cpp capacity decision as a record (fits or ``did_not_fit``), with the total-context rule checked."""
    value = capacity.as_dict()
    if value["status"] == "fits" and value["total_context"] != value["per_slot_context"] * value["total_slots"]:
        raise ValueError(TOTAL_CONTEXT_RULE)
    return {**value, "engine": "llama.cpp", "profile": "qwen3-8b-q4km", "total_context_rule": TOTAL_CONTEXT_RULE}


def vllm_capacity_record(*, max_model_len: int, max_num_seqs: int, kv_bytes_per_token: int | None = None,
                         measured: bool = False) -> dict[str, Any]:
    """The vLLM form of the capacity record: per-request context, bounded requests, no slot ids."""
    if max_model_len < 1 or max_num_seqs < 1:
        raise ValueError("max_model_len and max_num_seqs are positive")
    total = max_model_len * max_num_seqs
    return {"engine": "vllm", "per_slot_context": max_model_len, "total_slots": max_num_seqs, "total_context": total,
            "total_context_rule": TOTAL_CONTEXT_RULE, "max_model_len": max_model_len, "max_num_seqs": max_num_seqs,
            "kv_estimate_mib": None if kv_bytes_per_token is None else -(-kv_bytes_per_token * total // MIB),
            "slot_ids": None, "evidence": "measured_startup" if measured else "admission_hint_until_measured"}


__all__ = [
    "FrozenShapeViolation",
    "MODEL_PURPOSES",
    "STAGES",
    "TELLTALE_PURPOSES",
    "TOTAL_CONTEXT_RULE",
    "TelltaleRuntime",
    "VllmLeasedClient",
    "capacity_record",
    "reference_capacity",
    "vllm_capacity_record",
]
