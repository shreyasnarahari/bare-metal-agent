"""``KeystoneRuntime``: exactly one ``SwitchboardRuntime`` (hence one ``PlumblineRuntime``, one slot pool, one shared
CPU process pool and one bounded I/O pool), the two-stage tuning/scored guard, and capacity records.

**One runtime.** Every model call of every pipeline stage is admitted through the wrapped Switchboard runtime under
an existing Switchboard role: triage is ``lead``, the investigator is ``worker`` and the scribe is ``verifier``
(their purposes are Switchboard's: agent, agent and judge). ``LeasedClient`` holds a slot only for the duration of
one generation; tools, lab preparation and records run on the bounded episode workers without a slot. Keystone never
constructs a ``TelltaleRuntime``, a second ``SwitchboardRuntime`` or any other slot semaphore; Telltale tracing and
guards attach through their existing default-off seams. A vLLM profile (not part of part 1) would use Telltale's
``VllmAdmission`` with ``slot_id=None`` rather than a fabricated llama.cpp slot id.

**Two stages.** The runtime starts in ``tuning`` (bounded, unscored autotune). ``freeze`` installs a
``PlumblineFrozen`` record and switches to ``scored``: from then on ``require_scored`` refuses any plan other than
the frozen one (Waypoint's ``ScoredShapeGuard``), and ``open_segment`` records a forced resource change as a new,
incompatible segment instead of silently continuing.

**Capacity.** ``fit_capacity`` reuses Switchboard's ``team_capacity``/``capacity_summary`` (Waypoint's fitting over
Tidemark's model/KV arithmetic and measured llama.cpp capabilities): detected free VRAM/RAM/vCPUs/disk, never a
GPU-name outcome branch. Slots shrink before context, ``total_context = per_slot_context * total_slots`` is checked,
and a shape that cannot hold one required slot is ``did_not_fit`` with every reason.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

from switchboard.runtime import SwitchboardRuntime, capacity_summary, team_capacity
from switchboard.types import Role
from tidemark.eval.serving import QWEN3_8B
from tidemark.scheduler import SchedulerPlan
from toolsmith.evaluation.models import canonical_hash
from waypoint.eval.tuning import FrozenShapeViolation

from .types import KeystoneError, Stage

RUNTIME_VERSION = 1
STAGE_ROLES = {"triage": Role.LEAD, "investigator": Role.WORKER, "scribe": Role.VERIFIER}


class LeasedClient:
    """A model client whose every ``complete`` holds one slot of the stage's role, and only for that call."""

    def __init__(self, inner: Any, runtime: KeystoneRuntime, owner: str, stage: str) -> None:
        self.inner = inner
        self.runtime = runtime
        self.owner = owner
        self.stage = stage
        self.calls = 0

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: str | dict[str, Any] = "auto") -> Any:
        with self.runtime.leased(self.owner, self.stage) as lease:
            self.calls += 1
            if getattr(self.inner, "pass_slot", False):  # a live SteadyhandClient pins the leased llama.cpp slot
                return self.inner.complete(messages, tools, tool_choice=tool_choice, id_slot=lease.slot_id)
            return self.inner.complete(messages, tools, tool_choice=tool_choice)


class KeystoneRuntime:
    """One bounded runtime for a phase (module docstring)."""

    def __init__(self, switchboard: SwitchboardRuntime, *, capacity: Mapping[str, Any] | None = None,
                 plan: Any = None) -> None:
        if not isinstance(switchboard, SwitchboardRuntime):
            raise TypeError("KeystoneRuntime wraps exactly one SwitchboardRuntime")
        self.switchboard = switchboard
        self.capacity = dict(capacity) if capacity is not None else None
        self.plan = plan
        self.stage = Stage.TUNING
        self.frozen: Any = None
        self.segments: list[dict[str, Any]] = []

    @classmethod
    def declared(cls, *, slots: int, episode_workers: int, prefetch_depth: int = 1, cpu_workers: int = 1,
                 io_threads: int = 1, affinity: str = "pinned", aging_s: float = 5.0, control_slot: str = "shared",
                 cpu_executor: Callable[[], Any] | None = None) -> KeystoneRuntime:
        """A declared-shape runtime (``laptop-cpu`` and CPU controls): no capacity probe, no GPU claim."""
        plan = SchedulerPlan(agent_slots=slots, affinity=affinity, episode_workers=episode_workers,
                             cpu_workers=cpu_workers, io_threads=io_threads, prefetch_depth=max(1, prefetch_depth))
        options: dict[str, Any] = {"aging_s": aging_s, "control_slot": control_slot}
        options["cpu_executor"] = cpu_executor or (lambda: ThreadPoolExecutor(max(1, cpu_workers)))
        return cls(SwitchboardRuntime(plan, **options), capacity={"status": "declared", "evidence": "declared_shape"})

    @classmethod
    def from_capacity(cls, capacity_plan: Any, *, capacity: Mapping[str, Any], aging_s: float = 5.0,
                      control_slot: str = "shared", **options: Any) -> KeystoneRuntime:
        """A runtime for a fitted ``CapacityPlan`` (detected profiles)."""
        runtime = SwitchboardRuntime.from_capacity(capacity_plan, aging_s=aging_s, control_slot=control_slot, **options)
        return cls(runtime, capacity=capacity, plan=capacity_plan)

    @classmethod
    def from_config(cls, config: Any, *, capacity_plan: Any = None, capacity: Mapping[str, Any] | None = None,
                    cpu_executor: Callable[[], Any] | None = None) -> KeystoneRuntime:
        runtime = config.get("/runtime")
        if runtime["capacity"] == "declared":
            return cls.declared(slots=runtime["slots"], episode_workers=runtime["episode_workers"],
                                prefetch_depth=runtime["prefetch_depth"], cpu_workers=runtime["cpu_workers"],
                                io_threads=runtime["io_threads"], affinity=runtime["affinity"],
                                aging_s=runtime["aging_s"], control_slot=runtime["control_slot"],
                                cpu_executor=cpu_executor)
        if capacity_plan is None or capacity is None:
            raise KeystoneError("a detected profile needs a fitted capacity plan (run fit_capacity first)",
                                pointer="/runtime/capacity", code="did_not_fit")
        options = {"cpu_executor": cpu_executor} if cpu_executor is not None else {}
        return cls.from_capacity(capacity_plan, capacity=capacity, aging_s=runtime["aging_s"],
                                 control_slot=runtime["control_slot"], **options)

    # Lifecycle

    def start(self) -> KeystoneRuntime:
        self.switchboard.start()
        return self

    def close(self) -> None:
        self.switchboard.close()

    def __enter__(self) -> KeystoneRuntime:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def plumbline(self) -> Any:
        return self.switchboard.plumbline

    @property
    def scheduler_plan(self) -> SchedulerPlan:
        return self.switchboard.plan

    @property
    def workers(self) -> int:
        return self.switchboard.plan.workers

    def set_phase(self, phase: str) -> None:
        self.switchboard.set_phase(phase)

    # Model calls (one admission path)

    @contextmanager
    def leased(self, owner: str, stage: str) -> Iterator[Any]:
        if stage not in STAGE_ROLES:
            raise KeystoneError("unknown pipeline stage", pointer=stage, code="unknown_stage")
        with self.switchboard.leased(owner, STAGE_ROLES[stage]) as lease:
            yield lease

    def end_owner(self, owner: str) -> None:
        self.switchboard.end_owner(owner)

    def client(self, inner: Any, owner: str, stage: str) -> LeasedClient:
        return LeasedClient(inner, self, owner, stage)

    def submit_cpu(self, fn: Callable[..., Any], *args: Any) -> Any:
        return self.switchboard.submit_cpu(fn, *args)

    def submit_io(self, fn: Callable[..., Any], *args: Any) -> Any:
        return self.switchboard.submit_io(fn, *args)

    def run_units(self, units: Sequence[Any], work: Callable[[Any, str, Any], Any], *, key: Callable[[Any], str],
                  prepare: Callable[[Any], Any] | None = None, size_of: Callable[[Any], int] | None = None) -> list[Any]:
        return self.switchboard.run_units(units, work, key=key, prepare=prepare, size_of=size_of)

    # Stages

    def freeze(self, frozen: Any) -> None:
        """Install the frozen scored configuration (``PlumblineFrozen``) and enter the scored stage."""
        if self.stage is Stage.SCORED:
            raise FrozenShapeViolation("the runtime is already frozen; a new shape is a new segment")
        if self.plan is not None:
            frozen.require(self.plan)
        self.frozen = frozen
        self.stage = Stage.SCORED

    def require_scored(self, plan: Any = None) -> None:
        if self.stage is not Stage.SCORED or self.frozen is None:
            raise FrozenShapeViolation("scored work needs a frozen configuration (run the unscored autotune first)")
        if plan is not None or self.plan is not None:
            self.frozen.require(plan if plan is not None else self.plan)

    def open_segment(self, plan: Any, *, reason: str) -> dict[str, Any]:
        """A forced resource change: record a new incompatible segment (never silently continue the old one)."""
        segment = {"segment": len(self.segments) + 1, "reason": reason,
                   "plan_sha256": plan.sha256() if hasattr(plan, "sha256") else canonical_hash(str(plan)),
                   "compatible_with_frozen": False}
        self.segments.append(segment)
        return segment

    # Records

    def identity(self) -> dict[str, Any]:
        """The runtime identity a manifest pins (no timings)."""
        record = self.switchboard.record(self.plan) if self.plan is not None else self.switchboard.record()
        return {"version": RUNTIME_VERSION, "runtimes": {"switchboard": 1, "plumbline": 1, "telltale": 0},
                "stage_roles": {name: role.value for name, role in STAGE_ROLES.items()}, "stage": self.stage.value,
                "frozen_sha256": self.frozen.sha256 if self.frozen is not None else None,
                "capacity": self.capacity, "switchboard": record}

    def stats(self) -> dict[str, Any]:
        return self.switchboard.stats()

    def utilization(self, phases: Sequence[str] = ("scored",), *, warmup_s: float = 10.0) -> Any:
        return self.switchboard.utilization(phases, warmup_s=warmup_s)


def fit_capacity(envelope: Any, *, shape: str, help_text: str, affinity: str = "pinned", budget: Any = None,
                 model: Any = QWEN3_8B) -> tuple[dict[str, Any], Any]:
    """Fit the primary model on detected resources: ``(capacity record, CapacityPlan | None)`` (module docstring)."""
    gate, plan, decisions = team_capacity(envelope, model, shape=shape, help_text=help_text, affinity=affinity,
                                          budget=budget)
    summary = capacity_summary(gate, plan)
    record = {**summary, "shape": shape, "affinity": affinity, "model": getattr(model, "name", str(model)),
              "candidates": [{"status": decision.status, "reasons": list(getattr(decision, "reasons", ()))[:6]}
                             for decision in decisions],
              "evidence": "detected_envelope"}
    if plan is not None and plan.total_context != plan.per_slot_context * plan.total_slots:
        raise KeystoneError("total_context must equal per_slot_context * total_slots", pointer="capacity",
                            code="capacity_arithmetic")
    return record, plan


# The model-facing tool view for Toolsmith's grammar

# Validating keywords Toolsmith's GBNF subset cannot express (it supports types, enums, closed objects, inline items and
# anyOf [X, null] only). They are removed from the copy the model client sees and restated in the field description;
# Steadyhand still validates every call against the full registry schema and refuses a violation as invalid_arguments
# before any handler runs, so nothing the schema forbids can reach a tool.
GRAMMAR_VIEW_KEYWORDS = ("pattern", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
                         "exclusiveMaximum", "multipleOf", "minItems", "maxItems", "uniqueItems", "format")
TOOL_SCHEMA_VIEW = "toolsmith_grammar_subset_full_schema_validated_by_steadyhand"


def _grammar_node(node: Any) -> Any:
    if isinstance(node, list):
        return [_grammar_node(item) for item in node]
    if not isinstance(node, Mapping):
        return node
    removed = {name: node[name] for name in GRAMMAR_VIEW_KEYWORDS if name in node}
    value = {key: _grammar_node(item) for key, item in node.items() if key not in GRAMMAR_VIEW_KEYWORDS}
    if "properties" in node:
        value["properties"] = {name: _grammar_node(item) for name, item in node["properties"].items()}
    if removed:
        hint = "Constraints: " + ", ".join(f"{name} {removed[name]}" for name in GRAMMAR_VIEW_KEYWORDS if name in removed)
        value["description"] = f"{node['description']} ({hint})" if node.get("description") else hint
    return value


def grammar_view(tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The tool list a grammar-constrained Toolsmith client receives (module notes above); deterministic."""
    view = []
    for tool in tools:
        function = dict(tool["function"])
        function["parameters"] = _grammar_node(function["parameters"])
        view.append({**dict(tool), "function": function})
    return view


class GrammarViewClient:
    """A Steadyhand model client whose tools are the grammar view; ``settings()`` records that view."""

    def __init__(self, inner: Any, *, pass_slot: bool = False) -> None:
        self.inner, self.pass_slot = inner, pass_slot

    def settings(self) -> dict[str, Any]:
        return {**self.inner.settings(), "tool_schema_view": TOOL_SCHEMA_VIEW}

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: str | dict[str, Any] = "auto", **options: Any) -> Any:
        return self.inner.complete(messages, grammar_view(tools), tool_choice=tool_choice, **options)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


def keystone_model_client(service: Any, *, max_tokens: int, seed: int | None, slot_context: int | None = None,
                          pass_slot: bool = False) -> GrammarViewClient:
    """The Keystone model client: a ``SteadyhandClient`` over ``service`` behind the grammar view."""
    from steadyhand.client import SteadyhandClient

    return GrammarViewClient(SteadyhandClient(service, max_tokens=max_tokens, seed=seed, slot_context=slot_context),
                             pass_slot=pass_slot)


__all__ = ["GRAMMAR_VIEW_KEYWORDS", "GrammarViewClient", "KeystoneRuntime", "LeasedClient", "RUNTIME_VERSION",
           "STAGE_ROLES", "TOOL_SCHEMA_VIEW", "fit_capacity", "grammar_view", "keystone_model_client"]
