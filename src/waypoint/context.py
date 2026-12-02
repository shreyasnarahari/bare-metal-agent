"""Node-scoped contexts: the opening charter a subtask sees and its typed live-plan recitation.

A subtask node runs the real Steadyhand loop in a fresh episode whose opening
messages are the store agent's system prompt and one **node charter**: the
node goal, the plan and node ids, its declared constraints (effect, resource,
and the only tools it may call), the dependency outputs explicitly supplied to
it, and the exact JSON object it must answer with. It never receives the run's
history, the planner's messages, or another node's model trace.

Dependency inputs are inlined as canonical JSON with their artifact handle and
hash. A required input set larger than ``max_input_bytes`` is never truncated
or summarized: the node ends ``did_not_fit`` (``context_budget_exhausted``).

``PlanRecitation`` is the Tidemark ``recitation_hook`` for a node: it replaces
the plan items with a bounded, typed snapshot of the immutable plan taken when
the node was dispatched (each node ``done``, ``ready``, ``running``,
``blocked``, ``failed``, or ``skipped``), sets the next action to the node goal,
and names an unresolved approval. It holds no timestamp, random value,
reasoning, environment fact, or summary; Tidemark's own bounds still apply.
Because the snapshot is frozen at dispatch and recorded (``snapshot_sha256``),
replay rebuilds the identical hook.

``NodeContextFactory`` builds one ``PrefixStableSession`` per subtask instance
from the frozen ``ContextConfig`` and span renderer (the parity-checked real
tokenizer on a live run), with the hook attached. Without a factory a subtask
runs without a context session, exactly like a part 1 episode.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from tidemark.recitation import PlanItem, RecitationState
from toolsmith.evaluation.models import canonical_hash

from .artifacts import value_bytes, value_sha256
from .planir import Node, Plan
from .refs import ResolvedInstance

NODE_CONTEXT_VERSION = "node-context-v1"
DEFAULT_MAX_INPUT_BYTES = 16 * 1024
SNAPSHOT_STATUSES = ("done", "ready", "running", "blocked", "failed", "skipped")
CHARTER_TEMPLATE = """You are running one step of a larger plan. You see only this step; other steps are handled elsewhere.
Plan {plan_short} (version {plan_version}), node {node_id}{instance}.
Step goal: {goal}
Constraints: effect {effect}; resource {resource}; call only the tools you are given, and only for this step.
Inputs from earlier steps (exact JSON; use them as given):
{inputs}
When the step is done, reply with only one JSON object and nothing else, with exactly these fields:
{outputs}"""


class InputsTooLarge(ValueError):
    """The required dependency inputs do not fit the node's input budget (never truncated)."""


@dataclass(frozen=True)
class PlanSnapshot:
    """The plan's node statuses when a node was dispatched (immutable, recorded by hash)."""

    plan_sha256: str
    statuses: tuple[tuple[str, str, str], ...]  # (node_id, status, goal)

    def __post_init__(self) -> None:
        for _, status, _ in self.statuses:
            if status not in SNAPSHOT_STATUSES:
                raise ValueError(f"unknown snapshot status {status!r}")

    @classmethod
    def of(cls, plan: Plan, statuses: Mapping[str, str]) -> PlanSnapshot:
        return cls(plan.sha256, tuple((node.id, statuses.get(node.id, "blocked"), node.goal) for node in plan.nodes))

    def as_dict(self) -> dict[str, Any]:
        return {"plan_sha256": self.plan_sha256, "statuses": [list(item) for item in self.statuses]}

    @property
    def sha256(self) -> str:
        return canonical_hash({"version": NODE_CONTEXT_VERSION, **self.as_dict()})


@dataclass(frozen=True)
class PlanRecitation:
    """The recitation hook for one node instance (module docstring); a pure function of its fields."""

    snapshot: PlanSnapshot
    node_id: str
    next_action: str
    unresolved_approval: str | None = None

    def items(self) -> tuple[PlanItem, ...]:
        items = []
        for node_id, status, goal in self.snapshot.statuses:
            marker = "this step" if node_id == self.node_id else status
            priority = 3 if node_id == self.node_id else 2 if status in ("running", "ready") else 1 if status == "blocked" else 0
            items.append(PlanItem(f"{node_id} ({marker}): {goal}", done=status == "done", priority=priority))
        return tuple(items)

    def __call__(self, state: RecitationState) -> RecitationState:
        return replace(state, goal_reference=f"plan node {self.node_id} (see the step charter above)",
                       current_plan_items=self.items(), next_action=self.next_action,
                       unresolved_approval=self.unresolved_approval)

    def identity(self) -> dict[str, Any]:
        return {"version": NODE_CONTEXT_VERSION, "snapshot_sha256": self.snapshot.sha256, "node_id": self.node_id,
                "next_action": self.next_action, "unresolved_approval": self.unresolved_approval}


@dataclass(frozen=True)
class NodeInput:
    """One dependency input supplied to a subtask: its argument name, value hash, size, and handle."""

    name: str
    value: Any
    value_sha256: str
    bytes: int
    handle: str | None = None

    def record(self) -> dict[str, Any]:
        return {"name": self.name, "value_sha256": self.value_sha256, "bytes": self.bytes, "handle": self.handle}


def node_inputs(instance: ResolvedInstance, handles: Mapping[str, str] | None = None) -> list[NodeInput]:
    return [NodeInput(name, value, value_sha256(value), value_bytes(value), (handles or {}).get(name))
            for name, value in sorted(instance.arguments.items())]


def output_contract(node: Node) -> dict[str, Any]:
    """The closed object a subtask must answer with: its declared outputs, all required."""
    properties = {output.name: json.loads(output.schema_json) for output in node.outputs}
    return {"type": "object", "properties": properties, "required": [output.name for output in node.outputs],
            "additionalProperties": False}


def node_charter(plan: Plan, node: Node, instance: ResolvedInstance, inputs: Sequence[NodeInput], *,
                 max_input_bytes: int = DEFAULT_MAX_INPUT_BYTES) -> str:
    """The node's opening user message (module docstring); raises ``InputsTooLarge`` instead of truncating."""
    total = sum(item.bytes for item in inputs)
    if total > max_input_bytes:
        raise InputsTooLarge(f"the node's inputs need {total} bytes; its input budget is {max_input_bytes}")
    lines = []
    for item in inputs:
        handle = f" [{item.handle}]" if item.handle else ""
        lines.append(f"- {item.name}{handle}: {json.dumps(item.value, ensure_ascii=False, sort_keys=True)}")
    outputs = json.dumps(output_contract(node)["properties"], ensure_ascii=False, sort_keys=True)
    return CHARTER_TEMPLATE.format(
        plan_short=plan.sha256[:12], plan_version=plan.plan_version, node_id=node.id,
        instance="" if instance.index is None else f" (item {instance.index})", goal=node.goal, effect=node.effect,
        resource=node.resource or "none", inputs="\n".join(lines) if lines else "- none", outputs=outputs,
    )


def charter_sha256() -> str:
    return canonical_hash({"version": NODE_CONTEXT_VERSION, "charter": CHARTER_TEMPLATE})


class NodeContextFactory:
    """Fresh ``PrefixStableSession`` per subtask instance with the node's ``PlanRecitation`` (module docstring)."""

    def __init__(self, config: Any, renderer: Any) -> None:
        if getattr(config, "strategy", None) != "prefix_stable":
            raise ValueError("node contexts use the prefix_stable strategy")
        self.config = config
        self.renderer = renderer

    def identity(self) -> dict[str, Any]:
        return {"version": NODE_CONTEXT_VERSION, "config": self.config.as_dict()}

    def session(self, recitation: PlanRecitation) -> Any:
        from tidemark.assembler import PrefixStableSession

        return PrefixStableSession(self.config, self.renderer, recitation_hook=recitation)


__all__ = [
    "CHARTER_TEMPLATE",
    "DEFAULT_MAX_INPUT_BYTES",
    "InputsTooLarge",
    "NODE_CONTEXT_VERSION",
    "NodeContextFactory",
    "NodeInput",
    "PlanRecitation",
    "PlanSnapshot",
    "SNAPSHOT_STATUSES",
    "charter_sha256",
    "node_charter",
    "node_inputs",
    "output_contract",
]
