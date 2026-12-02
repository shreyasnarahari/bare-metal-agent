"""``adapt``: try the task directly first, and decompose recursively only after a monitored failure.

1. **Direct.** Version 1 of an ``adapt`` plan is one fresh Steadyhand subtask
   (``ADAPT_DIRECT_NODE``) whose goal is the task goal, with the reviewed reads
   and writes a writing subtask may use (never an irreversible tool), and a
   declared monitor: it must answer ``{"done": <bool>, "summary": <text>}`` and
   its postcondition is ``done == true`` (the executor's own completion
   report, checked programmatically; ``judge`` is available as an explicit
   alternative postcondition). No planner call is made: the direct plan is
   deterministic, checked by PlanCheck and the Bulkhead preflight, and
   journaled as a zero-call planning (``profile: adapt_direct``) so it passes
   the same execution barrier as every plan.
2. **Success** finishes without any planner call (only the citing finalizer).
3. **Eligible failure** (a failed or non-fitting subtask, no observed effect)
   requests one 2-5-way decomposition (``waypoint.decompose``; a planner-purpose
   repair call) and recurses only on failed required children: each child is
   executed, monitored, and decomposed in turn while its depth is below
   ``max_depth`` (the direct node is depth 1; ``max_depth = 1`` is the
   direct-only control). At the depth limit the last monitored failure is the
   result. AND stops scheduling required descendants after a failure; OR stops
   after a valid success and never runs a later effectful alternative.
4. Model/tool/token/wall budgets and the node/expansion ceilings are the
   unit's, across every level. R3/R4 never apply in ``adapt``; R0/R1 apply only
   under their declared shared policy (a node must list them).

**Budget rule (declared, frozen).** The unit budget is
``TaskBudget.for_steps(max_steps * max_depth)`` and every subtask's step cap is
``max_steps - 1`` (the ReAct step budget minus the finalizer's call). At
``max_depth = 1`` (the direct-only control) this is exactly one ReAct budget;
each deeper level adds one ReAct budget for its executor, as ADaPT does, and the
extra cost is reported with the depth curve, never hidden. Every later version
is PlanChecked against the remaining budget. ADaPT's recursion is design
context only: no OpenAI driver and no shared global environment are used, and
concurrent units never share a store.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .check import PlanCheck, TaskBudget
from .plan_schema import PLAN_IR_SCHEMA_VERSION
from .planir import BUDGET_CEILINGS, Node, OutputDecl, Plan, PlanBudget, Postcondition, candidate_sha256
from .tool_contracts import contracts_sha256

ADAPT_VERSION = 1
ADAPT_PROFILE = "adapt_direct"
ADAPT_DIRECT_NODE = "task"
DIRECT_POSTS = ("self_report", "judge")
DIRECT_OUTPUTS = (OutputDecl("done", '{"type":"boolean"}'), OutputDecl("summary", '{"type":"string"}'))
DIRECT_RESOURCE = "order:*"  # a writing subtask names a lock label; the environment gate is exclusive anyway


@dataclass(frozen=True)
class AdaptConfig:
    """``adapt``'s own controls (its depth ceiling is ``RepairConfig.max_depth``)."""

    direct_post: str = "self_report"
    direct_effect: str = "write"

    def __post_init__(self) -> None:
        if self.direct_post not in DIRECT_POSTS or self.direct_effect not in ("read", "write"):
            raise ValueError(f"direct_post is one of {DIRECT_POSTS} and direct_effect read or write")

    def as_dict(self) -> dict[str, Any]:
        return {"version": ADAPT_VERSION, "direct_post": self.direct_post, "direct_effect": self.direct_effect,
                "direct_node": ADAPT_DIRECT_NODE, "budget_rule": "TaskBudget.for_steps(max_steps * max_depth) with "
                                                                  "subtask_max_steps = max(1, max_steps - 1)"}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AdaptConfig:
        config = cls(value["direct_post"], value["direct_effect"])
        if config.as_dict() != dict(value):
            raise ValueError("the recorded adapt configuration differs from this code")
        return config


def adapt_budget(max_steps: int, *, max_depth: int, max_tokens: int = 512) -> TaskBudget:
    """The declared adapt budget rule (module docstring)."""
    budget = TaskBudget.for_steps(max_steps * max_depth, max_tokens=max_tokens)
    return replace(budget, subtask_max_steps=max(1, max_steps - 1))


def direct_plan(goal: str, budget: TaskBudget, config: AdaptConfig = AdaptConfig()) -> Plan:
    """Version 1: the whole task as one monitored subtask."""
    if config.direct_post == "judge":
        post = Postcondition("judge", "", None, "the step output shows the task goal was fully achieved")
    else:
        post = Postcondition("equals", "/done", "true", "the executor reports the task goal achieved")
    node = Node(id=ADAPT_DIRECT_NODE, goal=goal[:512], kind="subtask", tool=None, args=(), deps=(),
                effect=config.direct_effect, resource=DIRECT_RESOURCE if config.direct_effect == "write" else None,
                checks=(), outputs=DIRECT_OUTPUTS, post=post, alternatives=("decompose",))
    caps = PlanBudget(max_llm_calls=min(budget.max_llm_calls, BUDGET_CEILINGS["max_llm_calls"]),
                      max_tool_calls=min(budget.max_tool_calls, BUDGET_CEILINGS["max_tool_calls"]),
                      max_wall_s=min(budget.max_wall_s, BUDGET_CEILINGS["max_wall_s"]), max_replans=0)
    return Plan(1, goal[:1024], (node,), caps)


def adapt_planning(task: Any, *, registry: Any, context: Any, budget: TaskBudget, planning_id: str, unit_id: str,
                   config: AdaptConfig, model_sha256: str, emit: Callable[..., Any]) -> tuple[Plan | None, Any]:
    """Check the direct plan and journal it as a zero-call planning; returns the plan (or ``None``) and the check."""
    from .planner import PlannerOutcome

    plan = direct_plan(task.goal, budget, config)
    candidate = plan.canonical_json()
    configuration = {"adapt": config.as_dict(), "plan_ir_schema_version": PLAN_IR_SCHEMA_VERSION}
    emit("planning_started", planning_id=planning_id, unit_id=unit_id, task_id=task.task_id, profile=ADAPT_PROFILE,
         configuration=configuration, configuration_sha256=canonical_hash(configuration), context=context.as_dict(),
         budget=budget.as_dict(),
         registry={"schema_sha256": registry.schemas_sha256(), "policy_sha256": registry.policies_sha256(),
                   "security_spec_sha256": registry.security_spec_sha256()},
         tool_contracts_sha256=contracts_sha256(registry.names()), model_sha256=model_sha256)
    check = PlanCheck.check(candidate, registry, context, budget)
    emit("plan_checked", planning_id=planning_id, unit_id=unit_id, round=0, candidate_sha256=candidate_sha256(candidate),
         **check.record())
    if check.preflight is not None:
        for node in check.preflight.nodes:
            record = node.as_dict()
            emit("policy_preflight", planning_id=planning_id, unit_id=unit_id, round=0, plan_sha256=check.plan_sha256,
                 node_id=record["node_id"], tool=record["tool"], status=record["status"],
                 arguments_sha256=record["arguments_sha256"], deferred_arguments=record["deferred_arguments"],
                 decision=record["decision"], taint_before=record["taint_before"], taint_sources=record["taint_sources"],
                 reason=record["reason"])
    if check.accepted:
        emit("plan_committed", planning_id=planning_id, unit_id=unit_id, plan_version=1, parent_sha256=None,
             plan=plan.as_dict(), plan_sha256=plan.sha256, schema_version=PLAN_IR_SCHEMA_VERSION)
    outcome = PlannerOutcome.COMMITTED if check.accepted else PlannerOutcome.PLAN_INVALID
    emit("planning_finished", planning_id=planning_id, unit_id=unit_id, task_id=task.task_id, outcome=outcome.value,
         rounds=1, model_calls=0, first_plan_valid=check.accepted, first_candidate_repaired=False,
         plan_sha256=plan.sha256 if check.accepted else None, requested_grants=[])
    return (plan if check.accepted else None), check


def direct_answer(done: bool, summary: str) -> str:
    """A direct subtask's answer text (CPU scripts use it; a live executor writes the same object)."""
    return json.dumps({"done": done, "summary": summary}, sort_keys=True)


__all__ = [
    "ADAPT_DIRECT_NODE",
    "ADAPT_PROFILE",
    "ADAPT_VERSION",
    "AdaptConfig",
    "DIRECT_OUTPUTS",
    "adapt_budget",
    "adapt_planning",
    "direct_answer",
    "direct_plan",
]
