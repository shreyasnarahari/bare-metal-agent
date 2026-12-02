"""Closed 2-5-child decomposition (R2 and ``adapt``) and its graft into a new plan version.

The model answers one closed JSON object (``DECOMPOSITION_SCHEMA``, version
``DECOMPOSITION_SCHEMA_VERSION``; only Toolsmith's grammar subset)::

    {"parent_node": <id>, "reason_code": <short text>, "combinator": "and" | "or",
     "children": [<PlanIR node>, ... 2 to 5]}

It can only describe children of the failed parent; it cannot rewrite any other
node. ``parse_decomposition`` refuses anything else (wrong parent, child count,
duplicate local ids, an irreversible or decomposed-DONE parent, a child that
depends on something the parent could not). Children get deterministic ids
``<parent>_v<version>c<index>`` (``child_id``) derived from the parent, the
plan version the decomposition was made at, and the child's index; intra-child
deps, checks, and refs are renamed with them.

**AND** (``graft`` with ``combinator=and``): the children replace the parent at
its position; the last child must declare exactly the parent's outputs and gains
a dependency on every sibling, so it runs only when every child is DONE; every
dep, check, and ref that named the parent now names the last child. Siblings
may run in parallel when independent. A failed child skips the last child (and
the parent's dependents); only failed required children are repaired further.

**OR**: alternatives are grafted one at a time in declared order. Only branch
``k`` stands in the parent's place (it must declare the parent's outputs; its
dependents are rewritten to it); if it fails, the next decision grafts branch
``k + 1`` (no model call); after a success no later branch runs and the rest are
journaled ``branch_skipped``. Branches therefore never race, effectful or not
(the plan allows read-only branches to overlap; Waypoint runs every OR
serially, which is always within that rule). A failed branch with an observed
outside effect stops speculation (``unknown_effects``).

Every grafted plan goes through full PlanCheck and the Bulkhead preflight as a
new version; depth and total expanded-node ceilings are enforced by the repair
controller across all repairs, not per branch.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from toolsmith.api import ChatCompletionRequest
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .plan_schema import _NODE, _closed
from .planir import ID_PATTERN, Node, Plan, PlanIRError
from .versions import map_refs

DECOMPOSITION_SCHEMA_VERSION = 1
DECOMPOSITION_SCHEMA_NAME = "waypoint_decomposition_v1"
MIN_CHILDREN, MAX_CHILDREN = 2, 5
COMBINATORS = ("and", "or")
DECOMPOSITION_SCHEMA: dict[str, Any] = _closed({
    "parent_node": {"type": "string"},
    "reason_code": {"type": "string"},
    "combinator": {"type": "string", "enum": list(COMBINATORS)},
    "children": {"type": "array", "items": _NODE},
})
DECOMPOSE_PROMPT_VERSION = "decompose-v1.0"
DECOMPOSE_PROMPT = """A step of a plan failed and must be split into 2 to 5 simpler child steps. You never run tools yourself.
Answer one JSON object: {"parent_node": <the failed step id>, "reason_code": <short reason>, "combinator": "and" or "or", "children": [<PlanIR nodes>]}.
"and": every child must succeed; the LAST child must declare exactly the failed step's outputs, and later plan steps read them from it.
"or": the children are alternative ways to do the whole step, tried one at a time in order; every child must declare exactly the failed step's outputs.
Children are PlanIR nodes (the same fields as a plan's nodes). A child may depend only on the failed step's own dependencies or on earlier children of an "and". Use only the listed tools and their exact argument names; irreversible tools need an earlier read check with a postcondition and ask the user for approval."""


def decompose_prompt_sha256() -> str:
    return canonical_hash({"version": DECOMPOSE_PROMPT_VERSION, "system": DECOMPOSE_PROMPT})


def decomposition_schema_sha256() -> str:
    return canonical_hash({"version": DECOMPOSITION_SCHEMA_VERSION, "name": DECOMPOSITION_SCHEMA_NAME,
                           "schema": DECOMPOSITION_SCHEMA})


class DecompositionError(ValueError):
    """A decomposition answer that is off the closed shape or breaks a graft rule."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


@dataclass(frozen=True)
class Decomposition:
    parent_node: str
    reason_code: str
    combinator: str
    children: tuple[Node, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"parent_node": self.parent_node, "reason_code": self.reason_code, "combinator": self.combinator,
                "children": [child.as_dict() for child in self.children]}


def child_id(parent: str, version: int, index: int) -> str:
    suffix = f"_v{version}c{index}"
    return parent[: 32 - len(suffix)] + suffix


def parse_decomposition(text: str | None, parent: Node) -> Decomposition:
    """The closed answer for ``parent`` (raises ``DecompositionError`` naming the first broken rule)."""
    if text is None:
        raise DecompositionError("decomposition_missing", "no answer")
    try:
        value = strict_json_loads(text)
    except StrictJSONError:
        raise DecompositionError("decomposition_invalid", "the answer is not strict JSON") from None
    if not isinstance(value, dict) or set(value) != {"parent_node", "reason_code", "combinator", "children"}:
        raise DecompositionError("decomposition_invalid", "the answer has exactly parent_node, reason_code, combinator, children")
    if value["parent_node"] != parent.id:
        raise DecompositionError("decomposition_wrong_parent", f"the answer decomposes {value['parent_node']!r}, not {parent.id}")
    if value["combinator"] not in COMBINATORS or not isinstance(value["reason_code"], str):
        raise DecompositionError("decomposition_invalid", "combinator is and/or and reason_code is text")
    children = value["children"]
    if not isinstance(children, list) or not MIN_CHILDREN <= len(children) <= MAX_CHILDREN:
        raise DecompositionError("decomposition_children", f"a decomposition has {MIN_CHILDREN} to {MAX_CHILDREN} children")
    try:
        nodes = tuple(Node.from_dict(child, f"/children/{index}") for index, child in enumerate(children))
    except PlanIRError as exc:
        raise DecompositionError("decomposition_invalid", str(exc)) from None
    ids = [node.id for node in nodes]
    if len(set(ids)) != len(ids) or any(not ID_PATTERN.fullmatch(node_id) for node_id in ids):
        raise DecompositionError("decomposition_invalid", "children have distinct PlanIR ids")
    return Decomposition(parent.id, value["reason_code"][:120], value["combinator"], nodes)


def _same_outputs(child: Node, parent: Node) -> bool:
    return [output.as_dict() for output in child.outputs] == [output.as_dict() for output in parent.outputs] \
        and child.kind == parent.kind == "subtask"


def graft(plan: Plan, decomposition: Decomposition, *, version: int, made_at: int, branch: int = 0) -> tuple[Plan, dict[str, Any]]:
    """The new plan (``plan_version = version``) with the decomposition grafted; returns it and the group record.

    ``made_at`` is the version the decomposition was made at (child ids derive from it), so later OR branches keep
    their ids. Raises ``DecompositionError`` for a graft rule (module docstring)."""
    parent = next((node for node in plan.nodes if node.id == decomposition.parent_node), None)
    if parent is None:
        raise DecompositionError("decomposition_wrong_parent", f"{decomposition.parent_node} is not in the plan")
    if parent.effect == "irreversible" or parent.kind != "subtask":
        raise DecompositionError("decomposition_parent", "only a failed subtask that is not irreversible is decomposed")
    local = {child.id: child_id(parent.id, made_at, index) for index, child in enumerate(decomposition.children)}
    taken = {node.id for node in plan.nodes} - {parent.id}
    if set(local.values()) & taken:
        raise DecompositionError("decomposition_invalid", "a derived child id collides with an existing node")
    allowed = set(parent.deps)
    children: list[Node] = []
    for index, child in enumerate(decomposition.children):
        renamed = map_refs(replace(child, id=local[child.id]), local)
        earlier = {local[sibling.id] for sibling in decomposition.children[:index]} if decomposition.combinator == "and" else set()
        for dep in (*renamed.deps, *renamed.checks):
            if dep not in allowed and dep not in earlier:
                raise DecompositionError("decomposition_deps", f"child {renamed.id} depends on {dep}, which the parent could not")
        children.append(renamed)
    if decomposition.combinator == "and":
        last = children[-1]
        if not _same_outputs(last, parent):
            raise DecompositionError("decomposition_outputs", "the last child of an and declares exactly the parent's outputs")
        siblings = [child.id for child in children[:-1] if child.id not in last.deps]
        children[-1] = replace(last, deps=tuple(last.deps) + tuple(siblings))
        inserted, stand_in = children, children[-1].id
    else:
        if not 0 <= branch < len(children):
            raise DecompositionError("decomposition_children", f"branch {branch} does not exist")
        if any(not _same_outputs(child, parent) for child in children):
            raise DecompositionError("decomposition_outputs", "every or branch declares exactly the parent's outputs")
        inserted, stand_in = [children[branch]], children[branch].id
    rename = {parent.id: stand_in}
    nodes: list[Node] = []
    for node in plan.nodes:
        if node.id == parent.id:
            nodes.extend(inserted)
        else:
            nodes.append(map_refs(node, rename))
    group = {"group_id": f"{parent.id}@v{made_at}", "parent": parent.id, "combinator": decomposition.combinator,
             "children": [child.id for child in children], "branch": branch if decomposition.combinator == "or" else None,
             "stand_in": stand_in, "made_at": made_at, "reason_code": decomposition.reason_code,
             "decomposition_sha256": canonical_hash(decomposition.as_dict())}
    return Plan(version, plan.goal, tuple(nodes), plan.budget), group


def decomposition_request(model: str, max_tokens: int, temperature: float, seed: int, *, task_goal: str, parent: Node,
                          failure: Mapping[str, Any], catalog: str) -> ChatCompletionRequest:
    """The decomposer's request: the task goal, the failed step, its bounded failure record, and the tool list."""
    user = "\n".join([
        f"Task: {task_goal}", "", "Failed step:", json.dumps(parent.as_dict(), ensure_ascii=False, sort_keys=True), "",
        "Failure (cited):", json.dumps(dict(failure), ensure_ascii=False, sort_keys=True), "", "Tools:", catalog,
    ])
    return ChatCompletionRequest(
        model=model, messages=[{"role": "system", "content": DECOMPOSE_PROMPT}, {"role": "user", "content": user}],
        tools=[], tool_choice=None, max_tokens=max_tokens, temperature=temperature, seed=seed,
        response_format={"type": "json_schema", "json_schema": {"name": DECOMPOSITION_SCHEMA_NAME, "strict": True,
                                                                  "schema": DECOMPOSITION_SCHEMA}},
        chat_template_kwargs={"enable_thinking": False},
    )


__all__ = [
    "COMBINATORS",
    "DECOMPOSE_PROMPT",
    "DECOMPOSE_PROMPT_VERSION",
    "DECOMPOSITION_SCHEMA",
    "DECOMPOSITION_SCHEMA_VERSION",
    "Decomposition",
    "DecompositionError",
    "MAX_CHILDREN",
    "MIN_CHILDREN",
    "child_id",
    "decompose_prompt_sha256",
    "decomposition_request",
    "decomposition_schema_sha256",
    "graft",
    "parse_decomposition",
]
