"""Immutable plan versions, structural diffs, frozen DONE nodes, and explicit DONE reuse bindings.

A repair never edits a plan in place. R2 (decompose), R3 (patch), and R4
(replan) each produce a new ``Plan`` whose ``plan_version`` is its parent's plus
one, recorded as one fsynced ``plan_version`` event (``PlanVersion.record``)
with the parent version and hash, the rung, the failed node ids, the canonical
plan and hash, its structural diff, the reuse bindings, and the PlanCheck
result. The journal sequence of that record is the version's safe creation
point (never a semantic clock value), so a crash leaves zero or one version,
never a half-applied graft.

**Structural diff** (``structural_diff``): added, removed, and changed node ids
(with the changed field paths, e.g. ``args/0/literal_json``), added and removed
dependency edges, and changed envelope fields.

**Frozen DONE nodes.** A DONE node's goal, kind, tool, args, deps, effect,
resource, checks, outputs, and postcondition are frozen (``FROZEN_FIELDS``):
``frozen_problems`` reports any change. R3 keeps DONE nodes by id and reuses
their artifacts directly; ``patch_plan`` replaces only the failed nodes and
their descendants. R4 may bind a new node to a DONE result only through an
explicit ``ReuseBinding`` that ``reuse_problems`` accepts: the old node DONE with
a verifiable artifact, the same kind/tool/goal/effect/resource/outputs/
postcondition, identical arguments once refs are mapped through the bindings,
and every dependency itself bound; retained DONE work is never re-executed.
Reuse never upgrades trust: the bound result keeps its recorded trust label.

``repair_locality`` is retained DONE nodes over DONE nodes before the repair
(``None`` for a zero denominator).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from .planir import Argument, Node, Plan, Ref

FROZEN_FIELDS = ("goal", "kind", "tool", "args", "deps", "effect", "resource", "checks", "outputs", "post")
REUSE_FIELDS = ("kind", "tool", "goal", "effect", "resource", "outputs", "post")


@dataclass(frozen=True)
class ReuseBinding:
    """A new node bound to an earlier DONE result (R4 only)."""

    node: str
    reuse_of: str
    result_sha256: str

    def as_dict(self) -> dict[str, Any]:
        return {"node": self.node, "reuse_of": self.reuse_of, "result_sha256": self.result_sha256}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ReuseBinding:
        return cls(value["node"], value["reuse_of"], value["result_sha256"])


def _paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        found: list[str] = []
        for key in sorted(set(left) | set(right)):
            found += _paths(left.get(key), right.get(key), f"{prefix}/{key}" if prefix else str(key))
        return found
    if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
        found = []
        for index, (a, b) in enumerate(zip(left, right)):
            found += _paths(a, b, f"{prefix}/{index}")
        return found
    return [] if left == right else [prefix or "/"]


def structural_diff(old: Plan, new: Plan) -> dict[str, Any]:
    """Added/removed/changed nodes (with field paths), dependency-edge changes, and envelope changes."""
    before = {node.id: node.as_dict() for node in old.nodes}
    after = {node.id: node.as_dict() for node in new.nodes}
    edges_before = {(dep, node.id) for node in old.nodes for dep in node.deps}
    edges_after = {(dep, node.id) for node in new.nodes for dep in node.deps}
    changed = [{"node": node_id, "fields": _paths(before[node_id], after[node_id])}
               for node_id in after if node_id in before and before[node_id] != after[node_id]]
    envelope = _paths({"goal": old.goal, "budget": old.budget.as_dict()}, {"goal": new.goal, "budget": new.budget.as_dict()})
    return {
        "added": [node.id for node in new.nodes if node.id not in before],
        "removed": [node.id for node in old.nodes if node.id not in after],
        "changed": changed,
        "edges_added": [list(edge) for edge in sorted(edges_after - edges_before)],
        "edges_removed": [list(edge) for edge in sorted(edges_before - edges_after)],
        "envelope": envelope,
    }


def descendants(plan: Plan, roots: Iterable[str]) -> set[str]:
    """``roots`` and every node that depends on one of them, transitively (deps, refs, and checks are all deps)."""
    found = set(roots)
    for node in plan.nodes:  # declaration order is topological
        if any(dep in found for dep in node.deps) or any(check in found for check in node.checks):
            found.add(node.id)
    return found


def frozen_problems(old: Plan, new: Plan, done: Iterable[str]) -> list[str]:
    """Every frozen field of a DONE node that the new plan changes (a removed DONE node is not a change here)."""
    after = {node.id: node for node in new.nodes}
    problems = []
    for node in old.nodes:
        if node.id not in done or node.id not in after:
            continue
        left, right = node.as_dict(), after[node.id].as_dict()
        for name in FROZEN_FIELDS:
            if left[name] != right[name]:
                problems.append(f"DONE node {node.id} changes {name}")
    return problems


def patch_plan(old: Plan, replaced: set[str], replacements: Sequence[Node], version: int) -> Plan:
    """R3: drop ``replaced`` (failed nodes and descendants) and insert ``replacements`` where the first one stood."""
    kept = [node for node in old.nodes if node.id not in replaced]
    first = next((index for index, node in enumerate(old.nodes) if node.id in replaced), len(old.nodes))
    position = sum(1 for node in old.nodes[:first] if node.id not in replaced)
    nodes = kept[:position] + list(replacements) + kept[position:]
    return Plan(version, old.goal, tuple(nodes), old.budget)


def patch_problems(old: Plan, new: Plan, replaced: set[str], done: Iterable[str]) -> list[str]:
    """R3 locality: only the replaced set may change, DONE nodes are kept unchanged, and no new id shadows a kept one."""
    done = set(done)
    problems = [f"R3 cannot replace DONE node {node_id}" for node_id in sorted(replaced & done)]
    before = {node.id: node for node in old.nodes}
    after = {node.id: node for node in new.nodes}
    for node_id, node in before.items():
        if node_id in replaced:
            continue
        if node_id not in after:
            problems.append(f"R3 removed {node_id}, which is outside the failed subgraph")
        elif after[node_id].as_dict() != node.as_dict():
            problems.append(f"R3 changed {node_id}, which is outside the failed subgraph")
    return problems + frozen_problems(old, new, done)


def map_refs(node: Node, mapping: Mapping[str, str]) -> Node:
    """``node`` with every dep, check, and ref source renamed through ``mapping``."""
    def ref(argument: Argument) -> Argument:
        if argument.ref is None or argument.ref.node not in mapping:
            return argument
        return replace(argument, ref=Ref(mapping[argument.ref.node], argument.ref.pointer, argument.ref.many))

    return replace(node, args=tuple(ref(argument) for argument in node.args),
                   deps=tuple(mapping.get(dep, dep) for dep in node.deps),
                   checks=tuple(mapping.get(check, check) for check in node.checks))


def reuse_problems(old: Plan, new: Plan, bindings: Sequence[ReuseBinding], done_results: Mapping[str, Any],
                   artifacts: Any) -> list[str]:
    """R4 reuse validation (module docstring). ``done_results`` maps old node ids to their DONE ``NodeResult``."""
    problems: list[str] = []
    before = {node.id: node for node in old.nodes}
    after = {node.id: node for node in new.nodes}
    inverse = {binding.node: binding.reuse_of for binding in bindings}
    seen_new, seen_old = set(), set()
    for binding in bindings:
        if binding.node in seen_new or binding.reuse_of in seen_old:
            problems.append(f"{binding.node}: a node or a DONE result is bound twice")
            continue
        seen_new.add(binding.node)
        seen_old.add(binding.reuse_of)
        target, source = after.get(binding.node), before.get(binding.reuse_of)
        result = done_results.get(binding.reuse_of)
        if target is None or source is None:
            problems.append(f"{binding.node}: reuse names a node that does not exist")
            continue
        if result is None or not result.done or result.output is None:
            problems.append(f"{binding.node}: {binding.reuse_of} is not DONE")
            continue
        if result.result_sha256 != binding.result_sha256:
            problems.append(f"{binding.node}: the bound result hash differs from {binding.reuse_of}'s")
        try:
            artifacts.verify(result.output)
        except Exception:  # noqa: BLE001 - any unreadable artifact makes the binding invalid
            problems.append(f"{binding.node}: {binding.reuse_of}'s output artifact does not verify")
        left, right = source.as_dict(), map_refs(target, inverse).as_dict()
        for name in REUSE_FIELDS + ("args",):
            if left[name] != right[name]:
                problems.append(f"{binding.node}: {name} differs from {binding.reuse_of}")
        for dep in target.deps:
            if dep not in inverse:
                problems.append(f"{binding.node}: dependency {dep} is not itself a reused DONE node")
    return problems


def repair_locality(done_before: Iterable[str], retained: Iterable[str]) -> float | None:
    before = set(done_before)
    if not before:
        return None
    return len(before & set(retained)) / len(before)


@dataclass(frozen=True)
class PlanVersion:
    """One immutable plan revision produced by a repair (module docstring)."""

    planning_id: str
    decision_index: int
    plan: Plan
    parent_version: int
    parent_sha256: str
    cause: str
    failed_nodes: tuple[str, ...]
    diff: Mapping[str, Any]
    reuse: tuple[ReuseBinding, ...]
    group: Mapping[str, Any] | None
    accepted: bool
    diagnostics: tuple[Mapping[str, Any], ...]
    approval: tuple[Mapping[str, Any], ...] | None = None

    @property
    def plan_version(self) -> int:
        return self.plan.plan_version

    def record(self, unit_id: str) -> dict[str, Any]:
        return {"unit_id": unit_id, "planning_id": self.planning_id, "decision_index": self.decision_index,
                "plan_version": self.plan_version, "parent_version": self.parent_version,
                "parent_sha256": self.parent_sha256, "plan_sha256": self.plan.sha256, "plan": self.plan.as_dict(),
                "cause": self.cause, "failed_nodes": list(self.failed_nodes), "diff": dict(self.diff),
                "reuse": [binding.as_dict() for binding in self.reuse],
                "group": dict(self.group) if self.group is not None else None, "accepted": self.accepted,
                "diagnostics": [dict(item) for item in self.diagnostics],
                "approval": [dict(item) for item in self.approval] if self.approval is not None else None}


__all__ = [
    "FROZEN_FIELDS",
    "PlanVersion",
    "REUSE_FIELDS",
    "ReuseBinding",
    "descendants",
    "frozen_problems",
    "map_refs",
    "patch_plan",
    "patch_problems",
    "repair_locality",
    "reuse_problems",
    "structural_diff",
]
