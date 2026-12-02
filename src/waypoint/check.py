"""PlanCheck: pure, deterministic, all-pass static checking of one PlanIR candidate.

``PlanCheck.check(candidate, registry, task_policy, task_budget)`` reads only
its arguments (no model, tool, file, clock, network, or environment) and runs
every applicable pass, returning all diagnostics sorted by pass, node position,
field, and code rather than stopping at the first convenient error:

1. **envelope** – the closed schema (exact fields and JSON types), plan
   revision, bounds (bytes, counts, budget ranges, total size), safe unique ids
   and names, legal node kinds, exactly one of ``literal_json``/``ref``,
   non-empty goals, and no secret-like text.
2. **graph** – deps exist, are unique, refer only to earlier nodes, and form an
   acyclic graph (cycles are reported per strongly connected component); a
   deterministic topological order, the graph depth, and orphan nodes
   (no deps, no dependents, never checked) are reported.
3. **references** – every ref names a direct dependency, one of its declared
   outputs, and a valid RFC 6901 pointer; at most one ``many`` ref per node
   keeps fan-out cardinality explicit.
4. **types** – literals are bounded strict JSON validated against the tool's
   argument schema and then the whole literal argument object against
   ``registry.validator(tool)``; refs are typed through properties and items of
   the source output (``registry.result_schema`` for tools, reviewed declared
   schemas for subtasks) and must be compatible with the destination argument;
   required arguments must be supplied; postconditions are typed.
5. **effects** – each tool node is compared with its reviewed
   ``WaypointToolContract`` (itself checked against ``ToolPolicy`` and
   ``SecuritySpec``): effect, resource label, and applicable checks for
   irreversible nodes. A subtask is never irreversible.
6. **ordering** – every named check is an ancestor of the node it justifies.
7. **policy** – the whole-plan Bulkhead preflight (``waypoint.preflight``).
8. **budget** – planner calls and tokens already spent plus upper bounds for
   execution (a fan-out of unknown size counts ``max_fanout`` instances; a
   subtask counts ``subtask_max_steps`` model calls) must fit the plan's own
   caps, which must fit the task's. Over-budget plans are rejected, never
   trimmed.

The candidate is accepted only with no diagnostic at all. ``evaluate_plan_fixture``
runs a committed planted-defect fixture and requires the exact
``(code, node_id, field)`` set it declares.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from bulkhead.manifest import Bounds
from bulkhead.policy import TaskPolicy, ToolRule
from steadyhand.registry import SteadyhandRegistry
from steadyhand.security import store_task_policy
from toolsmith.grammar import SchemaNotSupportedError
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .plan_schema import schema_problems
from .planir import (
    BUDGET_CEILINGS,
    BUDGET_FIELDS,
    BUDGET_FLOORS,
    DIAGNOSTIC_CODES,
    ID_PATTERN,
    MAX_ARGS,
    MAX_CHECKS,
    MAX_DEPS,
    MAX_DESCRIPTION_BYTES,
    MAX_GOAL_BYTES,
    MAX_GRAPH_DEPTH,
    MAX_NODE_GOAL_BYTES,
    MAX_NODES,
    MAX_OUTPUTS,
    MAX_PLAN_BYTES,
    MAX_SCHEMA_BYTES,
    MAX_SCHEMA_DEPTH,
    MAX_TEXT_BYTES,
    NAME_PATTERN,
    PASSES,
    TOOL_OUTPUT,
    Diagnostic,
    LiteralError,
    Plan,
    PlanIRError,
    decode_bounded_json,
    utf8_len,
)
from .preflight import PreflightContext, PreflightReport, planning_task_policy, preflight
from .tasks import MAX_CALLS_PER_STEP, find_secrets, registry_for
from .tool_contracts import REF_KEY, RESOURCE_KINDS, contract_for, contract_problems
from .types_check import (
    PointerError,
    SelectError,
    array_of,
    check_output_schema,
    compatible,
    inline_refs,
    items_for_fanout,
    nullable_inner,
    parse_pointer,
    select,
    type_name,
)

DEFAULT_MAX_FANOUT = 8
MAX_RECORDED_DIAGNOSTICS = 128  # waypoint.journal refuses longer lists; diagnostic_count keeps the full total
DEFAULT_LLM_CALL_WALL_S = 60
DEFAULT_TOOL_WALL_S = 5
PROMPT_TOKENS_PER_CALL = 8192


@dataclass(frozen=True)
class TaskBudget:
    """The task's hard ceilings for one planned run, and the per-unit bounds used for unknown estimates."""

    max_llm_calls: int
    max_tool_calls: int
    max_wall_s: int
    max_replans: int
    max_prompt_tokens: int
    max_completion_tokens: int
    max_fanout: int = DEFAULT_MAX_FANOUT
    prompt_tokens_per_call: int = PROMPT_TOKENS_PER_CALL
    completion_tokens_per_call: int = 512
    llm_call_wall_s: int = DEFAULT_LLM_CALL_WALL_S
    subtask_max_steps: int = 4
    finalizer_calls: int = 1

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"TaskBudget.{name} must be a non-negative integer")

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TaskBudget:
        names = set(cls.__dataclass_fields__)
        if set(value) != names:
            raise ValueError(f"a task budget has exactly the fields {sorted(names)}")
        return cls(**value)

    @classmethod
    def for_steps(cls, max_steps: int, *, max_tokens: int = 512, max_wall_s: int = 900, max_replans: int = 3,
                  max_fanout: int = DEFAULT_MAX_FANOUT) -> TaskBudget:
        """Part 1's per-unit ceilings for a task of ``max_steps``: ``2 * max_steps + 2`` model calls across purposes,
        ``MAX_CALLS_PER_STEP`` tool calls per step, and the ReAct token budgets (planner tokens count against them)."""
        return cls(max_llm_calls=2 * max_steps + 2, max_tool_calls=max_steps * MAX_CALLS_PER_STEP, max_wall_s=max_wall_s,
                   max_replans=max_replans, max_prompt_tokens=max_steps * PROMPT_TOKENS_PER_CALL,
                   max_completion_tokens=(2 * max_steps + 2) * max_tokens, max_fanout=max_fanout,
                   completion_tokens_per_call=max_tokens)


def task_budget_for(task: Any, *, max_tokens: int = 512, **options: Any) -> TaskBudget:
    return TaskBudget.for_steps(task.max_steps, max_tokens=max_tokens, **options)


@dataclass(frozen=True)
class Spent:
    """Model work already done for this candidate (planner calls and tokens): exact, recorded, deterministic."""

    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class CheckResult:
    accepted: bool
    diagnostics: tuple[Diagnostic, ...]
    plan: Plan | None
    plan_sha256: str | None
    topo_order: tuple[str, ...] | None
    orphans: tuple[str, ...] = ()
    preflight: PreflightReport | None = None
    estimates: dict[str, Any] = field(default_factory=dict)

    def codes(self) -> list[str]:
        return [diagnostic.code for diagnostic in self.diagnostics]

    def keys(self) -> Counter:
        return Counter((d.code, d.node_id, d.field) for d in self.diagnostics)

    @property
    def secret_like(self) -> bool:
        return any(diagnostic.code == "secret_like_value" for diagnostic in self.diagnostics)

    def visible_diagnostics(self) -> tuple[Diagnostic, ...]:
        """What may be recorded or fed back: everything, unless the candidate holds secret-like text, in which case only
        that finding (other messages, ids, and orders could echo the text)."""
        if self.secret_like:
            return tuple(diagnostic for diagnostic in self.diagnostics if diagnostic.code == "secret_like_value")
        return self.diagnostics

    def record(self) -> dict[str, Any]:
        """The semantic fields of a ``plan_checked`` record (the first ``MAX_RECORDED_DIAGNOSTICS`` diagnostics)."""
        if self.secret_like:
            return {"plan_sha256": self.plan_sha256, "accepted": False,
                    "diagnostics": [diagnostic.as_dict() for diagnostic in self.visible_diagnostics()],
                    "diagnostic_count": len(self.diagnostics), "topo_order": None, "orphans": [], "estimates": {}}
        return {
            "plan_sha256": self.plan_sha256,
            "accepted": self.accepted,
            "diagnostics": [diagnostic.as_dict() for diagnostic in self.diagnostics[:MAX_RECORDED_DIAGNOSTICS]],
            "diagnostic_count": len(self.diagnostics),
            "topo_order": list(self.topo_order) if self.topo_order is not None else None,
            "orphans": list(self.orphans),
            "estimates": dict(self.estimates),
        }


def _schema_message(error: Exception) -> str:
    pointer = getattr(error, "pointer", None) or ""
    keyword = getattr(error, "keyword", None)
    return f"unsupported at {pointer or '/'}" + (f" (keyword {keyword})" if keyword else "")


class _Checker:
    def __init__(self, plan: Plan, registry: SteadyhandRegistry, context: PreflightContext, budget: TaskBudget,
                 spent: Spent, round: int, expected_version: int, done: frozenset[str] = frozenset()) -> None:
        self.plan, self.registry, self.context, self.budget, self.spent = plan, registry, context, budget, spent
        self.round, self.expected_version = round, expected_version
        self.done = done  # part 4 plan versions: retained DONE nodes are already in ``spent``
        self.plan_sha256 = plan.sha256
        self.positions = plan.index_of()
        self.found: list[tuple[int, Diagnostic]] = []
        self.valid_refs: dict[tuple[int, int], tuple[int, tuple[str, ...]]] = {}
        self.post_tokens: dict[int, tuple[str, ...]] = {}
        self.ref_types: dict[tuple[str, str], Mapping[str, Any] | None] = {}
        self.skip_preflight: set[str] = set()
        self.unknown_outputs: set[int] = set()
        self.parents: dict[int, set[int]] = {index: set() for index in range(len(plan.nodes))}
        self.topo: tuple[str, ...] | None = None
        self.orphans: tuple[str, ...] = ()
        self.estimates: dict[str, Any] = {}

    def add(self, code: str, index: int | None, field_name: str, message: str, related: Sequence[str] = ()) -> None:
        node_id = self.plan.nodes[index].id if index is not None else None
        self.found.append((-1 if index is None else index,
                           Diagnostic(code, node_id, field_name, message, tuple(related), self.plan_sha256, self.round)))

    def is_tool(self, index: int) -> bool:
        node = self.plan.nodes[index]
        return node.kind == "tool" and node.tool is not None and node.tool in self.registry

    def run(self) -> None:
        self.envelope()
        self.graph()
        self.references()
        self.types()
        self.effects()
        self.ordering()
        self.policy()
        self.budget_pass()

    # 1. Envelope

    def bounded(self, text: str | None, limit: int, index: int | None, field_name: str, what: str) -> None:
        if text is not None and utf8_len(text) > limit:
            self.add("bounds_exceeded", index, field_name, f"{what} is longer than {limit} bytes")

    def envelope(self) -> None:
        plan = self.plan
        if plan.plan_version != self.expected_version:
            self.add("plan_version", None, "/plan_version", f"plan_version must be {self.expected_version} for this revision")
        if not plan.goal.strip():
            self.add("empty_goal", None, "/goal", "the plan goal is empty")
        self.bounded(plan.goal, MAX_GOAL_BYTES, None, "/goal", "the plan goal")
        if not plan.nodes:
            self.add("bounds_exceeded", None, "/nodes", "a plan needs at least one node")
        if len(plan.nodes) > MAX_NODES:
            self.add("bounds_exceeded", None, "/nodes", f"a plan has at most {MAX_NODES} nodes")
        for name in BUDGET_FIELDS:
            value = getattr(plan.budget, name)
            if not BUDGET_FLOORS[name] <= value <= BUDGET_CEILINGS[name]:
                self.add("bounds_exceeded", None, f"/budget/{name}",
                         f"{name} must be between {BUDGET_FLOORS[name]} and {BUDGET_CEILINGS[name]}")
        text = plan.canonical_json()
        if utf8_len(text) > MAX_PLAN_BYTES:
            self.add("bounds_exceeded", None, "", f"the canonical plan is larger than {MAX_PLAN_BYTES} bytes")
        if find_secrets(text):
            self.add("secret_like_value", None, "", "the plan contains secret-like text; it is never recorded or run")
        seen: dict[str, int] = {}
        for index, node in enumerate(plan.nodes):
            base = f"/nodes/{index}"
            if not ID_PATTERN.fullmatch(node.id):
                self.add("bad_id", index, f"{base}/id", "a node id is 1-32 of [a-z0-9_] starting with a letter")
            if node.id in seen:
                self.add("duplicate_id", index, f"{base}/id", f"node id {node.id} is already used", [node.id])
            seen.setdefault(node.id, index)
            if not node.goal.strip():
                self.add("empty_goal", index, f"{base}/goal", "the node goal is empty")
            self.bounded(node.goal, MAX_NODE_GOAL_BYTES, index, f"{base}/goal", "the node goal")
            self.bounded(node.tool, MAX_TEXT_BYTES, index, f"{base}/tool", "the tool name")
            self.bounded(node.resource, MAX_TEXT_BYTES, index, f"{base}/resource", "the resource label")
            if node.kind == "tool" and node.tool is None:
                self.add("kind_mismatch", index, f"{base}/tool", "a tool node names a registered tool")
            if node.kind == "subtask" and node.tool is not None:
                self.add("kind_mismatch", index, f"{base}/tool", "a subtask node has tool null")
            for name, items, limit in (("args", node.args, MAX_ARGS), ("deps", node.deps, MAX_DEPS),
                                       ("checks", node.checks, MAX_CHECKS), ("outputs", node.outputs, MAX_OUTPUTS)):
                if len(items) > limit:
                    self.add("bounds_exceeded", index, f"{base}/{name}", f"a node has at most {limit} {name}")
            names: set[str] = set()
            for position, argument in enumerate(node.args):
                where = f"{base}/args/{position}"
                if not NAME_PATTERN.fullmatch(argument.name):
                    self.add("bad_name", index, f"{where}/name", "an argument name is an identifier of at most 64 characters")
                elif argument.name in names:
                    self.add("duplicate_argument", index, f"{where}/name", f"argument {argument.name} is given twice")
                names.add(argument.name)
                if (argument.literal_json is None) == (argument.ref is None):
                    self.add("argument_form", index, where, f"argument {argument.name[:64]} needs exactly one of literal_json and ref")
            outputs: set[str] = set()
            for position, output in enumerate(node.outputs):
                where = f"{base}/outputs/{position}/name"
                if not ID_PATTERN.fullmatch(output.name):
                    self.add("bad_name", index, where, "an output name is 1-32 of [a-z0-9_] starting with a letter")
                elif output.name in outputs:
                    self.add("duplicate_output", index, where, f"output {output.name} is declared twice")
                outputs.add(output.name)
            if len(set(node.alternatives)) != len(node.alternatives):
                self.add("duplicate_alternative", index, f"{base}/alternatives", "an alternative is listed twice")
            if node.post is not None:
                self.bounded(node.post.description, MAX_DESCRIPTION_BYTES, index, f"{base}/post/description",
                             "the postcondition description")

    # 2. Graph

    def graph(self) -> None:
        plan, positions = self.plan, self.positions
        edges: dict[int, set[int]] = {index: set() for index in range(len(plan.nodes))}  # dependency -> dependents
        ordered = True
        for index, node in enumerate(plan.nodes):
            seen: set[str] = set()
            for position, dep in enumerate(node.deps):
                where = f"/nodes/{index}/deps/{position}"
                if dep in seen:
                    self.add("duplicate_dep", index, where, f"dependency {dep[:64]} is listed twice", [dep])
                    continue
                seen.add(dep)
                if dep == node.id:
                    self.add("cycle", index, where, f"{node.id} depends on itself", [node.id])
                    ordered = False
                    continue
                if dep not in positions:
                    self.add("dangling_ref", index, where, f"{node.id} depends on {dep[:64]}, which does not exist", [dep])
                    ordered = False
                    continue
                if positions[dep] > index:
                    self.add("forward_ref", index, where, f"{node.id} depends on {dep}, which is declared later", [dep])
                    ordered = False
                edges[positions[dep]].add(index)
                if positions[dep] < index:
                    self.parents[index].add(positions[dep])
            for position, check in enumerate(node.checks):
                if check not in positions:
                    self.add("dangling_ref", index, f"/nodes/{index}/checks/{position}",
                             f"{node.id} names check {check[:64]}, which does not exist", [check])
        for component in _cycles(edges):
            first = min(component)
            self.add("cycle", first, f"/nodes/{first}/deps", "these nodes depend on each other in a cycle",
                     [plan.nodes[i].id for i in component])
            ordered = False
        duplicates = len(positions) != len(plan.nodes)
        if ordered and not duplicates:
            order, depth = _topological(edges, len(plan.nodes))
            self.topo = tuple(plan.nodes[i].id for i in order)
            if depth > MAX_GRAPH_DEPTH:
                self.add("bounds_exceeded", None, "/nodes", f"the longest dependency chain exceeds {MAX_GRAPH_DEPTH} nodes")
        if len(plan.nodes) > 1:
            checked = {check for node in plan.nodes for check in node.checks}
            referenced = {argument.ref.node for node in plan.nodes for argument in node.args if argument.ref is not None}
            self.orphans = tuple(node.id for index, node in enumerate(plan.nodes)
                                 if not node.deps and not edges[index] and node.id not in checked | referenced)

    def ancestors(self, index: int) -> set[int]:
        found: set[int] = set()
        stack = list(self.parents[index])
        while stack:
            current = stack.pop()
            if current not in found:
                found.add(current)
                stack.extend(self.parents[current])
        return found

    # 3. References

    def output_names(self, index: int) -> set[str]:
        node = self.plan.nodes[index]
        return {TOOL_OUTPUT} if node.kind == "tool" else {output.name for output in node.outputs}

    def references(self) -> None:
        plan, positions = self.plan, self.positions
        for index, node in enumerate(plan.nodes):
            many = 0
            for position, argument in enumerate(node.args):
                if argument.ref is None:
                    continue
                ref, where = argument.ref, f"/nodes/{index}/args/{position}/ref"
                if ref.node not in positions:
                    self.add("dangling_ref", index, f"{where}/node", f"{node.id} refers to {ref.node[:64]}, which does not exist",
                             [ref.node])
                    continue
                if ref.node == node.id or ref.node not in node.deps:
                    self.add("ref_not_dep", index, f"{where}/node", f"{node.id} refers to {ref.node}, which is not a direct dependency",
                             [ref.node])
                try:
                    tokens = parse_pointer(ref.pointer)
                except PointerError as exc:
                    self.add("bad_pointer", index, f"{where}/pointer", f"not an RFC 6901 pointer: {exc}", [ref.node])
                    continue
                if not tokens:
                    self.add("bad_pointer", index, f"{where}/pointer", "a ref pointer starts with the output name", [ref.node])
                    continue
                source = positions[ref.node]
                if tokens[0] not in self.output_names(source):
                    self.add("unknown_output", index, f"{where}/pointer",
                             f"{ref.node} declares no output named {tokens[0][:40]}", [ref.node])
                    continue
                if ref.many:
                    many += 1
                if ref.node != node.id:
                    self.valid_refs[(index, position)] = (source, tokens)
            if many > 1:
                self.add("fanout_ambiguous", index, f"/nodes/{index}/args", "a node may fan out over at most one ref")
            if node.post is not None:
                where = f"/nodes/{index}/post/pointer"
                try:
                    tokens = parse_pointer(node.post.pointer)
                except PointerError as exc:
                    self.add("bad_pointer", index, where, f"not an RFC 6901 pointer: {exc}")
                    continue
                if not tokens:
                    if node.post.check != "judge":
                        self.add("bad_pointer", index, where, "only a judge postcondition may use the empty pointer")
                    continue
                if tokens[0] not in self.output_names(index):
                    self.add("unknown_output", index, where, f"{node.id} declares no output named {tokens[0][:40]}")
                    continue
                self.post_tokens[index] = tokens

    # 4. Types

    def own_outputs(self, index: int) -> dict[str, Mapping[str, Any] | None]:
        node = self.plan.nodes[index]
        base = f"/nodes/{index}"
        if node.kind == "tool":
            if node.tool is None or node.tool not in self.registry:
                self.unknown_outputs.add(index)  # the root cause is reported once; refs into it are not re-reported
            if node.tool is not None and node.tool not in self.registry:
                self.add("unknown_tool", index, f"{base}/tool", f"{node.tool[:64]} is not a registered tool")
            if node.outputs:
                self.add("output_override", index, f"{base}/outputs",
                         "a tool node's output type comes from the registry; declare no outputs")
            schema = self.registry.result_schema(node.tool) if node.tool is not None and node.tool in self.registry else None
            try:
                return {TOOL_OUTPUT: inline_refs(schema) if schema is not None else None}
            except SelectError:
                return {TOOL_OUTPUT: None}
        outputs: dict[str, Mapping[str, Any] | None] = {}
        for position, output in enumerate(node.outputs):
            where = f"{base}/outputs/{position}/schema_json"
            try:
                value = decode_bounded_json(output.schema_json, max_bytes=MAX_SCHEMA_BYTES, max_depth=2 * MAX_SCHEMA_DEPTH + 2)
                outputs.setdefault(output.name, check_output_schema(value))
            except LiteralError as exc:
                self.add("invalid_output_schema", index, where, f"output {output.name[:40]} schema {exc}")
                outputs.setdefault(output.name, None)
            except SchemaNotSupportedError as exc:
                self.add("invalid_output_schema", index, where,
                         f"output {output.name[:40]} schema is outside the reviewed subset: {_schema_message(exc)}")
                outputs.setdefault(output.name, None)
        return outputs

    def types(self) -> None:
        plan = self.plan
        own = [self.own_outputs(index) for index in range(len(plan.nodes))]
        fanned = [any(argument.ref is not None and argument.ref.many for argument in node.args) for node in plan.nodes]
        visible = [{name: (array_of(schema) if fanned[index] and schema is not None else schema)
                    for name, schema in own[index].items()} for index in range(len(plan.nodes))]
        for index, node in enumerate(plan.nodes):
            base = f"/nodes/{index}"
            known = self.is_tool(index)
            parameters = self.registry.get(node.tool).parameters if known else {}
            properties = parameters.get("properties", {})
            literals: dict[str, Any] = {}
            reported: set[str] = set()
            provided: set[str] = set()
            for position, argument in enumerate(node.args):
                where = f"{base}/args/{position}"
                provided.add(argument.name)
                if (argument.literal_json is None) == (argument.ref is None):
                    reported.add(argument.name)
                    continue
                if known and argument.name not in properties:
                    self.add("unknown_argument", index, f"{where}/name", f"{node.tool} has no argument {argument.name[:64]}")
                    reported.add(argument.name)
                    continue
                destination = properties.get(argument.name) if known else None
                if argument.literal_json is not None:
                    try:
                        value = decode_bounded_json(argument.literal_json)
                    except LiteralError as exc:
                        self.add("invalid_literal", index, f"{where}/literal_json", f"the literal for {argument.name} {exc}")
                        reported.add(argument.name)
                        continue
                    literals[argument.name] = value
                    if destination is not None and not Draft202012Validator(destination).is_valid(value):
                        self.add("type_mismatch", index, f"{where}/literal_json",
                                 f"the literal for {argument.name} is not a valid {type_name(destination)}")
                        reported.add(argument.name)
                    continue
                selected = self.ref_type(index, position, visible, where)
                self.ref_types[(node.id, argument.name)] = selected
                if selected is None:
                    reported.add(argument.name)
                    continue
                if destination is not None:
                    reason = compatible(selected, destination)
                    if reason is not None:
                        self.add("type_mismatch", index, f"{where}/ref",
                                 f"{argument.name}: {reason}", [argument.ref.node] if argument.ref else ())
                        reported.add(argument.name)
            if known:
                missing = [name for name in parameters.get("required", ()) if name not in provided]
                if missing:
                    self.add("missing_argument", index, f"{base}/args", f"{node.tool} requires {missing}")
                for error in Draft202012Validator(parameters).iter_errors(literals):
                    if error.validator == "required":
                        continue  # supplied by refs or reported as missing_argument
                    name = str(error.absolute_path[0]) if error.absolute_path else None
                    if name in reported or (name is None and error.validator == "additionalProperties"):
                        continue
                    self.add("type_mismatch", index, f"{base}/args",
                             f"the literal arguments do not satisfy {node.tool}'s schema ({error.validator})")
            self.postcondition(index, own[index])

    def ref_type(self, index: int, position: int, visible: list[dict[str, Mapping[str, Any] | None]],
                 where: str) -> Mapping[str, Any] | None:
        entry = self.valid_refs.get((index, position))
        if entry is None:
            return None
        source, tokens = entry
        ref = self.plan.nodes[index].args[position].ref
        assert ref is not None
        if source in self.unknown_outputs:
            return None
        schema = visible[source].get(tokens[0])
        if schema is None:
            self.add("unsupported_type", index, f"{where}/ref/pointer",
                     f"{ref.node}'s output {tokens[0]} has no known or supported type", [ref.node])
            return None
        try:
            selected = select(schema, tokens[1:])
        except SelectError as exc:
            self.add(exc.code, index, f"{where}/ref/pointer", f"{ref.node}: {exc}", [ref.node])
            return None
        if ref.many:
            try:
                selected = items_for_fanout(selected)
            except SelectError as exc:
                self.add("fanout_invalid", index, f"{where}/ref/many", f"{ref.node}: {exc}", [ref.node])
                return None
        return selected

    def postcondition(self, index: int, outputs: Mapping[str, Mapping[str, Any] | None]) -> None:
        node = self.plan.nodes[index]
        post = node.post
        if post is None:
            return
        base = f"/nodes/{index}/post"
        if post.check == "judge":
            if post.value_json is not None:
                self.add("invalid_postcondition", index, f"{base}/value_json", "a judge postcondition has value_json null")
            if not post.description.strip():
                self.add("invalid_postcondition", index, f"{base}/description", "a judge postcondition needs a description")
            return
        needs_value = post.check in ("equals", "not_equals")
        if needs_value != (post.value_json is not None):
            self.add("invalid_postcondition", index, f"{base}/value_json",
                     f"{post.check} {'needs' if needs_value else 'takes no'} value_json")
            return
        tokens = self.post_tokens.get(index)
        if tokens is None or index in self.unknown_outputs:
            return
        schema = outputs.get(tokens[0])
        if schema is None:
            self.add("unsupported_type", index, f"{base}/pointer", f"output {tokens[0]} has no known or supported type")
            return
        try:
            selected = select(schema, tokens[1:])
        except SelectError as exc:
            self.add(exc.code, index, f"{base}/pointer", str(exc))
            return
        if post.check == "non_empty":
            inner = nullable_inner(selected) or selected
            if inner.get("type") not in ("array", "string", "object"):
                self.add("type_mismatch", index, f"{base}/pointer", f"non_empty needs an array, string, or object, not {type_name(selected)}")
        if needs_value:
            try:
                value = decode_bounded_json(post.value_json or "")
            except LiteralError as exc:
                self.add("invalid_literal", index, f"{base}/value_json", f"the postcondition value {exc}")
                return
            if not Draft202012Validator(dict(selected)).is_valid(value):
                self.add("type_mismatch", index, f"{base}/value_json", f"the postcondition value is not a valid {type_name(selected)}")

    # 5. Effects and resources

    def effects(self) -> None:
        for index, node in enumerate(self.plan.nodes):
            base = f"/nodes/{index}"
            if node.kind == "subtask":
                if node.effect == "irreversible":
                    self.add("effect_mismatch", index, f"{base}/effect",
                             "a subtask cannot be irreversible; irreversible effects are explicit tool nodes")
                elif node.effect == "write":
                    if node.resource is None:
                        self.add("missing_resource", index, f"{base}/resource", "a writing subtask names the resource it changes")
                    elif ":" not in node.resource or node.resource.split(":", 1)[0] not in RESOURCE_KINDS:
                        self.add("resource_mismatch", index, f"{base}/resource",
                                 f"a resource label is <kind>:<key> with a reviewed kind {sorted(RESOURCE_KINDS)}")
                self.check_nodes(index, irreversible=False, check_tools=None)
                continue
            if not self.is_tool(index):
                self.skip_preflight.add(node.id)
                continue
            contract = contract_for(node.tool)
            if contract is None:
                self.add("missing_contract", index, f"{base}/tool", f"{node.tool} has no reviewed Waypoint contract")
                self.skip_preflight.add(node.id)
                continue
            problems = contract_problems(contract, self.registry)
            if problems:  # reported, but Bulkhead still decides the node (a missing spec is its DENY, not ours)
                self.add("contract_mismatch", index, f"{base}/tool", problems[0])
            if contract.effect.value != node.effect:
                self.add("effect_mismatch", index, f"{base}/effect",
                         f"{node.tool} is reviewed as {contract.effect.value}; the node declares {node.effect}")
                self.skip_preflight.add(node.id)
            arguments: dict[str, Any] = {}
            for argument in node.args:
                if argument.ref is not None and argument.literal_json is None:
                    arguments[argument.name] = REF_KEY
                elif argument.literal_json is not None:
                    try:
                        arguments[argument.name] = decode_bounded_json(argument.literal_json)
                    except LiteralError:
                        pass
            expected = contract.expected_resource(arguments)
            if contract.effect.value != "read" and node.resource is None:
                self.add("missing_resource", index, f"{base}/resource",
                         f"{node.tool} writes {contract.resource_kind}; the node must name its resource")
            elif node.resource is not None and expected is not None and node.resource != expected:
                key = contract.resource_arg or "its fixed key"
                self.add("resource_mismatch", index, f"{base}/resource",
                         f"the label must be {contract.resource_kind}:<{key}> ('*' when {key} comes from a ref)")
            if contract.irreversible and not node.checks:
                self.add("irreversible_unchecked", index, f"{base}/checks",
                         f"{node.tool} is irreversible: name an upstream check from {list(contract.check_tools)}")
            self.check_nodes(index, irreversible=contract.irreversible, check_tools=contract.check_tools)

    def check_nodes(self, index: int, *, irreversible: bool, check_tools: Sequence[str] | None) -> None:
        node = self.plan.nodes[index]
        for position, check in enumerate(node.checks):
            source = self.positions.get(check)
            if source is None:
                continue
            target = self.plan.nodes[source]
            applicable = target.post is not None and target.effect == "read" and source != index
            if irreversible:
                applicable = applicable and ((target.kind == "tool" and target.tool in (check_tools or ()))
                                             or target.kind == "subtask")
            if not applicable:
                needs = f" and be one of {list(check_tools or ())}" if irreversible else ""
                self.add("check_not_applicable", index, f"/nodes/{index}/checks/{position}",
                         f"check {check} must be a read with a postcondition{needs}", [check])

    # 6. Ordering

    def ordering(self) -> None:
        for index, node in enumerate(self.plan.nodes):
            if not node.checks:
                continue
            upstream = self.ancestors(index)
            contract = contract_for(node.tool) if node.kind == "tool" else None
            irreversible = node.effect == "irreversible" or (contract is not None and contract.irreversible)
            for position, check in enumerate(node.checks):
                source = self.positions.get(check)
                if source is None or source in upstream:
                    continue
                code = "irreversible_before_verify" if irreversible else "check_not_upstream"
                self.add(code, index, f"/nodes/{index}/checks/{position}",
                         f"{node.id} must run after its check {check}; make {check} an ancestor through deps", [check])

    # 7. Policy

    def policy(self) -> None:
        self.report = preflight(self.plan, self.registry, self.context, plan_sha256=self.plan_sha256, round=self.round,
                                ref_types=self.ref_types, skip=sorted(self.skip_preflight))
        positions = self.positions
        for diagnostic in self.report.diagnostics:
            index = positions.get(diagnostic.node_id) if diagnostic.node_id is not None else None
            self.found.append((-1 if index is None else index, diagnostic))

    # 8. Budget

    def budget_pass(self) -> None:
        plan, budget, spent = self.plan, self.budget, self.spent
        tool_calls = subtask_instances = 0
        tool_wall = 0
        for node in plan.nodes:
            if node.id in self.done:
                continue
            instances = budget.max_fanout if any(a.ref is not None and a.ref.many for a in node.args) else 1
            if node.kind == "tool":
                tool_calls += instances
                timeout = self.registry.policy(node.tool).timeout_s if node.tool in self.registry else DEFAULT_TOOL_WALL_S
                tool_wall += instances * int(-(-timeout // 1))
            else:
                subtask_instances += instances
        subtask_steps = subtask_instances * budget.subtask_max_steps
        tool_calls += subtask_steps * MAX_CALLS_PER_STEP
        tool_wall += subtask_steps * MAX_CALLS_PER_STEP * DEFAULT_TOOL_WALL_S
        executor_llm = subtask_steps + budget.finalizer_calls
        llm_calls = spent.llm_calls + executor_llm
        prompt_tokens = spent.prompt_tokens + executor_llm * budget.prompt_tokens_per_call
        completion_tokens = spent.completion_tokens + executor_llm * budget.completion_tokens_per_call
        executor_wall = executor_llm * budget.llm_call_wall_s + tool_wall
        wall = executor_wall + spent.llm_calls * budget.llm_call_wall_s
        self.estimates = {
            "spent": spent.as_dict(), "executor_llm_calls": executor_llm, "llm_calls": llm_calls, "tool_calls": tool_calls,
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "executor_wall_s": executor_wall,
            "wall_s": wall, "fanout_bound": budget.max_fanout,
        }
        declared = plan.budget
        caps = {"max_llm_calls": budget.max_llm_calls, "max_tool_calls": budget.max_tool_calls,
                "max_wall_s": budget.max_wall_s, "max_replans": budget.max_replans}
        for name, cap in caps.items():
            if getattr(declared, name) > cap:
                self.add("budget_exceeded", None, f"/budget/{name}",
                         f"the plan declares {name}={getattr(declared, name)}; the task allows {cap}")
        # Execution must fit the plan's own caps; execution plus planning already spent must fit the task's.
        for name, execution, total in (("max_llm_calls", executor_llm, llm_calls), ("max_tool_calls", tool_calls, tool_calls),
                                       ("max_wall_s", executor_wall, wall)):
            own, cap = getattr(declared, name), caps[name]
            if execution > own:
                self.add("budget_exceeded", None, f"/budget/{name}",
                         f"executing the plan needs up to {execution} for {name}; the plan's own cap is {own}")
            elif total > cap:
                self.add("budget_exceeded", None, f"/budget/{name}",
                         f"with planning already spent, the run needs up to {total} for {name}; the task allows {cap}")
        if prompt_tokens > budget.max_prompt_tokens:
            self.add("budget_exceeded", None, "/budget", f"up to {prompt_tokens} prompt tokens exceed the task's {budget.max_prompt_tokens}")
        if completion_tokens > budget.max_completion_tokens:
            self.add("budget_exceeded", None, "/budget",
                     f"up to {completion_tokens} completion tokens exceed the task's {budget.max_completion_tokens}")

    def result(self) -> CheckResult:
        ordered = sorted(self.found, key=lambda item: (PASSES.index(item[1].pass_name), item[0], item[1].field,
                                                        item[1].code, item[1].message))
        diagnostics = tuple(diagnostic for _, diagnostic in ordered)
        return CheckResult(not diagnostics, diagnostics, self.plan, self.plan_sha256, self.topo, self.orphans,
                           getattr(self, "report", None), self.estimates)


def _cycles(edges: Mapping[int, set[int]]) -> list[list[int]]:
    """Strongly connected components with more than one node (Tarjan, iterative, deterministic order)."""
    index_of: dict[int, int] = {}
    low: dict[int, int] = {}
    on_stack: set[int] = set()
    stack: list[int] = []
    found: list[list[int]] = []
    counter = 0
    for root in sorted(edges):
        if root in index_of:
            continue
        work = [(root, iter(sorted(edges[root])))]
        index_of[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on_stack.add(root)
        while work:
            vertex, children = work[-1]
            advanced = False
            for child in children:
                if child not in index_of:
                    index_of[child] = low[child] = counter
                    counter += 1
                    stack.append(child)
                    on_stack.add(child)
                    work.append((child, iter(sorted(edges[child]))))
                    advanced = True
                    break
                if child in on_stack:
                    low[vertex] = min(low[vertex], index_of[child])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[vertex])
            if low[vertex] == index_of[vertex]:
                component = []
                while True:
                    item = stack.pop()
                    on_stack.discard(item)
                    component.append(item)
                    if item == vertex:
                        break
                if len(component) > 1:
                    found.append(sorted(component))
    return sorted(found)


def _topological(edges: Mapping[int, set[int]], count: int) -> tuple[list[int], int]:
    """Kahn's order with ties broken by declaration index, and the longest chain length (nodes)."""
    indegree = {index: 0 for index in range(count)}
    for children in edges.values():
        for child in children:
            indegree[child] += 1
    ready = sorted(index for index, degree in indegree.items() if degree == 0)
    depth = {index: 1 for index in range(count)}
    order: list[int] = []
    while ready:
        current = ready.pop(0)
        order.append(current)
        for child in sorted(edges[current]):
            depth[child] = max(depth[child], depth[current] + 1)
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
                ready.sort()
    return order, max(depth.values(), default=0)


class PlanCheck:
    """Static checks for PlanIR candidates (module docstring). Stateless; ``check`` is pure and deterministic."""

    @staticmethod
    def check(candidate: Plan | Mapping[str, Any] | str, registry: SteadyhandRegistry,
              task_policy: TaskPolicy | PreflightContext, task_budget: TaskBudget, *, spent: Spent = Spent(),
              round: int = 0, expected_version: int = 1, done: frozenset[str] | set[str] = frozenset()) -> CheckResult:
        context = task_policy if isinstance(task_policy, PreflightContext) else PreflightContext(task_policy)
        if isinstance(candidate, Plan):
            plan = candidate
        else:
            value: Any = candidate
            if isinstance(candidate, str):
                if utf8_len(candidate) > MAX_PLAN_BYTES:
                    return _envelope_only([("", f"the candidate is larger than {MAX_PLAN_BYTES} bytes")], round,
                                          code="bounds_exceeded")
                try:
                    value = strict_json_loads(candidate)
                except StrictJSONError:
                    return _envelope_only([("", "the candidate is not strict JSON")], round)
            problems = schema_problems(value)
            if problems:
                return _envelope_only(problems, round)
            try:
                plan = Plan.from_dict(value)
            except PlanIRError as exc:
                return _envelope_only([(exc.pointer, exc.message)], round)
        checker = _Checker(plan, registry, context, task_budget, spent, round, expected_version, frozenset(done))
        checker.run()
        return checker.result()


def _envelope_only(problems: Sequence[tuple[str, str]], round: int, *, code: str = "envelope_invalid") -> CheckResult:
    diagnostics = tuple(Diagnostic(code, None, pointer, message, (), None, round) for pointer, message in problems)
    return CheckResult(False, diagnostics, None, None, None)


# Planted-defect fixtures


def _bounded_refund_policy() -> TaskPolicy:
    return planning_task_policy(rules=(ToolRule("issue_refund", bounds={"amount_inr": Bounds(maximum=500)}),))


POLICY_PRESETS: dict[str, Any] = {
    "store_default": lambda: store_task_policy(),
    "store_planning": lambda: planning_task_policy(),
    "store_deny_refund": lambda: store_task_policy(
        tools=[name for name in registry_for("store").names() if name != "issue_refund"],
        deny_tools=("issue_refund",), ask_tools=("cancel_order",)),
    "store_bounded_refund": _bounded_refund_policy,
}
FIXTURE_FIELDS = frozenset({"name", "description", "environment", "policy", "budget", "spent", "plan", "expect"})


@dataclass(frozen=True)
class FixtureOutcome:
    name: str
    accepted: bool
    expected: tuple[tuple[str, str | None, str], ...]
    actual: tuple[tuple[str, str | None, str], ...]
    result: CheckResult

    @property
    def matched(self) -> bool:
        return Counter(self.expected) == Counter(self.actual) and self.accepted == (not self.expected)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "accepted": self.accepted, "matched": self.matched,
                "expected": [list(item) for item in self.expected], "actual": [list(item) for item in self.actual]}


def load_plan_fixture(path: str | Path) -> dict[str, Any]:
    fixture = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(fixture, dict) or not {"name", "plan", "expect"} <= set(fixture) or set(fixture) - FIXTURE_FIELDS:
        raise ValueError(f"{path}: a plan fixture has name, plan, expect and optional {sorted(FIXTURE_FIELDS)}")
    return fixture


def load_plan_fixtures(directory: str | Path) -> list[dict[str, Any]]:
    return [load_plan_fixture(path) for path in sorted(Path(directory).glob("*.json"))]


def fixture_budget(fixture: Mapping[str, Any]) -> TaskBudget:
    return TaskBudget(**{**TaskBudget.for_steps(8).as_dict(), **dict(fixture.get("budget") or {})})


def evaluate_plan_fixture(fixture: Mapping[str, Any]) -> FixtureOutcome:
    """Check a fixture's plan under its environment, policy preset, budget, and spent work."""
    registry = registry_for(fixture.get("environment", "store"))
    policy = POLICY_PRESETS[fixture.get("policy", "store_planning")]()
    spent = Spent(**dict(fixture.get("spent") or {}))
    result = PlanCheck.check(fixture["plan"], registry, policy, fixture_budget(fixture), spent=spent)
    expected = tuple(sorted((item["code"], item.get("node_id"), item["field"]) for item in fixture["expect"]))
    for code, _, _ in expected:
        if code not in DIAGNOSTIC_CODES:
            raise ValueError(f"fixture {fixture['name']} expects unknown code {code!r}")
    actual = tuple(sorted((d.code, d.node_id, d.field) for d in result.diagnostics))
    return FixtureOutcome(fixture["name"], result.accepted, expected, actual, result)


def canonical_candidate(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


__all__ = [
    "CheckResult",
    "DEFAULT_MAX_FANOUT",
    "Diagnostic",
    "FixtureOutcome",
    "POLICY_PRESETS",
    "PlanCheck",
    "Spent",
    "TaskBudget",
    "canonical_candidate",
    "evaluate_plan_fixture",
    "fixture_budget",
    "load_plan_fixture",
    "load_plan_fixtures",
    "task_budget_for",
]
