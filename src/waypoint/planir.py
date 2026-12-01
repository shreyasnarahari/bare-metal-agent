"""PlanIR v1 values: an immutable, typed JSON DAG and the diagnostics that judge it.

A plan is the envelope ``{plan_version, goal, nodes, budget}``. ``plan_version``
is the immutable plan revision (1 for a first plan; part 4 increments it and
records the parent hash), not the schema version, which is
``plan_schema.PLAN_IR_SCHEMA_VERSION`` and is part of every plan hash. Each node
is::

    id, goal, kind=tool|subtask, tool:string|null, args:[Argument],
    deps:[node_id], effect=read|write|irreversible, resource:string|null,
    checks:[node_id], outputs:[OutputDecl], post:Postcondition|null,
    alternatives:[retry|rerun|decompose|patch|replan|escalate]

Toolsmith's grammar subset has no per-tool argument objects, general unions,
``$ref``, or patterns, so arguments use a closed encoding::

    Argument      = {name, literal_json:string|null, ref:Ref|null}
    Ref           = {node, pointer, many:boolean}
    OutputDecl    = {name, schema_json:string}
    Postcondition = {check, pointer, value_json:string|null, description}

Exactly one of ``literal_json`` and ``ref`` is set (PlanCheck enforces it).
``literal_json`` is bounded strict JSON text decoded only after the envelope
validates; it is never evaluated as Python. A ``Ref.pointer`` is an RFC 6901
JSON Pointer whose first token names one of the referenced node's outputs: a
tool node has exactly one output, ``result``, whose schema is the registry's
server-side result schema; a subtask node has its declared outputs. ``many``
declares a fan-out: the pointer selects an array and each item feeds one
instance of the consuming node, whose own outputs then become arrays.

``Plan.from_dict`` accepts only values that match the closed response schema
(exact fields and JSON types). Bounds, identifiers, graph, reference, type,
effect, ordering, policy, and budget rules are PlanCheck's: they produce
``Diagnostic`` values with a stable code and the JSON Pointer of the field, so
an invalid plan is described precisely instead of failing on the first problem.
Values are frozen; ``as_dict`` returns fresh containers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

PLAN_KINDS = ("tool", "subtask")
PLAN_EFFECTS = ("read", "write", "irreversible")
ALTERNATIVES = ("retry", "rerun", "decompose", "patch", "replan", "escalate")
POST_CHECKS = ("exists", "non_empty", "equals", "not_equals", "judge")
TOOL_OUTPUT = "result"
BUDGET_FIELDS = ("max_llm_calls", "max_tool_calls", "max_wall_s", "max_replans")

# Static ceilings (bytes are UTF-8 bytes). PlanCheck reports every breach as ``bounds_exceeded``.
MAX_PLAN_BYTES = 64 * 1024
MAX_NODES = 32
MAX_ARGS = 16
MAX_DEPS = 16
MAX_CHECKS = 8
MAX_OUTPUTS = 8
MAX_GRAPH_DEPTH = 16
MAX_GOAL_BYTES = 1024
MAX_NODE_GOAL_BYTES = 512
MAX_TEXT_BYTES = 256  # resource labels, pointers, tool names
MAX_DESCRIPTION_BYTES = 512
MAX_LITERAL_BYTES = 4096
MAX_LITERAL_DEPTH = 8
MAX_SCHEMA_BYTES = 4096
MAX_SCHEMA_DEPTH = 8
MAX_POINTER_TOKENS = 8
BUDGET_CEILINGS = {"max_llm_calls": 256, "max_tool_calls": 512, "max_wall_s": 3600, "max_replans": 8}
BUDGET_FLOORS = {"max_llm_calls": 1, "max_tool_calls": 0, "max_wall_s": 1, "max_replans": 0}
ID_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,31}")
NAME_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
MAX_MESSAGE_CHARS = 240
MAX_RELATED = 16

# Every diagnostic code PlanCheck can emit, with the pass that owns it (passes run in this order).
PASSES = ("envelope", "graph", "references", "types", "effects", "ordering", "policy", "budget")
DIAGNOSTIC_CODES: dict[str, str] = {
    "envelope_invalid": "envelope",
    "plan_version": "envelope",
    "empty_goal": "envelope",
    "bounds_exceeded": "envelope",
    "bad_id": "envelope",
    "duplicate_id": "envelope",
    "bad_name": "envelope",
    "duplicate_argument": "envelope",
    "duplicate_output": "envelope",
    "kind_mismatch": "envelope",
    "argument_form": "envelope",
    "duplicate_alternative": "envelope",
    "secret_like_value": "envelope",
    "dangling_ref": "graph",
    "forward_ref": "graph",
    "duplicate_dep": "graph",
    "cycle": "graph",
    "ref_not_dep": "references",
    "bad_pointer": "references",
    "unknown_output": "references",
    "fanout_ambiguous": "references",
    "unknown_tool": "types",
    "unknown_argument": "types",
    "missing_argument": "types",
    "invalid_literal": "types",
    "type_mismatch": "types",
    "unsupported_type": "types",
    "fanout_invalid": "types",
    "output_override": "types",
    "invalid_output_schema": "types",
    "invalid_postcondition": "types",
    "missing_contract": "effects",
    "contract_mismatch": "effects",
    "effect_mismatch": "effects",
    "missing_resource": "effects",
    "resource_mismatch": "effects",
    "irreversible_unchecked": "effects",
    "check_not_applicable": "effects",
    "irreversible_before_verify": "ordering",
    "check_not_upstream": "ordering",
    "policy_deny": "policy",
    "policy_ask": "policy",
    "irreversible_not_gated": "policy",
    "deferred_ref_invalid": "policy",
    "budget_exceeded": "budget",
}
POLICY_STOP_CODES = frozenset({"policy_deny", "irreversible_not_gated"})
PERMISSION_CODES = frozenset({"policy_ask"})


class PlanIRError(ValueError):
    """A value does not match the closed PlanIR shape; ``pointer`` names the field."""

    def __init__(self, pointer: str, message: str) -> None:
        super().__init__(f"{pointer or '/'}: {message}")
        self.pointer = pointer
        self.message = message


class LiteralError(ValueError):
    """Bounded strict JSON text that is not JSON, too large, or too deep (the text is never echoed)."""


def utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def json_depth(value: Any) -> int:
    """Nesting depth: a scalar is 0, ``[]``/``{}`` are 1, and so on."""
    if isinstance(value, Mapping):
        return 1 + max((json_depth(item) for item in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((json_depth(item) for item in value), default=0)
    return 0


def decode_bounded_json(text: str, *, max_bytes: int = MAX_LITERAL_BYTES, max_depth: int = MAX_LITERAL_DEPTH) -> Any:
    """Strict JSON (no NaN, no duplicate keys) within byte and depth ceilings; raises ``LiteralError``."""
    if not isinstance(text, str):
        raise LiteralError("is not a string")
    if utf8_len(text) > max_bytes:
        raise LiteralError(f"is larger than {max_bytes} bytes")
    try:
        value = strict_json_loads(text)
    except (StrictJSONError, RecursionError):
        raise LiteralError("is not strict JSON") from None
    if json_depth(value) > max_depth:
        raise LiteralError(f"nests deeper than {max_depth}")
    return value


def bounded_message(text: str) -> str:
    """One line, at most ``MAX_MESSAGE_CHARS`` characters."""
    line = " ".join(str(text).split())
    return line if len(line) <= MAX_MESSAGE_CHARS else line[: MAX_MESSAGE_CHARS - 3] + "..."


@dataclass(frozen=True)
class Diagnostic:
    """One PlanCheck finding. Messages name ids, fields, and types; never raw argument values."""

    code: str
    node_id: str | None
    field: str
    message: str
    related_nodes: tuple[str, ...] = ()
    plan_sha256: str | None = None
    round: int = 0

    def __post_init__(self) -> None:
        if self.code not in DIAGNOSTIC_CODES:
            raise ValueError(f"unknown diagnostic code {self.code!r}")
        object.__setattr__(self, "message", bounded_message(self.message))
        related = tuple(dict.fromkeys(str(item)[:64] for item in self.related_nodes))[:MAX_RELATED]
        object.__setattr__(self, "related_nodes", tuple(sorted(related)))

    @property
    def pass_name(self) -> str:
        return DIAGNOSTIC_CODES[self.code]

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "node_id": self.node_id,
            "field": self.field,
            "message": self.message,
            "related_nodes": list(self.related_nodes),
            "plan_sha256": self.plan_sha256,
            "round": self.round,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Diagnostic:
        expected = {"code", "node_id", "field", "message", "related_nodes", "plan_sha256", "round"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ValueError(f"a diagnostic has exactly the fields {sorted(expected)}")
        return cls(value["code"], value["node_id"], value["field"], value["message"], tuple(value["related_nodes"]),
                   value["plan_sha256"], value["round"])


def _text(value: Any, pointer: str) -> str:
    if not isinstance(value, str):
        raise PlanIRError(pointer, "must be a string")
    return value


def _optional_text(value: Any, pointer: str) -> str | None:
    return None if value is None else _text(value, pointer)


def _list(value: Any, pointer: str) -> list[Any]:
    if not isinstance(value, list):
        raise PlanIRError(pointer, "must be an array")
    return value


def _fields(value: Any, pointer: str, names: Sequence[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise PlanIRError(pointer, "must be an object")
    missing = [name for name in names if name not in value]
    if missing:
        raise PlanIRError(f"{pointer}/{missing[0]}", "is required")
    unexpected = sorted(set(value) - set(names))
    if unexpected:
        raise PlanIRError(pointer, f"has unexpected fields {unexpected[:8]}")
    return value


def _integer(value: Any, pointer: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise PlanIRError(pointer, "must be an integer")
    return value


@dataclass(frozen=True)
class Ref:
    node: str
    pointer: str
    many: bool

    def as_dict(self) -> dict[str, Any]:
        return {"node": self.node, "pointer": self.pointer, "many": self.many}

    @classmethod
    def from_dict(cls, value: Any, pointer: str = "") -> Ref:
        data = _fields(value, pointer, ("node", "pointer", "many"))
        if not isinstance(data["many"], bool):
            raise PlanIRError(f"{pointer}/many", "must be a boolean")
        return cls(_text(data["node"], f"{pointer}/node"), _text(data["pointer"], f"{pointer}/pointer"), data["many"])


@dataclass(frozen=True)
class Argument:
    name: str
    literal_json: str | None
    ref: Ref | None

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "literal_json": self.literal_json,
                "ref": self.ref.as_dict() if self.ref is not None else None}

    @classmethod
    def from_dict(cls, value: Any, pointer: str = "") -> Argument:
        data = _fields(value, pointer, ("name", "literal_json", "ref"))
        ref = data["ref"]
        return cls(_text(data["name"], f"{pointer}/name"), _optional_text(data["literal_json"], f"{pointer}/literal_json"),
                   Ref.from_dict(ref, f"{pointer}/ref") if ref is not None else None)


@dataclass(frozen=True)
class OutputDecl:
    name: str
    schema_json: str

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "schema_json": self.schema_json}

    @classmethod
    def from_dict(cls, value: Any, pointer: str = "") -> OutputDecl:
        data = _fields(value, pointer, ("name", "schema_json"))
        return cls(_text(data["name"], f"{pointer}/name"), _text(data["schema_json"], f"{pointer}/schema_json"))


@dataclass(frozen=True)
class Postcondition:
    """A node's declared success condition. Part 4 evaluates it; part 2 checks its shape and types."""

    check: str
    pointer: str
    value_json: str | None
    description: str

    def as_dict(self) -> dict[str, Any]:
        return {"check": self.check, "pointer": self.pointer, "value_json": self.value_json,
                "description": self.description}

    @classmethod
    def from_dict(cls, value: Any, pointer: str = "") -> Postcondition:
        data = _fields(value, pointer, ("check", "pointer", "value_json", "description"))
        check = _text(data["check"], f"{pointer}/check")
        if check not in POST_CHECKS:
            raise PlanIRError(f"{pointer}/check", f"must be one of {list(POST_CHECKS)}")
        return cls(check, _text(data["pointer"], f"{pointer}/pointer"),
                   _optional_text(data["value_json"], f"{pointer}/value_json"),
                   _text(data["description"], f"{pointer}/description"))


NODE_FIELDS = ("id", "goal", "kind", "tool", "args", "deps", "effect", "resource", "checks", "outputs", "post",
               "alternatives")


@dataclass(frozen=True)
class Node:
    id: str
    goal: str
    kind: str
    tool: str | None
    args: tuple[Argument, ...]
    deps: tuple[str, ...]
    effect: str
    resource: str | None
    checks: tuple[str, ...]
    outputs: tuple[OutputDecl, ...]
    post: Postcondition | None
    alternatives: tuple[str, ...]

    def refs(self) -> list[tuple[int, Argument]]:
        return [(index, argument) for index, argument in enumerate(self.args) if argument.ref is not None]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "kind": self.kind,
            "tool": self.tool,
            "args": [argument.as_dict() for argument in self.args],
            "deps": list(self.deps),
            "effect": self.effect,
            "resource": self.resource,
            "checks": list(self.checks),
            "outputs": [output.as_dict() for output in self.outputs],
            "post": self.post.as_dict() if self.post is not None else None,
            "alternatives": list(self.alternatives),
        }

    @classmethod
    def from_dict(cls, value: Any, pointer: str = "") -> Node:
        data = _fields(value, pointer, NODE_FIELDS)
        kind = _text(data["kind"], f"{pointer}/kind")
        if kind not in PLAN_KINDS:
            raise PlanIRError(f"{pointer}/kind", f"must be one of {list(PLAN_KINDS)}")
        effect = _text(data["effect"], f"{pointer}/effect")
        if effect not in PLAN_EFFECTS:
            raise PlanIRError(f"{pointer}/effect", f"must be one of {list(PLAN_EFFECTS)}")
        alternatives = []
        for index, item in enumerate(_list(data["alternatives"], f"{pointer}/alternatives")):
            if item not in ALTERNATIVES:
                raise PlanIRError(f"{pointer}/alternatives/{index}", f"must be one of {list(ALTERNATIVES)}")
            alternatives.append(item)
        post = data["post"]
        return cls(
            id=_text(data["id"], f"{pointer}/id"),
            goal=_text(data["goal"], f"{pointer}/goal"),
            kind=kind,
            tool=_optional_text(data["tool"], f"{pointer}/tool"),
            args=tuple(Argument.from_dict(item, f"{pointer}/args/{index}")
                       for index, item in enumerate(_list(data["args"], f"{pointer}/args"))),
            deps=tuple(_text(item, f"{pointer}/deps/{index}")
                       for index, item in enumerate(_list(data["deps"], f"{pointer}/deps"))),
            effect=effect,
            resource=_optional_text(data["resource"], f"{pointer}/resource"),
            checks=tuple(_text(item, f"{pointer}/checks/{index}")
                         for index, item in enumerate(_list(data["checks"], f"{pointer}/checks"))),
            outputs=tuple(OutputDecl.from_dict(item, f"{pointer}/outputs/{index}")
                          for index, item in enumerate(_list(data["outputs"], f"{pointer}/outputs"))),
            post=Postcondition.from_dict(post, f"{pointer}/post") if post is not None else None,
            alternatives=tuple(alternatives),
        )


@dataclass(frozen=True)
class PlanBudget:
    max_llm_calls: int
    max_tool_calls: int
    max_wall_s: int
    max_replans: int

    def as_dict(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in BUDGET_FIELDS}

    @classmethod
    def from_dict(cls, value: Any, pointer: str = "/budget") -> PlanBudget:
        data = _fields(value, pointer, BUDGET_FIELDS)
        return cls(**{name: _integer(data[name], f"{pointer}/{name}") for name in BUDGET_FIELDS})


PLAN_FIELDS = ("plan_version", "goal", "nodes", "budget")


@dataclass(frozen=True)
class Plan:
    """One immutable plan revision. ``sha256`` covers the schema version and the canonical plan."""

    plan_version: int
    goal: str
    nodes: tuple[Node, ...]
    budget: PlanBudget

    def as_dict(self) -> dict[str, Any]:
        return {"plan_version": self.plan_version, "goal": self.goal,
                "nodes": [node.as_dict() for node in self.nodes], "budget": self.budget.as_dict()}

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))

    @property
    def sha256(self) -> str:
        from .plan_schema import PLAN_IR_SCHEMA_VERSION

        return canonical_hash({"plan_ir_schema_version": PLAN_IR_SCHEMA_VERSION, "plan": self.as_dict()})

    def node_ids(self) -> list[str]:
        return [node.id for node in self.nodes]

    def index_of(self) -> dict[str, int]:
        """First declaration index of every id (duplicates are PlanCheck's ``duplicate_id``)."""
        indexes: dict[str, int] = {}
        for index, node in enumerate(self.nodes):
            indexes.setdefault(node.id, index)
        return indexes

    @classmethod
    def from_dict(cls, value: Any) -> Plan:
        """The plan in a decoded candidate; raises ``PlanIRError`` naming the first field off the closed shape."""
        data = _fields(value, "", PLAN_FIELDS)
        return cls(
            plan_version=_integer(data["plan_version"], "/plan_version"),
            goal=_text(data["goal"], "/goal"),
            nodes=tuple(Node.from_dict(item, f"/nodes/{index}") for index, item in enumerate(_list(data["nodes"], "/nodes"))),
            budget=PlanBudget.from_dict(data["budget"]),
        )

    @classmethod
    def from_json(cls, text: str) -> Plan:
        try:
            return cls.from_dict(strict_json_loads(text))
        except StrictJSONError:
            raise PlanIRError("", "the candidate is not strict JSON") from None


def candidate_sha256(text: str) -> str:
    """The identity of a raw candidate: sha256 of its exact UTF-8 text."""
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = [
    "ALTERNATIVES",
    "BUDGET_CEILINGS",
    "BUDGET_FIELDS",
    "BUDGET_FLOORS",
    "DIAGNOSTIC_CODES",
    "Diagnostic",
    "ID_PATTERN",
    "LiteralError",
    "MAX_ARGS",
    "MAX_CHECKS",
    "MAX_DEPS",
    "MAX_DESCRIPTION_BYTES",
    "MAX_GOAL_BYTES",
    "MAX_GRAPH_DEPTH",
    "MAX_LITERAL_BYTES",
    "MAX_LITERAL_DEPTH",
    "MAX_NODES",
    "MAX_NODE_GOAL_BYTES",
    "MAX_OUTPUTS",
    "MAX_PLAN_BYTES",
    "MAX_POINTER_TOKENS",
    "MAX_SCHEMA_BYTES",
    "MAX_SCHEMA_DEPTH",
    "MAX_TEXT_BYTES",
    "NAME_PATTERN",
    "Argument",
    "Node",
    "OutputDecl",
    "PASSES",
    "PERMISSION_CODES",
    "PLAN_EFFECTS",
    "PLAN_KINDS",
    "POLICY_STOP_CODES",
    "POST_CHECKS",
    "Plan",
    "PlanBudget",
    "PlanIRError",
    "Postcondition",
    "Ref",
    "TOOL_OUTPUT",
    "bounded_message",
    "candidate_sha256",
    "decode_bounded_json",
    "json_depth",
    "utf8_len",
]
