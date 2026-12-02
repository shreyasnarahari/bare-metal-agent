"""Runtime ref selection and typed substitution from immutable DONE outputs.

At dispatch every ``Ref`` of a node is resolved against the outputs its
dependencies produced (``SourceOutput``: the values of one DONE node result,
read back from its verified artifact):

- **Selection.** The pointer's first token names an output; the rest walks the
  value with RFC 6901 rules: declared object properties (the key must exist)
  and canonical array indexes (in range). A missing key, an index past the end,
  or traversing a scalar is ``ref_resolution_failed`` with reason ``missing``,
  ``out_of_range``, or ``wrong_type``, before any handler.
- **Source type.** The selected value must validate against the source's own
  schema at that pointer (the registry's result schema for a tool node, the
  reviewed declared schema for a subtask, wrapped in an array for a fanned
  source). A tool that returned something off its schema is ``source_schema``.
- **Fan-out.** ``many=true`` needs an array; each item feeds one instance in
  index order (``<node>.<index>``). Zero items is explicit (no instance, an
  empty output array, reason ``fanout_empty``), never an implicit success of
  some other kind. More than ``max_fanout`` items is ``fanout_exceeded``.
- **Target type.** For a tool node each argument is validated against its
  property schema and then the whole object against ``registry.validator``.
  Structured values are passed as they are: nothing is stringified to fit.
  Subtask inputs are checked against their source types only (a subtask has no
  argument schema).
- **Bounds.** The resolved arguments of every instance together must fit
  ``max_bytes`` (``too_large``); large outputs stay in the run's artifacts.

``Resolution`` records each ref's source node, result hash, pointer, selected
value hash, and size, and every instance's complete arguments with
``arguments_sha256 = canonical_hash(arguments)``: the same hash Bulkhead's
runtime gate computes for the call, so a runtime decision names exactly the
call that runs. Raw values never enter the run journal.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from steadyhand.registry import SteadyhandRegistry
from toolsmith.evaluation.models import canonical_hash
from toolsmith.grammar import SchemaNotSupportedError

from .artifacts import value_bytes, value_sha256
from .planir import MAX_SCHEMA_BYTES, MAX_SCHEMA_DEPTH, TOOL_OUTPUT, LiteralError, Node, Plan, decode_bounded_json
from .types_check import (
    PointerError,
    SelectError,
    array_of,
    check_output_schema,
    format_pointer,
    inline_refs,
    parse_pointer,
    select,
)

REF_RESOLUTION_FAILED = "ref_resolution_failed"
REF_REASONS = ("not_done", "missing", "out_of_range", "wrong_type", "source_schema", "target_schema", "fanout_exceeded",
               "too_large", "bad_literal", "unsupported_type")
DEFAULT_MAX_RESOLVED_BYTES = 1024 * 1024


class RefResolutionError(ValueError):
    """A ref (or literal) cannot become a typed argument; ``reason`` is one of ``REF_REASONS``."""

    code = REF_RESOLUTION_FAILED

    def __init__(self, reason: str, message: str, *, node_id: str, argument: str | None = None) -> None:
        if reason not in REF_REASONS:
            raise ValueError(f"unknown ref resolution reason {reason!r}")
        super().__init__(f"{node_id}{'.' + argument if argument else ''}: {reason}: {message}")
        self.reason = reason
        self.node_id = node_id
        self.argument = argument


def select_value(value: Any, tokens: Sequence[str]) -> Any:
    """The value ``tokens`` selects (RFC 6901 over plain JSON); raises ``LookupError``/``TypeError`` with a reason."""
    current = value
    for position, token in enumerate(tokens):
        where = format_pointer(tuple(tokens[: position + 1]))
        if isinstance(current, Mapping):
            if token not in current:
                raise LookupError(f"missing:{where} names no property of the value")
            current = current[token]
        elif isinstance(current, list):
            if not (token.isdigit() and (token == "0" or not token.startswith("0"))):
                raise TypeError(f"wrong_type:{where} is not an array index")
            index = int(token)
            if index >= len(current):
                raise LookupError(f"out_of_range:{where} is past the end of a {len(current)}-item array")
            current = current[index]
        else:
            raise TypeError(f"wrong_type:{where} traverses a {type(current).__name__}")
    return current


def _split(error: Exception) -> tuple[str, str]:
    reason, _, message = str(error).partition(":")
    return reason, message


def output_schemas(plan: Plan, registry: SteadyhandRegistry, node: Node) -> dict[str, Mapping[str, Any] | None]:
    """The schemas a node's outputs are typed by (arrays for a fanned node), exactly as PlanCheck typed them."""
    fanned = any(argument.ref is not None and argument.ref.many for argument in node.args)
    schemas: dict[str, Mapping[str, Any] | None] = {}
    if node.kind == "tool":
        raw = registry.result_schema(node.tool) if node.tool is not None and node.tool in registry else None
        try:
            schemas[TOOL_OUTPUT] = inline_refs(raw) if raw is not None else None
        except SelectError:
            schemas[TOOL_OUTPUT] = None
    else:
        for output in node.outputs:
            try:
                schemas[output.name] = check_output_schema(decode_bounded_json(
                    output.schema_json, max_bytes=MAX_SCHEMA_BYTES, max_depth=2 * MAX_SCHEMA_DEPTH + 2))
            except (LiteralError, SchemaNotSupportedError):
                schemas[output.name] = None
    if fanned:
        return {name: array_of(schema) if schema is not None else None for name, schema in schemas.items()}
    return schemas


@dataclass(frozen=True)
class SourceOutput:
    """One DONE node result as a ref source: its output values, their schemas, and its result hash."""

    node_id: str
    result_sha256: str
    outputs: Mapping[str, Any]
    schemas: Mapping[str, Mapping[str, Any] | None]

    def value(self, name: str) -> Any:
        return self.outputs[name]


@dataclass(frozen=True)
class RefRecord:
    """What one ref resolved to (journaled as ``ref_resolved``; never the value itself)."""

    argument: str
    source_node: str
    source_result_sha256: str
    pointer: str
    many: bool
    value_sha256: str
    bytes: int
    items: int | None

    def as_dict(self) -> dict[str, Any]:
        return {"argument": self.argument, "source_node": self.source_node,
                "source_result_sha256": self.source_result_sha256, "pointer": self.pointer, "many": self.many,
                "value_sha256": self.value_sha256, "bytes": self.bytes, "items": self.items}


@dataclass(frozen=True)
class ResolvedInstance:
    """One instance's complete arguments (a deep copy) and their canonical hash."""

    node_id: str
    instance_id: str
    index: int | None
    arguments: Mapping[str, Any]
    arguments_sha256: str
    bytes: int

    def call_arguments(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self.arguments))


@dataclass(frozen=True)
class Resolution:
    node_id: str
    fanout: bool
    instances: tuple[ResolvedInstance, ...]
    refs: tuple[RefRecord, ...]
    dependency_results: Mapping[str, str] = field(default_factory=dict)
    total_bytes: int = 0

    @property
    def empty_fanout(self) -> bool:
        return self.fanout and not self.instances


def instance_id_for(node_id: str, index: int | None) -> str:
    return node_id if index is None else f"{node_id}.{index}"


def resolve(plan: Plan, node: Node, sources: Mapping[str, SourceOutput], registry: SteadyhandRegistry, *,
            max_fanout: int, max_bytes: int = DEFAULT_MAX_RESOLVED_BYTES) -> Resolution:
    """Every instance's typed arguments for ``node`` (module docstring); raises ``RefResolutionError``."""
    literals: dict[str, Any] = {}
    values: dict[str, Any] = {}
    records: list[RefRecord] = []
    fan_name: str | None = None
    fan_items: list[Any] = []
    for argument in node.args:
        if argument.ref is None:
            try:
                literals[argument.name] = decode_bounded_json(argument.literal_json or "")
            except LiteralError as exc:
                raise RefResolutionError("bad_literal", str(exc), node_id=node.id, argument=argument.name) from None
            continue
        ref = argument.ref
        source = sources.get(ref.node)
        if source is None:
            raise RefResolutionError("not_done", f"{ref.node} has no DONE result", node_id=node.id, argument=argument.name)
        try:
            tokens = parse_pointer(ref.pointer)
        except PointerError as exc:
            raise RefResolutionError("missing", str(exc), node_id=node.id, argument=argument.name) from None
        if not tokens or tokens[0] not in source.outputs:
            raise RefResolutionError("missing", f"{ref.node} has no output {tokens[0] if tokens else '(none)'}",
                                     node_id=node.id, argument=argument.name)
        try:
            selected = select_value(source.outputs[tokens[0]], tokens[1:])
        except (LookupError, TypeError) as exc:
            reason, message = _split(exc)
            raise RefResolutionError(reason, message, node_id=node.id, argument=argument.name) from None
        schema = source.schemas.get(tokens[0])
        if schema is None:
            raise RefResolutionError("unsupported_type", f"{ref.node}'s output {tokens[0]} has no known type",
                                     node_id=node.id, argument=argument.name)
        try:
            selected_schema = select(schema, tokens[1:])
        except SelectError as exc:
            raise RefResolutionError("unsupported_type", str(exc), node_id=node.id, argument=argument.name) from None
        if not Draft202012Validator(dict(selected_schema)).is_valid(selected):
            raise RefResolutionError("source_schema", f"{ref.node} produced a value off its declared type at {ref.pointer}",
                                     node_id=node.id, argument=argument.name)
        items: int | None = None
        if ref.many:
            if not isinstance(selected, list):
                raise RefResolutionError("wrong_type", "a fan-out selects an array", node_id=node.id, argument=argument.name)
            if len(selected) > max_fanout:
                raise RefResolutionError("fanout_exceeded", f"{len(selected)} items exceed the fan-out bound {max_fanout}",
                                         node_id=node.id, argument=argument.name)
            items = len(selected)
            fan_name, fan_items = argument.name, list(selected)
        else:
            values[argument.name] = selected
        records.append(RefRecord(argument.name, ref.node, source.result_sha256, ref.pointer, ref.many,
                                 value_sha256(selected), value_bytes(selected), items))
    base = {**literals, **values}
    if fan_name is None:
        arguments_list: list[tuple[int | None, dict[str, Any]]] = [(None, base)]
    else:
        arguments_list = [(index, {**base, fan_name: item}) for index, item in enumerate(fan_items)]
    instances: list[ResolvedInstance] = []
    total = 0
    tool = node.tool if node.kind == "tool" else None
    parameters = registry.get(tool).parameters if tool is not None and tool in registry else None
    for index, arguments in arguments_list:
        arguments = copy.deepcopy(arguments)
        if parameters is not None:
            properties = parameters.get("properties", {})
            for name, value in sorted(arguments.items()):
                destination = properties.get(name)
                if destination is None or not Draft202012Validator(destination).is_valid(value):
                    raise RefResolutionError("target_schema", f"{tool}.{name} does not accept the resolved value's type",
                                             node_id=node.id, argument=name)
            errors = sorted(registry.validator(tool).iter_errors(arguments), key=lambda error: list(error.path))
            if errors:
                raise RefResolutionError("target_schema", f"the resolved arguments do not satisfy {tool}'s schema "
                                         f"({errors[0].validator})", node_id=node.id)
        size = value_bytes(arguments)
        total += size
        if total > max_bytes:
            raise RefResolutionError("too_large", f"the resolved arguments exceed {max_bytes} bytes", node_id=node.id)
        instances.append(ResolvedInstance(node.id, instance_id_for(node.id, index), index, arguments,
                                          canonical_hash(arguments), size))
    dependencies = {dep: sources[dep].result_sha256 for dep in node.deps if dep in sources}
    return Resolution(node.id, fan_name is not None, tuple(instances), tuple(records), dependencies, total)


__all__ = [
    "DEFAULT_MAX_RESOLVED_BYTES",
    "REF_REASONS",
    "REF_RESOLUTION_FAILED",
    "RefRecord",
    "RefResolutionError",
    "Resolution",
    "ResolvedInstance",
    "SourceOutput",
    "instance_id_for",
    "output_schemas",
    "resolve",
    "select_value",
]
