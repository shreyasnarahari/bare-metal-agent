"""Static types for PlanIR refs: RFC 6901 pointers, schema selection, and source-to-destination compatibility.

Every function here is pure. Server-side result schemas may use local
``$defs``/``$ref`` (pydantic writes them); ``inline_refs`` expands them once so
selection and compatibility never see a ``$ref``. Model-declared subtask output
schemas get no such allowance: ``check_output_schema`` accepts only the
reviewed Toolsmith grammar subset (closed objects, scalar types and enums,
inline arrays, ``anyOf [X, null]``) within depth and size ceilings.

``select`` walks a pointer through declared object properties and array items.
A property that is not declared is ``bad_pointer``; traversing a scalar or a
non-integer array index is ``bad_pointer``; an unsupported construct
(``allOf``, type lists, open objects with no properties...) is
``unsupported_type``. Passing through a nullable container makes the selection
nullable. A static array index is allowed; part 3 fails an out-of-range index
as ``ref_resolution_failed`` before the handler.

``compatible(source, destination)`` is sound, not complete: it returns
``None`` only when every value the source schema admits is valid for the
destination. A nullable source never fits a non-nullable destination; a plain
string never fits an enum; destination constraints outside the reviewed subset
(``minimum``, ``pattern``...) cannot be proven and are refused unless the source
is an enum whose every member validates. Runtime values are validated again.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from jsonschema import Draft202012Validator

from toolsmith.grammar import GBNFCompiler, SchemaNotSupportedError

from .planir import MAX_POINTER_TOKENS, MAX_SCHEMA_DEPTH, MAX_TEXT_BYTES, utf8_len

ANNOTATIONS = frozenset({"title", "description", "default", "examples", "$schema", "$comment"})
STRUCTURAL = frozenset({"type", "enum", "const", "properties", "required", "additionalProperties", "items", "anyOf"})
MAX_INLINE_DEPTH = 16


class PointerError(ValueError):
    """Not an RFC 6901 JSON Pointer (or longer than the ceilings)."""


class SelectError(ValueError):
    """A pointer does not select a typed value; ``code`` is ``bad_pointer`` or ``unsupported_type``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def parse_pointer(text: str) -> tuple[str, ...]:
    """RFC 6901: ``""`` is the whole value; otherwise ``/``-separated tokens with ``~1`` → ``/`` and ``~0`` → ``~``."""
    if not isinstance(text, str):
        raise PointerError("a pointer is a string")
    if utf8_len(text) > MAX_TEXT_BYTES:
        raise PointerError(f"a pointer is at most {MAX_TEXT_BYTES} bytes")
    if text == "":
        return ()
    if not text.startswith("/"):
        raise PointerError("a non-empty pointer starts with '/'")
    tokens = []
    for raw in text[1:].split("/"):
        index = 0
        while (index := raw.find("~", index)) != -1:
            if raw[index + 1: index + 2] not in ("0", "1"):
                raise PointerError("'~' must be followed by 0 or 1")
            index += 2
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    if len(tokens) > MAX_POINTER_TOKENS:
        raise PointerError(f"a pointer has at most {MAX_POINTER_TOKENS} tokens")
    return tuple(tokens)


def format_pointer(tokens: tuple[str, ...]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def inline_refs(schema: Any, *, root: Any = None, depth: int = 0) -> Any:
    """``schema`` with every local ``#/$defs/...`` (or ``#/definitions/...``) reference expanded; ``$defs`` dropped."""
    root = schema if root is None else root
    if depth > MAX_INLINE_DEPTH:
        raise SelectError("unsupported_type", "the schema's references nest too deeply (recursive?)")
    if isinstance(schema, list):
        return [inline_refs(item, root=root, depth=depth + 1) for item in schema]
    if not isinstance(schema, Mapping):
        return schema
    if "$ref" in schema:
        reference = schema["$ref"]
        if not isinstance(reference, str) or not reference.startswith("#/"):
            raise SelectError("unsupported_type", "only local schema references are supported")
        target: Any = root
        for token in parse_pointer(reference[1:]):
            if not isinstance(target, Mapping) or token not in target:
                raise SelectError("unsupported_type", "a schema reference does not resolve")
            target = target[token]
        merged = {key: value for key, value in schema.items() if key != "$ref"}
        return inline_refs({**target, **merged}, root=root, depth=depth + 1)
    return {key: inline_refs(value, root=root, depth=depth + 1) for key, value in schema.items()
            if key not in ("$defs", "definitions")}


def nullable_inner(schema: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """The non-null branch of ``anyOf [X, null]`` (either order), else ``None``."""
    options = schema.get("anyOf") if isinstance(schema, Mapping) else None
    if not isinstance(options, list) or len(options) != 2:
        return None
    nulls = [option for option in options if isinstance(option, Mapping) and option.get("type") == "null"]
    others = [option for option in options if not (isinstance(option, Mapping) and option.get("type") == "null")]
    if len(nulls) != 1 or len(others) != 1 or not isinstance(others[0], Mapping):
        return None
    return others[0]


def is_null(schema: Mapping[str, Any]) -> bool:
    return isinstance(schema, Mapping) and schema.get("type") == "null"


def make_nullable(schema: Mapping[str, Any]) -> dict[str, Any]:
    if nullable_inner(schema) is not None or is_null(schema):
        return dict(schema)
    return {"anyOf": [dict(schema), {"type": "null"}]}


def array_of(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "array", "items": dict(schema)}


def _structural(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in schema.items() if key not in ANNOTATIONS}


def select(schema: Mapping[str, Any], tokens: tuple[str, ...]) -> Mapping[str, Any]:
    """The schema of the value ``tokens`` selects inside a value of ``schema`` (already inlined)."""
    current: Mapping[str, Any] = schema
    through_null = False
    for position, token in enumerate(tokens):
        where = format_pointer(tokens[: position + 1])
        inner = nullable_inner(current)
        if inner is not None:
            current, through_null = inner, True
        kind = current.get("type")
        if isinstance(kind, list) or any(key in current for key in ("allOf", "oneOf", "not", "if")):
            raise SelectError("unsupported_type", f"{where} passes through an unsupported schema construct")
        if kind == "object":
            properties = current.get("properties")
            if not isinstance(properties, Mapping) or token not in properties:
                raise SelectError("bad_pointer", f"{where} names no declared property")
            current = properties[token]
        elif kind == "array":
            if not (token.isdigit() and (token == "0" or not token.startswith("0"))):
                raise SelectError("bad_pointer", f"{where} is not an array index")
            if not isinstance(current.get("items"), Mapping):
                raise SelectError("unsupported_type", f"{where} indexes an array without an items schema")
            current = current["items"]
        else:
            raise SelectError("bad_pointer", f"{where} traverses a {kind or 'untyped'} value")
        if not isinstance(current, Mapping):
            raise SelectError("unsupported_type", f"{where} has a boolean schema")
    return make_nullable(current) if through_null else current


def items_for_fanout(schema: Mapping[str, Any]) -> Mapping[str, Any]:
    """The item schema of a non-nullable array selection (a fan-out's instance type)."""
    if nullable_inner(schema) is not None or is_null(schema):
        raise SelectError("fanout_invalid", "a fan-out selection may be null")
    if schema.get("type") != "array" or not isinstance(schema.get("items"), Mapping):
        raise SelectError("fanout_invalid", "a fan-out selection must be a typed array")
    return schema["items"]


def type_name(schema: Mapping[str, Any]) -> str:
    """A short, value-free description of a schema's type for diagnostics."""
    inner = nullable_inner(schema)
    if inner is not None:
        return f"{type_name(inner)} or null"
    if "enum" in schema:
        return f"enum of {len(schema['enum'])}"
    if "const" in schema:
        return "constant"
    kind = schema.get("type")
    if kind == "array" and isinstance(schema.get("items"), Mapping):
        return f"array of {type_name(schema['items'])}"
    return str(kind) if kind is not None else "untyped"


def _validates(value: Any, schema: Mapping[str, Any]) -> bool:
    try:
        return Draft202012Validator(dict(schema)).is_valid(value)
    except Exception:  # an invalid destination schema proves nothing
        return False


def compatible(source: Mapping[str, Any], destination: Mapping[str, Any], *, depth: int = 0) -> str | None:
    """``None`` when every value of ``source`` is valid for ``destination``; otherwise a value-free reason."""
    if depth > MAX_SCHEMA_DEPTH * 2:
        return "the schemas nest too deeply to compare"
    destination = _structural(destination) if isinstance(destination, Mapping) else destination
    if destination in (True, {}):
        return None
    if not isinstance(destination, Mapping) or not isinstance(source, Mapping):
        return "a boolean schema cannot be compared"
    source = _structural(source)
    target_inner = nullable_inner(destination)
    if target_inner is not None:
        if is_null(source):
            return None
        source_inner = nullable_inner(source)
        return compatible(source_inner if source_inner is not None else source, target_inner, depth=depth + 1)
    if nullable_inner(source) is not None:
        return f"the source may be null; the destination is {type_name(destination)}"
    if is_null(source):
        return None if destination.get("type") == "null" else f"the source is null; the destination is {type_name(destination)}"
    members = source["enum"] if "enum" in source else [source["const"]] if "const" in source else None
    if members is not None:
        bad = sum(1 for member in members if not _validates(member, destination))
        return None if not bad else f"{bad} source enum member(s) are invalid for the destination"
    if "enum" in destination or "const" in destination:
        return f"the destination is an enum; a {type_name(source)} source is not provably a member"
    unprovable = sorted(set(destination) - STRUCTURAL)
    if unprovable:
        return f"destination constraint(s) {unprovable} cannot be proven statically"
    if "anyOf" in destination:
        return "the destination is a general union"
    target_type, source_type = destination.get("type"), source.get("type")
    if target_type is None:
        return None
    if source_type is None or isinstance(source_type, list) or isinstance(target_type, list):
        return f"the source type {type_name(source)} is not a single declared type"
    if not (source_type == target_type or (target_type == "number" and source_type == "integer")):
        return f"source type {type_name(source)} is not {type_name(destination)}"
    if target_type == "object":
        source_props = source.get("properties", {}) if isinstance(source.get("properties"), Mapping) else {}
        target_props = destination.get("properties", {}) if isinstance(destination.get("properties"), Mapping) else {}
        source_required = set(source.get("required", ()))
        for name, target_schema in target_props.items():
            if name in destination.get("required", ()) and name not in source_required:
                return f"the destination requires property {name!r}, which the source does not guarantee"
            if name in source_props:
                reason = compatible(source_props[name], target_schema, depth=depth + 1)
                if reason is not None:
                    return f"property {name!r}: {reason}"
        if destination.get("additionalProperties") is False:
            if source.get("additionalProperties") is not False:
                return "the source object is open; the destination is closed"
            extra = sorted(set(source_props) - set(target_props))
            if extra:
                return f"the source has properties {extra[:5]} the destination does not allow"
    if target_type == "array":
        target_items = destination.get("items")
        if isinstance(target_items, Mapping):
            source_items = source.get("items")
            if not isinstance(source_items, Mapping):
                return "the source array has no item type"
            reason = compatible(source_items, target_items, depth=depth + 1)
            if reason is not None:
                return f"items: {reason}"
    return None


_OUTPUT_COMPILER = GBNFCompiler(max_depth=MAX_SCHEMA_DEPTH, max_rules=256)


def check_output_schema(schema: Any) -> dict[str, Any]:
    """A model-declared subtask output schema, if it is inside the reviewed subset; else ``SchemaNotSupportedError``."""
    if not isinstance(schema, Mapping):
        raise SchemaNotSupportedError("An output schema must be a JSON object")
    _OUTPUT_COMPILER.compile_schema(schema)
    return copy.deepcopy(dict(schema))


def schema_json_text(schema: Mapping[str, Any]) -> str:
    return json.dumps(schema, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


__all__ = [
    "PointerError",
    "SelectError",
    "array_of",
    "check_output_schema",
    "compatible",
    "format_pointer",
    "inline_refs",
    "is_null",
    "items_for_fanout",
    "make_nullable",
    "nullable_inner",
    "parse_pointer",
    "schema_json_text",
    "select",
    "type_name",
]
