"""The closed PlanIR v1 response schema, its grammar, and pointer-precise schema problems.

``PLAN_RESPONSE_SCHEMA`` uses only what Toolsmith's ``GBNFCompiler`` supports:
closed objects (``additionalProperties: false``, every property required),
scalar types, scalar enums, homogeneous inline arrays, and ``anyOf [X, null]``.
It has no ``$ref``, no ``pattern``, no general union, no ``const``, and no
length or count keywords; those rules are PlanCheck's, because a grammar that
silently accepted more than the schema allows would be worse than none.
``assert_supported`` walks a schema and raises ``SchemaNotSupportedError`` for
anything outside the subset, and ``compile_plan_grammar`` compiles the schema
for one explicitly selected protocol profile.

``schema_problems`` validates a decoded candidate against the schema with
``jsonschema`` and returns ``(pointer, message)`` pairs whose messages name
fields and JSON types only, never the candidate's values.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from jsonschema import Draft202012Validator

from toolsmith.evaluation.models import canonical_hash
from toolsmith.grammar import CompiledGrammar, GBNFCompiler, SchemaNotSupportedError
from toolsmith.protocols import ToolProtocol

from .planir import ALTERNATIVES, BUDGET_FIELDS, PLAN_EFFECTS, PLAN_KINDS, POST_CHECKS

PLAN_IR_SCHEMA_VERSION = 1
PLAN_SCHEMA_NAME = "waypoint_plan_ir_v1"
MAX_SCHEMA_PROBLEMS = 20
# Keywords the subset allows; everything else (``$ref``, ``pattern``, ``oneOf``, ``const``, ``minItems``...) is refused.
SUPPORTED_KEYWORDS = frozenset({
    "type", "enum", "properties", "required", "additionalProperties", "items", "anyOf", "description", "title",
})


def _nullable(schema: Mapping[str, Any]) -> dict[str, Any]:
    return {"anyOf": [dict(schema), {"type": "null"}]}


def _closed(properties: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "object", "additionalProperties": False, "required": list(properties),
            "properties": dict(properties)}


_STRING = {"type": "string"}
_REF = _closed({"node": _STRING, "pointer": _STRING, "many": {"type": "boolean"}})
_ARGUMENT = _closed({"name": _STRING, "literal_json": _nullable(_STRING), "ref": _nullable(_REF)})
_OUTPUT = _closed({"name": _STRING, "schema_json": _STRING})
_POSTCONDITION = _closed({
    "check": {"type": "string", "enum": list(POST_CHECKS)},
    "pointer": _STRING,
    "value_json": _nullable(_STRING),
    "description": _STRING,
})
_NODE = _closed({
    "id": _STRING,
    "goal": _STRING,
    "kind": {"type": "string", "enum": list(PLAN_KINDS)},
    "tool": _nullable(_STRING),
    "args": {"type": "array", "items": _ARGUMENT},
    "deps": {"type": "array", "items": _STRING},
    "effect": {"type": "string", "enum": list(PLAN_EFFECTS)},
    "resource": _nullable(_STRING),
    "checks": {"type": "array", "items": _STRING},
    "outputs": {"type": "array", "items": _OUTPUT},
    "post": _nullable(_POSTCONDITION),
    "alternatives": {"type": "array", "items": {"type": "string", "enum": list(ALTERNATIVES)}},
})
_BUDGET = _closed({name: {"type": "integer"} for name in BUDGET_FIELDS})
PLAN_RESPONSE_SCHEMA: dict[str, Any] = _closed({
    "plan_version": {"type": "integer"},
    "goal": _STRING,
    "nodes": {"type": "array", "items": _NODE},
    "budget": _BUDGET,
})


def plan_response_schema() -> dict[str, Any]:
    """A fresh copy of the closed response schema."""
    return copy.deepcopy(PLAN_RESPONSE_SCHEMA)


def plan_response_format() -> dict[str, Any]:
    """The strict ``response_format`` a planner's final stage sends."""
    return {"type": "json_schema",
            "json_schema": {"name": PLAN_SCHEMA_NAME, "schema": plan_response_schema(), "strict": True}}


def plan_schema_sha256() -> str:
    return canonical_hash({"version": PLAN_IR_SCHEMA_VERSION, "name": PLAN_SCHEMA_NAME, "schema": PLAN_RESPONSE_SCHEMA})


def assert_supported(schema: Any, pointer: str = "") -> None:
    """Raise ``SchemaNotSupportedError`` for anything outside the grammar subset (open objects included)."""
    if not isinstance(schema, Mapping):
        raise SchemaNotSupportedError("Boolean or non-object schemas are not supported", pointer=pointer)
    for keyword in schema:
        if keyword not in SUPPORTED_KEYWORDS:
            raise SchemaNotSupportedError(f"Unsupported JSON Schema keyword: {keyword!r}", pointer=f"{pointer}/{keyword}",
                                          keyword=keyword)
    if isinstance(schema.get("type"), list):
        raise SchemaNotSupportedError("Type unions are not supported", pointer=f"{pointer}/type", keyword="type")
    if "anyOf" in schema:
        options = schema["anyOf"]
        nulls = [option for option in options if isinstance(option, Mapping) and option.get("type") == "null"]
        if len(options) != 2 or len(nulls) != 1:
            raise SchemaNotSupportedError("Only anyOf [X, null] is supported", pointer=f"{pointer}/anyOf", keyword="anyOf")
        for index, option in enumerate(options):
            assert_supported(option, f"{pointer}/anyOf/{index}")
        return
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            raise SchemaNotSupportedError("Objects must set additionalProperties to false",
                                          pointer=f"{pointer}/additionalProperties", keyword="additionalProperties")
        for name, item in schema.get("properties", {}).items():
            assert_supported(item, f"{pointer}/properties/{name}")
    elif schema.get("type") == "array":
        if "items" not in schema:
            raise SchemaNotSupportedError("Arrays need an inline items schema", pointer=f"{pointer}/items", keyword="items")
        assert_supported(schema["items"], f"{pointer}/items")
    elif "type" not in schema and "enum" not in schema:
        raise SchemaNotSupportedError("A supported type or enum is required", pointer=pointer, keyword="type")


@lru_cache(maxsize=4)
def _compiled(protocol: str) -> CompiledGrammar:
    assert_supported(PLAN_RESPONSE_SCHEMA)
    return GBNFCompiler(protocol=protocol).compile_schema(PLAN_RESPONSE_SCHEMA)


def compile_plan_grammar(protocol: ToolProtocol | str) -> CompiledGrammar:
    """The response grammar for one explicitly selected protocol profile (cached per protocol)."""
    return _compiled(ToolProtocol(protocol).value)


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    Draft202012Validator.check_schema(PLAN_RESPONSE_SCHEMA)
    return Draft202012Validator(PLAN_RESPONSE_SCHEMA)


def _escape(token: Any) -> str:
    return str(token).replace("~", "~0").replace("/", "~1")


def _describe(error: Any) -> list[tuple[str, str]]:
    pointer = "".join(f"/{_escape(part)}" for part in error.absolute_path)
    kind = error.validator
    if kind == "required":
        missing = [name for name in error.validator_value if isinstance(error.instance, Mapping) and name not in error.instance]
        return [(f"{pointer}/{_escape(name)}", "is required") for name in missing]
    return [_describe_one(error, pointer)]


def _describe_one(error: Any, pointer: str) -> tuple[str, str]:
    kind = error.validator
    if kind == "additionalProperties":
        extra = sorted(set(error.instance) - set(error.schema.get("properties", {}))) if isinstance(error.instance, Mapping) else []
        shown = [str(name)[:40] for name in extra[:5]]
        return pointer, f"has unexpected fields {shown}"
    if kind == "type":
        return pointer, f"must be of JSON type {error.validator_value}"
    if kind == "enum":
        return pointer, f"must be one of {list(error.validator_value)}"
    if kind == "anyOf":
        return pointer, "must be null or match its declared shape"
    return pointer, f"violates the schema keyword {kind!r}"


def schema_problems(value: Any) -> list[tuple[str, str]]:
    """Every place a decoded candidate leaves the closed schema (first ``MAX_SCHEMA_PROBLEMS``), in document order."""
    errors = sorted(_validator().iter_errors(value), key=lambda error: [str(part) for part in error.absolute_path])
    seen, problems = set(), []
    for error in errors:
        for problem in _describe(error):
            if problem not in seen and len(problems) < MAX_SCHEMA_PROBLEMS:
                seen.add(problem)
                problems.append(problem)
    return sorted(problems)


__all__ = [
    "MAX_SCHEMA_PROBLEMS",
    "PLAN_IR_SCHEMA_VERSION",
    "PLAN_RESPONSE_SCHEMA",
    "PLAN_SCHEMA_NAME",
    "SUPPORTED_KEYWORDS",
    "assert_supported",
    "compile_plan_grammar",
    "plan_response_format",
    "plan_response_schema",
    "plan_schema_sha256",
    "schema_problems",
]
