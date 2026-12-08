"""Compile delegations against the lead's frozen catalog and validate bounded wire values."""

from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet, Any

from bulkhead.policy import TaskPolicy
from jsonschema import Draft202012Validator
from steadyhand.registry import SteadyhandRegistry
from toolsmith.grammar import CompiledGrammar, GBNFCompiler, GrammarConfigurationError, SchemaNotSupportedError
from toolsmith.validation import StructuredOutputValidator

from .briefs import Brief, BriefError, Diagnostic, Result, brief_schema, decode_json, result_schema
from .types import check_run_id


@dataclass(frozen=True)
class BriefCompiler:
    allowed_tools: tuple[str, ...]
    parent_policy_sha256: str
    parent_schema_sha256: str
    brief_grammar: CompiledGrammar
    result_grammar: CompiledGrammar

    @classmethod
    def for_parent(cls, registry: SteadyhandRegistry, task_policy: TaskPolicy) -> BriefCompiler:
        if not registry.frozen:
            raise ValueError("the parent registry must be frozen")
        allowed = tuple(name for name in registry.names() if name in task_policy.tools)
        compiler = GBNFCompiler()
        return cls(allowed, task_policy.sha256(), registry.schemas_sha256(),
                   compiler.compile_schema(brief_schema(allowed)), compiler.compile_schema(result_schema()))

    def parse_brief(self, text: str) -> Brief:
        brief = Brief.parse(text)
        if any(name not in self.allowed_tools for name in brief.as_dict()["tools"]):
            raise BriefError("unknown_tool", "/tools", "tool is outside the parent's authorized catalog")
        return brief

    def parse_result(self, text: str, brief: Brief, *, validate_value: bool = True) -> Result:
        result = Result.parse(text)
        # Toolsmith performs JSON schema validation using the same outer contract as decoding.
        StructuredOutputValidator(result_schema(artifact_metadata=True)).validate(text)
        data, proposal = result.as_dict(), brief.as_dict()
        if data["brief_id"] != proposal["brief_id"]:
            raise BriefError("result_mismatch", "/brief_id", "result belongs to another Brief")
        if proposal["initial_trust"] == "untrusted" and data["trust"] != "untrusted":
            raise BriefError("result_mismatch", "/trust", "result cannot discard taint")
        if data["status"] == "completed":
            field = proposal["return"]
            if data[field] is None:
                raise BriefError("result_mismatch", "/" + field, "result does not supply the declared return form")
            if validate_value and field == "value_json":
                schema, _ = compile_output(brief)
                if not Draft202012Validator(schema).is_valid(decode_json(data[field], "/value_json")):
                    raise BriefError("invalid_output", "/value_json", "return value does not match the output schema")
        return result

    def check(self, text: str, *, predicates: AbstractSet[str] = frozenset()) -> tuple[Diagnostic, ...]:
        brief = None
        try:
            brief = Brief.parse(text)
            self.parse_brief(text)
            compile_output(brief)
            check_predicates(brief, predicates)
        except BriefError as exc:
            return (diagnostic(exc, brief),)
        return ()


def diagnostic(error: BriefError, brief: Brief | None = None) -> Diagnostic:
    identifier = brief.as_dict()["brief_id"] if brief is not None else None
    if identifier is not None:
        check_run_id(identifier)
    return Diagnostic(error.code, identifier, error.field or "/", error.message)


def check_predicates(brief: Brief, declared: AbstractSet[str]) -> None:
    for index, condition in enumerate(brief.as_dict()["postconditions"]):
        if condition["kind"] == "judge" and condition["predicate"] not in declared:
            raise BriefError("unknown_predicate", f"/postconditions/{index}/predicate",
                             "judge predicate was not declared by the task")


def compile_output(brief: Brief) -> tuple[dict[str, Any], CompiledGrammar]:
    schema = decode_json(brief.as_dict()["schema_json"], "/schema_json")
    try:
        grammar = GBNFCompiler().compile_schema(schema)
    except SchemaNotSupportedError as exc:
        raise BriefError("unsupported_schema", "/schema_json" + exc.pointer,
                         "output schema is outside Toolsmith's supported subset") from None
    except GrammarConfigurationError:
        raise BriefError("unsupported_schema", "/schema_json", "output schema exceeds grammar bounds") from None
    return schema, grammar
