"""PlanIR v1 values, the closed response schema and its grammar, pointers, schema selection, and type compatibility."""

import copy
import dataclasses
import json

import pytest
from jsonschema import Draft202012Validator

from toolsmith.grammar import GBNFCompiler, SchemaNotSupportedError
from toolsmith.protocols import ToolProtocol
from waypoint.plan_schema import (
    PLAN_IR_SCHEMA_VERSION,
    PLAN_RESPONSE_SCHEMA,
    assert_supported,
    compile_plan_grammar,
    plan_response_format,
    plan_response_schema,
    plan_schema_sha256,
    schema_problems,
)
from waypoint.planir import (
    MAX_LITERAL_BYTES,
    MAX_LITERAL_DEPTH,
    Diagnostic,
    LiteralError,
    Plan,
    PlanIRError,
    candidate_sha256,
    decode_bounded_json,
)
from waypoint.types_check import (
    PointerError,
    SelectError,
    check_output_schema,
    compatible,
    format_pointer,
    inline_refs,
    items_for_fanout,
    parse_pointer,
    select,
)
from waypoint_support import plan_fixture


def valid_plan():
    return copy.deepcopy(plan_fixture("valid_ref_write")["plan"])


def test_plans_round_trip_canonically_and_are_immutable():
    raw = valid_plan()
    plan = Plan.from_dict(raw)
    assert plan.as_dict() == raw
    assert Plan.from_json(json.dumps(raw)).sha256 == plan.sha256 == Plan.from_dict(json.loads(plan.canonical_json())).sha256
    assert json.loads(plan.canonical_json()) == raw and plan.plan_version == 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.goal = "changed"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.nodes[0].args[0].ref = None  # type: ignore[misc]
    exported = plan.as_dict()
    exported["nodes"][0]["goal"] = "mutated"
    assert plan.nodes[0].goal != "mutated"  # as_dict returns fresh containers
    assert isinstance(plan.nodes, tuple) and isinstance(plan.nodes[1].args, tuple)
    # The schema version is part of the identity: the same plan under another version would hash differently.
    assert plan.sha256 != candidate_sha256(plan.canonical_json())


def test_plan_from_dict_names_the_first_field_off_the_closed_shape():
    raw = valid_plan()
    raw["nodes"][1]["args"][0]["ref"]["many"] = "no"
    with pytest.raises(PlanIRError) as exc:
        Plan.from_dict(raw)
    assert exc.value.pointer == "/nodes/1/args/0/ref/many"
    raw = valid_plan()
    del raw["budget"]["max_replans"]
    with pytest.raises(PlanIRError, match="/budget/max_replans"):
        Plan.from_dict(raw)
    raw = valid_plan()
    raw["nodes"][0]["extra"] = 1
    with pytest.raises(PlanIRError, match="unexpected fields"):
        Plan.from_dict(raw)
    with pytest.raises(PlanIRError, match="strict JSON"):
        Plan.from_json('{"plan_version": 1, "plan_version": 1}')  # duplicate keys are rejected


def test_the_response_schema_is_closed_and_inside_the_grammar_subset():
    assert_supported(PLAN_RESPONSE_SCHEMA)
    Draft202012Validator.check_schema(PLAN_RESPONSE_SCHEMA)

    def walk(schema, pointer=""):
        if isinstance(schema, dict):
            if schema.get("type") == "object":
                assert schema["additionalProperties"] is False, pointer
                assert schema["required"] == list(schema["properties"]), pointer  # every field required
            for key in ("$ref", "pattern", "oneOf", "allOf", "const", "minItems", "maxLength", "patternProperties"):
                assert key not in schema, pointer
            for key, value in schema.items():
                walk(value, f"{pointer}/{key}")
        elif isinstance(schema, list):
            for index, item in enumerate(schema):
                walk(item, f"{pointer}/{index}")

    walk(PLAN_RESPONSE_SCHEMA)
    response_format = plan_response_format()
    assert response_format["type"] == "json_schema" and response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == PLAN_RESPONSE_SCHEMA
    copy_ = plan_response_schema()
    copy_["properties"]["goal"]["type"] = "integer"
    assert PLAN_RESPONSE_SCHEMA["properties"]["goal"]["type"] == "string"  # callers get a fresh copy
    assert len(plan_schema_sha256()) == 64 and PLAN_IR_SCHEMA_VERSION == 1


@pytest.mark.parametrize("protocol", list(ToolProtocol))
def test_the_grammar_compiles_deterministically_for_each_explicit_protocol(protocol):
    grammar = compile_plan_grammar(protocol)
    again = GBNFCompiler(protocol=protocol).compile_schema(PLAN_RESPONSE_SCHEMA)
    assert grammar.text == again.text and grammar.sha256 == again.sha256
    assert grammar.mode == "schema" and grammar.protocol == ToolProtocol(protocol).value
    assert "root" in grammar.text


@pytest.mark.parametrize("variant, keyword", [
    ({"type": "object", "properties": {"x": {"$ref": "#/$defs/y"}}, "additionalProperties": False, "$defs": {}}, "$defs"),
    ({"type": "string", "pattern": "^n[0-9]+$"}, "pattern"),
    ({"oneOf": [{"type": "string"}, {"type": "integer"}]}, "oneOf"),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "anyOf"),
    ({"type": "object", "properties": {"x": {"type": "string"}}}, "additionalProperties"),
    ({"type": ["string", "null"]}, "type"),
    ({"type": "array"}, "items"),
    ({"type": "string", "const": "x"}, "const"),
])
def test_every_unsupported_schema_feature_is_rejected_explicitly(variant, keyword):
    with pytest.raises(SchemaNotSupportedError) as exc:
        assert_supported(variant)
    assert exc.value.keyword == keyword or keyword in str(exc.value)
    # Toolsmith's compiler (the grammar the server enforces) refuses the same features.
    with pytest.raises(SchemaNotSupportedError):
        GBNFCompiler().compile_schema(variant)


def test_schema_problems_are_pointer_precise_and_never_echo_values():
    secret_like = "ord_SECRET_VALUE_123"
    value = {"plan_version": "1", "goal": secret_like, "nodes": [{"id": secret_like}], "budget": {"max_llm_calls": 1}}
    problems = schema_problems(value)
    pointers = [pointer for pointer, _ in problems]
    assert "/plan_version" in pointers and "/nodes/0/goal" in pointers and "/budget/max_replans" in pointers
    assert all(secret_like not in message for _, message in problems)
    assert schema_problems(valid_plan()) == []
    assert problems == sorted(problems) and len(problems) <= 20


def test_bounded_literals_are_strict_and_never_evaluated():
    assert decode_bounded_json('{"a": [1, 2.5, "x"]}') == {"a": [1, 2.5, "x"]}
    for text, reason in (("NaN", "strict JSON"), ('{"a": 1, "a": 2}', "strict JSON"), ("__import__('os')", "strict JSON"),
                         ("x" * (MAX_LITERAL_BYTES + 1), "larger"), ("[" * (MAX_LITERAL_DEPTH + 1) + "]" * (MAX_LITERAL_DEPTH + 1), "deeper")):
        with pytest.raises(LiteralError, match=reason):
            decode_bounded_json(text)


def test_diagnostics_have_stable_codes_and_bounded_messages():
    diagnostic = Diagnostic("dangling_ref", "n4", "/nodes/3/args/0/ref/node", "x" * 1000, ("n7", "n7", "n2"), "a" * 64, 0)
    assert len(diagnostic.message) <= 240 and diagnostic.related_nodes == ("n2", "n7")
    assert Diagnostic.from_dict(diagnostic.as_dict()) == diagnostic
    assert set(diagnostic.as_dict()) == {"code", "node_id", "field", "message", "related_nodes", "plan_sha256", "round"}
    with pytest.raises(ValueError, match="unknown diagnostic code"):
        Diagnostic("made_up", None, "", "")


def test_rfc6901_pointers_parse_escape_and_bound():
    assert parse_pointer("") == ()
    assert parse_pointer("/result/a~1b/c~0d/0") == ("result", "a/b", "c~d", "0")
    assert format_pointer(("result", "a/b", "c~d")) == "/result/a~1b/c~0d"
    for bad in ("result/x", "/a~2", "/a~", "/" + "/".join(["x"] * 9), "/" + "x" * 300):
        with pytest.raises(PointerError):
            parse_pointer(bad)


def order_schema():
    from waypoint.tasks import store_registry

    return inline_refs(store_registry().result_schema("get_order"))


def test_selection_walks_declared_properties_items_and_nullable_containers():
    schema = order_schema()
    assert "$defs" not in json.dumps(schema) and "$ref" not in json.dumps(schema)
    assert select(schema, ("order_id",))["type"] == "string"
    assert select(schema, ("items", "0", "quantity"))["type"] == "integer"
    assert select(schema, ("items",))["type"] == "array"
    assert items_for_fanout(select(schema, ("items",)))["type"] == "object"
    for tokens, code in ((("orderId",), "bad_pointer"), (("order_id", "x"), "bad_pointer"), (("items", "first"), "bad_pointer"),
                         (("items", "01"), "bad_pointer")):
        with pytest.raises(SelectError) as exc:
            select(schema, tokens)
        assert exc.value.code == code
    nullable = {"anyOf": [{"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False}, {"type": "null"}]}
    assert select(nullable, ("a",)) == {"anyOf": [{"type": "string"}, {"type": "null"}]}  # through a nullable container
    with pytest.raises(SelectError) as exc:
        select({"allOf": [{"type": "string"}]}, ("a",))
    assert exc.value.code in ("bad_pointer", "unsupported_type")
    with pytest.raises(SelectError) as exc:
        items_for_fanout({"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]})
    assert exc.value.code == "fanout_invalid"


def test_compatibility_is_sound():
    string, number, integer = {"type": "string"}, {"type": "number"}, {"type": "integer"}
    nullable_string = {"anyOf": [string, {"type": "null"}]}
    enum = {"type": "string", "enum": ["open", "pending", "resolved"]}
    assert compatible(string, string) is None and compatible(integer, number) is None
    assert compatible(number, integer) is not None  # a number is not always an integer
    assert compatible(nullable_string, string) is not None and compatible(string, nullable_string) is None
    assert compatible({"type": "null"}, nullable_string) is None
    assert compatible(string, enum) is not None  # a free string is not provably a member
    assert compatible({"type": "string", "enum": ["open", "pending"]}, enum) is None
    assert compatible({"type": "string", "enum": ["open", "closed"]}, enum) is not None
    assert compatible(string, {"type": "string", "minLength": 3}) is not None  # unprovable constraint
    assert compatible({"type": "array", "items": integer}, {"type": "array", "items": number}) is None
    assert compatible({"type": "array", "items": string}, {"type": "array", "items": number}) is not None
    closed = {"type": "object", "properties": {"a": string}, "required": ["a"], "additionalProperties": False}
    wider = {"type": "object", "properties": {"a": string, "b": string}, "required": ["a"], "additionalProperties": False}
    assert compatible(closed, wider) is None and compatible(wider, closed) is not None
    assert compatible({"type": "object", "properties": {"a": string}, "additionalProperties": False}, closed) is not None
    assert compatible(string, {}) is None and compatible(string, {"description": "anything"}) is None


def test_subtask_output_schemas_use_only_the_reviewed_subset():
    assert check_output_schema({"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"],
                                "additionalProperties": False})["type"] == "object"
    for bad in ({"type": "string", "pattern": "x"}, {"type": "object"}, {"$ref": "#/x"}, ["not", "an", "object"]):
        with pytest.raises(SchemaNotSupportedError):
            check_output_schema(bad)
