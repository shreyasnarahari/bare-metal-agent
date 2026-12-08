from __future__ import annotations

import json

import pytest

from bulkhead.policy import TaskPolicy
from steadyhand.tools import build_registry
from switchboard.briefs import Brief, BriefError
from switchboard.eval.supervision_gate import scripted_brief
from switchboard.schema import BriefCompiler, compile_output


def test_canonical_immutable_brief_and_per_parent_grammar():
    registry = build_registry()
    compiler = BriefCompiler.for_parent(registry, TaskPolicy(("get_order",)))
    brief = scripted_brief(tools=["get_order"])
    data = brief.as_dict()
    parsed = compiler.parse_brief(json.dumps(data, indent=1))
    assert parsed.sha256 == brief.sha256
    data["tools"].append("cancel_order")
    assert parsed.as_dict()["tools"] == ["get_order"]
    assert "get_order" in compiler.brief_grammar.text and "cancel_order" not in compiler.brief_grammar.text
    assert compiler == BriefCompiler.for_parent(registry, TaskPolicy(("get_order",)))
    assert compile_output(parsed)[1].sha256
    empty = BriefCompiler.for_parent(registry, TaskPolicy(()))
    assert "empty-array" in empty.brief_grammar.text


@pytest.mark.parametrize("change,field", [
    ({"tools": ["get_order", "get_order"]}, "/tools"),
    ({"required_context_tokens": 0}, "/required_context_tokens"),
    ({"output_schema": {}}, "/"),
    ({"done_when": {"kind": "postconditions"}}, "/done_when"),
    ({"budget": {"max_calls": True}}, "/budget"),
])
def test_outer_schema_rejects_invalid_values(change, field):
    with pytest.raises(BriefError) as error:
        scripted_brief(**change)
    assert error.value.field.startswith(field)


def test_duplicate_json_and_unsupported_inner_schema_are_distinct():
    with pytest.raises(BriefError) as error:
        Brief.parse('{"version":1,"version":1}')
    assert error.value.code == "invalid_json"
    for schema in ('{"type":"string","pattern":"x"}', '{"$ref":"#"}'):
        with pytest.raises(BriefError) as error:
            compile_output(scripted_brief(schema_json=schema))
        assert error.value.code == "unsupported_schema"
        assert error.value.field.startswith("/schema_json/")
