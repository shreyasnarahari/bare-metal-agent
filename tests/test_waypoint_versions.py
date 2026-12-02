"""Immutable plan versions: structural diffs, frozen DONE nodes, R3 locality, R4 reuse, and decomposition grafts."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from waypoint.decompose import (
    DECOMPOSITION_SCHEMA,
    DecompositionError,
    child_id,
    graft,
    parse_decomposition,
)
from waypoint.plan_schema import assert_supported
from waypoint.planir import Plan
from waypoint.repair import PATCH_SCHEMA, REPLAN_SCHEMA, content_sha256
from waypoint.versions import (
    ReuseBinding,
    descendants,
    frozen_problems,
    patch_plan,
    patch_problems,
    repair_locality,
    reuse_problems,
    structural_diff,
)

from waypoint_support import repair_case


def plan_of(name):
    return Plan.from_dict(repair_case(name)["plan"])


def test_the_structural_diff_names_nodes_fields_edges_and_envelope():
    old = plan_of("trap_resolved_ticket")
    nodes = list(old.nodes)
    nodes[1] = replace(nodes[1], goal="Set the ticket to pending now", deps=())
    new = Plan(2, old.goal, tuple(nodes[:2]) + (replace(nodes[2], id="n9"),), replace(old.budget, max_replans=0))
    diff = structural_diff(old, new)
    assert diff["added"] == ["n9"] and diff["removed"] == ["n3"]
    assert [item["node"] for item in diff["changed"]] == ["n2"] and "goal" in diff["changed"][0]["fields"]
    assert ["n1", "n2"] in diff["edges_removed"] and ["n1", "n9"] in diff["edges_added"]
    assert diff["envelope"] == ["budget/max_replans"]
    assert structural_diff(old, old) == {"added": [], "removed": [], "changed": [], "edges_added": [],
                                         "edges_removed": [], "envelope": []}


def test_frozen_done_nodes_cannot_change_any_frozen_field():
    old = plan_of("trap_resolved_ticket")
    for field, value in (("goal", "other"), ("tool", "get_order"), ("effect", "write"), ("resource", "ticket:x"),
                         ("checks", ("n2",)), ("post", None), ("deps", ("n3",))):
        nodes = list(old.nodes)
        nodes[0] = replace(nodes[0], **{field: value})
        problems = frozen_problems(old, Plan(2, old.goal, tuple(nodes), old.budget), {"n1"})
        assert problems == [f"DONE node n1 changes {field}"], field
    nodes = list(old.nodes)
    nodes[0] = replace(nodes[0], alternatives=("retry",))  # a repair hint is not a frozen field
    assert frozen_problems(old, Plan(2, old.goal, tuple(nodes), old.budget), {"n1"}) == []


def test_r3_replaces_only_the_failed_node_and_its_descendants():
    old = plan_of("trap_resolved_ticket")
    assert descendants(old, {"n1"}) == {"n1", "n2", "n3"} and descendants(old, {"n2"}) == {"n2", "n3"}
    case = repair_case("trap_resolved_ticket")
    replacement = Plan.from_dict({**case["plan"], "nodes": case["repairs"][0]["nodes"]})
    new = patch_plan(old, {"n2", "n3"}, replacement.nodes, 2)
    assert [node.id for node in new.nodes] == ["n1", "n4"] and new.plan_version == 2
    assert patch_problems(old, new, {"n2", "n3"}, {"n1"}) == []
    assert patch_problems(old, new, {"n1", "n2", "n3"}, {"n1"})[0] == "R3 cannot replace DONE node n1"
    outside = Plan(2, old.goal, (replace(old.nodes[0], goal="changed"),) + new.nodes[1:], old.budget)
    assert any("outside the failed subgraph" in problem for problem in patch_problems(old, outside, {"n2", "n3"}, {"n1"}))
    assert content_sha256(new) != content_sha256(old) and content_sha256(Plan(9, old.goal, old.nodes, old.budget)) \
        == content_sha256(old)  # oscillation compares content, never just the version number


class _Artifacts:
    def __init__(self, broken=()):
        self.broken = set(broken)

    def verify(self, handle):
        if handle in self.broken:
            raise ValueError("corrupt")


def _done(node_id, sha="a" * 64, done=True):
    return SimpleNamespace(done=done, output=f"handle-{node_id}", result_sha256=sha)


def test_r4_reuse_needs_an_explicit_compatible_binding_with_a_verified_artifact():
    case = repair_case("replan_reuse")
    old = Plan.from_dict(case["plan"])
    new = Plan.from_dict(case["repairs"][0]["plan"])
    results = {"n1": _done("n1")}
    good = [ReuseBinding("a1", "n1", "a" * 64)]
    assert reuse_problems(old, new, good, results, _Artifacts()) == []
    assert any("hash differs" in p for p in reuse_problems(old, new, [ReuseBinding("a1", "n1", "b" * 64)], results,
                                                            _Artifacts()))
    assert any("does not verify" in p for p in reuse_problems(old, new, good, results, _Artifacts({"handle-n1"})))
    assert any("is not DONE" in p for p in reuse_problems(old, new, [ReuseBinding("a2", "n2", "a" * 64)], results,
                                                           _Artifacts()))
    assert any("differs from" in p for p in reuse_problems(old, new, [ReuseBinding("a2", "n1", "a" * 64)], results,
                                                            _Artifacts()))  # a different tool cannot bind n1's result
    assert any("bound twice" in p for p in reuse_problems(old, new, good + good, results, _Artifacts()))
    assert repair_locality(["n1", "n2"], ["n1"]) == 0.5 and repair_locality([], ["n1"]) is None


def test_decompositions_are_closed_bounded_and_get_deterministic_ids():
    for schema in (DECOMPOSITION_SCHEMA, PATCH_SCHEMA, REPLAN_SCHEMA):
        assert_supported(schema)  # within Toolsmith's grammar subset
    plan = Plan.from_dict(repair_case("decompose_and")["plan"])
    parent = plan.nodes[2]
    answer = repair_case("decompose_and")["repairs"][0]
    decomposition = parse_decomposition(json.dumps(answer), parent)
    assert decomposition.combinator == "and" and len(decomposition.children) == 2
    assert child_id("n3", 2, 1) == "n3_v2c1" and len(child_id("x" * 32, 12, 4)) <= 32
    for broken, code in (({**answer, "parent_node": "n1"}, "decomposition_wrong_parent"),
                         ({**answer, "children": answer["children"][:1]}, "decomposition_children"),
                         ({**answer, "children": answer["children"] * 3}, "decomposition_children"),
                         ({**answer, "extra": 1}, "decomposition_invalid"),
                         ({**answer, "combinator": "xor"}, "decomposition_invalid")):
        with pytest.raises(DecompositionError) as error:
            parse_decomposition(json.dumps(broken), parent)
        assert error.value.code == code
    with pytest.raises(DecompositionError):
        parse_decomposition("not json", parent)


def test_an_and_graft_keeps_other_nodes_and_rewires_dependents_to_the_last_child():
    plan = Plan.from_dict(repair_case("decompose_and")["plan"])
    decomposition = parse_decomposition(json.dumps(repair_case("decompose_and")["repairs"][0]), plan.nodes[2])
    grafted, group = graft(plan, decomposition, version=2, made_at=2)
    assert [node.id for node in grafted.nodes] == ["n1", "n2", "n3_v2c0", "n3_v2c1"] and grafted.plan_version == 2
    assert grafted.nodes[:2] == plan.nodes[:2]
    last = grafted.nodes[-1]
    assert "n3_v2c0" in last.deps and last.args[0].ref.node == "n3_v2c0"  # sibling refs renamed
    assert group["stand_in"] == "n3_v2c1" and group["children"] == ["n3_v2c0", "n3_v2c1"] and group["branch"] is None
    wrong = json.loads(json.dumps(repair_case("decompose_and")["repairs"][0]))
    wrong["children"][1]["outputs"] = []
    with pytest.raises(DecompositionError) as error:
        graft(plan, parse_decomposition(json.dumps(wrong), plan.nodes[2]), version=2, made_at=2)
    assert error.value.code == "decomposition_outputs"
    stray = json.loads(json.dumps(repair_case("decompose_and")["repairs"][0]))
    stray["children"][0]["deps"] = ["n9"]
    with pytest.raises(DecompositionError) as error:
        graft(plan, parse_decomposition(json.dumps(stray), plan.nodes[2]), version=2, made_at=2)
    assert error.value.code == "decomposition_deps"
    tool_parent = parse_decomposition(json.dumps({**repair_case("decompose_and")["repairs"][0], "parent_node": "n1"}),
                                      plan.nodes[0])
    with pytest.raises(DecompositionError) as error:
        graft(plan, tool_parent, version=2, made_at=2)
    assert error.value.code == "decomposition_parent"  # only a failed subtask is decomposed


def test_an_or_graft_places_one_branch_at_a_time_with_stable_ids():
    plan = Plan.from_dict(repair_case("decompose_or")["plan"])
    decomposition = parse_decomposition(json.dumps(repair_case("decompose_or")["repairs"][0]), plan.nodes[2])
    first, group = graft(plan, decomposition, version=2, made_at=2, branch=0)
    second, group2 = graft(plan, decomposition, version=3, made_at=2, branch=1)
    assert [node.id for node in first.nodes] == ["n1", "n2", "n3_v2c0"] and group["branch"] == 0
    assert [node.id for node in second.nodes] == ["n1", "n2", "n3_v2c1"] and group2["children"] == group["children"]
    with pytest.raises(DecompositionError):
        graft(plan, decomposition, version=4, made_at=2, branch=3)
