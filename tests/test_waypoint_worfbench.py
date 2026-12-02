"""WorfBench adapter: text conversion, the parser port, model-output validation, the isolated driver, and aggregation.

CPU tests use the synthetic stand-in evaluator with declared fake vectors (plumbing evidence only). The integration
test runs the pinned upstream evaluator with all-mpnet-base-v2 when ``WAYPOINT_EVAL_PYTHON`` and
``WAYPOINT_EVAL_CACHE`` point at the isolated environment and the prepared cache; otherwise it is skipped.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from waypoint.eval import worfbench as wb
from waypoint.eval.datasets import load_lock

ROOT = Path(__file__).parent.parent
STANDIN = ROOT / "tests" / "fixtures" / "waypoint_eval" / "worfbench_standin"


def test_workflow_text_numbers_nodes_in_plan_order_with_start_and_end_edges():
    text = wb.plan_to_workflow({"nodes": [{"id": "a", "goal": "Read the order", "deps": []},
                                          {"id": "b", "goal": "Read the customer", "deps": []},
                                          {"id": "c", "goal": "Write the note", "deps": ["a", "b"]}]})
    assert text == "Node:\n1: Read the order\n2: Read the customer\n3: Write the note\nEdge: (START,1) (START,2) (1,3) (2,3) (3,END)"
    graph = wb.parse_workflow(text)
    assert graph["nodes"] == ["START", "Read the order", "Read the customer", "Write the note", "END"]
    assert graph["edges"] == [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4)]
    assert wb.gold_problems(graph) == []


def test_a_real_planir_plan_converts_by_goals_and_dependencies():
    from waypoint.planir import Plan

    plan = Plan.from_dict(json.loads((ROOT / "tests" / "fixtures" / "waypoint" / "plans" / "valid_linear_read.json")
                                     .read_text())["plan"])
    text = wb.plan_to_workflow(plan)
    assert text.startswith("Node:\n1: ") and "(START,1)" in text and text.endswith(",END)")
    assert len(wb.parse_workflow(text)["nodes"]) == len(plan.nodes) + 2


@pytest.mark.parametrize("nodes,message", [
    ([], "at least one node"),
    ([("a", "x", ()), ("a", "y", ())], "duplicate"),
    ([("a", "x", ("b",)), ("b", "y", ())], "not earlier"),
    ([("a", "two\nlines", ())], "one-line"),
])
def test_workflow_text_refuses_malformed_graphs(nodes, message):
    with pytest.raises(wb.WorfBenchError, match=message):
        wb.workflow_text(nodes)


def test_the_parser_port_matches_upstream_semantics_on_edge_cases():
    assert wb.parse_workflow("no format here") is None  # upstream: "Node" missing -> []
    assert wb.parse_workflow("Node:\n1: a\n2: b\n") is None  # upstream: no edges -> []
    assert wb.parse_workflow("Node:\nEdge: (START,END)") == {"nodes": ["START", "END"], "edges": [(0, 1)]}
    finish = wb.parse_workflow("Node:\n1: a\n2: Finish\nEdge: (START,1) (1,2) (2,END)")
    assert finish["nodes"][-2] == "Finish"  # upstream keeps a trailing Finish node in graph parsing
    assert wb.parse_workflow(None) is None
    assert wb.gold_problems(None) == ["gold_unparseable"]
    assert wb.gold_problems({"nodes": ["START", "a", "END"], "edges": [(0, 7)]}) == ["gold_edge_out_of_range"]
    assert wb.gold_problems({"nodes": ["START", "a", "b", "END"], "edges": [(1, 2), (2, 1)]}) == ["gold_cycle"]


def test_model_replies_are_validated_strictly_and_invalid_ones_carry_a_reason():
    good = json.dumps({"nodes": [{"id": "n1", "goal": "Find files", "deps": []}, {"id": "n2", "goal": "Count", "deps": ["n1"]}]})
    graph, reason = wb.parse_graph_answer(good)
    assert reason is None and wb.plan_to_workflow(graph).endswith("(START,1) (1,2) (2,END)")
    for text, expected in (("not json", "not_json"), (json.dumps({"nodes": []}), "schema"),
                           (json.dumps({"nodes": [{"id": "n1", "goal": "x", "deps": ["n2"]}]}), "forward_or_unknown_dep"),
                           (json.dumps({"nodes": [{"id": "n1", "goal": "x", "deps": []}, {"id": "n1", "goal": "y", "deps": []}]}),
                            "duplicate_id"),
                           (json.dumps({"nodes": [{"id": "n1", "goal": "use api_key=abcdef123456", "deps": []}]}),
                            "secret_like")):
        graph, reason = wb.parse_graph_answer(text)
        assert graph is None and reason == f"invalid_prediction:{expected}"


def test_item_messages_preserve_the_original_turns_and_add_only_the_output_instruction():
    row = {"id": "os_1", "conversations": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                                            {"role": "assistant", "content": "Node:\n1: a\nEdge: (START,1) (1,END)"}]}
    messages = wb.item_messages(row)
    assert messages[:2] == [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert messages[2]["content"] == wb.GRAPH_INSTRUCTION and len(messages) == 3
    with pytest.raises(wb.WorfBenchError):
        wb.item_messages({"id": "x", "conversations": [{"role": "user", "content": "U"}, {"role": "assistant", "content": ""}]})


GOLD = "Node:\n1: find files\n2: count lines\nEdge: (START,1) (1,2) (2,END)"
VECTORS = {"START": [1, 0, 0, 0], "END": [0, 1, 0, 0], "find files": [0, 0, 1, 0], "count lines": [0, 0, 0, 1],
           "locate files": [0, 0, 0.95, 0.1], "bake bread": [0.1, 0.1, 0.1, 0.1]}


def standin_items():
    return [
        wb.EvalItem("os_a", "os", GOLD, "Node:\n1: locate files\n2: count lines\nEdge: (START,1) (1,2) (2,END)"),
        wb.EvalItem("os_b", "os", GOLD, "Node:\n1: bake bread\nEdge: (START,1) (1,END)"),
        wb.EvalItem("os_c", "os", GOLD, None, "invalid_prediction:not_json"),
        wb.EvalItem("wh_a", "wikihow", GOLD, "Node:\nEdge: (START,END)"),  # no predicted nodes: the stand-in raises
        wb.EvalItem("wh_b", "wikihow", GOLD, "just prose, no Node marker"),
    ]


def test_the_driver_runs_the_standin_with_fake_vectors_and_aggregates_like_upstream(tmp_path):
    items = standin_items()
    response = wb.run_evaluator(items, python=sys.executable, source_dir=STANDIN, model_dir=None, fake_vectors=VECTORS,
                                work_dir=tmp_path)
    assert response["evidence"] == "fake_vectors_plumbing_only" and response["threshold"] == 0.6
    statuses = {entry["item_id"]: entry["status"] for entry in response["items"]}
    assert statuses == {"os_a": "scored", "os_b": "scored", "os_c": "invalid_prediction", "wh_a": "evaluator_error",
                        "wh_b": "invalid_prediction"}
    assert wb.check_parse_agreement(items, response) == []
    aggregate = wb.aggregate(items, response)
    node = aggregate["all"]["node"]
    assert node["denominator"] == 5 and node["scored"] == 2  # invalid and errored items stay in the denominator
    assert node["f1_score"] == pytest.approx((1.0 + 0.0) / 5)
    assert aggregate["sources"]["wikihow"]["node"]["f1_score"] == 0.0
    assert aggregate["all"]["status_ids"]["invalid_prediction"] == ["os_c", "wh_b"]
    assert aggregate["all"]["status_ids"]["evaluator_error"] == ["wh_a"]
    assert aggregate["invalid_reasons"] == {"invalid_prediction:not_json": 1}
    assert aggregate["execution_success"].startswith("not_applicable")


def test_the_driver_refuses_a_threshold_mismatch_and_requests_are_checked(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="exactly one"):
        wb.run_evaluator(standin_items(), python=sys.executable, source_dir=STANDIN, model_dir=None)
    with pytest.raises(wb.WorfBenchError, match="duplicate"):
        wb.run_evaluator([standin_items()[0]] * 2, python=sys.executable, source_dir=STANDIN, model_dir=None,
                         fake_vectors=VECTORS)
    monkeypatch.setattr(wb, "MATCH_THRESHOLD", 0.7)
    with pytest.raises(wb.WorfBenchError, match="driver failed"):
        wb.run_evaluator(standin_items()[:1], python=sys.executable, source_dir=STANDIN, model_dir=None,
                         fake_vectors=VECTORS, work_dir=tmp_path)


def test_the_driver_environment_carries_no_secret_and_stays_offline(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "x" * 30)
    monkeypatch.setenv("LOCAL_KEY", "secret-value")
    env = wb.evaluator_environment(3)
    assert "HF_TOKEN" not in env and "LOCAL_KEY" not in env
    assert env["HF_HUB_OFFLINE"] == "1" and env["CUDA_VISIBLE_DEVICES"] == "" and env["OMP_NUM_THREADS"] == "3"
    assert env["PYTHONHASHSEED"] == "0" and env["TOKENIZERS_PARALLELISM"] == "false"


EVAL_PYTHON, EVAL_CACHE = os.environ.get("WAYPOINT_EVAL_PYTHON"), os.environ.get("WAYPOINT_EVAL_CACHE")
integration = pytest.mark.skipif(not (EVAL_PYTHON and EVAL_CACHE),
                                 reason="set WAYPOINT_EVAL_PYTHON and WAYPOINT_EVAL_CACHE for the pinned-upstream probe")


@integration
def test_pinned_upstream_evaluator_with_the_pinned_embedding_model(tmp_path):
    from waypoint.eval.datasets import worfbench_manifest, worfbench_rows
    from waypoint.eval.live import cache_layout

    lock = load_lock()
    paths = cache_layout(EVAL_CACHE, lock)
    rows = worfbench_rows(paths["worfbench_data"], lock=lock, sources=["os"])
    assert len(rows) == 20 and all(not row["problems"] for row in rows)
    manifest = worfbench_manifest(rows, lock=lock, per_source=4, seed=0)
    chosen = {row["item_id"]: row for row in rows if row["item_id"] in manifest.ids}
    items = []
    for item_id, row in chosen.items():  # a prediction that drops the gold's last step, through the PlanIR converter
        goals = row["graph"]["nodes"][1:-1]
        nodes = [{"id": f"n{i}", "goal": g, "deps": [f"n{i - 1}"] if i > 1 else []} for i, g in enumerate(goals, 1)]
        items.append(wb.EvalItem(item_id, "os", row["gold"], wb.plan_to_workflow({"nodes": nodes[:-1] or nodes})))
    response = wb.run_evaluator(items, python=EVAL_PYTHON, source_dir=paths["worfbench_source"],
                                model_dir=paths["embedding_model"], threads=2, work_dir=tmp_path)
    assert response["evidence"] == "pinned_embedding_model" and wb.check_parse_agreement(items, response) == []
    aggregate = wb.aggregate(items, response)
    assert aggregate["all"]["node"]["scored"] == len(items) and 0 < aggregate["all"]["node"]["f1_score"] <= 1
