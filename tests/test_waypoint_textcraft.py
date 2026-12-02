"""TextCraft adapter: pinned-source preparation, the environment driver, action parsing, adapt recursion, and evidence.

CPU tests drive the synthetic three-recipe stand-in with a scripted model (plumbing evidence, never a TextCraft
score). The integration test runs the pinned environment with the pinned recipes when ``WAYPOINT_EVAL_PYTHON`` and
``WAYPOINT_EVAL_CACHE`` are set.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

from waypoint.eval import textcraft as tc
from waypoint.eval.datasets import load_lock, textcraft_manifest
from waypoint.eval.live import ScriptedBenchmarkModel

ROOT = Path(__file__).parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "waypoint_eval"
STANDIN, RECIPES = FIXTURES / "textcraft_standin", FIXTURES / "textcraft_recipes"


def env_factory(seed):
    return tc.EnvClient(sys.executable, STANDIN, RECIPES, seed)


def test_the_driver_resets_steps_and_reads_inventory_in_its_own_process():
    with env_factory(0) as env:
        assert env.reset_record["goal"] == "minecraft:torch"  # the deepest recipe (sorted listing)
        assert "Goal: craft torch." in env.reset_record["observation"]
        step = env.step("get 1 log")
        assert step["observation"] == "Got 1 log" and step["inventory"] == {"minecraft:log": 1} and step["reward"] == 0
        assert env.inventory() == {"minecraft:log": 1}  # a read, not an action
        assert env.step("dance")["observation"] == "Could not execute dance"
    with pytest.raises(tc.EnvironmentUnavailable):
        tc.EnvClient(sys.executable, STANDIN, FIXTURES / "missing", 0).start()


@pytest.mark.parametrize("text,expected", [
    ("get 2 log", ("get 2 log", True)),
    ("> craft 4 plank using 1 log\nbecause...", ("craft 4 plank using 1 log", True)),
    ("inventory", ("inventory", True)),
    ("I will think first", ("I will think first", False)),
    ("", (None, False)),
    (None, (None, False)),
])
def test_actions_are_the_first_line_and_the_environment_judges_them(text, expected):
    assert tc.parse_action(text) == expected


SOLUTION = ["get 1 log", "craft 4 plank using 1 log", "craft 4 stick using 2 plank", "get 1 coal",
            "craft 4 torch using 1 stick, 1 coal"]


def scripted(actions, decomposition=None):
    queue = list(actions)

    def script(purpose, messages, schema):
        if purpose == "planner":
            return json.dumps(decomposition) if decomposition is not None else "not json"
        return queue.pop(0) if queue else "inventory"

    return ScriptedBenchmarkModel(script)


def test_a_direct_solution_succeeds_by_the_environments_reward_with_ordered_evidence(tmp_path):
    record = tc.run_episode(0, env_factory=env_factory, model=scripted(SOLUTION), config=tc.TextCraftConfig(max_steps=8),
                            owner="u", evidence_path=tmp_path / "e.jsonl")
    assert record["outcome"] == "success" and record["task_success"] is True and record["steps"] == 5
    assert record["purposes"] == {"agent": 5} and record["decompositions"] == 0 and record["depth_reached"] == 1
    lines = [json.loads(line) for line in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert [line["seq"] for line in lines] == list(range(1, len(lines) + 1))
    assert lines[0]["kind"] == "reset" and lines[-1] == {"kind": "finished", "outcome": "success", "seq": len(lines), "steps": 5}
    actions = [line for line in lines if line["kind"] == "action"]
    assert [a["action"] for a in actions] == SOLUTION and actions[-1]["reward"] == 1
    assert record["evidence_sha256"] == hashlib.sha256((tmp_path / "e.jsonl").read_bytes()).hexdigest()


def test_prose_never_counts_and_the_budget_is_max_steps_times_depth(tmp_path):
    claim = scripted(["I crafted the torch, done!"] * 20)
    record = tc.run_episode(0, env_factory=env_factory, model=claim, config=tc.TextCraftConfig(max_steps=3),
                            owner="u", evidence_path=tmp_path / "e.jsonl")
    assert record["outcome"] == "budget_exhausted" and record["steps"] == 3 and record["invalid_actions"] == 3
    deep = tc.run_episode(0, env_factory=env_factory, model=scripted([], decomposition=None),
                          config=tc.TextCraftConfig(max_depth=3, max_steps=2), owner="u", evidence_path=tmp_path / "d.jsonl")
    assert deep["outcome"] == "failure" and deep["steps"] == 2 and deep["purposes"] == {"agent": 2, "planner": 1}
    assert tc.TextCraftConfig(max_depth=3, max_steps=2).total_steps == 6


def test_adapt_decomposes_after_a_failed_direct_attempt_and_checks_subgoals_by_inventory(tmp_path):
    actions = ["inventory", "inventory", "inventory",  # the direct attempt fails (its 3-step allowance)
               "get 1 log", "craft 4 plank using 1 log",  # child 1: 4 plank
               "craft 4 stick using 2 plank",  # child 2: 1 stick
               "get 1 coal", "craft 4 torch using 1 stick, 1 coal"]  # retry the target
    decomposition = {"children": [{"item": "plank", "count": 4}, {"item": "stick", "count": 1}]}
    record = tc.run_episode(0, env_factory=env_factory, model=scripted(actions, decomposition),
                            config=tc.TextCraftConfig(max_depth=3, max_steps=3), owner="u", evidence_path=tmp_path / "e.jsonl")
    assert record["outcome"] == "success" and record["decompositions"] == 1 and record["depth_reached"] == 2
    assert record["purposes"] == {"agent": 8, "planner": 1} and record["steps"] == 8 <= 9  # within 3 * 3
    kinds = [json.loads(line)["kind"] for line in (tmp_path / "e.jsonl").read_text().splitlines()]
    assert "decomposition" in kinds and kinds.count("inventory_read") >= 3


def test_an_unavailable_model_or_environment_is_infrastructure_not_failure(tmp_path):
    with pytest.raises(tc.ModelUnavailable):
        tc.run_episode(0, env_factory=env_factory, model=ScriptedBenchmarkModel(lambda p, m, s: None),
                       config=tc.TextCraftConfig(), owner="u", evidence_path=tmp_path / "e.jsonl")
    with pytest.raises(tc.EnvironmentUnavailable):
        tc.run_episode(0, env_factory=lambda seed: tc.EnvClient(sys.executable, STANDIN, FIXTURES / "nowhere", seed),
                       model=scripted(SOLUTION), config=tc.TextCraftConfig(), owner="u", evidence_path=tmp_path / "f.jsonl")


def test_source_preparation_and_recipe_trees_are_hash_checked(tmp_path):
    checkout = tmp_path / "checkout" / "TextCraft"
    checkout.mkdir(parents=True)
    for name in ("env.py", "utils.py", "crafting_tree.py"):
        (checkout / name).write_text(f"# {name}\n")
    expected = {f"TextCraft/{n}": hashlib.sha256(f"# {n}\n".encode()).hexdigest() for n in ("env.py", "utils.py", "crafting_tree.py")}
    out = tc.prepare_source(tmp_path / "checkout", tmp_path / "prepared", expected)
    assert sorted(p.name for p in (out / "textcraft").iterdir()) == ["__init__.py", "crafting_tree.py", "env.py", "utils.py"]
    with pytest.raises(tc.TextCraftError, match="differs"):
        tc.prepare_source(tmp_path / "checkout", tmp_path / "p2", {**expected, "TextCraft/env.py": "0" * 64})
    count, digest = tc.recipe_tree_sha256(RECIPES / "recipes")
    assert count == 3 and tc.verify_recipes(RECIPES, files=3, tree_sha256=digest)["files"] == 3
    with pytest.raises(tc.TextCraftError, match="not the pinned tree"):
        tc.verify_recipes(RECIPES, files=3, tree_sha256="0" * 64)


def test_the_depth_curve_needs_identical_seeds_at_every_depth():
    episodes = {1: [{"seed": 0, "task_success": False, "decompositions": 0, "model_calls": 3, "steps": 3},
                    {"seed": 1, "task_success": None, "model_calls": 0, "steps": 0}],
                2: [{"seed": 0, "task_success": True, "decompositions": 1, "model_calls": 9, "steps": 7},
                    {"seed": 1, "task_success": True, "decompositions": 0, "model_calls": 5, "steps": 5}]}
    curve = tc.depth_points(episodes)
    assert curve["seeds"] == [0, 1]
    assert [(p["max_depth"], p["successes"], p["scored"]) for p in curve["points"]] == [(1, 0, 1), (2, 2, 2)]
    assert curve["points"][0]["infrastructure"] == [1] and curve["points"][1]["decomposed"] == 1
    with pytest.raises(ValueError, match="identical seeds"):
        tc.depth_points({1: [{"seed": 0, "task_success": True}], 2: [{"seed": 5, "task_success": True}]})
    manifest = textcraft_manifest([0, 1, 2], lock=load_lock())
    assert manifest.ids == ["tc_seed_0000", "tc_seed_0001", "tc_seed_0002"] and manifest.revision["sorted_recipe_listing"]


EVAL_PYTHON, EVAL_CACHE = os.environ.get("WAYPOINT_EVAL_PYTHON"), os.environ.get("WAYPOINT_EVAL_CACHE")


@pytest.mark.skipif(not (EVAL_PYTHON and EVAL_CACHE), reason="set WAYPOINT_EVAL_PYTHON and WAYPOINT_EVAL_CACHE")
def test_pinned_environment_with_pinned_recipes_is_deterministic_per_seed(tmp_path):
    from waypoint.eval.live import cache_layout

    lock = load_lock()
    paths = cache_layout(EVAL_CACHE, lock)
    goals = []
    for _ in range(2):
        with tc.EnvClient(EVAL_PYTHON, paths["textcraft_source"], paths["minecraft"], 0) as env:
            goals.append((env.reset_record["goal"], env.reset_record["observation"]))
            assert env.step("inventory")["observation"].startswith("Inventory:")
    assert goals[0] == goals[1] and goals[0][0] == "minecraft:cyan_banner"
    record = tc.run_episode(1, env_factory=lambda seed: tc.EnvClient(EVAL_PYTHON, paths["textcraft_source"], paths["minecraft"], seed),
                            model=scripted([]), config=tc.TextCraftConfig(max_steps=2), owner="u",
                            evidence_path=tmp_path / "e.jsonl")
    assert record["outcome"] == "budget_exhausted" and record["steps"] == 2
