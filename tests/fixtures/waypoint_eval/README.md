# Waypoint part 5 CPU fixtures

Tiny, legal, synthetic stand-ins. None of these files is copied from an upstream
benchmark, and nothing here is a benchmark result.

- `textcraft_standin/textcraft/` and `textcraft_recipes/recipes/`: a three-recipe
  crafting game with the pinned TextCraft call contract (`TextCraft(minecraft_dir)`,
  `reset(seed) -> (observation, {})`, `step(action) -> 5-tuple`, `inventory`,
  `goal`, and a `crafting_tree` module that lists recipes with `os.listdir`).
- `travelplanner_standin/`: evaluator modules with the pinned TravelPlanner
  function names (`commonsense_constraint.evaluation`, `hard_constraint.evaluation`,
  `eval.eval_score`) and trivial rules; `utils/func.py` imports `gradio` at
  module top so the driver's stub is exercised.
- `worfbench_standin/`: `node_eval.workflow_to_graph_list` and
  `evaluator.graph_evaluator` (`t_eval_nodes`, `t_eval_graph`, `match_node` with
  `match_threshold=0.6`) scoring with declared fake vectors; `node_eval.py`
  imports `LLM.localLLM` at module top so the driver's stub is exercised.

The real pinned sources run only in the isolated evaluation environment
(`tests/test_waypoint_{textcraft,travelplanner,worfbench}.py` integration tests,
skipped unless `WAYPOINT_EVAL_PYTHON` and `WAYPOINT_EVAL_CACHE` are set).
