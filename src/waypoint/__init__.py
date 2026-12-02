"""Waypoint: planning and multi-step task decomposition over Toolsmith, Steadyhand, Bulkhead, and Tidemark.

Part 1 delivers the shaped own-task suite (``waypoint.tasks``), the strict run
manifest and run journal (``waypoint.manifest``, ``waypoint.journal``), record
replay (``waypoint.replay``), the shared runtime (``waypoint.runtime``), and the
existing-loop ReAct baseline with autotune and record-only reports
(``waypoint.eval``). Part 2 adds PlanIR v1 (``waypoint.planir``,
``waypoint.plan_schema``), PlanCheck (``waypoint.check``, ``waypoint.types_check``),
reviewed tool contracts (``waypoint.tool_contracts``), whole-plan Bulkhead
preflight (``waypoint.preflight``), the two explicit planner profiles
(``waypoint.planner``), and recorded-planner replay. Part 3 adds execution:
output artifacts (``waypoint.artifacts``), typed ref substitution
(``waypoint.refs``), runtime re-authorization and dependency trust
(``waypoint.security``), safe streaming intake (``waypoint.streaming``),
node-scoped contexts (``waypoint.context``), the effect-aware ready-set
scheduler (``waypoint.scheduler``), tool-only and subtask node execution with
the citing finalizer (``waypoint.execution``), the explicit ``plan_solve``,
``rewoo``, and ``dag`` drivers (``waypoint.modes``), and side-effect-free
execution replay. Part 4 adds node monitors and the strict local judge
(``waypoint.monitor``, ``waypoint.judge``), the R0-R5 repair ladder and its
segment loop (``waypoint.repair``), immutable plan versions and structural
diffs (``waypoint.versions``), closed AND/OR decomposition (``waypoint.decompose``),
and the full ``waypoint`` and direct-first ``adapt`` modes (``waypoint.adapt``).
Part 5 adds the six-mode paired matrix (``waypoint.eval.runner``), strict
dataset manifests (``waypoint.eval.datasets``), record-only metrics
(``waypoint.eval.metrics``), the pinned TextCraft, TravelPlanner, and WorfBench
adapters with isolated drivers (``waypoint.eval.textcraft``,
``waypoint.eval.travelplanner``, ``waypoint.eval.worfbench``), live
orchestration (``waypoint.eval.live``), the CPU evaluation gate
(``waypoint.eval.gate``), and the record-only results report.

Importing this package has no side effects: it starts no thread, pool, server,
or sandbox, and reads no file. Submodules are imported explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
