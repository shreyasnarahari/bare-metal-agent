"""Waypoint: planning and multi-step task decomposition over Toolsmith, Steadyhand, Bulkhead, and Tidemark.

Part 1 delivers the shaped own-task suite (``waypoint.tasks``), the strict run
manifest and run journal (``waypoint.manifest``, ``waypoint.journal``), record
replay (``waypoint.replay``), the shared runtime (``waypoint.runtime``), and the
existing-loop ReAct baseline with autotune and record-only reports
(``waypoint.eval``). Part 2 adds PlanIR v1 (``waypoint.planir``,
``waypoint.plan_schema``), PlanCheck (``waypoint.check``, ``waypoint.types_check``),
reviewed tool contracts (``waypoint.tool_contracts``), whole-plan Bulkhead
preflight (``waypoint.preflight``), the two explicit planner profiles
(``waypoint.planner``), and recorded-planner replay. Later parts add the DAG
scheduler, monitors, and repair.

Importing this package has no side effects: it starts no thread, pool, server,
or sandbox, and reads no file. Submodules are imported explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
