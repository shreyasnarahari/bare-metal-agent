"""Bounded unscored autotune over Keystone units, then Plumbline's frozen scored record (reused, not reimplemented).

The grid is Plumbline's (``plumbline_dimensions``: batch/ubatch, llama.cpp threads, slots at the unchanged per-slot
context, episode workers, prefetch depth, shared CPU workers, I/O threads, all inside the measured RAM/vCPU
envelope) and the search is Waypoint's bounded coordinate descent (``run_plumbline_autotune``). Each candidate runs
the same declared **development** units as a fresh, unscored Keystone run on its own ``KeystoneRuntime``
(``evaluate_keystone_candidate``). Held-out tasks are never a tuning workload.

A candidate is measured by **completed, correct (oracle-passed), replay-clean units per minute of whole-candidate
wall time**, then by shorter wall time (``measure_units`` maps Keystone outcomes onto Plumbline's statuses:
``success`` is passed, other agent outcomes failed, ``setup_failure`` stays setup, everything else infrastructure).
A candidate with any infrastructure/did-not-fit/unsupported outcome, a missing unit or a replay that is not clean is
ineligible. ``freeze_keystone`` is ``freeze_plumbline``: the complete frozen record (shape with
``total_context = per_slot_context * total_slots``, runtime record, model/GGUF/tokenizer/template, llama.cpp
capabilities, packages, data, cache policy, initial cache state, workload) that ``KeystoneRuntime.freeze`` installs.
``pinned`` and ``work_conserving`` are tuned and frozen separately (``join_policy_records`` refuses to mix them).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from plumbline.eval.tuning import (
    PlumblineFrozen,
    autotune_record,
    freeze_plumbline,
    join_policy_records,
    measure_run,
    plumbline_dimensions,
    run_plumbline_autotune,
)
from waypoint.eval.tuning import CandidateMeasurement

SELECTION_METRIC = "completed correct (oracle-passed) replay-clean Keystone units per minute of whole-candidate wall time"
STATUS_MAP = {"success": "passed", "failure": "failed", "budget_exhausted": "failed", "setup_failure": "setup_failure"}


def to_status(outcome: str) -> str:
    return STATUS_MAP.get(outcome, "infrastructure")


def measure_units(records: Sequence[Mapping[str, Any]], *, units: int, wall_s: float, replay_ok: bool, index: int,
                  plan_sha256: str, dimension: str = "base", value: Any = None, problems: Sequence[str] = (),
                  slot_stats: Mapping[str, Any] | None = None, utilization: Mapping[str, Any] | None = None) -> CandidateMeasurement:
    statuses = [to_status(record["outcome"]) for record in records]
    return measure_run(statuses, units=units, wall_s=wall_s, replay_ok=replay_ok, index=index, plan_sha256=plan_sha256,
                       dimension=dimension, value=value, slot_stats=slot_stats, utilization=utilization,
                       problems=problems)


def autotune_workload(suite: Any, *, per_category: int = 1) -> dict[str, Any]:
    """Representative development units: the first ``per_category`` development tasks of each category."""
    from .suite import CATEGORIES

    chosen: list[str] = []
    for category in CATEGORIES:
        chosen += [task.task_id for task in suite.select("development") if task.category == category][:per_category]
    return {"task_ids": chosen, "split": "development", "per_category": per_category, "units": len(chosen)}


def evaluate_keystone_candidate(plan: Any, index: int, dimension: str, value: Any, *, run_root: str | Path,
                                workload: Mapping[str, Any], run_candidate: Callable[[Any, Path, Sequence[str]], Any],
                                replay_candidate: Callable[[Path], Any]) -> CandidateMeasurement:
    """Run the unscored workload on ``plan`` in a fresh directory and measure it (a crash is ineligible, not dropped).

    ``run_candidate(plan, directory, task_ids)`` composes a fresh runtime/graph for ``plan`` and returns the runner's
    report; ``replay_candidate(directory)`` returns its ``RunReplay``."""
    directory = Path(run_root) / f"candidate-{index:02d}"
    if directory.exists() and any(directory.iterdir()):
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"refused: {directory.name} already holds a run; use a fresh run_root",))
    try:
        started = time.monotonic()
        report = run_candidate(plan, directory, list(workload["task_ids"]))
        wall = time.monotonic() - started
        replay = replay_candidate(directory)
    except Exception as exc:
        return CandidateMeasurement(index, plan.sha256(), dimension, value, fits=True,
                                    problems=(f"crashed: {type(exc).__name__}: {str(exc)[:300]}",))
    return measure_units(report.records, units=len(workload["task_ids"]), wall_s=wall, replay_ok=replay.ok, index=index,
                         plan_sha256=plan.sha256(), dimension=dimension, value=value)


def run_keystone_autotune(base: Any, envelope: Any, budget: Any, evaluate: Callable[..., CandidateMeasurement], *,
                          restart: Callable[[Any], Mapping[str, Any]] | None = None, max_candidates: int = 4,
                          log: Callable[[str], None] = print) -> Any:
    dimensions, fixed = plumbline_dimensions(base, envelope, budget)
    return run_plumbline_autotune(base, dimensions, evaluate, restart=restart, fixed=fixed, max_candidates=max_candidates,
                                  log=log)


def freeze_keystone(result: Any, **options: Any) -> PlumblineFrozen:
    return freeze_plumbline(result, **options)


__all__ = [
    "PlumblineFrozen",
    "SELECTION_METRIC",
    "STATUS_MAP",
    "autotune_record",
    "autotune_workload",
    "evaluate_keystone_candidate",
    "freeze_keystone",
    "join_policy_records",
    "measure_units",
    "run_keystone_autotune",
    "to_status",
]
