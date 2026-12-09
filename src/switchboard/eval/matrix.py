"""The declared main matrix, the separate ledger ablation, the budget ladder, and their record-only summaries.

**Declarations.** The full main grid is 40 tasks x five topologies x K=4 =
**800 planned units** (reported as ``parallel``, ``sequential``, and
``tool_heavy``); the ledger ablation is five conflict tasks x ledger off/on x K=4
= **40 planned units**. These are planned dimensions, never completed runs.
``declare_matrix`` builds the Williams-ordered equal-cap grid
(``switchboard.eval.grid.build_grid``) for the frozen runtime; it is labelled
``full_matrix`` only with all 40 tasks and K=4, and otherwise ``declared_subset``
with its exact task ids and K. A reduced scope must be approved in the power
plan before scoring and is never called the full matrix.

**Power plan.** ``power_plan`` wraps Plumbline's hypothetical paired
``power_analysis`` with the declared assumptions, the budget, and the user's
approved scope. It never reads an outcome and never infers an observed effect.

**Frozen identity.** ``require_frozen`` refuses a scored grid whose frozen hash
differs from the frozen autotune record or the live runtime record; a forced
change opens a new segment (``SwitchboardFrozen.segment_for``), never a silent
edit of a paired comparison.

**Summaries.** ``matrix_summary`` reads committed, replay-verified episode records
only: Plumbline's estimators through the Switchboard bridge, topology x family
pass^k with raw denominators, every excluded id by reason (``unsupported``,
``ineligible``, ``did_not_fit``, infrastructure, unknown effects), declared but
uncommitted units, and the whole-phase wall time and ready-window utilization
handed in by the cell. ``ledger_summary`` pools the per-trial conflict controls
(prevented, caught, missed, false conflicts, setup failures) by mode with raw
denominators and paired ids. ``budget_summary`` keeps each finite cap's segment
separate and is never mixed with equal-cap timing pairs. ``pinned`` and
``work_conserving`` summaries are separate cohorts.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..broker import TOKEN_LADDER
from ..types import TOPOLOGIES
from .grid import Grid, build_conflict_grid, build_grid
from .records import TeamEpisodeRecord

MATRIX_VERSION = 1
MAIN_TASKS = 40
DECLARED_K = 4
MAIN_PLANNED = MAIN_TASKS * len(TOPOLOGIES) * DECLARED_K
CONFLICT_TASKS = 5
CONFLICT_PLANNED = CONFLICT_TASKS * 2 * DECLARED_K
FAMILIES = ("parallel", "sequential", "tool_heavy")
EXCLUSION_KINDS = ("unsupported", "ineligible", "did_not_fit", "infrastructure", "infrastructure_retries_exhausted",
                   "unknown_effects", "budget_exhausted", "permission_required")
POWER_ASSUMPTIONS = {"tasks": [20, 40], "trials": [2, 4], "drop": 0.1, "discordance": 0.3, "cluster_size": 1, "icc": 0.0,
                     "alpha": 0.05, "power": 0.8, "margin": 0.0, "gated_metrics": 4, "iterations": 400, "seed": 0}


class MatrixError(ValueError):
    pass


@dataclass(frozen=True)
class MatrixDeclaration:
    """One scored grid's declared dimensions and identity (module docstring)."""

    scope: str
    task_ids: tuple[str, ...]
    trials: int
    topologies: tuple[str, ...]
    planned_units: int
    families: Mapping[str, int]
    grid_sha256: str
    frozen_sha256: str
    policy: str
    tokens: int
    power_plan_sha256: str | None
    evidence_class: str
    version: int = MATRIX_VERSION

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["task_ids"], value["topologies"] = list(self.task_ids), list(self.topologies)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def scope_label(task_count: int, trials: int) -> str:
    return "full_matrix" if task_count == MAIN_TASKS and trials == DECLARED_K else "declared_subset"


def declare_matrix(suite: Any, *, model: Mapping[str, Any], frozen_sha256: str, policy: str, trials: int = DECLARED_K,
                   task_ids: Sequence[str] | None = None, seed: int = 0, tokens: int = TOKEN_LADDER[-1],
                   initial_cache: str = "cold", evidence_class: str = "live",
                   power_plan: Mapping[str, Any] | None = None) -> tuple[MatrixDeclaration, Grid]:
    """The scored grid and its declaration; a reduced scope needs an approved power plan naming it."""
    if policy not in ("pinned", "work_conserving"):
        raise MatrixError("policy is pinned or work_conserving; the two are separate cohorts")
    ids = tuple(task_ids) if task_ids is not None else tuple(task.task_id for task in suite.tasks)
    unknown = sorted(set(ids) - set(suite.by_id()))
    if unknown:
        raise MatrixError(f"unknown task ids {unknown[:3]}")
    scope = scope_label(len(ids), trials)
    if evidence_class == "live":
        if power_plan is None or power_plan.get("status") != "approved":
            raise MatrixError("a scored matrix needs the user's approved power plan first")
        approved = power_plan["approved_scope"]
        if list(approved["task_ids"]) != list(ids) or int(approved["trials"]) != trials:
            raise MatrixError("the scored scope differs from the approved power plan")
    grid = build_grid(suite, model=model, frozen_sha256=frozen_sha256, trials=trials, seed=seed, task_ids=ids,
                      tokens=tokens, initial_cache=initial_cache, evidence_class=evidence_class)
    families = Counter(suite.by_id()[identifier].family for identifier in ids)
    declaration = MatrixDeclaration(scope, ids, trials, TOPOLOGIES, len(grid.units),
                                    {family: families.get(family, 0) for family in FAMILIES}, grid.sha256, frozen_sha256,
                                    policy, tokens, canonical_hash(dict(power_plan)) if power_plan else None,
                                    evidence_class)
    if declaration.planned_units != len(ids) * len(TOPOLOGIES) * trials:
        raise MatrixError("planned units differ from tasks x topologies x trials")
    return declaration, grid


def declare_conflicts(*, trials: int = DECLARED_K, seed: int = 0) -> dict[str, Any]:
    units = build_conflict_grid(trials=trials, seed=seed)
    return {"version": MATRIX_VERSION, "scope": "full_ablation" if trials == DECLARED_K else "declared_subset",
            "trials": trials, "planned_units": len(units), "units": [asdict(unit) for unit in units],
            "sha256": canonical_hash([asdict(unit) for unit in units])}


def power_plan(*, assumptions: Mapping[str, Any] | None = None, budget: Mapping[str, Any] | None = None,
               approved_scope: Mapping[str, Any] | None = None, approved_by: str | None = None) -> dict[str, Any]:
    """The hypothetical power plan (module docstring); ``approved`` only with the user's named scope."""
    from plumbline.stats import power_analysis

    declared = {**POWER_ASSUMPTIONS, **dict(assumptions or {})}
    plan = power_analysis(**declared)
    approved = approved_scope is not None and bool(approved_by)
    if approved:
        scope = {"task_ids": list(approved_scope["task_ids"]), "trials": int(approved_scope["trials"])}
        scope["label"] = scope_label(len(scope["task_ids"]), scope["trials"])
        scope["planned_units"] = len(scope["task_ids"]) * len(TOPOLOGIES) * scope["trials"]
    else:
        scope = None
    return {"kind": "switchboard_power_plan", "version": MATRIX_VERSION, "hypothetical": True,
            "status": "approved" if approved else "planned", "approved_by": approved_by if approved else None,
            "approved_scope": scope, "declared_assumptions": declared, "budget": dict(budget or {}), "plan": plan,
            "planned_dimensions": {"main": MAIN_PLANNED, "ledger": CONFLICT_PLANNED},
            "interpretation": ("hypothesized effects are planning inputs, never observed differences; the scope is chosen "
                               "from budget and detectable effect before scoring, never after outcomes")}


def require_frozen(declaration: MatrixDeclaration, frozen: Any, *, runtime: Any, plan: Any) -> None:
    """Refuse a scored grid that does not belong to the frozen record and live runtime (module docstring)."""
    from waypoint.eval.tuning import FrozenShapeViolation

    frozen.require(plan, control_slot=runtime.control_slot)
    if canonical_hash(runtime.record(plan)) != canonical_hash(dict(frozen.runtime)):
        raise FrozenShapeViolation("the live runtime record differs from the frozen autotune record")
    if declaration.frozen_sha256 != canonical_hash(runtime.record()):
        raise FrozenShapeViolation("the scored grid belongs to another runtime")
    if declaration.policy != frozen.policy:
        raise FrozenShapeViolation("the scored policy differs from the frozen policy")


def excluded(records: Sequence[TeamEpisodeRecord]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = defaultdict(list)
    for record in records:
        if record.exclusion:
            kind = next((name for name in EXCLUSION_KINDS if record.outcome == name or
                         str(record.exclusion).startswith(name)), record.outcome)
            out[kind].append(record.episode_id)
    return dict(sorted(out.items()))


def family_table(rows: Sequence[Mapping[str, Any]], *, declared_k: int) -> dict[str, Any]:
    """Topology x family success, raw denominators, and pass^k per cell."""
    from plumbline.stats import pass_k_curve, task_counts

    table: dict[str, Any] = {}
    for topology in TOPOLOGIES:
        for family in FAMILIES:
            cell = [row for row in rows if row["topology"] == topology and row["family"] == family]
            counted = [row for row in cell if row["success"] is not None]
            curve = pass_k_curve(task_counts(cell), tuple(range(1, declared_k + 1))) if cell else None
            table[f"{topology}/{family}"] = {
                "topology": topology, "family": family, "successes": sum(row["success"] is True for row in counted),
                "counted": len(counted), "excluded": len(cell) - len(counted),
                "rate": sum(row["success"] is True for row in counted) / len(counted) if counted else None,
                "pass_k": {k: item["value"] for k, item in curve["pass^k"].items()} if curve else None}
    return table


def matrix_summary(records: Sequence[TeamEpisodeRecord], declaration: MatrixDeclaration, *, grid: Grid,
                   phase_wall_s: float | None = None, utilization: Mapping[str, Any] | None = None,
                   iterations: int = 2000, seed: int = 0) -> dict[str, Any]:
    """The record-only summary of one scored grid (module docstring)."""
    from .plumbline import generic_rows, summarize

    if any(record.key not in {unit.key for unit in grid.units} for record in records):
        raise MatrixError("a record does not belong to the declared grid")
    rows = generic_rows(records)
    committed = {record.episode_id for record in records}
    pending = [unit.key.team_id for unit in grid.units if unit.key.team_id not in committed]
    stats = summarize(records, declared_k=declaration.trials, iterations=iterations, seed=seed) if records else None
    successes = sum(record.success is True for record in records)
    complete = not pending and bool(records) and all(record.replay_ok for record in records)
    return {"version": MATRIX_VERSION, "kind": "switchboard_matrix", "declaration": declaration.as_dict(),
            "status": "complete" if complete else "partial", "passed": complete,
            "evidence_class": declaration.evidence_class, "scored": declaration.evidence_class == "live",
            "policy": declaration.policy, "scope": declaration.scope, "planned_units": declaration.planned_units,
            "committed": len(records), "pending": pending, "excluded": excluded(records),
            "families": family_table(rows, declared_k=declaration.trials), "estimates": stats,
            "throughput": {"raw_correct": successes, "whole_phase_wall_s": phase_wall_s,
                           "correct_per_minute": successes / (phase_wall_s / 60) if phase_wall_s else None,
                           "basis": "whole-phase wall time handed in by the cell, never summed worker time"},
            "utilization": dict(utilization) if utilization else None,
            "interpretation": "raw records only; the task is the unit of inference; negative and inconclusive results stay"}


def ledger_summary(trials: Sequence[Mapping[str, Any]], *, declared: Mapping[str, Any]) -> dict[str, Any]:
    """Pool per-trial conflict controls by mode with raw denominators and paired ids (module docstring)."""
    kinds = ("conflicts_present", "prevented", "caught", "missed", "false_conflicts")
    totals = {mode: {kind: [] for kind in kinds} for mode in ("off", "on")}
    setup, pairs = [], []
    for index, trial in enumerate(trials):
        for mode in ("off", "on"):
            for kind in kinds:
                totals[mode][kind] += [f"t{index}:{task}" for task in trial["counts"][mode][kind]["ids"]]
        setup += [f"t{index}:{task}" for task in trial.get("setup_failures", [])]
        for row in trial["rows"]:
            if not row.get("setup_failure"):
                pairs.append({"trial": index, "task": row["id"], "off_run": row["off"].get("run_id"),
                              "on_run": row["on"].get("run_id"), "off_flagged": row["off"].get("flagged"),
                              "on_flagged": row["on"].get("flagged")})
    planned = int(declared["planned_units"])
    run_units = 2 * sum(len(trial["rows"]) for trial in trials)
    paired = len(pairs)
    counts = {mode: {kind: {"count": len(ids), "ids": ids} for kind, ids in flags.items()} for mode, flags in totals.items()}
    rates = {mode: {"conflict_rate": len(totals[mode]["conflicts_present"]) / paired if paired else None,
                    "denominator": paired} for mode in totals}
    complete = run_units == planned and not setup
    return {"version": MATRIX_VERSION, "kind": "switchboard_ledger_matrix", "status": "complete" if complete else "partial",
            "passed": complete, "planned_units": planned, "run_units": run_units, "paired_tasks": paired,
            "counts": counts, "rates": rates, "setup_failures": setup, "pairs": pairs,
            "interpretation": "independent oracles decide conflicts; ledger off/on pairs share task, trial, and seed"}


def budget_summary(segments: Mapping[int, Sequence[TeamEpisodeRecord]]) -> dict[str, Any]:
    """One separate segment per finite cap (module docstring)."""
    out = {}
    for cap, records in sorted(segments.items()):
        if cap not in TOKEN_LADDER:
            raise MatrixError(f"cap {cap} is not on the declared ladder")
        by_topology = {}
        for topology in TOPOLOGIES:
            rows = [record for record in records if record.key.topology == topology]
            counted = [record for record in rows if record.success is not None]
            by_topology[topology] = {"successes": sum(record.success is True for record in counted),
                                     "counted": len(counted), "excluded": len(rows) - len(counted),
                                     "budget_exhausted": sum(record.outcome == "budget_exhausted" for record in rows),
                                     "tokens": sum(record.prompt_tokens + record.completion_tokens for record in rows)}
        out[str(cap)] = {"cap_tokens": cap, "segment": f"cap-{cap}", "topologies": by_topology}
    return {"version": MATRIX_VERSION, "kind": "switchboard_budget_curve", "segments": out,
            "note": "each cap is its own segment; never pooled with equal-cap timing pairs"}


def committed_records(root: str | Path, grid: Grid) -> list[TeamEpisodeRecord]:
    """Committed records from a run's verified queue backup (read-only)."""
    import json
    import sqlite3

    from toolsmith.json_utils import strict_json_loads

    from .queue import verify_backup

    path = Path(root) / "queue.backup.db"
    verify_backup(path, json.loads((Path(root) / "queue.backup.json").read_text(encoding="utf-8")))
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
        records = [TeamEpisodeRecord.from_dict(strict_json_loads(raw))
                   for (raw,) in conn.execute("SELECT record FROM units WHERE status='committed' ORDER BY ordinal")]
    if records and records[0].key.suite_hash != grid.units[0].key.suite_hash:
        raise MatrixError("the backup belongs to another suite")
    return records


__all__ = [
    "CONFLICT_PLANNED",
    "DECLARED_K",
    "FAMILIES",
    "MAIN_PLANNED",
    "MATRIX_VERSION",
    "MatrixDeclaration",
    "MatrixError",
    "POWER_ASSUMPTIONS",
    "budget_summary",
    "committed_records",
    "declare_conflicts",
    "declare_matrix",
    "excluded",
    "family_table",
    "ledger_summary",
    "matrix_summary",
    "power_plan",
    "require_frozen",
    "scope_label",
]
