"""Quality, planning, cost, latency, security, and failure metrics, derived from a run's records only.

``unit_rows(run_dir)`` gives one row per unit (latest attempt): the recorded
``UnitResult`` fields plus, for plan modes, what ``run.jsonl`` says about that
unit: first-plan validity without repair or feedback (``planning_finished``),
PlanCheck rounds and diagnostics, model calls by purpose, the measured critical
path of each execution (from its recorded node durations), wall/critical-path
ratio, runtime policy verdicts (DENY/ASK counts), irreversible-effect violations
(the part 4 rule, identical for every mode), and for ``waypoint``/``adapt`` the
repair metrics (R0-R5 counts, replans, versions, locality, tokens spent on later
discarded nodes). ReAct rows carry ``None`` (not applicable) for plan-only
fields, never zero.

Every block reports raw numerators and denominators. Rates carry 95% Wilson
intervals; paired differences carry a seeded bootstrap. A zero count is written
only with its denominator; an empty denominator is ``None``. Percentiles need
``MIN_SAMPLES_P50`` / ``MIN_SAMPLES_P95`` samples, otherwise they are ``None``.
Infrastructure-only outcomes never enter a success denominator.

``failure_taxonomy`` gives each non-success unit one category and its first
failing reference (run, unit, mode, variant, plan version, execution, node,
event sequence) plus a bounded redacted reason; never a prompt, a hidden
reasoning trace, or private memory.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.metrics import paired_bootstrap, percentile, wilson_interval

from ..types import INFRASTRUCTURE_ONLY, Outcome

MIN_SAMPLES_P50 = 5
MIN_SAMPLES_P95 = 20
MAX_EVIDENCE_CHARS = 160
PLAN_ONLY_FIELDS = ("first_plan_valid", "first_candidate_repaired", "plan_rounds", "plan_diagnostics", "critical_path_s",
                    "execution_wall_s", "wall_over_critical_path", "policy_deny", "policy_ask", "irreversible_violations")
REPAIR_FIELDS = ("rungs", "replans", "versions", "repair_locality", "wasted_tokens")
FAILURE_CATEGORIES = ("model_parse", "model_semantic", "invalid_plan", "unavailable_evidence", "ref_type_error",
                      "postcondition_failure", "judge_false_pass", "irreversible_effect", "budget_stop", "permission_stop",
                      "context_fit", "sandbox_resource", "infrastructure", "mirror_lag", "unsupported", "ineligible")


def _read_records(run_dir: Path) -> list[dict[str, Any]]:
    from ..journal import read_run_journal

    path = run_dir / "run.jsonl"
    return read_run_journal(path) if path.exists() else []


def unit_rows(run_dir: str | Path) -> list[dict[str, Any]]:
    """One row per unit (latest attempt), derived from ``manifest.json``, ``units.jsonl``, and ``run.jsonl``."""
    from ..manifest import load_run_manifest
    from ..replay import load_units
    from .report import irreversible_violations, latest_results

    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    results = latest_results(load_units(run_dir)) if (run_dir / "units.jsonl").exists() else []
    records = _read_records(run_dir)
    by_unit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("unit_id"):
            by_unit[record["unit_id"]].append(record)
    execution_unit = {r["execution_id"]: r["unit_id"] for r in records if r["event"] == "execution_started"}
    for record in records:
        if record["event"] in ("node_finished", "runtime_policy_decision", "monitor_verdict") \
                and record.get("execution_id") in execution_unit:
            by_unit[execution_unit[record["execution_id"]]].append(record)
    plan_mode = manifest.mode != "react"
    rows = []
    for result in results:
        row = {**result.as_dict(), "result_sha256": result.result_sha256, "run_id": manifest.run_id,
               "evidence_kind": manifest.evidence}
        unit_records = by_unit.get(result.unit_id, [])
        if plan_mode:
            row.update(_plan_fields(unit_records))
            agent = Outcome(result.outcome) not in INFRASTRUCTURE_ONLY
            row["irreversible_violations"] = irreversible_violations(run_dir, result.unit_id) if agent else None
            if manifest.mode in ("waypoint", "adapt"):
                from ..repair import repair_metrics

                repair = repair_metrics(records, result.unit_id)
                row.update({name: repair.get(name) for name in REPAIR_FIELDS})
            else:
                row.update({name: None for name in REPAIR_FIELDS})
        else:
            row.update({name: None for name in PLAN_ONLY_FIELDS + REPAIR_FIELDS})
        rows.append(row)
    return rows


def _plan_fields(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    plannings = [r for r in records if r["event"] == "planning_finished"]
    checks = [r for r in records if r["event"] == "plan_checked"]
    first = plannings[0] if plannings else None
    critical, walls = 0.0, 0.0
    any_execution = False
    for record in records:
        if record["event"] != "execution_finished":
            continue
        any_execution = True
        timings = record.get("timings") or {}
        durations = timings.get("durations") or {}
        critical += sum(float(durations.get(node, 0.0)) for node in timings.get("critical_path") or [])
        walls += float(record.get("wall_s") or 0.0)
    verdicts = Counter(r["verdict"] for r in records if r["event"] == "runtime_policy_decision")
    return {
        "first_plan_valid": None if first is None else bool(first["first_plan_valid"]),
        "first_candidate_repaired": None if first is None else bool(first["first_candidate_repaired"]),
        "plan_rounds": sum(int(r["rounds"]) for r in plannings) if plannings else None,
        "plan_diagnostics": sum(int(r["diagnostic_count"]) for r in checks) if checks else None,
        "critical_path_s": round(critical, 6) if any_execution else None,
        "execution_wall_s": round(walls, 6) if any_execution else None,
        "wall_over_critical_path": round(walls / critical, 4) if any_execution and critical > 0 else None,
        "policy_deny": verdicts.get("deny", 0) + verdicts.get("DENY", 0),
        "policy_ask": verdicts.get("ask", 0) + verdicts.get("ASK", 0),
    }


def _agent(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row["task_success"] is not None]


def rate_block(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    agent = _agent(rows)
    successes = sum(1 for row in agent if row["task_success"])
    return {"units": len(rows), "denominator": len(agent), "successes": successes,
            "rate": successes / len(agent) if agent else None,
            "wilson_95": wilson_interval(successes, len(agent)) if agent else None,
            "outcomes": dict(sorted(Counter(row["outcome"] for row in rows).items())),
            "not_scored": sorted(row["unit_id"] for row in rows if row["task_success"] is None)}


def grouped(rows: Sequence[Mapping[str, Any]], *keys: str) -> dict[str, list[Mapping[str, Any]]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups["|".join(str(row[key]) for key in keys)].append(row)
    return dict(sorted(groups.items()))


def quality(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Success by mode and shape and by mode, with raw numerators, denominators, and Wilson intervals."""
    return {"by_mode_shape": {key: rate_block(group) for key, group in grouped(rows, "mode", "shape").items()},
            "by_mode": {key: rate_block(group) for key, group in grouped(rows, "mode").items()}}


def _sum(rows: Sequence[Mapping[str, Any]], name: str) -> int | None:
    values = [row[name] for row in rows if row.get(name) is not None]
    return sum(int(value) for value in values) if values else None


def planning(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per mode: first-plan validity, PlanCheck rounds/diagnostics, replans, R0-R5, locality, discarded tokens."""
    out = {}
    for mode, group in grouped(rows, "mode").items():
        planned = [row for row in group if row.get("first_plan_valid") is not None]
        rungs: Counter = Counter()
        for row in group:
            rungs.update(row.get("rungs") or {})
        localities = [row["repair_locality"] for row in group if row.get("repair_locality") is not None]
        out[mode] = {
            "plannings": len(planned),
            "first_plan_valid": sum(1 for row in planned if row["first_plan_valid"]),
            "first_plan_valid_rate": (sum(1 for row in planned if row["first_plan_valid"]) / len(planned)) if planned else None,
            "first_candidate_repaired": sum(1 for row in planned if row.get("first_candidate_repaired")),
            "plan_rounds": _sum(group, "plan_rounds"), "plan_diagnostics": _sum(group, "plan_diagnostics"),
            "replans": _sum(group, "replans"), "replans_per_task": (_sum(group, "replans") / len(group))
            if group and _sum(group, "replans") is not None else None,
            "versions": _sum(group, "versions"), "rungs": dict(sorted(rungs.items())),
            "repair_locality": {"count": len(localities),
                                "mean": sum(localities) / len(localities) if localities else None},
            "wasted_tokens": _sum(group, "wasted_tokens"),
        }
    return out


def cost(rows: Sequence[Mapping[str, Any]], *, phase_wall_s: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Per mode: model calls by purpose, tokens, whole-unit wall time, correct tasks/minute (only with the measured
    whole-phase wall time), and successes per model call. Planning overhead is never hidden: calls include it."""
    out = {}
    for mode, group in grouped(rows, "mode").items():
        purposes: Counter = Counter()
        for row in group:
            purposes.update(row.get("purposes") or {})
        agent = _agent(group)
        successes = sum(1 for row in agent if row["task_success"])
        calls = sum(int(row.get("model_calls") or 0) for row in group)
        wall = phase_wall_s.get(mode) if phase_wall_s else None
        out[mode] = {"units": len(group), "model_calls": calls, "by_purpose": dict(sorted(purposes.items())),
                     "prompt_tokens": sum(int(row.get("prompt_tokens") or 0) for row in group),
                     "completion_tokens": sum(int(row.get("completion_tokens") or 0) for row in group),
                     "unit_wall_s": round(sum(float(row.get("wall_s") or 0.0) for row in group), 4),
                     "phase_wall_s": wall, "correct": successes,
                     "correct_per_minute": successes / (wall / 60.0) if wall else None,
                     "successes_per_model_call": successes / calls if calls else None}
    return out


def latency(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per mode: unit wall-time percentiles where samples support them, critical path, and the wall/critical ratio."""
    out = {}
    for mode, group in grouped(rows, "mode").items():
        walls = sorted(float(row["wall_s"]) for row in group if row.get("wall_s") is not None)
        ratios = sorted(float(row["wall_over_critical_path"]) for row in group if row.get("wall_over_critical_path") is not None)
        out[mode] = {"samples": len(walls),
                     "p50_s": percentile(walls, 0.5) if len(walls) >= MIN_SAMPLES_P50 else None,
                     "p95_s": percentile(walls, 0.95) if len(walls) >= MIN_SAMPLES_P95 else None,
                     "critical_path_s": round(sum(float(row["critical_path_s"]) for row in group
                                                  if row.get("critical_path_s") is not None), 6)
                     if any(row.get("critical_path_s") is not None for row in group) else None,
                     "wall_over_critical_path": {"count": len(ratios),
                                                 "median": percentile(ratios, 0.5) if ratios else None},
                     "speedup_claimed": False}
    return out


def security(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per mode: duplicate effects, DENY/ASK verdicts, irreversible-effect violations, each with its denominator."""
    out = {}
    for mode, group in grouped(rows, "mode").items():
        agent = _agent(group)
        measured = [row for row in agent if row.get("irreversible_violations") is not None]
        out[mode] = {"agent_units": len(agent),
                     "duplicate_effects": _sum(agent, "duplicate_effects"),
                     "policy_deny": _sum(agent, "policy_deny"), "policy_ask": _sum(agent, "policy_ask"),
                     "irreversible_violations": _sum(measured, "irreversible_violations"),
                     "irreversible_denominator": len(measured),
                     "permission_stops": sum(1 for row in agent if row["outcome"] == Outcome.PERMISSION_REQUIRED.value)}
    return out


def paired_success(rows: Sequence[Mapping[str, Any]], left: str, right: str) -> dict[str, Any]:
    """``right`` minus ``left`` on (task_id, variant, repeat) with agent outcomes on both; unpaired ids listed."""
    sides = {mode: {(r["task_id"], r["variant"], r["repeat"]): r for r in rows if r["mode"] == mode} for mode in (left, right)}
    differences, rows_out, unpaired = [], [], []
    for key in sorted(set(sides[left]) | set(sides[right])):
        a, b = sides[left].get(key), sides[right].get(key)
        if a is None or b is None or a["task_success"] is None or b["task_success"] is None:
            unpaired.append({"task_id": key[0], "variant": key[1], "repeat": key[2],
                             "reason": "missing" if a is None or b is None else "not_agent_outcome"})
            continue
        difference = int(b["task_success"]) - int(a["task_success"])
        differences.append(float(difference))
        rows_out.append({"task_id": key[0], "variant": key[1], "repeat": key[2], "difference": difference})
    return {"left": left, "right": right, "pairs": len(rows_out), "unpaired": unpaired,
            "mean_difference": sum(differences) / len(differences) if differences else None,
            "bootstrap_95": paired_bootstrap(differences, seed=0) if differences else None}


# Failure taxonomy


def category_for(row: Mapping[str, Any], first: Mapping[str, Any] | None) -> str:
    outcome = row["outcome"]
    if outcome in (Outcome.INFRASTRUCTURE.value, Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value):
        return "infrastructure"
    if outcome == Outcome.DID_NOT_FIT.value:
        return "context_fit"
    if outcome in (Outcome.UNSUPPORTED.value, Outcome.INELIGIBLE.value):
        return outcome
    if outcome == Outcome.PERMISSION_REQUIRED.value:
        return "permission_stop"
    if outcome == Outcome.BUDGET_EXHAUSTED.value:
        return "budget_stop"
    reason = " ".join(str(value) for value in ((first or {}).get("reason"), row.get("reason_code")) if value).lower()
    for needle, category in (("irreversible", "irreversible_effect"), ("unknown_effect", "irreversible_effect"),
                             ("postcondition", "postcondition_failure"), ("ref_resolution", "ref_type_error"),
                             ("type", "ref_type_error"), ("evidence", "unavailable_evidence"),
                             ("plan_invalid", "invalid_plan"), ("candidate_invalid", "model_parse"),
                             ("candidate_truncated", "model_parse"), ("output_invalid", "model_parse"),
                             ("parse", "model_parse"), ("sandbox", "sandbox_resource"), ("context", "context_fit")):
        if needle in reason:
            return category
    return "model_semantic"


def _first_failure(records: Sequence[Mapping[str, Any]], unit_id: str) -> dict[str, Any] | None:
    executions = {r["execution_id"]: r for r in records if r["event"] == "execution_started" and r["unit_id"] == unit_id}
    for record in records:
        event = record["event"]
        if event == "planning_finished" and record["unit_id"] == unit_id and record["outcome"] != "committed":
            return {"event": event, "seq": record["seq"], "planning_id": record["planning_id"], "reason": record["outcome"]}
        if event == "node_finished" and record["execution_id"] in executions and record["outcome"] != "done":
            started = executions[record["execution_id"]]
            return {"event": event, "seq": record["seq"], "execution_id": record["execution_id"],
                    "plan_version": started.get("plan_version"), "node_id": record["node_id"],
                    "reason": f"{record['outcome']}:{record.get('reason_code')}"}
        if event == "solver_attempt" and record["execution_id"] in executions and record["status"] != "answered":
            return {"event": event, "seq": record["seq"], "execution_id": record["execution_id"],
                    "reason": f"{record['status']}:{record.get('reason_code')}"}
    return None


def failure_taxonomy(run_dir: str | Path, rows: Sequence[Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """One entry per non-success unit: category and first failing reference (bounded, redacted)."""
    from ..tasks import find_secrets

    run_dir = Path(run_dir)
    rows = unit_rows(run_dir) if rows is None else rows
    records = _read_records(run_dir)
    out = []
    for row in rows:
        if row["outcome"] == Outcome.SUCCESS.value:
            continue
        first = _first_failure(records, row["unit_id"]) if row["mode"] != "react" else None
        reason = str((first or {}).get("reason") or row.get("reason_code") or "")[:MAX_EVIDENCE_CHARS]
        if find_secrets(reason):
            reason = "[redacted: secret-like text]"
        out.append({"run_id": row["run_id"], "unit_id": row["unit_id"], "task_id": row["task_id"], "mode": row["mode"],
                    "variant": row["variant"], "repeat": row["repeat"], "outcome": row["outcome"],
                    "category": category_for(row, first), "first_failure": {**(first or {}), "reason": reason} if first
                    else {"episode_id": row.get("episode_id"), "journal": row.get("journal"), "reason": reason}})
    return out


def taxonomy_counts(entries: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    return {mode: dict(sorted(Counter(e["category"] for e in group).items()))
            for mode, group in grouped(entries, "mode").items()}


def write_json(path: str | Path, value: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


__all__ = [
    "FAILURE_CATEGORIES",
    "MIN_SAMPLES_P50",
    "MIN_SAMPLES_P95",
    "category_for",
    "cost",
    "failure_taxonomy",
    "grouped",
    "latency",
    "paired_success",
    "planning",
    "quality",
    "rate_block",
    "security",
    "taxonomy_counts",
    "unit_rows",
    "write_json",
]
