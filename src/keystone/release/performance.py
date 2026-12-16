"""Performance gate: Telltale's raw-sample timing statistics, the approved SLO predicate and Day 9 goodput non-inferiority.

**Inputs.** Timing records are one per scored unit (``timing_record``): pair key, load, outcome, independent correctness,
whole-task wall seconds, raw per-request TTFT/TPOT and per-step samples, guard flag and warm-up flag. Phase records
carry each whole measured phase's wall time (including ready-but-idle time) and raw row count. Nothing here measures
time; it reads retained samples.

**Rules.** An unapproved SLO is ``not_run:slo_not_approved``. A scored unit on either side whose requests lack streaming TTFT
or TPOT (``insufficient_evidence:missing_request_timing``) makes the gate ``insufficient_evidence``: missing telemetry is
never read as lower goodput. A missing Day 9 tuned record is
``not_run:missing_telltale_frozen``; an incompatible one is ``incompatible:<field>``; the candidate's standalone latency
is then reported as ``descriptive_only`` and never called an improvement. Otherwise Telltale's ``compare_timing`` pairs
rows exactly (pair key plus load), pools raw samples for nearest-rank percentiles (never averaged window percentiles),
treats a zero baseline as null and bootstraps over suite clusters. Goodput is Telltale's task goodput
(``60 * correct_tasks_meeting_every_applicable_SLO / whole_phase_minutes``), never server request goodput, and must be
non-inferior to Day 9: the oriented relative-change interval's lower bound above ``-margin`` is ``non_inferior``, an upper
bound below ``-margin`` is ``regression``, anything else is ``inconclusive``. The candidate's own whole-task p95 and TTFT
p95 must satisfy the approved thresholds (``target_met``/``target_missed``; missing samples are ``insufficient_evidence``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from telltale.eval.timing_stats import compare_timing, task_goodput
from telltale.slo import NOT_APPROVED, p95
from toolsmith.evaluation.models import canonical_hash

from ..types import AGENT_OUTCOMES, Outcome
from .compatibility import compatibility
from .declaration import ReleaseDeclaration

PERFORMANCE_VERSION = 1
MISSING_DAY9 = "not_run:missing_telltale_frozen"


def timing_record(record: Mapping[str, Any], *, load: str, phase: str, task_wall_s: float | None,
                  ttft_s: Sequence[float] = (), tpot_s: Sequence[float] = (), step_s: Sequence[float] = (),
                  guards_enabled: bool = False, warmup: bool = False,
                  timing_exclusion: str | None = None) -> dict[str, Any]:
    """One unit's timing row joined to its committed quality record (Telltale's row shape).

    ``phase`` is the shared repetition id (for example ``light/repetition-0``): both arms use the same id for the same
    declared load and repetition, because Telltale pairs whole phases by it."""
    outcome = Outcome(record["outcome"])
    status = "passed" if outcome is Outcome.SUCCESS else "failed" if outcome in AGENT_OUTCOMES else outcome.value
    key = record["key"]
    return {
        "episode_id": record["unit_id"], "task_id": record["task_id"], "cluster": record["cluster"], "unit": phase,
        "load": load, "status": status, "success": (outcome is Outcome.SUCCESS) if outcome in AGENT_OUTCOMES else None,
        "exclusion": None if outcome in AGENT_OUTCOMES else f"{outcome.value}:{record['reason']}",
        "timing_exclusion": "warmup" if warmup else timing_exclusion, "task_wall_s": task_wall_s,
        "samples": {"ttft_s": list(ttft_s), "tpot_s": list(tpot_s), "step_s": list(step_s)},
        "guards_enabled": guards_enabled, "frozen_sha256": record.get("frozen_sha256"),
        "key": {"suite_sha256": key["suite_sha256"], "task_id": key["task_id"], "condition_id": key["variant"],
                "condition_hash": canonical_hash({"variant": key["variant"]}), "trial": key["trial"],
                "seed": key["seed"]},
    }


def mark_goodput(rows: Sequence[dict[str, Any]], slo: Any) -> list[dict[str, Any]]:
    """Telltale's per-row goodput fields (``telltale.eval.metrics``): eligible when usable, passed when correct and every
    applicable SLO is met. Left unset while the SLO is unapproved."""
    from telltale.eval.timing_stats import observation
    from telltale.slo import meets_slo

    if not slo.approved:
        return list(rows)
    for row in rows:
        usable = not row.get("timing_exclusion") and not row.get("exclusion")
        meets = meets_slo(observation(row), slo)[0] if usable else None
        row["goodput_eligible"] = meets is not None
        row["goodput_passed"] = bool(meets and row.get("success") is True and row["status"] == "passed")
    return list(rows)


def phase_record(rows: Sequence[Mapping[str, Any]], *, phase: str, load: str, wall_s: float | None, slo: Any) -> dict[str, Any]:
    """A whole measured phase with Telltale's task goodput (``slo_good`` is null while the SLO is unapproved)."""
    mine = [row for row in rows if row["unit"] == phase]
    if not wall_s or wall_s <= 0:
        return {"unit": phase, "load": load, "wall_s": None, "raw": {"rows": len(mine)}, "slo_good": None,
                "status": "insufficient_evidence:whole_phase_wall_time"}
    goodput = task_goodput(mine, slo, wall_s=wall_s, unit=phase, load=load)
    return {**goodput, "unit": phase, "load": load, "wall_s": wall_s}


def _non_inferior(metric: Mapping[str, Any], margin: float) -> str:
    interval = metric.get("interval")
    if metric.get("null_reason") or not interval:
        return "inconclusive"
    if interval[0] > -margin:
        return "non_inferior"
    if interval[1] < -margin:
        return "regression"
    return "inconclusive"


def slo_checks(rows: Sequence[Mapping[str, Any]], slo: Any) -> dict[str, Any]:
    """The candidate's pooled raw whole-task p95 (s) and TTFT p95 (ms) against the approved thresholds."""
    scored = [row for row in rows if row.get("timing_exclusion") != "warmup" and not row.get("exclusion")]
    walls = [float(row["task_wall_s"]) for row in scored if row.get("task_wall_s") is not None]
    ttfts = [1000 * float(value) for row in scored for value in row["samples"].get("ttft_s") or ()]
    thresholds = slo.thresholds
    out = {}
    for name, samples, unit in (("task_wall_p95_s", walls, "s"), ("ttft_p95_ms", ttfts, "ms")):
        value, limit = p95(samples), thresholds[name]
        status = ("insufficient_evidence" if value is None or limit is None else
                  "target_met" if value <= limit else "target_missed")
        out[name] = {"value": value, "threshold": limit, "unit": unit, "samples": len(samples), "status": status,
                     "statistic": "nearest_rank_p95_of_pooled_raw_samples"}
    return out


def performance_gate(candidate_rows: Sequence[Mapping[str, Any]], candidate_phases: Sequence[Mapping[str, Any]], *,
                     day9_rows: Sequence[Mapping[str, Any]] | None, day9_phases: Sequence[Mapping[str, Any]] | None,
                     identities: Mapping[str, Mapping[str, Any]] | None, declaration: ReleaseDeclaration,
                     slo: Any) -> dict[str, Any]:
    base = {"version": PERFORMANCE_VERSION, "slo": slo.identity(), "server_request_goodput": None,
            "goodput_formula": declaration.document["performance"]["goodput"]["formula"]}
    descriptive = {"label": "descriptive_only_not_an_improvement",
                   "task_wall_p95_s": p95([row["task_wall_s"] for row in candidate_rows if row.get("task_wall_s") is not None]),
                   "rows": len(candidate_rows)}
    if not slo.approved:
        return {**base, "status": NOT_APPROVED, "reasons": [NOT_APPROVED], "descriptive": descriptive}
    checks = slo_checks(candidate_rows, slo)
    if day9_rows is None or day9_phases is None:
        return {**base, "status": MISSING_DAY9, "reasons": [MISSING_DAY9], "slo_checks": checks,
                "descriptive": descriptive}
    compat = compatibility(identities["day9"], identities["candidate"], declaration, comparator="day9") \
        if identities else {"ok": False, "problems": ["incompatible:identity:missing"], "identical": False}
    if not compat["ok"]:
        status = "not_run:candidate_equals_baseline" if compat.get("identical") else compat["problems"][0]
        return {**base, "status": status, "reasons": compat["problems"] or [status], "compatibility": compat,
                "slo_checks": checks, "descriptive": descriptive}
    incomplete = {side: sorted(row["episode_id"] for row in rows if not row.get("exclusion")
                               and str(row.get("timing_exclusion") or "").startswith("insufficient_evidence"))
                  for side, rows in (("candidate", candidate_rows), ("day9", day9_rows))}
    if any(incomplete.values()):
        # Missing request timing (no streaming TTFT or no TPOT) is missing evidence, never a goodput regression.
        reasons = [f"insufficient_evidence:missing_request_timing:{side}:{len(ids)}"
                   for side, ids in incomplete.items() if ids]
        return {**base, "status": "insufficient_evidence", "reasons": reasons, "compatibility": compat,
                "slo_checks": checks, "incomplete_units": {side: ids[:12] for side, ids in incomplete.items()},
                "descriptive": descriptive}
    timing = compare_timing(day9_rows, candidate_rows, day9_phases, candidate_phases, declaration.timing)
    margin = float(declaration.document["performance"]["goodput"]["relative_margin"])
    goodput = timing["metrics"].get("slo_goodput", {})
    goodput_decision = _non_inferior(goodput, margin) if timing.get("decision") != "insufficient_evidence" else "inconclusive"
    reasons = []
    if goodput_decision == "regression":
        reasons.append("regression:goodput_below_day9_margin")
    elif goodput_decision == "inconclusive":
        reasons.append("inconclusive:goodput_non_inferiority")
    for name, check in checks.items():
        if check["status"] == "target_missed":
            reasons.append(f"regression:slo:{name}")
        elif check["status"] != "target_met":
            reasons.append(f"insufficient_evidence:slo:{name}")
    if any(item.startswith("regression") for item in reasons):
        status = "regression"
    elif any(item.startswith("insufficient_evidence") for item in reasons):
        status = "insufficient_evidence"
    elif reasons:
        status = "inconclusive"
    else:
        status = "accepted"
    return {**base, "status": status, "reasons": reasons, "compatibility": compat, "slo_checks": checks,
            "goodput": {"decision": goodput_decision, "relative_margin": margin, "a_day9": goodput.get("a"),
                        "b_candidate": goodput.get("b"), "ratio": goodput.get("ratio"), "interval": goodput.get("interval"),
                        "raw": goodput.get("raw"), "null_reason": goodput.get("null_reason"),
                        "unit": "correct_tasks_per_hour"},
            "timing": timing, "descriptive": descriptive}


__all__ = ["MISSING_DAY9", "PERFORMANCE_VERSION", "mark_goodput", "performance_gate", "phase_record", "slo_checks",
           "timing_record"]
