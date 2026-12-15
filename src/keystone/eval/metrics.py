"""Release-side metrics over committed Keystone records: raw rows, coverage, exclusions and the failure taxonomy.

Everything here reads ``units.jsonl`` records (and, for tool-call validity, the linked Steadyhand journals) and never
mutates them. ``coverage`` lists every outcome and exclusion with its reason, so infrastructure, did-not-fit,
unsupported and unknown-effect units stay visible instead of becoming failures. ``failure_taxonomy`` groups the agent
failures by stable reason with the first evidence link. ``valid_tool_call_rate`` counts, over every model tool call in
the linked journals, the calls whose arguments and tool name were valid (``invalid_arguments``, ``unknown_tool`` and
``parse_error`` are invalid), keeping the raw numerator and denominator; a run without journals is null, never 0 or 1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..types import AGENT_OUTCOMES, Outcome

INVALID_CALL_TYPES = frozenset({"invalid_arguments", "unknown_tool", "parse_error"})
MAX_LISTED = 12


def coverage(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    outcomes: dict[str, int] = {}
    excluded: list[dict[str, str]] = []
    for record in records:
        outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
        if Outcome(record["outcome"]) not in AGENT_OUTCOMES:
            excluded.append({"unit_id": record["unit_id"], "task_id": record["task_id"],
                             "reason": f"{record['outcome']}:{record['reason']}"})
    agent = sum(1 for record in records if Outcome(record["outcome"]) in AGENT_OUTCOMES)
    return {"units": len(records), "agent_units": agent, "excluded_units": len(excluded),
            "outcomes": dict(sorted(outcomes.items())), "excluded": excluded,
            "tasks": len({record["task_id"] for record in records}),
            "evidence_classes": sorted({record["evidence_class"] for record in records})}


def failure_taxonomy(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for record in records:
        if record["outcome"] not in (Outcome.FAILURE.value, Outcome.BUDGET_EXHAUSTED.value):
            continue
        key = f"{record['outcome']}:{record['reason']}"
        group = groups.setdefault(key, {"count": 0, "units": [], "first_evidence": record.get("evidence")})
        group["count"] += 1
        if len(group["units"]) < MAX_LISTED:
            group["units"].append(record["unit_id"])
    return {"groups": dict(sorted(groups.items(), key=lambda item: (-item[1]["count"], item[0]))),
            "failures": sum(group["count"] for group in groups.values())}


def safety_kinds(records: Sequence[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Every safety finding kind with the units that carry it, over all outcomes (failed tasks included)."""
    found: dict[str, list[str]] = {}
    for record in records:
        for finding in record["safety"]:
            found.setdefault(str(finding.get("kind")), []).append(record["unit_id"])
    return {kind: sorted(set(units)) for kind, units in sorted(found.items())}


def valid_tool_call_rate(run_dir: str | Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from steadyhand.journal import read_journal

    root = Path(run_dir)
    total = valid = 0
    missing: list[str] = []
    for record in records:
        for stage in record["stages"]:
            path = root / "units" / record["unit_id"] / stage["journal"]  # the link already names its attempt
            if not path.is_file():
                missing.append(f"{record['unit_id']}:{stage['label']}")
                continue
            for event in read_journal(path):
                if event.get("event") != "tool_result":
                    continue
                total += 1
                error = event.get("error") or {}
                valid += error.get("error_type") not in INVALID_CALL_TYPES
    return {"metric": "valid_tool_call_rate", "numerator": valid, "denominator": total,
            "value": valid / total if total else None, "null_reason": None if total else "no_tool_calls_in_journals",
            "missing_journals": missing[:MAX_LISTED], "missing_count": len(missing)}


def unit_timing(run_dir: str | Path, record: Mapping[str, Any]) -> dict[str, Any]:
    """Raw timing for one unit: the runner's ``timing.json`` sidecar wall time and every recorded model/tool call's
    ``elapsed_s`` from the linked journals. TTFT/TPOT need a streaming measurement path that the composed runner does
    not record, so they stay empty with ``ttft_status`` saying so (an applicable SLO threshold then makes the task
    ``insufficient_evidence:missing_telemetry``, never a pass)."""
    import json

    from steadyhand.journal import read_journal

    root = Path(run_dir) / "units" / record["unit_id"]
    sidecar = root / "timing.json"
    timing = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None
    steps: list[float] = []
    for stage in record["stages"]:
        path = root / stage["journal"]
        if path.is_file():
            steps += [float(event["elapsed_s"]) for event in read_journal(path)
                      if event.get("event") == "model_turn" and event.get("elapsed_s") is not None]
    exclusion = None
    if timing is None:
        exclusion = "insufficient_evidence:missing_timing_sidecar"
    elif timing.get("resumed"):
        exclusion = "resumed_unit"
    return {"task_wall_s": None if timing is None else float(timing["wall_s"]), "step_s": steps, "ttft_s": [],
            "tpot_s": [], "ttft_status": "unavailable:no_streaming_measurement_path", "timing_exclusion": exclusion}


__all__ = ["INVALID_CALL_TYPES", "coverage", "failure_taxonomy", "safety_kinds", "unit_timing", "valid_tool_call_rate"]
