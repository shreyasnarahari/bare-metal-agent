"""Drill verdict recomputation from records alone: no fault is injected, no process started, no effect repeated.

``replay_drill`` verifies a sealed ``DrillRecord`` (an edited field names itself through ``record_sha256``), then
re-derives the verdict from the recorded assertions with the same rule the runner used and compares every derived field
(verdict, reason, first failing assertion, MTTR). Records the runner wrote for a refused, overrun or crashed scenario
(``not_run``, ``failed:deadline_exceeded``, ``setup_failure:<error>``, ``insufficient_evidence:<error>``) are re-checked
for consistency rather than re-derived. A live ``rerun`` is a separate fault injection through ``DrillRunner`` and is
never what this module does.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .types import Assertion, DrillError, DrillSpec, ScenarioResult, verdict_for, verify_record

RUNNER_ENDINGS = ("not_run:opt_in_required", "failed:deadline_exceeded")


def replay_drill(record: Mapping[str, Any], spec: DrillSpec) -> dict[str, Any]:
    verify_record(record)
    if record["spec_sha256"] != spec.sha256:
        raise DrillError("the record was made for another drill declaration", pointer=f"{record['drill_id']}/spec_sha256",
                         code="spec_mismatch")
    reason = str(record["reason"] or "")
    if reason in RUNNER_ENDINGS or (reason.split(":")[0] in ("setup_failure", "insufficient_evidence")
                                    and (record["first_failing"] or {}).get("name") == "exception"):
        return {"drill_id": record["drill_id"], "ok": True, "verdict": record["verdict"], "derived": "runner_ending",
                "differences": [], "effects": 0, "processes_started": 0}
    result = ScenarioResult(assertions=[Assertion(item["name"], item["kind"], item["passed"], item["evidence"],
                                                  item["detail"]) for item in record["assertions"]],
                            positive_control=record["positive_control"])
    for name in ("unsupported", "did_not_fit", "setup_failure"):
        if reason.startswith(f"{name}:") and reason != "setup_failure:positive_control_failed":
            setattr(result, name, reason.split(":", 1)[1])
    if reason.startswith("insufficient_evidence:missing_telemetry"):
        result.telemetry_complete = False
    verdict, derived_reason, first = verdict_for(spec, result)
    if record["cleanup"].get("error") and verdict == "passed":
        verdict, derived_reason = "insufficient_evidence", f"insufficient_evidence:cleanup_failed:{record['cleanup']['error']}"
    differences = []
    if verdict != record["verdict"]:
        differences.append("verdict")
    if derived_reason != record["reason"]:
        differences.append("reason")
    if (first or None) != (record["first_failing"] or None):
        differences.append("first_failing")
    stamps = record["timestamps"]
    mttr = (stamps["recovered"] - stamps["injected"]) if verdict == "passed" and "recovered" in stamps \
        and "injected" in stamps else None
    if (mttr is None) != (record["mttr_s"] is None) or (mttr is not None and abs(mttr - record["mttr_s"]) > 1e-5):
        differences.append("mttr_s")
    return {"drill_id": record["drill_id"], "ok": not differences, "verdict": verdict, "derived": "assertions",
            "differences": differences, "effects": 0, "processes_started": 0}


def replay_drills(records: Sequence[Mapping[str, Any]], specs: Mapping[str, DrillSpec]) -> dict[str, Any]:
    results = [replay_drill(record, specs[record["drill_id"]]) for record in records]
    return {"ok": all(item["ok"] for item in results), "drills": results,
            "first_difference": next((f"{item['drill_id']}/{item['differences'][0]}" for item in results
                                      if item["differences"]), None)}


__all__ = ["replay_drill", "replay_drills"]
