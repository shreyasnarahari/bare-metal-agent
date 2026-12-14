"""Per-GPU phase coverage and the live-evidence barrier for the record-only report.

``phase_coverage`` reads only retained records under one GPU's Telltale records directory and gives every owned cell
one of ``STATUSES`` with the reason and a link to its first record. A checkpoint (``{identity, result, sha256}``) whose
digest does not match is ``insufficient_evidence``; a CPU control record is ``not_run`` for live coverage; a cell with
no record is ``not_run``. Completion is never inferred from a report file being present.

``live_evidence`` is the barrier: an actually fitted capacity record, tokenizer/template parity, a declared and
computed M0, a complete live final phase whose units are all retained with matching digests, and a verified Drive
mirror of the final record. CPU controls may only produce clearly named control reports.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..processes import digest

STATUSES = ("complete", "not_run", "did_not_fit", "unsupported", "failed", "infrastructure_retries_exhausted",
            "insufficient_evidence")
COMPLETE = ("ok", "measured", "computed", "complete", "fits", "ready", "eligible", "recorded")
INSUFFICIENT = ("insufficient_evidence", "telemetry_incomplete", "ineligible", "guard_invalid", "replay_mismatch",
                "configuration_changed", "load_not_reached", "incomplete")
CELLS = (
    (1, "telltale-capacity-probe", ("capacity/*.json",)),
    (1, "telltale-tokenizer-probe", ("parity/*.json",)),
    (1, "telltale-trace-smoke", ("trace-smoke.json",)),
    (2, "telltale-observability-provision", ("observability.json",)),
    (2, "telltale-vllm-capability-probe", ("vllm-probes.json",)),
    (2, "telltale-serving-bringup", ("tt2-bringup-*.json",)),
    (2, "telltale-m0-baseline", ("tt2-m0-*.json",)),
    (2, "telltale-analyzer-smoke", ("analysis/*/receipt.json",)),
    (3, "telltale-guard-provision", ("tt3-guards-*/provision.json",)),
    (3, "telltale-guard-fit", ("tt3-guards-*/fit.json",)),
    (3, "telltale-guard-eval", ("tt3-guards-*/eval.json",)),
    (3, "telltale-agentdojo-guard-eval", ("tt3-agentdojo-*/pairs.json",)),
    (3, "telltale-guard-overhead-smoke", ("tt3-guards-*/overhead.json",)),
    (4, "telltale-load-autotune", ("tt4-load-*/loads.json",)),
    (4, "telltale-autotune", ("tt4-tuning-*/frozen.json",)),
    (4, "telltale-tuning-matrix", ("tt4-tuning-*/matrix.json",)),
    (4, "telltale-overhead-study", ("tt4-overhead-*/overhead.json",)),
    (5, "telltale-final-confirm", ("tt5-final-*/confirm.json",)),
    (5, "telltale-final-gate", ("tt5-final-*/final.json",)),
    (5, "telltale-native-probe", ("tt5-native-*/probe.json",)),
    (5, "telltale-native-overhead", ("tt5-native-*/overhead.json",)),
)


class NoLiveEvidence(RuntimeError):
    """The record-only report refuses CPU controls, missing records and unverified mirrors."""


def read_record(path: Path) -> tuple[Any, str | None]:
    """A record's value, or the reason it is unusable (a torn checkpoint is never read as a result)."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "insufficient_evidence:unreadable"
    if isinstance(value, Mapping) and set(value) >= {"identity", "result", "sha256"} and "version" in value:
        if value["sha256"] != canonical_hash(value["result"]):
            return None, "insufficient_evidence:torn_checkpoint"
        value = value["result"]
    return value, None


def classify(value: Any) -> tuple[str, str | None]:
    if not isinstance(value, Mapping):
        return "insufficient_evidence", "not_a_record"
    if "cpu_control" in (value.get("evidence_class"), value.get("evidence")):
        return "not_run", "cpu_control_only"
    estimate = value.get("estimate")
    if isinstance(estimate, Mapping) and estimate.get("status") in ("fits", "did_not_fit"):
        if estimate["status"] == "did_not_fit" or (value.get("fit") and not value.get("plan_sha256")):
            return "did_not_fit", "capacity"
        return ("complete", None) if value.get("plan_sha256") else ("failed", "capacity_not_fitted")
    if "parity" in value and "pins" in value:
        pins = all(item.get("matches") for item in (value.get("pins") or {}).values())
        return ("complete", None) if pins and (value.get("parity") or {}).get("passed") else ("failed", "parity")
    shaped = _shaped(value)
    if shaped is not None:
        return shaped
    status = str(value.get("status") or value.get("reason_code") or "")
    head = status.split(":")[0]
    if head in COMPLETE:
        return "complete", None
    if head in STATUSES:
        return head, status
    if head in INSUFFICIENT:
        return "insufficient_evidence", status
    if head == "pending":
        return "not_run", status
    if "checkpoint" in value and "manifest" in value:
        return "complete", None
    if value.get("passed") is True:
        return "complete", None
    return "failed", status or "unrecognized_record"


def _shaped(value: Mapping[str, Any]) -> tuple[str, str | None] | None:
    """Records that carry no top-level status: M0, frozen, matrix, observability, bring-up and per-profile maps."""
    if "status" in value or "reason_code" in value:
        return None
    if isinstance(value.get("goodput"), Mapping):
        return classify({"status": value["goodput"].get("status"), "evidence_class": value.get("evidence_class")})
    if {"plumbline", "identity", "sha256"} <= set(value):
        return "complete", None
    if "candidates" in value and "stage" in value:
        return ("complete", None) if value.get("selected") else ("insufficient_evidence", "no_selected_candidate")
    if "synthetic_spans" in value:
        return ("complete", None) if value["synthetic_spans"] else ("failed", "no_synthetic_trace")
    if "decode_tps" in value:
        return ("complete", None) if value["decode_tps"] is not None else ("failed", "no_decode")
    children = [item for item in value.values() if isinstance(item, Mapping)]
    if children and len(children) == len(value):
        found = [classify(item) for item in children]
        summary = ",".join(sorted({status for status, _ in found}))
        for status in ("complete", "did_not_fit", "unsupported", "insufficient_evidence", "failed"):
            if any(item[0] == status for item in found):
                return status, summary
        return "not_run", summary
    return None


def phase_coverage(records: str | Path) -> dict[str, Any]:
    """Every owned cell's status on one GPU (module docstring)."""
    root = Path(records)
    cells = {}
    for part, cell, patterns in CELLS:
        found = sorted({path for pattern in patterns for path in root.glob(pattern) if path.is_file()})
        if not found:
            cells[cell] = {"part": part, "status": "not_run", "reason": "no_record", "first_record": None,
                           "records": []}
            continue
        outcomes = []
        for path in found:
            value, problem = read_record(path)
            status, reason = ("insufficient_evidence", problem) if problem else classify(value)
            outcomes.append((path.relative_to(root).as_posix(), status, reason))
        complete = [item for item in outcomes if item[1] == "complete"]
        chosen = complete[0] if complete else outcomes[0]
        cells[cell] = {"part": part, "status": chosen[1], "reason": chosen[2], "first_record": chosen[0],
                       "records": [item[0] for item in outcomes]}
    counts = {status: sum(item["status"] == status for item in cells.values()) for status in STATUSES}
    return {"version": 1, "gpu": root.parent.name if root.name == "telltale" else root.name, "cells": cells,
            "counts": counts, "note": "derived from retained records only; a report file is never evidence"}


def live_evidence(records: str | Path, final: str | Path | None, *, local_final: str | Path | None = None) \
        -> dict[str, Any]:
    """The report barrier (module docstring); ``live`` only when every check passes."""
    root = Path(records)
    coverage = phase_coverage(root)["cells"]
    checks = {"capacity": coverage["telltale-capacity-probe"]["status"] == "complete",
              "parity": coverage["telltale-tokenizer-probe"]["status"] == "complete",
              "m0": coverage["telltale-m0-baseline"]["status"] == "complete"}
    value, problem = (None, "missing") if final is None or not Path(final).is_file() else read_record(Path(final))
    complete = isinstance(value, Mapping) and value.get("status") == "ok" and value.get("evidence_class") == "live"
    checks["final_phase"] = bool(complete and value.get("units") and all(
        unit.get("status") == "ok" for unit in value["units"]) and value.get("verdict"))
    units_ok = bool(complete)
    for unit in (value or {}).get("units", []) if complete else []:
        for item in unit.get("records") or []:
            path = Path(final).parent / item["path"]
            if not path.is_file() or digest(path) != item["sha256"]:
                units_ok = False
    checks["raw_records"] = units_ok and problem is None
    checks["drive_mirror"] = bool(final and Path(final).is_file() and local_final and Path(local_final).is_file()
                                  and Path(final).read_bytes() == Path(local_final).read_bytes())
    reasons = [f"missing_or_invalid:{name}" for name, ok in checks.items() if not ok]
    return {"live": not reasons, "checks": checks, "reasons": reasons}


def require_live(records: str | Path, final: str | Path | None, *, local_final: str | Path | None = None) \
        -> dict[str, Any]:
    evidence = live_evidence(records, final, local_final=local_final)
    if not evidence["live"]:
        raise NoLiveEvidence(f"no RESULTS.md without live retained evidence: {evidence['reasons']}")
    return evidence


__all__ = ["CELLS", "NoLiveEvidence", "STATUSES", "classify", "live_evidence", "phase_coverage", "read_record",
           "require_live"]
