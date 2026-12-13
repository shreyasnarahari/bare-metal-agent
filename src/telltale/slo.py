"""The pre-registered SLO: a strict ``SLOConfig`` loader and the goodput predicate.

``evaluation/data/telltale_slo_v1.yaml`` is JSON syntax (a valid JSON-subset YAML 1.2 document) read with the
existing strict JSON loader; no YAML package is used. Every key is required and no other key is allowed.

**Digest and approval.** ``sha256`` is the canonical digest of the whole document *except* its ``approval`` block. A
scored goodput cell refuses with ``not_run:slo_not_approved`` until (1) every threshold, including the whole-task p95,
has a value and (2) ``approval.approved_sha256`` equals that digest exactly. Approval is a deliberate user edit; it
is never written by code. A null threshold never becomes zero or an automatic pass.

**Thresholds.** Per-step TTFT p95 (ms, each model request of a task), request-level TPOT p95 (ms/token, each model
request; request TPOT is not inter-output latency), whole-task wall p95 (s), and guard-added p95 (ms per step, applicable
only when guards ran). A task meets the SLO when, for every *applicable* threshold, the p95 of its own samples is at or
under the threshold. An applicable threshold with no samples makes the task ``insufficient_evidence:missing_telemetry``:
it leaves the denominator rather than passing or failing.

**Goodput.** ``goodput = 60 * correct_tasks_meeting_every_applicable_SLO / whole_phase_minutes`` (correct tasks per hour
of whole-phase wall time). The result keeps the raw numerator, the eligible denominator, every excluded id with its
reason (infrastructure, missing telemetry, non-agent outcomes), and the whole-phase wall time. Server request goodput
(``vllm bench``) is a different quantity and has its own field; it is never substituted.

**Targets.** The headline numbers (at least 95% attributed wall time, at most 1% median tracing overhead at 100%
sampling, at most 80 ms full-guard p95 per step, at least 1.5x goodput, no paired pass^1 regression) are
pre-registered *targets* for later parts. Nothing here measures them. The brief's 800 ms / 60 ms server flags are
recorded as external placeholders, not selected SLOs.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import AGENT_OUTCOMES, TelltaleError, canonical_json

ROOT = Path(__file__).resolve().parents[2]
SLO_PATH = ROOT / "evaluation" / "data" / "telltale_slo_v1.yaml"
SLO_SCHEMA_VERSION = 1
THRESHOLDS = ("ttft_p95_ms", "tpot_p95_ms", "task_wall_p95_s", "guard_added_p95_ms")
THRESHOLD_FIELDS = ("value", "unit", "scope", "direction", "applies_when", "note")
UNITS = {"ttft_p95_ms": "ms", "tpot_p95_ms": "ms_per_output_token", "task_wall_p95_s": "s",
         "guard_added_p95_ms": "ms"}
SCOPES = {"ttft_p95_ms": "per_model_request_of_task", "tpot_p95_ms": "per_model_request_of_task",
          "task_wall_p95_s": "whole_task", "guard_added_p95_ms": "per_step_of_task"}
APPLIES = {"ttft_p95_ms": "always", "tpot_p95_ms": "always", "task_wall_p95_s": "always",
           "guard_added_p95_ms": "guards_enabled"}
TARGET_FIELDS = ("attributed_wall_fraction_min", "tracing_overhead_median_max", "tracing_sampling",
                 "guard_p95_per_step_ms_max", "goodput_ratio_min", "pass1_regression")
TOP_FIELDS = ("schema_version", "slo_id", "status", "population", "warmup", "loads", "repetitions", "seeds",
              "confidence", "thresholds", "goodput", "targets", "external_placeholders", "approval")
POPULATION_FIELDS = ("suite", "suite_version", "tasks", "modes", "conditions", "trials_per_task", "evidence")
WARMUP_FIELDS = ("excluded_tasks_per_phase", "rule")
LOAD_FIELDS = ("name", "kind", "rate_per_minute", "concurrency", "arrival")
CONFIDENCE_FIELDS = ("method", "level", "resamples", "seed")
GOODPUT_FIELDS = ("formula", "unit", "numerator", "denominator", "excluded", "wall_time", "server_request_goodput")
APPROVAL_FIELDS = ("approved_sha256", "approved_by", "approved_utc")
NOT_APPROVED = "not_run:slo_not_approved"


class SLOError(TelltaleError):
    def __init__(self, message: str, *, field: str) -> None:
        super().__init__(message, field=field, reason_code="unsupported:identity_mismatch")


def _exact(value: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SLOError("must be an object", field=where)
    keys = set(value)
    if keys != set(fields):
        missing, extra = sorted(set(fields) - keys), sorted(keys - set(fields))
        raise SLOError(f"missing {missing}" if missing else f"unexpected {extra}", field=where)
    return value


def _number(value: Any, where: str, *, nullable: bool = False, positive: bool = True) -> float | None:
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise SLOError("must be a finite number" + (" or null" if nullable else ""), field=where)
    if positive and value <= 0:
        raise SLOError("must be positive", field=where)
    return float(value)


def content_sha256(document: Mapping[str, Any]) -> str:
    """The SLO digest: everything except the approval block."""
    body = {key: value for key, value in document.items() if key != "approval"}
    return hashlib.sha256(canonical_json(body).encode()).hexdigest()


@dataclass(frozen=True)
class SLOConfig:
    """One strictly checked SLO document (module docstring)."""

    document: Mapping[str, Any]
    sha256: str
    file_sha256: str

    @property
    def slo_id(self) -> str:
        return str(self.document["slo_id"])

    @property
    def thresholds(self) -> dict[str, float | None]:
        return {name: self.document["thresholds"][name]["value"] for name in THRESHOLDS}

    @property
    def complete(self) -> bool:
        return all(value is not None for value in self.thresholds.values())

    @property
    def approved(self) -> bool:
        return self.complete and self.document["approval"]["approved_sha256"] == self.sha256

    def scoring_status(self) -> str:
        """``approved`` or ``not_run:slo_not_approved`` (incomplete, unapproved, or approved for another digest)."""
        return "approved" if self.approved else NOT_APPROVED

    def require_approved(self) -> None:
        if not self.approved:
            missing = [name for name, value in self.thresholds.items() if value is None]
            raise TelltaleError("the SLO is not approved: scored goodput is not run"
                                + (f" (null thresholds: {missing})" if missing else ""),
                                field="approval", reason_code=NOT_APPROVED)

    def identity(self) -> dict[str, Any]:
        return {"slo_id": self.slo_id, "schema_version": self.document["schema_version"], "sha256": self.sha256,
                "file_sha256": self.file_sha256, "complete": self.complete, "approved": self.approved,
                "scoring_status": self.scoring_status()}


def check_document(document: Any) -> None:
    """Every rule of the document; ``SLOError`` names the first broken field."""
    _exact(document, TOP_FIELDS, "slo")
    if document["schema_version"] != SLO_SCHEMA_VERSION:
        raise SLOError(f"schema_version must be {SLO_SCHEMA_VERSION}", field="schema_version")
    if not isinstance(document["slo_id"], str) or not document["slo_id"]:
        raise SLOError("slo_id must be a non-empty string", field="slo_id")
    if document["status"] != "pre_registered_targets_only":
        raise SLOError("status is pre_registered_targets_only (results never live in this file)", field="status")
    population = _exact(document["population"], POPULATION_FIELDS, "population")
    if population["evidence"] != "live":
        raise SLOError("an SLO population is scored on live evidence only", field="population/evidence")
    for name in ("modes", "conditions"):
        if not isinstance(population[name], list) or not population[name]:
            raise SLOError("must be a non-empty list", field=f"population/{name}")
    if not isinstance(population["trials_per_task"], int) or population["trials_per_task"] < 1:
        raise SLOError("trials_per_task must be a positive integer", field="population/trials_per_task")
    warmup = _exact(document["warmup"], WARMUP_FIELDS, "warmup")
    if not isinstance(warmup["excluded_tasks_per_phase"], int) or warmup["excluded_tasks_per_phase"] < 0:
        raise SLOError("excluded_tasks_per_phase must be a non-negative integer", field="warmup")
    loads = document["loads"]
    if not isinstance(loads, list) or not loads:
        raise SLOError("loads must be a non-empty list", field="loads")
    names = []
    for index, load in enumerate(loads):
        _exact(load, LOAD_FIELDS, f"loads/{index}")
        names.append(load["name"])
        if load["kind"] not in ("open_loop", "closed_loop"):
            raise SLOError("kind is open_loop or closed_loop", field=f"loads/{index}/kind")
    if len(set(names)) != len(names):
        raise SLOError("load names are unique", field="loads")
    if not isinstance(document["repetitions"], int) or document["repetitions"] < 1:
        raise SLOError("repetitions must be a positive integer", field="repetitions")
    seeds = document["seeds"]
    if not isinstance(seeds, list) or not seeds or not all(isinstance(seed, int) for seed in seeds):
        raise SLOError("seeds must be a non-empty list of integers", field="seeds")
    confidence = _exact(document["confidence"], CONFIDENCE_FIELDS, "confidence")
    if not 0 < _number(confidence["level"], "confidence/level") < 1:
        raise SLOError("level must be in (0, 1)", field="confidence/level")
    thresholds = _exact(document["thresholds"], THRESHOLDS, "thresholds")
    for name in THRESHOLDS:
        item = _exact(thresholds[name], THRESHOLD_FIELDS, f"thresholds/{name}")
        _number(item["value"], f"thresholds/{name}/value", nullable=True)
        if item["unit"] != UNITS[name]:
            raise SLOError(f"unit must be {UNITS[name]}", field=f"thresholds/{name}/unit")
        if item["scope"] != SCOPES[name]:
            raise SLOError(f"scope must be {SCOPES[name]}", field=f"thresholds/{name}/scope")
        if item["direction"] != "at_most":
            raise SLOError("every latency threshold is at_most", field=f"thresholds/{name}/direction")
        if item["applies_when"] != APPLIES[name]:
            raise SLOError(f"applies_when must be {APPLIES[name]}", field=f"thresholds/{name}/applies_when")
    goodput = _exact(document["goodput"], GOODPUT_FIELDS, "goodput")
    if goodput["formula"] != "60 * correct_tasks_meeting_every_applicable_SLO / whole_phase_minutes":
        raise SLOError("the goodput formula is fixed", field="goodput/formula")
    if goodput["server_request_goodput"] != "separate_field_never_substituted":
        raise SLOError("server request goodput stays a separate field", field="goodput/server_request_goodput")
    targets = _exact(document["targets"], TARGET_FIELDS, "targets")
    for name in ("attributed_wall_fraction_min", "tracing_overhead_median_max", "guard_p95_per_step_ms_max",
                 "goodput_ratio_min"):
        _number(targets[name], f"targets/{name}")
    if targets["tracing_sampling"] != 1.0:
        raise SLOError("the overhead target is at 100% sampling", field="targets/tracing_sampling")
    placeholders = document["external_placeholders"]
    if not isinstance(placeholders, Mapping) or placeholders.get("status") != "brief_example_not_selected":
        raise SLOError("external placeholders are recorded as brief examples, never selected SLOs",
                       field="external_placeholders")
    approval = _exact(document["approval"], APPROVAL_FIELDS, "approval")
    digest = approval["approved_sha256"]
    if digest is not None and (not isinstance(digest, str) or len(digest) != 64):
        raise SLOError("approved_sha256 is a sha256 digest or null", field="approval/approved_sha256")


def load_slo(path: str | Path = SLO_PATH) -> SLOConfig:
    """Read and check the SLO file (module docstring)."""
    path = Path(path)
    data = path.read_bytes()
    try:
        document = strict_json_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, StrictJSONError) as exc:
        raise SLOError(f"the SLO file is not strict JSON-subset YAML: {exc}", field="file") from None
    check_document(document)
    return SLOConfig(document, content_sha256(document), hashlib.sha256(data).hexdigest())


# The goodput predicate


def p95(values: Sequence[float]) -> float | None:
    """Nearest-rank 95th percentile (``None`` without samples)."""
    clean = sorted(float(value) for value in values)
    if not clean:
        return None
    rank = max(1, math.ceil(0.95 * len(clean)))
    return clean[rank - 1]


@dataclass(frozen=True)
class TaskObservation:
    """One scored task: its outcome, correctness, and its own latency samples (ms or s, per the thresholds)."""

    task_id: str
    outcome: str
    correct: bool | None
    ttft_ms: tuple[float, ...] = ()
    tpot_ms: tuple[float, ...] = ()
    wall_s: float | None = None
    guard_added_ms: tuple[float, ...] = ()
    guards_enabled: bool = False
    warmup: bool = False


def meets_slo(observation: TaskObservation, slo: SLOConfig) -> tuple[bool | None, str | None]:
    """``(meets, reason)``; ``meets`` is ``None`` (with an ``insufficient_evidence`` reason) when an applicable
    threshold has no samples."""
    slo.require_approved()
    thresholds = slo.thresholds
    samples = {"ttft_p95_ms": p95(observation.ttft_ms), "tpot_p95_ms": p95(observation.tpot_ms),
               "task_wall_p95_s": observation.wall_s,
               "guard_added_p95_ms": p95(observation.guard_added_ms)}
    for name in THRESHOLDS:
        if APPLIES[name] == "guards_enabled" and not observation.guards_enabled:
            continue
        value = samples[name]
        if value is None:
            return None, "insufficient_evidence:missing_telemetry"
        limit = thresholds[name]
        assert limit is not None
        if value > limit:
            return False, f"failed:slo_{name}"
    return True, None


def goodput(observations: Sequence[TaskObservation], slo: SLOConfig, *, whole_phase_wall_s: float) -> dict[str, Any]:
    """Plumbline task goodput under an approved SLO (module docstring); refuses an unapproved SLO."""
    if not slo.approved:
        return {"status": NOT_APPROVED, "value": None, "slo": slo.identity()}
    wall = _number(whole_phase_wall_s, "whole_phase_wall_s")
    assert wall is not None
    numerator = 0
    eligible: list[str] = []
    excluded: list[dict[str, str]] = []
    for item in observations:
        if item.warmup:
            excluded.append({"task_id": item.task_id, "reason": "excluded:warmup"})
            continue
        if item.outcome not in AGENT_OUTCOMES:
            excluded.append({"task_id": item.task_id, "reason": item.outcome})
            continue
        meets, reason = meets_slo(item, slo)
        if meets is None:
            excluded.append({"task_id": item.task_id, "reason": str(reason)})
            continue
        eligible.append(item.task_id)
        if item.outcome == "passed" and item.correct is True and meets:
            numerator += 1
    minutes = wall / 60.0
    return {"status": "computed", "value": 60.0 * numerator / minutes, "unit": "correct_tasks_per_hour",
            "numerator": numerator, "denominator": len(eligible), "eligible_task_ids": eligible,
            "excluded": excluded, "whole_phase_wall_s": wall, "whole_phase_minutes": minutes,
            "server_request_goodput": None, "slo": slo.identity()}


__all__ = [
    "NOT_APPROVED",
    "SLOConfig",
    "SLOError",
    "SLO_PATH",
    "THRESHOLDS",
    "TaskObservation",
    "check_document",
    "content_sha256",
    "goodput",
    "load_slo",
    "meets_slo",
    "p95",
]
