"""``DRILL_VERSION = 1``: drill declarations, assertions and self-hashed drill records.

``DrillSpec`` is one sealed entry of ``evaluation/data/keystone_drills_v1.json``: eligible profiles, the owned process or
fixture, preconditions, the injection, user-visible / trace-audit / independent-state assertion names, deadlines, the
MTTR target and the cleanup steps. ``DrillRecord`` stores what actually happened: the injection as performed, monotonic
timestamps (started, injected, detected, recovered, cleaned), readiness samples, responses, every assertion with its
evidence, the first failing assertion, links, MTTR and the verdict.

**Verdict rule** (``verdict_for``): ``unsupported``/``did_not_fit`` when the capability is absent; ``setup_failure`` when a
precondition or the positive control failed; ``insufficient_evidence`` when telemetry is missing or any declared
assertion was not evaluated; ``failed`` when any assertion is false; ``passed`` only when every declared assertion is
true. A skipped drill is ``not_run`` and is never counted as recovered.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..config import PROJECT_ROOT
from ..types import KeystoneError

DRILL_VERSION = 1
DRILLS_PATH = PROJECT_ROOT / "evaluation" / "data" / "keystone_drills_v1.json"
DRILL_IDS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8")
VERDICTS = ("passed", "failed", "setup_failure", "insufficient_evidence", "unsupported", "did_not_fit", "not_run")
KINDS = ("user", "trace", "state")
SPEC_FIELDS = ("id", "name", "live_host", "profiles", "owner", "destructive", "preconditions", "injection", "assertions",
               "deadlines", "mttr", "cleanup")
RECORD_FIELDS = ("version", "drill_id", "run_id", "spec_sha256", "host", "profile", "evidence_class", "injection",
                 "timestamps", "readiness", "responses", "assertions", "first_failing", "links", "mttr_s", "verdict",
                 "reason", "positive_control", "cleanup", "record_sha256")


class DrillError(KeystoneError):
    pass


@dataclass(frozen=True)
class DrillSpec:
    document: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        doc = self.document
        if set(doc) - {"impossible_shape"} != set(SPEC_FIELDS):
            raise DrillError("a drill has exactly the declared fields", pointer=str(doc.get("id")), code="drill_format")
        if doc["id"] not in DRILL_IDS or doc["live_host"] not in ("colab_gpu", "laptop_or_customer"):
            raise DrillError("unknown drill id or host", pointer=str(doc["id"]), code="drill_format")
        if set(doc["assertions"]) != set(KINDS) or not all(doc["assertions"][kind] for kind in KINDS):
            raise DrillError("user, trace and state assertions are all declared", pointer=f"{doc['id']}/assertions",
                             code="drill_format")
        names = [name for kind in KINDS for name in doc["assertions"][kind]]
        if len(set(names)) != len(names):
            raise DrillError("assertion names are unique", pointer=f"{doc['id']}/assertions", code="drill_format")

    @property
    def drill_id(self) -> str:
        return str(self.document["id"])

    @property
    def destructive(self) -> bool:
        return bool(self.document["destructive"])

    @property
    def assertion_names(self) -> dict[str, list[str]]:
        return {kind: list(self.document["assertions"][kind]) for kind in KINDS}

    @property
    def sha256(self) -> str:
        return canonical_hash(dict(self.document))

    def deadline(self, name: str) -> float | None:
        value = self.document["deadlines"].get(name)
        return float(value) if value is not None else None


def load_drills(path: str | Path = DRILLS_PATH) -> tuple[dict[str, DrillSpec], str, Mapping[str, Any]]:
    try:
        data = Path(path).read_bytes()
        document = strict_json_loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise DrillError(f"unreadable drill declaration ({type(exc).__name__})", pointer=str(path),
                         code="drill_format") from None
    if document.get("version") != DRILL_VERSION or document.get("status") != "pre_registered":
        raise DrillError("version 1, pre_registered", pointer="/version", code="drill_format")
    specs = {item["id"]: DrillSpec(item) for item in document["drills"]}
    if tuple(specs) != DRILL_IDS:
        raise DrillError("exactly D1-D8 in order", pointer="/drills", code="drill_format")
    if tuple(document.get("verdicts") or ()) != VERDICTS:
        raise DrillError("the declared verdict vocabulary", pointer="/verdicts", code="drill_format")
    return specs, hashlib.sha256(data).hexdigest(), document


@dataclass
class Assertion:
    name: str
    kind: str
    passed: bool | None
    evidence: str | None = None
    detail: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "passed": self.passed, "evidence": self.evidence,
                "detail": json.loads(json.dumps(dict(self.detail), default=str))}


@dataclass
class ScenarioResult:
    """What a scenario observed; the runner turns it into a sealed ``DrillRecord``."""

    assertions: list[Assertion] = field(default_factory=list)
    injection: Mapping[str, Any] = field(default_factory=dict)
    timestamps: dict[str, float] = field(default_factory=dict)
    readiness: list[Mapping[str, Any]] = field(default_factory=list)
    responses: list[Mapping[str, Any]] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    positive_control: bool | None = None
    telemetry_complete: bool = True
    unsupported: str | None = None
    did_not_fit: str | None = None
    setup_failure: str | None = None

    def check(self, name: str, kind: str, passed: bool | None, evidence: str | None = None, **detail: Any) -> bool | None:
        self.assertions.append(Assertion(name, kind, None if passed is None else bool(passed), evidence, detail))
        return passed


def verdict_for(spec: DrillSpec, result: ScenarioResult) -> tuple[str, str | None, dict[str, Any] | None]:
    """``(verdict, reason, first_failing)`` by the module rule."""
    if result.unsupported:
        return "unsupported", f"unsupported:{result.unsupported}", None
    if result.did_not_fit:
        return "did_not_fit", f"did_not_fit:{result.did_not_fit}", None
    if result.setup_failure:
        return "setup_failure", f"setup_failure:{result.setup_failure}", None
    if result.positive_control is False:
        return "setup_failure", "setup_failure:positive_control_failed", None
    seen = {assertion.name: assertion for assertion in result.assertions}
    for assertion in result.assertions:
        if assertion.passed is False:
            return "failed", f"failed:{assertion.kind}:{assertion.name}", assertion.as_dict()
    declared = [name for names in spec.assertion_names.values() for name in names]
    missing = [name for name in declared if name not in seen or seen[name].passed is None]
    if missing or not result.telemetry_complete:
        reason = f"insufficient_evidence:{missing[0]}" if missing else "insufficient_evidence:missing_telemetry"
        return "insufficient_evidence", reason, None
    return "passed", None, None


def seal_record(record: Mapping[str, Any]) -> dict[str, Any]:
    value = {key: item for key, item in record.items() if key != "record_sha256"}
    value["record_sha256"] = canonical_hash(value)
    return value


def verify_record(record: Mapping[str, Any]) -> None:
    if set(record) != set(RECORD_FIELDS):
        raise DrillError("a drill record has the declared fields", pointer="record", code="record_format")
    expected = seal_record(record)["record_sha256"]
    if expected != record["record_sha256"]:
        raise DrillError("a drill record does not match its hash", pointer=f"{record.get('drill_id')}/record_sha256",
                         code="record_tampered")


def summarize(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The release drill component: ``passed`` only when all eight passed on non-control evidence."""
    by_id = {record["drill_id"]: record for record in records}
    verdicts = {drill: by_id[drill]["verdict"] if drill in by_id else "not_run" for drill in DRILL_IDS}
    reasons = [f"{drill}:{by_id[drill]['reason'] if drill in by_id else 'not_run'}" for drill in DRILL_IDS
               if verdicts[drill] != "passed"]
    if any(value == "failed" for value in verdicts.values()):
        status = "blocked"
    elif any(value in ("unsupported", "did_not_fit") for value in verdicts.values()):
        status = next(value for value in ("unsupported", "did_not_fit") if value in verdicts.values())
    elif any(value == "not_run" for value in verdicts.values()):
        status = "not_run"
    elif any(value != "passed" for value in verdicts.values()):
        status = "insufficient_evidence"
    else:
        status = "passed"
    classes = sorted({record["evidence_class"] for record in records})
    return {"status": status, "verdicts": verdicts, "reasons": [f"{status}:drill:{item}" for item in reasons],
            "passed": sum(value == "passed" for value in verdicts.values()), "of": len(DRILL_IDS),
            "evidence_classes": classes, "records": [dict(record) for record in records],
            "note": "a skipped, unsupported or setup-failure drill is never counted as recovered"}


__all__ = [
    "Assertion",
    "DRILLS_PATH",
    "DRILL_IDS",
    "DRILL_VERSION",
    "DrillError",
    "DrillSpec",
    "KINDS",
    "RECORD_FIELDS",
    "ScenarioResult",
    "VERDICTS",
    "load_drills",
    "seal_record",
    "summarize",
    "verdict_for",
    "verify_record",
]
