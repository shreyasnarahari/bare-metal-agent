"""The resumable release gate: ordered self-hashed step records and one blocking verdict with stable reasons.

**Step records** (``RELEASE_EVIDENCE_VERSION = 1``). Each step writes one JSON record under ``<root>/<release>/<step>.json``
(atomic, fsynced) holding the step's input identity, ordered units, raw counts, its status, the first failure, links and
``record_sha256`` over every other field. Reopening a step with a different input identity stops with
``step_identity_mismatch`` naming the first differing field; a completed compatible step is verified and reused; a torn
or unparsable file is *not complete* (the step runs again); an edited record is ``record_tampered`` naming the field.

**Steps** run in ``STEPS`` order: declaration, identities, baselines, itops, public, performance, drills, supply_chain,
egress, cleanroom, decision. A step function returns its payload; an exception becomes a recorded
``insufficient_evidence:<step>_failed`` (bounded infrastructure retries live inside the step, and
``infrastructure_retries_exhausted`` never enters an agent denominator).

**Verdict precedence** (``decide``), every blocking reason kept: approvals (``not_run``); a hard quality, safety,
supply-chain, egress or drill failure (``blocked``); a did-not-fit / unsupported / not-run component; incompatible
evidence; missing required evidence (``insufficient_evidence``); quality regression or a new severe violation
(``regression``), inconclusive quality; the performance gate (an unapproved SLO or missing Day 9 record is ``not_run``);
the clean-room record. Quick scope can never be ``accepted`` (it is capped at
``insufficient_evidence:quick_scope_not_full_release``). ``accepted`` with CPU-control evidence is ``control_only``.
Only ``accepted`` + ``live`` + ``full_release`` + verified mirrors authorizes final signing.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..manifest import atomic_write_json
from ..types import KeystoneError
from .declaration import EVIDENCE_CLASSES, RELEASE_EVIDENCE_VERSION, SCOPES, ReleaseDeclaration

STEPS = ("declaration", "identities", "baselines", "itops", "public", "performance", "drills", "supply_chain", "egress",
         "cleanroom", "decision")
VERDICTS = ("accepted", "regression", "inconclusive", "incompatible", "insufficient_evidence", "not_run", "unsupported",
            "did_not_fit", "blocked")
STEP_FIELDS = ("version", "release_id", "step", "input_sha256", "input", "status", "units", "raw", "first_failure",
               "links", "evidence_class", "payload", "record_sha256")
REQUIRED = {"full_release": ("itops", "public", "performance", "drills", "supply_chain", "egress", "cleanroom"),
            "quick": ("itops", "performance")}
QUICK_CAP = "insufficient_evidence:quick_scope_not_full_release"


class ReleaseRecordError(KeystoneError):
    """A step record was edited, belongs to another input, or a release id is unsafe."""


def _first_difference(a: Any, b: Any, where: str = "") -> str:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                return f"{where}/{key}"
            if canonical_hash(a[key]) != canonical_hash(b[key]):
                return _first_difference(a[key], b[key], f"{where}/{key}")
        return where or "/"
    if isinstance(a, list) and isinstance(b, list):
        for index, (left, right) in enumerate(zip(a, b)):
            if canonical_hash(left) != canonical_hash(right):
                return _first_difference(left, right, f"{where}/{index}")
        return f"{where}/{min(len(a), len(b))}"
    return where or "/"


def seal_step(record: Mapping[str, Any]) -> dict[str, Any]:
    value = {key: item for key, item in record.items() if key != "record_sha256"}
    value["record_sha256"] = canonical_hash(value)
    return value


class StepStore:
    """``<root>/<release_id>/<step>.json`` (module docstring)."""

    def __init__(self, root: str | Path, release_id: str) -> None:
        import re

        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,95}", release_id):
            raise ReleaseRecordError("a release id is a bounded lowercase identifier", pointer="release_id",
                                     code="invalid_release_id")
        self.root = Path(root) / release_id
        self.release_id = release_id

    def path(self, step: str) -> Path:
        if step not in STEPS:
            raise ReleaseRecordError("unknown release step", pointer=step, code="unknown_step")
        return self.root / f"{step}.json"

    def read(self, step: str) -> dict[str, Any] | None:
        """The verified record, or ``None`` when absent or torn (not complete). Tampering raises with the field."""
        path = self.path(step)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict) or set(record) != set(STEP_FIELDS):
            return None
        expected = seal_step(record)
        if expected["record_sha256"] != record["record_sha256"]:
            raise ReleaseRecordError("a step record does not match its hash", pointer=f"{step}/record_sha256",
                                     code="record_tampered")
        if record["release_id"] != self.release_id or record["step"] != step:
            raise ReleaseRecordError("a step record belongs to another release or step", pointer=f"{step}/step",
                                     code="record_tampered")
        return record

    def write(self, step: str, *, input_identity: Mapping[str, Any], payload: Mapping[str, Any],
              evidence_class: str) -> dict[str, Any]:
        existing = self.read(step)
        input_sha256 = canonical_hash(dict(input_identity))
        if existing is not None:
            if existing["input_sha256"] != input_sha256:
                field = _first_difference(existing["input"], dict(input_identity))
                raise ReleaseRecordError("the step was recorded for another input", pointer=f"{step}/input{field}",
                                         code="step_identity_mismatch")
            return existing
        record = seal_step({
            "version": RELEASE_EVIDENCE_VERSION, "release_id": self.release_id, "step": step,
            "input_sha256": input_sha256, "input": json.loads(json.dumps(dict(input_identity), default=str)),
            "status": str(payload.get("status", "recorded")), "units": list(payload.get("units") or []),
            "raw": payload.get("raw") or {}, "first_failure": payload.get("first_failure"),
            "links": list(payload.get("links") or []), "evidence_class": evidence_class,
            "payload": json.loads(json.dumps(dict(payload), default=str, allow_nan=False)),
        })
        atomic_write_json(self.path(step), record)
        return record

    def completed(self) -> list[str]:
        return [step for step in STEPS if self.read(step) is not None]


@dataclass(frozen=True)
class ReleaseVerdict:
    status: str
    reasons: tuple[str, ...]
    evidence_class: str
    scope: str
    declaration_sha256: str
    mirrors_verified: bool = False
    components: Mapping[str, str] | None = None
    target_labels: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.status not in VERDICTS:
            raise ValueError(f"a release verdict is one of {VERDICTS}")
        if self.status == "accepted" and self.reasons:
            raise ValueError("an accepted verdict carries no blocking reason")
        if self.scope not in SCOPES or self.evidence_class not in EVIDENCE_CLASSES:
            raise ValueError("unknown scope or evidence class")
        if self.scope == "quick" and self.status == "accepted":
            raise ValueError("quick scope never produces an accepted release verdict")

    @property
    def label(self) -> str:
        if self.status == "accepted" and self.evidence_class != "live":
            return "control_only"
        return self.status

    @property
    def signing_authorized(self) -> bool:
        return (self.status == "accepted" and self.evidence_class == "live" and self.scope == "full_release"
                and self.mirrors_verified)

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "label": self.label, "reasons": list(self.reasons),
                "evidence_class": self.evidence_class, "scope": self.scope,
                "declaration_sha256": self.declaration_sha256, "mirrors_verified": self.mirrors_verified,
                "components": dict(self.components or {}), "target_labels": dict(self.target_labels or {}),
                "signing_authorized": self.signing_authorized,
                "shipment": "ship" if self.signing_authorized else ("control_only" if self.label == "control_only"
                                                                     else "do_not_ship")}


def _kind(status: str | None) -> str:
    return str(status or "missing").split(":")[0]


def decide(declaration: ReleaseDeclaration, *, evidence_class: str, scope: str, approval: Mapping[str, Any],
           components: Mapping[str, Mapping[str, Any] | None], mirrors_verified: bool = False,
           target_labels: Mapping[str, str] | None = None) -> ReleaseVerdict:
    """The release verdict in a fixed precedence (module docstring). ``components`` maps a step to its result."""
    summary = {name: str((value or {}).get("status", "missing")) for name, value in components.items()}

    def verdict(status: str, reasons: Sequence[str]) -> ReleaseVerdict:
        if scope == "quick" and status == "accepted":
            status, reasons = "insufficient_evidence", [QUICK_CAP]
        return ReleaseVerdict(status, tuple(reasons), evidence_class, scope, declaration.sha256, mirrors_verified,
                              summary, dict(target_labels or {}))

    if not approval.get("approved"):
        return verdict("not_run", approval.get("reasons") or ["not_run:not_approved"])
    required = REQUIRED[scope]
    present = {name: components.get(name) for name in required}

    def reasons_of(name: str) -> list[str]:
        value = present.get(name) or {}
        found = list(value.get("reasons") or [])
        return found or [f"{name}:{value.get('status', 'missing')}"]

    blocked = [reason for name in required if _kind(summary.get(name)) == "blocked" for reason in reasons_of(name)]
    quality = present.get("itops") or {}
    safety = quality.get("hard_safety") or {}
    if safety.get("status") == "blocked":
        blocked += list(safety.get("reasons") or ["blocked:safety"])
    if blocked:
        return verdict("blocked", blocked)
    for kind in ("did_not_fit", "unsupported"):
        failed = [reason for name in required if _kind(summary.get(name)) == kind for reason in reasons_of(name)]
        if failed:
            return verdict(kind, failed)
    incompatible = [reason for name in required if _kind(summary.get(name)) in ("incompatible", "invalid")
                    for reason in reasons_of(name)]
    if incompatible:
        return verdict("incompatible", incompatible)
    missing = [f"insufficient_evidence:{name}:missing" for name in required if present.get(name) is None]
    missing += [reason for name in required if _kind(summary.get(name)) == "insufficient_evidence"
                for reason in reasons_of(name)]
    if safety and safety.get("status") != "passed":
        missing += list(safety.get("reasons") or ["insufficient_evidence:safety"])
    if missing:
        return verdict("insufficient_evidence", missing)
    status = summary.get("itops")
    if status == "regression" or quality.get("severe_new_violations"):
        worse = [f"regression:quality:{name}" for name, item in (quality.get("paired") or {}).get("metrics", {}).items()
                 if item.get("decision") == "regression"]
        worse += [f"regression:new_severe_violation:{item['b']}" for item in quality.get("severe_new_violations") or []]
        return verdict("regression", worse or ["regression:quality"])
    if status != "accepted":
        return verdict("inconclusive", [f"inconclusive:quality:{name}" for name in quality.get("inconclusive_metrics")
                                        or ["all"]])
    for name in required:
        kind = _kind(summary.get(name))
        if kind == "not_run":
            return verdict("not_run", reasons_of(name))
        if kind in ("regression", "inconclusive"):
            return verdict(kind, reasons_of(name))
        if kind != "accepted" and kind != "passed":
            return verdict("insufficient_evidence", reasons_of(name))
    return verdict("accepted", [])


class ReleaseGate:
    """Ordered, resumable steps over a ``StepStore`` (module docstring). Step functions are injected."""

    def __init__(self, declaration: ReleaseDeclaration, root: str | Path, release_id: str, *, evidence_class: str,
                 scope: str) -> None:
        if evidence_class not in EVIDENCE_CLASSES or scope not in SCOPES:
            raise ReleaseRecordError("unknown evidence class or scope", pointer="release", code="invalid_release")
        self.declaration = declaration
        self.store = StepStore(root, release_id)
        self.evidence_class = evidence_class
        self.scope = scope

    def identity(self) -> dict[str, Any]:
        return {"declaration_sha256": self.declaration.sha256, "evidence_class": self.evidence_class,
                "scope": self.scope, "release_id": self.store.release_id}

    def run(self, steps: Mapping[str, Callable[[], Mapping[str, Any]]], *,
            inputs: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
        unknown = sorted(set(steps) - set(STEPS))
        if unknown:
            raise ReleaseRecordError(f"unknown steps {unknown}", pointer="steps", code="unknown_step")
        records: dict[str, dict[str, Any]] = {}
        for step in STEPS:
            if step not in steps:
                continue
            identity = {**self.identity(), "step": step, **dict((inputs or {}).get(step) or {})}
            existing = self.store.read(step)
            if existing is not None:
                if existing["input_sha256"] != canonical_hash(identity):
                    self.store.write(step, input_identity=identity, payload={}, evidence_class=self.evidence_class)
                records[step] = existing
                continue
            try:
                payload = dict(steps[step]())
            except KeystoneError:
                raise
            except Exception as exc:  # noqa: BLE001 - a failed step is recorded evidence, never a pass
                payload = {"status": f"insufficient_evidence:{step}_failed",
                           "reasons": [f"insufficient_evidence:{step}_failed:{type(exc).__name__}"],
                           "first_failure": {"step": step, "error": type(exc).__name__}}
            records[step] = self.store.write(step, input_identity=identity, payload=payload,
                                             evidence_class=self.evidence_class)
        return records


__all__ = [
    "QUICK_CAP",
    "REQUIRED",
    "ReleaseGate",
    "ReleaseRecordError",
    "ReleaseVerdict",
    "STEPS",
    "StepStore",
    "VERDICTS",
    "decide",
    "seal_step",
]
