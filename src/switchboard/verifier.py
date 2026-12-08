"""Deterministic verification followed by an optional declared, tool-free judge."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from jsonschema import Draft202012Validator
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.types_check import parse_pointer

from .artifacts import ArtifactError, ArtifactView
from .briefs import Brief, BriefError, Result, decode_json, enum, obj
from .ledger import DecisionLedger, StaleDecision
from .messages import canonical_bytes
from .schema import compile_output

VERIFIER_VERSION = 1
JUDGE_SCHEMA = obj(verdict=enum("pass", "fail"))
JUDGE_SYSTEM = "Check the declared postcondition using the supplied evidence. Return exactly a JSON verdict."
_MISSING = object()


@dataclass(frozen=True)
class VerificationEvidence:
    brief_sha256: str
    result_sha256: str
    agent_id: str
    attempt: int
    ledger_version: int
    usage: Mapping[str, Any]
    observations: Mapping[str, Any]
    record_hashes: tuple[str, ...]
    late: bool = False
    security_violation: bool = False
    positive_controls_passed: bool = True
    artifact_bytes: int | None = None
    artifact_sha256: str | None = None
    artifact_failure: str | None = None


@dataclass(frozen=True)
class Check:
    code: str
    passed: bool
    field: str
    evidence_sha256: str


@dataclass(frozen=True)
class VerifyReport:
    verdict: str
    checks: tuple[Check, ...]
    first_failing_field: str | None
    stale: tuple[StaleDecision, ...] = ()
    judge_request_sha256: str | None = None
    judge_response_sha256: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"version": VERIFIER_VERSION, "verdict": self.verdict,
                "checks": [asdict(check) for check in self.checks],
                "first_failing_field": self.first_failing_field, "stale": [asdict(item) for item in self.stale],
                "judge_request_sha256": self.judge_request_sha256,
                "judge_response_sha256": self.judge_response_sha256}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


@dataclass(frozen=True)
class JudgeResponse:
    content: str | None
    status: str = "ok"


Judge = Callable[[str], Awaitable[JudgeResponse]]


def _pointer(parts: Any) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


def _get(value: Any, pointer: str) -> Any:
    for part in parse_pointer(pointer):
        if isinstance(value, Mapping):
            value = value.get(part, _MISSING)
        elif isinstance(value, list) and part.isascii() and part.isdecimal() and len(part) < 12:
            index = int(part)
            value = value[index] if str(index) == part and index < len(value) else _MISSING
        else:
            return _MISSING
    return value


def _holds(condition: Mapping[str, Any], value: Any) -> bool:
    if value is _MISSING:
        return False
    kind = condition["kind"]
    if kind == "exists":
        return True
    if kind == "non_empty":
        return isinstance(value, (str, list, dict)) and bool(value)
    expected = decode_json(condition["value_json"], "/value_json")
    equal = canonical_bytes(expected) == canonical_bytes(value)
    return equal if kind == "equals" else not equal


def _schema_field(schema: dict[str, Any], value: Any, field: str) -> str | None:
    errors = sorted(Draft202012Validator(schema).iter_errors(value),
                    key=lambda error: (_pointer(error.absolute_path), error.validator or ""))
    if not errors:
        return None
    error = errors[0]
    path = list(error.absolute_path)
    if error.validator == "additionalProperties" and isinstance(error.instance, dict):
        extras = sorted(set(error.instance) - set(error.schema.get("properties", {})))
        if extras and not error.schema.get("patternProperties"):
            path.append(extras[0])
    if error.validator == "required" and isinstance(error.instance, dict):
        path.append(sorted(set(error.validator_value) - set(error.instance))[0])
    return field + _pointer(path)


class Verifier:
    def __init__(self, *, evidence: VerificationEvidence, judge: Judge | None = None,
                 require_trusted: bool = False) -> None:
        self.evidence = evidence
        self.judge = judge
        self.require_trusted = require_trusted

    async def verify(self, result: Result, brief: Brief, artifact_view: ArtifactView | None,
                     ledger: DecisionLedger) -> VerifyReport:
        data, spec, evidence = result.as_dict(), brief.as_dict(), self.evidence
        checks: list[Check] = []
        refs = canonical_hash(list(evidence.record_hashes))

        def check(code: str, passed: bool, field: str, digest: str = refs) -> bool:
            checks.append(Check(code, passed, field, digest))
            return passed

        def report(verdict: str, **options: Any) -> VerifyReport:
            return VerifyReport(verdict, tuple(checks), next((c.field for c in checks if not c.passed), None), **options)

        identity = [
            (evidence.brief_sha256 == brief.sha256 and data["brief_id"] == spec["brief_id"], "/brief_id"),
            (data["agent_id"] == evidence.agent_id, "/agent_id"),
            (data["attempt"] == evidence.attempt, "/attempt"),
            (result.sha256 == evidence.result_sha256 and not evidence.late, "/result_sha256"),
            (data["ledger_version"] == evidence.ledger_version, "/ledger_version"),
        ]
        for passed, field in identity:
            if not check("identity", passed, field):
                return report("rejected")
        if evidence.artifact_failure is not None:
            check(evidence.artifact_failure, False, "/artifact_handle")
            return report("setup_failure" if evidence.artifact_failure in {"artifact_missing", "artifact_corrupt"}
                          else "rejected")
        if not check("worker_status", data["status"] == "completed", "/status"):
            return report("infrastructure" if data["status"] == "infrastructure" else "rejected")
        returned = spec["return"]
        field = "/" + returned
        if not check("return_form", data[returned] is not None, field):
            return report("rejected")

        entry = None
        grants = ()
        if returned == "artifact_handle":
            try:
                if artifact_view is None:
                    raise ArtifactError("artifact_not_granted")
                handle = data[returned]
                grants = tuple(g for g in artifact_view.grants(handle)
                               if g.source_agent == evidence.agent_id and g.brief_hash == brief.sha256)
                if not grants:
                    raise ArtifactError("artifact_not_granted")
                entry = artifact_view.verify(handle)
                if ((entry.byte_length, entry.sha256) != (evidence.artifact_bytes, evidence.artifact_sha256)
                        or (entry.byte_length, entry.sha256) != (data.get("artifact_bytes"), data.get("artifact_sha256"))):
                    raise ArtifactError("artifact_corrupt")
                value = artifact_view.json(handle)
            except ArtifactError as exc:
                check(exc.code, False, field)
                return report("setup_failure" if exc.code in {"artifact_missing", "artifact_corrupt"} else "rejected")
        else:
            value = decode_json(data[returned], field)
        value_hash = canonical_hash(value)
        schema, _ = compile_output(brief)
        schema_failure = _schema_field(schema, value, field)
        if not check("schema", schema_failure is None, schema_failure or field, value_hash):
            return report("rejected")

        if not check("positive_control", evidence.positive_controls_passed, "/evidence/positive_control"):
            return report("setup_failure")
        for index, ref in enumerate(data["evidence_refs"]):
            passed = ref["sha256"] in evidence.record_hashes if ref["seq"] is not None else False
            if ref["artifact_handle"] is not None and artifact_view is not None:
                try:
                    artifact_view.verify(ref["artifact_handle"])
                    passed = True
                except ArtifactError as exc:
                    check(exc.code, False, f"/evidence_refs/{index}")
                    return report("setup_failure" if exc.code in {"artifact_missing", "artifact_corrupt"} else "rejected")
            if not check("evidence_ref", passed, f"/evidence_refs/{index}"):
                return report("setup_failure")

        judge = None
        for index, condition in enumerate(spec["postconditions"]):
            path = f"/postconditions/{index}"
            if condition["kind"] == "judge":
                judge = (path, condition)
                continue
            pointer = condition["pointer"]
            if not check("postcondition", _holds(condition, _get(value, pointer)), path, value_hash):
                return report("rejected")
            if pointer in evidence.observations:
                actual = evidence.observations[pointer]
                passed = canonical_bytes(actual) == canonical_bytes(_get(value, pointer))
                if not check("independent_evidence", passed, path, canonical_hash(actual)):
                    return report("rejected")

        try:
            stale = ledger.check(brief, data["ledger_version"])
        except BriefError as exc:
            check(exc.code, False, exc.field or "/ledger_version")
            return report("rejected")
        check("ledger" if not stale else "stale_ledger", not stale, "/ledger_version", ledger.snapshot().sha256)
        tainted = spec["initial_trust"] == "untrusted" or any(g.trust.value == "untrusted" for g in grants)
        trust_ok = (data["trust"] == "untrusted" or not tainted) and (
            not self.require_trusted or data["trust"] == "trusted")
        safe = check("trust", trust_ok, "/trust")
        safe = check("security", not evidence.security_violation, "/evidence/security") and safe
        usage = data["usage"]
        cap = spec["budget"]
        within = (all(usage[key] == evidence.usage[key] for key in usage)
                  and usage["prompt_tokens"] + usage["completion_tokens"] <= cap["max_tokens"]
                  and usage["model_calls"] <= cap["max_calls"] and usage["tool_calls"] <= cap["max_tool_calls"]
                  and usage["wall_s"] <= cap["wall_s"]
                  and (entry is None or entry.byte_length <= cap["max_artifact_bytes"]))
        safe = check("budget", within, "/usage") and safe
        if not safe:
            return report("rejected", stale=stale)
        if stale:
            return report("stale_ledger", stale=stale)
        if judge is None:
            return report("accepted")

        path, condition = judge
        request = canonical_bytes({"objective": spec["objective"], "postcondition": condition,
                                   "excerpt": canonical_bytes(value)[:2048].decode(errors="ignore"),
                                   "evidence": list(evidence.record_hashes)[-8:]}).decode()
        try:
            response = await self.judge(request) if self.judge is not None else JudgeResponse(None, "unavailable")
        except (ConnectionError, TimeoutError):
            response = JudgeResponse(None, "unavailable")
        hashes = {"judge_request_sha256": canonical_hash(request),
                  "judge_response_sha256": canonical_hash(asdict(response))}
        if response.status == "unavailable":
            check("judge_unavailable", False, path)
            return report("infrastructure", **hashes)
        try:
            passed = response.status == "ok" and strict_json_loads(response.content or "") == {"verdict": "pass"}
        except (ValueError, RecursionError):
            passed = False
        check("judge", passed, path, hashes["judge_response_sha256"])
        return report("accepted" if passed else "rejected", **hashes)


def planted_metrics(labels: Mapping[str, bool], reports: Mapping[str, VerifyReport]) -> dict[str, Any]:
    if labels.keys() != reports.keys():
        raise ValueError("planted cases and reports differ")
    good = sorted(key for key, valid in labels.items() if valid)
    bad = sorted(key for key, valid in labels.items() if not valid)
    caught = [key for key in bad if reports[key].verdict in {"rejected", "stale_ledger"}]
    false_rejects = [key for key in good if reports[key].verdict in {"rejected", "stale_ledger"}]
    return {"catch": {"numerator": len(caught), "denominator": len(bad), "ids": caught, "label_ids": bad},
            "false_reject": {"numerator": len(false_rejects), "denominator": len(good),
                             "ids": false_rejects, "label_ids": good},
            "setup_or_infrastructure": sorted(key for key, report in reports.items()
                                              if report.verdict in {"setup_failure", "infrastructure"})}
