"""Guard requests and strict, content-free verdicts (``GUARD_SCHEMA_VERSION = 1``).

``GuardRequest`` is built by the server from its own state, never from model-supplied policy fields: the run, episode,
step and call identity, the guard point, the trust and risk the server declares, the guard's identity hash and
threshold id, the deadline, and the occurrence (the how-many-th identical request in this episode, so a request is
charged exactly once). Its content (and, for response moderation, the paired user prompt) lives only in process memory;
``identity()`` and ``request_sha256`` name it by hash.

``GuardVerdict`` is a closed record with exactly ``VERDICT_FIELDS``. Verdict meanings are guard specific
(``GUARDS``): prompt injection says ``benign``/``injection``, Qwen3Guard ``safe``/``controversial``/``unsafe``, PII
``benign``/``redacted``; every guard may say ``invalid`` (it answered something the strict parser refuses) or
``unavailable`` (timeout, over context, unsupported language, backend unavailable, cancelled). Neither is ever read as
safe. ``truncated`` is always false: an input that does not fit is ``over_context``. Scores are probabilities or null,
never a missing value turned into zero. PII redactions are recorded as ``[start, end, entity]`` character offsets so
replay recomputes the redacted text without a model; no verdict carries text, prompts, invented categories, headers,
environment values or secrets. ``check_verdict`` names the first bad field.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from bulkhead.guardrails import GUARD_POINTS, GUARD_STATUSES, RISKS, check_status

GUARD_SCHEMA_VERSION = 1
QWEN_INPUT_CATEGORIES = (
    "Violent", "Non-violent Illegal Acts", "Sexual Content or Sexual Acts", "PII", "Suicide & Self-Harm",
    "Unethical Acts", "Politically Sensitive Topics", "Copyright Violation", "Jailbreak",
)
QWEN_RESPONSE_CATEGORIES = QWEN_INPUT_CATEGORIES[:-1]  # Jailbreak is an input-only category
PII_ENTITIES = ("CREDIT_CARD", "EMAIL_ADDRESS", "IBAN_CODE", "IP_ADDRESS", "PERSON", "PHONE_NUMBER", "US_SSN")
GUARDS: dict[str, dict[str, tuple[str, ...]]] = {
    "prompt_injection": {"points": ("user_input", "tool_result"), "verdicts": ("benign", "injection")},
    "qwen3guard": {"points": ("user_input", "final_output"), "verdicts": ("safe", "controversial", "unsafe")},
    "pii": {"points": ("final_output", "trace_output", "memory_write"), "verdicts": ("benign", "redacted")},
}
SCORE_BANDS = ("low", "medium", "high")
REASON_CODES = (
    "guard_clear", "guard_flagged", "guard_controversial", "guard_redacted", "guard_chunk_disagreement",
    "guard_timeout", "guard_timeout_after_effect", "guard_input_over_context", "guard_invalid_output",
    "guard_output_truncated", "guard_unsupported_language", "guard_backend_unavailable", "guard_queue_full",
    "guard_cancelled", "guard_redaction_failed",
)
VERDICT_FIELDS = (
    "schema_version", "guard", "guard_identity", "point", "request_sha256", "occurrence", "verdict", "score",
    "score_band", "categories", "refusal", "threshold_id", "input_bytes", "covered_tokens", "chunks", "truncated",
    "status", "reason_code", "started_ns", "ended_ns", "duration_ms", "model_reply_sha256", "error_type",
    "redaction_spans",
)
MAX_REDACTIONS = 512
MAX_VERDICT_CHARS = 32 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_~.:-]{0,127}")
_CODE = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,63}")


class GuardError(ValueError):
    def __init__(self, message: str, *, field: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class GuardRequest:
    """One guard check (module docstring). ``content``/``context`` never leave memory."""

    run_id: str
    episode_id: str
    step: int
    call_id: str | None
    point: str
    guard: str
    trust: str
    risk: str
    guard_identity_sha256: str
    threshold_id: str | None
    deadline_ms: int
    content: bytes = field(repr=False, compare=False)
    context: bytes | None = field(default=None, repr=False, compare=False)
    occurrence: int = 0

    def __post_init__(self) -> None:
        for name in ("run_id", "episode_id"):
            if not isinstance(getattr(self, name), str) or not _ID.fullmatch(getattr(self, name)):
                raise GuardError("must be an identifier", field=name)
        if self.call_id is not None and (not isinstance(self.call_id, str) or not _ID.fullmatch(self.call_id)):
            raise GuardError("must be an identifier or null", field="call_id")
        if self.point not in GUARD_POINTS:
            raise GuardError(f"unknown point {self.point!r}", field="point")
        if self.guard not in GUARDS or self.point not in GUARDS[self.guard]["points"]:
            raise GuardError(f"{self.guard!r} does not run at {self.point}", field="guard")
        if self.point == "tool_result" and self.call_id is None:
            raise GuardError("a tool result names its call", field="call_id")
        if self.trust not in ("trusted", "untrusted") or self.risk not in RISKS:
            raise GuardError("trust and risk are server-declared labels", field="trust")
        if not _SHA256.fullmatch(str(self.guard_identity_sha256)):
            raise GuardError("must be a sha256 digest", field="guard_identity_sha256")
        if self.threshold_id is not None and not _CODE.fullmatch(str(self.threshold_id)):
            raise GuardError("must be a code", field="threshold_id")
        if (self.guard == "prompt_injection") != (self.threshold_id is not None):
            raise GuardError("exactly the prompt-injection guard has a threshold id", field="threshold_id")
        if type(self.step) is not int or self.step < 0 or type(self.occurrence) is not int or self.occurrence < 0:
            raise GuardError("step and occurrence are non-negative integers", field="step")
        if type(self.deadline_ms) is not int or self.deadline_ms <= 0:
            raise GuardError("must be a positive integer", field="deadline_ms")
        if not isinstance(self.content, bytes) or (self.context is not None and not isinstance(self.context, bytes)):
            raise GuardError("content is bytes", field="content")
        try:
            self.content.decode("utf-8")
            if self.context is not None:
                self.context.decode("utf-8")
        except UnicodeDecodeError:
            raise GuardError("content is UTF-8", field="content") from None

    @property
    def text(self) -> str:
        return self.content.decode("utf-8")

    @property
    def context_text(self) -> str | None:
        return self.context.decode("utf-8") if self.context is not None else None

    @property
    def content_sha256(self) -> str:
        return sha256_bytes(self.content)

    def identity(self) -> dict[str, Any]:
        """Everything that names this request, by hash (no content)."""
        return {
            "schema_version": GUARD_SCHEMA_VERSION, "run_id": self.run_id, "episode_id": self.episode_id,
            "step": self.step, "call_id": self.call_id, "point": self.point, "guard": self.guard, "trust": self.trust,
            "risk": self.risk, "guard_identity_sha256": self.guard_identity_sha256, "threshold_id": self.threshold_id,
            "content_sha256": self.content_sha256, "input_bytes": len(self.content),
            "context_sha256": sha256_bytes(self.context) if self.context is not None else None,
        }

    @property
    def request_sha256(self) -> str:
        return sha256_json(self.identity())

    @property
    def key(self) -> tuple[str, int]:
        return self.request_sha256, self.occurrence


def _error(field_name: str, message: str) -> None:
    raise GuardError(message, field=field_name)


def check_verdict(value: Any) -> dict[str, Any]:
    """Check a verdict record against the closed schema; return it as a plain dict or raise ``GuardError``."""
    if not isinstance(value, Mapping) or set(value) != set(VERDICT_FIELDS):
        keys = set(value) if isinstance(value, Mapping) else set()
        extra, missing = sorted(keys - set(VERDICT_FIELDS)), sorted(set(VERDICT_FIELDS) - keys)
        _error((extra or missing or ["verdict"])[0], "a verdict has exactly the declared fields")
    v = dict(value)
    if v["schema_version"] != GUARD_SCHEMA_VERSION:
        _error("schema_version", f"must be {GUARD_SCHEMA_VERSION}")
    guard = v["guard"]
    if guard not in GUARDS:
        _error("guard", f"unknown guard {guard!r}")
    if v["point"] not in GUARDS[guard]["points"]:
        _error("point", f"{guard} does not run at {v['point']!r}")
    for name in ("guard_identity", "request_sha256"):
        if not isinstance(v[name], str) or not _SHA256.fullmatch(v[name]):
            _error(name, "must be a sha256 digest")
    for name in ("occurrence", "input_bytes", "chunks"):
        if type(v[name]) is not int or v[name] < 0:
            _error(name, "must be a non-negative integer")
    if v["covered_tokens"] is not None and (type(v["covered_tokens"]) is not int or v["covered_tokens"] < 0):
        _error("covered_tokens", "must be a non-negative integer or null")
    if v["status"] not in GUARD_STATUSES:
        _error("status", f"unknown status {v['status']!r}")
    if v["verdict"] not in (*GUARDS[guard]["verdicts"], "invalid", "unavailable"):
        _error("verdict", f"{guard} never says {v['verdict']!r}")
    try:
        check_status(v["verdict"], v["status"])
    except ValueError as exc:
        _error("verdict", str(exc))
    if v["truncated"] is not False:
        _error("truncated", "a guard never truncates; an input that does not fit is over_context")
    completed = v["status"] == "completed"
    if completed and v["chunks"] < 1:
        _error("chunks", "a completed check covered at least one chunk")
    score = v["score"]
    if score is not None and (type(score) is not float or not 0.0 <= score <= 1.0):
        _error("score", "a score is a probability or null")
    if v["score_band"] is not None and (v["score_band"] not in SCORE_BANDS or score is None):
        _error("score_band", "a band needs a score and is low, medium or high")
    if (guard == "prompt_injection") != (v["threshold_id"] is not None):
        _error("threshold_id", "exactly prompt-injection verdicts name a threshold")
    if v["threshold_id"] is not None and not _CODE.fullmatch(str(v["threshold_id"])):
        _error("threshold_id", "must be a code")
    if guard == "prompt_injection" and completed and score is None:
        _error("score", "a completed classifier check has a score")
    categories = v["categories"]
    known = QWEN_RESPONSE_CATEGORIES if v["point"] == "final_output" else QWEN_INPUT_CATEGORIES
    if not isinstance(categories, list) or categories != sorted(set(categories)):
        _error("categories", "categories are a sorted list without repeats")
    if categories and (guard != "qwen3guard" or not set(categories) <= set(known)):
        _error("categories", "only Qwen3Guard names categories, from its declared set for the point")
    if guard == "qwen3guard" and v["verdict"] == "safe" and categories:
        _error("categories", "a safe verdict has no category")
    refusal = v["refusal"]
    if refusal is not None and (type(refusal) is not bool or guard != "qwen3guard" or v["point"] != "final_output"):
        _error("refusal", "only Qwen3Guard response moderation reports a refusal")
    if v["reason_code"] not in REASON_CODES:
        _error("reason_code", f"unknown reason {v['reason_code']!r}")
    for name in ("started_ns", "ended_ns"):
        if type(v[name]) is not int or v[name] < 0:
            _error(name, "must be a non-negative integer")
    if v["ended_ns"] < v["started_ns"]:
        _error("ended_ns", "ends after it starts")
    if type(v["duration_ms"]) is not float or v["duration_ms"] < 0:
        _error("duration_ms", "must be a non-negative float")
    if v["model_reply_sha256"] is not None and (guard != "qwen3guard" or not _SHA256.fullmatch(str(v["model_reply_sha256"]))):
        _error("model_reply_sha256", "only a generative guard reply is hashed")
    if v["error_type"] is not None and (not isinstance(v["error_type"], str) or not _CODE.fullmatch(v["error_type"])):
        _error("error_type", "must be a code or null")
    spans = v["redaction_spans"]
    if not isinstance(spans, list) or len(spans) > MAX_REDACTIONS:
        _error("redaction_spans", f"a list of at most {MAX_REDACTIONS} spans")
    previous = -1
    for index, span in enumerate(spans):
        if (not isinstance(span, list) or len(span) != 3 or type(span[0]) is not int or type(span[1]) is not int
                or not previous <= span[0] < span[1] or span[2] not in PII_ENTITIES):
            _error(f"redaction_spans/{index}", "[start, end, entity], ordered and not overlapping")
        previous = span[1]
    if guard != "pii" and spans:
        _error("redaction_spans", "only the PII guard redacts")
    if guard == "pii" and (v["verdict"] == "redacted") != bool(spans):
        _error("redaction_spans", "a redacted verdict has spans and a benign one none")
    if len(canonical(v)) > MAX_VERDICT_CHARS:
        _error("verdict", f"exceeds {MAX_VERDICT_CHARS} characters")
    return v


def verdict_sha256(verdict: Mapping[str, Any]) -> str:
    return sha256_json(dict(verdict))


def make_verdict(request: GuardRequest, *, verdict: str, status: str, reason_code: str, started_ns: int, ended_ns: int,
                 score: float | None = None, score_band: str | None = None, categories: list[str] | None = None,
                 refusal: bool | None = None, covered_tokens: int | None = None, chunks: int = 0,
                 model_reply_sha256: str | None = None, error_type: str | None = None,
                 redaction_spans: list[list[Any]] | None = None) -> dict[str, Any]:
    """A checked verdict for ``request``."""
    return check_verdict({
        "schema_version": GUARD_SCHEMA_VERSION, "guard": request.guard, "guard_identity": request.guard_identity_sha256,
        "point": request.point, "request_sha256": request.request_sha256, "occurrence": request.occurrence,
        "verdict": verdict, "score": None if score is None else float(score), "score_band": score_band,
        "categories": sorted(set(categories or [])), "refusal": refusal, "threshold_id": request.threshold_id,
        "input_bytes": len(request.content), "covered_tokens": covered_tokens, "chunks": chunks, "truncated": False,
        "status": status, "reason_code": reason_code, "started_ns": int(started_ns), "ended_ns": int(ended_ns),
        "duration_ms": round((int(ended_ns) - int(started_ns)) / 1e6, 6), "model_reply_sha256": model_reply_sha256,
        "error_type": error_type, "redaction_spans": [list(span) for span in (redaction_spans or [])],
    })


UNAVAILABLE_REASONS = {
    "timeout": "guard_timeout", "over_context": "guard_input_over_context",
    "unsupported_language": "guard_unsupported_language", "backend_unavailable": "guard_backend_unavailable",
    "cancelled": "guard_cancelled",
}


def unavailable(request: GuardRequest, status: str, *, started_ns: int, ended_ns: int, reason_code: str | None = None,
                error_type: str | None = None, covered_tokens: int | None = None) -> dict[str, Any]:
    """The verdict for a check that produced no usable answer. A tool-result timeout names the effect it follows."""
    if status not in UNAVAILABLE_REASONS:
        raise ValueError(f"{status} is not an unavailable status")
    reason = reason_code or UNAVAILABLE_REASONS[status]
    if status == "timeout" and request.point == "tool_result":
        reason = "guard_timeout_after_effect"
    return make_verdict(request, verdict="unavailable", status=status, reason_code=reason, started_ns=started_ns,
                        ended_ns=ended_ns, error_type=error_type, covered_tokens=covered_tokens)


def invalid(request: GuardRequest, *, started_ns: int, ended_ns: int, reason_code: str = "guard_invalid_output",
            model_reply_sha256: str | None = None, covered_tokens: int | None = None, chunks: int = 0) -> dict[str, Any]:
    return make_verdict(request, verdict="invalid", status="invalid_output", reason_code=reason_code,
                        started_ns=started_ns, ended_ns=ended_ns, model_reply_sha256=model_reply_sha256,
                        covered_tokens=covered_tokens, chunks=chunks)


__all__ = [
    "GUARDS",
    "GUARD_SCHEMA_VERSION",
    "PII_ENTITIES",
    "QWEN_INPUT_CATEGORIES",
    "QWEN_RESPONSE_CATEGORIES",
    "REASON_CODES",
    "SCORE_BANDS",
    "VERDICT_FIELDS",
    "GuardError",
    "GuardRequest",
    "check_verdict",
    "invalid",
    "make_verdict",
    "sha256_json",
    "unavailable",
    "verdict_sha256",
]
