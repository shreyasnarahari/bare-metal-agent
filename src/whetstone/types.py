"""Whetstone value types: evidence classes, stable outcomes and reason codes, model/artifact identities, outcome records.

**Evidence.** ``EvidenceClass`` has exactly Plumbline's two values: ``cpu_control`` (CPU gates, scripted and
reference stand-ins, fake envelopes) and ``live`` (a real model on real hardware). Copying a CPU record anywhere
never makes it live evidence.

**Outcomes.** ``Outcome`` is the closed set of stable statuses every part records. Only ``passed``, ``failed``, and
``setup_failure`` are agent outcomes and enter an agent denominator; every other status stays listed with its reason
and never counts as an agent failure (``agent_denominator``). ``unknown_effects`` is never retried; infrastructure
retries are bounded by the runner and an exhausted unit is ``infrastructure_retries_exhausted``.

**Reason codes.** A reason code is ``<outcome>[:<detail>...]`` (for example ``unsupported:identity_mismatch`` or
``quarantined:unmapped_family``): lowercase, bounded, value-free. ``OutcomeRecord`` names the run and unit, the
stable reason, the source hashes, and the exact field or first failed check; its free-text detail is bounded, has
known secret values redacted, and refuses secret-like strings, authorization headers, and environment dumps.

**Identities.** ``ModelIdentity`` pins one model's role, profile, Hugging Face source (repository, revision, config
hash), tokenizer and canonical template hashes, wire protocol, serving GGUF (repository, revision, file, bytes,
SHA-256, quantization), and training quantization. ``ArtifactIdentity`` names one servable artifact: a base GGUF in
part 1, adapters and merged/converted artifacts in later parts. NF4 training and Q4_K_M serving are different
arithmetic paths and never share an identity. Aliases such as ``small``, ``base``, or ``qwen`` are refused.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from toolsmith.evaluation.models import canonical_hash

WHETSTONE_MANIFEST_VERSION = 1
HOLDOUT_VERSION = 1
GATE_VERSION = 1
LOCK_VERSION = 1
OUTCOME_RECORD_VERSION = 1
MAX_DETAIL_CHARS = 240
REDACTED = "[redacted]"

_HASH = re.compile(r"[0-9a-f]{64}")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_NAME = re.compile(r"[a-z0-9][a-z0-9_.-]{0,63}")
_REASON = re.compile(r"[a-z][a-z0-9_]*(:[a-z0-9_][a-z0-9_.+\-/]*){0,4}")
_ALIASES = frozenset({"small", "base", "big", "large", "qwen", "student", "teacher", "default", "latest", "main"})
_FORBIDDEN_DETAIL = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(api[_-]?key|password|passwd|secret|token)\s*[=:]\s*\S{6,}"),
    re.compile(r"(?i)\bauthorization\s*[:=]"),
    re.compile(r"(?i)\bbearer\s+\S+"),
    re.compile(r"(?m)^[A-Z][A-Z0-9_]{2,}=\S*\s*\n[A-Z][A-Z0-9_]{2,}="),  # an environment dump
)


class EvidenceClass(str, Enum):
    """Where evidence came from (Plumbline's exact values). CPU controls never become live evidence."""

    CPU_CONTROL = "cpu_control"
    LIVE = "live"


class Outcome(str, Enum):
    """The closed set of stable statuses (module docstring)."""

    PASSED = "passed"
    FAILED = "failed"
    SETUP_FAILURE = "setup_failure"
    UNSUPPORTED = "unsupported"
    INELIGIBLE = "ineligible"
    DID_NOT_FIT = "did_not_fit"
    NOT_RUN = "not_run"
    INSUFFICIENT_DATA = "insufficient_data"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    TEMPLATE_MISMATCH = "template_mismatch"
    CONTAMINATED = "contaminated"
    OVER_CONTEXT = "over_context"
    MASK_MAPPING_UNAVAILABLE = "mask_mapping_unavailable"
    MASKED_EMPTY = "masked_empty"
    UNSAFE_PACKING = "unsafe_packing"
    INFRASTRUCTURE = "infrastructure"
    INFRASTRUCTURE_RETRIES_EXHAUSTED = "infrastructure_retries_exhausted"
    UNKNOWN_EFFECTS = "unknown_effects"


AGENT_OUTCOMES = frozenset({Outcome.PASSED.value, Outcome.FAILED.value, Outcome.SETUP_FAILURE.value})
INFRASTRUCTURE_OUTCOMES = frozenset({Outcome.INFRASTRUCTURE.value, Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value,
                                     Outcome.UNKNOWN_EFFECTS.value})
DATA_OUTCOMES = frozenset({Outcome.TEMPLATE_MISMATCH.value, Outcome.CONTAMINATED.value, Outcome.OVER_CONTEXT.value,
                           Outcome.MASK_MAPPING_UNAVAILABLE.value, Outcome.MASKED_EMPTY.value,
                           Outcome.UNSAFE_PACKING.value})
EXCLUDED_OUTCOMES = frozenset(item.value for item in Outcome) - AGENT_OUTCOMES
# Reason prefixes that are not outcomes but are stable labels used by the holdout and data contracts.
LABEL_PREFIXES = frozenset({"quarantined", "requires_review", "evaluation_episode", "eligible"})


class WhetstoneError(RuntimeError):
    """A Whetstone contract was broken."""


class ConfigurationError(ValueError):
    """A declared configuration is impossible (for example thinking on the non-thinking student)."""


class IdentityMismatch(WhetstoneError):
    """A recorded or pinned identity differs from the current one at ``field``: ``unsupported:identity_mismatch``.

    Never permission to take ``main`` or substitute another repository; a new identity needs a new run id."""

    reason_code = "unsupported:identity_mismatch"

    def __init__(self, field: str, recorded: Any, current: Any, *, reason_code: str | None = None) -> None:
        self.field = field
        self.recorded = recorded
        self.current = current
        if reason_code is not None:
            self.reason_code = check_reason_code(reason_code)
        super().__init__(f"{self.reason_code}: field {field!r} is pinned as {_short(recorded)!r} but this run has "
                         f"{_short(current)!r}")


class TemplateMismatch(IdentityMismatch):
    """The canonical chat template differs from its pin (``template_mismatch``)."""

    reason_code = "template_mismatch"


def _short(value: Any) -> Any:
    text = repr(value)
    return value if len(text) <= 96 else text[:93] + "..."


def check_hash(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HASH.fullmatch(value):
        raise ValueError(f"{name} must be a lowercase hex SHA-256")
    return value


def check_run_id(run_id: Any) -> str:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id must be short and filename-safe ([A-Za-z0-9][A-Za-z0-9_.-]{0,95})")
    return run_id


def check_name(value: Any, name: str) -> str:
    """An explicit identity name: lowercase, filename-safe, and never a mutable alias such as ``base`` or ``qwen``."""
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(f"{name} must be lowercase and filename-safe ([a-z0-9][a-z0-9_.-]{{0,63}})")
    if value in _ALIASES:
        raise ValueError(f"{name} {value!r} is an alias whose meaning can change; use an explicit identity")
    return value


def check_reason_code(code: Any) -> str:
    """A stable, value-free reason code whose first segment is an ``Outcome`` or a declared label prefix."""
    if not isinstance(code, str) or len(code) > 120 or not _REASON.fullmatch(code):
        raise ValueError("a reason code is <outcome>[:<detail>] in lowercase, at most 120 characters")
    head = code.split(":", 1)[0]
    if head not in {item.value for item in Outcome} and head not in LABEL_PREFIXES:
        raise ValueError(f"reason code {code!r} does not start with an outcome or a declared label")
    return code


def agent_denominator(statuses: Iterable[str]) -> dict[str, Any]:
    """Raw counts: agent outcomes form the denominator; every other status is listed, never counted as a failure."""
    counts: dict[str, int] = {}
    for status in statuses:
        Outcome(status)
        counts[status] = counts.get(status, 0) + 1
    agent = sum(counts.get(status, 0) for status in AGENT_OUTCOMES)
    return {"passed": counts.get(Outcome.PASSED.value, 0), "agent_denominator": agent,
            "excluded": {status: count for status, count in sorted(counts.items()) if status in EXCLUDED_OUTCOMES},
            "statuses": dict(sorted(counts.items()))}


def redact(text: Any, secrets: Sequence[str] = ()) -> str:
    """Bounded text with every known secret value replaced (longest first)."""
    value = str(text)
    for secret in sorted((item for item in secrets if item), key=len, reverse=True):
        value = value.replace(secret, REDACTED)
    return value[:MAX_DETAIL_CHARS]


def forbidden_detail(text: str) -> list[str]:
    """The forbidden patterns ``text`` matches (pattern text only, never the match)."""
    return [pattern.pattern for pattern in _FORBIDDEN_DETAIL if pattern.search(text)]


def m0_run_id(cohort: str, gpu: str, shape: str, affinity: str) -> str:
    """``ws1-m0-<cohort>-<gpu>-<shape>`` (``-wc`` for work-conserving): one run id per cohort, GPU, shape, policy."""
    if affinity not in ("pinned", "work_conserving"):
        raise ValueError("affinity is pinned or work_conserving; the policies are never mixed in one run")
    if shape not in ("wide", "tall"):
        raise ValueError("shape is wide or tall")
    return check_run_id(f"ws1-m0-{check_name(cohort, 'cohort')}-{check_name(gpu, 'gpu')}-{shape}"
                        + ("" if affinity == "pinned" else "-wc"))


@dataclass(frozen=True)
class ModelIdentity:
    """One model's complete identity (module docstring)."""

    role: str
    profile: str
    model: str
    hf_repo: str
    hf_revision: str
    config_sha256: str
    tokenizer_repo: str
    tokenizer_revision: str
    tokenizer_sha256: str
    template_sha256: str
    protocol: str
    gguf_repo: str | None
    gguf_revision: str | None
    gguf_file: str | None
    gguf_bytes: int | None
    gguf_sha256: str | None
    serving_quantization: str | None
    training_quantization: str | None = None

    def __post_init__(self) -> None:
        if self.role not in ("student", "teacher", "alternate"):
            raise ValueError("role is student, teacher, or alternate")
        check_name(self.profile, "profile")
        for name in ("hf_revision", "tokenizer_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(self, name) or ""):
                raise ValueError(f"{name} is a full 40-character commit, never a branch")
        for name in ("config_sha256", "tokenizer_sha256", "template_sha256"):
            check_hash(getattr(self, name), name)
        serving = (self.gguf_repo, self.gguf_revision, self.gguf_file, self.gguf_bytes, self.gguf_sha256,
                   self.serving_quantization)
        if any(item is not None for item in serving):
            if any(item is None for item in serving):
                raise ValueError("a serving GGUF pins repository, revision, file, bytes, SHA-256, and quantization")
            if not re.fullmatch(r"[0-9a-f]{40}", self.gguf_revision or ""):
                raise ValueError("gguf_revision is a full 40-character commit, never a branch")
            check_hash(self.gguf_sha256, "gguf_sha256")
            if not isinstance(self.gguf_bytes, int) or isinstance(self.gguf_bytes, bool) or self.gguf_bytes <= 0:
                raise ValueError("gguf_bytes is a positive integer")
        if self.training_quantization is not None and self.training_quantization == self.serving_quantization:
            raise ValueError("training and serving quantizations are different arithmetic paths; name them apart")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelIdentity:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) != names:
            raise ValueError(f"a model identity has exactly {sorted(names)}")
        return cls(**dict(value))


class ArtifactKind(str, Enum):
    """Servable artifact kinds; part 1 serves only ``base_gguf``."""

    BASE_GGUF = "base_gguf"
    PEFT_ADAPTER = "peft_adapter"
    GGUF_LORA = "gguf_lora"
    MERGED_GGUF = "merged_gguf"
    VLLM_PEFT = "vllm_peft"


@dataclass(frozen=True)
class ArtifactIdentity:
    """One servable artifact: a base GGUF (no adapter) or a later adapter/merged/converted artifact."""

    artifact_id: str
    kind: str
    model_sha256: str
    serving_quantization: str
    adapter_id: str | None = None
    adapter_sha256: str | None = None

    def __post_init__(self) -> None:
        kind = ArtifactKind(self.kind)
        object.__setattr__(self, "kind", kind.value)
        if not isinstance(self.artifact_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_.:-]{0,127}", self.artifact_id):
            raise ValueError("artifact_id is lowercase and filename-safe")
        check_hash(self.model_sha256, "model_sha256")
        if kind is ArtifactKind.BASE_GGUF:
            if self.adapter_id is not None or self.adapter_sha256 is not None:
                raise ValueError("a base GGUF artifact carries no adapter")
        else:
            if not self.adapter_id:
                raise ValueError(f"a {kind.value} artifact names its adapter id")
            check_hash(self.adapter_sha256, "adapter_sha256")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


@dataclass(frozen=True)
class OutcomeRecord:
    """One unit's stable outcome with its evidence pointers (module docstring)."""

    run_id: str
    unit_id: str
    status: str
    reason_code: str | None
    source_hashes: Mapping[str, str] = field(default_factory=dict)
    field: str | None = None
    check: str | None = None
    detail: str | None = None
    version: int = OUTCOME_RECORD_VERSION

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        if not isinstance(self.unit_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,159}", self.unit_id):
            raise ValueError("unit_id is short and filename-safe")
        status = Outcome(self.status).value
        object.__setattr__(self, "status", status)
        if status not in (Outcome.PASSED.value, Outcome.FAILED.value) and self.reason_code is None:
            raise ValueError(f"status {status!r} needs a stable reason code")
        if self.reason_code is not None:
            check_reason_code(self.reason_code)
            if self.reason_code.split(":", 1)[0] != status:
                raise ValueError("the reason code starts with its own status")
        hashes = {str(name): check_hash(value, f"source_hashes.{name}") for name, value in dict(self.source_hashes).items()}
        object.__setattr__(self, "source_hashes", dict(sorted(hashes.items())))
        for name in ("field", "check", "detail"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str) or len(value) > MAX_DETAIL_CHARS:
                raise ValueError(f"{name} is a string of at most {MAX_DETAIL_CHARS} characters")
            if forbidden_detail(value):
                raise ValueError(f"{name} looks like a secret, an authorization header, or an environment dump")

    @classmethod
    def build(cls, run_id: str, unit_id: str, status: str, reason_code: str | None, *, secrets: Sequence[str] = (),
              detail: Any = None, **fields: Any) -> OutcomeRecord:
        """A record whose detail has every known secret redacted and is bounded before validation."""
        return cls(run_id, unit_id, status, reason_code, detail=redact(detail, secrets) if detail is not None else None,
                   **fields)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["source_hashes"] = dict(self.source_hashes)
        return value

    @property
    def record_sha256(self) -> str:
        return canonical_hash(self.as_dict())


__all__ = [
    "AGENT_OUTCOMES",
    "ArtifactIdentity",
    "ArtifactKind",
    "ConfigurationError",
    "DATA_OUTCOMES",
    "EXCLUDED_OUTCOMES",
    "EvidenceClass",
    "GATE_VERSION",
    "HOLDOUT_VERSION",
    "INFRASTRUCTURE_OUTCOMES",
    "IdentityMismatch",
    "LOCK_VERSION",
    "ModelIdentity",
    "OUTCOME_RECORD_VERSION",
    "Outcome",
    "OutcomeRecord",
    "REDACTED",
    "TemplateMismatch",
    "WHETSTONE_MANIFEST_VERSION",
    "WhetstoneError",
    "agent_denominator",
    "check_hash",
    "check_name",
    "check_reason_code",
    "check_run_id",
    "forbidden_detail",
    "m0_run_id",
    "redact",
]
