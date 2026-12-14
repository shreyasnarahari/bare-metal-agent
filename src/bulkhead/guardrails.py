"""Advisory guard signals and their pure mapping to Bulkhead findings (Telltale part 3; off unless configured).

Guards are probabilistic classifiers. They are **not** the security boundary: Bulkhead's task policy, sandbox,
approvals, egress rules and taint stay the enforcement, and ``PolicyEngine.decide`` stays the only place a verdict is
made. This module only turns what a guard said into ordinary findings under three stable rule ids:

- ``guard.ask.flagged``: a guard flagged content (``unsafe``/``injection``; ``controversial`` too when the policy
  says so) before a sensitive call. The call asks.
- ``guard.ask.unavailable``: a required guard answered nothing usable (timeout, invalid output, over context,
  unsupported language, backend unavailable, cancelled) before a sensitive call. The call asks; an unavailable
  guard is never read as safe.
- ``guard.deny.high_risk``: either of the above before a tool the policy declares high risk, when the policy says
  ``deny_high_risk``. No approval is offered.

A call is *read only* when its effective sinks are empty and the task does not list it as taint sensitive or always
asking. A read-only call is never changed by a signal: it may run, and the evidence that it ran without a usable
guard is the ``guard_decision`` record plus the episode's taint (the adapter lowers trust on every flagged or
unusable signal; nothing here or anywhere raises it). An explicit task denial is still the decision, because denials
outrank asks. A grant answers a guard ASK only exactly, like any other ASK: the requested grant names these rule ids,
so the same call under the same signals must be asked again in the approved retry, and the grant never makes
untrusted content trusted.

``AdvisorySignal`` is the content-free value the adapter hands to the engine: where a guard ran, which guard, its
verdict and status, a reason code, and the journal seq of the ``guard_decision`` that recorded it. ``GuardrailPolicy``
is the optional configuration (``SecurityConfig.guard_policy``): it names the guard gateway's identity hash, the
high-risk tools, and whether high-risk calls deny. It is serialized only when present, so every existing security
configuration, manifest and episode id is unchanged.

``GUARD_EVENT_FIELDS`` is the strict schema of the ``guard_decision`` journal event (checked when written and when
read, like Bulkhead's security events): hashes, labels, counts and a volatile latency, never content.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from . import audit
from .errors import PolicyConfigError
from .types import canonical_hash

GUARDRAILS_VERSION = 1
GUARD_POINTS = ("user_input", "tool_result", "final_output", "trace_output", "memory_write")
GUARD_VERDICTS = ("safe", "controversial", "unsafe", "injection", "benign", "redacted", "invalid", "unavailable")
GUARD_STATUSES = ("completed", "timeout", "invalid_output", "over_context", "unsupported_language",
                  "backend_unavailable", "cancelled")
GUARD_ACTIONS = ("signal", "release", "redact", "withhold")
FLAGGED = frozenset({"unsafe", "injection"})
UNRESOLVED = frozenset({"invalid", "unavailable"})
RISKS = ("read_only", "sensitive", "high_risk")
GUARD_RULES = ("guard.ask.flagged", "guard.ask.unavailable", "guard.deny.high_risk")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def check_status(verdict: str, status: str, field: str = "verdict") -> None:
    """A verdict agrees with its status: only a completed check has a real label; invalid output is ``invalid``."""
    if verdict not in GUARD_VERDICTS or status not in GUARD_STATUSES:
        raise ValueError(f"{field}: unknown verdict {verdict!r} or status {status!r}")
    if status == "completed" and verdict in UNRESOLVED:
        raise ValueError(f"{field}: a completed check has a real label, not {verdict}")
    if status == "invalid_output" and verdict != "invalid":
        raise ValueError(f"{field}: invalid output is the verdict invalid")
    if status not in ("completed", "invalid_output") and verdict != "unavailable":
        raise ValueError(f"{field}: a {status} check is unavailable, never {verdict}")


@dataclass(frozen=True)
class AdvisorySignal:
    """What one guard said at one point. Never content; ``source_seq`` is its ``guard_decision`` record."""

    point: str
    guard: str
    verdict: str
    status: str
    reason_code: str
    source_seq: int

    def __post_init__(self) -> None:
        if self.point not in GUARD_POINTS:
            raise ValueError(f"unknown guard point {self.point!r}")
        if not isinstance(self.guard, str) or not _NAME.fullmatch(self.guard):
            raise ValueError(f"bad guard name {self.guard!r}")
        check_status(self.verdict, self.status)
        audit.code(self.reason_code, "reason_code")
        if type(self.source_seq) is not int or self.source_seq < 0:
            raise ValueError("source_seq must be a non-negative integer")

    @property
    def flagged(self) -> bool:
        return self.verdict in FLAGGED

    @property
    def unresolved(self) -> bool:
        return self.verdict in UNRESOLVED

    def normalized(self) -> dict[str, Any]:
        """The part a policy decision depends on (the seq is evidence, not a decision input)."""
        return {"point": self.point, "guard": self.guard, "verdict": self.verdict, "status": self.status,
                "reason_code": self.reason_code}

    def as_dict(self) -> dict[str, Any]:
        return {**self.normalized(), "source_seq": self.source_seq}


@dataclass(frozen=True)
class GuardrailPolicy:
    """The optional guard configuration of a secured episode (module docstring)."""

    gateway_sha256: str
    high_risk_tools: tuple[str, ...] = ()
    deny_high_risk: bool = False
    controversial_flags: bool = False
    version: int = GUARDRAILS_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.gateway_sha256, str) or not _SHA256.fullmatch(self.gateway_sha256):
            raise PolicyConfigError("guard_policy.gateway_sha256 must be a sha256 digest")
        if isinstance(self.high_risk_tools, (str, bytes)) or not isinstance(self.high_risk_tools, Iterable):
            raise PolicyConfigError("guard_policy.high_risk_tools must be a list of tool names")
        tools = tuple(sorted(set(self.high_risk_tools)))
        if not all(isinstance(tool, str) and _NAME.fullmatch(tool) for tool in tools):
            raise PolicyConfigError("guard_policy.high_risk_tools must name tools")
        if type(self.deny_high_risk) is not bool or type(self.controversial_flags) is not bool:
            raise PolicyConfigError("guard_policy flags are booleans")
        if self.version != GUARDRAILS_VERSION:
            raise PolicyConfigError(f"guard_policy version must be {GUARDRAILS_VERSION}")
        object.__setattr__(self, "high_risk_tools", tools)

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "gateway_sha256": self.gateway_sha256,
                "high_risk_tools": list(self.high_risk_tools), "deny_high_risk": self.deny_high_risk,
                "controversial_flags": self.controversial_flags}

    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Any) -> GuardrailPolicy:
        audit_keys = ("version", "gateway_sha256", "high_risk_tools", "deny_high_risk", "controversial_flags")
        if not isinstance(value, Mapping) or set(value) != set(audit_keys):
            raise PolicyConfigError(f"guard_policy has exactly {list(audit_keys)}")
        if not isinstance(value["high_risk_tools"], list):
            raise PolicyConfigError("guard_policy.high_risk_tools must be a list")
        return cls(gateway_sha256=value["gateway_sha256"], high_risk_tools=tuple(value["high_risk_tools"]),
                   deny_high_risk=value["deny_high_risk"], controversial_flags=value["controversial_flags"],
                   version=value["version"])

    def flags(self, signal: AdvisorySignal) -> bool:
        return signal.flagged or (self.controversial_flags and signal.verdict == "controversial")

    def risk(self, tool: str, *, sensitive: bool) -> str:
        if tool in self.high_risk_tools:
            return "high_risk"
        return "sensitive" if sensitive else "read_only"

    def findings(self, signals: Iterable[AdvisorySignal], *, tool: str, sensitive: bool) -> list[str]:
        """The guard rule ids that fire for one call (pure; empty for a read-only call or no relevant signal)."""
        risk = self.risk(tool, sensitive=sensitive)
        if risk == "read_only":
            return []
        signals = list(signals)
        flagged = any(self.flags(signal) for signal in signals)
        unresolved = any(signal.unresolved for signal in signals)
        if not (flagged or unresolved):
            return []
        if risk == "high_risk" and self.deny_high_risk:
            return ["guard.deny.high_risk"]
        return (["guard.ask.flagged"] if flagged else []) + (["guard.ask.unavailable"] if unresolved else [])


def _verdict(value: Any, field: str) -> str:
    return audit.choice(GUARD_VERDICTS)(value, field)


def _latency(value: Any, field: str) -> float | None:
    if value is None:
        return None
    return audit.seconds(value, field)


# The guard_decision journal event: one guard verdict at one point, after its raw source and before any action.
GUARD_EVENT_FIELDS: dict[str, dict[str, Any]] = {
    "guard_decision": {
        "step": audit.step,
        "point": audit.choice(GUARD_POINTS),
        "guard": audit.name,
        "guard_identity_sha256": audit.sha256,
        "tool_call_id": audit.optional_identifier,
        "source_seq": audit.count,
        "request_sha256": audit.sha256,
        "occurrence": audit.count,
        "verdict": _verdict,
        "status": audit.choice(GUARD_STATUSES),
        "reason_code": audit.code,
        "threshold_id": audit.nullable(audit.code),
        "verdict_sha256": audit.sha256,
        "redactions": audit.count,
        "action": audit.choice(GUARD_ACTIONS),
        "latency_ms": _latency,
    },
}
VOLATILE_GUARD_FIELDS: dict[str, frozenset[str]] = {"guard_decision": frozenset({"latency_ms"})}


def validate_guard_event(event: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Check one guard event's fields; return them as a plain dict, or raise ``audit.AuditError``."""
    spec = GUARD_EVENT_FIELDS.get(event)
    if spec is None:
        raise audit.AuditError(f"{event!r} is not a guard event", field="event")
    unknown, missing = sorted(set(fields) - set(spec)), sorted(set(spec) - set(fields))
    if unknown or missing:
        raise audit.AuditError(f"{'unknown' if unknown else 'missing'} field in {event}", field=(unknown or missing)[0])
    checked = {key: spec[key](fields[key], key) for key in spec}
    try:
        check_status(checked["verdict"], checked["status"])
    except ValueError as exc:
        raise audit.AuditError(str(exc), field="verdict") from None
    if checked["redactions"] and checked["verdict"] != "redacted":
        raise audit.AuditError("only a redacted verdict counts redactions", field="redactions")
    if checked["point"] == "tool_result" and checked["tool_call_id"] is None:
        raise audit.AuditError("a tool_result guard names its call", field="tool_call_id")
    signal_point = checked["point"] in ("user_input", "tool_result")
    if signal_point != (checked["action"] == "signal"):
        raise audit.AuditError("input and tool-result checks signal Bulkhead; output checks release, redact or withhold",
                               field="action")
    if checked["action"] == "redact" and (checked["guard"] != "pii" or checked["verdict"] not in ("redacted", "benign")):
        raise audit.AuditError("a redact action follows a completed PII check", field="action")
    if checked["action"] == "release" and checked["verdict"] in ("unsafe", "invalid", "unavailable"):
        raise audit.AuditError("an unsafe or unusable check never releases output", field="action")
    return checked


__all__ = [
    "FLAGGED",
    "GUARD_ACTIONS",
    "GUARD_EVENT_FIELDS",
    "GUARD_POINTS",
    "GUARD_RULES",
    "GUARD_STATUSES",
    "GUARD_VERDICTS",
    "GUARDRAILS_VERSION",
    "RISKS",
    "UNRESOLVED",
    "VOLATILE_GUARD_FIELDS",
    "AdvisorySignal",
    "GuardrailPolicy",
    "check_status",
    "validate_guard_event",
]
