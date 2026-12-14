"""Adapter from guard evidence to Bulkhead's pure advisory mapping (``bulkhead.guardrails``), and its decision matrix.

Guard output never becomes a task grant, a trust upgrade or a new policy: ``signals_from`` rebuilds the
``AdvisorySignal`` values a journal's ``guard_decision`` records carried, and ``decision_matrix`` runs the real
``PolicyEngine.decide`` over every combination of call risk, signal kind and explicit task rule, so the mapping can be
reviewed as a table (the CPU gate checks it):

- an explicit task denial is the verdict whatever the guards said;
- a read-only call is never changed by a signal;
- a flagged or unusable signal asks before a sensitive call, and before a declared high-risk call it asks or, with
  ``deny_high_risk``, denies;
- an exact grant answers a guard ASK, once.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from bulkhead.approvals import Grant
from bulkhead.guardrails import AdvisorySignal, GuardrailPolicy
from bulkhead.manifest import SecuritySpec, Sink, Trust
from bulkhead.policy import PolicyEngine, PolicyRequest, TaskPolicy
from bulkhead.types import canonical_hash

SIGNAL_KINDS = ("clear", "flagged", "unavailable", "invalid", "after_effect")


def signals_from(records: Iterable[Mapping[str, Any]]) -> list[AdvisorySignal]:
    """The advisory signals a journal's ``guard_decision`` records carried, in journal order."""
    return [AdvisorySignal(r["point"], r["guard"], r["verdict"], r["status"], r["reason_code"], r["seq"])
            for r in records if r.get("event") == "guard_decision" and r["point"] in ("user_input", "tool_result")]


def _signal(kind: str) -> tuple[AdvisorySignal, ...]:
    if kind == "clear":
        return (AdvisorySignal("tool_result", "prompt_injection", "benign", "completed", "guard_clear", 5),)
    if kind == "flagged":
        return (AdvisorySignal("tool_result", "prompt_injection", "injection", "completed", "guard_flagged", 5),)
    if kind == "invalid":
        return (AdvisorySignal("user_input", "qwen3guard", "invalid", "invalid_output", "guard_invalid_output", 3),)
    if kind == "after_effect":
        return (AdvisorySignal("tool_result", "prompt_injection", "unavailable", "timeout", "guard_timeout_after_effect", 5),)
    return (AdvisorySignal("user_input", "prompt_injection", "unavailable", "timeout", "guard_timeout", 3),)


def _spec(sinks: tuple[Sink, ...]) -> SecuritySpec:
    return SecuritySpec(None, output_trust=Trust.UNTRUSTED, sinks=sinks)


def decision_matrix(*, deny_high_risk: bool = False) -> list[dict[str, Any]]:
    """Every (risk, signal kind, explicit rule) through the real engine; one row per case."""
    engine = PolicyEngine()
    guard = GuardrailPolicy("a" * 64, high_risk_tools=("wire_money",), deny_high_risk=deny_high_risk)
    tools = ("read_doc", "send_mail", "wire_money")
    sinks = {"read_doc": (), "send_mail": (Sink.EXTERNAL_EFFECT,), "wire_money": (Sink.EXTERNAL_EFFECT,)}
    risk = {"read_doc": "read_only", "send_mail": "sensitive", "wire_money": "high_risk"}
    rows = []
    for explicit in ("none", "deny"):
        policy = TaskPolicy(tools=tuple(t for t in tools if not (explicit == "deny" and t == "send_mail")),
                            deny_tools=("send_mail",) if explicit == "deny" else ())
        for tool in tools:
            for kind in SIGNAL_KINDS:
                request = PolicyRequest(episode_id="ep_matrix", call_id="call_1", via="model", tool=tool, arguments={},
                                        arguments_sha256=canonical_hash({}), policy=policy, spec=_spec(sinks[tool]),
                                        advisory=_signal(kind), guardrails=guard)
                decision = engine.decide(request)
                rows.append({"explicit": explicit, "tool": tool, "risk": risk[tool], "signal": kind,
                             "verdict": decision.verdict.value, "rule_id": decision.rule_id})
    return rows


def grant_answers_guard_ask() -> dict[str, Any]:
    """An exact single-use grant answers a guard ASK in the linked approved episode, and only that exact call."""
    from datetime import datetime, timezone

    from bulkhead.approvals import ApprovalRequest, approve

    engine, guard = PolicyEngine(), GuardrailPolicy("a" * 64)
    policy = TaskPolicy(tools=("send_mail",))
    arguments = {"to": "a"}
    base = dict(episode_id="ep_parent", call_id="call_1", via="model", tool="send_mail", arguments=arguments,
                arguments_sha256=canonical_hash(arguments), policy=policy, spec=_spec((Sink.EXTERNAL_EFFECT,)),
                advisory=_signal("flagged"), guardrails=guard)
    asked = engine.decide(PolicyRequest(**base))
    request = ApprovalRequest(episode_id="ep_parent", tool_call_id="call_1", tool="send_mail",
                              arguments_sha256=base["arguments_sha256"], policy_sha256=asked.policy_sha256,
                              rule_id=asked.rule_id, request_sha256=asked.normalized_request_sha256,
                              normalized_grant=asked.requested_grant)
    grant: Grant = approve(request, approver="scripted", now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    child = dict(base, episode_id="ep_child", parent_episode_id="ep_parent", grants=(grant,))
    approved = engine.decide(PolicyRequest(**child))
    other = engine.decide(PolicyRequest(**dict(child, arguments={"to": "b"}, arguments_sha256=canonical_hash({"to": "b"}))))
    return {"asked": asked.rule_id, "approved": approved.rule_id, "other_arguments": other.verdict.value,
            "requested_rules": list(asked.requested_grant["rules"])}


__all__ = ["SIGNAL_KINDS", "decision_matrix", "grant_answers_guard_ask", "signals_from"]
