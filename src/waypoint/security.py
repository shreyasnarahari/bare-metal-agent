"""Runtime re-authorization and dependency trust for executing a committed plan.

**Trust.** A node's *input* trust is untrusted when the run starts untrusted or
any node it consumes by ref produced untrusted output; the untrusted source ids
travel with it (bounded). A node's *output* is untrusted when its inputs were,
when its tool's reviewed ``SecuritySpec.output_trust`` is untrusted (a missing
spec counts as untrusted), when it is a subtask (model-authored output is never
trusted), or when its child episode's own evidence says it ended untrusted.
Only consumed refs propagate trust; a bare ordering dependency carries no data.
A child episode that consumes untrusted inputs starts with
``SecurityConfig.initial_taint = UNTRUSTED``, so Bulkhead still asks at a
sensitive sink; an approval authorizes one call and never makes content trusted.

**Re-authorization.** After substitution, every tool-node instance is decided
again by Bulkhead's pure ``PolicyEngine`` with the complete arguments, the
actual input trust, the task policy, the probed tiers, and the run's grants
(``via="policy"``, no handler, no I/O). ``arguments_sha256`` is the canonical
hash of the complete arguments, the same hash the child episode's gate records
for the call. The decision is compared with the node's preflight: a deferred
preflight, a different verdict, or different arguments is ``changed``. DENY
stops the node before any child episode, fault slot, or handler. ASK stops it
unless the run's declared approval mode can answer through Steadyhand's exact
approval path (the child episode asks, the approver decides that exact request,
and a linked approved episode carries one single-use grant). A preflight grant
never covers a substituted value: it named a different (deferred) request.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from bulkhead.approvals import ApprovalMode, ApprovalRequest
from bulkhead.policy import Decision, PolicyEngine, PolicyRequest, Verdict
from bulkhead.taint import Trust
from steadyhand.registry import SteadyhandRegistry
from steadyhand.security import grant_summary
from toolsmith.evaluation.models import canonical_hash

from .planir import Node
from .preflight import PREFLIGHT_EPISODE, NodePreflight, PreflightContext, PreflightReport
from .refs import ResolvedInstance

RUNTIME_EPISODE = "waypoint-runtime"
MAX_TRUST_SOURCES = 16
VERDICT_STATUS = {Verdict.ALLOW: "allow", Verdict.DENY: "deny", Verdict.ASK: "ask"}


@dataclass(frozen=True)
class NodeTrust:
    """A trust label and the untrusted source node ids that explain it (sorted, bounded)."""

    trust: Trust
    sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "trust", Trust(self.trust))
        object.__setattr__(self, "sources", tuple(sorted(dict.fromkeys(self.sources)))[:MAX_TRUST_SOURCES])
        if self.trust is Trust.TRUSTED and self.sources:
            raise ValueError("a trusted label has no untrusted sources")

    @property
    def untrusted(self) -> bool:
        return self.trust is Trust.UNTRUSTED

    def as_dict(self) -> dict[str, Any]:
        return {"trust": self.trust.value, "sources": list(self.sources)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> NodeTrust:
        return cls(Trust(value["trust"]), tuple(value["sources"]))


TRUSTED = NodeTrust(Trust.TRUSTED)


def consumed_sources(node: Node) -> list[str]:
    """The node ids a node consumes by ref (declaration order, unique)."""
    return list(dict.fromkeys(argument.ref.node for argument in node.args if argument.ref is not None))


def input_trust(node: Node, outputs: Mapping[str, NodeTrust], initial: Trust = Trust.TRUSTED) -> NodeTrust:
    """The trust of a node's inputs: untrusted if the run starts so or any consumed source's output is."""
    untrusted = Trust(initial) is Trust.UNTRUSTED
    sources: list[str] = []
    for source in consumed_sources(node):
        trust = outputs.get(source)
        if trust is None or trust.untrusted:  # an unknown source is never assumed trusted
            untrusted = True
            sources.extend(trust.sources if trust is not None and trust.sources else (source,))
    return NodeTrust(Trust.UNTRUSTED if untrusted else Trust.TRUSTED, tuple(sources) if untrusted else ())


def own_output_trust(node: Node, registry: SteadyhandRegistry) -> Trust:
    if node.kind == "tool" and node.tool is not None and node.tool in registry:
        spec = registry.security(node.tool)
        return spec.output_trust if spec is not None else Trust.UNTRUSTED
    return Trust.UNTRUSTED


def output_trust(node: Node, registry: SteadyhandRegistry, inputs: NodeTrust, *, child_untrusted: bool = False) -> NodeTrust:
    """A node's output trust from its inputs, its reviewed spec (or subtask kind), and its child evidence."""
    own = own_output_trust(node, registry) is Trust.UNTRUSTED or child_untrusted
    if not (inputs.untrusted or own):
        return TRUSTED
    return NodeTrust(Trust.UNTRUSTED, (*inputs.sources, *((node.id,) if own else ())))


def child_ended_untrusted(records: Iterable[Mapping[str, Any]]) -> bool:
    """Whether a child episode journal shows the episode untrusted (an untrusted start or a taint transition)."""
    for record in records:
        if record.get("event") == "episode_started" and (record.get("bulkhead") or {}).get("initial_taint") == "untrusted":
            return True
        if record.get("event") == "taint_transition" and record.get("after") == "untrusted":
            return True
    return False


@dataclass(frozen=True)
class RuntimeDecision:
    """One instance's runtime policy decision (journaled as ``runtime_policy_decision``)."""

    node_id: str
    instance_id: str
    tool: str
    arguments_sha256: str
    decision: Decision
    trust: NodeTrust
    preflight_status: str | None
    preflight_arguments_sha256: str | None

    @property
    def verdict(self) -> Verdict:
        return self.decision.verdict

    @property
    def status(self) -> str:
        return VERDICT_STATUS[self.decision.verdict]

    @property
    def changed(self) -> bool:
        """A deferred preflight, another verdict, or other arguments: this decision is new evidence."""
        return (self.preflight_status in (None, "deferred") or self.preflight_status != self.status
                or self.preflight_arguments_sha256 != self.arguments_sha256)

    @property
    def requested_grant_sha256(self) -> str | None:
        grant = self.decision.requested_grant
        return canonical_hash(dict(grant)) if grant is not None else None

    def record(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id, "instance_id": self.instance_id, "tool": self.tool,
            "arguments_sha256": self.arguments_sha256, "verdict": self.status, "rule_id": self.decision.rule_id,
            "reason_code": self.decision.reason_code, "taint_before": self.trust.trust.value,
            "taint_sources": list(self.trust.sources), "policy_sha256": self.decision.policy_sha256,
            "grant_id": self.decision.grant_id, "requested_grant_sha256": self.requested_grant_sha256,
            "preflight_status": self.preflight_status, "changed": self.changed,
        }

    def summary(self) -> str:
        return f"{self.tool}: {self.status} by {self.decision.rule_id}" + (
            f" ({grant_summary(self.decision.requested_grant)})" if self.decision.requested_grant else "")


def reauthorize(node: Node, instance: ResolvedInstance, *, registry: SteadyhandRegistry, context: PreflightContext,
                trust: NodeTrust, preflight: NodePreflight | None, engine: PolicyEngine | None = None) -> RuntimeDecision:
    """Decide one tool-node instance with its complete arguments and actual input trust (module docstring)."""
    if node.kind != "tool" or node.tool is None:
        raise ValueError("only a tool node is re-authorized as one call; a subtask's loop authorizes each call")
    engine = engine or PolicyEngine()
    tool = node.tool
    request = PolicyRequest(
        episode_id=RUNTIME_EPISODE, call_id=f"rt-{instance.instance_id}", via="policy", tool=tool,
        arguments=instance.call_arguments(), arguments_sha256=instance.arguments_sha256, policy=context.task_policy,
        spec=registry.security(tool) if tool in registry else None, taint_before=trust.trust, grants=context.grants,
        available_tiers=frozenset(context.available_tiers), parent_episode_id=context.parent_episode_id,
    )
    decision = engine.decide(request)
    return RuntimeDecision(node.id, instance.instance_id, tool, instance.arguments_sha256, decision, trust,
                           preflight.status if preflight is not None else None,
                           preflight.arguments_sha256 if preflight is not None else None)


def preflight_by_node(report: PreflightReport | None) -> dict[str, NodePreflight]:
    return {node.node_id: node for node in report.nodes} if report is not None else {}


# Plan-level approvals: a planning that ended permission_required (only policy_ask diagnostics) may execute once the
# run's declared approver answers every known ASK; an ASK over deferred arguments is decided at runtime instead, where
# the concrete request exists. Nothing is ever approved by default.


@dataclass(frozen=True)
class PlanApproval:
    """The approver's answer for one preflight ASK node."""

    node_id: str
    tool: str
    status: str  # approved | declined | deferred_to_runtime
    request_sha256: str | None
    arguments_sha256: str | None

    def as_dict(self) -> dict[str, Any]:
        return {"node_id": self.node_id, "tool": self.tool, "status": self.status,
                "request_sha256": self.request_sha256, "arguments_sha256": self.arguments_sha256}


def preflight_requests(report: PreflightReport) -> list[tuple[NodePreflight, ApprovalRequest | None]]:
    """Each ASK node with its exact approval request (``None`` when its arguments are deferred to runtime)."""
    found = []
    for node in report.by_status("ask"):
        decision = node.decision
        if decision is None or decision.requested_grant is None:
            continue
        if node.deferred_arguments:
            found.append((node, None))
            continue
        found.append((node, ApprovalRequest(
            episode_id=PREFLIGHT_EPISODE, tool_call_id=f"pf-{node.node_id}", tool=node.tool or "",
            arguments_sha256=node.arguments_sha256 or "", policy_sha256=decision.policy_sha256,
            rule_id=decision.rule_id, request_sha256=decision.normalized_request_sha256,
            normalized_grant=dict(decision.requested_grant),
        )))
    return found


def approve_plan(report: PreflightReport, approver: Any) -> tuple[bool, tuple[PlanApproval, ...]]:
    """Ask the declared approver about every known preflight ASK. Returns (all answered yes or deferred, answers)."""
    answers: list[PlanApproval] = []
    deny_all = getattr(approver, "name", None) == ApprovalMode.DENY_ALL.value
    for node, request in preflight_requests(report):
        if request is None:
            status = "declined" if deny_all else "deferred_to_runtime"
            answers.append(PlanApproval(node.node_id, node.tool or "", status, None, node.arguments_sha256))
            continue
        approved = bool(approver.decide(request)) if not deny_all else False
        answers.append(PlanApproval(node.node_id, node.tool or "", "approved" if approved else "declined",
                                    request.request_sha256, request.arguments_sha256))
    return all(answer.status != "declined" for answer in answers) and bool(answers), tuple(answers)


__all__ = [
    "MAX_TRUST_SOURCES",
    "NodeTrust",
    "PlanApproval",
    "RUNTIME_EPISODE",
    "RuntimeDecision",
    "TRUSTED",
    "approve_plan",
    "child_ended_untrusted",
    "consumed_sources",
    "input_trust",
    "output_trust",
    "own_output_trust",
    "preflight_by_node",
    "preflight_requests",
    "reauthorize",
]
