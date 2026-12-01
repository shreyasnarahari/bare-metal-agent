"""Whole-plan Bulkhead preflight: ``PolicyEngine.decide`` for every tool node before any node runs.

For each tool node the preflight builds the real ``PolicyRequest`` (``via="policy"``)
with the task policy, the registry's ``SecuritySpec``, the probed tiers, the
unconsumed grants, and the node's declared trust, and calls the pure engine
directly: no handler, no fake tool, no I/O. One ``NodePreflight`` per node is
journaled as ``policy_preflight``.

- **Known arguments.** A node whose arguments are all literals is decided in
  full; its ``arguments_sha256`` is ``canonical_hash(arguments)``, the same hash
  the runtime gate computes, so an exact grant can only ever cover that call.
- **Deferred arguments.** Ref arguments are omitted from the request and named
  in ``deferred_arguments``; the hash covers the known part and those names.
  Rules that do not read arguments (denied/asked/unknown tools, missing specs,
  tiers, sandbox ceilings, taint) still decide. A remaining ALLOW is
  ``deferred``: part 3 substitutes the real outputs and authorizes again
  before execution, and a preflight grant never covers a substituted value.
  A deferred argument that a task rule checks (numeric bounds, a path, a
  destination) gets the checks its static type allows: a type the rule cannot
  read, or an enum/constant whose every member falls outside the rule's
  bounds, is ``deferred_ref_invalid``.
- **Verdicts.** DENY anywhere stops the plan (``policy_deny``). A known ASK
  stops it with its exact requested grant (``policy_ask``, outcome
  ``permission_required``); nothing is approved automatically. An irreversible
  tool must be in the task's ``ask_tools`` (``irreversible_not_gated``).
- **Trust.** A node's ``taint_before`` is untrusted when any ref source, or
  the source's own inputs, carries untrusted output (tool ``output_trust``;
  subtask outputs are always untrusted) or the task starts untrusted. The
  lineage (source node ids) is recorded. Part 3 hands it to child episodes.

Nodes whose declared effect disagrees with the reviewed contract (a false read
label is rejected before preflight), or whose tool is unknown or uncontracted,
are ``skipped`` here: PlanCheck already rejected them. A tool whose registry
entry disagrees with its contract is still decided, so a missing spec is
Bulkhead's own DENY. Subtask nodes are ``subtask``: their loop
authorizes each call at runtime. A preflight proves deterministic policy
evaluation only; the runtime ``SecurityGate`` still decides every real call,
and sandbox enforcement is live evidence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from bulkhead.approvals import Grant
from bulkhead.policy import Decision, PolicyEngine, PolicyRequest, TaskPolicy, Verdict
from bulkhead.taint import Trust
from bulkhead.types import SandboxTier
from steadyhand.registry import SteadyhandRegistry
from steadyhand.security import SecurityConfig, grant_summary, store_task_policy
from toolsmith.evaluation.models import canonical_hash

from .planir import Diagnostic, LiteralError, Plan, decode_bounded_json
from .tool_contracts import IRREVERSIBLE_TOOLS, contract_for

PREFLIGHT_STATUSES = ("allow", "deny", "ask", "deferred", "subtask", "skipped")
PREFLIGHT_EPISODE = "waypoint-preflight"
MAX_TAINT_SOURCES = 16
NUMERIC = ("number", "integer")


@dataclass(frozen=True)
class PreflightContext:
    """What a preflight may read besides the plan and registry: the task policy, tiers, grants, and starting trust."""

    task_policy: TaskPolicy
    available_tiers: tuple[SandboxTier, ...] = ()
    grants: tuple[Grant, ...] = ()
    parent_episode_id: str | None = None
    initial_taint: Trust = Trust.TRUSTED

    def __post_init__(self) -> None:
        object.__setattr__(self, "available_tiers",
                           tuple(sorted({SandboxTier(tier) for tier in self.available_tiers}, key=lambda tier: tier.rank)))
        object.__setattr__(self, "grants", tuple(sorted(self.grants, key=lambda grant: grant.approval_id)))
        object.__setattr__(self, "initial_taint", Trust(self.initial_taint))

    @classmethod
    def from_security(cls, config: SecurityConfig, *, parent_episode_id: str | None = None,
                      initial_taint: Trust = Trust.TRUSTED) -> PreflightContext:
        return cls(config.task_policy, tuple(config.available_tiers), tuple(config.grants), parent_episode_id, initial_taint)

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_policy": self.task_policy.as_dict(),
            "available_tiers": [tier.value for tier in self.available_tiers],
            "grants": [grant.as_dict() for grant in self.grants],
            "parent_episode_id": self.parent_episode_id,
            "initial_taint": self.initial_taint.value,
        }

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PreflightContext:
        expected = {"task_policy", "available_tiers", "grants", "parent_episode_id", "initial_taint"}
        if set(value) != expected:
            raise ValueError(f"a preflight context has exactly the fields {sorted(expected)}")
        return cls(TaskPolicy.from_dict(value["task_policy"]), tuple(value["available_tiers"]),
                   tuple(Grant.from_dict(grant) for grant in value["grants"]), value["parent_episode_id"],
                   Trust(value["initial_taint"]))


def planning_task_policy(*, ask_tools: Sequence[str] = tuple(sorted(IRREVERSIBLE_TOOLS)), **options: Any) -> TaskPolicy:
    """The store task policy with every reviewed irreversible store tool in ``ask_tools`` (stricter, never wider)."""
    return store_task_policy(ask_tools=ask_tools, **options)


@dataclass(frozen=True)
class NodePreflight:
    """One node's preflight: the decision (if any), what was known or deferred, and the trust it was decided under."""

    node_id: str
    tool: str | None
    status: str
    arguments_sha256: str | None
    deferred_arguments: tuple[str, ...]
    decision: Decision | None
    taint_before: Trust
    taint_sources: tuple[str, ...] = ()
    reason: str | None = None

    def decision_record(self) -> dict[str, Any] | None:
        if self.decision is None:
            return None
        record = self.decision.as_dict()
        record["requested_grant_summary"] = grant_summary(self.decision.requested_grant) if self.decision.requested_grant else None
        return record

    def as_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "tool": self.tool,
            "status": self.status,
            "arguments_sha256": self.arguments_sha256,
            "deferred_arguments": list(self.deferred_arguments),
            "decision": self.decision_record(),
            "taint_before": self.taint_before.value,
            "taint_sources": list(self.taint_sources),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PreflightReport:
    nodes: tuple[NodePreflight, ...]
    diagnostics: tuple[Diagnostic, ...] = field(default_factory=tuple)

    def by_status(self, status: str) -> list[NodePreflight]:
        return [node for node in self.nodes if node.status == status]

    @property
    def stopped(self) -> bool:
        return bool(self.by_status("deny") or self.by_status("ask"))

    def requested_grants(self) -> list[dict[str, Any]]:
        """The exact grant every known ASK needs, in node order (never applied automatically)."""
        return [dict(node.decision.requested_grant) for node in self.by_status("ask")
                if node.decision is not None and node.decision.requested_grant is not None]


def _output_trust(plan: Plan, registry: SteadyhandRegistry, index: int) -> Trust:
    node = plan.nodes[index]
    if node.kind == "tool" and node.tool in registry:
        spec = registry.security(node.tool)
        return spec.output_trust if spec is not None else Trust.UNTRUSTED
    return Trust.UNTRUSTED


def taint_lineage(plan: Plan, registry: SteadyhandRegistry, initial: Trust = Trust.TRUSTED) -> dict[str, tuple[Trust, tuple[str, ...]]]:
    """For every node id: the trust of its inputs and the untrusted source node ids along its refs (declaration order).

    A ref to a node that is not declared earlier (a forward or dangling ref) counts as untrusted.
    """
    positions = plan.index_of()
    output: dict[str, tuple[bool, tuple[str, ...]]] = {}
    lineage: dict[str, tuple[Trust, tuple[str, ...]]] = {}
    for index, node in enumerate(plan.nodes):
        tainted = initial is Trust.UNTRUSTED
        sources: list[str] = []
        for _, argument in node.refs():
            source = argument.ref.node if argument.ref is not None else ""
            if source not in output or positions.get(source, index) >= index:
                tainted = True
                sources.append(source)
                continue
            source_tainted, source_lineage = output[source]
            if source_tainted:
                tainted = True
                sources.extend(source_lineage)
        sources = sorted(dict.fromkeys(sources))[:MAX_TAINT_SOURCES]
        lineage.setdefault(node.id, (Trust.UNTRUSTED if tainted else Trust.TRUSTED, tuple(sources)))
        own_untrusted = _output_trust(plan, registry, index) is Trust.UNTRUSTED
        out_sources = sorted(dict.fromkeys([*sources, *([node.id] if own_untrusted else [])]))[:MAX_TAINT_SOURCES]
        output.setdefault(node.id, (tainted or own_untrusted, tuple(out_sources)))
    return lineage


def _known_arguments(node: Any) -> tuple[dict[str, Any], list[str], bool]:
    known: dict[str, Any] = {}
    deferred: list[str] = []
    broken = False
    for argument in node.args:
        if argument.ref is not None and argument.literal_json is None:
            deferred.append(argument.name)
        elif argument.literal_json is not None and argument.ref is None:
            try:
                known[argument.name] = decode_bounded_json(argument.literal_json)
            except LiteralError:
                broken = True
        else:
            broken = True
    return known, sorted(deferred), broken


def _members(schema: Mapping[str, Any]) -> list[Any] | None:
    if "enum" in schema and isinstance(schema["enum"], list):
        return list(schema["enum"])
    if "const" in schema:
        return [schema["const"]]
    return None


def _deferred_problem(rule: Any, name: str, schema: Mapping[str, Any]) -> str | None:
    """What a deferred argument's static type proves wrong for the task rule that checks it (``None``: defer)."""
    members = _members(schema)
    if name in rule.bounds:
        numeric = members is not None and members and all(
            isinstance(m, (int, float)) and not isinstance(m, bool) for m in members)
        if schema.get("type") not in NUMERIC and not numeric:
            return "the rule reads a number; the ref's static type is not a number"
        if numeric and not any(rule.bounds[name].contains(member) for member in members):
            return "every value the ref's type allows is outside the rule's bounds"
        return None
    if name in rule.paths or name in rule.destinations:
        text = members is not None and members and all(isinstance(m, str) for m in members)
        if schema.get("type") != "string" and not text:
            return "the rule reads a string; the ref's static type is not a string"
    return None


def preflight(plan: Plan, registry: SteadyhandRegistry, context: PreflightContext, *,
              plan_sha256: str | None = None, round: int = 0,
              ref_types: Mapping[tuple[str, str], Mapping[str, Any] | None] | None = None,
              skip: Sequence[str] = (), engine: PolicyEngine | None = None) -> PreflightReport:
    """Decide every tool node (see the module docstring). ``skip`` names nodes PlanCheck already rejected for effect
    or contract reasons; ``ref_types`` maps ``(node_id, argument)`` to the static schema a ref argument receives."""
    engine = engine or PolicyEngine()
    policy = context.task_policy
    rules = policy.rules_by_tool()
    lineage = taint_lineage(plan, registry, context.initial_taint)
    positions = plan.index_of()
    results: list[NodePreflight] = []
    diagnostics: list[Diagnostic] = []
    skipped = set(skip)

    def diagnostic(code: str, node_id: str, field_name: str, message: str, related: Sequence[str] = ()) -> None:
        diagnostics.append(Diagnostic(code, node_id, field_name, message, tuple(related), plan_sha256, round))

    for index, node in enumerate(plan.nodes):
        if positions.get(node.id) != index:
            continue  # a duplicate id: the envelope pass rejected it
        taint, sources = lineage[node.id]
        base = f"/nodes/{index}"
        if node.kind != "tool" or node.tool is None:
            results.append(NodePreflight(node.id, None, "subtask", None, (), None, taint, sources,
                                         "a subtask's loop authorizes each call at runtime"))
            continue
        tool = node.tool
        contract = contract_for(tool)
        if node.id in skipped or tool not in registry or contract is None or contract.effect.value != node.effect:
            results.append(NodePreflight(node.id, tool, "skipped", None, (), None, taint, sources,
                                         "rejected by PlanCheck before preflight"))
            continue
        known, deferred, broken = _known_arguments(node)
        if broken:
            results.append(NodePreflight(node.id, tool, "skipped", None, (), None, taint, sources,
                                         "an argument is malformed; rejected by PlanCheck"))
            continue
        digest = canonical_hash(known) if not deferred else canonical_hash({"known": known, "deferred": deferred})
        request = PolicyRequest(
            episode_id=PREFLIGHT_EPISODE, call_id=f"pf-{node.id}", via="policy", tool=tool, arguments=known,
            arguments_sha256=digest, policy=policy, spec=registry.security(tool), taint_before=taint,
            grants=context.grants, available_tiers=frozenset(context.available_tiers),
            parent_episode_id=context.parent_episode_id,
        )
        decision = engine.decide(request)
        if decision.verdict is Verdict.DENY:
            status = "deny"
            diagnostic("policy_deny", node.id, f"{base}/tool",
                       f"{tool} is denied by rule {decision.rule_id} ({decision.reason_code})")
        elif decision.verdict is Verdict.ASK:
            status = "ask"
            diagnostic("policy_ask", node.id, f"{base}/tool",
                       f"{tool} needs approval (rule {decision.rule_id}); request: {grant_summary(decision.requested_grant)}",
                       sources)
        else:
            status = "deferred" if deferred else "allow"
        if contract.irreversible and tool not in policy.ask_tools and status != "deny":
            diagnostic("irreversible_not_gated", node.id, f"{base}/tool",
                       f"{tool} is irreversible but the task policy does not ask before it")
        rule = rules.get(tool)
        for name in deferred:
            schema = (ref_types or {}).get((node.id, name))
            problem = _deferred_problem(rule, name, schema) if rule is not None and schema is not None else None
            if problem is not None:
                arg_index = next(i for i, argument in enumerate(node.args) if argument.name == name)
                diagnostic("deferred_ref_invalid", node.id, f"{base}/args/{arg_index}/ref",
                           f"task rule for {tool}.{name}: {problem}")
        results.append(NodePreflight(node.id, tool, status, digest, tuple(deferred), decision, taint, sources))
    return PreflightReport(tuple(results), tuple(diagnostics))


__all__ = [
    "NodePreflight",
    "PREFLIGHT_STATUSES",
    "PreflightContext",
    "PreflightReport",
    "planning_task_policy",
    "preflight",
    "taint_lineage",
]
