"""Reviewed Waypoint tool contracts: each tool's plan effect, resource key, irreversible checks, and rate limits.

A planner declares every node's ``effect`` and ``resource``, but the model
cannot classify a tool. ``TOOL_CONTRACTS`` is the reviewed table PlanCheck
compares each declaration with:

- **effect** is ``read``, ``write``, or ``irreversible``. Steadyhand's
  authoritative ``Effect`` has no irreversible member, so this table adds the
  reviewed judgement: a refund moves money and a cancelled order cannot be
  un-cancelled, so ``issue_refund`` and ``cancel_order`` are irreversible.
  Tickets, notes, and status changes can be corrected later; exec tools only
  write their disposable workspace's ``out/``. A read must be a Steadyhand
  ``READ`` with no Bulkhead sink; anything else is a write.
- **resource** is the canonical lock key ``<kind>:<key>``. The key is the
  string value of ``resource_arg`` (``*`` while it comes from a ref) or the
  fixed ``resource_key``. Part 3 locks the key computed from the real
  arguments, never the model's label.
- **check_tools** are the read tools whose postconditions can justify an
  irreversible node (for example ``list_payments`` before a refund).
- **max_calls_per_s** and **max_concurrency** are the reviewed rate limits part
  3's scheduler applies (``None`` means unlimited: the store is in-process).

``contract_problems`` checks one contract against the registry's
``ToolPolicy`` and ``SecuritySpec`` so a table edit cannot mislabel a write as
a read. The table's hash joins the Waypoint run identity.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from steadyhand.policy import Effect
from steadyhand.registry import SteadyhandRegistry
from toolsmith.evaluation.models import canonical_hash

CONTRACTS_VERSION = 1
REF_KEY = "*"


class PlanEffect(str, Enum):
    READ = "read"
    WRITE = "write"
    IRREVERSIBLE = "irreversible"


WRITE_EFFECTS = frozenset({Effect.IDEMPOTENT_WRITE, Effect.NON_IDEMPOTENT_WRITE, Effect.EXEC})


@dataclass(frozen=True)
class WaypointToolContract:
    tool: str
    effect: PlanEffect
    resource_kind: str | None
    resource_arg: str | None = None
    resource_key: str | None = None
    check_tools: tuple[str, ...] = ()
    max_calls_per_s: float | None = None
    max_concurrency: int | None = None
    rationale: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "effect", PlanEffect(self.effect))
        object.__setattr__(self, "check_tools", tuple(self.check_tools))
        if self.resource_kind is None and (self.resource_arg or self.resource_key):
            raise ValueError(f"{self.tool}: a resource argument or key needs a resource kind")
        if self.resource_arg is not None and self.resource_key is not None:
            raise ValueError(f"{self.tool}: a resource is keyed by an argument or a fixed key, not both")

    @property
    def irreversible(self) -> bool:
        return self.effect is PlanEffect.IRREVERSIBLE

    def expected_resource(self, arguments: Mapping[str, Any]) -> str | None:
        """The canonical label for these arguments: a literal string value, ``*`` for a ref, ``None`` if unknowable.

        ``arguments`` maps names to decoded literal values, or to ``REF_KEY`` for an argument that comes from a ref.
        """
        if self.resource_kind is None:
            return None
        if self.resource_key is not None:
            return f"{self.resource_kind}:{self.resource_key}"
        if self.resource_arg is None or self.resource_arg not in arguments:
            return None
        value = arguments[self.resource_arg]
        if value is REF_KEY:
            return f"{self.resource_kind}:{REF_KEY}"
        if isinstance(value, str) and value:
            return f"{self.resource_kind}:{value}"
        return None

    def as_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "effect": self.effect.value,
            "resource_kind": self.resource_kind,
            "resource_arg": self.resource_arg,
            "resource_key": self.resource_key,
            "check_tools": list(self.check_tools),
            "max_calls_per_s": self.max_calls_per_s,
            "max_concurrency": self.max_concurrency,
            "rationale": self.rationale,
        }


_READ = "In-process read of the mock store; no sink, no lock needed."
TOOL_CONTRACTS: dict[str, WaypointToolContract] = {
    contract.tool: contract
    for contract in (
        WaypointToolContract("get_order", PlanEffect.READ, "order", "order_id", rationale=_READ),
        WaypointToolContract("get_customer", PlanEffect.READ, "customer", "customer_id", rationale=_READ),
        WaypointToolContract("list_payments", PlanEffect.READ, "order", "order_id", rationale=_READ),
        WaypointToolContract("get_ticket", PlanEffect.READ, "ticket", "ticket_id", rationale=_READ),
        WaypointToolContract("search_orders", PlanEffect.READ, "customer", "customer_id", rationale=_READ),
        WaypointToolContract(
            "issue_refund", PlanEffect.IRREVERSIBLE, "order", "order_id", check_tools=("get_order", "list_payments"),
            rationale="Every call moves money to the customer; nothing in the store can take it back.",
        ),
        WaypointToolContract(
            "create_ticket", PlanEffect.WRITE, "customer", "customer_id",
            rationale="Opens a new ticket for the customer; a wrong ticket can be closed later.",
        ),
        WaypointToolContract(
            "add_order_note", PlanEffect.WRITE, "order", "order_id",
            rationale="Appends an internal note; correctable by a later note.",
        ),
        WaypointToolContract(
            "set_ticket_status", PlanEffect.WRITE, "ticket", "ticket_id",
            rationale="Idempotent status change; the status can be set back.",
        ),
        WaypointToolContract(
            "cancel_order", PlanEffect.IRREVERSIBLE, "order", "order_id", check_tools=("get_order",),
            rationale="A cancelled order cannot be reinstated through any tool.",
        ),
        WaypointToolContract(
            "run_python", PlanEffect.WRITE, "workspace", resource_key="out", max_concurrency=1,
            rationale="Runs in the disposable sandbox; writes only $WORKSPACE/out, one program at a time.",
        ),
        WaypointToolContract(
            "run_shell", PlanEffect.WRITE, "workspace", resource_key="out", max_concurrency=1,
            rationale="Runs in the disposable sandbox; writes only $WORKSPACE/out, one program at a time.",
        ),
    )
}
IRREVERSIBLE_TOOLS = frozenset(name for name, contract in TOOL_CONTRACTS.items() if contract.irreversible)
RESOURCE_KINDS = frozenset(contract.resource_kind for contract in TOOL_CONTRACTS.values() if contract.resource_kind)


def contract_for(tool: str | None) -> WaypointToolContract | None:
    return TOOL_CONTRACTS.get(tool) if tool is not None else None


def contracts_identity(tools: Iterable[str] | None = None) -> dict[str, Any]:
    names = sorted(TOOL_CONTRACTS if tools is None else set(tools) & set(TOOL_CONTRACTS))
    return {"version": CONTRACTS_VERSION, "contracts": [TOOL_CONTRACTS[name].as_dict() for name in names]}


def contracts_sha256(tools: Iterable[str] | None = None) -> str:
    return canonical_hash(contracts_identity(tools))


def contract_problems(contract: WaypointToolContract, registry: SteadyhandRegistry) -> list[str]:
    """Where the reviewed contract disagrees with the registry's policy, schema, or Bulkhead spec."""
    tool = contract.tool
    if tool not in registry:
        return [f"{tool} is not registered"]
    problems = []
    policy, spec = registry.policy(tool), registry.security(tool)
    if spec is None:
        problems.append(f"{tool} has no Bulkhead security spec")
    if contract.effect is PlanEffect.READ:
        if policy.effect is not Effect.READ:
            problems.append(f"{tool} is reviewed as a read but its policy effect is {policy.effect.value}")
        if spec is not None and spec.sinks:
            problems.append(f"{tool} is reviewed as a read but declares sinks {[sink.value for sink in spec.sinks]}")
    else:
        if policy.effect not in WRITE_EFFECTS:
            problems.append(f"{tool} is reviewed as {contract.effect.value} but its policy effect is {policy.effect.value}")
        if contract.resource_kind is None:
            problems.append(f"{tool} writes without a reviewed resource kind")
    if contract.irreversible:
        if policy.effect is Effect.EXEC:
            problems.append(f"{tool} is exec; irreversible effects must be explicit store tools")
        if not contract.check_tools:
            problems.append(f"{tool} is irreversible without reviewed check tools")
        for check in contract.check_tools:
            if check not in registry or registry.policy(check).effect is not Effect.READ:
                problems.append(f"{tool}: check tool {check} is not a registered read")
    if contract.resource_arg is not None:
        parameters = registry.get(tool).parameters
        prop = parameters.get("properties", {}).get(contract.resource_arg, {})
        if prop.get("type") != "string" or contract.resource_arg not in parameters.get("required", ()):
            problems.append(f"{tool}: resource argument {contract.resource_arg} is not a required string")
    return problems


def check_contracts(registry: SteadyhandRegistry) -> dict[str, list[str]]:
    """Problems for every registered tool (a missing contract is a problem too); empty lists when consistent."""
    report = {}
    for tool in registry.names():
        contract = TOOL_CONTRACTS.get(tool)
        report[tool] = [f"{tool} has no reviewed Waypoint contract"] if contract is None else contract_problems(contract, registry)
    return report


__all__ = [
    "CONTRACTS_VERSION",
    "IRREVERSIBLE_TOOLS",
    "PlanEffect",
    "REF_KEY",
    "RESOURCE_KINDS",
    "TOOL_CONTRACTS",
    "WaypointToolContract",
    "check_contracts",
    "contract_for",
    "contract_problems",
    "contracts_identity",
    "contracts_sha256",
]
