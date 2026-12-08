"""The agent table: one ``AgentRecord`` per actor, mutated only through the documented transition table.

An ``AgentRecord`` holds exactly ``agent_id``, ``role``, ``parent_id``,
``state``, ``attempt``, ``manifest_sha256``, ``mailbox_id``, ``budget``,
``blocked_on``, and ``terminal_failure``. Payloads, prompts, secrets, and raw
reasoning have no field here and cannot be stored. Every child names one
existing parent; exactly one root has none; a parent must be registered before
its children, so parent links are acyclic at creation.

``blocked_on`` is closed: ``dependency`` (waiting for a message from named
agents), ``mailbox`` (a send blocked on a full recipient lane, naming the
pending message), or ``children`` (a parent whose completion is deferred until
every child acknowledges a terminal state). The wait-for graph is derived from
these records.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .types import (
    FAILURE_CODES,
    MESSAGE_ID,
    ROLE_NAME,
    TERMINAL_STATES,
    ActorState,
    Lane,
    SwitchboardError,
    check_agent_id,
    check_count,
    check_sha256,
    check_transition,
)

BLOCK_KINDS = ("dependency", "mailbox", "children")


@dataclass(frozen=True)
class AgentBudget:
    """Per-agent part 1 limits: handled messages (steps), sent messages, and model calls (0 forbids model calls)."""

    max_steps: int = 100_000
    max_sends: int = 100_000
    max_model_calls: int = 0

    def __post_init__(self) -> None:
        check_count(self.max_steps, "budget/max_steps", minimum=1)
        check_count(self.max_sends, "budget/max_sends")
        check_count(self.max_model_calls, "budget/max_model_calls")

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentBudget:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or not set(value) <= names:
            raise SwitchboardError(f"a budget has only {sorted(names)}", field="budget")
        return cls(**dict(value))


@dataclass(frozen=True)
class BlockedOn:
    """Why a waiting agent cannot run (module docstring)."""

    kind: str
    on: tuple[str, ...]
    message_id: str | None = None
    lane: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in BLOCK_KINDS:
            raise SwitchboardError(f"blocked_on kind must be one of {BLOCK_KINDS}", field="blocked_on/kind")
        object.__setattr__(self, "on", tuple(self.on))
        if not self.on and self.kind != "dependency":
            raise SwitchboardError("a mailbox or children block names at least one agent", field="blocked_on/on")
        for agent in self.on:
            check_agent_id(agent, field="blocked_on/on")
        if self.kind == "mailbox":
            if len(self.on) != 1 or not isinstance(self.message_id, str) or not MESSAGE_ID.fullmatch(self.message_id):
                raise SwitchboardError("a mailbox block names one recipient and the pending message",
                                       field="blocked_on/message_id")
            Lane(self.lane)
        elif self.message_id is not None or self.lane is not None:
            raise SwitchboardError("only a mailbox block names a message and lane", field="blocked_on/message_id")

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "on": list(self.on), "message_id": self.message_id, "lane": self.lane}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> BlockedOn | None:
        if value is None:
            return None
        if not isinstance(value, Mapping) or set(value) != {"kind", "on", "message_id", "lane"}:
            raise SwitchboardError("blocked_on is exactly {kind, on, message_id, lane}", field="blocked_on")
        return cls(value["kind"], tuple(value["on"]), value["message_id"], value["lane"])


@dataclass
class AgentRecord:
    """One actor's table row (module docstring)."""

    agent_id: str
    role: str
    parent_id: str | None
    state: ActorState
    attempt: int
    manifest_sha256: str
    mailbox_id: str
    budget: AgentBudget
    blocked_on: BlockedOn | None = None
    terminal_failure: str | None = None

    @property
    def terminal(self) -> bool:
        return self.state in TERMINAL_STATES

    def as_dict(self) -> dict[str, Any]:
        return {"agent_id": self.agent_id, "role": self.role, "parent_id": self.parent_id, "state": self.state.value,
                "attempt": self.attempt, "manifest_sha256": self.manifest_sha256, "mailbox_id": self.mailbox_id,
                "budget": self.budget.as_dict(),
                "blocked_on": self.blocked_on.as_dict() if self.blocked_on is not None else None,
                "terminal_failure": self.terminal_failure}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentRecord:
        names = {"agent_id", "role", "parent_id", "state", "attempt", "manifest_sha256", "mailbox_id", "budget",
                 "blocked_on", "terminal_failure"}
        if not isinstance(value, Mapping) or set(value) != names:
            raise SwitchboardError(f"an agent record has exactly {sorted(names)}", field="agent")
        return cls(value["agent_id"], value["role"], value["parent_id"], ActorState(value["state"]), value["attempt"],
                   value["manifest_sha256"], value["mailbox_id"], AgentBudget.from_dict(value["budget"]),
                   BlockedOn.from_dict(value["blocked_on"]), value["terminal_failure"])


def agent_manifest_sha256(spec: Mapping[str, Any]) -> str:
    """The per-agent manifest hash (part 1: its role, parent, actor kind/config, and budget)."""
    return canonical_hash(dict(spec))


@dataclass
class AgentTable:
    """Every actor of one team, with strict registration and transitions (module docstring)."""

    records: dict[str, AgentRecord] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)

    def register(self, agent_id: str, *, role: str, parent_id: str | None, manifest_sha256: str,
                 budget: AgentBudget, attempt: int = 0) -> AgentRecord:
        check_agent_id(agent_id)
        if agent_id in self.records:
            raise SwitchboardError(f"agent {agent_id} is already registered", field="agent_id")
        if not isinstance(role, str) or not ROLE_NAME.fullmatch(role):
            raise SwitchboardError("role is a lowercase identifier", field="role")
        if parent_id is None:
            if self.root_id is not None:
                raise SwitchboardError("a team has exactly one root (no parent)", field="parent_id")
        else:
            check_agent_id(parent_id, field="parent_id")
            if parent_id not in self.records:
                raise SwitchboardError(f"parent {parent_id} is not registered (parents precede children)",
                                       field="parent_id")
            if self.records[parent_id].terminal:
                raise SwitchboardError(f"parent {parent_id} is terminal", field="parent_id")
        check_sha256(manifest_sha256, "manifest_sha256")
        check_count(attempt, "attempt")
        record = AgentRecord(agent_id, role, parent_id, ActorState.CREATED, attempt, manifest_sha256,
                             f"mbx_{agent_id}", budget)
        self.records[agent_id] = record
        self.order.append(agent_id)
        return record

    @property
    def root_id(self) -> str | None:
        return next((agent for agent in self.order if self.records[agent].parent_id is None), None)

    def __contains__(self, agent_id: object) -> bool:
        return agent_id in self.records

    def __iter__(self) -> Iterator[AgentRecord]:
        return (self.records[agent] for agent in self.order)

    def __len__(self) -> int:
        return len(self.order)

    def get(self, agent_id: str) -> AgentRecord:
        try:
            return self.records[agent_id]
        except KeyError:
            raise SwitchboardError(f"unknown agent {agent_id!r}", field="agent_id") from None

    def children(self, agent_id: str) -> list[str]:
        return [agent for agent in self.order if self.records[agent].parent_id == agent_id]

    def nonterminal_children(self, agent_id: str) -> list[str]:
        return [agent for agent in self.children(agent_id) if not self.records[agent].terminal]

    def nonterminal(self) -> list[str]:
        return [agent for agent in self.order if not self.records[agent].terminal]

    def transition(self, agent_id: str, target: ActorState | str, *, blocked_on: BlockedOn | None = None,
                   terminal_failure: str | None = None) -> tuple[ActorState, ActorState]:
        """Move one agent along the transition table; ``blocked_on`` only while waiting, a failure code only when
        failed (or a cancellation reason when cancelled)."""
        record = self.get(agent_id)
        target = check_transition(record.state, target)
        if blocked_on is not None and target is not ActorState.WAITING:
            raise SwitchboardError("only a waiting agent is blocked", field="blocked_on")
        if terminal_failure is not None:
            if target not in (ActorState.FAILED, ActorState.CANCELLED):
                raise SwitchboardError("only a failed or cancelled agent has a terminal failure code",
                                       field="terminal_failure")
            if terminal_failure not in FAILURE_CODES:
                raise SwitchboardError(f"unknown failure code {terminal_failure!r}", field="terminal_failure")
        elif target is ActorState.FAILED:
            raise SwitchboardError("a failed agent names its failure code", field="terminal_failure")
        previous = record.state
        record.state = target
        record.blocked_on = blocked_on
        record.terminal_failure = terminal_failure
        return previous, target

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self:
            counts[record.state.value] = counts.get(record.state.value, 0) + 1
        return dict(sorted(counts.items()))

    def snapshot(self) -> list[dict[str, Any]]:
        return [self.records[agent].as_dict() for agent in self.order]

    @classmethod
    def restore(cls, rows: Sequence[Mapping[str, Any]]) -> AgentTable:
        table = cls()
        for row in rows:
            record = AgentRecord.from_dict(row)
            if record.agent_id in table.records:
                raise SwitchboardError(f"agent {record.agent_id} appears twice", field="agents")
            if record.parent_id is not None and record.parent_id not in table.records:
                raise SwitchboardError(f"parent {record.parent_id} precedes its children", field="agents")
            table.records[record.agent_id] = record
            table.order.append(record.agent_id)
        return table


__all__ = [
    "AgentBudget",
    "AgentRecord",
    "AgentTable",
    "BLOCK_KINDS",
    "BlockedOn",
    "agent_manifest_sha256",
]
