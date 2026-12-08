"""The wait-for graph and its deterministic cycle witness.

Edges come only from *waiting* agents, read from their closed ``blocked_on``
records: ``dependency`` (waiting for a message from named agents),
``mailbox`` (a send blocked on the named recipient's full lane; the edge names
the pending message), and ``children`` (a parent's deferred completion, one
edge per child that has not acknowledged a terminal state). A terminal agent
has no outgoing edge and can close no cycle.

The kernel keeps the invariant that a waiting agent with a ``dependency`` or
``children`` block has nothing deliverable (a message makes it runnable), and
that a ``mailbox`` block lasts only while the recipient's lane is full, so a
cycle of waiting agents can never make progress: it is a deadlock. Waiting
alone is not completion, and an acyclic quiescent wait is reported separately
(``stalled``), never as success.

``find_cycle`` is deterministic: it searches agents in table order and follows
edges in table order of their targets, and rotates the cycle to start at its
earliest-registered agent, so the same state always yields the same ordered
agent/message witness.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .agents import AgentTable
from .types import ActorState


@dataclass(frozen=True)
class WaitEdge:
    waiter: str
    target: str
    kind: str
    message_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"waiter": self.waiter, "target": self.target, "kind": self.kind, "message_id": self.message_id}


@dataclass(frozen=True)
class CycleWitness:
    """An ordered wait cycle: ``agents[i]`` waits on ``agents[i + 1]`` (and the last on the first) through
    ``edges[i]``."""

    agents: tuple[str, ...]
    edges: tuple[WaitEdge, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"kind": "cycle", "agents": list(self.agents), "edges": [edge.as_dict() for edge in self.edges]}


def wait_edges(table: AgentTable) -> list[WaitEdge]:
    """Every edge of the current wait-for graph, in table order (module docstring)."""
    edges: list[WaitEdge] = []
    for record in table:
        if record.state is not ActorState.WAITING or record.blocked_on is None:
            continue
        block = record.blocked_on
        for target in block.on:
            if target in table and not table.get(target).terminal:
                edges.append(WaitEdge(record.agent_id, target, block.kind, block.message_id))
    return edges


def _adjacency(table: AgentTable, edges: Iterable[WaitEdge]) -> dict[str, list[WaitEdge]]:
    order = {agent: index for index, agent in enumerate(table.order)}
    adjacency: dict[str, list[WaitEdge]] = {}
    for edge in edges:
        adjacency.setdefault(edge.waiter, []).append(edge)
    for items in adjacency.values():
        items.sort(key=lambda edge: (order[edge.target], edge.kind))
    return adjacency


def find_cycle(table: AgentTable, *, start: str | None = None) -> CycleWitness | None:
    """The first wait cycle in deterministic search order, or ``None``. ``start`` searches only from one agent
    (the cheap check after that agent blocked); otherwise every agent is a starting point."""
    adjacency = _adjacency(table, wait_edges(table))
    if not adjacency:
        return None
    order = {agent: index for index, agent in enumerate(table.order)}
    starts = [start] if start is not None else list(table.order)
    done: set[str] = set()
    for root in starts:
        if root in done or root not in adjacency:
            continue
        stack: list[tuple[str, int]] = [(root, 0)]
        path: list[str] = [root]
        via: list[WaitEdge] = []
        on_path = {root: 0}
        while stack:
            node, index = stack[-1]
            edges = adjacency.get(node, [])
            if index >= len(edges):
                stack.pop()
                done.add(node)
                on_path.pop(path.pop(), None)
                if via:
                    via.pop()
                continue
            stack[-1] = (node, index + 1)
            edge = edges[index]
            if edge.target in on_path:
                begin = on_path[edge.target]
                agents = [*path[begin:]]
                cycle_edges = [*via[begin:], edge]
                pivot = min(range(len(agents)), key=lambda position: order[agents[position]])
                return CycleWitness(tuple(agents[pivot:] + agents[:pivot]),
                                    tuple(cycle_edges[pivot:] + cycle_edges[:pivot]))
            if edge.target in done:
                continue
            on_path[edge.target] = len(path)
            path.append(edge.target)
            via.append(edge)
            stack.append((edge.target, 0))
    return None


def graph_record(table: AgentTable) -> dict[str, Any]:
    """The current graph for evidence (edges in table order)."""
    return {"edges": [edge.as_dict() for edge in wait_edges(table)]}


__all__ = [
    "CycleWitness",
    "WaitEdge",
    "find_cycle",
    "graph_record",
    "wait_edges",
]
