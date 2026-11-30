"""Trusted execution resources a context session hands to the handlers that ask for them.

``steadyhand.executor`` injects ``execution_context`` only into handlers whose
signature names it (today, ``read_blob``), exactly like the server-side
idempotency key: the parameter never appears in a model-facing schema, so the
model cannot supply or replace it. The loop builds one per allowed call, in
call order, from facts the server owns (episode id, step, a read-only journal
view, taint), and the session adds the blob view bound to the episode's
namespace. The handler never sees the store's root, another namespace, or a
filesystem path. ``SecuredExecutor`` forwards the context only after Bulkhead
has allowed the call.

Part 6 adds ``memory``: the call's ``tidemark.memory_tools.MemoryCall``, bound to
the episode's memory session (namespace, store or recorded effects, clock,
the episode's taint before the call, the grant that allowed it). The executor
rebinds it per attempt (``for_attempt``) so a recovery retry is recorded as a
``policy`` attempt, and the loop drains its ``memory_operation`` events
(``drain_events``) right after each attempt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from steadyhand.context import CallEnvironment, JournalView

if TYPE_CHECKING:
    from .blobs import NamespacedBlobs
    from .memory_tools import MemoryCall


@dataclass(frozen=True)
class ToolExecutionContext:
    """What a trusted handler may use for one call. Built by the server; nothing here comes from the model."""

    episode_id: str
    step: int
    tool: str
    tool_call_id: str
    journal: JournalView
    namespace: str | None = None
    blobs: NamespacedBlobs | None = None
    taint: str | None = None
    memory: MemoryCall | None = None
    via: str = "model"

    @classmethod
    def for_call(cls, environment: CallEnvironment, *, namespace: str | None = None,
                 blobs: NamespacedBlobs | None = None, memory: MemoryCall | None = None) -> ToolExecutionContext:
        return cls(
            episode_id=environment.episode_id, step=environment.step, tool=environment.tool,
            tool_call_id=environment.tool_call_id, journal=environment.journal, namespace=namespace, blobs=blobs,
            taint=environment.taint, memory=memory,
        )

    def for_attempt(self, via: str) -> ToolExecutionContext:
        """The same resources for an attempt made by ``via`` (the model, or a recovery policy)."""
        if self.memory is None:
            return self if via == self.via else replace(self, via=via)
        return replace(self, via=via, memory=self.memory.for_attempt(via))

    def drain_events(self) -> list[tuple[str, dict[str, Any]]]:
        """What the attempt recorded (``memory_operation``); empty without memory resources."""
        return self.memory.drain_events() if self.memory is not None else []

    def summary(self) -> dict[str, Any]:
        """A loggable description (no journal content, no paths)."""
        return {"episode_id": self.episode_id, "step": self.step, "tool": self.tool, "namespace": self.namespace,
                "blobs": self.blobs is not None, "memory": self.memory is not None, "taint": self.taint,
                "journal_records": len(self.journal)}


__all__ = ["CallEnvironment", "JournalView", "ToolExecutionContext"]
