"""Switchboard: multi-agent orchestration on one self-hosted model, over Toolsmith, Steadyhand, Bulkhead, Tidemark,
Waypoint, and Plumbline.

Part 1 delivers the plain-code actor kernel and its run contract: topology-independent identities and outcomes
(``switchboard.types``), bounded immutable message envelopes (``switchboard.messages``), the agent table and its
strict transition table (``switchboard.agents``), count- and byte-bounded mailboxes with a separate bounded control
lane and idempotent delivery (``switchboard.mailbox``), the wait-for graph and its deterministic cycle witness
(``switchboard.waitfor``), the asyncio actor kernel with runnable selection, backpressure, terminal acknowledgements,
and termination/deadlock detection (``switchboard.kernel``), the phase runtime around exactly one
``PlumblineRuntime`` (``switchboard.runtime``), the versioned team manifest and episode key
(``switchboard.manifest``), the strict hash-chained team journal (``switchboard.journal``), safe-point checkpoints
and verified Drive copies (``switchboard.checkpoint``), recorded-scheduling replay and exact resume
(``switchboard.replay``), and the bounded unscored autotune/frozen shape plus the 50-agent/10,000-message and
planted-deadlock CPU gate (``switchboard.eval``). Scripted actors and CPU gates are control-plane evidence, never
model results. Parts 2-4 add supervised Briefs, verified artifacts, a Decision Ledger, and five topology adapters over
a shared budget and replay contract; part 5 adds the scored matrix, MAST/MARBLE adapters, the held-out router, and the
record-only report (``switchboard.eval``).

Importing this package has no side effects: it starts no thread, pool, event loop, server, or sandbox, and reads no
file. Submodules are imported explicitly.
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
