"""Count- and byte-bounded mailboxes, a bounded control lane, idempotent acceptance, and backpressure queues.

- **Bounds before enqueue.** Each agent has an ordinary lane and a separate,
  also bounded, high-priority control lane (cancellation and failure reports).
  Message-count and total-byte bounds are checked before a message is accepted.
  A message that does not fit waits with its sender (backpressure); one larger
  than its lane's byte bound can never fit and is refused (``oversized``).
  Nothing is silently dropped or spooled to Drive.
- **Control is never starved.** Dispatch takes a queued ``cancel`` first, then
  the control lane, then the ordinary lane; a full ordinary lane never blocks a
  control message, because the lanes have separate bounds. The control lane
  keeps one reserved place (and ``CANCEL_RESERVE_BYTES``) for a single queued
  ``cancel``, so a lane full of failure reports cannot keep a cancellation out;
  it is still bounded. FIFO holds otherwise; a message taken while older ones
  wait counts those as overtakes, and an ordinary message that waited more than
  ``aging_steps`` scheduler decisions counts as aged.
- **Idempotency.** ``PostOffice`` remembers every accepted message id with its
  envelope hash and acceptance sequence. A transport retry (same id, same hash)
  is ``duplicate`` and never reaches an actor again; the same id with a
  different envelope is ``conflict`` and is refused. Delivery is at-least-once
  at the transport edge and exactly-once at the actor-state edge; this says
  nothing about external effects.
- **Accepted but unacknowledged.** ``pending`` holds every accepted message
  until its recipient's handler commits (or the kernel discards it explicitly
  for a terminal recipient); a team finishes only when it is empty.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from .messages import MAX_ENVELOPE_BYTES, MessageEnvelope
from .types import Lane, MessageKind, SwitchboardError, check_count

CANCEL_RESERVE_BYTES = 1024
ACCEPTED = "accepted"
DUPLICATE = "duplicate"
CONFLICT = "conflict"
FULL = "full"
OVERSIZED = "oversized"


@dataclass(frozen=True)
class MailboxBounds:
    """Per-agent lane bounds (messages and canonical envelope bytes)."""

    max_messages: int = 64
    max_bytes: int = 256 * 1024
    control_messages: int = 16
    control_bytes: int = 64 * 1024
    aging_steps: int = 1000

    def __post_init__(self) -> None:
        for name in ("max_messages", "max_bytes", "control_messages", "control_bytes", "aging_steps"):
            check_count(getattr(self, name), f"mailbox/{name}", minimum=1)
        if self.max_bytes > 64 * 1024 * 1024 or self.control_bytes > 16 * 1024 * 1024:
            raise SwitchboardError("mailbox byte bounds are at most 64 MiB (ordinary) and 16 MiB (control)",
                                   field="mailbox")

    def as_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MailboxBounds:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) != names:
            raise SwitchboardError(f"mailbox bounds are exactly {sorted(names)}", field="mailbox")
        return cls(**dict(value))

    def limits(self, lane: Lane) -> tuple[int, int]:
        return (self.control_messages, self.control_bytes) if lane is Lane.CONTROL else (self.max_messages,
                                                                                          self.max_bytes)


@dataclass
class Entry:
    """One accepted message waiting in a lane."""

    envelope: MessageEnvelope
    enqueue_seq: int
    step: int  # the scheduler decision index at acceptance (aging)

    @property
    def size(self) -> int:
        return self.envelope.size

    def as_dict(self) -> dict[str, Any]:
        return {"envelope": self.envelope.as_dict(), "enqueue_seq": self.enqueue_seq, "step": self.step}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Entry:
        if not isinstance(value, Mapping) or set(value) != {"envelope", "enqueue_seq", "step"}:
            raise SwitchboardError("a mailbox entry is exactly {envelope, enqueue_seq, step}", field="mailbox")
        return cls(MessageEnvelope.from_dict(value["envelope"]), check_count(value["enqueue_seq"], "enqueue_seq"),
                   check_count(value["step"], "step"))


@dataclass
class Mailbox:
    """One agent's two bounded lanes (module docstring)."""

    owner: str
    bounds: MailboxBounds
    control: deque[Entry] = field(default_factory=deque)
    ordinary: deque[Entry] = field(default_factory=deque)
    control_bytes: int = 0
    ordinary_bytes: int = 0
    peak_messages: int = 0
    peak_bytes: int = 0
    peak_control: int = 0

    def _lane(self, lane: Lane) -> deque[Entry]:
        return self.control if lane is Lane.CONTROL else self.ordinary

    def used(self, lane: Lane) -> tuple[int, int]:
        return (len(self.control), self.control_bytes) if lane is Lane.CONTROL else (len(self.ordinary),
                                                                                    self.ordinary_bytes)

    def cancel_queued(self) -> bool:
        return any(entry.envelope.message_kind is MessageKind.CANCEL for entry in self.control)

    def room(self, lane: Lane, size: int, *, cancel: bool = False) -> bool:
        count, used = self.used(lane)
        max_count, max_bytes = self.bounds.limits(lane)
        if lane is Lane.CONTROL and cancel and not self.cancel_queued():
            max_count, max_bytes = max_count + 1, max_bytes + CANCEL_RESERVE_BYTES
        return count < max_count and used + size <= max_bytes

    def room_for(self, envelope: MessageEnvelope) -> bool:
        return self.room(envelope.lane, envelope.size, cancel=envelope.message_kind is MessageKind.CANCEL)

    def fits_ever_for(self, envelope: MessageEnvelope) -> bool:
        reserve = CANCEL_RESERVE_BYTES if envelope.message_kind is MessageKind.CANCEL else 0
        return envelope.size <= self.bounds.limits(envelope.lane)[1] + reserve

    def put(self, entry: Entry) -> None:
        lane = entry.envelope.lane
        if lane is Lane.ACK:
            raise SwitchboardError("acks never wait in a mailbox", field="lane")
        if not self.room_for(entry.envelope):
            raise SwitchboardError(f"{self.owner}'s {lane.value} lane has no room", field="mailbox")
        self._lane(lane).append(entry)
        if lane is Lane.CONTROL:
            self.control_bytes += entry.size
            self.peak_control = max(self.peak_control, len(self.control))
        else:
            self.ordinary_bytes += entry.size
            self.peak_messages = max(self.peak_messages, len(self.ordinary))
            self.peak_bytes = max(self.peak_bytes, self.ordinary_bytes)

    def head(self) -> Entry | None:
        """The next deliverable entry: a queued cancel, then the control lane, then the ordinary lane."""
        for entry in self.control:
            if entry.envelope.message_kind is MessageKind.CANCEL:
                return entry
        if self.control:
            return self.control[0]
        return self.ordinary[0] if self.ordinary else None

    def pop(self) -> tuple[Entry, int]:
        """Remove the head; returns it and how many older entries (either lane) it overtook."""
        entry = self.head()
        if entry is None:
            raise SwitchboardError(f"{self.owner}'s mailbox is empty", field="mailbox")
        if entry.envelope.lane is Lane.CONTROL:
            self.control.remove(entry)
            self.control_bytes -= entry.size
        else:
            self.ordinary.popleft()
            self.ordinary_bytes -= entry.size
        overtakes = sum(1 for item in (*self.control, *self.ordinary) if item.enqueue_seq < entry.enqueue_seq)
        return entry, overtakes

    def drain(self) -> list[Entry]:
        entries = [*self.control, *self.ordinary]
        self.control.clear()
        self.ordinary.clear()
        self.control_bytes = self.ordinary_bytes = 0
        return sorted(entries, key=lambda item: item.enqueue_seq)

    def __len__(self) -> int:
        return len(self.control) + len(self.ordinary)

    def snapshot(self) -> dict[str, Any]:
        return {"control": [entry.as_dict() for entry in self.control],
                "ordinary": [entry.as_dict() for entry in self.ordinary],
                "peaks": {"messages": self.peak_messages, "bytes": self.peak_bytes, "control": self.peak_control}}

    @classmethod
    def restore(cls, owner: str, bounds: MailboxBounds, value: Mapping[str, Any]) -> Mailbox:
        if not isinstance(value, Mapping) or set(value) != {"control", "ordinary", "peaks"}:
            raise SwitchboardError("a mailbox snapshot is exactly {control, ordinary, peaks}", field="mailbox")
        box = cls(owner, bounds)
        for entry in (Entry.from_dict(item) for item in [*value["control"], *value["ordinary"]]):
            if entry.envelope.recipient != owner:
                raise SwitchboardError(f"a message for {entry.envelope.recipient} sits in {owner}'s mailbox",
                                       field="mailbox")
            box.put(entry)
        peaks = value["peaks"]
        box.peak_messages = max(box.peak_messages, int(peaks["messages"]))
        box.peak_bytes = max(box.peak_bytes, int(peaks["bytes"]))
        box.peak_control = max(box.peak_control, int(peaks["control"]))
        return box


@dataclass
class Offer:
    status: str
    entry: Entry | None = None
    original_enqueue_seq: int | None = None


class PostOffice:
    """Every mailbox of one team, the accepted-message index, pending (unacknowledged) messages, and the FIFO
    queues of senders blocked on a full lane (module docstring)."""

    def __init__(self, bounds: MailboxBounds, agents: Iterable[str]) -> None:
        self.bounds = bounds
        self.mailboxes: dict[str, Mailbox] = {agent: Mailbox(agent, bounds) for agent in agents}
        self.accepted: dict[str, tuple[str, int]] = {}  # message id -> (envelope sha256, enqueue seq)
        self.pending: dict[str, str] = {}  # accepted, not yet acknowledged: message id -> "queued" | "delivered"
        self.blocked: dict[tuple[str, str], deque[str]] = {}  # (recipient, lane) -> blocked senders, FIFO
        self.enqueue_seq = 0
        self.acks = 0
        self.duplicates = 0
        self.conflicts = 0
        self.overtakes = 0
        self.aged = 0
        self.block_events = 0
        self.peak_pending = 0

    def add(self, agent: str) -> None:
        if agent in self.mailboxes:
            raise SwitchboardError(f"{agent} already has a mailbox", field="agent_id")
        self.mailboxes[agent] = Mailbox(agent, self.bounds)

    def offer(self, envelope: MessageEnvelope, *, step: int) -> Offer:
        """Accept ``envelope`` into its recipient's lane if it is new and there is room."""
        known = self.accepted.get(envelope.message_id)
        if known is not None:
            if known[0] != envelope.sha256:
                self.conflicts += 1
                return Offer(CONFLICT, original_enqueue_seq=known[1])
            self.duplicates += 1
            return Offer(DUPLICATE, original_enqueue_seq=known[1])
        box = self.mailboxes[envelope.recipient]
        if envelope.size > MAX_ENVELOPE_BYTES or not box.fits_ever_for(envelope):
            return Offer(OVERSIZED)
        if not box.room_for(envelope):
            return Offer(FULL)
        entry = Entry(envelope, self.enqueue_seq, step)
        self.enqueue_seq += 1
        box.put(entry)
        self.accepted[envelope.message_id] = (envelope.sha256, entry.enqueue_seq)
        self.pending[envelope.message_id] = "queued"
        self.peak_pending = max(self.peak_pending, len(self.pending))
        return Offer(ACCEPTED, entry)

    def accept_ack(self, envelope: MessageEnvelope) -> int:
        """Sequence a kernel-consumed ack (built once per handled message, never retried, never queued); returns its
        acceptance seq. Acks are not kept in the idempotency index."""
        if envelope.lane is not Lane.ACK:
            raise SwitchboardError("only an ack is consumed by the kernel", field="kind")
        seq = self.enqueue_seq
        self.enqueue_seq += 1
        self.acks += 1
        return seq

    def deliver(self, agent: str, *, step: int) -> tuple[Entry, int]:
        entry, overtakes = self.mailboxes[agent].pop()
        self.overtakes += overtakes
        if entry.envelope.lane is Lane.ORDINARY and step - entry.step > self.bounds.aging_steps:
            self.aged += 1
        self.pending[entry.envelope.message_id] = "delivered"
        return entry, overtakes

    def acknowledge(self, message_id: str) -> None:
        if self.pending.pop(message_id, None) is None:
            raise SwitchboardError(f"{message_id} is not accepted-but-unacknowledged", field="message_id")

    def block(self, sender: str, recipient: str, lane: Lane) -> None:
        queue = self.blocked.setdefault((recipient, lane.value), deque())
        if sender not in queue:
            queue.append(sender)
            self.block_events += 1

    def unblock(self, sender: str) -> None:
        for queue in self.blocked.values():
            if sender in queue:
                queue.remove(sender)

    def waiting_senders(self, recipient: str, lane: Lane) -> deque[str]:
        return self.blocked.get((recipient, lane.value), deque())

    def depth(self) -> dict[str, int]:
        return {"queued": sum(len(box) for box in self.mailboxes.values()),
                "pending": len(self.pending),
                "blocked_senders": sum(len(queue) for queue in self.blocked.values())}

    def stats(self) -> dict[str, Any]:
        return {
            "accepted": len(self.accepted), "acks": self.acks, "pending": len(self.pending),
            "peak_pending": self.peak_pending,
            "duplicates": self.duplicates, "conflicts": self.conflicts, "overtakes": self.overtakes,
            "aged": self.aged, "block_events": self.block_events,
            "max_queue_messages": max((box.peak_messages for box in self.mailboxes.values()), default=0),
            "max_queue_bytes": max((box.peak_bytes for box in self.mailboxes.values()), default=0),
            "max_control_messages": max((box.peak_control for box in self.mailboxes.values()), default=0),
            "bounds": self.bounds.as_dict(),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "mailboxes": {agent: box.snapshot() for agent, box in self.mailboxes.items()},
            "accepted": [[message_id, sha, seq] for message_id, (sha, seq) in self.accepted.items()],
            "pending": dict(self.pending),
            "blocked": [[recipient, lane, list(queue)] for (recipient, lane), queue in self.blocked.items() if queue],
            "enqueue_seq": self.enqueue_seq,
            "counters": {"acks": self.acks, "duplicates": self.duplicates, "conflicts": self.conflicts,
                         "overtakes": self.overtakes, "aged": self.aged, "block_events": self.block_events,
                         "peak_pending": self.peak_pending},
        }

    @classmethod
    def restore(cls, bounds: MailboxBounds, value: Mapping[str, Any]) -> PostOffice:
        office = cls(bounds, ())
        office.mailboxes = {agent: Mailbox.restore(agent, bounds, box) for agent, box in value["mailboxes"].items()}
        office.accepted = {message_id: (sha, int(seq)) for message_id, sha, seq in value["accepted"]}
        office.pending = dict(value["pending"])
        office.blocked = {(recipient, lane): deque(senders) for recipient, lane, senders in value["blocked"]}
        office.enqueue_seq = check_count(value["enqueue_seq"], "enqueue_seq")
        for name, count in value["counters"].items():
            setattr(office, name, int(count))
        queued = {entry.envelope.message_id for box in office.mailboxes.values()
                  for entry in [*box.control, *box.ordinary]}
        if any(message_id not in office.accepted for message_id in queued) or set(office.pending) != queued:
            raise SwitchboardError("pending messages must be exactly the queued, accepted ones at a safe point",
                                   field="pending")
        return office


__all__ = [
    "ACCEPTED",
    "CANCEL_RESERVE_BYTES",
    "CONFLICT",
    "DUPLICATE",
    "Entry",
    "FULL",
    "Mailbox",
    "MailboxBounds",
    "OVERSIZED",
    "Offer",
    "PostOffice",
]
