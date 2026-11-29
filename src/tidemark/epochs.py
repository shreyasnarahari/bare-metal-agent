"""Epoch lineage, carried entries, and compacted ranges.

An epoch begins at a committed ``compaction`` journal event. Each records:

- ``source_start_seq``: the first journal seq this compaction read raw (0 for the
  first; otherwise the previous ``compacted_through_seq`` + 1);
- ``compacted_through_seq``: the last journal seq the new summary covers. Recent
  messages with a later seq stay raw in segment 3;
- ``previous_epoch_id`` and ``parent_compaction_seq``: the lineage link.

``epoch_id`` is derived, never random: a hash of the previous epoch id, the
accepted summary, ``compacted_through_seq``, and the context configuration hash.

``Lineage`` is rebuilt from the journal alone (the source of truth). It answers
three questions for the source checker:

- which older refs a new candidate may cite: the refs carried by the current
  accepted summary, and any committed compaction in this lineage;
- what a cited compaction expands to: the *raw* evidence seqs behind its
  accepted factual entries (recursively), never its summary text, so one
  accepted summary cannot certify itself or launder a claim into the next epoch;
- which entries were rejected before (by ``entry_key``) and which open items are
  plan state, so a rejected entry or a plan cannot come back as a fact through a
  compaction citation.

The journal is never rewritten. Raw events stay available for audit after the
recent segment resets.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .summary_schema import SummaryEntry, summary_entries

EPOCH_ID_PREFIX = "epoch-"
# Verdicts that mean "this entry lacked support" (it must not return through a compaction citation).
REJECTED_VERDICTS = frozenset({"unsupported", "uncited", "invalid_ref", "judge_unavailable", "contradictory"})


def derive_epoch_id(previous_epoch_id: str | None, accepted_summary: Mapping[str, Any], compacted_through_seq: int,
                    config_sha256: str) -> str:
    """The epoch's id: a hash of its parent, its summary, its range end, and the configuration."""
    digest = canonical_hash({
        "previous_epoch": previous_epoch_id, "summary": dict(accepted_summary),
        "compacted_through_seq": compacted_through_seq, "config": config_sha256,
    })
    return EPOCH_ID_PREFIX + digest[:24]


def split_ref(ref: Any) -> tuple[str, int] | None:
    """``<episode_id>:<seq>`` as ``(episode_id, seq)``; None when malformed (see ``source_check.parse_ref``)."""
    from .source_check import parse_ref

    return parse_ref(ref)


@dataclass(frozen=True)
class Epoch:
    """One committed epoch (epoch 0 has no compaction: ``seq`` and ``epoch_id`` are None)."""

    epoch: int
    epoch_id: str | None = None
    seq: int | None = None
    previous_epoch_id: str | None = None
    parent_compaction_seq: int | None = None
    source_start_seq: int = 0
    compacted_through_seq: int = -1
    accepted_summary: Mapping[str, Any] | None = None

    def entries(self) -> list[SummaryEntry]:
        return summary_entries(self.accepted_summary) if self.accepted_summary is not None else []


@dataclass(frozen=True)
class Lineage:
    """The committed epochs of one episode, oldest first, plus what earlier attempts rejected."""

    episode_id: str
    epochs: tuple[Epoch, ...] = ()
    rejected_keys: frozenset[str] = frozenset()
    _by_seq: dict[int, Epoch] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        self._by_seq.update({epoch.seq: epoch for epoch in self.epochs if epoch.seq is not None})

    @classmethod
    def from_records(cls, records: Sequence[Mapping[str, Any]], episode_id: str) -> Lineage:
        epochs: list[Epoch] = []
        rejected: set[str] = set()
        for record in records:
            if record.get("event") != "compaction":
                continue
            for result in record.get("entry_results") or ():
                if result.get("verdict") in REJECTED_VERDICTS:
                    rejected.add(str(result.get("entry_key")))
            if record.get("outcome") != "committed":
                continue
            epochs.append(Epoch(
                epoch=int(record["epoch_after"]), epoch_id=record["epoch_id"], seq=int(record["seq"]),
                previous_epoch_id=record["previous_epoch_id"], parent_compaction_seq=record["parent_compaction_seq"],
                source_start_seq=int(record["source_start_seq"]), compacted_through_seq=int(record["compacted_through_seq"]),
                accepted_summary=record["accepted_summary"],
            ))
        return cls(episode_id, tuple(epochs), frozenset(rejected))

    @property
    def current(self) -> Epoch:
        return self.epochs[-1] if self.epochs else Epoch(epoch=0)

    @property
    def next_source_start(self) -> int:
        return self.current.compacted_through_seq + 1

    def compaction(self, seq: int) -> Epoch | None:
        """The committed epoch whose ``compaction`` event has this seq (None if it is not in the lineage)."""
        return self._by_seq.get(seq)

    def _seqs(self, entry: SummaryEntry) -> list[int]:
        found = []
        for ref in entry.src:
            parsed = split_ref(ref)
            if parsed is not None and parsed[0] == self.episode_id:
                found.append(parsed[1])
        return found

    def carried_refs(self) -> frozenset[int]:
        """Older seqs a new candidate may cite: every ref of the current accepted summary, and every lineage compaction."""
        seqs = {seq for entry in self.current.entries() for seq in self._seqs(entry)}
        return frozenset(seqs | set(self._by_seq))

    def expand(self, seq: int, *, _seen: frozenset[int] = frozenset()) -> frozenset[int]:
        """The raw evidence seqs behind a cited compaction: its accepted factual entries' refs, recursively.

        Open items are plan state and contribute nothing. A cycle cannot occur (a compaction only cites
        earlier events) but is refused anyway.
        """
        epoch = self._by_seq.get(seq)
        if epoch is None or seq in _seen:
            return frozenset()
        raw: set[int] = set()
        for entry in epoch.entries():
            if not entry.factual:
                continue
            for ref_seq in self._seqs(entry):
                if ref_seq in self._by_seq:
                    raw |= self.expand(ref_seq, _seen=_seen | {seq})
                else:
                    raw.add(ref_seq)
        return frozenset(raw)

    def plan_text_keys(self) -> frozenset[str]:
        """Normalized text of the current summary's open items (plans and questions)."""
        return frozenset(entry.text_key() for entry in self.current.entries() if entry.section == "open_items")


@dataclass(frozen=True)
class CompactionRange:
    """Which recent messages one compaction replaces, by index into the recent segment and by journal seq."""

    keep_from: int
    compacted_seqs: tuple[int, ...]
    source_start_seq: int
    compacted_through_seq: int
    first_kept_seq: int | None

    @property
    def dropped_seqs(self) -> list[int]:
        return sorted(set(self.compacted_seqs))


def turn_groups(messages: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """Indexes of the recent segment grouped into whole turns: an assistant or user message plus the tool
    messages that answer it. A tool message never starts a group, so a call is never split from its result."""
    groups: list[list[int]] = []
    for index, message in enumerate(messages):
        if message.get("role") == "tool" and groups:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def select_range(recent: Sequence[Mapping[str, Any]], recent_seqs: Sequence[int | None], *, keep_recent_turns: int,
                 source_start_seq: int, last_seq: int) -> CompactionRange | None:
    """The whole turns to compact, keeping the newest ``keep_recent_turns`` raw; None when nothing qualifies.

    ``last_seq`` is the newest journal record before the compaction event (the range end when nothing is kept).
    Every compacted message must be journaled (an unjournaled message has no evidence to cite).
    """
    groups = turn_groups(recent)
    if len(groups) <= keep_recent_turns:
        return None
    keep_from = groups[len(groups) - keep_recent_turns][0] if keep_recent_turns else len(recent)
    seqs = list(recent_seqs[:keep_from])
    if not seqs or any(seq is None for seq in seqs):
        return None
    first_kept = recent_seqs[keep_from] if keep_from < len(recent) else None
    if first_kept is None and keep_from < len(recent):
        return None
    through = first_kept - 1 if first_kept is not None else last_seq
    if through < source_start_seq or through < max(seqs):  # type: ignore[type-var]
        return None
    return CompactionRange(keep_from, tuple(int(seq) for seq in seqs), source_start_seq, through, first_kept)


__all__ = [
    "CompactionRange", "EPOCH_ID_PREFIX", "Epoch", "Lineage", "REJECTED_VERDICTS", "derive_epoch_id", "select_range",
    "split_ref", "turn_groups",
]
