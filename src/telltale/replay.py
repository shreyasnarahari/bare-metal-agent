"""Recorded-context replay: ``RecordedTelemetry`` and the no-effect audit.

Ordinary replay re-runs an episode from its journal (Steadyhand's ``replay_episode``) with ``RecordedTelemetry`` in
place of live telemetry. It never creates an exporter, a recorder, a server, a model call, a tool process, a socket,
a persistent-memory write, a training step, an artifact, or a Drive copy: the journal and the retained
``spans.jsonl`` are the only inputs, and nothing is written.

- **Identities.** The trace id is the recorded one (from the journal's first correlation block); span ids are
  re-derived from the structure (``context.derive_span_id``). A random trace id is never regenerated and then
  treated as equal. Because the journal compares every produced correlation block exactly, a changed decision,
  parent, or key is a ``ReplayMismatch`` at the exact ``seq`` and ``trace`` field.
- **Spans.** Each span the replay produces must exist in the record with the same operation, category, kind,
  status, error type, parent, key, non-volatile attributes, events, and links (``types.semantic_span``); timings
  are volatile and never excuse a structural difference. A produced span the record lacks is ``unrecorded``.
- **Playback.** Spans the replay cannot re-derive because the model is served from the journal (Toolsmith's
  per-attempt spans and the model server's spans, all under a ``chat`` span) are served from the record and counted
  as ``served_from_record``. Any other recorded span the replay did not produce is ``missing``.

``audit()`` returns the counts, the first mismatch (field and key), and the effect counters, which are always zero;
``require_clean()`` raises ``TraceReplayMismatch`` naming the first problem.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .context import SpanContext
from .recording import read_spans, trace_records
from .telemetry import Span, _RecordingTelemetry
from .types import TelltaleError, check_correlation, semantic_span


class TraceReplayMismatch(TelltaleError):
    """A replayed span differs from the record (``field`` names it; ``key`` the span)."""

    def __init__(self, message: str, *, field: str, key: str | None = None) -> None:
        super().__init__(f"{message}" + (f" [span {key}]" if key else ""), field=field,
                         reason_code="unsupported:identity_mismatch")
        self.key = key


def _first_difference(expected: Any, actual: Any, path: str = "") -> str | None:
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                return f"{path}/{key}"
            found = _first_difference(expected[key], actual[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return path or "/"
        for index, (left, right) in enumerate(zip(expected, actual)):
            found = _first_difference(left, right, f"{path}/{index}")
            if found is not None:
                return found
        return None
    if type(expected) is not type(actual) or expected != actual:
        return path or "/"
    return None


def _structure(record: Mapping[str, Any]) -> dict[str, Any]:
    """What a replayed span must reproduce: its semantics, without the emitting process's resource or run ids."""
    value = semantic_span(record)
    value.pop("resource", None)
    value["source"] = {"component": record["source"]["component"], "key": record["source"]["key"]}
    return value


class RecordedTelemetry(_RecordingTelemetry):
    """Telemetry that re-derives recorded identities and compares structure (module docstring). Writes nothing."""

    def __init__(self, records: Sequence[Mapping[str, Any]], *, trace_id: str, **options: Any) -> None:
        super().__init__(**options)
        check_correlation({"trace_id": trace_id, "span_id": "0" * 15 + "1"})
        self.trace_id = trace_id
        self.records = {record["span_id"]: dict(record) for record in records if record["trace_id"] == trace_id}
        self.produced: dict[str, dict[str, Any]] = {}
        self.mismatches: list[dict[str, Any]] = []
        self.unrecorded: list[str] = []
        # Effects ordinary replay must never have: always zero (the class has no exporter or recorder).
        self.effects = {"exporters": 0, "recorders": 0, "network_requests": 0, "files_written": 0}

    @classmethod
    def from_file(cls, spans_path: str | Path, *, trace_id: str, **options: Any) -> RecordedTelemetry:
        return cls(trace_records(read_spans(spans_path), trace_id), trace_id=trace_id, **options)

    def _root_trace_id(self, key: str) -> str:
        return self.trace_id

    def _finished(self, span: Span, record: dict[str, Any]) -> None:
        self._count_end()
        self.produced[record["span_id"]] = record
        recorded = self.records.get(record["span_id"])
        if recorded is None:
            self.unrecorded.append(span.key)
            self.mismatches.append({"field": "span_id", "key": span.key, "problem": "unrecorded span"})
            return
        expected, actual = _structure(recorded), _structure(record)
        difference = _first_difference(expected, actual)
        if difference is not None:
            self.mismatches.append({"field": difference, "key": span.key, "problem": "span differs from the record"})

    # Playback and audit

    def _chat_descendant(self, record: Mapping[str, Any]) -> bool:
        parent = record["parent_span_id"]
        seen = 0
        while parent is not None and seen < 64:
            if parent in self.produced:
                return self.produced[parent]["operation"] == "chat"
            ancestor = self.records.get(parent)
            if ancestor is None:
                return False
            if ancestor["operation"] == "chat" and ancestor["span_kind"] != "server" and ancestor["span_id"] in self.produced:
                return True
            parent = ancestor["parent_span_id"]
            seen += 1
        return False

    def served(self) -> list[dict[str, Any]]:
        """Recorded spans served as playback (model-internal spans under a reproduced ``chat`` span)."""
        return [record for span_id, record in self.records.items()
                if span_id not in self.produced and self._chat_descendant(record)]

    def missing(self) -> list[str]:
        served = {record["span_id"] for record in self.served()}
        return [record["source"]["key"] for span_id, record in self.records.items()
                if span_id not in self.produced and span_id not in served]

    def audit(self) -> dict[str, Any]:
        served, missing = self.served(), self.missing()
        first = self.mismatches[0] if self.mismatches else (
            {"field": "span_id", "key": missing[0], "problem": "recorded span not reproduced"} if missing else None)
        return {"trace_id": self.trace_id, "recorded": len(self.records), "produced": len(self.produced),
                "matched": len(self.produced) - len(self.unrecorded) - sum(
                    1 for item in self.mismatches if item["problem"] != "unrecorded span"),
                "served_from_record": len(served), "missing": missing, "unrecorded": list(self.unrecorded),
                "mismatches": list(self.mismatches), "first_mismatch": first, "effects": dict(self.effects),
                "clean": first is None}

    def require_clean(self) -> dict[str, Any]:
        audit = self.audit()
        first = audit["first_mismatch"]
        if first is not None:
            raise TraceReplayMismatch(first["problem"], field=first["field"], key=first["key"])
        return audit


def journal_trace_id(records: Sequence[Mapping[str, Any]]) -> str | None:
    """The recorded trace id of a traced journal (its first record's correlation), ``None`` for an untraced one."""
    if not records:
        return None
    block = records[0].get("trace")
    if block is None:
        if any("trace" in record for record in records):
            raise TraceReplayMismatch("a journal is traced on every record or on none", field="trace")
        return None
    trace_id = check_correlation(block)["trace_id"]
    for record in records:
        if "trace" not in record or record["trace"]["trace_id"] != trace_id:
            raise TraceReplayMismatch("every record of a traced journal carries the same trace", field="trace",
                                      key=str(record.get("seq")))
    return trace_id


def replay_traced_episode(journal_path: str | Path, spans_path: str | Path, **options: Any) -> dict[str, Any]:
    """Replay one traced Steadyhand episode against its recorded spans; returns the audit (raises on a mismatch)."""
    from steadyhand.journal import read_journal
    from steadyhand.replay import replay_episode

    from .integrations.steadyhand import SteadyhandTracing

    records = read_journal(journal_path)
    trace_id = journal_trace_id(records)
    if trace_id is None:
        raise TraceReplayMismatch("this journal was recorded without tracing; replay it without telemetry",
                                  field="trace")
    telemetry = RecordedTelemetry.from_file(spans_path, trace_id=trace_id, component="steadyhand",
                                            episode_id=records[0]["episode_id"])
    root = telemetry.records.get(records[0]["trace"]["span_id"])
    if root is None:
        raise TraceReplayMismatch("the episode's invoke_agent span is not in the span file", field="span_id",
                                  key="invoke_agent")
    parent = SpanContext(trace_id, root["parent_span_id"]) if root["parent_span_id"] is not None else None
    result = replay_episode(journal_path, tracing=SteadyhandTracing(telemetry, parent=parent), **options)
    audit = telemetry.require_clean()
    return {**audit, "status": result.status.value, "episode_id": result.episode_id}


__all__ = [
    "RecordedTelemetry",
    "TraceReplayMismatch",
    "journal_trace_id",
    "replay_traced_episode",
]
