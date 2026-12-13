"""Telltale value types: evidence classes, the stable outcome taxonomy, the journal correlation block, and ``SpanRecord``.

**Evidence.** ``EvidenceClass`` has Plumbline's two values, ``cpu_control`` (CPU gates, scripted models, fake
servers, manual clocks, fake envelopes) and ``live`` (a real model on real hardware). A CPU record copied anywhere is
still CPU evidence.

**Outcomes.** ``Outcome`` is closed. Only ``passed``, ``failed`` and ``setup_failure`` are agent outcomes that may
enter a success or goodput denominator. ``infrastructure``, ``telemetry_dropped``, ``telemetry_degraded``,
``incomplete`` (missing spans), ``insufficient_evidence``, ``not_run``, ``unsupported`` and ``did_not_fit`` are
listed with their reason codes and never counted as agent results. Reason codes are ``<outcome>[:<detail>...]``,
lower case and value free (``not_run:slo_not_approved``, ``not_run:missing_whetstone_artifact``).

**Correlation.** ``TraceCorrelation`` is the block a traced journal record carries: exactly ``trace_id`` (32 lower
hex, nonzero) and ``span_id`` (16 lower hex, nonzero).

**SpanRecord v1.** A closed, bounded JSON object with exactly ``SPAN_FIELDS``. ``duration_ns`` always comes from one
process's monotonic clock (``monotonic_process`` names it); wall times are for display and joining only and are never
subtracted across processes. ``clock_quality`` is ``monotonic`` (live, one process), ``manual`` (a CPU control's
manual clock), or ``resumed_segment`` (a span re-opened by resume, whose start is the resume time).
``recording_sha256`` chains each line of ``spans.jsonl`` to the previous one (``recording.py``). ``source`` names the
run/episode/team, the emitting component, and the span's structural ``key`` under its parent. ``dropped`` counts
attributes, events, and links refused by the bounds. ``check_span_record`` returns the first bad field.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from enum import Enum
from typing import Any

from . import semconv
from .context import check_span_key, is_span_id, is_trace_id

SPAN_SCHEMA_VERSION = 1
SPAN_FIELDS = (
    "schema_version", "trace_id", "span_id", "parent_span_id", "operation", "category", "span_kind", "status",
    "error_type", "start_wall_ns", "end_wall_ns", "duration_ns", "monotonic_process", "monotonic_start_ns",
    "monotonic_end_ns", "attributes", "links", "events", "resource", "source", "recording_sha256", "dropped",
    "clock_quality",
)
CLOCK_QUALITIES = ("monotonic", "manual", "resumed_segment")
SOURCE_FIELDS = ("run_id", "episode_id", "team_id", "component", "key")
COMPONENTS = ("steadyhand", "toolsmith", "waypoint", "switchboard", "plumbline", "telltale", "server")
DROPPED_FIELDS = ("attributes", "events", "links")
# Fields that differ on every run (timings and the chain); replay compares everything else.
VOLATILE_SPAN_FIELDS = frozenset({
    "start_wall_ns", "end_wall_ns", "duration_ns", "monotonic_process", "monotonic_start_ns", "monotonic_end_ns",
    "recording_sha256", "clock_quality",
})
ZERO_SHA256 = "0" * 64

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROCESS = re.compile(r"[a-z0-9][a-z0-9_.:-]{0,63}")
_IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")


class EvidenceClass(str, Enum):
    CPU_CONTROL = "cpu_control"
    LIVE = "live"


class Outcome(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    SETUP_FAILURE = "setup_failure"
    NOT_RUN = "not_run"
    UNSUPPORTED = "unsupported"
    DID_NOT_FIT = "did_not_fit"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INCOMPLETE = "incomplete"
    INFRASTRUCTURE = "infrastructure"
    TELEMETRY_DROPPED = "telemetry_dropped"
    TELEMETRY_DEGRADED = "telemetry_degraded"


AGENT_OUTCOMES = frozenset({Outcome.PASSED.value, Outcome.FAILED.value, Outcome.SETUP_FAILURE.value})
EXCLUDED_OUTCOMES = frozenset(item.value for item in Outcome) - AGENT_OUTCOMES
# The stable reason codes part 1 itself produces (later parts add theirs; any code still has to match the pattern).
REASON_CODES = (
    "not_run:slo_not_approved",
    "not_run:missing_whetstone_artifact",
    "not_run:live_gpu_pending",
    "unsupported:identity_mismatch",
    "unsupported:environment_mismatch",
    "unsupported:content_store_not_declared",
    "unsupported:separate_profile_required",
    "did_not_fit",
    "insufficient_evidence:missing_telemetry",
    "insufficient_evidence:missing_measurement",
    "incomplete:missing_spans",
    "telemetry_dropped:queue_full",
    "telemetry_degraded:exporter_unavailable",
    "telemetry_degraded:redaction_failed",
    "infrastructure:span_storage",
    "infrastructure:journal_storage",
)


class TelltaleError(RuntimeError):
    """A Telltale contract was broken; ``field`` names where, ``reason_code`` is stable."""

    def __init__(self, message: str, *, field: str | None = None, reason_code: str | None = None) -> None:
        super().__init__(f"{message} ({field})" if field else message)
        self.field = field
        self.reason_code = reason_code


def reason_outcome(code: str) -> str:
    """The outcome a reason code belongs to (its first segment); refuses a malformed code."""
    if not semconv.is_code(code):
        raise ValueError(f"not a stable reason code: {code!r}")
    head = code.split(":", 1)[0]
    if head not in {item.value for item in Outcome}:
        raise ValueError(f"reason code {code!r} does not start with an outcome")
    return head


def counts_as_agent_result(outcome: str) -> bool:
    return outcome in AGENT_OUTCOMES


# Correlation


def check_correlation(value: Any) -> dict[str, str]:
    """A journal correlation block, exactly ``{trace_id, span_id}``; ``ValueError`` otherwise."""
    if not isinstance(value, Mapping) or set(value) != {"trace_id", "span_id"}:
        raise ValueError("a correlation block has exactly trace_id and span_id")
    if not is_trace_id(value["trace_id"]) or not is_span_id(value["span_id"]):
        raise ValueError("trace_id is 32 and span_id 16 lower-case hex digits, both nonzero")
    return {"trace_id": value["trace_id"], "span_id": value["span_id"]}


# SpanRecord


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def chain_sha256(previous: str, record: Mapping[str, Any]) -> str:
    """The ``recording_sha256`` of ``record`` after ``previous`` (the record's own field excluded)."""
    body = {key: value for key, value in record.items() if key != "recording_sha256"}
    return hashlib.sha256(f"{previous}\n{canonical_json(body)}".encode()).hexdigest()


def semantic_span(record: Mapping[str, Any]) -> dict[str, Any]:
    """What replay compares: everything except timings, the chain, and volatile attributes."""
    value = {key: item for key, item in record.items() if key not in VOLATILE_SPAN_FIELDS}
    value["attributes"] = {name: item for name, item in dict(record.get("attributes") or {}).items()
                           if name not in semconv.VOLATILE_ATTRIBUTES}
    value["events"] = [{"name": event.get("name"), "attributes": event.get("attributes")}
                       for event in record.get("events") or []]
    return value


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _check_links(links: Any) -> str | None:
    if not isinstance(links, list) or len(links) > semconv.MAX_LINKS:
        return f"links is a list of at most {semconv.MAX_LINKS} links"
    for link in links:
        if not isinstance(link, dict) or set(link) != {"trace_id", "span_id", "attributes"}:
            return "a link has exactly trace_id, span_id and attributes"
        if not is_trace_id(link["trace_id"]) or not is_span_id(link["span_id"]):
            return "a link names a valid trace and span id"
        try:
            semconv.check_attributes(link["attributes"])
        except semconv.SemconvError as exc:
            return str(exc)
    return None


def _check_events(events: Any) -> str | None:
    if not isinstance(events, list) or len(events) > semconv.MAX_EVENTS:
        return f"events is a list of at most {semconv.MAX_EVENTS} events"
    for event in events:
        if not isinstance(event, dict) or set(event) != {"name", "time_ns", "attributes"}:
            return "an event has exactly name, time_ns and attributes"
        if not _count(event["time_ns"]):
            return "an event time is a non-negative integer"
        try:
            semconv.check_event(event["name"], event["attributes"])
        except semconv.SemconvError as exc:
            return str(exc)
    return None


def check_span_record(record: Any) -> tuple[str, str] | None:
    """The first bad field of a ``SpanRecord`` as ``(field, problem)``, or ``None``."""
    if not isinstance(record, dict):
        return "record", "a span record is a JSON object"
    keys = set(record)
    if keys != set(SPAN_FIELDS):
        missing, extra = sorted(set(SPAN_FIELDS) - keys), sorted(keys - set(SPAN_FIELDS))
        return "fields", f"missing {missing}" if missing else f"unexpected {extra}"
    if record["schema_version"] != SPAN_SCHEMA_VERSION:
        return "schema_version", f"schema_version must be {SPAN_SCHEMA_VERSION}"
    if not is_trace_id(record["trace_id"]):
        return "trace_id", "trace_id must be 32 lower-case hex digits, not all zero"
    if not is_span_id(record["span_id"]):
        return "span_id", "span_id must be 16 lower-case hex digits, not all zero"
    parent = record["parent_span_id"]
    if parent is not None and (not is_span_id(parent) or parent == record["span_id"]):
        return "parent_span_id", "parent_span_id is another valid span id or null"
    try:
        category = semconv.category_for(record["operation"], record["span_kind"])
    except semconv.SemconvError as exc:
        return exc.field, str(exc)
    if record["category"] != category:
        return "category", f"{record['operation']} ({record['span_kind']}) belongs to category {category}"
    if record["status"] not in semconv.SPAN_STATUSES:
        return "status", f"status is one of {semconv.SPAN_STATUSES}"
    error_type = record["error_type"]
    if (record["status"] == "error") != (error_type is not None):
        return "error_type", "an error span names its error_type; any other span has none"
    if error_type is not None and not semconv.is_code(error_type):
        return "error_type", "error_type is a stable lower-case code"
    for name in ("start_wall_ns", "end_wall_ns", "duration_ns", "monotonic_start_ns", "monotonic_end_ns"):
        if not _count(record[name]):
            return name, f"{name} must be a non-negative integer"
    if record["end_wall_ns"] < record["start_wall_ns"]:
        return "end_wall_ns", "a span cannot end before it starts"
    if record["monotonic_end_ns"] < record["monotonic_start_ns"]:
        return "monotonic_end_ns", "a span cannot end before it starts"
    if record["duration_ns"] != record["monotonic_end_ns"] - record["monotonic_start_ns"]:
        return "duration_ns", "duration_ns is the monotonic end minus the monotonic start of one process"
    if not isinstance(record["monotonic_process"], str) or not _PROCESS.fullmatch(record["monotonic_process"]):
        return "monotonic_process", "monotonic_process names one process's clock"
    try:
        semconv.check_attributes(record["attributes"])
        semconv.check_attributes(record["resource"], semconv.RESOURCE_ATTRIBUTES)
    except semconv.SemconvError as exc:
        return exc.field, str(exc)
    if record["attributes"].get("gen_ai.operation.name", record["operation"]) != record["operation"]:
        return "attributes", "gen_ai.operation.name must equal the span's operation"
    problem = _check_links(record["links"])
    if problem is not None:
        return "links", problem
    problem = _check_events(record["events"])
    if problem is not None:
        return "events", problem
    source = record["source"]
    if not isinstance(source, dict) or set(source) != set(SOURCE_FIELDS):
        return "source", f"source has exactly {list(SOURCE_FIELDS)}"
    for name in ("run_id", "episode_id", "team_id"):
        if source[name] is not None and (not isinstance(source[name], str) or not _IDENT.fullmatch(source[name])):
            return "source", f"source.{name} is a short identifier or null"
    if source["component"] not in COMPONENTS:
        return "source", f"source.component is one of {COMPONENTS}"
    try:
        check_span_key(source["key"])
    except ValueError:
        return "source", "source.key is the span's structural key"
    if not isinstance(record["recording_sha256"], str) or not _SHA256.fullmatch(record["recording_sha256"]):
        return "recording_sha256", "recording_sha256 is a sha256 hex digest"
    dropped = record["dropped"]
    if not isinstance(dropped, dict) or set(dropped) != set(DROPPED_FIELDS) or not all(_count(v) for v in dropped.values()):
        return "dropped", f"dropped counts exactly {list(DROPPED_FIELDS)}"
    if record["clock_quality"] not in CLOCK_QUALITIES:
        return "clock_quality", f"clock_quality is one of {CLOCK_QUALITIES}"
    return None


__all__ = [
    "AGENT_OUTCOMES",
    "CLOCK_QUALITIES",
    "COMPONENTS",
    "EXCLUDED_OUTCOMES",
    "EvidenceClass",
    "Outcome",
    "REASON_CODES",
    "SOURCE_FIELDS",
    "SPAN_FIELDS",
    "SPAN_SCHEMA_VERSION",
    "TelltaleError",
    "VOLATILE_SPAN_FIELDS",
    "ZERO_SHA256",
    "canonical_json",
    "chain_sha256",
    "check_correlation",
    "check_span_record",
    "counts_as_agent_result",
    "reason_outcome",
    "semantic_span",
]
