"""One append-only JSONL journal per episode, written through ``JsonlRecorder``.

Redaction stays inside ``JsonlRecorder``: keys such as ``authorization``,
``hf_token``, and ``local_key`` are replaced, and so is every secret value
passed in. ``HF_TOKEN`` and ``LOCAL_KEY`` from the environment are always
added to the secret list. Parallel episodes never share a file.

The event schema is frozen at ``JOURNAL_VERSION``. ``read_journal`` refuses
unknown events, unexpected or missing fields, and any gap or duplicate in
``seq``. Changing a field means bumping the version. Adding a new event type
does not: files written before it still read correctly (``injected_fault``
arrived in part 5 this way, the recovery events in part 6). An optional field
is written only when it differs from its default, which a reader assumes when
the field is absent (``recovery_policy`` defaults to ``typed_hint``).

Bulkhead's security events are added the same way: ``policy_decision``,
``approval_requested``, ``taint_transition``, ``sandbox_execution``, and
``egress_decision``. Their exact fields and value rules live in
``bulkhead.audit``; every value is checked both when a record is written and
when a journal is read (enum labels, hashes, bounds, and consistency, such as a
verdict matching its rule). They carry hashes, rule ids, labels, sizes, and
bounded details, never raw arguments, command lines, URLs, or secrets.
``episode_started`` carries a ``bulkhead`` summary only when Bulkhead is
enabled, so journals written without it are byte-for-byte unchanged.

Tidemark's context events are added the same way, and only on episodes run
with a context session: ``context_render`` (immediately before its
``model_turn``) and ``backend_timings`` (immediately after it).
``episode_started`` then carries a ``context`` block. Part 2 adds
``context_transition`` (written before ``context_render`` whenever the
session's state appends, drops, or compacts history; seqs name the journal
records involved) and optional PrefixLint and allowed-tool fields on
``context_render``. A part 1 record without them still reads. Their values are checked
on write and on read (hashes, non-negative counts, ordered dropped ranges). In
``backend_timings`` the counts, the measurement path, and the slot id compare
exactly; the milliseconds (``attempt_timings``, ``ttft_ms``, ``prompt_ms``,
``predicted_ms``, ``response_elapsed_ms``) are volatile. Missing values stay
null and never become zero. Journals written without a session are unchanged.

Tidemark part 3 adds ``observation_shaped``, written immediately after the
raw ``tool_result`` it shapes (``source_seq`` names that record, which must be
the one just before it) and before any ``taint_transition``. It carries
hashes, byte and real-token counts, bounded omitted ranges, the blob handle
and catalog revision, and bounded preview metadata, never the raw or shaped
payload (the ``tool_result`` and the shaped request history hold those). Every
field compares exactly in replay. An unshaped observation writes no event.

Tidemark part 4 adds ``compaction``: one record per compaction attempt, written
at a safe step boundary before that step's ``context_render``. A committed
record is the epoch's commit point (written and fsynced before the session
changes state); a failed one leaves the epoch unchanged and names the failure.
It carries the range, lineage links, prompt and schema versions, the request,
candidate, and accepted-summary hashes, the candidate's blob artifact handle,
the bounded accepted summary, per-entry verdicts with citations and literal
lists, counts, judge metrics, and usage, never source payloads or reasoning.
Everything except ``timings`` compares exactly in replay.

Tidemark part 6 adds two memory events, only on episodes whose session enables
memory tools. ``memory_operation`` is one record per memory tool attempt that
reached the memory backend (a write, supersession, forget, or search),
written after the call's ``policy_decision`` and before its ``policy_attempt``
or ``tool_result``: the outcome (``ok``, ``rejected``, ``error``), the
tool-level request hash, ids, revisions, refs, the stored trust, the store
configuration and embedding identity, the grant that authorized it, and a
bounded receipt of ids and revisions. It never holds a fact's text (the
journaled tool call and result already do, under the usual redaction).
``memory_retrieval`` is one record per automatic retrieval at a session or
epoch boundary, written before the ``context_render`` it affects: the trusted
query, the exact bounded result block placed in the pinned segment (replay
needs it, since the database may change), ids, revisions, score components,
the strongest untrusted source, and the taint before and after. Both compare
exactly in replay; neither has volatile fields.

Only genuinely variable fields are volatile: model and tool timings, and a
sandbox run's or egress decision's elapsed time, resource usage, and proxy
byte counts. Verdicts, rule ids, taint labels, request hashes, and every
observation compare exactly, so editing any of them is a ``ReplayMismatch``
naming the record and field.

Security records are evidence of what the control plane decided and what a
backend reported, not proof of enforcement. Replay re-derives the decisions and
serves recorded ``sandbox_execution`` results back, which shows the control
plane reproduces; it does not show that a kernel enforced anything. Only a live
run under the real backend (``steadyhand.replay.live_replay_report``) tests that.

A journal built with ``expected=`` records is in verify mode: each appended
record is compared with the recorded line at the same ``seq`` instead of
being written. Replay uses it with ``write=False``; resume uses it with
``write=True`` so events past the recorded prefix are appended.

Telltale part 3 adds ``guard_decision`` (only on episodes run with a guard
gateway): one record per guard verdict at a guard point, written after the
raw source it checks (the opening messages, a ``tool_result``, or the final
``model_turn``) and before any policy, taint, output, or memory action that
follows from it. Its fields and value rules live in ``bulkhead.guardrails``:
request and verdict hashes, the guard identity hash, the threshold id, the
point, verdict, status, reason, action, a redaction count, and a volatile
latency; never content. Journals written without a gateway are unchanged.

Telltale (opt-in tracing) adds one optional common field under the
optional-field rule, so ``JOURNAL_VERSION`` stays 1: with a correlation
provider bound (``correlation=`` or ``bind_correlation``), every record,
Bulkhead's security events included, carries ``trace`` = exactly
``{"trace_id": <32 lower hex>, "span_id": <16 lower hex>}`` (both nonzero),
naming the span active when it was written. It is checked on write and on
read and compared exactly in replay and resume (it is not volatile). Without
a provider no record has the field, so every existing journal, golden file,
manifest, and episode id is byte-for-byte unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from bulkhead import audit, guardrails
from toolsmith.artifacts import copy_file_atomic, copy_snapshot
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.recording import JsonlRecorder

from .context import PREFIX_FIELDS, RENDER_OK, RENDER_STATUSES
from .types import EpisodeStatus, ModelTurn, ToolResult

JOURNAL_VERSION = 1
ENVIRONMENT_SECRETS = ("HF_TOKEN", "LOCAL_KEY")
# Local runs write under the gitignored results/ tree. Colab passes /content/steadyhand.
LOCAL_JOURNAL_DIR = Path(__file__).resolve().parents[2] / "results" / "steadyhand"
_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")

COMMON_FIELDS = frozenset({"event", "episode_id", "seq", "recorded_at"})
# Telltale's optional correlation block, allowed on every event (see the module docstring).
CORRELATION_FIELD = "trace"
_TRACE_ID = re.compile(r"[0-9a-f]{32}")
_SPAN_ID = re.compile(r"[0-9a-f]{16}")


def check_correlation_block(value: Any) -> dict[str, str] | None:
    """``value`` as a correlation block, or ``None`` when it is not exactly ``{trace_id, span_id}`` (nonzero hex)."""
    if not isinstance(value, Mapping) or set(value) != {"trace_id", "span_id"}:
        return None
    trace_id, span_id = value["trace_id"], value["span_id"]
    if not (isinstance(trace_id, str) and _TRACE_ID.fullmatch(trace_id) and trace_id != "0" * 32):
        return None
    if not (isinstance(span_id, str) and _SPAN_ID.fullmatch(span_id) and span_id != "0" * 16):
        return None
    return {"trace_id": trace_id, "span_id": span_id}
EVENT_FIELDS: dict[str, frozenset[str]] = {
    "episode_started": frozenset({
        "journal_version", "settings", "fixture_sha256", "store_sha256", "budgets",
        "guard_limit", "paraphrase_final", "tool_names", "schema_sha256", "policy_sha256",
        "messages",
    }),
    "budget_checked": frozenset({
        "step", "steps", "prompt_tokens", "completion_tokens", "elapsed_s", "budgets",
        "exhausted", "slot_overflow",
    }),
    "model_turn": frozenset({
        "step", "kind", "assistant_message", "usage", "error_code", "error_message",
        "raw_output", "repair_attempts", "elapsed_s", "messages_sha256", "tool_choice",
    }),
    "tool_result": frozenset({
        "step", "tool_call_id", "tool", "arguments", "arguments_sha256", "ok",
        "handler_called", "content", "elapsed_s",
    }),
    "observation": frozenset({"step", "role", "content", "observation"}),
    "guard_tripped": frozenset({
        "step", "action", "tool", "tool_call_id", "arguments", "call_hash", "count",
        "limit", "last_outcome",
    }),
    "escalated": frozenset({"step", "reason"}),
    # Policy-layer calls made by a recovery strategy (retry, verify, switch).
    "policy_attempt": frozenset({
        "step", "tool_call_id", "purpose", "tool", "arguments", "ok", "error_type",
        "handler_called", "idempotency_key", "waited_s",
    }),
    "sanity_checked": frozenset({"step", "tool_call_id", "tool", "passed", "problem"}),
    # Bulkhead security events (policy_decision, approval_requested, taint_transition,
    # sandbox_execution, egress_decision); fields and value rules come from bulkhead.audit.
    **{event: frozenset(fields) for event, fields in audit.SECURITY_EVENT_FIELDS.items()},
    # Telltale part 3: one guard verdict (fields and value rules from bulkhead.guardrails).
    **{event: frozenset(fields) for event, fields in guardrails.GUARD_EVENT_FIELDS.items()},
    "recovery": frozenset({"step", "tool_call_id", "tool", "strategy", "recovered_by", "escalated"}),
    # Tool-side faults only. Model-output failures stay on model_turn.
    "injected_fault": frozenset({
        "step", "tool", "tool_call_id", "call_index", "mode", "pinned_mode", "committed",
        "error_type", "note", "via", "schedule_sha256",
    }),
    "episode_finished": frozenset({
        "status", "steps", "final_content", "prompt_tokens", "completion_tokens",
        "error_code", "error_message", "store_sha256",
    }),
    # Tidemark context events (only with a context session; see steadyhand.context).
    "context_render": frozenset({
        "step", "epoch", "strategy", "status", "detail", "context_config_sha256", "messages_sha256",
        "prompt_sha256", "prompt_token_ids_sha256", "rendered_prompt_tokens", "segment_budgets",
        "segment_tokens", "max_tokens", "slot_headroom", "epoch_start_seq", "history_end_seq",
        "recitation_sha256", "tool_schema_sha256", "compaction_pending", "dropped_ranges",
    }),
    "context_transition": frozenset({
        "step", "transition", "epoch_before", "epoch_after", "history_start_seq", "history_end_seq",
        "appended_seqs", "dropped_seqs", "reason", "state_sha256",
    }),
    "backend_timings": frozenset({
        "step", "attempt_metrics", "attempt_timings", "rendered_prompt_tokens", "prompt_evaluated_tokens",
        "reused_tokens", "cache_reuse_fraction", "cache_status", "ttft_ms", "prompt_ms", "predicted_ms",
        "response_elapsed_ms", "slot_id", "measurement_path",
    }),
    # Tidemark part 3: one observation shaped at arrival (immediately after its tool_result).
    "observation_shaped": frozenset({
        "step", "source_seq", "tool_call_id", "tool", "reducer", "raw_content_sha256", "shaped_content_sha256",
        "raw_bytes", "shaped_bytes", "raw_tokens", "shaped_tokens", "omitted_ranges", "blob_handle", "blob_bytes",
        "blob_parts", "catalog_revision", "preview_metadata",
    }),
    # Tidemark part 4: one compaction attempt (committed: the epoch commit point; failed: the state is unchanged).
    "compaction": frozenset({
        "step", "outcome", "failure", "trigger", "epoch_before", "epoch_after", "epoch_id", "previous_epoch_id",
        "parent_compaction_seq", "source_start_seq", "compacted_through_seq", "compactor_prompt_version",
        "summary_schema_version", "check_mode", "request_sha256", "candidate_sha256", "candidate_artifact_handle",
        "candidate_bytes", "accepted_summary", "accepted_sha256", "entry_results", "unsupported_before",
        "unsupported_after", "dropped_entry_counts", "judge_metrics", "usage", "timings", "context_config_sha256",
        "state_sha256",
    }),
    # Tidemark part 6: one memory tool attempt that reached the memory backend, and one boundary retrieval.
    "memory_operation": frozenset({
        "step", "tool_call_id", "via", "operation", "outcome", "error", "request_sha256", "namespace", "memory_id",
        "family_id", "revision_before", "revision_after", "source_refs", "content_trust", "supersedes",
        "result_sha256", "store_config_sha256", "embedding_identity", "mutation_sequence", "approval_grant_id",
        "created_at", "receipt",
    }),
    "memory_retrieval": frozenset({
        "step", "purpose", "query", "query_sha256", "ranking_config_sha256", "result_block", "result_block_sha256",
        "memory_ids", "revisions", "score_components", "strongest_untrusted_source", "catalog_revision",
        "taint_before", "taint_after",
    }),
}
CONTEXT_EVENTS = frozenset({"context_render", "backend_timings", "context_transition", "observation_shaped", "compaction"})
MEMORY_EVENTS = frozenset({"memory_operation", "memory_retrieval"})
MEMORY_OPERATIONS = ("write", "supersede", "forget", "search")
MEMORY_OUTCOMES = ("ok", "rejected", "error")
MEMORY_VIAS = ("model", "policy")
RETRIEVAL_PURPOSES = ("session_start", "epoch")
TRUST_LABELS = ("trusted", "untrusted")
MAX_MEMORY_RECEIPT_BYTES = 4096
MAX_RESULT_BLOCK_BYTES = 32 * 1024
MAX_MEMORY_REFS = 16
MAX_RETRIEVED = 20
_MEMORY_ID = re.compile(r"mem_[0-9a-f]{32}")
_FAMILY_ID = re.compile(r"fam_[0-9a-f]{32}")
_MEMORY_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}:(0|[1-9][0-9]{0,9})")
_UTC_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
# Bounds and labels for compaction evidence: hashes, refs, verdicts, and a bounded accepted summary, never sources.
COMPACTION_OUTCOMES = ("committed", "failed")
COMPACTION_TRIGGERS = ("soft", "hard", "scheduled")
COMPACTION_FAILURES = (
    "compactor_unavailable", "candidate_invalid", "candidate_truncated", "no_supported_goal",
    "compaction_budget_exhausted", "artifact_unavailable",
)
COMPACTION_CHECK_MODES = ("full", "lexical", "structural")
ENTRY_VERDICTS = (
    "supported", "unchecked", "unsupported", "uncited", "invalid_ref", "judge_unavailable", "contradictory",
    "over_limit", "duplicate", "budget_dropped",
)
JUDGE_ANSWER_STATUSES = ("ok", "malformed", "unavailable", "timeout", "truncated")
ENTRY_RESULT_KEYS = frozenset({
    "entry_path", "entry_key", "verdict", "reason", "src", "matched_literals", "missing_literals", "judge",
})
MAX_ENTRY_RESULTS = 64
MAX_ENTRY_STRINGS = 16
MAX_ENTRY_STRING_CHARS = 200
MAX_ACCEPTED_SUMMARY_BYTES = 64 * 1024
_EPOCH_ID = re.compile(r"epoch-[0-9a-f]{24}")
_ENTRY_PATH = re.compile(r"/(goal|(state|decisions|failed_attempts|open_items|handles)/(0|[1-9][0-9]*))")
# Bounds on observation_shaped evidence: it describes a payload, it never carries one.
MAX_OMITTED_RANGES = 64
MAX_PREVIEW_METADATA_BYTES = 4096
_BLOB_HANDLE = re.compile(r"blob://sha256:[0-9a-f]{64}")
OMITTED_RANGE_KEYS = frozenset({"part", "lines", "bytes", "items", "pointer", "count", "chars"})
TRANSITIONS = ("start", "append", "truncate", "epoch")
LINT_STATUSES = ("cold_start", "expected_append", "expected_tail_only", "expected_epoch", "violation")
# Fields an event carries in exactly one of its forms.
ONE_OF_FIELDS: dict[str, frozenset[str]] = {"tool_result": frozenset({"value", "error"})}
# Fields written only when they differ from the default a reader assumes.
OPTIONAL_FIELDS: dict[str, dict[str, Any]] = {
    "episode_started": {"recovery_policy": "typed_hint", "bulkhead": None, "context": None},
    # Optional evidence (Tidemark part 2): PrefixLint fields and a request-local tool subset.
    "context_render": {"lint": None, "allowed_tool_names": None, **{name: None for name in PREFIX_FIELDS}},
}
# Timing differs on every run, so it never takes part in replay equality.
VOLATILE_FIELDS: dict[str, frozenset[str]] = {
    "model_turn": frozenset({"elapsed_s"}),
    "tool_result": frozenset({"elapsed_s"}),
    "backend_timings": frozenset({"attempt_timings", "ttft_ms", "prompt_ms", "predicted_ms", "response_elapsed_ms"}),
    "compaction": frozenset({"timings"}),
    **audit.VOLATILE_SECURITY_FIELDS,
    **guardrails.VOLATILE_GUARD_FIELDS,
}


class ReplayMismatch(RuntimeError):
    """The code no longer reproduces the recorded episode, or the journal is not replayable."""

    def __init__(self, message: str, *, seq: int | None = None, field: str | None = None) -> None:
        location = []
        if seq is not None:
            location.append(f"seq {seq}")
        if field is not None:
            location.append(f"field {field}")
        super().__init__(f"{message} ({', '.join(location)})" if location else message)
        self.seq = seq
        self.field = field


class JournalFormatError(ReplayMismatch):
    """The file is not a well-formed journal of the current version."""


def new_episode_id() -> str:
    """A random id for an ad-hoc episode (claimed episodes derive theirs from the manifest)."""
    return f"ep_{uuid.uuid4().hex[:16]}"


def manifest_path_for(journal_path: str | Path) -> Path:
    """``<episode_id>.manifest.json`` beside ``<episode_id>.jsonl``."""
    path = Path(journal_path)
    return path.with_name(f"{path.stem}.manifest.json")


def comparable(record: Mapping[str, Any]) -> dict[str, Any]:
    """The part of a record replay compares: everything except timestamps and timings."""
    ignored = {"recorded_at"} | VOLATILE_FIELDS.get(str(record.get("event")), frozenset())
    return {key: value for key, value in record.items() if key not in ignored}


def first_difference(expected: Any, actual: Any, path: str = "") -> str | None:
    """A JSON-Pointer-like path to the first place two JSON values differ, or None."""
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        for key in sorted(set(expected) | set(actual)):
            if key not in expected or key not in actual:
                return f"{path}/{key}"
            found = first_difference(expected[key], actual[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return path or "/"
        for index, (left, right) in enumerate(zip(expected, actual)):
            found = first_difference(left, right, f"{path}/{index}")
            if found is not None:
                return found
        return None
    if type(expected) is not type(actual) or expected != actual:
        return path or "/"
    return None


def read_journal(path: str | Path, *, allow_torn_tail: bool = False) -> list[dict[str, Any]]:
    """Parse and check a journal. ``allow_torn_tail`` drops an unterminated last line (resume only)."""
    text = Path(path).read_text(encoding="utf-8")
    lines = text.split("\n")
    tail = lines.pop()  # "" when the file ends with a newline
    if tail:
        if not allow_torn_tail:
            raise JournalFormatError(f"{path} ends with an unterminated line", seq=len(lines))
    records = []
    for index, line in enumerate(lines):
        try:
            record = strict_json_loads(line)
        except StrictJSONError as exc:
            raise JournalFormatError(f"{path} line {index + 1} is not strict JSON: {exc}", seq=index) from exc
        if not isinstance(record, dict):
            raise JournalFormatError(f"{path} line {index + 1} is not a JSON object", seq=index)
        check_record(record, index)
        records.append(record)
    if not records:
        raise JournalFormatError(f"{path} has no events")
    if records[0]["event"] != "episode_started":
        raise JournalFormatError("A journal must start with episode_started", seq=0, field="event")
    version = records[0].get("journal_version")
    if version != JOURNAL_VERSION:
        raise JournalFormatError(
            f"Journal version {version!r} is not {JOURNAL_VERSION}", seq=0, field="journal_version"
        )
    episode_ids = {record["episode_id"] for record in records}
    if len(episode_ids) != 1:
        raise JournalFormatError(f"A journal holds one episode, found {sorted(episode_ids)}", field="episode_id")
    return records


def check_record(record: Mapping[str, Any], expected_seq: int) -> None:
    """Check one record against the frozen schema: a known event, the next seq, exactly its fields."""
    event = record.get("event")
    if event not in EVENT_FIELDS:
        raise JournalFormatError(f"Unknown journal event {event!r}", seq=expected_seq, field="event")
    if record.get("seq") != expected_seq:
        raise JournalFormatError(
            f"Expected seq {expected_seq}, found {record.get('seq')!r}; seq must have no gaps or duplicates",
            seq=expected_seq,
            field="seq",
        )
    required = COMMON_FIELDS | EVENT_FIELDS[event]
    one_of = ONE_OF_FIELDS.get(event, frozenset())
    optional = set(OPTIONAL_FIELDS.get(event, {})) | {CORRELATION_FIELD}
    keys = set(record)
    if CORRELATION_FIELD in record and check_correlation_block(record[CORRELATION_FIELD]) is None:
        raise JournalFormatError(
            "trace must be exactly {trace_id, span_id} with nonzero lower-case hex ids",
            seq=expected_seq,
            field=CORRELATION_FIELD,
        )
    missing = required - keys
    unexpected = keys - required - one_of - optional
    if missing or unexpected:
        problem = f"missing {sorted(missing)}" if missing else f"unexpected {sorted(unexpected)}"
        raise JournalFormatError(f"{event} has {problem}", seq=expected_seq, field="fields")
    if one_of and len(keys & one_of) != 1:
        raise JournalFormatError(f"{event} needs exactly one of {sorted(one_of)}", seq=expected_seq, field="fields")
    if event in audit.SECURITY_EVENT_FIELDS:
        try:
            audit.validate(event, {name: record[name] for name in EVENT_FIELDS[event]})
        except audit.AuditError as exc:
            raise JournalFormatError(f"{event}: {exc}", seq=expected_seq, field=exc.field) from None
    if event in guardrails.GUARD_EVENT_FIELDS:
        try:
            guardrails.validate_guard_event(event, {name: record[name] for name in EVENT_FIELDS[event]})
        except audit.AuditError as exc:
            raise JournalFormatError(f"{event}: {exc}", seq=expected_seq, field=exc.field) from None
        if record["source_seq"] >= expected_seq:
            raise JournalFormatError("guard_decision follows the raw source it checks", seq=expected_seq, field="source_seq")
    if event in CONTEXT_EVENTS:
        problem = check_context_values(event, record)
        if problem is not None:
            raise JournalFormatError(f"{event}: {problem[1]}", seq=expected_seq, field=problem[0])
    if event in MEMORY_EVENTS:
        problem = check_memory_values(event, record)
        if problem is not None:
            raise JournalFormatError(f"{event}: {problem[1]}", seq=expected_seq, field=problem[0])
    if event == "observation_shaped" and record["source_seq"] != expected_seq - 1:
        raise JournalFormatError(
            "observation_shaped must immediately follow the tool_result it shapes", seq=expected_seq, field="source_seq",
        )


_SHA256 = re.compile(r"[0-9a-f]{64}")
MEASUREMENT_PATHS = ("buffered_stream", "unavailable")


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _optional_count(value: Any) -> bool:
    return value is None or _count(value)


def _optional_ms(value: Any) -> bool:
    return value is None or (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value == value and 0 <= value < float("inf")
    )


def _optional_hash(value: Any) -> bool:
    return value is None or (isinstance(value, str) and bool(_SHA256.fullmatch(value)))


def _span(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and all(_count(item) for item in value) and value[0] <= value[1]


def check_observation_values(record: Mapping[str, Any]) -> tuple[str, str] | None:
    """The first bad value in an ``observation_shaped`` record, as ``(field, problem)``, or None."""
    for name in ("source_seq", "raw_bytes", "shaped_bytes", "raw_tokens", "shaped_tokens"):
        if not _count(record[name]):
            return name, f"{name} must be a non-negative integer"
    for name in ("tool_call_id", "tool", "reducer"):
        if not isinstance(record[name], str) or not record[name]:
            return name, f"{name} must be a non-empty string"
    for name in ("raw_content_sha256", "shaped_content_sha256"):
        if record[name] is None or not _optional_hash(record[name]):
            return name, f"{name} must be a sha256 hex digest"
    ranges = record["omitted_ranges"]
    if not isinstance(ranges, list) or len(ranges) > MAX_OMITTED_RANGES:
        return "omitted_ranges", f"omitted_ranges must be a list of at most {MAX_OMITTED_RANGES} ranges"
    for item in ranges:
        if not isinstance(item, dict) or not item or set(item) - OMITTED_RANGE_KEYS:
            return "omitted_ranges", f"each omitted range is an object with keys from {sorted(OMITTED_RANGE_KEYS)}"
        if any(name in item and not _span(item[name]) for name in ("lines", "bytes", "items", "chars")):
            return "omitted_ranges", "lines, bytes, items, and chars are [start, end] pairs with start <= end"
        if "count" in item and not _count(item["count"]):
            return "omitted_ranges", "count must be a non-negative integer"
        if any(name in item and not isinstance(item[name], str) for name in ("part", "pointer")):
            return "omitted_ranges", "part and pointer must be strings"
    parts = record["blob_parts"]
    if not isinstance(parts, list) or not all(
        isinstance(part, dict) and set(part) == {"part", "handle", "bytes"} and isinstance(part["part"], str)
        and isinstance(part["handle"], str) and bool(_BLOB_HANDLE.fullmatch(part["handle"])) and _count(part["bytes"])
        for part in parts
    ):
        return "blob_parts", "blob_parts holds {part, handle, bytes} objects with full sha256 handles"
    handle, size, revision = record["blob_handle"], record["blob_bytes"], record["catalog_revision"]
    if parts:
        if handle != parts[0]["handle"] or size != parts[0]["bytes"]:
            return "blob_handle", "blob_handle and blob_bytes name the first blob part"
        if not _count(revision):
            return "catalog_revision", "a shaped observation with a blob names its catalog revision"
    elif handle is not None or size is not None or revision is not None:
        return "blob_handle", "without blob parts, blob_handle, blob_bytes, and catalog_revision are null"
    metadata = record["preview_metadata"]
    if not isinstance(metadata, dict):
        return "preview_metadata", "preview_metadata must be an object"
    try:
        size_bytes = len(json.dumps(metadata, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8"))
    except (TypeError, ValueError):
        return "preview_metadata", "preview_metadata must be plain JSON"
    if size_bytes > MAX_PREVIEW_METADATA_BYTES:
        return "preview_metadata", f"preview_metadata must stay under {MAX_PREVIEW_METADATA_BYTES} bytes"
    return None


def _bounded_strings(value: Any) -> bool:
    return isinstance(value, list) and len(value) <= MAX_ENTRY_STRINGS and all(
        isinstance(item, str) and len(item) <= MAX_ENTRY_STRING_CHARS for item in value)


def _check_entry_result(item: Any) -> str | None:
    if not isinstance(item, dict) or set(item) != ENTRY_RESULT_KEYS:
        return f"each entry result has exactly {sorted(ENTRY_RESULT_KEYS)}"
    if not isinstance(item["entry_path"], str) or not _ENTRY_PATH.fullmatch(item["entry_path"]):
        return "entry_path must point at the goal or a list entry"
    if not isinstance(item["entry_key"], str) or not _SHA256.fullmatch(item["entry_key"]):
        return "entry_key must be a sha256 hex digest"
    if item["verdict"] not in ENTRY_VERDICTS:
        return f"unknown verdict {item['verdict']!r}"
    if not isinstance(item["reason"], str) or not 0 < len(item["reason"]) <= 64:
        return "reason must be a short non-empty code"
    for name in ("src", "matched_literals", "missing_literals"):
        if not _bounded_strings(item[name]):
            return f"{name} holds at most {MAX_ENTRY_STRINGS} strings of {MAX_ENTRY_STRING_CHARS} characters"
    judge = item["judge"]
    if judge is not None:
        if not isinstance(judge, dict) or set(judge) != {"answer", "status", "prompt_tokens", "completion_tokens"}:
            return "judge is null or {answer, status, prompt_tokens, completion_tokens}"
        if judge["status"] not in JUDGE_ANSWER_STATUSES or (judge["status"] == "ok") != (judge["answer"] in ("yes", "no")):
            return "a judge answer is yes or no exactly when its status is ok"
        if judge["status"] != "ok" and judge["answer"] is not None:
            return "a failed judge call has no answer"
        if not _count(judge["prompt_tokens"]) or not _count(judge["completion_tokens"]):
            return "judge token counts must be non-negative integers"
    return None


def check_compaction_values(record: Mapping[str, Any]) -> tuple[str, str] | None:
    """The first bad value in a ``compaction`` record, as ``(field, problem)``, or None."""
    outcome, failure = record["outcome"], record["failure"]
    if outcome not in COMPACTION_OUTCOMES:
        return "outcome", f"unknown outcome {outcome!r}"
    committed = outcome == "committed"
    if committed != (failure is None) or (failure is not None and failure not in COMPACTION_FAILURES):
        return "failure", "a committed compaction has no failure; a failed one names a known failure"
    if record["trigger"] not in COMPACTION_TRIGGERS:
        return "trigger", f"unknown trigger {record['trigger']!r}"
    for name in ("epoch_before", "epoch_after", "source_start_seq", "compacted_through_seq"):
        if not _count(record[name]):
            return name, f"{name} must be a non-negative integer"
    if record["epoch_after"] != record["epoch_before"] + (1 if committed else 0):
        return "epoch_after", "a committed compaction advances the epoch by one; a failed one leaves it"
    if record["source_start_seq"] > record["compacted_through_seq"]:
        return "compacted_through_seq", "the compacted range must not end before it starts"
    epoch_id = record["epoch_id"]
    if committed != (isinstance(epoch_id, str) and bool(_EPOCH_ID.fullmatch(epoch_id))) or (not committed and epoch_id is not None):
        return "epoch_id", "a committed compaction names its derived epoch id; a failed one has none"
    previous = record["previous_epoch_id"]
    if previous is not None and not (isinstance(previous, str) and _EPOCH_ID.fullmatch(previous)):
        return "previous_epoch_id", "previous_epoch_id must be an epoch id or null"
    if (previous is None) != (record["parent_compaction_seq"] is None) or not _optional_count(record["parent_compaction_seq"]):
        return "parent_compaction_seq", "the parent compaction seq and the previous epoch id are both set or both null"
    if not isinstance(record["compactor_prompt_version"], str) or not record["compactor_prompt_version"]:
        return "compactor_prompt_version", "compactor_prompt_version must be a non-empty string"
    if not _count(record["summary_schema_version"]) or record["summary_schema_version"] < 1:
        return "summary_schema_version", "summary_schema_version must be a positive integer"
    if record["check_mode"] not in COMPACTION_CHECK_MODES:
        return "check_mode", f"unknown check mode {record['check_mode']!r}"
    for name in ("request_sha256", "context_config_sha256", "state_sha256"):
        if record[name] is None or not _optional_hash(record[name]):
            return name, f"{name} must be a sha256 hex digest"
    handle, size, digest = record["candidate_artifact_handle"], record["candidate_bytes"], record["candidate_sha256"]
    if not _optional_hash(digest):
        return "candidate_sha256", "candidate_sha256 must be a sha256 hex digest or null"
    if handle is not None and not (isinstance(handle, str) and _BLOB_HANDLE.fullmatch(handle)):
        return "candidate_artifact_handle", "candidate_artifact_handle must be a full blob handle or null"
    if (handle is None) != (size is None) or not _optional_count(size) or (handle is not None and digest is None):
        return "candidate_bytes", "an artifact handle comes with its byte count and candidate hash"
    summary, summary_sha = record["accepted_summary"], record["accepted_sha256"]
    if committed != isinstance(summary, dict) or (not committed and summary is not None):
        return "accepted_summary", "a committed compaction carries its accepted summary; a failed one has none"
    if (summary is None) != (summary_sha is None) or not _optional_hash(summary_sha):
        return "accepted_sha256", "accepted_sha256 hashes the accepted summary (null without one)"
    if summary is not None:
        try:
            size_bytes = len(json.dumps(summary, ensure_ascii=False, allow_nan=False, sort_keys=True).encode("utf-8"))
        except (TypeError, ValueError):
            return "accepted_summary", "accepted_summary must be plain, finite JSON"
        if size_bytes > MAX_ACCEPTED_SUMMARY_BYTES or "goal" not in summary:
            return "accepted_summary", f"accepted_summary needs a goal and stays under {MAX_ACCEPTED_SUMMARY_BYTES} bytes"
    results = record["entry_results"]
    if not isinstance(results, list) or len(results) > MAX_ENTRY_RESULTS:
        return "entry_results", f"entry_results holds at most {MAX_ENTRY_RESULTS} results"
    for item in results:
        problem = _check_entry_result(item)
        if problem is not None:
            return "entry_results", problem
    for name in ("unsupported_before", "unsupported_after"):
        if not _count(record[name]):
            return name, f"{name} must be a non-negative integer"
    for name in ("dropped_entry_counts", "judge_metrics"):
        value = record[name]
        if not isinstance(value, dict) or not all(isinstance(k, str) and _count(v) for k, v in value.items()):
            return name, f"{name} must map names to non-negative integers"
    usage = record["usage"]
    if not isinstance(usage, dict) or usage.get("purpose") != "compaction" or not all(
            _count(usage.get(name)) for name in ("prompt_tokens", "completion_tokens")):
        return "usage", "usage has purpose 'compaction' and non-negative token counts"
    timings = record["timings"]
    if not isinstance(timings, dict) or not all(isinstance(k, str) and _optional_ms(v) and v is not None
                                                for k, v in timings.items()):
        return "timings", "timings maps names to non-negative milliseconds"
    return None


def _bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode())


def _optional_pattern(value: Any, pattern: re.Pattern[str]) -> bool:
    return value is None or (isinstance(value, str) and bool(pattern.fullmatch(value)))


def _refs(value: Any) -> bool:
    return (isinstance(value, list) and len(value) <= MAX_MEMORY_REFS
            and all(isinstance(ref, str) and _MEMORY_REF.fullmatch(ref) for ref in value))


def check_memory_values(event: str, record: Mapping[str, Any]) -> tuple[str, str] | None:
    """The first bad value in a Tidemark memory record, as ``(field, problem)``, or None.

    Memory records carry hashes, ids, revisions, refs, labels, and bounded receipts or result blocks;
    ``memory_operation`` never carries a fact's text.
    """
    if not _count(record.get("step")):
        return "step", "step must be a non-negative integer"
    if event == "memory_retrieval":
        if record["purpose"] not in RETRIEVAL_PURPOSES:
            return "purpose", f"unknown purpose {record['purpose']!r}"
        if not isinstance(record["query"], str) or not record["query"].strip() or len(record["query"]) > 1000:
            return "query", "query must be a non-empty string of at most 1000 characters"
        for name in ("query_sha256", "ranking_config_sha256", "result_block_sha256"):
            if record[name] is None or not _optional_hash(record[name]):
                return name, f"{name} must be a sha256 hex digest"
        block = record["result_block"]
        if not isinstance(block, dict) or not isinstance(block.get("items"), list) or not isinstance(block.get("untrusted"), bool):
            return "result_block", "result_block must be a canonical block with items and an untrusted flag"
        if _bytes(block) > MAX_RESULT_BLOCK_BYTES:
            return "result_block", f"result_block must be at most {MAX_RESULT_BLOCK_BYTES} bytes"
        canonical = json.dumps(block, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if hashlib.sha256(canonical.encode("utf-8")).hexdigest() != record["result_block_sha256"]:
            return "result_block_sha256", "result_block_sha256 does not match result_block"
        ids, revisions, scores = record["memory_ids"], record["revisions"], record["score_components"]
        if not isinstance(ids, list) or len(ids) > MAX_RETRIEVED or not all(_optional_pattern(i, _MEMORY_ID) and i for i in ids):
            return "memory_ids", f"memory_ids must be at most {MAX_RETRIEVED} memory ids"
        if not isinstance(revisions, list) or len(revisions) != len(ids) or not all(_count(r) and r >= 1 for r in revisions):
            return "revisions", "revisions must hold one positive revision per memory id"
        if not isinstance(scores, list) or len(scores) != len(ids) or not all(isinstance(item, dict) for item in scores):
            return "score_components", "score_components must hold one object per memory id"
        if not _optional_pattern(record["strongest_untrusted_source"], _MEMORY_ID):
            return "strongest_untrusted_source", "strongest_untrusted_source must be a memory id or null"
        if not _count(record["catalog_revision"]):
            return "catalog_revision", "catalog_revision must be a non-negative integer"
        for name in ("taint_before", "taint_after"):
            if record[name] is not None and record[name] not in TRUST_LABELS:
                return name, f"{name} must be trusted, untrusted, or null"
        if (record["taint_before"] is None) != (record["taint_after"] is None):
            return "taint_after", "taint is recorded on both sides or on neither"
        if record["taint_before"] == "untrusted" and record["taint_after"] != "untrusted":
            return "taint_after", "taint never decreases"
        if block["untrusted"] and record["taint_before"] is not None and record["taint_after"] != "untrusted":
            return "taint_after", "an untrusted result block taints the episode"
        return None
    # memory_operation
    if record["via"] not in MEMORY_VIAS:
        return "via", f"via must be one of {MEMORY_VIAS}"
    if record["operation"] not in MEMORY_OPERATIONS:
        return "operation", f"unknown operation {record['operation']!r}"
    if record["outcome"] not in MEMORY_OUTCOMES:
        return "outcome", f"unknown outcome {record['outcome']!r}"
    ok = record["outcome"] == "ok"
    error = record["error"]
    if ok != (error is None):
        return "error", "an ok operation has no error; a rejected or failed one names it"
    if error is not None and not (
        isinstance(error, dict) and isinstance(error.get("type"), str) and isinstance(error.get("problem"), str)
        and len(error["problem"]) <= 300 and _bytes(error) <= 1024
    ):
        return "error", "error must be a bounded object with a type and a problem"
    for name in ("request_sha256", "store_config_sha256"):
        if record[name] is None or not _optional_hash(record[name]):
            return name, f"{name} must be a sha256 hex digest"
    for name in ("result_sha256", "embedding_identity"):
        if not _optional_hash(record[name]):
            return name, f"{name} must be a sha256 hex digest or null"
    if ok != (record["result_sha256"] is not None):
        return "result_sha256", "an ok operation hashes its result; a failed one has none"
    if not isinstance(record["namespace"], str) or not record["namespace"]:
        return "namespace", "namespace must be a non-empty string"
    for name, pattern in (("memory_id", _MEMORY_ID), ("supersedes", _MEMORY_ID), ("family_id", _FAMILY_ID)):
        if not _optional_pattern(record[name], pattern):
            return name, f"{name} must be a {name.split('_')[0]} id or null"
    for name in ("revision_before", "revision_after", "mutation_sequence"):
        if not _optional_count(record[name]):
            return name, f"{name} must be a non-negative integer or null"
    if ok and (record["revision_before"] is None or record["revision_after"] is None):
        return "revision_after", "an ok operation records the store revision before and after"
    if record["revision_before"] is not None and record["revision_after"] is not None and (
            record["revision_after"] < record["revision_before"]):
        return "revision_after", "the store revision never goes back"
    if record["operation"] == "search" and record["revision_after"] != record["revision_before"]:
        return "revision_after", "a search changes nothing"
    if not _refs(record["source_refs"]):
        return "source_refs", f"source_refs must be at most {MAX_MEMORY_REFS} <episode_id>:<seq> refs"
    if record["content_trust"] is not None and record["content_trust"] not in TRUST_LABELS:
        return "content_trust", "content_trust must be trusted, untrusted, or null"
    if record["approval_grant_id"] is not None and (not isinstance(record["approval_grant_id"], str) or not record["approval_grant_id"]):
        return "approval_grant_id", "approval_grant_id must be a non-empty string or null"
    if not _optional_pattern(record["created_at"], _UTC_TIME):
        return "created_at", "created_at must be a canonical UTC time or null"
    receipt = record["receipt"]
    if ok != isinstance(receipt, dict) or (receipt is not None and not isinstance(receipt, dict)):
        return "receipt", "an ok operation has a receipt object; a failed one has none"
    if receipt is not None:
        if _bytes(receipt) > MAX_MEMORY_RECEIPT_BYTES:
            return "receipt", f"receipt must be at most {MAX_MEMORY_RECEIPT_BYTES} bytes"
        if "value" in receipt or "key_variants" in receipt:
            return "receipt", "a receipt never holds fact text"
    return None


def check_context_values(event: str, record: Mapping[str, Any]) -> tuple[str, str] | None:
    """The first bad value in a Tidemark context record, as ``(field, problem)``, or None."""
    if not _count(record.get("step")):
        return "step", "step must be a non-negative integer"
    if event == "observation_shaped":
        return check_observation_values(record)
    if event == "compaction":
        return check_compaction_values(record)
    if event == "context_transition":
        if record["transition"] not in TRANSITIONS:
            return "transition", f"unknown transition {record['transition']!r}"
        for name in ("epoch_before", "epoch_after"):
            if not _count(record[name]):
                return name, f"{name} must be a non-negative integer"
        if record["epoch_after"] < record["epoch_before"]:
            return "epoch_after", "an epoch never goes back"
        for name in ("history_start_seq", "history_end_seq"):
            if not _optional_count(record[name]):
                return name, f"{name} must be a non-negative integer or null"
        for name in ("appended_seqs", "dropped_seqs"):
            value = record[name]
            if not isinstance(value, list) or not all(_count(item) for item in value) or value != sorted(set(value)):
                return name, f"{name} must be sorted, unique, non-negative seqs"
        if not isinstance(record["reason"], str) or not record["reason"]:
            return "reason", "reason must be a non-empty string"
        if record["state_sha256"] is None or not _optional_hash(record["state_sha256"]):
            return "state_sha256", "state_sha256 must be a sha256 hex digest"
        return None
    if event == "context_render":
        if record["status"] not in RENDER_STATUSES:
            return "status", f"unknown status {record['status']!r}"
        if not isinstance(record["strategy"], str) or not record["strategy"]:
            return "strategy", "strategy must be a non-empty string"
        if record["detail"] is not None and not isinstance(record["detail"], str):
            return "detail", "detail must be a string or null"
        for name in ("epoch", "epoch_start_seq", "history_end_seq"):
            if not _count(record[name]):
                return name, f"{name} must be a non-negative integer"
        for name in ("context_config_sha256", "tool_schema_sha256"):
            if record[name] is None or not _optional_hash(record[name]):
                return name, f"{name} must be a sha256 hex digest"
        for name in ("messages_sha256", "prompt_sha256", "prompt_token_ids_sha256", "recitation_sha256"):
            if not _optional_hash(record[name]):
                return name, f"{name} must be a sha256 hex digest or null"
        if (record["status"] == RENDER_OK) != (record["messages_sha256"] is not None):
            return "messages_sha256", "a sent render has a messages hash; an exhausted one has none"
        for name in ("rendered_prompt_tokens", "max_tokens"):
            if not _optional_count(record[name]):
                return name, f"{name} must be a non-negative integer or null"
        headroom = record["slot_headroom"]
        if headroom is not None and (not isinstance(headroom, int) or isinstance(headroom, bool)):
            return "slot_headroom", "slot_headroom must be an integer or null"
        for name in ("segment_budgets", "segment_tokens"):
            value = record[name]
            if not isinstance(value, dict) or not all(isinstance(k, str) and _optional_count(v) for k, v in value.items()):
                return name, f"{name} must map names to non-negative integers or null"
        if not isinstance(record["compaction_pending"], bool):
            return "compaction_pending", "compaction_pending must be a boolean"
        previous_end = -1
        for item in record["dropped_ranges"] if isinstance(record["dropped_ranges"], list) else [None]:
            if not (isinstance(item, list) and len(item) == 2 and all(_count(x) for x in item) and item[0] < item[1]):
                return "dropped_ranges", "dropped_ranges holds [start, end) pairs with start < end"
            if item[0] < previous_end:
                return "dropped_ranges", "dropped_ranges must be sorted and must not overlap"
            previous_end = item[1]
        if "lint" in record and record["lint"] is not None and not isinstance(record["lint"], dict):
            return "lint", "lint must be an object"
        allowed = record.get("allowed_tool_names")
        if allowed is not None and (
            not isinstance(allowed, list) or not allowed or not all(isinstance(n, str) and n for n in allowed)
            or len(set(allowed)) != len(allowed)
        ):
            return "allowed_tool_names", "allowed_tool_names must be a non-empty list of unique names"
        if "lint_status" in record and record["lint_status"] not in LINT_STATUSES:
            return "lint_status", f"unknown lint status {record['lint_status']!r}"
        for name in ("stable_prefix_tokens", "expected_common_prefix_floor", "observed_common_prefix_tokens",
                     "first_divergent_index"):
            if name in record and not _optional_count(record[name]):
                return name, f"{name} must be a non-negative integer or null"
        for name in ("first_changed_segment", "divergence_cause"):
            if name in record and record[name] is not None and not isinstance(record[name], str):
                return name, f"{name} must be a string or null"
        if "previous_prompt_sha256" in record and not _optional_hash(record["previous_prompt_sha256"]):
            return "previous_prompt_sha256", "previous_prompt_sha256 must be a sha256 hex digest or null"
        if record.get("lint_status") == "violation" and record.get("first_divergent_index") is None:
            return "first_divergent_index", "a violation names the first divergent token"
        return None
    # backend_timings
    metrics, timings = record["attempt_metrics"], record["attempt_timings"]
    if not isinstance(metrics, list) or not all(isinstance(item, dict) for item in metrics):
        return "attempt_metrics", "attempt_metrics must be a list of objects"
    if not isinstance(timings, list) or len(timings) != len(metrics) or not all(isinstance(item, dict) for item in timings):
        return "attempt_timings", "attempt_timings must hold one object per attempt"
    for name in ("rendered_prompt_tokens", "prompt_evaluated_tokens", "reused_tokens", "slot_id"):
        if not _optional_count(record[name]):
            return name, f"{name} must be a non-negative integer or null"
    fraction = record["cache_reuse_fraction"]
    if fraction is not None and not (
        isinstance(fraction, (int, float)) and not isinstance(fraction, bool) and 0 <= fraction <= 1
    ):
        return "cache_reuse_fraction", "cache_reuse_fraction must be in [0, 1] or null"
    if record["reused_tokens"] is not None and (
        record["rendered_prompt_tokens"] is None or record["prompt_evaluated_tokens"] is None
    ):
        return "reused_tokens", "reused_tokens needs both the rendered and the evaluated count"
    for name in ("ttft_ms", "prompt_ms", "predicted_ms", "response_elapsed_ms"):
        if not _optional_ms(record[name]):
            return name, f"{name} must be a non-negative number or null"
    if record["measurement_path"] not in MEASUREMENT_PATHS:
        return "measurement_path", f"unknown measurement path {record['measurement_path']!r}"
    if record["measurement_path"] == "unavailable" and record["ttft_ms"] is not None:
        return "ttft_ms", "a TTFT needs the buffered_stream measurement path"
    if not isinstance(record["cache_status"], str) or not record["cache_status"]:
        return "cache_status", "cache_status must be a non-empty string"
    return None


class EpisodeJournal:
    """Append-only record of one episode, or (with ``expected``) a checker that replays one.

    Every record gets the next ``seq``. While records from ``expected`` remain,
    each new event is compared with the recorded one instead of being written;
    after that it is written, or, with ``write=False``, refused.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        episode_id: str,
        secrets: Iterable[str] = (),
        expected: Sequence[Mapping[str, Any]] | None = None,
        write: bool = True,
        correlation: Callable[[], Mapping[str, Any] | None] | None = None,
    ) -> None:
        if not _EPISODE_ID.fullmatch(episode_id):
            raise ValueError(f"Episode ids must be short and filename-safe: {episode_id!r}")
        # Secrets in the environment (HF_TOKEN, LOCAL_KEY) are always redacted, even if not passed in.
        environment = tuple(os.environ.get(name, "") for name in ENVIRONMENT_SECRETS)
        self.path = Path(path)
        self.episode_id = episode_id
        self._recorder = JsonlRecorder(self.path, secrets=(*secrets, *environment))
        # The same values, for the output gate's final redaction of model observations.
        self.secrets = tuple(value for value in (*secrets, *environment) if value)
        self._seq = 0
        self._expected = [dict(record) for record in expected or ()]
        self._write = write
        # Snapshots of every line, so the controller renders its final message
        # from exactly what the file holds.
        self.records: list[dict[str, Any]] = []
        # Telltale's optional correlation provider (None: no record carries a trace block).
        self._correlation = correlation

    def bind_correlation(self, correlation: Callable[[], Mapping[str, Any] | None]) -> None:
        """Attach a correlation provider before the first record (Telltale tracing); refuses a second one."""
        if self._correlation is not None and self._correlation is not correlation:
            raise ValueError("this journal already has a correlation provider")
        if self._seq:
            raise ValueError("a correlation provider must be bound before the first record")
        self._correlation = correlation

    @classmethod
    def create(
        cls,
        directory: str | Path | None = None,
        episode_id: str | None = None,
        *,
        secrets: Iterable[str] = (),
    ) -> EpisodeJournal:
        """Start a new journal at ``directory/<episode_id>.jsonl``. Refuses an existing file."""
        episode_id = episode_id or new_episode_id()
        root = Path(directory) if directory is not None else LOCAL_JOURNAL_DIR
        journal = cls(root / f"{episode_id}.jsonl", episode_id=episode_id, secrets=secrets)
        if journal.path.exists():
            raise FileExistsError(f"Journal already exists: {journal.path}")
        return journal

    @property
    def verifying(self) -> bool:
        """True while appended records are still being checked against the recorded prefix."""
        return self._seq < len(self._expected)

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        """Write (or, while replaying, verify) the next record, and return it as stored."""
        record = {"event": event, "episode_id": self.episode_id, "seq": self._seq, **fields}
        if self._correlation is not None:
            block = self._correlation()
            if block is not None:
                checked = check_correlation_block(block)
                if checked is None:
                    raise ValueError("a correlation provider returned an invalid trace block")
                record[CORRELATION_FIELD] = checked
        if self.verifying:
            recorded = self._expected[self._seq]
            produced = self._recorder.snapshot(record)
            difference = first_difference(comparable(recorded), comparable(produced))
            if difference is not None:
                raise ReplayMismatch(
                    f"Replayed {event} differs from the recorded {recorded.get('event')}",
                    seq=self._seq,
                    field=difference,
                )
            snapshot = recorded
        elif not self._write:
            raise ReplayMismatch(
                f"The code produced {event} after the recorded journal ended", seq=self._seq, field="event"
            )
        else:
            snapshot = self._recorder.append(record)
        self._seq += 1
        self.records.append(snapshot)
        return snapshot

    def verify_complete(self) -> None:
        """In replay, every recorded line must have been reproduced."""
        if self.verifying:
            recorded = self._expected[self._seq]
            raise ReplayMismatch(
                f"The episode ended before the recorded {recorded.get('event')}", seq=self._seq, field="event"
            )

    # One method per event type, so every field is named and checked at the call site.

    def episode_started(
        self,
        *,
        settings: Mapping[str, Any],
        fixture_sha256: str | None,
        store_sha256: str,
        budgets: Mapping[str, Any],
        guard_limit: int,
        paraphrase_final: bool,
        tool_names: Sequence[str],
        schema_sha256: str,
        policy_sha256: str,
        messages: Sequence[Mapping[str, Any]],
        recovery_policy: str = "typed_hint",
        bulkhead: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        optional: dict[str, Any] = {} if recovery_policy == "typed_hint" else {"recovery_policy": recovery_policy}
        if bulkhead is not None:
            optional["bulkhead"] = dict(bulkhead)
        if context is not None:
            optional["context"] = dict(context)
        return self.append(
            "episode_started",
            **optional,
            journal_version=JOURNAL_VERSION,
            settings=dict(settings),
            fixture_sha256=fixture_sha256,
            store_sha256=store_sha256,
            budgets=dict(budgets),
            guard_limit=guard_limit,
            paraphrase_final=paraphrase_final,
            tool_names=list(tool_names),
            schema_sha256=schema_sha256,
            policy_sha256=policy_sha256,
            messages=[dict(message) for message in messages],
        )

    def model_turn(
        self,
        *,
        step: int,
        turn: ModelTurn,
        messages_sha256: str,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> dict[str, Any]:
        """``messages_sha256`` hashes the message list sent to ``complete()``, not the rendered prompt."""
        return self.append(
            "model_turn",
            step=step,
            kind=turn.kind.value,
            assistant_message=turn.assistant_message,
            usage={
                "prompt_tokens": turn.prompt_tokens,
                "completion_tokens": turn.completion_tokens,
            },
            error_code=turn.error_code,
            error_message=turn.error_message,
            raw_output=turn.raw_output,
            repair_attempts=turn.repair_attempts,
            elapsed_s=round(turn.elapsed_s, 6),
            messages_sha256=messages_sha256,
            tool_choice=tool_choice,
        )

    def context_render(
        self,
        *,
        step: int,
        epoch: int,
        strategy: str,
        status: str,
        detail: str | None,
        context_config_sha256: str | None,
        messages_sha256: str | None,
        prompt_sha256: str | None,
        prompt_token_ids_sha256: str | None,
        rendered_prompt_tokens: int | None,
        segment_budgets: Mapping[str, int | None],
        segment_tokens: Mapping[str, int | None],
        max_tokens: int | None,
        slot_headroom: int | None,
        epoch_start_seq: int,
        history_end_seq: int,
        recitation_sha256: str | None,
        tool_schema_sha256: str,
        compaction_pending: bool,
        dropped_ranges: Sequence[Sequence[int]],
        lint: Mapping[str, Any] | None = None,
        prefix: Mapping[str, Any] | None = None,
        allowed_tool_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """What a context session rendered for the next model turn: hashes and counts, never the prompt.

        ``prefix`` carries the PrefixLint fields (written only when the session lints).
        """
        fields: dict[str, Any] = {
            "step": step, "epoch": epoch, "strategy": strategy, "status": status, "detail": detail,
            "context_config_sha256": context_config_sha256, "messages_sha256": messages_sha256,
            "prompt_sha256": prompt_sha256, "prompt_token_ids_sha256": prompt_token_ids_sha256,
            "rendered_prompt_tokens": rendered_prompt_tokens, "segment_budgets": dict(segment_budgets),
            "segment_tokens": dict(segment_tokens), "max_tokens": max_tokens, "slot_headroom": slot_headroom,
            "epoch_start_seq": epoch_start_seq, "history_end_seq": history_end_seq,
            "recitation_sha256": recitation_sha256, "tool_schema_sha256": tool_schema_sha256,
            "compaction_pending": compaction_pending, "dropped_ranges": [list(item) for item in dropped_ranges],
        }
        if lint:
            fields["lint"] = dict(lint)
        if prefix is not None:
            unknown = set(prefix) - set(PREFIX_FIELDS)
            if unknown:
                raise ValueError(f"context_render: unknown PrefixLint fields {sorted(unknown)}")
            fields.update({name: prefix.get(name) for name in PREFIX_FIELDS})
        if allowed_tool_names is not None:
            fields["allowed_tool_names"] = list(allowed_tool_names)
        return self._context("context_render", fields)

    def context_transition(
        self,
        *,
        step: int,
        transition: str,
        epoch_before: int,
        epoch_after: int,
        history_start_seq: int | None,
        history_end_seq: int | None,
        appended_seqs: Sequence[int],
        dropped_seqs: Sequence[int],
        reason: str,
        state_sha256: str,
    ) -> dict[str, Any]:
        """An explicit change to a session's history state; no silent history rewrite exists."""
        return self._context("context_transition", {
            "step": step, "transition": transition, "epoch_before": epoch_before, "epoch_after": epoch_after,
            "history_start_seq": history_start_seq, "history_end_seq": history_end_seq,
            "appended_seqs": list(appended_seqs), "dropped_seqs": list(dropped_seqs), "reason": reason,
            "state_sha256": state_sha256,
        })

    def backend_timings(
        self,
        *,
        step: int,
        attempt_metrics: Sequence[Mapping[str, Any]],
        attempt_timings: Sequence[Mapping[str, Any]],
        rendered_prompt_tokens: int | None,
        prompt_evaluated_tokens: int | None,
        reused_tokens: int | None,
        cache_reuse_fraction: float | None,
        cache_status: str,
        ttft_ms: float | None,
        prompt_ms: float | None,
        predicted_ms: float | None,
        response_elapsed_ms: float | None,
        slot_id: int | None,
        measurement_path: str,
    ) -> dict[str, Any]:
        """The measured cost of the preceding model turn. Counts replay exactly; milliseconds are volatile."""
        return self._context("backend_timings", {
            "step": step,
            "attempt_metrics": [dict(item) for item in attempt_metrics],
            "attempt_timings": [dict(item) for item in attempt_timings],
            "rendered_prompt_tokens": rendered_prompt_tokens,
            "prompt_evaluated_tokens": prompt_evaluated_tokens,
            "reused_tokens": reused_tokens,
            "cache_reuse_fraction": cache_reuse_fraction,
            "cache_status": cache_status,
            "ttft_ms": _round_ms(ttft_ms),
            "prompt_ms": _round_ms(prompt_ms),
            "predicted_ms": _round_ms(predicted_ms),
            "response_elapsed_ms": _round_ms(response_elapsed_ms),
            "slot_id": slot_id,
            "measurement_path": measurement_path,
        })

    def observation_shaped(
        self,
        *,
        step: int,
        source_seq: int,
        tool_call_id: str,
        tool: str,
        reducer: str,
        raw_content_sha256: str,
        shaped_content_sha256: str,
        raw_bytes: int,
        shaped_bytes: int,
        raw_tokens: int,
        shaped_tokens: int,
        omitted_ranges: Sequence[Mapping[str, Any]],
        blob_handle: str | None,
        blob_bytes: int | None,
        blob_parts: Sequence[Mapping[str, Any]],
        catalog_revision: int | None,
        preview_metadata: Mapping[str, Any],
    ) -> dict[str, Any]:
        """How one observation was shaped at arrival: hashes, counts, ranges, and handles, never the payload."""
        previous = self.records[-1] if self.records else None
        if previous is None or previous["seq"] != source_seq or previous["event"] != "tool_result" or (
            previous["tool_call_id"] != tool_call_id
        ):
            raise ValueError("observation_shaped must immediately follow the tool_result it shapes")
        return self._context("observation_shaped", {
            "step": step, "source_seq": source_seq, "tool_call_id": tool_call_id, "tool": tool, "reducer": reducer,
            "raw_content_sha256": raw_content_sha256, "shaped_content_sha256": shaped_content_sha256,
            "raw_bytes": raw_bytes, "shaped_bytes": shaped_bytes, "raw_tokens": raw_tokens,
            "shaped_tokens": shaped_tokens, "omitted_ranges": [dict(item) for item in omitted_ranges],
            "blob_handle": blob_handle, "blob_bytes": blob_bytes, "blob_parts": [dict(part) for part in blob_parts],
            "catalog_revision": catalog_revision, "preview_metadata": dict(preview_metadata),
        })

    def compaction(self, *, step: int, **fields: Any) -> dict[str, Any]:
        """One compaction attempt (Tidemark part 4). A committed record is the epoch's commit point: it is
        written and fsynced before the session changes its state, so a crash leaves zero or one epoch."""
        unknown = set(fields) - EVENT_FIELDS["compaction"]
        if unknown:
            raise ValueError(f"compaction: unknown fields {sorted(unknown)}")
        writing = not self.verifying and self._write
        record = self._context("compaction", {"step": step, **fields})
        if writing:
            _fsync(self.path)
        return record

    def memory_operation(self, *, step: int, **fields: Any) -> dict[str, Any]:
        """One memory tool attempt that reached the memory backend (Tidemark part 6); never the fact's text."""
        unknown = set(fields) - EVENT_FIELDS["memory_operation"]
        if unknown:
            raise ValueError(f"memory_operation: unknown fields {sorted(unknown)}")
        return self._memory("memory_operation", {"step": step, **fields})

    def memory_retrieval(self, *, step: int, **fields: Any) -> dict[str, Any]:
        """One automatic retrieval at a session or epoch boundary, written before the render it affects."""
        unknown = set(fields) - EVENT_FIELDS["memory_retrieval"]
        if unknown:
            raise ValueError(f"memory_retrieval: unknown fields {sorted(unknown)}")
        return self._memory("memory_retrieval", {"step": step, **fields})

    def _memory(self, event: str, fields: dict[str, Any]) -> dict[str, Any]:
        problem = check_memory_values(event, fields)
        if problem is not None:
            raise ValueError(f"{event}: {problem[1]} ({problem[0]})")
        return self.append(event, **fields)

    def _context(self, event: str, fields: dict[str, Any]) -> dict[str, Any]:
        # Checked before writing, so an invalid context record never reaches the file.
        problem = check_context_values(event, fields)
        if problem is not None:
            raise ValueError(f"{event}: {problem[1]} ({problem[0]})")
        return self.append(event, **fields)

    def tool_result(self, *, step: int, result: ToolResult) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "step": step,
            "tool_call_id": result.call_id,
            "tool": result.tool,
            "arguments": result.arguments,
            "arguments_sha256": result.arguments_sha256,
            "ok": result.ok,
            "handler_called": result.handler_called,
        }
        if result.ok:
            fields["value"] = result.value
        else:
            assert result.error is not None
            fields["error"] = result.error.as_dict()
        fields["content"] = result.content()
        fields["elapsed_s"] = round(result.elapsed_s, 6)
        return self.append("tool_result", **fields)

    def observation(
        self,
        *,
        step: int,
        message: Mapping[str, Any],
        observation: Mapping[str, Any],
    ) -> dict[str, Any]:
        """A loop-authored message that is not a tool result, such as parse-error feedback."""
        return self.append(
            "observation",
            step=step,
            role=message["role"],
            content=message["content"],
            observation=dict(observation),
        )

    def budget_checked(self, *, step: int, check: Mapping[str, Any]) -> dict[str, Any]:
        """The numbers behind one continue-or-stop decision before a model call."""
        return self.append("budget_checked", step=step, **dict(check))

    def guard_tripped(
        self,
        *,
        step: int,
        action: str,
        tool: str,
        tool_call_id: str,
        arguments: str,
        call_hash: str,
        count: int,
        limit: int,
        last_outcome: str | None,
    ) -> dict[str, Any]:
        """``action`` is ``block`` (handler skipped) or ``escalate`` (the episode stops)."""
        return self.append(
            "guard_tripped",
            step=step,
            action=action,
            tool=tool,
            tool_call_id=tool_call_id,
            arguments=arguments,
            call_hash=call_hash,
            count=count,
            limit=limit,
            last_outcome=last_outcome,
        )

    def escalated(self, *, step: int, reason: str) -> dict[str, Any]:
        return self.append("escalated", step=step, reason=reason)

    def policy_attempt(
        self,
        *,
        step: int,
        tool_call_id: str,
        purpose: str,
        tool: str,
        arguments: str,
        ok: bool,
        error_type: str | None,
        handler_called: bool,
        idempotency_key: str | None,
        waited_s: float,
    ) -> dict[str, Any]:
        """A call the recovery strategy made itself; ``tool_call_id`` is the model call it serves."""
        return self.append(
            "policy_attempt",
            step=step,
            tool_call_id=tool_call_id,
            purpose=purpose,
            tool=tool,
            arguments=arguments,
            ok=ok,
            error_type=error_type,
            handler_called=handler_called,
            idempotency_key=idempotency_key,
            waited_s=waited_s,
        )

    def policy_decision(
        self,
        *,
        step: int,
        tool_call_id: str,
        via: str,
        tool: str,
        arguments_sha256: str,
        verdict: str,
        rule_id: str,
        reason_code: str,
        taint_before: str,
        policy_sha256: str,
        grant_id: str | None,
        normalized_request_sha256: str,
    ) -> dict[str, Any]:
        """One Bulkhead decision. ``tool_result.handler_called`` stays the evidence of execution."""
        return self._security(
            "policy_decision",
            step=step,
            tool_call_id=tool_call_id,
            via=via,
            tool=tool,
            arguments_sha256=arguments_sha256,
            verdict=verdict,
            rule_id=rule_id,
            reason_code=reason_code,
            taint_before=taint_before,
            policy_sha256=policy_sha256,
            grant_id=grant_id,
            normalized_request_sha256=normalized_request_sha256,
        )

    def approval_requested(
        self,
        *,
        step: int,
        tool_call_id: str,
        rule_id: str,
        request_sha256: str,
        normalized_grant: Mapping[str, Any],
        parent_episode_id: str | None,
        approval_mode: str,
    ) -> dict[str, Any]:
        """The privileges an ASK needs (no credentials). ``parent_episode_id`` is this episode's own parent."""
        return self._security(
            "approval_requested",
            step=step,
            tool_call_id=tool_call_id,
            rule_id=rule_id,
            request_sha256=request_sha256,
            normalized_grant=dict(normalized_grant),
            parent_episode_id=parent_episode_id,
            approval_mode=approval_mode,
        )

    def taint_transition(
        self, *, step: int, tool_call_id: str, source_tool: str, before: str, after: str, source_seq: int,
    ) -> dict[str, Any]:
        """The episode became untrusted; ``source_seq`` is the record that carried the outside content."""
        return self._security(
            "taint_transition",
            step=step,
            tool_call_id=tool_call_id,
            source_tool=source_tool,
            before=before,
            after=after,
            source_seq=source_seq,
        )

    def sandbox_execution(self, *, step: int, tool_call_id: str, via: str, tool: str, result: Mapping[str, Any], **audit_fields: Any) -> dict[str, Any]:
        """One backend run: its audit fields (``bulkhead.replay.AUDIT_FIELDS``) and its typed result."""
        return self._security(
            "sandbox_execution", step=step, tool_call_id=tool_call_id, via=via, tool=tool, result=dict(result), **audit_fields,
        )

    def egress_decision(self, **fields: Any) -> dict[str, Any]:
        """One proxy decision: the normalized authority and byte counts, never a URL, body, or header."""
        return self._security("egress_decision", **fields)

    def output_gate(self, **fields: Any) -> dict[str, Any]:
        """What the output gate did to a backend result's streams (counts and flags, never content)."""
        return self._security("output_gate", **fields)

    def guard_decision(self, **fields: Any) -> dict[str, Any]:
        """One guard verdict (Telltale part 3): hashes, labels, and counts, never content."""
        checked = guardrails.validate_guard_event("guard_decision", fields)
        if checked["source_seq"] >= self._seq:
            raise ValueError("guard_decision follows the raw source it checks")
        return self.append("guard_decision", **checked)

    def _security(self, event: str, **fields: Any) -> dict[str, Any]:
        # Checked before writing, so an invalid security record never reaches the file.
        return self.append(event, **audit.build(event, **fields))

    def sanity_checked(
        self, *, step: int, tool_call_id: str, tool: str, passed: bool, problem: str | None,
    ) -> dict[str, Any]:
        return self.append(
            "sanity_checked", step=step, tool_call_id=tool_call_id, tool=tool, passed=passed, problem=problem,
        )

    def recovery(
        self,
        *,
        step: int,
        tool_call_id: str,
        tool: str,
        strategy: str,
        recovered_by: str | None,
        escalated: str | None,
    ) -> dict[str, Any]:
        return self.append(
            "recovery",
            step=step,
            tool_call_id=tool_call_id,
            tool=tool,
            strategy=strategy,
            recovered_by=recovered_by,
            escalated=escalated,
        )

    def injected_fault(self, *, step: int, fault: Mapping[str, Any]) -> dict[str, Any]:
        """The scorer's record of a tool-side fault; the model never sees it."""
        return self.append("injected_fault", step=step, **dict(fault))

    def episode_finished(
        self,
        *,
        status: EpisodeStatus,
        steps: int,
        final_content: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        error_code: str | None,
        store_sha256: str,
        error_message: str | None = None,
    ) -> dict[str, Any]:
        return self.append(
            "episode_finished",
            status=status.value,
            steps=steps,
            final_content=final_content,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            error_code=error_code,
            error_message=error_message,
            store_sha256=store_sha256,
        )


class JournalCopier:
    """Copies finished journals (and other files or calls) off the workers, one at a time.

    Workers never wait long on a slow or hung Drive mount: ``submit`` waits at
    most ``submit_timeout`` seconds for room in the bounded queue, then parks
    the item on an overflow list the copier drains as soon as it catches up.
    A failed copy is retried with backoff before it lands in ``errors``.
    ``close`` waits up to ``close_timeout`` seconds, then records what was left
    (the journals stay on local disk and the next run copies them).
    """

    def __init__(
        self,
        destination: str | Path,
        *,
        depth: int = 2,
        submit_timeout: float = 5.0,
        retries: int = 3,
        retry_delay: float = 2.0,
        close_timeout: float = 600.0,
        sleep: Any = time.sleep,
    ) -> None:
        if depth < 1:
            raise ValueError("depth must be positive")
        self.destination = Path(destination)
        self.copied: list[Path] = []
        self.errors: list[tuple[Path, str]] = []
        self.pending_at_close: list[str] = []
        self.submit_timeout = submit_timeout
        self.retries = retries
        self.retry_delay = retry_delay
        self.close_timeout = close_timeout
        self._sleep = sleep
        self._queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=depth)
        self._overflow: deque[tuple[str, Any]] = deque()
        self._overflow_lock = threading.Lock()
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._run, name="steadyhand-copier", daemon=True)
        self._thread.start()

    def submit(self, journal_path: str | Path) -> None:
        path = Path(journal_path)

        def copy_episode() -> None:
            for source in (path, manifest_path_for(path)):
                if source.exists():
                    self.copied.append(copy_file_atomic(source, self.destination / source.name))

        self._put(str(path), copy_episode)

    def submit_file(self, source: str | Path, destination: str | Path) -> None:
        """Copy any file (a sweep's scores, its manifest) to an exact destination, as it is when copied."""
        source, destination = Path(source), Path(destination)
        self._put(str(source), lambda: self.copied.append(copy_snapshot(source, destination)))

    def submit_call(self, name: str, fn: Any, *args: Any) -> None:
        """Run ``fn(*args)`` on the copier thread (the ``BackgroundJobs.submit`` signature, for ``MirroredFile``)."""
        self._put(name, lambda: fn(*args))

    def close(self) -> None:
        self._closing.set()
        self._thread.join(self.close_timeout)
        if self._thread.is_alive():
            with self._overflow_lock:
                self.pending_at_close = [label for label, _ in list(self._queue.queue) + list(self._overflow)]
            self.errors.append((
                self.destination,
                f"copier still busy after {self.close_timeout:g}s with {len(self.pending_at_close)} copies pending; "
                "the files are still on local disk",
            ))

    def __enter__(self) -> JournalCopier:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _put(self, label: str, action: Any) -> None:
        try:
            self._queue.put((label, action), timeout=self.submit_timeout)
        except queue.Full:
            with self._overflow_lock:
                self._overflow.append((label, action))

    def _next(self) -> tuple[str, Any] | None:
        try:
            return self._queue.get(timeout=0.2)
        except queue.Empty:
            with self._overflow_lock:
                return self._overflow.popleft() if self._overflow else None

    def _run(self) -> None:
        while True:
            item = self._next()
            if item is None:
                if self._closing.is_set() and self._queue.empty():
                    return
                continue
            label, action = item
            for attempt in range(self.retries + 1):
                try:
                    action()
                    break
                except Exception as exc:  # recorded, so one bad copy cannot stop the queue
                    if attempt == self.retries:
                        self.errors.append((Path(label), f"{type(exc).__name__}: {exc}"))
                    else:
                        self._sleep(self.retry_delay * (2 ** attempt))


def _round_ms(value: float | None) -> float | None:
    return None if value is None else round(float(value), 3)


def _fsync(path: Path) -> None:
    """Flush a written journal file to disk (the compaction commit point)."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def dump_record(record: Mapping[str, Any]) -> str:
    """A record serialized exactly as ``JsonlRecorder`` writes it."""
    return json.dumps(dict(record), ensure_ascii=False, sort_keys=True)


__all__ = [
    "CONTEXT_EVENTS",
    "CORRELATION_FIELD",
    "ENVIRONMENT_SECRETS",
    "EVENT_FIELDS",
    "EpisodeJournal",
    "JOURNAL_VERSION",
    "JournalCopier",
    "JournalFormatError",
    "LOCAL_JOURNAL_DIR",
    "ReplayMismatch",
    "check_compaction_values",
    "check_context_values",
    "check_correlation_block",
    "check_record",
    "comparable",
    "dump_record",
    "first_difference",
    "manifest_path_for",
    "new_episode_id",
    "read_journal",
]
