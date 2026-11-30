"""Recorded memory effects for replay, and run-owned store recovery for resume.

**Default replay is read-only.** ``RecordedMemoryBackend`` is built from the
recorded journal (a session's ``check_journal``). For each memory tool
attempt it rebuilds the tool-level request from the validated arguments and
the server context (namespace, trust from the episode's taint, the recorded
``as_of``), checks it against the recorded ``memory_operation``, and serves
the recorded outcome: a write's or forget's receipt view, a search's result
from the recorded ``tool_result``, or the recorded rejection. Automatic
retrieval is served from ``memory_retrieval.result_block``. No store is
opened, written, or queried, so the user's current database cannot change
what replays, and replay cannot change it. The events the attempt produces
are compared with the recording like any other record, so an edited request,
trust, ref, revision, receipt, or result block fails at its record and field.

**Resume is different.** It needs a live, run-owned store at exactly the
recorded revision before new operations run:

- ``reconcile_store`` compares the store's operation log with the journal:
  every recorded mutation must be at its recorded sequence with the same
  store-level request and result hashes, and the store may be ahead by at
  most the one write that was in flight when the run stopped (its idempotent
  re-execution then returns the stored receipt). Anything else means another
  writer advanced the namespace: resume stops; nothing is rolled back.
- ``recover_store`` brings a store restored from an older snapshot forward by
  re-executing the journal's recorded mutations (arguments from the recorded
  tool calls; trust and storage time from the recorded events), checking
  every receipt. The snapshot is restored with the tombstone ledger minus the
  tombstones of this journal's own forgets (``recorded_forgotten_ids``): those
  are re-created by re-executing the forget at its recorded sequence, after the
  write it follows (``tidemark.session.prepare_memory_for_resume``).

``live_memory_replay_report`` re-executes a journal's memory operations
against a throwaway store restored to the episode's starting state, with a
fresh embedder, and writes a comparison report only; it never touches the
journal or a production namespace. It is evidence about the store and the
embedder, not part of control-plane replay.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.context import CallEnvironment
from steadyhand.journal import ReplayMismatch, manifest_path_for, read_journal

from .memory_store import MemoryStore
from .memory_tools import (
    MemoryToolConfig,
    exception_from,
    expand_refs,
    forget_view,
    write_view,
)
from .memory_types import (
    MemoryConflict,
    MemoryReceipt,
    MemorySearch,
    MemoryWrite,
    TimeRange,
    canonical_sha256,
)

# Fields an attempt derives from its own call and context (compared through the journal), as opposed to the
# outcome fields served from the recording.
CONTEXT_FIELDS = ("tool_call_id", "via", "operation", "request_sha256", "namespace", "source_refs", "supersedes",
                  "content_trust", "store_config_sha256", "embedding_identity", "approval_grant_id")
OUTCOME_FIELDS = ("outcome", "error", "memory_id", "family_id", "revision_before", "revision_after", "result_sha256",
                  "mutation_sequence", "created_at", "receipt")
MEMORY_TOOLS = ("memory_write", "memory_search", "memory_forget")


def _fields(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key not in ("event", "episode_id", "seq", "recorded_at", "step")}


def recorded_calls(records: Sequence[Mapping[str, Any]]) -> dict[str, tuple[str, dict[str, Any]]]:
    """Every recorded tool call by id: its tool name and decoded arguments (from the model turns)."""
    calls = {}
    for record in records:
        if record.get("event") != "model_turn" or not record.get("assistant_message"):
            continue
        for call in record["assistant_message"].get("tool_calls") or ():
            try:
                arguments = json.loads(call["function"]["arguments"])
            except (TypeError, ValueError):
                arguments = None
            calls[call["id"]] = (call["function"]["name"], arguments)
    return calls


class RecordedMemoryBackend:
    """Serves a journal's recorded memory outcomes in attempt order per call (see the module docstring)."""

    def __init__(self, records: Sequence[Mapping[str, Any]], config: MemoryToolConfig) -> None:
        self.config = config
        self.finished = bool(records) and records[-1].get("event") == "episode_finished"
        self._ops: dict[str, deque[dict[str, Any]]] = {}
        self._results: dict[str, Any] = {}
        self._retrievals: deque[dict[str, Any]] = deque()
        self._revision = config.initial_revision
        for record in records:
            event = record.get("event")
            if event == "memory_operation":
                if record["namespace"] != config.namespace or record["store_config_sha256"] != config.store_config_sha256:
                    raise ReplayMismatch("A recorded memory operation used another namespace or store", seq=record["seq"],
                                         field="namespace")
                self._ops.setdefault(record["tool_call_id"], deque()).append(dict(record))
            elif event == "tool_result" and record["tool"] in MEMORY_TOOLS and record.get("ok"):
                self._results[record["tool_call_id"]] = record["value"]
            elif event == "memory_retrieval":
                self._retrievals.append(dict(record))

    @property
    def remaining(self) -> int:
        return sum(len(queue) for queue in self._ops.values())

    def pending(self, call_id: str) -> bool:
        return bool(self._ops.get(call_id))

    def server_as_of(self, call_id: str) -> str | None:
        """The session time a recorded search used (so its request hash can be rebuilt)."""
        queue = self._ops.get(call_id)
        if not queue:
            return None
        record = queue[0]
        source = record["receipt"] if record["receipt"] is not None else (record["error"] or {})
        return source.get("server_as_of")

    def serve(self, env: CallEnvironment, base: Mapping[str, Any]) -> tuple[dict[str, Any], Any, BaseException | None] | None:
        """The recorded answer to one attempt: (event fields, value, exception), or None to run it live (resume only)."""
        queue = self._ops.get(env.tool_call_id)
        if not queue:
            raise ReplayMismatch("The code made a memory operation the journal does not have", field="memory_operation")
        recorded = queue[0]
        for name in ("operation", "request_sha256"):
            if recorded[name] != base[name]:
                raise ReplayMismatch(f"The memory {name} differs from the recording", seq=recorded["seq"], field=name)
        queue.popleft()
        fields = {**{name: base[name] for name in CONTEXT_FIELDS}, **{name: recorded[name] for name in OUTCOME_FIELDS}}
        if recorded["operation"] == "write" or recorded["operation"] == "supersede":
            fields["content_trust"] = base["content_trust"]  # derived from this replay's taint, never copied
        if recorded["outcome"] != "ok":
            return fields, None, exception_from(recorded["error"])
        operation, receipt = recorded["operation"], recorded["receipt"]
        self._check_consistency(recorded)
        if operation in ("write", "supersede"):
            value: Any = write_view(receipt, receipt.get("replayed", False))
        elif operation == "forget":
            value = forget_view(receipt, receipt.get("replayed", False))
        elif env.tool_call_id in self._results:
            value = self._results[env.tool_call_id]
        elif not self.finished:
            return None  # resume: the search finished but its result was never journaled; run it again live
        else:
            raise ReplayMismatch("A recorded search has no recorded result", seq=recorded["seq"], field="tool_result")
        if canonical_sha256(value) != recorded["result_sha256"]:
            raise ReplayMismatch("The recorded memory result does not match its hash", seq=recorded["seq"], field="result_sha256")
        return fields, value, None

    def _check_consistency(self, recorded: Mapping[str, Any]) -> None:
        """A recorded ok operation must agree with its own receipt, and revisions never go back."""
        seq, receipt = recorded["seq"], recorded["receipt"]
        before, after = recorded["revision_before"], recorded["revision_after"]
        if before < self._revision:
            raise ReplayMismatch("A recorded memory revision went back", seq=seq, field="revision_before")
        if recorded["operation"] == "search":
            if after != receipt.get("store_revision"):
                raise ReplayMismatch("A recorded search disagrees with its receipt", seq=seq, field="revision_after")
        else:
            replayed = bool(receipt.get("replayed"))
            expected = {"memory_id": receipt.get("memory_id"), "family_id": receipt.get("family_id"),
                        "mutation_sequence": receipt.get("store_revision")}
            if not replayed:
                expected.update(revision_after=receipt.get("store_revision"), revision_before=receipt.get("store_revision", 0) - 1)
            elif before != after:
                raise ReplayMismatch("An idempotent replay changed the store revision", seq=seq, field="revision_after")
            if recorded["operation"] != "forget":
                expected["content_trust"] = receipt.get("trust")
            for name, value in expected.items():
                if recorded[name] != value:
                    raise ReplayMismatch(f"A recorded memory operation disagrees with its receipt", seq=seq, field=name)
        self._revision = after

    def retrieval(self, purpose: str) -> dict[str, Any] | None:
        """The next recorded retrieval for ``purpose`` (fields without step and taint), or None (resume: live)."""
        if not self._retrievals or self._retrievals[0]["purpose"] != purpose:
            if self.finished:
                raise ReplayMismatch("The code retrieved memory the journal does not have", field="memory_retrieval")
            return None
        record = self._retrievals.popleft()
        fields = _fields(record)
        fields.pop("taint_before")
        fields.pop("taint_after")
        return fields


def _mutations(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Recorded memory operations that changed the store (ok, not search, not an idempotent replay)."""
    return [dict(record) for record in records if record.get("event") == "memory_operation" and record["outcome"] == "ok"
            and record["operation"] != "search" and not record["receipt"].get("replayed")]


def recorded_revision(records: Sequence[Mapping[str, Any]], config: MemoryToolConfig) -> int:
    """The store revision the journal's recorded mutations reach (the episode's start plus one per mutation)."""
    return config.initial_revision + len(_mutations(records))


def recorded_forgotten_ids(records: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """Every memory id the journal's recorded forgets removed (their tombstones come back when they are re-executed)."""
    ids: set[str] = set()
    for record in records:
        if record.get("event") == "memory_operation" and record["operation"] == "forget" and record["outcome"] == "ok":
            ids.update(record["receipt"].get("forgotten_ids") or (record["memory_id"],))
    return frozenset(ids)


def unanswered_write(records: Sequence[Mapping[str, Any]]) -> tuple[str, str] | None:
    """The ``(tool, call id)`` of the memory write or forget the journal stops inside (allowed, never answered
    by a tool_result), or None. Its commit may or may not have happened."""
    answered = {record["tool_call_id"] for record in records if record.get("event") == "tool_result"}
    for record in reversed(records):
        if record.get("event") == "policy_decision" and record["tool"] in ("memory_write", "memory_forget"):
            if record["tool_call_id"] not in answered and record["verdict"] == "allow":
                return record["tool"], record["tool_call_id"]
            return None
        if record.get("event") == "model_turn":
            calls = (record.get("assistant_message") or {}).get("tool_calls") or ()
            return next(((call["function"]["name"], call["id"]) for call in calls
                         if call["function"]["name"] in ("memory_write", "memory_forget") and call["id"] not in answered),
                        None)
    return None


def stops_inside_write(records: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the journal stops inside a memory write or forget (see ``unanswered_write``)."""
    return unanswered_write(records) is not None


def unanswered_forget_ids(records: Sequence[Mapping[str, Any]]) -> frozenset[str]:
    """The memory id an unanswered forget names (its tombstone may already be in the ledger), if any."""
    pending = unanswered_write(records)
    if pending is None or pending[0] != "memory_forget":
        return frozenset()
    _, arguments = recorded_calls(records).get(pending[1], (None, None))
    memory_id = arguments.get("memory_id") if isinstance(arguments, dict) else None
    return frozenset({memory_id}) if isinstance(memory_id, str) else frozenset()


def _store_receipt(record: Mapping[str, Any]) -> MemoryReceipt:
    receipt = {key: value for key, value in record["receipt"].items() if key != "replayed"}
    return MemoryReceipt.from_canonical(receipt)


def reconcile_store(store: MemoryStore, records: Sequence[Mapping[str, Any]], config: MemoryToolConfig) -> dict[str, Any]:
    """Check a run-owned store against a journal before a resume continues (see the module docstring)."""
    mutations = _mutations(records)
    expected = recorded_revision(records, config)
    revision = store.revision
    if revision < expected:
        raise MemoryConflict("revision_mismatch", f"the store is at revision {revision}, behind the journal's {expected}; "
                             "recover it from a snapshot and the journal first", store_revision=revision, expected=expected)
    operations = {op["sequence"]: op for op in store.operations(after=config.initial_revision)}
    for record in mutations:
        sequence = record["mutation_sequence"]
        operation = operations.get(sequence)
        receipt = _store_receipt(record)
        if not config.initial_revision < sequence <= expected or operation is None or (
                operation["request_sha256"] != receipt.request_sha256 or operation["result_sha256"] != receipt.result_sha256()):
            raise MemoryConflict("revision_mismatch", f"the store's operation {sequence} differs from the journal; another "
                                 "writer may have used this namespace", sequence=sequence)
    extra = revision - expected
    allowed = 1 if stops_inside_write(records) else 0
    if extra > allowed:
        raise MemoryConflict("revision_mismatch", f"another writer advanced the namespace by {extra - allowed} "
                             "operation(s); resume stops rather than rolling them back", store_revision=revision,
                             expected=expected)
    return {"revision": revision, "expected": expected, "in_flight_commits": extra}


def recover_store(store: MemoryStore, records: Sequence[Mapping[str, Any]], config: MemoryToolConfig) -> dict[str, Any]:
    """Re-execute the journal's recorded mutations the store lacks (after a restore from an older snapshot).

    Each re-executed write uses the recorded call's arguments with the recorded trust and storage time;
    every receipt must equal the recorded one. A store older than the episode's starting state, or with
    a gap, cannot be recovered from this journal alone.
    """
    if store.revision < config.initial_revision:
        raise MemoryConflict("revision_mismatch", f"the store (revision {store.revision}) predates this episode's start "
                             f"({config.initial_revision}); restore a newer snapshot", store_revision=store.revision)
    calls = recorded_calls(records)
    episode_id = records[0]["episode_id"] if records else ""
    replayed = 0
    for record in sorted(_mutations(records), key=lambda item: item["mutation_sequence"]):
        sequence = record["mutation_sequence"]
        if sequence <= store.revision:
            continue
        if sequence != store.revision + 1:
            raise MemoryConflict("revision_mismatch", f"the journal has no operation {store.revision + 1}", sequence=sequence)
        tool, arguments = calls.get(record["tool_call_id"], (None, None))
        if arguments is None:
            raise ReplayMismatch("A recorded memory operation has no recorded call arguments", seq=record["seq"],
                                 field="tool_call_id")
        if record["operation"] == "forget":
            receipt = store.forget(arguments["memory_id"], arguments["reason_code"],
                                   expand_refs(arguments["source_refs"], episode_id), at=record["created_at"])
        else:
            receipt = store.write(MemoryWrite(
                key=arguments["key"], value=arguments["value"],
                source_refs=tuple(expand_refs(arguments["source_refs"], episode_id)),
                trust=record["content_trust"], aliases=tuple(arguments.get("aliases") or ()),
                valid_from=arguments.get("valid_from"), valid_to=arguments.get("valid_to"),
                supersedes=arguments.get("supersedes"), created_at=record["created_at"],
            ))
        if receipt.canonical() != _store_receipt(record).canonical():
            raise ReplayMismatch("A re-executed memory operation produced a different receipt", seq=record["seq"],
                                 field="receipt")
        replayed += 1
    return {"replayed_operations": replayed, "revision": store.revision}


def live_memory_replay_report(journal_path: str | Path, store: MemoryStore, config: MemoryToolConfig,
                              report_path: str | Path, *, embedder: Any = None) -> dict[str, Any]:
    """Re-execute a journal's memory operations on a throwaway store at the episode's starting state and
    write a comparison report (the journal, its manifest, and any production store are never written)."""
    journal_path, report_path = Path(journal_path), Path(report_path)
    if report_path.resolve() in (journal_path.resolve(), manifest_path_for(journal_path).resolve()):
        raise ValueError("the live memory report must not overwrite the recorded journal or manifest")
    state = store.state()
    if (state["revision"], state["state_sha256"]) != (config.initial_revision, config.initial_state_sha256):
        raise MemoryConflict("revision_mismatch", "the throwaway store is not at the episode's starting state",
                             store_revision=state["revision"])
    from .memory_retrieval import MemoryRetriever

    records = read_journal(journal_path, allow_torn_tail=True)
    calls = recorded_calls(records)
    results = {record["tool_call_id"]: record.get("value") for record in records if record.get("event") == "tool_result"}
    retriever = MemoryRetriever(store, embedder)
    rows, first = [], None
    for record in records:
        if record.get("event") != "memory_operation" or record["outcome"] != "ok":
            continue
        _, arguments = calls.get(record["tool_call_id"], (None, None))
        try:
            if record["operation"] == "search":
                window = (TimeRange(arguments["valid_from"], arguments["valid_to"], field="event", source="explicit")
                          if arguments.get("valid_from") and arguments.get("valid_to") else None)
                receipt = record["receipt"]
                result = retriever.search(MemorySearch(
                    namespace=config.namespace, query=arguments["query"], k=receipt["k"],
                    as_of=arguments.get("as_of") or receipt["server_as_of"], time_range=window,
                    key_filter=arguments.get("key_filter"), ranking=config.ranking_config))
                recorded_ids = [hit["memory_id"] for hit in (results.get(record["tool_call_id"]) or {}).get("memories", [])]
                matched = result.memory_ids == recorded_ids
                detail = {"recorded": recorded_ids, "live": result.memory_ids}
            elif record["receipt"].get("replayed"):
                continue
            else:
                recover = recover_store(store, [r for r in records if r["seq"] <= record["seq"]], config)
                matched, detail = True, {"revision": recover["revision"]}
        except Exception as exc:  # a divergence is reported, never raised
            matched, detail = False, {"error": f"{type(exc).__name__}: {exc}"[:300]}
        rows.append({"seq": record["seq"], "operation": record["operation"], "matched": matched, **detail})
        if not matched and first is None:
            first = rows[-1]
    report = {"journal": journal_path.name, "operations": len(rows), "matched": first is None, "first_mismatch": first,
              "rows": rows, "store_revision": store.revision,
              "embedding": embedder.identity.sha256() if embedder is not None else None}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return report


__all__ = [
    "RecordedMemoryBackend",
    "live_memory_replay_report",
    "reconcile_store",
    "recorded_calls",
    "recorded_forgotten_ids",
    "recorded_revision",
    "recover_store",
    "stops_inside_write",
    "unanswered_forget_ids",
    "unanswered_write",
]
