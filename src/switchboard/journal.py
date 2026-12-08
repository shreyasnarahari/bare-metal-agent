"""The team journal: one strict, contiguous, hash-chained ``team.jsonl`` per team run.

Events (version ``TEAM_JOURNAL_VERSION``, independent of every legacy journal)::

    run_started          run_id, version, team_id, manifest_sha256, episode_key, topology, agents, mailbox,
                         payload_limit, max_running
    run_resumed          checkpoint_index, checkpoint_sha256, journal_seq, segment  (the last checkpoint, or nulls)
    agent_registered     agent_id, role, parent_id, attempt, manifest_sha256, mailbox_id, budget, actor
    agent_state          agent_id, from, to, blocked_on, terminal_failure, reason
    message_enqueued     message_id, message_sha256, kind, lane, sender, recipient, sender_seq, attempt,
                         correlation_id, causation_id, parent_message_id, ledger_version, trust, payload_sha256,
                         bytes, enqueue_seq
    message_delivered    message_id, recipient, lane, enqueue_seq, overtakes, aged  (+ volatile timings)
    message_deduplicated message_id, message_sha256, sender, recipient, original_enqueue_seq
    scheduler_decision   step, action, agent_id, message_id, lane, reason, witness
    slot_acquired        agent_id, role, purpose, slot_kind, call_index, request_sha256  (+ volatile timings:
                         slot id, wait, migration, priority)
    slot_released        agent_id, role, call_index, request_sha256, response_sha256, status  (+ volatile timings)
    budget_decision      agent_id, budget, used, limit, decision
    failure_reported     agent_id, code, reason, message_id
    child_linked         agent_id, kind, path, sha256, bytes, manifest_sha256
    checkpoint           checkpoint_index, checkpoint_sha256, journal_prefix_sha256, journal_seq, step, path
    run_finished         run_id, outcome, reason, root, states, messages, witness

plus ``event``, ``seq`` (0, 1, 2, ... with no gap or duplicate), and
``recorded_at`` on every record. ``recorded_at`` and ``timings`` are volatile
side evidence (wall time, slot ids, waits); every other field is semantic
identity, and the semantic chain hashes only semantic fields, so replay with
recorded scheduling must reproduce the same semantic bytes. A checkpoint's
``journal_prefix_sha256`` is the semantic chain of every record before it (no
wall time, so identical executions write identical checkpoints); the raw chain
of the exact written lines is kept alongside for integrity reports.

The reader enforces structure and the run's invariants: ``run_started`` first;
agents registered once, parents first, before any use; every state change in
the transition table from the agent's current state; messages accepted once,
delivered once after acceptance, and acknowledged by exactly one kernel-built
ack naming them; deduplication only of accepted messages with the same hash;
scheduler decisions numbered without gaps; paired slot records; checkpoints
naming the exact raw prefix; and ``run_finished`` last, with every agent
terminal and no accepted-but-unacknowledged message. Message payloads, prompts,
secrets, authorization headers, environment dumps, and raw reasoning never
appear: payloads are hashes and sizes, forbidden keys fail anywhere in a
record, secret-like strings fail, and known secret values are redacted before
the check.

Appends are flushed per record and fsynced every ``fsync_every`` records and at
every safe point (checkpoint, run end, close). A torn last line (a crash
mid-append) is trimmed only when the file is reopened for appending; a strict
read refuses it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.journal import ENVIRONMENT_SECRETS
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.recording import JsonlRecorder
from waypoint.journal import FORBIDDEN_KEYS
from waypoint.tasks import find_secrets

from .types import (
    CODE,
    FAILURE_CODES,
    RUN_ID,
    KERNEL,
    MESSAGE_ID,
    SHA256,
    TEAM_ID,
    TEAM_JOURNAL_VERSION,
    TERMINAL_STATES,
    ActorState,
    Lane,
    MessageKind,
    TeamOutcome,
    TransitionError,
    check_transition,
)

COMMON_FIELDS = frozenset({"event", "seq", "recorded_at"})
VOLATILE_FIELDS = frozenset({"recorded_at", "timings"})
EVENT_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "run_started": (frozenset({"run_id", "version", "team_id", "manifest_sha256", "episode_key", "topology", "agents",
                               "mailbox", "payload_limit", "max_running"}), frozenset()),
    "run_resumed": (frozenset({"checkpoint_index", "checkpoint_sha256", "journal_seq", "segment"}), frozenset()),
    "agent_registered": (frozenset({"agent_id", "role", "parent_id", "attempt", "manifest_sha256", "mailbox_id", "budget",
                                    "actor"}), frozenset()),
    "agent_state": (frozenset({"agent_id", "from", "to", "blocked_on", "terminal_failure", "reason"}), frozenset()),
    "message_enqueued": (frozenset({"message_id", "message_sha256", "kind", "lane", "sender", "recipient", "sender_seq",
                                    "attempt", "correlation_id", "causation_id", "parent_message_id", "ledger_version",
                                    "trust", "payload_sha256", "bytes", "enqueue_seq"}), frozenset()),
    "message_delivered": (frozenset({"message_id", "recipient", "lane", "enqueue_seq", "overtakes", "aged"}),
                          frozenset({"timings"})),
    "message_deduplicated": (frozenset({"message_id", "message_sha256", "sender", "recipient", "original_enqueue_seq"}),
                             frozenset()),
    "scheduler_decision": (frozenset({"step", "action", "agent_id", "message_id", "lane", "reason", "witness"}),
                           frozenset({"timings"})),
    "slot_acquired": (frozenset({"agent_id", "role", "purpose", "slot_kind", "call_index", "request_sha256"}),
                      frozenset({"timings"})),
    "slot_released": (frozenset({"agent_id", "role", "call_index", "request_sha256", "response_sha256", "status"}),
                      frozenset({"timings"})),
    "budget_decision": (frozenset({"agent_id", "budget", "used", "limit", "decision"}), frozenset({"clock"})),
    "brief_proposed": (frozenset({"agent_id", "brief_sha256", "attempt"}), frozenset()),
    "brief_checked": (frozenset({"agent_id", "brief_sha256", "attempt", "valid", "code", "delegation_sha256"}), frozenset()),
    "brief_committed": (frozenset({"agent_id", "brief_sha256", "attempt", "delegation_sha256"}), frozenset()),
    "worker_started": (frozenset({"agent_id", "brief_sha256", "attempt", "path", "ledger_version"}), frozenset()),
    "worker_finished": (frozenset({"agent_id", "brief_sha256", "attempt", "path", "receipt_sha256",
                                    "child_manifest_sha256", "child_journal_sha256", "result_sha256", "effects",
                                    "status", "late"}), frozenset()),
    "worker_failed": (frozenset({"agent_id", "brief_sha256", "attempt", "code"}), frozenset()),
    "retry_decision": (frozenset({"agent_id", "brief_sha256", "attempt", "action", "reason",
                                  "supervision_sha256"}), frozenset()),
    "cancel_requested": (frozenset({"agent_id", "code"}), frozenset()),
    "cancel_acknowledged": (frozenset({"agent_id", "code"}), frozenset()),
    "failure_reported": (frozenset({"agent_id", "code", "reason", "message_id"}), frozenset()),
    "child_linked": (frozenset({"agent_id", "kind", "path", "sha256", "bytes", "manifest_sha256"}), frozenset()),
    "checkpoint": (frozenset({"checkpoint_index", "checkpoint_sha256", "journal_prefix_sha256", "journal_seq", "step",
                              "path"}), frozenset()),
    "run_finished": (frozenset({"run_id", "outcome", "reason", "root", "states", "messages", "witness"}), frozenset()),
}
_ORCHESTRATOR_FIELDS = {
    "artifact_written": "agent_id result_sha256 handle artifact_sha256 bytes catalog_revision",
    "artifact_granted": "agent_id result_sha256 handle grant_sha256 readers trust",
    "decision_proposed": "actor_id decision_id version decision_sha256",
    "decision_committed": "actor_id decision_id version decision_sha256 snapshot_sha256",
    "decision_superseded": "actor_id decision_id previous_decision_id version decision_sha256 snapshot_sha256",
    "ledger_snapshot": "version snapshot_sha256 pending",
    "verification_started": "agent_id result_sha256 brief_sha256",
    "verifier_check": "agent_id result_sha256 index code passed field evidence_sha256",
    "verification_finished": ("agent_id result_sha256 report_sha256 verdict first_failing_field stale "
                              "judge_request_sha256 judge_response_sha256"),
    "verified_result_delivered": "agent_id result_sha256 report_sha256 recipient",
    "merge_finished": "actor_id outcome merged pending",
}
EVENT_FIELDS.update({event: (frozenset(fields.split()), frozenset()) for event, fields in _ORCHESTRATOR_FIELDS.items()})
CHOICE_ACTIONS = frozenset({"dispatch", "commit", "timeout", "cancel_team", "checkpoint"})
DERIVED_ACTIONS = frozenset({"block", "resume", "deadlock", "stall", "finish"})
DECISION_ACTIONS = CHOICE_ACTIONS | DERIVED_ACTIONS
BUDGET_NAMES = ("steps", "sends", "model_calls", "tokens", "tool_calls", "artifact_bytes", "fan_out",
                "queued_messages", "queued_bytes", "wall_s", "context")
SLOT_STATUSES = ("ok", "error")
CHILD_KINDS = ("steadyhand_episode", "waypoint_run", "artifact")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)")
_AGENT = re.compile(r"[a-z][a-z0-9_]{0,47}")
_PATH = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,239}")
ZERO_CHAIN = "0" * 64


class TeamJournalError(RuntimeError):
    """A team journal breaks a rule; names the record and field."""

    def __init__(self, message: str, *, seq: int | None = None, field: str | None = None) -> None:
        where = ", ".join(part for part in (f"seq {seq}" if seq is not None else "",
                                            f"field {field!r}" if field else "") if part)
        super().__init__(f"{message} ({where})" if where else message)
        self.seq = seq
        self.field = field


def line_bytes(record: Mapping[str, Any]) -> bytes:
    """The exact bytes a record is written as (compact, sorted keys, UTF-8, no trailing newline)."""
    return json.dumps(dict(record), ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def semantic(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record without its volatile fields."""
    return {key: value for key, value in record.items() if key not in VOLATILE_FIELDS}


def chain(previous: str, data: bytes) -> str:
    return hashlib.sha256(previous.encode("ascii") + data).hexdigest()


def first_difference(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> str | None:
    """The first semantic field (sorted, nested by ``/``) where two records differ."""
    return _difference(semantic(expected), semantic(actual), "")


def _difference(left: Any, right: Any, path: str) -> str | None:
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}/{key}".lstrip("/")
            found = _difference(left[key], right[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return f"{path}/length".lstrip("/")
        for index, (a, b) in enumerate(zip(left, right)):
            found = _difference(a, b, f"{path}/{index}")
            if found is not None:
                return found
        return None
    if left != right or type(left) is not type(right):
        return path.lstrip("/") or "record"
    return None


def _walk_keys(value: Any, path: str = "") -> Iterator[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield f"{path}/{key}"
            yield from _walk_keys(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_keys(item, f"{path}/{index}")


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


# Fields whose values are free-form (scanned for secret-like text); everything else has a strict pattern.
_FREE_FIELDS = ("reason", "witness", "budget", "blocked_on", "mailbox", "episode_key", "states", "messages", "timings",
                "actor", "path", "field", "first_failing_field", "stale")


class TeamJournalState:
    """Incremental checker for one team journal (shared by the writer, the strict reader, and replay)."""

    def __init__(self) -> None:
        self.seq = 0
        self.raw_chain = ZERO_CHAIN
        self.semantic_chain = ZERO_CHAIN
        self.run_id: str | None = None
        self.team_id: str | None = None
        self.manifest_sha256: str | None = None
        self.started = False
        self.finished = False
        self.agents: dict[str, str] = {}  # agent id -> current state
        self.root: str | None = None
        self.pending: dict[str, tuple[str, str, str]] = {}  # accepted message id -> (queued|delivered, sender, recipient)
        self.accepted: dict[str, tuple[str, int]] = {}  # message id -> (sha256, enqueue_seq)
        self.acks: dict[str, str] = {}  # enqueued (undelivered) ack id -> acked message id
        self.enqueue_seq = 0
        self.step = 0
        self.slots: set[tuple[str, int]] = set()
        self.checkpoints = 0
        self.segments = 0
        self.last_checkpoint: dict[str, Any] | None = None
        self.worker_attempts: dict[tuple[str, str, int], str] = {}
        self.worker_cancellations: set[str] = set()
        self.worker_results: set[tuple[str, str]] = set()
        self.verification: dict[tuple[str, str], int | tuple[str, str]] = {}
        self.verified_deliveries: set[tuple[str, str]] = set()
        self.ledger_version = 0
        self.proposed_decisions: set[str] = set()
        self.committed_decisions: set[str] = set()
        self.merged = False
        self.orchestrated = False

    # The checker

    def check(self, record: Mapping[str, Any], *, line: bytes | None = None) -> None:
        if not isinstance(record, Mapping):
            raise TeamJournalError("a record must be an object", seq=self.seq)
        seq = record.get("seq")
        event = record.get("event")
        if seq != self.seq:
            raise TeamJournalError(f"expected seq {self.seq}, found {seq!r}", seq=self.seq, field="seq")
        if self.finished:
            raise TeamJournalError("records after run_finished", seq=seq, field="event")
        if event not in EVENT_FIELDS:
            raise TeamJournalError(f"unknown event {event!r}", seq=seq, field="event")
        required, optional = EVENT_FIELDS[event]
        fields = set(record)
        missing = (required | COMMON_FIELDS) - fields
        unexpected = fields - required - optional - COMMON_FIELDS
        if missing:
            raise TeamJournalError(f"{event} is missing {sorted(missing)}", seq=seq, field=sorted(missing)[0])
        if unexpected:
            raise TeamJournalError(f"{event} has unexpected {sorted(unexpected)}", seq=seq, field=sorted(unexpected)[0])
        if not isinstance(record["recorded_at"], str) or not _TIME.fullmatch(record["recorded_at"]):
            raise TeamJournalError("recorded_at must be a UTC ISO time", seq=seq, field="recorded_at")
        texts = []
        for name in _FREE_FIELDS:
            value = record.get(name)
            if value is None:
                continue
            if isinstance(value, (Mapping, list)):
                for path in _walk_keys(value, f"/{name}"):
                    if path.rsplit("/", 1)[-1].lower() in FORBIDDEN_KEYS:
                        raise TeamJournalError("forbidden key in a team record", seq=seq, field=path)
            texts.extend(_strings(value))
        if texts and find_secrets("\n".join(texts)):
            raise TeamJournalError("secret-like value in a team record", seq=seq, field="value")
        if event != "run_started" and not self.started:
            raise TeamJournalError("run_started must be the first record", seq=seq, field="event")
        if event in _ORCHESTRATOR_FIELDS:
            self._orchestrator_event(record, seq)
        else:
            getattr(self, f"_{event}")(record, seq)
        data = line if line is not None else line_bytes(record)
        self.raw_chain = chain(self.raw_chain, data)
        self.semantic_chain = chain(self.semantic_chain, line_bytes(semantic(record)))
        self.seq += 1

    # Field helpers

    def _hash(self, record: Mapping[str, Any], name: str, seq: int, *, nullable: bool = False) -> None:
        value = record[name]
        if value is None and nullable:
            return
        if not isinstance(value, str) or not SHA256.fullmatch(value):
            raise TeamJournalError(f"{name} must be a sha256 hex digest", seq=seq, field=name)

    def _agent(self, record: Mapping[str, Any], name: str, seq: int, *, kernel: bool = False,
               nullable: bool = False) -> str | None:
        value = record[name]
        if value is None and nullable:
            return None
        if kernel and value == KERNEL:
            return KERNEL
        if not isinstance(value, str) or value not in self.agents:
            raise TeamJournalError(f"{name} must name a registered agent", seq=seq, field=name)
        return value

    def _message_id(self, record: Mapping[str, Any], name: str, seq: int, *, nullable: bool = False) -> None:
        value = record[name]
        if value is None and nullable:
            return
        if not isinstance(value, str) or not MESSAGE_ID.fullmatch(value):
            raise TeamJournalError(f"{name} must be a message id", seq=seq, field=name)

    def _text(self, record: Mapping[str, Any], name: str, seq: int, *, nullable: bool = True) -> None:
        value = record[name]
        if value is None and nullable:
            return
        if not isinstance(value, str) or not value or len(value) > 512:
            raise TeamJournalError(f"{name} must be a short string", seq=seq, field=name)

    def _counts(self, record: Mapping[str, Any], seq: int, *names: str) -> None:
        for name in names:
            if not _is_count(record[name]):
                raise TeamJournalError(f"{name} must be a non-negative integer", seq=seq, field=name)

    # Events

    def _run_started(self, record: Mapping[str, Any], seq: int) -> None:
        if seq != 0 or self.started:
            raise TeamJournalError("run_started must be the first record", seq=seq, field="event")
        if record["version"] != TEAM_JOURNAL_VERSION:
            raise TeamJournalError(f"journal version {record['version']!r} is not {TEAM_JOURNAL_VERSION}", seq=seq,
                                   field="version")
        if not isinstance(record["team_id"], str) or not TEAM_ID.fullmatch(record["team_id"]):
            raise TeamJournalError("team_id must be team_ and 24 hex digits", seq=seq, field="team_id")
        self._hash(record, "manifest_sha256", seq)
        self._counts(record, seq, "agents", "payload_limit", "max_running")
        if not isinstance(record["episode_key"], Mapping) or not isinstance(record["mailbox"], Mapping):
            raise TeamJournalError("episode_key and mailbox are objects", seq=seq, field="episode_key")
        self.started = True
        self.orchestrated = record["topology"] == "orchestrator"
        self.run_id = record["run_id"]
        self.team_id = record["team_id"]
        self.manifest_sha256 = record["manifest_sha256"]

    def _orchestrator_event(self, record: Mapping[str, Any], seq: int) -> None:
        def require(condition: bool, field: str) -> None:
            if not condition:
                raise TeamJournalError("invalid orchestration record", seq=seq, field=field)

        event = record["event"]
        require(self.orchestrated and not self.merged, "event")
        for field in _ORCHESTRATOR_FIELDS[event].split():
            value = record[field]
            if field.endswith("_sha256"):
                self._hash(record, field, seq, nullable=field.startswith("judge_"))
            elif field in {"actor_id", "recipient", "agent_id"}:
                self._agent(record, field, seq)
            elif field in {"index", "bytes", "version", "catalog_revision"}:
                self._counts(record, seq, field)
            elif field in {"decision_id", "previous_decision_id"}:
                require(isinstance(value, str) and bool(RUN_ID.fullmatch(value)), field)
            elif field in {"readers", "merged", "pending"}:
                allowed = self.proposed_decisions if field == "pending" else self.agents
                require(isinstance(value, list) and all(isinstance(x, str) and x in allowed for x in value), field)
            elif field == "handle":
                require(isinstance(value, str) and bool(re.fullmatch(r"blob://sha256:[0-9a-f]{64}", value)), field)
            elif field == "trust":
                require(value in ("trusted", "untrusted"), field)
            elif field in {"field", "first_failing_field"}:
                require(value is None and field == "first_failing_field" or
                        isinstance(value, str) and value.startswith("/") and len(value) <= 8192, field)
            elif field == "code":
                require(isinstance(value, str) and bool(CODE.fullmatch(value)), field)
            elif field == "passed":
                require(type(value) is bool, field)
            elif field == "verdict":
                require(value in ("accepted", "rejected", "stale_ledger", "setup_failure", "infrastructure"), field)
            elif field == "stale":
                require(isinstance(value, list) and all(
                    isinstance(x, dict) and set(x) == {"key", "old_version", "new_version"}
                    and isinstance(x["key"], str) and bool(re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", x["key"]))
                    and _is_count(x["old_version"]) and _is_count(x["new_version"])
                    and x["old_version"] < x["new_version"] <= self.ledger_version for x in value), field)
            elif field == "outcome":
                require(value in tuple(item.value for item in TeamOutcome), field)
        if event.startswith("decision_"):
            identifier = record["decision_id"]
            version = record["version"]
            if event == "decision_proposed":
                require(version == self.ledger_version, "version")
                require(identifier not in self.proposed_decisions | self.committed_decisions, "decision_id")
                self.proposed_decisions.add(identifier)
            else:
                require(record["actor_id"] == self.root, "actor_id")
                require(identifier in self.proposed_decisions and version == self.ledger_version + 1, "version")
                if event == "decision_superseded":
                    require(record["previous_decision_id"] in self.committed_decisions, "previous_decision_id")
                self.ledger_version = version
                self.proposed_decisions.remove(identifier)
                self.committed_decisions.add(identifier)
        elif event == "ledger_snapshot":
            require(record["version"] == self.ledger_version, "version")
            require(record["pending"] == sorted(self.proposed_decisions), "pending")
        elif event == "merge_finished":
            require(record["actor_id"] == self.root, "actor_id")
            require(record["pending"] == sorted(self.proposed_decisions), "pending")
            require(set(record["merged"]) <= {a for a, _ in self.verified_deliveries}, "merged")
            self.merged = True
        else:
            key = record["agent_id"], record["result_sha256"]
            require(key in self.worker_results, "result_sha256")
            if event == "artifact_written":
                require(record["handle"].endswith(record["artifact_sha256"]) and record["catalog_revision"] > 0,
                        "handle")
            elif event == "artifact_granted":
                require(bool(record["readers"]) and len(set(record["readers"])) == len(record["readers"]), "readers")
                if self.root in record["readers"]:
                    prior = self.verification.get(key)
                    require(isinstance(prior, tuple) and prior[0] == "accepted", "readers")
            elif event == "verification_started":
                require(key not in self.verification, "result_sha256")
                self.verification[key] = 0
            elif event == "verifier_check":
                require(self.verification.get(key) == record["index"], "index")
                self.verification[key] = record["index"] + 1
            elif event == "verification_finished":
                require(type(self.verification.get(key)) is int, "result_sha256")
                self.verification[key] = record["verdict"], record["report_sha256"]
            elif event == "verified_result_delivered":
                require(key not in self.verified_deliveries and record["recipient"] == self.root, "recipient")
                require(self.verification.get(key) == ("accepted", record["report_sha256"]), "report_sha256")
                self.verified_deliveries.add(key)

    def _run_resumed(self, record: Mapping[str, Any], seq: int) -> None:
        self._counts(record, seq, "journal_seq", "segment")
        if record["journal_seq"] != seq:
            raise TeamJournalError("a resume names the journal length it continues", seq=seq, field="journal_seq")
        if record["segment"] != self.segments + 1:
            raise TeamJournalError("resume segments count up by one", seq=seq, field="segment")
        last = self.last_checkpoint
        if last is None:
            if record["checkpoint_index"] is not None or record["checkpoint_sha256"] is not None:
                raise TeamJournalError("a resume without a checkpoint names none", seq=seq, field="checkpoint_sha256")
        elif (record["checkpoint_index"] != last["checkpoint_index"]
              or record["checkpoint_sha256"] != last["checkpoint_sha256"]):
            raise TeamJournalError("a resume names the last recorded checkpoint", seq=seq, field="checkpoint_sha256")
        self.segments += 1

    def _agent_registered(self, record: Mapping[str, Any], seq: int) -> None:
        agent = record["agent_id"]
        if not isinstance(agent, str) or not _AGENT.fullmatch(agent) or agent == KERNEL or agent in self.agents:
            raise TeamJournalError("agent_id must be a new agent id", seq=seq, field="agent_id")
        if record["parent_id"] is None:
            if self.root is not None:
                raise TeamJournalError("a team has exactly one root", seq=seq, field="parent_id")
            self.root = agent
        else:
            self._agent(record, "parent_id", seq)
        self._hash(record, "manifest_sha256", seq)
        self._counts(record, seq, "attempt")
        if record["mailbox_id"] != f"mbx_{agent}":
            raise TeamJournalError("mailbox_id is mbx_ and the agent id", seq=seq, field="mailbox_id")
        if not isinstance(record["budget"], Mapping) or not isinstance(record["actor"], str):
            raise TeamJournalError("budget is an object and actor a kind name", seq=seq, field="budget")
        self.agents[agent] = ActorState.CREATED.value

    def _agent_state(self, record: Mapping[str, Any], seq: int) -> None:
        agent = self._agent(record, "agent_id", seq)
        assert agent is not None
        if record["from"] != self.agents[agent]:
            raise TeamJournalError(f"{agent} is {self.agents[agent]}, not {record['from']!r}", seq=seq, field="from")
        try:
            target = check_transition(record["from"], record["to"])
        except (TransitionError, ValueError):
            raise TeamJournalError("state change outside the transition table", seq=seq, field="to") from None
        if record["blocked_on"] is not None and target is not ActorState.WAITING:
            raise TeamJournalError("only a waiting agent is blocked", seq=seq, field="blocked_on")
        failure = record["terminal_failure"]
        if target is ActorState.FAILED and failure not in FAILURE_CODES:
            raise TeamJournalError("a failed agent names a known failure code", seq=seq, field="terminal_failure")
        if failure is not None and target not in (ActorState.FAILED, ActorState.CANCELLED):
            raise TeamJournalError("only a failed or cancelled agent has a failure code", seq=seq,
                                   field="terminal_failure")
        self._text(record, "reason", seq)
        self.agents[agent] = target.value

    def _message_enqueued(self, record: Mapping[str, Any], seq: int) -> None:
        self._message_id(record, "message_id", seq)
        self._hash(record, "message_sha256", seq)
        self._hash(record, "payload_sha256", seq)
        try:
            kind, lane = MessageKind(record["kind"]), Lane(record["lane"])
        except ValueError:
            raise TeamJournalError("unknown kind or lane", seq=seq, field="kind") from None
        self._agent(record, "sender", seq, kernel=True)
        self._agent(record, "recipient", seq, kernel=(kind is MessageKind.ACK))
        self._counts(record, seq, "sender_seq", "attempt", "ledger_version", "bytes", "enqueue_seq")
        self._message_id(record, "causation_id", seq, nullable=True)
        self._message_id(record, "parent_message_id", seq, nullable=True)
        if record["trust"] not in ("trusted", "untrusted"):
            raise TeamJournalError("trust is trusted or untrusted", seq=seq, field="trust")
        if record["enqueue_seq"] != self.enqueue_seq:
            raise TeamJournalError(f"expected enqueue_seq {self.enqueue_seq}", seq=seq, field="enqueue_seq")
        message_id = record["message_id"]
        if lane is Lane.ACK:
            if kind is not MessageKind.ACK:
                raise TeamJournalError("only acks use the ack lane", seq=seq, field="lane")
            acked = record["causation_id"]
            pending = self.pending.get(acked)
            terminal = {state.value for state in TERMINAL_STATES}
            if pending is None or acked in self.acks.values():
                raise TeamJournalError("an ack names an accepted, unacknowledged message", seq=seq,
                                       field="causation_id")
            if pending[0] != "delivered" and self.agents.get(pending[2]) not in terminal:
                raise TeamJournalError("an undelivered message is acknowledged only when its recipient is terminal",
                                       seq=seq, field="causation_id")
            if record["sender"] != pending[2] or record["recipient"] != pending[1]:
                raise TeamJournalError("an ack goes from the message's recipient back to its sender", seq=seq,
                                       field="recipient")
            self.acks[message_id] = acked
        else:
            if kind is MessageKind.ACK or (lane is Lane.CONTROL) != (kind in (MessageKind.CANCEL, MessageKind.FAILURE)):
                raise TeamJournalError("control kinds use the control lane, others the ordinary lane", seq=seq,
                                       field="lane")
            if message_id in self.accepted:
                raise TeamJournalError("a message is accepted once", seq=seq, field="message_id")
            if self.agents.get(record["recipient"]) in {state.value for state in TERMINAL_STATES}:
                raise TeamJournalError("a terminal agent accepts no message", seq=seq, field="recipient")
            self.accepted[message_id] = (record["message_sha256"], record["enqueue_seq"])
            self.pending[message_id] = ("queued", record["sender"], record["recipient"])
        self.enqueue_seq += 1

    def _message_delivered(self, record: Mapping[str, Any], seq: int) -> None:
        self._message_id(record, "message_id", seq)
        self._counts(record, seq, "enqueue_seq", "overtakes")
        if not isinstance(record["aged"], bool):
            raise TeamJournalError("aged is a boolean", seq=seq, field="aged")
        message_id = record["message_id"]
        lane = record["lane"]
        if lane == Lane.ACK.value:
            acked = self.acks.pop(message_id, None)
            if acked is None:
                raise TeamJournalError("an ack is delivered once, after it was enqueued", seq=seq, field="message_id")
            self.pending.pop(acked, None)
            return
        self._agent(record, "recipient", seq)
        pending = self.pending.get(message_id)
        if pending is None or pending[0] != "queued" or pending[2] != record["recipient"]:
            raise TeamJournalError("a message is delivered once, to its recipient, after it was accepted", seq=seq,
                                   field="message_id")
        if self.accepted[message_id][1] != record["enqueue_seq"]:
            raise TeamJournalError("delivery names the acceptance sequence", seq=seq, field="enqueue_seq")
        self.pending[message_id] = ("delivered", pending[1], pending[2])

    def _message_deduplicated(self, record: Mapping[str, Any], seq: int) -> None:
        self._message_id(record, "message_id", seq)
        known = self.accepted.get(record["message_id"])
        if known is None or known[0] != record["message_sha256"]:
            raise TeamJournalError("only an accepted message with the same hash is deduplicated", seq=seq,
                                   field="message_sha256")
        if record["original_enqueue_seq"] != known[1]:
            raise TeamJournalError("deduplication names the original acceptance", seq=seq,
                                   field="original_enqueue_seq")
        self._agent(record, "sender", seq, kernel=True)
        self._agent(record, "recipient", seq)

    def _scheduler_decision(self, record: Mapping[str, Any], seq: int) -> None:
        if record["step"] != self.step:
            raise TeamJournalError(f"expected decision step {self.step}", seq=seq, field="step")
        if record["action"] not in DECISION_ACTIONS:
            raise TeamJournalError(f"unknown scheduler action {record['action']!r}", seq=seq, field="action")
        self._agent(record, "agent_id", seq, nullable=True)
        self._message_id(record, "message_id", seq, nullable=True)
        if record["lane"] is not None and record["lane"] not in (Lane.CONTROL.value, Lane.ORDINARY.value):
            raise TeamJournalError("lane is control, ordinary, or null", seq=seq, field="lane")
        self._text(record, "reason", seq)
        if record["action"] == "deadlock" and not isinstance(record["witness"], Mapping):
            raise TeamJournalError("a deadlock names its ordered witness", seq=seq, field="witness")
        self.step += 1

    def _slot_acquired(self, record: Mapping[str, Any], seq: int) -> None:
        agent = self._agent(record, "agent_id", seq)
        self._counts(record, seq, "call_index")
        self._hash(record, "request_sha256", seq)
        key = (str(agent), record["call_index"])
        if key in self.slots:
            raise TeamJournalError("a call holds one slot lease at a time", seq=seq, field="call_index")
        self.slots.add(key)

    def _slot_released(self, record: Mapping[str, Any], seq: int) -> None:
        agent = self._agent(record, "agent_id", seq)
        key = (str(agent), record["call_index"])
        if key not in self.slots:
            raise TeamJournalError("a released slot was acquired by the same call", seq=seq, field="call_index")
        self.slots.discard(key)
        self._hash(record, "request_sha256", seq)
        self._hash(record, "response_sha256", seq, nullable=True)
        if record["status"] not in SLOT_STATUSES:
            raise TeamJournalError(f"slot status must be one of {SLOT_STATUSES}", seq=seq, field="status")

    def _budget_decision(self, record: Mapping[str, Any], seq: int) -> None:
        self._agent(record, "agent_id", seq)
        if record["budget"] not in BUDGET_NAMES:
            raise TeamJournalError(f"budget must be one of {BUDGET_NAMES}", seq=seq, field="budget")
        if "clock" in record:
            for name in ("used", "limit", "clock"):
                value = record[name]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise TeamJournalError("invalid budget measurement", seq=seq, field=name)
        else:
            self._counts(record, seq, "used", "limit")
        if record["decision"] not in ("allow", "deny"):
            raise TeamJournalError("decision is allow or deny", seq=seq, field="decision")

    def _worker_key(self, record: Mapping[str, Any], seq: int) -> tuple[str, str, int]:
        agent = self._agent(record, "agent_id", seq)
        self._hash(record, "brief_sha256", seq)
        self._counts(record, seq, "attempt")
        if record["attempt"] < 1:
            raise TeamJournalError("worker attempt starts at one", seq=seq, field="attempt")
        return agent, record["brief_sha256"], record["attempt"]

    def _worker_transition(self, record: Mapping[str, Any], seq: int, before: str | None, after: str) -> None:
        key = self._worker_key(record, seq)
        if self.worker_attempts.get(key) != before:
            raise TeamJournalError("worker attempt is out of order", seq=seq, field="event")
        self.worker_attempts[key] = after

    def _brief_proposed(self, record: Mapping[str, Any], seq: int) -> None:
        self._worker_transition(record, seq, None, "proposed")

    def _brief_checked(self, record: Mapping[str, Any], seq: int) -> None:
        if type(record["valid"]) is not bool or (record["code"] is None) != record["valid"]:
            raise TeamJournalError("invalid Brief check", seq=seq, field="valid")
        self._text(record, "code", seq)
        self._hash(record, "delegation_sha256", seq, nullable=not record["valid"])
        self._worker_transition(record, seq, "proposed", "checked" if record["valid"] else "rejected")

    def _brief_committed(self, record: Mapping[str, Any], seq: int) -> None:
        self._hash(record, "delegation_sha256", seq)
        self._worker_transition(record, seq, "checked", "committed")

    def _worker_started(self, record: Mapping[str, Any], seq: int) -> None:
        self._counts(record, seq, "ledger_version")
        self._worker_path(record, seq)
        self._worker_transition(record, seq, "committed", "started")

    def _worker_path(self, record: Mapping[str, Any], seq: int) -> None:
        agent, brief, attempt = self._worker_key(record, seq)
        if record["path"] != f"workers/{agent}-{brief[:24]}-{attempt}":
            raise TeamJournalError("worker path does not name the attempt", seq=seq, field="path")

    def _worker_finished(self, record: Mapping[str, Any], seq: int) -> None:
        from .briefs import ResultStatus

        self._worker_path(record, seq)
        self._hash(record, "receipt_sha256", seq)
        self._hash(record, "result_sha256", seq)
        for name in ("child_manifest_sha256", "child_journal_sha256"):
            self._hash(record, name, seq, nullable=True)
        if record["status"] not in {status.value for status in ResultStatus}:
            raise TeamJournalError("unknown worker result status", seq=seq, field="status")
        if record["effects"] not in {"none", "completed", "unknown"} or type(record["late"]) is not bool:
            raise TeamJournalError("invalid worker outcome flags", seq=seq, field="effects")
        self._worker_transition(record, seq, "started", "finished")
        self.worker_results.add((record["agent_id"], record["result_sha256"]))

    def _worker_failed(self, record: Mapping[str, Any], seq: int) -> None:
        if self.worker_attempts.get(self._worker_key(record, seq)) != "finished":
            raise TeamJournalError("worker failure requires a completed attempt record", seq=seq, field="event")
        self._text(record, "code", seq, nullable=False)

    def _retry_decision(self, record: Mapping[str, Any], seq: int) -> None:
        if self.worker_attempts.get(self._worker_key(record, seq)) != "finished":
            raise TeamJournalError("retry decision requires a completed attempt", seq=seq, field="event")
        self._hash(record, "supervision_sha256", seq)
        if record["action"] not in {"retry", "reassign", "escalate"}:
            raise TeamJournalError("unknown retry action", seq=seq, field="action")
        self._text(record, "reason", seq, nullable=False)

    def _cancel_requested(self, record: Mapping[str, Any], seq: int) -> None:
        agent = self._agent(record, "agent_id", seq)
        if agent in self.worker_cancellations or record["code"] not in FAILURE_CODES:
            raise TeamJournalError("invalid cancellation request", seq=seq, field="code")
        self.worker_cancellations.add(agent)

    def _cancel_acknowledged(self, record: Mapping[str, Any], seq: int) -> None:
        agent = self._agent(record, "agent_id", seq)
        if agent not in self.worker_cancellations or record["code"] not in FAILURE_CODES:
            raise TeamJournalError("invalid cancellation acknowledgement", seq=seq, field="code")
        self.worker_cancellations.remove(agent)

    def _failure_reported(self, record: Mapping[str, Any], seq: int) -> None:
        self._agent(record, "agent_id", seq, kernel=True)
        if record["code"] not in FAILURE_CODES:
            raise TeamJournalError(f"unknown failure code {record['code']!r}", seq=seq, field="code")
        self._text(record, "reason", seq)
        self._message_id(record, "message_id", seq, nullable=True)

    def _child_linked(self, record: Mapping[str, Any], seq: int) -> None:
        self._agent(record, "agent_id", seq)
        if record["kind"] not in CHILD_KINDS:
            raise TeamJournalError(f"child kind must be one of {CHILD_KINDS}", seq=seq, field="kind")
        path = record["path"]
        if not isinstance(path, str) or not _PATH.fullmatch(path) or ".." in path.split("/"):
            raise TeamJournalError("a child path is a safe run-relative path", seq=seq, field="path")
        self._hash(record, "sha256", seq)
        self._hash(record, "manifest_sha256", seq, nullable=True)
        self._counts(record, seq, "bytes")

    def _checkpoint(self, record: Mapping[str, Any], seq: int) -> None:
        self._counts(record, seq, "checkpoint_index", "journal_seq", "step")
        self._hash(record, "checkpoint_sha256", seq)
        self._hash(record, "journal_prefix_sha256", seq)
        if record["checkpoint_index"] != self.checkpoints:
            raise TeamJournalError(f"expected checkpoint index {self.checkpoints}", seq=seq, field="checkpoint_index")
        if record["journal_seq"] != seq or record["journal_prefix_sha256"] != self.semantic_chain:
            raise TeamJournalError("a checkpoint names the exact semantic journal prefix before it", seq=seq,
                                   field="journal_prefix_sha256")
        if record["step"] != self.step:
            raise TeamJournalError("a checkpoint names the next decision step", seq=seq, field="step")
        if any(state[0] == "delivered" for state in self.pending.values()) or self.slots or self.acks:
            raise TeamJournalError("a checkpoint is taken only at a safe point (nothing in flight)", seq=seq,
                                   field="event")
        self.checkpoints += 1
        self.last_checkpoint = dict(record)

    def _run_finished(self, record: Mapping[str, Any], seq: int) -> None:
        if self.orchestrated and not self.merged:
            raise TeamJournalError("orchestrated run requires a merge record", seq=seq, field="event")
        try:
            TeamOutcome(record["outcome"])
        except ValueError:
            raise TeamJournalError("unknown team outcome", seq=seq, field="outcome") from None
        terminal = {state.value for state in TERMINAL_STATES}
        open_agents = [agent for agent, state in self.agents.items() if state not in terminal]
        if open_agents:
            raise TeamJournalError(f"the team finished with nonterminal agents {open_agents[:3]}", seq=seq,
                                   field="states")
        if self.pending or self.acks:
            raise TeamJournalError("the team finished with accepted-but-unacknowledged messages", seq=seq,
                                   field="messages")
        if self.worker_cancellations or any(state not in {"finished", "rejected"} for state in self.worker_attempts.values()):
            raise TeamJournalError("team finished with open supervised work", seq=seq, field="workers")
        self._text(record, "reason", seq)
        self.finished = True


def iter_team_journal(path: str | Path, *, state: TeamJournalState | None = None) -> Iterator[dict[str, Any]]:
    """Every record in order, strictly checked as it is read (streaming; nothing is held but the checker)."""
    path = Path(path)
    state = state or TeamJournalState()
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                raise TeamJournalError("the journal ends in a torn line; reopen it for appending to trim it",
                                       seq=state.seq, field="line")
            data = raw[:-1]
            try:
                record = strict_json_loads(data.decode("utf-8"))
            except (StrictJSONError, UnicodeDecodeError) as exc:
                raise TeamJournalError(f"not strict JSON: {exc}", seq=state.seq, field="line") from None
            if not isinstance(record, dict):
                raise TeamJournalError("a record must be an object", seq=state.seq, field="line")
            if line_bytes(record) != data:
                raise TeamJournalError("a record is not in canonical line form", seq=state.seq, field="line")
            state.check(record, line=data)
            yield record


def verify_team_journal(path: str | Path) -> TeamJournalState:
    """Strictly read the whole journal; returns the final checker (its chains, counts, and open state)."""
    state = TeamJournalState()
    for _ in iter_team_journal(path, state=state):
        pass
    return state


def trim_torn_tail(path: str | Path) -> bool:
    """Drop an unterminated last line (a crash mid-append). Returns whether the file changed."""
    path = Path(path)
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    with path.open("r+b") as handle:
        handle.truncate(data.rfind(b"\n") + 1)
        handle.flush()
        os.fsync(handle.fileno())
    return True


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


class TeamJournal:
    """Appends checked, redacted records to ``team.jsonl`` (module docstring). Reopening resumes at the next seq
    after trimming a torn tail and strictly re-reading every record."""

    def __init__(self, path: str | Path, *, secrets: Sequence[str] = (), fsync_every: int = 256) -> None:
        if fsync_every < 1:
            raise ValueError("fsync_every must be positive")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        environment = [os.environ.get(name, "") for name in ENVIRONMENT_SECRETS]
        self._secrets = tuple(sorted({value for value in (*secrets, *environment) if value}, key=len, reverse=True))
        self._recorder = JsonlRecorder(self.path, secrets=self._secrets)
        self._lock = threading.Lock()
        self.fsync_every = fsync_every
        self.trimmed = trim_torn_tail(self.path)
        self.state = TeamJournalState()
        if self.path.exists():
            verify = self.state
            for _ in iter_team_journal(self.path, state=verify):
                pass
        self._handle = self.path.open("ab")
        self._unsynced = 0
        self.closed = False

    @property
    def seq(self) -> int:
        return self.state.seq

    @property
    def raw_chain(self) -> str:
        return self.state.raw_chain

    @property
    def semantic_chain(self) -> str:
        return self.state.semantic_chain

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        """Check, redact, and append one record (flushed now, fsynced in groups and at safe points)."""
        with self._lock:
            if self.closed:
                raise TeamJournalError("the journal is closed", seq=self.state.seq, field="event")
            record = {"event": event, "seq": self.state.seq, **fields, "recorded_at": utc_now()}
            data = line_bytes(record)
            text = data.decode("utf-8")
            if any(secret in text for secret in self._secrets):  # redaction is the identity unless a value occurs
                record = self._recorder.snapshot(record)
                data = line_bytes(record)
            self.state.check(record, line=data)
            self._handle.write(data + b"\n")
            self._handle.flush()
            self._unsynced += 1
            if self._unsynced >= self.fsync_every or event in ("checkpoint", "run_finished", "run_resumed"):
                self._sync()
            return record

    def _sync(self) -> None:
        if self._unsynced:
            os.fsync(self._handle.fileno())
            self._unsynced = 0

    def sync(self) -> None:
        with self._lock:
            if not self.closed:
                self._handle.flush()
                self._sync()

    def close(self) -> None:
        with self._lock:
            if not self.closed:
                self._handle.flush()
                self._sync()
                self._handle.close()
                self.closed = True

    def __enter__(self) -> TeamJournal:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def semantic_sha256(path: str | Path) -> str:
    """The semantic chain of a journal (volatile fields excluded): equal for a run and its recorded replay."""
    return verify_team_journal(path).semantic_chain


__all__ = [
    "CHOICE_ACTIONS",
    "COMMON_FIELDS",
    "DECISION_ACTIONS",
    "DERIVED_ACTIONS",
    "EVENT_FIELDS",
    "TeamJournal",
    "TeamJournalError",
    "TeamJournalState",
    "VOLATILE_FIELDS",
    "ZERO_CHAIN",
    "chain",
    "first_difference",
    "iter_team_journal",
    "line_bytes",
    "semantic",
    "semantic_sha256",
    "trim_torn_tail",
    "utc_now",
    "verify_team_journal",
]
