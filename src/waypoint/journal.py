"""The run-level journal: one strict, contiguous ``run.jsonl`` per Waypoint run.

Multi-unit state never goes into a Steadyhand episode journal as if it were one
model history. Each unit's episode keeps its ordinary Steadyhand journal and
manifest under ``journals/``; ``run.jsonl`` links them by episode id and file
hashes. Events (version ``WAYPOINT_JOURNAL_VERSION``, independent of
Steadyhand's ``JOURNAL_VERSION``)::

    run_started    run_id, version, manifest_sha256, mode, units
    run_resumed    run_id, manifest_sha256, segment, pending, done
    unit_started   unit_id, task_id, variant, repeat, attempt, run_label, episode_id
    episode_ref    unit_id, episode_id, journal, journal_sha256, child_manifest_sha256, completed
    unit_finished  unit_id, attempt, outcome, task_success, reason_code, result_sha256, purposes, replay_verified
    run_finished   run_id, units, finished, outcomes

Part 2 adds planning events (additive: part 1 records keep their meaning and
the version stays 1). A planning belongs to an open unit or, with
``unit_id: null``, to a planning-only run::

    planning_started   planning_id, unit_id, task_id, profile, configuration, configuration_sha256,
                       context, budget, registry, tool_contracts_sha256, model_sha256
    planner_attempt    planning_id, unit_id, task_id, stage, purpose, round, profile, request_sha256,
                       response_sha256, candidate_sha256, status, model_sha256, grammar_sha256,
                       prompt_sha256, schema_sha256, repair_attempts, usage, notes_sha256,
                       reasoning_sha256, diagnostic  (+ volatile timings, lease)
    plan_checked       planning_id, unit_id, round, candidate_sha256, plan_sha256, accepted,
                       diagnostics, diagnostic_count, topo_order, orphans, estimates
    policy_preflight   planning_id, unit_id, round, plan_sha256, node_id, tool, status,
                       arguments_sha256, deferred_arguments, decision, taint_before, taint_sources, reason
    plan_committed     planning_id, unit_id, plan_version, parent_sha256, plan, plan_sha256, schema_version
    planning_finished  planning_id, unit_id, task_id, outcome, rounds, model_calls, first_plan_valid,
                       first_candidate_repaired, plan_sha256, requested_grants

``plan_committed`` is the execution barrier: it needs an accepted
``plan_checked`` for the same plan hash, at most one per planning, and the
canonical plan must rebuild its own hash. Raw prompts and reasoning never
appear (only their hashes); rejected candidates are referenced by hash.

Part 3 adds execution events (still version 1, additive)::

    node_parsed        planning_id, unit_id, round, index, node_id, node_sha256, bytes, provisional (always true)
    execution_started  execution_id, unit_id, mode, planning_id, plan_sha256, plan_version, approval, plan,
                       configuration, configuration_sha256, resumed_from
    node_ready         execution_id, node_id, ready_seq, instances, trust, taint_sources
    ref_resolved       execution_id, node_id, argument, source_node, source_result_sha256, pointer, many,
                       value_sha256, bytes, items
    runtime_policy_decision  execution_id, node_id, instance_id, tool, arguments_sha256, verdict, rule_id,
                       reason_code, taint_before, taint_sources, policy_sha256, grant_id,
                       requested_grant_sha256, preflight_status, changed
    dependency_materialized  execution_id, node_id, instance_id, argument, value_sha256, bytes, handle, mode
    resource_acquired / resource_released  execution_id, node_id, instance_id, resource, mode
    node_started       execution_id, node_id, instance_id, attempt, kind, tool, arguments_sha256,
                       dependency_results, trust, run_label, snapshot, snapshot_sha256  (+ volatile timings)
    node_finished      execution_id, node_id, outcome, reason_code, completion_rule, instances, result_sha256,
                       output, output_sha256, trust, trust_sources, episodes, model_calls, tool_calls, usage,
                       result  (+ volatile timings)
    node_reused        execution_id, node_id, from_execution_id, result_sha256
    solver_attempt     execution_id, status, request_sha256, response_sha256, prompt_sha256, schema_sha256,
                       model_sha256, citations, answer_sha256, usage, reason_code  (+ volatile timings, lease)
    execution_finished execution_id, unit_id, outcome, reason_code, node_states, solver_status,
                       model_calls, tool_calls  (+ volatile wall_s and timings: node seconds, the measured
                       critical path, overtakes, lock waits)

``node_parsed`` is provisional evidence inside an open planning: it never
proves a node ran. An execution starts only after its planning finished with a
committed plan, or with ``permission_required`` (only ``policy_ask``
diagnostics) and a recorded plan-level ``approval`` naming the same plan hash;
an approved execution carries its canonical ``plan`` (which must rebuild the
hash), a committed one has ``plan: null`` because ``plan_committed`` holds it.
``node_started`` needs the node's ``node_ready`` and every dependency's
``node_finished`` (or ``node_reused``) DONE; it is not proof of a side effect:
the child journal (``episodes``) proves handler execution. Exclusive resources
are never held by two instances at once, every lock is released before its
node finishes, and an execution finishes with no lock held and every node
ended. A unit cannot finish with an execution still open.

Part 4 adds monitor and repair events (still version 1, additive; only the
``waypoint`` and ``adapt`` modes write them)::

    monitor_verdict    execution_id, node_id, attempt, postcondition_sha256, outcome, check_kind, reason_code,
                       instances, output_sha256, output, model_calls, tool_calls, verdict_sha256  (+ volatile timings)
    repair_decision    unit_id, planning_id, decision_index, execution_id, node_id, rung, reason_code, cause,
                       eligible, excluded, history, counts, plan_sha256, plan_version
    repair_call        unit_id, planning_id, decision_index, rung, stage, request_sha256, response_sha256,
                       candidate_sha256, status, prompt_sha256, schema_sha256, model_sha256, usage, diagnostic
                       (+ volatile timings, lease)
    plan_version       unit_id, planning_id, decision_index, plan_version, parent_version, parent_sha256,
                       plan_sha256, plan, cause, failed_nodes, diff, reuse, group, accepted, diagnostics, approval
    branch_skipped     unit_id, planning_id, group_id, node_id, reason
    repair_checkpoint  unit_id, planning_id, kind, journal_prefix_sha256, plan_sha256, plan_version,
                       node_states, done_artifacts, versions, decisions

A monitored DONE node (``completion_rule: monitor_pass``) needs a passing
``monitor_verdict`` for the same node in the same execution whose
``verdict_sha256`` is its result's ``monitor_ref``; a ``postcondition_failed``
node needs a failing one. A ``plan_version`` belongs to a finished planning of
an open unit, counts its versions up by one from its parent (the committed plan
is version 1), and must rebuild its plan hash and version; only an accepted
version can execute (``execution_started`` names it, with ``plan: null``).
``repair_checkpoint.journal_prefix_sha256`` is the running hash of every record
before it (``RunState.chain``), so a checkpoint links an exact journal prefix.

plus ``event``, ``seq`` (0, 1, 2, ... with no gap or duplicate), and
``recorded_at`` on every record; ``unit_finished`` may carry ``wall_s``.
``recorded_at``, ``wall_s``, ``timings``, and ``lease`` are volatile evidence and
never compared in replay; every other field is semantic. A unit that never
starts an episode (``did_not_fit``, ``unsupported``) has ``episode_id: null``
and no ``episode_ref``.

Secret values, authorization headers, environment dumps, raw reasoning, and
prompts are forbidden: records are redacted like every journal, the reader
refuses forbidden keys anywhere in a record, and secret-like values fail the
check. Each append is fsynced. A torn last line (a crash mid-write) is trimmed
only when the file is reopened for appending; a strict read refuses it.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.journal import ENVIRONMENT_SECRETS
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.recording import JsonlRecorder

from .tasks import find_secrets
from .types import INFRASTRUCTURE_ONLY, Outcome, Purpose, check_run_id

WAYPOINT_JOURNAL_VERSION = 1
COMMON_FIELDS = frozenset({"event", "seq", "recorded_at"})
VOLATILE_FIELDS = frozenset({"recorded_at", "wall_s", "timings", "lease"})
EVENT_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "run_started": (frozenset({"run_id", "version", "manifest_sha256", "mode", "units"}), frozenset()),
    "run_resumed": (frozenset({"run_id", "manifest_sha256", "segment", "pending", "done"}), frozenset()),
    "unit_started": (frozenset({"unit_id", "task_id", "variant", "repeat", "attempt", "run_label", "episode_id"}), frozenset()),
    "episode_ref": (frozenset({"unit_id", "episode_id", "journal", "journal_sha256", "child_manifest_sha256", "completed"}),
                    frozenset()),
    "unit_finished": (frozenset({"unit_id", "attempt", "outcome", "task_success", "reason_code", "result_sha256",
                                 "purposes", "replay_verified"}), frozenset({"wall_s"})),
    "run_finished": (frozenset({"run_id", "units", "finished", "outcomes"}), frozenset()),
    "planning_started": (frozenset({"planning_id", "unit_id", "task_id", "profile", "configuration", "configuration_sha256",
                                    "context", "budget", "registry", "tool_contracts_sha256", "model_sha256"}), frozenset()),
    "planner_attempt": (frozenset({"planning_id", "unit_id", "task_id", "stage", "purpose", "round", "profile",
                                   "request_sha256", "response_sha256", "candidate_sha256", "status", "model_sha256",
                                   "grammar_sha256", "prompt_sha256", "schema_sha256", "repair_attempts", "usage",
                                   "notes_sha256", "reasoning_sha256", "diagnostic"}), frozenset({"timings", "lease"})),
    "plan_checked": (frozenset({"planning_id", "unit_id", "round", "candidate_sha256", "plan_sha256", "accepted",
                                "diagnostics", "diagnostic_count", "topo_order", "orphans", "estimates"}), frozenset()),
    "policy_preflight": (frozenset({"planning_id", "unit_id", "round", "plan_sha256", "node_id", "tool", "status",
                                    "arguments_sha256", "deferred_arguments", "decision", "taint_before", "taint_sources",
                                    "reason"}), frozenset()),
    "plan_committed": (frozenset({"planning_id", "unit_id", "plan_version", "parent_sha256", "plan", "plan_sha256",
                                  "schema_version"}), frozenset()),
    "planning_finished": (frozenset({"planning_id", "unit_id", "task_id", "outcome", "rounds", "model_calls",
                                     "first_plan_valid", "first_candidate_repaired", "plan_sha256", "requested_grants"}),
                          frozenset()),
    # Part 3: provisional streaming intake and execution
    "node_parsed": (frozenset({"planning_id", "unit_id", "round", "index", "node_id", "node_sha256", "bytes",
                               "provisional"}), frozenset()),
    "execution_started": (frozenset({"execution_id", "unit_id", "mode", "planning_id", "plan_sha256", "plan_version",
                                     "approval", "plan", "configuration", "configuration_sha256", "resumed_from"}),
                          frozenset()),
    "node_ready": (frozenset({"execution_id", "node_id", "ready_seq", "instances", "trust", "taint_sources"}), frozenset()),
    "ref_resolved": (frozenset({"execution_id", "node_id", "argument", "source_node", "source_result_sha256", "pointer",
                                "many", "value_sha256", "bytes", "items"}), frozenset()),
    "runtime_policy_decision": (frozenset({"execution_id", "node_id", "instance_id", "tool", "arguments_sha256", "verdict",
                                           "rule_id", "reason_code", "taint_before", "taint_sources", "policy_sha256",
                                           "grant_id", "requested_grant_sha256", "preflight_status", "changed"}),
                                frozenset()),
    "dependency_materialized": (frozenset({"execution_id", "node_id", "instance_id", "argument", "value_sha256", "bytes",
                                           "handle", "mode"}), frozenset()),
    "resource_acquired": (frozenset({"execution_id", "node_id", "instance_id", "resource", "mode"}), frozenset()),
    "resource_released": (frozenset({"execution_id", "node_id", "instance_id", "resource", "mode"}), frozenset()),
    "node_started": (frozenset({"execution_id", "node_id", "instance_id", "attempt", "kind", "tool", "arguments_sha256",
                                "dependency_results", "trust", "run_label", "snapshot", "snapshot_sha256"}),
                     frozenset({"timings"})),
    "node_finished": (frozenset({"execution_id", "node_id", "outcome", "reason_code", "completion_rule", "instances",
                                 "result_sha256", "output", "output_sha256", "trust", "trust_sources", "episodes",
                                 "model_calls", "tool_calls", "usage", "result"}), frozenset({"timings"})),
    "node_reused": (frozenset({"execution_id", "node_id", "from_execution_id", "result_sha256"}), frozenset({"reuse_of"})),
    "solver_attempt": (frozenset({"execution_id", "status", "request_sha256", "response_sha256", "prompt_sha256",
                                  "schema_sha256", "model_sha256", "citations", "answer_sha256", "usage", "reason_code"}),
                       frozenset({"timings", "lease"})),
    "execution_finished": (frozenset({"execution_id", "unit_id", "outcome", "reason_code", "node_states",
                                      "solver_status", "model_calls", "tool_calls"}), frozenset({"wall_s", "timings"})),
    # Part 4: monitors, repair decisions, model repair calls, immutable plan versions, and logical checkpoints
    "monitor_verdict": (frozenset({"execution_id", "node_id", "attempt", "postcondition_sha256", "outcome", "check_kind",
                                   "reason_code", "instances", "output_sha256", "output", "model_calls", "tool_calls",
                                   "verdict_sha256"}), frozenset({"timings"})),
    "repair_decision": (frozenset({"unit_id", "planning_id", "decision_index", "execution_id", "node_id", "rung",
                                   "reason_code", "cause", "eligible", "excluded", "history", "counts", "plan_sha256",
                                   "plan_version"}), frozenset()),
    "repair_call": (frozenset({"unit_id", "planning_id", "decision_index", "rung", "stage", "request_sha256",
                               "response_sha256", "candidate_sha256", "status", "prompt_sha256", "schema_sha256",
                               "model_sha256", "usage", "diagnostic"}), frozenset({"timings", "lease"})),
    "plan_version": (frozenset({"unit_id", "planning_id", "decision_index", "plan_version", "parent_version",
                                "parent_sha256", "plan_sha256", "plan", "cause", "failed_nodes", "diff", "reuse", "group",
                                "accepted", "diagnostics", "approval"}), frozenset()),
    "branch_skipped": (frozenset({"unit_id", "planning_id", "group_id", "node_id", "reason"}), frozenset()),
    "repair_checkpoint": (frozenset({"unit_id", "planning_id", "kind", "journal_prefix_sha256", "plan_sha256",
                                     "plan_version", "node_states", "done_artifacts", "versions", "decisions"}),
                          frozenset()),
}
REPAIR_RUNGS = ("R0", "R1", "R2", "R3", "R4", "R5", "halt")
REPAIR_STAGES = ("decompose", "patch", "replan")
CHECKPOINT_KINDS = ("segment", "decision", "version")
BRANCH_SKIP_REASONS = ("or_branch_succeeded", "and_child_failed", "unknown_effects")
MONITOR_OUTCOMES = ("pass", "fail", "unavailable")
NODE_OUTCOMES = ("done", "failed", "did_not_fit", "infrastructure", "escalated", "skipped")
EXECUTION_OUTCOMES = ("completed", "failed", "did_not_fit", "infrastructure", "escalated", "budget_exhausted",
                      "ineligible")
_EXECUTION_ID = re.compile(r"ex_[0-9a-f]{24}")
_NODE_ID = re.compile(r"[a-z][a-z0-9_]{0,31}")
_INSTANCE_ID = re.compile(r"[a-z][a-z0-9_]{0,31}(\.[0-9]{1,4})?")
MAX_RECORDED_DIAGNOSTICS = 128
PLANNING_STAGES = ("notes", "plan")
PREFLIGHT_STATUSES = ("allow", "deny", "ask", "deferred", "subtask", "skipped")
# Keys that must never appear anywhere in a run record.
FORBIDDEN_KEYS = frozenset({
    "authorization", "api_key", "hf_token", "local_key", "environ", "environment_variables", "env",
    "reasoning", "reasoning_content", "messages", "prompt", "raw_prompt", "system_prompt", "headers",
})
_HASH = re.compile(r"[0-9a-f]{64}")
_UNIT_ID = re.compile(r"u_[0-9a-f]{24}")
_EPISODE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
_JOURNAL_PATH = re.compile(r"journals/[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.jsonl")
_PLANNING_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(\+00:00|Z)")


class RunJournalError(RuntimeError):
    """A run journal breaks a rule, or differs from its replay; names the record and field."""

    def __init__(self, message: str, *, seq: int | None = None, field: str | None = None) -> None:
        where = ", ".join(part for part in (f"seq {seq}" if seq is not None else "", f"field {field!r}" if field else "") if part)
        super().__init__(f"{message} ({where})" if where else message)
        self.seq = seq
        self.field = field


def _walk_keys(value: Any, path: str = "") -> Iterable[str]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            yield f"{path}/{key}"
            yield from _walk_keys(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _walk_keys(item, f"{path}/{index}")


def _is_count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


class RunState:
    """Incremental checker for one run journal's events (shared by the writer and the reader)."""

    def __init__(self) -> None:
        self.seq = 0
        self.run_id: str | None = None
        self.manifest_sha256: str | None = None
        self.open_units: dict[str, int] = {}  # unit_id -> attempt
        self.refs: set[str] = set()
        self.finished = False
        self.segments = 0
        self.plannings: dict[str, dict[str, Any]] = {}  # open plannings: unit, accepted plan hashes, committed hash
        self.planning_ids: set[str] = set()
        self.finished_plannings: dict[str, dict[str, Any]] = {}  # planning id -> outcome, committed and asked plan hashes
        self.executions: dict[str, dict[str, Any]] = {}  # open executions (part 3)
        self.execution_ids: set[str] = set()
        self._plans: dict[str, dict[str, tuple[str, ...]]] = {}  # plan hash -> node deps (committed or approved plans)
        self.node_results: dict[str, dict[str, dict[str, Any]]] = {}  # execution id -> node id -> finished summary
        # Part 4: the running prefix hash, accepted plan versions per planning, and decision indexes per planning.
        self.chain = "0" * 64
        self.versions: dict[str, dict[int, dict[str, Any]]] = {}  # planning id -> version -> {sha, accepted}
        self.decisions: dict[str, int] = {}  # planning id -> decisions recorded
        self.defer_chain = False  # replay: report prefix-hash breaks after the exact semantic comparison
        self.chain_problems: list[tuple[int, str]] = []

    def check(self, record: Mapping[str, Any]) -> None:
        if not isinstance(record, Mapping):
            raise RunJournalError("a record must be an object", seq=self.seq)
        seq = record.get("seq")
        event = record.get("event")
        if seq != self.seq:
            raise RunJournalError(f"expected seq {self.seq}, found {seq!r}", seq=self.seq, field="seq")
        if self.finished:
            raise RunJournalError("records after run_finished", seq=seq, field="event")
        if event not in EVENT_FIELDS:
            raise RunJournalError(f"unknown event {event!r}", seq=seq, field="event")
        required, optional = EVENT_FIELDS[event]
        fields = set(record)
        missing = (required | {"event", "seq", "recorded_at"}) - fields
        unexpected = fields - required - optional - COMMON_FIELDS
        if missing:
            raise RunJournalError(f"{event} is missing {sorted(missing)}", seq=seq, field=sorted(missing)[0])
        if unexpected:
            raise RunJournalError(f"{event} has unexpected {sorted(unexpected)}", seq=seq, field=sorted(unexpected)[0])
        for path in _walk_keys(dict(record)):
            if path.rsplit("/", 1)[-1].lower() in FORBIDDEN_KEYS:
                raise RunJournalError("forbidden key in a run record", seq=seq, field=path)
        if find_secrets(json.dumps(dict(record), ensure_ascii=False, sort_keys=True)):
            raise RunJournalError("secret-like value in a run record", seq=seq, field="value")
        if not isinstance(record["recorded_at"], str) or not _TIME.fullmatch(record["recorded_at"]):
            raise RunJournalError("recorded_at must be a UTC ISO time", seq=seq, field="recorded_at")
        getattr(self, f"_{event}")(record, seq)
        self.seq += 1
        import hashlib

        line = json.dumps(dict(record), ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
        self.chain = hashlib.sha256((self.chain + line).encode("utf-8")).hexdigest()

    def _hash(self, record: Mapping[str, Any], name: str, seq: int, *, nullable: bool = False) -> None:
        value = record[name]
        if value is None and nullable:
            return
        if not isinstance(value, str) or not _HASH.fullmatch(value):
            raise RunJournalError(f"{name} must be a sha256 hex digest", seq=seq, field=name)

    def _unit(self, record: Mapping[str, Any], seq: int, *, open_required: bool = True) -> str:
        unit_id = record["unit_id"]
        if not isinstance(unit_id, str) or not _UNIT_ID.fullmatch(unit_id):
            raise RunJournalError("unit_id must be u_ and 24 hex digits", seq=seq, field="unit_id")
        if open_required and unit_id not in self.open_units:
            raise RunJournalError(f"{record['event']} for a unit that is not running", seq=seq, field="unit_id")
        return unit_id

    def _run_started(self, record: Mapping[str, Any], seq: int) -> None:
        if seq != 0:
            raise RunJournalError("run_started must be the first record", seq=seq, field="event")
        try:
            self.run_id = check_run_id(record["run_id"])
        except ValueError:
            raise RunJournalError("bad run_id", seq=seq, field="run_id") from None
        if record["version"] != WAYPOINT_JOURNAL_VERSION:
            raise RunJournalError(f"journal version {record['version']!r} is not {WAYPOINT_JOURNAL_VERSION}", seq=seq, field="version")
        self._hash(record, "manifest_sha256", seq)
        self.manifest_sha256 = record["manifest_sha256"]
        if not isinstance(record["mode"], str) or not _is_count(record["units"]):
            raise RunJournalError("mode is text and units is a count", seq=seq, field="units")

    def _same_run(self, record: Mapping[str, Any], seq: int) -> None:
        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        if record["run_id"] != self.run_id:
            raise RunJournalError("run_id changed within the journal", seq=seq, field="run_id")

    def _run_resumed(self, record: Mapping[str, Any], seq: int) -> None:
        self._same_run(record, seq)
        if record["manifest_sha256"] != self.manifest_sha256:
            raise RunJournalError("a resumed segment names another manifest", seq=seq, field="manifest_sha256")
        self.segments += 1
        if record["segment"] != self.segments or not _is_count(record["pending"]) or not _is_count(record["done"]):
            raise RunJournalError("segments count up from 1 with pending/done counts", seq=seq, field="segment")
        self.open_units.clear()  # units interrupted by the crash are abandoned, not finished
        self.plannings.clear()
        self.executions.clear()  # an interrupted execution's DONE nodes may be reused (node_reused), never resumed in place

    def _unit_started(self, record: Mapping[str, Any], seq: int) -> None:
        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        unit_id = self._unit(record, seq, open_required=False)
        if unit_id in self.open_units:
            raise RunJournalError("a unit started twice without finishing", seq=seq, field="unit_id")
        if not _is_count(record["attempt"]) or record["attempt"] < 1 or not _is_count(record["repeat"]):
            raise RunJournalError("attempt counts from 1 and repeat is a count", seq=seq, field="attempt")
        episode = record["episode_id"]
        if episode is not None and (not isinstance(episode, str) or not _EPISODE_ID.fullmatch(episode)):
            raise RunJournalError("episode_id must be an episode id or null", seq=seq, field="episode_id")
        for name in ("task_id", "variant", "run_label"):
            if not isinstance(record[name], str) or not record[name]:
                raise RunJournalError(f"{name} must be text", seq=seq, field=name)
        self.open_units[unit_id] = record["attempt"]

    def _episode_ref(self, record: Mapping[str, Any], seq: int) -> None:
        unit_id = self._unit(record, seq)
        if not isinstance(record["journal"], str) or not _JOURNAL_PATH.fullmatch(record["journal"]):
            raise RunJournalError("journal must be journals/<episode_id>.jsonl", seq=seq, field="journal")
        if record["journal"] != f"journals/{record['episode_id']}.jsonl":
            raise RunJournalError("journal path and episode_id disagree", seq=seq, field="journal")
        self._hash(record, "journal_sha256", seq)
        self._hash(record, "child_manifest_sha256", seq)
        if not isinstance(record["completed"], bool):
            raise RunJournalError("completed is a boolean", seq=seq, field="completed")
        self.refs.add(unit_id)

    def _unit_finished(self, record: Mapping[str, Any], seq: int) -> None:
        unit_id = self._unit(record, seq)
        if record["attempt"] != self.open_units[unit_id]:
            raise RunJournalError("unit_finished attempt differs from unit_started", seq=seq, field="attempt")
        try:
            outcome = Outcome(record["outcome"])
        except ValueError:
            raise RunJournalError(f"unknown outcome {record['outcome']!r}", seq=seq, field="outcome") from None
        success = record["task_success"]
        if outcome in INFRASTRUCTURE_ONLY:
            if success is not None:
                raise RunJournalError("an infrastructure-only outcome has task_success null", seq=seq, field="task_success")
        elif success is not (outcome is Outcome.SUCCESS):
            raise RunJournalError("task_success disagrees with the outcome", seq=seq, field="task_success")
        self._hash(record, "result_sha256", seq)
        purposes = record["purposes"]
        if not isinstance(purposes, Mapping) or not all(key in {p.value for p in Purpose} and _is_count(value)
                                                        for key, value in purposes.items()):
            raise RunJournalError("purposes maps known call purposes to counts", seq=seq, field="purposes")
        if not isinstance(record["replay_verified"], bool):
            raise RunJournalError("replay_verified is a boolean", seq=seq, field="replay_verified")
        reason = record["reason_code"]
        if reason is not None and (not isinstance(reason, str) or not reason or len(reason) > 120):
            raise RunJournalError("reason_code is short text or null", seq=seq, field="reason_code")
        wall = record.get("wall_s")
        if wall is not None and (not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall < 0):
            raise RunJournalError("wall_s is a non-negative number", seq=seq, field="wall_s")
        if any(state["unit_id"] == unit_id for state in self.plannings.values()):
            raise RunJournalError("unit_finished while one of its plannings is still open", seq=seq, field="unit_id")
        if any(state["unit_id"] == unit_id for state in self.executions.values()):
            raise RunJournalError("unit_finished while one of its executions is still open", seq=seq, field="unit_id")
        del self.open_units[unit_id]

    def _run_finished(self, record: Mapping[str, Any], seq: int) -> None:
        self._same_run(record, seq)
        if self.open_units:
            raise RunJournalError(f"run_finished with units still running: {sorted(self.open_units)}", seq=seq, field="event")
        if self.plannings:
            raise RunJournalError(f"run_finished with plannings still open: {sorted(self.plannings)}", seq=seq, field="event")
        if self.executions:
            raise RunJournalError(f"run_finished with executions still open: {sorted(self.executions)}", seq=seq, field="event")
        if not _is_count(record["units"]) or not _is_count(record["finished"]) or not isinstance(record["outcomes"], Mapping):
            raise RunJournalError("units/finished are counts and outcomes a mapping", seq=seq, field="outcomes")
        self.finished = True

    # Planning events (part 2)

    def _planning(self, record: Mapping[str, Any], seq: int, *, start: bool = False) -> dict[str, Any]:
        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        planning_id = record["planning_id"]
        if not isinstance(planning_id, str) or not _PLANNING_ID.fullmatch(planning_id):
            raise RunJournalError("planning_id must be a short filename-safe id", seq=seq, field="planning_id")
        unit_id = record["unit_id"]
        if unit_id is not None:
            self._unit(record, seq)
        if start:
            if planning_id in self.planning_ids:
                raise RunJournalError("a planning id is used twice", seq=seq, field="planning_id")
            self.planning_ids.add(planning_id)
            self.plannings[planning_id] = {"unit_id": unit_id, "accepted": set(), "committed": None}
            return self.plannings[planning_id]
        state = self.plannings.get(planning_id)
        if state is None:
            raise RunJournalError(f"{record['event']} for a planning that is not open", seq=seq, field="planning_id")
        if state["unit_id"] != unit_id:
            raise RunJournalError("a planning's unit_id changed", seq=seq, field="unit_id")
        return state

    def _counts(self, record: Mapping[str, Any], seq: int, *names: str) -> None:
        for name in names:
            if not _is_count(record[name]):
                raise RunJournalError(f"{name} is a count", seq=seq, field=name)

    def _planning_started(self, record: Mapping[str, Any], seq: int) -> None:
        self._planning(record, seq, start=True)
        for name in ("configuration_sha256", "tool_contracts_sha256", "model_sha256"):
            self._hash(record, name, seq)
        for name in ("configuration", "context", "budget", "registry"):
            if not isinstance(record[name], Mapping):
                raise RunJournalError(f"{name} is an object", seq=seq, field=name)
        from toolsmith.evaluation.models import canonical_hash

        if canonical_hash(dict(record["configuration"])) != record["configuration_sha256"]:
            raise RunJournalError("configuration does not match configuration_sha256", seq=seq, field="configuration_sha256")
        if not isinstance(record["task_id"], str) or not isinstance(record["profile"], str):
            raise RunJournalError("task_id and profile are text", seq=seq, field="task_id")

    def _planner_attempt(self, record: Mapping[str, Any], seq: int) -> None:
        from .planner import REPLY_STATUSES

        self._planning(record, seq)
        if record["stage"] not in PLANNING_STAGES:
            raise RunJournalError(f"stage must be one of {PLANNING_STAGES}", seq=seq, field="stage")
        if record["purpose"] != Purpose.PLANNER.value:
            raise RunJournalError("a planner attempt has purpose planner", seq=seq, field="purpose")
        if record["status"] not in REPLY_STATUSES:
            raise RunJournalError(f"unknown planner attempt status {record['status']!r}", seq=seq, field="status")
        self._counts(record, seq, "round", "repair_attempts")
        self._hash(record, "request_sha256", seq)
        self._hash(record, "model_sha256", seq)
        self._hash(record, "prompt_sha256", seq)
        for name in ("response_sha256", "candidate_sha256", "grammar_sha256", "schema_sha256", "notes_sha256",
                     "reasoning_sha256"):
            self._hash(record, name, seq, nullable=True)
        if record["stage"] == "plan" and record["schema_sha256"] is None:
            raise RunJournalError("a plan-stage attempt names its response schema", seq=seq, field="schema_sha256")
        usage = record["usage"]
        if not isinstance(usage, Mapping) or not all(_is_count(usage.get(name)) for name in
                                                    ("prompt_tokens", "completion_tokens", "total_tokens")):
            raise RunJournalError("usage holds prompt/completion/total token counts", seq=seq, field="usage")
        diagnostic = record["diagnostic"]
        if diagnostic is not None and (not isinstance(diagnostic, str) or len(diagnostic) > 300):
            raise RunJournalError("diagnostic is short text or null", seq=seq, field="diagnostic")

    def _plan_checked(self, record: Mapping[str, Any], seq: int) -> None:
        from .planir import Diagnostic

        state = self._planning(record, seq)
        self._counts(record, seq, "round", "diagnostic_count")
        self._hash(record, "candidate_sha256", seq)
        self._hash(record, "plan_sha256", seq, nullable=True)
        diagnostics = record["diagnostics"]
        if not isinstance(diagnostics, list) or len(diagnostics) > MAX_RECORDED_DIAGNOSTICS:
            raise RunJournalError(f"diagnostics is a list of at most {MAX_RECORDED_DIAGNOSTICS}", seq=seq, field="diagnostics")
        for index, item in enumerate(diagnostics):
            try:
                Diagnostic.from_dict(item)
            except (ValueError, TypeError) as exc:
                raise RunJournalError(f"diagnostic {index} is malformed: {exc}", seq=seq, field="diagnostics") from None
        if record["diagnostic_count"] < len(diagnostics):
            raise RunJournalError("diagnostic_count is at least the recorded diagnostics", seq=seq, field="diagnostic_count")
        if not isinstance(record["accepted"], bool) or record["accepted"] != (record["diagnostic_count"] == 0):
            raise RunJournalError("accepted means no diagnostic at all", seq=seq, field="accepted")
        if record["accepted"]:
            if record["plan_sha256"] is None:
                raise RunJournalError("an accepted check names its plan", seq=seq, field="plan_sha256")
            state["accepted"].add(record["plan_sha256"])
        # A check whose only findings are policy ASKs can execute after an explicit plan-level approval (part 3).
        asks_only = (record["plan_sha256"] is not None and record["diagnostic_count"] == len(diagnostics) and diagnostics
                     and all(item["code"] == "policy_ask" for item in diagnostics))
        state["asked"] = record["plan_sha256"] if asks_only else None

    def _policy_preflight(self, record: Mapping[str, Any], seq: int) -> None:
        self._planning(record, seq)
        self._counts(record, seq, "round")
        self._hash(record, "plan_sha256", seq)
        self._hash(record, "arguments_sha256", seq, nullable=True)
        if record["status"] not in PREFLIGHT_STATUSES:
            raise RunJournalError(f"preflight status must be one of {PREFLIGHT_STATUSES}", seq=seq, field="status")
        if record["taint_before"] not in ("trusted", "untrusted"):
            raise RunJournalError("taint_before is trusted or untrusted", seq=seq, field="taint_before")
        if record["decision"] is not None and not isinstance(record["decision"], Mapping):
            raise RunJournalError("decision is an object or null", seq=seq, field="decision")
        if record["status"] in ("allow", "deny", "ask", "deferred") and record["decision"] is None:
            raise RunJournalError("a decided node records its decision", seq=seq, field="decision")

    def _plan_committed(self, record: Mapping[str, Any], seq: int) -> None:
        from .plan_schema import PLAN_IR_SCHEMA_VERSION
        from .planir import Plan, PlanIRError

        state = self._planning(record, seq)
        self._hash(record, "plan_sha256", seq)
        self._hash(record, "parent_sha256", seq, nullable=True)
        if state["committed"] is not None:
            raise RunJournalError("a planning commits at most one plan", seq=seq, field="plan_sha256")
        if record["plan_sha256"] not in state["accepted"]:
            raise RunJournalError("plan_committed needs an accepted plan_checked for the same plan", seq=seq,
                                  field="plan_sha256")
        if record["schema_version"] != PLAN_IR_SCHEMA_VERSION:
            raise RunJournalError(f"schema_version must be {PLAN_IR_SCHEMA_VERSION}", seq=seq, field="schema_version")
        try:
            plan = Plan.from_dict(record["plan"])
        except PlanIRError as exc:
            raise RunJournalError(f"the committed plan is malformed: {exc}", seq=seq, field="plan") from None
        if plan.sha256 != record["plan_sha256"] or plan.plan_version != record["plan_version"]:
            raise RunJournalError("the committed plan does not rebuild its hash or version", seq=seq, field="plan")
        state["committed"] = record["plan_sha256"]
        self._plans[record["plan_sha256"]] = {node.id: tuple(node.deps) for node in plan.nodes}

    def _planning_finished(self, record: Mapping[str, Any], seq: int) -> None:
        from .planner import PlannerOutcome

        state = self._planning(record, seq)
        try:
            outcome = PlannerOutcome(record["outcome"])
        except ValueError:
            raise RunJournalError(f"unknown planning outcome {record['outcome']!r}", seq=seq, field="outcome") from None
        self._counts(record, seq, "rounds", "model_calls")
        self._hash(record, "plan_sha256", seq, nullable=True)
        if (outcome is PlannerOutcome.COMMITTED) != (state["committed"] is not None) or record["plan_sha256"] != state["committed"]:
            raise RunJournalError("only a committed planning names its committed plan", seq=seq, field="outcome")
        for name in ("first_plan_valid", "first_candidate_repaired"):
            if not isinstance(record[name], bool):
                raise RunJournalError(f"{name} is a boolean", seq=seq, field=name)
        if record["first_plan_valid"] and record["first_candidate_repaired"]:
            raise RunJournalError("a repaired first candidate is never first-plan valid", seq=seq, field="first_plan_valid")
        grants = record["requested_grants"]
        if not isinstance(grants, list) or not all(isinstance(item, str) and _HASH.fullmatch(item) for item in grants):
            raise RunJournalError("requested_grants lists grant hashes", seq=seq, field="requested_grants")
        self.finished_plannings[record["planning_id"]] = {
            "unit_id": state["unit_id"], "outcome": outcome.value, "committed": state["committed"],
            "asked": state.get("asked") if outcome is PlannerOutcome.PERMISSION_REQUIRED else None,
        }
        del self.plannings[record["planning_id"]]

    # Execution events (part 3)

    def _node_parsed(self, record: Mapping[str, Any], seq: int) -> None:
        self._planning(record, seq)
        self._counts(record, seq, "round", "index", "bytes")
        self._hash(record, "node_sha256", seq)
        if record["provisional"] is not True:
            raise RunJournalError("a parsed node is provisional evidence only", seq=seq, field="provisional")
        if not isinstance(record["node_id"], str) or len(record["node_id"]) > 64:
            raise RunJournalError("node_id is short text", seq=seq, field="node_id")

    def _execution(self, record: Mapping[str, Any], seq: int) -> dict[str, Any]:
        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        execution_id = record["execution_id"]
        state = self.executions.get(execution_id) if isinstance(execution_id, str) else None
        if state is None:
            raise RunJournalError(f"{record['event']} for an execution that is not open", seq=seq, field="execution_id")
        return state

    def _node_id(self, record: Mapping[str, Any], seq: int, state: Mapping[str, Any]) -> str:
        node_id = record["node_id"]
        if not isinstance(node_id, str) or not _NODE_ID.fullmatch(node_id) or node_id not in state["deps"]:
            raise RunJournalError("node_id names no node of the executing plan", seq=seq, field="node_id")
        return node_id

    def _instance(self, record: Mapping[str, Any], seq: int, node_id: str) -> str:
        instance = record["instance_id"]
        if not isinstance(instance, str) or not _INSTANCE_ID.fullmatch(instance) or instance.split(".")[0] != node_id:
            raise RunJournalError("instance_id is the node id or <node>.<index>", seq=seq, field="instance_id")
        return instance

    def _execution_started(self, record: Mapping[str, Any], seq: int) -> None:
        from .plan_schema import PLAN_IR_SCHEMA_VERSION  # noqa: F401  (the committed plan's schema is checked at commit)

        if seq == 0:
            raise RunJournalError("the first record must be run_started", seq=seq, field="event")
        execution_id = record["execution_id"]
        if not isinstance(execution_id, str) or not _EXECUTION_ID.fullmatch(execution_id):
            raise RunJournalError("execution_id must be ex_ and 24 hex digits", seq=seq, field="execution_id")
        if execution_id in self.execution_ids:
            raise RunJournalError("an execution id is used twice", seq=seq, field="execution_id")
        unit_id = self._unit(record, seq)
        self._hash(record, "plan_sha256", seq)
        self._hash(record, "configuration_sha256", seq)
        planning = self.finished_plannings.get(record["planning_id"])
        if planning is None:
            raise RunJournalError("an execution needs a finished planning", seq=seq, field="planning_id")
        if planning["unit_id"] != unit_id:
            raise RunJournalError("the planning belongs to another unit", seq=seq, field="planning_id")
        approval = record["approval"]
        version = next((item for item in self.versions.get(record["planning_id"], {}).values()
                        if item["sha256"] == record["plan_sha256"] and item["accepted"]), None)
        if version is not None:
            if record["plan"] is not None or record["plan_version"] != version["version"]:
                raise RunJournalError("an execution of a plan version names its version, and its plan is the "
                                      "plan_version record's", seq=seq, field="plan")
        elif approval is None:
            if planning["committed"] != record["plan_sha256"]:
                raise RunJournalError("an execution runs only its planning's committed plan", seq=seq, field="plan_sha256")
        else:
            if planning["asked"] != record["plan_sha256"]:
                raise RunJournalError("an approved execution needs a permission_required planning of the same plan "
                                      "whose only findings are policy asks", seq=seq, field="approval")
            if not isinstance(approval, list) or not approval or any(
                    not isinstance(item, Mapping) or item.get("status") not in ("approved", "deferred_to_runtime")
                    for item in approval):
                raise RunJournalError("a plan-level approval lists approved or deferred asks only", seq=seq, field="approval")
        if not isinstance(record["configuration"], Mapping):
            raise RunJournalError("configuration is an object", seq=seq, field="configuration")
        from toolsmith.evaluation.models import canonical_hash

        if canonical_hash(dict(record["configuration"])) != record["configuration_sha256"]:
            raise RunJournalError("configuration does not match configuration_sha256", seq=seq, field="configuration_sha256")
        if approval is None or version is not None:
            if record["plan"] is not None:
                raise RunJournalError("a committed execution's plan is the plan_committed record's", seq=seq, field="plan")
            plan = self._plans.get(record["plan_sha256"])
        else:
            from .planir import Plan, PlanIRError

            try:
                approved = Plan.from_dict(record["plan"])
            except (PlanIRError, TypeError):
                raise RunJournalError("an approved execution carries its canonical plan", seq=seq, field="plan") from None
            if approved.sha256 != record["plan_sha256"] or approved.plan_version != record["plan_version"]:
                raise RunJournalError("the approved plan does not rebuild its hash or version", seq=seq, field="plan")
            plan = {node.id: tuple(node.deps) for node in approved.nodes}
            self._plans[record["plan_sha256"]] = plan
        if plan is None:
            raise RunJournalError("the executing plan was never recorded by a planning", seq=seq, field="plan_sha256")
        resumed = record["resumed_from"]
        if resumed is not None and (resumed not in self.execution_ids or resumed not in self.node_results):
            raise RunJournalError("resumed_from names no earlier execution", seq=seq, field="resumed_from")
        self.execution_ids.add(execution_id)
        self.node_results[execution_id] = {}
        self.executions[execution_id] = {
            "unit_id": unit_id, "plan_sha256": record["plan_sha256"], "deps": plan, "ready": set(), "started": set(),
            "finished": {}, "exclusive": {}, "shared": {}, "held": {}, "resumed_from": resumed, "verdicts": {},
        }

    def _node_done(self, state: Mapping[str, Any], node_id: str) -> bool:
        return state["finished"].get(node_id) == "done"

    def _node_ready(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        if node_id in state["ready"] or node_id in state["finished"]:
            raise RunJournalError("a node becomes ready once", seq=seq, field="node_id")
        if not all(self._node_done(state, dep) for dep in state["deps"][node_id]):
            raise RunJournalError("a node is ready only when every dependency is DONE", seq=seq, field="node_id")
        self._counts(record, seq, "ready_seq", "instances")
        if record["trust"] not in ("trusted", "untrusted") or not isinstance(record["taint_sources"], list):
            raise RunJournalError("trust is trusted or untrusted with a list of sources", seq=seq, field="trust")
        state["ready"].add(node_id)

    def _ref_resolved(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        if record["source_node"] not in state["deps"][node_id] or not self._node_done(state, record["source_node"]):
            raise RunJournalError("a ref resolves only from a DONE dependency", seq=seq, field="source_node")
        self._hash(record, "source_result_sha256", seq)
        self._hash(record, "value_sha256", seq)
        self._counts(record, seq, "bytes")
        if record["items"] is not None and not _is_count(record["items"]):
            raise RunJournalError("items is a count or null", seq=seq, field="items")

    def _runtime_policy_decision(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        self._instance(record, seq, node_id)
        self._hash(record, "arguments_sha256", seq)
        self._hash(record, "policy_sha256", seq)
        self._hash(record, "requested_grant_sha256", seq, nullable=True)
        if record["verdict"] not in ("allow", "deny", "ask"):
            raise RunJournalError("verdict is allow, deny, or ask", seq=seq, field="verdict")
        if (record["verdict"] == "ask") != (record["requested_grant_sha256"] is not None):
            raise RunJournalError("an ask names its requested grant (and only an ask)", seq=seq, field="requested_grant_sha256")
        if record["taint_before"] not in ("trusted", "untrusted") or not isinstance(record["changed"], bool):
            raise RunJournalError("taint_before is a trust label and changed a boolean", seq=seq, field="taint_before")

    def _dependency_materialized(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        self._instance(record, seq, node_id)
        self._hash(record, "value_sha256", seq)
        self._counts(record, seq, "bytes")
        if record["mode"] not in ("inline", "handle"):
            raise RunJournalError("mode is inline or handle", seq=seq, field="mode")

    def _resource_acquired(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        instance = self._instance(record, seq, node_id)
        resource, mode = record["resource"], record["mode"]
        if not isinstance(resource, str) or not resource or len(resource) > 256 or mode not in ("shared", "exclusive"):
            raise RunJournalError("resource is a key and mode shared or exclusive", seq=seq, field="resource")
        if node_id not in state["ready"]:
            raise RunJournalError("locks are taken only for a ready node", seq=seq, field="node_id")
        holder = state["exclusive"].get(resource)
        if holder is not None:
            raise RunJournalError(f"{resource} is already held exclusively by {holder}", seq=seq, field="resource")
        if mode == "exclusive":
            if state["shared"].get(resource):
                raise RunJournalError(f"{resource} is shared by running instances", seq=seq, field="resource")
            state["exclusive"][resource] = instance
        else:
            state["shared"].setdefault(resource, set()).add(instance)
        state["held"].setdefault(instance, set()).add((resource, mode))

    def _resource_released(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        instance = self._instance(record, seq, node_id)
        key = (record["resource"], record["mode"])
        if key not in state["held"].get(instance, set()):
            raise RunJournalError("an instance releases only a lock it holds", seq=seq, field="resource")
        state["held"][instance].discard(key)
        if not state["held"][instance]:
            del state["held"][instance]
        if record["mode"] == "exclusive":
            del state["exclusive"][record["resource"]]
        else:
            holders = state["shared"][record["resource"]]
            holders.discard(instance)
            if not holders:
                del state["shared"][record["resource"]]

    def _node_started(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        instance = self._instance(record, seq, node_id)
        if node_id not in state["ready"] or node_id in state["finished"]:
            raise RunJournalError("a node starts only after node_ready and before it finishes", seq=seq, field="node_id")
        if instance in state["started"]:
            raise RunJournalError("an instance starts once", seq=seq, field="instance_id")
        if not all(self._node_done(state, dep) for dep in state["deps"][node_id]):
            raise RunJournalError("a node starts only after every dependency is DONE", seq=seq, field="node_id")
        if record["kind"] not in ("tool", "subtask") or not _is_count(record["attempt"]) or record["attempt"] < 1:
            raise RunJournalError("kind is tool or subtask and attempt counts from 1", seq=seq, field="kind")
        self._hash(record, "arguments_sha256", seq)
        self._hash(record, "snapshot_sha256", seq, nullable=True)
        if (record["snapshot"] is None) != (record["snapshot_sha256"] is None):
            raise RunJournalError("a snapshot and its hash go together", seq=seq, field="snapshot")
        deps = record["dependency_results"]
        if not isinstance(deps, Mapping) or any(not _HASH.fullmatch(str(value)) for value in deps.values()):
            raise RunJournalError("dependency_results maps nodes to result hashes", seq=seq, field="dependency_results")
        for dep, digest in deps.items():
            known = self.node_results[record["execution_id"]].get(dep)
            if known is None or known["result_sha256"] != digest:
                raise RunJournalError("a dependency result hash differs from its node_finished", seq=seq,
                                      field="dependency_results")
        state["started"].add(instance)

    def _node_finished(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        if node_id in state["finished"]:
            raise RunJournalError("a node finishes once per execution", seq=seq, field="node_id")
        outcome = record["outcome"]
        if outcome not in NODE_OUTCOMES:
            raise RunJournalError(f"outcome must be one of {NODE_OUTCOMES}", seq=seq, field="outcome")
        self._hash(record, "result_sha256", seq)
        self._hash(record, "output_sha256", seq, nullable=True)
        self._counts(record, seq, "instances", "model_calls", "tool_calls")
        if (outcome == "done") != (record["output"] is not None) or (record["output"] is None) != (record["output_sha256"] is None):
            raise RunJournalError("only a DONE node names its output artifact and hash", seq=seq, field="output")
        if outcome == "done" and record["completion_rule"] not in ("execution_completion", "zero_instances", "monitor_pass"):
            raise RunJournalError("a DONE node names its completion rule", seq=seq, field="completion_rule")
        if outcome != "done" and record["completion_rule"] is not None:
            raise RunJournalError("only a DONE node has a completion rule", seq=seq, field="completion_rule")
        if any(instance.split(".")[0] == node_id for instance in state["held"]):
            raise RunJournalError("a node finishes only after its instances released their locks", seq=seq, field="node_id")
        started = sum(1 for instance in state["started"] if instance.split(".")[0] == node_id)
        if record["instances"] != started:
            raise RunJournalError("instances counts the started instances", seq=seq, field="instances")
        if started == 0 and outcome == "done" and record["completion_rule"] != "zero_instances":
            raise RunJournalError("a node that never ran is DONE only as an empty fan-out", seq=seq, field="completion_rule")
        from toolsmith.evaluation.models import canonical_hash

        result = record["result"]
        if not isinstance(result, Mapping) or canonical_hash(dict(result)) != record["result_sha256"]:
            raise RunJournalError("result does not rebuild result_sha256", seq=seq, field="result")
        if result.get("node_id") != node_id or result.get("outcome") != outcome or \
                result.get("execution_id") != record["execution_id"]:
            raise RunJournalError("the embedded result names another node or outcome", seq=seq, field="result")
        verdict = state["verdicts"].get(node_id)
        monitor_ref = result.get("monitor_ref")
        if monitor_ref is not None and (verdict is None or verdict["verdict_sha256"] != monitor_ref):
            raise RunJournalError("a monitored result names the verdict recorded for its node", seq=seq, field="result")
        if verdict is not None and monitor_ref is None:
            raise RunJournalError("a node with a monitor verdict carries it as monitor_ref", seq=seq, field="result")
        if record["completion_rule"] == "monitor_pass" and (verdict is None or verdict["outcome"] != "pass"):
            raise RunJournalError("monitor_pass needs a passing verdict", seq=seq, field="completion_rule")
        if outcome == "done" and verdict is not None and verdict["outcome"] != "pass":
            raise RunJournalError("a DONE node's verdict passed", seq=seq, field="outcome")
        if str(record["reason_code"] or "").startswith("postcondition_failed") and (verdict is None
                                                                                   or verdict["outcome"] != "fail"):
            raise RunJournalError("postcondition_failed needs a failing verdict", seq=seq, field="reason_code")
        for episode in record["episodes"]:
            if not isinstance(episode, Mapping) or not _JOURNAL_PATH.fullmatch(str(episode.get("journal"))):
                raise RunJournalError("episodes lists child journals by path and hash", seq=seq, field="episodes")
        state["finished"][node_id] = outcome
        self.node_results[record["execution_id"]][node_id] = {"outcome": outcome, "result_sha256": record["result_sha256"]}

    def _node_reused(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        node_id = self._node_id(record, seq, state)
        source_id = record.get("reuse_of", node_id)  # part 4: an explicit R4 binding may reuse another id's result
        if not isinstance(source_id, str) or not _NODE_ID.fullmatch(source_id):
            raise RunJournalError("reuse_of names a node id", seq=seq, field="reuse_of")
        source = self.node_results.get(record["from_execution_id"], {}).get(source_id)
        if record["from_execution_id"] != state["resumed_from"] or source is None:
            raise RunJournalError("a reused node comes from the execution this one resumed", seq=seq, field="from_execution_id")
        if source["outcome"] != "done" or source["result_sha256"] != record["result_sha256"]:
            raise RunJournalError("only a DONE result is reused, by its exact hash", seq=seq, field="result_sha256")
        if node_id in state["finished"] or state["started"]:
            raise RunJournalError("reused nodes are recorded before any node starts", seq=seq, field="node_id")
        state["finished"][node_id] = "done"
        self.node_results[record["execution_id"]][node_id] = dict(source)

    def _solver_attempt(self, record: Mapping[str, Any], seq: int) -> None:
        from .execution import SOLVER_STATUSES

        state = self._execution(record, seq)
        if record["status"] not in SOLVER_STATUSES:
            raise RunJournalError(f"unknown solver status {record['status']!r}", seq=seq, field="status")
        for name in ("request_sha256", "response_sha256", "schema_sha256", "answer_sha256"):
            self._hash(record, name, seq, nullable=True)
        self._hash(record, "prompt_sha256", seq)
        self._hash(record, "model_sha256", seq)
        if record["status"] != "solver_evidence_missing" and record["request_sha256"] is None:
            raise RunJournalError("a solver call names its request", seq=seq, field="request_sha256")
        citations = record["citations"]
        if not isinstance(citations, list) or any(citation not in state["deps"] for citation in citations):
            raise RunJournalError("citations name nodes of the executing plan", seq=seq, field="citations")
        if record["status"] == "answered" and any(state["finished"].get(c) != "done" for c in citations):
            raise RunJournalError("an answer cites only DONE nodes", seq=seq, field="citations")
        state["solver"] = record["status"]

    def _execution_finished(self, record: Mapping[str, Any], seq: int) -> None:
        state = self._execution(record, seq)
        if record["unit_id"] != state["unit_id"]:
            raise RunJournalError("execution_finished names another unit", seq=seq, field="unit_id")
        if record["outcome"] not in EXECUTION_OUTCOMES:
            raise RunJournalError(f"outcome must be one of {EXECUTION_OUTCOMES}", seq=seq, field="outcome")
        if state["held"]:
            raise RunJournalError("an execution finishes with no lock held", seq=seq, field="event")
        if set(state["finished"]) != set(state["deps"]):
            raise RunJournalError("an execution finishes only when every node has ended", seq=seq, field="node_states")
        if record["outcome"] == "completed" and (any(outcome != "done" for outcome in state["finished"].values())
                                                 or state.get("solver") != "answered"):
            raise RunJournalError("a completed execution has every node DONE and an answer", seq=seq, field="outcome")
        if not isinstance(record["node_states"], Mapping):
            raise RunJournalError("node_states is a mapping", seq=seq, field="node_states")
        del self.executions[record["execution_id"]]


def _monitor_verdict(self: RunState, record: Mapping[str, Any], seq: int) -> None:
    state = self._execution(record, seq)
    node_id = self._node_id(record, seq, state)
    if node_id in state["finished"] or node_id in state["verdicts"]:
        raise RunJournalError("a node has one verdict per execution, before it finishes", seq=seq, field="node_id")
    if record["outcome"] not in MONITOR_OUTCOMES:
        raise RunJournalError(f"a verdict outcome is one of {MONITOR_OUTCOMES}", seq=seq, field="outcome")
    if (record["outcome"] == "pass") != (record["reason_code"] is None):
        raise RunJournalError("only a passing verdict has no reason code", seq=seq, field="reason_code")
    self._hash(record, "verdict_sha256", seq)
    self._hash(record, "postcondition_sha256", seq, nullable=True)
    self._hash(record, "output_sha256", seq, nullable=True)
    self._counts(record, seq, "attempt", "model_calls", "tool_calls")
    if not isinstance(record["instances"], list) or not all(isinstance(item, Mapping) for item in record["instances"]):
        raise RunJournalError("instances lists instance verdicts", seq=seq, field="instances")
    for item in record["instances"]:
        instance = item.get("instance_id")
        if not isinstance(instance, str) or instance.split(".")[0] != node_id:
            raise RunJournalError("an instance verdict names an instance of the node", seq=seq, field="instances")
        if item.get("outcome") not in MONITOR_OUTCOMES:
            raise RunJournalError("an instance verdict has a known outcome", seq=seq, field="instances")
    from toolsmith.evaluation.models import canonical_hash

    semantic = {key: record[key] for key in ("execution_id", "node_id", "attempt", "postcondition_sha256", "outcome",
                                             "check_kind", "reason_code", "instances", "output_sha256", "output",
                                             "model_calls", "tool_calls")}
    from .monitor import MONITOR_VERSION

    if canonical_hash({"version": MONITOR_VERSION, **semantic}) != record["verdict_sha256"]:
        raise RunJournalError("the verdict does not rebuild verdict_sha256", seq=seq, field="verdict_sha256")
    state["verdicts"][node_id] = {"outcome": record["outcome"], "verdict_sha256": record["verdict_sha256"]}


def _repair_planning(self: RunState, record: Mapping[str, Any], seq: int) -> dict[str, Any]:
    unit_id = self._unit(record, seq)
    planning = self.finished_plannings.get(record["planning_id"])
    if planning is None or planning["unit_id"] != unit_id:
        raise RunJournalError("a repair event names a finished planning of its unit", seq=seq, field="planning_id")
    if any(state["unit_id"] == unit_id for state in self.executions.values()):
        raise RunJournalError("repairs happen at safe boundaries, never while the unit's execution is open", seq=seq,
                              field="event")
    return planning


def _repair_decision(self: RunState, record: Mapping[str, Any], seq: int) -> None:
    _repair_planning(self, record, seq)
    if record["rung"] not in REPAIR_RUNGS:
        raise RunJournalError(f"rung is one of {REPAIR_RUNGS}", seq=seq, field="rung")
    expected = self.decisions.get(record["planning_id"], 0)
    if record["decision_index"] != expected:
        raise RunJournalError(f"decision_index counts up from 0 (expected {expected})", seq=seq, field="decision_index")
    if record["execution_id"] not in self.execution_ids or record["execution_id"] in self.executions:
        raise RunJournalError("a repair decision follows a finished execution", seq=seq, field="execution_id")
    self._hash(record, "plan_sha256", seq)
    self._counts(record, seq, "plan_version")
    if not isinstance(record["eligible"], list) or not isinstance(record["excluded"], Mapping) \
            or not isinstance(record["history"], list) or not isinstance(record["counts"], Mapping):
        raise RunJournalError("eligible/history are lists and excluded/counts mappings", seq=seq, field="eligible")
    if record["rung"] not in ("R5", "halt") and record["rung"] not in record["eligible"]:
        raise RunJournalError("the chosen rung must be eligible", seq=seq, field="rung")
    if not isinstance(record["reason_code"], str) or not record["reason_code"] or len(record["reason_code"]) > 120:
        raise RunJournalError("reason_code is short text", seq=seq, field="reason_code")
    self.decisions[record["planning_id"]] = expected + 1


def _repair_call(self: RunState, record: Mapping[str, Any], seq: int) -> None:
    from .planner import REPLY_STATUSES

    _repair_planning(self, record, seq)
    if record["stage"] not in REPAIR_STAGES or record["rung"] not in ("R2", "R3", "R4"):
        raise RunJournalError("a repair call is a decompose, patch, or replan for R2-R4", seq=seq, field="stage")
    if not 0 <= record["decision_index"] < self.decisions.get(record["planning_id"], 0):
        raise RunJournalError("a repair call follows its decision", seq=seq, field="decision_index")
    if record["status"] not in REPLY_STATUSES:
        raise RunJournalError("unknown repair call status", seq=seq, field="status")
    for name in ("request_sha256", "prompt_sha256", "schema_sha256", "model_sha256"):
        self._hash(record, name, seq)
    for name in ("response_sha256", "candidate_sha256"):
        self._hash(record, name, seq, nullable=True)


def _plan_version(self: RunState, record: Mapping[str, Any], seq: int) -> None:
    from .plan_schema import PLAN_IR_SCHEMA_VERSION  # noqa: F401
    from .planir import Plan, PlanIRError

    planning = _repair_planning(self, record, seq)
    versions = self.versions.setdefault(record["planning_id"], {})
    if not versions:
        base = planning["committed"] or planning.get("asked")
        if base is None:
            raise RunJournalError("a plan version extends a committed (or approved) plan", seq=seq, field="parent_sha256")
        versions[1] = {"sha256": base, "accepted": True, "version": 1}
    parent = versions.get(record["parent_version"])
    if parent is None or parent["sha256"] != record["parent_sha256"] or not parent["accepted"]:
        raise RunJournalError("a version's parent is an accepted earlier version", seq=seq, field="parent_sha256")
    if record["plan_version"] != max(versions) + 1:
        raise RunJournalError(f"plan_version counts up by one (expected {max(versions) + 1})", seq=seq, field="plan_version")
    if not 0 <= record["decision_index"] < self.decisions.get(record["planning_id"], 0):
        raise RunJournalError("a plan version follows its repair decision", seq=seq, field="decision_index")
    if record["cause"] not in ("R2", "R3", "R4"):
        raise RunJournalError("a plan version is caused by R2, R3, or R4", seq=seq, field="cause")
    self._hash(record, "plan_sha256", seq)
    try:
        plan = Plan.from_dict(record["plan"])
    except (PlanIRError, TypeError):
        raise RunJournalError("a plan version carries its canonical plan", seq=seq, field="plan") from None
    if plan.sha256 != record["plan_sha256"] or plan.plan_version != record["plan_version"]:
        raise RunJournalError("the version's plan does not rebuild its hash or version", seq=seq, field="plan")
    if not isinstance(record["accepted"], bool) or not isinstance(record["diagnostics"], list):
        raise RunJournalError("accepted is a boolean and diagnostics a list", seq=seq, field="accepted")
    if record["accepted"] and any(item.get("code") != "policy_ask" for item in record["diagnostics"]):
        raise RunJournalError("an accepted version has no diagnostic but approved asks", seq=seq, field="accepted")
    if record["accepted"] and record["diagnostics"] and not record["approval"]:
        raise RunJournalError("a version with asks is accepted only with its recorded approval", seq=seq, field="approval")
    if not isinstance(record["diff"], Mapping) or not isinstance(record["reuse"], list):
        raise RunJournalError("diff is an object and reuse a list", seq=seq, field="diff")
    versions[record["plan_version"]] = {"sha256": record["plan_sha256"], "accepted": record["accepted"],
                                        "version": record["plan_version"]}
    if record["accepted"]:
        self._plans[record["plan_sha256"]] = {node.id: tuple(node.deps) for node in plan.nodes}


def _branch_skipped(self: RunState, record: Mapping[str, Any], seq: int) -> None:
    _repair_planning(self, record, seq)
    if record["reason"] not in BRANCH_SKIP_REASONS:
        raise RunJournalError(f"reason is one of {BRANCH_SKIP_REASONS}", seq=seq, field="reason")


def _repair_checkpoint(self: RunState, record: Mapping[str, Any], seq: int) -> None:
    _repair_planning(self, record, seq)
    if record["kind"] not in CHECKPOINT_KINDS:
        raise RunJournalError(f"kind is one of {CHECKPOINT_KINDS}", seq=seq, field="kind")
    if record["journal_prefix_sha256"] != self.chain:
        if not self.defer_chain:
            raise RunJournalError("the checkpoint does not link the journal prefix before it", seq=seq,
                                  field="journal_prefix_sha256")
        self.chain_problems.append((seq, "journal_prefix_sha256"))
    self._hash(record, "plan_sha256", seq)
    if not isinstance(record["node_states"], Mapping) or not isinstance(record["done_artifacts"], Mapping):
        raise RunJournalError("node_states and done_artifacts are mappings", seq=seq, field="node_states")


for _name, _handler in (("_monitor_verdict", _monitor_verdict), ("_repair_decision", _repair_decision),
                        ("_repair_call", _repair_call), ("_plan_version", _plan_version),
                        ("_branch_skipped", _branch_skipped), ("_repair_checkpoint", _repair_checkpoint)):
    setattr(RunState, _name, _handler)


def read_run_journal(path: str | Path, *, chain_problems: list[tuple[int, str]] | None = None) -> list[dict[str, Any]]:
    """Every record, strictly checked (unknown events or fields, seq gaps, forbidden keys, torn lines all fail).

    With ``chain_problems`` (replay only), a checkpoint whose prefix hash does not link is collected there instead of
    raised, so replay can first name the exact edited event and field; the caller raises them afterwards."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise RunJournalError("the journal ends in a torn line; reopen it for appending to trim it",
                              seq=text.count("\n"), field="line")
    state = RunState()
    if chain_problems is not None:
        state.defer_chain, state.chain_problems = True, chain_problems
    records = []
    for line in text.splitlines():
        try:
            record = strict_json_loads(line)
        except StrictJSONError as exc:
            raise RunJournalError(f"not strict JSON: {exc}", seq=state.seq, field="line") from None
        if not isinstance(record, dict):
            raise RunJournalError("a record must be an object", seq=state.seq, field="line")
        state.check(record)
        records.append(record)
    return records


def semantic(record: Mapping[str, Any]) -> dict[str, Any]:
    """The record without its volatile fields."""
    return {key: value for key, value in record.items() if key not in VOLATILE_FIELDS}


def first_difference(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> str | None:
    """The first semantic field where two records differ (volatile fields ignored)."""
    left, right = semantic(expected), semantic(actual)
    for key in sorted(set(left) | set(right)):
        if left.get(key) != right.get(key):
            return key
    return None


def trim_torn_tail(path: str | Path) -> bool:
    """Drop an unterminated last line (a crash mid-append). Returns whether the file changed."""
    path = Path(path)
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    path.write_bytes(data[: data.rfind(b"\n") + 1])
    return True


class WaypointRunJournal:
    """Appends checked, redacted, fsynced records to ``run.jsonl``. Reopening resumes at the next ``seq``."""

    def __init__(self, path: str | Path, *, secrets: Sequence[str] = ()) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        environment = [os.environ.get(name, "") for name in ENVIRONMENT_SECRETS]
        self._recorder = JsonlRecorder(self.path, secrets=[*secrets, *environment])
        self._lock = threading.Lock()
        trim_torn_tail(self.path)
        self.state = RunState()
        self.records: list[dict[str, Any]] = []
        if self.path.exists():
            for record in read_run_journal(self.path):
                self.state.check(record)
                self.records.append(record)

    @property
    def started(self) -> bool:
        return bool(self.records)

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        """Check, redact, and durably append one record (thread-safe: episode workers share one run journal)."""
        with self._lock:
            if event == "repair_checkpoint" and fields.get("journal_prefix_sha256") is None:
                fields = {**fields, "journal_prefix_sha256": self.state.chain}  # filled under the append lock
            record = self._recorder.snapshot({"event": event, "seq": self.state.seq, **fields})
            if record["recorded_at"].endswith("+00:00"):
                record["recorded_at"] = record["recorded_at"][: -len("+00:00")] + "Z"
            self.state.check(record)
            line = json.dumps(record, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            with self.path.open("a", encoding="utf-8") as output:
                output.write(line)
                output.flush()
                os.fsync(output.fileno())
            self.records.append(record)
            return record


__all__ = [
    "COMMON_FIELDS",
    "EVENT_FIELDS",
    "EXECUTION_OUTCOMES",
    "NODE_OUTCOMES",
    "FORBIDDEN_KEYS",
    "RunJournalError",
    "RunState",
    "VOLATILE_FIELDS",
    "WAYPOINT_JOURNAL_VERSION",
    "WaypointRunJournal",
    "first_difference",
    "read_run_journal",
    "semantic",
    "trim_torn_tail",
]
