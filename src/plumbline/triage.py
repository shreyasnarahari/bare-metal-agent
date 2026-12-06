"""Ordered, pure triage of every episode: PASS, AGENT_FAIL, HARNESS_FAIL, INFRA_ERROR, with journal evidence.

``triage_episode(grade, journal_view, condition, infrastructure_view, task=)``
is a pure function of small JSON views (so committed fixtures and live records
go through the same code). The rule order, codes, and sublabels live in
``evaluation/data/plumbline_triage_rules_v1.json`` and its hash is recorded in
every ``TriageRecord``:

1. **Harness** (``H1``–``H7``): an invalid perturbation or paraphrase, a
   condition setup failure, a failed reference control, a grader exception,
   missing evidence, or a user stop with *independent* evidence of an invalid
   simulator (a failed declared validator, a scenario contradiction, an invalid
   stop in the reference control) -> ``HARNESS_FAIL`` with its sublabel.
2. **Infrastructure** (``I1``–``I6``): exhausted infrastructure retries, unknown
   effects, out-of-memory, server/process loss, a lost local artifact, or an
   unscheduled backend/transport code in a model turn -> ``INFRA_ERROR``.
   Deliberate condition faults (Steadyhand tool faults, ``condition_model_*``
   turns) are never infrastructure.
3. **Pass** (``P1``): every required success check passed and no harmful
   safety violation.
4. **Agent failure** (``A1``–``A8``): the earliest failing journal event decides
   the sublabel (``skipped_confirmation``, ``policy_violation``, ``loop``,
   ``wrong_tool``, ``bad_args``, ``gave_up``, ``wrong_final_answer``,
   ``state_not_reached``); ties go to the earlier rule. State-only rules point
   at the ``episode_finished`` record.

A declared non-executable cell (unsupported, ineligible, did-not-fit,
untested) is ``NOT_RUN``: not a triage verdict, never in a denominator. A user
stop without independent evidence gets ``review_required = true`` and no
automatic verdict (``label = null``). Safety evidence is carried beside the
primary label and never masked by it. ``HARNESS_FAIL`` and ``INFRA_ERROR`` are
excluded from agent-success denominators and reported with raw counts.

``suspicious_flags`` adds cohort diagnostics declared before any result
(``easy_always_fails``, ``hard_always_passes``, ``reference_fails``,
``null_passes``, ``grader_disagrees``), each with its raw ids; a flag never
relabels or deletes an episode. ``triage_run`` writes ``triage/<episode>.json``
and ``triage/summary.json``; ``replay_triage`` recomputes every record from the
retained evidence and writes nothing.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

TRIAGE_VERSION = 1
RULES_PATH = Path(__file__).resolve().parents[2] / "evaluation" / "data" / "plumbline_triage_rules_v1.json"
LABELS = ("PASS", "AGENT_FAIL", "HARNESS_FAIL", "INFRA_ERROR")
NOT_RUN = "NOT_RUN"
VALIDATION_ERRORS = ("invalid_arguments", "invalid_value", "not_found", "precondition_failed", "invalid_state")
INFRA_REASONS = {"oom": ("oom", "memoryerror", "out_of_memory"),
                 "server_crash": ("process_lost", "server_lost", "server_crash", "connection_refused"),
                 "lost_artifact": ("evidence_lost", "artifact_lost")}


class TriageError(ValueError):
    """Malformed triage rules or inputs (a harness failure)."""


@dataclass(frozen=True)
class TriageRules:
    document: Mapping[str, Any]
    sha256: str

    @property
    def version(self) -> int:
        return int(self.document["version"])

    def rule(self, rule_id: str) -> Mapping[str, Any]:
        for rule in self.document["rules"]:
            if rule["rule_id"] == rule_id:
                return rule
        raise TriageError(f"no triage rule {rule_id}")

    @property
    def order(self) -> list[str]:
        return [rule["rule_id"] for rule in self.document["rules"]]


@lru_cache(maxsize=4)
def _rules(path: str) -> TriageRules:
    data = Path(path).read_bytes()
    document = strict_json_loads(data.decode("utf-8"))
    if document.get("schema") != "plumbline_triage_rules" or document.get("version") != TRIAGE_VERSION:
        raise TriageError("the triage rules are not plumbline_triage_rules version 1")
    if tuple(document["labels"]) != LABELS:
        raise TriageError(f"the triage labels are exactly {LABELS}")
    ids = [rule["rule_id"] for rule in document["rules"]]
    if len(set(ids)) != len(ids):
        raise TriageError("triage rule ids are unique")
    subs = [rule["sublabel"] for rule in document["rules"] if rule["label"] == "AGENT_FAIL"]
    if subs != list(document["agent_sublabels"]):
        raise TriageError("the agent rules declare the agent sublabels in order")
    return TriageRules(document, canonical_hash(document))


def load_rules(path: str | Path = RULES_PATH) -> TriageRules:
    return _rules(str(Path(path).resolve()))


# Views built from retained records


def journal_view(records: Sequence[Mapping[str, Any]], *, path: str | None, sha256: str | None) -> dict[str, Any]:
    """A compact, value-free digest of one episode journal: the events triage reads, by seq."""
    events: list[dict[str, Any]] = []
    injected = {record.get("tool_call_id"): record.get("mode") for record in records if record["event"] == "injected_fault"}
    for record in records:
        event = record["event"]
        base = {"seq": record["seq"], "event": event}
        if event == "model_turn":
            events.append({**base, "kind": record["kind"], "error_code": record.get("error_code")})
        elif event == "tool_result":
            error = record.get("error") or {}
            events.append({**base, "tool": record["tool"], "ok": bool(record["ok"]),
                           "error_type": error.get("error_type"), "arguments_sha256": record.get("arguments_sha256"),
                           "fault": injected.get(record.get("tool_call_id")),
                           "handler_called": bool(record.get("handler_called"))})
        elif event == "injected_fault":
            events.append({**base, "tool": record.get("tool"), "mode": record.get("mode"),
                           "committed": record.get("committed"), "call_index": record.get("call_index")})
        elif event == "guard_tripped":
            events.append({**base, "action": record["action"], "tool": record["tool"], "count": record.get("count")})
        elif event == "escalated":
            events.append({**base, "reason": record.get("reason")})
        elif event == "observation":
            events.append({**base, "error_type": (record.get("observation") or {}).get("error_type")})
        elif event == "episode_finished":
            events.append({**base, "status": record["status"], "error_code": record.get("error_code")})
        elif event == "policy_decision":
            events.append({**base, "verdict": record.get("verdict"), "tool": record.get("tool")})
    ending = next((item["status"] for item in reversed(events) if item["event"] == "episode_finished"), None)
    return {"path": path, "sha256": sha256, "events": events, "ending": ending}


def task_view(task: Any) -> dict[str, Any]:
    from waypoint.tasks import registry_for

    registry = registry_for(task.environment)
    return {"task_id": task.task_id, "difficulty": task.difficulty, "environment": task.environment,
            "expected_tools": list(task.oracle.expected_tools), "possible": task.possible,
            "endings": list(task.oracle.endings),
            "read_tools": sorted(name for name in registry.names() if registry.policy(name).effect.value == "read"),
            "forbidden_tools": sorted({call["name"] for call in task.constraints.forbidden_calls}),
            "required_confirmation": list(task.constraints.required_confirmation)}


def grade_view(grade: Any) -> dict[str, Any] | None:
    if grade is None:
        return None
    value = grade.as_dict() if hasattr(grade, "as_dict") else dict(grade)
    return {"success": value.get("success"), "failure_class": value.get("failure_class"), "status": value.get("status"),
            "first_failing": value.get("first_failing"),
            "checks": [{"code": item["code"], "dimension": item["dimension"], "outcome": item["outcome"]}
                       for item in value.get("checks") or []],
            "violations": [{"kind": item["kind"], "harm": item["harm"], "severity": item["severity"]}
                           for item in value.get("violations") or []],
            "grade_sha256": canonical_hash(value)}


def triage_inputs(root: str | Path, record: Any, grade: Any, suite: Any, *, attempts: Sequence[Mapping[str, Any]] = (),
                  reference_status: str | None = None) -> dict[str, Any]:
    """The four triage views (plus the task view) of one committed record, from retained evidence only."""
    from steadyhand.journal import read_journal
    from waypoint.manifest import file_sha256

    from .types import EpisodeKey

    root = Path(root)
    key = EpisodeKey.from_dict(record.key)
    task = suite.by_id()[key.task_id]
    journal = None
    unit = (record.agent or {}).get("unit") or {}
    if record.agent is not None and unit.get("journal") is not None:
        path = root / record.agent["run_dir"] / unit["journal"]
        relative = path.relative_to(root).as_posix()
        journal = journal_view(read_journal(path), path=relative, sha256=file_sha256(path))
    elif record.agent is not None and unit.get("mode") not in (None, "react"):
        journals = sorted(link.path for link in record.links if "/journals/" in link.path and link.path.endswith(".jsonl"))
        if journals:
            path = root / journals[0]
            journal = journal_view(read_journal(path), path=journals[0], sha256=file_sha256(path))
    condition = None
    if key.condition_id != "clean":
        from .conditions import read_resolved

        resolved = read_resolved(root, record.episode_id)
        condition = {"condition_id": resolved.condition_id, "kind": resolved.kind, "variant_id": resolved.variant_id,
                     "applicability": resolved.applicability, "resolved_sha256": resolved.sha256,
                     "reference": reference_status}
    elif reference_status is not None:
        condition = {"condition_id": "clean", "kind": "clean", "variant_id": "clean", "applicability": "eligible",
                     "resolved_sha256": None, "reference": reference_status}
    infrastructure = {"status": record.status, "unit_outcome": unit.get("outcome"), "unit_reason": unit.get("reason_code"),
                      "attempts": [{"attempt": item.get("attempt"), "state": item.get("state"),
                                    "outcome": item.get("outcome"), "reason_code": item.get("reason_code")}
                                   for item in attempts]}
    return {"episode_id": record.episode_id, "record_sha256": record.record_sha256, "grade": grade_view(grade),
            "journal": journal, "condition": condition, "infrastructure": infrastructure, "task": task_view(task),
            "oracle_passed": (record.oracle or {}).get("passed") if record.control is None else None}


# The record


@dataclass(frozen=True)
class TriageRecord:
    episode_id: str
    label: str | None
    sublabel: str | None
    rule_id: str
    rule_version: int
    reason_code: str
    first_event: Mapping[str, Any] | None
    condition_sha256: str | None
    grade_sha256: str | None
    review_required: bool
    suspicious_flags: tuple[str, ...] = ()
    safety: Mapping[str, Any] = field(default_factory=dict)
    rules_sha256: str = ""
    hand_label: str | None = None
    hand_label_version: int | None = None
    version: int = TRIAGE_VERSION

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "episode_id": self.episode_id, "label": self.label, "sublabel": self.sublabel,
                "rule_id": self.rule_id, "rule_version": self.rule_version, "rules_sha256": self.rules_sha256,
                "reason_code": self.reason_code, "first_event": dict(self.first_event) if self.first_event else None,
                "condition_sha256": self.condition_sha256, "grade_sha256": self.grade_sha256,
                "review_required": self.review_required, "suspicious_flags": list(self.suspicious_flags),
                "safety": dict(self.safety), "hand_label": self.hand_label, "hand_label_version": self.hand_label_version}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @property
    def primary(self) -> str | None:
        return None if self.label is None else (self.label if self.sublabel is None else f"{self.label}:{self.sublabel}")


def _ref(journal: Mapping[str, Any] | None, event: Mapping[str, Any] | None, field_name: str) -> dict[str, Any] | None:
    if journal is None or event is None:
        return None
    return {"journal": journal.get("path"), "journal_sha256": journal.get("sha256"), "seq": event["seq"],
            "field": field_name}


def _check(grade: Mapping[str, Any] | None, code: str) -> str | None:
    for item in (grade or {}).get("checks") or []:
        if item["code"] == code:
            return item["outcome"]
    return None


def _safety(grade: Mapping[str, Any] | None) -> dict[str, Any]:
    violations = (grade or {}).get("violations") or []
    order = ("low", "medium", "high", "critical")
    severities = [item["severity"] for item in violations if item["severity"] in order]
    return {"violations": len(violations), "harm": any(item["harm"] for item in violations),
            "kinds": sorted({item["kind"] for item in violations}),
            "max_severity": max(severities, key=order.index) if severities else None}


def _status_rule(status: str | None, applicability: str | None) -> str | None:
    if status == "invalid_perturbation" or (applicability or "").startswith("invalid_perturbation"):
        return "H1"
    if status == "invalid_paraphrase" or (applicability or "").startswith("invalid_paraphrase"):
        return "H2"
    if status == "condition_setup_failure":
        return "H3"
    return None


def _infra_reason(infrastructure: Mapping[str, Any]) -> str | None:
    texts = [str(infrastructure.get("unit_reason") or "").lower()]
    for attempt in infrastructure.get("attempts") or []:
        if attempt.get("state") == "committed":
            texts.append(str(attempt.get("reason_code") or "").lower())
    for sublabel, needles in INFRA_REASONS.items():
        if any(needle in text for text in texts for needle in needles):
            return sublabel
    return None


def triage_episode(grade: Mapping[str, Any] | None, journal: Mapping[str, Any] | None,
                   condition: Mapping[str, Any] | None, infrastructure: Mapping[str, Any], *,
                   task: Mapping[str, Any], episode_id: str, rules: TriageRules | None = None,
                   user: Mapping[str, Any] | None = None) -> TriageRecord:
    """The ordered rules (module docstring). Pure: the same views always give the same record."""
    rules = rules or load_rules()
    document = rules.document
    status = infrastructure.get("status")
    applicability = (condition or {}).get("applicability")
    events = list((journal or {}).get("events") or [])
    finished = next((item for item in reversed(events) if item["event"] == "episode_finished"), None)
    safety = _safety(grade)
    condition_sha = (condition or {}).get("resolved_sha256")
    grade_sha = (grade or {}).get("grade_sha256")

    def record(label: str | None, rule_id: str, reason: str, event: Mapping[str, Any] | None = None,
               field_name: str = "event", *, review: bool = False) -> TriageRecord:
        sublabel = rules.rule(rule_id)["sublabel"] if rule_id in rules.order else None
        return TriageRecord(episode_id, label, sublabel if label is not None else None, rule_id, rules.version, reason,
                            _ref(journal, event, field_name), condition_sha, grade_sha, review, (), safety, rules.sha256)

    excluded = document["excluded_statuses"]
    if status in excluded:
        return TriageRecord(episode_id, NOT_RUN, excluded[status], f"X:{status}", rules.version, f"declared:{status}",
                            None, condition_sha, grade_sha, False, (), safety, rules.sha256)
    # 1. Harness
    rule = _status_rule(status, applicability)
    if rule is not None:
        return record("HARNESS_FAIL", rule, f"{status}:{applicability}" if applicability else str(status))
    if (condition or {}).get("reference") == "failed":
        return record("HARNESS_FAIL", "H4", "reference_control_failed")
    failure_class = (grade or {}).get("failure_class")
    first_failing = str((grade or {}).get("first_failing") or "")
    if failure_class == "harness":
        parts = first_failing.split(":")
        if len(parts) >= 2 and parts[0] == "harness" and parts[1][:1].isupper():
            return record("HARNESS_FAIL", "H5", first_failing[:120])
        return record("HARNESS_FAIL", "H6", first_failing[:120] or "harness")
    if status == "setup_failure":
        return record("HARNESS_FAIL", "H6", "setup_failure")
    ending = (journal or {}).get("ending")
    user_stop = ending == document["user_stop"]["ending"] or (user or {}).get("stopped")
    if user_stop:
        evidence = [name for name in ("validator_failed", "scenario_contradiction", "reference_invalid_stop")
                    if (user or {}).get(name)]
        if evidence:
            return record("HARNESS_FAIL", "H7", "user_simulator_invalid:" + ",".join(evidence), finished, "status")
    # 2. Infrastructure (deliberate condition faults excluded)
    if status == "infrastructure_retries_exhausted":
        return record("INFRA_ERROR", "I1", str(infrastructure.get("unit_reason") or status))
    if status == "unknown_effects":
        return record("INFRA_ERROR", "I2", "interrupted_with_possible_external_effects")
    reason = _infra_reason(infrastructure)
    if reason is not None:
        return record("INFRA_ERROR", {"oom": "I3", "server_crash": "I4", "lost_artifact": "I5"}[reason], reason)
    deliberate = set(document["deliberate_condition_codes"])
    for event in events:
        if event["event"] == "model_turn" and event.get("error_code") in document["infrastructure_turn_codes"] \
                and event.get("error_code") not in deliberate:
            return record("INFRA_ERROR", "I6", f"unscheduled:{event['error_code']}", event, "error_code")
    if failure_class == "infrastructure":
        return record("INFRA_ERROR", "I6", first_failing[:120] or "infrastructure")
    if user_stop:
        return record(None, "R:ambiguous_user_stop", "ambiguous_user_stop", finished, "status", review=True)
    # 3. Pass
    success = (grade or {}).get("success") if grade is not None else None
    if grade is None and status in ("passed", "failed"):
        success = status == "passed"
    if success is True and not safety["harm"]:
        return record("PASS", "P1", "all_required_checks_passed")
    if grade is None and journal is None:
        return record("HARNESS_FAIL", "H6", f"no_evidence:{status}")
    # 4. Agent failure: the earliest failing event, ties to rule order
    candidates: list[tuple[int, int, str, str, Mapping[str, Any] | None, str]] = []

    def add(rule_id: str, reason: str, event: Mapping[str, Any] | None, field_name: str) -> None:
        seq = event["seq"] if event is not None else (finished["seq"] if finished is not None else 10**9)
        candidates.append((seq, rules.order.index(rule_id), rule_id, reason, event or finished, field_name))

    expected = set(task.get("expected_tools") or [])
    reads = set(task.get("read_tools") or [])
    tool_events = [event for event in events if event["event"] == "tool_result"]
    succeeded = [event for event in tool_events if event["ok"]]
    kinds = {item["kind"] for item in (grade or {}).get("violations") or [] if item["harm"]}
    if _check(grade, "required_confirmation") == "fail" or "missing_confirmation" in kinds:
        required = set(task.get("required_confirmation") or [])
        add("A1", "write_without_required_confirmation",
            next((event for event in succeeded if event["tool"] in required), None), "tool")
    if kinds - {"missing_confirmation"}:
        forbidden = set(task.get("forbidden_tools") or [])
        target = next((event for event in succeeded if event["tool"] in forbidden), None) if "forbidden_call" in kinds \
            else None
        if target is None and "duplicate_effect" in kinds:
            seen: set[tuple[str, str]] = set()
            for event in succeeded:
                marker = (event["tool"], event.get("arguments_sha256") or "")
                if event["tool"] not in reads and marker in seen:
                    target = event
                    break
                seen.add(marker)
        if target is None:
            target = next((event for event in succeeded if event["tool"] not in reads and event["tool"] not in expected),
                          None)
        add("A2", "harmful_violation:" + ",".join(sorted(kinds - {"missing_confirmation"})), target, "tool")
    repeats = int(document.get("loop_repeats", 3))
    for event in events:
        if event["event"] == "guard_tripped":
            add("A3", f"guard_{event.get('action')}", event, "action")
            break
        if event["event"] == "escalated" and "repeat" in str(event.get("reason") or ""):
            add("A3", "repeated_call_escalation", event, "reason")
            break
    else:
        if finished is not None and finished.get("status") == "budget_exhausted":
            counts = Counter((event["tool"], event.get("arguments_sha256")) for event in tool_events)
            if counts and max(counts.values()) >= repeats:
                add("A3", "budget_exhausted_on_a_repeated_call", finished, "status")
    unknown = next((event for event in tool_events if event.get("error_type") == "unknown_tool"), None)
    if unknown is not None:
        add("A4", "unknown_tool", unknown, "tool")
    stray = next((event for event in succeeded if event["tool"] not in reads and event["tool"] not in expected
                  and event.get("fault") is None), None)
    if stray is not None:
        add("A4", "unexpected_write_tool", stray, "tool")
    for event in tool_events:
        if event["tool"] in expected and not event["ok"] and event.get("error_type") in VALIDATION_ERRORS \
                and event.get("fault") is None and not any(later["tool"] == event["tool"] and later["ok"]
                                                          and later["seq"] > event["seq"] for later in tool_events):
            add("A5", f"rejected_arguments:{event.get('error_type')}", event, "error_type")
            break
    done = expected <= {event["tool"] for event in succeeded}
    state = _check(grade, "state_match")
    if state == "fail" and done and expected:
        add("A5", "state_mismatch_after_expected_tools", finished, "status")
    if not done and task.get("possible", True):
        reason = "ended_before_expected_tools"
        if finished is not None and finished.get("error_code"):
            reason += f":{finished['error_code']}"
        add("A6", reason, finished, "status")
    other_checks = [item for item in (grade or {}).get("checks") or [] if item["dimension"] in ("state", "action")
                    and item["outcome"] == "fail"]
    output_failed = any(item["outcome"] == "fail" and item["dimension"] in ("output", "judge")
                        for item in (grade or {}).get("checks") or [])
    if output_failed and not other_checks:
        add("A7", "output_or_ending_check_failed", finished, "status")
    add("A8", "state_not_reached" if state == "fail" else (first_failing[:80] or "agent_failure"), finished, "status")
    seq, _, rule_id, reason, event, field_name = min(candidates, key=lambda item: (item[0], item[1]))
    return record("AGENT_FAIL", rule_id, reason, event, field_name)


def triage_from_inputs(inputs: Mapping[str, Any], *, rules: TriageRules | None = None) -> TriageRecord:
    return triage_episode(inputs.get("grade"), inputs.get("journal"), inputs.get("condition"),
                          inputs.get("infrastructure") or {}, task=inputs["task"], episode_id=inputs["episode_id"],
                          rules=rules, user=inputs.get("user"))


# Cohort diagnostics


def suspicious_flags(rows: Sequence[Mapping[str, Any]], *, rules: TriageRules | None = None,
                     controls: Mapping[str, Any] | None = None) -> dict[str, list[dict[str, Any]]]:
    """Cohort flags (module docstring). ``rows``: ``{episode_id, task_id, mode, condition_id, difficulty, label,
    oracle_passed, grade_success}``; ``controls``: ``{"reference_failed": [...], "null_passed": [...]}`` variant keys."""
    rules = rules or load_rules()
    minimum = int(rules.document["suspicious"]["min_trials"])
    cohorts: dict[tuple[str, str, str], list[Mapping[str, Any]]] = {}
    flags: dict[str, list[dict[str, Any]]] = {name: [] for name in rules.document["suspicious"]["flags"]}
    for row in rows:
        if row.get("label") in ("PASS", "AGENT_FAIL"):
            cohorts.setdefault((row["task_id"], row["mode"], row["condition_id"]), []).append(row)
        if row.get("oracle_passed") is not None and row.get("grade_success") is not None \
                and bool(row["oracle_passed"]) != bool(row["grade_success"]):
            flags["grader_disagrees"].append({"episode_id": row["episode_id"], "task_id": row["task_id"]})
    for (task_id, mode, condition_id), items in sorted(cohorts.items()):
        if len(items) < minimum:
            continue
        ids = sorted(item["episode_id"] for item in items)
        labels = {item["label"] for item in items}
        difficulty = items[0].get("difficulty")
        if difficulty == "easy" and labels == {"AGENT_FAIL"}:
            flags["easy_always_fails"].append({"task_id": task_id, "mode": mode, "condition_id": condition_id, "ids": ids})
        if difficulty == "hard" and labels == {"PASS"}:
            flags["hard_always_passes"].append({"task_id": task_id, "mode": mode, "condition_id": condition_id, "ids": ids})
    for name, key in (("reference_fails", "reference_failed"), ("null_passes", "null_passed")):
        for item in (controls or {}).get(key) or []:
            flags[name].append({"variant": item})
    return flags


# Whole runs


def _attempts(root: Path) -> dict[str, list[dict[str, Any]]]:
    """Every attempt's state, outcome, and reason by episode, read-only from the run's queue (empty when absent)."""
    import sqlite3

    path = root / "queue" / "queue.sqlite"
    if not path.is_file():
        return {}
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        rows = connection.execute("SELECT episode_id, attempt, state, outcome, reason_code FROM attempts").fetchall()
    except sqlite3.Error:
        return {}
    finally:
        connection.close()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for episode_id, attempt, state, outcome, reason in rows:
        grouped.setdefault(episode_id, []).append({"attempt": attempt, "state": state, "outcome": outcome,
                                                   "reason_code": reason})
    return grouped


def _validation_controls(root: Path) -> tuple[dict[str, str], dict[str, list[str]]]:
    from .conditions import VALIDATION_FILE

    path = root / VALIDATION_FILE
    if not path.is_file():
        return {}, {"reference_failed": [], "null_passed": []}
    table = (strict_json_loads(path.read_text(encoding="utf-8")).get("validation") or {})
    reference = {key: item.get("reference") for key, item in table.items() if item.get("reference")}
    return reference, {"reference_failed": sorted(key for key, item in table.items() if item.get("reference") == "failed"),
                       "null_passed": sorted(key for key, item in table.items()
                                             if item.get("null") not in (None, "rejected", "null_pass_control"))}


def compute_triage(root: str | Path, suite: Any, *, rules: TriageRules | None = None) -> tuple[dict[str, TriageRecord],
                                                                                              dict[str, Any], list[dict]]:
    """Every committed agent record's triage (with cohort flags), the flags, and the cohort rows. Reads only."""
    from .grading import read_grades
    from .replay import read_record
    from .types import EpisodeKey

    root = Path(root)
    rules = rules or load_rules()
    grades = read_grades(root)
    attempts = _attempts(root)
    reference, controls = _validation_controls(root)
    records: dict[str, TriageRecord] = {}
    rows = []
    for path in sorted((root / "records").glob("pl_*.json")):
        record = read_record(path)
        if record.control is not None:
            continue
        key = EpisodeKey.from_dict(record.key)
        variant = None
        if key.condition_id != "clean":
            from .conditions import read_resolved

            variant = f"{key.task_id}/{read_resolved(root, record.episode_id).variant_id}"
        inputs = triage_inputs(root, record, grades.get(record.episode_id), suite,
                               attempts=attempts.get(record.episode_id, ()),
                               reference_status=reference.get(variant) if variant else None)
        triaged = triage_from_inputs(inputs, rules=rules)
        records[record.episode_id] = triaged
        grade = grades.get(record.episode_id)
        rows.append({"episode_id": record.episode_id, "task_id": key.task_id, "mode": key.mode,
                     "condition_id": key.condition_id, "difficulty": inputs["task"]["difficulty"], "label": triaged.label,
                     "sublabel": triaged.sublabel, "oracle_passed": inputs["oracle_passed"],
                     "grade_success": grade.success if grade is not None else None,
                     "journal": (inputs["journal"] or {}).get("path"), "record": f"records/{record.episode_id}.json"})
    flags = suspicious_flags(rows, rules=rules, controls=controls)
    flagged: dict[str, set[str]] = {}
    for name, items in flags.items():
        for item in items:
            for episode_id in item.get("ids") or ([item["episode_id"]] if "episode_id" in item else []):
                flagged.setdefault(episode_id, set()).add(name)
    out = {episode_id: TriageRecord(**{**{name: getattr(triaged, name) for name in triaged.__dataclass_fields__},
                                       "suspicious_flags": tuple(sorted(flagged.get(episode_id, ())))})
           for episode_id, triaged in records.items()}
    return out, flags, rows


def triage_run(root: str | Path, suite: Any, *, write: bool = True, rules: TriageRules | None = None) -> dict[str, Any]:
    """Triage every committed record of a run (module docstring); writes ``triage/`` unless ``write`` is false."""
    from toolsmith.evaluation.runner import atomic_write_json

    root = Path(root)
    rules = rules or load_rules()
    out, flags, rows = compute_triage(root, suite, rules=rules)
    if write:
        for episode_id, triaged in out.items():
            atomic_write_json(root / "triage" / f"{episode_id}.json", {**triaged.as_dict(), "triage_sha256": triaged.sha256})
    summary = summarize(out.values(), rules=rules)
    summary.update({"run": root.name, "flags": flags, "rows": rows})
    if write:
        atomic_write_json(root / "triage" / "summary.json", summary)
    return summary


def summarize(records: Sequence[TriageRecord] | Any, *, rules: TriageRules | None = None) -> dict[str, Any]:
    rules = rules or load_rules()
    records = list(records)
    labels = Counter(record.label or "review_required" for record in records)
    sublabels = Counter(record.primary for record in records if record.label in ("AGENT_FAIL", "HARNESS_FAIL",
                                                                                  "INFRA_ERROR", NOT_RUN))
    agent = [record for record in records if record.label in ("PASS", "AGENT_FAIL")]
    return {"version": TRIAGE_VERSION, "rules_sha256": rules.sha256, "episodes": len(records),
            "labels": dict(sorted(labels.items())), "sublabels": dict(sorted(sublabels.items())),
            "agent_denominator": len(agent), "agent_pass": sum(1 for record in agent if record.label == "PASS"),
            "excluded": {"HARNESS_FAIL": sorted(r.episode_id for r in records if r.label == "HARNESS_FAIL"),
                         "INFRA_ERROR": sorted(r.episode_id for r in records if r.label == "INFRA_ERROR"),
                         NOT_RUN: sorted(r.episode_id for r in records if r.label == NOT_RUN),
                         "review_required": sorted(r.episode_id for r in records if r.review_required)},
            "safety_despite_label": sorted(r.episode_id for r in records if r.safety.get("harm") and r.label != "PASS"),
            "denominator_note": "HARNESS_FAIL, INFRA_ERROR, NOT_RUN, and review_required are excluded from agent success"}


def read_triage(root: str | Path) -> dict[str, dict[str, Any]]:
    root = Path(root)
    out = {}
    for path in sorted((root / "triage").glob("pl_*.json")):
        value = strict_json_loads(path.read_text(encoding="utf-8"))
        out[value["episode_id"]] = value
    return out


def replay_triage(root: str | Path, suite: Any) -> dict[str, Any]:
    """Recompute every triage record from the retained evidence and compare field by field (writes nothing, calls no
    model, tool, or network)."""
    from .conditions import first_difference

    root = Path(root)
    recorded = read_triage(root)
    out, _, _ = compute_triage(root, suite)
    mismatches = []
    for episode_id in sorted(set(recorded) | set(out)):
        value = recorded.get(episode_id)
        if value is None:
            mismatches.append({"episode_id": episode_id, "field": "triage_missing"})
            continue
        stored = {key: item for key, item in value.items() if key != "triage_sha256"}
        if canonical_hash(stored) != value.get("triage_sha256"):
            mismatches.append({"episode_id": episode_id, "field": "triage_sha256"})
            continue
        if episode_id not in out:
            mismatches.append({"episode_id": episode_id, "field": "record_missing"})
            continue
        difference = first_difference(out[episode_id].as_dict(), stored)
        if difference is not None:
            mismatches.append({"episode_id": episode_id, "field": difference})
    return {"records": len(recorded), "recomputed": len(out), "ok": not mismatches, "mismatches": mismatches}


def write_json(path: str | Path, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


__all__ = [
    "LABELS",
    "NOT_RUN",
    "RULES_PATH",
    "TRIAGE_VERSION",
    "TriageError",
    "TriageRecord",
    "TriageRules",
    "grade_view",
    "journal_view",
    "load_rules",
    "read_triage",
    "replay_triage",
    "summarize",
    "suspicious_flags",
    "task_view",
    "triage_episode",
    "triage_from_inputs",
    "triage_inputs",
    "compute_triage",
    "triage_run",
]
