"""Node monitors: a tool returning is not a node succeeding.

``Monitor`` checks every executed instance of a node against the node's declared
``Postcondition`` and its own independent evidence, and the node's verdict
decides whether the node is ``DONE`` (``completion_rule = monitor_pass``) in the
``waypoint`` and ``adapt`` modes. Part 3 modes never build a monitor, so their
results keep ``completion_rule = execution_completion`` and ``monitor_ref``
null.

Check order per instance (the first that decides wins):

1. **Schema and evidence.** The instance output is validated again with
   ``jsonschema`` against the node's per-instance output schema; a malformed or
   missing result fails, never passes vacuously. For a tool node the value must
   also be the exact ``tool_result`` value its Steadyhand child journal recorded
   (``value_sha256`` link), so the evidence is the handler's own record.
2. **Programmatic predicate.** ``exists``, ``non_empty``, ``equals``, and
   ``not_equals`` are reviewed registered functions (``PREDICATES``) over an RFC
   6901 selection of the instance output; planner text is never evaluated.
   Before each predicate runs, a positive control (a witness document built
   from the same pointer and expected value) must pass: a failed control is
   ``unavailable`` with ``setup_failure``, never a task pass or failure.
3. **Read-only verification tool.** A write or irreversible tool node whose
   Steadyhand policy names a ``verify`` read (``VERIFY_CHECKS``) is confirmed by
   running that read as its own child episode through the same validation,
   guard, Bulkhead, fault, and journal path while the node still holds its
   locks. Its result must be ok and schema-valid; the reviewed predicate decides
   whether the write is visible. A write is never used as a monitor. Its tool
   call is counted as monitor cost.
4. **Judge (last).** Only a declared ``judge`` postcondition calls the local
   judge (``waypoint.judge``); anything but an exact pass is not a pass, and an
   unavailable backend is ``unavailable``.

A node with no postcondition still gets steps 1 and 3 (``check_kind`` ``schema``
or ``verify_tool``). An empty fan-out has no instance to check and passes as
``zero_instances``. Node verdicts combine instance verdicts: any
``unavailable`` makes the node ``unavailable`` (infrastructure handling), any
``fail`` makes it ``fail`` (repair), else ``pass``. ``not_applicable`` is
reserved for modes that disable postconditions and is never produced here.

The verdict (``monitor_verdict`` event, ``MONITOR_VERSION``) names the node,
attempt, postcondition hash, outcome, check kind, reason, per-instance
programmatic results and evidence hashes (child-journal and verify-episode
refs), judge request/answer hashes, the output artifact (kept even for a failed
verdict, so repair can cite the observation), and model/tool counts; usage and
timings are volatile. ``verdict_sha256`` is the node result's ``monitor_ref``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from steadyhand.journal import read_journal
from toolsmith.evaluation.models import canonical_hash

from .artifacts import value_sha256
from .judge import Judge, JudgeConfig, bounded_excerpt
from .planir import TOOL_OUTPUT, Node, Plan, Postcondition, decode_bounded_json, LiteralError
from .refs import output_schemas, select_value
from .types_check import parse_pointer

MONITOR_VERSION = 1
VERDICT_OUTCOMES = ("pass", "fail", "unavailable", "not_applicable")
CHECK_KINDS = ("schema", "programmatic", "verify_tool", "judge", "zero_instances")
_KIND_RANK = {kind: rank for rank, kind in enumerate(CHECK_KINDS)}
MONITOR_REASONS = (
    "schema_invalid", "evidence_missing", "evidence_mismatch", "post_missing", "post_null", "post_empty",
    "post_not_equal", "post_equal", "post_invalid", "setup_failure", "verify_failed", "verify_unavailable",
    "verify_invalid", "judge_fail", "judge_output_invalid", "judge_truncated", "judge_budget_exhausted",
    "judge_unavailable",
)
_MISSING = object()


def postcondition_sha256(post: Postcondition | None) -> str | None:
    return canonical_hash(post.as_dict()) if post is not None else None


def _is_fanout(node: Node) -> bool:
    return any(argument.ref is not None and argument.ref.many for argument in node.args)


def instance_schemas(plan: Plan, registry: Any, node: Node) -> dict[str, Mapping[str, Any] | None]:
    """Each output's schema for one instance (a fan-out node's declared arrays contribute their item schema)."""
    schemas = output_schemas(plan, registry, node)
    if node.kind == "tool" and _is_fanout(node):
        return {name: (schema.get("items") if schema is not None else None) for name, schema in schemas.items()}
    return dict(schemas)


# Registered predicates (reviewed functions; never planner code)


def _exists(selected: Any, expected: Any) -> str | None:
    return "post_null" if selected is None else None


def _non_empty(selected: Any, expected: Any) -> str | None:
    if selected is None:
        return "post_null"
    if isinstance(selected, (list, str, dict)):
        return None if len(selected) else "post_empty"
    return "post_empty"


def _same(left: Any, right: Any) -> bool:
    """Strict JSON equality (``true`` is not ``1``; ``1`` equals ``1.0`` only as JSON numbers do)."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_same(left[key], right[key]) for key in left)
    return type(left) is type(right) and left == right


def _equals(selected: Any, expected: Any) -> str | None:
    return None if _same(selected, expected) else "post_not_equal"


def _not_equals(selected: Any, expected: Any) -> str | None:
    return "post_equal" if _same(selected, expected) else None


PREDICATES: dict[str, Callable[[Any, Any], str | None]] = {
    "exists": _exists, "non_empty": _non_empty, "equals": _equals, "not_equals": _not_equals,
}


def _witness(tokens: Sequence[str], leaf: Any) -> Any:
    """A document in which ``tokens`` selects ``leaf`` (array tokens become arrays padded with nulls)."""
    value = leaf
    for token in reversed(tokens):
        if token.isdigit() and (token == "0" or not token.startswith("0")):
            index = int(token)
            value = [None] * index + [value]
        else:
            value = {token: value}
    return value


def positive_control(check: str, tokens: Sequence[str], expected: Any) -> bool:
    """The predicate and pointer machinery must accept a witness built to satisfy the postcondition."""
    if check == "equals":
        leaf = expected
    elif check == "not_equals":
        leaf = {"waypoint_control": [expected]}  # an object never equals a scalar, array, or a different object
    elif check == "non_empty":
        leaf = ["waypoint_control"]
    else:
        leaf = "waypoint_control"
    try:
        selected = select_value(_witness(tokens, leaf), tokens)
    except (LookupError, TypeError):
        return False
    return PREDICATES[check](selected, expected) is None


def evaluate_postcondition(post: Postcondition, value: Mapping[str, Any]) -> dict[str, Any]:
    """One programmatic postcondition over one instance output (``{name: value}``)."""
    record = {"check": post.check, "pointer": post.pointer, "value_sha256": None,
              "expected_sha256": None, "holds": False, "reason": None}
    try:
        tokens = list(parse_pointer(post.pointer))
        expected = decode_bounded_json(post.value_json) if post.value_json is not None else None
    except (ValueError, LiteralError):
        record["reason"] = "post_invalid"
        return record
    if post.value_json is not None:
        record["expected_sha256"] = value_sha256(expected)
    if not positive_control(post.check, tokens, expected):
        record["reason"] = "setup_failure"
        return record
    try:
        selected = select_value(dict(value), tokens)
    except (LookupError, TypeError):
        record["reason"] = "post_missing"
        return record
    record["value_sha256"] = value_sha256(selected)
    reason = PREDICATES[post.check](selected, expected)
    record["holds"], record["reason"] = reason is None, reason
    return record


# Reviewed verification reads


@dataclass(frozen=True)
class VerifyCheck:
    """A reviewed read that confirms a write: which read, its arguments, and whether the observation shows the write."""

    tool: str
    arguments: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any]]
    holds: Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], bool]
    rationale: str


VERIFY_CHECKS: dict[str, VerifyCheck] = {
    "add_order_note": VerifyCheck(
        "get_order", lambda args, result: {"order_id": args["order_id"]},
        lambda args, result, seen: any(note.get("note_id") == result["note"]["note_id"] and note.get("text") == args["note"]
                                       for note in seen.get("notes", [])),
        "the new note id is on the order with the requested text"),
    "create_ticket": VerifyCheck(
        "get_ticket", lambda args, result: {"ticket_id": result["ticket_id"]},
        lambda args, result, seen: seen.get("ticket_id") == result["ticket_id"]
        and seen.get("customer_id") == args["customer_id"] and seen.get("subject") == args["subject"],
        "the created ticket exists for the requested customer and subject"),
    "issue_refund": VerifyCheck(
        "list_payments", lambda args, result: {"order_id": args["order_id"]},
        lambda args, result, seen: any(refund.get("refund_id") == result["refund_id"] for refund in seen.get("refunds", [])),
        "the refund id appears on the order's payments"),
    "set_ticket_status": VerifyCheck(
        "get_ticket", lambda args, result: {"ticket_id": args["ticket_id"]},
        lambda args, result, seen: seen.get("status") == args["status"], "the ticket now has the requested status"),
    "cancel_order": VerifyCheck(
        "get_order", lambda args, result: {"order_id": args["order_id"]},
        lambda args, result, seen: seen.get("status") == "cancelled", "the order is now cancelled"),
}


@dataclass(frozen=True)
class MonitorConfig:
    """The monitor's frozen settings (hashed into a repair mode's manifest)."""

    judge: JudgeConfig = field(default_factory=JudgeConfig)
    verify_tools: bool = True
    max_excerpt_bytes: int = 2048

    def as_dict(self) -> dict[str, Any]:
        return {"version": MONITOR_VERSION, "judge": self.judge.as_dict(), "verify_tools": self.verify_tools,
                "max_excerpt_bytes": self.max_excerpt_bytes, "predicates": sorted(PREDICATES),
                "verify_checks": {tool: {"tool": check.tool, "rationale": check.rationale}
                                  for tool, check in sorted(VERIFY_CHECKS.items())}}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MonitorConfig:
        config = cls(JudgeConfig.from_dict(value["judge"]), value["verify_tools"], value["max_excerpt_bytes"])
        if config.as_dict() != dict(value):
            raise ValueError("the recorded monitor configuration differs from this code")
        return config

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


@dataclass(frozen=True)
class MonitorVerdict:
    """A node's verdict (module docstring). ``usage`` and ``elapsed_ms`` are volatile."""

    execution_id: str
    node_id: str
    attempt: int
    postcondition_sha256: str | None
    outcome: str
    check_kind: str
    reason_code: str | None
    instances: tuple[Mapping[str, Any], ...]
    output_sha256: str | None
    output: Mapping[str, Any] | None
    model_calls: int
    tool_calls: int
    usage: Mapping[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.outcome not in VERDICT_OUTCOMES or self.check_kind not in CHECK_KINDS:
            raise ValueError("unknown verdict outcome or check kind")
        if (self.outcome == "pass") != (self.reason_code is None):
            raise ValueError("only a pass has no reason code")

    def semantic(self) -> dict[str, Any]:
        return {"version": MONITOR_VERSION, "execution_id": self.execution_id, "node_id": self.node_id,
                "attempt": self.attempt, "postcondition_sha256": self.postcondition_sha256, "outcome": self.outcome,
                "check_kind": self.check_kind, "reason_code": self.reason_code,
                "instances": [dict(item) for item in self.instances], "output_sha256": self.output_sha256,
                "output": dict(self.output) if self.output is not None else None, "model_calls": self.model_calls,
                "tool_calls": self.tool_calls}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.semantic())

    def record(self) -> dict[str, Any]:
        """The ``monitor_verdict`` journal fields."""
        fields = self.semantic()
        fields.pop("version")
        fields.pop("execution_id")  # the execution's emitter adds it
        return {**fields, "verdict_sha256": self.sha256,
                "timings": {"usage": dict(self.usage), "elapsed_ms": self.elapsed_ms}}


def combine_verdict(execution_id: str, node: Node, attempt: int, instances: Sequence[Mapping[str, Any]],
                    output_sha256: str | None, output: Mapping[str, Any] | None, *, usage: Mapping[str, int] | None = None,
                    elapsed_ms: float = 0.0) -> MonitorVerdict:
    ordered = sorted(instances, key=lambda item: item["instance_id"])
    if not ordered:
        outcome, kind, reason = "pass", "zero_instances", None
    else:
        unavailable = next((item for item in ordered if item["outcome"] == "unavailable"), None)
        failed = next((item for item in ordered if item["outcome"] == "fail"), None)
        decided = unavailable or failed
        outcome = "unavailable" if unavailable else "fail" if failed else "pass"
        reason = decided["reason_code"] if decided is not None else None
        kind = max((item["check_kind"] for item in ordered), key=lambda name: _KIND_RANK[name])
    clean = [{key: value for key, value in item.items() if key != "usage"} for item in ordered]
    return MonitorVerdict(execution_id, node.id, attempt, postcondition_sha256(node.post), outcome, kind, reason,
                          tuple(clean), output_sha256, output, sum(int(item["model_calls"]) for item in ordered),
                          sum(int(item["tool_calls"]) for item in ordered), dict(usage or {}), elapsed_ms)


class Monitor:
    """Per-instance checks (module docstring). ``judge`` is required only for ``judge`` postconditions."""

    def __init__(self, config: MonitorConfig, *, judge: Judge | None = None) -> None:
        self.config = config
        self.judge = judge

    def check_instance(self, execution: Any, node: Node, item: Any, value: Mapping[str, Any],
                       evidence: Mapping[str, Any]) -> dict[str, Any]:
        """The verdict for one DONE instance; runs on the instance's worker while it still holds its locks."""
        started = time.perf_counter()
        setup = execution.setup
        verdict: dict[str, Any] = {"instance_id": item.instance_id, "outcome": "pass", "check_kind": "schema",
                                   "reason_code": None, "programmatic": [], "evidence": [], "judge": None,
                                   "model_calls": 0, "tool_calls": 0, "usage": {}}

        def decide(outcome: str, reason: str | None, kind: str | None = None) -> dict[str, Any]:
            verdict["outcome"], verdict["reason_code"] = outcome, reason
            if kind is not None:
                verdict["check_kind"] = kind
            verdict["usage"]["elapsed_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
            return verdict

        # 1. Schema and the child journal's own record of the value.
        schemas = instance_schemas(execution.plan, setup.registry, node)
        if not isinstance(value, Mapping) or set(value) != set(schemas):
            return decide("fail", "schema_invalid")
        for name, schema in schemas.items():
            if schema is None or not Draft202012Validator(dict(schema)).is_valid(value[name]):
                return decide("fail", "schema_invalid")
        verdict["evidence"].append({"kind": "output", "value_sha256": value_sha256(dict(value))})
        journals = [read_journal(setup.run_dir / ref.journal) for ref in evidence.get("episodes", ())]
        if node.kind == "tool":
            from .execution import call_id_for

            call_id = call_id_for(item.instance_id)
            found = None
            for ref, records in zip(evidence.get("episodes", ()), journals):
                for record in records:
                    if record["event"] == "tool_result" and record["tool_call_id"] == call_id and record["ok"]:
                        found = (ref, record)
            if found is None:
                return decide("fail", "evidence_missing")
            ref, record = found
            if value_sha256(record["value"]) != value_sha256(value[TOOL_OUTPUT]):
                return decide("fail", "evidence_mismatch")
            verdict["evidence"].append({"kind": "tool_result", "journal": ref.journal, "journal_sha256": ref.journal_sha256,
                                        "value_sha256": value_sha256(record["value"])})
        # 2. A programmatic postcondition.
        post = node.post
        if post is not None and post.check != "judge":
            result = evaluate_postcondition(post, value)
            verdict["programmatic"].append(result)
            verdict["check_kind"] = "programmatic"
            if result["reason"] == "setup_failure":
                return decide("unavailable", "setup_failure")
            if not result["holds"]:
                return decide("fail", result["reason"])
        # 3. A reviewed read-only verification of a write.
        check = VERIFY_CHECKS.get(node.tool or "") if node.kind == "tool" and node.effect != "read" else None
        if check is not None and self.config.verify_tools:
            outcome = self._verify(execution, node, item, check, value[TOOL_OUTPUT], verdict)
            if outcome is not None:
                return decide(*outcome, kind="verify_tool")
            verdict["check_kind"] = "verify_tool" if verdict["check_kind"] == "schema" else verdict["check_kind"]
        # 4. The judge, last, for a declared non-programmatic postcondition only.
        if post is not None and post.check == "judge":
            if self.judge is None:
                return decide("unavailable", "judge_unavailable", "judge")
            answer = self.judge.judge(
                execution_id=execution.execution_id, node_id=node.id, instance_id=item.instance_id, goal=node.goal,
                description=post.description, excerpts=[bounded_excerpt(dict(value), self.config.max_excerpt_bytes)],
                evidence=self._cited(journals), owner=f"{setup.owner}/{item.instance_id}/judge")
            verdict["judge"] = {"request_sha256": answer.request_sha256, "response_sha256": answer.response_sha256,
                                "outcome": answer.outcome, "reason_code": answer.reason_code}
            verdict["model_calls"] += answer.model_calls
            verdict["usage"].update({f"judge_{key}": value for key, value in answer.usage.items()})
            return decide(answer.outcome, answer.reason_code, "judge")
        return decide("pass", None)

    def _verify(self, execution: Any, node: Node, item: Any, check: VerifyCheck, result: Mapping[str, Any],
                verdict: dict[str, Any]) -> tuple[str, str] | None:
        from .execution import call_id_for

        arguments = dict(item.payload.instance.arguments)
        try:
            probe = check.arguments(arguments, result)
        except (KeyError, TypeError):
            return "unavailable", "verify_invalid"
        refs, journals = execution.runner.verify(execution.plan, node, item, check.tool, probe)
        verdict["tool_calls"] += 1
        ref = refs[-1]
        records = journals[-1]
        call_id = call_id_for(item.instance_id) + "_verify"
        observed = next((r for r in reversed(records) if r["event"] == "tool_result" and r["tool_call_id"] == call_id), None)
        verdict["evidence"].append({"kind": "verify_tool", "tool": check.tool, "episode": ref.as_dict(),
                                    "value_sha256": value_sha256(observed["value"]) if observed and observed["ok"] else None})
        if observed is None or not observed["ok"]:
            return "unavailable", "verify_unavailable"
        schema = execution.setup.registry.result_schema(check.tool)
        if schema is None or not Draft202012Validator(dict(schema)).is_valid(observed["value"]):
            return "unavailable", "verify_invalid"
        try:
            holds = bool(check.holds(arguments, result, observed["value"]))
        except (KeyError, TypeError, AttributeError):
            return "unavailable", "verify_invalid"
        return None if holds else ("fail", "verify_failed")

    def _cited(self, journals: Sequence[Sequence[Mapping[str, Any]]]) -> list[str]:
        """Bounded, cited tool results the node's child episodes observed (independent evidence for the judge)."""
        lines, used = [], 0
        for records in journals:
            for record in records:
                if record["event"] != "tool_result" or not record["ok"]:
                    continue
                text = f"[{record['tool_call_id']}] {record['tool']}: " + json.dumps(record["value"], sort_keys=True,
                                                                                     ensure_ascii=False)
                text = bounded_excerpt(text, self.config.max_excerpt_bytes)
                used += len(text.encode("utf-8"))
                if used > self.config.max_excerpt_bytes * 4:
                    return lines
                lines.append(text)
        return lines


def verify_episode_refs(verdict_record: Mapping[str, Any]) -> dict[str, list[Mapping[str, Any]]]:
    """``{instance_id: [episode ref dicts]}`` for the verification reads a recorded verdict ran (replay)."""
    found: dict[str, list[Mapping[str, Any]]] = {}
    for instance in verdict_record.get("instances", ()):
        for item in instance.get("evidence", ()):
            if item.get("kind") == "verify_tool":
                found.setdefault(instance["instance_id"], []).append(item["episode"])
    return found


__all__ = [
    "CHECK_KINDS",
    "MONITOR_REASONS",
    "MONITOR_VERSION",
    "Monitor",
    "MonitorConfig",
    "MonitorVerdict",
    "PREDICATES",
    "VERDICT_OUTCOMES",
    "VERIFY_CHECKS",
    "VerifyCheck",
    "combine_verdict",
    "evaluate_postcondition",
    "instance_schemas",
    "positive_control",
    "postcondition_sha256",
    "verify_episode_refs",
]
