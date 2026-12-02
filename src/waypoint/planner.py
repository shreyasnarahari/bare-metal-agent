"""The PlanIR planner: two explicit profiles, slot-leased model calls, bounded PlanCheck feedback, and records.

A planner proposes; ``PlanCheck`` decides. Toolsmith refuses a fixed grammar
combined with thinking (``thinking_with_grammar_unsupported``), so there is no
single mixed call. Two profiles are explicit and recorded separately:

- ``constrained``: one non-thinking, grammar-constrained PlanIR request per round.
- ``two_stage_thinking``: first a no-tool, thinking-enabled request whose
  *visible* content becomes bounded planning notes (``max_notes_chars``); then
  the same non-thinking, grammar-constrained PlanIR request as ``constrained``
  with those notes appended to the task. Hidden ``reasoning_content`` is never
  evidence: only its sha256 is recorded. Both calls, their prompts (hashed),
  usage, and slot leases are recorded as separate ``planner_attempt`` events.

Every PlanIR request has ``tools=[]``, ``tool_choice=None``,
``enable_thinking=false``, and a strict ``response_format=json_schema``.
Every call holds a model-slot lease (``Purpose.PLANNER`` leases an agent slot)
for its whole generation; a lease's slot id pins the request.

**Rounds.** Toolsmith's at-most-one parse/schema repair happens inside one
call. PlanCheck feedback is separate: a rejected candidate and its bounded
diagnostics go back to the model for at most ``feedback_rounds`` more calls.
Policy outcomes are not feedback: a DENY (or an ungated irreversible tool)
ends ``policy_denied`` and a known ASK ends ``permission_required`` with its
exact requested grant; nothing is approved here. Outcomes are
``committed``, ``candidate_truncated``, ``candidate_invalid``,
``unsupported_schema``, ``planner_unavailable`` (infrastructure: never a valid
or invalid semantic plan), ``budget_exhausted``, ``plan_invalid`` (feedback
exhausted), ``policy_denied``, and ``permission_required``. No candidate that
fails reaches a scheduler: ``plan_committed`` is written only for an accepted
plan, and it is the execution barrier.

``first_plan_valid`` is true only when round 0's candidate passed PlanCheck
with zero Toolsmith repairs; a repaired first candidate is
``first_candidate_repaired`` instead and never counts as first-plan valid.

``PlanningRun`` writes a planning-only run directory: ``manifest.json``,
``run.jsonl`` (``planning_started``, ``planner_attempt``, ``plan_checked``,
``policy_preflight``, ``plan_committed``, ``planning_finished``), and
``planner_calls.jsonl`` (each call's sanitized reply: candidate text, visible
notes, usage, repair count; never prompts or reasoning), which
``waypoint.replay.RecordedPlanner`` serves back.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

from steadyhand.client import backend_error_code, is_model_output_error
from steadyhand.registry import SteadyhandRegistry
from toolsmith.api import APIError, ChatCompletionRequest
from toolsmith.backends import LlamaCppError
from toolsmith.deltas import aggregate_chunks
from toolsmith.evaluation.models import canonical_hash
from toolsmith.recording import JsonlRecorder

from .check import CheckResult, PlanCheck, Spent, TaskBudget
from .journal import WaypointRunJournal
from .manifest import RunManifest, open_run_manifest
from .plan_schema import PLAN_IR_SCHEMA_VERSION, PLAN_SCHEMA_NAME, compile_plan_grammar, plan_response_format, plan_schema_sha256
from .planir import (
    BUDGET_CEILINGS,
    MAX_GRAPH_DEPTH,
    MAX_LITERAL_BYTES,
    MAX_NODES,
    MAX_PLAN_BYTES,
    PERMISSION_CODES,
    POLICY_STOP_CODES,
    Diagnostic,
    Plan,
    candidate_sha256,
)
from .preflight import PreflightContext
from .tool_contracts import contract_for, contracts_sha256
from .types import Purpose, check_run_id
from .types_check import inline_refs

PLANNER_PROMPT_VERSION = "planir-v1.0"
PLANNING_ONLY_MODE = "planning_only"
PLAN_CHECK_VERSION = 1
MAX_FEEDBACK_DIAGNOSTICS = 20
MAX_FEEDBACK_ROUNDS = 4
MAX_DIAGNOSTIC_TEXT = 300


class PlannerProfile(str, Enum):
    CONSTRAINED = "constrained"
    TWO_STAGE_THINKING = "two_stage_thinking"


class PlannerOutcome(str, Enum):
    COMMITTED = "committed"
    CANDIDATE_TRUNCATED = "candidate_truncated"
    CANDIDATE_INVALID = "candidate_invalid"
    UNSUPPORTED_SCHEMA = "unsupported_schema"
    PLANNER_UNAVAILABLE = "planner_unavailable"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PLAN_INVALID = "plan_invalid"
    POLICY_DENIED = "policy_denied"
    PERMISSION_REQUIRED = "permission_required"


INFRASTRUCTURE_OUTCOMES = frozenset({PlannerOutcome.PLANNER_UNAVAILABLE})
REPLY_STATUSES = ("ok", "truncated", "invalid_output", "unsupported_schema", "unavailable", "cap_reached")
_REPLY_OUTCOME = {
    "truncated": PlannerOutcome.CANDIDATE_TRUNCATED,
    "invalid_output": PlannerOutcome.CANDIDATE_INVALID,
    "unsupported_schema": PlannerOutcome.UNSUPPORTED_SCHEMA,
    "unavailable": PlannerOutcome.PLANNER_UNAVAILABLE,
    "cap_reached": PlannerOutcome.BUDGET_EXHAUSTED,
}

SYSTEM_PROMPT = """You are a planner. Turn the task into one PlanIR v1 JSON plan: a typed, acyclic graph of steps that a separate executor runs later. You never run tools yourself.

Return one JSON object with every field: {"plan_version": 1, "goal": <the task in one sentence>, "nodes": [...], "budget": {...}}.
List nodes so that every node comes after all of its deps.

Every node has all of these fields:
- id: a short lowercase id such as "n1".
- goal: what the step achieves.
- kind: "tool" for one call of a listed tool, or "subtask" for a small agent loop that must decide at run time (its tool is null).
- tool: the exact tool name for "tool" nodes; null for subtasks.
- args: one entry per argument {"name", "literal_json", "ref"} with exactly one of literal_json and ref set and the other null.
  literal_json is the value written as JSON text: "\\"ord_1\\"" for a string, "12.5" for a number.
  ref takes a value produced by a dependency: {"node": <dep id>, "pointer": "/<output name>/<field>/...", "many": false}.
  A tool node has exactly one output, named "result", typed by the tool's result schema; a subtask's outputs are the ones it declares.
  Set "many": true only to run this node once for every item of the array the pointer selects.
- deps: ids of the earlier nodes this node needs; every ref's node must be listed.
- effect: the reviewed effect listed for the tool ("read", "write", or "irreversible"). A subtask is "read" or "write", never "irreversible".
- resource: for write and irreversible tool nodes, "<kind>:<key>" from the tool list, with the key argument's literal value, or "*" when that argument comes from a ref; null for reads.
- checks: for an irreversible node, earlier read nodes (from the tool's listed check tools) whose postconditions justify it; otherwise [].
- outputs: [] for tool nodes; for a subtask, [{"name", "schema_json"}] where schema_json is JSON Schema text using only type, properties, required, additionalProperties false, items, enum.
- post: null, or a check on this node's own output {"check": "exists"|"non_empty"|"equals"|"not_equals"|"judge", "pointer": "/result/...", "value_json": <JSON text for equals and not_equals, else null>, "description": <short text>}.
- alternatives: recovery options in order of preference, from retry, rerun, decompose, patch, replan, escalate.

budget holds your caps for executing the plan: max_llm_calls (subtask model calls plus one final answer), max_tool_calls, max_wall_s, max_replans; stay within the task limits.

Rules: use only the listed tools and their exact argument names; supply every required argument; never guess a value that is only known at run time: read it first and pass it with a ref, or use a subtask; keep independent reads independent so they can run in parallel; an irreversible action needs an earlier read check with a postcondition, and it will ask the user for approval.

Example with fictional tools that are not available to you. Task: "Label item it_7 urgent if it is open."
{"plan_version":1,"goal":"Label item it_7 urgent if it is open","nodes":[{"id":"n1","goal":"Read item it_7","kind":"tool","tool":"get_item","args":[{"name":"item_id","literal_json":"\\"it_7\\"","ref":null}],"deps":[],"effect":"read","resource":null,"checks":[],"outputs":[],"post":{"check":"equals","pointer":"/result/state","value_json":"\\"open\\"","description":"the item is open"},"alternatives":["retry"]},{"id":"n2","goal":"Label the item urgent","kind":"tool","tool":"set_item_label","args":[{"name":"item_id","literal_json":null,"ref":{"node":"n1","pointer":"/result/item_id","many":false}},{"name":"label","literal_json":"\\"urgent\\"","ref":null}],"deps":["n1"],"effect":"write","resource":"item:*","checks":["n1"],"outputs":[],"post":null,"alternatives":["retry","replan"]}],"budget":{"max_llm_calls":2,"max_tool_calls":4,"max_wall_s":120,"max_replans":1}}"""

NOTES_PROMPT = """You are preparing to write a plan for the task below; you will not call any tool now. Think it through, then write short visible planning notes of at most 12 lines: the facts to read first, the steps in order, which steps are independent, which values come from earlier steps, and any irreversible action with the read that must check it first. Do not write JSON. Use only the listed tools."""

FEEDBACK_PROMPT = """PlanCheck rejected that plan (feedback round {round} of {rounds}). Fix every problem below and return the complete corrected plan as JSON.
{problems}"""

NOTES_HEADER = "Visible planning notes from the previous step (they may be wrong; the rules still apply):"

# Part 3: execution-mode plan styles. ``dag`` is the part 2 prompt, unchanged; the other two append one hashed
# instruction so plan_solve asks for a sequential chain and rewoo for tool-only workers. A style never changes
# PlanCheck: the mode driver enforces its own eligibility on the accepted plan.
PLAN_STYLES = ("dag", "linear", "tool_only")
STYLE_ADDENDA = {
    "linear": ("Plan style: Plan-and-Solve. Write the steps as one sequential chain: every node after the first lists "
               "the node right before it in deps, and the steps run one at a time in the order you list them."),
    "tool_only": ("Plan style: ReWOO. Use only \"tool\" nodes (no subtasks): pass every value a later tool needs by ref, "
                  "and let independent tool calls stay independent. No model runs between the tools; one final answer "
                  "is written from their outputs."),
}


def system_prompt_for(style: str = "dag") -> str:
    """The planner's system prompt for a plan style (``dag`` is exactly ``SYSTEM_PROMPT``)."""
    if style not in PLAN_STYLES:
        raise ValueError(f"style must be one of {PLAN_STYLES}")
    return SYSTEM_PROMPT if style == "dag" else f"{SYSTEM_PROMPT}\n\n{STYLE_ADDENDA[style]}"


def prompt_sha256(style: str = "dag") -> str:
    """The planner prompt identity; a non-default style adds its addendum (the ``dag`` hash is part 2's)."""
    identity = {"version": PLANNER_PROMPT_VERSION, "system": SYSTEM_PROMPT, "notes": NOTES_PROMPT,
                "feedback": FEEDBACK_PROMPT, "notes_header": NOTES_HEADER}
    if style != "dag":
        if style not in PLAN_STYLES:
            raise ValueError(f"style must be one of {PLAN_STYLES}")
        identity["style"] = {"name": style, "addendum": STYLE_ADDENDA[style]}
    return canonical_hash(identity)


@dataclass(frozen=True)
class PlannerConfig:
    """Everything that shapes planner requests; its hash joins the run identity."""

    profile: PlannerProfile = PlannerProfile.CONSTRAINED
    model: str = "Qwen/Qwen3-8B"
    prompt_version: str = PLANNER_PROMPT_VERSION
    max_plan_bytes: int = MAX_PLAN_BYTES
    max_plan_tokens: int = 2048
    max_notes_tokens: int = 1024
    max_notes_chars: int = 2000
    feedback_rounds: int = 2
    seed: int = 0
    temperature: float = 0.0
    streaming: bool = False
    style: str = "dag"  # part 3; serialized only when it is not the default

    def __post_init__(self) -> None:
        object.__setattr__(self, "profile", PlannerProfile(self.profile))
        if self.style not in PLAN_STYLES:
            raise ValueError(f"style must be one of {PLAN_STYLES}")
        if self.prompt_version != PLANNER_PROMPT_VERSION:
            raise ValueError(f"prompt_version {self.prompt_version!r} is not this code's {PLANNER_PROMPT_VERSION!r}")
        if not 0 <= self.feedback_rounds <= MAX_FEEDBACK_ROUNDS:
            raise ValueError(f"feedback_rounds must be in [0, {MAX_FEEDBACK_ROUNDS}]")
        for name in ("max_plan_bytes", "max_plan_tokens", "max_notes_tokens", "max_notes_chars"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_plan_bytes > MAX_PLAN_BYTES:
            raise ValueError(f"max_plan_bytes is at most {MAX_PLAN_BYTES}")
        if self.temperature < 0:
            raise ValueError("temperature must not be negative")

    @property
    def stages(self) -> tuple[str, ...]:
        return ("notes", "plan") if self.profile is PlannerProfile.TWO_STAGE_THINKING else ("plan",)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["profile"] = self.profile.value
        if self.style == "dag":
            value.pop("style")  # part 2 configurations keep their exact hash
        value["schema_sha256"] = plan_schema_sha256()
        value["prompt_sha256"] = prompt_sha256(self.style)
        return value

    @property
    def prompt_sha256(self) -> str:
        return prompt_sha256(self.style)

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PlannerConfig:
        data = dict(value)
        schema, prompt = data.pop("schema_sha256", None), data.pop("prompt_sha256", None)
        config = cls(**data)
        if schema != plan_schema_sha256() or prompt != prompt_sha256(config.style):
            raise ValueError("the recorded planner schema or prompt differs from this code")
        return config


def plan_ir_identity(config: PlannerConfig, tools: Sequence[str] | None = None) -> dict[str, Any]:
    """The ``plan_ir`` block of a run manifest: schema, planner profile/prompt, check bounds, and tool contracts."""
    return {
        "schema_version": PLAN_IR_SCHEMA_VERSION, "schema_name": PLAN_SCHEMA_NAME, "schema_sha256": plan_schema_sha256(),
        "planner": config.as_dict(), "planner_sha256": config.sha256, "check_version": PLAN_CHECK_VERSION,
        "bounds": {"max_plan_bytes": MAX_PLAN_BYTES, "max_nodes": MAX_NODES, "max_graph_depth": MAX_GRAPH_DEPTH,
                   "max_literal_bytes": MAX_LITERAL_BYTES, "budget_ceilings": dict(BUDGET_CEILINGS)},
        "tool_contracts_sha256": contracts_sha256(tools),
    }


@dataclass(frozen=True)
class PlanningTask:
    """What a planner may see of a task: its id, goal, and environment (never gold, references, or labels)."""

    task_id: str
    goal: str
    environment: str

    @classmethod
    def from_task(cls, task: Any) -> PlanningTask:
        return cls(task.task_id, task.goal, getattr(task.environment, "value", task.environment))

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# Prompt rendering


def _strip(schema: Any) -> Any:
    if isinstance(schema, Mapping):
        return {key: _strip(value) for key, value in schema.items() if key not in ("title", "description", "default")}
    if isinstance(schema, list):
        return [_strip(item) for item in schema]
    return schema


def _compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=False, separators=(",", ":"))


def tool_catalog(registry: SteadyhandRegistry, tools: Sequence[str]) -> str:
    """The tool list a planner sees: description, reviewed effect/resource/checks, argument schema, result schema."""
    lines = []
    for name in tools:
        if name not in registry:
            continue
        tool = registry.get(name)
        contract = contract_for(name)
        if contract is None:
            continue
        effect = contract.effect.value
        if contract.resource_kind is not None:
            key = contract.resource_key or f"<{contract.resource_arg}>"
            effect += f"; resource {contract.resource_kind}:{key}"
        if contract.check_tools:
            effect += f"; check tools {list(contract.check_tools)}"
        result = registry.result_schema(name)
        lines.append(f"- {name} ({effect}): {tool.description}")
        lines.append(f"  arguments: {_compact(_strip(tool.parameters))}")
        lines.append(f"  result: {_compact(_strip(inline_refs(result))) if result is not None else 'untyped (do not ref into it)'}")
    return "\n".join(lines)


def task_message(task: PlanningTask, registry: SteadyhandRegistry, context: PreflightContext, budget: TaskBudget) -> str:
    policy = context.task_policy
    tools = [name for name in registry.names() if name in policy.tools]
    asks = [name for name in policy.ask_tools if name in tools]
    parts = [
        f"Task: {task.goal}",
        "",
        "Tools:",
        tool_catalog(registry, tools),
        "",
        f"Task limits: max_llm_calls {budget.max_llm_calls} (planning calls count), max_tool_calls {budget.max_tool_calls}, "
        f"max_wall_s {budget.max_wall_s}, max_replans {budget.max_replans}; a fan-out counts as up to {budget.max_fanout} calls.",
    ]
    if asks:
        parts.append(f"These tools ask the user for approval before they run: {asks}.")
    return "\n".join(parts)


def feedback_message(diagnostics: Sequence[Diagnostic], round: int, rounds: int) -> str:
    lines = []
    for diagnostic in diagnostics[:MAX_FEEDBACK_DIAGNOSTICS]:
        where = f" (node {diagnostic.node_id})" if diagnostic.node_id else ""
        lines.append(f"- {diagnostic.code} at {diagnostic.field or '/'}{where}: {diagnostic.message}")
    if len(diagnostics) > MAX_FEEDBACK_DIAGNOSTICS:
        lines.append(f"- ... and {len(diagnostics) - MAX_FEEDBACK_DIAGNOSTICS} more")
    return FEEDBACK_PROMPT.format(round=round, rounds=rounds, problems="\n".join(lines))


def bound_notes(text: str | None, limit: int) -> str:
    notes = (text or "").strip()
    return notes if len(notes) <= limit else notes[:limit]


def notes_request(config: PlannerConfig, message: str) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=config.model, messages=[{"role": "system", "content": NOTES_PROMPT}, {"role": "user", "content": message}],
        tools=[], tool_choice=None, max_tokens=config.max_notes_tokens, temperature=config.temperature, seed=config.seed,
        chat_template_kwargs={"enable_thinking": True},
    )


def plan_request(config: PlannerConfig, message: str, notes: str | None,
                 previous: tuple[str, Sequence[Diagnostic], int] | None) -> ChatCompletionRequest:
    user = message if notes is None else f"{message}\n\n{NOTES_HEADER}\n{notes}"
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt_for(config.style)},
                                      {"role": "user", "content": user}]
    if previous is not None:
        candidate, diagnostics, round = previous
        messages.append({"role": "assistant", "content": candidate[: config.max_plan_bytes]})
        messages.append({"role": "user", "content": feedback_message(diagnostics, round, config.feedback_rounds)})
    return ChatCompletionRequest(
        model=config.model, messages=messages, tools=[], tool_choice=None, max_tokens=config.max_plan_tokens,
        temperature=config.temperature, seed=config.seed, response_format=plan_response_format(),
        chat_template_kwargs={"enable_thinking": False},
    )


def request_sha256(stage: str, round: int, profile: PlannerProfile, request: ChatCompletionRequest) -> str:
    return canonical_hash({"stage": stage, "round": round, "profile": profile.value, "request": request.model_dump(mode="json")})


# Model calls


@dataclass(frozen=True)
class CallKey:
    planning_id: str
    stage: str
    round: int
    profile: str
    request_sha256: str
    prompt_sha256: str
    schema_sha256: str | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelReply:
    """One planner call's sanitized result. ``attempts`` (timings) is volatile; everything else is replayed."""

    status: str
    content: str | None
    reasoning_sha256: str | None
    repair_attempts: int
    usage: dict[str, int]
    grammar_sha256: str | None
    error_code: str | None
    attempts: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.status not in REPLY_STATUSES:
            raise ValueError(f"unknown reply status {self.status!r}")

    def semantic(self) -> dict[str, Any]:
        return {"status": self.status, "content": self.content, "reasoning_sha256": self.reasoning_sha256,
                "repair_attempts": self.repair_attempts, "usage": dict(self.usage), "grammar_sha256": self.grammar_sha256,
                "error_code": self.error_code}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.semantic())

    @classmethod
    def from_semantic(cls, value: Mapping[str, Any]) -> ModelReply:
        return cls(value["status"], value["content"], value["reasoning_sha256"], value["repair_attempts"],
                   dict(value["usage"]), value["grammar_sha256"], value["error_code"])


ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _sha(text: str | None) -> str | None:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


def _usage_from_attempts(attempts: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    prompt = sum(int((attempt.get("backend") or {}).get("prompt_n") or 0) for attempt in attempts)
    completion = sum(int((attempt.get("backend") or {}).get("predicted_n") or 0) for attempt in attempts)
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


class PlannerRequestError(RuntimeError):
    """Toolsmith refused the request itself (a planner bug, never a model result)."""


class PlannerModel(Protocol):
    def call(self, request: ChatCompletionRequest, *, key: CallKey, id_slot: int | None, stream: bool) -> ModelReply: ...


class ToolsmithPlannerModel:
    """Planner calls through a real ``ToolsmithService`` (rendering, grammar, parsing, validation, one repair)."""

    def __init__(self, service: Any, *, max_content_bytes: int = MAX_PLAN_BYTES) -> None:
        self.service = service
        self.max_content_bytes = max_content_bytes

    def call(self, request: ChatCompletionRequest, *, key: CallKey, id_slot: int | None, stream: bool) -> ModelReply:
        try:
            if stream:
                return self._stream(request, id_slot)
            response = self.service.chat(request, id_slot=id_slot)
        except APIError as exc:
            return self._api_error(exc)
        except LlamaCppError as exc:
            return ModelReply("unavailable", None, None, 0, dict(ZERO_USAGE), None, backend_error_code(exc))
        message = response["choices"][0]["message"]
        meta = response.get("toolsmith", {})
        attempts = tuple(meta.get("attempts") or ())
        return ModelReply("ok", self._bound(message.get("content")), _sha(message.get("reasoning_content")),
                          int(meta.get("repair_attempts", 0)), dict(response.get("usage") or ZERO_USAGE),
                          meta.get("grammar_sha256"), None, attempts)

    def _bound(self, text: str | None) -> str | None:
        if text is None:
            return None
        data = text.encode("utf-8")
        return text if len(data) <= self.max_content_bytes else data[: self.max_content_bytes].decode("utf-8", "ignore")

    def _api_error(self, exc: APIError) -> ModelReply:
        attempts = tuple(getattr(exc, "attempt_metrics", ()) or ())
        usage = _usage_from_attempts(attempts)
        if exc.code == "completion_truncated":
            cause = exc.__cause__
            content = cause.response.get("content") if hasattr(cause, "response") and isinstance(cause.response, dict) else None
            return ModelReply("truncated", self._bound(content if isinstance(content, str) else None), None,
                              exc.repair_attempts, usage, None, exc.code, attempts)
        if is_model_output_error(exc):
            return ModelReply("invalid_output", self._bound(exc.raw_output), None, exc.repair_attempts, usage, None,
                              exc.code, attempts)
        if exc.code == "unsupported_schema":
            return ModelReply("unsupported_schema", None, None, 0, usage, None, exc.code, attempts)
        if exc.status_code >= 500:
            return ModelReply("unavailable", None, None, exc.repair_attempts, usage, None, exc.code, attempts)
        raise PlannerRequestError(f"Toolsmith refused a planner request: {exc.code}: {exc}") from exc

    def _stream(self, request: ChatCompletionRequest, id_slot: int | None) -> ModelReply:
        streamed = request.model_copy(update={"stream": True, "stream_options": {"include_usage": True}})
        lines = self.service.chat_stream(streamed, id_slot=id_slot) if id_slot is not None else self.service.chat_stream(streamed)
        chunks, error = [], None
        for line in lines:
            payload = line[len("data: "):].strip() if line.startswith("data: ") else line.strip()
            if not payload or payload == "[DONE]":
                continue
            event = json.loads(payload)
            if "error" in event:
                error = event["error"]
            else:
                chunks.append(event)
        aggregated = aggregate_chunks(chunks)
        usage = dict(aggregated.get("usage") or ZERO_USAGE)
        content = self._bound(aggregated["message"].get("content"))
        grammar = compile_plan_grammar(self.service.profile.protocol).sha256 if request.response_format else None
        if error is not None:
            code = str(error.get("code"))
            status = ("truncated" if code == "completion_truncated" else
                      "unavailable" if code in ("backend_error", "invalid_backend_response") else "invalid_output")
            return ModelReply(status, content, None, 0, usage, grammar, code)
        return ModelReply("ok", content, _sha(aggregated["message"].get("reasoning_content")), 0, usage, grammar, None)


class ModelCallCapReached(RuntimeError):
    """The owner's model-call cap (across purposes) is spent."""


class NullLeaser:
    """No slot pool (CPU checks and replay): every call proceeds unpinned."""

    @contextmanager
    def leased(self, owner: str, purpose: Purpose | str) -> Iterator[None]:
        yield None


class RuntimeLeaser:
    """Leases through a ``WaypointRuntime``: admission against the owner's cap, then a slot for the whole call."""

    def __init__(self, runtime: Any, *, cap: int | None = None) -> None:
        self.runtime = runtime
        self.cap = cap  # None: the runtime's own per-owner cap

    @contextmanager
    def leased(self, owner: str, purpose: Purpose | str) -> Iterator[Any]:
        from .runtime import ModelCallCap

        options = {"cap": self.cap} if self.cap is not None else {}
        try:
            with self.runtime.leased(owner, purpose, **options) as lease:
                yield lease
        except ModelCallCap as exc:
            raise ModelCallCapReached(str(exc)) from None


# Planning


@dataclass
class PlanningResult:
    planning_id: str
    task_id: str
    profile: str
    outcome: PlannerOutcome
    plan: Plan | None
    plan_sha256: str | None
    rounds: int
    model_calls: int
    first_plan_valid: bool
    first_candidate_repaired: bool
    check: CheckResult | None
    requested_grants: list[dict[str, Any]] = field(default_factory=list)
    events: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    @property
    def infrastructure(self) -> bool:
        return self.outcome in INFRASTRUCTURE_OUTCOMES

    def summary(self) -> dict[str, Any]:
        return {"planning_id": self.planning_id, "task_id": self.task_id, "profile": self.profile,
                "outcome": self.outcome.value, "plan_sha256": self.plan_sha256, "rounds": self.rounds,
                "model_calls": self.model_calls, "first_plan_valid": self.first_plan_valid,
                "first_candidate_repaired": self.first_candidate_repaired,
                "diagnostics": [d.code for d in self.check.diagnostics] if self.check is not None else [],
                "requested_grants": self.requested_grants}


EventSink = Callable[[str, dict[str, Any]], Any]
CallSink = Callable[[dict[str, Any]], Any]


class Planner:
    """Runs one planning (module docstring). ``model`` is a ``PlannerModel``; ``leaser`` leases model slots."""

    def __init__(self, model: PlannerModel, config: PlannerConfig, *, model_identity: Mapping[str, Any] | None = None,
                 model_sha256: str | None = None, leaser: Any = None, owner: str = "planner") -> None:
        if (model_identity is None) == (model_sha256 is None):
            raise ValueError("give exactly one of model_identity and model_sha256")
        self.model = model
        self.config = config
        self.model_sha256 = model_sha256 if model_sha256 is not None else canonical_hash(dict(model_identity or {}))
        self.leaser = leaser or NullLeaser()
        self.owner = owner

    def plan(self, task: PlanningTask, *, registry: SteadyhandRegistry, context: PreflightContext, budget: TaskBudget,
             planning_id: str, unit_id: str | None = None, sink: EventSink | None = None,
             call_sink: CallSink | None = None, owner: str | None = None) -> PlanningResult:
        """Plan one task. ``owner`` is the slot-lease owner (a unit's owner under ``run_units``, whose pinned slot is
        released when the unit ends); it defaults to the planner's own owner name."""
        config = self.config
        lease_owner = owner or self.owner
        events: list[tuple[str, dict[str, Any]]] = []

        def emit(event: str, **fields: Any) -> None:
            fields = {"planning_id": planning_id, "unit_id": unit_id, **fields}
            events.append((event, fields))
            if sink is not None:
                sink(event, fields)

        emit("planning_started", task_id=task.task_id, profile=config.profile.value, configuration=config.as_dict(),
             configuration_sha256=config.sha256, context=context.as_dict(), budget=budget.as_dict(),
             registry={"schema_sha256": registry.schemas_sha256(), "policy_sha256": registry.policies_sha256(),
                       "security_spec_sha256": registry.security_spec_sha256()},
             tool_contracts_sha256=contracts_sha256(registry.names()), model_sha256=self.model_sha256)
        message = task_message(task, registry, context, budget)
        state = {"calls": 0, "spent": Spent(), "call_index": 0}

        def finish(outcome: PlannerOutcome, *, rounds: int, plan: Plan | None = None, check: CheckResult | None = None,
                   first_valid: bool = False, first_repaired: bool = False) -> PlanningResult:
            grants = check.preflight.requested_grants() if check is not None and check.preflight is not None else []
            if outcome is not PlannerOutcome.PERMISSION_REQUIRED:
                grants = []
            emit("planning_finished", task_id=task.task_id, outcome=outcome.value, rounds=rounds, model_calls=state["calls"],
                 first_plan_valid=first_valid, first_candidate_repaired=first_repaired,
                 plan_sha256=plan.sha256 if plan is not None else None,
                 requested_grants=[canonical_hash(grant) for grant in grants])
            return PlanningResult(planning_id, task.task_id, config.profile.value, outcome, plan,
                                  plan.sha256 if plan is not None else None, rounds, state["calls"], first_valid,
                                  first_repaired, check, grants, events)

        def call(stage: str, round_index: int, request: ChatCompletionRequest
                 ) -> tuple[ModelReply, str, dict[str, Any], dict[str, Any] | None]:
            digest = request_sha256(stage, round_index, config.profile, request)
            key = CallKey(planning_id, stage, round_index, config.profile.value, digest, config.prompt_sha256,
                          plan_schema_sha256() if stage == "plan" else None)
            lease_info: dict[str, Any] | None = None
            started = time.perf_counter()
            try:
                with self.leaser.leased(lease_owner, Purpose.PLANNER) as lease:
                    slot = getattr(lease, "slot_id", None)
                    if lease is not None:
                        lease_info = {"slot_id": slot, "waited_s": round_s(getattr(lease, "waited_s", 0.0)),
                                      "migrated": bool(getattr(lease, "migrated", False))}
                    reply = self.model.call(request, key=key, id_slot=slot, stream=config.streaming and stage == "plan")
            except ModelCallCapReached:
                reply = ModelReply("cap_reached", None, None, 0, dict(ZERO_USAGE), None, "model_call_cap")
            elapsed = (time.perf_counter() - started) * 1000.0
            if reply.status != "cap_reached":
                state["calls"] += 1
                spent = state["spent"]
                state["spent"] = Spent(spent.llm_calls + 1, spent.prompt_tokens + int(reply.usage.get("prompt_tokens", 0)),
                                       spent.completion_tokens + int(reply.usage.get("completion_tokens", 0)))
            if call_sink is not None:
                call_sink({"planning_id": planning_id, "call_index": state["call_index"], **key.as_dict(),
                           "reply": reply.semantic()})
            state["call_index"] += 1
            timings = {"elapsed_ms": round(elapsed, 3), "attempts": [dict(item) for item in reply.attempts][:4]}
            return reply, digest, timings, lease_info

        notes: str | None = None
        notes_sha: str | None = None
        if config.profile is PlannerProfile.TWO_STAGE_THINKING:
            if not self._room(state["spent"], budget):
                return finish(PlannerOutcome.BUDGET_EXHAUSTED, rounds=0)
            reply, digest, timings, lease_info = call("notes", 0, notes_request(config, message))
            notes = bound_notes(reply.content, config.max_notes_chars) if reply.status == "ok" else None
            notes_sha = _sha(notes)
            emit("planner_attempt", task_id=task.task_id, stage="notes", purpose=Purpose.PLANNER.value, round=0,
                 profile=config.profile.value, request_sha256=digest,
                 response_sha256=reply.sha256 if reply.status != "cap_reached" else None, candidate_sha256=None,
                 status=reply.status, model_sha256=self.model_sha256, grammar_sha256=reply.grammar_sha256,
                 prompt_sha256=config.prompt_sha256, schema_sha256=None, repair_attempts=reply.repair_attempts,
                 usage=dict(reply.usage), notes_sha256=notes_sha, reasoning_sha256=reply.reasoning_sha256,
                 diagnostic=_diagnostic(reply), timings=timings, lease=lease_info)
            if reply.status != "ok":
                return finish(_REPLY_OUTCOME[reply.status], rounds=0)
            if not notes:
                notes, notes_sha = None, None
        previous: tuple[str, Sequence[Diagnostic], int] | None = None
        first_valid = first_repaired = False
        for round_index in range(config.feedback_rounds + 1):
            if not self._room(state["spent"], budget):
                return finish(PlannerOutcome.BUDGET_EXHAUSTED, rounds=round_index, first_valid=first_valid,
                              first_repaired=first_repaired)
            request = plan_request(config, message, notes, previous)
            reply, digest, timings, lease_info = call("plan", round_index, request)
            candidate = reply.content
            candidate_hash = candidate_sha256(candidate) if candidate is not None else None
            emit("planner_attempt", task_id=task.task_id, stage="plan", purpose=Purpose.PLANNER.value, round=round_index,
                 profile=config.profile.value, request_sha256=digest,
                 response_sha256=reply.sha256 if reply.status != "cap_reached" else None, candidate_sha256=candidate_hash,
                 status=reply.status, model_sha256=self.model_sha256, grammar_sha256=reply.grammar_sha256,
                 prompt_sha256=config.prompt_sha256, schema_sha256=plan_schema_sha256(), repair_attempts=reply.repair_attempts,
                 usage=dict(reply.usage), notes_sha256=notes_sha, reasoning_sha256=reply.reasoning_sha256,
                 diagnostic=_diagnostic(reply), timings=timings, lease=lease_info)
            if round_index == 0:
                first_repaired = reply.status == "ok" and reply.repair_attempts > 0
            if reply.status != "ok" or candidate is None:
                return finish(_REPLY_OUTCOME.get(reply.status, PlannerOutcome.CANDIDATE_INVALID), rounds=round_index + 1,
                              first_valid=False, first_repaired=first_repaired)
            check = PlanCheck.check(candidate, registry, context, budget, spent=state["spent"], round=round_index)
            emit("plan_checked", round=round_index, candidate_sha256=candidate_hash, **check.record())
            if check.preflight is not None and not check.secret_like:
                for node in check.preflight.nodes:
                    record = node.as_dict()
                    emit("policy_preflight", round=round_index, plan_sha256=check.plan_sha256, node_id=record["node_id"],
                         tool=record["tool"], status=record["status"], arguments_sha256=record["arguments_sha256"],
                         deferred_arguments=record["deferred_arguments"], decision=record["decision"],
                         taint_before=record["taint_before"], taint_sources=record["taint_sources"], reason=record["reason"])
            if round_index == 0:
                first_valid = check.accepted and reply.repair_attempts == 0
            if check.accepted:
                assert check.plan is not None
                emit("plan_committed", plan_version=check.plan.plan_version, parent_sha256=None, plan=check.plan.as_dict(),
                     plan_sha256=check.plan.sha256, schema_version=PLAN_IR_SCHEMA_VERSION)
                return finish(PlannerOutcome.COMMITTED, rounds=round_index + 1, plan=check.plan, check=check,
                              first_valid=first_valid, first_repaired=first_repaired)
            codes = set(check.codes())
            if codes & POLICY_STOP_CODES:
                return finish(PlannerOutcome.POLICY_DENIED, rounds=round_index + 1, check=check, first_valid=first_valid,
                              first_repaired=first_repaired)
            if codes <= PERMISSION_CODES:
                return finish(PlannerOutcome.PERMISSION_REQUIRED, rounds=round_index + 1, check=check,
                              first_valid=first_valid, first_repaired=first_repaired)
            if round_index == config.feedback_rounds:
                return finish(PlannerOutcome.PLAN_INVALID, rounds=round_index + 1, check=check, first_valid=first_valid,
                              first_repaired=first_repaired)
            previous = (candidate, check.visible_diagnostics(), round_index + 1)
        raise AssertionError("the planning loop ended without an outcome")

    @staticmethod
    def _room(spent: Spent, budget: TaskBudget) -> bool:
        """Another planner call must leave room for at least the final answer within the task's model calls."""
        return spent.llm_calls + 1 + budget.finalizer_calls <= budget.max_llm_calls


def round_s(value: Any) -> float:
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return 0.0


def _diagnostic(reply: ModelReply) -> str | None:
    if reply.status == "ok":
        return None
    return f"{reply.status}: {reply.error_code}"[:MAX_DIAGNOSTIC_TEXT] if reply.error_code else reply.status


def planning_id_for(run_id: str, task_id: str, profile: PlannerProfile | str, repeat: int = 0, attempt: int = 0) -> str:
    return "pl_" + canonical_hash({"run_id": run_id, "task_id": task_id, "profile": PlannerProfile(profile).value,
                                   "repeat": repeat, "attempt": attempt})[:24]


# Planning-only run directories


def build_planning_manifest(run_id: str, suite: Any, *, task_ids: Sequence[str], config: PlannerConfig,
                            model: Mapping[str, Any], generation: Mapping[str, Any], serving: Mapping[str, Any],
                            scheduler: Mapping[str, Any], evidence: str, local_artifact_root: str | Path,
                            contexts: Mapping[str, PreflightContext], llama_cpp: Mapping[str, Any] | None = None,
                            drive_record_root: str | None = None, budgets: Mapping[str, Any] | None = None) -> RunManifest:
    """A ``planning_only`` run manifest: PlanIR, planner, contracts, and policy hashes join the identity."""
    from .eval.react import code_versions, registry_identity

    ids = tuple(task_ids)
    suite.select(ids)
    return RunManifest(
        run_id=run_id, suite=suite.identity(), task_ids=ids, mode=PLANNING_ONLY_MODE, variants=("clean",), repeats=1,
        code=code_versions(), plan_ir=plan_ir_identity(config), prompt={"planner_prompt_version": config.prompt_version,
                                                                         "planner_prompt_sha256": config.prompt_sha256},
        model=dict(model), llama_cpp=dict(llama_cpp) if llama_cpp is not None else None, generation=dict(generation),
        registry=registry_identity(), task_policy={name: context.sha256 for name, context in sorted(contexts.items())},
        approval_mode="deny_all", recovery_policy="none",
        budgets=dict(budgets or {"rule": "TaskBudget.for_steps(task.max_steps)"}), serving=dict(serving),
        scheduler=dict(scheduler), sandbox=None, evidence=evidence, fixtures=suite.fixtures.identity(),
        drive_record_root=drive_record_root, local_artifact_root=str(local_artifact_root),
    )


class PlanningRun:
    """A planning-only run directory: manifest, strict run journal, and the planner-call recordings replay serves."""

    def __init__(self, run_dir: str | Path, manifest: RunManifest, *, secrets: Sequence[str] = ()) -> None:
        check_run_id(manifest.run_id)
        if manifest.mode != PLANNING_ONLY_MODE:
            raise ValueError(f"a planning run's manifest has mode {PLANNING_ONLY_MODE!r}")
        self.run_dir = Path(run_dir)
        self.manifest = open_run_manifest(self.run_dir / "manifest.json", manifest)
        self.journal = WaypointRunJournal(self.run_dir / "run.jsonl", secrets=secrets)
        self.calls_path = self.run_dir / "planner_calls.jsonl"
        self._recorder = JsonlRecorder(self.calls_path, secrets=secrets)
        self._lock = threading.Lock()
        records = self.journal.records
        if records and records[-1]["event"] == "run_finished":
            raise RuntimeError("this planning run already finished; use a new run id")
        if not records:
            self.journal.append("run_started", run_id=self.manifest.run_id, version=1, manifest_sha256=self.manifest.sha256,
                                mode=PLANNING_ONLY_MODE, units=0)
        else:
            done = sum(1 for record in records if record["event"] == "planning_finished")
            self.journal.append("run_resumed", run_id=self.manifest.run_id, manifest_sha256=self.manifest.sha256,
                                segment=self.journal.state.segments + 1, pending=0, done=done)
        self.results: list[PlanningResult] = []
        self._taken: set[str] = set()

    def finished(self) -> dict[str, dict[str, Any]]:
        """Every finished planning in this run's journal, by planning id."""
        return {record["planning_id"]: record for record in self.journal.records if record["event"] == "planning_finished"}

    def sink(self, event: str, fields: dict[str, Any]) -> None:
        self.journal.append(event, **fields)

    def record_call(self, record: dict[str, Any]) -> None:
        with self._lock:
            line = json.dumps(self._recorder.snapshot(record), ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            with self.calls_path.open("a", encoding="utf-8") as output:
                output.write(line)
                output.flush()
                os.fsync(output.fileno())

    def plan(self, planner: Planner, task: PlanningTask, *, registry: SteadyhandRegistry, context: PreflightContext,
             budget: TaskBudget, repeat: int = 0, owner: str | None = None) -> PlanningResult:
        with self._lock:
            attempt = 0
            while planning_id_for(self.manifest.run_id, task.task_id, planner.config.profile, repeat, attempt) in self._taken \
                    or planning_id_for(self.manifest.run_id, task.task_id, planner.config.profile, repeat, attempt) \
                    in self.journal.state.planning_ids:
                attempt += 1  # an abandoned attempt (a crash before planning_finished) keeps its id; this is a new one
            planning_id = planning_id_for(self.manifest.run_id, task.task_id, planner.config.profile, repeat, attempt)
            self._taken.add(planning_id)
        result = planner.plan(task, registry=registry, context=context, budget=budget, planning_id=planning_id,
                              sink=self.sink, call_sink=self.record_call, owner=owner)
        with self._lock:
            self.results.append(result)
        return result

    def finish(self) -> dict[str, Any]:
        outcomes: dict[str, int] = {}
        for result in self.results:
            outcomes[result.outcome.value] = outcomes.get(result.outcome.value, 0) + 1
        self.journal.append("run_finished", run_id=self.manifest.run_id, units=0, finished=0, outcomes=dict(sorted(outcomes.items())))
        return outcomes


class ScriptedLlamaClient:
    """CPU-gate stand-in for llama-server: serves synthetic turns in order (never model evidence).

    Each turn is ``{"content": text}``, ``{"plan": name}`` (the named synthetic plan as JSON), ``{"notes": text}``
    (a thinking block plus visible notes), ``{"truncated": text}`` (a ``CompletionTruncatedError``), or
    ``{"error": "connection"|"timeout"}``. ``calls`` keeps each request's settings (grammar presence, id_slot).
    """

    def __init__(self, turns: Sequence[Mapping[str, Any]], plans: Mapping[str, Any] | None = None) -> None:
        self.turns = list(turns)
        self.plans = dict(plans or {})
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def _next(self, settings: Mapping[str, Any]) -> dict[str, Any]:
        from toolsmith.backends import CompletionTruncatedError, LlamaCppConnectionError, LlamaCppTimeoutError

        with self._lock:
            self.calls.append({"grammar": "grammar" in settings, "id_slot": settings.get("id_slot"),
                               "max_tokens": settings.get("max_tokens")})
            if not self.turns:
                raise LlamaCppConnectionError("the scripted backend has no turns left")
            turn = self.turns.pop(0)
        timings = {"prompt_n": 120, "predicted_n": 60}
        if "truncated" in turn:
            raise CompletionTruncatedError({"content": turn["truncated"], "timings": timings, "stop": True})
        if "error" in turn:
            raise (LlamaCppTimeoutError if turn["error"] == "timeout" else LlamaCppConnectionError)("scripted backend failure")
        if "plan" in turn:
            content = json.dumps(self.plans[turn["plan"]], ensure_ascii=False)
        elif "notes" in turn:
            content = f"<think>{turn.get('hidden', 'scripted hidden reasoning')}</think>\n\n{turn['notes']}"
        else:
            content = turn["content"]
        return {"content": content, "timings": timings, "stop": True}

    def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
        return self._next(settings)

    def stream_complete(self, prompt: str, **settings: Any) -> Iterator[dict[str, Any]]:
        response = self._next(settings)
        text = response["content"]
        for start in range(0, len(text), 7):
            yield {"content": text[start:start + 7], "stop": False}
        yield {"content": "", "stop": True, "timings": response["timings"]}


def planning_summary(results: Sequence[PlanningResult]) -> dict[str, Any]:
    """First-plan validity counts only unrepaired, unfeedbacked round-0 candidates; infrastructure is excluded."""
    semantic = [result for result in results if not result.infrastructure]
    return {
        "plannings": len(results),
        "semantic": len(semantic),
        "infrastructure": len(results) - len(semantic),
        "committed": sum(1 for result in semantic if result.outcome is PlannerOutcome.COMMITTED),
        "first_plan_valid": sum(1 for result in semantic if result.first_plan_valid),
        "first_candidate_repaired": sum(1 for result in semantic if result.first_candidate_repaired),
        "outcomes": {outcome.value: sum(1 for result in results if result.outcome is outcome) for outcome in PlannerOutcome
                     if any(result.outcome is outcome for result in results)},
        "model_calls": sum(result.model_calls for result in results),
    }


def planning_records_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``planning_summary`` from a run journal's ``planning_finished`` records (resumed runs included)."""
    finished = [record for record in records if record.get("event") == "planning_finished"]
    infrastructure = {outcome.value for outcome in INFRASTRUCTURE_OUTCOMES}
    semantic = [record for record in finished if record["outcome"] not in infrastructure]
    outcomes: dict[str, int] = {}
    for record in finished:
        outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
    return {
        "plannings": len(finished),
        "semantic": len(semantic),
        "infrastructure": len(finished) - len(semantic),
        "committed": sum(1 for record in semantic if record["outcome"] == PlannerOutcome.COMMITTED.value),
        "first_plan_valid": sum(1 for record in semantic if record["first_plan_valid"]),
        "first_candidate_repaired": sum(1 for record in semantic if record["first_candidate_repaired"]),
        "outcomes": dict(sorted(outcomes.items())),
        "model_calls": sum(record["model_calls"] for record in finished),
    }


__all__ = [
    "CallKey",
    "FEEDBACK_PROMPT",
    "INFRASTRUCTURE_OUTCOMES",
    "ModelCallCapReached",
    "ModelReply",
    "NOTES_PROMPT",
    "NullLeaser",
    "PLANNER_PROMPT_VERSION",
    "PLANNING_ONLY_MODE",
    "PLAN_STYLES",
    "STYLE_ADDENDA",
    "Planner",
    "PlannerConfig",
    "PlannerModel",
    "PlannerOutcome",
    "PlannerProfile",
    "PlannerRequestError",
    "PlanningResult",
    "PlanningRun",
    "PlanningTask",
    "RuntimeLeaser",
    "SYSTEM_PROMPT",
    "ScriptedLlamaClient",
    "ToolsmithPlannerModel",
    "build_planning_manifest",
    "notes_request",
    "plan_ir_identity",
    "plan_request",
    "planning_id_for",
    "planning_records_summary",
    "planning_summary",
    "prompt_sha256",
    "request_sha256",
    "system_prompt_for",
    "task_message",
    "tool_catalog",
]
