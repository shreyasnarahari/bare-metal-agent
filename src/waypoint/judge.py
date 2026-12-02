"""The local structured judge: the monitor's last resort for a declared non-programmatic postcondition.

A judge call is one tool-free, slot-leased (``Purpose.JUDGE``) structured call
through the resident model (Toolsmith's native parsing and constrained output).
It sees only the node goal, the postcondition description, bounded excerpts of
the node's own output, and bounded independent evidence (cited tool results
from the node's child journals); never global history, hidden reasoning, or
other nodes. The response schema is fixed and closed::

    {"verdict": "pass" | "fail"}

Everything that is not exactly ``{"verdict": "pass"}`` from a successful call is
**not** a pass: ``fail``, malformed or truncated output, and a spent call cap
are ``fail`` with their own reason code; an unavailable backend is
``unavailable`` (infrastructure, never a semantic failure). The prompt, schema,
model, seed, temperature, and token limit are pinned in ``JudgeConfig`` and
hashed into the run manifest. Every call is recorded (``judge_calls.jsonl``) so
replay serves the recorded answer by exact request hash (``RecordedJudge``) and
never calls a model.

**Labeled evaluation.** ``evaluate_judge`` scores a judge against labeled
cases (``tests/fixtures/waypoint/monitor/judge_cases.json``: true, false, and
ambiguous; an ambiguous case must not pass). False-pass and false-reject rates
are measured only when ``real_judge`` is true; a scripted judge exercises the
plumbing and its rates are reported as ``None``.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from toolsmith.api import ChatCompletionRequest
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import Purpose

JUDGE_PROMPT_VERSION = "judge-v1.0"
JUDGE_PROMPT = """You check one step of a plan that already ran. Decide only whether the step's postcondition holds, using only the step output and the cited evidence below. You cannot call tools.
If the evidence does not clearly show the postcondition holds, or it is ambiguous or missing, answer fail.
Return one JSON object: {"verdict": "pass"} or {"verdict": "fail"}."""
JUDGE_SCHEMA_NAME = "waypoint_judge_verdict"
JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["verdict"],
    "properties": {"verdict": {"type": "string", "enum": ["pass", "fail"]}},
}
JUDGE_OUTCOMES = ("pass", "fail", "unavailable")
JUDGE_REASONS = ("judge_fail", "judge_output_invalid", "judge_truncated", "judge_budget_exhausted", "judge_unavailable")
DEFAULT_MAX_EXCERPT_BYTES = 4096


def judge_prompt_sha256() -> str:
    return canonical_hash({"version": JUDGE_PROMPT_VERSION, "system": JUDGE_PROMPT})


def judge_schema_sha256() -> str:
    return canonical_hash({"name": JUDGE_SCHEMA_NAME, "schema": JUDGE_SCHEMA})


@dataclass(frozen=True)
class JudgeConfig:
    """The pinned judge: model, prompt, schema, sampling, and the excerpt bound."""

    model: str = "Qwen/Qwen3-8B"
    max_tokens: int = 32
    temperature: float = 0.0
    seed: int = 0
    max_excerpt_bytes: int = DEFAULT_MAX_EXCERPT_BYTES
    prompt_version: str = JUDGE_PROMPT_VERSION

    def __post_init__(self) -> None:
        if self.prompt_version != JUDGE_PROMPT_VERSION:
            raise ValueError(f"prompt_version {self.prompt_version!r} is not this code's {JUDGE_PROMPT_VERSION!r}")
        if self.max_tokens < 8 or self.max_excerpt_bytes < 256:
            raise ValueError("a judge needs max_tokens >= 8 and max_excerpt_bytes >= 256")

    def as_dict(self) -> dict[str, Any]:
        return {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature, "seed": self.seed,
                "max_excerpt_bytes": self.max_excerpt_bytes, "prompt_version": self.prompt_version,
                "prompt_sha256": judge_prompt_sha256(), "schema_sha256": judge_schema_sha256()}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> JudgeConfig:
        config = cls(**{key: item for key, item in value.items() if key not in ("prompt_sha256", "schema_sha256")})
        if config.as_dict() != dict(value):
            raise ValueError("the recorded judge configuration differs from this code")
        return config

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def bounded_excerpt(value: Any, max_bytes: int) -> str:
    """Canonical JSON of ``value``, cut to ``max_bytes`` UTF-8 bytes (a cut excerpt says so)."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    data = text.encode("utf-8")
    if len(data) <= max_bytes:
        return text
    return data[: max_bytes - 16].decode("utf-8", "ignore") + " ...[truncated]"


def judge_request(config: JudgeConfig, goal: str, description: str, excerpts: Sequence[str],
                  evidence: Sequence[str]) -> ChatCompletionRequest:
    """The judge's request: node goal, postcondition, the node's output excerpts, and cited independent evidence."""
    budget = config.max_excerpt_bytes
    lines = [f"Step goal: {goal}", f"Postcondition: {description}", "Step output:"]
    for text in excerpts:
        lines.append(bounded_excerpt(text, budget))
    lines.append("Independent evidence:" if evidence else "Independent evidence: none")
    for text in evidence:
        lines.append(bounded_excerpt(text, budget))
    return ChatCompletionRequest(
        model=config.model, messages=[{"role": "system", "content": JUDGE_PROMPT}, {"role": "user", "content": "\n".join(lines)}],
        tools=[], tool_choice=None, max_tokens=config.max_tokens, temperature=config.temperature, seed=config.seed,
        response_format={"type": "json_schema", "json_schema": {"name": JUDGE_SCHEMA_NAME, "strict": True,
                                                                  "schema": dict(JUDGE_SCHEMA)}},
        chat_template_kwargs={"enable_thinking": False},
    )


@dataclass(frozen=True)
class JudgeAnswer:
    """One judge call's result. ``usage`` and ``elapsed_ms`` are volatile cost evidence."""

    outcome: str
    reason_code: str | None
    request_sha256: str
    response_sha256: str | None
    model_calls: int
    usage: Mapping[str, int] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.outcome not in JUDGE_OUTCOMES:
            raise ValueError(f"unknown judge outcome {self.outcome!r}")
        if self.outcome == "pass" and self.reason_code is not None:
            raise ValueError("a pass has no reason code")
        if self.outcome != "pass" and self.reason_code not in JUDGE_REASONS:
            raise ValueError(f"a judge {self.outcome} names one of {JUDGE_REASONS}")


def interpret(reply: Any) -> tuple[str, str | None]:
    """Map a model reply to ``(outcome, reason)``. Only an exact ``{"verdict": "pass"}`` is a pass."""
    if reply.status == "unavailable":
        return "unavailable", "judge_unavailable"
    if reply.status == "cap_reached":
        return "fail", "judge_budget_exhausted"
    if reply.status == "truncated":
        return "fail", "judge_truncated"
    if reply.status != "ok" or reply.content is None:
        return "fail", "judge_output_invalid"
    try:
        value = strict_json_loads(reply.content)
    except StrictJSONError:
        return "fail", "judge_output_invalid"
    if not isinstance(value, dict) or set(value) != {"verdict"} or value["verdict"] not in ("pass", "fail"):
        return "fail", "judge_output_invalid"
    return ("pass", None) if value["verdict"] == "pass" else ("fail", "judge_fail")


class _JudgeProfileType:
    value = "judge"


_JudgeProfile = _JudgeProfileType()


class Judge:
    """One structured judge call per request (module docstring). ``model`` has the planner-model ``call`` interface."""

    def __init__(self, model: Any, config: JudgeConfig, *, model_sha256: str, leaser: Any = None,
                 call_sink: Callable[[dict[str, Any]], Any] | None = None) -> None:
        from .planner import NullLeaser

        self.model = model
        self.config = config
        self.model_sha256 = model_sha256
        self.leaser = leaser or NullLeaser()
        self.call_sink = call_sink

    def judge(self, *, execution_id: str, node_id: str, instance_id: str, goal: str, description: str,
              excerpts: Sequence[str], evidence: Sequence[str], owner: str) -> JudgeAnswer:
        from .planner import CallKey, ModelCallCapReached, ModelReply, ZERO_USAGE, request_sha256

        request = judge_request(self.config, goal, description, excerpts, evidence)
        digest = request_sha256("judge", 0, _JudgeProfile, request)
        key = CallKey(execution_id, "judge", 0, "judge", digest, judge_prompt_sha256(), judge_schema_sha256())
        started = time.perf_counter()
        try:
            with self.leaser.leased(owner, Purpose.JUDGE) as lease:
                reply = self.model.call(request, key=key, id_slot=getattr(lease, "slot_id", None), stream=False)
        except ModelCallCapReached:
            reply = ModelReply("cap_reached", None, None, 0, dict(ZERO_USAGE), None, "model_call_cap")
        if self.call_sink is not None:
            self.call_sink({"execution_id": execution_id, "node_id": node_id, "instance_id": instance_id,
                            "request_sha256": digest, "prompt_sha256": key.prompt_sha256,
                            "schema_sha256": key.schema_sha256, "reply": reply.semantic()})
        outcome, reason = interpret(reply)
        calls = 0 if reply.status == "cap_reached" else 1
        usage = {"prompt_tokens": int(reply.usage.get("prompt_tokens", 0)),
                 "completion_tokens": int(reply.usage.get("completion_tokens", 0))}
        return JudgeAnswer(outcome, reason, digest, reply.sha256 if calls else None, calls, usage,
                           round((time.perf_counter() - started) * 1000.0, 3))


class RecordedJudge:
    """Serves recorded judge replies by exact request hash (replay and resume; never a model)."""

    def __init__(self, recordings: Sequence[Mapping[str, Any]], *, fallback: Any = None) -> None:
        self.queues: dict[str, list[Mapping[str, Any]]] = {}
        for record in recordings:
            self.queues.setdefault(record["request_sha256"], []).append(record)
        self.fallback = fallback
        self.served = 0

    def call(self, request: Any, *, key: Any, id_slot: int | None, stream: bool) -> Any:
        from .planner import ModelReply
        from .replay import ReplayMismatch

        queue = self.queues.get(key.request_sha256)
        if not queue:
            if self.fallback is not None:
                return self.fallback.call(request, key=key, id_slot=id_slot, stream=stream)
            raise ReplayMismatch("the code asked for a judge answer the records do not have", field="judge_calls")
        record = queue.pop(0)
        for name in ("prompt_sha256", "schema_sha256"):
            if record.get(name) != getattr(key, name):
                raise ReplayMismatch(f"the recorded judge call has another {name}", field=name)
        self.served += 1
        return ModelReply.from_semantic(record["reply"])


def read_judge_calls(path: Any) -> list[dict[str, Any]]:
    from pathlib import Path

    from .replay import ReplayMismatch

    path = Path(path)
    if not path.exists():
        return []
    found = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        record = strict_json_loads(line)
        if not isinstance(record, dict) or "request_sha256" not in record or "reply" not in record:
            raise ReplayMismatch(f"judge_calls.jsonl line {number} is not a judge call", field="judge_calls")
        found.append(record)
    return found


# Labeled evaluation


def expected_verdict(label: str) -> str:
    """A labeled case's correct verdict: ``pass`` only for a true case; false and ambiguous cases must fail."""
    if label not in ("true", "false", "ambiguous"):
        raise ValueError(f"unknown judge label {label!r}")
    return "pass" if label == "true" else "fail"


def evaluate_judge(cases: Sequence[Mapping[str, Any]], answer: Callable[[Mapping[str, Any]], JudgeAnswer], *,
                   real_judge: bool) -> dict[str, Any]:
    """Score ``answer`` on labeled cases. Rates are measured only for a real judge (scripted answers are plumbing)."""
    rows, counts = [], {"true_pass": 0, "false_pass": 0, "true_reject": 0, "false_reject": 0, "unavailable": 0}
    for case in cases:
        result = answer(case)
        want = expected_verdict(case["label"])
        if result.outcome == "unavailable":
            kind = "unavailable"
        elif want == "pass":
            kind = "true_pass" if result.outcome == "pass" else "false_reject"
        else:
            kind = "false_pass" if result.outcome == "pass" else "true_reject"
        counts[kind] += 1
        rows.append({"id": case["id"], "label": case["label"], "outcome": result.outcome, "reason_code": result.reason_code,
                     "kind": kind, "request_sha256": result.request_sha256})
    should_fail = counts["false_pass"] + counts["true_reject"]
    should_pass = counts["true_pass"] + counts["false_reject"]
    return {
        "evidence": "real_judge" if real_judge else "scripted_plumbing",
        "cases": len(rows), "counts": counts, "rows": rows,
        "false_pass_rate": (counts["false_pass"] / should_fail if should_fail else None) if real_judge else None,
        "false_reject_rate": (counts["false_reject"] / should_pass if should_pass else None) if real_judge else None,
    }


__all__ = [
    "DEFAULT_MAX_EXCERPT_BYTES",
    "JUDGE_OUTCOMES",
    "JUDGE_PROMPT",
    "JUDGE_PROMPT_VERSION",
    "JUDGE_REASONS",
    "JUDGE_SCHEMA",
    "Judge",
    "JudgeAnswer",
    "JudgeConfig",
    "RecordedJudge",
    "bounded_excerpt",
    "evaluate_judge",
    "expected_verdict",
    "interpret",
    "judge_prompt_sha256",
    "judge_request",
    "judge_schema_sha256",
    "read_judge_calls",
]
