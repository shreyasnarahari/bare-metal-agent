"""Strict journal projection. Only whitelisted model-facing fields can reach a row."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.grammar import resolve_tool_choice
from toolsmith.json_utils import strict_json_loads
from toolsmith.parsing import Qwen3ToolCallParser
from toolsmith.registry import Tool
from toolsmith.validation import ToolCallValidator
from waypoint.tasks import find_secrets

from .masks import build_labels
from .rendering import RenderError, digest

PROFILE = "strict_verified"
RULES = {"sample": 1, "normalizer": 1, "placeholder": 1, "reject": 1, "profile": PROFILE}
VOLATILE = re.compile(
    r"(?P<path>(?<![\w:/])(?:[A-Za-z]:[\\/]|/)(?:[\w.~-]+[\\/])*[\w~-][\w.~-]*)"
    r"|(?P<timestamp>\b\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d))"
    r"|(?P<host>\b(?:host(?:name)?|pid)\b[\"']?\s*[:= ]\s*[\"']?[\w.-]+)", re.I)
PRIVATE = re.compile(r"""(?ix)(?:authorization|api[_-]?key|password|passwd|secret|access_token|private_memory|
                     raw_output|reasoning_content|token|environ(?:ment)?)["']?\s*[:=]|</?think\b|<\|im_(?:start|end)\|>
                     |\b(?:HF_TOKEN|LOCAL_KEY)\b|\[REDACTED\]""")


class Rejected(ValueError):
    def __init__(self, code, field, seq=None, **counts):
        self.code, self.field, self.seq, self.counts = code, field, seq, counts
        super().__init__(f"{code} ({field})")

    def record(self, episode_id):
        return {"episode_id": episode_id, "reject_code": self.code, "field": self.field, "seq": self.seq,
                "reject_version": RULES["reject"], **self.counts}


def check(ok, code, field, seq=None):
    if not ok:
        raise Rejected(code, field, seq)


def screen(text: str, field="content", seq=None):
    check(isinstance(text, str), "broken_message_chain", field, seq)
    check(not find_secrets(text) and not PRIVATE.search(text), "secret_like_content", field, seq)


def placeholder(text: str) -> str:
    """Content-addressed assignments are independent of corpus order and worker count."""
    def replace(match):
        value, kind = match.group(), match.lastgroup
        if kind == "host":
            value = re.search(r"[\w.-]+$", value).group()
            kind = "pid" if match.group().lower().startswith("pid") else "host"
        prefix = match.group()[:-len(value)]
        return prefix + f"<{kind.upper()}_{digest(value)[:16]}>"
    return VOLATILE.sub(replace, text)


def compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def clean_values(value, seq):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            screen(key, "key", seq)
            check(placeholder(key) == key, "secret_like_content", "key", seq)
            if key.lower() in ("pid", "host", "hostname") and isinstance(item, (int, str)):
                result[key] = f"<{key.upper()}_{digest(str(item))[:16]}>"
            else:
                result[key] = clean_values(item, seq)
        return result
    if isinstance(value, list):
        return [clean_values(item, seq) for item in value]
    if isinstance(value, str):
        screen(value, "arguments", seq)
        return placeholder(value)
    return value


def assistant(event, tools):
    seq, message = event["seq"], event["assistant_message"]
    check(type(event["repair_attempts"]) is int and event["repair_attempts"] == 0, "repair_attempt", "repair_attempts", seq)
    check(event["error_code"] is None and isinstance(message, dict) and message.get("role") == "assistant",
          "model_output_invalid", "assistant_message", seq)
    content = message.get("content")
    calls = message.get("tool_calls", [])
    check(isinstance(calls, list) and event["kind"] == ("tool_calls" if calls else "text")
          and (content is None or isinstance(content, str)) and (calls or (content or "").strip()),
          "model_output_invalid", "kind", seq)
    screen(content or "", seq=seq)
    check(not re.search(r"</?tool_call\b", content or ""), "model_output_invalid", "content", seq)
    projected = {"role": "assistant", "content": placeholder(content) if content else content}
    normalized = []
    try:
        for call in calls:
            function = call["function"]
            name, arguments = function["name"], strict_json_loads(function["arguments"])
            if call["type"] != "function" or not isinstance(arguments, dict):
                raise ValueError()
            screen(compact(arguments), "arguments", seq)
            screen(call["id"], "tool_call_id", seq)
            check(bool(re.fullmatch(r"[\w.-]{1,128}", call["id"])), "broken_message_chain", "tool_call_id", seq)
            normalized.append({"id": call["id"], "type": "function",
                               "function": {"name": name, "arguments": compact(clean_values(arguments, seq))}})
        schemas = [Tool.from_openai(tool) for tool in tools]
        validator = ToolCallValidator(schemas, resolve_tool_choice(schemas, event["tool_choice"]))
        for batch in (calls, normalized):
            native = "\n".join("<tool_call>\n" + compact({"name": call["function"]["name"],
                                 "arguments": strict_json_loads(call["function"]["arguments"])}) + "\n</tool_call>"
                               for call in batch)
            parsed = Qwen3ToolCallParser(expect_thinking=False).parse(native or content)
            if len(parsed.tool_calls) != len(batch) or parsed.reasoning_content:
                raise ValueError()
            validator.validate(parsed)
    except Rejected:
        raise
    except (KeyError, TypeError, ValueError, AttributeError):
        raise Rejected("tool_schema_invalid", "tool_calls", seq) from None
    if normalized:
        projected["tool_calls"] = normalized
    return projected


def project(records, tools, observations):
    initial = records[0]["messages"]
    check([m["role"] for m in initial] in (["system", "user"], ["user"]), "broken_message_chain", "messages", 0)
    messages, ranges = [], []
    screen(compact(tools), "tools", 0)
    for message in initial:
        screen(message["content"], seq=0)
        messages.append({"role": message["role"], "content": placeholder(message["content"])})
        ranges.append([0, 1])
    seen, pending, step, final = set(), [], 0, False
    for seq, event in enumerate(records):
        check(event["seq"] == seq and event["episode_id"] == records[0]["episode_id"], "broken_message_chain", "seq", seq)
        if event["event"] == "model_turn":
            check(not pending and not final and event["step"] == step, "broken_message_chain", "step", seq)
            projected = assistant(event, tools)
            pending = list(event["assistant_message"].get("tool_calls", []))
            for call in pending:
                check(call["id"] not in seen, "broken_message_chain", "tool_call_id", seq)
                seen.add(call["id"])
            final = not pending
            messages.append(projected)
            ranges.append([seq, seq + 1])
            step += 1
        elif event["event"] == "tool_result":
            check(pending and event["step"] == step - 1, "broken_message_chain", "step", seq)
            call = pending.pop(0)
            for key, expected in (("tool_call_id", call["id"]), ("tool", call["function"]["name"]),
                                  ("arguments", call["function"]["arguments"]),
                                  ("arguments_sha256", canonical_hash(strict_json_loads(call["function"]["arguments"])))):
                check(event[key] == expected, "broken_message_chain", key, seq)
            screen(event["content"], seq=seq)
            content = observations.get(call["id"])
            check(content is not None, "unavailable:shaped_observation", "content", seq)
            screen(content, seq=seq)
            payload = strict_json_loads(content)
            clean = clean_values(payload, seq)
            sanitized = content if clean == payload else json.dumps(clean, ensure_ascii=False, sort_keys=True)
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": sanitized})
            shaped = records[seq + 1]["event"] == "observation_shaped"
            ranges.append([seq, seq + 1 + int(shaped)])
        elif event["event"] in ("observation", "recovery", "guard_tripped", "policy_attempt", "injected_fault"):
            raise Rejected("model_output_invalid", "event", seq)
        elif event["event"].startswith("memory_") or event["event"] == "compaction":
            raise Rejected("secret_like_content", "context", seq)
    check(not pending and step and records[-1]["event"] == "episode_finished" and
          (final or records[-1]["status"] == "escalated"), "broken_message_chain", "episode_finished", len(records)-1)
    return messages, ranges


@dataclass(frozen=True)
class Conversation:
    source_episode: str
    provenance: str
    messages: list[dict]
    tools: list[dict]
    source_event_ranges: list[list[int]]
    verdict_ref: str
    source_sha256: str
    policy_check: str
    family: str
    evidence_class: str


@dataclass(frozen=True)
class CanonicalSample(Conversation):
    sample_id: str
    normalization_sha256: str
    source_template_sha256: str
    training_template_sha256: str
    input_ids: list[int]
    labels: list[int]
    token_count: int
    mask_count: int
    prompt_sha256: str
    sample_version: int = 1
    privacy_flags: tuple[str, ...] = ("screened", "placeholder_v1")
    reject_code: None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize(conversation, tokenizer, identity, *, limit=8192):
    if not 0 < limit <= 8192:
        raise ValueError("training limit must be in 1..8192")
    try:
        result = build_labels(tokenizer, identity, conversation.messages, conversation.tools)
    except RenderError as exc:
        raise Rejected(exc.code, exc.field) from None
    count = len(result.input_ids)
    if count > limit:
        raise Rejected("over_context", "token_count", actual=count, limit=limit)
    normalization = canonical_hash([conversation.messages, conversation.tools])
    sample_id = canonical_hash([normalization, identity.record(), RULES, result.prompt_sha256])
    return CanonicalSample(**asdict(conversation), sample_id=sample_id, normalization_sha256=normalization,
                           source_template_sha256=identity.source_template_sha256,
                           training_template_sha256=identity.training_template_sha256, input_ids=result.input_ids,
                           labels=result.labels, token_count=count, mask_count=result.evidence()["mask_count"],
                           prompt_sha256=result.prompt_sha256)
