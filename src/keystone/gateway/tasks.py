from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any, AsyncIterator, Mapping

from ..service.store import TERMINAL_STATES, TaskStore
from ..types import KeystoneError, SHA256
from .tenants import Tenant

REQUEST_FIELDS = frozenset(
    {
        "model",
        "messages",
        "max_tokens",
        "temperature",
        "top_p",
        "stream",
        "adapter",
        "allowed_tools",
        "max_steps",
        "max_tool_calls",
    }
)


class RequestValidationError(KeystoneError):
    pass


@dataclass(frozen=True)
class ParsedTask:
    public_request: Mapping[str, Any]
    internal_request: Mapping[str, Any]


def parse_task_request(tenant: Tenant, body: Any) -> ParsedTask:
    if not isinstance(body, dict) or not set(body) <= REQUEST_FIELDS or not {"model", "messages"} <= set(body):
        raise RequestValidationError("unknown, unsupported, or missing OpenAI task fields", code="unsupported_request_field")
    if body["model"] not in tenant.models or body["model"] != "keystone-itops":
        raise RequestValidationError("model alias is not available to this tenant", code="model_not_allowed")
    messages = body["messages"]
    if not isinstance(messages, list) or not 1 <= len(messages) <= 64:
        raise RequestValidationError("messages must contain 1..64 rows", code="invalid_messages")
    normalized_messages: list[dict[str, str]] = []
    total = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise RequestValidationError("message rows contain exactly role and content", pointer=f"/messages/{index}", code="invalid_messages")
        if message["role"] not in ("system", "user", "assistant") or not isinstance(message["content"], str):
            raise RequestValidationError("message role or content is invalid", pointer=f"/messages/{index}", code="invalid_messages")
        total += len(message["content"].encode("utf-8"))
        if total > 256 * 1024 or not message["content"]:
            raise RequestValidationError("message byte ceiling exceeded", pointer=f"/messages/{index}", code="request_too_large")
        normalized_messages.append({"role": message["role"], "content": message["content"]})
    if body.get("stream", False) is not False:
        raise RequestValidationError("stream=true is unsupported; use the task event URL", code="unsupported_stream")
    for name, lower, upper in (("temperature", 0.0, 2.0), ("top_p", 0.0, 1.0)):
        value = body.get(name, 1.0 if name == "top_p" else 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lower <= value <= upper:
            raise RequestValidationError("sampling value is outside its bounds", pointer=f"/{name}", code="invalid_sampling")
    adapter = body.get("adapter")
    if adapter is not None and adapter not in tenant.adapters:
        raise RequestValidationError("adapter alias is not available to this tenant", code="adapter_not_allowed")
    ceilings: dict[str, int] = {}
    for name in ("max_tokens", "max_steps", "max_tool_calls"):
        value = body.get(name, tenant.ceilings[name])
        if type(value) is not int or not 1 <= value <= tenant.ceilings[name]:
            raise RequestValidationError("request exceeds the tenant task ceiling", pointer=f"/{name}", code="task_ceiling_exceeded")
        ceilings[name] = value
    policy = tenant.narrow_tools(body.get("allowed_tools"))
    public = dict(body)
    public["messages"] = normalized_messages
    public.update(ceilings)
    public["stream"] = False
    internal = {
        "request": public,
        "policy": policy.as_dict(),
        "namespaces": {name: tenant.namespace(name) for name in ("memory", "kb", "tickets", "traces")},
        "evidence_class": "live_unscored",
    }
    return ParsedTask(public, internal)


def parse_approval(body: Any) -> tuple[str, str]:
    if not isinstance(body, dict) or set(body) != {"decision", "request_hash"}:
        raise RequestValidationError("approval requires exactly decision and request_hash", code="invalid_approval")
    if body["decision"] not in ("approve", "deny") or not isinstance(body["request_hash"], str) or not SHA256.fullmatch(body["request_hash"]):
        raise RequestValidationError("approval decision or request hash is invalid", code="invalid_approval")
    return body["decision"], body["request_hash"]


def format_sse(event: Mapping[str, Any]) -> str:
    payload = json.dumps(event["data"], ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
    return f"id: {event['event_id']}\nevent: {event['kind']}\ndata: {payload}\n\n"


async def event_stream(
    store: TaskStore,
    tenant_id: str,
    task_id: str,
    *,
    after: int = 0,
    heartbeat_seconds: float = 15.0,
    max_frames: int = 200,
    max_seconds: float = 30.0,
) -> AsyncIterator[str]:
    if not 1 <= max_frames <= 200 or not 0.1 <= heartbeat_seconds <= 60 or not 0.1 <= max_seconds <= 300:
        raise ValueError("invalid SSE bounds")
    cursor = after
    frames = 0
    loop = asyncio.get_running_loop()
    deadline = loop.time() + max_seconds
    heartbeat_at = loop.time() + heartbeat_seconds
    while frames < max_frames:
        events = store.events(tenant_id, task_id, after=cursor, limit=min(100, max_frames - frames))
        for event in events:
            cursor = event["event_id"]
            frames += 1
            yield format_sse(event)
        task = store.get_task(tenant_id, task_id)
        if task is None or task["state"] in TERMINAL_STATES:
            return
        now = loop.time()
        if now >= deadline:
            return
        if now >= heartbeat_at:
            yield ": heartbeat\n\n"
            heartbeat_at = now + heartbeat_seconds
        try:
            await asyncio.sleep(max(0.01, min(0.25, heartbeat_at - now, deadline - now)))
        except asyncio.CancelledError:
            return


__all__ = ["ParsedTask", "REQUEST_FIELDS", "RequestValidationError", "event_stream", "format_sse", "parse_approval", "parse_task_request"]
