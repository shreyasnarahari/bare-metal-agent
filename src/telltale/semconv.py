"""The only place Telltale maps work to OpenTelemetry GenAI operation names, categories, and attribute names.

The GenAI semantic conventions are **Development** status. Telltale pins the conventions repository commit recorded in
``evaluation/locks/telltale.json`` (``semconv.genai_commit``) and uses only the names below; any other attribute is
refused when it is set, never silently passed through. A later convention change is a new ``SEMCONV_VERSION`` and a new
manifest identity, not an in-place rename.

**Operations.** ``invoke_agent``, ``invoke_workflow``, ``plan``, ``chat``, ``execute_tool``, the memory operations
(``search_memory``, ``create_memory``, ``update_memory``, ``upsert_memory``, ``delete_memory``), and Telltale's two
custom operations ``telltale.policy`` and ``telltale.guard``. Each operation has exactly one category; a ``chat`` span
with ``server`` kind (the model server's side of a request) is categorized ``server``.

**Attributes.** Standard names: ``gen_ai.operation.name``, provider, request/response model, request limits, token
usage, finish reasons, agent and tool identity, ``server.address``/``server.port``, and ``error.type``. Custom names
are ``telltale.*``: grammar, LoRA, prefix hash, cache count, configuration id, stable outcome and reason codes, and
the structural fields (step, attempt, via, verdict) that make retries and repairs visible. Values are scalars or short
homogeneous lists of scalars; strings are bounded. Ids, task ids, prompt hashes, and episode ids may appear on spans
(``source``) but never become Prometheus labels (``METRIC_LABELS`` is the closed label set for later parts).

**Content.** ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` defaults to ``NO_CONTENT`` and an invalid value falls
back to it. Whatever it says, Telltale never places prompt, completion, tool-argument, tool-result, or memory text on
an ordinary span: the content attribute names (``CONTENT_ATTRIBUTES``) are refused outright. ``TELLTALE_CAPTURE_CONTENT``
is an explicit, default-off switch (``0``); asking for content (``1``) needs a declared Bulkhead-controlled local store,
which part 1 does not provide, so it is refused with ``unsupported:content_store_not_declared``.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

SEMCONV_VERSION = 1
GENAI_SEMCONV_COMMIT = "203e363943bd35b0f1d32cc9ba8bc17bb64b181d"
SEMCONV_STABILITY = "development"

# Operation -> category. ``chat`` with server kind is the one exception (category "server").
OPERATIONS: dict[str, str] = {
    "invoke_agent": "agent",
    "invoke_workflow": "workflow",
    "plan": "planning",
    "chat": "model",
    "execute_tool": "tool",
    "search_memory": "memory",
    "create_memory": "memory",
    "update_memory": "memory",
    "upsert_memory": "memory",
    "delete_memory": "memory",
    "telltale.policy": "policy",
    "telltale.guard": "guard",
}
CATEGORIES = ("agent", "workflow", "planning", "model", "server", "tool", "memory", "policy", "guard")
SPAN_KINDS = ("internal", "client", "server", "producer", "consumer")
SPAN_STATUSES = ("unset", "ok", "error")
CUSTOM_OPERATIONS = ("telltale.policy", "telltale.guard")

# Tidemark memory_operation.operation -> GenAI memory operation name.
MEMORY_OPERATIONS = {"write": "create_memory", "supersede": "update_memory", "forget": "delete_memory",
                     "search": "search_memory", "upsert": "upsert_memory"}

MAX_STRING = 256
MAX_ARRAY = 16
MAX_ATTRIBUTES = 48
MAX_EVENTS = 32
MAX_LINKS = 32
MAX_EVENT_ATTRIBUTES = 8

# name -> value type: "str", "int", "float", "bool", "str[]", "int[]"
STANDARD_ATTRIBUTES: dict[str, str] = {
    "gen_ai.operation.name": "str",
    "gen_ai.provider.name": "str",
    "gen_ai.request.model": "str",
    "gen_ai.response.model": "str",
    "gen_ai.request.max_tokens": "int",
    "gen_ai.request.temperature": "float",
    "gen_ai.request.seed": "int",
    "gen_ai.usage.input_tokens": "int",
    "gen_ai.usage.output_tokens": "int",
    "gen_ai.response.finish_reasons": "str[]",
    "gen_ai.agent.name": "str",
    "gen_ai.agent.id": "str",
    "gen_ai.tool.name": "str",
    "gen_ai.tool.call.id": "str",
    "gen_ai.tool.type": "str",
    "server.address": "str",
    "server.port": "int",
    "error.type": "str",
}
CUSTOM_ATTRIBUTES: dict[str, str] = {
    # The brief's custom names.
    "telltale.grammar": "str",
    "telltale.lora": "str",
    "telltale.prefix_hash": "str",
    "telltale.cache_n": "int",
    "telltale.config_id": "str",
    "telltale.outcome": "str",
    "telltale.reason_code": "str",
    # Structure that makes retries, repairs, and decisions visible (codes and counts only).
    "telltale.step": "int",
    "telltale.attempt": "int",
    "telltale.attempt_outcome": "str",
    "telltale.via": "str",
    "telltale.purpose": "str",
    "telltale.repair_attempts": "int",
    "telltale.verdict": "str",
    "telltale.rule_id": "str",
    "telltale.measurement_path": "str",
    "telltale.client_ttft_ms": "float",
    "telltale.slot_id": "int",
    "telltale.engine": "str",
    "telltale.handler_called": "bool",
    "telltale.episode_status": "str",
    "telltale.message_kind": "str",
    "telltale.mailbox_lane": "str",
    "telltale.interval_source": "str",
    "telltale.resumed": "bool",
    "telltale.stream": "bool",
}
ATTRIBUTES: dict[str, str] = {**STANDARD_ATTRIBUTES, **CUSTOM_ATTRIBUTES}
# Attributes whose values are measurements: never compared in replay.
VOLATILE_ATTRIBUTES = frozenset({"telltale.client_ttft_ms", "telltale.resumed"})
# Content-bearing GenAI names: refused on every span, whatever the capture setting says.
CONTENT_ATTRIBUTES = frozenset({
    "gen_ai.input.messages", "gen_ai.output.messages", "gen_ai.system_instructions", "gen_ai.prompt",
    "gen_ai.completion", "gen_ai.tool.call.arguments", "gen_ai.tool.call.result", "gen_ai.tool.definitions",
})
RESOURCE_ATTRIBUTES: dict[str, str] = {
    "service.name": "str",
    "service.version": "str",
    "telltale.component": "str",
    "telltale.evidence": "str",
}
EVENTS: dict[str, frozenset[str]] = {
    "telltale.retry": frozenset({"telltale.attempt", "telltale.via", "error.type"}),
    "telltale.repair": frozenset({"telltale.attempt", "error.type"}),
    "telltale.fault_injected": frozenset({"gen_ai.tool.name", "error.type", "telltale.attempt"}),
    "telltale.stream_cancelled": frozenset({"telltale.attempt"}),
    "telltale.decision": frozenset({"telltale.verdict", "telltale.rule_id", "telltale.reason_code"}),
    "telltale.mailbox": frozenset({"telltale.message_kind", "telltale.mailbox_lane"}),
}
# Prometheus labels later parts may use: closed, low-cardinality, never ids or hashes.
METRIC_LABELS = frozenset({"category", "operation", "status", "engine", "profile", "phase", "gpu"})

CONTENT_CAPTURE_DEFAULT = "NO_CONTENT"
CONTENT_CAPTURE_VALUES = ("NO_CONTENT", "SPAN_ONLY", "EVENT_ONLY", "SPAN_AND_EVENT")
OTEL_CONTENT_VARIABLE = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT"
TELLTALE_CONTENT_VARIABLE = "TELLTALE_CAPTURE_CONTENT"

_CODE = re.compile(r"[a-z][a-z0-9_]*(:[a-z0-9_][a-z0-9_.+\-/]*){0,4}")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


class SemconvError(ValueError):
    """A name or value outside the pinned mapping; ``field`` names it."""

    def __init__(self, message: str, *, field: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def category_for(operation: str, kind: str = "internal") -> str:
    """The one category an operation (and, for ``chat``, its kind) belongs to."""
    if operation not in OPERATIONS:
        raise SemconvError(f"unknown operation {operation!r}", field="operation")
    if kind not in SPAN_KINDS:
        raise SemconvError(f"unknown span kind {kind!r}", field="span_kind")
    if operation == "chat" and kind == "server":
        return "server"
    return OPERATIONS[operation]


def is_code(value: Any) -> bool:
    """A stable, value-free reason or outcome code (``outcome[:detail...]``)."""
    return isinstance(value, str) and len(value) <= 96 and bool(_CODE.fullmatch(value))


def _scalar(value: Any, kind: str, field: str) -> Any:
    if kind == "str":
        if not isinstance(value, str):
            raise SemconvError("must be a string", field=field)
        if len(value) > MAX_STRING or _CONTROL.search(value):
            raise SemconvError(f"must be at most {MAX_STRING} printable characters", field=field)
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise SemconvError("must be a non-negative integer", field=field)
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise SemconvError("must be a finite non-negative number", field=field)
        return round(float(value), 3)
    if kind == "bool":
        if not isinstance(value, bool):
            raise SemconvError("must be a boolean", field=field)
        return value
    raise SemconvError(f"unknown value type {kind!r}", field=field)


def check_value(name: str, value: Any, table: Mapping[str, str] = ATTRIBUTES) -> Any:
    """The normalized value of one allowlisted attribute, or ``SemconvError`` naming it."""
    if name in CONTENT_ATTRIBUTES:
        raise SemconvError("content attributes are never recorded on a span (NO_CONTENT)", field=name)
    kind = table.get(name)
    if kind is None:
        raise SemconvError("attribute is not in the pinned allowlist", field=name)
    if kind.endswith("[]"):
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)) or len(value) > MAX_ARRAY:
            raise SemconvError(f"must be a list of at most {MAX_ARRAY} values", field=name)
        return [_scalar(item, kind[:-2], name) for item in value]
    return _scalar(value, kind, name)


def check_attributes(values: Mapping[str, Any], table: Mapping[str, str] = ATTRIBUTES) -> dict[str, Any]:
    if not isinstance(values, Mapping):
        raise SemconvError("attributes must be an object", field="attributes")
    if len(values) > MAX_ATTRIBUTES:
        raise SemconvError(f"at most {MAX_ATTRIBUTES} attributes", field="attributes")
    return {str(name): check_value(str(name), value, table) for name, value in sorted(values.items())}


def check_event(name: str, attributes: Mapping[str, Any]) -> dict[str, Any]:
    allowed = EVENTS.get(name)
    if allowed is None:
        raise SemconvError(f"unknown event {name!r}", field="events")
    unknown = set(attributes) - allowed
    if unknown:
        raise SemconvError(f"event {name} does not take {sorted(unknown)}", field="events")
    return check_attributes(attributes)


def content_capture_mode(environ: Mapping[str, str]) -> dict[str, Any]:
    """The effective content setting: always ``NO_CONTENT`` on spans (module docstring).

    ``requested`` is what ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT`` asked for (an invalid value falls back to
    ``NO_CONTENT``). A ``TELLTALE_CAPTURE_CONTENT`` other than ``0`` is refused in part 1.
    """
    raw = environ.get(OTEL_CONTENT_VARIABLE, CONTENT_CAPTURE_DEFAULT)
    requested = raw.strip().upper() if isinstance(raw, str) else CONTENT_CAPTURE_DEFAULT
    fallback = requested not in CONTENT_CAPTURE_VALUES
    if fallback:
        requested = CONTENT_CAPTURE_DEFAULT
    switch = environ.get(TELLTALE_CONTENT_VARIABLE, "0")
    if switch != "0":
        raise SemconvError("unsupported:content_store_not_declared: content capture needs a declared "
                           "Bulkhead-controlled local store, which part 1 does not provide",
                           field=TELLTALE_CONTENT_VARIABLE)
    return {"effective": CONTENT_CAPTURE_DEFAULT, "requested": requested, "invalid_fell_back": fallback,
            "telltale_capture_content": "0", "spans_carry_content": False}


def identity() -> dict[str, Any]:
    """What a manifest pins about this mapping (any change is a new identity)."""
    return {"semconv_version": SEMCONV_VERSION, "genai_commit": GENAI_SEMCONV_COMMIT, "stability": SEMCONV_STABILITY,
            "operations": dict(OPERATIONS), "attributes": dict(sorted(ATTRIBUTES.items())),
            "events": {name: sorted(keys) for name, keys in sorted(EVENTS.items())},
            "content_default": CONTENT_CAPTURE_DEFAULT}


__all__ = [
    "ATTRIBUTES",
    "CATEGORIES",
    "CONTENT_ATTRIBUTES",
    "CONTENT_CAPTURE_DEFAULT",
    "CUSTOM_ATTRIBUTES",
    "EVENTS",
    "GENAI_SEMCONV_COMMIT",
    "MEMORY_OPERATIONS",
    "METRIC_LABELS",
    "OPERATIONS",
    "RESOURCE_ATTRIBUTES",
    "SEMCONV_VERSION",
    "SPAN_KINDS",
    "SPAN_STATUSES",
    "STANDARD_ATTRIBUTES",
    "SemconvError",
    "VOLATILE_ATTRIBUTES",
    "category_for",
    "check_attributes",
    "check_event",
    "check_value",
    "content_capture_mode",
    "identity",
    "is_code",
]
