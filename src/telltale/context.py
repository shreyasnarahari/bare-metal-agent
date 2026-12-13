"""W3C Trace Context: strict ``traceparent``/``tracestate`` validation, span contexts, ids, links, and propagation.

**traceparent.** Only version ``00`` is accepted, exactly ``00-<32 lower hex>-<16 lower hex>-<2 lower hex>``, with a
nonzero trace id, a nonzero parent id, and a known flags value (``00`` or ``01``; only the sampled bit is defined).
Upper-case hex, other versions, extra fields, and unknown flags are refused, never "repaired".

**tracestate.** At most ``MAX_TRACESTATE_MEMBERS`` comma-separated ``key=value`` members and
``MAX_TRACESTATE_BYTES`` characters, W3C keys (simple or ``tenant@system``), printable values without ``,``/``=``
and without a trailing space, and no duplicate key.

**Propagation.** Only ``traceparent`` and ``tracestate`` cross a local HTTP boundary (``PROPAGATED_HEADERS``);
nothing else is ever injected. ``W3CPropagator`` uses the OpenTelemetry API's ``TraceContextTextMapPropagator`` as the
canonical adapter when that package is importable (it is imported lazily; core installs do not need it) and the
built-in codec otherwise; both directions are validated by the strict codec, so the two paths cannot disagree
silently.

**Ids.** A new trace id is random (``secrets``). A span id is *derived*: the first 16 hex digits of
``sha256(trace_id, parent_span_id, key)``, where ``key`` is the span's structural name under its parent (for example
``execute_tool:call_2_0`` or ``attempt:1``). Within one random trace the structure decides the id, so ordinary replay
and resume reproduce exactly the span ids a journal recorded without regenerating a random trace id. Two spans with
the same parent and key would be the same span, which the recorder refuses.

**Links.** Fan-out children take the sending context as parent. Fan-in uses links (``SpanLink``), never a second
parent, so the parent relation can never form a cycle.
"""

from __future__ import annotations

import hashlib
import re
import secrets
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

TRACEPARENT_VERSION = "00"
KNOWN_FLAGS = ("00", "01")
PROPAGATED_HEADERS = ("traceparent", "tracestate")
MAX_TRACESTATE_MEMBERS = 32
MAX_TRACESTATE_BYTES = 512
ZERO_TRACE = "0" * 32
ZERO_SPAN = "0" * 16

_TRACEPARENT = re.compile(r"([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})")
_TRACE_ID = re.compile(r"[0-9a-f]{32}")
_SPAN_ID = re.compile(r"[0-9a-f]{16}")
_KEY_SIMPLE = re.compile(r"[a-z][_0-9a-z\-*/]{0,255}")
_KEY_TENANT = re.compile(r"[a-z0-9][_0-9a-z\-*/]{0,240}@[a-z][_0-9a-z\-*/]{0,13}")
_VALUE = re.compile(r"[\x20-\x2b\x2d-\x3c\x3e-\x7e]{0,255}[\x21-\x2b\x2d-\x3c\x3e-\x7e]")
_SPAN_KEY = re.compile(r"[A-Za-z0-9_.:#=@/-]{1,160}")


class ContextError(ValueError):
    """A trace context that is not strictly valid W3C (``field`` names the part)."""

    def __init__(self, message: str, *, field: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def is_trace_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_TRACE_ID.fullmatch(value)) and value != ZERO_TRACE


def is_span_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_SPAN_ID.fullmatch(value)) and value != ZERO_SPAN


def check_span_key(key: Any) -> str:
    if not isinstance(key, str) or not _SPAN_KEY.fullmatch(key):
        raise ContextError("a span key is 1-160 characters of [A-Za-z0-9_.:#=@/-]", field="key")
    return key


def parse_tracestate(value: str | None) -> tuple[tuple[str, str], ...]:
    """The validated members of a ``tracestate`` header (empty for ``None`` or an empty header)."""
    if value is None:
        return ()
    if not isinstance(value, str):
        raise ContextError("tracestate must be a string", field="tracestate")
    if len(value) > MAX_TRACESTATE_BYTES:
        raise ContextError(f"tracestate is longer than {MAX_TRACESTATE_BYTES} characters", field="tracestate")
    members: list[tuple[str, str]] = []
    for raw in value.split(","):
        item = raw.strip(" \t")
        if not item:
            continue
        key, sep, member_value = item.partition("=")
        if not sep:
            raise ContextError("a tracestate member is key=value", field="tracestate")
        if not (_KEY_SIMPLE.fullmatch(key) or _KEY_TENANT.fullmatch(key)):
            raise ContextError(f"invalid tracestate key {key!r}", field="tracestate")
        if not _VALUE.fullmatch(member_value):
            raise ContextError(f"invalid tracestate value for {key!r}", field="tracestate")
        if any(existing == key for existing, _ in members):
            raise ContextError(f"duplicate tracestate key {key!r}", field="tracestate")
        members.append((key, member_value))
    if len(members) > MAX_TRACESTATE_MEMBERS:
        raise ContextError(f"tracestate has more than {MAX_TRACESTATE_MEMBERS} members", field="tracestate")
    return tuple(members)


def format_tracestate(members: Iterable[tuple[str, str]]) -> str | None:
    items = tuple(members)
    if not items:
        return None
    text = ",".join(f"{key}={value}" for key, value in items)
    parse_tracestate(text)  # the same rules on the way out
    return text


@dataclass(frozen=True)
class SpanContext:
    """One span's identity as W3C carries it."""

    trace_id: str
    span_id: str
    trace_flags: str = "01"
    trace_state: tuple[tuple[str, str], ...] = ()
    remote: bool = False

    def __post_init__(self) -> None:
        if not is_trace_id(self.trace_id):
            raise ContextError("trace id must be 32 lower-case hex digits, not all zero", field="trace_id")
        if not is_span_id(self.span_id):
            raise ContextError("span id must be 16 lower-case hex digits, not all zero", field="span_id")
        if self.trace_flags not in KNOWN_FLAGS:
            raise ContextError(f"trace flags must be one of {KNOWN_FLAGS}", field="trace_flags")
        object.__setattr__(self, "trace_state", parse_tracestate(format_tracestate(self.trace_state)))

    @property
    def sampled(self) -> bool:
        return self.trace_flags == "01"

    def traceparent(self) -> str:
        return f"{TRACEPARENT_VERSION}-{self.trace_id}-{self.span_id}-{self.trace_flags}"

    def correlation(self) -> dict[str, str]:
        """The journal correlation block: exactly ``trace_id`` and ``span_id``."""
        return {"trace_id": self.trace_id, "span_id": self.span_id}


def parse_traceparent(value: Any) -> SpanContext:
    """A remote ``SpanContext`` from a strictly valid ``traceparent``; ``ContextError`` otherwise."""
    if not isinstance(value, str):
        raise ContextError("traceparent must be a string", field="traceparent")
    match = _TRACEPARENT.fullmatch(value)
    if match is None:
        raise ContextError("traceparent must be 00-<32 hex>-<16 hex>-<2 hex> in lower case", field="traceparent")
    version, trace_id, span_id, flags = match.groups()
    if version != TRACEPARENT_VERSION:
        raise ContextError(f"only traceparent version {TRACEPARENT_VERSION} is accepted", field="traceparent")
    if trace_id == ZERO_TRACE or span_id == ZERO_SPAN:
        raise ContextError("trace and parent ids must be nonzero", field="traceparent")
    if flags not in KNOWN_FLAGS:
        raise ContextError(f"unknown trace flags {flags!r}", field="traceparent")
    return SpanContext(trace_id, span_id, flags, remote=True)


def inject(context: SpanContext | None) -> dict[str, str]:
    """The only headers Telltale adds to an outgoing request (none without a context)."""
    if context is None:
        return {}
    headers = {"traceparent": context.traceparent()}
    state = format_tracestate(context.trace_state)
    if state is not None:
        headers["tracestate"] = state
    return headers


def extract(headers: Mapping[str, str] | None, *, strict: bool = True) -> SpanContext | None:
    """The remote context in ``headers`` (case-insensitive names), ``None`` when absent.

    ``strict`` raises ``ContextError`` on an invalid header; a server that must not fail a request passes
    ``strict=False`` and starts a new trace instead (the invalid header is ignored, never repaired).
    """
    if not headers:
        return None
    lowered = {str(name).lower(): value for name, value in headers.items()}
    parent = lowered.get("traceparent")
    if parent is None:
        return None
    try:
        context = parse_traceparent(parent)
        state = parse_tracestate(lowered.get("tracestate"))
    except ContextError:
        if strict:
            raise
        return None
    return SpanContext(context.trace_id, context.span_id, context.trace_flags, state, remote=True)


def outbound_headers(headers: Mapping[str, str] | None) -> dict[str, str] | None:
    """Validate headers a caller asks to send: only the two W3C names, both strictly valid; ``None`` stays ``None``."""
    if headers is None:
        return None
    if not isinstance(headers, Mapping):
        raise ContextError("trace headers must be a mapping", field="headers")
    unknown = sorted(set(headers) - set(PROPAGATED_HEADERS))
    if unknown:
        raise ContextError(f"only {PROPAGATED_HEADERS} may be propagated, not {unknown}", field="headers")
    if "traceparent" not in headers:
        raise ContextError("tracestate is only sent with a traceparent", field="headers")
    parse_traceparent(headers["traceparent"])
    parse_tracestate(headers.get("tracestate"))
    return {name: headers[name] for name in PROPAGATED_HEADERS if name in headers}


# Ids


def new_trace_id() -> str:
    while True:
        value = secrets.token_hex(16)
        if value != ZERO_TRACE:
            return value


def derive_span_id(trace_id: str, parent_span_id: str | None, key: str) -> str:
    """The structural span id (module docstring)."""
    if not is_trace_id(trace_id):
        raise ContextError("trace id must be 32 lower-case hex digits, not all zero", field="trace_id")
    if parent_span_id is not None and not is_span_id(parent_span_id):
        raise ContextError("parent span id must be 16 lower-case hex digits, not all zero", field="parent_span_id")
    check_span_key(key)
    material = f"{trace_id}\n{parent_span_id or '-'}\n{key}".encode()
    digest = hashlib.sha256(material).hexdigest()
    for start in range(0, 48, 16):
        candidate = digest[start:start + 16]
        if candidate != ZERO_SPAN:
            return candidate
    raise ContextError("could not derive a nonzero span id", field="span_id")  # pragma: no cover


# Links


@dataclass(frozen=True)
class SpanLink:
    """A causal link to another span (fan-in), with allowlisted attributes."""

    context: SpanContext
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"trace_id": self.context.trace_id, "span_id": self.context.span_id,
                "attributes": dict(self.attributes)}


def fan_in_links(contexts: Iterable[SpanContext | None], *, limit: int = 32) -> tuple[SpanLink, ...]:
    """Links for a fan-in: unique contexts in first-seen order, at most ``limit`` (never a second parent)."""
    seen: set[tuple[str, str]] = set()
    links: list[SpanLink] = []
    for context in contexts:
        if context is None:
            continue
        identity = (context.trace_id, context.span_id)
        if identity in seen:
            continue
        seen.add(identity)
        links.append(SpanLink(context))
        if len(links) >= limit:
            break
    return tuple(links)


# The canonical OpenTelemetry adapter (lazy)


def otel_available() -> bool:
    try:
        import opentelemetry.trace.propagation.tracecontext  # noqa: F401
    except Exception:
        return False
    return True


class W3CPropagator:
    """Inject/extract through OTel's ``TraceContextTextMapPropagator`` when importable, the built-in codec otherwise.

    Both paths are validated by the strict codec. ``engine`` says which one ran (``otel`` or ``builtin``).
    """

    def __init__(self, *, prefer_otel: bool = True) -> None:
        self._otel = None
        if prefer_otel and otel_available():
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

            self._otel = TraceContextTextMapPropagator()
        self.engine = "otel" if self._otel is not None else "builtin"

    def inject(self, context: SpanContext | None) -> dict[str, str]:
        if context is None:
            return {}
        if self._otel is None:
            return inject(context)
        from opentelemetry import trace
        from opentelemetry.trace import NonRecordingSpan, TraceFlags, TraceState
        from opentelemetry.trace import SpanContext as OtelSpanContext

        otel_context = OtelSpanContext(int(context.trace_id, 16), int(context.span_id, 16), is_remote=False,
                                       trace_flags=TraceFlags(int(context.trace_flags, 16)),
                                       trace_state=TraceState(list(context.trace_state)))
        carrier: dict[str, str] = {}
        self._otel.inject(carrier, context=trace.set_span_in_context(NonRecordingSpan(otel_context)))
        validated = outbound_headers(carrier)
        assert validated is not None
        return validated

    def extract(self, headers: Mapping[str, str] | None, *, strict: bool = True) -> SpanContext | None:
        ours = extract(headers, strict=strict)
        if self._otel is None or ours is None:
            return ours
        from opentelemetry import trace

        lowered = {str(name).lower(): value for name, value in (headers or {}).items()}
        span_context = trace.get_current_span(self._otel.extract(lowered)).get_span_context()
        if not span_context.is_valid:
            raise ContextError("the OTel propagator refused a header the strict codec accepted", field="traceparent")
        theirs = SpanContext(f"{span_context.trace_id:032x}", f"{span_context.span_id:016x}",
                             f"{int(span_context.trace_flags):02x}", tuple(span_context.trace_state.items()), remote=True)
        if theirs != ours:
            raise ContextError("the OTel propagator and the strict codec disagree", field="traceparent")
        return ours


__all__ = [
    "ContextError",
    "KNOWN_FLAGS",
    "MAX_TRACESTATE_BYTES",
    "MAX_TRACESTATE_MEMBERS",
    "PROPAGATED_HEADERS",
    "SpanContext",
    "SpanLink",
    "W3CPropagator",
    "check_span_key",
    "derive_span_id",
    "extract",
    "fan_in_links",
    "format_tracestate",
    "inject",
    "is_span_id",
    "is_trace_id",
    "new_trace_id",
    "otel_available",
    "outbound_headers",
    "parse_traceparent",
    "parse_tracestate",
]
