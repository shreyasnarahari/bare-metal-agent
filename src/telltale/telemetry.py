"""The ``Telemetry`` protocol and its implementations: ``NoopTelemetry``, ``OtelTelemetry`` (live), and the shared span model.

Every integration takes an optional tracing object that defaults to ``None``; ``None`` or a ``NoopTelemetry`` leaves
the legacy code path exactly as it was. A recording implementation provides:

- ``start_span(operation, key=..., parent=..., kind=..., attributes=..., links=...)``: a ``Span`` whose id is derived
  from its trace, parent, and structural key (``context.derive_span_id``). ``parent`` is ``CURRENT`` (the active span
  in this thread or task, if any), ``None`` (a new root), or an explicit ``SpanContext`` (a remote or cross-thread
  parent). A span without an explicit key gets ``<operation>#<n>``, numbered per parent, which is deterministic only
  for sequential work under one parent; concurrent work always passes a structural key.
- ``use(context)``: make a context active for the block. Activity is a ``contextvars`` variable per telemetry
  instance, so worker threads and actor tasks start with *no* active span and receive their parent explicitly.
- ``inject(context)``: the W3C headers for an outgoing local request (``traceparent``/``tracestate`` only).

A ``Span`` validates every attribute against ``semconv`` when it is set; names outside the allowlist and content
attributes raise. Beyond the per-span bounds, extra attributes, events, and links are counted in ``dropped`` instead.
Ending a span builds a closed ``SpanRecord`` and hands it to the recorder; ending twice is ignored.

Durations come from one monotonic clock (``MonotonicClock`` live, ``ManualClock`` in CPU controls, where a fake tool
advances time by exactly its declared interval). Sampling is fixed at 100%: errors are never sampled away.
"""

from __future__ import annotations

import contextvars
import os
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from . import semconv
from .context import SpanContext, SpanLink, W3CPropagator, check_span_key, derive_span_id, new_trace_id
from .types import SPAN_SCHEMA_VERSION, ZERO_SHA256, EvidenceClass

CURRENT: Any = object()  # start_span(parent=CURRENT): the active span, or a new root when none is active
_PROCESS_TOKEN = secrets.token_hex(4)


class Clock(Protocol):
    quality: str
    process: str

    def wall_ns(self) -> int: ...

    def monotonic_ns(self) -> int: ...


class MonotonicClock:
    """The real clocks of this process (``time.time_ns``/``time.monotonic_ns``)."""

    quality = "monotonic"

    def __init__(self) -> None:
        self.process = f"pid{os.getpid()}-{_PROCESS_TOKEN}"

    def wall_ns(self) -> int:
        return time.time_ns()

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()


class ManualClock:
    """A thread-safe manual clock for CPU controls: time moves only when ``advance`` is called."""

    quality = "manual"

    def __init__(self, *, wall_ns: int = 1_765_000_000_000_000_000, monotonic_ns: int = 1_000_000_000) -> None:
        self._wall = wall_ns
        self._mono = monotonic_ns
        self._lock = threading.Lock()
        self.process = f"manual-{secrets.token_hex(4)}"

    def advance(self, milliseconds: float) -> None:
        if milliseconds < 0:
            raise ValueError("a manual clock never goes back")
        step = int(round(milliseconds * 1_000_000))
        with self._lock:
            self._wall += step
            self._mono += step

    def wall_ns(self) -> int:
        with self._lock:
            return self._wall

    def monotonic_ns(self) -> int:
        with self._lock:
            return self._mono


@dataclass(frozen=True)
class ActiveSpan:
    """What ``use`` makes active: the context plus the operation and key (integrations nest by operation)."""

    context: SpanContext
    operation: str
    key: str


class Span:
    """One recording span (module docstring). Thread-safe for attribute and event updates."""

    def __init__(self, telemetry: _RecordingTelemetry, *, operation: str, kind: str, key: str,
                 context: SpanContext, parent_span_id: str | None, component: str,
                 source: Mapping[str, Any], resource: Mapping[str, Any], resumed: bool) -> None:
        self.telemetry = telemetry
        self.operation = operation
        self.kind = kind
        self.key = key
        self.context = context
        self.parent_span_id = parent_span_id
        self.category = semconv.category_for(operation, kind)
        self.component = component
        self.source = dict(source)
        self.resource = dict(resource)
        self.resumed = resumed
        clock = telemetry.clock
        self.start_wall_ns = clock.wall_ns()
        self.start_mono_ns = clock.monotonic_ns()
        self.attributes: dict[str, Any] = {"gen_ai.operation.name": operation}
        if resumed:
            self.attributes["telltale.resumed"] = True
        self.events: list[dict[str, Any]] = []
        self.links: list[dict[str, Any]] = []
        self.dropped = {"attributes": 0, "events": 0, "links": 0}
        self.status = "unset"
        self.error_type: str | None = None
        self.ended = False
        self._lock = threading.Lock()

    @property
    def active(self) -> ActiveSpan:
        return ActiveSpan(self.context, self.operation, self.key)

    def set_attribute(self, name: str, value: Any) -> None:
        if value is None:
            return
        normalized = semconv.check_value(name, value)
        if name == "gen_ai.operation.name" and normalized != self.operation:
            raise semconv.SemconvError("gen_ai.operation.name is the span's operation", field=name)
        with self._lock:
            if name not in self.attributes and len(self.attributes) >= semconv.MAX_ATTRIBUTES:
                self.dropped["attributes"] += 1
                return
            self.attributes[name] = normalized

    def set_attributes(self, values: Mapping[str, Any]) -> None:
        for name, value in values.items():
            self.set_attribute(name, value)

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        clean = semconv.check_event(name, {key: value for key, value in (attributes or {}).items() if value is not None})
        with self._lock:
            if len(self.events) >= semconv.MAX_EVENTS:
                self.dropped["events"] += 1
                return
            self.events.append({"name": name, "time_ns": self.telemetry.clock.wall_ns(), "attributes": clean})

    def add_link(self, link: SpanLink | SpanContext) -> None:
        link = link if isinstance(link, SpanLink) else SpanLink(link)
        clean = semconv.check_attributes(link.attributes)
        with self._lock:
            if len(self.links) >= semconv.MAX_LINKS:
                self.dropped["links"] += 1
                return
            self.links.append({"trace_id": link.context.trace_id, "span_id": link.context.span_id,
                               "attributes": clean})

    def ok(self) -> None:
        if self.status != "error":
            self.status = "ok"

    def error(self, error_type: str) -> None:
        if not semconv.is_code(error_type):
            raise semconv.SemconvError("error_type is a stable lower-case code", field="error_type")
        self.status = "error"
        self.error_type = error_type
        self.set_attribute("error.type", error_type)

    def set_start(self, wall_ns: int, monotonic_ns: int) -> None:
        """Place the start at an earlier instant of the same clock (a span covering an interval already measured)."""
        self.start_wall_ns, self.start_mono_ns = int(wall_ns), int(monotonic_ns)

    def end(self, *, at: tuple[int, int] | None = None) -> dict[str, Any] | None:
        """End the span now (or at ``at`` = ``(wall_ns, monotonic_ns)`` of the same clock) and record it."""
        with self._lock:
            if self.ended:
                return None
            self.ended = True
        clock = self.telemetry.clock
        end_wall, end_mono = at if at is not None else (clock.wall_ns(), clock.monotonic_ns())
        record = {
            "schema_version": SPAN_SCHEMA_VERSION,
            "trace_id": self.context.trace_id,
            "span_id": self.context.span_id,
            "parent_span_id": self.parent_span_id,
            "operation": self.operation,
            "category": self.category,
            "span_kind": self.kind,
            "status": self.status,
            "error_type": self.error_type,
            "start_wall_ns": self.start_wall_ns,
            "end_wall_ns": max(end_wall, self.start_wall_ns),
            "duration_ns": max(end_mono, self.start_mono_ns) - self.start_mono_ns,
            "monotonic_process": clock.process,
            "monotonic_start_ns": self.start_mono_ns,
            "monotonic_end_ns": max(end_mono, self.start_mono_ns),
            "attributes": dict(sorted(self.attributes.items())),
            "links": list(self.links),
            "events": list(self.events),
            "resource": dict(self.resource),
            "source": {**self.source, "component": self.component, "key": self.key},
            "recording_sha256": ZERO_SHA256,
            "dropped": dict(self.dropped),
            "clock_quality": "resumed_segment" if self.resumed else clock.quality,
        }
        self.telemetry._finished(self, record)
        return record


class NoopSpan:
    """The span a disabled telemetry hands out: every method is a no-op and there is no context."""

    context = None
    operation = None
    key = None
    active = None

    def set_attribute(self, name: str, value: Any) -> None:
        return None

    def set_attributes(self, values: Mapping[str, Any]) -> None:
        return None

    def add_event(self, name: str, attributes: Mapping[str, Any] | None = None) -> None:
        return None

    def add_link(self, link: Any) -> None:
        return None

    def ok(self) -> None:
        return None

    def error(self, error_type: str) -> None:
        return None

    def end(self, *, at: Any = None) -> None:
        return None


class Telemetry(Protocol):
    enabled: bool

    def start_span(self, operation: str, *, key: str | None = None, parent: Any = CURRENT, kind: str = "internal",
                   attributes: Mapping[str, Any] | None = None, links: Sequence[Any] = (),
                   component: str | None = None) -> Any: ...

    def current(self) -> ActiveSpan | None: ...

    def use(self, context: Any) -> Any: ...

    def inject(self, context: SpanContext | None) -> dict[str, str]: ...


class NoopTelemetry:
    """Disabled telemetry: integrations given this behave exactly as with ``None``."""

    enabled = False

    def start_span(self, operation: str, **options: Any) -> NoopSpan:
        return NoopSpan()

    def current(self) -> None:
        return None

    @contextmanager
    def use(self, context: Any) -> Iterator[None]:
        yield None

    def inject(self, context: SpanContext | None) -> dict[str, str]:
        return {}

    def health(self) -> dict[str, Any]:
        return {"status": "disabled"}


def enabled(telemetry: Any) -> bool:
    return telemetry is not None and bool(getattr(telemetry, "enabled", False))


class _RecordingTelemetry:
    """Shared machinery of every recording telemetry (live and recorded)."""

    enabled = True

    def __init__(self, *, clock: Clock | None = None, component: str = "telltale", run_id: str | None = None,
                 episode_id: str | None = None, team_id: str | None = None, service_name: str = "telltale-agent",
                 evidence: EvidenceClass | str = EvidenceClass.CPU_CONTROL, prefer_otel: bool = False) -> None:
        self.clock: Clock = clock or MonotonicClock()
        self.component = component
        self.source_defaults = {"run_id": run_id, "episode_id": episode_id, "team_id": team_id}
        self.evidence = EvidenceClass(evidence).value
        self.resource = semconv.check_attributes({"service.name": service_name, "telltale.component": component,
                                                  "telltale.evidence": self.evidence}, semconv.RESOURCE_ATTRIBUTES)
        self.propagator = W3CPropagator(prefer_otel=prefer_otel)
        self._current: contextvars.ContextVar[ActiveSpan | None] = contextvars.ContextVar(
            f"telltale_current_{id(self)}", default=None)
        self._lock = threading.Lock()
        self._sequence: dict[tuple[str | None, str], int] = {}
        self._keys: set[tuple[str, str]] = set()
        self.counts = {"started": 0, "ended": 0}

    # Overridden by implementations

    def _root_trace_id(self, key: str) -> str:
        raise NotImplementedError

    def _resumed(self) -> bool:
        return False

    def _finished(self, span: Span, record: dict[str, Any]) -> None:
        raise NotImplementedError

    # The protocol

    def current(self) -> ActiveSpan | None:
        return self._current.get()

    @contextmanager
    def use(self, context: Any) -> Iterator[ActiveSpan | None]:
        active = self._active(context)
        token = self._current.set(active)
        try:
            yield active
        finally:
            self._current.reset(token)

    def activate(self, context: Any) -> contextvars.Token[ActiveSpan | None]:
        return self._current.set(self._active(context))

    def deactivate(self, token: contextvars.Token[ActiveSpan | None]) -> None:
        self._current.reset(token)

    def inject(self, context: SpanContext | None) -> dict[str, str]:
        return self.propagator.inject(context)

    def start_span(self, operation: str, *, key: str | None = None, parent: Any = CURRENT, kind: str = "internal",
                   attributes: Mapping[str, Any] | None = None, links: Sequence[Any] = (),
                   component: str | None = None, source: Mapping[str, Any] | None = None,
                   resource: Mapping[str, Any] | None = None, trace_id: str | None = None,
                   resumed: bool | None = None) -> Span:
        """A new span (module docstring). ``trace_id`` fixes a new root's trace (resume continues the recorded one);
        ``resumed`` marks a span re-opened while a resumed journal verifies its prefix."""
        semconv.category_for(operation, kind)
        if parent is CURRENT:
            active = self._current.get()
            parent_context = active.context if active is not None else None
        elif isinstance(parent, (ActiveSpan, Span)):
            parent_context = parent.context
        elif parent is None or isinstance(parent, SpanContext):
            parent_context = parent
        else:
            raise TypeError("parent is CURRENT, None, a SpanContext, an ActiveSpan, or a Span")
        parent_id = parent_context.span_id if parent_context is not None else None
        with self._lock:
            if key is None:
                number = self._sequence.get((parent_id, operation), 0)
                self._sequence[(parent_id, operation)] = number + 1
                key = f"{operation}#{number}"
            check_span_key(key)
        if parent_context is not None:
            trace_id = parent_context.trace_id
        elif trace_id is None:
            trace_id = self._root_trace_id(key)
        span_id = derive_span_id(trace_id, parent_id, key)
        with self._lock:
            if (trace_id, span_id) in self._keys:
                raise ValueError(f"span key {key!r} is used twice under the same parent")
            self._keys.add((trace_id, span_id))
            self.counts["started"] += 1
        context = SpanContext(trace_id, span_id, parent_context.trace_flags if parent_context else "01",
                              parent_context.trace_state if parent_context else ())
        merged_source = {**self.source_defaults, **{k: v for k, v in (source or {}).items() if k in self.source_defaults}}
        merged_resource = dict(self.resource) if resource is None else semconv.check_attributes(
            {**self.resource, **resource}, semconv.RESOURCE_ATTRIBUTES)
        span = Span(self, operation=operation, kind=kind, key=key, context=context, parent_span_id=parent_id,
                    component=component or self.component, source=merged_source, resource=merged_resource,
                    resumed=self._resumed() if resumed is None else bool(resumed))
        if attributes:
            span.set_attributes(attributes)
        for link in links:
            span.add_link(link)
        return span

    @contextmanager
    def span(self, operation: str, **options: Any) -> Iterator[Span]:
        """Start a span, make it active, end it (``error`` with the exception's class when one escapes)."""
        span = self.start_span(operation, **options)
        token = self._current.set(span.active)
        try:
            yield span
        except BaseException as exc:
            if span.status != "error":
                span.error(error_code(exc))
            raise
        finally:
            self._current.reset(token)
            span.end()

    def _active(self, context: Any) -> ActiveSpan | None:
        if context is None or isinstance(context, ActiveSpan):
            return context
        if isinstance(context, Span):
            return context.active
        if isinstance(context, SpanContext):
            return ActiveSpan(context, "remote", "remote")
        raise TypeError("use() takes a Span, an ActiveSpan, a SpanContext, or None")

    def _count_end(self) -> None:
        with self._lock:
            self.counts["ended"] += 1


def error_code(exc: BaseException) -> str:
    """A stable, value-free code for an exception: its class name in snake case (``exception:<name>``)."""
    name = type(exc).__name__
    snake = "".join(f"_{char.lower()}" if char.isupper() else char for char in name).lstrip("_")
    code = f"exception:{snake}"[:96]
    return code if semconv.is_code(code) else "exception:unknown"


class OtelTelemetry(_RecordingTelemetry):
    """Live, bounded telemetry: finished spans go to a ``SpanRecorder`` (and its optional loopback exporter).

    ``trace_id`` fixes the trace of new roots (resume continues the recorded trace); otherwise every root gets a new
    random trace id. ``resuming`` (a zero-argument callable) marks spans started while a resumed journal is still
    verifying its recorded prefix as ``resumed_segment``. ``keep_spans`` keeps finished records in memory too (CPU
    gates and tests); it is off by default.
    """

    def __init__(self, recorder: Any = None, *, trace_id: str | None = None, keep_spans: bool = False,
                 resuming: Callable[[], bool] | None = None, sampling: float = 1.0, **options: Any) -> None:
        if sampling != 1.0:
            raise ValueError("part 1 records every span (100% sampling); errors are never sampled away")
        super().__init__(**options)
        self.recorder = recorder
        self.fixed_trace_id = trace_id
        self.keep_spans = keep_spans
        self.spans: list[dict[str, Any]] = []
        self.resuming = resuming

    def _root_trace_id(self, key: str) -> str:
        return self.fixed_trace_id or new_trace_id()

    def _resumed(self) -> bool:
        return bool(self.resuming()) if self.resuming is not None else False

    def _finished(self, span: Span, record: dict[str, Any]) -> None:
        self._count_end()
        if self.keep_spans:
            with self._lock:
                self.spans.append(record)
        if self.recorder is not None:
            self.recorder.submit(record)

    def health(self) -> dict[str, Any]:
        recorder = self.recorder.health() if self.recorder is not None else {"status": "ok", "reasons": []}
        with self._lock:
            counts = dict(self.counts)
        open_spans = counts["started"] - counts["ended"]
        return {**recorder, "spans_started": counts["started"], "spans_ended": counts["ended"],
                "spans_open": open_spans, "sampling": 1.0, "content": semconv.CONTENT_CAPTURE_DEFAULT}

    def flush(self, timeout: float = 30.0) -> bool:
        return self.recorder.flush(timeout) if self.recorder is not None else True


__all__ = [
    "ActiveSpan",
    "CURRENT",
    "Clock",
    "ManualClock",
    "MonotonicClock",
    "NoopSpan",
    "NoopTelemetry",
    "OtelTelemetry",
    "Span",
    "Telemetry",
    "enabled",
    "error_code",
]
