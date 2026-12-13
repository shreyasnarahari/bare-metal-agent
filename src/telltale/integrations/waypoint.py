"""Waypoint scopes: ``invoke_workflow`` for a task, ``plan`` for planner calls, and traced purpose clients.

Waypoint keeps its modes, DAG, planner, repair controller, judge, and execution; model admission stays in the one
runtime (these wrappers lease nothing). Every Waypoint model call already goes through an injectable object, so the
scopes wrap those objects instead of changing Waypoint:

- ``workflow(task_id, mode)``: the task's ``invoke_workflow`` span; node episodes run under it by passing its context
  as ``SteadyhandTracing(parent=...)``.
- ``TracedPlannerModel``: wraps a ``PlannerModel``; each planner, repair, or judge request is a ``plan`` span keyed by
  its ``CallKey`` (stage, round), and a traced ``ToolsmithService`` nests its attempts under it.
- ``TracedPurposeClient``: wraps any ``complete(messages, tools, **options)`` client (solver, judge, monitor, node
  agent) in a span of the purpose's operation (``plan`` for planner/repair/judge purposes, ``chat`` otherwise).
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from .. import semconv
from ..context import SpanContext
from ..telemetry import error_code

PLAN_PURPOSES = frozenset({"planner", "repair", "judge", "monitor"})


def _code(value: Any, fallback: str) -> str:
    text = str(getattr(value, "value", value) or "")
    return text if semconv.is_code(text) else fallback


class WaypointTracing:
    def __init__(self, telemetry: Any, *, parent: SpanContext | None = None) -> None:
        self.telemetry = telemetry
        self.parent = parent

    @contextmanager
    def workflow(self, task_id: str, mode: str) -> Iterator[Any]:
        span = self.telemetry.start_span("invoke_workflow", key=f"invoke_workflow:{task_id}:{_code(mode, 'mode')}",
                                         parent=self.parent, component="waypoint",
                                         attributes={"gen_ai.agent.name": _code(mode, "mode")})
        with self.telemetry.use(span):
            try:
                yield span
            except BaseException as exc:
                span.error(error_code(exc))
                raise
            else:
                span.ok()
            finally:
                span.end()


class TracedPlannerModel:
    """A ``PlannerModel`` whose calls are ``plan`` spans (module docstring)."""

    def __init__(self, inner: Any, telemetry: Any) -> None:
        self.inner = inner
        self.telemetry = telemetry

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def call(self, request: Any, *, key: Any, id_slot: int | None, stream: bool) -> Any:
        stage = _code(getattr(key, "stage", None), "plan")
        round_number = getattr(key, "round", 0)
        span = self.telemetry.start_span(
            "plan", key=f"plan:{stage}:{int(round_number) if isinstance(round_number, int) else 0}",
            component="waypoint", attributes={"telltale.purpose": stage, "telltale.stream": bool(stream),
                                              "telltale.slot_id": id_slot})
        with self.telemetry.use(span):
            try:
                reply = self.inner.call(request, key=key, id_slot=id_slot, stream=stream)
            except BaseException as exc:
                span.error(error_code(exc))
                span.end()
                raise
        status = _code(getattr(reply, "status", None), "unknown")
        span.set_attribute("telltale.outcome", status)
        if status == "ok":
            span.ok()
        else:
            span.error(f"plan:{status}")
        span.end()
        return reply


class TracedPurposeClient:
    """Any purpose client (solver, judge, monitor, node agent): one span per request (module docstring)."""

    def __init__(self, inner: Any, telemetry: Any, *, purpose: str) -> None:
        self.inner = inner
        self.telemetry = telemetry
        self.purpose = _code(purpose, "agent")

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (),
                 **options: Any) -> Any:
        operation = "plan" if self.purpose in PLAN_PURPOSES else "chat"
        span = self.telemetry.start_span(operation, kind="client" if operation == "chat" else "internal",
                                         component="waypoint", attributes={"telltale.purpose": self.purpose})
        with self.telemetry.use(span):
            try:
                turn = self.inner.complete(messages, tools, **options)
            except BaseException as exc:
                span.error(error_code(exc))
                span.end()
                raise
        kind = _code(getattr(turn, "kind", None), "unknown")
        span.set_attribute("telltale.outcome", kind)
        if kind in ("parse_error", "fatal_error"):
            span.error(f"{kind}:{_code(getattr(turn, 'error_code', None), 'unknown')}"[:96])
        else:
            span.ok()
        span.end()
        return turn


__all__ = ["PLAN_PURPOSES", "TracedPlannerModel", "TracedPurposeClient", "WaypointTracing"]
