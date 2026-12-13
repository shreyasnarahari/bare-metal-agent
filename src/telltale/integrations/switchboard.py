"""``SwitchboardTracing``: mailbox propagation, actor scopes, model-port spans, and fan-in links for one team.

- **Team.** ``begin_team`` opens the team's ``invoke_workflow`` span (explicit, never active on another thread).
- **Propagation.** Pass ``trace_context=tracing.trace_context`` to ``TeamKernel``: a task input carries the team
  span's context and an agent's send carries the context of the span that handled the message causing it, in the
  envelope's versioned ``trace_context`` field (never in the payload, never in the derived message id).
- **Actors.** ``instrument(kernel)`` wraps each actor after the kernel registers it. Handling one message is one
  ``invoke_agent`` span whose parent is the sender's context from the envelope (a fan-out child); handling a
  ``result`` also *links* to the agent's previous handling span, so fan-in is expressed by links and the parent
  relation can never cycle. An async handler's span is activated inside its own task (contextvars are copied at
  task creation, so nothing leaks between actors); blocking work started with ``in_worker`` receives the context
  explicitly on the bounded executor's thread.
- **Model calls.** ``TracedModelPort`` wraps the kernel's model port: each call is a ``chat`` span under the active
  actor span, keyed by agent, call index, and occurrence, so recorded-scheduling replay reproduces it.

Scheduler order, recorded decisions, message ids, and journals are unchanged; with tracing off nothing here runs.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping
from typing import Any

from .. import semconv
from ..context import ContextError, SpanContext, parse_traceparent, parse_tracestate
from ..telemetry import error_code

TRACE_CONTEXT_VERSION = 1


def envelope_context(envelope: Any) -> SpanContext | None:
    """The sender's context an envelope carries (``None`` for a legacy envelope)."""
    block = getattr(envelope, "trace_context", None)
    if not block:
        return None
    try:
        context = parse_traceparent(block["traceparent"])
        state = parse_tracestate(block.get("tracestate"))
    except (ContextError, KeyError):
        return None
    return SpanContext(context.trace_id, context.span_id, context.trace_flags, state, remote=True)


def context_block(context: SpanContext | None) -> dict[str, Any] | None:
    if context is None:
        return None
    block: dict[str, Any] = {"version": TRACE_CONTEXT_VERSION, "traceparent": context.traceparent()}
    if context.trace_state:
        block["tracestate"] = ",".join(f"{key}={value}" for key, value in context.trace_state)
    return block


def _code(value: Any, fallback: str) -> str:
    text = str(getattr(value, "value", value) or "")
    return text if semconv.is_code(text) else fallback


class TracedActor:
    """An actor whose handling of each message is one span (module docstring); everything else is delegated."""

    def __init__(self, inner: Any, tracing: SwitchboardTracing, agent_id: str, role: str) -> None:
        self.inner, self.tracing, self.agent_id, self.role = inner, tracing, agent_id, role

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def snapshot(self) -> dict[str, Any]:
        return self.inner.snapshot()

    def restore(self, state: Mapping[str, Any]) -> None:
        self.inner.restore(state)

    def handle(self, ctx: Any, message: Any) -> Any:
        return self._traced(self.inner.handle, ctx, message, cancel=False)

    def on_cancel(self, ctx: Any, message: Any) -> Any:
        return self._traced(self.inner.on_cancel, ctx, message, cancel=True)

    def _traced(self, method: Callable[..., Any], ctx: Any, message: Any, *, cancel: bool) -> Any:
        tracing = self.tracing
        span = tracing.start_handling(self.agent_id, self.role, message, cancel=cancel)
        telemetry = tracing.telemetry
        try:
            with telemetry.use(span):
                value = method(ctx, message)
        except BaseException as exc:
            span.error(error_code(exc))
            span.end()
            raise
        if not inspect.isawaitable(value):
            tracing.finish_handling(span, value)
            return value

        async def run() -> Any:
            token = telemetry.activate(span)
            try:
                result = await value
            except BaseException as exc:
                span.error(error_code(exc))
                span.end()
                raise
            finally:
                telemetry.deactivate(token)
            tracing.finish_handling(span, result)
            return result

        return run()


class TracedModelPort:
    """Each model call through the kernel's port is a ``chat`` span under the active actor span."""

    def __init__(self, inner: Any, tracing: SwitchboardTracing) -> None:
        self.inner, self.tracing = inner, tracing

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    async def complete(self, *, team_id: str, agent_id: str, role: str, call_index: int, occurrence: int,
                       request: Mapping[str, Any], request_sha256: str) -> Any:
        telemetry = self.tracing.telemetry
        span = telemetry.start_span("chat", key=f"chat:{agent_id}:{call_index}:{occurrence}", kind="client",
                                    component="switchboard",
                                    attributes={"gen_ai.agent.id": agent_id, "telltale.purpose": _code(role, "agent")})
        token = telemetry.activate(span)
        try:
            reply, call = await self.inner.complete(team_id=team_id, agent_id=agent_id, role=role, call_index=call_index,
                                                    occurrence=occurrence, request=request,
                                                    request_sha256=request_sha256)
        except BaseException as exc:
            span.error(error_code(exc))
            span.end()
            raise
        finally:
            telemetry.deactivate(token)
        span.set_attributes({"gen_ai.usage.input_tokens": int(reply.prompt_tokens or 0),
                             "gen_ai.usage.output_tokens": int(reply.completion_tokens or 0),
                             "telltale.outcome": _code(reply.kind, "unknown")})
        if reply.error_code:
            span.error(_code(reply.error_code, "model_error"))
        else:
            span.ok()
        span.end()
        return reply, call


class SwitchboardTracing:
    """The adapter (module docstring)."""

    def __init__(self, telemetry: Any, *, parent: SpanContext | None = None) -> None:
        self.telemetry = telemetry
        self.parent = parent
        self.team_span: Any = None
        self._handling: dict[tuple[str, str], SpanContext] = {}
        self._last: dict[str, SpanContext] = {}
        self._lock = threading.Lock()

    # The team

    def begin_team(self, team_id: str, topology: str | None = None) -> Any:
        self.team_span = self.telemetry.start_span(
            "invoke_workflow", key=f"invoke_workflow:{team_id}", parent=self.parent, component="switchboard",
            source={"team_id": team_id}, attributes={"gen_ai.agent.name": _code(topology, "team")})
        return self.team_span

    def end_team(self, result: Any = None) -> None:
        if self.team_span is None:
            return
        outcome = _code(getattr(result, "outcome", None), "unknown") if result is not None else "unknown"
        self.team_span.set_attribute("telltale.outcome", outcome)
        if outcome in ("success", "completed", "complete", "unknown"):
            self.team_span.ok()
        else:
            self.team_span.error(f"team:{outcome}")
        self.team_span.end()

    # Propagation

    def trace_context(self, sender: str, message: Any) -> dict[str, Any] | None:
        """The kernel's provider: the sending span's W3C block (task inputs: the team span)."""
        if message is None:
            return context_block(self.team_span.context) if self.team_span is not None else None
        with self._lock:
            context = self._handling.get((sender, message.message_id))
        return context_block(context)

    def instrument(self, kernel: Any) -> Any:
        """Open the team span, bind propagation, start the kernel (registering agents and task inputs), and wrap every
        actor (``run_team(..., on_kernel=tracing.instrument)``; ``replay_team`` takes the same hook)."""
        if self.team_span is None:
            self.begin_team(kernel.team_id, getattr(kernel, "topology", None))
        if kernel.trace_context is None:
            kernel.trace_context = self.trace_context
        if not kernel.started:
            kernel.start()
        for agent_id, actor in list(kernel.actors.items()):
            if not isinstance(actor, TracedActor):
                kernel.actors[agent_id] = TracedActor(actor, self, agent_id, kernel.table.get(agent_id).role)
        if kernel.model_port is not None and not isinstance(kernel.model_port, TracedModelPort):
            kernel.model_port = TracedModelPort(kernel.model_port, self)
        return kernel

    # Actor scopes

    def start_handling(self, agent_id: str, role: str, message: Any, *, cancel: bool) -> Any:
        parent = envelope_context(message)
        if parent is None and self.team_span is not None:
            parent = self.team_span.context
        with self._lock:
            previous = self._last.get(agent_id)
        links = [previous] if previous is not None and getattr(message, "kind", None) == "result" else []
        span = self.telemetry.start_span(
            "invoke_agent", key=f"actor:{agent_id}:{message.message_id}" + (":cancel" if cancel else ""),
            parent=parent, links=links, component="switchboard",
            attributes={"gen_ai.agent.name": _code(role, "agent"), "gen_ai.agent.id": agent_id,
                        "telltale.message_kind": _code(message.kind, "unknown"),
                        "telltale.mailbox_lane": _code(getattr(message.lane, "value", None), "unknown")})
        with self._lock:
            self._handling[(agent_id, message.message_id)] = span.context
            self._last[agent_id] = span.context
        span.add_event("telltale.mailbox", {"telltale.message_kind": _code(message.kind, "unknown"),
                                            "telltale.mailbox_lane": _code(getattr(message.lane, "value", None),
                                                                           "unknown")})
        return span

    def finish_handling(self, span: Any, step: Any) -> None:
        failure = getattr(step, "failure", None)
        then = _code(getattr(step, "then", None), "continue")
        span.set_attribute("telltale.outcome", then)
        if failure:
            span.error(f"actor:{_code(failure, 'failed')}")
        else:
            span.ok()
        span.end()


def in_worker(telemetry: Any, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap blocking work for the bounded executor: the caller's active context is captured now and activated
    explicitly on the worker thread (never inherited)."""
    active = telemetry.current()

    def run(*args: Any) -> Any:
        with telemetry.use(active):
            return fn(*args)

    return run


__all__ = ["SwitchboardTracing", "TracedActor", "TracedModelPort", "context_block", "envelope_context", "in_worker"]
