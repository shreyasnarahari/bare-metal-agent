"""``SteadyhandTracing``: the optional tracing object ``run_episode(..., tracing=...)`` accepts.

Steadyhand keeps its decision order (validate -> guard -> authorize -> injector -> handler), its journal, and its
replay rules; this adapter only opens scopes around work the loop already does and supplies the journal's
correlation block. The span tree of one episode is::

    invoke_agent                         key invoke_agent (or invoke_agent:<episode_id> under a parent)
      chat                               one per model turn, key chat:step=<n> (chat:step=<n>:final for a paraphrase)
        chat (attempt, client)           Toolsmith's generation attempts and repair, when the client is Toolsmith
          chat (server)                  the model server's span, when it reads the W3C header
      execute_tool                       one per tool call the model made, key execute_tool:<call id>
        telltale.policy                  Bulkhead's decision for the call (when Bulkhead is on)
        execute_tool (attempt)           each executor run: the first attempt and every policy retry, as siblings
          telltale.policy                a retry's own decision
          create/update/search/delete_memory   a memory tool's backend operation, over its attempt's interval
        search_memory                    an automatic retrieval at render time (an instant marker)

Every journal record is written while the span it belongs to is active, so ``correlation()`` names it: episode
events the agent span, model-turn records the chat span, a call's records (decisions, faults, attempts, results,
taint) its execute_tool span. Retries and repairs are sibling spans, never unexplained gaps.

Attributes are codes, counts, and names only (``semconv``); no prompt, argument, result, or memory text is recorded.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from typing import Any

from .. import semconv
from ..context import SpanContext
from ..telemetry import CURRENT, enabled


def _code(value: Any, fallback: str) -> str:
    text = str(getattr(value, "value", value) or "")
    return text if semconv.is_code(text) else fallback


class _TurnScope:
    def __init__(self, span: Any) -> None:
        self.span = span

    @property
    def context(self) -> Any:
        return self.span.active

    def observe(self, turn: Any) -> None:
        """Set the model turn's outcome on its chat span: usage, finish reason, repair count, and kind.

        Only values the journal's ``model_turn`` records are set here, so replay reproduces them exactly; the
        measurement path and client TTFT belong to Toolsmith's attempt spans.
        """
        span = self.span
        if turn is None:
            span.set_attribute("telltale.outcome", "context_budget_exhausted")
            span.error("context_budget_exhausted")
            return
        kind = _code(getattr(turn, "kind", None), "unknown")
        span.set_attributes({
            "gen_ai.usage.input_tokens": int(turn.prompt_tokens or 0),
            "gen_ai.usage.output_tokens": int(turn.completion_tokens or 0),
            "telltale.repair_attempts": int(turn.repair_attempts or 0),
            "telltale.outcome": kind,
        })
        if kind == "tool_calls":
            span.set_attribute("gen_ai.response.finish_reasons", ["tool_calls"])
        elif kind == "text":
            span.set_attribute("gen_ai.response.finish_reasons", ["stop"])
        if kind in ("parse_error", "fatal_error"):
            span.error(f"{kind}:{_code(turn.error_code, 'unknown')}"[:96])
        else:
            span.ok()


class _PolicyScope:
    def __init__(self, span: Any) -> None:
        self.span = span

    def decided(self, authorization: Any) -> None:
        decision = authorization.decision
        verdict = _code(decision.verdict, "unknown")
        self.span.set_attributes({"telltale.verdict": verdict, "telltale.rule_id": _code(decision.rule_id, "unknown"),
                                  "telltale.reason_code": _code(decision.reason_code, "unknown")})
        self.span.add_event("telltale.decision", {"telltale.verdict": verdict,
                                                  "telltale.rule_id": _code(decision.rule_id, "unknown")})
        self.span.ok()


class TracingExecutor:
    """Wraps the episode's executor: every run (first attempt, policy retry, verify probe, switch) is an attempt span.

    The parent is the call's execute_tool span, found by call id (worker threads get it explicitly, never by
    inheritance), or the active span for a call the loop did not plan (a recovery probe).
    """

    def __init__(self, inner: Any, tracing: SteadyhandTracing) -> None:
        self.inner = inner
        self.tracing = tracing

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def run(self, call: Any, registry: Any, store: Any, **options: Any) -> Any:
        tracing = self.tracing
        parent = tracing.call_parent(call.id)
        number = tracing.next_attempt(call.id)
        via = str(options.get("via", "model"))
        span = tracing._start(
            "execute_tool", key=f"attempt:{call.id}:{number}", parent=parent if parent is not None else CURRENT,
            attributes={"gen_ai.tool.name": call.name, "gen_ai.tool.call.id": call.id, "gen_ai.tool.type": "function",
                        "telltale.attempt": number, "telltale.via": via if semconv.is_code(via) else "unknown"})
        if number:
            span.add_event("telltale.retry", {"telltale.attempt": number, "telltale.via": via})
        with tracing.telemetry.use(span):
            try:
                result = self.inner.run(call, registry, store, **options)
            except BaseException as exc:
                from ..telemetry import error_code

                span.error(error_code(exc))
                tracing.attempt_finished(call.id, span.end())
                raise
        tracing.finish_result(span, result)
        if result.fault is not None:
            span.add_event("telltale.fault_injected", {"gen_ai.tool.name": call.name, "telltale.attempt": number,
                                                       "error.type": _code(result.fault.error_type or result.fault.mode,
                                                                           "fault")})
        tracing.attempt_finished(call.id, span.end())
        return result


class SteadyhandTracing:
    """The adapter (module docstring). ``parent`` places the episode under a workflow or actor span."""

    def __init__(self, telemetry: Any, *, parent: SpanContext | None = None, agent_name: str = "steadyhand",
                 trace_id: str | None = None) -> None:
        self.telemetry = telemetry
        self.parent = parent
        self.agent_name = agent_name
        self.trace_id = trace_id  # a resumed episode continues its recorded trace
        self._journal: Any = None
        self._calls: dict[str, Any] = {}
        self._attempts: dict[str, int] = {}
        self._last_attempt: dict[str, dict[str, Any]] = {}
        self._memory: dict[str, int] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return enabled(self.telemetry)

    # Journal binding, resume, and span creation

    def bind(self, journal: Any) -> None:
        """Give the journal its correlation provider (called by ``run_episode`` before the first record)."""
        journal.bind_correlation(self.correlation)
        self._journal = journal

    def resume_from(self, records: Sequence[Mapping[str, Any]]) -> SteadyhandTracing:
        """Continue a traced journal's recorded trace (``run_claimed_episode`` calls this before a resume)."""
        from ..types import check_correlation

        self.trace_id = check_correlation(records[0]["trace"])["trace_id"]
        return self

    def _resuming(self) -> bool:
        journal = self._journal
        return bool(journal is not None and journal.verifying and getattr(journal, "_write", False))

    def _start(self, operation: str, **options: Any) -> Any:
        return self.telemetry.start_span(operation, component="steadyhand", resumed=self._resuming(), **options)

    # Journal correlation

    def correlation(self) -> dict[str, str] | None:
        active = self.telemetry.current()
        return active.context.correlation() if active is not None else None

    def use(self, context: Any) -> Any:
        if context is None:
            return nullcontext()
        return self.telemetry.use(context)

    # The episode

    def begin_agent(self, episode_id: str, settings: Mapping[str, Any]) -> Any:
        key = "invoke_agent" if self.parent is None else f"invoke_agent:{episode_id}"
        span = self._start(
            "invoke_agent", key=key, parent=self.parent, trace_id=self.trace_id if self.parent is None else None,
            source={"episode_id": episode_id},
            attributes={"gen_ai.agent.name": self.agent_name, "gen_ai.agent.id": episode_id,
                        "gen_ai.request.model": str(settings.get("model") or "unknown")[:256]})
        token = self.telemetry.activate(span)
        return span, token

    def end_agent(self, scope: Any, *, status: Any = None, error_code: str | None = None,
                  exc: BaseException | None = None) -> None:
        span, token = scope
        try:
            if exc is not None:
                from ..telemetry import error_code as exception_code

                span.error(exception_code(exc))
            else:
                state = _code(status, "unknown")
                span.set_attribute("telltale.episode_status", state)
                if state == "aborted":
                    span.error(_code(error_code, "aborted"))
                else:
                    span.ok()
            span.end()
        finally:
            self.telemetry.deactivate(token)

    # Model turns

    @contextmanager
    def model_turn(self, *, step: int, tool_choice: Any = "auto", model: str | None = None) -> Iterator[_TurnScope]:
        key = f"chat:step={step}" + (":final" if tool_choice == "none" else "")
        span = self._start("chat", key=key, kind="client",
                           attributes={"telltale.step": int(step), "gen_ai.request.model": model,
                                                     "telltale.purpose": "final_paraphrase" if tool_choice == "none"
                                                     else "agent"})
        scope = _TurnScope(span)
        with self.telemetry.use(span):
            try:
                yield scope
            except BaseException as exc:
                from ..telemetry import error_code

                span.error(error_code(exc))
                raise
            finally:
                span.end()

    # Tool calls

    def begin_tool_call(self, call: Any, *, step: int) -> Any:
        span = self._start(
            "execute_tool", key=f"execute_tool:{call.id}",
            attributes={"gen_ai.tool.name": call.name or "unknown", "gen_ai.tool.call.id": call.id,
                        "gen_ai.tool.type": "function", "telltale.step": int(step)})
        with self._lock:
            self._calls[call.id] = span.active
        return span

    def end_tool_call(self, span: Any, result: Any) -> None:
        if result is not None:
            self.finish_result(span, result)
        span.end()

    def finish_result(self, span: Any, result: Any) -> None:
        span.set_attribute("telltale.handler_called", bool(result.handler_called))
        if result.ok:
            span.ok()
        else:
            error = result.error
            span.error(f"tool:{_code(getattr(error, 'error_type', None), 'error')}")

    def call_parent(self, call_id: str) -> Any:
        with self._lock:
            return self._calls.get(call_id)

    def next_attempt(self, call_id: str) -> int:
        with self._lock:
            number = self._attempts.get(call_id, 0)
            self._attempts[call_id] = number + 1
            return number

    def attempt_finished(self, call_id: str, record: Mapping[str, Any] | None) -> None:
        if record is not None:
            with self._lock:
                self._last_attempt[call_id] = dict(record)

    def wrap_executor(self, executor: Any) -> TracingExecutor:
        return TracingExecutor(executor, self)

    # Bulkhead

    @contextmanager
    def policy(self, call: Any, *, via: str) -> Iterator[_PolicyScope]:
        span = self._start("telltale.policy", attributes={"gen_ai.tool.name": call.name or "unknown",
                                                          "telltale.via": via if semconv.is_code(via) else "unknown"})
        with self.telemetry.use(span):
            try:
                yield _PolicyScope(span)
            except BaseException as exc:
                from ..telemetry import error_code

                span.error(error_code(exc))
                raise
            finally:
                span.end()

    # Guards (Telltale part 3): one telltale.guard span per check, from submission to its verdict.

    def begin_guard(self, *, point: str, guard: str, occurrence: int, call_id: str | None = None) -> Any:
        key = f"telltale.guard:{point}:{guard}:{call_id or 'episode'}:{int(occurrence)}"
        return self._start("telltale.guard", key=key, attributes={"telltale.purpose": point, "telltale.engine": guard})

    def end_guard(self, span: Any, verdict: Mapping[str, Any]) -> None:
        span.set_attributes({"telltale.verdict": _code(verdict.get("verdict"), "unknown"),
                             "telltale.reason_code": _code(verdict.get("reason_code"), "unknown"),
                             "telltale.outcome": _code(verdict.get("status"), "unknown")})
        if verdict.get("status") == "completed":
            span.ok()
        else:
            span.error(f"guard:{_code(verdict.get('status'), 'unavailable')}")
        span.end()

    # Memory

    def memory_operations(self, call_id: str, records: Sequence[Mapping[str, Any]]) -> None:
        """One span per memory backend operation, over the interval of the attempt that produced it."""
        if not records:
            return
        with self._lock:
            attempt = self._last_attempt.get(call_id)
        parent = SpanContext(attempt["trace_id"], attempt["span_id"]) if attempt is not None else CURRENT
        for record in records:
            operation = semconv.MEMORY_OPERATIONS.get(str(record.get("operation")), "search_memory")
            with self._lock:
                number = self._memory.get(call_id, 0)
                self._memory[call_id] = number + 1
            span = self._start(
                operation, key=f"{operation}:{call_id}:{number}", parent=parent,
                attributes={"telltale.outcome": _code(record.get("outcome"), "unknown"),
                            "telltale.interval_source": "enclosing_tool_attempt" if attempt else "journal_instant"})
            if attempt is not None:
                span.set_start(attempt["start_wall_ns"], attempt["monotonic_start_ns"])
            if record.get("outcome") == "ok":
                span.ok()
            else:
                span.error(f"memory:{_code(record.get('outcome'), 'error')}")
            span.end(at=(attempt["end_wall_ns"], attempt["monotonic_end_ns"]) if attempt is not None else None)

    def memory_retrieval(self, record: Mapping[str, Any]) -> None:
        span = self._start(
            "search_memory",
            attributes={"telltale.purpose": _code(record.get("purpose"), "unknown"),
                        "telltale.interval_source": "journal_instant"})
        span.ok()
        span.end()


__all__ = ["SteadyhandTracing", "TracingExecutor"]
