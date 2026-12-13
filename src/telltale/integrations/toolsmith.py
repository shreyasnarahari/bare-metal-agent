"""``ToolsmithTracing``: the optional tracing object ``ToolsmithService(..., tracing=...)`` accepts.

Toolsmith keeps templating, native parsing, grammars, validation, the single repair, and generation. This adapter
only times them:

- ``chat`` opens a client ``chat`` span for one ``ToolsmithService.chat`` call, unless the caller already made a
  ``chat`` span active (Steadyhand's model turn), in which case the attempts nest directly under the caller's span.
- ``attempt(n)`` is one generation attempt (attempt 0, then the repair), a ``chat`` child with ``telltale.attempt``
  and its outcome (``success``, ``repaired``, ``retry``, ``error``). Its context is what the request propagates:
  ``headers()`` returns exactly ``traceparent``/``tracestate`` for the model server, so the server's span (when the
  server reads W3C, as vLLM does) is the attempt's child. A model-output failure that is repaired is an ``error``
  attempt followed by a sibling ``repaired`` attempt, never a gap.
- ``stream`` is one ``chat_stream`` call: an explicit (never active across a ``yield``) client ``chat`` span whose
  status records success, an in-stream validation error, or cancellation, without changing a single SSE line.

Attributes are request settings, token counts, codes, the grammar hash, and the client-measured TTFT (only on the
``buffered_stream`` path; llama.cpp TTFT is never inferred). No prompt or completion text is recorded.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlsplit

from .. import semconv
from ..telemetry import CURRENT, error_code

PROVIDERS = ("llama.cpp", "vllm", "scripted")


def _code(value: Any, fallback: str) -> str:
    text = str(value or "")
    return text if semconv.is_code(text) else fallback


def _server(service: Any) -> dict[str, Any]:
    client = getattr(getattr(service, "client", None), "_client", None)
    base = getattr(client, "base_url", None)
    if base is None:
        return {}
    parts = urlsplit(str(base))
    out: dict[str, Any] = {}
    if parts.hostname:
        out["server.address"] = parts.hostname
    if parts.port:
        out["server.port"] = parts.port
    return out


def _request_attributes(request: Any, service: Any, provider: str) -> dict[str, Any]:
    return {"gen_ai.provider.name": provider, "gen_ai.request.model": str(request.model)[:256],
            "gen_ai.request.max_tokens": int(request.max_tokens), "gen_ai.request.temperature": float(request.temperature),
            "gen_ai.request.seed": request.seed, "telltale.engine": provider, **_server(service)}


class _Attempt:
    def __init__(self, span: Any, telemetry: Any, timings: Any) -> None:
        self.span = span
        self.timings = timings
        self.telemetry = telemetry

    def headers(self) -> dict[str, str]:
        return self.telemetry.inject(self.span.context)

    def observe(self, outcome: str, timing: Mapping[str, Any]) -> None:
        span = self.span
        backend = dict(timing.get("backend") or {})
        if self.timings is not None:
            from toolsmith.timings import sanitize_backend_fields
            self.timings[span.context.span_id] = sanitize_backend_fields({"timings": backend})
        span.set_attributes({
            "telltale.attempt_outcome": _code(outcome, "unknown"),
            "telltale.measurement_path": _code(timing.get("measurement_path"), "unavailable"),
            "gen_ai.usage.input_tokens": backend.get("tokens_evaluated", backend.get("prompt_n")),
            "gen_ai.usage.output_tokens": backend.get("tokens_predicted", backend.get("predicted_n")),
            "telltale.cache_n": backend.get("cache_n", backend.get("tokens_cached")),
            "telltale.slot_id": backend.get("id_slot"),
        })
        if timing.get("measurement_path") == "buffered_stream" and timing.get("ttft_ms") is not None:
            span.set_attribute("telltale.client_ttft_ms", float(timing["ttft_ms"]))
        if outcome in ("success", "repaired"):
            span.ok()
        if outcome == "repaired":
            span.add_event("telltale.repair", {"telltale.attempt": int(span.attributes.get("telltale.attempt", 0))})

    def fail(self, code: str) -> None:
        """A failed attempt: a model-output code (repairable or not), or truncation/backend as themselves."""
        clean = _code(code, "error")
        self.span.error(clean if clean in ("completion_truncated", "invalid_backend_response")
                        else f"model_output:{clean}")


class _ChatScope:
    """One ``ToolsmithService.chat`` call: its own ``chat`` span, or the caller's (``owned`` is False then)."""

    def __init__(self, tracing: ToolsmithTracing, request: Any, service: Any, id_slot: int | None) -> None:
        self.tracing = tracing
        telemetry = tracing.telemetry
        active = telemetry.current()
        self.owned = active is None or active.operation != "chat"
        attributes = {**_request_attributes(request, service, tracing.provider),
                      "telltale.grammar": "on" if getattr(service, "use_grammars", False) else "off",
                      "telltale.stream": False, "telltale.slot_id": id_slot}
        if self.owned:
            self.span = telemetry.start_span("chat", kind="client", component="toolsmith", attributes=attributes)
            self.parent = self.span.active
        else:
            self.span = None
            self.parent = active

    def attempt(self, number: int) -> Any:
        return self._attempt(number)

    @contextmanager
    def _attempt(self, number: int) -> Iterator[_Attempt]:
        telemetry = self.tracing.telemetry
        span = telemetry.start_span("chat", key=f"attempt:{number}", parent=self.parent, kind="client",
                                    component="toolsmith",
                                    attributes={"telltale.attempt": number, "gen_ai.provider.name": self.tracing.provider,
                                                "telltale.engine": self.tracing.provider})
        attempt = _Attempt(span, telemetry, self.tracing.timings)
        try:
            yield attempt
        except BaseException as exc:
            if span.status != "error":
                span.error(_exception_code(exc))
            raise
        finally:
            span.end()

    def response(self, response: Mapping[str, Any]) -> None:
        if self.span is None:
            return
        usage = response.get("usage") or {}
        meta = response.get("toolsmith") or {}
        choice = (response.get("choices") or [{}])[0]
        self.span.set_attributes({
            "gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
            "gen_ai.usage.output_tokens": usage.get("completion_tokens"),
            "gen_ai.response.finish_reasons": [_code(choice.get("finish_reason"), "unknown")],
            "gen_ai.response.model": str(response.get("model") or "")[:256] or None,
            "telltale.repair_attempts": int(meta.get("repair_attempts") or 0),
        })
        self.span.ok()


def _exception_code(exc: BaseException) -> str:
    code = getattr(exc, "code", None)
    if isinstance(code, str) and semconv.is_code(code):
        return code
    return error_code(exc)


class _StreamScope:
    def __init__(self, tracing: ToolsmithTracing, request: Any, service: Any, id_slot: int | None) -> None:
        self.telemetry = tracing.telemetry
        attributes = {**_request_attributes(request, service, tracing.provider), "telltale.stream": True,
                      "telltale.grammar": "on" if getattr(service, "use_grammars", False) else "off",
                      "telltale.slot_id": id_slot}
        self.span = self.telemetry.start_span("chat", key=None, parent=CURRENT, kind="client", component="toolsmith",
                                              attributes=attributes)
        self.outcome: str | None = None

    def headers(self) -> dict[str, str]:
        return self.telemetry.inject(self.span.context)

    def finished(self, outcome: str, code: str | None, usage: Mapping[str, Any] | None,
                 terminal: Mapping[str, Any] | None) -> None:
        self.outcome = outcome
        span = self.span
        span.set_attribute("telltale.attempt_outcome", _code(outcome, "unknown"))
        if usage:
            span.set_attributes({"gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
                                 "gen_ai.usage.output_tokens": usage.get("completion_tokens")})
        if outcome == "success":
            span.set_attribute("gen_ai.response.finish_reasons", ["stop"])
            span.ok()
        elif outcome == "cancelled":
            span.add_event("telltale.stream_cancelled", {"telltale.attempt": 0})
            span.error("cancelled")
        else:
            span.error(f"stream:{_code(code, 'error')}"[:96])

    def end(self) -> None:
        if self.outcome is None:
            self.span.add_event("telltale.stream_cancelled", {"telltale.attempt": 0})
            self.span.error("cancelled")
        self.span.end()


class ToolsmithTracing:
    """The adapter (module docstring). ``provider`` names the engine behind the service's raw client."""

    def __init__(self, telemetry: Any, *, provider: str = "llama.cpp", timings: Any = None) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"provider is one of {PROVIDERS}")
        self.telemetry = telemetry
        self.timings = timings
        self.provider = provider

    @contextmanager
    def chat(self, request: Any, *, service: Any, id_slot: int | None = None) -> Iterator[_ChatScope]:
        scope = _ChatScope(self, request, service, id_slot)
        if scope.span is None:
            yield scope
            return
        with self.telemetry.use(scope.span):
            try:
                yield scope
            except BaseException as exc:
                if scope.span.status != "error":
                    scope.span.error(_exception_code(exc))
                raise
            finally:
                scope.span.end()

    def stream(self, request: Any, *, service: Any, id_slot: int | None = None) -> _StreamScope:
        return _StreamScope(self, request, service, id_slot)


__all__ = ["PROVIDERS", "ToolsmithTracing"]
