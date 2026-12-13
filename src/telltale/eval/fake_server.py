"""A scripted llama-server behind ``httpx.MockTransport``, for CPU controls only (never a model result).

``FakeLlamaServer`` answers ``/health`` and ``/completion`` (plain and SSE streaming) with the next scripted content,
a fixed simulated latency on a manual clock, and llama.cpp-shaped counts and timings. When it is given a telemetry
object it behaves like a W3C-aware server: it extracts ``traceparent``/``tracestate`` from the request (an invalid
header is ignored, never repaired) and records one server-kind ``chat`` span as the client attempt's child, which is
how a real vLLM server joins the trace. It keeps, per request, only the header *names* it saw, the extracted context,
and whether an ``Authorization`` header was present; never the header values, the prompt, or the key.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import httpx

from ..context import extract

TRACE_HEADER_NAMES = ("traceparent", "tracestate")


class FakeLlamaServer:
    """See the module docstring. ``script`` is the ordered list of raw model outputs to return."""

    def __init__(self, script: Sequence[str], *, telemetry: Any = None, clock: Any = None, latency_ms: float = 30.0,
                 prompt_tokens: int = 120, completion_tokens: int = 24) -> None:
        self.script = list(script)
        self.telemetry = telemetry
        self.clock = clock
        self.latency_ms = latency_ms
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.requests: list[dict[str, Any]] = []
        self.served = 0

    @property
    def remaining(self) -> int:
        return len(self.script) - self.served

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path != "/completion":
            return httpx.Response(404, json={"error": "not found"})
        payload = json.loads(request.content.decode("utf-8"))
        names = sorted(name.lower() for name in request.headers.keys())
        context = extract({name: request.headers[name] for name in TRACE_HEADER_NAMES if name in request.headers},
                          strict=False)
        seen = {"trace_headers": [name for name in names if name in TRACE_HEADER_NAMES],
                "authorization_present": "authorization" in names,
                "traceparent_context": context.correlation() if context is not None else None,
                "stream": bool(payload.get("stream")), "id_slot": payload.get("id_slot")}
        self.requests.append(seen)
        if self.served >= len(self.script):
            return httpx.Response(500, json={"error": "the fake server's script is exhausted"})
        content = self.script[self.served]
        self.served += 1
        span = None
        if self.telemetry is not None:
            span = self.telemetry.start_span(
                "chat", key="server", parent=context, kind="server", component="server",
                resource={"service.name": "llama-server-fake"},
                attributes={"gen_ai.provider.name": "llama.cpp", "telltale.engine": "llama.cpp",
                            "gen_ai.usage.input_tokens": self.prompt_tokens,
                            "gen_ai.usage.output_tokens": self.completion_tokens})
        if self.clock is not None:
            self.clock.advance(self.latency_ms)
        if span is not None:
            span.ok()
            span.end()
        timings = {"prompt_n": self.prompt_tokens, "predicted_n": self.completion_tokens,
                   "prompt_ms": round(self.latency_ms * 0.4, 3), "predicted_ms": round(self.latency_ms * 0.6, 3)}
        terminal = {"content": content, "stop": True, "tokens_evaluated": self.prompt_tokens,
                    "tokens_predicted": self.completion_tokens, "timings": timings,
                    "id_slot": payload.get("id_slot", 0) if payload.get("id_slot") is not None else 0,
                    "stop_type": "eos", "truncated": False}
        if not payload.get("stream"):
            return httpx.Response(200, json=terminal)
        half = max(1, len(content) // 2)
        events = [{"content": content[:half], "stop": False}, {"content": content[half:], "stop": False},
                  {**terminal, "content": ""}]
        body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, content=body.encode("utf-8"), headers={"Content-Type": "text/event-stream"})


__all__ = ["FakeLlamaServer", "TRACE_HEADER_NAMES"]
