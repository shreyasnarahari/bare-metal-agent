"""HTTP client for llama-server's raw ``/completion`` endpoint.

Toolsmith renders prompts itself and sends llama.cpp a plain prompt string (plus
an optional GBNF grammar), instead of using llama-server's own chat endpoint.
That keeps prompt rendering, tool parsing, and validation in Python where they
can be tested. Every failure maps to one ``LlamaCppError`` subclass, so callers
can tell a dead server (connection), a slow one (timeout), a bad reply
(response), and a generation that hit ``max_tokens`` (truncated) apart.

Slots (Tidemark part 6): ``id_slot`` pins a request to one server slot and
``cache_prompt`` (sent only when set, per client or per call) asks the server
to reuse that slot's cached prefix explicitly. ``slots()`` reads ``GET
/slots`` and ``slot_action()`` calls ``POST /slots/{id}?action=save|restore|
erase``; whether a build supports them is probed (``tidemark.slots``), never
assumed.

LoRA (Whetstone part 5): ``lora`` (a list of ``{"id": int, "scale": float}``) selects
startup-declared adapters for one request only. It is sent only when supplied, so
a caller that never passes it produces exactly the legacy payload; the server's
global scales are never changed here.

Trace context (Telltale part 1): ``headers`` may carry exactly the W3C
``traceparent`` (and optional ``tracestate``) for one request; any other header
name, or a malformed value, is refused before anything is sent. Without the
argument the request, its headers, and its payload are exactly as before.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import httpx

from ..sse import SSEDecodeError, SSEJSONDecoder


TRACE_HEADERS = ("traceparent", "tracestate")
_TRACEPARENT = re.compile(r"00-[0-9a-f]{32}-[0-9a-f]{16}-0[01]")


def trace_headers(headers: Mapping[str, str] | None) -> dict[str, str] | None:
    """The W3C headers a caller may add to one request (module docstring); ``None`` stays ``None``."""
    if headers is None:
        return None
    if not isinstance(headers, Mapping) or set(headers) - set(TRACE_HEADERS) or "traceparent" not in headers:
        raise ValueError("only traceparent (and tracestate) may be propagated to the model server")
    parent, state = headers["traceparent"], headers.get("tracestate")
    if not isinstance(parent, str) or not _TRACEPARENT.fullmatch(parent) or parent[3:35] == "0" * 32 or (
            parent[36:52] == "0" * 16):
        raise ValueError("traceparent must be a valid W3C version-00 value")
    if state is not None and (not isinstance(state, str) or len(state) > 512 or any(
            ord(char) < 0x20 or ord(char) > 0x7E for char in state)):
        raise ValueError("tracestate must be at most 512 printable ASCII characters")
    return {name: headers[name] for name in TRACE_HEADERS if name in headers}


class LlamaCppError(RuntimeError):
    """Base class for every failure talking to llama-server."""


class LlamaCppConnectionError(LlamaCppError):
    """The server could not be reached (not started, crashed, wrong port)."""


class LlamaCppTimeoutError(LlamaCppError):
    """The server took longer than the client timeout."""


class LlamaCppResponseError(LlamaCppError):
    """An HTTP error status, or a body that is not the JSON object expected."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response_body: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response_body = response_body


class CompletionTruncatedError(LlamaCppError):
    """Generation stopped at ``max_tokens``; ``response`` keeps what was produced."""

    def __init__(self, response: dict[str, Any]) -> None:
        super().__init__("Completion stopped at the requested token limit")
        self.response = response


class LlamaCppClient:
    """A thread-safe, connection-pooling client; one instance can serve every worker."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        *,
        transport: httpx.BaseTransport | None = None,
        cache_prompt: bool | None = None,
    ) -> None:
        if not base_url.strip():
            raise ValueError("base_url must not be empty")
        if not api_key:
            raise ValueError("api_key must not be empty")
        if timeout <= 0:
            raise ValueError("timeout must be positive")

        if cache_prompt is not None and not isinstance(cache_prompt, bool):
            raise ValueError("cache_prompt must be a boolean or None")
        self.cache_prompt = cache_prompt
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    def __enter__(self) -> LlamaCppClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def health(self) -> dict[str, Any]:
        """``GET /health``; llama-server answers 503 while the model is still loading."""
        return self._request("GET", "/health")

    def slots(self) -> list[dict[str, Any]]:
        """``GET /slots``: each slot's id and state (an HTTP error where the build disables the endpoint)."""
        payload = self._request("GET", "/slots", allow_list=True)
        if not isinstance(payload, list) or not all(isinstance(item, dict) for item in payload):
            raise LlamaCppResponseError("llama.cpp /slots did not return a list of objects")
        return payload

    def slot_action(self, id_slot: int, action: str, filename: str | None = None) -> dict[str, Any]:
        """``POST /slots/{id}?action=...``: save or restore a slot's KV cache by file name (under the server's
        ``--slot-save-path``), or erase it. The name is a plain file name, never a path."""
        if isinstance(id_slot, bool) or not isinstance(id_slot, int) or id_slot < 0:
            raise ValueError("id_slot must be a non-negative integer")
        if action not in ("save", "restore", "erase"):
            raise ValueError("action must be save, restore, or erase")
        body = None
        if action != "erase":
            if not filename or "/" in filename or "\\" in filename or filename.startswith("."):
                raise ValueError("a slot file name must be a plain, non-hidden file name")
            body = {"filename": filename}
        return self._request("POST", f"/slots/{id_slot}", params={"action": action}, json=body)

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.6,
        grammar: str | None = None,
        seed: int | None = None,
        id_slot: int | None = None,
        cache_prompt: bool | None = None,
        timeout: float | None = None,
        lora: Sequence[Mapping[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """One non-streaming completion. Raises ``CompletionTruncatedError`` at the token limit.

        ``id_slot`` pins the request to one llama-server slot and ``lora`` selects per-request
        adapter scales; each is sent only when given. ``headers`` carries W3C trace context only.
        """
        extra = trace_headers(headers)
        response = self._request(
            "POST",
            "/completion",
            **({"timeout": timeout} if timeout is not None else {}),
            **({"headers": extra} if extra is not None else {}),
            json=self._completion_payload(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                grammar=grammar,
                seed=seed,
                stream=False,
                id_slot=id_slot,
                cache_prompt=self.cache_prompt if cache_prompt is None else cache_prompt,
                lora=lora,
            ),
        )
        if self._is_truncated(response):
            raise CompletionTruncatedError(response)
        return response

    def stream_complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 128,
        temperature: float = 0.6,
        grammar: str | None = None,
        seed: int | None = None,
        id_slot: int | None = None,
        cache_prompt: bool | None = None,
        timeout: float | None = None,
        lora: Sequence[Mapping[str, Any]] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield each streamed event as it arrives.

        Raises ``CompletionTruncatedError`` after the last event if the token
        limit was hit; the error's response holds all the streamed content.
        ``headers`` carries W3C trace context only.
        """
        extra = trace_headers(headers)
        payload = self._completion_payload(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            grammar=grammar,
            seed=seed,
            stream=True,
            id_slot=id_slot,
            cache_prompt=self.cache_prompt if cache_prompt is None else cache_prompt,
            lora=lora,
        )
        # The terminal event (stop=true) carries timings and the stop reason; content arrives
        # in pieces before it, so it is collected for a truncation error.
        terminal: dict[str, Any] | None = None
        content_parts: list[str] = []
        try:
            options: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
            if extra is not None:
                options["headers"] = extra
            with self._client.stream("POST", "/completion", json=payload, **options) as response:
                self._raise_for_status(response)
                decoder = SSEJSONDecoder()
                for chunk in response.iter_bytes():
                    for event in decoder.feed(chunk):
                        terminal = self._process_stream_event(event, content_parts)
                        yield event
                for event in decoder.finish():
                    terminal = self._process_stream_event(event, content_parts)
                    yield event
        except httpx.TimeoutException as exc:
            raise LlamaCppTimeoutError("llama.cpp streaming completion timed out") from exc
        except httpx.RequestError as exc:
            raise LlamaCppConnectionError("llama.cpp streaming connection failed") from exc
        except SSEDecodeError as exc:
            raise LlamaCppResponseError(str(exc)) from exc

        if terminal is None:
            raise LlamaCppResponseError("llama.cpp stream ended without a terminal event")
        if self._is_truncated(terminal):
            response = dict(terminal)
            response["content"] = "".join(content_parts)
            raise CompletionTruncatedError(response)

    # Every event must have string content and a boolean stop flag; returns the event if it is the last.
    def _process_stream_event(
        self,
        event: dict[str, Any],
        content_parts: list[str],
    ) -> dict[str, Any] | None:
        if not isinstance(event.get("content"), str):
            raise LlamaCppResponseError("Streaming event is missing string content")
        if not isinstance(event.get("stop"), bool):
            raise LlamaCppResponseError("Streaming event is missing boolean stop")
        content_parts.append(event["content"])
        return event if event["stop"] else None

    @staticmethod
    def _completion_payload(
        prompt: str,
        *,
        max_tokens: int,
        temperature: float,
        grammar: str | None,
        seed: int | None,
        stream: bool,
        id_slot: int | None = None,
        cache_prompt: bool | None = None,
        lora: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if temperature < 0:
            raise ValueError("temperature must not be negative")

        # llama.cpp's names: n_predict is the token limit. A grammar constrains sampling to GBNF.
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        if grammar is not None:
            payload["grammar"] = grammar
        if seed is not None:
            payload["seed"] = seed
        if id_slot is not None:
            if isinstance(id_slot, bool) or not isinstance(id_slot, int) or id_slot < 0:
                raise ValueError("id_slot must be a non-negative integer")
            payload["id_slot"] = id_slot
        if cache_prompt is not None:
            payload["cache_prompt"] = bool(cache_prompt)
        if lora is not None:
            payload["lora"] = LlamaCppClient._lora_payload(lora)
        return payload

    @staticmethod
    def _lora_payload(lora: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        # Startup-declared adapter ids (from GET /lora-adapters) with finite non-negative scales, each id once.
        if isinstance(lora, (str, bytes, Mapping)) or not isinstance(lora, Sequence):
            raise ValueError("lora must be a list of {id, scale} objects")
        entries: list[dict[str, Any]] = []
        for item in lora:
            if not isinstance(item, Mapping) or set(item) != {"id", "scale"}:
                raise ValueError("each lora entry has exactly id and scale")
            adapter, scale = item["id"], item["scale"]
            if isinstance(adapter, bool) or not isinstance(adapter, int) or adapter < 0:
                raise ValueError("a lora id must be a non-negative integer")
            if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale < 0:
                raise ValueError("a lora scale must be a finite non-negative number")
            entries.append({"id": adapter, "scale": float(scale)})
        if len({entry["id"] for entry in entries}) != len(entries):
            raise ValueError("each lora id may appear once")
        return entries

    @staticmethod
    def _is_truncated(response: dict[str, Any]) -> bool:
        # llama.cpp has reported this three ways across releases; newer ones send "truncated".
        if "truncated" in response:
            return response["truncated"] is True
        return response.get("stopped_limit") is True or response.get("stop_type") == "limit"

    # One JSON request, with transport errors mapped to the LlamaCppError subclasses above.
    def _request(self, method: str, path: str, *, allow_list: bool = False, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise LlamaCppTimeoutError(f"llama.cpp {method} {path} timed out") from exc
        except httpx.RequestError as exc:
            raise LlamaCppConnectionError(
                f"Could not connect to llama.cpp for {method} {path}"
            ) from exc

        self._raise_for_status(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise LlamaCppResponseError(
                "llama.cpp returned a non-JSON response",
                status_code=response.status_code,
                response_body=response.text,
            ) from exc

        if not isinstance(payload, dict) and not (allow_list and isinstance(payload, list)):
            raise LlamaCppResponseError(
                "llama.cpp returned a JSON value instead of an object",
                status_code=response.status_code,
                response_body=response.text,
            )
        return payload

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # A streamed response has not read its body yet; read it so the error can quote it.
            if not response.is_closed and not hasattr(response, "_content"):
                response.read()
            body = response.text
            raise LlamaCppResponseError(
                f"llama.cpp returned HTTP {response.status_code}: {body[:500]}",
                status_code=response.status_code,
                response_body=body,
            ) from exc
