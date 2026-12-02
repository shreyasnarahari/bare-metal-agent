"""Safe streaming plan intake: bounded incremental node extraction that can never cause an early effect.

``NodeStreamExtractor`` is a small JSON lexer/parser for one PlanIR response.
It follows object/array nesting, string escapes (``\\uXXXX`` included), and
scalars, finds the top-level ``nodes`` array, and emits a node only after its
complete closing ``}`` and only once that node's exact text parses as strict
JSON. Chunks may split anything (a key, an escape, a multi-byte character, a
number); the extractor buffers only the current node, under a per-node and a
total byte ceiling. The error kinds are separate:

- ``stream_syntax``: an impossible character for the current position, a
  mismatched bracket, a bad scalar, or text after the top-level object;
- ``stream_truncated``: the stream ended inside a value (or before one);
- ``stream_too_large``: a node or the whole response passed its ceiling;
- ``stream_missing_terminal``: the transport ended without its terminal event
  (Toolsmith's ``[DONE]`` or a final chunk) even though the JSON closed.

Final schema failure is not the extractor's: Toolsmith validates the complete
response at the end and PlanCheck judges the plan.

``StreamingIntake`` turns each extracted node into a **provisional** node
(``Node.from_dict`` plus a hash; malformed nodes are counted, never queued) and
may prepare inert data for it (for example a context charter), but it has no
way to run anything: there is no dispatch method. Provisional nodes become real
only through ``promote(committed_plan)`` after final Toolsmith validation,
complete PlanCheck (cycles and forward refs included), whole-plan policy
preflight, and ``plan_committed``; ``promote`` keeps only the provisional nodes
that equal the committed plan's node at the same index. Any final error calls
``discard``: every provisional node is dropped, and the record keeps only their
hashes. ``StreamingPlannerModel`` is the planner model that tees streamed
content deltas into an intake while Toolsmith still aggregates and validates
the whole response exactly as before.

This overlaps parsing and preparation with generation; it does not overlap
execution with generation, which the global barrier forbids.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from toolsmith.api import APIError
from toolsmith.backends import LlamaCppError
from toolsmith.deltas import aggregate_chunks
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .artifacts import value_sha256
from .plan_schema import compile_plan_grammar
from .planir import MAX_PLAN_BYTES, Node, Plan, PlanIRError, utf8_len
from .planner import ZERO_USAGE, CallKey, ModelReply, ToolsmithPlannerModel, _sha

DEFAULT_MAX_NODE_BYTES = 16 * 1024
STREAM_ERRORS = ("stream_syntax", "stream_truncated", "stream_too_large", "stream_missing_terminal")
_NUMBER = re.compile(r"-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?")
_LITERALS = ("true", "false", "null")
_SCALAR_START = frozenset("-0123456789tfn")
_SCALAR_CHARS = frozenset("-+.0123456789eEtrufalsn")
_WHITESPACE = frozenset(" \t\r\n")


class StreamError(ValueError):
    """The streamed PlanIR text cannot be a complete, bounded JSON object; ``code`` is one of ``STREAM_ERRORS``."""

    def __init__(self, code: str, message: str, *, offset: int | None = None) -> None:
        if code not in STREAM_ERRORS:
            raise ValueError(f"unknown stream error {code!r}")
        super().__init__(f"{code}: {message}" + (f" (at character {offset})" if offset is not None else ""))
        self.code = code
        self.offset = offset


@dataclass
class _Frame:
    kind: str  # "object" | "array"
    expect: str  # object: key|colon|value|comma ; array: value|comma (value-or-end right after "[")
    nodes: bool = False  # the top-level "nodes" array
    key: str | None = None
    empty: bool = True


class NodeStreamExtractor:
    """Feed text chunks; get back ``(index, node_dict)`` for every node whose closing brace has arrived."""

    def __init__(self, *, max_node_bytes: int = DEFAULT_MAX_NODE_BYTES, max_total_bytes: int = MAX_PLAN_BYTES) -> None:
        if max_node_bytes < 1 or max_total_bytes < 1:
            raise ValueError("stream ceilings are positive")
        self.max_node_bytes = max_node_bytes
        self.max_total_bytes = max_total_bytes
        self._stack: list[_Frame] = []
        self._offset = 0
        self._bytes = 0
        self._in_string = False
        self._escape = False
        self._unicode = 0
        self._string: list[str] = []
        self._string_is_key = False
        self._scalar: list[str] = []
        self._node: list[str] | None = None
        self._node_bytes = 0
        self._node_index = 0
        self._started = False
        self._finished = False
        self._failed: StreamError | None = None
        self.emitted = 0

    @property
    def finished(self) -> bool:
        """The top-level object has closed."""
        return self._finished

    def _fail(self, code: str, message: str) -> StreamError:
        self._failed = StreamError(code, message, offset=self._offset)
        return self._failed

    def feed(self, text: str) -> list[tuple[int, dict[str, Any]]]:
        if self._failed is not None:
            raise self._failed
        if not isinstance(text, str):
            raise TypeError("the extractor reads text")
        self._bytes += utf8_len(text)
        if self._bytes > self.max_total_bytes:
            raise self._fail("stream_too_large", f"the response passed {self.max_total_bytes} bytes")
        emitted: list[tuple[int, dict[str, Any]]] = []
        for character in text:
            node = self._step(character)
            if node is not None:
                emitted.append(node)
            self._offset += 1
        return emitted

    def close(self) -> None:
        """The stream ended: anything incomplete is ``stream_truncated``."""
        if self._failed is not None:
            raise self._failed
        if self._scalar and not self._stack:
            raise self._fail("stream_syntax", "a top-level value must be an object")
        if self._scalar:
            self._end_scalar()
        if not self._finished:
            raise self._fail("stream_truncated", "the stream ended before the plan object closed")

    # The state machine

    def _capture(self, character: str) -> None:
        if self._node is not None:
            self._node.append(character)
            self._node_bytes += utf8_len(character)
            if self._node_bytes > self.max_node_bytes:
                raise self._fail("stream_too_large", f"a node passed {self.max_node_bytes} bytes")

    def _step(self, character: str) -> tuple[int, dict[str, Any]] | None:
        if self._in_string:
            self._capture(character)
            self._string_char(character)
            return None
        if self._scalar:
            if character in _SCALAR_CHARS:
                self._capture(character)
                self._scalar.append(character)
                return None
            self._end_scalar()
        if self._finished:
            if character in _WHITESPACE:
                return None
            raise self._fail("stream_syntax", "text after the top-level object")
        if character in _WHITESPACE:
            self._capture(character)
            return None
        if not self._stack:
            if self._started:
                raise self._fail("stream_syntax", "text after the top-level object")
            if character != "{":
                raise self._fail("stream_syntax", "the response must be one JSON object")
            self._started = True
            self._stack.append(_Frame("object", "key"))
            return None
        frame = self._stack[-1]
        if character == '"':
            if frame.kind == "object" and frame.expect == "key":
                self._open_string(key=True)
            elif frame.expect == "value":
                self._value_starts()
                self._open_string(key=False)
            else:
                raise self._fail("stream_syntax", "a string where it cannot start")
            self._capture(character)
            return None
        if character in "{[":
            if frame.expect != "value":
                raise self._fail("stream_syntax", f"{character!r} where a value cannot start")
            self._value_starts()
            nodes_array = character == "[" and len(self._stack) == 1 and frame.key == "nodes"
            starts_node = character == "{" and frame.kind == "array" and frame.nodes
            if starts_node:
                self._node, self._node_bytes = [], 0
            self._capture(character)
            self._stack.append(_Frame("object", "key") if character == "{" else _Frame("array", "value", nodes=nodes_array))
            return None
        if character in "}]":
            expected_kind = "object" if character == "}" else "array"
            if frame.kind != expected_kind:
                raise self._fail("stream_syntax", f"{character!r} closes a {frame.kind}")
            closable = frame.expect == "comma" or (frame.empty and frame.expect in ("key", "value"))
            if not closable:
                raise self._fail("stream_syntax", f"{character!r} where a value is still expected")
            self._capture(character)
            self._stack.pop()
            emitted = None
            if character == "}" and self._stack and self._stack[-1].nodes and self._node is not None:
                emitted = self._emit_node()
            if not self._stack:
                self._finished = True
            else:
                self._stack[-1].expect = "comma"
            return emitted
        if character == ":":
            if frame.kind != "object" or frame.expect != "colon":
                raise self._fail("stream_syntax", "a ':' outside a key/value pair")
            self._capture(character)
            frame.expect = "value"
            return None
        if character == ",":
            if frame.expect != "comma":
                raise self._fail("stream_syntax", "a ',' where a value is expected")
            self._capture(character)
            frame.expect = "key" if frame.kind == "object" else "value"
            frame.empty = False
            frame.key = None if frame.kind == "object" else frame.key
            return None
        if character in _SCALAR_START:
            if frame.expect != "value":
                raise self._fail("stream_syntax", "a scalar where a value cannot start")
            self._value_starts()
            self._capture(character)
            self._scalar = [character]
            return None
        raise self._fail("stream_syntax", f"unexpected character {character!r}")

    def _value_starts(self) -> None:
        frame = self._stack[-1]
        frame.empty = False

    def _open_string(self, *, key: bool) -> None:
        self._in_string, self._escape, self._unicode = True, False, 0
        self._string, self._string_is_key = [], key

    def _string_char(self, character: str) -> None:
        if self._unicode:
            if character not in "0123456789abcdefABCDEF":
                raise self._fail("stream_syntax", "a \\u escape needs four hex digits")
            self._unicode -= 1
            return
        if self._escape:
            self._escape = False
            if character == "u":
                self._unicode = 4
            elif character not in '"\\/bfnrt':
                raise self._fail("stream_syntax", f"invalid escape \\{character}")
            if self._string_is_key:
                self._string.append("\\" + character)
            return
        if character == "\\":
            self._escape = True
            return
        if character == '"':
            self._in_string = False
            frame = self._stack[-1]
            if self._string_is_key:
                frame.key = "".join(self._string)
                frame.expect = "colon"
            else:
                frame.expect = "comma"
            return
        if ord(character) < 0x20:
            raise self._fail("stream_syntax", "a control character inside a string")
        if self._string_is_key:
            self._string.append(character)

    def _end_scalar(self) -> None:
        text = "".join(self._scalar)
        self._scalar = []
        if not (_NUMBER.fullmatch(text) or text in _LITERALS):
            raise self._fail("stream_syntax", f"{text[:16]!r} is not a JSON scalar")
        self._stack[-1].expect = "comma"

    def _emit_node(self) -> tuple[int, dict[str, Any]]:
        text = "".join(self._node or ())
        self._node = None
        try:
            value = strict_json_loads(text)
        except StrictJSONError:
            raise self._fail("stream_syntax", "a closed node is not strict JSON") from None
        if not isinstance(value, dict):
            raise self._fail("stream_syntax", "a node must be an object")
        index = self._node_index
        self._node_index += 1
        self.emitted += 1
        return index, value


@dataclass(frozen=True)
class ProvisionalNode:
    """A node seen in the stream before the plan was committed: inert data, never runnable."""

    index: int
    node: Node
    node_sha256: str
    bytes: int
    prepared: Any = None

    def record(self) -> dict[str, Any]:
        return {"index": self.index, "node_id": self.node.id, "node_sha256": self.node_sha256, "bytes": self.bytes,
                "provisional": True}


class StreamingIntake:
    """Provisional queue for one streamed planner call (module docstring). Thread-safe; never executes anything."""

    def __init__(self, *, prepare: Callable[[Node], Any] | None = None, sink: Callable[[dict[str, Any]], Any] | None = None,
                 max_node_bytes: int = DEFAULT_MAX_NODE_BYTES, max_total_bytes: int = MAX_PLAN_BYTES) -> None:
        self.extractor = NodeStreamExtractor(max_node_bytes=max_node_bytes, max_total_bytes=max_total_bytes)
        self.prepare = prepare
        self.sink = sink
        self.state = "streaming"
        self.error: StreamError | None = None
        self.malformed = 0
        self.discarded: list[str] = []  # hashes of discarded provisional nodes
        self.discard_reason: str | None = None
        self._queue: list[ProvisionalNode] = []
        self._lock = threading.Lock()

    @property
    def provisional(self) -> tuple[ProvisionalNode, ...]:
        with self._lock:
            return tuple(self._queue)

    def on_delta(self, text: str) -> None:
        if self.state != "streaming" or self.error is not None:
            return
        try:
            nodes = self.extractor.feed(text)
        except StreamError as exc:
            self.error = exc
            return
        for index, value in nodes:
            try:
                node = Node.from_dict(value, f"/nodes/{index}")
            except PlanIRError:
                self.malformed += 1  # the final validation rejects the plan; nothing to prepare
                continue
            prepared = self.prepare(node) if self.prepare is not None else None
            item = ProvisionalNode(index, node, value_sha256(node.as_dict()),
                                   utf8_len(json.dumps(value, ensure_ascii=False, separators=(",", ":"))), prepared)
            with self._lock:
                self._queue.append(item)
            if self.sink is not None:
                self.sink(item.record())

    def finish(self, *, terminal: bool = True) -> StreamError | None:
        """The transport ended. Returns the stream error, if any (truncation and a missing terminal included)."""
        if self.error is None:
            try:
                self.extractor.close()
            except StreamError as exc:
                self.error = exc
        if self.error is None and not terminal:
            self.error = StreamError("stream_missing_terminal", "the stream ended without its terminal event")
        if self.state == "streaming":
            self.state = "closed"
        return self.error

    def discard(self, reason: str) -> int:
        """Drop every provisional node (any final error). Returns how many were dropped."""
        with self._lock:
            dropped = [item.node_sha256 for item in self._queue]
            self._queue.clear()
        self.discarded.extend(dropped)
        self.discard_reason = reason
        self.state = "discarded"
        return len(dropped)

    def promote(self, plan: Plan) -> list[ProvisionalNode]:
        """After ``plan_committed`` only: the provisional nodes identical to the committed plan's nodes."""
        if self.state == "discarded":
            return []
        committed = {index: value_sha256(node.as_dict()) for index, node in enumerate(plan.nodes)}
        with self._lock:
            kept = [item for item in self._queue if committed.get(item.index) == item.node_sha256]
            dropped = [item.node_sha256 for item in self._queue if committed.get(item.index) != item.node_sha256]
            self._queue.clear()
        self.discarded.extend(dropped)
        self.state = "committed"
        return kept

    def summary(self) -> dict[str, Any]:
        return {"state": self.state, "emitted": self.extractor.emitted, "malformed": self.malformed,
                "discarded": len(self.discarded), "discard_reason": self.discard_reason,
                "error": self.error.code if self.error is not None else None}


class StreamingPlannerModel(ToolsmithPlannerModel):
    """``ToolsmithPlannerModel`` whose streamed plan calls also feed a ``StreamingIntake`` per call.

    ``intake_for(key)`` returns the intake for one call (or ``None``); the reply is built exactly as the base
    class builds it, from Toolsmith's aggregated, end-validated stream. A stream error the intake saw is noted on
    the intake; the reply's own status still comes from Toolsmith, so final validation is never bypassed.
    """

    def __init__(self, service: Any, *, intake_for: Callable[[CallKey], StreamingIntake | None],
                 max_content_bytes: int = MAX_PLAN_BYTES) -> None:
        super().__init__(service, max_content_bytes=max_content_bytes)
        self.intake_for = intake_for
        self.intakes: list[tuple[CallKey, StreamingIntake]] = []

    def call(self, request: Any, *, key: CallKey, id_slot: int | None, stream: bool) -> ModelReply:
        intake = self.intake_for(key) if stream else None
        if intake is None:
            return super().call(request, key=key, id_slot=id_slot, stream=stream)
        self.intakes.append((key, intake))
        try:
            return self._stream_into(request, id_slot, intake)
        except APIError as exc:
            intake.finish(terminal=False)
            return self._api_error(exc)
        except LlamaCppError as exc:
            from steadyhand.client import backend_error_code

            intake.finish(terminal=False)
            return ModelReply("unavailable", None, None, 0, dict(ZERO_USAGE), None, backend_error_code(exc))

    def _stream_into(self, request: Any, id_slot: int | None, intake: StreamingIntake) -> ModelReply:
        streamed = request.model_copy(update={"stream": True, "stream_options": {"include_usage": True}})
        lines = self.service.chat_stream(streamed, id_slot=id_slot) if id_slot is not None else self.service.chat_stream(streamed)
        chunks, error, terminal = [], None, False
        for line in lines:
            payload = line[len("data: "):].strip() if line.startswith("data: ") else line.strip()
            if not payload:
                continue
            if payload == "[DONE]":
                terminal = True
                continue
            event = json.loads(payload)
            if "error" in event:
                error = event["error"]
                continue
            chunks.append(event)
            for choice in event.get("choices") or ():
                content = (choice.get("delta") or {}).get("content")
                if isinstance(content, str) and content:
                    intake.on_delta(content)
        intake.finish(terminal=terminal)
        aggregated = aggregate_chunks(chunks)
        usage = dict(aggregated.get("usage") or ZERO_USAGE)
        content = self._bound(aggregated["message"].get("content"))
        grammar = compile_plan_grammar(self.service.profile.protocol).sha256 if request.response_format else None
        if error is not None:
            code = str(error.get("code"))
            status = ("truncated" if code == "completion_truncated" else
                      "unavailable" if code in ("backend_error", "invalid_backend_response") else "invalid_output")
            return ModelReply(status, content, None, 0, usage, grammar, code)
        if not terminal:
            return ModelReply("unavailable", content, None, 0, usage, grammar, "stream_missing_terminal")
        return ModelReply("ok", content, _sha(aggregated["message"].get("reasoning_content")), 0, usage, grammar, None)


def intake_records(intake: StreamingIntake) -> list[Mapping[str, Any]]:
    return [item.record() for item in intake.provisional]


__all__ = [
    "DEFAULT_MAX_NODE_BYTES",
    "NodeStreamExtractor",
    "ProvisionalNode",
    "STREAM_ERRORS",
    "StreamError",
    "StreamingIntake",
    "StreamingPlannerModel",
    "intake_records",
]
