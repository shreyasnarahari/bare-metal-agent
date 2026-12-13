"""Bounded, immutable message envelopes with derived, idempotent ids.

``MessageEnvelope`` has exactly::

    version, message_id, team_id, sender, recipient, kind,
    correlation_id, causation_id, parent_message_id, attempt,
    sender_seq, ledger_version, trust, payload, payload_sha256

- ``message_id`` is derived from ``(team_id, sender, attempt, sender_seq, kind,
  payload_sha256)``, so a transport retry of the same send is the same message
  and is deduplicated, never delivered twice to an actor. ``sha256`` hashes the
  whole envelope; an ``ack`` names that accepted message hash (and its id),
  never merely a correlation id.
- Part 1 validates the envelope and system fields, the closed control payloads
  (``cancel``, ``failure``, ``ack``), and bounded opaque JSON-object payloads
  for every other kind; part 2 adds the closed Brief/Result payload schemas.
- Payloads are capped (``MAX_PAYLOAD_BYTES`` of canonical JSON, at most
  ``MAX_PAYLOAD_DEPTH`` deep, at most ``MAX_PAYLOAD_KEYS`` keys per object) and a
  smaller per-team cap can only tighten it. Forbidden keys (prompts, reasoning,
  credentials, environment dumps, headers) and secret-like values are refused,
  so they never reach a mailbox, journal, checkpoint, or log. Journals record
  only payload hashes and sizes.
- Telltale (opt-in) may add one optional field, ``trace_context``, versioned on
  its own (``{"version": 1, "traceparent": ..., "tracestate": ...}``, W3C values
  only). It is not part of the payload, it is excluded from the derived
  ``message_id`` (a retry is the same message whatever its context), and it is
  included in ``sha256`` (integrity). An envelope without it has exactly the
  legacy fields, bytes, id, and hash, and ``from_dict`` reads both forms.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from waypoint.journal import FORBIDDEN_KEYS
from waypoint.tasks import find_secrets

from .types import (
    CORRELATION_ID,
    FAILURE_CODES,
    KERNEL,
    MESSAGE_ID,
    MESSAGE_VERSION,
    TEAM_ID,
    Lane,
    MessageKind,
    SwitchboardError,
    Trust,
    check_agent_id,
    check_count,
    check_sha256,
    check_text,
    lane_for,
)

MAX_PAYLOAD_BYTES = 16 * 1024  # the hard cap; a team may only lower it
MAX_PAYLOAD_DEPTH = 8
MAX_PAYLOAD_KEYS = 64
MAX_ENVELOPE_BYTES = MAX_PAYLOAD_BYTES + 4 * 1024
ACK_DISPOSITIONS = ("handled", "discarded_terminal", "cancelled")
ENVELOPE_FIELDS = ("version", "message_id", "team_id", "sender", "recipient", "kind", "correlation_id",
                   "causation_id", "parent_message_id", "attempt", "sender_seq", "ledger_version", "trust", "payload",
                   "payload_sha256")
TRACE_CONTEXT_FIELD = "trace_context"
TRACE_CONTEXT_VERSION = 1
_TRACEPARENT = re.compile(r"00-[0-9a-f]{32}-[0-9a-f]{16}-0[01]")


def check_trace_context(value: Any) -> dict[str, Any]:
    """The versioned optional W3C context block; ``MessageError`` names the bad part."""
    if not isinstance(value, Mapping) or set(value) - {"version", "traceparent", "tracestate"} or (
            {"version", "traceparent"} - set(value)):
        raise MessageError("trace_context is {version, traceparent[, tracestate]}", field=TRACE_CONTEXT_FIELD)
    if value["version"] != TRACE_CONTEXT_VERSION:
        raise MessageError(f"trace_context version must be {TRACE_CONTEXT_VERSION}", field=f"{TRACE_CONTEXT_FIELD}/version")
    parent = value["traceparent"]
    if not isinstance(parent, str) or not _TRACEPARENT.fullmatch(parent) or parent[3:35] == "0" * 32 or (
            parent[36:52] == "0" * 16):
        raise MessageError("traceparent must be a valid W3C version-00 value", field=f"{TRACE_CONTEXT_FIELD}/traceparent")
    state = value.get("tracestate")
    if "tracestate" in value and (not isinstance(state, str) or not state or len(state) > 512 or any(
            ord(char) < 0x20 or ord(char) > 0x7E for char in state)):
        raise MessageError("tracestate must be 1-512 printable ASCII characters", field=f"{TRACE_CONTEXT_FIELD}/tracestate")
    return dict(value)


class MessageError(SwitchboardError):
    """An envelope or payload breaks a rule (names the field)."""


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _walk(value: Any, depth: int, path: str) -> None:
    if depth > MAX_PAYLOAD_DEPTH:
        raise MessageError(f"payload nests deeper than {MAX_PAYLOAD_DEPTH}", field=f"payload{path}")
    if isinstance(value, Mapping):
        if len(value) > MAX_PAYLOAD_KEYS:
            raise MessageError(f"an object has more than {MAX_PAYLOAD_KEYS} keys", field=f"payload{path}")
        for key, item in value.items():
            if not isinstance(key, str):
                raise MessageError("payload keys are strings", field=f"payload{path}")
            if key.lower() in FORBIDDEN_KEYS:
                raise MessageError("forbidden key in a payload (prompts, reasoning, credentials, headers, env)",
                                   field=f"payload{path}/{key}")
            _walk(item, depth + 1, f"{path}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk(item, depth + 1, f"{path}/{index}")
    elif value is not None and not isinstance(value, (str, int, float, bool)):
        raise MessageError(f"payload values are JSON ({type(value).__name__} is not)", field=f"payload{path}")


def check_payload(payload: Any, *, limit: int = MAX_PAYLOAD_BYTES) -> int:
    """The canonical byte size of a valid payload (a bounded JSON object without secrets or forbidden keys)."""
    if not 1 <= limit <= MAX_PAYLOAD_BYTES:
        raise MessageError(f"a payload cap must be in [1, {MAX_PAYLOAD_BYTES}]", field="payload_limit")
    if not isinstance(payload, Mapping):
        raise MessageError("a payload is a JSON object", field="payload")
    _walk(payload, 0, "")
    try:
        encoded = canonical_bytes(payload)
    except (TypeError, ValueError) as exc:
        raise MessageError(f"payload is not canonical JSON: {exc}", field="payload") from None
    if len(encoded) > limit:
        raise MessageError(f"payload is {len(encoded)} bytes; the cap is {limit}", field="payload")
    if find_secrets(encoded.decode("utf-8")):
        raise MessageError("secret-like value in a payload", field="payload")
    return len(encoded)


def derive_message_id(team_id: str, sender: str, attempt: int, sender_seq: int, kind: str, payload_sha256: str) -> str:
    return "msg_" + canonical_hash({"team_id": team_id, "sender": sender, "attempt": attempt, "sender_seq": sender_seq,
                                    "kind": kind, "payload_sha256": payload_sha256})[:32]


def _check_kind_payload(kind: MessageKind, payload: Mapping[str, Any], causation_id: str | None) -> None:
    if kind is MessageKind.ACK:
        if set(payload) != {"acked_message_id", "acked_sha256", "disposition"}:
            raise MessageError("an ack payload is exactly {acked_message_id, acked_sha256, disposition}",
                               field="payload")
        if not isinstance(payload["acked_message_id"], str) or not MESSAGE_ID.fullmatch(payload["acked_message_id"]):
            raise MessageError("acked_message_id must be a message id", field="payload/acked_message_id")
        check_sha256(payload["acked_sha256"], "payload/acked_sha256")
        if payload["disposition"] not in ACK_DISPOSITIONS:
            raise MessageError(f"ack disposition must be one of {ACK_DISPOSITIONS}", field="payload/disposition")
        if causation_id != payload["acked_message_id"]:
            raise MessageError("an ack's causation_id is the acked message id", field="causation_id")
    elif kind is MessageKind.CANCEL:
        if set(payload) != {"reason"}:
            raise MessageError("a cancel payload is exactly {reason}", field="payload")
        check_text(payload["reason"], "payload/reason", nullable=False)
    elif kind in (MessageKind.BRIEF, MessageKind.RESULT) and {"version", "brief_id"} <= set(payload):
        from .briefs import Brief, BriefError, Result

        try:
            (Brief if kind is MessageKind.BRIEF else Result)(payload)
        except BriefError as exc:
            raise MessageError(exc.message, field="payload" + (exc.field or "/")) from None
    elif kind is MessageKind.FAILURE:
        if set(payload) != {"agent_id", "code", "reason"}:
            raise MessageError("a failure payload is exactly {agent_id, code, reason}", field="payload")
        check_agent_id(payload["agent_id"], field="payload/agent_id")
        if payload["code"] not in FAILURE_CODES:
            raise MessageError(f"unknown failure code {payload['code']!r}", field="payload/code")
        check_text(payload["reason"], "payload/reason", nullable=True)


@dataclass(frozen=True)
class MessageEnvelope:
    """One immutable message (module docstring). Construct with ``build_message``; ``from_dict`` re-validates."""

    version: int
    message_id: str
    team_id: str
    sender: str
    recipient: str
    kind: str
    correlation_id: str | None
    causation_id: str | None
    parent_message_id: str | None
    attempt: int
    sender_seq: int
    ledger_version: int
    trust: str
    payload: Mapping[str, Any]
    payload_sha256: str
    trace_context: Mapping[str, Any] | None = None  # Telltale only (module docstring)

    def __post_init__(self) -> None:
        if self.version != MESSAGE_VERSION:
            raise MessageError(f"message version {self.version!r} is not {MESSAGE_VERSION}", field="version")
        if not isinstance(self.team_id, str) or not TEAM_ID.fullmatch(self.team_id):
            raise MessageError("team_id is team_ and 24 hex digits", field="team_id")
        check_agent_id(self.sender, field="sender", allow_kernel=True)
        check_agent_id(self.recipient, field="recipient", allow_kernel=True)
        try:
            kind = MessageKind(self.kind)
        except ValueError:
            raise MessageError(f"unknown message kind {self.kind!r}", field="kind") from None
        if self.sender == self.recipient:
            raise MessageError("an agent never messages itself", field="recipient")
        if self.recipient == KERNEL and kind is not MessageKind.ACK:
            raise MessageError("only an ack may be addressed to the kernel", field="recipient")
        if self.correlation_id is not None and (not isinstance(self.correlation_id, str)
                                                or not CORRELATION_ID.fullmatch(self.correlation_id)):
            raise MessageError("correlation_id is a short slug or null", field="correlation_id")
        for name in ("causation_id", "parent_message_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not MESSAGE_ID.fullmatch(value)):
                raise MessageError(f"{name} is a message id or null", field=name)
        check_count(self.attempt, "attempt")
        check_count(self.sender_seq, "sender_seq")
        check_count(self.ledger_version, "ledger_version")
        try:
            Trust(self.trust)
        except ValueError:
            raise MessageError("trust is trusted or untrusted", field="trust") from None
        if kind is MessageKind.ACK and self.trust != Trust.TRUSTED.value:
            raise MessageError("acks are kernel-built and trusted", field="trust")
        check_payload(self.payload)
        if hashlib.sha256(canonical_bytes(self.payload)).hexdigest() != self.payload_sha256:
            raise MessageError("payload_sha256 does not hash the payload", field="payload_sha256")
        if derive_message_id(self.team_id, self.sender, self.attempt, self.sender_seq, self.kind,
                             self.payload_sha256) != self.message_id:
            raise MessageError("message_id is not derived from team/sender/attempt/sender_seq/kind/payload hash",
                               field="message_id")
        _check_kind_payload(kind, self.payload, self.causation_id)
        if self.trace_context is not None:
            object.__setattr__(self, "trace_context", check_trace_context(self.trace_context))
        if self.size > MAX_ENVELOPE_BYTES:
            raise MessageError(f"envelope is {self.size} bytes; the cap is {MAX_ENVELOPE_BYTES}", field="envelope")

    @property
    def message_kind(self) -> MessageKind:
        return MessageKind(self.kind)

    @property
    def lane(self) -> Lane:
        return lane_for(self.kind)

    def as_dict(self) -> dict[str, Any]:
        value = {name: getattr(self, name) for name in ENVELOPE_FIELDS}
        value["payload"] = dict(self.payload)  # already canonical JSON (normalized by build_message or parsed)
        if self.trace_context is not None:
            value[TRACE_CONTEXT_FIELD] = dict(self.trace_context)
        return value

    @cached_property
    def _encoded(self) -> bytes:
        return canonical_bytes(self.as_dict())

    @property
    def size(self) -> int:
        """Bytes this envelope occupies in a mailbox (its canonical JSON)."""
        return len(self._encoded)

    @cached_property
    def sha256(self) -> str:
        return hashlib.sha256(self._encoded).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MessageEnvelope:
        if not isinstance(value, Mapping) or set(value) - {TRACE_CONTEXT_FIELD} != set(ENVELOPE_FIELDS):
            raise MessageError(f"an envelope has exactly the fields {list(ENVELOPE_FIELDS)} "
                               f"(and optionally {TRACE_CONTEXT_FIELD})", field="envelope")
        return cls(**{name: value[name] for name in ENVELOPE_FIELDS},
                   trace_context=value.get(TRACE_CONTEXT_FIELD))


def build_message(team_id: str, sender: str, recipient: str, kind: MessageKind | str, payload: Mapping[str, Any], *,
                  sender_seq: int, attempt: int = 0, correlation_id: str | None = None,
                  causation_id: str | None = None, parent_message_id: str | None = None, ledger_version: int = 0,
                  trust: Trust | str = Trust.UNTRUSTED, payload_limit: int = MAX_PAYLOAD_BYTES,
                  trace_context: Mapping[str, Any] | None = None) -> MessageEnvelope:
    """A validated envelope with its payload hash and derived id. ``payload_limit`` only tightens the hard cap.

    ``trace_context`` (Telltale) is the optional versioned W3C block; it never changes the derived id.
    """
    kind = MessageKind(kind)
    if not 1 <= payload_limit <= MAX_PAYLOAD_BYTES:
        raise MessageError(f"a payload cap must be in [1, {MAX_PAYLOAD_BYTES}]", field="payload_limit")
    if not isinstance(payload, Mapping):
        raise MessageError("a payload is a JSON object", field="payload")
    try:
        encoded = canonical_bytes(payload)
    except (TypeError, ValueError) as exc:
        raise MessageError(f"payload is not canonical JSON: {exc}", field="payload") from None
    if len(encoded) > payload_limit:
        raise MessageError(f"payload is {len(encoded)} bytes; the cap is {payload_limit}", field="payload")
    data = json.loads(encoded)
    payload_sha256 = hashlib.sha256(encoded).hexdigest()
    message_id = derive_message_id(team_id, sender, attempt, sender_seq, kind.value, payload_sha256)
    return MessageEnvelope(MESSAGE_VERSION, message_id, team_id, sender, recipient, kind.value, correlation_id,
                           causation_id, parent_message_id, attempt, sender_seq, ledger_version, Trust(trust).value,
                           data, payload_sha256,  # __post_init__ checks the hard cap, keys, depth, and secrets
                           trace_context)


def ack_for(message: MessageEnvelope, *, sender_seq: int, attempt: int = 0,
            disposition: str = "handled") -> MessageEnvelope:
    """The kernel-built ack the recipient of ``message`` returns to its sender, naming the accepted message hash."""
    return build_message(message.team_id, message.recipient, message.sender, MessageKind.ACK,
                         {"acked_message_id": message.message_id, "acked_sha256": message.sha256,
                          "disposition": disposition},
                         sender_seq=sender_seq, attempt=attempt, correlation_id=message.correlation_id,
                         causation_id=message.message_id, parent_message_id=message.message_id,
                         ledger_version=message.ledger_version, trust=Trust.TRUSTED)


__all__ = [
    "ACK_DISPOSITIONS",
    "ENVELOPE_FIELDS",
    "MAX_ENVELOPE_BYTES",
    "MAX_PAYLOAD_BYTES",
    "MAX_PAYLOAD_DEPTH",
    "MAX_PAYLOAD_KEYS",
    "MessageEnvelope",
    "MessageError",
    "TRACE_CONTEXT_FIELD",
    "TRACE_CONTEXT_VERSION",
    "ack_for",
    "build_message",
    "canonical_bytes",
    "check_payload",
    "check_trace_context",
    "derive_message_id",
]
