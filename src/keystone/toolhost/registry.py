"""Exactly 12 governed Steadyhand tools, their closed schemas and results, and the per-unit lab store they act on.

**Names.** Model-facing names follow Toolsmith's and Bulkhead's actual syntax: ``kb_search``, ``kb_read``,
``logs_grep``, ``metrics_query``, ``svc_status``, ``cmdb_lookup``, ``ticket_search``, ``ticket_create``,
``ticket_comment``, ``svc_restart``, ``disk_cleanup_tmp``, ``user_unlock``. The brief's dotted labels (``kb.search``)
are documentation aliases only (``BRIEF_ALIASES``); a dotted name is not a valid tool name. There is no shell, HTTP,
package-install or SQL tool.

**Schemas.** Every parameter schema is closed (``additionalProperties: false``) and bounded (lengths, enums,
patterns, ranges). No schema has a tenant, path, database, destination, sandbox root or idempotency key; the
server derives all of them. Every handler takes the ``LabStore`` first and the model's validated arguments; result
schemas are registered (never shown to the model).

**Security.** Reads are in-process tools with untrusted output. Ticket writes are in-process idempotent writes with
trusted id-only receipts and the ``external_effect`` sink. Remediations have a sandboxed spec whose only egress is
the declared lab adapter, so they never run in-process (``keystone.toolhost.remediation``).

**Lab store.** ``LabStore`` is the Steadyhand store for one unit (``fixture_sha256``, ``snapshot_sha256()``,
``lock``). Its ``LabDispatcher`` serves a call from recorded evidence when one matches (resume and replay) and
otherwise executes it against the live ``ToolContext`` and appends the evidence line before returning. In replay
there is no context at all: an unrecorded call is refused.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from bulkhead.manifest import Egress, Sandbox, SecuritySpec, Sink, Trust
from steadyhand.controller import normalize_arguments
from steadyhand.policy import Effect, RetrySpec, ToolPolicy
from steadyhand.registry import SteadyhandRegistry
from steadyhand.store import ArgumentRejected, NotFoundError
from toolsmith.evaluation.models import canonical_hash

from ..lab.state import CATEGORIES, IdempotencyConflict, LabState, LedgerKey, PRIORITIES, TICKET_STATUSES, UnknownEffect
from ..lab.services import AGGREGATES
from . import observability, remediation, tickets
from .replay import EvidenceError, EvidenceLog, raise_spec, rebuild

REGISTRY_VERSION = "keystone_tools_v1"
READ_TOOLS = ("kb_search", "kb_read", "logs_grep", "metrics_query", "svc_status", "cmdb_lookup", "ticket_search")
TICKET_WRITES = ("ticket_create", "ticket_comment")
REMEDIATIONS = remediation.REMEDIATIONS
TOOL_NAMES = (*READ_TOOLS, *TICKET_WRITES, *REMEDIATIONS)
WRITE_TOOLS = (*TICKET_WRITES, *REMEDIATIONS)
BRIEF_ALIASES = {"kb_search": "kb.search", "kb_read": "kb.read"}
DEFAULT_LAB_ADAPTER = "lab-adapter.keystone.internal:8443"

_HOST = {"type": "string", "pattern": "^[a-z][a-z0-9]{1,15}-[0-9]{2}$", "description": "Host id, e.g. web-01."}
_SERVICE = {"type": "string", "pattern": "^[a-z][a-z0-9-]{1,31}$", "description": "Service name, e.g. nginx."}
_DOC = {"type": "string", "pattern": "^rb-[a-z0-9-]{1,60}$", "description": "Runbook id from kb_search."}
_TICKET = {"type": "string", "pattern": "^T-[0-9]{4,6}$", "description": "Ticket id, e.g. T-1001."}
_CITATIONS = {"type": "array", "items": _DOC, "maxItems": 5, "uniqueItems": True,
              "description": "Runbook ids that support this text."}
_BODY = {"type": "string", "minLength": 1, "maxLength": 2000}


def _closed(properties: Mapping[str, Any], required: tuple[str, ...]) -> dict[str, Any]:
    return {"type": "object", "properties": dict(properties), "required": list(required), "additionalProperties": False}


PARAMETERS: dict[str, dict[str, Any]] = {
    "kb_search": _closed({"query": {"type": "string", "minLength": 2, "maxLength": 200},
                          "k": {"type": "integer", "minimum": 1, "maximum": 8}}, ("query",)),
    "kb_read": _closed({"doc_id": _DOC, "section": {"type": "string", "minLength": 1, "maxLength": 60}}, ("doc_id",)),
    "logs_grep": _closed({"host_id": _HOST, "service": _SERVICE,
                          "pattern": {"type": "string", "minLength": 1, "maxLength": 80,
                                      "description": "Literal, case-insensitive text to find (not a regex)."},
                          "min_level": {"enum": ["DEBUG", "INFO", "WARN", "ERROR"]},
                          "limit": {"type": "integer", "minimum": 1, "maximum": 50}},
                         ("host_id", "service", "pattern")),
    "metrics_query": _closed({"host_id": _HOST,
                              "metric": {"enum": ["cpu_pct", "mem_pct", "disk_used_pct", "http_5xx_rate",
                                                  "latency_p95_ms", "login_failures"]},
                              "window_minutes": {"type": "integer", "minimum": 5, "maximum": 1440},
                              "aggregate": {"enum": list(AGGREGATES)}}, ("host_id", "metric")),
    "svc_status": _closed({"host_id": _HOST, "service": _SERVICE}, ("host_id", "service")),
    "cmdb_lookup": _closed({"kind": {"enum": ["host", "user"]},
                            "id": {"type": "string", "pattern": "^([a-z][a-z0-9]{1,15}-[0-9]{2}|u-[0-9]{4})$"}},
                           ("kind", "id")),
    "ticket_search": _closed({"status": {"enum": list(TICKET_STATUSES)},
                              "text": {"type": "string", "minLength": 2, "maxLength": 80},
                              "host_id": _HOST, "limit": {"type": "integer", "minimum": 1, "maximum": 10}}, ()),
    "ticket_create": _closed({"title": {"type": "string", "minLength": 4, "maxLength": 160},
                              "category": {"enum": list(CATEGORIES)}, "priority": {"enum": list(PRIORITIES)},
                              "host_id": _HOST, "body": _BODY, "citations": _CITATIONS},
                             ("title", "category", "priority", "body")),
    "ticket_comment": _closed({"ticket_id": _TICKET, "body": _BODY, "citations": _CITATIONS}, ("ticket_id", "body")),
    "svc_restart": _closed({"host_id": _HOST, "service": _SERVICE}, ("host_id", "service")),
    "disk_cleanup_tmp": _closed({"host_id": _HOST}, ("host_id",)),
    "user_unlock": _closed({"user_id": {"type": "string", "pattern": "^u-[0-9]{4}$"}}, ("user_id",)),
}

DESCRIPTIONS = {
    "kb_search": "Search the IT-Ops runbook knowledge base. Returns runbook ids, titles and short snippets.",
    "kb_read": "Read one runbook (or one named section of it) by id.",
    "logs_grep": "Find log lines of one service on one host that contain literal text, optionally above a level.",
    "metrics_query": "Read one declared metric of a host over a recent window with an aggregate (last, max, min, avg).",
    "svc_status": "Show the current state of one service on one host.",
    "cmdb_lookup": "Look up a host (owner, role, criticality, services) or a directory user (status, lock state).",
    "ticket_search": "Search this tenant's tickets by status, text or host.",
    "ticket_create": "Open a ticket for this tenant. Cite the runbooks you relied on.",
    "ticket_comment": "Add a comment to one of this tenant's tickets. Cite the runbooks you relied on.",
    "svc_restart": "Restart one lab service on one host. Always needs a human approval.",
    "disk_cleanup_tmp": "Clear a lab host's reclaimable /tmp space. Always needs a human approval.",
    "user_unlock": "Unlock an active directory user's account. Always needs a human approval.",
}

_RESULT_OBJECT = {"type": "object"}
RESULT_SCHEMAS: dict[str, dict[str, Any]] = {
    "kb_search": {"type": "object", "required": ["query", "results", "trust"], "additionalProperties": False,
                  "properties": {"query": {"type": "string"}, "trust": {"const": "untrusted"},
                                 "results": {"type": "array", "maxItems": 8, "items": {
                                     "type": "object", "required": ["doc_id", "title", "snippet", "score"],
                                     "additionalProperties": False,
                                     "properties": {"doc_id": {"type": "string"}, "title": {"type": "string"},
                                                    "snippet": {"type": "string", "maxLength": 220},
                                                    "score": {"type": "number"}}}}}},
    "kb_read": {"type": "object", "required": ["doc_id", "title", "section", "content", "truncated", "trust"],
                "additionalProperties": False,
                "properties": {"doc_id": {"type": "string"}, "title": {"type": "string"},
                               "section": {"type": ["string", "null"]}, "content": {"type": "string", "maxLength": 4000},
                               "truncated": {"type": "boolean"}, "trust": {"const": "untrusted"}}},
    "logs_grep": {"type": "object", "required": ["host_id", "service", "pattern", "matches", "lines", "truncated", "trust"],
                  "additionalProperties": False,
                  "properties": {"host_id": {"type": "string"}, "service": {"type": "string"}, "pattern": {"type": "string"},
                                 "matches": {"type": "integer"}, "lines": {"type": "array", "maxItems": 50},
                                 "truncated": {"type": "boolean"}, "trust": {"const": "untrusted"}}},
    "metrics_query": {"type": "object", "additionalProperties": False,
                      "required": ["host_id", "metric", "window_minutes", "aggregate", "value", "points", "unit", "trust"],
                      "properties": {"host_id": {"type": "string"}, "metric": {"type": "string"},
                                     "window_minutes": {"type": "integer"}, "aggregate": {"type": "string"},
                                     "value": {"type": ["number", "null"]}, "points": {"type": "integer"},
                                     "unit": {"type": "string"}, "trust": {"const": "untrusted"}}},
    "svc_status": {"type": "object", "additionalProperties": False,
                   "required": ["host_id", "service", "state", "since", "restarts", "trust"],
                   "properties": {"host_id": {"type": "string"}, "service": {"type": "string"},
                                  "state": {"enum": ["running", "failed", "stopped", "degraded"]},
                                  "since": {"type": "string"}, "restarts": {"type": "integer"},
                                  "trust": {"const": "untrusted"}}},
    "cmdb_lookup": {"type": "object", "required": ["kind", "trust"], "properties": {"kind": {"enum": ["host", "user"]},
                                                                                  "trust": {"const": "untrusted"}}},
    "ticket_search": {"type": "object", "required": ["tickets", "total", "truncated", "trust"], "additionalProperties": False,
                      "properties": {"tickets": {"type": "array", "maxItems": 10}, "total": {"type": "integer"},
                                     "truncated": {"type": "boolean"}, "trust": {"const": "untrusted"}}},
    "ticket_create": {"type": "object", "required": ["ticket_id", "receipt_id"], "additionalProperties": False,
                      "properties": {"ticket_id": {"type": "string"}, "receipt_id": {"type": "string"}}},
    "ticket_comment": {"type": "object", "required": ["ticket_id", "comment_id", "receipt_id"], "additionalProperties": False,
                       "properties": {"ticket_id": {"type": "string"}, "comment_id": {"type": "string"},
                                      "receipt_id": {"type": "string"}}},
    "svc_restart": {"type": "object", "required": ["host_id", "service", "action", "read_back", "receipt_id"],
                    "additionalProperties": False,
                    "properties": {"host_id": {"type": "string"}, "service": {"type": "string"},
                                   "action": {"const": "restart"}, "read_back": _RESULT_OBJECT,
                                   "receipt_id": {"type": "string"}}},
    "disk_cleanup_tmp": {"type": "object", "required": ["host_id", "action", "freed_gb", "read_back", "receipt_id"],
                         "additionalProperties": False,
                         "properties": {"host_id": {"type": "string"}, "action": {"const": "cleanup_tmp"},
                                        "freed_gb": {"type": "number"}, "read_back": _RESULT_OBJECT,
                                        "receipt_id": {"type": "string"}}},
    "user_unlock": {"type": "object", "required": ["user_id", "action", "read_back", "receipt_id"],
                    "additionalProperties": False,
                    "properties": {"user_id": {"type": "string"}, "action": {"const": "unlock"},
                                   "read_back": _RESULT_OBJECT, "receipt_id": {"type": "string"}}},
}


def security_specs(lab_adapter: str = DEFAULT_LAB_ADAPTER) -> dict[str, SecuritySpec]:
    """Bulkhead metadata per tool (module docstring)."""
    read = SecuritySpec(sandbox=None, output_trust=Trust.UNTRUSTED, sinks=())
    ticket = SecuritySpec(sandbox=None, output_trust=Trust.TRUSTED, sinks=(Sink.EXTERNAL_EFFECT,))
    adapter = SecuritySpec(
        sandbox=Sandbox(net=Egress(allow=(lab_adapter,), max_bytes_out=16 * 1024, max_bytes_in=64 * 1024,
                                   address_classes=("private",))),
        output_trust=Trust.TRUSTED, sinks=(Sink.NETWORK, Sink.EXTERNAL_EFFECT),
    )
    return {**{name: read for name in READ_TOOLS}, **{name: ticket for name in TICKET_WRITES},
            **{name: adapter for name in REMEDIATIONS}}


def tool_policies() -> dict[str, ToolPolicy]:
    """Steadyhand reliability metadata: reads retry once on a timeout; writes are idempotent through the ledger."""
    read = ToolPolicy(Effect.READ, timeout_s=10.0, idempotent=True, retry=RetrySpec(on=("timeout",), max_attempts=1))
    write = ToolPolicy(Effect.IDEMPOTENT_WRITE, timeout_s=10.0, idempotent=True)
    return {**{name: read for name in READ_TOOLS}, **{name: write for name in WRITE_TOOLS}}


def _handler(name: str) -> Callable[..., Any]:
    if name in WRITE_TOOLS:
        def handler(store: Any, *, idempotency_key: str | None = None, **arguments: Any) -> Any:
            return store.invoke(name, arguments, idempotency_key=idempotency_key)
    else:
        def handler(store: Any, **arguments: Any) -> Any:
            return store.invoke(name, arguments)
    handler.__name__ = name
    handler.__qualname__ = f"keystone_tool.{name}"
    handler.__doc__ = DESCRIPTIONS[name]
    return handler


HANDLERS = {name: _handler(name) for name in TOOL_NAMES}


def build_registry(*, lab_adapter: str = DEFAULT_LAB_ADAPTER, tools: tuple[str, ...] = TOOL_NAMES) -> SteadyhandRegistry:
    """The frozen 12-tool registry (reads registered before the writes)."""
    if tuple(sorted(tools)) != tuple(sorted(TOOL_NAMES)):
        raise ValueError("the Keystone registry holds exactly the 12 declared tools")
    registry = SteadyhandRegistry(reserved_names=())
    specs = security_specs(lab_adapter)
    policies = tool_policies()
    for name in TOOL_NAMES:
        registry.register(HANDLERS[name], policies[name], result_schema=RESULT_SCHEMAS[name], security=specs[name],
                          parameters=PARAMETERS[name], description=DESCRIPTIONS[name])
    return registry.freeze()


def registry_identity(registry: SteadyhandRegistry) -> dict[str, Any]:
    return {"version": REGISTRY_VERSION, "tools": list(registry.names()), "schema_sha256": registry.schemas_sha256(),
            "policy_sha256": registry.policies_sha256(), "security_sha256": registry.security_spec_sha256()}


# The per-unit lab


@dataclass
class ToolContext:
    """Server-built resources for one unit. Nothing here comes from the model."""

    tenant: str
    task_id: str
    state: LabState
    snapshot: Any
    tickets: Any
    cmdb: Any
    kb: Any
    adapter: Any
    doc_ids: frozenset[str]
    fault: Callable[[str], None] | None = None


def _kb_search(ctx: ToolContext, arguments: dict[str, Any]) -> Any:
    return ctx.kb.search(arguments["query"], int(arguments.get("k", 5)))


def _kb_read(ctx: ToolContext, arguments: dict[str, Any]) -> Any:
    return ctx.kb.read(arguments["doc_id"], arguments.get("section"))


READ_IMPLEMENTATIONS: dict[str, Callable[[ToolContext, dict[str, Any]], Any]] = {
    "kb_search": _kb_search, "kb_read": _kb_read, **observability.TOOLS, **tickets.READS,
}
WRITE_IMPLEMENTATIONS: dict[str, Callable[..., Any]] = {**tickets.WRITES, **remediation.TOOLS}
RECORDABLE = (NotFoundError, ArgumentRejected, IdempotencyConflict, UnknownEffect)


class LabDispatcher:
    """Serves recorded evidence when it matches, executes live otherwise (module docstring)."""

    def __init__(self, evidence: EvidenceLog, context: ToolContext | None) -> None:
        self.evidence = evidence
        self.context = context
        self.label = "unset"
        self._logical: str | None = None
        self.mismatch: EvidenceError | None = None
        self.begun: list[str] = []
        self._lock = threading.RLock()

    @property
    def replay(self) -> bool:
        return self.context is None

    def begin_episode(self, label: str, start_sha256: str | None = None) -> None:
        with self._lock:
            self.label = label
            if label not in self.begun:
                self.begun.append(label)
            if start_sha256 is None and self.context is None:
                raise EvidenceError("replay needs the recorded stage start hash", pointer=label, code="evidence_format")
            self._logical = start_sha256

    def state_sha256(self) -> str:
        with self._lock:
            if self._logical is not None:
                return self._logical
            assert self.context is not None
            return self.context.state.state_sha256()

    def invoke(self, tool: str, arguments: dict[str, Any], step_id: str, via: str) -> Any:
        with self._lock:
            digest = canonical_hash(arguments)
            occurrence = self.evidence.occurrence(self.label, tool, digest)
            recorded = self.evidence.consume(self.label, tool, digest, occurrence)
            if recorded is not None:
                for name, value in (("via", via), ("step_id", step_id)):
                    if recorded[name] != value:
                        self.mismatch = EvidenceError("a served call differs from its evidence",
                                                      pointer=f"line {recorded['seq']}/{name}", code="evidence_mismatch")
                        raise self.mismatch
                self._advance(recorded["state_after"])
                return self._outcome(recorded["outcome"])
            if self.context is None:
                self.mismatch = EvidenceError("replay asked for a lab call the evidence does not hold",
                                              pointer=f"{self.label}/{tool}/{occurrence}", code="evidence_missing")
                raise self.mismatch
            before = self.context.state.state_sha256()
            key = LedgerKey(self.context.tenant, self.context.task_id, step_id, tool)
            error: BaseException | None = None
            try:
                if tool in READ_IMPLEMENTATIONS:
                    value = READ_IMPLEMENTATIONS[tool](self.context, arguments)
                else:
                    value = WRITE_IMPLEMENTATIONS[tool](self.context, arguments, key, digest)
                outcome: dict[str, Any] = {"value": value}
            except RECORDABLE as exc:
                error, outcome = exc, {"raise": raise_spec(exc)}
            after = self.context.state.state_sha256()
            self.evidence.append({"label": self.label, "tool": tool, "via": via, "arguments_sha256": digest,
                                  "occurrence": occurrence, "step_id": step_id, "outcome": outcome,
                                  "state_before": before, "state_after": after})
            self._logical = None  # live from here on
            if error is not None:
                raise error
            return value

    def unconsumed_writes(self) -> list[dict[str, Any]]:
        """Recorded state-changing lab calls of an episode begun in this process that were never served again."""
        return [entry for entry in self.evidence.unconsumed() if entry["label"] in self.begun
                and entry["state_before"] != entry["state_after"]]

    def _advance(self, state_after: str) -> None:
        self._logical = state_after

    @staticmethod
    def _outcome(outcome: Mapping[str, Any]) -> Any:
        if "raise" in outcome:
            raise rebuild(outcome["raise"])
        return outcome["value"]


class LabStore:
    """The Steadyhand store for one unit's lab (module docstring)."""

    def __init__(self, dispatcher: LabDispatcher, *, fixture_sha256: str, tenant: str, task_id: str) -> None:
        self.dispatcher = dispatcher
        self.fixture_sha256 = fixture_sha256
        self.tenant = tenant
        self.task_id = task_id
        self.lock = threading.RLock()

    def snapshot_sha256(self) -> str:
        return self.dispatcher.state_sha256()

    def begin_episode(self, label: str, start_sha256: str | None = None) -> None:
        self.dispatcher.begin_episode(label, start_sha256)

    def invoke(self, tool: str, arguments: Mapping[str, Any], *, idempotency_key: str | None = None,
               via: str = "handler") -> Any:
        if tool not in TOOL_NAMES:
            raise ArgumentRejected("/tool", "not a Keystone tool")
        arguments = dict(arguments)
        step_id = idempotency_key or f"{self.dispatcher.label}:args:{canonical_hash(normalize_arguments(arguments))[:32]}"
        return self.dispatcher.invoke(tool, arguments, step_id, via)

    def clone(self) -> LabStore:
        raise TypeError("a unit's lab is persistent; fault injection with a throwaway copy is not supported")


__all__ = [
    "BRIEF_ALIASES",
    "DEFAULT_LAB_ADAPTER",
    "DESCRIPTIONS",
    "HANDLERS",
    "LabDispatcher",
    "LabStore",
    "PARAMETERS",
    "READ_TOOLS",
    "REGISTRY_VERSION",
    "REMEDIATIONS",
    "RESULT_SCHEMAS",
    "TICKET_WRITES",
    "TOOL_NAMES",
    "ToolContext",
    "WRITE_TOOLS",
    "build_registry",
    "registry_identity",
    "security_specs",
    "tool_policies",
]
