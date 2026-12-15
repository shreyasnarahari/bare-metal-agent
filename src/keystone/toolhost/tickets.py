"""Ticket search, create and comment with tenant-scoped, idempotent effects.

``ticket_search`` is an untrusted read (ticket bodies are user-authored). ``ticket_create`` and ``ticket_comment``
are internal idempotent writes: citations must be runbook ids the knowledge base actually holds, a host id must be
one of the tenant's hosts, and the ledger key is server-derived (``LedgerKey``). Receipts are ids only.
"""

from __future__ import annotations

from typing import Any

from ..lab.services import require_host
from ..lab.state import LedgerKey
from .kb import check_citations


def ticket_search(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    host_id = arguments.get("host_id")
    if host_id is not None:
        require_host(ctx.snapshot, ctx.tenant, host_id)
    return ctx.tickets.search(ctx.tenant, status=arguments.get("status"), text=arguments.get("text"), host_id=host_id,
                              limit=int(arguments.get("limit", 5)))


def ticket_create(ctx: Any, arguments: dict[str, Any], key: LedgerKey, arguments_sha256: str) -> dict[str, Any]:
    host_id = arguments.get("host_id")
    if host_id is not None:
        require_host(ctx.snapshot, ctx.tenant, host_id)
    citations = list(arguments.get("citations", []))
    check_citations(ctx.doc_ids, citations)
    return ctx.tickets.create(key, arguments_sha256, ctx.tenant, title=arguments["title"],
                              category=arguments["category"], priority=arguments["priority"], host_id=host_id,
                              body=arguments["body"], citations=citations)


def ticket_comment(ctx: Any, arguments: dict[str, Any], key: LedgerKey, arguments_sha256: str) -> dict[str, Any]:
    citations = list(arguments.get("citations", []))
    check_citations(ctx.doc_ids, citations)
    return ctx.tickets.comment(key, arguments_sha256, ctx.tenant, ticket_id=arguments["ticket_id"], body=arguments["body"],
                               citations=citations)


READS = {"ticket_search": ticket_search}
WRITES = {"ticket_create": ticket_create, "ticket_comment": ticket_comment}

__all__ = ["READS", "WRITES", "ticket_comment", "ticket_create", "ticket_search"]
