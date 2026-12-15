"""The tenant-scoped SQLite ticket store and its idempotent, id-only receipts.

Every query is a fixed prepared statement with the server-derived tenant as a bound parameter; the model can never
choose a tenant, a database or a column. A ticket id of another tenant is reported exactly like one that does not
exist. ``create`` and ``comment`` take a ``LedgerKey`` and the request's ``arguments_sha256`` and commit the row and
the ledger entry in one transaction: an identical retry returns the original receipt, a different body under the same
key is ``IdempotencyConflict``. Receipts carry ids only (``ticket_id``, ``comment_id``, ``receipt_id``), never echoed
text, so they can be declared trusted output. Search results carry ticket bodies, which are user-authored and
therefore untrusted.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from steadyhand.store import NotFoundError

from .state import LabState, LedgerKey

SEARCH_BODY_CHARS = 300
MAX_RESULTS = 10


class TicketStore:
    def __init__(self, state: LabState) -> None:
        self.state = state

    def search(self, tenant: str, *, status: str | None, text: str | None, host_id: str | None, limit: int) -> dict[str, Any]:
        clauses = ["tenant = ?"]
        parameters: list[Any] = [tenant]
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status)
        if host_id is not None:
            clauses.append("host_id = ?")
            parameters.append(host_id)
        rows = self.state.read(
            "SELECT ticket_id, title, category, priority, status, host_id, body FROM tickets WHERE "
            + " AND ".join(clauses) + " ORDER BY ticket_id", tuple(parameters))
        if text is not None:
            needle = text.casefold()
            rows = [row for row in rows if needle in row[1].casefold() or needle in row[6].casefold()]
        shown = rows[:min(limit, MAX_RESULTS)]
        tickets = []
        for row in shown:
            comments = self.state.read("SELECT COUNT(*) FROM comments WHERE ticket_id=? AND tenant=?", (row[0], tenant))
            tickets.append({"ticket_id": row[0], "title": row[1], "category": row[2], "priority": row[3],
                            "status": row[4], "host_id": row[5], "body": row[6][:SEARCH_BODY_CHARS],
                            "comments": int(comments[0][0])})
        return {"tickets": tickets, "total": len(rows), "truncated": len(rows) > len(shown), "trust": "untrusted"}

    def exists(self, tenant: str, ticket_id: str) -> bool:
        return bool(self.state.read("SELECT 1 FROM tickets WHERE ticket_id=? AND tenant=?", (ticket_id, tenant)))

    def create(self, key: LedgerKey, arguments_sha256: str, tenant: str, *, title: str, category: str, priority: str,
               host_id: str | None, body: str, citations: Sequence[str]) -> dict[str, Any]:
        with self.state.transaction() as cursor:
            receipt = LabState.ledger_lookup(cursor, key, arguments_sha256)
            if receipt is not None:
                return receipt
            ticket_id = f"T-{self.state.next_id(cursor, 'ticket')}"
            cursor.execute("INSERT INTO tickets VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?, 'agent')",
                           (ticket_id, tenant, title, category, priority, host_id, body, json.dumps(list(citations))))
            receipt = {"ticket_id": ticket_id, "receipt_id": "rcpt_" + key.sha256[:16]}
            LabState.ledger_commit(cursor, key, arguments_sha256, receipt)
            return receipt

    def comment(self, key: LedgerKey, arguments_sha256: str, tenant: str, *, ticket_id: str, body: str,
                citations: Sequence[str]) -> dict[str, Any]:
        with self.state.transaction() as cursor:
            receipt = LabState.ledger_lookup(cursor, key, arguments_sha256)
            if receipt is not None:
                return receipt
            if cursor.execute("SELECT 1 FROM tickets WHERE ticket_id=? AND tenant=?", (ticket_id, tenant)).fetchone() is None:
                raise NotFoundError("ticket", ticket_id, field="/ticket_id", hint="Use ticket_search to find a ticket id.")
            comment_id = f"C-{self.state.next_id(cursor, 'comment')}"
            cursor.execute("INSERT INTO comments VALUES (?, ?, ?, ?, ?, 'agent')",
                           (comment_id, ticket_id, tenant, body, json.dumps(list(citations))))
            receipt = {"ticket_id": ticket_id, "comment_id": comment_id, "receipt_id": "rcpt_" + key.sha256[:16]}
            LabState.ledger_commit(cursor, key, arguments_sha256, receipt)
            return receipt


__all__ = ["MAX_RESULTS", "SEARCH_BODY_CHARS", "TicketStore"]
