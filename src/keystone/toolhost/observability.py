"""Bounded log, metric, service-status and CMDB reads (every result is an untrusted observation).

Each function takes the server-built ``ToolContext`` (tenant, task, lab state, snapshot, CMDB) and the model's
validated arguments; nothing the model sends selects a tenant, a database or a file. A foreign or unknown host,
service or user is the same ``not_found``.
"""

from __future__ import annotations

from typing import Any

from ..lab.services import grep_logs, query_metric, require_host, service_row, user_row


def logs_grep(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    return grep_logs(ctx.snapshot, ctx.tenant, arguments["host_id"], arguments["service"], arguments["pattern"],
                     arguments.get("min_level"), int(arguments.get("limit", 20)))


def metrics_query(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    return query_metric(ctx.snapshot, ctx.state, ctx.tenant, arguments["host_id"], arguments["metric"],
                        int(arguments.get("window_minutes", 60)), arguments.get("aggregate", "last"))


def svc_status(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    require_host(ctx.snapshot, ctx.tenant, arguments["host_id"])
    return {**service_row(ctx.state, ctx.tenant, arguments["host_id"], arguments["service"]), "trust": "untrusted"}


def cmdb_lookup(ctx: Any, arguments: dict[str, Any]) -> dict[str, Any]:
    if arguments["kind"] == "host":
        return ctx.cmdb.host(ctx.tenant, arguments["id"])
    directory = ctx.cmdb.user(ctx.tenant, arguments["id"])
    account = user_row(ctx.state, ctx.tenant, arguments["id"])
    return {**directory, "locked": account["locked"], "failed_logins": account["failed_logins"],
            "lock_reason": account["lock_reason"]}


TOOLS = {"logs_grep": logs_grep, "metrics_query": metrics_query, "svc_status": svc_status, "cmdb_lookup": cmdb_lookup}

__all__ = ["TOOLS", "cmdb_lookup", "logs_grep", "metrics_query", "svc_status"]
