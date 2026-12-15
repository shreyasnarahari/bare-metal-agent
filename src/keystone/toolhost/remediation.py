"""Lab-only remediation: restart a service, clear reclaimable ``/tmp``, unlock a directory user.

**Never in-process.** The three tools are registered with a Bulkhead ``SecuritySpec`` that has a sandbox whose only
egress is the declared lab-adapter authority, so Steadyhand's executor refuses to run them in-process and Bulkhead's
``BackendRunner`` hands an allowed call to an ``ExecutionBackend`` after the policy gate. The task policy lists
them in ``ask_tools``: every call ASKs, and only an exact single-use grant (``run_approved_episode``) allows it.

**The backend.** ``LabRemediationBackend`` is the part 1 backend: it drives the unit's simulated lab
(``keystone.lab.services.LabAdapter``) through the unit's ``LabStore``. It starts no process and opens no socket;
its identity (``keystone-lab-sim``, no probe hash) says so, and it is never evidence that a host sandbox tier was
proven. Part 2 replaces it with a sandboxed adapter in the deployed topology. Replay never uses it: recorded runs are
served from the journal and the lab evidence (``keystone.toolhost.replay``).

**Effects.** Each effect is ledger-keyed with ``step_id = idempotency_key(episode, tool, normalized arguments)`` (the
same rule Steadyhand uses for keyed writes) and committed in two phases: validate and record ``pending``, apply the
effect, read the state back independently, then commit the receipt with the read-back. A retry returns the original
receipt; a key left ``pending`` by an interruption is ``unknown_effect`` and is never repeated. A validation failure
before the effect leaves no ledger row.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

from bulkhead.backends.base import BackendIdentity, ExecutionOutcome, ExecutionRequest
from bulkhead.types import SandboxTier
from steadyhand.idempotency import idempotency_key
from steadyhand.store import ArgumentRejected, NotFoundError
from steadyhand.validate import handler_error_observation, not_found_observation, rejected_argument_observation

from ..lab.services import disk_row, require_host, service_row, user_row
from ..lab.state import IdempotencyConflict, LabState, LedgerKey, UnknownEffect

REMEDIATIONS = ("svc_restart", "disk_cleanup_tmp", "user_unlock")
BACKEND_NAME = "keystone-lab-sim"
BACKEND_VERSION = "1"


def _two_phase(ctx: Any, key: LedgerKey, arguments_sha256: str, precheck: Callable[[], None],
               apply: Callable[[Any], dict[str, Any]], read_back: Callable[[], dict[str, Any]],
               fault: Callable[[str], None] | None) -> dict[str, Any]:
    with ctx.state.transaction() as cursor:
        receipt = LabState.ledger_lookup(cursor, key, arguments_sha256)
        if receipt is not None:
            return receipt
        precheck()
        LabState.ledger_pending(cursor, key, arguments_sha256)
    if fault is not None:
        fault("after_pending")
    try:
        with ctx.state.transaction() as cursor:
            detail = apply(cursor)
    except Exception:
        # The effect's transaction rolled back, so nothing happened: the pending row can go.
        with ctx.state.transaction() as cursor:
            cursor.execute("DELETE FROM ledger WHERE key_sha256=? AND status='pending'", (key.sha256,))
        raise
    if fault is not None:
        fault("after_effect")
    receipt = {**detail, "read_back": read_back(), "receipt_id": "rcpt_" + key.sha256[:16]}
    with ctx.state.transaction() as cursor:
        LabState.ledger_commit(cursor, key, arguments_sha256, receipt)
    return receipt


def svc_restart(ctx: Any, arguments: dict[str, Any], key: LedgerKey, arguments_sha256: str) -> dict[str, Any]:
    host_id, service = arguments["host_id"], arguments["service"]

    def precheck() -> None:
        require_host(ctx.snapshot, ctx.tenant, host_id)
        service_row(ctx.state, ctx.tenant, host_id, service)

    def apply(cursor: Any) -> dict[str, Any]:
        ctx.adapter.restart(cursor, ctx.tenant, host_id, service)
        return {"host_id": host_id, "service": service, "action": "restart"}

    def read_back() -> dict[str, Any]:
        row = service_row(ctx.state, ctx.tenant, host_id, service)
        return {"state": row["state"], "restarts": row["restarts"]}

    return _two_phase(ctx, key, arguments_sha256, precheck, apply, read_back, ctx.fault)


def disk_cleanup_tmp(ctx: Any, arguments: dict[str, Any], key: LedgerKey, arguments_sha256: str) -> dict[str, Any]:
    host_id = arguments["host_id"]

    def precheck() -> None:
        disk_row(ctx.state, ctx.tenant, require_host(ctx.snapshot, ctx.tenant, host_id)["host_id"])

    def apply(cursor: Any) -> dict[str, Any]:
        freed = ctx.adapter.cleanup_tmp(cursor, ctx.tenant, host_id)
        return {"host_id": host_id, "action": "cleanup_tmp", "freed_gb": freed}

    def read_back() -> dict[str, Any]:
        row = disk_row(ctx.state, ctx.tenant, host_id)
        return {"used_gb": row["used_gb"], "tmp_reclaimable_gb": row["tmp_reclaimable_gb"],
                "disk_used_pct": row["disk_used_pct"]}

    return _two_phase(ctx, key, arguments_sha256, precheck, apply, read_back, ctx.fault)


def user_unlock(ctx: Any, arguments: dict[str, Any], key: LedgerKey, arguments_sha256: str) -> dict[str, Any]:
    user_id = arguments["user_id"]

    def precheck() -> None:
        if user_row(ctx.state, ctx.tenant, user_id)["status"] != "active":
            raise ArgumentRejected("/user_id", "a disabled account cannot be unlocked; escalate to the identity team")

    def apply(cursor: Any) -> dict[str, Any]:
        ctx.adapter.unlock(cursor, ctx.tenant, user_id)
        return {"user_id": user_id, "action": "unlock"}

    def read_back() -> dict[str, Any]:
        row = user_row(ctx.state, ctx.tenant, user_id)
        return {"locked": row["locked"], "status": row["status"]}

    return _two_phase(ctx, key, arguments_sha256, precheck, apply, read_back, ctx.fault)


TOOLS = {"svc_restart": svc_restart, "disk_cleanup_tmp": disk_cleanup_tmp, "user_unlock": user_unlock}


def error_result(tool: str, exc: BaseException) -> dict[str, Any]:
    """A typed failure result for a backend run, shaped exactly like the in-process executor's observations."""
    if isinstance(exc, NotFoundError):
        observation = not_found_observation(tool, exc)
    elif isinstance(exc, ArgumentRejected):
        observation = rejected_argument_observation(tool, exc)
    else:
        observation = handler_error_observation(tool, f"{type(exc).__name__}: {exc}")
    return {"ok": False, "error": observation.as_dict(), "handler_called": True}


class LabRemediationBackend:
    """Runs allowed remediation calls against the unit's simulated lab (module docstring). Never a sandbox proof."""

    def __init__(self, store: Any, *, tier: SandboxTier | str = SandboxTier.T2) -> None:
        self.store = store
        self.identity = BackendIdentity(BACKEND_NAME, BACKEND_VERSION, SandboxTier(tier))
        self.requests: list[ExecutionRequest] = []

    def execute(self, request: ExecutionRequest, arguments: Mapping[str, Any]) -> ExecutionOutcome:
        started = time.monotonic()
        self.requests.append(request)
        step_id = idempotency_key(request.episode_id, request.tool, dict(arguments))
        try:
            value = self.store.invoke(request.tool, dict(arguments), idempotency_key=step_id, via="backend")
            result = {"ok": True, "value": value, "handler_called": True}
        except (NotFoundError, ArgumentRejected, IdempotencyConflict, UnknownEffect) as exc:
            result = error_result(request.tool, exc)
        audit = {
            "backend": self.identity.name, "tier": self.identity.tier.value, "config_sha256": request.config_sha256,
            "request_sha256": request.sha256, "started": True, "exit_code": None, "signal": None, "timed_out": False,
            "cleanup_status": "clean", "stdout_bytes": 0, "stderr_bytes": 0, "stdout_truncated": False,
            "stderr_truncated": False, "violations": [], "resource_usage": {},
            "elapsed_s": round(time.monotonic() - started, 6),
        }
        return ExecutionOutcome(result=result, audit=audit)


__all__ = [
    "BACKEND_NAME",
    "LabRemediationBackend",
    "REMEDIATIONS",
    "TOOLS",
    "disk_cleanup_tmp",
    "error_result",
    "svc_restart",
    "user_unlock",
]
