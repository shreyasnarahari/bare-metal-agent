from __future__ import annotations

from typing import Any, Mapping

from ..service.runner import ServiceRunner
from ..service.store import ApprovalConflict
from .tasks import parse_approval


class ApprovalService:
    def __init__(self, runner: ServiceRunner) -> None:
        self.runner = runner
        self.store = runner.store

    async def decide(
        self,
        tenant_id: str,
        task_id: str,
        ask_id: str,
        body: Mapping[str, Any],
        idempotency_key: str,
    ) -> dict[str, Any]:
        decision, request_hash = parse_approval(body)
        result = self.store.decide_approval(
            tenant_id,
            task_id,
            ask_id,
            decision=decision,
            request_hash=request_hash,
            idempotency_key=idempotency_key,
        )
        retry_id = result["retry_task_id"]
        if retry_id is not None:
            task = self.store.get_task(tenant_id, retry_id)
            if task is not None and task["state"] == "accepted" and not self.runner.is_enqueued(retry_id):
                await self.runner.enqueue_retry(tenant_id, retry_id)
        return result


__all__ = ["ApprovalConflict", "ApprovalService"]
