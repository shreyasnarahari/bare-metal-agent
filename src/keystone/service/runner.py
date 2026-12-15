from __future__ import annotations

import asyncio
import contextlib
import time
from dataclasses import dataclass
from typing import Any, AsyncContextManager, Awaitable, Callable, Mapping

from ..types import KeystoneError, stable_identity
from .retention import AdmissionRefused, RetentionManager
from .store import TaskStore, TaskStoreError, TERMINAL_STATES


class Backpressure(KeystoneError):
    def __init__(self, retry_after: int = 1) -> None:
        super().__init__("service task capacity is full", code="task_capacity_exceeded")
        self.retry_after = retry_after


class ApprovalRequired(Exception):
    def __init__(
        self,
        ask_id: str,
        request: Mapping[str, Any],
        *,
        checkpoint: Mapping[str, Any],
        expires_in: float = 300,
    ) -> None:
        super().__init__("approval required")
        self.ask_id = ask_id
        self.request = dict(request)
        self.request_hash = stable_identity(request)
        self.checkpoint = dict(checkpoint)
        self.expires_in = expires_in


class UnknownEffect(Exception):
    pass


class InfrastructureFailure(Exception):
    pass


@dataclass
class TaskContext:
    store: TaskStore
    tenant_id: str
    task_id: str
    request: Mapping[str, Any]
    cancellation: asyncio.Event

    def effect_intent(self, step_id: str, tool: str, arguments: Mapping[str, Any], intent: Mapping[str, Any]) -> dict[str, Any]:
        return self.store.effect_intent(self.tenant_id, self.task_id, step_id, tool, arguments, intent=intent)

    def effect_receipt(self, effect: Mapping[str, Any], receipt: Mapping[str, Any]) -> dict[str, Any]:
        return self.store.record_effect_receipt(
            self.tenant_id,
            self.task_id,
            str(effect["step_id"]),
            str(effect["tool"]),
            str(effect["arguments_sha256"]),
            receipt,
        )


TaskExecutor = Callable[[TaskContext], Awaitable[Mapping[str, Any]]]
ResourceFactory = Callable[[TaskContext], AsyncContextManager[None]]


@contextlib.asynccontextmanager
async def _no_resources(_: TaskContext):
    yield None


class ServiceRunner:
    def __init__(
        self,
        store: TaskStore,
        executor: TaskExecutor,
        *,
        retention: RetentionManager | None = None,
        resources: ResourceFactory = _no_resources,
        workers: int = 2,
        max_pending: int = 32,
        infrastructure_retries: int = 1,
        owner: str = "service",
        clock: Callable[[], float] = time.time,
    ) -> None:
        if not 1 <= workers <= 32 or not workers <= max_pending <= 4096 or not 0 <= infrastructure_retries <= 3:
            raise ValueError("worker, pending and retry bounds are invalid")
        self.store = store
        self.executor = executor
        self.retention = retention
        self.resources = resources
        self.worker_count = workers
        self.max_pending = max_pending
        self.infrastructure_retries = infrastructure_retries
        self.owner = owner
        self.clock = clock
        self._queue: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self._workers: list[asyncio.Task[None]] = []
        self._notifications: dict[str, asyncio.Event] = {}
        self._admission_lock = asyncio.Lock()
        self._pending = 0
        self._intake = True
        self._draining = False

    @property
    def intake_open(self) -> bool:
        return self._intake and not self._draining

    @property
    def pending(self) -> int:
        return self._pending

    def close_intake(self) -> None:
        self._intake = False

    def start(self) -> None:
        if self._workers:
            return
        self._workers = [asyncio.create_task(self._worker(index), name=f"keystone-task-{index}") for index in range(self.worker_count)]

    async def _reserve(self) -> None:
        async with self._admission_lock:
            if not self.intake_open:
                raise AdmissionRefused("service_draining", retry_after=5)
            if self.retention is not None:
                self.retention.admit()
            if self._pending >= self.max_pending:
                raise Backpressure()
            self._pending += 1

    async def _release_reservation(self) -> None:
        async with self._admission_lock:
            self._pending = max(0, self._pending - 1)

    def _notification(self, task_id: str) -> asyncio.Event:
        return self._notifications.setdefault(task_id, asyncio.Event())

    def is_enqueued(self, task_id: str) -> bool:
        return task_id in self._notifications

    async def recover_accepted(self) -> int:
        recovered = 0
        for task in self.store.accepted_tasks():
            if self.is_enqueued(task["task_id"]):
                continue
            try:
                await self._reserve()
            except (Backpressure, AdmissionRefused):
                break
            self._notification(task["task_id"])
            await self._queue.put((task["tenant_id"], task["task_id"]))
            recovered += 1
        return recovered

    async def submit(
        self,
        tenant_id: str,
        route: str,
        idempotency_key: str,
        request: Mapping[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        await self._reserve()
        try:
            task, created = self.store.create_task(tenant_id, route, idempotency_key, request, now=self.clock())
        except BaseException:
            await self._release_reservation()
            raise
        if not created:
            await self._release_reservation()
            return task, False
        self._notification(task["task_id"])
        await self._queue.put((tenant_id, task["task_id"]))
        return task, True

    async def enqueue_retry(self, tenant_id: str, task_id: str) -> dict[str, Any]:
        task = self.store.get_task(tenant_id, task_id)
        if task is None:
            raise TaskStoreError("task is not visible to this tenant", code="task_not_found")
        if task["state"] != "accepted" or task["retry_of"] is None:
            raise TaskStoreError("only a linked accepted retry can be enqueued", code="illegal_transition")
        await self._reserve()
        self._notification(task_id)
        await self._queue.put((tenant_id, task_id))
        return task

    async def wait(self, tenant_id: str, task_id: str, *, timeout: float) -> dict[str, Any] | None:
        if not 0 < timeout <= 300:
            raise ValueError("wait timeout must be in (0, 300]")
        task = self.store.get_task(tenant_id, task_id)
        if task is None:
            return None
        if task["state"] not in TERMINAL_STATES and task["state"] != "awaiting_approval":
            try:
                await asyncio.wait_for(self._notification(task_id).wait(), timeout=timeout)
            except TimeoutError:
                return self.store.get_task(tenant_id, task_id)
        return self.store.get_task(tenant_id, task_id)

    async def _worker(self, index: int) -> None:
        while True:
            tenant_id, task_id = await self._queue.get()
            try:
                await self._execute(tenant_id, task_id, index)
            finally:
                self._queue.task_done()

    async def _execute(self, tenant_id: str, task_id: str, index: int) -> None:
        reservation_released = False
        try:
            task = self.store.get_task(tenant_id, task_id, include_request=True)
            if task is None or task["state"] != "accepted":
                return
            self.store.transition(tenant_id, task_id, "running", owner=f"{self.owner}-{index}", now=self.clock())
            task = self.store.get_task(tenant_id, task_id, include_request=True)
            cancellation = asyncio.Event()
            context = TaskContext(self.store, tenant_id, task_id, task["request"], cancellation)
            async with self.resources(context):
                try:
                    result = await self.executor(context)
                except ApprovalRequired as approval:
                    self.store.request_approval(
                        tenant_id,
                        task_id,
                        approval.ask_id,
                        approval.request,
                        request_hash=approval.request_hash,
                        expires_at=self.clock() + approval.expires_in,
                        checkpoint=approval.checkpoint,
                        now=self.clock(),
                    )
                    self._notification(task_id).set()
                except UnknownEffect:
                    self.store.transition(tenant_id, task_id, "unknown_effects", reason="unresolved_effect", now=self.clock())
                    self._notification(task_id).set()
                except InfrastructureFailure:
                    if self.store.pending_effects(tenant_id, task_id):
                        self.store.transition(tenant_id, task_id, "unknown_effects", reason="infrastructure_with_pending_effect", now=self.clock())
                        self._notification(task_id).set()
                    elif task["attempt"] < self.infrastructure_retries:
                        self.store.transition(
                            tenant_id,
                            task_id,
                            "accepted",
                            reason="infrastructure_retry",
                            increment_attempt=True,
                            now=self.clock(),
                        )
                        await self._queue.put((tenant_id, task_id))
                        reservation_released = True
                    else:
                        self.store.transition(
                            tenant_id,
                            task_id,
                            "infrastructure_retries_exhausted",
                            reason="infrastructure_retries_exhausted",
                            now=self.clock(),
                        )
                        self._notification(task_id).set()
                else:
                    self.store.transition(tenant_id, task_id, "done", result=result, now=self.clock())
                    self._notification(task_id).set()
        except asyncio.CancelledError:
            task = self.store.get_task(tenant_id, task_id)
            if task and task["state"] == "running":
                target = "unknown_effects" if self.store.pending_effects(tenant_id, task_id) else "accepted"
                self.store.transition(tenant_id, task_id, target, reason="shutdown_at_safe_boundary", now=self.clock())
                self._notification(task_id).set()
            raise
        except Exception:
            task = self.store.get_task(tenant_id, task_id)
            if task and task["state"] == "running":
                self.store.transition(tenant_id, task_id, "failed", reason="internal_error", now=self.clock())
                self._notification(task_id).set()
        finally:
            if not reservation_released:
                await self._release_reservation()

    async def drain(self, *, timeout: float) -> bool:
        if not 0 < timeout <= 300:
            raise ValueError("drain timeout must be in (0, 300]")
        self._intake = False
        self._draining = True
        completed = True
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except TimeoutError:
            completed = False
        for worker in self._workers:
            worker.cancel()
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self.store.flush()
        return completed


__all__ = [
    "ApprovalRequired",
    "Backpressure",
    "InfrastructureFailure",
    "ServiceRunner",
    "TaskContext",
    "TaskExecutor",
    "UnknownEffect",
]
