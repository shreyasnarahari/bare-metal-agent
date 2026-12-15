from __future__ import annotations

import asyncio
import inspect
import os
import signal
import time
from pathlib import Path
from typing import Awaitable, Callable, Mapping

from ..types import KeystoneError
from .runner import ServiceRunner


class LifecycleError(KeystoneError):
    pass


class ServiceLifecycle:
    def __init__(
        self,
        runner: ServiceRunner,
        *,
        dependencies: Mapping[str, Callable[[], bool]] | None = None,
        storage_paths: Mapping[str, Path] | None = None,
        flush_callbacks: list[Callable[[], Awaitable[None] | None]] | None = None,
        measured_p99_step_seconds: float,
        drain_margin_seconds: float,
    ) -> None:
        if measured_p99_step_seconds <= 0 or drain_margin_seconds <= 0:
            raise LifecycleError("stop grace must derive from measured p99 step time plus a positive margin")
        self.runner = runner
        self.dependencies = dict(dependencies or {})
        self.storage_paths = dict(storage_paths or {})
        self.flush_callbacks = list(flush_callbacks or [])
        self.measured_p99_step_seconds = measured_p99_step_seconds
        self.drain_margin_seconds = drain_margin_seconds
        self.stop_grace_period = measured_p99_step_seconds + drain_margin_seconds
        self.stopped = False
        self._drain_task: asyncio.Task[bool] | None = None
        self._old_handlers: dict[int, object] = {}

    def liveness(self) -> dict[str, str]:
        return {"status": "live"}

    def readiness(self) -> dict[str, object]:
        reasons: list[str] = []
        if not self.runner.intake_open:
            reasons.append("intake_closed")
        for name, check in sorted(self.dependencies.items()):
            try:
                ready = bool(check())
            except Exception:
                ready = False
            if not ready:
                reasons.append(f"dependency_{name}")
        for name, path in sorted(self.storage_paths.items()):
            try:
                if not os.access(path, os.W_OK):
                    reasons.append(f"storage_{name}")
            except OSError:
                reasons.append(f"storage_{name}")
        return {"status": "not_ready" if reasons or self.stopped else "ready", "reasons": sorted(set(reasons + (["stopped"] if self.stopped else [])))}

    def install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for signum in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(signum, self._signal_received)
                self._old_handlers[signum] = signal.getsignal(signum)
            except (NotImplementedError, RuntimeError):
                continue

    def remove_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for signum in self._old_handlers:
            loop.remove_signal_handler(signum)
        self._old_handlers.clear()

    def _signal_received(self) -> None:
        if self._drain_task is None or self._drain_task.done():
            self._drain_task = asyncio.create_task(self.drain())

    async def drain(self) -> bool:
        if self.stopped:
            return True
        self.runner.close_intake()
        deadline = time.monotonic() + self.stop_grace_period
        completed = await self.runner.drain(timeout=self.stop_grace_period)
        for callback in self.flush_callbacks:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                completed = False
                break
            try:
                if inspect.iscoroutinefunction(callback):
                    await asyncio.wait_for(callback(), timeout=remaining)
                else:
                    result = await asyncio.wait_for(asyncio.to_thread(callback), timeout=remaining)
                    if inspect.isawaitable(result):
                        await asyncio.wait_for(result, timeout=remaining)
            except (Exception, TimeoutError):
                completed = False
        self.stopped = True
        return completed


__all__ = ["LifecycleError", "ServiceLifecycle"]
