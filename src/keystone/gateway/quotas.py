from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Callable, Mapping

from ..types import KeystoneError


class QuotaExceeded(KeystoneError):
    def __init__(self, reason: str, retry_after: int) -> None:
        super().__init__(reason, code=reason)
        self.retry_after = max(1, retry_after)


@dataclass(frozen=True)
class QuotaConfig:
    requests_per_second: float
    burst: int
    concurrency: int
    max_queued_tasks: int

    def __post_init__(self) -> None:
        if not 0 < self.requests_per_second <= 10_000 or not 1 <= self.burst <= 10_000:
            raise ValueError("invalid rate limit")
        if not 1 <= self.concurrency <= 1024 or not 1 <= self.max_queued_tasks <= 100_000:
            raise ValueError("invalid concurrency or queue limit")


@dataclass
class _Bucket:
    tokens: float
    updated: float
    active: int = 0


class QuotaLease:
    def __init__(self, manager: QuotaManager, tenant_id: str) -> None:
        self.manager, self.tenant_id = manager, tenant_id
        self.released = False

    def release(self) -> None:
        if not self.released:
            self.released = True
            self.manager._release(self.tenant_id)

    def __enter__(self) -> QuotaLease:
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class QuotaManager:
    def __init__(self, configs: Mapping[str, QuotaConfig], *, clock: Callable[[], float] = time.monotonic) -> None:
        if not configs or len(configs) > 4096:
            raise ValueError("quota table must be bounded and non-empty")
        self.configs = dict(configs)
        self.clock = clock
        self._lock = threading.Lock()
        now = clock()
        self._buckets = {tenant: _Bucket(config.burst, now) for tenant, config in configs.items()}

    def acquire(self, tenant_id: str) -> QuotaLease:
        with self._lock:
            config = self.configs[tenant_id]
            bucket = self._buckets[tenant_id]
            now = self.clock()
            bucket.tokens = min(config.burst, bucket.tokens + max(0, now - bucket.updated) * config.requests_per_second)
            bucket.updated = now
            if bucket.tokens < 1:
                raise QuotaExceeded("rate_limit_exceeded", math.ceil((1 - bucket.tokens) / config.requests_per_second))
            if bucket.active >= config.concurrency:
                raise QuotaExceeded("concurrency_limit_exceeded", 1)
            bucket.tokens -= 1
            bucket.active += 1
            return QuotaLease(self, tenant_id)

    def _release(self, tenant_id: str) -> None:
        with self._lock:
            bucket = self._buckets[tenant_id]
            bucket.active = max(0, bucket.active - 1)

    def snapshot(self) -> dict[str, dict[str, float | int]]:
        with self._lock:
            return {
                tenant: {"tokens": round(bucket.tokens, 6), "active": bucket.active}
                for tenant, bucket in self._buckets.items()
            }


__all__ = ["QuotaConfig", "QuotaExceeded", "QuotaLease", "QuotaManager"]
