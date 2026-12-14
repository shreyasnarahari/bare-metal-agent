"""Immutable traffic and occurrence-level timing declarations (seconds)."""

import math
import random
import re
from dataclasses import asdict, dataclass

from toolsmith.evaluation.models import canonical_hash


def local(url):
    if (
        not isinstance(url, str)
        or not re.fullmatch(r"http://(127\.0\.0\.1|\[::1\]):[1-9]\d{0,4}", url)
        or int(url.rsplit(":", 1)[1]) > 65535
    ):
        raise ValueError("loopback endpoint required")
    return url


def number(value, *, positive=False):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0 or (positive and not value):
        raise ValueError("invalid_workload: number")
    return value


@dataclass(frozen=True)
class ArrivalSpec:
    rate: float
    count: int
    max_outstanding: int
    process: str = "poisson"
    seed: int = 42
    burstiness: float = 1
    warmup: int = 0
    cooldown_s: float = 0
    drain_s: float = 900
    duration_s: float | None = None

    def __post_init__(self):
        for v in (self.rate, self.burstiness, self.drain_s):
            number(v, positive=True)
        number(self.cooldown_s)
        if self.duration_s is not None:
            number(self.duration_s, positive=True)
        if (
            any(type(v) is not int for v in (self.count, self.seed, self.max_outstanding, self.warmup))
            or not 0 <= self.warmup < self.count <= 100000
            or not 1 <= self.max_outstanding <= 256
            or self.process not in ("constant", "poisson", "gamma")
            or self.seed < 0
            or self.process != "gamma"
            and self.burstiness != 1
        ):
            raise ValueError("invalid_workload: arrival")


@dataclass(frozen=True)
class ToolTimingProfile:
    tool: str
    occurrence: int
    samples_s: tuple[float, ...]

    def __post_init__(self):
        if not self.tool or self.occurrence < 1 or not self.samples_s:
            raise ValueError("invalid_workload: timing")
        for value in self.samples_s:
            number(value)

    def delay(self, seed):
        return random.Random(f"{seed}/{self.tool}/{self.occurrence}").choice(self.samples_s)


@dataclass(frozen=True)
class TrafficSpec:
    suite: str
    task: str
    mode: str
    condition: str
    trial: int
    seed: int
    journal_sha256: str
    manifest_sha256: str
    model: str
    engine: str
    artifact_sha256: str
    context_sha256: str
    prefix_sha256: str
    guard_sha256: str
    tracing_sha256: str
    runtime_sha256: str
    initial_cache_state: str
    arrivals: ArrivalSpec
    timings: tuple[ToolTimingProfile, ...] = ()
    version: int = 1

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key.endswith("_sha256") and not re.fullmatch("[0-9a-f]{64}", value):
                raise ValueError("invalid_workload:" + key)
        if (
            self.version != 1
            or not all(
                (
                    self.suite,
                    self.task,
                    self.mode,
                    self.condition,
                    self.model,
                    self.engine,
                    self.initial_cache_state,
                )
            )
            or min(self.seed, self.trial) < 0
            or len({(p.tool, p.occurrence) for p in self.timings}) != len(self.timings)
        ):
            raise ValueError("invalid_workload")

    @property
    def sha256(self):
        return canonical_hash(asdict(self))
