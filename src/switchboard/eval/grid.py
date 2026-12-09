"""A topology-keyed grid with a seeded, balanced Williams crossover order."""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from toolsmith.evaluation.models import canonical_hash

from ..broker import TOKEN_LADDER, EqualBudget
from ..tasks import SwitchboardSuite
from ..topologies.base import configuration_sha256
from ..types import TOPOLOGIES, TeamEpisodeKey

GRID_VERSION = 1
PAIR_FIELDS = ("suite_sha256", "task_id", "condition_id", "condition_hash", "trial", "seed")
CLEAN_HASH = canonical_hash({"condition": "clean"})


def williams_order(labels: Sequence[str] = TOPOLOGIES, *, seed: int = 0) -> tuple[tuple[str, ...], ...]:
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError("a Williams square needs distinct treatments")
    shuffled = list(labels)
    random.Random(seed).shuffle(shuffled)
    count = len(shuffled)
    pattern = [0]
    for i in range(1, count):
        pattern.append((i + 1) // 2 if i % 2 else count - i // 2)
    square = [tuple(shuffled[(number + row) % count] for number in pattern) for row in range(count)]
    if count % 2:
        square.extend(tuple(reversed(row)) for row in tuple(square))
    return tuple(square)


@dataclass(frozen=True)
class GridUnit:
    key: TeamEpisodeKey
    cap: EqualBudget
    position: int
    cluster: str
    family: str
    exclusion: str | None
    initial_cache: str
    frozen_sha256: str
    tools_sha256: str
    snapshot_sha256: str
    ensemble_size: int = 3
    condition_id: str = "clean"
    condition_hash: str = CLEAN_HASH

    @property
    def pair(self) -> dict[str, Any]:
        return {"suite_sha256": self.key.suite_hash, "task_id": self.key.task_id, "condition_id": self.condition_id,
                "condition_hash": self.condition_hash, "trial": self.key.trial, "seed": self.key.seed}

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Grid:
    units: tuple[GridUnit, ...]
    model: Mapping[str, Any]
    frozen_sha256: str
    evidence_class: str
    version: int = GRID_VERSION

    @property
    def sha256(self) -> str:
        return canonical_hash({"version": self.version, "model": self.model, "frozen_sha256": self.frozen_sha256,
                               "evidence_class": self.evidence_class, "units": [u.as_dict() for u in self.units]})


def build_grid(suite: SwitchboardSuite, *, model: Mapping[str, Any], frozen_sha256: str, trials: int = 1,
               seed: int = 0, task_ids: Sequence[str] | None = None, tokens: int = 65536,
               ensemble_size: int = 3, initial_cache: str = "cold",
               evidence_class: str = "cpu_control") -> Grid:
    if type(trials) is not int or not 1 <= trials <= 1000 or not 2 <= ensemble_size <= 16:
        raise ValueError("invalid trial count or ensemble size")
    if initial_cache not in {"cold", "warm_declared"} or evidence_class not in {"cpu_control", "live_unscored", "live"}:
        raise ValueError("invalid evidence class or cache state")
    ids = tuple(task_ids) if task_ids is not None else tuple(suite.by_id())
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("task ids must be nonempty and unique")
    square = williams_order(seed=seed)
    tasks = suite.by_id()
    units = []
    for trial in range(trials):
        for task_index, identifier in enumerate(ids):
            task = tasks[identifier]
            budget = EqualBudget.for_steps(task.spec.max_steps, tokens=tokens)
            order = square[(trial + task_index) % len(square)]
            for position, topology in enumerate(order):
                key = TeamEpisodeKey(suite.sha256, identifier, topology, trial, task.spec.seed + seed + trial,
                                     canonical_hash(dict(model)),
                                     configuration_sha256(budget.as_dict(), frozen_sha256, ensemble_size, "clean", CLEAN_HASH))
                units.append(GridUnit(key, budget, position, task.spec.cluster, task.family, task.exclusion(topology),
                                      initial_cache, frozen_sha256, canonical_hash(task.available_tools),
                                      task.spec.snapshot_sha256, ensemble_size))
    return Grid(tuple(units), dict(model), frozen_sha256, evidence_class)


def build_budget_ladder(suite: SwitchboardSuite, **options: Any) -> dict[int, Grid]:
    """Each preregistered finite cap has a separate grid identity."""
    return {tokens: build_grid(suite, tokens=tokens, **options) for tokens in TOKEN_LADDER}


@dataclass(frozen=True)
class ConflictUnit:
    task_id: str
    ledger: str
    trial: int
    seed: int


def build_conflict_grid(*, trials: int, seed: int = 0) -> tuple[ConflictUnit, ...]:
    """A separate paired design for the five implicit-decision controls."""
    from .conflicts import tasks

    if type(trials) is not int or not 1 <= trials <= 1000:
        raise ValueError("conflict trials must be between 1 and 1000")
    modes = ("off", "on")
    return tuple(ConflictUnit(task["id"], modes[(index + trial + offset) % 2], trial, seed + trial)
                 for trial in range(trials) for index, task in enumerate(tasks()) for offset in range(2))
