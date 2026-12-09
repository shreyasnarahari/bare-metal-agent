"""The topology boundary. A sealed request owns one shared budget and fresh initial state."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol

from plumbline.oracles import JournalView
from plumbline.snapshots import StateSnapshot
from toolsmith.evaluation.models import canonical_hash

from ..broker import BudgetedModelBroker
from ..tasks import SwitchboardSuite, SwitchboardTask
from ..types import TOPOLOGIES, TeamEpisodeKey

ADAPTER_VERSION = 1


@dataclass(frozen=True)
class TeamRequest:
    key: TeamEpisodeKey
    suite: SwitchboardSuite
    root: Path
    broker: BudgetedModelBroker
    model: Mapping[str, Any]
    frozen_sha256: str
    condition_id: str = "clean"
    condition_hash: str = field(default_factory=lambda: canonical_hash({"condition": "clean"}))
    ensemble_size: int = 3
    evidence_class: str = "cpu_control"

    def __post_init__(self) -> None:
        if self.key.topology not in TOPOLOGIES or self.key.suite_hash != self.suite.sha256:
            raise ValueError("request topology or suite identity differs")
        if self.evidence_class not in {"cpu_control", "live_unscored", "live"}:
            raise ValueError("unknown episode evidence class")
        if self.key.model_hash != canonical_hash(dict(self.model)) or self.broker.client.seed != self.key.seed:
            raise ValueError("request model or seed differs")
        if self.broker.root.parent.resolve() != self.root.resolve():
            raise ValueError("the broker belongs to a different episode directory")
        if type(self.ensemble_size) is not int or not 2 <= self.ensemble_size <= self.broker.budget.limits.max_fan_out:
            raise ValueError("ensemble size exceeds the frozen fan-out")
        if self.key.team_config_hash != self.configuration_sha256:
            raise ValueError("request admission or frozen configuration differs")

    @property
    def task(self) -> SwitchboardTask:
        return self.suite.by_id()[self.key.task_id]

    @property
    def configuration_sha256(self) -> str:
        return configuration_sha256(self.broker.cap.as_dict(), self.frozen_sha256, self.ensemble_size,
                                    self.condition_id, self.condition_hash)

    @property
    def before(self) -> StateSnapshot:
        spec = self.task.spec
        return self.suite.factory().initial_state(spec.fixture_id, spec.snapshot_sha256)


def configuration_sha256(cap: Mapping[str, Any], shape: str, k: int, condition_id: str, condition_hash: str) -> str:
    return canonical_hash({"adapter_version": ADAPTER_VERSION, "cap": dict(cap), "frozen_sha256": shape,
                           "ensemble_size": k, "condition_id": condition_id, "condition_hash": condition_hash})


@dataclass(frozen=True)
class TeamResult:
    outcome: str
    reason: str | None
    after: StateSnapshot | None
    view: JournalView
    worker_reads: tuple[dict[str, Any], ...] = ()
    verification: tuple[dict[str, Any], ...] = ()
    stages: tuple[dict[str, Any], ...] = ()
    answer_sha256: str | None = None


class TopologyAdapter(Protocol):
    topology: str
    def run(self, request: TeamRequest) -> TeamResult: ...
    def replay(self, request: TeamRequest) -> TeamResult: ...
