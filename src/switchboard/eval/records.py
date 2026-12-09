"""Switchboard's queue record and the generic row consumed by Plumbline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from toolsmith.evaluation.models import canonical_hash
from waypoint.tasks import safe_relative

from ..types import AGENT_OUTCOMES, TeamEpisodeKey, TeamOutcome, check_sha256
from .grid import PAIR_FIELDS

RECORD_VERSION = 1


@dataclass(frozen=True)
class TeamEpisodeRecord:
    key: TeamEpisodeKey
    pair: Mapping[str, Any]
    cluster: str
    family: str
    compatibility: Mapping[str, Any]
    outcome: str
    exclusion: str | None
    success: bool | None
    before_sha256: str
    final_state_sha256: str | None
    oracle_sha256: str | None
    first_failing_field: str | None
    calls_by_role: Mapping[str, int]
    prompt_tokens: int
    completion_tokens: int
    charged_tokens: int
    tool_calls: int
    wall_s: float
    observations: tuple[Mapping[str, Any], ...]
    verifier: tuple[Mapping[str, Any], ...]
    stages: tuple[Mapping[str, Any], ...]
    substeps_wrong: tuple[str, ...]
    links: Mapping[str, str]
    replay_ok: bool
    evidence_class: str
    version: int = RECORD_VERSION

    def __post_init__(self) -> None:
        outcome = TeamOutcome(self.outcome)
        if self.version != RECORD_VERSION or not self.replay_ok or not self.links:
            raise ValueError("the queue requires a replay-verified versioned record and evidence links")
        if set(self.pair) != set(PAIR_FIELDS) or any(self.pair[field] != expected for field, expected in (
                ("suite_sha256", self.key.suite_hash), ("task_id", self.key.task_id),
                ("trial", self.key.trial), ("seed", self.key.seed))):
            raise ValueError("pair identity differs from the episode key")
        if outcome in AGENT_OUTCOMES:
            if type(self.success) is not bool or self.success != (outcome is TeamOutcome.SUCCESS) or self.exclusion:
                raise ValueError("invalid counted outcome")
            for name, digest in (("final_state_sha256", self.final_state_sha256), ("oracle_sha256", self.oracle_sha256)):
                # An interrupted effect has no trustworthy final state to hash.
                if outcome is not TeamOutcome.UNKNOWN_EFFECTS:
                    check_sha256(digest, name)
        elif self.success is not None or not self.exclusion:
            raise ValueError("excluded outcomes require an explicit reason")
        check_sha256(self.before_sha256, "before_sha256")
        for name, digest in self.links.items():
            if not safe_relative(name):
                raise ValueError("evidence links must be run-relative")
            check_sha256(digest, "link")
        if any(type(value) is not int or value < 0 for value in (
                *self.calls_by_role.values(), self.prompt_tokens, self.completion_tokens, self.charged_tokens, self.tool_calls)):
            raise ValueError("usage must be nonnegative and integral")
        if self.charged_tokens < self.prompt_tokens + self.completion_tokens:
            raise ValueError("charged tokens cannot omit actual usage")

    @property
    def episode_id(self) -> str:
        return self.key.team_id

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TeamEpisodeRecord:
        if set(value) != set(cls.__dataclass_fields__):
            raise ValueError("unexpected episode record fields")
        data = dict(value)
        data["key"] = TeamEpisodeKey.from_dict(data["key"])
        for field in ("observations", "verifier", "stages", "substeps_wrong"):
            data[field] = tuple(data[field])
        return cls(**data)

    def plumbline_row(self) -> dict[str, Any]:
        return {**self.pair, "episode_id": self.episode_id, "topology": self.key.topology, "cluster": self.cluster,
                "family": self.family, "success": self.success, "outcome": self.outcome, "exclusion": self.exclusion,
                "tokens_total": self.prompt_tokens + self.completion_tokens, "charged_tokens": self.charged_tokens,
                "calls_total": sum(self.calls_by_role.values()), "tool_calls": self.tool_calls, "wall_s": self.wall_s,
                "tools": [call["tool"] for call in self.observations], "compatibility": dict(self.compatibility),
                "substep_wrong": bool(self.substeps_wrong), "worker_actions": list(self.observations),
                "evidence_class": self.evidence_class}
