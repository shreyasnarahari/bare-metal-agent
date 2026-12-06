"""Deterministic grid expansion: task × mode × condition × trial episodes in a seeded, balanced order.

``RunConfig`` declares one experiment's scope and order: the ordered task ids,
the modes (all six by default), the conditions, ``K`` trials with their seed
rule, the block size (the frozen episode-worker count), the order seed, and
the initial cache state. ``build_experiment`` turns it into the part 1
``ExperimentManifest`` (which pins the suite, model, server, and frozen runtime
shape), and ``expand_grid`` produces the immutable ``EpisodeSpec`` of every
declared episode, keyed by the part 1 ``EpisodeKey``.

**Conditions.** ``ConditionSpec(kind, variant, lambda, epsilon, profile)`` maps
onto part 1's ``Condition``. ``ConditionSpec("clean", "clean", lambda=0,
epsilon=0)`` is unchanged. Part 4 executes ``fault``, ``env-perturb``, and
``prompt-perturb`` only when the spec embeds a sealed reviewed profile (built by
``plumbline.conditions.condition_spec``); a profile-less non-clean spec still
raises ``ConditionNotExecutable`` and an unknown kind is refused
(``ValueError``), never treated as clean. ``expand_grid(..., eligibility=)``
takes the condition plan's hook: a non-eligible resolved condition stays in the
grid with the declared reason ``condition:<applicability>`` (ineligible,
invalid perturbation, or invalid paraphrase), never dropped or run as clean.

**Order.** The cells ``(task_id, condition_id, trial)`` are sorted, shuffled
with the order seed, and cut into blocks of ``block_size`` cells by Waypoint's
``balanced_blocks``; block ``i`` takes row ``i mod rows`` of a Williams square
over the declared modes, so each mode occupies each position and follows every
other mode equally often where the arithmetic permits. Within a block the
episodes run mode by mode, so every mode runs at the same concurrency. The
exact ordered episode ids, blocks, seeds, initial cache state, and frozen shape
are in ``grid.json`` (``GridPlan``), written once and compared exactly on
resume.

**Seeds.** ``TrialSpec`` assigns one seed per trial: ``trial_offset`` (``base +
trial``, the default) or ``fixed`` (``base`` for every trial). The seed is part
of the episode identity and is what the broker passes to the model client.

**Scope.** ``K=8`` over every suite task and all six modes is the brief's full
matrix; anything smaller is a declared subset (``scope.full_matrix`` false) and
is never called the full matrix. Every ineligible cell stays in the grid (it
runs through its runner and commits ``unsupported`` with the declared reason),
and every suite task or mode outside the declared scope is listed with a
reason. A declared ``only`` set selects exact episode ids for a smoke or a
resume without changing any other cell's identity.
"""

from __future__ import annotations

import json
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from waypoint.eval.runner import MATRIX_MODES, Block, balanced_blocks
from waypoint.types import Mode, check_run_id

from .types import CLEAN_CONDITION, Condition, ConditionKind, EpisodeKey, check_episode_id

GRID_VERSION = 1
PLUMBLINE_MODES = MATRIX_MODES
SEED_RULES = ("trial_offset", "fixed")
CACHE_STATES = ("cold", "warm")
FULL_MATRIX_TRIALS = 8
MAX_BLOCK_SIZE = 256


class ConditionNotExecutable(ValueError):
    """A declared non-clean condition without a sealed reviewed profile (declare it through ``condition_spec``)."""


class GridMismatch(RuntimeError):
    """The grid on disk (or an experiment manifest) belongs to a different declared grid: resume is refused."""


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


@dataclass(frozen=True)
class ConditionSpec:
    """One declared condition: a kind, a variant, and its intensity ``lambda`` and magnitude ``epsilon``."""

    kind: str
    variant: str
    lam: float = 0.0
    epsilon: float = 0.0
    profile: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        try:
            kind = ConditionKind(self.kind)
        except ValueError:
            raise ValueError(f"unknown condition kind {self.kind!r}; it is refused, never treated as clean") from None
        object.__setattr__(self, "kind", kind.value)
        object.__setattr__(self, "lam", _number(self.lam, "lambda"))
        object.__setattr__(self, "epsilon", _number(self.epsilon, "epsilon"))
        if kind is ConditionKind.CLEAN and (self.variant != "clean" or self.lam != 0.0 or self.epsilon != 0.0
                                            or self.profile is not None):
            raise ValueError("the clean condition is exactly kind=clean, variant=clean, lambda=0, epsilon=0")
        if self.profile is not None:
            object.__setattr__(self, "profile", json.loads(json.dumps(dict(self.profile), sort_keys=True)))
        self.condition()  # validates the variant label

    def condition(self) -> Condition:
        if self.kind == ConditionKind.CLEAN.value:
            return CLEAN_CONDITION
        parameters: dict[str, Any] = {"lambda": self.lam, "epsilon": self.epsilon}
        if self.profile is not None:
            parameters["profile"] = dict(self.profile)
        return Condition(self.kind, self.variant, parameters)

    @property
    def condition_id(self) -> str:
        return self.condition().condition_id

    @property
    def condition_hash(self) -> str:
        return self.condition().condition_hash

    @property
    def executable(self) -> bool:
        return self.condition().executable

    def as_dict(self) -> dict[str, Any]:
        value = {"kind": self.kind, "variant": self.variant, "lambda": self.lam, "epsilon": self.epsilon,
                 "condition_id": self.condition_id, "condition_hash": self.condition_hash}
        if self.profile is not None:
            value["profile"] = dict(self.profile)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ConditionSpec:
        allowed = {"kind", "variant", "lambda", "epsilon", "condition_id", "condition_hash", "profile"}
        if not isinstance(value, Mapping) or set(value) - allowed or not {"kind", "variant"} <= set(value):
            raise ValueError("a condition spec has kind, variant, lambda, and epsilon")
        spec = cls(value["kind"], value["variant"], value.get("lambda", 0.0), value.get("epsilon", 0.0),
                   value.get("profile"))
        for name in ("condition_id", "condition_hash"):
            if name in value and value[name] != getattr(spec, name):
                raise ValueError(f"condition spec {name} does not match its fields")
        return spec


CLEAN_SPEC = ConditionSpec("clean", "clean")


@dataclass(frozen=True)
class TrialSpec:
    """``K`` trials and the rule that assigns each trial its seed."""

    trials: int
    seed_rule: str = "trial_offset"
    base_seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.trials, bool) or not isinstance(self.trials, int) or not 1 <= self.trials <= 100:
            raise ValueError("K (trials) must be an integer in [1, 100]")
        if self.seed_rule not in SEED_RULES:
            raise ValueError(f"seed_rule must be one of {SEED_RULES}")
        if isinstance(self.base_seed, bool) or not isinstance(self.base_seed, int) or not 0 <= self.base_seed < 2**62:
            raise ValueError("base_seed must be a non-negative integer below 2**62")

    @property
    def seeds(self) -> tuple[int, ...]:
        if self.seed_rule == "fixed":
            return (self.base_seed,) * self.trials
        return tuple(self.base_seed + trial for trial in range(self.trials))

    def as_dict(self) -> dict[str, Any]:
        return {"trials": self.trials, "seed_rule": self.seed_rule, "base_seed": self.base_seed, "seeds": list(self.seeds)}


@dataclass(frozen=True)
class RunConfig:
    """One experiment's declared scope and order (module docstring)."""

    run_id: str
    task_ids: tuple[str, ...]
    trials: TrialSpec
    block_size: int
    modes: tuple[str, ...] = PLUMBLINE_MODES
    conditions: tuple[ConditionSpec, ...] = (CLEAN_SPEC,)
    order_seed: int = 0
    initial_cache_state: str = "cold"

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        object.__setattr__(self, "modes", tuple(Mode(mode).value for mode in self.modes))
        object.__setattr__(self, "conditions", tuple(self.conditions))
        if not self.task_ids or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("task_ids is a non-empty ordered list without duplicates")
        if not self.modes or len(set(self.modes)) != len(self.modes):
            raise ValueError("modes is a non-empty list without duplicates")
        if not set(self.modes) <= set(PLUMBLINE_MODES):
            raise ValueError(f"modes must be among {PLUMBLINE_MODES}")
        if not self.conditions or not all(isinstance(item, ConditionSpec) for item in self.conditions):
            raise ValueError("conditions is a non-empty list of ConditionSpec")
        if len({item.condition_id for item in self.conditions}) != len(self.conditions):
            raise ValueError("conditions has duplicate ids")
        blocked = [item.condition_id for item in self.conditions if not item.executable]
        if blocked:
            raise ConditionNotExecutable(f"conditions {blocked} are not executable in part 2 form: declare non-clean "
                                         "conditions through plumbline.conditions.condition_spec (part 4)")
        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int) or not 1 <= self.block_size <= MAX_BLOCK_SIZE:
            raise ValueError(f"block_size (the frozen episode workers) must be an integer in [1, {MAX_BLOCK_SIZE}]")
        if isinstance(self.order_seed, bool) or not isinstance(self.order_seed, int) or self.order_seed < 0:
            raise ValueError("order_seed must be a non-negative integer")
        if self.initial_cache_state not in CACHE_STATES:
            raise ValueError(f"initial_cache_state must be one of {CACHE_STATES}")
        if len(self.task_ids) * len(self.modes) * len(self.conditions) * self.trials.trials > 100_000:
            raise ValueError("the declared grid is larger than 100000 episodes")

    def as_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "task_ids": list(self.task_ids), "modes": list(self.modes),
                "conditions": [item.as_dict() for item in self.conditions], "trials": self.trials.as_dict(),
                "block_size": self.block_size, "order_seed": self.order_seed,
                "initial_cache_state": self.initial_cache_state}


def build_experiment(config: RunConfig, suite: Any, **identity: Any) -> Any:
    """The part 1 ``ExperimentManifest`` for ``config`` (``identity``: model, generation, serving, scheduler, ...)."""
    from .manifest import build_experiment_manifest

    return build_experiment_manifest(
        config.run_id, suite, task_ids=list(config.task_ids), modes=list(config.modes),
        conditions=[item.condition() for item in config.conditions], trials=config.trials.trials,
        seeds=list(config.trials.seeds), **identity,
    )


@dataclass(frozen=True)
class EpisodeSpec:
    """One declared episode: its key, condition, seed, and place in the balanced order."""

    key: EpisodeKey
    condition: ConditionSpec
    block: int
    position: int
    eligible: bool
    declared_reason: str | None = None

    def __post_init__(self) -> None:
        if self.key.condition_id != self.condition.condition_id or self.key.condition_hash != self.condition.condition_hash:
            raise ValueError("the episode key names a different condition")
        if self.eligible != (self.declared_reason is None):
            raise ValueError("an ineligible episode declares its reason (and only an ineligible one does)")

    @property
    def episode_id(self) -> str:
        return self.key.episode_id

    @property
    def task_id(self) -> str:
        return self.key.task_id

    @property
    def mode(self) -> str:
        return self.key.mode

    @property
    def trial(self) -> int:
        return self.key.trial

    @property
    def seed(self) -> int:
        return self.key.seed

    def as_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "key": self.key.as_dict(), "condition": self.condition.as_dict(),
                "block": self.block, "position": self.position, "eligible": self.eligible,
                "declared_reason": self.declared_reason}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EpisodeSpec:
        names = {"episode_id", "key", "condition", "block", "position", "eligible", "declared_reason"}
        if not isinstance(value, Mapping) or set(value) != names:
            raise ValueError(f"an episode spec has exactly {sorted(names)}")
        spec = cls(EpisodeKey.from_dict(value["key"]), ConditionSpec.from_dict(value["condition"]), int(value["block"]),
                   int(value["position"]), bool(value["eligible"]), value["declared_reason"])
        if spec.episode_id != check_episode_id(value["episode_id"]):
            raise ValueError("episode_id does not match the key")
        return spec


@dataclass(frozen=True)
class GridPlan:
    """The exact declared grid: ordered episodes, blocks, seeds, scope, and every listed omission."""

    run_id: str
    experiment_sha256: str
    config: Mapping[str, Any]
    blocks: tuple[Mapping[str, Any], ...]
    episodes: tuple[EpisodeSpec, ...]
    listed: Mapping[str, Any]
    scope: Mapping[str, Any]
    frozen_sha256: str | None
    version: int = GRID_VERSION
    _by_id: dict[str, EpisodeSpec] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        ids = [spec.episode_id for spec in self.episodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate episode ids in the grid")
        if [spec.position for spec in self.episodes] != list(range(len(self.episodes))):
            raise ValueError("episode positions are the contiguous execution order")
        self._by_id.update({spec.episode_id: spec for spec in self.episodes})

    @property
    def order(self) -> list[str]:
        return [spec.episode_id for spec in self.episodes]

    def by_id(self) -> dict[str, EpisodeSpec]:
        return dict(self._by_id)

    def spec(self, episode_id: str) -> EpisodeSpec:
        try:
            return self._by_id[episode_id]
        except KeyError:
            raise KeyError(f"{episode_id} is not declared by this grid") from None

    def select(self, only: Collection[str] | None) -> list[EpisodeSpec]:
        """The declared episodes in order, restricted to ``only`` (exact ids; an unknown id is refused)."""
        if only is None:
            return list(self.episodes)
        wanted = set(only)
        unknown = sorted(wanted - set(self._by_id))
        if unknown:
            raise KeyError(f"only names episode ids this grid does not declare: {unknown[:5]}")
        return [spec for spec in self.episodes if spec.episode_id in wanted]

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "run_id": self.run_id, "experiment_sha256": self.experiment_sha256,
                "config": dict(self.config), "blocks": [dict(block) for block in self.blocks],
                "episodes": [spec.as_dict() for spec in self.episodes], "order": self.order,
                "listed": dict(self.listed), "scope": dict(self.scope), "frozen_sha256": self.frozen_sha256}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GridPlan:
        names = {"version", "run_id", "experiment_sha256", "config", "blocks", "episodes", "order", "listed", "scope",
                 "frozen_sha256"}
        if not isinstance(value, Mapping) or set(value) - {"sha256"} != names:
            raise ValueError("a grid plan has exactly its declared fields")
        if value["version"] != GRID_VERSION:
            raise ValueError(f"grid version {value['version']!r} is not {GRID_VERSION}")
        plan = cls(value["run_id"], value["experiment_sha256"], dict(value["config"]),
                   tuple(dict(block) for block in value["blocks"]),
                   tuple(EpisodeSpec.from_dict(item) for item in value["episodes"]), dict(value["listed"]),
                   dict(value["scope"]), value["frozen_sha256"])
        if plan.order != list(value["order"]):
            raise ValueError("the grid order does not match its episodes")
        if "sha256" in value and value["sha256"] != plan.sha256:
            raise ValueError("the grid hash does not match its contents")
        return plan


def _check_experiment(config: RunConfig, experiment: Any) -> None:
    expected = {"run_id": config.run_id, "task_ids": tuple(config.task_ids), "modes": tuple(config.modes),
                "trials": config.trials.trials, "seeds": tuple(config.trials.seeds),
                "conditions": tuple(item.condition_id for item in config.conditions)}
    actual = {"run_id": experiment.run_id, "task_ids": tuple(experiment.task_ids), "modes": tuple(experiment.modes),
              "trials": experiment.trials, "seeds": tuple(experiment.seeds),
              "conditions": tuple(item["condition_id"] for item in experiment.conditions)}
    for name, value in expected.items():
        if actual[name] != value:
            raise GridMismatch(f"the experiment manifest's {name} differs from the run config")


def expand_grid(config: RunConfig, experiment: Any, suite: Any, *, frozen_sha256: str | None = None,
                eligibility: Any = None) -> GridPlan:
    """Every declared episode of ``config`` in the balanced order (module docstring). ``eligibility(key, condition)``
    returns ``condition:<applicability>`` for an episode whose resolved condition cannot run (part 4)."""
    _check_experiment(config, experiment)
    by_id = suite.by_id()
    missing = [task_id for task_id in config.task_ids if task_id not in by_id]
    if missing:
        raise KeyError(f"task ids are not in the suite: {missing[:5]}")
    cells = [(task_id, condition.condition_id, trial) for task_id in config.task_ids for condition in config.conditions
             for trial in range(config.trials.trials)]
    blocks: list[Block] = balanced_blocks(cells, config.modes, block_size=config.block_size, seed=config.order_seed)
    conditions = {item.condition_id: item for item in config.conditions}
    episodes: list[EpisodeSpec] = []
    ineligible: list[dict[str, Any]] = []
    for block in blocks:
        for mode in block.modes:
            for task_id, condition_id, trial in block.cells:
                task = by_id[task_id]
                key = experiment.episode_key(task_id, mode, condition_id, trial)
                eligible = task.eligible(mode)
                reason = None if eligible else task.ineligible_reasons[mode]
                if eligible and eligibility is not None and conditions[condition_id].kind != ConditionKind.CLEAN.value:
                    reason = eligibility(key, experiment.condition(condition_id))
                    eligible = reason is None
                spec = EpisodeSpec(key, conditions[condition_id], block.index, len(episodes), eligible, reason)
                episodes.append(spec)
                if not eligible:
                    ineligible.append({"episode_id": spec.episode_id, "task_id": task_id, "mode": mode,
                                       "condition_id": condition_id, "trial": trial, "reason": reason})
    declared = set(config.task_ids)
    omitted_tasks = [{"task_id": task.task_id, "reason": "outside_declared_scope"} for task in suite.tasks
                     if task.task_id not in declared]
    omitted_modes = [{"mode": mode, "reason": "mode_not_declared"} for mode in PLUMBLINE_MODES if mode not in config.modes]
    full = (not omitted_tasks and not omitted_modes and config.trials.trials >= FULL_MATRIX_TRIALS)
    conditioned = [item for item in ineligible if str(item["reason"]).startswith("condition:")]
    if conditioned:
        listed_conditions = {"condition_ineligible": conditioned}
    else:
        listed_conditions = {}
    scope = {"tasks": len(config.task_ids), "suite_tasks": len(suite.tasks), "modes": len(config.modes),
             "conditions": [item.condition_id for item in config.conditions], "trials": config.trials.trials,
             "episodes": len(episodes), "eligible": len(episodes) - len(ineligible), "full_matrix": full,
             "label": "full_matrix" if full else "declared_subset"}
    listed = {"ineligible": ineligible, "omitted_tasks": omitted_tasks, "omitted_modes": omitted_modes,
              **listed_conditions}
    return GridPlan(config.run_id, experiment.sha256, config.as_dict(), tuple(block.as_dict() for block in blocks),
                    tuple(episodes), listed, scope, frozen_sha256)


def open_grid(path: Any, plan: GridPlan) -> GridPlan:
    """Write ``grid.json`` once (atomically); on resume require the identical grid (``GridMismatch`` otherwise)."""
    from pathlib import Path

    from toolsmith.evaluation.runner import atomic_write_json
    from toolsmith.json_utils import strict_json_loads

    path = Path(path)
    value = {**plan.as_dict(), "sha256": plan.sha256}
    if path.exists():
        recorded = strict_json_loads(path.read_text(encoding="utf-8"))
        if recorded != value:
            changed = sorted(key for key in set(recorded) | set(value) if recorded.get(key) != value.get(key))
            raise GridMismatch(f"{path.name} holds a different grid (fields {changed[:6]}); use a new run id")
        return plan
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, value)
    return plan


def mode_balance(plan: GridPlan) -> dict[str, Any]:
    """How often each mode occupies each within-block position and follows each other mode (order evidence)."""
    positions: dict[str, list[int]] = {}
    follows: dict[str, dict[str, int]] = {}
    for block in plan.blocks:
        modes = list(block["modes"])
        for index, mode in enumerate(modes):
            positions.setdefault(mode, [0] * len(modes))[index] += 1
            if index:
                follows.setdefault(mode, {}).setdefault(modes[index - 1], 0)
                follows[mode][modes[index - 1]] += 1
    return {"positions": positions, "follows": follows, "blocks": len(plan.blocks)}


__all__ = [
    "CACHE_STATES",
    "CLEAN_SPEC",
    "ConditionNotExecutable",
    "ConditionSpec",
    "EpisodeSpec",
    "FULL_MATRIX_TRIALS",
    "GRID_VERSION",
    "GridMismatch",
    "GridPlan",
    "PLUMBLINE_MODES",
    "RunConfig",
    "SEED_RULES",
    "TrialSpec",
    "build_experiment",
    "expand_grid",
    "mode_balance",
    "open_grid",
]
