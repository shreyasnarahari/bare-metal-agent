"""An explainable rule router, fitted on training tasks only and evaluated once on held-out recorded outcomes.

**Split.** ``ROUTER_CONFIG_VERSION = 1`` uses only the 40 main tasks.
``split_tasks`` takes task ids and families only (no outcome is read), shuffles
each family with a declared seed, and assigns 20 training and 20 held-out tasks
stratified by family; the split is hashed. Conflict tasks and public benchmarks
never enter fitting.

**Features** (available before selecting a topology): the lead PlanIR's parallel
width (most nodes on one dependency level) and dependency depth (longest chain),
the task's actual available tool count, its declared family, and the single-agent
(``sas``) pass rate of that family computed from **training rows only**.
Held-out outcomes, wall time, slot telemetry, and target-topology scores are
never features; ``task_features`` takes nothing else.

**Fitting.** ``fit_router`` searches a small rule grid (an ordered decision list:
use ``sas`` when the family's training ``sas`` rate is at least a threshold; else
a declared deep team when the plan depth reaches a threshold; else a declared wide
team when the plan width reaches a threshold; else a default) on training tasks
under the declared objective ``mean success - lambda * mean tokens / 1000`` with
the tie-break lower mean tokens, then fewer conditions, then the rule text. The
paper's capability/saturation figures are not defaults. ``FrozenRouter`` holds the
rule, feature schema, training statistics, objective, and split hash; its
``sha256`` is fixed before any held-out row is read.

**Held-out evaluation.** ``evaluate_router`` refuses training ids and looks up, for
each held-out task, the already recorded equal-cap outcomes of the selected
topology (no extra model run). It reports success, tokens, correct tasks per
minute where wall evidence exists, regret against the best recorded topology,
and task-paired comparisons with ``always_sas`` and the declared
``always_orchestrator`` team rule (cluster bootstrap interval, sign-flip p,
unpaired ids). A comparison is ``win`` or ``loss`` only when its interval excludes
zero; otherwise it is ``inconclusive``. Losing and inconclusive routers are
reported as such.
"""

from __future__ import annotations

import itertools
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from statistics import fmean
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..types import TOPOLOGIES

ROUTER_CONFIG_VERSION = 1
FEATURES = ("plan_width", "plan_depth", "tool_count", "family", "family_sas_rate")
ALWAYS_TEAM = "orchestrator"
TEAMS = tuple(topology for topology in TOPOLOGIES if topology != "sas")
DEFAULT_LAMBDA = 0.01
TIE_BREAK = ("higher objective", "lower mean tokens", "fewer conditions", "rule text")


class RouterError(ValueError):
    pass


def split_tasks(tasks: Sequence[tuple[str, str]], *, seed: int = 0, train: int = 20) -> dict[str, Any]:
    """A family-stratified train/held-out split from ``(task_id, family)`` pairs only (module docstring)."""
    ids = [task_id for task_id, _ in tasks]
    if len(set(ids)) != len(ids) or not 0 < train < len(ids):
        raise RouterError("task ids must be unique and the training size inside the task count")
    families: dict[str, list[str]] = defaultdict(list)
    for task_id, family in sorted(tasks):
        families[family].append(task_id)
    total = len(ids)
    quotas = {family: len(members) * train / total for family, members in families.items()}
    counts = {family: int(quota) for family, quota in quotas.items()}
    for family in sorted(quotas, key=lambda name: (-(quotas[name] - counts[name]), name))[:train - sum(counts.values())]:
        counts[family] += 1
    chosen: list[str] = []
    for family in sorted(families):
        members = list(families[family])
        random.Random(f"{seed}:{family}").shuffle(members)
        chosen += members[:counts[family]]
    training = sorted(chosen)
    held_out = sorted(set(ids) - set(chosen))
    body = {"version": ROUTER_CONFIG_VERSION, "seed": seed, "train": training, "test": held_out,
            "by_family": {family: {"train": sorted(set(members) & set(training)),
                                   "test": sorted(set(members) & set(held_out))} for family, members in families.items()}}
    return {**body, "sha256": canonical_hash(body)}


def plan_shape(plan: Mapping[str, Any] | None) -> dict[str, int | None]:
    """Width (most nodes on one dependency level) and depth (longest chain) of a PlanIR, or nulls without one."""
    if not plan or not plan.get("nodes"):
        return {"width": None, "depth": None}
    nodes = {node["id"]: list(node.get("deps") or []) for node in plan["nodes"]}
    level: dict[str, int] = {}

    def depth(node: str, active: tuple[str, ...] = ()) -> int:
        if node in level:
            return level[node]
        if node in active:
            raise RouterError("the PlanIR has a dependency cycle")
        value = 1 + max((depth(dep, (*active, node)) for dep in nodes[node] if dep in nodes), default=0)
        level[node] = value
        return value

    for node in nodes:
        depth(node)
    widths = defaultdict(int)
    for value in level.values():
        widths[value] += 1
    return {"width": max(widths.values()), "depth": max(level.values())}


def recorded_plan(episode: Any) -> dict[str, Any] | None:
    """The first committed PlanIR in a recorded episode's Waypoint run journal (the lead plan, before any outcome)."""
    import json
    from pathlib import Path

    for path in sorted(Path(episode).rglob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if '"plan_committed"' not in line:
                continue
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if record.get("event") == "plan_committed" and isinstance(record.get("plan"), dict):
                return record["plan"]
    return None


def family_sas_rates(rows: Sequence[Mapping[str, Any]], train_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    """The ``sas`` pass rate per family from counted training rows only."""
    allowed = set(train_ids)
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if row["topology"] != "sas" or row["task_id"] not in allowed or row.get("success") is None:
            continue
        counts[row["family"]][0] += bool(row["success"])
        counts[row["family"]][1] += 1
    return {family: {"successes": s, "trials": n, "rate": s / n if n else None} for family, (s, n) in sorted(counts.items())}


def task_features(*, task_id: str, family: str, tool_count: int, plan: Mapping[str, Any] | None,
                  family_rates: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    shape = plan_shape(plan)
    return {"task_id": task_id, "plan_width": shape["width"], "plan_depth": shape["depth"], "tool_count": int(tool_count),
            "family": family, "family_sas_rate": (family_rates.get(family) or {}).get("rate")}


@dataclass(frozen=True)
class RouterRule:
    sas_rate_min: float | None
    depth_min: int | None
    deep_team: str
    width_min: int | None
    wide_team: str
    default: str = "sas"

    def __post_init__(self) -> None:
        if self.deep_team not in TEAMS or self.wide_team not in TEAMS or self.default not in ("sas", ALWAYS_TEAM):
            raise RouterError("rule topologies must be declared Switchboard topologies")

    def choose(self, features: Mapping[str, Any]) -> str:
        rate, depth, width = features.get("family_sas_rate"), features.get("plan_depth"), features.get("plan_width")
        if self.sas_rate_min is not None and rate is not None and rate >= self.sas_rate_min:
            return "sas"
        if self.depth_min is not None and depth is not None and depth >= self.depth_min:
            return self.deep_team
        if self.width_min is not None and width is not None and width >= self.width_min:
            return self.wide_team
        return self.default

    @property
    def conditions(self) -> int:
        return sum(value is not None for value in (self.sas_rate_min, self.depth_min, self.width_min))

    def text(self) -> str:
        clauses = []
        if self.sas_rate_min is not None:
            clauses.append(f"family sas rate >= {self.sas_rate_min:g}: sas")
        if self.depth_min is not None:
            clauses.append(f"plan depth >= {self.depth_min}: {self.deep_team}")
        if self.width_min is not None:
            clauses.append(f"plan width >= {self.width_min}: {self.wide_team}")
        parts = [("if " if index == 0 else "elif ") + clause for index, clause in enumerate(clauses)]
        return "; ".join([*parts, f"else: {self.default}"] if parts else [f"always {self.default}"])

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "text": self.text()}


def outcome_table(rows: Sequence[Mapping[str, Any]], task_ids: Sequence[str]) -> dict[tuple[str, str], dict[str, Any]]:
    """Counted recorded outcomes per (task, topology) for the given tasks (excluded rows are never counted)."""
    allowed = set(task_ids)
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row["task_id"] not in allowed or row.get("success") is None:
            continue
        cell = table.setdefault((row["task_id"], row["topology"]), {"successes": 0, "trials": 0, "tokens": 0,
                                                                    "wall_s": 0.0, "episodes": []})
        cell["successes"] += bool(row["success"])
        cell["trials"] += 1
        cell["tokens"] += int(row.get("tokens_total") or 0)
        cell["wall_s"] += float(row.get("wall_s") or 0.0)
        cell["episodes"].append(row["episode_id"])
    return table


def _score(rule: RouterRule, features: Mapping[str, Mapping[str, Any]], table: Mapping[tuple[str, str], Mapping[str, Any]],
           lam: float) -> tuple[float, float, float] | None:
    rates, tokens = [], []
    for task_id, item in features.items():
        cell = table.get((task_id, rule.choose(item)))
        if not cell or not cell["trials"]:
            return None  # a rule that picks an unrecorded cell is infeasible, never imputed
        rates.append(cell["successes"] / cell["trials"])
        tokens.append(cell["tokens"] / cell["trials"])
    success, mean_tokens = fmean(rates), fmean(tokens)
    return success - lam * mean_tokens / 1000, success, mean_tokens


def rule_grid(features: Mapping[str, Mapping[str, Any]]) -> list[RouterRule]:
    rates = sorted({item["family_sas_rate"] for item in features.values() if item["family_sas_rate"] is not None})
    depths = sorted({item["plan_depth"] for item in features.values() if item["plan_depth"] is not None})
    widths = sorted({item["plan_width"] for item in features.values() if item["plan_width"] is not None})
    grid = []
    for rate, depth, deep, width, wide, default in itertools.product(
            [None, *rates], [None, *depths], TEAMS, [None, *widths], TEAMS, ("sas", ALWAYS_TEAM)):
        if depth is None and deep != TEAMS[0] or width is None and wide != TEAMS[0]:
            continue  # an unused branch's team is irrelevant; keep one representative
        grid.append(RouterRule(rate, depth, deep, width, wide, default))
    return grid


@dataclass(frozen=True)
class FrozenRouter:
    rule: Mapping[str, Any]
    feature_schema: tuple[str, ...]
    training_stats: Mapping[str, Any]
    objective: Mapping[str, Any]
    split_sha256: str
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    training: Mapping[str, Any]
    version: int = ROUTER_CONFIG_VERSION

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["feature_schema"], value["train_ids"], value["test_ids"] = (list(self.feature_schema), list(self.train_ids),
                                                                          list(self.test_ids))
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    def router(self) -> RouterRule:
        return RouterRule(**{key: value for key, value in self.rule.items() if key != "text"})


def fit_router(features: Mapping[str, Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], *,
               split: Mapping[str, Any], family_rates: Mapping[str, Any], lam: float = DEFAULT_LAMBDA) -> FrozenRouter:
    """The best training rule under the declared objective and tie-break, frozen before any held-out row is read."""
    train = set(split["train"])
    if set(features) != train:
        raise RouterError("fit on exactly the training tasks")
    if any(row["task_id"] in set(split["test"]) for row in rows):
        raise RouterError("held-out rows were passed to fitting")
    table = outcome_table(rows, sorted(train))
    best = None
    evaluated = 0
    for rule in rule_grid(features):
        score = _score(rule, features, table, lam)
        if score is None:
            continue
        evaluated += 1
        key = (-score[0], score[2], rule.conditions, rule.text())
        if best is None or key < best[0]:
            best = (key, rule, score)
    if best is None:
        raise RouterError("no feasible rule: some training cells have no counted outcome")
    _, rule, (objective, success, tokens) = best
    return FrozenRouter(rule.as_dict(), FEATURES, {"family_sas_rates": dict(family_rates)},
                        {"name": "mean success - lambda * mean tokens / 1000", "lambda": lam, "tie_break": list(TIE_BREAK)},
                        split["sha256"], tuple(sorted(train)), tuple(split["test"]),
                        {"objective": objective, "success": success, "mean_tokens": tokens, "rules_evaluated": evaluated,
                         "table_sha256": canonical_hash({f"{k[0]}|{k[1]}": v for k, v in sorted(table.items())})})


def _paired(per_task: Mapping[str, tuple[float, float]], clusters: Mapping[str, str], *, iterations: int,
            seed: int) -> dict[str, Any]:
    from plumbline import stats

    differences = {task: router - baseline for task, (router, baseline) in per_task.items()}
    interval = stats.cluster_bootstrap(differences, clusters, iterations=iterations, seed=seed)
    sums: dict[str, float] = defaultdict(float)
    for task, value in differences.items():
        sums[clusters[task]] += value
    greater = stats.sign_flip_test(list(sums.values()), alternative="greater", seed=seed) if sums else None
    less = stats.sign_flip_test(list(sums.values()), alternative="less", seed=seed) if sums else None
    bounds = interval.get("interval")
    verdict = ("win" if bounds and bounds[0] > 0 else "loss" if bounds and bounds[1] < 0 else "inconclusive")
    return {"tasks": len(differences), "mean_difference": fmean(differences.values()) if differences else None,
            "interval": interval, "sign_flip_greater": greater, "sign_flip_less": less, "verdict": verdict}


def evaluate_router(frozen: FrozenRouter, features: Mapping[str, Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], *,
                    clusters: Mapping[str, str], iterations: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Held-out success, cost, regret, and fixed-rule comparisons from recorded outcomes only (module docstring)."""
    test = set(frozen.test_ids)
    if set(features) != test or test & set(frozen.train_ids):
        raise RouterError("evaluate on exactly the frozen held-out tasks")
    rule = frozen.router()
    table = outcome_table(rows, sorted(test))
    tasks, missing = [], []
    comparisons: dict[str, dict[str, tuple[float, float]]] = {"always_sas": {}, f"always_{ALWAYS_TEAM}": {}}
    totals = {"successes": 0, "trials": 0, "tokens": 0, "wall_s": 0.0}
    for task_id in sorted(test):
        chosen = rule.choose(features[task_id])
        cell = table.get((task_id, chosen))
        recorded = {topology: table[(task_id, topology)] for topology in TOPOLOGIES if (task_id, topology) in table}
        if not cell or not cell["trials"]:
            missing.append({"task_id": task_id, "selected": chosen, "reason": "no counted recorded outcome"})
            continue
        rate = cell["successes"] / cell["trials"]
        best = max(recorded.items(), key=lambda item: (item[1]["successes"] / item[1]["trials"],
                                                       -item[1]["tokens"] / item[1]["trials"], item[0]))
        best_rate = best[1]["successes"] / best[1]["trials"]
        tasks.append({"task_id": task_id, "selected": chosen, "successes": cell["successes"], "trials": cell["trials"],
                      "tokens_mean": cell["tokens"] / cell["trials"], "best": best[0], "best_rate": best_rate,
                      "regret": best_rate - rate, "episodes": cell["episodes"]})
        for key, value in cell.items():
            if key in totals:
                totals[key] += value
        for name, baseline in (("always_sas", "sas"), (f"always_{ALWAYS_TEAM}", ALWAYS_TEAM)):
            base = table.get((task_id, baseline))
            if base and base["trials"]:
                comparisons[name][task_id] = (rate, base["successes"] / base["trials"])
    unpaired = {name: sorted(set(item["task_id"] for item in tasks) - set(per_task))
                for name, per_task in comparisons.items()}
    minutes = totals["wall_s"] / 60
    return {"version": ROUTER_CONFIG_VERSION, "frozen_sha256": frozen.sha256, "rule": dict(frozen.rule),
            "split_sha256": frozen.split_sha256, "tasks": tasks, "missing": missing,
            "success": {"successes": totals["successes"], "trials": totals["trials"],
                        "rate": totals["successes"] / totals["trials"] if totals["trials"] else None},
            "tokens": {"total": totals["tokens"], "mean_per_trial": totals["tokens"] / totals["trials"]
                       if totals["trials"] else None},
            "correct_per_minute": {"value": totals["successes"] / minutes if minutes else None,
                                   "basis": "summed episode wall time of the selected recorded cells; not a whole-phase "
                                            "throughput claim"},
            "regret": {"mean": fmean(item["regret"] for item in tasks) if tasks else None, "tasks": len(tasks)},
            "comparisons": {name: {**_paired(per_task, clusters, iterations=iterations, seed=seed),
                                   "unpaired": unpaired[name]} for name, per_task in comparisons.items()},
            "interpretation": "counterfactual lookup of recorded equal-cap outcomes; a win needs an interval above zero, "
                              "and losing or inconclusive results are reported as they are"}


__all__ = [
    "ALWAYS_TEAM",
    "DEFAULT_LAMBDA",
    "FEATURES",
    "FrozenRouter",
    "ROUTER_CONFIG_VERSION",
    "RouterError",
    "RouterRule",
    "evaluate_router",
    "family_sas_rates",
    "fit_router",
    "outcome_table",
    "plan_shape",
    "recorded_plan",
    "rule_grid",
    "split_tasks",
    "task_features",
]
