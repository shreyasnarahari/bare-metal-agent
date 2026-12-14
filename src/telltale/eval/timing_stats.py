"""Continuous paired latency and goodput statistics with explicit null rules.

Plumbline's ``MetricGate`` gates only pass@1, pass^k and the violation rate and is left unchanged; this module adds the
timing family beside it. Rows pair by Plumbline's exact pair key plus the load level; every unpaired, duplicate,
non-agent or excluded id is listed with its reason and never enters a difference.

**Statistic.** Percentiles are nearest-rank over the pooled raw samples of the paired rows, never an average of window
or per-task percentiles. The effect is the ratio ``B / A`` of the statistic and needs a positive raw baseline: a zero
or missing baseline is null, never infinity. The oriented improvement is ``1 - ratio`` for lower-is-better metrics and
``ratio - 1`` for higher-is-better ones, so a positive value is always better.

**Uncertainty.** Sample metrics use a cluster bootstrap over the declared suite clusters, recomputing both pooled
statistics in every replicate. Rate metrics (correct tasks per minute and SLO goodput) keep the whole-phase point
estimate and decompose it by suite cluster (each row carries an equal share of its phase's wall time), so the same
cluster bootstrap and test apply; a per-repetition test could never reach significance with three repetitions. A
one-sided cluster sign-flip test of the per-pair oriented relative differences gives the improvement
p-value, Holm-adjusted across the declared primary family only.

**Decisions.** ``improved`` when the interval's lower bound exceeds the margin and, for a primary metric, the adjusted
p-value is at most alpha; ``regressed`` when the whole interval lies on the worse side; otherwise ``inconclusive``. A
null case is ``inconclusive`` with its raw counts. The primary rule (one metric, or ``any_of_holm`` over the task-p95
and goodput pair) is fixed in the declaration before any outcome is read.

**Task goodput.** ``task_goodput`` counts a task only when its independent Plumbline verdict passed and every applicable
SLO is met: ``60 * good_tasks / whole_phase_minutes`` with the raw eligible, completed, correct and SLO-passing counts,
every excluded id and the full phase wall time. It is never vLLM's ``request_goodput``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from plumbline.stats import PAIR_KEY_FIELDS, cluster_bootstrap, holm, pair_rows, sign_flip_test
from toolsmith.evaluation.metrics import percentile

from ..slo import NOT_APPROVED, TaskObservation, meets_slo
from ..types import AGENT_OUTCOMES

TIMING_STATS_VERSION = 1
DIRECTIONS = ("higher_is_better", "lower_is_better")
QUANTILES = {"p50": 0.5, "p95": 0.95, "p99": 0.99}
SAMPLE_METRICS = {"task_wall_p95": ("task_wall_s", "task"), "step_p50": ("step_s", "step"),
                  "step_p95": ("step_s", "step"), "ttft_p95": ("ttft_s", "request"),
                  "tpot_p95": ("tpot_s", "request"), "itl_p95": ("itl_s", "request")}
RATE_METRICS = {"correct_per_minute": "correct", "slo_goodput": "slo_good"}
RULES = ("single", "any_of_holm")
PAIR_FIELDS = (*PAIR_KEY_FIELDS, "load")
MAX_LISTED = 12


class TimingConfigError(ValueError):
    """A timing declaration is invalid before any row is read."""


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class TimingMetric:
    name: str
    unit: str
    direction: str
    margin: float
    statistic: str
    scope: str

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise TimingConfigError(f"{self.name}: direction is one of {DIRECTIONS}")
        if not _number(self.margin) or not 0 <= self.margin < 1:
            raise TimingConfigError(f"{self.name}: margin is a relative change in [0, 1)")
        if self.name in SAMPLE_METRICS:
            if self.statistic not in QUANTILES or not self.name.endswith(self.statistic):
                raise TimingConfigError(f"{self.name}: the statistic is the named nearest-rank percentile")
            if self.scope != SAMPLE_METRICS[self.name][1] or self.direction != "lower_is_better":
                raise TimingConfigError(f"{self.name}: scope {SAMPLE_METRICS[self.name][1]}, lower is better")
        elif self.name in RATE_METRICS:
            if self.statistic != "rate" or self.scope != "phase" or self.direction != "higher_is_better":
                raise TimingConfigError(f"{self.name}: a phase rate, higher is better")
        else:
            raise TimingConfigError(f"unknown timing metric {self.name!r}")


@dataclass(frozen=True)
class TimingConfig:
    metrics: tuple[TimingMetric, ...]
    primary: tuple[str, ...]
    rule: str = "any_of_holm"
    alpha: float = 0.05
    level: float = 0.95
    bootstrap_iterations: int = 2000
    bootstrap_seed: int = 0
    randomization_iterations: int = 10000
    randomization_seed: int = 0
    exact_max_clusters: int = 16

    def __post_init__(self) -> None:
        names = [metric.name for metric in self.metrics]
        if len(set(names)) != len(names) or not self.primary or not set(self.primary) <= set(names):
            raise TimingConfigError("each metric is declared once and the primary family is declared")
        if self.rule not in RULES or (self.rule == "single") != (len(self.primary) == 1):
            raise TimingConfigError("rule single needs one primary metric; any_of_holm needs several")
        if self.rule == "any_of_holm" and set(self.primary) != {"task_wall_p95", "slo_goodput"}:
            raise TimingConfigError("any_of_holm is the pre-registered p95-task-latency OR goodput rule")
        if not 0 < self.alpha < 0.5 or not 0 < self.level < 1:
            raise TimingConfigError("alpha is in (0, 0.5) and level in (0, 1)")
        if min(self.bootstrap_iterations, self.randomization_iterations, self.exact_max_clusters) < 1:
            raise TimingConfigError("iterations and cluster limits are positive")

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TimingConfig:
        expected = {"metrics", "primary", "rule", "alpha", "level", "bootstrap", "randomization"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise TimingConfigError(f"timing fields are exactly {sorted(expected)}")
        try:
            return cls(tuple(TimingMetric(**item) for item in value["metrics"]), tuple(value["primary"]),
                       value["rule"], value["alpha"], value["level"], value["bootstrap"]["iterations"],
                       value["bootstrap"]["seed"], value["randomization"]["iterations"],
                       value["randomization"]["seed"], value["randomization"]["exact_max_clusters"])
        except (TypeError, KeyError) as exc:
            raise TimingConfigError(f"malformed timing declaration: {exc}") from None

    def as_dict(self) -> dict[str, Any]:
        return {"metrics": [asdict(metric) for metric in self.metrics], "primary": list(self.primary),
                "rule": self.rule, "alpha": self.alpha, "level": self.level,
                "bootstrap": {"iterations": self.bootstrap_iterations, "seed": self.bootstrap_seed},
                "randomization": {"iterations": self.randomization_iterations, "seed": self.randomization_seed,
                                  "exact_max_clusters": self.exact_max_clusters}}

    def metric(self, name: str) -> TimingMetric:
        return next(metric for metric in self.metrics if metric.name == name)


def _listed(values: Sequence[Any]) -> dict[str, Any]:
    values = list(values)
    return {"count": len(values), "ids": values[:MAX_LISTED], "more": max(0, len(values) - MAX_LISTED)}


def pair_timing(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Exact pairs on the Plumbline key plus load; a correctness or timing exclusion keeps the pair out (listed)."""
    def view(rows):
        return [{**row, "key": {**row["key"], "load": row.get("load")},
                 "exclusion": row.get("exclusion") or row.get("timing_exclusion")} for row in rows]

    return pair_rows(view(rows_a), view(rows_b), fields=PAIR_FIELDS)


def _oriented(metric: TimingMetric, a: float | None, b: float | None) -> float | None:
    if a is None or b is None or not a > 0:
        return None
    ratio = b / a
    return 1 - ratio if metric.direction == "lower_is_better" else ratio - 1


def _samples(row: Mapping[str, Any], column: str) -> list[float]:
    values = (row.get("samples") or {}).get(column)
    if column == "task_wall_s":
        values = [row.get("task_wall_s")] if row.get("task_wall_s") is not None else []
    return [float(value) for value in values or () if _number(value) and value >= 0]


def _finish(result: dict[str, Any], metric: TimingMetric, sums: Mapping[str, float], config: TimingConfig,
            bootstrap: Mapping[str, Any]) -> dict[str, Any]:
    test = sign_flip_test([sums[name] for name in sorted(sums)], alternative="greater",
                          exact_max_clusters=config.exact_max_clusters, iterations=config.randomization_iterations,
                          seed=config.randomization_seed) if sums else None
    null = result.get("null_reason") or bootstrap.get("null_reason")
    return {**result, "oriented_estimate": bootstrap.get("estimate"), "interval": bootstrap.get("interval"),
            "bootstrap": {key: bootstrap.get(key) for key in ("kind", "iterations", "seed", "level", "clusters",
                                                              "dropped_replicates")},
            "p_value": None if null or test is None else test["p_value"], "test": test, "null_reason": null,
            "direction": metric.direction, "margin": metric.margin, "unit": metric.unit}


def compare_samples(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]], metric: TimingMetric,
                    config: TimingConfig) -> dict[str, Any]:
    """One sample metric over exact pairs: pooled raw percentiles, ratio, cluster bootstrap and sign-flip test."""
    column, _ = SAMPLE_METRICS[metric.name]
    q = QUANTILES[metric.statistic]
    values: dict[str, tuple[list[float], list[float]]] = {}
    clusters: dict[str, str] = {}
    omitted: list[str] = []
    sums: dict[str, float] = {}
    for a, b in pairs:
        pid = f"{a['episode_id']}|{b['episode_id']}"
        left, right = _samples(a, column), _samples(b, column)
        if not left or not right:
            omitted.append(f"{pid}:missing_samples")
            continue
        values[pid], clusters[pid] = (left, right), a.get("cluster")
        change = _oriented(metric, percentile(left, q), percentile(right, q))
        if change is None:
            omitted.append(f"{pid}:zero_baseline")
        elif a.get("cluster") is not None:
            sums[a["cluster"]] = sums.get(a["cluster"], 0.0) + change

    def statistic(items):
        return _oriented(metric, percentile([v for left, _ in items for v in left], q),
                         percentile([v for _, right in items for v in right], q))

    pooled_a = [v for left, _ in values.values() for v in left]
    pooled_b = [v for _, right in values.values() for v in right]
    stat_a, stat_b = percentile(pooled_a, q), percentile(pooled_b, q)
    result = {"metric": metric.name, "statistic": metric.statistic, "scope": metric.scope, "pairs": len(values),
              "samples_a": len(pooled_a), "samples_b": len(pooled_b), "a": stat_a, "b": stat_b,
              "ratio": stat_b / stat_a if stat_a and stat_b is not None else None, "omitted": _listed(omitted),
              "null_reason": "no_valid_pairs" if not values else "zero_baseline" if not stat_a else None}
    bootstrap = cluster_bootstrap(values, clusters, statistic, iterations=config.bootstrap_iterations,
                                  seed=config.bootstrap_seed, level=config.level) if values else {}
    return _finish(result, metric, sums, config, bootstrap)


def _contributes(row: Mapping[str, Any], metric: TimingMetric) -> bool:
    if metric.name == "slo_goodput":
        return row.get("goodput_passed") is True
    return (row.get("timing_exclusion") != "warmup" and not row.get("exclusion") and row.get("success") is True
            and row.get("status") in AGENT_OUTCOMES)


def compare_rates(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]],
                  phases_a: Sequence[Mapping[str, Any]], phases_b: Sequence[Mapping[str, Any]], metric: TimingMetric,
                  config: TimingConfig) -> dict[str, Any]:
    """One whole-phase rate with suite-cluster uncertainty (module docstring).

    Every row of a phase carries an equal share ``wall_s / rows`` of that phase's whole wall time, so summing shares
    and contributions per suite cluster reproduces the whole-phase rate exactly; the bootstrap resamples clusters and
    the sign-flip test uses each cluster's contribution to the rate difference."""
    scale = 3600.0 if metric.name == "slo_goodput" else 60.0
    walls = [{phase["unit"]: phase for phase in phases} for phases in (phases_a, phases_b)]
    omitted = [f"{unit}:unpaired_phase" for unit in sorted(set(walls[0]) ^ set(walls[1]))]
    units = sorted(set(walls[0]) & set(walls[1]))
    null = None
    if metric.name == "slo_goodput" and any(phase.get("slo_good") is None for side in walls for phase in side.values()):
        null = NOT_APPROVED
    elif any(not walls[side][unit].get("wall_s") or not walls[side][unit]["raw"]["rows"]
             for side in (0, 1) for unit in units):
        null = "insufficient_evidence:whole_phase_wall_time"
    sums: dict[str, list[float]] = {}
    if not null:
        for side, rows in enumerate((rows_a, rows_b)):
            for row in rows:
                if row.get("unit") not in units:
                    continue
                phase = walls[side][row["unit"]]
                item = sums.setdefault(row.get("cluster") or "unclustered", [0.0, 0.0, 0.0, 0.0])
                item[2 * side] += _contributes(row, metric)
                item[2 * side + 1] += phase["wall_s"] / phase["raw"]["rows"]

    def rate(items, side):
        wall = sum(item[2 * side + 1] for item in items)
        return scale * sum(item[2 * side] for item in items) / wall if wall else None

    def statistic(items):
        return _oriented(metric, rate(items, 0), rate(items, 1))

    items = list(sums.values())
    a, b = (rate(items, side) if items else None for side in (0, 1))
    totals = [sum(item[index] for item in items) for index in range(4)]
    differences = {name: scale * (item[2] / totals[3] - item[0] / totals[1]) / a
                   for name, item in sums.items()} if a and totals[1] and totals[3] else {}
    result = {"metric": metric.name, "statistic": "rate", "scope": "phase", "pairs": len(units),
              "clusters": len(sums), "a": a, "b": b, "ratio": b / a if a and b is not None else None,
              "raw": {"a": {"numerator": totals[0], "wall_s": totals[1]} if items else None,
                      "b": {"numerator": totals[2], "wall_s": totals[3]} if items else None,
                      "units": units},
              "omitted": _listed(omitted),
              "null_reason": null or ("no_valid_pairs" if not items else "zero_baseline" if not a else None)}
    bootstrap = cluster_bootstrap(dict(sums), {name: name for name in sums}, statistic,
                                  iterations=config.bootstrap_iterations, seed=config.bootstrap_seed,
                                  level=config.level) if items and not result["null_reason"] else {}
    return _finish(result, metric, differences, config, bootstrap)


def decide(result: Mapping[str, Any], metric: TimingMetric, alpha: float, *, primary: bool) -> str:
    if result.get("null_reason") or not result.get("interval"):
        return "inconclusive"
    low, high = result["interval"]
    if high < 0:
        return "regressed"
    adjusted = result.get("p_adjusted")
    if low > metric.margin and (not primary or (adjusted is not None and adjusted <= alpha)):
        return "improved"
    return "inconclusive"


def compare_timing(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]],
                   phases_a: Sequence[Mapping[str, Any]], phases_b: Sequence[Mapping[str, Any]],
                   config: TimingConfig) -> dict[str, Any]:
    """Every declared timing metric, Holm across the primary family, and the pre-registered primary decision."""
    paired = pair_timing(rows_a, rows_b)
    listing = {"unpaired_a": _listed(paired["unpaired_a"]), "unpaired_b": _listed(paired["unpaired_b"]),
               "non_agent": _listed(paired["non_agent"]), "duplicates": _listed(paired["duplicates"])}
    base = {"version": TIMING_STATS_VERSION, "config": config.as_dict(), "pairs": len(paired["pairs"]),
            "pair_fields": list(PAIR_FIELDS), **listing}
    if paired["duplicates"]:
        return {**base, "decision": "insufficient_evidence", "reason": "duplicate_pair_keys", "metrics": {}}
    results = {}
    for metric in config.metrics:
        if metric.name in RATE_METRICS:
            results[metric.name] = compare_rates(rows_a, rows_b, phases_a, phases_b, metric, config)
        else:
            results[metric.name] = compare_samples(paired["pairs"], metric, config)
    adjusted = holm({name: results[name]["p_value"] for name in config.primary}, m=len(config.primary))
    for metric in config.metrics:
        result = results[metric.name]
        result["p_adjusted"] = adjusted.get(metric.name)
        result["role"] = "primary" if metric.name in config.primary else "descriptive"
        result["decision"] = decide(result, metric, config.alpha, primary=metric.name in config.primary)
    decisions = [results[name]["decision"] for name in config.primary]
    decision = ("regressed" if "regressed" in decisions else "improved" if "improved" in decisions
                else "inconclusive")
    return {**base, "metrics": results, "decision": decision,
            "primary": {name: results[name]["decision"] for name in config.primary},
            "interpretation": "raw throughput is descriptive; an inconclusive interval is never an improvement"}


def observation(row: Mapping[str, Any]) -> TaskObservation:
    samples = row.get("samples") or {}
    return TaskObservation(
        row["task_id"], row["status"], row.get("success"),
        tuple(1000 * value for value in samples.get("ttft_s") or ()),
        tuple(1000 * value for value in samples.get("tpot_s") or ()),
        row.get("task_wall_s"), tuple(1000 * value for value in samples.get("guard_added_s") or ()),
        bool(row.get("guards_enabled")), row.get("timing_exclusion") == "warmup")


def task_goodput(rows: Sequence[Mapping[str, Any]], slo: Any, *, wall_s: float, unit: str, load: str,
                 seed: int | None = None) -> dict[str, Any]:
    """Plumbline task goodput for one whole phase (module docstring); never server request goodput."""
    if not _number(wall_s) or not wall_s > 0:
        raise ValueError("insufficient_evidence:whole_phase_wall_time")
    counts = {"rows": len(rows), "completed": 0, "correct": 0, "eligible": 0, "slo_passing": 0}
    excluded = []
    for row in rows:
        if row.get("timing_exclusion") == "warmup":
            excluded.append({"episode_id": row["episode_id"], "reason": "excluded:warmup"})
            continue
        if row["status"] not in AGENT_OUTCOMES or row.get("exclusion"):
            excluded.append({"episode_id": row["episode_id"], "reason": row.get("exclusion") or row["status"]})
            continue
        counts["completed"] += 1
        counts["correct"] += row.get("success") is True
        if not slo.approved:
            continue
        if row.get("timing_exclusion"):
            excluded.append({"episode_id": row["episode_id"], "reason": row["timing_exclusion"]})
            continue
        meets, reason = meets_slo(observation(row), slo)
        if meets is None:
            excluded.append({"episode_id": row["episode_id"], "reason": str(reason)})
            continue
        counts["eligible"] += 1
        counts["slo_passing"] += bool(meets and row.get("success") is True and row["status"] == "passed")
    minutes = wall_s / 60.0
    return {"kind": "plumbline_task_goodput", "unit": unit, "load": load, "seed": seed,
            "status": "computed" if slo.approved else NOT_APPROVED, "wall_s": wall_s, "whole_phase_minutes": minutes,
            "raw": counts, "correct": counts["correct"], "slo_good": counts["slo_passing"] if slo.approved else None,
            "value": 60.0 * counts["slo_passing"] / minutes if slo.approved else None,
            "value_unit": "correct_tasks_per_hour", "correct_per_minute": counts["correct"] / minutes,
            "excluded": excluded, "server_request_goodput": None, "slo_id": slo.slo_id}


__all__ = [
    "PAIR_FIELDS",
    "RATE_METRICS",
    "SAMPLE_METRICS",
    "TIMING_STATS_VERSION",
    "TimingConfig",
    "TimingConfigError",
    "TimingMetric",
    "compare_rates",
    "compare_samples",
    "compare_timing",
    "decide",
    "observation",
    "pair_timing",
    "task_goodput",
]
