"""Task-level repeated-trial estimators: pass@1, unbiased pass^k, clustered uncertainty, pairing, tests, and power.

The unit of inference is the **task**; repeated trials are measurements of a
task, never new tasks. For task ``t`` with ``n_t`` valid trials and ``c_t``
successes (infrastructure-only, harness-invalid, unsupported, ineligible, and
did-not-fit trials are listed separately and never become failures)::

    pass@1     = mean_t(c_t / n_t)
    pass^k(t)  = C(c_t, k) / C(n_t, k)          when n_t >= k, else null
    pass^k     = mean over tasks with n_t >= k of pass^k(t)

``pass^k`` is the unbiased all-``k``-success estimator, never ``(pass@1)^k``;
``k = 1`` equals pass@1 on the same task set, and a task without enough trials
is null for that ``k`` (never zero). Exact rationals are used internally.

**Uncertainty.** ``wilson`` is the ordinary trial-level interval (it treats
trials as independent and is never a task-generalization interval).
``clustered_se`` is the intercept-only cluster-robust CR1 standard error of the
equal-task mean over reviewed suite clusters (``G >= 2`` and ``T > G``, else
null with a reason), with the plan's declared small-sample factor
``[G/(G-1)] * [(T-1)/(T-G)]``; that factor is conservative when clusters hold
few tasks (simulation shows over-coverage, never under-coverage, there). ``cluster_bootstrap`` resamples whole clusters with
replacement, keeping every task row of a cluster (and so within-cluster
pairing), and returns a declared percentile interval with its iteration count
and seed. Cluster labels come from suite data, never from observed success.

**Pairing and tests.** ``pair_key`` is part 1's episode identity with the mode
and the model/configuration hashes removed (checked separately at the manifest
level); ``pair_rows`` lists every missing, unpaired, or non-agent id.
``sign_flip_test`` is the cluster-level sign-flip randomization test (exact
enumeration of all ``2^G`` sign vectors by dynamic programming for a small
declared cluster count, otherwise seeded capped sampling); ``holm`` adjusts
p-values across gated metrics.

**Power.** ``power_analysis`` plans the paired regression gate before a long
run under a declared paired task-outcome model (``PAIRED_MODEL``): exact
binomial enumeration where the gate's test reduces to an exact sign test (one
trial per task, independent tasks), otherwise a declared seeded Monte Carlo
with its standard error. Its output is always hypothetical.

**Coverage.** ``simulate_coverage`` plants known clustered Bernoulli processes
and estimates interval coverage with its Monte Carlo error; the nominal 95% is a
target, never a hardcoded or model result.

Every function is pure, standard-library only, and picklable for the shared CPU
pool; nothing here reads a record or creates a pool.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from toolsmith.evaluation.metrics import percentile, wilson_interval

STATS_VERSION = 1
PAIRED_MODEL = "paired_bernoulli_discordance_v1"
DEFAULT_KS = tuple(range(1, 9))
DEFAULT_LEVEL = 0.95
DEFAULT_EXACT_MAX_CLUSTERS = 16
PAIR_KEY_FIELDS = ("suite_sha256", "task_id", "condition_id", "condition_hash", "trial", "seed")
REMOVED_PAIR_FIELDS = ("mode", "model_sha256", "experiment_config_sha256")
Z95 = 1.959963984540054


# Task counts


@dataclass(frozen=True)
class TaskCount:
    """One task's valid trials ``n`` and successes ``c`` with every excluded trial listed (episode id, reason)."""

    task_id: str
    cluster: str | None
    n: int
    c: int
    episodes: tuple[str, ...] = ()
    excluded: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not (isinstance(self.n, int) and isinstance(self.c, int)) or not 0 <= self.c <= self.n:
            raise ValueError("a task count has 0 <= c <= n")

    @property
    def rate(self) -> Fraction | None:
        return Fraction(self.c, self.n) if self.n else None

    def as_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "cluster": self.cluster, "n": self.n, "c": self.c,
                "rate": float(self.rate) if self.rate is not None else None, "episodes": list(self.episodes),
                "excluded": [list(item) for item in self.excluded]}


def task_counts(rows: Iterable[Mapping[str, Any]]) -> dict[str, TaskCount]:
    """Per-task counts from episode rows (``task_id``, ``cluster``, ``episode_id``, ``success``, ``exclusion``).

    A row with an ``exclusion`` reason is listed under its task and never counted; any other row must have a
    boolean ``success`` (a null success without a reason is a harness error, not a failure)."""
    found: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = found.setdefault(row["task_id"], {"cluster": row.get("cluster"), "n": 0, "c": 0, "episodes": [],
                                                  "excluded": []})
        if entry["cluster"] != row.get("cluster"):
            raise ValueError(f"task {row['task_id']} has rows in two clusters")
        if row.get("exclusion"):
            entry["excluded"].append((str(row.get("episode_id")), str(row["exclusion"])))
            continue
        if row.get("success") not in (True, False):
            raise ValueError(f"{row.get('episode_id')}: a counted row needs a boolean success or an exclusion reason")
        entry["n"] += 1
        entry["c"] += int(row["success"])
        entry["episodes"].append(str(row.get("episode_id")))
    return {task_id: TaskCount(task_id, entry["cluster"], entry["n"], entry["c"], tuple(entry["episodes"]),
                               tuple(entry["excluded"])) for task_id, entry in sorted(found.items())}


def _counts(counts: Mapping[str, TaskCount] | Iterable[TaskCount]) -> list[TaskCount]:
    values = counts.values() if isinstance(counts, Mapping) else counts
    return sorted(values, key=lambda item: item.task_id)


def _f(value: Fraction | float | None) -> float | None:
    return float(value) if value is not None else None


def _mean(values: Sequence[Fraction]) -> Fraction | None:
    return sum(values, Fraction(0)) / len(values) if values else None


# Pass@1 and pass^k


def binomial_ratio(c: int, n: int, k: int) -> Fraction | None:
    """``C(c, k) / C(n, k)``: the unbiased probability that ``k`` trials drawn without replacement all succeed."""
    if k < 1:
        raise ValueError("k is a positive integer")
    if not 0 <= c <= n:
        raise ValueError("0 <= c <= n")
    if n < k:
        return None
    return Fraction(math.comb(c, k), math.comb(n, k))


def pass_at_1(counts: Mapping[str, TaskCount] | Iterable[TaskCount]) -> dict[str, Any]:
    """The equal-task mean of ``c_t / n_t`` over tasks with at least one valid trial (module docstring)."""
    items = _counts(counts)
    eligible = [item for item in items if item.n >= 1]
    value = _mean([Fraction(item.c, item.n) for item in eligible])
    return {"metric": "pass@1", "version": STATS_VERSION, "value": _f(value), "tasks": len(eligible),
            "successes": sum(item.c for item in eligible), "trials": sum(item.n for item in eligible),
            "per_task": {item.task_id: [item.c, item.n] for item in eligible},
            "no_valid_trials": [item.task_id for item in items if item.n == 0],
            "null_reason": None if eligible else "no_task_has_a_valid_trial"}


def pass_hat_k(counts: Mapping[str, TaskCount] | Iterable[TaskCount], k: int) -> dict[str, Any]:
    """The unbiased pass^k over tasks with ``n_t >= k``; tasks with fewer trials are listed as null, never zero."""
    items = _counts(counts)
    per_task = {item.task_id: binomial_ratio(item.c, item.n, k) for item in items}
    eligible = {task_id: value for task_id, value in per_task.items() if value is not None}
    value = _mean(list(eligible.values()))
    return {"metric": f"pass^{k}", "k": k, "version": STATS_VERSION, "value": _f(value), "tasks": len(eligible),
            "per_task": {task_id: _f(value) for task_id, value in per_task.items()},
            "insufficient_trials": [item.task_id for item in items if item.n < k],
            "numerator": _f(sum(eligible.values(), Fraction(0))) if eligible else None, "denominator": len(eligible),
            "null_reason": None if eligible else f"no_task_has_{k}_valid_trials"}


def pass_k_curve(counts: Mapping[str, TaskCount] | Iterable[TaskCount], ks: Sequence[int] = DEFAULT_KS) -> dict[str, Any]:
    """The whole declared pass^k curve (and pass@1); ``k=1`` agrees with pass@1 on the same task set."""
    items = _counts(counts)
    curve = {str(k): pass_hat_k(items, k) for k in ks}
    first = pass_at_1(items)
    if "1" in curve and curve["1"]["value"] != first["value"]:
        raise AssertionError("pass^1 must equal pass@1 on the same task set")
    return {"version": STATS_VERSION, "pass@1": first, "pass^k": curve, "ks": list(ks),
            "per_task": {item.task_id: [item.c, item.n] for item in items}}


def balance(counts: Mapping[str, TaskCount] | Iterable[TaskCount], declared_k: int) -> dict[str, Any]:
    """Whether every task has the declared common ``n_t = K`` (the headline matrix); otherwise an explicit warning."""
    items = _counts(counts)
    unbalanced = [[item.task_id, item.n] for item in items if item.n != declared_k]
    return {"declared_k": declared_k, "balanced": not unbalanced and bool(items), "unbalanced": unbalanced,
            "warning": None if not unbalanced else
            "exploratory: tasks without the declared common K are not pooled with the balanced headline rows"}


def wilson(successes: int, total: int, *, z: float = Z95) -> dict[str, Any]:
    """The ordinary trial-level Wilson interval (null for an empty denominator; never a task-generalization interval)."""
    if total < 1:
        return {"kind": "trial_level_wilson", "interval": None, "successes": successes, "trials": total,
                "null_reason": "empty_denominator"}
    return {"kind": "trial_level_wilson", "interval": wilson_interval(successes, total, z), "successes": successes,
            "trials": total, "null_reason": None,
            "note": "treats trials as independent; not an interval for new tasks"}


# Clustered uncertainty


def clustered_se(values: Mapping[str, float | Fraction], clusters: Mapping[str, str]) -> dict[str, Any]:
    """The intercept-only CR1 standard error of the equal-task mean (module docstring)."""
    missing = sorted(task_id for task_id in values if task_id not in clusters or clusters[task_id] is None)
    if missing:
        return {"kind": "cluster_robust_cr1", "se": None, "mean": None, "tasks": len(values), "clusters": None,
                "null_reason": f"tasks_without_a_declared_cluster:{missing[:5]}"}
    t = len(values)
    groups = sorted({clusters[task_id] for task_id in values})
    g = len(groups)
    base = {"kind": "cluster_robust_cr1", "tasks": t, "clusters": g}
    if t == 0:
        return {**base, "se": None, "mean": None, "null_reason": "no_tasks"}
    exact = {task_id: Fraction(value) for task_id, value in values.items()}
    mean = sum(exact.values(), Fraction(0)) / t
    if g < 2:
        return {**base, "se": None, "mean": float(mean), "null_reason": "fewer_than_two_clusters"}
    if t <= g:
        return {**base, "se": None, "mean": float(mean), "null_reason": "tasks_not_more_than_clusters"}
    sums = {name: Fraction(0) for name in groups}
    for task_id, value in exact.items():
        sums[clusters[task_id]] += value - mean
    variance = Fraction(g, g - 1) * Fraction(t - 1, t - g) * sum((s * s for s in sums.values()), Fraction(0)) / (t * t)
    return {**base, "se": math.sqrt(variance), "variance": float(variance), "mean": float(mean), "null_reason": None,
            "cluster_residual_sums": {name: float(value) for name, value in sums.items()}}


def _quantiles(values: Sequence[float], level: float) -> list[float]:
    lower, upper = (1 - level) / 2, 1 - (1 - level) / 2
    return [percentile(values, lower), percentile(values, upper)]  # type: ignore[list-item]


def cluster_bootstrap(values: Mapping[str, Any], clusters: Mapping[str, str],
                      statistic: Callable[[Sequence[Any]], float | None] | None = None, *, iterations: int = 2000,
                      seed: int = 0, level: float = DEFAULT_LEVEL) -> dict[str, Any]:
    """Resample whole clusters with replacement (module docstring); ``statistic`` defaults to the task mean.

    ``values`` maps task ids to a task-level value (or a paired row the statistic understands); every task of a drawn
    cluster enters the replicate, so within-cluster pairing is preserved. The interval is the nearest-rank percentile
    interval at ``level``; a replicate whose statistic is null is dropped and counted."""
    if iterations < 1 or not 0 < level < 1:
        raise ValueError("iterations is positive and level is in (0, 1)")
    base = {"kind": "cluster_bootstrap_percentile", "iterations": iterations, "seed": seed, "level": level,
            "tasks": len(values)}
    missing = sorted(task_id for task_id in values if clusters.get(task_id) is None)
    if missing:
        return {**base, "estimate": None, "interval": None, "clusters": None,
                "null_reason": f"tasks_without_a_declared_cluster:{missing[:5]}"}
    members: dict[str, list[Any]] = {}
    for task_id in sorted(values):
        members.setdefault(clusters[task_id], []).append(values[task_id])
    names = sorted(members)
    base["clusters"] = len(names)
    if not values:
        return {**base, "estimate": None, "interval": None, "null_reason": "no_tasks"}
    if statistic is None:
        sums = [float(sum(Fraction(value) for value in members[name])) for name in names]
        sizes = [len(members[name]) for name in names]
        estimate = sum(sums) / sum(sizes)
    else:
        estimate = statistic([value for name in names for value in members[name]])
    if len(names) < 2:
        return {**base, "estimate": _f(estimate), "interval": None, "null_reason": "fewer_than_two_clusters"}
    generator = random.Random(seed)
    replicates: list[float] = []
    dropped = 0
    for _ in range(iterations):
        drawn = [generator.randrange(len(names)) for _ in names]
        if statistic is None:
            total = sum(sizes[index] for index in drawn)
            value: float | None = sum(sums[index] for index in drawn) / total if total else None
        else:
            value = statistic([item for index in drawn for item in members[names[index]]])
        if value is None:
            dropped += 1
        else:
            replicates.append(float(value))
    if not replicates:
        return {**base, "estimate": _f(estimate), "interval": None, "dropped_replicates": dropped,
                "null_reason": "every_replicate_was_null"}
    return {**base, "estimate": _f(estimate), "interval": _quantiles(replicates, level), "dropped_replicates": dropped,
            "null_reason": None}


# Pairing


def pair_key(key: Mapping[str, Any], fields: Sequence[str] = PAIR_KEY_FIELDS) -> tuple[Any, ...]:
    """An episode's pair identity: part 1's key without mode/model/configuration (module docstring)."""
    return tuple(key[name] for name in fields)


def pair_rows(rows_a: Iterable[Mapping[str, Any]], rows_b: Iterable[Mapping[str, Any]], *,
              fields: Sequence[str] = PAIR_KEY_FIELDS) -> dict[str, Any]:
    """Pair two sides' episode rows by exact pair key; list every unpaired, duplicate, and non-agent id.

    A row is usable only with a boolean ``success`` and no ``exclusion``; a pair with an unusable side is listed under
    ``non_agent`` with both ids and reasons and never enters a difference."""
    def index(rows: Iterable[Mapping[str, Any]], side: str) -> tuple[dict[tuple[Any, ...], Mapping[str, Any]], list[str]]:
        found: dict[tuple[Any, ...], Mapping[str, Any]] = {}
        duplicates: list[str] = []
        for row in rows:
            key = pair_key(row["key"], fields)
            if key in found:
                duplicates.append(f"{side}:{row['episode_id']}")
            found[key] = row
        return found, duplicates

    left, duplicates_a = index(rows_a, "a")
    right, duplicates_b = index(rows_b, "b")
    pairs, non_agent = [], []
    for key in sorted(set(left) & set(right), key=repr):
        a, b = left[key], right[key]
        reasons = [f"{side}:{row['exclusion']}" for side, row in (("a", a), ("b", b)) if row.get("exclusion")]
        reasons += [f"{side}:no_boolean_success" for side, row in (("a", a), ("b", b))
                    if not row.get("exclusion") and row.get("success") not in (True, False)]
        if reasons:
            non_agent.append({"a": a["episode_id"], "b": b["episode_id"], "reasons": reasons})
        else:
            pairs.append((a, b))
    return {"pairs": pairs, "pair_fields": list(fields), "removed_fields": list(REMOVED_PAIR_FIELDS),
            "unpaired_a": sorted(left[key]["episode_id"] for key in set(left) - set(right)),
            "unpaired_b": sorted(right[key]["episode_id"] for key in set(right) - set(left)),
            "non_agent": non_agent, "duplicates": duplicates_a + duplicates_b}


# Randomization test and multiple comparisons


def sign_flip_test(cluster_sums: Sequence[float | Fraction], *, alternative: str = "less",
                   exact_max_clusters: int = DEFAULT_EXACT_MAX_CLUSTERS, iterations: int = 10000,
                   seed: int = 0) -> dict[str, Any]:
    """The cluster-level sign-flip randomization test of a symmetric-about-zero null (module docstring).

    ``alternative="less"`` asks whether the observed total is unusually negative (``"greater"``: positive). Exact:
    every one of the ``2^G`` sign vectors is counted by dynamic programming over exact sums; ``p = #{total <= obs}
    / 2^G``. Otherwise seeded sampling: ``p = (1 + #{total <= obs}) / (1 + iterations)``."""
    if alternative not in ("less", "greater"):
        raise ValueError("alternative is 'less' or 'greater'")
    values = [Fraction(value) for value in cluster_sums]
    g = len(values)
    observed = sum(values, Fraction(0))
    base = {"kind": "cluster_sign_flip", "alternative": alternative, "clusters": g, "observed_total": float(observed)}
    if g == 0:
        return {**base, "p_value": None, "method": None, "null_reason": "no_clusters"}
    sign = 1 if alternative == "less" else -1
    if g <= exact_max_clusters:
        distribution: dict[Fraction, int] = {Fraction(0): 1}
        for value in values:
            updated: dict[Fraction, int] = {}
            for total, count in distribution.items():
                for candidate in (total + value, total - value):
                    updated[candidate] = updated.get(candidate, 0) + count
            distribution = updated
        extreme = sum(count for total, count in distribution.items() if sign * total <= sign * observed)
        return {**base, "p_value": extreme / 2 ** g, "method": "exact", "sign_vectors": 2 ** g,
                "min_achievable_p": 1 / 2 ** g, "null_reason": None}
    generator = random.Random(seed)
    floats = [float(value) for value in values]
    target = float(observed)
    extreme = 0
    for _ in range(iterations):
        total = sum(value if generator.random() < 0.5 else -value for value in floats)
        if sign * total <= sign * target + 1e-12:
            extreme += 1
    return {**base, "p_value": (1 + extreme) / (1 + iterations), "method": "monte_carlo", "iterations": iterations,
            "seed": seed, "min_achievable_p": 1 / (1 + iterations), "null_reason": None}


def holm(p_values: Mapping[str, float | None], *, m: int | None = None) -> dict[str, float | None]:
    """Holm step-down adjusted p-values. ``m`` defaults to every declared metric (a null p-value still counts)."""
    m = len(p_values) if m is None else m
    present = sorted(((value, name) for name, value in p_values.items() if value is not None))
    if m < len(present):
        raise ValueError("m is at least the number of p-values")
    adjusted: dict[str, float | None] = {name: None for name in p_values}
    running = 0.0
    for rank, (value, name) in enumerate(present):
        running = max(running, min(1.0, (m - rank) * value))
        adjusted[name] = running
    return adjusted


# Power analysis


def _binomial_pmf(n: int, p: float) -> list[float]:
    return [math.comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]


def _binomial_cdf_half(d: int) -> list[float]:
    """``P(Y <= w)`` for ``Y ~ Binomial(d, 1/2)``, for every ``w`` (exact)."""
    total, running, out = 2 ** d, 0, []
    for w in range(d + 1):
        running += math.comb(d, w)
        out.append(running / total)
    return out


def _exact_power(tasks: int, p_regress: float, p_improve: float, alpha: float, margin: float) -> float:
    """Exact power of the one-sided sign-flip test with one paired trial per independent task (an exact sign test)."""
    discordance = p_regress + p_improve
    q = p_regress / discordance if discordance > 0 else 0.0
    power = 0.0
    for d, pd in enumerate(_binomial_pmf(tasks, discordance)):
        if pd == 0.0 or d == 0:
            continue
        cdf = _binomial_cdf_half(d)
        for losses, pl in enumerate(_binomial_pmf(d, q)):
            wins = d - losses
            estimate = (wins - losses) / tasks
            if cdf[wins] <= alpha and estimate < -margin:
                power += pd * pl
    return power


def _simulate_power(tasks: int, trials: int, cluster_size: int, discordance: float, q: float, icc: float, alpha: float,
                    margin: float, iterations: int, seed: int) -> float:
    generator = random.Random(seed)
    clusters = tasks // cluster_size
    if icc > 0:
        a = discordance * (1 - icc) / icc
        b = (1 - discordance) * (1 - icc) / icc
    rejects = 0
    for _ in range(iterations):
        sums = []
        for _cluster in range(clusters):
            u = generator.betavariate(a, b) if icc > 0 else discordance
            total = 0
            for _task in range(cluster_size):
                for _trial in range(trials):
                    if generator.random() < u:
                        total += -1 if generator.random() < q else 1
            sums.append(total)  # trials * (sum over tasks of B - A per-task rate): integer, exact
        estimate = sum(sums) / (trials * tasks)
        if estimate < -margin:
            test = sign_flip_test(sums, alternative="less", exact_max_clusters=clusters)
            rejects += test["p_value"] <= alpha
    return rejects / iterations


def power_analysis(*, tasks: Sequence[int], trials: Sequence[int], drop: float, discordance: float,
                   cluster_size: int = 1, icc: float = 0.0, alpha: float = 0.05, power: float = 0.8, margin: float = 0.0,
                   gated_metrics: int = 1, method: str = "auto", iterations: int = 2000, seed: int = 0) -> dict[str, Any]:
    """Plan the paired regression gate under ``PAIRED_MODEL`` (module docstring). Always a hypothetical plan.

    The model: each paired trial (same task, condition, trial, seed) is discordant with probability ``u``; a discordant
    pair is an A-success/B-failure with probability ``q = p10 / (p10 + p01)``, where ``p10 = (discordance + drop) / 2``
    and ``p01 = (discordance - drop) / 2``, so the expected per-task B-minus-A drop is exactly ``drop``. With ``icc > 0``,
    ``u`` is drawn once per cluster of ``cluster_size`` tasks from a Beta with mean ``discordance`` and intra-cluster
    correlation ``icc`` (dependence); otherwise ``u = discordance``. The gate flags a regression when the mean paired
    difference is below ``-margin`` and the one-sided cluster sign-flip test rejects at ``alpha / gated_metrics`` (Holm's
    most stringent step, so the plan is conservative)."""
    if not 0 < drop <= discordance <= 1 or (discordance + drop) / 2 > 1:
        raise ValueError("need 0 < drop <= discordance <= 1 (hypothesized discordant rates)")
    if not 0 <= icc < 1 or not 0 < alpha < 1 or not 0 < power < 1 or margin < 0 or gated_metrics < 1:
        raise ValueError("need 0 <= icc < 1, alpha and power in (0, 1), margin >= 0, gated_metrics >= 1")
    if cluster_size < 1 or any(t < 1 or t % cluster_size for t in tasks) or any(k < 1 for k in trials):
        raise ValueError("task counts are positive multiples of cluster_size and trial counts are positive")
    if method not in ("auto", "exact", "monte_carlo") or iterations < 1:
        raise ValueError("method is auto, exact, or monte_carlo; iterations is positive")
    p_regress, p_improve = (discordance + drop) / 2, (discordance - drop) / 2
    q = p_regress / discordance
    alpha_metric = alpha / gated_metrics
    grid = []
    for k in sorted(set(trials)):
        for t in sorted(set(tasks)):
            clusters = t // cluster_size
            exact_ok = k == 1 and cluster_size == 1 and icc == 0
            chosen = "exact" if method == "exact" or (method == "auto" and exact_ok) else "monte_carlo"
            if chosen == "exact" and not exact_ok:
                raise ValueError("exact enumeration needs one trial per task, one task per cluster, and icc = 0")
            if chosen == "exact":
                value, se, runs = _exact_power(t, p_regress, p_improve, alpha_metric, margin), None, None
            else:
                runs = iterations
                value = _simulate_power(t, k, cluster_size, discordance, q, icc, alpha_metric, margin, iterations, seed)
                se = math.sqrt(value * (1 - value) / iterations)
            grid.append({"tasks": t, "trials": k, "clusters": clusters, "method": chosen, "power": value,
                         "monte_carlo_se": se, "iterations": runs, "seed": seed if chosen == "monte_carlo" else None,
                         "min_achievable_p": 1 / 2 ** clusters, "meets_target": value >= power,
                         "note": None if 1 / 2 ** clusters <= alpha_metric else
                         "too few clusters: the exact test cannot reach alpha (power is 0 by construction)"})
    recommended = {}
    for k in sorted(set(trials)):
        rows = [row for row in grid if row["trials"] == k and row["meets_target"]]
        recommended[str(k)] = ({"tasks": rows[0]["tasks"], "power": rows[0]["power"]} if rows else None)
    return {
        "version": STATS_VERSION, "model": PAIRED_MODEL, "hypothetical": True,
        "interpretation": "a planning calculation under hypothesized effects; never an observed difference",
        "assumptions": {"drop": drop, "discordance": discordance, "p10_a_success_b_failure": p_regress,
                        "p01_a_failure_b_success": p_improve, "cluster_size": cluster_size, "icc": icc,
                        "margin": margin, "alpha": alpha, "gated_metrics": gated_metrics, "alpha_per_metric": alpha_metric,
                        "target_power": power, "test": "one-sided cluster sign-flip (exact sums)"},
        "method": method, "iterations": iterations, "seed": seed, "grid": grid, "recommended": recommended,
    }


# Coverage simulation


def _beta_mean_icc(generator: random.Random, mean: float, icc: float) -> float:
    if icc <= 0:
        return mean
    a = mean * (1 - icc) / icc
    b = (1 - mean) * (1 - icc) / icc
    return generator.betavariate(a, b)


@dataclass
class _Coverage:
    covered: int = 0
    defined: int = 0
    widths: list[float] = field(default_factory=list)

    def add(self, interval: Sequence[float] | None, truth: float) -> None:
        if interval is None:
            return
        self.defined += 1
        self.covered += interval[0] <= truth <= interval[1]
        self.widths.append(interval[1] - interval[0])

    def summary(self, repetitions: int) -> dict[str, Any]:
        rate = self.covered / self.defined if self.defined else None
        return {"coverage": rate, "covered": self.covered, "defined": self.defined, "repetitions": repetitions,
                "monte_carlo_se": math.sqrt(rate * (1 - rate) / self.defined) if rate is not None else None,
                "mean_width": sum(self.widths) / len(self.widths) if self.widths else None}


def simulate_coverage(*, clusters: int, tasks_per_cluster: int, trials: int, mean: float, cluster_icc: float,
                      task_icc: float, repetitions: int, seed: int, bootstrap_iterations: int = 0,
                      level: float = DEFAULT_LEVEL) -> dict[str, Any]:
    """Coverage of the population task mean by CR1-normal, cluster-bootstrap, and trial-level Wilson intervals.

    Each repetition draws cluster success probabilities from a Beta (mean ``mean``, intra-cluster correlation
    ``cluster_icc``), task probabilities around their cluster's (``task_icc``), then ``trials`` Bernoulli outcomes per
    task. The estimand is ``mean`` (the expected equal-task mean). Coverage carries its Monte Carlo standard error."""
    if not 0 < mean < 1 or repetitions < 1 or clusters < 2 or tasks_per_cluster < 1 or trials < 1:
        raise ValueError("need 0 < mean < 1, repetitions >= 1, clusters >= 2, and positive tasks and trials")
    generator = random.Random(seed)
    z = Z95 if level == DEFAULT_LEVEL else _normal_quantile(1 - (1 - level) / 2)
    cr1, boot, naive = _Coverage(), _Coverage(), _Coverage()
    for repetition in range(repetitions):
        rates: dict[str, Fraction] = {}
        labels: dict[str, str] = {}
        successes = 0
        for g in range(clusters):
            p_cluster = _beta_mean_icc(generator, mean, cluster_icc)
            p_cluster = min(max(p_cluster, 1e-9), 1 - 1e-9)
            for t in range(tasks_per_cluster):
                p_task = _beta_mean_icc(generator, p_cluster, task_icc)
                c = sum(generator.random() < p_task for _ in range(trials))
                task_id = f"t{g}_{t}"
                rates[task_id] = Fraction(c, trials)
                labels[task_id] = f"g{g}"
                successes += c
        se = clustered_se(rates, labels)
        if se["se"] is not None:
            cr1.add([se["mean"] - z * se["se"], se["mean"] + z * se["se"]], mean)
        if bootstrap_iterations:
            boot.add(cluster_bootstrap(rates, labels, iterations=bootstrap_iterations, seed=seed + repetition,
                                       level=level)["interval"], mean)
        naive.add(wilson(successes, clusters * tasks_per_cluster * trials, z=z)["interval"], mean)
    return {"version": STATS_VERSION, "kind": "synthetic_coverage_simulation", "evidence": "synthetic_not_a_model_result",
            "design": {"clusters": clusters, "tasks_per_cluster": tasks_per_cluster, "trials": trials, "mean": mean,
                       "cluster_icc": cluster_icc, "task_icc": task_icc, "level": level, "seed": seed,
                       "bootstrap_iterations": bootstrap_iterations},
            "cr1_normal": cr1.summary(repetitions),
            "cluster_bootstrap": boot.summary(repetitions) if bootstrap_iterations else None,
            "trial_level_wilson": naive.summary(repetitions),
            "target": level, "note": "nominal coverage is a target with Monte Carlo error, never a model result"}


def _normal_quantile(probability: float) -> float:
    """The standard normal quantile by bisection on ``erf`` (only for non-default levels)."""
    low, high = -10.0, 10.0
    for _ in range(200):
        middle = (low + high) / 2
        if 0.5 * (1 + math.erf(middle / math.sqrt(2))) < probability:
            low = middle
        else:
            high = middle
    return (low + high) / 2


__all__ = [
    "DEFAULT_EXACT_MAX_CLUSTERS",
    "DEFAULT_KS",
    "DEFAULT_LEVEL",
    "PAIRED_MODEL",
    "PAIR_KEY_FIELDS",
    "REMOVED_PAIR_FIELDS",
    "STATS_VERSION",
    "TaskCount",
    "balance",
    "binomial_ratio",
    "cluster_bootstrap",
    "clustered_se",
    "holm",
    "pair_key",
    "pair_rows",
    "pass_at_1",
    "pass_hat_k",
    "pass_k_curve",
    "power_analysis",
    "sign_flip_test",
    "simulate_coverage",
    "task_counts",
    "wilson",
]
