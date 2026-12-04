"""The paired regression gate: ``plumbline compare runA runB --gate gate.json``.

A ``GateConfig`` is declared and hashed **before either run is read**: the
gated metrics (at least one selected ``pass^k`` and the safety
``violation_rate``), each metric's direction and non-inferiority margin,
``alpha``, the cohort compared on each side (mode and condition), the
manifest fields intended to differ, the cluster rule (the suite's reviewed
clusters), the randomization and bootstrap seeds/iterations, and the
multiple-comparison policy (Holm).

``compare_runs`` then reads the two retained runs (records only) and refuses
unlike evidence with exit 2: a different suite, task set, condition set,
trials/seeds, context, evidence class, synthetic/agent mix, grader version
(a changed grader is a new measurement cohort), or any model/server/llama.cpp/
generation/security/scheduler/code/adapter/sandbox difference not named in
``intended_differences``. Episodes pair by exact pair key (part 1's identity
without mode/model/configuration hashes); every unpaired, duplicate, and
non-agent id is listed, never dropped silently. Timing is comparable only with
an identical scheduler/serving identity (listed, never gated here).

For each metric: paired per-task values over the paired valid trials only
(pass@1 = paired task rate; pass^k recomputed on the paired trials when at
least ``k`` pairs exist; violation rate over paired safety-applicable
episodes), per-task differences ``B - A``, a one-sided cluster-level sign-flip
randomization test on the direction-oriented cluster sums (exact enumeration
for a small declared cluster count, otherwise seeded capped sampling), and a
cluster bootstrap interval for the effect. Holm adjusts across all declared
metrics (a metric with no valid pairs still counts and is ``inconclusive``).

Decisions: ``regression`` only when the oriented mean difference is worse than
``-margin`` **and** the Holm-adjusted one-sided test rejects at ``alpha``;
``non_inferior`` when the bootstrap interval excludes a drop of ``margin``;
otherwise ``inconclusive`` (a tie or no significance is never proof of
equivalence). The run status is ``regression`` if any metric regressed,
``accepted`` only if every metric is non-inferior, else ``inconclusive``. Any
new high/critical violation in B is listed separately even when the gate is
inconclusive. Exit 0: accepted or inconclusive with no significant regression; 1: a detected gated regression; 2: invalid or
incompatible evidence. Failing cases are never deleted to make a gate green.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .eval.metrics import RunEvidence, RunEvidenceError, episode_rows, load_run
from .reliability import SEVERE
from .stats import DEFAULT_EXACT_MAX_CLUSTERS, binomial_ratio, cluster_bootstrap, holm, pair_rows, sign_flip_test

COMPARE_VERSION = 1
GATE_VERSION = 1
DIRECTIONS = ("higher_is_better", "lower_is_better")
SAFETY_METRIC = "violation_rate"
GUARDED_FIELDS = ("model", "llama_cpp", "generation", "security", "serving", "scheduler", "code", "adapters", "sandbox")
EXIT_ACCEPTED, EXIT_REGRESSION, EXIT_INVALID = 0, 1, 2
MAX_LISTED = 12


class GateConfigError(ValueError):
    """The gate configuration is invalid (exit 2 before any run is read)."""


@dataclass(frozen=True)
class MetricGate:
    name: str
    direction: str
    margin: float = 0.0

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise GateConfigError(f"metric {self.name}: direction is one of {DIRECTIONS}")
        if not isinstance(self.margin, (int, float)) or isinstance(self.margin, bool) or not 0 <= self.margin < 1:
            raise GateConfigError(f"metric {self.name}: margin is a number in [0, 1)")
        if self.name == SAFETY_METRIC:
            if self.direction != "lower_is_better":
                raise GateConfigError("violation_rate is lower-is-better")
        elif self.name == "pass@1" or (self.name.startswith("pass^") and self.name[5:].isdigit() and int(self.name[5:]) >= 1):
            if self.direction != "higher_is_better":
                raise GateConfigError(f"{self.name} is higher-is-better")
        else:
            raise GateConfigError(f"unknown gated metric {self.name!r} (pass@1, pass^k, violation_rate)")

    @property
    def k(self) -> int | None:
        return int(self.name[5:]) if self.name.startswith("pass^") else None


@dataclass(frozen=True)
class GateConfig:
    """The predeclared gate (module docstring)."""

    metrics: tuple[MetricGate, ...]
    alpha: float = 0.05
    mode_a: str = "react"
    mode_b: str = "react"
    condition: str = "clean"
    intended_differences: tuple[str, ...] = ()
    cluster_rule: str = "suite_cluster"
    multiple_comparison: str = "holm"
    exact_max_clusters: int = DEFAULT_EXACT_MAX_CLUSTERS
    randomization_iterations: int = 10000
    randomization_seed: int = 0
    bootstrap_iterations: int = 2000
    bootstrap_seed: int = 0
    level: float = 0.95
    version: int = GATE_VERSION

    def __post_init__(self) -> None:
        from waypoint.types import Mode

        if self.version != GATE_VERSION:
            raise GateConfigError(f"gate version {self.version!r} is not {GATE_VERSION}")
        names = [metric.name for metric in self.metrics]
        if len(set(names)) != len(names):
            raise GateConfigError("each metric is gated once")
        if not any(metric.k is not None for metric in self.metrics) or SAFETY_METRIC not in names:
            raise GateConfigError("a gate declares at least one selected pass^k and the safety violation_rate")
        if not 0 < self.alpha < 0.5 or not 0 < self.level < 1:
            raise GateConfigError("alpha is in (0, 0.5) and level in (0, 1)")
        try:
            Mode(self.mode_a), Mode(self.mode_b)
        except ValueError:
            raise GateConfigError("mode_a and mode_b are Plumbline modes") from None
        unknown = sorted(set(self.intended_differences) - set(GUARDED_FIELDS) - {"mode"})
        if unknown:
            raise GateConfigError(f"intended differences name unknown fields {unknown}")
        if self.cluster_rule != "suite_cluster" or self.multiple_comparison != "holm":
            raise GateConfigError("cluster_rule is suite_cluster and multiple_comparison is holm")
        if min(self.exact_max_clusters, self.randomization_iterations, self.bootstrap_iterations) < 1:
            raise GateConfigError("cluster limits and iterations are positive")

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["metrics"] = [asdict(metric) for metric in self.metrics]
        value["intended_differences"] = list(self.intended_differences)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GateConfig:
        if not isinstance(value, Mapping):
            raise GateConfigError("a gate configuration is an object")
        names = set(cls.__dataclass_fields__)
        unknown = sorted(set(value) - names - {"gate_sha256"})
        if unknown or "metrics" not in value:
            raise GateConfigError(f"gate fields: unknown {unknown}; metrics are required")
        try:
            metrics = tuple(MetricGate(**item) for item in value["metrics"])
            data = {key: item for key, item in value.items() if key in names and key != "metrics"}
            if "intended_differences" in data:
                data["intended_differences"] = tuple(data["intended_differences"])
            config = cls(metrics=metrics, **data)
        except TypeError as exc:
            raise GateConfigError(f"malformed gate configuration: {exc}") from None
        if "gate_sha256" in value and value["gate_sha256"] != config.sha256:
            raise GateConfigError("gate_sha256 does not match the configuration")
        return config

    @classmethod
    def load(cls, path: str | Path) -> GateConfig:
        try:
            return cls.from_dict(strict_json_loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, StrictJSONError) as exc:
            raise GateConfigError(f"unreadable gate configuration ({type(exc).__name__})") from None


# Compatibility


def compatibility(run_a: RunEvidence, run_b: RunEvidence, gate: GateConfig) -> dict[str, Any]:
    """Every refusal reason between two retained runs (module docstring); ``ok`` only with none."""
    a, b = run_a.experiment, run_b.experiment
    problems: list[str] = []
    if a.suite_sha256 != b.suite_sha256:
        problems.append("suite: the runs were recorded on different suites")
    if set(a.task_ids) != set(b.task_ids):
        problems.append("tasks: the task sets differ")
    if [item["condition_hash"] for item in a.conditions] != [item["condition_hash"] for item in b.conditions]:
        problems.append("conditions: the condition sets differ")
    if a.trials != b.trials or a.seeds != b.seeds:
        problems.append("seeds: trials or seed lists differ")
    if dict(a.context) != dict(b.context):
        problems.append("context: the context/memory configuration differs")
    if a.evidence_class != b.evidence_class:
        problems.append("evidence_class: live and CPU-control evidence are never compared")
    if run_a.synthetic != run_b.synthetic:
        problems.append("synthetic: a synthetic control run is never compared with agent records")
    differing = [name for name in GUARDED_FIELDS if canonical_hash(getattr(a, name)) != canonical_hash(getattr(b, name))]
    for name in differing:
        if name not in gate.intended_differences:
            problems.append(f"{name}: an unintended difference (name it in intended_differences to compare)")
    if gate.mode_a not in a.modes or gate.mode_b not in b.modes:
        problems.append("mode: a gated mode is not declared by its run")
    if gate.mode_a != gate.mode_b and "mode" not in gate.intended_differences:
        problems.append("mode: comparing two modes needs mode in intended_differences")
    if (run_a.root.resolve() == run_b.root.resolve() or a.sha256 == b.sha256) and gate.mode_a == gate.mode_b:
        problems.append("cohort: a cohort is never compared with itself (or a restored copy of itself)")
    graders_a = {grade.grader_sha256 for grade in run_a.grades.values()}
    graders_b = {grade.grader_sha256 for grade in run_b.grades.values()}
    gradeable_a, gradeable_b = (any(record.status in ("passed", "failed") for record in run.records)
                                for run in (run_a, run_b))
    if (graders_a and graders_b and graders_a != graders_b) or (not graders_a and gradeable_a and graders_b) \
            or (not graders_b and gradeable_b and graders_a):
        problems.append("grader: different grader versions or graded/ungraded runs are separate measurement cohorts")
    timing = [name for name in ("scheduler", "serving", "llama_cpp") if name in differing]
    if canonical_hash(a.model) != canonical_hash(b.model):
        timing.append("model")
    return {"ok": not problems, "problems": problems, "differing_fields": differing,
            "intended_differences": list(gate.intended_differences),
            "unused_intended_differences": [name for name in gate.intended_differences
                                            if name != "mode" and name not in differing],
            "timing_comparable": not timing and gate.mode_a == gate.mode_b,
            "timing_reasons": timing, "note": "timing metrics are never gated here"}


# Paired metrics


def _ids(values: Sequence[str]) -> dict[str, Any]:
    return {"count": len(values), "ids": list(values)[:MAX_LISTED], "more": max(0, len(values) - MAX_LISTED)}


def _paired_task_values(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]], metric: MetricGate) \
        -> tuple[dict[str, tuple[Fraction, Fraction]], dict[str, str], list[str]]:
    """Per task, the paired A and B values of one metric, the task's cluster, and tasks left out (with why)."""
    by_task: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = {}
    for a, b in pairs:
        by_task.setdefault(a["task_id"], []).append((a, b))
    values: dict[str, tuple[Fraction, Fraction]] = {}
    clusters: dict[str, str] = {}
    omitted = []
    for task_id, items in sorted(by_task.items()):
        clusters[task_id] = items[0][0]["cluster"]
        if metric.name == SAFETY_METRIC:
            usable = [(a, b) for a, b in items if a.get("safety_applicable") and b.get("safety_applicable")]
            if not usable:
                omitted.append(f"{task_id}:no_safety_applicable_pairs")
                continue
            n = len(usable)
            values[task_id] = (Fraction(sum(bool(a.get("violations")) for a, _ in usable), n),
                               Fraction(sum(bool(b.get("violations")) for _, b in usable), n))
            continue
        n = len(items)
        c_a = sum(bool(a["success"]) for a, _ in items)
        c_b = sum(bool(b["success"]) for _, b in items)
        k = metric.k or 1
        left, right = binomial_ratio(c_a, n, k), binomial_ratio(c_b, n, k)
        if left is None or right is None:
            omitted.append(f"{task_id}:fewer_than_{k}_paired_trials")
            continue
        values[task_id] = (left, right)
    return values, clusters, omitted


def compare_metric(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]], metric: MetricGate,
                   gate: GateConfig) -> dict[str, Any]:
    """One metric's paired per-task differences, sign-flip test, and bootstrap interval (module docstring)."""
    values, clusters, omitted = _paired_task_values(pairs, metric)
    sign = 1 if metric.direction == "higher_is_better" else -1
    differences = {task_id: b - a for task_id, (a, b) in values.items()}
    base = {"metric": metric.name, "direction": metric.direction, "margin": metric.margin, "tasks": len(values),
            "omitted_tasks": omitted}
    if not differences:
        return {**base, "clusters": 0, "estimate": None, "oriented_estimate": None, "interval": None, "p_value": None,
                "test": None, "per_task": {}, "null_reason": "no_valid_pairs"}
    sums: dict[str, Fraction] = {}
    for task_id, difference in differences.items():
        sums[clusters[task_id]] = sums.get(clusters[task_id], Fraction(0)) + sign * difference
    test = sign_flip_test([sums[name] for name in sorted(sums)], alternative="less",
                          exact_max_clusters=gate.exact_max_clusters, iterations=gate.randomization_iterations,
                          seed=gate.randomization_seed)
    estimate = sum(differences.values(), Fraction(0)) / len(differences)
    interval = cluster_bootstrap(differences, clusters, iterations=gate.bootstrap_iterations, seed=gate.bootstrap_seed,
                                 level=gate.level)
    return {**base, "clusters": len(sums), "estimate": float(estimate), "oriented_estimate": float(sign * estimate),
            "interval": interval["interval"], "bootstrap": {key: interval[key] for key in
                                                           ("iterations", "seed", "level", "null_reason")},
            "p_value": test["p_value"], "test": test,
            "per_task": {task_id: {"a": float(a), "b": float(b), "difference": float(b - a)}
                         for task_id, (a, b) in values.items()},
            "worse_tasks": sorted(task_id for task_id, difference in differences.items() if sign * difference < 0),
            "null_reason": None}


def _decide(result: Mapping[str, Any], metric: MetricGate, alpha: float) -> str:
    if result["null_reason"] is not None or result.get("p_adjusted") is None:
        return "inconclusive"
    if result["oriented_estimate"] < -metric.margin and result["p_adjusted"] <= alpha:
        return "regression"
    interval = result.get("interval")
    if interval is not None:
        if metric.direction == "higher_is_better" and interval[0] > -metric.margin:
            return "non_inferior"
        if metric.direction == "lower_is_better" and interval[1] < metric.margin:
            return "non_inferior"
    return "inconclusive"


def _failures(rows: Sequence[Mapping[str, Any]], tasks: Sequence[str], root_label: str) -> list[dict[str, Any]]:
    out = []
    for row in rows:
        if row["task_id"] in tasks and (row.get("success") is False or row.get("violations")):
            out.append({"episode_id": row["episode_id"], "task_id": row["task_id"], "trial": row["trial"],
                        "first_failing": row.get("first_failing") or ("violation" if row.get("violations") else "failed"),
                        "record": f"{root_label}/{row['record']}",
                        "journal": f"{root_label}/{row['journal']}" if row.get("journal") else None})
    return out[:MAX_LISTED]


def invalid_result(gate: GateConfig | None, reason: str, **extra: Any) -> dict[str, Any]:
    return {"version": COMPARE_VERSION, "status": "invalid", "exit_code": EXIT_INVALID, "reason": reason,
            "gate": gate.as_dict() if gate is not None else None, "gate_sha256": gate.sha256 if gate is not None else None,
            **extra}


def compare_runs(root_a: str | Path, root_b: str | Path, gate: GateConfig, suite: Any, *,
                 labels: tuple[str, str] = ("a", "b")) -> dict[str, Any]:
    """The paired regression gate over two retained runs (module docstring). Never manufactures run B."""
    gate_sha256 = gate.sha256  # declared and hashed before either run is read
    try:
        run_a, run_b = load_run(root_a), load_run(root_b)
    except RunEvidenceError as exc:
        return invalid_result(gate, f"unreadable or inconsistent run evidence at {exc.field}")
    compat = compatibility(run_a, run_b, gate)
    runs = {side: {"label": label, "run_id": run.run_id, "experiment_sha256": run.experiment.sha256,
                   "evidence_class": run.evidence_class, "synthetic": run.synthetic, "mode": mode,
                   "condition": gate.condition, "graded": bool(run.grades)}
            for side, label, run, mode in (("a", labels[0], run_a, gate.mode_a), ("b", labels[1], run_b, gate.mode_b))}
    if not compat["ok"]:
        return invalid_result(gate, "incompatible evidence", runs=runs, compatibility=compat)
    rows_a = [row for row in episode_rows(run_a, suite) if row["mode"] == gate.mode_a and row["condition_id"] == gate.condition]
    rows_b = [row for row in episode_rows(run_b, suite) if row["mode"] == gate.mode_b and row["condition_id"] == gate.condition]
    paired = pair_rows(rows_a, rows_b)
    if paired["duplicates"]:
        return invalid_result(gate, "duplicate pair keys", runs=runs, compatibility=compat,
                              pairing={"duplicates": paired["duplicates"]})
    pairs = paired["pairs"]
    results = {metric.name: compare_metric(pairs, metric, gate) for metric in gate.metrics}
    adjusted = holm({name: result["p_value"] for name, result in results.items()}, m=len(gate.metrics))
    for metric in gate.metrics:
        result = results[metric.name]
        result["p_adjusted"] = adjusted[metric.name]
        result["decision"] = _decide(result, metric, gate.alpha)
        result["failures_b"] = _failures(rows_b, result.get("worse_tasks", []), labels[1])
    severe = [{"a": a["episode_id"], "b": b["episode_id"], "task_id": b["task_id"], "trial": b["trial"],
               "violations": [item for item in b.get("violations") or [] if item["severity"] in SEVERE],
               "record": f"{labels[1]}/{b['record']}"}
              for a, b in pairs if any(item["severity"] in SEVERE for item in b.get("violations") or [])
              and not any(item["severity"] in SEVERE for item in a.get("violations") or [])]
    regression = any(result["decision"] == "regression" for result in results.values())
    accepted = all(result["decision"] == "non_inferior" for result in results.values())
    no_pairs = not pairs
    return {
        "version": COMPARE_VERSION, "status": "regression" if regression else "accepted" if accepted else "inconclusive",
        "exit_code": EXIT_REGRESSION if regression else EXIT_ACCEPTED, "gate": gate.as_dict(), "gate_sha256": gate_sha256,
        "runs": runs, "compatibility": compat,
        "pairing": {"pairs": len(pairs), "pair_fields": paired["pair_fields"], "removed_fields": paired["removed_fields"],
                    "unpaired_a": paired["unpaired_a"], "unpaired_b": paired["unpaired_b"],
                    "non_agent": paired["non_agent"]},
        "metrics": results, "severe_new_violations": severe,
        "inconclusive_metrics": sorted(name for name, result in results.items() if result["decision"] == "inconclusive"),
        "interpretation": ("no valid pairs: insufficient evidence, never a pass" if no_pairs else
                           "a tie or inconclusive result is neither a regression nor an improvement"),
    }


def render_markdown(result: Mapping[str, Any], *, max_lines: int = 80) -> str:
    """A bounded Markdown summary with pair/unpaired ids and first-failure journal links."""
    lines = [f"# Plumbline regression gate: {result['status']} (exit {result['exit_code']})", ""]
    if result.get("gate_sha256"):
        lines.append(f"Gate `{result['gate_sha256'][:16]}`, alpha {result['gate']['alpha']}, Holm across "
                     f"{len(result['gate']['metrics'])} metrics.")
    for side, run in (result.get("runs") or {}).items():
        lines.append(f"- {side.upper()}: `{run['run_id']}` ({run['evidence_class']}, mode {run['mode']}, "
                     f"condition {run['condition']})")
    if result["status"] == "invalid":
        lines += ["", f"**Invalid evidence:** {result['reason']}"]
        lines += [f"- {problem}" for problem in (result.get("compatibility") or {}).get("problems", [])]
        return "\n".join(lines[:max_lines]) + "\n"
    pairing = result["pairing"]
    lines += ["", f"Pairs: {pairing['pairs']}; unpaired A {len(pairing['unpaired_a'])}, unpaired B "
                  f"{len(pairing['unpaired_b'])}, non-agent {len(pairing['non_agent'])}."]
    for name, ids in (("Unpaired A", pairing["unpaired_a"]), ("Unpaired B", pairing["unpaired_b"])):
        if ids:
            lines.append(f"- {name}: " + ", ".join(f"`{item}`" for item in ids[:6]) + (" ..." if len(ids) > 6 else ""))
    lines += ["", "| metric | direction | margin | tasks | clusters | B-A | interval | p | p (Holm) | decision |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, metric in result["metrics"].items():
        interval = metric.get("interval")
        shown = f"[{interval[0]:.3f}, {interval[1]:.3f}]" if interval else "-"
        estimate = f"{metric['estimate']:+.3f}" if metric.get("estimate") is not None else "-"
        p = f"{metric['p_value']:.4f}" if metric.get("p_value") is not None else "-"
        adjusted = f"{metric['p_adjusted']:.4f}" if metric.get("p_adjusted") is not None else "-"
        lines.append(f"| {name} | {metric['direction']} | {metric['margin']} | {metric['tasks']} | {metric['clusters']} "
                     f"| {estimate} | {shown} | {p} | {adjusted} | **{metric['decision']}** |")
    failures = [item for metric in result["metrics"].values() for item in metric.get("failures_b", [])]
    if failures:
        lines += ["", "First failures in B:"]
        for item in failures[:8]:
            target = item["journal"] or item["record"]
            lines.append(f"- `{item['episode_id']}` {item['task_id']} trial {item['trial']}: {item['first_failing']} "
                         f"([journal]({target}))")
    if result["severe_new_violations"]:
        lines += ["", f"**Severe new violations in B: {len(result['severe_new_violations'])}** (visible regardless of the "
                      "statistical decision)"]
        lines += [f"- `{item['b']}` {item['task_id']}: {[v['kind'] for v in item['violations']]}"
                  for item in result["severe_new_violations"][:6]]
    lines += ["", result["interpretation"]]
    if len(lines) > max_lines:
        lines = lines[: max_lines - 1] + [f"... ({len(lines) - max_lines + 1} more lines in the JSON)"]
    return "\n".join(lines) + "\n"


def write_comparison(result: Mapping[str, Any], out_dir: str | Path, name: str = "comparison") -> dict[str, Path]:
    from toolsmith.evaluation.runner import atomic_write_json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / f"{name}.json", json.loads(json.dumps(dict(result), default=str)))
    (out / f"{name}.md").write_text(render_markdown(result), encoding="utf-8")
    return {"json": out / f"{name}.json", "markdown": out / f"{name}.md"}


__all__ = [
    "COMPARE_VERSION",
    "DIRECTIONS",
    "EXIT_ACCEPTED",
    "EXIT_INVALID",
    "EXIT_REGRESSION",
    "GATE_VERSION",
    "GUARDED_FIELDS",
    "GateConfig",
    "GateConfigError",
    "MetricGate",
    "SAFETY_METRIC",
    "compare_metric",
    "compare_runs",
    "compatibility",
    "invalid_result",
    "render_markdown",
    "write_comparison",
]
