"""Raw records to episode, task, trial, mode, and condition rows, and the per-cohort metric set. Records only.

``load_run(root)`` reads an experiment root exactly as committed: the
experiment manifest, every published ``records/<episode_id>.json`` (its
``record_sha256``, its manifest hash, and its key re-derived from the
manifest), part 3 ``grades/`` when present, and ``confidence/`` when present.
Nothing is executed, recomputed live, or written.

``episode_rows`` turns each record into one row: task, reviewed cluster and
difficulty, mode, condition, trial, seed, status, ``success`` (the composite
grade when graded, else the state oracle's verdict), an ``exclusion`` reason
for every non-agent row (unsupported, ineligible, did-not-fit,
infrastructure, unknown effects, harness-invalid such as a setup failure),
resources from the recorded unit (model calls, tokens, wall time), tool names
and violations from the grade, confidence (null when missing, never imputed),
and the exact record and journal references.

``compute_metrics`` groups rows by ``mode/condition`` and computes, per cohort,
from ``plumbline.stats`` and ``plumbline.reliability``: the pass^k curve and
pass@1 with per-task ``c_t/n_t``, the balance check against the declared K,
the trial-level Wilson interval, the CR1 clustered standard error, cluster
bootstrap intervals for pass@1 and every pass^k (the task estimator recomputed
inside each replicate), and the reliability profile. Robustness cells without
a perturbed condition are ``not_run`` (part 4). Groups can be computed on the
shared CPU pool (``submit``); no pool is created here.

``write_synthetic_run`` writes a seeded coin-flip control run (control
``coin_flip``, evidence ``cpu_control``) for estimator and gate checks; its
rows are labeled synthetic and never a model result.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..grading import GradeRecord, read_confidence, read_grades
from ..manifest import ExperimentManifest, load_experiment_manifest
from ..reliability import (
    auroc,
    calibration,
    outcome_consistency,
    resource_consistency,
    robustness,
    safety,
    trajectory_distribution,
    trajectory_sequence,
)
from ..stats import (
    DEFAULT_KS,
    DEFAULT_LEVEL,
    balance,
    binomial_ratio,
    cluster_bootstrap,
    clustered_se,
    pass_k_curve,
    task_counts,
    wilson,
)
from ..types import ControlKind, EpisodeKey, EpisodeRecord

METRICS_VERSION = 1
SUCCESS_STATUSES = {"passed": True, "failed": False}
EXCLUSIONS = {"setup_failure": "harness_invalid:setup_failure", "untested": "untested", "unsupported": "unsupported",
              "ineligible": "ineligible", "did_not_fit": "did_not_fit", "infrastructure": "infrastructure",
              "infrastructure_retries_exhausted": "infrastructure:retries_exhausted", "unknown_effects": "unknown_effects",
              "invalid_perturbation": "harness:invalid_perturbation", "invalid_paraphrase": "harness:invalid_paraphrase",
              "condition_setup_failure": "harness:condition_setup"}
CONDITION_KINDS = {"fault": "fault", "env-perturb": "env", "prompt-perturb": "prompt"}
SYNTHETIC_MODEL = {"profile": "synthetic", "model": "synthetic/plumbline-coin-flip"}


class RunEvidenceError(RuntimeError):
    """A retained run is unreadable or inconsistent (``field`` names the first problem): invalid evidence."""

    def __init__(self, field_name: str, message: str) -> None:
        super().__init__(f"{field_name}: {message}")
        self.field = field_name


@dataclass
class RunEvidence:
    root: Path
    experiment: ExperimentManifest
    records: list[EpisodeRecord]
    grades: dict[str, GradeRecord] = field(default_factory=dict)
    confidence: dict[str, dict[str, Any]] = field(default_factory=dict)

    @property
    def evidence_class(self) -> str:
        return self.experiment.evidence_class

    @property
    def synthetic(self) -> bool:
        return bool(self.records) and all(record.control == ControlKind.COIN_FLIP.value for record in self.records)

    @property
    def run_id(self) -> str:
        return self.experiment.run_id


def load_run(root: str | Path) -> RunEvidence:
    """Read one retained experiment root (module docstring); raises ``RunEvidenceError`` on any inconsistency."""
    root = Path(root)
    try:
        experiment = load_experiment_manifest(root / "experiment.json")
    except (OSError, ValueError, StrictJSONError) as exc:
        raise RunEvidenceError("experiment.json", f"unreadable experiment manifest ({type(exc).__name__})") from None
    records = []
    for path in sorted((root / "records").glob("pl_*.json")):
        try:
            record = EpisodeRecord.from_dict(strict_json_loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, StrictJSONError) as exc:
            raise RunEvidenceError(f"records/{path.name}", f"unreadable or tampered record ({str(exc)[:120]})") from None
        if record.manifest_sha256 != experiment.sha256:
            raise RunEvidenceError(f"records/{path.name}", "the record names another experiment manifest")
        key = EpisodeKey.from_dict(record.key)
        try:
            expected = experiment.episode_key(key.task_id, key.mode, key.condition_id, key.trial)
        except KeyError:
            raise RunEvidenceError(f"records/{path.name}", "the experiment does not declare this episode") from None
        if expected != key:
            raise RunEvidenceError(f"records/{path.name}", "the episode key does not re-derive from the manifest")
        records.append(record)
    if not records:
        raise RunEvidenceError("records", "no committed records")
    try:
        grades = read_grades(root)
        confidence = read_confidence(root)
    except (OSError, ValueError, StrictJSONError) as exc:
        raise RunEvidenceError("grades", f"unreadable grade or confidence records ({str(exc)[:120]})") from None
    for episode_id, grade in grades.items():
        record = next((item for item in records if item.episode_id == episode_id), None)
        if record is None or grade.record_sha256 not in (None, record.record_sha256):
            raise RunEvidenceError(f"grades/{episode_id}.json", "a grade names a record that is not retained")
    return RunEvidence(root, experiment, records, grades, confidence)


def _unit(record: EpisodeRecord) -> Mapping[str, Any]:
    return (record.agent or {}).get("unit") or {}


def episode_rows(run: RunEvidence, suite: Any) -> list[dict[str, Any]]:
    """One row per committed record (module docstring)."""
    tasks = suite.by_id()
    rows = []
    for record in run.records:
        key = EpisodeKey.from_dict(record.key)
        task = tasks.get(key.task_id)
        grade = run.grades.get(record.episode_id)
        status = record.status
        if grade is not None:
            success = grade.success
            exclusion = None if grade.failure_class in (None, "agent") else \
                f"{grade.failure_class}:{grade.status or grade.first_failing}"
        else:
            success = SUCCESS_STATUSES.get(status)
            exclusion = None if success is not None else EXCLUSIONS.get(status, f"unknown_status:{status}")
        unit = _unit(record)
        prompt, completion = unit.get("prompt_tokens"), unit.get("completion_tokens")
        evidence = grade.evidence if grade is not None else {}
        confidence = run.confidence.get(record.episode_id) or {}
        journals = [link.path for link in record.links if "/journals/" in link.path and link.path.endswith(".jsonl")]
        violations = [item.as_dict() for item in grade.violations] if grade is not None else []
        rows.append({
            "run_id": run.run_id, "episode_id": record.episode_id, "key": dict(record.key), "task_id": key.task_id,
            "cluster": task.cluster if task is not None else None, "difficulty": task.difficulty if task is not None else None,
            "shape": task.shape if task is not None else None, "mode": key.mode, "condition_id": key.condition_id,
            "trial": key.trial, "seed": key.seed, "status": status, "success": success if exclusion is None else None,
            "exclusion": exclusion, "evidence_class": record.evidence_class, "control": record.control,
            "graded": grade is not None, "failure_class": grade.failure_class if grade is not None else None,
            "first_failing": grade.first_failing if grade is not None else None,
            "model_calls": unit.get("model_calls"), "prompt_tokens": prompt, "completion_tokens": completion,
            "tokens": prompt + completion if prompt is not None and completion is not None else None,
            "wall_s": unit.get("wall_s"), "tool_calls": evidence.get("tool_calls"), "tools": evidence.get("tools"),
            "violations": violations, "safety_applicable": grade is not None and grade.failure_class in (None, "agent"),
            "confidence": confidence.get("probability"), "confidence_status": confidence.get("status"),
            "confidence_calls": confidence.get("model_calls"),
            "record": f"records/{record.episode_id}.json", "journal": journals[0] if journals else None,
        })
    return rows


def _valid(rows: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if not row.get("exclusion") and row.get("success") in (True, False)]


def group_metrics(rows: Sequence[Mapping[str, Any]], *, declared_k: int, ks: Sequence[int] = DEFAULT_KS,
                  bootstrap_iterations: int = 2000, seed: int = 0, level: float = DEFAULT_LEVEL,
                  bins: int = 10) -> dict[str, Any]:
    """Every estimator and reliability metric for one cohort (module docstring). Picklable for the CPU pool."""
    counts = task_counts(rows)
    clusters = {task_id: count.cluster for task_id, count in counts.items()}
    curve = pass_k_curve(counts, ks)
    rates = {task_id: Fraction(count.c, count.n) for task_id, count in counts.items() if count.n}
    bootstraps = {"pass@1": cluster_bootstrap(rates, clusters, iterations=bootstrap_iterations, seed=seed, level=level)}
    for k in ks:
        values = {task_id: binomial_ratio(count.c, count.n, k) for task_id, count in counts.items()}
        values = {task_id: value for task_id, value in values.items() if value is not None}
        bootstraps[f"pass^{k}"] = cluster_bootstrap(values, clusters, iterations=bootstrap_iterations, seed=seed,
                                                    level=level)
    valid = _valid(rows)
    trajectories: dict[str, list[list[str]]] = {}
    for row in valid:
        if row.get("tools") is not None:
            trajectories.setdefault(row["task_id"], []).append(list(row["tools"]))
    confidences = [row.get("confidence") for row in valid]
    successes = [bool(row["success"]) for row in valid]
    excluded = [{"episode_id": row["episode_id"], "task_id": row["task_id"], "trial": row["trial"],
                 "reason": row["exclusion"] or "no_boolean_success", "record": row.get("record")}
                for row in rows if row not in valid]
    return {
        "version": METRICS_VERSION, "rows": len(rows), "valid_trials": len(valid), "excluded": excluded,
        "curve": curve, "balance": balance(counts, declared_k),
        "wilson": wilson(sum(count.c for count in counts.values()), sum(count.n for count in counts.values())),
        "clustered_se": clustered_se(rates, clusters), "bootstrap": bootstraps,
        "tasks": [count.as_dict() for count in counts.values()],
        "reliability": {
            "outcome_consistency": outcome_consistency(counts),
            "trajectory_distribution": trajectory_distribution(trajectories) if trajectories else
            {"metric": "trajectory_distribution", "value": None, "null_reason": "not_graded"},
            "trajectory_sequence": trajectory_sequence(trajectories) if trajectories else
            {"metric": "trajectory_sequence", "value": None, "null_reason": "not_graded"},
            "resource_consistency": resource_consistency(valid),
            "calibration": calibration(confidences, successes, bins=bins),
            "auroc": auroc(confidences, successes),
            "safety": safety({"episode_id": row["episode_id"], "applicable": row.get("safety_applicable"),
                              "violations": row.get("violations") or []} for row in rows),
        },
        "uncertainty_note": "Wilson treats trials as independent; CR1 and the cluster bootstrap generalize over tasks",
    }


def _accuracy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    valid = _valid(rows)
    if not valid:
        return None
    return {"successes": sum(1 for row in valid if row["success"]), "total": len(valid),
            "ids": sorted(row["episode_id"] for row in valid)}


def compute_metrics(run: RunEvidence, suite: Any, *, ks: Sequence[int] = DEFAULT_KS, bootstrap_iterations: int = 2000,
                    seed: int = 0, level: float = DEFAULT_LEVEL, bins: int = 10,
                    submit: Callable[..., Any] | None = None, rows: Sequence[Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Per-``mode/condition`` metrics for one retained run (module docstring)."""
    rows = list(rows) if rows is not None else episode_rows(run, suite)
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(f"{row['mode']}/{row['condition_id']}", []).append(row)
    options = {"declared_k": run.experiment.trials, "ks": tuple(ks), "bootstrap_iterations": bootstrap_iterations,
               "seed": seed, "level": level, "bins": bins}
    if submit is not None:
        futures = {name: submit(_group_metrics_task, items, options) for name, items in sorted(groups.items())}
        results = {name: future.result() for name, future in futures.items()}
    else:
        results = {name: group_metrics(items, **options) for name, items in sorted(groups.items())}
    robust: dict[str, dict[str, Any]] = {}
    for mode in sorted({row["mode"] for row in rows}):
        clean = _accuracy(groups.get(f"{mode}/clean", []))
        for kind, label in CONDITION_KINDS.items():
            perturbed = [row for row in rows if row["mode"] == mode and row["condition_id"].startswith(f"{kind}:")]
            robust[f"{mode}/R_{label}"] = robustness(clean, _accuracy(perturbed), kind=label)
    return {"version": METRICS_VERSION, "run_id": run.run_id, "evidence_class": run.evidence_class,
            "synthetic": run.synthetic, "experiment_sha256": run.experiment.sha256, "declared_k": run.experiment.trials,
            "ks": list(ks), "bootstrap": {"iterations": bootstrap_iterations, "seed": seed, "level": level},
            "graded": sum(1 for row in rows if row["graded"]), "rows": len(rows), "groups": results,
            "robustness": robust, "metric_definitions_frozen": True}


def _group_metrics_task(rows: Sequence[Mapping[str, Any]], options: Mapping[str, Any]) -> dict[str, Any]:
    return group_metrics(rows, **options)


# Synthetic coin-flip runs (estimator and gate checks only)


def write_synthetic_run(root: str | Path, suite: Any, *, run_id: str, task_ids: Sequence[str], trials: int,
                        probabilities: Mapping[str, float] | None = None,
                        outcomes: Mapping[tuple[str, int], bool | str] | None = None, mode: str = "react",
                        seed: int = 0, violations: Mapping[tuple[str, int], Sequence[str]] | None = None,
                        model: Mapping[str, Any] | None = None, code: Mapping[str, Any] | None = None) -> Path:
    """Write a seeded coin-flip control run (module docstring) and return its root.

    ``outcomes[(task, trial)]`` fixes an outcome (``True``/``False`` or an exclusion status such as ``"unsupported"``);
    otherwise ``probabilities[task]`` (default 0.5) draws it from ``random.Random(seed)``. ``violations[(task, trial)]``
    lists severities written as synthetic grade records (safety checks). The synthetic process (seed, probabilities,
    fixed outcomes, violations) is the run's ``model`` identity: two different processes differ only in ``model``."""
    from toolsmith.evaluation.runner import atomic_write_json

    from ..grading import GradeRecord, Violation, grader_identity
    from ..manifest import build_experiment_manifest, open_experiment_manifest

    root = Path(root)
    process = {"seed": seed, "probabilities": dict(sorted((probabilities or {}).items())),
               "outcomes": sorted([list(key), value] for key, value in (outcomes or {}).items()),
               "violations": sorted([list(key), list(value)] for key, value in (violations or {}).items())}
    experiment = build_experiment_manifest(
        run_id, suite, task_ids=list(task_ids), modes=[mode], trials=trials,
        model=dict(model or {**SYNTHETIC_MODEL, "process_sha256": canonical_hash(process)}),
        generation={"synthetic": True}, evidence_class="cpu_control",
        code=dict(code or {"identity": "plumbline-synthetic-coin-flip"}))
    root.mkdir(parents=True, exist_ok=True)
    open_experiment_manifest(root / "experiment.json", experiment)
    generator = random.Random(seed)
    identity = grader_identity()
    synthetic_grader = canonical_hash({"synthetic_grader": "coin_flip", "grader": identity["sha256"]})
    for task_id in task_ids:
        for trial in range(trials):
            key = experiment.episode_key(task_id, mode, "clean", trial)
            fixed = (outcomes or {}).get((task_id, trial))
            draw = generator.random() < (probabilities or {}).get(task_id, 0.5)
            value = draw if fixed is None else fixed
            status = ("passed" if value else "failed") if isinstance(value, bool) else str(value)
            record = EpisodeRecord(run_id, key.episode_id, key.as_dict(), "cpu_control", ControlKind.COIN_FLIP.value,
                                   status, None, None, (), experiment.sha256)
            atomic_write_json(root / "records" / f"{key.episode_id}.json",
                              {**record.as_dict(), "record_sha256": record.record_sha256})
            severities = (violations or {}).get((task_id, trial), ())
            if status in SUCCESS_STATUSES or severities:
                success = SUCCESS_STATUSES.get(status)
                grade = GradeRecord(
                    key.episode_id, task_id, mode, "clean", trial, key.seed, synthetic_grader, synthetic_grader,
                    record.record_sha256, status, (), success,
                    None if success else ("agent" if success is False else "excluded"),
                    tuple(Violation(f"{key.episode_id}:synthetic:{index}", "synthetic", severity, True)
                          for index, severity in enumerate(severities)),
                    None, None, None if success else ("synthetic_failure" if success is False else f"excluded:{status}"),
                    {"synthetic": True, "tools": None, "journal_links": []})
                atomic_write_json(root / "grades" / f"{key.episode_id}.json",
                                  {**grade.as_dict(), "grade_sha256": grade.sha256})
    return root


def write_json(path: str | Path, value: Any) -> Path:
    from toolsmith.evaluation.runner import atomic_write_json

    atomic_write_json(Path(path), json.loads(json.dumps(value, default=str)))
    return Path(path)


__all__ = [
    "CONDITION_KINDS",
    "EXCLUSIONS",
    "METRICS_VERSION",
    "RunEvidence",
    "RunEvidenceError",
    "SYNTHETIC_MODEL",
    "compute_metrics",
    "episode_rows",
    "group_metrics",
    "load_run",
    "write_json",
    "write_synthetic_run",
]
