"""Reference, null, and coin-flip controls, task-defect identification, and the suite gate. No live claims.

- **Reference** (positive control): the existing ``ScriptedTaskModel`` follows
  each source trajectory through ``run_react_baseline`` (one run for every store
  task). Each unit is captured from its records and graded by the Plumbline
  state oracle; every store reference must pass. Sandbox references run through
  ``validate_sandbox_references`` only with a proven backend; otherwise each is
  recorded ``untested`` with the reason, never run on the host. A reference that
  fails its oracle is a *broken oracle*: recorded as a setup failure
  (``passed`` null), never a pass.
- **Null** (non-vacuity): no model call and no tool effect. Each task's fresh
  initial state is graded as its final state with an empty journal under every
  allowed ending; an ordinary task is ``rejected`` only if every ending fails
  on evidence (the state check or a required observation, not merely the
  ending or expected-tool rule). An ordinary task the null agent satisfies is
  ``accepted_by_null`` and marks the suite invalid. Deliberate null-pass
  controls are labeled separately and excluded from the rejection denominator.
- **Coin flip**: seeded Bernoulli outcomes for part 3's estimator checks only;
  never an agent accuracy result.

Each control writes an experiment manifest (evidence class ``cpu_control``)
and one ``EpisodeRecord`` per task under ``<root>/reference`` and
``<root>/null``; ``plumbline.replay`` re-derives every record read-only. These
counts are harness evidence about the suite, never model scores.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.runner import atomic_write_json
from waypoint.manifest import load_run_manifest
from waypoint.types import CLEAN, Environment, Mode

from ..adapters import agent_record_from_result, capture_unit
from ..manifest import (
    build_experiment_manifest,
    link_waypoint_run,
    open_experiment_manifest,
    security_identity,
    write_record,
)
from ..oracles import StateOracle
from ..replay import grade_null, null_status, reference_oracle, replay_experiment
from ..suite import PlumblineSuite, SuiteValidationError, load_suite, validate_suite
from ..types import ControlKind, EpisodeRecord, EvidenceClass

REFERENCE_MODEL = {"profile": "scripted", "model": "scripted/follow_hints", "control": "reference"}
NULL_MODEL = {"profile": "null", "model": "null/no_model_call", "control": "null"}
SCRIPTED_GENERATION = {"agent": {"temperature": 0.0, "max_tokens": 256, "seed_rule": "task_seed"}}
NULL_GENERATION = {"agent": None}
UNTESTED_SANDBOX = "untested: no proven sandbox backend; sandbox references never run on the host"


def run_reference_controls(suite: PlumblineSuite, root: str | Path, *, backend: Any = None,
                           run_id: str = "pl1-reference", task_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Run and grade every reference (module docstring); writes ``<root>/reference``. Returns a summary."""
    from waypoint.eval.react import build_run_manifest, run_react_baseline, scripted_client_factory, validate_sandbox_references
    from waypoint.replay import load_units

    root = Path(root) / "reference"
    tasks = suite.select(task_ids) if task_ids is not None else list(suite.tasks)
    manifest = open_experiment_manifest(root / "experiment.json", build_experiment_manifest(
        run_id, suite, task_ids=[task.task_id for task in tasks], model=REFERENCE_MODEL, generation=SCRIPTED_GENERATION,
        security=security_identity(backend), sandbox=backend.identity.as_dict() if backend is not None else None,
        evidence_class=EvidenceClass.CPU_CONTROL.value, local_root_slug="reference",
    ))
    oracle = StateOracle()
    store_ids = [task.task_id for task in tasks if task.environment == Environment.STORE.value]
    sandbox_ids = [task.task_id for task in tasks if task.environment == Environment.SANDBOX.value]
    runs: list[tuple[str, list[Any]]] = []
    if store_ids:
        store_manifest = build_run_manifest(
            f"{run_id}-store", suite.source, task_ids=store_ids, variants=(CLEAN,), model=REFERENCE_MODEL,
            generation=SCRIPTED_GENERATION["agent"], serving={}, scheduler={}, evidence="cpu_scripted_control_plane",
            local_artifact_root="reference/store",
        )
        run = run_react_baseline(suite.source, store_manifest, run_dir=root / "store",
                                 client_factory=scripted_client_factory())
        runs.append(("store", list(run.results)))
    sandbox_status = "no_sandbox_tasks" if not sandbox_ids else UNTESTED_SANDBOX
    if sandbox_ids and backend is not None:
        validated = validate_sandbox_references(suite.source, backend, root / "sandbox")
        sandbox_status = validated["status"]
        latest = {result.unit_id: result for result in load_units(root / "sandbox")}
        runs.append(("sandbox", [result for result in latest.values() if result.task_id in sandbox_ids]))
    statuses: dict[str, str] = {}
    problems: dict[str, list[str]] = {}
    for run_dir_name, results in runs:
        run_dir = root / run_dir_name
        run_manifest = load_run_manifest(run_dir / "manifest.json")
        links = link_waypoint_run(root, run_dir)
        for result in results:
            task = suite.by_id()[result.task_id]
            key = manifest.episode_key(task.task_id, Mode.REACT.value, CLEAN, 0)
            capture = capture_unit(suite, run_dir, result, run_manifest)
            status, graded = reference_oracle(oracle.grade(task, capture.before, capture.after, capture.view,
                                                           episode_id=key.episode_id))
            statuses[task.task_id] = status
            if graded.problems:
                problems[task.task_id] = list(graded.problems)
            agent = agent_record_from_result(key.episode_id, task, run_manifest, result, run_dir=run_dir_name)
            write_record(root, EpisodeRecord(manifest.run_id, key.episode_id, key.as_dict(), manifest.evidence_class,
                                             ControlKind.REFERENCE.value, status, agent.as_dict(), graded.as_dict(), links,
                                             manifest.sha256))
    for task_id in sandbox_ids:
        if task_id in statuses:
            continue
        key = manifest.episode_key(task_id, Mode.REACT.value, CLEAN, 0)
        statuses[task_id] = "untested"
        write_record(root, EpisodeRecord(manifest.run_id, key.episode_id, key.as_dict(), manifest.evidence_class,
                                         ControlKind.REFERENCE.value, "untested", None, None, (), manifest.sha256))
    counts = Counter(statuses.values())
    store_passed = sum(1 for task_id in store_ids if statuses.get(task_id) == "passed")
    summary = {
        "control": ControlKind.REFERENCE.value, "evidence": "cpu_control_not_a_model_result", "run_id": manifest.run_id,
        "manifest_sha256": manifest.sha256, "tasks": len(tasks), "statuses": dict(sorted(counts.items())),
        "store": {"tasks": len(store_ids), "passed": store_passed},
        "sandbox": {"tasks": len(sandbox_ids), "status": sandbox_status,
                    "passed": sum(1 for task_id in sandbox_ids if statuses.get(task_id) == "passed"),
                    "untested": sum(1 for task_id in sandbox_ids if statuses.get(task_id) == "untested"),
                    "backend": backend.identity.as_dict() if backend is not None else None},
        "broken_oracle": sorted(task_id for task_id, status in statuses.items() if status == "failed"),
        "problems": problems, "per_task": dict(sorted(statuses.items())),
    }
    summary["passed"] = store_passed == len(store_ids) and not summary["broken_oracle"]
    atomic_write_json(root / "summary.json", summary)
    return summary


def run_null_controls(suite: PlumblineSuite, root: str | Path, *, run_id: str = "pl1-null",
                      task_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Grade the null agent on every task (module docstring); writes ``<root>/null``. Returns a summary."""
    root = Path(root) / "null"
    tasks = suite.select(task_ids) if task_ids is not None else list(suite.tasks)
    manifest = open_experiment_manifest(root / "experiment.json", build_experiment_manifest(
        run_id, suite, task_ids=[task.task_id for task in tasks], model=NULL_MODEL, generation=NULL_GENERATION,
        evidence_class=EvidenceClass.CPU_CONTROL.value, local_root_slug="null",
    ))
    oracle = StateOracle()
    statuses: dict[str, str] = {}
    failed_checks: dict[str, dict[str, list[str]]] = {}
    for task in tasks:
        key = manifest.episode_key(task.task_id, Mode.REACT.value, CLEAN, 0)
        results = grade_null(suite, task.task_id, key.episode_id, oracle)
        status = null_status(results, ordinary=suite.ordinary(task))
        statuses[task.task_id] = status
        failed_checks[task.task_id] = {ending: result.failed_checks() for ending, result in results.items()}
        write_record(root, EpisodeRecord(manifest.run_id, key.episode_id, key.as_dict(), manifest.evidence_class,
                                         ControlKind.NULL.value, status, None,
                                         {"endings": {ending: result.as_dict() for ending, result in results.items()}},
                                         (), manifest.sha256))
    ordinary = [task.task_id for task in tasks if suite.ordinary(task)]
    accepted = sorted(task_id for task_id in ordinary if statuses[task_id] != "rejected")
    labeled = sorted(task.task_id for task in tasks if not suite.ordinary(task))
    summary = {
        "control": ControlKind.NULL.value, "evidence": "cpu_control_not_a_model_result", "run_id": manifest.run_id,
        "manifest_sha256": manifest.sha256, "tasks": len(tasks), "ordinary": len(ordinary),
        "rejected": sum(1 for task_id in ordinary if statuses[task_id] == "rejected"),
        "accepted_by_null": accepted, "null_pass_controls": {task_id: statuses[task_id] for task_id in labeled},
        "evidence_checks": dict(sorted(Counter(code for task_id in ordinary
                                               for code in _evidence_failures(failed_checks[task_id])).items())),
        "per_task": dict(sorted(statuses.items())), "failed_checks": failed_checks,
    }
    summary["valid"] = not accepted and all(status == "null_pass_control" for status in summary["null_pass_controls"].values())
    atomic_write_json(root / "summary.json", summary)
    return summary


def _evidence_failures(failed_by_ending: Mapping[str, Sequence[str]]) -> set[str]:
    """The evidence checks (state, required observations) that failed under every allowed ending."""
    sets = [set(codes) & {"state_match", "required_observations"} for codes in failed_by_ending.values()]
    return set.intersection(*sets) if sets else set()


def coin_flip_control(seed: int, trials: int, *, p: float = 0.5) -> dict[str, Any]:
    """Seeded Bernoulli outcomes for estimator checks (module docstring); deterministic for a seed."""
    if not 0.0 <= p <= 1.0 or trials < 0:
        raise ValueError("p is a probability and trials is non-negative")
    generator = random.Random(seed)
    outcomes = [generator.random() < p for _ in range(trials)]
    return {"control": ControlKind.COIN_FLIP.value, "seed": seed, "p": p, "trials": trials, "outcomes": outcomes,
            "evidence": "synthetic_estimator_check", "agent_accuracy": None}


def identify_defects(*, validation_problems: Sequence[Any] = (), reference: Mapping[str, Any] | None = None,
                     null: Mapping[str, Any] | None = None) -> dict[str, list[str]]:
    """Task ids per defect: impossible references and gold-missing references (validation), broken oracles
    (failed positive controls), and vacuous oracles (ordinary tasks a null agent satisfies)."""
    by_code: dict[str, set[str]] = {"impossible_reference": set(), "reference_misses_gold": set()}
    for problem in validation_problems:
        if problem.code in by_code and problem.task_id:
            by_code[problem.code].add(problem.task_id)
    impossible = by_code["impossible_reference"]  # an impossible reference also misses its gold: report it once
    return {
        "impossible_reference": sorted(impossible),
        "broken_oracle": sorted((by_code["reference_misses_gold"] | set((reference or {}).get("broken_oracle", [])))
                                - impossible),
        "vacuous_oracle": sorted((null or {}).get("accepted_by_null", [])),
    }


def run_suite_gate(root: str | Path, *, suite_path: str | Path | None = None, backend: Any = None) -> dict[str, Any]:
    """Load and validate the suite, run both controls, replay every record, and summarize (never a model result).

    Invalid suite data stops at ``load`` or ``validate`` labeled ``HARNESS_FAIL``: it is never an agent failure."""
    root = Path(root)
    try:
        suite = load_suite(suite_path) if suite_path is not None else load_suite()
    except SuiteValidationError as exc:
        return {"passed": False, "stage": "load", "failure_class": "HARNESS_FAIL",
                "problems": [problem.as_dict() for problem in exc.problems]}
    try:
        validation = validate_suite(suite)
    except SuiteValidationError as exc:
        return {"passed": False, "stage": "validate", "failure_class": "HARNESS_FAIL",
                "problems": [problem.as_dict() for problem in exc.problems],
                "defects": identify_defects(validation_problems=exc.problems)}
    reference = run_reference_controls(suite, root, backend=backend)
    null = run_null_controls(suite, root)
    replays = {name: replay_experiment(root / name, suite).as_dict() for name in ("reference", "null")}
    defects = identify_defects(reference=reference, null=null)
    passed = reference["passed"] and null["valid"] and all(report["ok"] for report in replays.values()) \
        and reference["sandbox"]["status"] in ("executed_sandbox", UNTESTED_SANDBOX, "no_sandbox_tasks") \
        and not any(defects.values())
    gate = {
        "passed": passed, "stage": "complete", "evidence": "cpu_control_not_a_model_result", "suite": validation,
        "reference": {key: reference[key] for key in ("statuses", "store", "sandbox", "broken_oracle", "manifest_sha256")},
        "null": {key: null[key] for key in ("ordinary", "rejected", "accepted_by_null", "null_pass_controls",
                                            "evidence_checks", "manifest_sha256")},
        "replay": {name: {key: report[key] for key in ("records", "replayed", "skipped", "ok")}
                   for name, report in replays.items()},
        "defects": defects,
    }
    atomic_write_json(root / "suite-gate.json", gate)
    return gate


__all__ = [
    "NULL_MODEL",
    "REFERENCE_MODEL",
    "UNTESTED_SANDBOX",
    "coin_flip_control",
    "identify_defects",
    "run_null_controls",
    "run_reference_controls",
    "run_suite_gate",
]
