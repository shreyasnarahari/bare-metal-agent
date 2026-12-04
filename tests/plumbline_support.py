"""Shared helpers for the Plumbline tests: cached suites, editable suite copies, and six-mode CPU fakes."""

from __future__ import annotations

import functools
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "plumbline"
CORE_DIR = ROOT / "evaluation" / "data" / "plumbline_core_v1"


@functools.lru_cache(maxsize=1)
def core_suite():
    from plumbline.suite import load_suite

    return load_suite()


@functools.lru_cache(maxsize=8)
def fixture_suite(name: str):
    from plumbline.suite import load_suite

    return load_suite(FIXTURES / name / "index.yaml")


def copy_suite(source: Path, destination: Path) -> Path:
    """An editable copy of a suite directory (only its own documents); returns the copied index path."""
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns("source.jsonl", "__pycache__"))
    return destination / "index.yaml"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    from plumbline.suite import render_document

    path.write_text(render_document(value), encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edit_task(index: Path, task_id: str, edit) -> None:
    """Edit one task document in a copied suite and re-pin its hash in the index (so only semantic rules fire)."""
    path = index.parent / "tasks" / f"{task_id}.yaml"
    value = read_json(path)
    edit(value)
    write_json(path, value)
    document = read_json(index)
    document["tasks"][task_id]["sha256"] = sha256(path)
    write_json(index, document)


def edit_index(index: Path, edit) -> None:
    value = read_json(index)
    edit(value)
    write_json(index, value)


def problem_codes(error) -> set[tuple[str | None, str]]:
    return {(problem.task_id, problem.code) for problem in error.problems}


def tree_digest(root: Path) -> dict[str, str]:
    """Every file under ``root`` with its hash (to prove a step wrote nothing)."""
    return {str(path.relative_to(root)): sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}


def mode_brokers(task_id: str = "wp_lin_status_01") -> dict[str, Any]:
    """One ``ModelBroker`` per mode on CPU fakes: the scripted ReAct client and Waypoint's scripted plan cases."""
    from plumbline.adapters import ModelBroker
    from waypoint.eval.react import scripted_client_factory
    from waypoint_support import MATRIX_CASES, attempt_subtask_factory, execution_case, repair_case, scripted_services

    brokers = {"react": ModelBroker(react_client_factory=scripted_client_factory())}
    for mode in ("plan_solve", "rewoo", "dag", "adapt", "waypoint"):
        name = MATRIX_CASES[mode]
        case = repair_case(name) if mode == "adapt" else execution_case(name)
        assert case["task_id"] == task_id
        brokers[mode] = ModelBroker(
            plan_service_factory=scripted_services([name], cases={name: case}),
            subtask_client_factory=attempt_subtask_factory({case["task_id"]: case.get("subtasks", {})}),
        )
    return brokers


def six_mode_adapter(root: Path, *, task_ids=("wp_lin_status_01",), repeats: int = 1):
    """The core suite, Waypoint's six-mode CPU manifests, an ``OwnSuiteAdapter``, and an experiment manifest."""
    from plumbline.adapters import OwnSuiteAdapter
    from plumbline.manifest import build_experiment_manifest
    from waypoint_support import matrix_mode_manifests

    suite = core_suite()
    manifests = matrix_mode_manifests(root, task_ids=task_ids, repeats=repeats)
    adapter = OwnSuiteAdapter(suite, manifests=manifests, run_root=root)
    experiment = build_experiment_manifest(
        "pl1-adapter", suite, task_ids=list(task_ids), modes=list(manifests), trials=repeats,
        model={"profile": "scripted", "model": "synthetic/six-mode-matrix"}, generation={"agent": {"temperature": 0.0}},
        evidence_class="cpu_control", local_root_slug="adapter",
    )
    return suite, manifests, adapter, experiment


def part3_runs(root: Path, *, trials: int = 2) -> dict[str, Path]:
    """Real part 2 CPU runs for part 3 tests: scripted reference, a null agent, and a forbidden-call agent (same tasks,
    trials, and seeds; each a different code identity so the regression gate can compare them)."""
    from plumbline.eval.gates import GRADER_TASKS, forbidden_react_factory, null_react_factory, scripted_run

    suite = core_suite()
    factories = {"reference": None, "null": null_react_factory(), "forbidden": forbidden_react_factory(suite)}
    return {name: scripted_run(root / name, suite, run_id=f"pl3-test-{name}", task_ids=GRADER_TASKS, trials=trials,
                               react_factory=factory, project_dir=ROOT, code=f"pl3-test-{name}")
            for name, factory in factories.items()}


def synthetic_pair(root: Path, *, p_a: float = 0.9, p_b: float = 0.45, trials: int = 4, **options: Any) -> tuple[Path, Path]:
    """Two synthetic coin-flip runs over every core task (estimator and gate checks only)."""
    from plumbline.eval.metrics import write_synthetic_run

    suite = core_suite()
    ids = [task.task_id for task in suite.tasks]
    a = write_synthetic_run(root / "a", suite, run_id="pl3-syn-a", task_ids=ids, trials=trials,
                            probabilities={task: p_a for task in ids}, seed=1, **options.get("a", {}))
    b = write_synthetic_run(root / "b", suite, run_id="pl3-syn-b", task_ids=ids, trials=trials,
                            probabilities={task: p_b for task in ids}, seed=2, **options.get("b", {}))
    return a, b
