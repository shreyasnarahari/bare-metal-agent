"""Shared helpers for the Keystone tests: CPU graphs, scripted factories, kills and runs (control-plane only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from keystone.composer import prepare_offline
from keystone.config import PROJECT_ROOT, load_config, load_targets, verify_lock
from keystone.eval.controls import ReferenceStageModel, ScriptedFactory
from keystone.eval.gate import OverrideFactory, cpu_graph
from keystone.eval.runner import KeystoneRunner, SimulatedCrash
from keystone.eval.suite import load_suite
from keystone.lab.state import LabSnapshot

ROOT = PROJECT_ROOT
FIXTURES = ROOT / "tests" / "fixtures" / "keystone"
SUITE_INDEX = ROOT / "evaluation" / "data" / "keystone_itops_v1" / "index.yaml"
_SUITE = None


def suite():
    global _SUITE
    if _SUITE is None:
        _SUITE = load_suite(SUITE_INDEX)
    return _SUITE


def tiny_snapshot() -> LabSnapshot:
    return LabSnapshot.from_document(json.loads((FIXTURES / "lab" / "tiny_lab.json").read_text()))


def identities() -> tuple[str, str]:
    config = load_config(profile="laptop-cpu")
    return load_targets(config.path("/evaluation/targets"))[1], verify_lock(config.path("/evaluation/lock"))["lock_sha256"]


def graph(tmp: Path, profile: str = "laptop-cpu", **overrides: Any):
    config = load_config(profile=profile, overrides=overrides or None)
    built = cpu_graph(config, Path(tmp) / "cache")
    prepare_offline(built)
    return built


def runner(built, run_dir: Path, ids, factory=None, **options) -> KeystoneRunner:
    targets, lock = identities()
    options.setdefault("allow_heldout", True)
    return KeystoneRunner(built, suite(), run_dir, run_id=options.pop("run_id", f"test-{Path(run_dir).name}"),
                          client_factory=factory or ScriptedFactory(ReferenceStageModel), targets_sha256=targets,
                          lock_sha256=lock, task_ids=list(ids), **options)


def run(tmp: Path, run_dir: Path, ids, factory=None, profile: str = "laptop-cpu", **options):
    """One 'process': a fresh graph and runtime, then a run (as after a real restart)."""
    built = graph(tmp, profile)
    with built.runtime:
        return runner(built, run_dir, ids, factory, **options).run()


def simulate_kill(attempt_dir: Path) -> int:
    """What SIGKILL leaves behind: an unfinished episode's self-recorded crash ending replaced by a torn tail."""
    cut = 0
    for journal in Path(attempt_dir).rglob("ep_*.jsonl"):
        manifest = json.loads(journal.with_name(journal.stem + ".manifest.json").read_text())
        lines = journal.read_text().splitlines()
        last = json.loads(lines[-1])
        if not manifest["completed"] and last["event"] == "episode_finished" and last["error_code"] == "internal_error":
            journal.write_text("\n".join(lines[:-1]) + "\n" + '{"event": "budget_ch')
            cut += 1
    return cut


class CrashAt(ScriptedFactory):
    """The reference script that crashes the 'process' once at (task, stage, model turn)."""

    def __init__(self, task_id: str, stage: str, turn: int) -> None:
        super().__init__(ReferenceStageModel)
        self.at = (task_id, stage, turn)
        self.fired = False

    def __call__(self, task: Any, stage: str, key: Any) -> Any:
        model = ReferenceStageModel(task, stage, key.seed)
        inner = model.complete
        factory = self

        def complete(messages, tools, *, tool_choice="auto"):
            if (task.task_id, stage, model.turns + 1) == factory.at and not factory.fired:
                factory.fired = True
                raise SimulatedCrash("killed")
            return inner(messages, tools, tool_choice=tool_choice)

        model.complete = complete  # type: ignore[method-assign]
        return model


def unit_dirs(run_dir: Path) -> list[Path]:
    return sorted((Path(run_dir) / "units").glob("*/attempt-*"))


def tree(path: Path) -> dict[str, bytes]:
    return {str(item.relative_to(path)): item.read_bytes() for item in sorted(Path(path).rglob("*")) if item.is_file()}


__all__ = [
    "CrashAt",
    "FIXTURES",
    "OverrideFactory",
    "ROOT",
    "SUITE_INDEX",
    "graph",
    "identities",
    "run",
    "runner",
    "simulate_kill",
    "suite",
    "tiny_snapshot",
    "tree",
    "unit_dirs",
]
