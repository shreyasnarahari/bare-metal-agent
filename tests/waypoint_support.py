"""Shared helpers for the Waypoint tests: the suite, scripted manifests, fake clients, and the sandbox probe."""

from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path
from typing import Any

from steadyhand.eval.suite import ScriptedTaskModel
from steadyhand.types import ModelTurn, ToolCall, TurnKind
from waypoint.eval.react import build_run_manifest
from waypoint.tasks import Suite, load_suite
from waypoint.types import Environment

GENERATION = {"temperature": 0.0, "max_tokens": 256, "seed_rule": "task_seed"}


@functools.lru_cache(maxsize=1)
def suite() -> Suite:
    return load_suite()


def store_ids(*, shapes: tuple[str, ...] | None = None, limit: int | None = None) -> list[str]:
    ids = [t.task_id for t in suite().tasks if t.environment is Environment.STORE and (shapes is None or t.shape.value in shapes)]
    return ids[:limit] if limit is not None else ids


def manifest(run_id: str, root: Path, *, task_ids=None, variants=None, backend=None, scheduler=None, evidence="cpu_scripted_control_plane",
             model=None, serving=None):
    return build_run_manifest(
        run_id, suite(), task_ids=task_ids, variants=variants, model=model or {"profile": "scripted", "model": "scripted/follow_hints"},
        generation=GENERATION, serving=serving or {}, scheduler=scheduler or {}, evidence=evidence, local_artifact_root=str(root),
        backend=backend,
    )


@functools.lru_cache(maxsize=1)
def sandbox_probe() -> tuple[Any, str | None]:
    """A proven bubblewrap namespace-phase report, or the reason this host cannot prove one."""
    if shutil.which("bwrap") is None:
        return None, "untested: bubblewrap is not installed on this host"
    from bulkhead.backends.bwrap import missing_capabilities
    from bulkhead.probe import run_probe

    report = run_probe()
    missing = missing_capabilities(report, namespace_phase=True)
    if missing:
        return None, f"untested: the probe did not prove {missing}"
    return report, None


def sandbox_backend(work_root: Path) -> Any:
    from bulkhead.backends.bwrap import BwrapBackend

    report, reason = sandbox_probe()
    if report is None:
        return None
    return BwrapBackend(report, work_root, namespace_phase=True)


class OptionScripted(ScriptedTaskModel):
    """The scripted model, accepting (and recording) the ``id_slot`` a slot-leased live client passes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.options: list[dict[str, Any]] = []

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        self.options.append(dict(options))
        return super().complete(messages, tools, tool_choice=tool_choice)


class FatalClient:
    """Every turn fails like a dead server (an infrastructure abort)."""

    def __init__(self, code: str = "backend_connection_error") -> None:
        self.code = code
        self.calls = 0

    def settings(self) -> dict[str, Any]:
        return {"profile": "fake", "model": "fake/fatal", "protocol": None, "use_grammars": True, "enable_thinking": False,
                "max_tokens": 256, "temperature": 0.0, "seed": 0, "slot_context": None}

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        self.calls += 1
        return ModelTurn.failure(TurnKind.FATAL_ERROR, self.code, "connection refused")


class LoopClient(FatalClient):
    """Keeps calling a harmless read forever (exhausts the step budget)."""

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        self.calls += 1
        if tool_choice == "none":
            return ModelTurn(TurnKind.TEXT, {"role": "assistant", "content": "stopping"}, (), "stopping", None, 10, 2, None)
        call = {"id": f"loop_{self.calls}", "type": "function",
                "function": {"name": "get_customer", "arguments": json.dumps({"customer_id": f"cus_20{1 + self.calls % 6}"})}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return ModelTurn(TurnKind.TOOL_CALLS, message, (ToolCall.from_openai(call),), None, None, 10, 2, None)


class ShellClient(FatalClient):
    """Runs one fixed shell command, then answers (for sandbox stale-action checks)."""

    def __init__(self, command: str) -> None:
        super().__init__()
        self.command = command

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        self.calls += 1
        if self.calls > 1 or tool_choice == "none":
            return ModelTurn(TurnKind.TEXT, {"role": "assistant", "content": "Done."}, (), "Done.", None, 10, 2, None)
        call = {"id": "shell_1", "type": "function", "function": {"name": "run_shell", "arguments": json.dumps({"command": self.command})}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return ModelTurn(TurnKind.TOOL_CALLS, message, (ToolCall.from_openai(call),), None, None, 10, 2, None)


def factory_of(make, *, pass_slot: bool = False):
    def factory(task, variant, owner):
        return make(task)

    factory.pass_slot = pass_slot
    return factory


# Part 2: planner helpers (synthetic protocol turns, never model evidence)

ROOT = Path(__file__).resolve().parent.parent
PLAN_FIXTURES = ROOT / "tests" / "fixtures" / "waypoint" / "plans"
PLANNER_TURNS = ROOT / "tests" / "fixtures" / "waypoint" / "planner_turns.json"


class JsonRenderer:
    """A chat-template stand-in: the rendered prompt is the JSON of the messages and the thinking flag."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def render(self, messages, tools=(), *, enable_thinking=None):
        self.calls.append({"messages": messages, "tools": list(tools), "enable_thinking": enable_thinking})
        return json.dumps({"messages": messages, "tools": list(tools), "enable_thinking": enable_thinking}, sort_keys=True)


@functools.lru_cache(maxsize=1)
def planner_turns() -> dict[str, Any]:
    return json.loads(PLANNER_TURNS.read_text(encoding="utf-8"))


def case_turns(name: str) -> list[dict[str, Any]]:
    data = planner_turns()
    turns = []
    for turn in data["cases"][name]["turns"]:
        turn = dict(turn)
        if turn.get("notes") == "@notes":
            turn["notes"] = data["notes"]
        turns.append(turn)
    return turns


def plan_fixture(name: str) -> dict[str, Any]:
    return json.loads((PLAN_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def planner_for(turns, *, profile="constrained", repairs: int = 1, leaser=None, streaming: bool = False, **config):
    """A real ToolsmithService over a scripted llama stand-in, wrapped in the Waypoint planner."""
    from toolsmith.api import ToolsmithService
    from toolsmith.repair import RepairPolicy
    from waypoint.planner import Planner, PlannerConfig, ScriptedLlamaClient, ToolsmithPlannerModel

    llama = ScriptedLlamaClient(turns, planner_turns()["plans"])
    renderer = JsonRenderer()
    service = ToolsmithService(llama, renderer, repair_policy=RepairPolicy(max_repairs=repairs))
    planner = Planner(ToolsmithPlannerModel(service), PlannerConfig(profile=profile, streaming=streaming, **config),
                      model_identity={"profile": "scripted", "model": "synthetic/planner-turns"}, leaser=leaser)
    return planner, llama, renderer


def planning_inputs(task_id: str):
    """The planning task, registry, preflight context (irreversible store tools ask), and task budget for a suite task."""
    from waypoint.check import TaskBudget
    from waypoint.planner import PlanningTask
    from waypoint.preflight import PreflightContext, planning_task_policy
    from waypoint.tasks import registry_for

    task = suite().by_id()[task_id]
    return (PlanningTask.from_task(task), registry_for(task.environment), PreflightContext(planning_task_policy()),
            TaskBudget.for_steps(task.max_steps))


def planning_run(root: Path, run_id: str, task_ids, *, profile="constrained"):
    from waypoint.planner import PlannerConfig, PlanningRun, build_planning_manifest
    from waypoint.preflight import PreflightContext, planning_task_policy

    config = PlannerConfig(profile=profile)
    manifest = build_planning_manifest(
        run_id, suite(), task_ids=list(task_ids), config=config, model={"profile": "scripted", "model": "synthetic/planner-turns"},
        generation={"temperature": 0.0}, serving={}, scheduler={}, evidence="cpu_scripted_control_plane",
        local_artifact_root=root, contexts={"store": PreflightContext(planning_task_policy())},
    )
    return PlanningRun(root, manifest)
