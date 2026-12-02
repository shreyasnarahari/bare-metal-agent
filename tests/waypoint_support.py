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


# Part 3: execution helpers (synthetic plans, scripted subtask turns, and solver answers; never model evidence)

EXECUTION_CASES = ROOT / "tests" / "fixtures" / "waypoint" / "execution" / "cases.json"


@functools.lru_cache(maxsize=1)
def _execution_cases() -> dict[str, Any]:
    return json.loads(EXECUTION_CASES.read_text(encoding="utf-8"))["cases"]


def execution_case(name: str) -> dict[str, Any]:
    import copy

    return copy.deepcopy(_execution_cases()[name])


def scripted_services(names, *, answers=None, plan_turns=None, streaming_chunks: int | None = None, calls=None,
                      cases=None, judge_turns=None, repair_turns=None):
    """A ``service_factory`` for plan modes: each unit's planner gets its case's plan, its finalizer the case's answer.

    ``answers`` overrides a case's answer turn; ``plan_turns`` overrides a case's planner turns; ``calls`` collects
    every scripted llama call (grammar presence and id_slot) when given. Part 4: ``cases`` supplies case dicts directly
    (repair fixtures); ``judge_turns``/``repair_turns`` (or a case's ``judge``/``repairs``) script the judge and the
    repair calls (decompose, patch, replan) in order, one shared queue per unit.
    """
    from toolsmith.api import ToolsmithService
    from toolsmith.repair import RepairPolicy
    from waypoint.planner import ScriptedLlamaClient

    cases = dict(cases) if cases is not None else {name: execution_case(name) for name in names}
    by_task = {case["task_id"]: name for name, case in cases.items()}
    plans = {name: case["plan"] for name, case in cases.items() if case.get("plan") is not None}
    queues: dict[tuple[str, str], list] = {}

    def queue(name, kind, default):
        key = (name, kind)
        if key not in queues:
            queues[key] = [turn if isinstance(turn, dict) and set(turn) <= {"error", "truncated"} else
                           {"content": turn if isinstance(turn, str) else json.dumps(turn)} for turn in default]
        return queues[key]

    def factory(unit, owner):
        name = by_task[unit.task.task_id]
        if owner.endswith("/solver"):
            answer = (answers or {}).get(name, cases[name]["answer"])
            turns = [{"content": answer if isinstance(answer, str) else json.dumps(answer)}]
        elif owner.endswith("/judge"):
            turns = queue(name, "judge", (judge_turns or {}).get(name, cases[name].get("judge", [])))
        elif owner.endswith("/repair"):
            turns = queue(name, "repair", (repair_turns or {}).get(name, cases[name].get("repairs", [])))
        else:
            turns = list((plan_turns or {}).get(name, [{"plan": name}]))
        llama = ScriptedLlamaClient([], plans)
        llama.turns = turns  # a shared queue for judge/repair turns (each call pops the next one)
        if calls is not None:
            calls.append((unit.task.task_id, owner, llama.calls))
        return ToolsmithService(llama, JsonRenderer(), repair_policy=RepairPolicy(max_repairs=1))

    return factory


def run_mode(root: Path, mode: str, names, *, approvals=(), streaming=False, run_id=None, runtime=None,
             subtask_factory=None, answers=None, plan_turns=None, calls=None, max_parallel=4, context_factory=None,
             node_context=False):
    """Run ``names`` (golden cases, one per task) through ``run_plan_mode`` on CPU fakes. Returns the run."""
    from waypoint.execution import scripted_subtask_factory
    from waypoint.modes import build_plan_run_manifest, mode_config, run_plan_mode

    cases = {name: execution_case(name) for name in names}
    config = mode_config(mode, streaming=streaming, max_parallel=max_parallel, node_context=node_context)
    manifest = build_plan_run_manifest(
        run_id or f"wp3-{mode}", suite(), config=config, task_ids=[case["task_id"] for case in cases.values()],
        model={"profile": "scripted", "model": "synthetic/execution-cases"}, generation={"temperature": 0.0},
        serving={}, scheduler=runtime.plan.as_dict() if runtime is not None else {}, evidence="cpu_scripted_control_plane",
        local_artifact_root=root, approvals=approvals,
    )
    scripts = {case["task_id"]: case.get("subtasks", {}) for case in cases.values()}
    return run_plan_mode(suite(), manifest, run_dir=root / "run", runtime=runtime,
                         service_factory=scripted_services(names, answers=answers, plan_turns=plan_turns, calls=calls),
                         subtask_client_factory=subtask_factory or scripted_subtask_factory(scripts),
                         context_factory=context_factory)


def run_records(run) -> list[dict[str, Any]]:
    from waypoint.journal import read_run_journal

    return read_run_journal(run.run_dir / "run.jsonl")


def thread_runtime(slots: int = 2, *, workers: int = 4, node_workers: int | None = None):
    from concurrent.futures import ThreadPoolExecutor

    from tidemark.scheduler import SchedulerPlan
    from waypoint.runtime import WaypointRuntime

    return WaypointRuntime(SchedulerPlan(agent_slots=slots, cpu_workers=1, io_threads=1, episode_workers=workers),
                           cpu_executor=lambda: ThreadPoolExecutor(1), node_workers=node_workers)


# Part 4: repair fixtures (synthetic plans, scripted subtask turns, judge answers, repair replies, seeded faults)

REPAIR_CASES = ROOT / "tests" / "fixtures" / "waypoint" / "repair" / "cases.json"
MONITOR_CASES = ROOT / "tests" / "fixtures" / "waypoint" / "monitor" / "cases.json"


@functools.lru_cache(maxsize=1)
def _repair_cases() -> dict[str, Any]:
    return json.loads(REPAIR_CASES.read_text(encoding="utf-8"))["cases"]


def repair_case(name: str) -> dict[str, Any]:
    import copy

    return copy.deepcopy(_repair_cases()[name])


def monitor_cases() -> dict[str, Any]:
    return json.loads(MONITOR_CASES.read_text(encoding="utf-8"))


def attempt_subtask_factory(scripts):
    """Scripted subtask clients where an entry may be a list: the n-th run of that instance gets the n-th script."""
    from waypoint.execution import ScriptedNodeAgent

    counters: dict[tuple[str, str], int] = {}

    def factory(task, node, instance, owner):
        table = scripts[task.task_id]
        entry = table.get(instance.instance_id) if instance.instance_id in table else table[node.id]
        if isinstance(entry, list):
            key = (task.task_id, instance.instance_id)
            count = counters.get(key, 0)
            counters[key] = count + 1
            entry = entry[min(count, len(entry) - 1)]
        return ScriptedNodeAgent({instance.instance_id: entry}, node.id, instance)

    factory.pass_slot = False  # type: ignore[attr-defined]
    return factory


def run_repair(root: Path, mode: str, names, *, run_id=None, approvals=None, repair=None, monitor=None, adapt=None,
               dag_answers: bool = False, runtime=None, max_parallel: int = 4, plan_turns=None, cases=None):
    """Run repair fixture ``names`` through ``run_plan_mode`` in ``mode`` (any plan mode) on CPU fakes.

    ``cases`` maps extra names to case dicts (for example a part 3 execution case) used instead of the fixture file."""
    from waypoint.modes import build_plan_run_manifest, mode_config, run_plan_mode

    cases = {name: (dict(cases)[name] if cases and name in cases else repair_case(name)) for name in names}
    faults = [{"task_id": case["task_id"], **item} for case in cases.values() for item in case.get("faults", [])]
    extra = {"repair": repair, "monitor": monitor, "adapt": adapt, "faults": faults} if mode in ("waypoint", "adapt") else {}
    config = mode_config(mode, max_parallel=max_parallel, **extra)
    if approvals is None:
        approvals = [item for case in cases.values() for item in case.get("approvals", [])]
    manifest = build_plan_run_manifest(
        run_id or f"wp4-{mode}", suite(), config=config, task_ids=[case["task_id"] for case in cases.values()],
        model={"profile": "scripted", "model": "synthetic/repair-cases"}, generation={"temperature": 0.0},
        serving={}, scheduler=runtime.plan.as_dict() if runtime is not None else {}, evidence="cpu_scripted_control_plane",
        local_artifact_root=root, approvals=approvals,
    )
    answers = {name: case["dag_answer"] for name, case in cases.items() if dag_answers and "dag_answer" in case}
    scripts = {case["task_id"]: case.get("subtasks", {}) for case in cases.values()}
    return run_plan_mode(suite(), manifest, run_dir=root / "run", runtime=runtime,
                         service_factory=scripted_services(names, cases=cases, answers=answers, plan_turns=plan_turns),
                         subtask_client_factory=attempt_subtask_factory(scripts))


# Part 5: the six-mode matrix on CPU fakes (scripted ReAct client, scripted planners, scripted subtask turns)

MATRIX_TASK = "wp_lin_status_01"
MATRIX_MODEL = {"profile": "scripted", "model": "synthetic/six-mode-matrix"}
MATRIX_CASES = {"react": None, "plan_solve": "status_read", "rewoo": "status_read", "dag": "status_read",
                "waypoint": "status_read", "adapt": "adapt_direct"}


def matrix_mode_manifests(root: Path, *, task_ids=(MATRIX_TASK,), repeats: int = 1, evidence: str = "cpu_scripted_control_plane"):
    """One run manifest per mode over the same tasks, model, and repeats (react: every variant; plan modes: clean)."""
    from waypoint.modes import build_plan_run_manifest, mode_config

    manifests = {"react": build_run_manifest("m5-react", suite(), task_ids=list(task_ids), repeats=repeats,
                                             model=MATRIX_MODEL, generation=GENERATION, serving={}, scheduler={},
                                             evidence=evidence, local_artifact_root=str(root / "react"))}
    for mode in ("plan_solve", "rewoo", "dag", "adapt", "waypoint"):
        manifests[mode] = build_plan_run_manifest(
            f"m5-{mode}", suite(), config=mode_config(mode), task_ids=list(task_ids), model=MATRIX_MODEL,
            generation={"temperature": 0.0}, serving={}, scheduler={}, evidence=evidence, local_artifact_root=root / mode,
            repeats=repeats)
    return manifests


def matrix_run_mode(root: Path, manifests, *, invocations=None):
    """``run_mode(mode, unit_ids)`` for ``run_matrix``: each mode's own runner with ``only=`` on CPU fakes."""
    from waypoint.eval.react import run_react_baseline, scripted_client_factory
    from waypoint.modes import run_plan_mode

    def run(mode, unit_ids):
        if invocations is not None:
            invocations.append((mode, list(unit_ids)))
        if mode == "react":
            return run_react_baseline(suite(), manifests["react"], run_dir=root / "react",
                                      client_factory=scripted_client_factory(), only=unit_ids)
        name = MATRIX_CASES[mode]
        case = repair_case(name) if mode == "adapt" else execution_case(name)
        return run_plan_mode(suite(), manifests[mode], run_dir=root / mode,
                             service_factory=scripted_services([name], cases={name: case}),
                             subtask_client_factory=attempt_subtask_factory({case["task_id"]: case.get("subtasks", {})}),
                             only=unit_ids)

    return run


TIMING = {"initial_cache_state": "cold", "gpu": "cpu", "shape": "wide", "concurrency": 1, "affinity": "pinned",
          "generation_path": "non_streaming", "phase_segment": 0}


def six_mode_matrix(root: Path, *, run_id: str = "m5-matrix", policy: str = "pinned", block_size: int = 2,
                    evidence: str = "cpu_scripted_control_plane"):
    """Manifests, the matrix manifest, and a mirror into ``root/drive`` for one task through all six modes."""
    from waypoint.eval.datasets import own_manifest
    from waypoint.eval.live import mirror_run
    from waypoint.eval.runner import build_matrix_manifest

    manifests = matrix_mode_manifests(root, evidence=evidence)
    dataset = own_manifest(suite(), task_ids=[MATRIX_TASK])
    matrix = build_matrix_manifest(run_id, suite=suite(), dataset=dataset, mode_manifests=manifests,
                                   frozen_config_hash="f" * 64, context={"per_slot_context": 16384, "slots": 1},
                                   timing=TIMING, policy=policy, block_size=block_size, seed=0)

    def mirror(mode):
        return mirror_run(root / mode, root / "drive" / mode)

    return manifests, dataset, matrix, mirror
