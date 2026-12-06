"""The resumable scored clean baseline over six modes, its broker factories, and the part 2 CPU runner gate.

**Mode manifests.** ``build_mode_manifests`` declares one Waypoint run manifest
per mode over the same tasks, model, generation, serving, scheduler, evidence,
and ``repeats = K`` (Plumbline trial *k* is Waypoint repeat *k*): ``react``
through ``build_run_manifest`` (clean variant only) and each plan mode through
``build_plan_run_manifest`` with its mode configuration.

**Brokers.** ``live_broker_factory`` returns ``broker_for(spec)``: the existing
``SteadyhandClient`` (ReAct and plan-mode subtasks) on the shared llama-server
with the episode's trial seed, and the Toolsmith ``worker_service`` for plan-mode
planners/solvers, all slot-leased by the phase's runtime. ``scripted_broker_factory``
is the CPU stand-in: the scripted ReAct client and scripted plan services built
from the committed Waypoint fixtures (control-plane evidence only).

**Clean baseline.** ``run_clean_baseline`` refuses any plan other than the
frozen one (``ScoredShapeGuard``) and any experiment that does not pin the
frozen hash, opens the experiment/grid/queue exactly, runs every pending
episode on the frozen episode workers with local-first checkpoints and
asynchronous verified Drive copies, drains and verifies at the phase boundary,
replays the queue model-free, and returns ``baseline_summary``: raw counts per
mode and status (correct = state-oracle passed; denominators exclude
unsupported, ineligible, did-not-fit, exhausted-infrastructure, and
unknown-effects cells, which stay listed with reasons), attempts, whole-phase
wall time, correct episodes per minute with the raw correct count, utilization
over model-ready and CPU-ready windows with the 95%/85% figures as tuning
targets only, the mirror, and the replay. No estimator or rate claim is made
here (part 3).

**Runner gate.** ``run_runner_gate`` is the notebook's CPU gate: grid order and
balance, six adapter paths, queue claims and transactions, every crash
boundary, bounded retries, unknown effects, fresh state, replay and tamper
detection, secret redaction, and Drive restore, on scripted fakes only.
"""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from waypoint.types import Mode

from ..adapters import ModelBroker
from ..grid import PLUMBLINE_MODES, EpisodeSpec, RunConfig
from ..runner import (
    CRASH_POINTS,
    DEFAULT_MAX_ATTEMPTS,
    EXHAUSTED,
    UNKNOWN_EFFECTS,
    Checkpointer,
    EpisodeRunner,
    SimulatedCrash,
    prepare_run,
)

BASELINE_VERSION = 1
AGENT_STATUSES = ("passed", "failed", "setup_failure")
EXCLUDED_STATUSES = ("unsupported", "ineligible", "did_not_fit", EXHAUSTED, UNKNOWN_EFFECTS)
SEED_RULE = "plumbline_trial_seed (react and subtask clients); planner/solver seeds come from each mode configuration"
GATE_EVIDENCE = "cpu_scripted_control_plane_not_a_model_result"
GATE_TASK = "wp_lin_status_01"
GATE_SANDBOX_TASK = "wp_lin_sandbox_count_01"
SCRIPTED_MODEL = {"profile": "scripted", "model": "synthetic/plumbline-runner-gate"}


# Mode manifests


def build_mode_manifests(suite: Any, *, run_id: str, task_ids: Sequence[str], repeats: int, model: Mapping[str, Any],
                         generation: Mapping[str, Any], serving: Mapping[str, Any], scheduler: Mapping[str, Any],
                         evidence: str, local_root: str | Path, modes: Sequence[str] = PLUMBLINE_MODES,
                         llama_cpp: Mapping[str, Any] | None = None, backend: Any = None,
                         drive_record_root: str | None = None, max_tokens: int = 512,
                         mode_configs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One Waypoint run manifest per mode over the same tasks, model, and repeats (module docstring)."""
    from waypoint.eval.react import build_run_manifest
    from waypoint.modes import build_plan_run_manifest, mode_config

    local_root = Path(local_root)
    manifests: dict[str, Any] = {}
    for mode in modes:
        if Mode(mode) is Mode.REACT:
            manifests[mode] = build_run_manifest(
                f"{run_id}-react", suite.source, task_ids=list(task_ids), variants=("clean",), repeats=repeats,
                model=model, generation=generation, serving=serving, scheduler=scheduler, evidence=evidence,
                local_artifact_root=local_root / "react", llama_cpp=llama_cpp, backend=backend,
                drive_record_root=drive_record_root, max_tokens=max_tokens)
        else:
            config = (mode_configs or {}).get(mode) or mode_config(mode)
            manifests[mode] = build_plan_run_manifest(
                f"{run_id}-{mode}", suite.source, config=config, task_ids=list(task_ids), model=model,
                generation=generation, serving=serving, scheduler=scheduler, evidence=evidence,
                local_artifact_root=local_root / mode, llama_cpp=llama_cpp, drive_record_root=drive_record_root,
                max_tokens=max_tokens, repeats=repeats)
    return manifests


def live_mode_configs(model: str, *, max_parallel: int = 4, node_context: bool = False) -> dict[str, Any]:
    """Every plan mode with the pinned planner model; ``waypoint`` and ``adapt`` add the pinned judge and their repair
    controls (the same configurations Waypoint's scored matrix uses)."""
    from waypoint.judge import JudgeConfig
    from waypoint.modes import mode_config
    from waypoint.monitor import MonitorConfig
    from waypoint.planner import PlannerConfig
    from waypoint.repair import RepairConfig

    planner = PlannerConfig(model=model)
    monitor = MonitorConfig(judge=JudgeConfig(model=model))
    configs = {}
    for mode in PLUMBLINE_MODES[1:]:
        extra: dict[str, Any] = {}
        if mode in ("waypoint", "adapt"):
            extra = {"monitor": monitor,
                     "repair": RepairConfig(rungs=("R0", "R1", "R2", "R5")) if mode == "adapt" else RepairConfig()}
        configs[mode] = mode_config(mode, planner=planner, max_parallel=max_parallel, node_context=node_context, **extra)
    return configs


# Brokers


def live_broker_factory(llama_client: Any, renderer: Any, profile: Any, *, runtime: Any, capacity: Any = None,
                        secrets: Sequence[str] = (), max_tokens: int = 512, slot_context: int | None = None,
                        generation_path: str = "non_streaming") -> Callable[[EpisodeSpec], ModelBroker]:
    """``broker_for(spec)`` on the shared llama-server; every call is slot-leased by ``runtime`` (module docstring)."""

    def broker_for(spec: EpisodeSpec) -> ModelBroker:
        from steadyhand.client import SteadyhandClient, worker_service
        from waypoint.eval.react import live_client_factory

        react = live_client_factory(llama_client, renderer, profile, max_tokens=max_tokens, seed=spec.seed,
                                    slot_context=slot_context, generation_path=generation_path)

        def service(unit: Any, owner: str) -> Any:
            return worker_service(llama_client, renderer, profile, generation_path=generation_path)

        def subtask(task: Any, node: Any, instance: Any, owner: str) -> Any:
            return SteadyhandClient(worker_service(llama_client, renderer, profile, generation_path=generation_path),
                                    max_tokens=max_tokens, seed=spec.seed, slot_context=slot_context)

        subtask.pass_slot = True  # type: ignore[attr-defined]
        return ModelBroker(react_client_factory=react, plan_service_factory=service, subtask_client_factory=subtask,
                           runtime=getattr(runtime, "waypoint", runtime), capacity=capacity, secrets=tuple(secrets),
                           max_tokens=max_tokens)

    return broker_for


class _JsonRenderer:
    """A chat-template stand-in for scripted plan services: the rendered prompt is the JSON of the messages."""

    def render(self, messages: Any, tools: Sequence[Any] = (), *, enable_thinking: Any = None) -> str:
        return json.dumps({"messages": messages, "tools": list(tools), "enable_thinking": enable_thinking}, sort_keys=True)


def _scripted_service(case: Mapping[str, Any]) -> Callable[[Any, str], Any]:
    from toolsmith.api import ToolsmithService
    from toolsmith.repair import RepairPolicy
    from waypoint.planner import ScriptedLlamaClient

    def factory(unit: Any, owner: str) -> Any:
        llama = ScriptedLlamaClient([], {"case": case["plan"]} if case.get("plan") is not None else {})
        llama.turns = [{"content": json.dumps(case["answer"])}] if owner.endswith("/solver") else [{"plan": "case"}]
        return ToolsmithService(llama, _JsonRenderer(), repair_policy=RepairPolicy(max_repairs=1))

    return factory


def scripted_cases(project_dir: str | Path) -> dict[str, Mapping[str, Any]]:
    """The committed Waypoint scripted cases for the gate task: ``status_read`` and ``adapt_direct``."""
    fixtures = Path(project_dir) / "tests" / "fixtures" / "waypoint"
    execution = json.loads((fixtures / "execution" / "cases.json").read_text(encoding="utf-8"))["cases"]
    repair = json.loads((fixtures / "repair" / "cases.json").read_text(encoding="utf-8"))["cases"]
    return {mode: (repair["adapt_direct"] if mode == "adapt" else execution["status_read"])
            for mode in PLUMBLINE_MODES if mode != "react"}


REPAIR_PREFIX = "The previous model response was invalid."


class EchoRenderer:
    """A chat-template stand-in for the raw CPU path: the rendered prompt is the JSON of the messages and tools."""

    def render(self, messages: Any, tools: Sequence[Any] = (), *, enable_thinking: Any = None) -> str:
        return json.dumps({"messages": messages, "tools": list(tools)}, sort_keys=True, ensure_ascii=False)


class RawReferenceLlama:
    """A CPU stand-in for llama-server that answers in native Qwen3 text: the existing ``ScriptedTaskModel`` decides
    each turn (following the task's reference) and its calls are rendered as ``<tool_call>{json}</tool_call>`` blocks,
    so the real ``ToolsmithService`` parser, validator, and repair see raw text. A Toolsmith repair request or a loop
    parse-error observation gets the previous raw text again (the scripted model never saw the failed turn). Never
    model evidence: it exists to run raw-model condition faults through real parsing on CPU."""

    def __init__(self, task: Any) -> None:
        from steadyhand.eval.suite import ScriptedTaskModel

        self.scripted = ScriptedTaskModel(task.steadyhand_task())
        self.last: str | None = None
        self.calls = 0

    def _text(self, prompt: str) -> str:
        payload = json.loads(prompt)
        messages = payload["messages"]
        last = messages[-1] if messages else {}
        content = last.get("content") if isinstance(last.get("content"), str) else ""
        if self.last is not None and last.get("role") == "user" and \
                (content.startswith(REPAIR_PREFIX) or '"error_type": "parse_error"' in content):
            return self.last
        turn = self.scripted.complete(messages, payload.get("tools") or [])
        if turn.tool_calls:
            text = "".join("<tool_call>" + json.dumps({"name": call.name, "arguments": json.loads(call.arguments)},
                                                      ensure_ascii=False) + "</tool_call>" for call in turn.tool_calls)
        else:
            text = turn.content or ""
        self.last = text
        return text

    def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
        self.calls += 1
        text = self._text(prompt)
        return {"content": text, "tokens_evaluated": 60, "tokens_predicted": max(1, len(text) // 4), "stop": True}

    def stream_complete(self, prompt: str, **settings: Any) -> Any:
        response = self.complete(prompt, **settings)
        yield {"content": response["content"], "stop": False}
        yield {"content": "", "stop": True, "tokens_evaluated": response["tokens_evaluated"],
               "tokens_predicted": response["tokens_predicted"]}


def raw_reference_factory(*, max_tokens: int = 256) -> Callable[..., Any]:
    """ReAct clients on the raw CPU path: a real ``SteadyhandClient`` over a real ``ToolsmithService`` whose raw
    llama.cpp client is ``RawReferenceLlama`` (control-plane evidence only)."""
    from steadyhand.client import SteadyhandClient, worker_service
    from toolsmith.protocols import QWEN3_PROFILE

    def factory(task: Any, variant: str, owner: str) -> Any:
        return SteadyhandClient(worker_service(RawReferenceLlama(task), EchoRenderer(), QWEN3_PROFILE),
                                max_tokens=max_tokens)

    factory.pass_slot = False  # type: ignore[attr-defined]
    return factory


def scripted_broker_factory(project_dir: str | Path, *, runtime: Any = None,
                            react_factory: Callable[..., Any] | None = None,
                            secrets: Sequence[str] = ()) -> Callable[[EpisodeSpec], ModelBroker]:
    """CPU stand-in brokers: the scripted ReAct client and scripted plan services (control-plane evidence only)."""
    from waypoint.eval.react import scripted_client_factory
    from waypoint.execution import scripted_subtask_factory

    cases = scripted_cases(project_dir)

    def broker_for(spec: EpisodeSpec) -> ModelBroker:
        waypoint_runtime = getattr(runtime, "waypoint", runtime)
        if spec.mode == Mode.REACT.value:
            return ModelBroker(react_client_factory=react_factory or scripted_client_factory(), runtime=waypoint_runtime,
                               secrets=tuple(secrets))
        case = cases[spec.mode]
        return ModelBroker(plan_service_factory=_scripted_service(case),
                           subtask_client_factory=scripted_subtask_factory({case["task_id"]: case.get("subtasks", {})}),
                           runtime=waypoint_runtime, secrets=tuple(secrets))

    return broker_for


# The clean baseline


def run_clean_baseline(root: str | Path, *, suite: Any, config: RunConfig, experiment: Any,
                       mode_manifests: Mapping[str, Any], broker_for: Callable[[EpisodeSpec], ModelBroker], runtime: Any,
                       plan: Any = None, frozen: Any = None, drive_dir: str | Path | None = None,
                       only: Collection[str] | None = None, backend: Any = None,
                       max_attempts: int = DEFAULT_MAX_ATTEMPTS, crash: Callable[[str, EpisodeSpec], None] | None = None,
                       secrets: Sequence[str] = (), phase: str = "scored", conditions: Any = None,
                       log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run (or resume) the scored clean baseline and return its raw summary (module docstring). ``conditions`` (part 4)
    is the ``ConditionPlan`` of a grid with non-clean conditions (``run_condition_smoke``)."""
    from ..replay import replay_queue

    if frozen is not None:
        if plan is None:
            raise ValueError("a frozen baseline needs the plan the server is running")
        frozen.require(plan)
        if (experiment.scheduler or {}).get("frozen_sha256") != frozen.sha256:
            from waypoint.eval.tuning import FrozenShapeViolation

            raise FrozenShapeViolation("the scored experiment manifest does not pin the frozen configuration hash")
    if runtime is not None and config.block_size != runtime.plan.workers:
        raise ValueError("the grid's blocks must be the frozen episode-worker count")
    opened = prepare_run(root, config, experiment, suite, frozen_sha256=frozen.sha256 if frozen is not None else None,
                         secrets=secrets, conditions=conditions)
    checkpointer = Checkpointer(opened.root, opened.queue, drive_dir=drive_dir,
                                submit=runtime.submit_io if runtime is not None else None)
    resumed = opened.added < len(opened.grid.episodes)
    started = time.monotonic()
    with EpisodeRunner(opened, suite, mode_manifests=mode_manifests, broker_for=broker_for, runtime=runtime,
                       workers=config.block_size, backend=backend, max_attempts=max_attempts, checkpointer=checkpointer,
                       crash=crash, log=log, conditions=conditions) as runner:
        if runtime is not None:
            runtime.set_phase(phase)
        try:
            report = runner.run(only=only)
        except (SimulatedCrash, KeyboardInterrupt):
            raise  # a kill: nothing is drained or cleaned up
        except BaseException:
            checkpointer.drain()  # committed episodes become durable before the error surfaces
            raise
        wall = time.monotonic() - started
        if runtime is not None:
            runtime.set_phase("drain")
        mirror = checkpointer.drain()
        committed = opened.queue.committed()
        attempts = opened.queue.attempts()
        events = len(opened.queue.events())
    replay = replay_queue(opened.root, suite)
    stats = runtime.stats() if runtime is not None else None
    utilization = runtime.utilization(phases=(phase,), warmup_s=0.0) if runtime is not None else None
    return baseline_summary(opened, committed=committed, attempts=attempts, report=report.as_dict(), replay=replay.as_dict(),
                            mirror=mirror, runtime_stats=stats, utilization=utilization, wall_s=wall, resumed=resumed,
                            frozen=frozen, events=events, drive=drive_dir is not None)


# Part 4: the live condition smoke (unscored)


def condition_smoke_specs(*, lam: float = 0.3) -> list[Any]:
    """The live smoke's four families: clean; Steadyhand tool transients and Plumbline raw-model faults at ``lam``; three
    model-facing transforms; and the reviewed paraphrases."""
    from ..conditions import condition_spec
    from ..grid import CLEAN_SPEC

    return [CLEAN_SPEC, condition_spec("fault", "tool_transient", lam=lam), condition_spec("fault", "model_mixed", lam=lam),
            condition_spec("env-perturb", "json_field_order", epsilon=1.0),
            condition_spec("env-perturb", "decoy_tool", epsilon=1.0),
            condition_spec("env-perturb", "tool_order", epsilon=1.0), condition_spec("prompt-perturb", "paraphrase")]


def run_condition_smoke(root: str | Path, *, suite: Any, config: RunConfig, experiment: Any,
                        mode_manifests: Mapping[str, Any], broker_for: Callable[[EpisodeSpec], ModelBroker], runtime: Any,
                        plan: Any = None, frozen: Any = None, drive_dir: str | Path | None = None, backend: Any = None,
                        secrets: Sequence[str] = (), crash: Callable[[str, EpisodeSpec], None] | None = None,
                        log: Callable[[str], None] = print) -> dict[str, Any]:
    """Validate every declared variant on the scripted reference (with the session's proven sandbox backend when there
    is one), then run the four-family grid on the frozen shape as an unscored phase; returns the raw summary plus the
    validation table, coverage, and deliberate-fault evidence. Robustness here is plumbing only."""
    import json as _json

    from toolsmith.evaluation.runner import atomic_write_json

    from ..conditions import ConditionPlan, validate_condition_variants
    from .audit import condition_coverage, fault_evidence

    root = Path(root)
    validation_path = root / "validation" / "validation-summary.json"
    recorded = root / "run" / "conditions" / "validation.json"
    if recorded.is_file():  # a resumed or Drive-restored run keeps the exact table it was prepared with
        table = _json.loads(recorded.read_text(encoding="utf-8")).get("validation") or {}
        validation = {"table": table, "variants": len(table), "invalid": sorted(k for k, v in table.items()
                                                                                 if v["status"] == "invalid"),
                      "untested": sorted(k for k, v in table.items() if v["status"] == "untested"),
                      "statuses": {status: sum(1 for v in table.values() if v["status"] == status)
                                   for status in sorted({v["status"] for v in table.values()})}}
    elif validation_path.is_file():
        validation = _json.loads(validation_path.read_text(encoding="utf-8"))
    else:
        validation = validate_condition_variants(suite, root / "validation", config.conditions,
                                                 backend=backend, task_ids=config.task_ids)
    conditions = ConditionPlan(suite, validation=validation["table"])
    summary = run_clean_baseline(root / "run", suite=suite, config=config, experiment=experiment,
                                 mode_manifests=mode_manifests, broker_for=broker_for, runtime=runtime, plan=plan,
                                 frozen=frozen, drive_dir=drive_dir, backend=backend, secrets=secrets, crash=crash,
                                 phase="condition_smoke", conditions=conditions, log=log)
    grid = _json.loads((root / "run" / "grid.json").read_text(encoding="utf-8"))
    from ..replay import read_record

    committed = []
    for path in sorted((root / "run" / "records").glob("pl_*.json")):
        record = read_record(path)
        committed.append({"episode_id": record.episode_id, "status": record.status, "reason_code": None})
    summary.update({"kind": "condition_smoke", "scored": False,
                    "validation": {key: validation[key] for key in ("variants", "statuses", "invalid", "untested")},
                    "coverage": condition_coverage(grid, committed), "faults": fault_evidence(root / "run"),
                    "interpretation": "unscored condition plumbing: inspect raw journals, traces, and replay; no headline "
                                      "robustness ratio (part 5's powered matrix)"})
    atomic_write_json(root / "condition-smoke-summary.json", _json.loads(_json.dumps(summary, default=str)))
    return summary


def baseline_summary(opened: Any, *, committed: Sequence[Mapping[str, Any]], attempts: Sequence[Mapping[str, Any]],
                     report: Mapping[str, Any], replay: Mapping[str, Any], mirror: Mapping[str, Any],
                     runtime_stats: Mapping[str, Any] | None, utilization: Mapping[str, Any] | None, wall_s: float,
                     resumed: bool, frozen: Any, events: int, drive: bool) -> dict[str, Any]:
    """The raw record summary of a clean baseline (module docstring). Counts only; no estimator or rate claim."""
    from tidemark.eval.live import utilization_gate

    grid, experiment = opened.grid, opened.experiment
    declared = Counter(spec.mode for spec in grid.episodes)
    per_mode: dict[str, dict[str, Any]] = {}
    listed: dict[str, list[dict[str, Any]]] = {status: [] for status in EXCLUDED_STATUSES}
    for row in committed:
        mode = row["mode"]
        entry = per_mode.setdefault(mode, {"declared": declared[mode], "committed": 0, "statuses": {}})
        entry["committed"] += 1
        entry["statuses"][row["status"]] = entry["statuses"].get(row["status"], 0) + 1
        if row["status"] in listed:
            listed[row["status"]].append({"episode_id": row["episode_id"], "task_id": row["task_id"], "mode": mode,
                                          "trial": row["trial"], "reason_code": row["reason_code"]})
    for mode, entry in per_mode.items():
        entry["raw_correct"] = entry["statuses"].get("passed", 0)
        entry["agent_denominator"] = sum(entry["statuses"].get(status, 0) for status in AGENT_STATUSES)
    statuses = Counter(row["status"] for row in committed)
    correct = statuses.get("passed", 0) if replay.get("ok") else 0
    segment_correct = sum(1 for item in report.get("committed", []) if item.get("status") == "passed")
    attempt_states = Counter(item["state"] for item in attempts)
    retried = [item for item in attempts if item["state"] == "failed"]
    abandoned = [item for item in attempts if item["state"] == "abandoned"]
    finished = report.get("finished", False) and len(committed) == len(grid.episodes)
    gate = utilization_gate(utilization) if utilization else {"passed": None, "reason": "no utilization samples"}
    passed = bool(replay.get("ok")) and finished and (bool(mirror.get("durable")) if drive else bool(mirror.get("local")))
    return {
        "version": BASELINE_VERSION, "status": "complete" if passed else "failed", "passed": passed,
        "evidence_class": experiment.evidence_class, "run_id": experiment.run_id,
        "experiment_sha256": experiment.sha256, "grid_sha256": grid.sha256,
        "frozen_sha256": frozen.sha256 if frozen is not None else None,
        "policy": (frozen.policy if frozen is not None else (experiment.scheduler or {}).get("affinity")),
        "serving": dict(experiment.serving), "scope": dict(grid.scope),
        "episodes": {"declared": len(grid.episodes), "committed": len(committed),
                     "pending": len(grid.episodes) - len(committed)},
        "statuses": dict(sorted(statuses.items())), "per_mode": dict(sorted(per_mode.items())),
        "listed": {"ineligible_declared": list(grid.listed.get("ineligible", [])),
                   "omitted_tasks": len(grid.listed.get("omitted_tasks", [])),
                   "omitted_modes": list(grid.listed.get("omitted_modes", [])), **listed},
        "attempts": {"total": len(attempts), "states": dict(sorted(attempt_states.items())),
                     "infrastructure_retried": len(retried), "abandoned_after_process_loss": len(abandoned)},
        "throughput": {"raw_correct": correct, "whole_phase_wall_s": round(wall_s, 3),
                       "segment_correct": segment_correct,
                       "segment_correct_per_minute": segment_correct / (wall_s / 60) if wall_s > 0 else None,
                       "resumed": resumed, "note": "segment rates cover only episodes committed in this invocation"},
        "utilization": dict(utilization) if utilization else None, "utilization_targets": gate,
        "targets_are_tuning_targets": {"model_ready_slot_occupancy_median": 0.95, "allocated_cpu_utilization": 0.85},
        "runtime": dict(runtime_stats) if runtime_stats else None, "events": events, "replay": dict(replay),
        "mirror": dict(mirror), "run": dict(report),
        "interpretation": "raw records only: inspect the queue, journals, oracle evidence, and replay before any rate",
    }


# The CPU runner gate


class _FailingClient:
    """A scripted client whose every call fails like a lost server (Waypoint records an infrastructure ending)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def complete(self, messages: Any, tools: Any, **options: Any) -> Any:
        from steadyhand.types import ModelTurn, TurnKind

        return ModelTurn.failure(TurnKind.FATAL_ERROR, "backend_connection_error", "simulated server loss")


def _flaky_react(calls: Counter, *, raise_first: Mapping[str, int], fail_turns: Mapping[str, int],
                 secret: str) -> Callable[..., Any]:
    """Scripted ReAct clients: the first ``raise_first[task]`` attempts raise a connection fault (mentioning a fake
    secret), the first ``fail_turns[task]`` attempts get a client whose turns fail like a lost server."""
    from steadyhand.eval.suite import ScriptedTaskModel

    from ..runner import InfrastructureFault

    def factory(task: Any, variant: str, owner: str) -> Any:
        calls[task.task_id] += 1
        if calls[task.task_id] <= raise_first.get(task.task_id, 0):
            raise InfrastructureFault(f"connection refused by http://127.0.0.1:8099/?key={secret}")
        client = ScriptedTaskModel(task.steadyhand_task(), behavior="follow_hints")
        return _FailingClient(client) if calls[task.task_id] <= fail_turns.get(task.task_id, 0) else client

    factory.pass_slot = False  # type: ignore[attr-defined]
    return factory


def _counting_react(calls: Counter) -> Callable[..., Any]:
    from waypoint.eval.react import scripted_client_factory

    inner = scripted_client_factory()

    def factory(task: Any, variant: str, owner: str) -> Any:
        calls[task.task_id] += 1
        return inner(task, variant, owner)

    factory.pass_slot = False  # type: ignore[attr-defined]
    return factory


def gate_experiment(config: RunConfig, suite: Any) -> Any:
    """The CPU gate's experiment manifest (scripted model, CPU control evidence, a fixed code identity)."""
    from ..grid import build_experiment

    return build_experiment(config, suite, model=SCRIPTED_MODEL, generation={"agent": {"temperature": 0.0},
                                                                            "seed_rule": SEED_RULE},
                            evidence_class="cpu_control", code={"identity": "plumbline-runner-gate"},
                            local_root_slug="runner-gate")


def gate_manifests(suite: Any, root: Path, config: RunConfig) -> dict[str, Any]:
    return build_mode_manifests(suite, run_id=config.run_id, task_ids=config.task_ids, repeats=config.trials.trials,
                                model=SCRIPTED_MODEL, generation={"temperature": 0.0, "seed_rule": SEED_RULE},
                                serving={}, scheduler={}, evidence="cpu_scripted_control_plane", local_root=root / "wp",
                                modes=config.modes)


def _single(root: Path, suite: Any, run_id: str) -> tuple[RunConfig, Any, dict[str, Any]]:
    from ..grid import TrialSpec

    config = RunConfig(run_id, (GATE_TASK,), TrialSpec(1), block_size=1, modes=("react",))
    return config, gate_experiment(config, suite), gate_manifests(suite, root, config)


def gate_run(root: Path, suite: Any, config: RunConfig, experiment: Any, manifests: Mapping[str, Any],
             broker_for: Callable[[EpisodeSpec], ModelBroker], *, drive_dir: Path | None = None,
             secrets: Sequence[str] = (), **options: Any) -> dict[str, Any]:
    """Open ``root/exp`` exactly, run it with a local (and optional Drive) checkpointer, drain, and read the queue."""
    opened = prepare_run(root / "exp", config, experiment, suite, secrets=secrets)
    checkpointer = Checkpointer(opened.root, opened.queue, drive_dir=drive_dir)
    with EpisodeRunner(opened, suite, mode_manifests=manifests, broker_for=broker_for, checkpointer=checkpointer,
                       **options) as runner:
        report = runner.run()
        drained = checkpointer.drain()
        return {"report": report, "committed": opened.queue.committed(), "attempts": opened.queue.attempts(),
                "events": opened.queue.events(), "drained": drained, "opened": opened}


def _crash_at(point: str) -> Callable[[str, EpisodeSpec], None]:
    fired: list[str] = []

    def crash(name: str, spec: EpisodeSpec) -> None:
        if name == point and not fired:
            fired.append(name)
            raise SimulatedCrash(point)

    return crash


def _refused(make: Callable[[], Any]) -> bool:
    from ..grid import ConditionNotExecutable

    try:
        make()
    except (ValueError, ConditionNotExecutable):
        return True
    return False


def run_runner_gate(work_dir: str | Path, *, project_dir: str | Path) -> dict[str, Any]:
    """The part 2 CPU runner gate (module docstring); scripted fakes only, never a model result."""
    from ..grid import ConditionSpec, TrialSpec, expand_grid, mode_balance
    from ..queue import BackupRefused, Claim, ClaimLost, QueueLocked, SQLiteQueue, verify_backup
    from ..replay import replay_queue
    from ..suite import load_suite
    from .live import RestoreRefused, restore_checkpoint

    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    suite = load_suite()
    checks: dict[str, bool] = {}
    started = time.monotonic()

    # 1. Grid order and balance (no execution).
    config = RunConfig("pl2-gate-grid", (GATE_TASK, GATE_SANDBOX_TASK), TrialSpec(2), block_size=2)
    experiment = gate_experiment(config, suite)
    grid, again = (expand_grid(config, experiment, suite) for _ in range(2))
    balance_config = RunConfig("pl2-gate-balance", tuple(task.task_id for task in suite.tasks[:6]), TrialSpec(2),
                               block_size=2)
    balance = mode_balance(expand_grid(balance_config, gate_experiment(balance_config, suite), suite))
    selected = grid.select([grid.order[3], grid.order[0]])
    checks["grid_is_deterministic_with_exact_ids_and_seeds"] = grid.as_dict() == again.as_dict() and all(
        spec.seed == spec.trial for spec in grid.episodes)
    checks["grid_modes_balanced_over_williams_blocks"] = all(counts == [1] * 6 for counts in balance["positions"].values()) \
        and all(sorted(follows.values()) == [1] * 5 for follows in balance["follows"].values())
    checks["grid_refuses_unknown_unexecutable_duplicate_and_bad_k"] = all(_refused(make) for make in (
        lambda: ConditionSpec("weather", "x"),
        lambda: RunConfig("x", (GATE_TASK,), TrialSpec(1), 1, conditions=(ConditionSpec("fault", "drop", 0.1),)),
        lambda: RunConfig("x", (GATE_TASK, GATE_TASK), TrialSpec(1), 1), lambda: TrialSpec(0)))
    checks["grid_only_selects_exact_ids_in_order"] = [spec.episode_id for spec in selected] == [grid.order[0],
                                                                                                 grid.order[3]]
    checks["grid_lists_every_ineligible_cell"] = len(grid.listed["ineligible"]) == 10 and not grid.scope["full_matrix"]

    # 2. Six adapter paths, queue transactions, fresh state, replay, tamper detection, and Drive restore.
    root = work / "six-modes"
    manifests = gate_manifests(suite, root, config)
    calls: Counter = Counter()
    run = gate_run(root, suite, config, experiment, manifests,
                   scripted_broker_factory(project_dir, react_factory=_counting_react(calls)), workers=2,
                   drive_dir=work / "drive")
    committed, events = run["committed"], run["events"]
    status_ids = {row["episode_id"] for row in committed if row["task_id"] == GATE_TASK}
    runners = {row["mode"]: json.loads((root / "exp" / "records" / f"{row['episode_id']}.json").read_text(
        encoding="utf-8"))["agent"]["runner"] for row in committed if row["task_id"] == GATE_TASK}
    initial = {event["payload"]["initial_state_sha256"] for event in events
               if event["event"] == "environment_ready" and event["payload"]["episode_id"] in status_ids}
    attempt_dirs = {_record_path(row).rsplit("/", 1)[0] for row in committed}
    checks["six_modes_reach_their_existing_runners_and_pass_the_oracle"] = set(runners) == set(PLUMBLINE_MODES) and all(
        row["status"] == "passed" for row in committed if row["task_id"] == GATE_TASK) and all(
        runner == ("waypoint.eval.react.run_react_baseline" if mode == "react" else "waypoint.modes.run_plan_mode")
        for mode, runner in runners.items())
    checks["ineligible_and_runtime_unsupported_cells_commit_unsupported"] = sorted(
        row["status"] for row in committed if row["task_id"] == GATE_SANDBOX_TASK) == ["unsupported"] * 12
    checks["fresh_state_per_attempt"] = len(initial) == 1 and len(attempt_dirs) == len(committed) == 24
    checks["one_committed_attempt_per_episode"] = len(committed) == 24 and max(Counter(
        item["episode_id"] for item in run["attempts"] if item["state"] == "committed").values()) == 1
    queue_path = root / "exp" / "queue" / "queue.sqlite"
    holder = SQLiteQueue(queue_path, experiment_sha256=experiment.sha256, grid_sha256=grid.sha256).lock()
    other = SQLiteQueue(queue_path, experiment_sha256=experiment.sha256, grid_sha256=grid.sha256)
    try:
        locked = _raises(other.lock, QueueLocked)
        forged = Claim(grid.episodes[0], 1, f"{grid.episodes[0].episode_id}-a01", "0" * 64)
        lost = _raises(lambda: holder.event(forged, "environment_ready"), ClaimLost)
    finally:
        other.close()
        holder.close()
    checks["second_runner_refused_and_forged_claims_rejected"] = locked and lost
    replay = replay_queue(root / "exp", suite)
    checks["queue_replays_every_committed_episode_without_a_model"] = replay.ok and replay.committed == 24 and \
        replay.replayed == 12 and replay.skipped == 12
    tampered = work / "tampered"
    shutil.copytree(root / "exp", tampered)
    victim = next(row for row in committed if row["status"] == "passed")
    record_path = tampered / _record_path(victim)
    value = json.loads(record_path.read_text(encoding="utf-8"))
    value["oracle"]["passed"] = False
    record_path.write_text(json.dumps(value), encoding="utf-8")
    tampered_report = replay_queue(tampered, suite)
    manifest = json.loads((tampered / "checkpoints" / "checkpoint.json").read_text(encoding="utf-8"))
    backup = tampered / manifest["queue_backup"]["relative_path"]
    backup.write_bytes(backup.read_bytes()[: backup.stat().st_size // 2])
    checks["tampered_records_and_torn_backups_are_refused"] = not tampered_report.ok and any(
        item["field"].startswith("artifacts:") for item in tampered_report.mismatches) and _raises(
        lambda: verify_backup(backup), BackupRefused)
    restored = work / "restored"
    restore = restore_checkpoint(work / "drive", restored)
    restored_replay = replay_queue(restored, suite)
    resumed_calls: Counter = Counter()
    opened = prepare_run(restored, config, experiment, suite)
    with EpisodeRunner(opened, suite, mode_manifests=manifests, workers=2, broker_for=scripted_broker_factory(
            project_dir, react_factory=_counting_react(resumed_calls))) as runner:
        resumed = runner.run()
    checks["drive_checkpoint_durable_and_restore_replays_and_resumes_without_calls"] = bool(run["drained"]["durable"]) \
        and restore["committed"] == 24 and restored_replay.ok and resumed.claims == 0 and not resumed_calls and _raises(
        lambda: restore_checkpoint(work / "drive", restored), RestoreRefused)

    # 3. Every crash boundary: a killed run resumes with exactly one committed result; committed work is never redone.
    crashes: dict[str, Any] = {}
    expectations = {item["point"]: item for item in runner_fixture(project_dir, "crash_points.json")["points"]}
    if tuple(expectations) != CRASH_POINTS:
        raise ValueError("the crash-point fixture must list every runner crash point in order")
    for point in CRASH_POINTS:
        crash_root = work / "crash" / point
        single, single_experiment, single_manifests = _single(crash_root, suite, f"pl2-gate-{point.replace('_', '-')}")
        counts: Counter = Counter()
        broker = scripted_broker_factory(project_dir, react_factory=_counting_react(counts))
        crashed = _raises(lambda: gate_run(crash_root, suite, single, single_experiment, single_manifests, broker,
                                           crash=_crash_at(point)), SimulatedCrash)
        before = sum(counts.values())
        resumed_run = gate_run(crash_root, suite, single, single_experiment, single_manifests, broker)
        expected = expectations[point]
        states = [item["state"] for item in resumed_run["attempts"]]
        ok = (crashed and len(resumed_run["committed"]) == 1 and resumed_run["committed"][0]["status"] == "passed"
              and states == expected["attempt_states"] and sum(counts.values()) - before == expected["calls_after_resume"]
              and len(resumed_run["report"].republished) == expected["republished"]
              and replay_queue(crash_root / "exp", suite).ok)
        crashes[point] = {"ok": ok, "attempts": states, "calls_after_resume": sum(counts.values()) - before,
                          "recovered": [item["resolution"] for item in resumed_run["report"].recovered],
                          "republished": len(resumed_run["report"].republished)}
    checks["every_crash_boundary_resumes_exactly_once"] = all(item["ok"] for item in crashes.values())

    # 4. Bounded infrastructure retries (raised faults and Waypoint infrastructure endings), exhaustion, redaction.
    retry_root = work / "retries"
    faults = runner_fixture(project_dir, "fake_servers.json")["faults"].values()
    retry_config = RunConfig("pl2-gate-retries", tuple(item["task_id"] for item in faults), TrialSpec(1), block_size=1,
                             modes=("react",))
    retry_experiment = gate_experiment(retry_config, suite)
    secret = "plumbline-gate-fake-secret-0123456789"
    retry_calls: Counter = Counter()
    flaky = _flaky_react(retry_calls, raise_first={item["task_id"]: item["raise_first"] for item in faults},
                         fail_turns={item["task_id"]: item["fail_turns"] for item in faults}, secret=secret)
    retry_run = gate_run(retry_root, suite, retry_config, retry_experiment, gate_manifests(suite, retry_root, retry_config),
                         scripted_broker_factory(project_dir, react_factory=flaky, secrets=(secret,)), max_attempts=3,
                         abort_limit=10, secrets=(secret,))
    retry_statuses = {row["task_id"]: row["status"] for row in retry_run["committed"]}
    leaked = any(secret.encode() in path.read_bytes() for path in (retry_root / "exp").rglob("*") if path.is_file())
    checks["infrastructure_retries_are_bounded_and_exhaustion_is_listed"] = retry_statuses == {
        item["task_id"]: item["expected"] for item in faults} and len(retry_run["attempts"]) == sum(
        item["attempts"] for item in faults) and dict(retry_calls) == {item["task_id"]: item["attempts"] for item in faults} \
        and replay_queue(retry_root / "exp", suite).ok
    checks["no_secret_enters_the_queue_or_records"] = not leaked

    # 5. Unknown external effects after a kill are committed unknown_effects and never repeated.
    effects_root = work / "unknown-effects"
    single, single_experiment, single_manifests = _single(effects_root, suite, "pl2-gate-unknown-effects")
    effect_calls: Counter = Counter()
    broker = scripted_broker_factory(project_dir, react_factory=_counting_react(effect_calls))
    external = (lambda task: "external")
    killed = _raises(lambda: gate_run(effects_root, suite, single, single_experiment, single_manifests, broker,
                                      effects=external, crash=_crash_at("after_agent")), SimulatedCrash)
    before = sum(effect_calls.values())
    effects_run = gate_run(effects_root, suite, single, single_experiment, single_manifests, broker, effects=external)
    checks["unknown_effects_are_never_repeated_or_called_clean"] = killed and len(effects_run["committed"]) == 1 and \
        effects_run["committed"][0]["status"] == UNKNOWN_EFFECTS and sum(effect_calls.values()) == before and \
        len(effects_run["attempts"]) == 1 and replay_queue(effects_root / "exp", suite).ok

    return {
        "passed": all(checks.values()), "evidence": GATE_EVIDENCE, "checks": checks,
        "details": {"six_mode_statuses": dict(sorted(Counter(row["status"] for row in committed).items())),
                    "crash_boundaries": crashes, "retries": retry_statuses,
                    "restore": {key: restore[key] for key in ("revision", "committed", "released_claims")},
                    "balance_positions": balance["positions"], "seconds": round(time.monotonic() - started, 3)},
        "live_results": "not_run",
    }


def runner_fixture(project_dir: str | Path, name: str) -> dict[str, Any]:
    """A committed CPU fixture under ``tests/fixtures/plumbline/runner`` (crash points, fault schedules, envelopes)."""
    return json.loads((Path(project_dir) / "tests" / "fixtures" / "plumbline" / "runner" / name).read_text(encoding="utf-8"))


def _record_path(row: Mapping[str, Any]) -> str:
    return next(item["relative_path"] for item in row["artifacts"] if item["logical_name"] == "record")


def _raises(fn: Callable[[], Any], error: type[BaseException]) -> bool:
    try:
        fn()
    except error:
        return True
    return False


__all__ = [
    "AGENT_STATUSES",
    "BASELINE_VERSION",
    "EXCLUDED_STATUSES",
    "EchoRenderer",
    "GATE_EVIDENCE",
    "RawReferenceLlama",
    "SEED_RULE",
    "baseline_summary",
    "build_mode_manifests",
    "condition_smoke_specs",
    "gate_experiment",
    "gate_manifests",
    "gate_run",
    "live_broker_factory",
    "live_mode_configs",
    "raw_reference_factory",
    "run_clean_baseline",
    "run_condition_smoke",
    "run_runner_gate",
    "runner_fixture",
    "scripted_broker_factory",
    "scripted_cases",
]
