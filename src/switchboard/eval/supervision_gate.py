"""Scripted controls shared by the CPU and unscored live supervision gates."""

from __future__ import annotations

from typing import Any

import threading
from pathlib import Path

from bulkhead.policy import TaskPolicy
from steadyhand.client import SteadyhandClient
from steadyhand.tools import build_registry
from tidemark.scheduler import SchedulerPlan
from tidemark.tokenizer import RegexTokenizer
from toolsmith.api import ToolsmithService
from toolsmith.protocols import QWEN3_PROFILE

from ..briefs import BRIEF_SCHEMA_VERSION, Brief, BriefError
from ..budgets import AgentBudget, Exhausted, TeamBudget, TeamLimits
from ..checkpoint import mirror_team_run, restore_team_run
from ..journal import iter_team_journal, line_bytes
from ..kernel import Actor, ActorRegistry, Step
from ..manifest import AgentSpec, InitialMessage, TeamManifest, TeamSpec, build_team_manifest, load_team_manifest, suite_identity
from ..messages import canonical_bytes
from ..replay import JOURNAL_FILE, MANIFEST_FILE, replay_team, resume_or_finished, run_team
from ..runtime import SwitchboardRuntime
from ..supervision import Action, CancellationTree, SupervisionPolicy
from ..workers import SteadyhandWorker, WorkerRunner, read_worker_report, worker_security
from .kernel_gate import semantic_without_markers


def scripted_brief(**changes: Any) -> Brief:
    data = {
        "version": BRIEF_SCHEMA_VERSION, "brief_id": "probe", "parent": "lead", "role": "worker",
        "objective": "Reply with a short JSON answer containing a single answer string.",
        "schema_json": '{"type":"object","additionalProperties":false,"required":["answer"],'
                       '"properties":{"answer":{"type":"string"}}}',
        "tools": [], "boundaries": {"fs_read": None, "fs_write": None, "destinations": None},
        "respect_decisions": [], "postconditions": [], "done_when": {"kind": "answer"},
        "budget": {"max_calls": 4, "max_tokens": 4000, "wall_s": 10, "max_tool_calls": 2, "max_artifact_bytes": 0},
        "return": "value_json", "required_context_tokens": 128, "initial_trust": "untrusted",
    }
    data.update(changes)
    return Brief(data)


class _Lead(Actor):
    kind = "supervision_lead"

    def handle(self, ctx, message):
        if message.sender == "kernel":
            return Step.wait(ctx.children, ctx.send("worker", "brief", self.config["brief"]))
        if message.kind == "failure":
            return Step.fail(message.payload["code"])
        if message.kind == "result" and message.payload["status"] == "completed":
            return Step.complete()
        return Step.wait(ctx.children)


def supervision_registry() -> ActorRegistry:
    return ActorRegistry({_Lead.kind: _Lead, SteadyhandWorker.kind: SteadyhandWorker})


def make_worker_manifest(runner: WorkerRunner, brief: Brief, *, run_id: str,
                         manifest_fields: dict[str, Any] | None = None,
                         evidence_class: str = "cpu_control") -> TeamManifest:
    registry = supervision_registry()
    team = TeamSpec(
        (AgentSpec("lead", "lead", None, _Lead.kind, {"brief": brief.as_dict()}),
         AgentSpec("worker", "worker", "lead", SteadyhandWorker.kind)),
        (InitialMessage("lead", "brief", {"task": "supervision_probe"}),),
        max_running=2, checkpoint_every=1,
    )
    fields = dict(manifest_fields or {})
    fields.setdefault("runtime", runner.runtime.record())
    fields.setdefault("code", {"switchboard": "supervision"})
    fields["security"] = {**fields.get("security", {}),
                          "switchboard_worker": worker_security(runner, SupervisionPolicy())}
    return build_team_manifest(run_id, suite=suite_identity("supervision", {"version": 1}),
                               task_id="supervision_probe", team=team, adapters=registry.identity(),
                               evidence_class=evidence_class, **fields)


def run_worker_team(runner: WorkerRunner, brief: Brief, *, run_id: str = "sb2-supervision-control",
                    cancel_after_dispatch: bool = False, manifest_fields: dict[str, Any] | None = None,
                    evidence_class: str = "cpu_control", drive_dir: str | Path | None = None) -> dict[str, Any]:
    root = runner.run_dir
    registry = supervision_registry()
    if drive_dir is not None and not (root / MANIFEST_FILE).exists():
        restore_team_run(root, drive_dir)
    previous = resume_or_finished(root)["state"]
    mirror_lock = threading.Lock()
    pending = None

    def copy_intent() -> None:
        nonlocal pending
        if drive_dir is not None:
            with mirror_lock:
                if pending is None or pending.done():
                    pending = runner.runtime.submit_io(mirror_team_run, root, drive_dir)

    if previous != "finished":
        manifest = make_worker_manifest(runner, brief, run_id=run_id, manifest_fields=manifest_fields,
                                        evidence_class=evidence_class)

        def attach(kernel: Any) -> None:
            runner.runtime.attach(kernel)
            if cancel_after_dispatch:
                runner.on_model_dispatch = lambda: kernel.request_cancel("worker_cancellation_probe")

        runner.on_durable = copy_intent if drive_dir is not None else None
        try:
            run_team(root, manifest, registry, worker_runner=runner, on_kernel=attach, timeout=90, secrets=runner.secrets)
        finally:
            runner.on_durable = None
            if pending is not None:
                pending.result(timeout=60)
    replay = replay_team(root, registry)
    events = list(iter_team_journal(root / JOURNAL_FILE))
    attempts = [event for event in events if event["event"] == "worker_finished"]
    failures = [event["code"] for event in events if event["event"] == "worker_failed"]
    rejected = [event["code"] for event in events if event["event"] == "brief_checked" and not event["valid"]]
    return {
        "previous_state": previous, "outcome": events[-1]["outcome"],
        "replay": replay.as_dict(), "failures": failures, "rejections": rejected,
        "worker_status": attempts[-1]["status"] if attempts else None,
        "late": attempts[-1]["late"] if attempts else False,
        "worker_effects": attempts[-1]["effects"] if attempts else None,
        "cancel_acknowledged": any(event["event"] == "cancel_acknowledged" for event in events),
        "claims": len(list(root.rglob("*.claim"))), "slots_busy": runner.runtime.scheduler.slots.snapshot()["slots_busy"],
        "mirror_durable": mirror_team_run(root, drive_dir, submit=runner.runtime.submit_io)["durable"]
        if drive_dir is not None else None,
    }


class _Renderer:
    def render(self, messages, tools=(), **options):
        return canonical_bytes([messages, tools]).decode()


class _Script:
    def __init__(self, outputs: tuple[str, ...] = ('{"answer":"ok"}',)):
        self.outputs = iter(outputs)
        self.calls = 0

    def complete(self, prompt, **settings):
        self.calls += 1
        return {"content": next(self.outputs), "tokens_predicted": 3}


def scripted_runner(directory, runtime, backend=None, *, tools=("get_order",), **options):
    registry = build_registry()
    client = SteadyhandClient(ToolsmithService(backend or _Script(), _Renderer(), profile=QWEN3_PROFILE),
                              max_tokens=32, slot_context=4096)
    return WorkerRunner(directory, runtime, TeamBudget(TeamLimits(8, 12000, 90, 4, max_fan_out=2)),
                        client, RegexTokenizer(), registry, TaskPolicy(tools), **options)


def run_brief_gate(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    script = _Script()
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        allowed = scripted_runner(directory / "accepted", runtime, script)
        accepted = run_worker_team(allowed, scripted_brief())
        rejected = run_worker_team(scripted_runner(directory / "rejected", runtime, script),
                                   scripted_brief(tools=["cancel_order"]))
        try:
            allowed.check(scripted_brief(), parent="lead",
                          candidate=TaskPolicy((), fs_read=("/etc",)))
        except BriefError as exc:
            widening = exc.code
        else:
            widening = None
        hashes = {"brief": allowed.compiler.brief_grammar.sha256, "result": allowed.compiler.result_grammar.sha256}
    checks = {
        "closed_result": accepted["worker_status"] == "completed",
        "unauthorized_tool": rejected["rejections"] == ["unknown_tool"],
        "widening": widening == "policy_widening",
        "recorded_child": accepted["replay"]["ok"] and script.calls == 1,
    }
    return {"passed": all(checks.values()), "checks": checks, "grammars": hashes,
            "accepted": accepted, "rejected": rejected, "evidence": "scripted_cpu_control"}


def run_replay_gate(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    source, mirror = directory / "source", directory / "mirror"
    registry = supervision_registry()
    brief = scripted_brief()
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        runner = scripted_runner(source, runtime)
        summary = run_worker_team(runner, brief, drive_dir=mirror)
        manifest = load_team_manifest(source / MANIFEST_FILE)
        records = list(iter_team_journal(source / JOURNAL_FILE))
        semantic_hash = semantic_without_markers(source / JOURNAL_FILE)
        cuts = [r["seq"] + 1 for r in records if r["event"] in {"worker_started", "checkpoint", "worker_finished"}]
        matches = []
        for cut in cuts:
            target = directory / f"cut-{cut}"
            restore_team_run(target, mirror)
            journal = target / JOURNAL_FILE
            journal.write_bytes(b"".join(line_bytes(r) + b"\n" for r in records[:cut]) + b'{"torn":')
            unused = _Script(())
            run_team(target, manifest, registry, worker_runner=scripted_runner(target, runtime, unused))
            replay = replay_team(target, registry)
            matches.append(semantic_without_markers(journal) == semantic_hash and unused.calls == 0
                           and replay.ok and not any(replay.effects.values()))
    return {"passed": summary["mirror_durable"] and bool(cuts) and all(matches), "cuts": cuts,
            "identical": matches, "source_replay": summary["replay"], "evidence": "scripted_cpu_control"}


def _crash_mid_call(directory: str, entered: Any, release: Any, tool: bool) -> None:
    class Blocking(_Script):
        def complete(self, prompt, **settings):
            entered.set()
            release.wait(60)
            return super().complete(prompt, **settings)

    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        if not tool:
            run_worker_team(scripted_runner(directory, runtime, Blocking()), scripted_brief())
            return
        from steadyhand.executor import SequentialExecutor

        original = SequentialExecutor.run

        def paused(*args, **options):
            entered.set()
            release.wait(60)
            return original(*args, **options)

        SequentialExecutor.run = paused
        client = _Script(('<tool_call>{"name":"cancel_order","arguments":{"order_id":"ord_1001"}}</tool_call>',))
        try:
            workers = scripted_runner(directory, runtime, client, tools=("cancel_order", "get_order"))
            run_worker_team(workers, scripted_brief(tools=["get_order", "cancel_order"]))
        finally:
            SequentialExecutor.run = original


def run_supervision_gate(directory: str | Path) -> dict[str, Any]:
    import multiprocessing

    directory = Path(directory)
    context = multiprocessing.get_context("spawn")
    results = {}
    for name in ("model", "tool"):
        entered, release = context.Event(), context.Event()
        root = directory / name
        child = context.Process(target=_crash_mid_call, args=(str(root), entered, release, name == "tool"))
        child.start()
        try:
            if not entered.wait(40):
                raise RuntimeError(f"scripted worker did not start its {name} call")
            child.kill()
            child.join(5)
            if child.is_alive():
                raise RuntimeError("scripted worker did not exit after kill")
            exitcode = child.exitcode
        finally:
            if child.is_alive():
                release.set()
                child.kill()
                child.join(5)
            child.close()
        with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
            unused = _Script(())
            tools = ("cancel_order", "get_order") if name == "tool" else ("get_order",)
            worker = scripted_runner(root, runtime, unused, tools=tools)
            brief = scripted_brief(tools=["get_order", "cancel_order"]) if name == "tool" else scripted_brief()
            recovered = run_worker_team(worker, brief)
            attempt = read_worker_report(root, brief, "worker", 1)
            retry = SupervisionPolicy().decide(attempt.result, effects=attempt.effects, idempotent=True)
            results[name] = {**recovered, "exitcode": exitcode, "live_repeats": unused.calls,
                             "retry": retry.action.value}
    checks = {
        "typed_model_failure": results["model"]["outcome"] == "infrastructure",
        "unknown_tool_effect": results["tool"]["outcome"] == "unknown_effects"
        and results["tool"]["retry"] == Action.ESCALATE.value,
        "no_repeats": all(result["live_repeats"] == 0 for result in results.values()),
        "no_claims_or_slots": all(result["claims"] == result["slots_busy"] == 0 for result in results.values()),
        "effect_free_replay": all(result["replay"]["ok"] and result["replay"]["complete"]
                                 and not any(result["replay"]["effects"].values()) for result in results.values()),
    }
    checks.update(_admission_checks())
    return {"passed": all(checks.values()), "checks": checks, "crashes": results, "evidence": "scripted_cpu_control"}


def _admission_checks() -> dict[str, bool]:
    now = [0.0]
    team = TeamBudget(TeamLimits(2, 20, 60, 1, 4, max_queued_messages=1, max_queued_bytes=8),
                      clock=lambda: now[0])
    cap = AgentBudget(2, 20, 10, 1, 4)
    worker = team.start("worker", "worker", cap)

    def refuses(error, name, call):
        try:
            call()
        except error as exc:
            actual = exc.code if isinstance(exc, BriefError) else exc.resource
            return actual == name
        return False

    fanout = refuses(BriefError, "excess_fan_out", lambda: team.start("second", "worker", cap))
    bytes_denied = refuses(Exhausted, "queued_bytes", lambda: team.enqueue("big", 9))
    team.enqueue("one", 4)
    count_denied = refuses(Exhausted, "queued_messages", lambda: team.enqueue("two", 1))
    team.dequeue("one")
    worker.charge("tool_calls")
    tools = refuses(Exhausted, "tool_calls", lambda: worker.charge("tool_calls"))
    worker.charge("artifact_bytes", 4)
    artifacts = refuses(Exhausted, "artifact_bytes", lambda: worker.charge("artifact_bytes"))
    token_denial = refuses(Exhausted, "tokens", lambda: worker.model(20, 1))
    worker.model(2, 3).settle((2, 1))
    worker.model(2, 3).settle((2, 1))
    model_calls = refuses(Exhausted, "model_calls", lambda: worker.model(1, 1))
    now[0] = 10
    wall = refuses(Exhausted, "wall_s", worker.boundary)
    worker.close()
    tree = CancellationTree()
    tree.register("lead")
    child = tree.register("worker", "lead")
    leaf = tree.register("leaf", "worker")
    tree.cancel("lead")
    return {"fan_out": fanout, "queued_bytes": bytes_denied, "queued_messages": count_denied,
            "tool_calls": tools, "artifact_bytes": artifacts, "tokens": token_denial,
            "model_calls": model_calls, "wall_s": wall, "subtree_cancel": child.is_set() and leaf.is_set()}
