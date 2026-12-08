from __future__ import annotations

import json
import threading

import pytest

from bulkhead.policy import TaskPolicy
from steadyhand.client import SteadyhandClient
from steadyhand.tools import build_registry
from tidemark.scheduler import SchedulerPlan
from tidemark.tokenizer import RegexTokenizer
from toolsmith.api import ToolsmithService
from toolsmith.protocols import QWEN3_PROFILE

from switchboard.briefs import Brief
from switchboard.budgets import TeamBudget, TeamLimits
from switchboard.runtime import SwitchboardRuntime
from switchboard.workers import WorkerRunner, read_worker_report


def proposal(**changes):
    from switchboard.eval.supervision_gate import scripted_brief

    return scripted_brief(**changes)


class Renderer:
    def render(self, messages, tools=(), **options):
        return json.dumps([messages, tools], separators=(",", ":"))


class Backend:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.calls = []

    def complete(self, prompt, **options):
        self.calls.append(options)
        return {"content": next(self.outputs), "tokens_predicted": 3}


def runner(tmp_path, runtime, backend, **options):
    registry = build_registry()
    client = SteadyhandClient(ToolsmithService(backend, Renderer(), profile=QWEN3_PROFILE), max_tokens=32,
                              slot_context=4096)
    return WorkerRunner(tmp_path, runtime, TeamBudget(TeamLimits(16, 16000, 60, 8, max_fan_out=3)),
                        client, RegexTokenizer(), registry, TaskPolicy(("get_order",)), **options)


def test_worker_claims_secured_episode_and_reads_recorded_result(tmp_path):
    backend = Backend('<tool_call>{"name":"get_order","arguments":{"order_id":"ord_1001"}}</tool_call>',
                      '{"answer":"received"}')
    with SwitchboardRuntime(SchedulerPlan(1, affinity="work_conserving")) as runtime:
        workers = runner(tmp_path, runtime, backend)
        brief = proposal(tools=["get_order"])
        report = workers.run(brief, parent="lead", agent="worker", attempt=1)
        assert workers.run(brief, parent="lead", agent="worker", attempt=1) == report
        assert runtime.scheduler.slots.snapshot()["slots_busy"] == 0
    data = report.result.as_dict()
    assert data["status"] == "completed"
    assert data["trust"] == "untrusted"
    assert data["usage"]["tool_calls"] == 1
    assert len(backend.calls) == 2
    assert all(call["id_slot"] == 0 and "grammar" in call for call in backend.calls)
    assert read_worker_report(tmp_path, brief, "worker", 1) == report


def test_mid_call_cancellation_cannot_return_late_success(tmp_path):
    entered, release, cancel = threading.Event(), threading.Event(), threading.Event()

    class Blocking(Backend):
        def complete(self, prompt, **options):
            entered.set()
            assert release.wait(2)
            return super().complete(prompt, **options)

    backend = Blocking('{"answer":"late"}')
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        workers = runner(tmp_path, runtime, backend)
        work = runtime.episode_executor.submit(workers.run, proposal(), parent="lead", agent="worker",
                                               attempt=1, cancel=cancel)
        assert entered.wait(2)
        cancel.set()
        release.set()
        report = work.result(2)
        assert runtime.scheduler.slots.snapshot()["slots_busy"] == 0
    assert report.result.as_dict()["status"] == "cancelled"
    assert not list(tmp_path.rglob("*.claim"))


def test_team_worker_has_typed_outcome_and_effect_free_replay(tmp_path):
    from switchboard.eval.supervision_gate import run_worker_team

    backend = Backend('{"answer":"recorded"}')
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        workers = runner(tmp_path, runtime, backend)
        summary = run_worker_team(workers, proposal())
    assert summary["outcome"] == "success"
    assert summary["replay"]["ok"] and summary["replay"]["complete"]
    assert not any(summary["replay"]["effects"].values())
    assert summary["worker_status"] == "completed"
    assert len(backend.calls) == 1


def test_constrained_lead_and_worker_are_charged_to_the_same_team(tmp_path):
    from switchboard.agents import AgentBudget
    from switchboard.journal import iter_team_journal
    from switchboard.kernel import Actor, ActorRegistry, Step
    from switchboard.manifest import AgentSpec, InitialMessage, TeamSpec, build_team_manifest, suite_identity
    from switchboard.replay import replay_team, run_team
    from switchboard.supervision import SupervisionPolicy
    from switchboard.workers import SteadyhandWorker, worker_security

    class Lead(Actor):
        kind = "constrained_lead"

        async def handle(self, ctx, message):
            if message.sender == "kernel":
                brief = await ctx.propose_brief([{"role": "user", "content": "Delegate to a worker."}])
                return Step.wait(ctx.children, ctx.send("worker", "brief", brief.as_dict()))
            return Step.complete() if message.kind == "result" else Step.fail("failure")

    registry = ActorRegistry({Lead.kind: Lead, SteadyhandWorker.kind: SteadyhandWorker})
    team = TeamSpec(
        (AgentSpec("lead", "lead", None, Lead.kind, budget=AgentBudget(max_model_calls=1)),
         AgentSpec("worker", "worker", "lead", SteadyhandWorker.kind)),
        (InitialMessage("lead", "brief", {"task": "go"}),),
    )
    backend = Backend(json.dumps(proposal().as_dict()), '{"answer":"ready"}')
    with SwitchboardRuntime(SchedulerPlan(1, affinity="work_conserving")) as runtime:
        workers = runner(tmp_path, runtime, backend)
        manifest = build_team_manifest("sb2-budgeted-lead", suite=suite_identity("test", {"seed": 0}),
                                       task_id="budgeted_lead", team=team, adapters=registry.identity(),
                                       security={"switchboard_worker": worker_security(workers, SupervisionPolicy())})
        result = run_team(tmp_path, manifest, registry, worker_runner=workers, timeout=10)
        assert result.outcome == "success"
        assert workers.budget.snapshot()["model_calls"] == 2
        assert runtime.stats()["switchboard"]["calls_by_role"] == {"lead": 1, "worker": 1}
    assert "get_order" in backend.calls[0]["grammar"] and "cancel_order" not in backend.calls[0]["grammar"]
    records = list(iter_team_journal(tmp_path / "team.jsonl"))
    assert {record["agent_id"] for record in records if record["event"] == "budget_decision"} == {"lead", "worker"}
    replay = replay_team(tmp_path, registry)
    assert replay.ok and replay.model_calls_served == 1
