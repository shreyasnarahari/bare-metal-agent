from pathlib import Path

from steadyhand.client import SteadyhandClient
from tidemark.scheduler import SchedulerPlan
from tidemark.tokenizer import RegexTokenizer
from toolsmith.api import ToolsmithService
from toolsmith.protocols import QWEN3_PROFILE

from switchboard.briefs import obj
from switchboard.broker import BudgetedModelBroker, EqualBudget
from switchboard.eval.supervision_gate import _Renderer
from switchboard.eval.runner import usage
from switchboard.runtime import SwitchboardRuntime


class Backend:
    def __init__(self):
        self.calls = []

    def complete(self, prompt, **options):
        self.calls.append(options)
        return {"content": '{"answer":"ok"}', "tokens_predicted": 2}


def make(root, runtime, backend, cap, **options):
    service = ToolsmithService(backend, _Renderer(), profile=QWEN3_PROFILE)
    return BudgetedModelBroker(root, runtime, SteadyhandClient(service, max_tokens=32, slot_context=4096),
                               RegexTokenizer(), cap, seed=9, **options)


def test_physical_cap_includes_control_roles_and_reuses_saved_turn(tmp_path):
    schema = obj(answer={"type": "string"})
    messages = [{"role": "user", "content": "Return an answer."}]
    backend = Backend()
    cap = EqualBudget(300, 1, 2, 30)
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        broker = make(tmp_path, runtime, backend, cap)
        assert broker.complete("planner", messages, schema=schema, identity="plan").kind.value == "text"
        assert broker.complete("verifier", messages, schema=schema).error_code == "budget_exhausted"
        resumed = make(tmp_path, runtime, backend, cap)
        assert resumed.complete("planner", messages, schema=schema, identity="plan").kind.value == "text"
    assert len(backend.calls) == 1 and backend.calls[0]["id_slot"] == 0 and backend.calls[0]["seed"] == 9
    measured = usage(Path(tmp_path))
    assert measured["calls_by_role"] == {"planner": 1} and measured["charged_tokens"] <= 300


def test_prompt_exhaustion_is_measured_before_backend_dispatch(tmp_path):
    backend = Backend()
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        broker = make(tmp_path, runtime, backend, EqualBudget(10, 2, 1, 30))
        turn = broker.complete("worker", [{"role": "user", "content": "many words " * 20}],
                               schema=obj(answer={"type": "string"}))
    assert turn.error_code == "budget_exhausted" and not backend.calls


def test_waypoint_outer_tool_cap_seals_and_replays_a_forced_stop(tmp_path):
    from dataclasses import replace

    from switchboard.eval.runner import TopologyRunner
    from switchboard.eval.topology_gate import make_control_runner
    from switchboard.topologies.base import configuration_sha256

    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        original = make_control_runner(tmp_path, runtime)
        unit = next(item for item in original.grid.units if item.key.topology == "sas")
        cap = replace(unit.cap, tools=1)
        digest = configuration_sha256(cap.as_dict(), unit.frozen_sha256, unit.ensemble_size,
                                      unit.condition_id, unit.condition_hash)
        unit = replace(unit, cap=cap, key=replace(unit.key, team_config_hash=digest))
        runner = TopologyRunner(tmp_path, original.suite, replace(original.grid, units=(unit,)), runtime,
                                original.client, original.tokenizer, retries=0)
        record, = runner.run()
        assert record.outcome == "budget_exhausted" and record.tool_calls == 1
        assert runner.replay()[0].sha256 == record.sha256
