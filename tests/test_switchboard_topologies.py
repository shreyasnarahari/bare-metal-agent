from switchboard.eval.topology_gate import run_topology_gate
from switchboard.topologies import ADAPTERS


def test_five_modes_use_equal_caps_and_replay_their_actual_execution(tmp_path):
    report = run_topology_gate(tmp_path)
    assert report["passed"], report
    assert set(report["outcomes"]) == set(ADAPTERS)
    assert report["calls_by_role"]["sas"] == {"planner": 1, "solver": 1}
    assert report["calls_by_role"]["ensemble"]["worker"] == 6


def test_ensemble_selects_one_isolated_effect_without_reapplying_it(tmp_path):
    import json

    from steadyhand.client import SteadyhandClient
    from tidemark.scheduler import SchedulerPlan
    from tidemark.tokenizer import RegexTokenizer
    from toolsmith.api import ToolsmithService
    from toolsmith.evaluation.models import canonical_hash
    from toolsmith.protocols import QWEN3_PROFILE

    from switchboard.eval.grid import Grid, build_grid
    from switchboard.eval.runner import TopologyRunner
    from switchboard.eval.supervision_gate import _Renderer
    from switchboard.runtime import SwitchboardRuntime
    from switchboard.tasks import load_suite

    suite = load_suite()
    identifier = "wp_sb_travel_chain"
    history = [step[0] for step in suite.by_id()[identifier].source.reference_steps]

    class Script:
        calls = 0

        def complete(self, prompt, **options):
            self.calls += 1
            messages, _ = json.loads(prompt)
            count = sum(message["role"] == "tool" for message in messages)
            if count == len(history):
                content = '{"answer":"Ticket reviewed and moved to pending."}'
            else:
                content = "<tool_call>" + json.dumps(history[count]) + "</tool_call>"
            return {"content": content, "tokens_predicted": 8}

    backend = Script()
    client = SteadyhandClient(ToolsmithService(backend, _Renderer(), profile=QWEN3_PROFILE),
                              max_tokens=128, slot_context=16384)
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=2)) as runtime:
        full = build_grid(suite, model={"profile": "qwen3"}, frozen_sha256=canonical_hash(runtime.record()),
                          task_ids=[identifier])
        grid = Grid(tuple(unit for unit in full.units if unit.key.topology == "ensemble"),
                    full.model, full.frozen_sha256, full.evidence_class)
        runner = TopologyRunner(tmp_path, suite, grid, runtime, client, RegexTokenizer(), retries=0)
        record, = runner.run()
        assert record.success and record.final_state_sha256 != record.before_sha256
        writes = [call["agent"] for call in record.observations if call["tool"] == "set_ticket_status"]
        assert sorted(writes) == ["candidate_0", "candidate_1", "candidate_2"]
        assert record.stages[-1]["selected"] == "candidate_0"
        calls = backend.calls
        assert runner.replay()[0].sha256 == record.sha256 and backend.calls == calls
