import sqlite3

import pytest
from tidemark.scheduler import SchedulerPlan

from switchboard.eval.queue import TeamQueue, QueueError
from switchboard.eval.runner import ReplayError, TopologyRunner
from switchboard.eval.topology_gate import make_control_runner, ScriptedTopologyBackend
from switchboard.runtime import SwitchboardRuntime
from switchboard.workers import AttemptTrace


def test_durable_queue_recovers_commits_and_pinpoints_modified_evidence(tmp_path):
    script = ScriptedTopologyBackend()
    with SwitchboardRuntime(SchedulerPlan(1, episode_workers=1)) as runtime:
        runner = make_control_runner(tmp_path / "run", runtime, script=script)
        initial = runner.run(drive=tmp_path / "drive")
        count = len(script.calls)
        TopologyRunner.restore(tmp_path / "restored", tmp_path / "drive")
        restored = make_control_runner(tmp_path / "restored", runtime, script=script)
        assert [r.sha256 for r in restored.run()] == [r.sha256 for r in initial]
        assert len(script.calls) == count
        changed = restored.root / initial[0].episode_id / next(iter(initial[0].links))
        changed.write_bytes(changed.read_bytes() + b"\n")
        with pytest.raises(ReplayError, match="links/"):
            restored.replay()


def test_running_claim_with_unknown_effect_is_committed_without_repeating_work(tmp_path):
    script = ScriptedTopologyBackend()
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        runner = make_control_runner(tmp_path, runtime, script=script)
        first = runner.grid.units[0]
        with TeamQueue(tmp_path / "queue.db", runner.grid) as queue:
            assert queue.claim(first.key.team_id) == (1, False)
        path = tmp_path / first.key.team_id / "a01" / "evidence"
        path.mkdir(parents=True)
        AttemptTrace(path).emit("tool_intent", possible_effect=True)
        record = runner.run()[0]
        assert record.outcome == "unknown_effects" and record.final_state_sha256 is None
        assert sum(record.calls_by_role.values()) == 0
        assert runner.replay()[0].sha256 == record.sha256


def test_queue_rejects_an_edited_event(tmp_path):
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        runner = make_control_runner(tmp_path, runtime)
        with TeamQueue(tmp_path / "queue.db", runner.grid) as queue:
            queue.claim(runner.grid.units[0].key.team_id)
        with sqlite3.connect(tmp_path / "queue.db") as conn:
            conn.execute("UPDATE events SET payload='{}'")
        with pytest.raises(QueueError, match="events/0/sha256"):
            with TeamQueue(tmp_path / "queue.db", runner.grid):
                pytest.fail("tampered record was accepted")
