from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from switchboard.budgets import AgentBudget, Exhausted, TeamBudget, TeamLimits


def test_concurrent_model_reservations_cannot_double_spend_team_tokens():
    team = TeamBudget(TeamLimits(4, 100, 60, max_fan_out=4))
    agents = [team.start(f"worker-{i}", "worker", AgentBudget(2, 100, 10)) for i in range(4)]

    def attempt(agent):
        try:
            return agent.model(40, 20)
        except Exhausted:
            return None

    with ThreadPoolExecutor(4) as pool:
        reservations = [item for item in pool.map(attempt, agents) if item is not None]
    assert len(reservations) == 1
    assert team.snapshot()["tokens_reserved"] == 60
    reservations[0].settle((40, 10))
    assert team.snapshot()["tokens"] == 50
    for agent in agents:
        agent.close()


def test_role_caps_queue_byte_caps_artifacts_tools_and_wall_clock():
    now = [10.0]
    team = TeamBudget(TeamLimits(4, 400, 60, 2, 16, max_fan_out=2, max_queued_messages=1, max_queued_bytes=10),
                      roles={"worker": AgentBudget(2, 200, 40, 1, 8)}, clock=lambda: now[0])
    worker = team.start("worker", "worker", AgentBudget(2, 200, 5, 1, 8))
    lead = team.start("lead", "lead", AgentBudget(2, 200, 5, 2, 16))
    worker.charge("tool_calls")
    with pytest.raises(Exhausted, match="tool_calls"):
        worker.charge("tool_calls")
    lead.charge("artifact_bytes", 12)
    with pytest.raises(Exhausted, match="artifact_bytes"):
        worker.charge("artifact_bytes", 5)
    with pytest.raises(Exhausted, match="queued_bytes"):
        team.enqueue("too-large", 11)
    team.enqueue("message", 10)
    with pytest.raises(Exhausted, match="queued_messages"):
        team.enqueue("second", 1)
    team.dequeue("message")
    model = lead.model(100, 101)
    assert model.cap == 100
    with pytest.raises(Exhausted, match="tokens"):
        model.settle((100, 100))
    now[0] += 5
    with pytest.raises(Exhausted, match="wall_s"):
        worker.boundary()
    worker.close()
    lead.close()
