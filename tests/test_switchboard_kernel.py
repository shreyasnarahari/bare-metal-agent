"""Switchboard part 1 kernel integration: scheduling, backpressure, cancellation, deadlines, deadlock/stall
detection, terminal acknowledgements, budgets, and the 50-agent/10,000-message and planted-cycle gate (CPU only)."""

import asyncio
import time

import pytest

from switchboard.agents import AgentBudget
from switchboard.eval.kernel_gate import cycle_team, gate_manifest, gate_registry, run_cycle, run_flow
from switchboard.journal import verify_team_journal
from switchboard.kernel import Actor, ModelCall, ModelReply, Step
from switchboard.mailbox import MailboxBounds
from switchboard.manifest import AgentSpec, InitialMessage
from switchboard.replay import JOURNAL_FILE, replay_team, run_team
from switchboard_support import journal_events, lead_team, manifest_for, registry, small_bounds, team


def run(tmp_path, spec, reg=None, name="run", **options):
    reg = reg or registry()
    return run_team(tmp_path / name, manifest_for(spec, registry=reg), reg, timeout=60, **options), tmp_path / name


def events(path, name=None, **match):
    rows = journal_events(path / JOURNAL_FILE)
    return [row for row in rows if (name is None or row["event"] == name)
            and all(row.get(key) == value for key, value in match.items())]


class Hung(Actor):
    """An async handler that never returns (its mailbox never drains)."""

    kind = "hung"

    async def handle(self, ctx, message):
        await asyncio.Event().wait()


class Boss(Actor):
    """Briefs every child and completes immediately (its completion waits for the children)."""

    kind = "boss"

    def handle(self, ctx, message):
        if message.sender == "kernel":
            return Step.complete(*[ctx.send(child, "brief", {"n": index}) for index, child in enumerate(ctx.children)])
        return Step.complete()


class Flooder(Actor):
    """Sends ``count`` briefs to ``target`` on its first message, then a stop marker; then completes."""

    kind = "flooder"

    def __init__(self, config=None):
        super().__init__(config)
        self.sent = False

    def handle(self, ctx, message):
        if self.sent or message.kind != "brief" or message.sender not in ("kernel", ctx.parent_id):
            return Step()
        self.sent = True
        sends = [ctx.send(self.config["target"], "brief", {"i": index}) for index in range(self.config["count"])]
        if self.config.get("stop_first"):
            sends.insert(0, ctx.send(self.config["target"], "brief", {"stop": True}))
        if self.config.get("stop_last"):
            sends.append(ctx.send(self.config["target"], "brief", {"stop": True}))
        return Step(tuple(sends), self.config.get("then", "continue"), send_timeout_s=self.config.get("timeout"))

    def snapshot(self):
        return {"sent": self.sent}

    def restore(self, state):
        self.sent = bool(state.get("sent"))


class Recorder(Actor):
    """Records the order of the briefs it handles; completes on a stop marker."""

    kind = "recorder"
    seen: list = []

    def handle(self, ctx, message):
        if message.payload.get("stop"):
            return Step.complete()
        Recorder.seen.append(message.payload.get("i"))
        return Step()


class Caller(Actor):
    """Makes model calls (two by default) through the kernel's port, then reports."""

    kind = "caller"

    async def handle(self, ctx, message):
        if message.sender != ctx.parent_id:
            return Step()
        for _ in range(self.config.get("calls", 2)):
            await ctx.model([{"role": "user", "content": "hi"}])
        return Step.complete(ctx.send(ctx.parent_id, "result", {"ok": True}))


class Threader(Actor):
    """Uses the ambient asyncio.to_thread pool (refused) or the kernel's bounded executor."""

    kind = "threader"

    async def handle(self, ctx, message):
        if message.sender != ctx.parent_id:
            return Step()
        if self.config.get("ambient"):
            await asyncio.to_thread(sum, [1, 2])
        else:
            assert await ctx.run_blocking(sum, [1, 2]) == 3
        return Step.complete(ctx.send(ctx.parent_id, "result", {"ok": True}))


class BadStep(Actor):
    kind = "bad_step"

    def handle(self, ctx, message):
        mode = self.config["mode"]
        if mode == "unknown_recipient":
            return Step((ctx.send("nobody", "brief", {}),))
        if mode == "cancel_sibling":
            return Step((ctx.send(self.config["sibling"], "cancel", {"reason": "no"}),))
        if mode == "retries":
            return Step((ctx.send(ctx.parent_id, "result", {}, retries=9),))
        if mode == "secret_reason":
            return Step(then="fail", failure="failure", reason="token=abcdef123456")
        return "not a step"


EXTRA = {"hung": Hung, "boss": Boss, "flooder": Flooder, "recorder": Recorder, "caller": Caller, "threader": Threader,
         "bad_step": BadStep}


def reg():
    return registry(EXTRA)


def test_a_team_finishes_with_every_message_delivered_once_and_acknowledged(tmp_path):
    result, path = run(tmp_path, lead_team(3), reg())
    assert result.outcome == "success" and result.finished and result.states == {"completed": 4}
    enqueued = events(path, "message_enqueued")
    ordinary = [row for row in enqueued if row["lane"] != "ack"]
    acks = [row for row in enqueued if row["lane"] == "ack"]
    delivered = [row["message_id"] for row in events(path, "message_delivered") if row["lane"] != "ack"]
    assert len(ordinary) == 7 and sorted(delivered) == sorted(row["message_id"] for row in ordinary)
    assert len(acks) == len(ordinary) and {row["causation_id"] for row in acks} == set(delivered)
    assert len(events(path, "message_deduplicated")) == 3  # every echo result was retried once at the transport edge
    assert result.messages["handled"] == 7 and result.messages["pending"] == 0
    assert verify_team_journal(path / JOURNAL_FILE).finished


def test_backpressure_blocks_the_sender_resumes_it_fifo_and_never_exceeds_the_bound(tmp_path):
    Recorder.seen = []
    agents = [AgentSpec("src", "lead", None, "flooder", {"target": "dst", "count": 5, "stop_last": True,
                                                         "then": "complete"}),
              AgentSpec("dst", "worker", "src", "recorder")]
    result, path = run(tmp_path, team(agents, mailbox=small_bounds(1)), reg())
    assert result.outcome == "success" and Recorder.seen == [0, 1, 2, 3, 4]
    blocks = events(path, "scheduler_decision", action="block")
    resumes = events(path, "scheduler_decision", action="resume")
    assert len(blocks) == len(resumes) >= 4 and all(row["reason"] == "mailbox_backpressure" for row in blocks)
    waits = [row for row in events(path, "agent_state", agent_id="src") if row["to"] == "waiting"
             and (row["blocked_on"] or {}).get("kind") == "mailbox"]
    assert waits and all(row["blocked_on"]["on"] == ["dst"] and row["blocked_on"]["message_id"] for row in waits)
    assert result.messages["max_queue_messages"] == 1 and result.messages["block_events"] == len(blocks)
    children = [row for row in events(path, "agent_state", agent_id="src")
                if (row["blocked_on"] or {}).get("kind") == "children"]
    assert children or events(path, "agent_state", agent_id="src")[-1]["to"] == "completed"


def test_a_team_deadline_fails_hung_handlers_and_cancels_blocked_senders_with_evidence(tmp_path):
    agents = [AgentSpec("boss", "lead", None, "boss"),
              AgentSpec("src", "worker", "boss", "flooder", {"target": "dst", "count": 4}),
              AgentSpec("dst", "worker", "boss", "hung")]
    started = time.monotonic()
    result, path = run(tmp_path, team(agents, mailbox=small_bounds(1), team_timeout_s=1.0), reg())
    assert time.monotonic() - started < 30
    assert result.outcome == "timeout" and result.finished
    assert events(path, "scheduler_decision", action="cancel_team", reason="timeout")
    dst = events(path, "agent_state", agent_id="dst")[-1]
    assert dst["from"] == "running" and dst["to"] == "failed" and dst["terminal_failure"] == "timeout"
    # The blocked sender's held sends to the now-terminal recipient are refused with evidence, never dropped
    # silently, and the sender acknowledges its own cancellation.
    last_held = events(path, "scheduler_decision", action="block", agent_id="src")[-1]["message_id"]
    refused = {row["message_id"] for row in events(path, "failure_reported", agent_id="src", code="recipient_terminal")}
    assert last_held in refused and events(path, "scheduler_decision", action="resume", reason="recipient_terminal")
    assert events(path, "failure_reported", agent_id="dst", code="discarded_terminal")
    src = events(path, "agent_state", agent_id="src")
    assert src[-1]["to"] == "cancelled" and src[-1]["terminal_failure"] == "timeout"
    assert result.messages["pending"] == 0


def test_a_send_deadline_produces_timeout_evidence(tmp_path):
    agents = [AgentSpec("boss", "lead", None, "boss"),
              AgentSpec("src", "worker", "boss", "flooder", {"target": "dst", "count": 4, "timeout": 0.2}),
              AgentSpec("dst", "worker", "boss", "hung")]
    result, path = run(tmp_path, team(agents, mailbox=small_bounds(1), team_timeout_s=3.0), reg())
    timeout = events(path, "scheduler_decision", action="timeout")
    assert timeout and timeout[0]["agent_id"] == "src" and timeout[0]["reason"] == "send_deadline"
    reported = events(path, "failure_reported", agent_id="src", code="timeout")
    assert reported and reported[0]["message_id"] == timeout[0]["message_id"]
    assert [row for row in events(path, "agent_state", agent_id="src")][-1]["terminal_failure"] == "timeout"
    assert result.finished and result.outcome == "timeout"  # the hung handler then ends the team at its deadline


def test_a_planted_dependency_cycle_is_a_deadlock_with_an_ordered_witness_not_a_hang(tmp_path):
    evidence = run_cycle(tmp_path / "cycle", deadline_s=20)
    assert evidence["passed"], evidence["checks"]
    assert evidence["witness"]["agents"] == ["agent_a", "agent_b", "agent_c"]
    assert all(edge["kind"] == "dependency" for edge in evidence["witness"]["edges"])
    decision = events(tmp_path / "cycle", "scheduler_decision", action="deadlock")
    assert len(decision) == 1 and decision[0]["witness"] == evidence["witness"]
    reported = events(tmp_path / "cycle", "failure_reported", code="deadlock")
    assert [row["agent_id"] for row in reported] == ["agent_a", "agent_b", "agent_c"]
    final = {row["agent_id"]: row for row in events(tmp_path / "cycle", "agent_state") if row["to"] == "cancelled"}
    assert final["agent_b"]["terminal_failure"] == "deadlock" and final["lead"]["terminal_failure"] == "cancelled"


def test_a_backpressure_cycle_is_a_deadlock_whose_witness_names_the_held_messages(tmp_path):
    agents = [AgentSpec("boss", "lead", None, "lead"),
              AgentSpec("p1", "worker", "boss", "flooder", {"target": "p2", "count": 3}),
              AgentSpec("p2", "worker", "boss", "flooder", {"target": "p1", "count": 3})]
    result, path = run(tmp_path, team(agents, mailbox=small_bounds(1)), reg())
    assert result.outcome == "deadlock"
    witness = result.witness
    assert witness["agents"] == ["p1", "p2"] and all(edge["kind"] == "mailbox" for edge in witness["edges"])
    held = {row["message_id"] for row in events(path, "scheduler_decision", action="block")}
    assert {edge["message_id"] for edge in witness["edges"]} <= held
    # p1's queued cancel overtakes its send block and its held sends are cancelled with evidence; its cancellation
    # releases p2, whose held send to the now-terminal p1 is refused with evidence. Both acknowledge cancellation.
    p1 = events(path, "agent_state", agent_id="p1")
    assert any(row["from"] == "waiting" and row["to"] == "cancelling" for row in p1)
    assert events(path, "failure_reported", agent_id="p1", code="cancelled")
    assert events(path, "failure_reported", agent_id="p2", code="recipient_terminal")
    for pusher in ("p1", "p2"):
        final = events(path, "agent_state", agent_id=pusher)[-1]
        assert final["to"] == "cancelled" and final["terminal_failure"] == "deadlock"
    assert result.messages["pending"] == 0 and result.finished


def test_quiescent_waiting_without_a_cycle_is_a_stall_never_success(tmp_path):
    agents = [AgentSpec("boss", "lead", None, "lead"), AgentSpec("w", "worker", "boss", "waiter", {"on": "s"}),
              AgentSpec("s", "worker", "boss", "sink")]
    result, path = run(tmp_path, team(agents), reg())
    assert result.outcome == "failure" and result.reason == "stalled"
    stall = events(path, "scheduler_decision", action="stall")
    assert stall and stall[0]["witness"]["kind"] == "stall" and "w" in stall[0]["witness"]["waiting"]
    final = events(path, "agent_state", agent_id="w")[-1]
    assert final["to"] == "cancelled" and final["terminal_failure"] == "stalled"
    assert events(path, "failure_reported", agent_id="w", code="stalled") and result.messages["pending"] == 0


def test_parent_completion_waits_for_children_and_failures_are_reported_through_the_control_lane(tmp_path):
    agents = [AgentSpec("boss", "lead", None, "boss"), AgentSpec("w", "worker", "boss", "echo")]
    result, path = run(tmp_path, team(agents), reg(), name="deferred")
    assert result.outcome == "success"
    deferred = [row for row in events(path, "agent_state", agent_id="boss")
                if (row["blocked_on"] or {}).get("kind") == "children"]
    assert deferred and deferred[0]["blocked_on"]["on"] == ["w"]

    failing, path = run(tmp_path, lead_team(2, child_config={"mode": "fail"}), reg(), name="failing")
    assert failing.outcome == "failure"
    reports = [row for row in events(path, "message_enqueued") if row["kind"] == "failure"]
    assert reports and all(row["lane"] == "control" and row["recipient"] == "lead" for row in reports)
    assert events(path, "agent_state", agent_id="lead")[-1]["terminal_failure"] == "child_failed"


def test_messages_for_terminal_agents_are_discarded_or_refused_explicitly(tmp_path):
    agents = [AgentSpec("src", "lead", None, "flooder", {"target": "dst", "count": 3, "stop_first": True,
                                                         "then": "complete"}),
              AgentSpec("dst", "worker", "src", "recorder")]
    result, path = run(tmp_path, team(agents, mailbox=small_bounds(2)), reg())
    assert result.outcome == "success"
    discarded = events(path, "failure_reported", code="discarded_terminal")
    refused = events(path, "failure_reported", code="recipient_terminal")
    assert discarded and refused  # queued ones acknowledged as discarded; later ones refused at the edge
    assert result.messages["discarded"] == len(discarded) and result.messages["pending"] == 0
    accepted = [row for row in events(path, "message_enqueued") if row["lane"] != "ack"]
    assert result.messages["handled"] + result.messages["discarded"] == len(accepted)


def test_budgets_are_enforced_and_recorded(tmp_path):
    steps = [AgentSpec("src", "lead", None, "flooder", {"target": "dst", "count": 3, "then": "complete"}),
             AgentSpec("dst", "worker", "src", "recorder", {}, AgentBudget(max_steps=1))]
    result, path = run(tmp_path, team(steps), reg(), name="steps")
    denial = events(path, "budget_decision", agent_id="dst")
    assert denial == [dict(denial[0], budget="steps", used=2, limit=1, decision="deny")]
    assert events(path, "agent_state", agent_id="dst")[-1]["terminal_failure"] == "budget_exhausted"

    sends = [AgentSpec("src", "lead", None, "flooder", {"target": "dst", "count": 3}, AgentBudget(max_sends=2)),
             AgentSpec("dst", "worker", "src", "recorder")]
    result, path = run(tmp_path, team(sends), reg(), name="sends")
    assert events(path, "budget_decision", agent_id="src", budget="sends", decision="deny")
    assert result.outcome == "budget_exhausted"  # the root ran out of budget

    class CountingPort:
        def __init__(self):
            self.calls = 0

        async def complete(self, *, team_id, agent_id, role, call_index, occurrence, request, request_sha256):
            self.calls += 1
            return ModelReply("text", "ok", 1, 1), ModelCall(call_index, role, "agent", "agent", request_sha256,
                                                             "c" * 64, "ok", {"slot_id": 0})

    port = CountingPort()
    calls = [AgentSpec("boss", "lead", None, "lead"),
             AgentSpec("c", "worker", "boss", "caller", {"calls": 2}, AgentBudget(max_model_calls=1))]
    result, path = run(tmp_path, team(calls), reg(), name="calls", model_port=port)
    assert port.calls == 1  # the second call was refused before it was made
    assert events(path, "budget_decision", agent_id="c", budget="model_calls", used=1, limit=1, decision="deny")
    assert len(events(path, "slot_acquired", agent_id="c")) == len(events(path, "slot_released", agent_id="c")) == 1


def test_handler_errors_and_invalid_steps_fail_the_agent_without_leaking_content(tmp_path):
    result, path = run(tmp_path, lead_team(1, child_config={"mode": "raise"}), reg(), name="raise")
    error = events(path, "failure_reported", agent_id="w0")[0]
    assert error["code"] == "handler_error" and error["reason"] == "handler raised ValueError"
    assert "secret-free" not in (path / JOURNAL_FILE).read_text()
    for mode in ("unknown_recipient", "cancel_sibling", "retries", "secret_reason", "not_a_step"):
        agents = [AgentSpec("boss", "lead", None, "lead"),
                  AgentSpec("bad", "worker", "boss", "bad_step", {"mode": mode, "sibling": "other"}),
                  AgentSpec("other", "worker", "boss", "echo")]
        result, path = run(tmp_path, team(agents), reg(), name=f"bad-{mode}")
        reported = events(path, "failure_reported", agent_id="bad")
        assert reported and reported[0]["code"] == "invalid_message", mode
        assert "abcdef123456" not in (path / JOURNAL_FILE).read_text()


def test_the_actor_loop_refuses_the_ambient_executor_and_runs_blocking_work_on_the_bounded_one(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    agents = [AgentSpec("boss", "lead", None, "lead"), AgentSpec("t", "worker", "boss", "threader", {"ambient": True})]
    result, path = run(tmp_path, team(agents), reg(), name="ambient")
    assert events(path, "failure_reported", agent_id="t")[0]["reason"] == "handler raised RuntimeError"
    with ThreadPoolExecutor(max_workers=1) as executor:
        agents = [AgentSpec("boss", "lead", None, "lead"), AgentSpec("t", "worker", "boss", "threader")]
        result, path = run(tmp_path, team(agents), reg(), name="bounded", executor=executor)
    assert result.outcome == "success"


def test_the_kernel_runs_under_an_already_running_event_loop(tmp_path):
    async def notebook_cell():
        return run_team(tmp_path / "nested", manifest_for(lead_team(1), registry=reg()), reg(), timeout=60)

    assert asyncio.run(notebook_cell()).outcome == "success"


def test_fifty_agents_exchange_ten_thousand_messages_with_conservation_and_bounds(tmp_path):
    evidence = run_flow(tmp_path / "flow", messages=10_000, trace_memory=False)
    assert evidence["passed"], evidence["checks"]
    counts, kernel = evidence["counts"], evidence["kernel"]
    assert evidence["agents"] == 50 and counts["accepted"] == 10_000 == counts["unique_deliveries"]
    assert counts["duplicate_deliveries"] == 0 and kernel["handled"] == 10_000 and kernel["discarded"] == 0
    assert counts["deduplicated"] > 0 and counts["block_events"] > 0 and counts["acks"] == 10_000
    assert kernel["max_queue_messages"] <= evidence["bounds"]["max_messages"]
    assert kernel["max_queue_bytes"] <= evidence["bounds"]["max_bytes"]
    assert kernel["peak_pending"] <= 50 * evidence["bounds"]["max_messages"] + 50
    assert evidence["states"] == {"completed": 50} and evidence["evidence"] == "cpu_scripted_control_plane"
    replay = replay_team(tmp_path / "flow", gate_registry())
    assert replay.ok and replay.complete and replay.semantic_sha256 == evidence["semantic_sha256"]


def test_the_heap_stays_bounded_with_tracing_on(tmp_path):
    evidence = run_flow(tmp_path / "traced", messages=2_000, trace_memory=True)
    assert evidence["passed"], evidence["checks"]
    assert 0 < evidence["memory"]["tracemalloc_peak_mib"] <= evidence["memory"]["heap_bound_mib"]


def test_kernel_gate_scenarios_are_pinned_by_their_suite_identity():
    first = gate_manifest("a", "kernel_cycle", cycle_team())
    second = gate_manifest("a", "kernel_cycle", cycle_team())
    assert first.sha256 == second.sha256 and first.team_id == second.team_id
    assert first.suite["version"] == "switchboard_kernel_control_v1"
    assert first.episode_key.topology == "kernel_control"
    with pytest.raises(ValueError, match="backpressure cycle"):
        from switchboard.eval.kernel_gate import flow_team

        flow_team(tokens=10, capacity=4)
    assert MailboxBounds().max_messages == 64 and InitialMessage("a", "brief", {}).kind == "brief"
