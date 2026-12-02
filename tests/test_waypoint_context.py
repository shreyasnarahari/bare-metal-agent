"""Node-scoped contexts: the charter, no global history, inputs never truncated, and the typed plan recitation."""

import json

import pytest

from steadyhand.journal import read_journal
from tidemark.assembler import PrefixStableSession, SpanRenderer
from tidemark.eval.prefix import ChatMLTemplate
from tidemark.recitation import HEADER, RecitationState, bound
from tidemark.tokenizer import RegexTokenizer
from tidemark.types import ContextConfig
from toolsmith.protocols import QWEN3_PROFILE
from waypoint.context import (
    InputsTooLarge,
    NodeContextFactory,
    PlanRecitation,
    PlanSnapshot,
    node_charter,
    node_inputs,
    output_contract,
)
from waypoint.planir import Plan
from waypoint.refs import ResolvedInstance

from waypoint_support import execution_case, run_mode, run_records

PLAN = Plan.from_dict(execution_case("gold_ticket_subtask")["plan"])
SUBTASK = PLAN.nodes[2]
CUSTOMER = {"customer_id": "cus_206", "name": "Ira", "email": "ira@example.com", "tier": "gold"}


def instance(arguments=None):
    arguments = arguments or {"customer": CUSTOMER, "order_id": "ord_2013"}
    return ResolvedInstance("n3", "n3", None, arguments, "f" * 64, len(json.dumps(arguments)))


def factory():
    config = ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable", tokenizer=RegexTokenizer().identity())
    return NodeContextFactory(config, SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol))


def test_the_charter_holds_only_this_node_its_inputs_and_its_output_contract():
    text = node_charter(PLAN, SUBTASK, instance(), node_inputs(instance()))
    assert SUBTASK.goal in text and "node n3" in text and PLAN.sha256[:12] in text
    assert "effect write" in text and "resource customer:*" in text
    assert json.dumps(CUSTOMER, sort_keys=True) in text and '"opened"' in text
    assert PLAN.nodes[0].goal not in text and PLAN.nodes[1].goal not in text  # other steps are not in the charter
    assert output_contract(SUBTASK) == {"type": "object", "properties": {"opened": {"type": "boolean"}},
                                        "required": ["opened"], "additionalProperties": False}


def test_required_inputs_over_budget_are_refused_never_truncated():
    big = instance({"customer": {**CUSTOMER, "name": "x" * 5000}, "order_id": "ord_2013"})
    with pytest.raises(InputsTooLarge):
        node_charter(PLAN, SUBTASK, big, node_inputs(big), max_input_bytes=1024)


def test_the_plan_recitation_is_typed_bounded_and_deterministic():
    snapshot = PlanSnapshot.of(PLAN, {"n1": "done", "n2": "done", "n3": "running"})
    hook = PlanRecitation(snapshot, "n3", "finish step n3", unresolved_approval=None)
    state = hook(RecitationState(completed_step_count=1, remaining_step_budget=3))
    assert [item.done for item in state.current_plan_items] == [True, True, False]
    assert state.current_plan_items[2].text.startswith("n3 (this step)") and state.next_action == "finish step n3"
    assert state.completed_step_count == 1 and state.remaining_step_budget == 3  # counts are Tidemark's own
    assert hook(RecitationState()).render() == hook(RecitationState()).render()
    bounded, evicted = bound(state, max_items=2, max_item_chars=40, max_handles=1)
    assert len(bounded.current_plan_items) == 2 and evicted and bounded.current_plan_items[-1].text.startswith("n3")
    text = state.render()
    assert text.startswith(HEADER) and "2026" not in text and "Plan:" in text
    assert PlanSnapshot.of(PLAN, {"n1": "done"}).sha256 == PlanSnapshot.of(PLAN, {"n1": "done"}).sha256
    with pytest.raises(ValueError):
        PlanSnapshot(PLAN.sha256, (("n1", "exploded", "g"),))


def test_a_session_with_the_hook_renders_the_plan_in_the_tail_only():
    snapshot = PlanSnapshot.of(PLAN, {"n1": "done", "n2": "done", "n3": "running"})
    session = factory().session(PlanRecitation(snapshot, "n3", "finish step n3"))
    plain = PrefixStableSession(factory().config, factory().renderer)
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "charter"}]
    hooked = session.render(messages, step=0, tools=[], initial_count=2, budget_state={"steps": 0, "max_steps": 4})
    legacy = plain.render(messages, step=0, tools=[], initial_count=2, budget_state={"steps": 0, "max_steps": 4})
    assert hooked.status == legacy.status == "ok"
    assert hooked.messages[:-1] == legacy.messages[:-1]  # only the recitation tail differs
    assert "n3 (this step)" in hooked.messages[-1]["content"] and "n3 (this step)" not in legacy.messages[-1]["content"]


def test_a_subtask_sees_no_global_history_and_its_context_render_replays(tmp_path):
    run = run_mode(tmp_path, "dag", ["gold_ticket_subtask"], context_factory=factory(), node_context=True)
    assert run.results[0].outcome == "success" and run.results[0].replay_verified
    records = run_records(run)
    finished = next(r for r in records if r["event"] == "node_finished" and r["node_id"] == "n3")
    journal = read_journal(run.run_dir / finished["episodes"][0]["journal"])
    opening = journal[0]["messages"]
    assert [m["role"] for m in opening] == ["system", "user"]
    charter = opening[1]["content"]
    assert SUBTASK.goal in charter and PLAN.nodes[0].goal not in charter  # never the planner's view or another step
    assert all("planning" not in m["content"].lower() or "plan " in m["content"] for m in opening)
    renders = [r for r in journal if r["event"] == "context_render"]
    assert renders and all(r["recitation_sha256"] for r in renders)
    started = next(r for r in records if r["event"] == "node_started" and r["node_id"] == "n3")
    assert started["snapshot"] == [["n1", "done"], ["n2", "done"], ["n3", "running"]]
    from waypoint.replay import replay_plan_run

    with pytest.raises(Exception, match="node contexts"):
        replay_plan_run(run.run_dir, run_mode.__globals__["suite"]())
    assert replay_plan_run(run.run_dir, run_mode.__globals__["suite"](), context_factory=factory()).ok
