"""The planner: explicit profiles and thinking flags, bounded notes, distinct outcomes, slot leases, and strict records."""

import hashlib
import json
import threading
import time

import pytest

from tidemark.scheduler import SchedulerPlan
from toolsmith.api import APIError, ChatCompletionRequest, ToolsmithService
from toolsmith.evaluation.models import canonical_hash
from waypoint.check import TaskBudget
from waypoint.journal import RunJournalError, WaypointRunJournal, read_run_journal
from waypoint.plan_schema import plan_response_format, plan_schema_sha256
from waypoint.planner import (
    NOTES_PROMPT,
    PLANNING_ONLY_MODE,
    SYSTEM_PROMPT,
    ModelReply,
    Planner,
    PlannerConfig,
    PlannerOutcome,
    PlannerRequestError,
    RuntimeLeaser,
    ToolsmithPlannerModel,
    notes_request,
    plan_request,
    planning_summary,
    prompt_sha256,
)
from waypoint.runtime import WaypointRuntime
from waypoint.tasks import store_registry
from waypoint_support import (
    JsonRenderer,
    case_turns,
    planner_for,
    planner_turns,
    planning_inputs,
    planning_run,
    suite,
)

CASES = planner_turns()["cases"]


def run_case(name, *, leaser=None, streaming=False, **config):
    case = CASES[name]
    planner, llama, renderer = planner_for(case_turns(name), profile=case["profile"], leaser=leaser, streaming=streaming, **config)
    task, registry, context, budget = planning_inputs(case["task_id"])
    events = []
    result = planner.plan(task, registry=registry, context=context, budget=budget, planning_id=f"pl_{name}",
                          sink=lambda event, fields: events.append((event, fields)))
    return result, events, llama, renderer


@pytest.mark.parametrize("name", sorted(CASES))
def test_every_synthetic_protocol_case_has_its_distinct_outcome(name):
    case = CASES[name]
    result, events, llama, _ = run_case(name)
    assert result.outcome.value == case["outcome"]
    assert result.first_plan_valid is case["first_plan_valid"]
    assert result.first_candidate_repaired is case.get("first_candidate_repaired", False)
    assert result.model_calls == case["calls"]
    assert not llama.turns  # every scripted turn was consumed, none extra
    names = [event for event, _ in events]
    assert names[0] == "planning_started" and names[-1] == "planning_finished"
    assert ("plan_committed" in names) == (result.outcome is PlannerOutcome.COMMITTED)
    if "plan_committed" in names:
        assert names.index("plan_committed") > max(i for i, n in enumerate(names) if n == "plan_checked")
    assert result.infrastructure == (result.outcome is PlannerOutcome.PLANNER_UNAVAILABLE)


def test_the_profiles_use_their_intended_thinking_flags_and_closed_requests():
    _, _, llama, renderer = run_case("constrained_first_valid")
    assert [call["enable_thinking"] for call in renderer.calls] == [False]
    assert [call["grammar"] for call in llama.calls] == [True] and all(call["tools"] == [] for call in renderer.calls)
    _, events, llama, renderer = run_case("two_stage_first_valid")
    assert [call["enable_thinking"] for call in renderer.calls] == [True, False]
    assert [call["grammar"] for call in llama.calls] == [False, True]  # notes are unconstrained; the plan is grammar-bound
    attempts = [fields for event, fields in events if event == "planner_attempt"]
    assert [a["stage"] for a in attempts] == ["notes", "plan"] and all(a["purpose"] == "planner" for a in attempts)
    assert attempts[0]["schema_sha256"] is None and attempts[1]["schema_sha256"] == plan_schema_sha256()
    assert attempts[0]["request_sha256"] != attempts[1]["request_sha256"]  # two separately recorded calls

    config = PlannerConfig()
    request = plan_request(config, "Task: x", None, None)
    assert request.tools == [] and request.tool_choice is None and request.response_format == plan_response_format()
    assert request.chat_template_kwargs == {"enable_thinking": False} and request.max_tokens == config.max_plan_tokens
    notes = notes_request(config, "Task: x")
    assert notes.chat_template_kwargs == {"enable_thinking": True} and notes.response_format is None and notes.tools == []


def test_toolsmith_refuses_thinking_with_a_grammar_and_the_planner_never_sends_it():
    service = ToolsmithService(object(), JsonRenderer())
    mixed = plan_request(PlannerConfig(), "Task: x", None, None).model_copy(update={"chat_template_kwargs": {"enable_thinking": True}})
    with pytest.raises(APIError) as exc:
        service.chat(mixed)
    assert exc.value.code == "thinking_with_grammar_unsupported"
    with pytest.raises(PlannerRequestError, match="thinking_with_grammar_unsupported"):
        ToolsmithPlannerModel(service).call(mixed, key=None, id_slot=None, stream=False)


def test_two_stage_notes_are_bounded_and_raw_reasoning_is_never_recorded(tmp_path):
    hidden = "HIDDEN-REASONING-MARKER-7f3a"
    long_notes = "Read the order first. " * 400
    planner, _, renderer = planner_for([{"notes": long_notes, "hidden": hidden}, {"plan": "status_valid"}],
                                       profile="two_stage_thinking", max_notes_chars=500)
    task, registry, context, budget = planning_inputs("wp_lin_status_01")
    run = planning_run(tmp_path / "run", "notes-run", [task.task_id], profile="two_stage_thinking")
    result = run.plan(planner, task, registry=registry, context=context, budget=budget)
    run.finish()
    assert result.outcome is PlannerOutcome.COMMITTED
    bounded = long_notes.strip()[:500]
    stage_two = renderer.calls[1]["messages"][1]["content"]
    assert stage_two.endswith(bounded) and long_notes.strip() not in stage_two
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert hidden not in path.read_text(encoding="utf-8"), path
    attempt = next(r for r in read_run_journal(tmp_path / "run" / "run.jsonl") if r["event"] == "planner_attempt")
    assert attempt["reasoning_sha256"] == hashlib.sha256(hidden.encode()).hexdigest()  # a hash only, never the text
    assert attempt["notes_sha256"] == hashlib.sha256(bounded.encode()).hexdigest()


def test_feedback_rounds_carry_bounded_typed_diagnostics_and_are_distinct_from_repair():
    result, events, _, renderer = run_case("constrained_feedback")
    second = renderer.calls[1]["messages"]
    assert [message["role"] for message in second] == ["system", "user", "assistant", "user"]
    assert "unknown_tool at /nodes/0/tool (node n1)" in second[3]["content"] and "feedback round 1 of 2" in second[3]["content"]
    checked = [fields for event, fields in events if event == "plan_checked"]
    assert [c["accepted"] for c in checked] == [False, True] and [c["round"] for c in checked] == [0, 1]
    assert [a["repair_attempts"] for e, a in events if e == "planner_attempt"] == [0, 0]
    repaired, events, _, _ = run_case("constrained_repaired")
    assert repaired.first_candidate_repaired and not repaired.first_plan_valid and repaired.rounds == 1
    assert [a["repair_attempts"] for e, a in events if e == "planner_attempt"] == [1]  # inside one call, not a feedback round


def test_outcome_accounting_excludes_infrastructure_and_counts_only_unrepaired_first_plans():
    results = [run_case(name)[0] for name in sorted(CASES)]
    summary = planning_summary(results)
    assert summary["plannings"] == len(CASES) and summary["infrastructure"] == 1
    assert summary["semantic"] == len(CASES) - 1
    assert summary["first_plan_valid"] == sum(1 for case in CASES.values() if case["first_plan_valid"]) == 2
    assert summary["first_candidate_repaired"] == 1
    assert set(summary["outcomes"]) == {case["outcome"] for case in CASES.values()}


def test_permission_required_carries_the_exact_requested_grant_and_policy_is_not_feedback():
    result, events, llama, _ = run_case("constrained_permission")
    assert result.outcome is PlannerOutcome.PERMISSION_REQUIRED and result.model_calls == 1
    assert len(result.requested_grants) == 1 and result.requested_grants[0]["tool"] == "issue_refund"
    finished = events[-1][1]
    assert finished["requested_grants"] == [canonical_hash(result.requested_grants[0])]


def test_planner_calls_are_slot_leased_and_pinned():
    runtime = WaypointRuntime(SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=1))
    with runtime:
        result, events, llama, _ = run_case("two_stage_first_valid", leaser=RuntimeLeaser(runtime))
        stats = runtime.stats()
    assert result.outcome is PlannerOutcome.COMMITTED
    assert all(call["id_slot"] is not None for call in llama.calls)
    assert stats["model_calls_by_purpose"] == {"planner": 2} and stats["slots"]["leases"] == 2
    leases = [fields["lease"] for event, fields in events if event == "planner_attempt"]
    assert all(lease is not None and lease["slot_id"] in (0, 1) for lease in leases)


def test_the_streaming_choice_pins_the_slot_through_chat_stream():
    runtime = WaypointRuntime(SchedulerPlan(agent_slots=1, cpu_workers=1, io_threads=1))
    with runtime:
        result, events, llama, _ = run_case("constrained_first_valid", leaser=RuntimeLeaser(runtime), streaming=True)
    assert result.outcome is PlannerOutcome.COMMITTED and llama.calls[0]["id_slot"] == 0 and llama.calls[0]["grammar"]
    attempt = next(fields for event, fields in events if event == "planner_attempt")
    assert attempt["repair_attempts"] == 0 and attempt["grammar_sha256"] is not None


def test_model_call_caps_and_budget_room_end_budget_exhausted():
    runtime = WaypointRuntime(SchedulerPlan(agent_slots=1, cpu_workers=1, io_threads=1), model_call_cap=1)
    with runtime:
        result, events, llama, _ = run_case("two_stage_first_valid", leaser=RuntimeLeaser(runtime))
    assert result.outcome is PlannerOutcome.BUDGET_EXHAUSTED and len(llama.calls) == 1
    assert [fields["status"] for event, fields in events if event == "planner_attempt"] == ["ok", "cap_reached"]

    planner, llama, _ = planner_for([{"plan": "status_valid"}])
    task, registry, context, _ = planning_inputs("wp_lin_status_01")
    tiny = TaskBudget(**{**TaskBudget.for_steps(1).as_dict(), "max_llm_calls": 1})
    result = planner.plan(task, registry=registry, context=context, budget=tiny, planning_id="pl_tiny")
    assert result.outcome is PlannerOutcome.BUDGET_EXHAUSTED and llama.calls == []  # no call without room to answer


class SlowModel:
    """A planner model that records how many calls run at once (never a measurement)."""

    def __init__(self, reply):
        self.reply, self.active, self.peak, self.lock = reply, 0, 0, threading.Lock()

    def call(self, request, *, key, id_slot, stream):
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.02)
        with self.lock:
            self.active -= 1
        return self.reply


def test_purpose_limits_bound_concurrent_planner_calls():
    content = json.dumps(planner_turns()["plans"]["status_valid"])
    reply = ModelReply("ok", content, None, 0, {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}, None, None)
    task, registry, context, budget = planning_inputs("wp_lin_status_01")
    for limit, expected in ((None, 2), ({"planner": 1}, 1)):
        model = SlowModel(reply)
        runtime = WaypointRuntime(SchedulerPlan(agent_slots=2, episode_workers=4, cpu_workers=1, io_threads=1),
                                  purpose_limits=limit)
        planner = Planner(model, PlannerConfig(), model_identity={"profile": "slow"}, leaser=RuntimeLeaser(runtime))
        with runtime:
            results = runtime.run_units(range(4), lambda unit, owner, prepared: planner.plan(
                task, registry=registry, context=context, budget=budget, planning_id=f"pl_c{unit}", owner=owner),
                key=lambda unit: f"plan-{unit}")
        assert all(result.outcome is PlannerOutcome.COMMITTED for result in results)
        assert model.peak == expected and runtime.stats()["purpose_limits"] == (limit or {})
    with pytest.raises(ValueError):
        WaypointRuntime(SchedulerPlan(agent_slots=1), purpose_limits={"planner": 0})


def test_planning_runs_write_strict_records_and_identity(tmp_path):
    planner, _, _ = planner_for(case_turns("constrained_feedback"))
    task, registry, context, budget = planning_inputs("wp_lin_status_01")
    run = planning_run(tmp_path / "run", "plan-run", [task.task_id])
    run.plan(planner, task, registry=registry, context=context, budget=budget)
    assert run.finish() == {"committed": 1}
    records = read_run_journal(tmp_path / "run" / "run.jsonl")
    assert records[0]["mode"] == PLANNING_ONLY_MODE and records[0]["units"] == 0
    committed = next(r for r in records if r["event"] == "plan_committed")
    assert committed["schema_version"] == 1 and committed["parent_sha256"] is None
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    plan_ir = manifest["plan_ir"]
    assert plan_ir["schema_sha256"] == plan_schema_sha256() and plan_ir["planner"]["prompt_sha256"] == prompt_sha256()
    assert len(plan_ir["tool_contracts_sha256"]) == 64 and manifest["mode"] == PLANNING_ONLY_MODE
    calls = [json.loads(line) for line in (tmp_path / "run" / "planner_calls.jsonl").read_text().splitlines()]
    assert [call["call_index"] for call in calls] == [0, 1] and all("reply" in call for call in calls)
    text = (tmp_path / "run" / "run.jsonl").read_text()
    assert SYSTEM_PROMPT[:60] not in text and '"messages"' not in text  # prompts are hashed, never recorded
    with pytest.raises(RuntimeError, match="already finished"):
        planning_run(tmp_path / "run", "plan-run", [task.task_id])


def test_the_run_journal_refuses_broken_planning_records(tmp_path):
    planner, _, _ = planner_for(case_turns("constrained_first_valid"))
    task, registry, context, budget = planning_inputs("wp_lin_status_01")
    events = []
    planner.plan(task, registry=registry, context=context, budget=budget, planning_id="pl_x",
                 sink=lambda event, fields: events.append((event, fields)))

    def journal_with(mutate, upto=None):
        path = tmp_path / f"j{len(list(tmp_path.iterdir()))}.jsonl"
        journal = WaypointRunJournal(path)
        journal.append("run_started", run_id="r", version=1, manifest_sha256="a" * 64, mode=PLANNING_ONLY_MODE, units=0)
        for event, fields in events[:upto]:
            fields = json.loads(json.dumps(fields))
            mutate(event, fields)
            journal.append(event, **fields)
        return journal

    journal_with(lambda event, fields: None)  # the real sequence is valid
    names = [event for event, _ in events]
    committed_at = names.index("plan_committed")

    def bad_hash(event, fields):
        if event == "plan_committed":
            fields["plan"]["goal"] = "edited"

    def no_accept(event, fields):
        if event == "plan_checked":
            fields["accepted"], fields["diagnostic_count"] = False, 1
            fields["diagnostics"] = [{"code": "cycle", "node_id": "n1", "field": "/nodes/0/deps", "message": "x",
                                      "related_nodes": [], "plan_sha256": None, "round": 0}]

    def repaired_and_valid(event, fields):
        if event == "planning_finished":
            fields["first_candidate_repaired"] = True

    def unknown_outcome(event, fields):
        if event == "planning_finished":
            fields["outcome"] = "maybe"

    def forbidden(event, fields):
        if event == "planner_attempt":
            fields["diagnostic"] = None
            fields["prompt"] = "the rendered prompt"

    for mutate, field in ((bad_hash, "plan"), (no_accept, "plan_sha256"), (repaired_and_valid, "first_plan_valid"),
                          (unknown_outcome, "outcome")):
        with pytest.raises(RunJournalError) as exc:
            journal_with(mutate)
        assert exc.value.field == field
    with pytest.raises(RunJournalError):
        journal_with(forbidden)
    with pytest.raises(RunJournalError, match="plannings still open"):
        journal = journal_with(lambda event, fields: None, upto=committed_at)
        journal.append("run_finished", run_id="r", units=0, finished=0, outcomes={})


def test_planner_configuration_is_hashed_validated_and_recorded():
    constrained, two_stage = PlannerConfig(), PlannerConfig(profile="two_stage_thinking")
    assert constrained.sha256 != two_stage.sha256 and two_stage.stages == ("notes", "plan")
    assert PlannerConfig.from_dict(two_stage.as_dict()) == two_stage
    tampered = {**two_stage.as_dict(), "prompt_sha256": "0" * 64}
    with pytest.raises(ValueError, match="prompt"):
        PlannerConfig.from_dict(tampered)
    for bad in ({"feedback_rounds": 9}, {"max_plan_bytes": 10**7}, {"prompt_version": "other"}, {"temperature": -1}):
        with pytest.raises(ValueError):
            PlannerConfig(**bad)


def test_the_shared_prompt_prefix_is_generic():
    names = set(store_registry().names()) | {"run_python", "run_shell"}
    for text in (SYSTEM_PROMPT, NOTES_PROMPT):
        assert not any(name in text for name in names)
        assert "wp_" not in text and "ord_2" not in text
    goals = [task.goal for task in suite().tasks]
    assert not any(goal in SYSTEM_PROMPT for goal in goals)


def test_reply_values_are_sanitized_and_replayable():
    reply = ModelReply("ok", "{}", "a" * 64, 0, {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3}, None, None,
                       ({"elapsed": 1.0},))
    assert ModelReply.from_semantic(reply.semantic()).sha256 == reply.sha256
    assert "attempts" not in reply.semantic()
    with pytest.raises(ValueError):
        ModelReply("weird", None, None, 0, {}, None, None)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "x"}])
    assert request.tool_choice == "auto"  # the planner always overrides it with None


def test_a_secret_like_candidate_is_recorded_without_echoing_it(tmp_path):
    secret_plan = json.loads(json.dumps(planner_turns()["plans"]["status_valid"]))
    secret_plan["nodes"][0]["tool"] = "password=hunter2hunter2"
    planner, _, _ = planner_for([{"content": json.dumps(secret_plan)}, {"plan": "status_valid"}])
    task, registry, context, budget = planning_inputs("wp_lin_status_01")
    run = planning_run(tmp_path / "run", "secret-run", [task.task_id])
    result = run.plan(planner, task, registry=registry, context=context, budget=budget)
    run.finish()
    assert result.outcome is PlannerOutcome.COMMITTED and result.rounds == 2
    records = read_run_journal(tmp_path / "run" / "run.jsonl")  # the strict reader refuses secret-like values
    first = next(r for r in records if r["event"] == "plan_checked")
    assert [d["code"] for d in first["diagnostics"]] == ["secret_like_value"] and first["diagnostic_count"] >= 2
    assert "hunter2" not in (tmp_path / "run" / "run.jsonl").read_text()
    assert not any(r["event"] == "policy_preflight" and r["round"] == 0 for r in records)
