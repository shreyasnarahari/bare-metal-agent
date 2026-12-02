"""Streaming plan intake: chunk-boundary-proof node extraction, separate error kinds, and the global barrier."""

import json
import random

import pytest

from waypoint.planir import Plan
from waypoint.replay import handler_counting_registry
from waypoint.streaming import NodeStreamExtractor, StreamError, StreamingIntake, StreamingPlannerModel

from waypoint_support import execution_case, planner_for, planning_inputs, run_mode, run_records

PLAN = execution_case("gold_ticket_subtask")["plan"]
PLAN["goal"] = 'Gold "check" \\ café — résumé'  # escapes and multi-byte text cross chunk boundaries
TEXT = json.dumps(PLAN, ensure_ascii=False, indent=1)
ESCAPED = json.dumps(PLAN, ensure_ascii=True)  # \uXXXX escapes instead of raw characters


def extract(chunks):
    extractor = NodeStreamExtractor()
    found = []
    for chunk in chunks:
        found.extend(extractor.feed(chunk))
    extractor.close()
    return found


def expected():
    return list(enumerate(PLAN["nodes"]))


@pytest.mark.parametrize("text", [TEXT, ESCAPED], ids=["raw", "escaped"])
def test_every_two_chunk_split_and_single_characters_give_the_same_nodes(text):
    assert extract([text]) == expected()
    assert extract(list(text)) == expected()
    for cut in range(len(text) + 1):
        assert extract([text[:cut], text[cut:]]) == expected(), cut


def test_randomized_chunk_boundaries():
    generator = random.Random(3)
    for _ in range(200):
        cuts = sorted(generator.sample(range(1, len(TEXT)), generator.randint(1, 40)))
        chunks = [TEXT[a:b] for a, b in zip([0, *cuts], [*cuts, len(TEXT)])]
        assert extract(chunks) == expected()


def test_a_node_is_emitted_only_after_its_closing_brace():
    extractor = NodeStreamExtractor()
    first = json.dumps(PLAN["nodes"][0])
    head = TEXT[: TEXT.index('"nodes"')] + '"nodes": [' + first[:-1]
    assert extractor.feed(head) == []
    assert extractor.feed("}") == [(0, PLAN["nodes"][0])]


@pytest.mark.parametrize("text, code", [
    ('{"nodes": [}', "stream_syntax"),
    ('{"nodes": [{"id": "n1"]}', "stream_syntax"),
    ('{"a": tru}', "stream_syntax"),
    ('{"a": 01}', "stream_syntax"),
    ('{"a": "x"} {"b": 1}', "stream_syntax"),
    ('[1, 2]', "stream_syntax"),
    ('{"a": "bad \\q escape"}', "stream_syntax"),
    ('{"a": "control \u0001"}', "stream_syntax"),
    ('{"a": 1,}', "stream_syntax"),
])
def test_syntax_errors_are_their_own_kind(text, code):
    with pytest.raises(StreamError) as error:
        extract([text])
    assert error.value.code == code


def test_truncation_and_ceilings_are_separate_errors():
    for cut in (1, len(TEXT) // 2, len(TEXT) - 1):
        with pytest.raises(StreamError) as error:
            extract([TEXT[:cut]])
        assert error.value.code == "stream_truncated"
    with pytest.raises(StreamError) as error:
        NodeStreamExtractor(max_node_bytes=64).feed(TEXT)
    assert error.value.code == "stream_too_large"
    with pytest.raises(StreamError) as error:
        NodeStreamExtractor(max_total_bytes=100).feed(TEXT)
    assert error.value.code == "stream_too_large"
    intake = StreamingIntake()
    intake.on_delta(TEXT)
    assert intake.finish(terminal=False).code == "stream_missing_terminal"


def test_the_intake_holds_inert_provisional_nodes_and_promotes_only_committed_ones():
    prepared = []
    intake = StreamingIntake(prepare=lambda node: prepared.append(node.id) or f"charter:{node.id}")
    for character in TEXT:
        intake.on_delta(character)
    assert intake.finish() is None
    assert [item.node.id for item in intake.provisional] == ["n1", "n2", "n3"] and prepared == ["n1", "n2", "n3"]
    assert all(item.record()["provisional"] is True for item in intake.provisional)
    assert not any(hasattr(intake, name) for name in ("run", "dispatch", "execute", "schedule"))
    changed = json.loads(json.dumps(PLAN))
    changed["nodes"][2]["goal"] = "something else"
    kept = intake.promote(Plan.from_dict(changed))
    assert [item.node.id for item in kept] == ["n1", "n2"] and len(intake.discarded) == 1 and intake.state == "committed"
    other = StreamingIntake()
    other.on_delta(TEXT)
    other.finish()
    assert other.discard("plan_invalid") == 3 and other.provisional == () and other.promote(Plan.from_dict(PLAN)) == []


def streaming_planner(turns, *, intakes):
    planner, llama, _ = planner_for(turns, streaming=True)
    planner.model = StreamingPlannerModel(planner.model.service, intake_for=lambda key: intakes.append(StreamingIntake())
                                          or intakes[-1])
    return planner, llama


def test_a_streamed_valid_plan_is_parsed_early_but_commits_only_after_final_checks():
    intakes = []
    planner, llama = streaming_planner([{"plan": "status_valid"}], intakes=intakes)
    task, _, context, budget = planning_inputs("wp_lin_status_01")
    counting, calls = handler_counting_registry("store")
    result = planner.plan(task, registry=counting, context=context, budget=budget, planning_id="pl_stream_ok")
    assert result.outcome.value == "committed" and sum(calls.values()) == 0
    (intake,) = intakes
    assert intake.extractor.emitted == 1 and [item.node.id for item in intake.promote(result.plan)] == ["n1"]
    events = [event for event, _ in result.events]
    assert events.index("planner_attempt") < events.index("plan_committed")


def test_a_streamed_plan_that_fails_final_checks_is_discarded_with_zero_handler_calls():
    intakes = []
    planner, _ = streaming_planner([{"plan": "status_unknown_tool"}] * 3, intakes=intakes)
    task, _, context, budget = planning_inputs("wp_lin_status_01")
    counting, calls = handler_counting_registry("store")
    result = planner.plan(task, registry=counting, context=context, budget=budget, planning_id="pl_stream_bad")
    assert result.outcome.value == "plan_invalid" and sum(calls.values()) == 0
    assert all(intake.extractor.emitted >= 1 for intake in intakes)
    for intake in intakes:
        intake.discard(result.outcome.value)
        assert intake.provisional == () and intake.state == "discarded"


def test_streaming_intake_in_a_dag_run_never_runs_a_node_before_the_barrier(tmp_path):
    run = run_mode(tmp_path, "dag", ["note_ticket_parallel"], streaming=True)
    assert run.results[0].outcome == "success"
    records = run_records(run)
    events = [record["event"] for record in records]
    parsed = [i for i, event in enumerate(events) if event == "node_parsed"]
    assert len(parsed) == 2 and all(records[i]["provisional"] is True for i in parsed)
    commit = events.index("plan_committed")
    assert max(parsed) < commit < events.index("execution_started") < events.index("node_started")
