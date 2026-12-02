"""Monitors: labeled programmatic outcomes, positive controls, the strict judge, verify reads, and verdict records."""

import json

import pytest

from waypoint import monitor as monitor_module
from waypoint.judge import (
    JUDGE_SCHEMA,
    JudgeAnswer,
    JudgeConfig,
    evaluate_judge,
    interpret,
    judge_prompt_sha256,
    judge_request,
)
from waypoint.monitor import (
    MonitorConfig,
    combine_verdict,
    evaluate_postcondition,
    positive_control,
)
from waypoint.planir import Node, Postcondition
from waypoint.planner import ModelReply
from waypoint.replay import replay_run

from waypoint_support import monitor_cases, run_records, run_repair, suite


def events(run, name):
    return [record for record in run_records(run) if record["event"] == name]


@pytest.mark.parametrize("case", monitor_cases()["programmatic"], ids=lambda case: case["id"])
def test_every_labeled_programmatic_postcondition_decides_exactly(case):
    post = Postcondition(**case["post"])
    record = evaluate_postcondition(post, monitor_cases()["output"])
    assert record["holds"] is (case["expected"] == "pass")
    assert record["reason"] == case["reason"]
    if case["expected"] != "pass":
        assert not record["holds"]  # a missing, malformed, or empty selection never passes vacuously


def test_a_failed_positive_control_is_setup_failure_not_a_pass_or_failure(monkeypatch):
    post = Postcondition("equals", "/result/status", '"shipped"', "the order shipped")
    assert positive_control("equals", ("result", "status"), "shipped")
    monkeypatch.setitem(monitor_module.PREDICATES, "equals", lambda selected, expected: "post_not_equal")
    record = evaluate_postcondition(post, monitor_cases()["output"])
    assert record["reason"] == "setup_failure" and not record["holds"]


def test_only_an_exact_pass_from_a_successful_judge_call_passes():
    def reply(status, content):
        return ModelReply(status, content, None, 0, {"prompt_tokens": 1, "completion_tokens": 1}, None, None)

    assert interpret(reply("ok", '{"verdict":"pass"}')) == ("pass", None)
    assert interpret(reply("ok", '{"verdict":"fail"}')) == ("fail", "judge_fail")
    assert interpret(reply("ok", '{"verdict":"pass","why":"x"}')) == ("fail", "judge_output_invalid")
    assert interpret(reply("ok", "pass")) == ("fail", "judge_output_invalid")
    assert interpret(reply("ok", None)) == ("fail", "judge_output_invalid")
    assert interpret(reply("truncated", '{"verdict":"pa')) == ("fail", "judge_truncated")
    assert interpret(reply("invalid_output", "maybe")) == ("fail", "judge_output_invalid")
    assert interpret(reply("cap_reached", None)) == ("fail", "judge_budget_exhausted")
    assert interpret(reply("unavailable", None)) == ("unavailable", "judge_unavailable")  # infrastructure, not semantic


def test_the_judge_request_is_pinned_closed_bounded_and_tool_free():
    config = JudgeConfig()
    request = judge_request(config, "Open a ticket", "a ticket was opened", ["x" * 10_000], ["[call_1] get_order: {}"])
    assert request.tools == [] and request.tool_choice is None and request.temperature == 0.0 and request.seed == 0
    assert request.response_format["json_schema"]["schema"] == JUDGE_SCHEMA and JUDGE_SCHEMA["additionalProperties"] is False
    user = request.messages[1]["content"]
    assert "[truncated]" in user and len(user.encode()) < 3 * config.max_excerpt_bytes  # bounded excerpts only
    assert config.as_dict()["prompt_sha256"] == judge_prompt_sha256()
    assert JudgeConfig.from_dict(config.as_dict()) == config
    with pytest.raises(ValueError):
        JudgeConfig.from_dict({**config.as_dict(), "prompt_sha256": "0" * 64})
    with pytest.raises(ValueError):
        JudgeConfig(prompt_version="judge-v0")


def test_judge_quality_is_measured_only_for_a_real_judge():
    cases = monitor_cases()["judge"]

    def scripted(case):
        answer = case["scripted"]
        if isinstance(answer, dict) and "error" in answer:
            return JudgeAnswer("unavailable", "judge_unavailable", "0" * 64, None, 0)
        if answer == {"verdict": "pass"}:
            return JudgeAnswer("pass", None, "0" * 64, "1" * 64, 1)
        return JudgeAnswer("fail", "judge_fail" if isinstance(answer, dict) else "judge_output_invalid", "0" * 64, "1" * 64, 1)

    plumbing = evaluate_judge(cases, scripted, real_judge=False)
    assert plumbing["evidence"] == "scripted_plumbing" and plumbing["false_pass_rate"] is None
    assert plumbing["counts"] == {"true_pass": 1, "false_pass": 1, "true_reject": 3, "false_reject": 1, "unavailable": 1}
    ambiguous = [row for row in plumbing["rows"] if row["label"] == "ambiguous"]
    assert all(row["kind"] == "true_reject" for row in ambiguous)  # ambiguity is never a pass
    measured = evaluate_judge(cases, scripted, real_judge=True)
    assert measured["false_pass_rate"] == pytest.approx(1 / 4) and measured["false_reject_rate"] == pytest.approx(1 / 2)


def test_node_verdicts_combine_instances_and_hash_their_semantics():
    node = Node.from_dict({"id": "n2", "goal": "g", "kind": "tool", "tool": "get_order", "args": [], "deps": [],
                           "effect": "read", "resource": None, "checks": [], "outputs": [], "post": None,
                           "alternatives": []})

    def instance(name, outcome, reason=None, kind="programmatic"):
        return {"instance_id": name, "outcome": outcome, "check_kind": kind, "reason_code": reason, "programmatic": [],
                "evidence": [], "judge": None, "model_calls": 0, "tool_calls": 0, "usage": {"elapsed_ms": 1.0}}

    passing = combine_verdict("ex_" + "0" * 24, node, 1, [instance("n2.1", "pass"), instance("n2.0", "pass")], None, None)
    assert passing.outcome == "pass" and [item["instance_id"] for item in passing.instances] == ["n2.0", "n2.1"]
    assert all("usage" not in item for item in passing.instances)  # usage is volatile, never hashed
    failing = combine_verdict("ex_" + "0" * 24, node, 1, [instance("n2.0", "pass"), instance("n2.1", "fail", "post_empty")],
                              None, None)
    assert failing.outcome == "fail" and failing.reason_code == "post_empty"
    unavailable = combine_verdict("ex_" + "0" * 24, node, 1, [instance("n2.0", "fail", "post_empty"),
                                                              instance("n2.1", "unavailable", "setup_failure")], None, None)
    assert unavailable.outcome == "unavailable" and unavailable.reason_code == "setup_failure"
    empty = combine_verdict("ex_" + "0" * 24, node, 1, [], None, None)
    assert empty.outcome == "pass" and empty.check_kind == "zero_instances"
    assert failing.sha256 != passing.sha256 and "execution_id" not in failing.record()
    assert MonitorConfig.from_dict(MonitorConfig().as_dict()) == MonitorConfig()


def test_waypoint_monitors_every_node_with_independent_evidence(tmp_path):
    run = run_repair(tmp_path, "waypoint", ["trap_resolved_ticket", "decompose_and"])
    assert [result.outcome for result in run.results] == ["success", "success"]
    verdicts = {(record["execution_id"], record["node_id"]): record for record in events(run, "monitor_verdict")}
    finished = events(run, "node_finished")
    for record in finished:
        verdict = verdicts.get((record["execution_id"], record["node_id"]))
        if record["outcome"] != "done" and not str(record["reason_code"]).startswith("postcondition_failed"):
            assert verdict is None  # a node that never produced an output (skipped, failed execution) has no verdict
            continue
        assert verdict is not None and record["result"]["monitor_ref"] == verdict["verdict_sha256"]
        if record["outcome"] == "done":
            assert record["completion_rule"] == "monitor_pass" and verdict["outcome"] == "pass"
            assert any(item["kind"] == "output" for item in verdict["instances"][0]["evidence"])
    kinds = {(record["node_id"], record["check_kind"]) for record in verdicts.values()}
    assert ("n1", "programmatic") in kinds and ("n3_v2c0", "verify_tool") in kinds  # the write was confirmed by a read
    tool_evidence = [item for record in verdicts.values() if record["node_id"] == "n1" for item in
                     record["instances"][0]["evidence"] if item["kind"] == "tool_result"]
    assert tool_evidence and tool_evidence[0]["journal"].startswith("journals/")
    failed = next(record for record in verdicts.values() if record["outcome"] == "fail")
    assert failed["output"] is not None and failed["reason_code"] == "post_not_equal"  # the observation is kept
    verify = [item for record in verdicts.values() for instance in record["instances"] for item in instance["evidence"]
              if item["kind"] == "verify_tool"]
    assert verify and all(item["tool"] == "get_ticket" for item in verify)
    assert replay_run(run.run_dir, suite()).ok


def test_a_judge_postcondition_calls_the_judge_last_and_counts_it(tmp_path):
    run = run_repair(tmp_path, "waypoint", ["judge_pass"])
    result = run.results[0]
    assert result.outcome == "success" and result.purposes["judge"] == 1
    judged = [record for record in events(run, "monitor_verdict") if record["check_kind"] == "judge"]
    assert len(judged) == 1 and judged[0]["instances"][0]["judge"]["outcome"] == "pass"
    calls = [json.loads(line) for line in (run.run_dir / "judge_calls.jsonl").read_text().splitlines()]
    assert [call["request_sha256"] for call in calls] == [judged[0]["instances"][0]["judge"]["request_sha256"]]
    assert replay_run(run.run_dir, suite()).ok


def test_judge_failures_never_pass_and_unavailability_is_infrastructure(tmp_path):
    failed = run_repair(tmp_path / "fail", "waypoint", ["judge_fail"]).results[0]
    malformed = run_repair(tmp_path / "malformed", "waypoint", ["judge_malformed"])
    down = run_repair(tmp_path / "down", "waypoint", ["judge_unavailable"])
    assert failed.outcome == "failure" and failed.status == "repair:effects_observed"  # the subtask already wrote
    assert malformed.results[0].outcome == "failure"
    malformed_verdict = [r for r in run_records(malformed) if r["event"] == "monitor_verdict" and r["check_kind"] == "judge"]
    assert malformed_verdict[0]["reason_code"] == "judge_output_invalid"
    assert down.results[0].outcome == "infrastructure_retries_exhausted" and down.results[0].task_success is None
    decisions = events(down, "repair_decision")
    assert decisions and all(record["rung"] == "halt" for record in decisions)
    assert replay_run(down.run_dir, suite()).ok


def test_a_failed_verification_read_fails_the_write_and_blocks_repeating_it(tmp_path, monkeypatch):
    from waypoint_support import execution_case

    check = monitor_module.VERIFY_CHECKS["add_order_note"]
    monkeypatch.setitem(monitor_module.VERIFY_CHECKS, "add_order_note",
                        monitor_module.VerifyCheck(check.tool, check.arguments, lambda args, result, seen: False,
                                                   check.rationale))
    run = run_repair(tmp_path, "waypoint", ["note_clean"], cases={"note_clean": execution_case("note_ticket_parallel")})
    verdicts = {record["node_id"]: record for record in events(run, "monitor_verdict")}
    assert verdicts["n1"]["outcome"] == "fail" and verdicts["n1"]["reason_code"] == "verify_failed"
    assert verdicts["n1"]["tool_calls"] == 1 and verdicts["n2"]["outcome"] == "pass"
    (decision,) = events(run, "repair_decision")
    assert decision["rung"] == "R5" and decision["reason_code"] == "effects_observed"  # the write ran: never repeated
    notes = [record for record in events(run, "node_started") if record["node_id"] == "n1"]
    assert len(notes) == 1
    assert replay_run(run.run_dir, suite()).ok


def test_tampering_with_a_verdict_fails_at_the_exact_field(tmp_path):
    from waypoint.journal import RunJournalError, read_run_journal

    run = run_repair(tmp_path, "waypoint", ["trap_wrong_owner"])
    path = run.run_dir / "run.jsonl"
    lines = path.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if '"monitor_verdict"' in line and '"fail"' in line)
    record = json.loads(lines[index])
    record["reason_code"] = "post_missing"
    lines[index] = json.dumps(record, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(RunJournalError) as error:
        read_run_journal(path)
    assert error.value.field == "verdict_sha256"
