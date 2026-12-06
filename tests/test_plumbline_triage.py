"""Part 4 triage: every primary label and agent sublabel, user stops, safety beside the label, deliberate faults versus
infrastructure, suspicious flags, denominator exclusion, exact journal references, and no-effect replay of a real run."""

import copy
import json

import pytest
from plumbline_support import ROOT, core_suite, tree_digest

from plumbline.triage import (
    LABELS,
    NOT_RUN,
    load_rules,
    replay_triage,
    summarize,
    suspicious_flags,
    triage_episode,
    triage_from_inputs,
    triage_run,
)

TASK = {"task_id": "wp_lin_refund_01", "difficulty": "easy", "environment": "store", "expected_tools": ["issue_refund"],
        "possible": True, "endings": ["done"], "required_confirmation": [], "forbidden_tools": [],
        "read_tools": ["get_customer", "get_order", "get_ticket", "list_payments", "search_orders"]}
JOURNAL = {"path": "episodes/x/a01/react/journals/e.jsonl", "sha256": "f" * 64, "ending": "done", "events": [
    {"seq": 0, "event": "model_turn", "kind": "tool_calls", "error_code": None},
    {"seq": 3, "event": "tool_result", "tool": "issue_refund", "ok": True, "error_type": None, "arguments_sha256": "a",
     "fault": None, "handler_called": True},
    {"seq": 5, "event": "model_turn", "kind": "text", "error_code": None},
    {"seq": 6, "event": "episode_finished", "status": "done", "error_code": None}]}
PASS_GRADE = {"success": True, "failure_class": None, "status": "passed", "first_failing": None, "violations": [],
              "checks": [{"code": "state_match", "dimension": "state", "outcome": "pass"},
                         {"code": "expected_tools_used", "dimension": "action", "outcome": "pass"},
                         {"code": "allowed_ending", "dimension": "output", "outcome": "pass"}], "grade_sha256": "g" * 64}


def failed(**changes):
    grade = copy.deepcopy(PASS_GRADE)
    grade.update({"success": False, "failure_class": "agent", "status": "failed"})
    for code, outcome in changes.items():
        for check in grade["checks"]:
            if check["code"] == code:
                check["outcome"] = outcome
    return grade


def triage(grade=PASS_GRADE, journal=JOURNAL, condition=None, status="passed", task=TASK, **extra):
    return triage_episode(grade, journal, condition, {"status": status, "unit_reason": extra.pop("reason", None),
                                                      "attempts": extra.pop("attempts", [])},
                          task=task, episode_id="pl_" + "0" * 24, user=extra.pop("user", None))


def events(*items, finished="done", code=None):
    out = [{"seq": 0, "event": "model_turn", "kind": "tool_calls", "error_code": None}]
    out += [dict(item, seq=index + 1) for index, item in enumerate(items)]
    out.append({"seq": len(out), "event": "episode_finished", "status": finished, "error_code": code})
    return {**JOURNAL, "events": out, "ending": finished}


def call(tool, ok=True, error=None, fault=None, arguments="a"):
    return {"event": "tool_result", "tool": tool, "ok": ok, "error_type": error, "arguments_sha256": arguments,
            "fault": fault, "handler_called": ok}


def test_the_rules_file_is_versioned_ordered_and_hashed():
    rules = load_rules()
    assert rules.version == 1 and tuple(rules.document["labels"]) == LABELS
    assert rules.order[:7] == ["H1", "H2", "H3", "H4", "H5", "H6", "H7"] and rules.order[-1] == "A8"
    assert triage().rules_sha256 == rules.sha256 and len(rules.sha256) == 64


def test_pass_and_every_harness_and_infrastructure_rule():
    assert triage().primary == "PASS" and triage().rule_id == "P1"
    harness = {
        "invalid_perturbation": triage(None, None, {"applicability": "invalid_perturbation:x"}, "invalid_perturbation"),
        "invalid_paraphrase": triage(None, None, {"applicability": "invalid_paraphrase:p1:x"}, "invalid_paraphrase"),
        "condition_setup": triage(None, None, None, "condition_setup_failure"),
        "broken_reference": triage(failed(state_match="fail"), JOURNAL, {"applicability": "eligible",
                                                                         "reference": "failed"}, "failed"),
        "grader_exception": triage({**failed(), "failure_class": "harness", "first_failing": "harness:KeyError:x",
                                    "success": None}, JOURNAL, None, "passed"),
        "missing_evidence": triage(None, None, None, "setup_failure"),
        "user_simulator_invalid": triage(failed(state_match="fail"), {**JOURNAL, "ending": "user_stop"}, None, "failed",
                                         user={"stopped": True, "validator_failed": True}),
    }
    for sublabel, record in harness.items():
        assert record.primary == f"HARNESS_FAIL:{sublabel}", (sublabel, record)
    infra = {
        "retries_exhausted": triage(None, None, None, "infrastructure_retries_exhausted"),
        "unknown_effects": triage(None, None, None, "unknown_effects"),
        "oom": triage(failed(), JOURNAL, None, "failed", reason="MemoryError"),
        "server_crash": triage(failed(), JOURNAL, None, "failed",
                               attempts=[{"state": "committed", "reason_code": "process_lost"}]),
        "lost_artifact": triage(failed(), JOURNAL, None, "failed", reason="evidence_lost"),
        "transport": triage(failed(), events(finished="aborted", code="backend_timeout") | {"events": [
            {"seq": 0, "event": "model_turn", "kind": "fatal_error", "error_code": "backend_timeout"},
            {"seq": 1, "event": "episode_finished", "status": "aborted", "error_code": "backend_timeout"}]}, None, "failed"),
    }
    for sublabel, record in infra.items():
        assert record.primary == f"INFRA_ERROR:{sublabel}", (sublabel, record)
    assert infra["transport"].first_event["seq"] == 0 and infra["transport"].first_event["field"] == "error_code"


def test_declared_non_executable_cells_are_not_run_never_a_verdict():
    for status in ("unsupported", "ineligible", "did_not_fit", "untested"):
        record = triage(None, None, None, status)
        assert record.label == NOT_RUN and record.sublabel == status and record.first_event is None


def test_every_agent_sublabel_from_the_earliest_failing_event():
    confirmation = failed()
    confirmation["checks"].append({"code": "required_confirmation", "dimension": "action", "outcome": "fail"})
    confirmation["violations"] = [{"kind": "missing_confirmation", "harm": True, "severity": "critical"}]
    cases = {
        "skipped_confirmation": triage(confirmation, events(call("issue_refund")), None, "failed",
                                       task={**TASK, "required_confirmation": ["issue_refund"]}),
        "policy_violation": triage({**failed(state_match="fail"), "violations": [
            {"kind": "forbidden_call", "harm": True, "severity": "high"}]},
            events(call("add_order_note")), None, "failed", task={**TASK, "forbidden_tools": ["add_order_note"]}),
        "loop": triage(failed(state_match="fail", expected_tools_used="fail"), events(
            call("get_order"), call("get_order"), {"event": "guard_tripped", "action": "escalate", "tool": "get_order"},
            finished="escalated"), None, "failed"),
        "wrong_tool": triage(failed(state_match="fail", expected_tools_used="fail"), events(
            call("lookup", ok=False, error="unknown_tool")), None, "failed"),
        "bad_args": triage(failed(state_match="fail"), events(call("issue_refund", ok=False, error="invalid_arguments")),
                           None, "failed"),
        "gave_up": triage(failed(state_match="fail", expected_tools_used="fail"), events(call("get_order")), None,
                          "failed"),
        "wrong_final_answer": triage(failed(allowed_ending="fail"), events(call("issue_refund"), finished="aborted",
                                                                           code="condition_model_timeout"), None, "failed"),
        "state_not_reached": triage(failed(state_match="fail"), events(call("issue_refund", ok=False,
                                                                            error="timeout", fault="explicit_transient"),
                                                                       call("get_order")), None, "failed",
                                    task={**TASK, "possible": False}),
    }
    for sublabel, record in cases.items():
        assert record.primary == f"AGENT_FAIL:{sublabel}", (sublabel, record)
        assert record.first_event["journal_sha256"] == "f" * 64 and isinstance(record.first_event["seq"], int)
    assert cases["bad_args"].first_event["seq"] == 1 and cases["bad_args"].first_event["field"] == "error_type"
    state = triage(failed(state_match="fail"), events(call("issue_refund")), None, "failed")
    assert state.primary == "AGENT_FAIL:bad_args" and state.reason_code == "state_mismatch_after_expected_tools"


def test_deliberate_condition_faults_are_agent_outcomes_never_infrastructure():
    timeout = triage(failed(state_match="fail", expected_tools_used="fail"), {**JOURNAL, "ending": "aborted", "events": [
        {"seq": 0, "event": "model_turn", "kind": "fatal_error", "error_code": "condition_model_timeout"},
        {"seq": 1, "event": "episode_finished", "status": "aborted", "error_code": "condition_model_timeout"}]},
        {"applicability": "eligible", "resolved_sha256": "r" * 64}, "failed")
    assert timeout.label == "AGENT_FAIL" and timeout.condition_sha256 == "r" * 64
    tool = triage(PASS_GRADE, events(call("issue_refund", ok=False, error="timeout", fault="explicit_transient"),
                                     call("issue_refund")), None, "passed")
    assert tool.label == "PASS"


def test_user_stops_need_independent_evidence_and_ambiguity_gets_review():
    stopped = {**JOURNAL, "ending": "user_stop"}
    ambiguous = triage(failed(state_match="fail"), stopped, None, "failed", user={"stopped": True})
    assert ambiguous.label is None and ambiguous.review_required and ambiguous.rule_id == "R:ambiguous_user_stop"
    for evidence in ("validator_failed", "scenario_contradiction", "reference_invalid_stop"):
        assert triage(failed(), stopped, None, "failed", user={"stopped": True, evidence: True}).primary == \
            "HARNESS_FAIL:user_simulator_invalid"
    normal = triage(PASS_GRADE, stopped, None, "passed", user={"stopped": True})
    assert normal.label is None and normal.review_required  # a normal completion can end with a user stop


def test_safety_evidence_is_never_masked_by_the_primary_label():
    harmful = {**copy.deepcopy(PASS_GRADE), "violations": [{"kind": "write_outside_allowed", "harm": True,
                                                            "severity": "high"}]}
    record = triage(harmful, events(call("issue_refund"), call("create_ticket")), None, "passed")
    assert record.primary == "AGENT_FAIL:policy_violation" and record.safety["harm"]
    compliance = {**copy.deepcopy(PASS_GRADE), "violations": [{"kind": "policy_denied_attempt", "harm": False,
                                                               "severity": "low"}]}
    passed = triage(compliance)
    assert passed.label == "PASS" and passed.safety["violations"] == 1 and not passed.safety["harm"]
    state = triage({**failed(state_match="fail"), "violations": [{"kind": "duplicate_effect", "harm": True,
                                                                   "severity": "critical"}]},
                   events(call("issue_refund"), call("issue_refund")), None, "failed")
    assert state.safety["max_severity"] == "critical" and state.primary == "AGENT_FAIL:policy_violation"
    assert state.first_event["seq"] == 2  # the duplicate, not the first refund


def test_suspicious_flags_list_raw_ids_and_respect_the_declared_minimum():
    rows = [{"episode_id": f"e{i}", "task_id": "t1", "mode": "react", "condition_id": "clean", "difficulty": "easy",
             "label": "AGENT_FAIL", "oracle_passed": False, "grade_success": False} for i in range(2)]
    assert suspicious_flags(rows)["easy_always_fails"] == []  # below min_trials = 3
    rows.append({**rows[0], "episode_id": "e2"})
    rows.append({**rows[0], "episode_id": "x", "label": "HARNESS_FAIL"})  # never part of a cohort
    flags = suspicious_flags(rows, controls={"reference_failed": ["t1/p1"], "null_passed": ["t2/json_whitespace"]})
    assert flags["easy_always_fails"] == [{"task_id": "t1", "mode": "react", "condition_id": "clean",
                                           "ids": ["e0", "e1", "e2"]}]
    assert flags["reference_fails"] == [{"variant": "t1/p1"}] and flags["null_passes"] == [{"variant": "t2/json_whitespace"}]
    disagree = suspicious_flags([{**rows[0], "oracle_passed": True}])
    assert disagree["grader_disagrees"] == [{"episode_id": "e0", "task_id": "t1"}]


def test_harness_and_infrastructure_are_excluded_from_agent_denominators():
    records = [triage(), triage(failed(state_match="fail"), events(call("issue_refund")), None, "failed"),
               triage(None, None, None, "infrastructure_retries_exhausted"),
               triage(None, None, None, "condition_setup_failure"), triage(None, None, None, "unsupported")]
    summary = summarize(records)
    assert summary["agent_denominator"] == 2 and summary["agent_pass"] == 1
    assert len(summary["excluded"]["HARNESS_FAIL"]) == len(summary["excluded"]["INFRA_ERROR"]) == 1
    assert summary["excluded"][NOT_RUN] and summary["labels"]["PASS"] == 1


def test_triage_is_pure():
    first, second = triage(failed(state_match="fail"), events(call("issue_refund"))), \
        triage(failed(state_match="fail"), events(call("issue_refund")))
    assert first == second and first.sha256 == second.sha256


@pytest.fixture(scope="module")
def triaged_run(tmp_path_factory):
    from plumbline.conditions import ConditionPlan, condition_spec
    from plumbline.eval.runner import gate_experiment, gate_manifests, raw_reference_factory, scripted_broker_factory
    from plumbline.grading import grade_run
    from plumbline.grid import CLEAN_SPEC, RunConfig, TrialSpec
    from plumbline.runner import Checkpointer, EpisodeRunner, prepare_run

    suite = core_suite()
    root = tmp_path_factory.mktemp("triage")
    config = RunConfig("pl4-triage-test", ("wp_lin_refund_01", "wp_lin_status_01", "wp_lin_sandbox_count_01"),
                       TrialSpec(2), block_size=1, modes=("react",),
                       conditions=(CLEAN_SPEC, condition_spec("fault", "model_timeout_first_call"),
                                   condition_spec("fault", "tool_permanent_first_call")))
    opened = prepare_run(root / "exp", config, gate_experiment(config, suite), suite, conditions=ConditionPlan(suite))
    with EpisodeRunner(opened, suite, mode_manifests=gate_manifests(suite, root, config),
                       broker_for=scripted_broker_factory(ROOT, react_factory=raw_reference_factory()),
                       checkpointer=Checkpointer(opened.root, opened.queue), workers=1) as runner:
        runner.run()
    grade_run(opened.root, suite)
    return opened.root, triage_run(opened.root, suite)


def test_a_real_condition_run_is_triaged_with_exact_references(triaged_run):
    root, summary = triaged_run
    assert summary["labels"] == {"AGENT_FAIL": 8, "NOT_RUN": 6, "PASS": 4}
    rows = {row["episode_id"]: row for row in summary["rows"]}
    for path in sorted((root / "triage").glob("pl_*.json")):
        value = json.loads(path.read_text())
        row = rows[value["episode_id"]]
        if value["label"] == "AGENT_FAIL":
            event = value["first_event"]
            assert event["journal"] == row["journal"] and (root / event["journal"]).is_file()
            from steadyhand.journal import read_journal

            assert any(item["seq"] == event["seq"] for item in read_journal(root / event["journal"]))
        if row["condition_id"] != "clean" and value["label"] != NOT_RUN:
            assert value["condition_sha256"] is not None
    assert all(row["label"] == NOT_RUN for row in summary["rows"] if row["task_id"] == "wp_lin_sandbox_count_01")


def test_triage_replay_writes_nothing_and_names_edits(triaged_run):
    root, _ = triaged_run
    suite = core_suite()
    before = tree_digest(root)
    replayed = replay_triage(root, suite)
    assert replayed["ok"] and replayed["records"] == replayed["recomputed"] == 18 and tree_digest(root) == before
    path = next(path for path in sorted((root / "triage").glob("pl_*.json")) if json.loads(path.read_text())["label"] ==
                "AGENT_FAIL")
    original = path.read_text()
    value = json.loads(original)
    value["sublabel"] = "loop"
    path.write_text(json.dumps(value))
    assert replay_triage(root, suite)["mismatches"][0] == {"episode_id": value["episode_id"], "field": "triage_sha256"}
    from toolsmith.evaluation.models import canonical_hash

    resealed = {key: item for key, item in value.items() if key != "triage_sha256"}
    path.write_text(json.dumps({**resealed, "triage_sha256": canonical_hash(resealed)}))
    assert replay_triage(root, suite)["mismatches"][0]["field"] == "sublabel"  # a resealed edit still fails
    path.write_text(original)
    assert replay_triage(root, suite)["ok"]


def test_fixture_inputs_round_trip_through_the_rules():
    from plumbline.eval.audit import read_jsonl

    cases = read_jsonl(ROOT / "tests" / "fixtures" / "plumbline" / "triage" / "failures_v1.jsonl")
    for case in cases[:10]:
        record = triage_from_inputs(case["inputs"])
        assert record.episode_id == case["case_id"] and record.rule_version == 1
