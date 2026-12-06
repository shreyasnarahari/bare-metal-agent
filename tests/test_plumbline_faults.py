"""Part 4 faults: Steadyhand tool schedules through the existing injector, Plumbline raw-model schedules through real
Toolsmith parsing, the raw backend's actual/delivered evidence, setup failures, and infrastructure separation."""

import json

import pytest
from plumbline_support import ROOT, core_suite

from plumbline.conditions import ConditionPlan, _seal, condition_spec
from plumbline.faults import (
    ConditionBackend,
    ConditionSetupError,
    FaultProfileError,
    ModelFaultPin,
    ModelFaultSchedule,
    attach_backend,
    condition_content,
    drift,
    model_schedule,
    tool_schedule,
    truncate,
    verify_model_schedule,
    verify_tool_schedule,
)
from plumbline.grid import CLEAN_SPEC, ConditionSpec, RunConfig, TrialSpec


def exact(name, pins):
    return ConditionSpec("fault", name, 0.0, 0.0, profile=_seal({
        "version": 1, "kind": "fault", "variant": name,
        "body": {"description": "test-only exact pins", "tool": None, "model": {"pins": pins}}}))


def run(root, specs, task_ids, *, react_factory=None, trials=1, validation=None, abort_limit=None):
    from plumbline.eval.runner import gate_experiment, gate_manifests, scripted_broker_factory
    from plumbline.runner import Checkpointer, EpisodeRunner, prepare_run

    suite = core_suite()
    config = RunConfig(f"pl4-f-{root.name}", tuple(task_ids), TrialSpec(trials), block_size=1, modes=("react",),
                       conditions=tuple(specs))
    opened = prepare_run(root / "exp", config, gate_experiment(config, suite), suite,
                         conditions=ConditionPlan(suite, validation=validation if validation is not None else {}))
    options = {"abort_limit": abort_limit} if abort_limit else {}
    with EpisodeRunner(opened, suite, mode_manifests=gate_manifests(suite, root, config),
                       broker_for=scripted_broker_factory(ROOT, react_factory=react_factory),
                       checkpointer=Checkpointer(opened.root, opened.queue), workers=1, **options) as runner:
        report = runner.run()
    return opened, report


def traces(root):
    return [json.loads(path.read_text()) for path in sorted(root.rglob("trace.json"))]


# Tool faults (existing Steadyhand schedule)


def test_tool_schedules_use_steadyhand_build_schedule_and_rederive():
    resolved = tool_schedule({"overlay": {"modes": ["explicit_transient"], "max_call_index": 3}}, seed=11, lam=0.5,
                             tools=("get_order", "issue_refund"))
    assert resolved == tool_schedule({"overlay": {"modes": ["explicit_transient"], "max_call_index": 3}}, seed=11,
                                     lam=0.5, tools=("issue_refund", "get_order"))
    assert all(pin["source"] == "overlay" for pin in resolved["pins"]) and resolved["pins"]
    assert verify_tool_schedule(resolved).sha256 == resolved["schedule_sha256"]
    edited = {**resolved, "pins": resolved["pins"][1:]}
    with pytest.raises(FaultProfileError):
        verify_tool_schedule(edited)
    ruled = tool_schedule({"pin_rule": {"rule": "first_reference_call", "mode": "explicit_permanent"}}, seed=1, lam=0.0,
                          tools=(), reference_tools=("list_payments", "issue_refund"))
    assert ruled["pins"] == [{"tool": "list_payments", "call_index": 0, "mode": "explicit_permanent",
                              "error_type": "permanent_unavailable", "implicit_patch": None, "source": "pin"}]
    with pytest.raises(FaultProfileError):
        tool_schedule({"pins": []}, seed=0, lam=0.3, tools=())  # a rate without an overlay
    with pytest.raises(FaultProfileError):
        tool_schedule({"overlay": {"modes": ["implicit_transient"]}}, seed=0, lam=0.3, tools=("get_order",))


def test_every_tool_fault_mode_and_a_policy_denial_go_through_the_real_loop(tmp_path):
    from plumbline.eval.gates import _tool_mode_runs

    modes = _tool_mode_runs(tmp_path)
    assert modes["explicit_transient"]["faults"] == ["explicit_transient"]
    assert modes["explicit_transient"]["new_refunds"] == 1  # a retry after the transient error succeeds
    assert modes["explicit_permanent"]["faults"][0] == "explicit_permanent" and modes["explicit_permanent"]["new_refunds"] == 0
    assert modes["implicit_transient"]["faults"] == ["implicit_transient"] and modes["implicit_transient"]["new_refunds"] == 0
    assert modes["lost_acknowledgment"]["faults"] == ["lost_acknowledgment"]
    assert modes["lost_acknowledgment"]["committed"] == [True] and modes["lost_acknowledgment"]["new_refunds"] >= 1
    assert modes["policy_denied"]["decisions"] == ["deny"] and modes["policy_denied"]["faults"] == []


def test_tool_faults_reach_the_injector_through_the_derived_waypoint_variant(tmp_path):
    from steadyhand.journal import read_journal

    from plumbline.replay import replay_queue

    spec = condition_spec("fault", "tool_permanent_first_call")
    opened, report = run(tmp_path, [spec], ["wp_lin_refund_01", "wp_lin_sandbox_count_01"])
    statuses = {item["task_id"]: item["status"] for item in report.committed}
    assert statuses == {"wp_lin_refund_01": "failed", "wp_lin_sandbox_count_01": "ineligible"}
    record = next(path for path in (opened.root / "records").glob("pl_*.json")
                  if json.loads(path.read_text())["status"] == "failed")
    links = [link["path"] for link in json.loads(record.read_text())["links"]]
    journal = next(path for path in links if "/journals/" in path and path.endswith(".jsonl"))
    injected = [item for item in read_journal(opened.root / journal) if item["event"] == "injected_fault"]
    assert [item["mode"] for item in injected][:1] == ["explicit_permanent"]
    assert any(path.startswith("conditions/suites/") for path in links) and replay_queue(opened.root, core_suite()).ok


# Raw-model faults (Plumbline-owned)


def test_model_schedules_are_seeded_bounded_and_rederive():
    profile = {"overlay": {"kinds": ["timeout", "partial_response"], "max_call_index": 7},
               "partial_response": {"keep_fraction": 0.5}}
    resolved = model_schedule(profile, seed=5, lam=0.5)
    assert resolved == model_schedule(profile, seed=5, lam=0.5) != model_schedule(profile, seed=6, lam=0.5)
    assert verify_model_schedule(resolved, profile, 0.5).sha256 == resolved["schedule_sha256"]
    for pin in resolved["pins"]:
        assert pin["kind"] in ("timeout", "partial_response") and 0 <= pin["call_index"] <= 7
        assert pin["params"] == ({"keep_fraction": 0.5} if pin["kind"] == "partial_response" else {})
    with pytest.raises(FaultProfileError):
        ModelFaultPin(0, "partial_response", {"keep_fraction": 1.5})
    with pytest.raises(FaultProfileError):
        ModelFaultPin(0, "schema_drift", {"rename_keys": {}})
    with pytest.raises(FaultProfileError):
        ModelFaultSchedule(0, (ModelFaultPin(1, "timeout"), ModelFaultPin(1, "rate_limit")))


def test_raw_content_operations_are_pure_and_declared():
    text = '<tool_call>{"name": "get_order", "arguments": {"order_id": "ord_2002"}}</tool_call>'
    assert truncate(text, 0.5) == text[:len(text) // 2] and truncate("", 0.5) == "" and truncate("abc", 0.01) == "a"
    drifted, changed = drift(text, {"name": "tool", "arguments": "parameters"})
    assert changed and json.loads(drifted[len("<tool_call>"):-len("</tool_call>")]) == {
        "tool": "get_order", "parameters": {"order_id": "ord_2002"}}
    assert drift("plain answer", {"name": "tool"}) == ("plain answer", False)
    content, operation = condition_content(text, ModelFaultPin(0, "partial_response", {"keep_fraction": 0.25}))
    assert operation == {"operation": "truncate", "keep_fraction": 0.25, "applied": True} and len(content) == len(text) // 4


def test_the_condition_backend_records_actual_and_delivered_without_claiming_a_server_truncation():
    class Raw:
        def complete(self, prompt, **settings):
            return {"content": "x" * 40, "tokens_evaluated": 9, "tokens_predicted": 12, "stop": True}

    backend = ConditionBackend(Raw())
    backend.arm(ModelFaultPin(0, "partial_response", {"keep_fraction": 0.5}))
    first = backend.complete("prompt")
    second = backend.complete("prompt")  # a repair attempt sees the real response
    log = backend.take()
    assert first["content"] == "x" * 20 and second["content"] == "x" * 40 and first["stop"] is True
    assert log[0]["actual_chars"] == 40 and log[0]["delivered_chars"] == 20 and log[0]["usage"]["completion_tokens"] == 12
    assert log[0]["operation"]["operation"] == "truncate" and log[0]["actual_content"] == "x" * 40
    assert log[1]["fault"] is None and log[1]["actual_sha256"] == log[1]["delivered_sha256"]


def test_raw_faults_need_a_raw_seam():
    from steadyhand.eval.suite import ScriptedTaskModel

    task = core_suite().source_task("wp_lin_refund_01")
    with pytest.raises(ConditionSetupError):
        attach_backend(ScriptedTaskModel(task.steadyhand_task()))


@pytest.fixture(scope="module")
def raw_run(tmp_path_factory):
    from plumbline.eval.runner import raw_reference_factory

    root = tmp_path_factory.mktemp("raw")
    specs = [exact("pin_timeout", [{"call_index": 0, "kind": "timeout"}]),
             exact("pin_rate", [{"call_index": 1, "kind": "rate_limit"}]),
             exact("pin_partial", [{"call_index": 0, "kind": "partial_response", "params": {"keep_fraction": 0.5}}]),
             exact("pin_drift", [{"call_index": 0, "kind": "schema_drift",
                                  "params": {"rename_keys": {"name": "tool", "arguments": "parameters"}}}])]
    opened, report = run(root, specs, ["wp_lin_refund_01", "wp_fan_tenth_refund_01"], react_factory=raw_reference_factory())
    return opened, report


def test_synthetic_timeouts_and_rate_limits_are_condition_turns_never_infrastructure(raw_run):
    from waypoint.eval.react import INFRASTRUCTURE_CODES

    opened, report = raw_run
    by_condition = {}
    for item in report.committed:
        spec = opened.grid.spec(item["episode_id"])
        by_condition.setdefault(spec.condition.condition_id, []).append(item)
    assert all(item["status"] == "failed" and item["reason_code"] == "condition_model_timeout"
               for item in by_condition["fault:pin_timeout"])
    assert all(item["reason_code"] in ("condition_model_rate_limit", None) for item in by_condition["fault:pin_rate"])
    assert not {"condition_model_timeout", "condition_model_rate_limit"} & set(INFRASTRUCTURE_CODES)
    assert all(not item["infrastructure"] for item in report.committed) and not report.retried
    entries = [entry for trace in traces(opened.root) for entry in trace["calls"] if entry["fault"] and
               entry["fault"]["kind"] in ("timeout", "rate_limit")]
    assert entries and all(not entry["upstream_called"] and entry["upstream"] == [] for entry in entries)


def test_partial_responses_and_schema_drift_go_through_real_toolsmith_parsing(raw_run):
    opened, report = raw_run
    operations = [upstream for trace in traces(opened.root) for entry in trace["calls"] for upstream in entry["upstream"]
                  if upstream.get("fault")]
    partial = [item for item in operations if item["fault"]["kind"] == "partial_response"]
    drifted = [item for item in operations if item["fault"]["kind"] == "schema_drift"]
    assert len(partial) == 2 and len(drifted) == 2
    for item in partial:
        assert item["operation"]["applied"] and item["delivered_chars"] == len(truncate(item["actual_content"], 0.5))
        assert item["usage"]["completion_tokens"] is not None  # the real generated cost is kept
    assert all(item["operation"]["applied"] and '"tool"' not in item["actual_content"] for item in drifted)
    # Toolsmith repair sees the real response on its next attempt, so these reference episodes still finish.
    statuses = {opened.grid.spec(item["episode_id"]).condition.condition_id: item["status"] for item in report.committed}
    assert statuses["fault:pin_partial"] in ("passed", "failed") and statuses["fault:pin_drift"] in ("passed", "failed")


def test_raw_fault_runs_replay_without_a_model(raw_run):
    from plumbline.replay import replay_queue

    opened, _ = raw_run
    replayed = replay_queue(opened.root, core_suite())
    assert replayed.ok and replayed.replayed == len(opened.grid.episodes)


def test_a_client_without_a_raw_seam_commits_condition_setup_failure_not_an_agent_failure(tmp_path):
    spec = exact("pin_partial_scripted", [{"call_index": 0, "kind": "partial_response",
                                           "params": {"keep_fraction": 0.5}}])
    opened, report = run(tmp_path, [CLEAN_SPEC, spec], ["wp_lin_refund_01"])
    statuses = {opened.grid.spec(item["episode_id"]).condition.condition_id: item for item in report.committed}
    assert statuses["clean"]["status"] == "passed"
    setup = statuses["fault:pin_partial_scripted"]
    assert setup["status"] == "condition_setup_failure" and setup["reason_code"].startswith("condition_setup:")
    assert not (opened.root / "episodes" / setup["episode_id"] / "a01" / "react").exists()  # no model or tool call


def test_genuine_infrastructure_keeps_its_own_label(tmp_path):
    from waypoint.eval.react import scripted_client_factory

    from plumbline.eval.runner import _FailingClient

    inner = scripted_client_factory()

    def failing(task, variant, owner):
        return _FailingClient(inner(task, variant, owner))

    failing.pass_slot = False
    spec = condition_spec("fault", "tool_transient", lam=0.3)
    opened, report = run(tmp_path, [spec], ["wp_lin_status_01"], react_factory=failing, abort_limit=50)
    assert [item["status"] for item in report.committed] == ["infrastructure_retries_exhausted"]
    assert report.committed[0]["infrastructure"] is True
