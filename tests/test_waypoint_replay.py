"""Replay and record security: side-effect-free replay, exact-field tamper detection, strict run journals, manifests,
checkpoints, and secrets never entering records."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from steadyhand.eval.suite import ScriptedTaskModel
from waypoint.eval.react import run_react_baseline, scripted_client_factory
from waypoint.journal import RunJournalError, WaypointRunJournal, read_run_journal
from waypoint.manifest import (
    CheckpointError,
    CheckpointStore,
    RunManifest,
    RunManifestMismatch,
    load_run_manifest,
    open_run_manifest,
    verify_unit_artifacts,
)
from waypoint.replay import UnitReplayMismatch, load_units, replay_run
from waypoint.types import UnitKey, UnitResult

from waypoint_support import manifest, store_ids, suite

IDS = ["wp_lin_refund_01", "wp_fan_largest_note_01", "wp_disc_standard_noop_01", "wp_trap_wrong_owner_01"]


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    root = tmp_path_factory.mktemp("recorded")
    run_react_baseline(suite(), manifest("replay", root, task_ids=IDS), run_dir=root, client_factory=scripted_client_factory())
    return root


@pytest.fixture
def copy(recorded, tmp_path):
    target = tmp_path / "run"
    shutil.copytree(recorded, target)
    return target


def test_replay_needs_no_model_socket_process_or_write(recorded, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("replay must not reach a model, socket, or process")

    monkeypatch.setattr(ScriptedTaskModel, "complete", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(os, "fork", forbidden)
    before = {path: path.stat().st_mtime_ns for path in recorded.rglob("*") if path.is_file()}
    report = replay_run(recorded, suite())
    assert report.ok and report.replayed == report.units == len(load_units(recorded))
    assert {path: path.stat().st_mtime_ns for path in recorded.rglob("*") if path.is_file()} == before


def rewrite_line(path: Path, index: int, change) -> None:
    lines = path.read_text().splitlines()
    record = json.loads(lines[index])
    change(record)
    lines[index] = json.dumps(record, sort_keys=True)
    path.write_text("\n".join(lines) + "\n")


def test_a_tampered_child_journal_fails_at_its_hash(copy):
    journal = sorted((copy / "journals").glob("*.jsonl"))[0]
    journal.write_text(journal.read_text().replace('"status": "done"', '"status": "done" '))
    with pytest.raises(UnitReplayMismatch) as error:
        replay_run(copy, suite())
    assert error.value.field == "journal_sha256"


def test_a_tampered_child_manifest_and_evidence_fail_at_their_hashes(copy):
    manifest_file = sorted((copy / "journals").glob("*.manifest.json"))[0]
    manifest_file.write_text(manifest_file.read_text() + " ")
    with pytest.raises(UnitReplayMismatch) as error:
        replay_run(copy, suite())
    assert error.value.field == "child_manifest_sha256"


def test_a_tampered_unit_result_fails_at_its_result_hash(copy):
    rewrite_line(copy / "units.jsonl", 0, lambda record: record.update(outcome="failure", task_success=False))
    with pytest.raises(UnitReplayMismatch) as error:
        replay_run(copy, suite())
    assert error.value.field == "result_sha256"


def test_a_consistently_forged_unit_result_fails_at_the_forged_field(copy):
    def forge(record):
        result = UnitResult.from_dict(record)
        forged = replace(result, steps=result.steps + 5)
        record.update(steps=forged.steps, result_sha256=forged.result_sha256)

    rewrite_line(copy / "units.jsonl", 0, forge)
    with pytest.raises(UnitReplayMismatch) as error:
        replay_run(copy, suite())
    assert error.value.field == "result_sha256"  # run.jsonl still links the original result
    report = replay_run(copy, suite(), raise_on_mismatch=False)
    assert not report.ok and report.mismatches[0]["field"] == "result_sha256"


def test_tampered_run_journal_seq_and_manifest_fail_exactly(copy):
    rewrite_line(copy / "run.jsonl", 2, lambda record: record.update(seq=7))
    with pytest.raises(RunJournalError) as error:
        replay_run(copy, suite())
    assert error.value.field == "seq" and error.value.seq == 2


def test_a_tampered_task_list_or_manifest_is_refused(copy):
    value = json.loads((copy / "manifest.json").read_text())
    value["task_ids"] = list(reversed(value["task_ids"]))
    (copy / "manifest.json").write_text(json.dumps(value))
    with pytest.raises(RunJournalError) as error:
        replay_run(copy, suite())
    assert error.value.field == "manifest_sha256"


@pytest.mark.parametrize("record, field", [
    ({"event": "mystery"}, "event"),
    ({"event": "run_finished", "run_id": "another", "units": 0, "finished": 0, "outcomes": {}}, "run_id"),
    ({"event": "unit_started", "unit_id": "u_" + "0" * 24, "task_id": "wp_x", "variant": "clean", "repeat": 0, "attempt": 1,
      "run_label": "x", "episode_id": None, "authorization": "Bearer abc"}, "authorization"),
    ({"event": "unit_started", "unit_id": "u_" + "0" * 24, "task_id": "wp_x", "variant": "clean", "repeat": 0, "attempt": 1,
      "run_label": "password=hunter2hunter2", "episode_id": None}, "value"),
    ({"event": "unit_finished", "unit_id": "u_" + "0" * 24, "attempt": 1, "outcome": "success", "task_success": True,
      "reason_code": None, "result_sha256": "0" * 64, "purposes": {}, "replay_verified": True}, "unit_id"),
])
def test_the_run_journal_refuses_bad_records(tmp_path, record, field):
    journal = WaypointRunJournal(tmp_path / "run.jsonl")
    journal.append("run_started", run_id="r", version=1, manifest_sha256="0" * 64, mode="react", units=1)
    with pytest.raises(RunJournalError) as error:
        journal.append(record.pop("event"), **record)
    assert error.value.field == field


def test_the_run_journal_checks_outcome_consistency_and_closes(tmp_path):
    journal = WaypointRunJournal(tmp_path / "run.jsonl")
    journal.append("run_started", run_id="r", version=1, manifest_sha256="0" * 64, mode="react", units=1)
    unit = {"unit_id": "u_" + "1" * 24}
    journal.append("unit_started", **unit, task_id="wp_x", variant="clean", repeat=0, attempt=1, run_label="l", episode_id=None)
    with pytest.raises(RunJournalError) as error:
        journal.append("unit_finished", **unit, attempt=1, outcome="did_not_fit", task_success=False, reason_code="x",
                       result_sha256="0" * 64, purposes={}, replay_verified=True)
    assert error.value.field == "task_success"
    journal.append("unit_finished", **unit, attempt=1, outcome="did_not_fit", task_success=None, reason_code="did_not_fit",
                   result_sha256="0" * 64, purposes={}, replay_verified=True, wall_s=0.0)
    journal.append("run_finished", run_id="r", units=1, finished=1, outcomes={"did_not_fit": 1})
    with pytest.raises(RunJournalError, match="after run_finished"):
        journal.append("run_resumed", run_id="r", manifest_sha256="0" * 64, segment=1, pending=0, done=1)
    assert [r["event"] for r in read_run_journal(tmp_path / "run.jsonl")][-1] == "run_finished"


def test_a_torn_tail_fails_a_strict_read_and_is_trimmed_on_reopen(tmp_path):
    path = tmp_path / "run.jsonl"
    journal = WaypointRunJournal(path)
    journal.append("run_started", run_id="r", version=1, manifest_sha256="0" * 64, mode="react", units=1)
    with path.open("a") as handle:
        handle.write('{"event": "unit_sta')
    with pytest.raises(RunJournalError, match="torn line"):
        read_run_journal(path)
    reopened = WaypointRunJournal(path)
    assert reopened.state.seq == 1
    reopened.append("run_resumed", run_id="r", manifest_sha256="0" * 64, segment=1, pending=1, done=0)
    assert len(read_run_journal(path)) == 2


def test_secrets_never_enter_run_records(tmp_path, monkeypatch):
    secret = "hf-fake-environment-token-0123456789"
    monkeypatch.setenv("HF_TOKEN", secret)
    run_react_baseline(suite(), manifest("secrets", tmp_path, task_ids=IDS[:2], variants=("clean",)), run_dir=tmp_path,
                       client_factory=scripted_client_factory(), secrets=("local-fake-key-abcdef",))
    for path in tmp_path.rglob("*"):
        if path.is_file():
            text = path.read_text(errors="replace")
            assert secret not in text and "local-fake-key-abcdef" not in text, path
    for record in read_run_journal(tmp_path / "run.jsonl"):
        assert not {"messages", "prompt", "reasoning_content", "authorization"} & set(record)


def test_manifest_identity_refuses_changes_but_not_the_local_root(tmp_path):
    built = manifest("identity", tmp_path, task_ids=store_ids(limit=2))
    path = tmp_path / "manifest.json"
    assert open_run_manifest(path, built) == built
    moved = replace(built, local_artifact_root="/elsewhere", created_at="2026-01-01T00:00:00+00:00")
    assert open_run_manifest(path, moved).local_artifact_root == str(tmp_path)  # recorded, not identity
    with pytest.raises(RunManifestMismatch) as error:
        open_run_manifest(path, replace(built, serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 32768}))
    assert error.value.field.startswith("serving")
    with pytest.raises(ValueError, match="total_context"):
        replace(built, serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 16384})
    assert load_run_manifest(path).sha256 == built.sha256
    assert built.configuration_sha256 != replace(built, scheduler={"agent_slots": 9}).configuration_sha256
    assert built.configuration_sha256 == replace(built, run_id="another").configuration_sha256


def test_checkpoints_trim_torn_tails_and_refuse_disagreement(copy):
    manifest_sha = load_run_manifest(copy / "manifest.json").sha256
    with (copy / "units.jsonl").open("a") as handle:
        handle.write('{"event": "unit_result", "unit_')
    store = CheckpointStore(copy, manifest_sha)
    assert len(store.latest()) == len({result.unit_id for result in load_units(copy)})
    checkpoint = json.loads((copy / "checkpoint.json").read_text())
    first = sorted(checkpoint["completed"])[0]
    checkpoint["completed"][first]["result_sha256"] = "f" * 64
    (copy / "checkpoint.json").write_text(json.dumps(checkpoint))
    with pytest.raises(CheckpointError) as error:
        CheckpointStore(copy, manifest_sha)
    assert error.value.field == "result_sha256"
    with pytest.raises(CheckpointError):
        CheckpointStore(copy, "0" * 64)


def test_completed_unit_artifacts_are_verified_before_resume(copy):
    result = load_units(copy)[0]
    verify_unit_artifacts(copy, result)
    (copy / result.journal).unlink()
    with pytest.raises(CheckpointError) as error:
        verify_unit_artifacts(copy, result)
    assert error.value.field == "journal"
    with pytest.raises(CheckpointError):
        run_react_baseline(suite(), manifest("replay", copy, task_ids=IDS), run_dir=copy, client_factory=scripted_client_factory())
    with pytest.raises(CheckpointError) as error:
        verify_unit_artifacts(copy, replace(load_units(copy)[1], replay_verified=False))
    assert error.value.field == "replay_verified"


def test_unit_keys_are_strict():
    good = dict(suite_sha256="0" * 64, task_id="wp_lin_status_01", variant="clean", mode="react", repeat=0,
                model_identity="1" * 64, run_configuration_sha256="2" * 64)
    assert UnitKey(**good).unit_id.startswith("u_") and len(UnitKey(**good).unit_id) == 26
    for change in ({"task_id": "../x"}, {"mode": "magic"}, {"repeat": -1}, {"suite_sha256": "abc"}):
        with pytest.raises(ValueError):
            UnitKey(**{**good, **change})


def test_unit_results_refuse_inconsistent_outcomes():
    base = dict(run_id="r", unit_id="u_" + "0" * 24, task_id="wp_x", shape="linear", environment="store", variant="clean",
                mode="react", repeat=0, attempt=1, reason_code=None, status=None, steps=None, model_calls=None,
                prompt_tokens=None, completion_tokens=None, wall_s=None, duplicate_effects=None)
    UnitResult(**base, outcome="unsupported", task_success=None)
    for outcome, success in (("unsupported", False), ("success", None), ("failure", True), ("budget_exhausted", None)):
        with pytest.raises(ValueError):
            UnitResult(**base, outcome=outcome, task_success=success)
    with pytest.raises(ValueError):
        UnitResult.from_dict({**base, "outcome": "success", "task_success": True, "surprise": 1})


def test_run_manifest_round_trips_strictly(recorded):
    value = json.loads((recorded / "manifest.json").read_text())
    assert RunManifest.from_dict(value).sha256 == load_run_manifest(recorded / "manifest.json").sha256
    with pytest.raises(ValueError):
        RunManifest.from_dict({**value, "extra": 1})
    with pytest.raises(ValueError):
        RunManifest.from_dict({**value, "version": 2})


# Part 2: recorded planner replay and the no-effect proof


@pytest.fixture(scope="module")
def planned(tmp_path_factory):
    """A planning-only run with both profiles: feedback, commit, permission, and a rejected-then-invalid planning."""
    from waypoint.planner import PlanningTask
    from waypoint.replay import handler_counting_registry

    from waypoint_support import case_turns, planner_for, planning_inputs, planning_run

    root = tmp_path_factory.mktemp("planned") / "run"
    registry, counts = handler_counting_registry("store")
    run = planning_run(root, "plan-replay", ["wp_lin_status_01", "wp_lin_refund_01"])
    for case in ("constrained_feedback", "constrained_permission", "constrained_exhausted", "two_stage_first_valid"):
        profile = "two_stage_thinking" if case.startswith("two_stage") else "constrained"
        planner, _, _ = planner_for(case_turns(case), profile=profile)
        task_id = "wp_lin_refund_01" if case == "constrained_permission" else "wp_lin_status_01"
        task, _, context, budget = planning_inputs(task_id)
        run.plan(planner, task, registry=registry, context=context, budget=budget)
    from waypoint_support import plan_fixture

    ref_plan = json.dumps(plan_fixture("valid_ref_write")["plan"])  # a committed candidate with a typed ref
    planner, _, _ = planner_for([{"content": ref_plan}])
    task, _, context, budget = planning_inputs("wp_lin_status_01")
    run.plan(planner, task, registry=registry, context=context, budget=budget, repeat=1)
    run.finish()
    assert sum(counts.values()) == 0  # rejected and accepted plans alike: no tool was touched
    return root


@pytest.fixture
def planned_copy(planned, tmp_path):
    target = tmp_path / "run"
    shutil.copytree(planned, target)
    return target


def _rewrite(path, mutate):
    lines = path.read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    for record in records:
        mutate(record)
    path.write_text("".join(json.dumps(record, sort_keys=True) + "\n" for record in records), encoding="utf-8")


def test_recorded_plannings_replay_identically_without_any_external_effect(planned, monkeypatch):
    from waypoint.replay import replay_planning_run

    def refuse(*args, **kwargs):
        raise AssertionError("replay touched the outside world")

    replay_planning_run(planned, suite())  # warm imports and caches before refusing I/O
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "system", refuse)
    report = replay_planning_run(planned, suite())
    assert report.ok and report.plannings == report.replayed == 5 and report.abandoned == 0
    assert report.outcomes == {"committed": 3, "permission_required": 1, "plan_invalid": 1}


def test_an_edited_candidate_fails_at_its_planner_attempt(planned_copy):
    from waypoint.replay import ReplayMismatch, replay_planning_run

    def edit(record):
        if record["call_index"] == 1 and record["reply"]["content"]:
            record["reply"]["content"] = record["reply"]["content"].replace("ord_2002", "ord_2003")

    _rewrite(planned_copy / "planner_calls.jsonl", edit)
    with pytest.raises(ReplayMismatch) as exc:
        replay_planning_run(planned_copy, suite())
    assert exc.value.event == "planner_attempt" and exc.value.field == "candidate_sha256"


def test_an_edited_ref_in_a_recorded_candidate_fails_at_its_event(planned_copy):
    from waypoint.replay import ReplayMismatch, replay_planning_run

    def edit(record):
        content = record["reply"]["content"]
        if content and '"/result/order_id"' in content:
            record["reply"]["content"] = content.replace('"/result/order_id"', '"/result/customer_id"')

    _rewrite(planned_copy / "planner_calls.jsonl", edit)
    report = replay_planning_run(planned_copy, suite(), raise_on_mismatch=False)
    assert not report.ok and len(report.mismatches) == 1  # only the planning whose candidate held the ref
    assert report.mismatches[0]["event"] == "planner_attempt" and report.mismatches[0]["field"] == "candidate_sha256"


def test_an_edited_diagnostic_or_policy_verdict_fails_at_its_field(planned_copy, tmp_path):
    from waypoint.replay import ReplayMismatch, replay_planning_run

    other = tmp_path / "other"
    shutil.copytree(planned_copy, other)

    def edit_diagnostic(record):
        if record["event"] == "plan_checked" and record["diagnostics"]:
            record["diagnostics"][0]["message"] = "everything is fine"

    _rewrite(planned_copy / "run.jsonl", edit_diagnostic)
    with pytest.raises(ReplayMismatch) as exc:
        replay_planning_run(planned_copy, suite())
    assert exc.value.event == "plan_checked" and exc.value.field == "diagnostics"

    def edit_verdict(record):
        if record["event"] == "policy_preflight" and record["status"] == "ask":
            record["decision"]["verdict"] = "allow"

    _rewrite(other / "run.jsonl", edit_verdict)
    with pytest.raises(ReplayMismatch) as exc:
        replay_planning_run(other, suite())
    assert exc.value.event == "policy_preflight" and exc.value.field == "decision"


def test_a_changed_request_identity_is_never_served(planned_copy):
    from waypoint.replay import ReplayMismatch, replay_planning_run

    def edit(record):
        if record["call_index"] == 0:
            record["request_sha256"] = "0" * 64

    _rewrite(planned_copy / "planner_calls.jsonl", edit)
    with pytest.raises(ReplayMismatch) as exc:
        replay_planning_run(planned_copy, suite())
    assert exc.value.field == "request_sha256"


def test_a_forged_commit_is_refused_by_the_strict_reader(planned_copy):
    def edit(record):
        if record["event"] == "plan_committed":
            record["plan"]["nodes"][0]["args"][0]["literal_json"] = '"ord_9999"'

    _rewrite(planned_copy / "run.jsonl", edit)
    with pytest.raises(RunJournalError) as exc:
        read_run_journal(planned_copy / "run.jsonl")
    assert exc.value.field == "plan"


def test_missing_or_extra_planner_recordings_fail(planned_copy, tmp_path):
    from waypoint.replay import ReplayMismatch, replay_planning_run

    path = planned_copy / "planner_calls.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(ReplayMismatch):
        replay_planning_run(planned_copy, suite())
    extra = tmp_path / "extra"
    shutil.copytree(planned_copy, extra)
    (extra / "planner_calls.jsonl").write_text("\n".join(lines) + "\n" + json.dumps(
        {**json.loads(lines[0]), "planning_id": "pl_orphan", "call_index": 0}) + "\n", encoding="utf-8")
    with pytest.raises(ReplayMismatch) as exc:
        replay_planning_run(extra, suite())
    assert exc.value.field == "planner_calls"


def test_part_1_journals_still_read_and_replay_unchanged(recorded):
    records = read_run_journal(recorded / "run.jsonl")
    assert records[0]["version"] == 1 and not any(record["event"].startswith("plan") for record in records)
    assert replay_run(recorded, suite()).ok


# Execution replay (part 3)


@pytest.fixture(scope="module")
def executed(tmp_path_factory):
    """One dag run with tool-only, subtask, and approved irreversible nodes (control-plane fakes only)."""
    from waypoint_support import execution_case, run_mode

    root = tmp_path_factory.mktemp("executed")
    approvals = execution_case("refund_ref_approval")["approvals"]
    run = run_mode(root, "dag", ["gold_ticket_subtask", "refund_ref_approval", "note_ticket_parallel"],
                   approvals=approvals, run_id="wp3-replay")
    assert all(result.outcome == "success" for result in run.results)
    return run.run_dir


def copied(executed, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(executed, target)
    return target


def rewrite_jsonl(path, change):
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(lines)
    path.write_text("".join(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n" for line in lines), encoding="utf-8")


def test_execution_replay_starts_no_model_process_socket_or_live_episode(executed, monkeypatch):
    import steadyhand.replay
    import waypoint.execution
    from toolsmith.api import ToolsmithService

    def refuse(*args, **kwargs):
        raise AssertionError("replay touched a live path")

    monkeypatch.setattr(ToolsmithService, "chat", refuse)
    monkeypatch.setattr(ToolsmithService, "chat_stream", refuse)
    monkeypatch.setattr(steadyhand.replay, "run_claimed_episode", refuse)
    monkeypatch.setattr(waypoint.execution, "run_claimed_episode", refuse)
    monkeypatch.setattr(waypoint.execution, "run_approved_episode", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    report = replay_run(executed, suite())
    assert report.ok and report.replayed == 3


def test_an_edited_output_artifact_fails_before_any_replayed_call(executed, tmp_path):
    run_dir = copied(executed, tmp_path)
    artifact = next((run_dir / "artifacts").rglob("*.json"))
    artifact.write_bytes(artifact.read_bytes().replace(b'"value"', b'"valuE"'))
    with pytest.raises(Exception, match="artifact"):
        replay_run(run_dir, suite())


def test_an_edited_child_journal_fails_at_its_hash(executed, tmp_path):
    run_dir = copied(executed, tmp_path)
    journal = sorted((run_dir / "journals").glob("*.jsonl"))[0]
    journal.write_text(journal.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(Exception, match="journal"):
        replay_run(run_dir, suite())


@pytest.mark.parametrize("event, field, value", [
    ("ref_resolved", "value_sha256", "0" * 64),
    ("node_ready", "trust", "trusted"),
    ("runtime_policy_decision", "reason_code", "edited"),
    ("node_started", "arguments_sha256", "1" * 64),
])
def test_edited_execution_records_fail_at_the_exact_event_and_field(executed, tmp_path, event, field, value):
    run_dir = copied(executed, tmp_path)

    def change(lines):
        target = next(line for line in lines if line["event"] == event and line.get(field) != value
                      and (event != "node_ready" or line["trust"] == "untrusted"))
        target[field] = value

    rewrite_jsonl(run_dir / "run.jsonl", change)
    with pytest.raises(Exception) as error:
        replay_run(run_dir, suite())
    assert getattr(error.value, "field", None) in (field, "unit_id") or field in str(error.value)


def test_an_edited_solver_reply_or_missing_recording_fails(executed, tmp_path):
    run_dir = copied(executed, tmp_path)

    def change(lines):
        lines[0]["reply"]["content"] = json.dumps({"answer": "edited", "citations": ["n1"]})

    rewrite_jsonl(run_dir / "solver_calls.jsonl", change)
    with pytest.raises(Exception):
        replay_run(run_dir, suite())
    (run_dir / "solver_calls.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(Exception, match="solver"):
        replay_run(run_dir, suite())


@pytest.mark.parametrize("point", ["start:n1", "finished:n1", "start:n2", "solver"])
def test_a_crash_at_any_node_event_resumes_safely_and_never_reruns_done_nodes(tmp_path, monkeypatch, point):
    from waypoint import execution as execution_module
    from waypoint_support import run_mode, run_records

    kind, _, node_id = point.partition(":")
    originals = {"start": execution_module.GraphExecution.started, "finished": execution_module.GraphExecution._record,
                 "solver": execution_module.Finalizer.solve}

    def crash_start(self, item, statuses):
        if item.node_id == node_id:
            raise KeyboardInterrupt(point)
        return originals["start"](self, item, statuses)

    def crash_finished(self, result):
        state = originals["finished"](self, result)
        if result.node_id == node_id:
            raise KeyboardInterrupt(point)
        return state

    def crash_solver(self, **kwargs):
        raise KeyboardInterrupt(point)

    target = {"start": ("started", crash_start), "finished": ("_record", crash_finished)}.get(kind)
    if target is not None:
        monkeypatch.setattr(execution_module.GraphExecution, target[0], target[1])
    else:
        monkeypatch.setattr(execution_module.Finalizer, "solve", crash_solver)
    with pytest.raises(KeyboardInterrupt):
        run_mode(tmp_path, "dag", ["note_ticket_chain"], run_id="wp3-crash")
    monkeypatch.undo()
    for claim in (tmp_path / "run" / "claims").glob("*.claim"):
        claim.unlink()
    run = run_mode(tmp_path, "dag", ["note_ticket_chain"], run_id="wp3-crash")
    assert run.results[0].outcome == "success" and replay_run(run.run_dir, suite()).ok
    records = run_records(run)
    finishes = [r for r in records if r["event"] == "node_finished" and r["outcome"] == "done"]
    for name in ("n1", "n2"):
        episodes = {e["episode_id"] for r in finishes if r["node_id"] == name for e in r["episodes"]}
        assert len(episodes) == 1, (name, episodes)  # every DONE node's child episode ran exactly once
    assert len([r for r in records if r["event"] == "planning_started"]) == 1  # the committed plan was reused


def test_an_unfinished_irreversible_child_is_never_repeated(tmp_path):
    from steadyhand.manifest import build_manifest, create_manifest
    from steadyhand.journal import manifest_path_for
    from steadyhand.recovery import strategy_for
    from waypoint.execution import ToolCallClient, call_id_for, tool_node_messages
    from waypoint.modes import unit_context, unit_security, approver_from
    from waypoint.planir import Plan
    from waypoint.refs import ResolvedInstance
    from waypoint.check import TaskBudget
    from waypoint.execution import EpisodeRunner, ExecutionSetup, InstancePlan, UnknownEffect, run_label_for
    from waypoint.scheduler import LockRequest, WorkItem
    from waypoint.security import TRUSTED
    from waypoint.tasks import store_registry
    from waypoint_support import execution_case

    plan = Plan.from_dict(execution_case("refund_ref_approval")["plan"])
    context = unit_context()
    approver = approver_from(execution_case("refund_ref_approval")["approvals"])
    setup = ExecutionSetup(run_id="r", run_dir=tmp_path, unit_id="u_" + "0" * 24, attempt=1,
                           task=suite().by_id()["wp_lin_check_refund_01"], registry=store_registry(),
                           security=unit_security(context, approver), approver=approver, context=context,
                           budget=TaskBudget.for_steps(5), mode="dag")
    store = suite().fixtures.store("store_v1")
    arguments = {"order_id": "ord_2011", "amount_inr": 200, "reason": "Smaller than listed"}
    instance = ResolvedInstance("n2", "n2", None, arguments, "f" * 64, 10)
    item = WorkItem("n2", "n2", None, 0, LockRequest(), InstancePlan(instance, TRUSTED))
    client = ToolCallClient("issue_refund", arguments, call_id_for("n2"))
    from dataclasses import replace as dc_replace
    from steadyhand.controller import DEFAULT_GUARD_LIMIT, Budgets

    manifest = build_manifest(client.settings(), store_registry(), store, tool_node_messages(plan, plan.nodes[1], instance),
                              budgets=Budgets(max_steps=2, max_prompt_tokens=1, max_completion_tokens=1).as_dict(),
                              guard_limit=DEFAULT_GUARD_LIMIT, run_label=run_label_for(setup, plan, "n2"),
                              recovery_policy=strategy_for("typed_hint").name,
                              security=dc_replace(setup.security, initial_taint=TRUSTED.trust))
    (tmp_path / "journals").mkdir()
    create_manifest(manifest_path_for(tmp_path / "journals" / f"{manifest.episode_id}.jsonl"), manifest)
    with pytest.raises(UnknownEffect):
        EpisodeRunner(setup, store).tool(plan, plan.nodes[1], item)
    assert not (tmp_path / "journals" / f"{manifest.episode_id}.jsonl").exists()  # the call was not attempted again


def test_a_wall_deadline_stop_is_budget_exhausted_and_replays(tmp_path, monkeypatch):
    import waypoint.scheduler as scheduler_module
    from waypoint_support import run_mode, run_records

    original = scheduler_module.GraphScheduler

    class Deadline(original):
        def _collect(self):
            super()._collect()
            if self.states.get("n1") is scheduler_module.NodeState.DONE:
                self.deadline = -1.0  # the wall budget runs out right after n1 (volatile; recorded, never re-derived)

    monkeypatch.setattr(scheduler_module, "GraphScheduler", Deadline)
    run = run_mode(tmp_path, "dag", ["note_ticket_chain"], run_id="wp3-deadline")
    result = run.results[0]
    assert result.outcome == "budget_exhausted" and result.status == "node:skipped"
    skipped = [r for r in run_records(run) if r["event"] == "node_finished" and r["node_id"] == "n2"]
    assert skipped[0]["reason_code"] == "wall_budget_exhausted" and skipped[0]["instances"] == 0
    monkeypatch.setattr(scheduler_module, "GraphScheduler", original)
    assert replay_run(run.run_dir, suite()).ok


def test_streamed_provisional_records_are_re_derived_on_replay(tmp_path):
    from waypoint_support import run_mode

    run = run_mode(tmp_path, "dag", ["note_ticket_parallel"], streaming=True, run_id="wp3-streamed")
    assert replay_run(run.run_dir, suite()).ok

    def change(lines):
        next(line for line in lines if line["event"] == "node_parsed")["node_sha256"] = "2" * 64

    rewrite_jsonl(run.run_dir / "run.jsonl", change)
    with pytest.raises(UnitReplayMismatch) as error:
        replay_run(run.run_dir, suite())
    assert error.value.field == "node_parsed"


# Part 4: monitored repair runs replay from records alone; tampering fails at the exact field; crashes leave 0 or 1 version

from waypoint.replay import ReplayMismatch  # noqa: E402


@pytest.fixture(scope="module")
def repaired(tmp_path_factory):
    from waypoint_support import run_repair

    root = tmp_path_factory.mktemp("wp4-repaired")
    run = run_repair(root, "waypoint", ["trap_resolved_ticket", "judge_pass", "replan_reuse"], run_id="wp4-replay")
    assert [r.outcome for r in run.results] == ["success"] * 3
    return run.run_dir


@pytest.fixture
def repaired_copy(repaired, tmp_path):
    target = tmp_path / "run"
    shutil.copytree(repaired, target)
    return target


def test_repair_replay_starts_no_model_process_socket_or_live_episode(repaired, monkeypatch):
    import steadyhand.replay
    import waypoint.execution
    from toolsmith.api import ToolsmithService

    def refuse(*args, **kwargs):
        raise AssertionError("replay must not call a model, start an episode, a process, or a socket")

    monkeypatch.setattr(ToolsmithService, "chat", refuse)
    monkeypatch.setattr(ToolsmithService, "chat_stream", refuse)
    monkeypatch.setattr(steadyhand.replay, "run_claimed_episode", refuse)
    monkeypatch.setattr(waypoint.execution, "run_claimed_episode", refuse)
    monkeypatch.setattr(waypoint.execution, "run_approved_episode", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    report = replay_run(repaired, suite())
    assert report.ok and report.replayed == 3


def _edit(path, event, mutate, *, nth=0):
    lines = path.read_text(encoding="utf-8").splitlines()
    matches = [i for i, line in enumerate(lines) if json.loads(line)["event"] == event]
    record = json.loads(lines[matches[nth]])
    mutate(record)
    lines[matches[nth]] = json.dumps(record, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return record["seq"]


@pytest.mark.parametrize("event, mutate, field", [
    ("repair_decision", lambda r: r.update(reason_code="replan_from_failure"), "reason_code"),
    ("repair_decision", lambda r: r["excluded"].update(R4="disabled"), "excluded"),
    ("plan_version", lambda r: r["diff"].update(removed=["n1"]), "diff"),
    ("plan_version", lambda r: r.update(failed_nodes=["n2"]), "failed_nodes"),
    ("repair_call", lambda r: r.update(candidate_sha256="0" * 64), "candidate_sha256"),
    ("execution_finished", lambda r: r["model_calls"].update(judge=7), "model_calls"),
])
def test_a_tampered_repair_record_fails_at_its_exact_event_and_field(repaired_copy, event, mutate, field):
    seq = _edit(repaired_copy / "run.jsonl", event, mutate)
    with pytest.raises((ReplayMismatch, UnitReplayMismatch)) as error:
        replay_run(repaired_copy, suite())
    assert error.value.field == field and getattr(error.value, "seq", seq) == seq


def test_a_tampered_reuse_binding_or_artifact_fails(repaired_copy):
    from waypoint.journal import RunJournalError

    _edit(repaired_copy / "run.jsonl", "node_reused", lambda r: r.update(reuse_of="n2"))
    with pytest.raises(RunJournalError) as error:
        replay_run(repaired_copy, suite())
    assert error.value.field in ("result_sha256", "from_execution_id")


def test_tampered_judge_and_repair_recordings_fail_replay(repaired_copy):
    judge = repaired_copy / "judge_calls.jsonl"
    original = judge.read_text(encoding="utf-8")
    judge.write_text(original.replace('\\"pass\\"', '\\"fail\\"'), encoding="utf-8")
    with pytest.raises((ReplayMismatch, UnitReplayMismatch)) as error:
        replay_run(repaired_copy, suite())
    assert error.value.field in ("outcome", "reason_code", "instances", "verdict_sha256", "result_sha256")
    judge.write_text(original, encoding="utf-8")
    calls = repaired_copy / "repair_calls.jsonl"
    calls.write_text("", encoding="utf-8")
    with pytest.raises(Exception, match="repair"):
        replay_run(repaired_copy, suite())


def test_an_edited_checkpoint_prefix_still_fails_after_the_semantic_replay(repaired_copy):
    from waypoint.journal import RunJournalError

    _edit(repaired_copy / "run.jsonl", "repair_checkpoint", lambda r: r.update(journal_prefix_sha256="0" * 64))
    with pytest.raises(RunJournalError) as error:
        replay_run(repaired_copy, suite())
    assert error.value.field == "journal_prefix_sha256"


CRASH_POINTS = [(when, event) for event in ("monitor_verdict", "repair_decision", "repair_call", "plan_version",
                                            "repair_checkpoint") for when in ("before", "after")]


@pytest.mark.parametrize("when, event", CRASH_POINTS)
def test_a_crash_around_every_commit_leaves_zero_or_one_version_and_resumes(tmp_path, monkeypatch, when, event):
    from waypoint import modes as modes_module
    from waypoint_support import run_records, run_repair

    original = modes_module._PlanRunner.append
    state = {"fired": False}

    def crashing(self, name, **fields):
        if name == event and not state["fired"] and when == "before":
            state["fired"] = True
            raise KeyboardInterrupt(f"{when} {event}")
        original(self, name, **fields)
        if name == event and not state["fired"] and when == "after":
            state["fired"] = True
            raise KeyboardInterrupt(f"{when} {event}")

    monkeypatch.setattr(modes_module._PlanRunner, "append", crashing)
    with pytest.raises(KeyboardInterrupt):
        run_repair(tmp_path, "waypoint", ["trap_resolved_ticket"], run_id="wp4-crash")
    monkeypatch.undo()
    records = read_run_journal(tmp_path / "run" / "run.jsonl")
    assert len([r for r in records if r["event"] == "plan_version"]) <= 1  # never a half-applied graft
    for claim in (tmp_path / "run" / "claims").glob("*.claim"):
        claim.unlink()
    run = run_repair(tmp_path, "waypoint", ["trap_resolved_ticket"], run_id="wp4-crash")
    assert run.resumed and run.results[0].outcome == "success" and run.results[0].replay_verified
    records = run_records(run)
    versions = [r for r in records if r["event"] == "plan_version"]
    assert len(versions) == 1 and versions[0]["accepted"]  # exactly one committed version
    assert len([r for r in records if r["event"] == "repair_call"]) == 1
    done = [r for r in records if r["event"] == "node_finished" and r["outcome"] == "done"]
    assert len({e["episode_id"] for r in done for e in r["episodes"]}) == len(done)  # no DONE node ran twice
    assert replay_run(run.run_dir, suite()).ok
