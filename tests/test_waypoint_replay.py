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
