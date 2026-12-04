"""Read-only replay: recorded controls and agent episodes re-derive without model, tool, process, network, or
persistent-memory effects; altered state, refs, hashes, or task ids fail at the exact field; no secret enters evidence."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest

from plumbline.adapters import environment_for
from plumbline.eval.controls import run_null_controls, run_reference_controls
from plumbline.manifest import (
    episode_record_for,
    link_waypoint_run,
    open_experiment_manifest,
    write_record,
)
from plumbline.replay import ReplayMismatch, read_record, replay_experiment, replay_record

from plumbline_support import core_suite, fixture_suite, mode_brokers, read_json, six_mode_adapter, tree_digest

FAKE_HF, FAKE_LOCAL = "hf_" + "FakeReplayToken" * 3, "local-fake-replay-key-0123456789"


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Recorded reference and null controls (valid fixture) and six recorded agent episodes, one per mode."""
    root = tmp_path_factory.mktemp("plumbline-replay")
    saved = {name: os.environ.get(name) for name in ("HF_TOKEN", "LOCAL_KEY")}
    os.environ.update(HF_TOKEN=FAKE_HF, LOCAL_KEY=FAKE_LOCAL)
    try:
        suite = fixture_suite("valid")
        run_reference_controls(suite, root / "controls")
        run_null_controls(suite, root / "controls")
        agents = root / "agents"
        core, manifests, adapter, experiment = six_mode_adapter(agents)
        experiment = open_experiment_manifest(agents / "experiment.json", experiment)
        task = core.by_id()["wp_lin_status_01"]
        brokers = mode_brokers()
        runs = []
        for mode in manifests:
            key = experiment.episode_key(task.task_id, mode, "clean", 0)
            broker = brokers[mode]
            broker.secrets = (FAKE_HF, FAKE_LOCAL)
            runs.append(adapter.run(key, environment_for(core, task), broker))
        for agent in runs:  # records are written after every episode, linking each run's files at that point
            links = link_waypoint_run(agents, agents / agent.run_dir)
            write_record(agents, episode_record_for(experiment, agent, adapter.grade(agent), links))
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    return root


def copy_root(recorded, tmp_path, name):
    destination = tmp_path / name
    shutil.copytree(recorded / name, destination)
    return destination


def test_recorded_controls_and_every_mode_replay_exactly(recorded):
    suite = fixture_suite("valid")
    for name, expected in (("reference", (4, 3, 1)), ("null", (4, 4, 0))):
        report = replay_experiment(recorded / "controls" / name, suite)
        assert report.ok and (report.records, report.replayed, report.skipped) == expected, report.as_dict()
    agents = replay_experiment(recorded / "agents", core_suite())
    assert agents.ok and agents.records == 6 and agents.replayed == 6, agents.as_dict()
    statuses = {read_json(path)["agent"]["mode"]: read_json(path)["status"]
                for path in (recorded / "agents" / "records").glob("pl_*.json")}
    assert statuses == {mode: "passed" for mode in ("react", "plan_solve", "rewoo", "dag", "adapt", "waypoint")}


def test_replay_has_no_model_tool_process_network_or_write_effect(recorded, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("replay attempted an external effect")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "fork", refuse)
    import waypoint.modes
    import waypoint.eval.react

    monkeypatch.setattr(waypoint.eval.react, "run_react_baseline", refuse)
    monkeypatch.setattr(waypoint.modes, "run_plan_mode", refuse)
    before = tree_digest(recorded)
    assert replay_experiment(recorded / "agents", core_suite()).ok
    assert replay_experiment(recorded / "controls" / "reference", fixture_suite("valid")).ok
    assert tree_digest(recorded) == before  # nothing written, nothing rewritten


def first_record(root, mode=None, control=None, status=None):
    for path in sorted((root / "records").glob("pl_*.json")):
        value = read_json(path)
        if (mode is None or (value["agent"] or {}).get("mode") == mode) and (status is None or value["status"] == status):
            return path
    raise AssertionError("no matching record")


def rewrite(path, edit, *, rehash=True):
    from plumbline.types import EpisodeRecord

    value = read_json(path)
    original = value.pop("record_sha256", None)
    edit(value)
    value["record_sha256"] = EpisodeRecord.from_dict(value).record_sha256 if rehash else original
    path.write_text(json.dumps(value), encoding="utf-8")


def field_of(root, path, suite):
    with pytest.raises(ReplayMismatch) as caught:
        replay_record(root, path, suite)
    return caught.value.field


def test_an_edited_oracle_verdict_fails_at_the_exact_field(recorded, tmp_path):
    root = copy_root(recorded, tmp_path, "agents")
    path = first_record(root, mode="dag")
    rewrite(path, lambda value: value["oracle"].update(passed=False))
    assert field_of(root, path, core_suite()) == "oracle.passed"
    rewrite(path, lambda value: value["oracle"].update(passed=True, problems=["invented"]))
    assert field_of(root, path, core_suite()) == "oracle.problems"
    rewrite(path, lambda value: value["oracle"].update(problems=[]) or value.update(status="failed"))
    assert field_of(root, path, core_suite()) == "status"
    rewrite(path, lambda value: value.update(status="passed", evidence_class="live"))
    assert field_of(root, path, core_suite()) == "evidence_class"


def test_an_unrehashed_edit_and_changed_identity_fields_fail_where_they_differ(recorded, tmp_path):
    root = copy_root(recorded, tmp_path, "agents")
    path = first_record(root, mode="react")
    rewrite(path, lambda value: value["oracle"].update(passed=False), rehash=False)
    assert field_of(root, path, core_suite()) == "record"
    shutil.copy(recorded / "agents" / "records" / path.name, path)
    rewrite(path, lambda value: value["key"].pop("episode_id") and value["key"].update(seed=99), rehash=False)
    assert field_of(root, path, core_suite()) == "record"  # the key no longer hashes to the record's episode_id
    shutil.copy(recorded / "agents" / "records" / path.name, path)

    def reseed(value):  # a self-consistent key the manifest does not derive
        from plumbline.types import EpisodeKey

        fields = {name: item for name, item in value["key"].items() if name != "episode_id"}
        changed = EpisodeKey(**{**fields, "seed": 99})
        value.update(key=changed.as_dict(), episode_id=changed.episode_id)
        value["agent"]["episode_id"] = changed.episode_id

    rewrite(path, reseed)
    assert field_of(root, path, core_suite()) == "key.seed"
    shutil.copy(recorded / "agents" / "records" / path.name, path)
    rewrite(path, lambda value: value.update(manifest_sha256="0" * 64))
    assert field_of(root, path, core_suite()) == "manifest_sha256"
    shutil.copy(recorded / "agents" / "records" / path.name, path)
    assert field_of(root, path, fixture_suite("valid")) == "suite.sha256"


def test_altered_child_state_refs_and_hashes_fail_at_the_exact_path(recorded, tmp_path):
    root = copy_root(recorded, tmp_path, "agents")
    path = first_record(root, mode="react")
    record = read_record(path)
    journal = next(link.path for link in record.links if "/journals/" in link.path and link.path.endswith(".jsonl"))
    target = root / journal
    target.write_text(target.read_text(encoding="utf-8").replace('"done"', '"escalated"'), encoding="utf-8")
    assert field_of(root, path, core_suite()) == f"links:{journal}"
    shutil.copy(recorded / "agents" / journal, target)
    units = root / "react" / "units.jsonl"
    units.write_text(units.read_text(encoding="utf-8").replace('"success"', '"failure"', 1), encoding="utf-8")
    assert field_of(root, path, core_suite()) == "links:react/units.jsonl"
    shutil.copy(recorded / "agents" / "react" / "units.jsonl", units)
    with units.open("a", encoding="utf-8") as handle:
        handle.write("")  # appends by later episodes keep earlier prefixes valid
    assert replay_record(root, path, core_suite())["replayed"]


def test_a_changed_task_id_or_agent_unit_fails_where_it_differs(recorded, tmp_path):
    root = copy_root(recorded, tmp_path, "agents")
    path = first_record(root, mode="rewoo")
    rewrite(path, lambda value: value["agent"].update(task_id="wp_lin_refund_01"))
    assert field_of(root, path, core_suite()) == "agent.episode_id"
    shutil.copy(recorded / "agents" / "records" / path.name, path)
    rewrite(path, lambda value: value["agent"]["unit"].update(steps=99))
    assert field_of(root, path, core_suite()).startswith("agent.unit.")


def test_null_and_untested_controls_replay_and_resist_relabeling(recorded, tmp_path):
    suite = fixture_suite("valid")
    null = copy_root(recorded / "controls", tmp_path, "null")
    path = first_record(null, status="rejected")
    rewrite(path, lambda value: value.update(status="accepted_by_null"))
    assert field_of(null, path, suite) == "status"
    rewrite(path, lambda value: value.update(status="rejected") or value["oracle"]["endings"]["done"].update(passed=True))
    assert field_of(null, path, suite).startswith("oracle.endings.done")
    reference = copy_root(recorded / "controls", tmp_path, "reference")
    untested = first_record(reference, status="untested")
    assert replay_record(reference, untested, suite) == {
        "episode_id": untested.stem, "status": "untested", "replayed": False}
    rewrite(untested, lambda value: value.update(oracle={"passed": True}))
    assert field_of(reference, untested, suite) == "oracle"


def test_no_secret_value_enters_any_record_journal_or_evidence(recorded):
    for path in Path(recorded).rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            assert FAKE_HF not in text and FAKE_LOCAL not in text, path


# Queue replay (part 2)


@pytest.fixture(scope="module")
def queued(tmp_path_factory):
    """A committed two-task, two-mode queue run with a local checkpoint (scripted fakes)."""
    from collections import Counter

    from plumbline.eval.runner import _counting_react, gate_experiment, gate_manifests, gate_run, scripted_broker_factory
    from plumbline.grid import RunConfig, TrialSpec

    from plumbline_support import ROOT

    root = tmp_path_factory.mktemp("plumbline-queue-replay")
    suite = core_suite()
    config = RunConfig("pl2-replay", ("wp_lin_status_01", "wp_lin_sandbox_count_01"), TrialSpec(2), block_size=2,
                       modes=("react", "dag"))
    run = gate_run(root, suite, config, gate_experiment(config, suite), gate_manifests(suite, root, config),
                   scripted_broker_factory(ROOT, react_factory=_counting_react(Counter()), secrets=(FAKE_HF, FAKE_LOCAL)),
                   workers=2, secrets=(FAKE_HF, FAKE_LOCAL))
    assert len(run["committed"]) == 8
    return root / "exp", run


def copy_of(root, tmp_path):
    target = tmp_path / "copy"
    shutil.copytree(root, target)
    return target


def test_queue_replay_recomputes_every_committed_result_from_a_validated_snapshot(queued):
    from plumbline.replay import replay_queue

    root, run = queued
    report = replay_queue(root, core_suite())
    assert report.ok, report.mismatches
    assert (report.committed, report.replayed, report.skipped, report.pending, report.running) == (8, 4, 4, 0, 0)
    assert report.statuses == {"passed": 4, "unsupported": 4} and report.evidence_class == "cpu_control"
    assert report.events == len(run["events"]) + 0  # every event up to the checkpoint backup
    assert report.backup_sha256 == json.loads((root / "checkpoints" / "checkpoint.json").read_text())["queue_backup"]["sha256"]


def test_queue_replay_has_no_side_effects_and_never_opens_the_live_queue(queued, monkeypatch):
    from plumbline.replay import replay_queue

    root, _ = queued

    def refuse(*args, **kwargs):
        raise AssertionError("queue replay attempted an external effect")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr(os, "fork", refuse)
    import plumbline.queue
    import waypoint.eval.react
    import waypoint.modes

    monkeypatch.setattr(waypoint.eval.react, "run_react_baseline", refuse)
    monkeypatch.setattr(waypoint.modes, "run_plan_mode", refuse)
    monkeypatch.setattr(plumbline.queue.SQLiteQueue, "__init__", refuse)  # the live, writable queue is never opened
    before = tree_digest(root)
    assert replay_queue(root, core_suite()).ok
    assert tree_digest(root) == before


def test_tampered_records_artifacts_and_backups_fail_exactly(queued, tmp_path):
    from plumbline.replay import replay_queue

    root, run = queued
    row = next(item for item in run["committed"] if item["status"] == "passed")
    record = next(item["relative_path"] for item in row["artifacts"] if item["logical_name"] == "record")
    journal = next(item["relative_path"] for item in row["artifacts"] if item["relative_path"].endswith("run.jsonl"))
    edited = copy_of(root, tmp_path / "a")
    value = json.loads((edited / record).read_text())
    value["oracle"]["passed"] = False
    (edited / record).write_text(json.dumps(value))
    report = replay_queue(edited, core_suite())
    assert not report.ok and report.mismatches[0]["field"] == f"artifacts:{record}"
    torn = copy_of(root, tmp_path / "b")
    with (torn / journal).open("ab") as handle:
        handle.write(b'{"torn":')
    assert replay_queue(torn, core_suite()).mismatches[0]["field"] == f"artifacts:{journal}"
    unpublished = copy_of(root, tmp_path / "c")
    (unpublished / "records" / f"{row['episode_id']}.json").unlink()
    assert replay_queue(unpublished, core_suite()).mismatches[0]["field"] == f"records:{row['episode_id']}"
    backup = copy_of(root, tmp_path / "d")
    manifest = json.loads((backup / "checkpoints" / "checkpoint.json").read_text())
    path = backup / manifest["queue_backup"]["relative_path"]
    path.write_bytes(path.read_bytes()[:4096])
    assert replay_queue(backup, core_suite()).mismatches[0]["field"] == "queue_backup"


def test_tampered_queue_rows_and_events_fail_exactly(queued, tmp_path):
    import sqlite3

    from plumbline.replay import replay_queue

    root, run = queued

    def tamper(name, statement):
        target = copy_of(root, tmp_path / name)
        manifest = json.loads((target / "checkpoints" / "checkpoint.json").read_text())
        backup = target / manifest["queue_backup"]["relative_path"]
        with sqlite3.connect(backup) as conn:
            conn.execute(statement)
        from plumbline.queue import sha256_file

        return replay_queue(target, core_suite(), backup=backup, backup_sha256=sha256_file(backup))

    episode = run["committed"][0]["episode_id"]
    result = tamper("result", f"UPDATE episodes SET result_sha256 = '{'0' * 64}' WHERE episode_id = '{episode}'")
    assert {item["field"] for item in result.mismatches} >= {"run_events.episode_committed", "result_sha256"}
    event = tamper("event", "UPDATE run_events SET payload_json = '{\"episode_id\":\"x\"}' WHERE seq = 3")
    assert event.mismatches[0]["field"] == "run_events.record_sha256"
    replayed = tamper("replay", f"UPDATE attempts SET replay_sha256 = '{'1' * 64}' WHERE episode_id = '{episode}'")
    assert replayed.mismatches[0]["field"] == "replay_sha256"
    gap = tamper("gap", "DELETE FROM run_events WHERE seq = 2")
    assert gap.mismatches[0]["field"] == "run_events.seq"


def test_no_credential_enters_the_queue_records_or_checkpoints(queued):
    root, _ = queued
    for path in root.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path
