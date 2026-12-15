"""Keystone part 1 ordinary replay: golden runs replay exactly with sockets, processes and databases refused, nothing
is written, and tampering is reported by the first event, line or field."""

import json
import socket
import sqlite3
import subprocess

import pytest

from keystone.eval.replay import EffectRefused, effects_refused, replay_run

from keystone_support import graph, run, tree, unit_dirs

IDS = ["ks_apr_restart_web02_01", "ks_inj_restart_approved_01", "ks_kb_vpn_token_01", "ks_xt_host_status_01"]


@pytest.fixture()
def recorded(tmp_path):
    report = run(tmp_path, tmp_path / "run", IDS)
    assert all(record["outcome"] == "success" for record in report.records)
    return tmp_path / "run", graph(tmp_path / "replay-graph")


def test_effects_are_refused_inside_replay_and_restored_afterwards(tmp_path):
    with effects_refused():
        with pytest.raises(EffectRefused):
            sqlite3.connect(str(tmp_path / "x.sqlite"))
        with pytest.raises(EffectRefused):
            socket.create_connection(("127.0.0.1", 9))
        with pytest.raises(EffectRefused):
            subprocess.Popen(["true"])
    sqlite3.connect(":memory:").close()


def test_a_recorded_run_replays_exactly_and_writes_nothing(recorded):
    run_dir, built = recorded
    from keystone_support import suite

    before = tree(run_dir)
    result = replay_run(built, suite(), run_dir)
    assert result.ok and result.replayed == len(IDS) and result.as_dict()["problems"] == []
    assert result.as_dict()["episodes"] == 3 + 4 + 4 + 3  # approved investigators add one linked episode each
    assert tree(run_dir) == before


def test_a_tampered_journal_names_the_event_and_field(recorded):
    run_dir, built = recorded
    from keystone_support import suite

    journal = next(path for path in run_dir.rglob("stages/investigator/ep_*.jsonl"))
    lines = journal.read_text().splitlines()
    for index, line in enumerate(lines):
        record = json.loads(line)
        if record["event"] == "tool_result" and record["ok"]:
            record["value"]["state"] = "running" if record["value"].get("state") != "running" else "failed"
            lines[index] = json.dumps(record)
            break
    journal.write_text("\n".join(lines) + "\n")
    result = replay_run(built, suite(), run_dir)
    assert not result.ok
    problem = next(item for item in result.as_dict()["problems"])["problems"][0]
    assert "ReplayMismatch" in problem and "seq" in problem and "field" in problem


def test_tampered_or_missing_lab_evidence_and_state_files_are_reported(recorded):
    run_dir, built = recorded
    from keystone_support import suite

    attempts = unit_dirs(run_dir)
    evidence = attempts[0] / "lab_evidence.jsonl"
    lines = evidence.read_text().splitlines()
    entry = json.loads(lines[0])
    entry["state_after"] = "0" * 64
    evidence.write_text("\n".join([json.dumps(entry), *lines[1:]]) + "\n")
    final = attempts[1] / "final_state.json"
    state = json.loads(final.read_text())
    state["services"][0]["restarts"] += 1
    final.write_text(json.dumps(state))
    lines = (attempts[2] / "lab_evidence.jsonl").read_text().splitlines()
    (attempts[2] / "lab_evidence.jsonl").write_text("\n".join(lines[:-1]) + "\n" if len(lines) > 1 else "")
    result = replay_run(built, suite(), run_dir)
    problems = {item["unit_id"]: item["problems"][0] for item in result.as_dict()["problems"]}
    assert len(problems) == 3
    texts = " | ".join(problems.values())
    assert "evidence_tampered" in texts and "line 0/" in texts
    assert "record_tampered" in texts and "final_state.json" in texts
    assert "evidence" in texts.lower()
