"""Part 3 ordinary release replay: whole-release re-derivation from step records and read-only run logs with no model,
server, driver, tool, process, fault, socket or database and no write; edits name their field; a live drill rerun is a
separate fault injection, never replay."""

from __future__ import annotations

import json
import socket

import pytest
from telltale.slo import load_slo

from keystone.drills.types import load_drills
from keystone.eval.part3 import control_declaration, control_slo, release_gate
from keystone.eval.records import RunLogError
from keystone.eval.replay import EffectRefused, effects_refused, read_run_records, replay_release
from keystone.release.declaration import ReleaseDeclaration
from keystone.release.gate import ReleaseRecordError, StepStore
from keystone_support import suite

SLO = control_slo(load_slo())
DECLARATION, _ = control_declaration(ReleaseDeclaration.load(), SLO)


@pytest.fixture(scope="module")
def released(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    result = release_gate(root, suite())
    assert result["passed"]
    return root


def test_replay_rederives_every_recorded_decision_without_effects(released, monkeypatch):
    before = {path: path.stat().st_mtime_ns for path in released.rglob("*") if path.is_file()}
    replay = replay_release(released / "steps", "ks3-release-control", declaration=DECLARATION, slo=SLO)
    assert replay["ok"] and replay["writes"] == 0 and set(replay["started"].values()) == {0}
    assert replay["derived"]["decision"] == "accepted" and replay["derived"]["itops"]["units"] == {"baseline": 240,
                                                                                                 "candidate": 240}
    after = {path: path.stat().st_mtime_ns for path in released.rglob("*") if path.is_file()}
    assert before == after


def test_effects_are_refused_while_replay_runs():
    with effects_refused():
        with pytest.raises(EffectRefused):
            socket.create_connection(("127.0.0.1", 9))
        import sqlite3
        import subprocess

        with pytest.raises(EffectRefused):
            sqlite3.connect(":memory:")
        with pytest.raises(EffectRefused):
            subprocess.Popen(["true"])


def test_an_edited_step_or_run_record_names_the_first_difference(released, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(released, copy)
    store = StepStore(copy / "steps", "ks3-release-control")
    path = store.path("decision")
    record = json.loads(path.read_text())
    record["payload"]["verdict"]["status"] = "regression"
    path.write_text(json.dumps(record))
    with pytest.raises(ReleaseRecordError) as error:
        replay_release(copy / "steps", "ks3-release-control", declaration=DECLARATION, slo=SLO)
    assert error.value.code == "record_tampered" and error.value.pointer == "decision/record_sha256"
    from keystone.release.gate import seal_step

    path.write_text(json.dumps(seal_step(record)))  # a consistent record whose decision no longer re-derives
    replay = replay_release(copy / "steps", "ks3-release-control", declaration=DECLARATION, slo=SLO)
    assert not replay["ok"] and replay["first_difference"] == "decision/verdict"
    units = copy / "runs" / "candidate" / "units.jsonl"
    lines = units.read_text().splitlines()
    lines[0] = lines[0].replace('"outcome":"success"', '"outcome":"failure"')
    units.write_text("\n".join(lines) + "\n")
    with pytest.raises(RunLogError) as tampered:
        read_run_records(copy / "runs" / "candidate")
    assert tampered.value.code == "record_tampered"


def test_drill_records_replay_through_the_release_and_a_rerun_is_not_replay(tmp_path):
    from keystone.drills import scenarios as s
    from keystone.drills.runner import DrillRunner
    from keystone.release.gate import ReleaseGate

    specs, _, _ = load_drills()
    record = DrillRunner(tmp_path / "records", "replay", evidence_class="cpu_control").run(
        specs["D7"], s.TamperedBundleControl(tmp_path / "d7"))
    gate = ReleaseGate(DECLARATION, tmp_path / "steps", "ks3-drill-replay", evidence_class="cpu_control",
                       scope="full_release")
    gate.run({"drills": lambda: {"status": "insufficient_evidence", "records": [record]}})
    replay = replay_release(tmp_path / "steps", "ks3-drill-replay", declaration=DECLARATION, slo=SLO,
                            drill_specs=specs)
    assert replay["ok"] and replay["derived"]["drills"] is True
    assert not (tmp_path / "records" / "replay-rerun").exists()  # replay injected nothing and wrote no drill record
