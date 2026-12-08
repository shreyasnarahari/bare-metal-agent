"""Switchboard part 1 run contract: team manifest identity and resume refusal, team spec validation, the strict
hash-chained team journal (torn tails, tampering, secrets), and checkpoint verification at exact fields."""

import json
import shutil

import pytest

from switchboard.agents import AgentBudget
from switchboard.checkpoint import CheckpointError, checkpoint_sha256, load_checkpoint
from switchboard.journal import (
    TeamJournal,
    TeamJournalError,
    TeamJournalState,
    first_difference,
    iter_team_journal,
    semantic,
    trim_torn_tail,
    verify_team_journal,
)
from switchboard.manifest import (
    AgentSpec,
    InitialMessage,
    TeamManifest,
    TeamManifestMismatch,
    TeamSpec,
    load_team_manifest,
    open_team_manifest,
    schema_versions,
)
from switchboard.replay import JOURNAL_FILE, MANIFEST_FILE, run_team
from switchboard.types import TEAM_JOURNAL_VERSION, TEAM_MANIFEST_VERSION, SwitchboardError, Unsupported
from switchboard_support import FAKE_HF, FAKE_LOCAL, lead_team, manifest_for, registry


def test_the_manifest_pins_identity_and_names_the_first_mismatch_on_reopen(tmp_path):
    spec = lead_team(2)
    manifest = manifest_for(spec, serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 32768})
    path = tmp_path / MANIFEST_FILE
    assert open_team_manifest(path, manifest) == manifest
    again = manifest_for(spec, serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 32768})
    assert open_team_manifest(path, again).sha256 == manifest.sha256  # created_at is not identity
    assert load_team_manifest(path).team_id == manifest.team_id
    changed = manifest_for(lead_team(2, max_running=2),
                           serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 32768})
    with pytest.raises(TeamManifestMismatch) as error:
        open_team_manifest(path, changed)
    assert error.value.field == "team/max_running"
    other_model = manifest_for(spec, model={"profile": "qwen3", "gguf_sha256": "a" * 64},
                               serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 32768})
    with pytest.raises(TeamManifestMismatch) as error:
        open_team_manifest(path, other_model)
    assert error.value.field.startswith("model/")
    assert other_model.team_id != manifest.team_id and other_model.episode_key.model_hash != manifest.model_sha256


def test_the_manifest_validates_versions_context_topology_evidence_and_slugs():
    spec = lead_team(1)
    assert manifest_for(spec).versions == schema_versions() == {
        "manifest": TEAM_MANIFEST_VERSION, "journal": TEAM_JOURNAL_VERSION, "message": 1, "checkpoint": 1,
        "artifact": None, "ledger": None}
    with pytest.raises(SwitchboardError, match="total_context"):
        manifest_for(spec, serving={"per_slot_context": 16384, "total_slots": 2, "total_context": 16384})
    with pytest.raises(Unsupported, match="pinned supervised"):
        manifest_for(spec, topology="orchestrator")
    with pytest.raises(SwitchboardError, match="evidence_class"):
        manifest_for(spec, evidence_class="model_score")
    with pytest.raises(SwitchboardError, match="slug"):
        manifest_for(spec, local_root_slug="/content/switchboard")
    value = manifest_for(spec).as_dict()
    with pytest.raises(SwitchboardError, match="unexpected"):
        TeamManifest.from_dict({**value, "extra": 1})
    with pytest.raises(SwitchboardError, match="versions"):
        TeamManifest.from_dict({**value, "versions": {**value["versions"], "ledger": 1}})


def test_team_specs_are_closed_and_secret_free():
    lead = AgentSpec("lead", "lead", None, "lead")
    with pytest.raises(SwitchboardError, match="exactly one root"):
        TeamSpec((lead, AgentSpec("other", "lead", None, "lead")), (InitialMessage("lead", "brief", {}),))
    with pytest.raises(SwitchboardError, match="precede"):
        TeamSpec((AgentSpec("w", "worker", "lead", "echo"), lead), (InitialMessage("lead", "brief", {}),))
    with pytest.raises(SwitchboardError, match="registered agents"):
        TeamSpec((lead,), (InitialMessage("ghost", "brief", {}),))
    with pytest.raises(SwitchboardError, match="initial messages"):
        InitialMessage("lead", "ack", {})
    with pytest.raises(SwitchboardError):
        AgentSpec("w", "worker", "lead", "echo", {"prompt": "private"})
    with pytest.raises(SwitchboardError):
        AgentSpec("w", "worker", "lead", "echo", {"note": "token=abcdef123456"})
    with pytest.raises(SwitchboardError, match="max_running"):
        TeamSpec((lead,), (InitialMessage("lead", "brief", {}),), max_running=65)
    with pytest.raises(SwitchboardError, match="deadline"):
        TeamSpec((lead,), (InitialMessage("lead", "brief", {}),), team_timeout_s=float("inf"))
    spec = TeamSpec((lead, AgentSpec("w", "worker", "lead", "echo", {}, AgentBudget(max_steps=3))),
                    (InitialMessage("lead", "brief", {"x": 1}),))
    assert TeamSpec.from_dict(json.loads(json.dumps(spec.as_dict()))) == spec
    assert spec.agent("w").manifest_sha256 != spec.agent("lead").manifest_sha256


@pytest.fixture
def finished(tmp_path):
    spec = lead_team(2, checkpoint_every=2)
    manifest = manifest_for(spec)
    run_team(tmp_path / "run", manifest, registry(), secrets=(FAKE_HF, FAKE_LOCAL), timeout=60)
    return tmp_path / "run", manifest


def rewrite(path, index, change):
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[index])
    change(record)
    lines[index] = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_the_journal_is_strict_contiguous_and_semantic(finished):
    run_dir, manifest = finished
    path = run_dir / JOURNAL_FILE
    state = verify_team_journal(path)
    assert state.finished and state.team_id == manifest.team_id and state.manifest_sha256 == manifest.sha256
    records = list(iter_team_journal(path))
    assert records[0]["event"] == "run_started" and records[-1]["event"] == "run_finished"
    assert [record["seq"] for record in records] == list(range(len(records)))
    assert {"agent_registered", "agent_state", "message_enqueued", "message_delivered", "message_deduplicated",
            "scheduler_decision", "checkpoint", "run_finished"} <= {record["event"] for record in records}
    assert first_difference(records[3], {**records[3], "recorded_at": "2030-01-01T00:00:00Z"}) is None
    assert first_difference(records[3], {**records[3], "role": "lead"}) == "role"
    assert "recorded_at" not in semantic(records[3])


@pytest.mark.parametrize("index_from_end, mutate, field", [
    (2, lambda r: r.update(seq=r["seq"] + 1), "seq"),
    (-1, lambda r: r.update(event="run_paused"), "event"),
    (-1, lambda r: r.update(bonus=1), "bonus"),
    (-1, lambda r: r.update(recorded_at="yesterday"), "recorded_at"),
])
def test_tampered_records_fail_at_the_exact_seq_and_field(finished, index_from_end, mutate, field):
    run_dir, _ = finished
    path = run_dir / JOURNAL_FILE
    lines = path.read_text().splitlines()
    index = len(lines) - index_from_end if index_from_end > 0 else len(lines) + index_from_end
    rewrite(path, index, mutate)
    with pytest.raises(TeamJournalError) as error:
        verify_team_journal(path)
    assert error.value.field == field and error.value.seq == index


def test_state_invariants_are_enforced_by_the_reader(finished):
    run_dir, _ = finished
    path = run_dir / JOURNAL_FILE
    lines = path.read_text().splitlines()
    state_index = next(i for i, line in enumerate(lines) if '"event":"agent_state"' in line and '"to":"running"' in line)
    rewrite(path, state_index, lambda r: r.update(to="completed"))  # running is reached from runnable only
    with pytest.raises(TeamJournalError) as error:
        verify_team_journal(path)
    assert error.value.seq == state_index and error.value.field == "to"


def test_a_torn_tail_is_refused_strictly_and_trimmed_only_on_reopen(finished, tmp_path):
    run_dir, _ = finished
    copy = tmp_path / "torn.jsonl"
    data = (run_dir / JOURNAL_FILE).read_bytes()
    copy.write_bytes(data + b'{"event":"message_enqueued","seq":')
    with pytest.raises(TeamJournalError) as error:
        verify_team_journal(copy)
    assert error.value.field == "line"
    assert trim_torn_tail(copy) and copy.read_bytes() == data and not trim_torn_tail(copy)


def test_forbidden_keys_and_secrets_never_reach_the_journal(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", FAKE_HF)
    path = tmp_path / "team.jsonl"
    journal = TeamJournal(path, secrets=(FAKE_LOCAL,))
    journal.emit("run_started", run_id="r", version=1, team_id="team_" + "0" * 24, manifest_sha256="1" * 64,
                 episode_key={}, topology="kernel_control", agents=1, mailbox={}, payload_limit=10, max_running=1)
    with pytest.raises(TeamJournalError, match="forbidden key"):
        journal.emit("run_finished", run_id="r", outcome="success", reason=None, root="x", states={"prompt": 1},
                     messages={}, witness=None)
    with pytest.raises(TeamJournalError, match="secret-like"):
        journal.emit("failure_reported", agent_id="kernel", code="failure", reason="password=hunter2hunter2",
                     message_id=None)
    record = journal.emit("failure_reported", agent_id="kernel", code="failure", reason=f"saw {FAKE_LOCAL}",
                          message_id=None)
    assert FAKE_LOCAL not in json.dumps(record)  # known secret values are redacted before the check
    journal.close()
    text = path.read_text()
    assert FAKE_LOCAL not in text and FAKE_HF not in text


def test_finished_runs_contain_no_secret_values(finished):
    run_dir, _ = finished
    for path in run_dir.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data


def checkpoint_record(run_dir, index=0):
    return next(record for record in iter_team_journal(run_dir / JOURNAL_FILE)
                if record["event"] == "checkpoint" and record["checkpoint_index"] == index)


def test_checkpoints_follow_the_semantic_prefix_and_refuse_every_inconsistency(finished):
    run_dir, manifest = finished
    record = checkpoint_record(run_dir)
    snapshot = load_checkpoint(run_dir, record, manifest_sha256=manifest.sha256, team_id=manifest.team_id)
    assert checkpoint_sha256(snapshot) == record["checkpoint_sha256"]
    state = TeamJournalState()
    for item in iter_team_journal(run_dir / JOURNAL_FILE, state=state):
        if item["seq"] == record["seq"] - 1:
            assert state.semantic_chain == record["journal_prefix_sha256"] == snapshot["journal_prefix_sha256"]
            break
    assert snapshot["ledger"] is None and snapshot["artifacts"] is None and "recorded_at" not in json.dumps(snapshot)
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(run_dir, record, manifest_sha256="0" * 64, team_id=manifest.team_id)
    assert error.value.field == "manifest_sha256"
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(run_dir, {**record, "journal_prefix_sha256": "0" * 64, "checkpoint_sha256":
                                  record["checkpoint_sha256"]}, manifest_sha256=manifest.sha256,
                        team_id=manifest.team_id)
    assert error.value.field == "journal_prefix_sha256"
    path = run_dir / record["path"]
    original = path.read_bytes()
    path.write_bytes(original[: len(original) // 2])
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(run_dir, record, manifest_sha256=manifest.sha256, team_id=manifest.team_id)
    assert error.value.field == "checkpoint"
    path.write_bytes(original.replace(b'"commits":', b'"commits": ', 1))
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(run_dir, record, manifest_sha256=manifest.sha256, team_id=manifest.team_id)
    assert error.value.field == "checkpoint_sha256"
    path.unlink()
    with pytest.raises(CheckpointError) as error:
        load_checkpoint(run_dir, record, manifest_sha256=manifest.sha256, team_id=manifest.team_id)
    assert error.value.field == "path"


def test_identical_executions_write_identical_checkpoints(tmp_path):
    spec = lead_team(2, checkpoint_every=2)
    manifest = manifest_for(spec)
    for name in ("one", "two"):
        run_team(tmp_path / name, manifest, registry(), timeout=60)
    one = sorted((tmp_path / "one" / "checkpoints").glob("*.json"))
    two = sorted((tmp_path / "two" / "checkpoints").glob("*.json"))
    assert one and [path.read_bytes() for path in one] == [path.read_bytes() for path in two]
    assert (tmp_path / "one" / JOURNAL_FILE).read_bytes() != (tmp_path / "two" / JOURNAL_FILE).read_bytes()
    shutil.rmtree(tmp_path / "two")
