"""Switchboard part 1 replay and resume: recorded scheduling reproduces semantic journal bytes, tampering is named at
the first differing record and field, replay has no side effects, interrupted runs resume exactly (no message accepted
twice, no recorded model call made again), Drive copies are verified before they count, and links are checked."""

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor

import pytest

from switchboard.checkpoint import mirror_team_run, restore_team_run, verify_mirror
from switchboard.eval.kernel_gate import (
    SMOKE_PROMPT,
    ScriptedSmokeClient,
    journal_counts,
    run_smoke_teams,
    semantic_without_markers,
    smoke_registry,
)
from switchboard.journal import iter_team_journal, semantic_sha256, verify_team_journal
from switchboard.kernel import Actor, KernelError, Step
from switchboard.manifest import AgentSpec
from switchboard.replay import (
    JOURNAL_FILE,
    MODEL_CALLS_FILE,
    EffectAudit,
    replay_team,
    resume_or_finished,
    run_team,
)
from switchboard.runtime import SwitchboardRuntime
from switchboard_support import FAKE_HF, FAKE_LOCAL, lead_team, manifest_for, registry, team
from tidemark.scheduler import SchedulerPlan


def rewrite(path, index, change):
    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[index])
    change(record)
    lines[index] = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def index_of(path, predicate):
    return next(i for i, line in enumerate(path.read_text().splitlines()) if predicate(json.loads(line)))


@pytest.fixture
def recorded(tmp_path):
    spec = lead_team(3, checkpoint_every=3)
    manifest = manifest_for(spec)
    result = run_team(tmp_path / "run", manifest, registry(), timeout=60)
    return tmp_path / "run", manifest, result


def test_recorded_scheduling_reproduces_the_semantic_journal_without_effects(recorded):
    run_dir, _, result = recorded
    before = sorted((path.name, path.stat().st_mtime_ns) for path in run_dir.rglob("*"))
    replay = replay_team(run_dir, registry())
    assert replay.ok and replay.complete and replay.outcome == "success"
    assert replay.semantic_sha256 == replay.recorded_semantic_sha256 == result.semantic_chain
    assert replay.semantic_sha256 == semantic_sha256(run_dir / JOURNAL_FILE)
    assert replay.records == result.seq and replay.checkpoints_verified >= 2
    assert replay.effects == {"writes": 0, "network": 0, "processes": 0}
    assert sorted((path.name, path.stat().st_mtime_ns) for path in run_dir.rglob("*")) == before  # nothing written


def test_tampering_is_named_at_the_first_differing_record_and_field(recorded):
    run_dir, _, _ = recorded
    path = run_dir / JOURNAL_FILE
    original = path.read_text()
    index = index_of(path, lambda r: r["event"] == "message_enqueued" and r["lane"] == "ordinary" and r["seq"] > 10)
    rewrite(path, index, lambda r: r.update(bytes=r["bytes"] + 1))
    replay = replay_team(run_dir, registry())
    assert not replay.ok and replay.first_difference["seq"] == index
    assert replay.first_difference["field"] == "bytes" and replay.first_difference["event"] == "message_enqueued"
    path.write_text(original)
    index = index_of(path, lambda r: r["event"] == "agent_state" and r["to"] == "running")
    rewrite(path, index, lambda r: r.update(reason="moved"))
    replay = replay_team(run_dir, registry())
    assert replay.first_difference["seq"] == index and replay.first_difference["field"] == "reason"
    path.write_text(original)
    checkpoint = next((run_dir / "checkpoints").glob("*.json"))
    data = checkpoint.read_bytes()
    checkpoint.write_bytes(data + b" ")
    replay = replay_team(run_dir, registry())
    assert not replay.ok and replay.first_difference["field"] == "checkpoint_sha256"
    checkpoint.write_bytes(data)
    assert replay_team(run_dir, registry()).ok


def test_a_changed_actor_is_caught_by_replay(recorded):
    run_dir, _, _ = recorded

    class LoudEcho(Actor):
        kind = "echo"

        def handle(self, ctx, message):
            return Step.complete(ctx.send(ctx.parent_id, "result", {"echo": "changed"}, retries=1))

    replay = replay_team(run_dir, registry({"echo": LoudEcho}))
    assert not replay.ok and replay.first_difference["event"] == "message_enqueued"
    assert replay.first_difference["field"] in ("message_id", "message_sha256", "payload_sha256", "bytes")


class Writer(Actor):
    """Writes a file whenever it handles a message: a side effect replay must refuse."""

    kind = "writer"

    def handle(self, ctx, message):
        if message.sender != ctx.parent_id:
            return Step()
        with open(self.config["path"], "a", encoding="utf-8") as handle:
            handle.write("effect\n")
        return Step.complete(ctx.send(ctx.parent_id, "result", {"ok": True}))


def test_replay_refuses_and_counts_side_effects(tmp_path):
    reg = registry({"writer": Writer})
    target = tmp_path / "effects.txt"
    spec = team([AgentSpec("boss", "lead", None, "lead"), AgentSpec("w", "worker", "boss", "writer",
                                                                      {"path": str(target)})])
    run_team(tmp_path / "run", manifest_for(spec, registry=reg), reg, timeout=60)
    assert target.read_text() == "effect\n"
    replay = replay_team(tmp_path / "run", reg)
    assert not replay.ok and replay.effects["writes"] >= 1
    assert target.read_text() == "effect\n"  # the replayed handler's write was refused
    assert EffectAudit.snapshot()["writes"] >= 1


def crash(run_dir, cut_fraction):
    """Simulate a disconnect: keep a prefix of the journal plus a torn line and drop later checkpoints."""
    journal = run_dir / JOURNAL_FILE
    lines = journal.read_bytes().splitlines(keepends=True)
    cut = int(len(lines) * cut_fraction)
    journal.write_bytes(b"".join(lines[:cut]) + lines[cut][: len(lines[cut]) // 2])
    kept = {json.loads(line)["checkpoint_index"] for line in lines[:cut] if b'"event":"checkpoint"' in line}
    for path in (run_dir / "checkpoints").glob("*.json"):
        if int(path.stem.split("-")[1]) not in kept:
            path.unlink()
    return cut, kept


@pytest.mark.parametrize("cut_fraction", [0.15, 0.55, 0.9])
def test_an_interrupted_run_resumes_exactly_from_its_last_checkpoint(tmp_path, cut_fraction):
    spec = lead_team(4, checkpoint_every=3)
    manifest = manifest_for(spec)
    run_team(tmp_path / "reference", manifest, registry(), timeout=60)
    shutil.copytree(tmp_path / "reference", tmp_path / "interrupted")
    cut, kept = crash(tmp_path / "interrupted", cut_fraction)
    assert resume_or_finished(tmp_path / "interrupted")["state"] == "resumable"
    result = run_team(tmp_path / "interrupted", manifest, registry(), timeout=60)
    assert result.outcome == "success" and result.finished
    journal = tmp_path / "interrupted" / JOURNAL_FILE
    resumed = [record for record in iter_team_journal(journal) if record["event"] == "run_resumed"]
    assert len(resumed) == 1 and resumed[0]["segment"] == 1
    assert (resumed[0]["checkpoint_index"] is None) == (not kept)
    assert semantic_without_markers(journal) == semantic_without_markers(tmp_path / "reference" / JOURNAL_FILE)
    counts = journal_counts(journal)
    assert counts["accepted"] == counts["unique_deliveries"] == journal_counts(tmp_path / "reference" /
                                                                              JOURNAL_FILE)["accepted"]
    replay = replay_team(tmp_path / "interrupted", registry())
    assert replay.ok and replay.complete
    assert resume_or_finished(tmp_path / "interrupted")["state"] == "finished"
    with pytest.raises(KernelError, match="already finished"):
        run_team(tmp_path / "interrupted", manifest, registry(), timeout=60)


def test_resume_refuses_a_changed_identity_or_a_torn_checkpoint(tmp_path):
    from switchboard.checkpoint import CheckpointError
    from switchboard.manifest import TeamManifestMismatch

    spec = lead_team(4, checkpoint_every=3)
    manifest = manifest_for(spec)
    run_team(tmp_path / "run", manifest, registry(), timeout=60)
    crash(tmp_path / "run", 0.8)
    with pytest.raises(TeamManifestMismatch):
        run_team(tmp_path / "run", manifest_for(lead_team(4, checkpoint_every=4)), registry(), timeout=60)
    newest = max((tmp_path / "run" / "checkpoints").glob("*.json"))
    newest.write_bytes(newest.read_bytes()[:-5])
    with pytest.raises(CheckpointError) as error:
        run_team(tmp_path / "run", manifest, registry(), timeout=60)
    assert error.value.field in ("checkpoint", "checkpoint_sha256")


@pytest.fixture
def smoke(tmp_path):
    client = ScriptedSmokeClient()
    runtime = SwitchboardRuntime(SchedulerPlan(agent_slots=2), cpu_executor=lambda: ThreadPoolExecutor(1))
    with runtime:
        summary = run_smoke_teams(runtime, tmp_path / "smoke", client_for=lambda agent, role: client, teams=1,
                                  workers=2, evidence_class="cpu_control", secrets=(FAKE_HF, FAKE_LOCAL))
    return tmp_path / "smoke" / "team-00", summary, client


def test_model_replies_are_served_from_the_record_by_request_hash_and_occurrence(smoke):
    run_dir, summary, client = smoke
    team_summary = summary["teams"][0]
    assert team_summary["correct"] and team_summary["model_calls"] == 4 and len(client.options) == 4
    assert all(options["id_slot"] in (0, 1) for options in client.options)
    replay = replay_team(run_dir, smoke_registry())
    assert replay.ok and replay.complete and replay.model_calls_served == 4 and len(client.options) == 4
    roles = {lease["role"]: lease["slot_kind"] for lease in team_summary["leases"]}
    assert roles == {"lead": "agent", "worker": "agent", "verifier": "judge"}
    calls = (run_dir / MODEL_CALLS_FILE).read_text().splitlines()
    record = json.loads(calls[0])
    assert "messages" not in record and set(record["reply"]) == {"kind", "content", "prompt_tokens",
                                                                  "completion_tokens", "error_code"}
    for name in (MODEL_CALLS_FILE, JOURNAL_FILE, "team.json"):  # replies and hashes only, never the prompt text
        assert SMOKE_PROMPT not in (run_dir / name).read_text()
    record["reply"]["content"] = "tampered"
    calls[0] = json.dumps(record, sort_keys=True)
    (run_dir / MODEL_CALLS_FILE).write_text("\n".join(calls) + "\n")
    tampered = replay_team(run_dir, smoke_registry())
    assert not tampered.ok and tampered.first_difference["model_call"]["field"] == "response_sha256"


def test_a_resumed_handler_never_makes_a_recorded_model_call_again(smoke, tmp_path):
    run_dir, _, client = smoke
    manifest_path = run_dir / "team.json"
    from switchboard.manifest import load_team_manifest
    from switchboard.replay import ModelCallLog
    from switchboard.runtime import LiveModelPort

    manifest = load_team_manifest(manifest_path)
    journal = run_dir / JOURNAL_FILE
    lines = journal.read_bytes().splitlines(keepends=True)
    last_commit = max(i for i, line in enumerate(lines) if b'"action":"commit"' in line)
    journal.write_bytes(b"".join(lines[:last_commit]))  # crash just before the final commit was recorded
    calls_before = len(client.options)
    runtime = SwitchboardRuntime(SchedulerPlan(agent_slots=2), cpu_executor=lambda: ThreadPoolExecutor(1))
    with runtime:
        port = LiveModelPort(runtime, lambda agent, role: client, ModelCallLog(run_dir / MODEL_CALLS_FILE))
        result = run_team(run_dir, manifest, smoke_registry(), model_port=port, executor=runtime.episode_executor,
                          timeout=60)
    assert result.outcome == "success" and len(client.options) == calls_before and port.calls == 0
    assert replay_team(run_dir, smoke_registry()).ok


def test_drive_copies_count_only_after_verification_and_restore_into_an_empty_ssd(recorded, tmp_path):
    run_dir, manifest, _ = recorded
    drive = tmp_path / "drive" / "run"
    runtime = SwitchboardRuntime(SchedulerPlan(agent_slots=1), cpu_executor=lambda: ThreadPoolExecutor(1))
    with runtime:
        mirrored = mirror_team_run(run_dir, drive, runtime.submit_io)
    assert mirrored["durable"] and mirrored["files"] >= 3 and not mirrored["copy_errors"]
    (drive / JOURNAL_FILE).write_bytes((drive / JOURNAL_FILE).read_bytes()[:-10])
    assert not verify_mirror(run_dir, drive)["durable"]  # a size/SHA mismatch is not durable
    mirror_team_run(run_dir, drive)
    shutil.rmtree(run_dir)
    assert restore_team_run(run_dir, drive) and not restore_team_run(run_dir, drive)
    assert verify_team_journal(run_dir / JOURNAL_FILE).finished
    assert replay_team(run_dir, registry()).ok


def test_child_links_are_verified_by_hash_and_size(tmp_path):
    run_dir = tmp_path / "run"
    (run_dir / "children").mkdir(parents=True)
    child = run_dir / "children" / "episode.jsonl"
    child.write_bytes(b'{"event":"episode_started"}\n')
    link = {"kind": "steadyhand_episode", "path": "children/episode.jsonl",
            "sha256": hashlib.sha256(child.read_bytes()).hexdigest(), "bytes": child.stat().st_size}
    spec = team([AgentSpec("boss", "lead", None, "lead"), AgentSpec("w", "worker", "boss", "echo",
                                                                      {"mode": "link", "link": link})])
    run_team(run_dir, manifest_for(spec), registry(), timeout=60)
    linked = [record for record in iter_team_journal(run_dir / JOURNAL_FILE) if record["event"] == "child_linked"]
    assert len(linked) == 1 and linked[0]["path"] == "children/episode.jsonl"
    assert replay_team(run_dir, registry()).links_verified == 1
    child.write_bytes(b'{"event":"edited"}\n')
    replay = replay_team(run_dir, registry())
    assert not replay.ok and replay.first_difference["event"] == "child_linked"


def test_supervised_replay_restores_and_detects_tampered_worker_evidence(tmp_path):
    from switchboard.eval.supervision_gate import run_replay_gate, supervision_registry

    report = run_replay_gate(tmp_path)
    assert report["passed"], report
    root = tmp_path / "source"
    receipt = next(root.glob("workers/*/receipt.json"))
    import json

    data = json.loads(receipt.read_text())
    data["trace_sha256"] = "0" * 64
    from switchboard.messages import canonical_bytes

    receipt.write_bytes(canonical_bytes(data) + b"\n")
    mismatch = replay_team(root, supervision_registry())
    assert not mismatch.ok
    assert mismatch.first_difference["field"] == "receipt.json/trace_sha256"
