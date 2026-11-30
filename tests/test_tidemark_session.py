"""Logical checkpoints, checkpoint-set durability, validated cold resume, and the session scheduling policy."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from steadyhand.journal import ReplayMismatch, read_journal
from tidemark.eval.sessions import (
    StepModel,
    _cut,
    calls_turn,
    make_session,
    make_store,
    run,
    session_gate,
    session_utilization_smoke,
    shown_refs,
    text_turn,
)
from tidemark.memory_tools import MemoryToolConfig
from tidemark.session import (
    CHECKPOINT_VERSION,
    ResumeRefused,
    SessionCheckpoint,
    SessionCheckpointer,
    SessionPolicy,
    autotune_session_policy,
    checkpoint_path,
    latest_checkpoint,
    list_checkpoints,
    load_checkpoint,
    prepare_memory_for_resume,
    records_sha256,
    restore_checkpoint_set,
    session_policy_candidates,
    validate_resume,
)

IDENTITY = {"model": "scripted", "tokenizer": "regex-fake-v1", "template_sha256": None, "server": None}


def write_step(key, value):
    return lambda messages: calls_turn([("memory_write", {"key": key, "value": value, "source_refs": [shown_refs(messages)[0]]})])


STEPS = (write_step("customer.cus_101.contact", "Customer cus_101 prefers email."),
         lambda messages: calls_turn([("search_orders", {"customer_id": "cus_101"})]),  # trusted output: no taint
         write_step("customer.cus_101.tier", "Customer cus_101 is a gold-tier customer."), text_turn("Done."))


@pytest.fixture
def recorded(tmp_path):
    store = make_store(tmp_path / "memory.sqlite3", namespace="session.test")
    config = MemoryToolConfig.for_store(store)
    checkpointer = SessionCheckpointer(tmp_path / "checkpoints", identity=IDENTITY, memory_store=store,
                                       journal_dir=tmp_path / "runs", drive_dir=tmp_path / "drive")
    result = run(tmp_path / "runs", StepModel(*STEPS), make_session(store, config, checkpointer=checkpointer),
                 "Remember cus_101's contact preference and tier.")
    checkpointer.drain(10)
    yield {"store": store, "config": config, "checkpointer": checkpointer, "result": result, "root": tmp_path,
           "path": Path(result.journal_path)}
    store.close()


def test_the_cpu_session_gate_passes(tmp_path):
    gate = session_gate(tmp_path)
    assert gate["passed"], gate["checks"]
    assert all(row["equal"] and row["checkpoint_verified"] and row["prefill"] == "cold" for row in gate["rows"])
    assert set(gate["refusals"]) == {"edited_prefix", "missing_journal", "other_identity", "corrupt_blob", "other_writer"}


def test_checkpoints_name_the_state_and_hold_no_secrets_or_payloads(recorded):
    written = recorded["checkpointer"].written
    assert len(written) == 3 and [cp.next_step for cp in written] == [1, 2, 3]
    records = read_journal(recorded["path"])
    for checkpoint in written:
        assert checkpoint.journal_prefix_sha256 == records_sha256(records[: checkpoint.journal_last_seq + 1])
        assert checkpoint.memory["namespace"] == "session.test" and checkpoint.version == CHECKPOINT_VERSION
    assert [cp.memory["revision"] for cp in written] == [1, 1, 2]
    text = checkpoint_path(recorded["root"] / "checkpoints", written[-1].episode_id, written[-1].journal_last_seq).read_text()
    assert "Customer cus_101" not in text and "HF_TOKEN" not in text and "token_ids" not in text
    loaded = load_checkpoint(checkpoint_path(recorded["root"] / "checkpoints", written[0].episode_id,
                                             written[0].journal_last_seq))
    assert loaded == written[0] and SessionCheckpoint.from_dict(loaded.as_dict()) == loaded
    with pytest.raises(ResumeRefused):
        SessionCheckpoint.from_dict({**loaded.as_dict(), "kind": "something-else"})
    with pytest.raises(ResumeRefused):
        SessionCheckpoint.from_dict({**loaded.as_dict(), "extra": 1})


def test_a_checkpoint_set_is_durable_only_after_its_copies(recorded):
    status = recorded["checkpointer"].status()
    assert status["durable"] and status["durable_seq"] == status["latest_seq"] and not status["failures"]
    drive = recorded["root"] / "drive"
    episode = recorded["result"].episode_id
    assert (drive / "journals" / f"{episode}.jsonl").exists() and (drive / "journals" / f"{episode}.manifest.json").exists()
    assert [path.name for path in list_checkpoints(drive, episode)][-1] == f"checkpoint-{status['latest_seq']:08d}.json"

    def broken(source, destination):
        raise OSError("Drive went away")

    failing = SessionCheckpointer(recorded["root"] / "local2", identity=IDENTITY, drive_dir=recorded["root"] / "drive2",
                                  copy=broken)
    failing.write(recorded["checkpointer"].written[0])
    status = failing.drain(10)
    assert status["durable"] is False and status["durable_seq"] is None and status["failures"]
    assert checkpoint_path(recorded["root"] / "local2", episode, recorded["checkpointer"].written[0].journal_last_seq).exists()


def test_a_torn_newest_checkpoint_falls_back_and_drive_restores_without_overwriting(recorded):
    episode = recorded["result"].episode_id
    folder = recorded["root"] / "checkpoints"
    newest = list_checkpoints(folder, episode)[-1]
    newest.write_text(newest.read_text()[:40])
    assert latest_checkpoint(folder, episode) == recorded["checkpointer"].written[-2]
    fresh_local, fresh_journals = recorded["root"] / "fresh", recorded["root"] / "fresh-runs"
    report = restore_checkpoint_set(recorded["root"] / "drive", fresh_local, fresh_journals, episode)
    assert report["journal"] and report["manifest"] and report["checkpoint"] == recorded["checkpointer"].written[-1].journal_last_seq
    (fresh_journals / f"{episode}.jsonl").write_text("local\n")
    again = restore_checkpoint_set(recorded["root"] / "drive", fresh_local, fresh_journals, episode)
    assert again["journal"] is False and (fresh_journals / f"{episode}.jsonl").read_text() == "local\n"


def test_resume_refuses_missing_or_mismatched_logical_state(recorded):
    checkpoint = recorded["checkpointer"].written[1]
    session = make_session(recorded["store"], recorded["config"])
    from steadyhand.context import context_config_sha256

    sha = context_config_sha256(session.identity())
    report = validate_resume(checkpoint, journal_path=recorded["path"], context_config_sha256=sha, identity=IDENTITY,
                             memory_store=recorded["store"])
    assert report["cache_restored"] is False and report["prefill"] == "cold" and report["memory"]["revision"] == 2
    cases = {
        "context": dict(context_config_sha256="0" * 64),
        "identity": dict(identity={**IDENTITY, "tokenizer": "other"}),
        "memory_missing": dict(memory_store=None),
    }
    for name, override in cases.items():
        arguments = {**dict(journal_path=recorded["path"], context_config_sha256=sha, identity=IDENTITY,
                            memory_store=recorded["store"]), **override}
        with pytest.raises(ResumeRefused):
            validate_resume(checkpoint, **arguments)
    short = _cut(recorded["path"].parent, recorded["root"] / "short", recorded["result"].episode_id, checkpoint.journal_last_seq)
    with pytest.raises(ResumeRefused, match="before the checkpoint"):
        validate_resume(checkpoint, journal_path=short, context_config_sha256=sha, identity=IDENTITY,
                        memory_store=recorded["store"])
    with pytest.raises(ResumeRefused, match="blob store"):
        validate_resume(replace(checkpoint, blobs={"catalog_id": "x", "namespace": "n", "digests": []}),
                        journal_path=recorded["path"], context_config_sha256=sha, identity=IDENTITY,
                        memory_store=recorded["store"])
    with pytest.raises(ResumeRefused, match="no snapshot"):
        prepare_memory_for_resume(recorded["root"] / "absent.sqlite3", config=recorded["store"].config,
                                  records=read_journal(recorded["path"]), memory_config=recorded["config"])


def test_a_forget_survives_resume_from_an_older_snapshot_and_the_ledger(tmp_path):
    """The journal writes a fact, then forgets it. Resuming from the pre-episode snapshot plus the tombstone ledger
    re-executes both in order (the episode's own tombstone is not applied first, which would refuse the write); a
    snapshot ahead of the journal is never chosen; a failed recovery leaves no restored database behind."""
    from tidemark.eval.sessions import last_value, security
    from tidemark.memory_backup import TombstoneLedger, create_snapshot

    store = make_store(tmp_path / "memory.sqlite3", namespace="session.forget")
    create_snapshot(store, tmp_path / "snapshots")
    config = MemoryToolConfig.for_store(store)
    secret = "The vault code is ZEBRA-4417."

    def forget(messages):
        return calls_turn([("memory_forget", {"memory_id": last_value(messages)["memory_id"], "reason_code": "user_request",
                                              "source_refs": [shown_refs(messages)[0]]})])

    result = run(tmp_path / "runs", StepModel(write_step("user.vault", secret), forget, text_turn("Forgotten.")),
                 make_session(store, config), "Remember the vault code, then forget it.", secured=security(ask_tools=()))
    records = read_journal(result.journal_path)
    assert [(r["operation"], r["outcome"]) for r in records if r["event"] == "memory_operation"] == [
        ("write", "ok"), ("forget", "ok")]
    ledger = TombstoneLedger(tmp_path / "tombstones.jsonl")
    ledger.append(store.tombstones())
    create_snapshot(store, tmp_path / "snapshots")  # revision 2: ahead of a journal cut after the write

    def raw(path):
        return b"".join(Path(f"{path}{suffix}").read_bytes() for suffix in ("", "-wal") if Path(f"{path}{suffix}").exists())

    def prepare(name, journal_records, **options):
        return prepare_memory_for_resume(tmp_path / f"{name}.sqlite3", config=store.config, records=journal_records,
                                         memory_config=config, embedder=store.embedder,
                                         snapshots_dir=tmp_path / "snapshots", **options)

    finished = records[:-1]
    resumed, report = prepare("resumed", finished, ledger=ledger)
    assert report["restored_from_snapshot"]["revision"] == 2 and report["replayed_operations"] == 0
    resumed.close()
    write_seq = next(r["seq"] for r in records if r["event"] == "memory_operation" and r["operation"] == "write")
    cut = [r for r in records if r["seq"] <= write_seq + 1]  # the write and its tool_result, not the forget
    early, report = prepare("early", cut)
    assert report["restored_from_snapshot"]["revision"] == 0 and early.revision == 1  # the revision-2 snapshot was skipped
    early.close()
    # A ledger tombstone the journal does not explain (a forget the journal never reached) stops the resume.
    with pytest.raises(ResumeRefused, match="forgotten"):
        prepare("unexplained", cut, ledger=ledger)
    assert not list(tmp_path.glob("unexplained.sqlite3*"))
    for path in (tmp_path / "snapshots").iterdir():  # only the pre-episode snapshot is left
        if ".r0000000002." in path.name:
            path.unlink()
    # A journal that stops inside the forget (allowed, not answered): its tombstone may already be in the ledger.
    decision = next(r for r in records if r["event"] == "policy_decision" and r["tool"] == "memory_forget")
    case = tmp_path / "in-flight-forget"
    journal = _cut(Path(result.journal_path).parent, case / "runs", result.episode_id, decision["seq"] + 1)
    live, report = prepare_memory_for_resume(case / "memory.sqlite3", config=store.config, records=read_journal(journal),
                                             memory_config=config, embedder=store.embedder,
                                             snapshots_dir=tmp_path / "snapshots", ledger=ledger)
    assert report["replayed_operations"] == 1 and report["restored_from_snapshot"]["episode_tombstones_deferred"] == 1
    again = run(case / "runs", StepModel(write_step("user.vault", secret), forget, text_turn("Forgotten.")),
                make_session(live, config), "Remember the vault code, then forget it.", secured=security(ask_tools=()))
    from steadyhand.journal import comparable

    assert [comparable(r) for r in read_journal(again.journal_path)] == [comparable(r) for r in records]
    assert live.state() == store.state()
    live.close()
    recovered, report = prepare("recovered", finished, ledger=ledger)
    assert report["replayed_operations"] == 2 and report["restored_from_snapshot"]["episode_tombstones_deferred"] == 1
    assert recovered.state() == store.state() and [t["memory_id"] for t in recovered.tombstones()] == [
        t["memory_id"] for t in store.tombstones()]
    recovered.close()
    assert secret.encode() not in raw(tmp_path / "recovered.sqlite3")
    tampered = [dict(r) for r in finished]
    operation = next(r for r in tampered if r["event"] == "memory_operation" and r["operation"] == "write")
    operation["receipt"] = {**operation["receipt"], "content_sha256": "0" * 64}
    with pytest.raises(ResumeRefused, match="different receipt"):
        prepare_memory_for_resume(tmp_path / "tampered.sqlite3", config=store.config, records=tampered,
                                  memory_config=config, embedder=store.embedder, snapshots_dir=tmp_path / "snapshots",
                                  ledger=ledger)
    assert not list(tmp_path.glob("tampered.sqlite3*"))
    store.close()


def test_a_resume_whose_state_differs_from_its_checkpoint_stops(recorded):
    checkpoint = recorded["checkpointer"].written[1]
    episode = recorded["result"].episode_id
    case = recorded["root"] / "diverged"
    journal = _cut(recorded["path"].parent, case / "runs", episode, checkpoint.journal_last_seq + 1)
    shutil.copy2(recorded["store"].path, case / "memory.sqlite3")
    store, _ = prepare_memory_for_resume(case / "memory.sqlite3", config=recorded["store"].config,
                                         records=read_journal(journal), memory_config=recorded["config"],
                                         embedder=recorded["store"].embedder)
    checker = SessionCheckpointer(case / "checkpoints", identity=IDENTITY)
    checker.expect(replace(checkpoint, state_sha256="0" * 64))
    with pytest.raises(ReplayMismatch) as caught:
        run(case / "runs", StepModel(*STEPS), make_session(store, recorded["config"], checkpointer=checker),
            "Remember cus_101's contact preference and tier.")
    assert caught.value.field == "state_sha256"
    store.close()


def test_the_session_policy_is_autotuned_then_frozen():
    candidates = session_policy_candidates(4)
    assert {c.affinity for c in candidates} == {"pinned", "work_conserving"} and {c.io_depth for c in candidates} == {1, 4}
    assert session_policy_candidates(1)[0].io_depth == 1
    speeds = {("pinned", 1, 0.0): 10.0, ("work_conserving", 1, 0.0): 12.0, ("work_conserving", 4, 30.0): 12.0}

    def run_policy(policy):
        key = (policy.affinity, policy.io_depth, policy.snapshot_interval_s)
        return {"tasks_per_minute": speeds.get(key, 1.0), "correct": key != ("work_conserving", 4, 30.0)}

    result = autotune_session_policy(candidates, run_policy)
    assert result["selected"] == SessionPolicy("work_conserving", 1, 0.0).as_dict() and len(result["measurements"]) == 8
    tie = autotune_session_policy([SessionPolicy("work_conserving"), SessionPolicy("pinned")],
                                  lambda policy: {"tasks_per_minute": 5.0, "correct": True})
    assert tie["selected"]["affinity"] == "pinned"
    assert autotune_session_policy(candidates, lambda policy: {"correct": False})["selected"] is None
    with pytest.raises(ValueError):
        SessionPolicy("round_robin")


def test_concurrent_memory_episodes_under_t4_and_l4_budgets(tmp_path):
    report = session_utilization_smoke(tmp_path, {"t4": {"slots": 2, "workers": 3}, "l4": {"slots": 4, "workers": 6}},
                                       episodes=4)
    assert report["passed"] and set(report["policies"]) == {"t4/pinned", "t4/work_conserving", "l4/pinned",
                                                            "l4/work_conserving"}
    assert all(item["peak_busy"] <= item["slots"] for item in report["policies"].values())
    assert report["policies"]["t4/pinned"]["evictions"] == 0
