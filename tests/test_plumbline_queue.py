"""Queue: concurrent claims, one committed result per episode, strict hash-chained events, stale claims and adoption,
torn backups, changed manifests, SQLite and disk-full errors, WAL-on-Drive refusal, and secret redaction."""

from __future__ import annotations

import json
import sqlite3
import threading

import pytest

from plumbline.grid import RunConfig, TrialSpec, build_experiment, expand_grid
from plumbline.queue import (
    EVENTS,
    PLUMBLINE_QUEUE_VERSION,
    ArtifactRef,
    BackupRefused,
    Claim,
    ClaimLost,
    QueueError,
    QueueLocked,
    QueueMismatch,
    SQLiteQueue,
    event_hash,
    owner_alive,
    process_identity,
    verify_backup,
)
from plumbline.replay import check_events

from plumbline_support import core_suite

TASKS = ("wp_lin_status_01", "wp_lin_refund_01", "wp_lin_note_ticket_01")


def grid(trials: int = 2, run_id: str = "pl2-queue"):
    config = RunConfig(run_id, TASKS, TrialSpec(trials), block_size=2, modes=("react", "dag"))
    experiment = build_experiment(config, core_suite(), model={"profile": "scripted", "model": "synthetic/queue"},
                                  generation={}, evidence_class="cpu_control", code={"identity": "queue-tests"})
    return experiment, expand_grid(config, experiment, core_suite())


def open_queue(path, experiment, plan, **options):
    return SQLiteQueue(path, experiment_sha256=experiment.sha256, grid_sha256=plan.sha256, **options)


@pytest.fixture
def queue(tmp_path):
    experiment, plan = grid()
    with open_queue(tmp_path / "queue.sqlite", experiment, plan) as opened:
        opened.enqueue(plan.episodes)
        opened.lock()
        yield opened, plan, experiment


def commit(queue, claim, status="passed"):
    return queue.commit(claim, status=status, outcome="success", reason_code=None, result_sha256="a" * 64,
                        artifacts=[ArtifactRef("record", f"episodes/{claim.episode_id}/a01/record.json", "b" * 64, 10)])


def test_schema_pragmas_and_version(tmp_path, queue):
    opened, plan, _ = queue
    conn = sqlite3.connect(opened.path)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert conn.execute("SELECT version FROM schema_meta").fetchone()[0] == PLUMBLINE_QUEUE_VERSION == 1
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert tables == {"schema_meta", "episodes", "attempts", "artifacts", "run_events", "checkpoints"}
    conn.close()
    assert [row["episode_id"] for row in opened.episodes()] == plan.order  # declared order
    assert opened._conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert opened._conn.execute("PRAGMA synchronous").fetchone()[0] == 2  # FULL


def test_enqueue_is_idempotent_and_refuses_a_changed_declaration(queue):
    opened, plan, experiment = queue
    assert opened.enqueue(plan.episodes) == 0
    _, other = grid(trials=2, run_id="pl2-queue-other")
    with pytest.raises(QueueMismatch):
        opened.enqueue([other.episodes[0].__class__(plan.episodes[0].key, plan.episodes[0].condition,
                                                    plan.episodes[0].block + 1, 0, True)])


def test_changed_experiment_grid_or_version_refuses_resume(tmp_path, queue):
    opened, plan, experiment = queue
    path = opened.path
    other_experiment, other_plan = grid(trials=3)
    with pytest.raises(QueueMismatch, match="different experiment"):
        open_queue(path, other_experiment, plan)
    with pytest.raises(QueueMismatch, match="different grid"):
        open_queue(path, experiment, other_plan)
    raw = sqlite3.connect(path)
    raw.execute("UPDATE schema_meta SET version = 2")
    raw.commit()
    raw.close()
    with pytest.raises(QueueMismatch, match="never migrated"):
        open_queue(path, experiment, plan)


def test_wal_is_never_enabled_on_drive(tmp_path):
    experiment, plan = grid()
    with pytest.raises(QueueError, match="never uses SQLite WAL on Drive"):
        open_queue(tmp_path / "content" / "drive" / "MyDrive" / "toolsmith" / "queue.sqlite", experiment, plan)


def test_claims_follow_declared_order_and_commit_before_work(queue):
    opened, plan, _ = queue
    first = opened.claim()
    assert first.episode_id == plan.order[0] and first.attempt == 1 and first.attempt_id.endswith("-a01")
    raw = sqlite3.connect(opened.path)
    row = raw.execute("SELECT state, claim_token_hash FROM attempts WHERE attempt_id = ?", (first.attempt_id,)).fetchone()
    assert row[0] == "running" and row[1] != first.token and len(row[1]) == 64  # only the token's hash is stored
    assert raw.execute("SELECT state FROM episodes WHERE episode_id = ?", (first.episode_id,)).fetchone()[0] == "claimed"
    raw.close()
    second = opened.claim(only={plan.order[5]})
    assert second.episode_id == plan.order[5]
    assert opened.claim(only={plan.order[5]}) is None


def test_concurrent_claims_never_hand_out_one_episode_twice(queue):
    opened, plan, _ = queue
    claims: list[Claim] = []
    lock = threading.Lock()

    def worker():
        while True:
            claim = opened.claim()
            if claim is None:
                return
            with lock:
                claims.append(claim)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sorted(claim.episode_id for claim in claims) == sorted(plan.order)


def test_one_committed_result_per_episode(queue):
    opened, plan, _ = queue
    claim = opened.claim()
    commit(opened, claim)
    with pytest.raises(ClaimLost):
        commit(opened, claim)  # the claim was released by the commit
    with pytest.raises(ClaimLost):
        opened.retry(claim, outcome="infrastructure", reason_code="x")
    row = opened.committed()[0]
    assert row["episode_id"] == claim.episode_id and row["status"] == "passed" and row["artifacts"][0]["durable"] == 0
    with pytest.raises(sqlite3.IntegrityError):  # even a misbehaving writer cannot add a second committed attempt
        opened._conn.execute("INSERT INTO attempts (attempt_id, episode_id, attempt, state, started_at) "
                             "VALUES ('x', ?, 2, 'committed', 'now')", (claim.episode_id,))


def test_forged_tokens_are_rejected(queue):
    opened, plan, _ = queue
    claim = opened.claim()
    forged = Claim(claim.episode, claim.attempt, claim.attempt_id, "f" * 64)
    for action in (lambda: opened.event(forged, "environment_ready"), lambda: commit(opened, forged),
                   lambda: opened.retry(forged, outcome="infrastructure", reason_code="x")):
        with pytest.raises(ClaimLost):
            action()
    with pytest.raises(ValueError, match="written by the queue"):
        opened.event(claim, "episode_committed")


def test_retry_returns_the_episode_for_a_new_attempt_id(queue):
    opened, plan, _ = queue
    first = opened.claim()
    opened.retry(first, outcome="infrastructure", reason_code="backend_connection_error", evidence={"detail": "lost"})
    second = opened.claim()
    assert second.episode_id == first.episode_id and second.attempt == 2 and second.attempt_id.endswith("-a02")
    states = [item["state"] for item in opened.attempts(first.episode_id)]
    assert states == ["failed", "running"]


def test_events_are_contiguous_hash_chained_and_tamper_evident(queue):
    opened, plan, _ = queue
    opened.start_run(run_id="pl2-queue")
    claim = opened.claim()
    opened.event(claim, "environment_ready", initial_state_sha256="c" * 64)
    commit(opened, claim)
    events = opened.events()
    assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
    assert [event["event"] for event in events] == ["run_started", "episode_claimed", "attempt_started",
                                                    "environment_ready", "attempt_finished", "episode_committed"]
    assert all(event["event"] in EVENTS for event in events)
    previous = None
    for event in events:
        assert event["record_sha256"] == event_hash(event["seq"], event["event"], event["attempt_id"], event["payload"],
                                                    previous)
        previous = event["record_sha256"]
    rows = opened._conn.execute("SELECT * FROM run_events ORDER BY seq").fetchall()
    attempts = {row["attempt_id"]: dict(row) for row in opened._conn.execute("SELECT * FROM attempts")}
    assert check_events(rows, attempts) == []
    opened._conn.execute("UPDATE run_events SET payload_json = '{\"episode_id\":\"x\"}' WHERE seq = 4")
    rows = opened._conn.execute("SELECT * FROM run_events ORDER BY seq").fetchall()
    assert ("run_events.record_sha256", "event 4 does not match the hash chain") in check_events(rows, attempts)


def test_run_resume_and_finish_events(queue):
    opened, plan, _ = queue
    assert opened.start_run(run_id="pl2-queue")["event"] == "run_started"
    assert opened.start_run(run_id="pl2-queue")["payload"]["segment"] == 1
    assert opened.finish_run(run_id="pl2-queue") is None  # episodes still pending
    while (claim := opened.claim()) is not None:
        commit(opened, claim, status="unsupported")
    finished = opened.finish_run(run_id="pl2-queue")
    assert finished["payload"] == {"run_id": "pl2-queue", "committed": len(plan.order),
                                   "statuses": {"unsupported": len(plan.order)}}
    assert opened.finish_run(run_id="pl2-queue") is None


def test_one_runner_per_queue_and_stale_claims_need_the_lock(tmp_path):
    experiment, plan = grid()
    first = open_queue(tmp_path / "queue.sqlite", experiment, plan)
    first.enqueue(plan.episodes)
    first.lock()
    claim = first.claim()
    second = open_queue(tmp_path / "queue.sqlite", experiment, plan)
    with pytest.raises(QueueLocked):
        second.lock()
    with pytest.raises(QueueError, match="runner lock"):
        second.stale_attempts()
    first.close()  # the runner went away without finishing its attempt (as a kill would)
    second.lock()
    stale = second.stale_attempts()
    assert [item["attempt_id"] for item in stale] == [claim.attempt_id]
    assert stale[0]["proof"]["runner_lock"] == "held_exclusively_by_this_runner"
    assert stale[0]["proof"]["owner_process_alive"] is True  # same test process; the runner itself is gone
    second.abandon(claim.attempt_id, reason_code="process_lost", evidence={"environment": "discarded"})
    again = second.claim()
    assert again.episode_id == claim.episode_id and again.attempt == 2
    assert second.stale_attempts() == []  # this runner's own live attempt is never stale
    with pytest.raises(QueueError, match="own live attempt"):
        second.abandon(again.attempt_id, reason_code="x")
    second.close()


def test_adopting_a_stale_attempt_lets_it_commit_without_a_rerun(tmp_path):
    experiment, plan = grid()
    first = open_queue(tmp_path / "queue.sqlite", experiment, plan)
    first.enqueue(plan.episodes)
    first.lock()
    claim = first.claim()
    first.close()
    second = open_queue(tmp_path / "queue.sqlite", experiment, plan).lock()
    adopted = second.adopt(claim.attempt_id)
    assert adopted.attempt == 1 and adopted.token != claim.token
    with pytest.raises(ClaimLost):
        commit(second, claim)  # the old token no longer holds the attempt
    commit(second, adopted, status="unknown_effects")
    assert second.committed()[0]["status"] == "unknown_effects"
    second.close()


def test_process_identity_and_liveness():
    identity = process_identity("runner-x")
    assert identity["runner"] == "runner-x" and owner_alive(identity) is True
    assert owner_alive({**identity, "pid_start": "0"}) is False
    assert owner_alive({**identity, "boot_id": "another-boot"}) is False


class FailingConnection:
    """A connection proxy whose COMMIT fails like a full disk (the transaction must roll back cleanly)."""

    def __init__(self, inner, fail_on="COMMIT"):
        self.inner = inner
        self.fail_on = fail_on

    def execute(self, sql, *args):
        if sql.strip().upper() == self.fail_on:
            raise sqlite3.OperationalError("database or disk is full")
        return self.inner.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def test_disk_full_rolls_back_and_leaves_the_attempt_for_recovery(queue):
    opened, plan, _ = queue
    claim = opened.claim()
    inner = opened._conn
    opened._conn = FailingConnection(inner)
    with pytest.raises(QueueError, match="disk is full"):
        commit(opened, claim)
    opened._conn = inner
    assert opened.committed() == []
    assert [item["state"] for item in opened.attempts(claim.episode_id)] == ["running"]
    assert opened._conn.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 0
    commit(opened, claim)  # the same claim commits once the disk has room
    assert len(opened.committed()) == 1


def test_sqlite_errors_on_claim_roll_back(queue):
    opened, plan, _ = queue
    inner = opened._conn
    opened._conn = FailingConnection(inner)
    with pytest.raises(QueueError):
        opened.claim()
    opened._conn = inner
    assert opened.attempts() == [] and {row["state"] for row in opened.episodes()} == {"pending"}


def test_backups_are_consistent_and_torn_or_foreign_ones_are_refused(tmp_path, queue):
    opened, plan, experiment = queue
    claim = opened.claim()
    commit(opened, claim)
    backup = opened.backup(tmp_path / "backup" / "queue-r000001.sqlite")
    verified = verify_backup(backup["path"], experiment_sha256=experiment.sha256, sha256=backup["sha256"])
    assert verified["integrity"] == "ok" and verified["sha256"] == backup["sha256"]
    conn = sqlite3.connect(backup["path"])
    assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
    assert conn.execute("SELECT count(*) FROM attempts WHERE state = 'committed'").fetchone()[0] == 1
    conn.close()
    with pytest.raises(BackupRefused, match="another experiment"):
        verify_backup(backup["path"], experiment_sha256="0" * 64)
    with pytest.raises(BackupRefused, match="recorded SHA-256"):
        verify_backup(backup["path"], sha256="0" * 64)
    torn = tmp_path / "torn.sqlite"
    data = open(backup["path"], "rb").read()
    torn.write_bytes(data[: len(data) // 2])
    with pytest.raises(BackupRefused):
        verify_backup(torn)
    with pytest.raises(BackupRefused, match="missing"):
        verify_backup(tmp_path / "missing.sqlite")
    garbage = tmp_path / "garbage.sqlite"
    garbage.write_bytes(b"not a database" * 100)
    with pytest.raises(BackupRefused, match="never repaired"):
        verify_backup(garbage)


def test_checkpoints_mark_artifacts_durable_and_log_mirror_verified(tmp_path, queue):
    opened, plan, _ = queue
    claim = opened.claim()
    commit(opened, claim)
    revision = opened.record_checkpoint(local_manifest_sha256="d" * 64, queue_backup_sha256="e" * 64)
    assert revision == 1 and opened.next_revision() == 2
    event = opened.mark_durable(revision, drive_manifest_sha256="f" * 64, artifacts=[(claim.attempt_id, "record")], files=3)
    assert event["event"] == "mirror_verified" and event["payload"]["queue_backup_sha256"] == "e" * 64
    assert opened.committed()[0]["artifacts"][0]["durable"] == 1 and opened.counts()["artifacts_not_durable"] == 0
    with pytest.raises(QueueError, match="not recorded"):
        opened.mark_durable(9, drive_manifest_sha256="f" * 64, artifacts=[], files=0)


def test_payloads_and_evidence_are_redacted(tmp_path):
    experiment, plan = grid()
    secret = "queue-test-secret-value-987654"
    with open_queue(tmp_path / "queue.sqlite", experiment, plan, secrets=(secret,)) as opened:
        opened.enqueue(plan.episodes)
        opened.lock()
        claim = opened.claim()
        opened.event(claim, "environment_ready", note=f"token={secret}")
        opened.retry(claim, outcome="infrastructure", reason_code="x", evidence={"detail": f"url?key={secret}"})
        assert "[REDACTED]" in json.dumps(opened.events()) and "[REDACTED]" in json.dumps(opened.attempts())
    for path in tmp_path.glob("queue.sqlite*"):
        assert secret.encode() not in path.read_bytes()


def test_artifact_paths_are_relative_and_names_unique(queue):
    opened, plan, _ = queue
    with pytest.raises(ValueError, match="relative"):
        ArtifactRef("record", "/abs/record.json", "a" * 64, 1)
    claim = opened.claim()
    with pytest.raises(ValueError, match="unique"):
        opened.commit(claim, status="passed", outcome="success", reason_code=None, result_sha256="a" * 64,
                      artifacts=[ArtifactRef("x", "a", "a" * 64, 1), ArtifactRef("x", "b", "a" * 64, 1)])
