from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from keystone.bundle.copy import CopyError
from keystone.service.resume import RecordedFirst, ResumeError, ResumeManager, VerifiedMirror
from keystone.service.store import TaskStore


def running_with_effect(store: TaskStore):
    task, _ = store.create_task("acme", "/v1/tasks", "task-key-1", {"request": 1})
    store.transition("acme", task["task_id"], "running", owner="old-process")
    effect = store.effect_intent("acme", task["task_id"], "step-1", "ticket_create", {"title": "x"}, intent={"title": "x"})
    return task, effect


def test_unresolved_effect_becomes_explicit_unknown_and_is_never_retried(tmp_path):
    async def scenario():
        store = TaskStore(tmp_path / "tasks.sqlite")
        original, effect = running_with_effect(store)
        outcomes = await ResumeManager(store).recover(lambda record: None)
        assert outcomes == [{"task_id": original["task_id"], "tenant_id": "acme", "state": "unknown_effects"}]
        assert store.get_task("acme", original["task_id"])["state"] == "unknown_effects"
        assert store.recoverable_tasks() == []
        store.close()

    asyncio.run(scenario())


def test_reconciled_receipt_allows_recorded_prefix_resume(tmp_path):
    async def scenario():
        store = TaskStore(tmp_path / "tasks.sqlite")
        original, effect = running_with_effect(store)
        outcomes = await ResumeManager(store).recover(lambda record: {"ticket_id": "t-1"})
        assert outcomes[0]["state"] == "accepted"
        assert not store.pending_effects("acme", original["task_id"])
        assert store.get_task("acme", original["task_id"], include_request=True)["request"] == {"request": 1}
        store.close()

    asyncio.run(scenario())


def test_recorded_first_serves_records_before_live_and_replay_has_no_effects():
    records = [
        {"kind": "model", "request": {"step": 1}, "response": {"text": "recorded"}},
        {"kind": "tool", "request": {"call": 1}, "response": {"receipt": "t-1"}},
    ]
    prefix = RecordedFirst(records)
    assert prefix.call("model", {"step": 1}, replay=True) == {"text": "recorded"}
    assert prefix.call("tool", {"call": 1}, replay=True) == {"receipt": "t-1"}
    prefix.finish()
    with pytest.raises(ResumeError, match="forbids"):
        prefix.call("network", {"step": 2}, replay=True)
    mismatch = RecordedFirst(records)
    with pytest.raises(ResumeError, match="prefix differs"):
        mismatch.call("model", {"step": 999}, replay=True)


def test_mirror_is_object_first_manifest_last_and_restores_exact_objects(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tasks.sqlite").write_bytes(b"sqlite-control")
    (source / "checkpoint.json").write_text('{"prefix":1}', encoding="utf-8")
    mirror_root = tmp_path / "drive"
    mirror = VerifiedMirror(mirror_root, io_threads=1)
    receipt = mirror.mirror({"tasks.sqlite": source / "tasks.sqlite", "checkpoint.json": source / "checkpoint.json"})
    assert receipt["status"] == "durable" and receipt["objects"] == 2
    manifest = json.loads((mirror_root / "MIRROR_MANIFEST.json").read_text())
    assert {row["path"] for row in manifest["files"]} == {"tasks.sqlite", "checkpoint.json"}
    restored = mirror.restore(tmp_path / "restored")
    assert (restored / "tasks.sqlite").read_bytes() == b"sqlite-control"
    with pytest.raises(Exception):
        mirror.restore(tmp_path / "restored")
    row = next(row for row in manifest["files"] if row["path"] == "tasks.sqlite")
    (mirror_root / row["object"]).write_bytes(b"tampered")
    with pytest.raises(CopyError):
        mirror.restore(tmp_path / "tampered-restore")
    mirror.close()
