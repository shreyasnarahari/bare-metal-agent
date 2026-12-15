from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path

import pytest

from keystone.service.retention import AdmissionRefused, RetentionManager, StoreRetention
from keystone.service.runner import ApprovalRequired, ServiceRunner
from keystone.service.store import (
    ApprovalConflict,
    IdempotencyConflict,
    IllegalTransition,
    TaskStore,
    TaskStoreError,
)
from keystone.types import stable_identity


def task(store, tenant="acme", key="task-key-1"):
    return store.create_task(tenant, "/v1/tasks", key, {"model": "keystone-itops", "messages": []}, now=1)[0]


def test_store_commits_idempotency_transitions_and_monotonic_events(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    original = task(store)
    repeated, created = store.create_task("acme", "/v1/tasks", "task-key-1", {"model": "keystone-itops", "messages": []})
    assert not created and repeated["task_id"] == original["task_id"]
    with pytest.raises(IdempotencyConflict):
        store.create_task("acme", "/v1/tasks", "task-key-1", {"different": True})
    store.transition("acme", original["task_id"], "running", now=2)
    store.transition("acme", original["task_id"], "done", result={"safe": True}, now=3)
    with pytest.raises(IllegalTransition):
        store.transition("acme", original["task_id"], "running")
    events = store.events("acme", original["task_id"])
    assert [row["event_id"] for row in events] == sorted(row["event_id"] for row in events)
    assert store.events("globex", original["task_id"]) == []
    assert all("messages" not in json.dumps(row) for row in events)
    store.close()


def test_exact_ask_decisions_are_one_shot_and_idempotent(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    original = task(store)
    store.transition("acme", original["task_id"], "running", now=2)
    request = {"tool": "svc_restart", "arguments": {"host_id": "web-02"}}
    ask_id = "ask_" + "1" * 24
    store.request_approval("acme", original["task_id"], ask_id, request, request_hash=stable_identity(request), expires_at=100, checkpoint={"prefix": 1}, now=3)
    with pytest.raises(ApprovalConflict):
        store.decide_approval("acme", original["task_id"], ask_id, decision="approve", request_hash="0" * 64, idempotency_key="grant-key", now=4)
    result = store.decide_approval("acme", original["task_id"], ask_id, decision="approve", request_hash=stable_identity(request), idempotency_key="grant-key", now=4)
    assert result["retry_task_id"] and store.get_task("acme", result["retry_task_id"])["retry_of"] == original["task_id"]
    again = store.decide_approval("acme", original["task_id"], ask_id, decision="approve", request_hash=stable_identity(request), idempotency_key="grant-key", now=5)
    assert again["idempotent"] and again["retry_task_id"] == result["retry_task_id"]
    with pytest.raises(ApprovalConflict):
        store.decide_approval("acme", original["task_id"], ask_id, decision="deny", request_hash=stable_identity(request), idempotency_key="grant-other", now=5)
    store.close()


def test_effect_intents_receipts_backup_and_restore_do_not_restore_live_claims(tmp_path):
    store = TaskStore(tmp_path / "tasks.sqlite")
    original = task(store)
    store.transition("acme", original["task_id"], "running", owner="worker-1")
    arguments = {"title": "incident"}
    effect = store.effect_intent("acme", original["task_id"], "step-1", "ticket_create", arguments, intent={"title": "incident"})
    assert effect["state"] == "intended" and store.pending_effects("acme", original["task_id"])
    with pytest.raises(TaskStoreError, match="different intent"):
        store.effect_intent("acme", original["task_id"], "step-1", "ticket_create", arguments, intent={"title": "different"})
    store.record_effect_receipt("acme", original["task_id"], "step-1", "ticket_create", effect["arguments_sha256"], {"ticket_id": "t-1"})
    assert not store.pending_effects("acme", original["task_id"])
    backup = store.backup(tmp_path / "backup.sqlite")
    store.close()
    restored = TaskStore.restore(backup, tmp_path / "restored")
    recovered = restored.get_task("acme", original["task_id"], include_request=True)
    assert recovered["state"] == "running" and "owner" not in recovered
    assert restored.recoverable_tasks()[0]["task_id"] == original["task_id"]
    with pytest.raises(TaskStoreError):
        TaskStore.restore(backup, tmp_path / "restored")
    restored.close()


def test_unknown_schema_stops_open(tmp_path):
    path = tmp_path / "bad.sqlite"
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
    connection.execute("INSERT INTO metadata VALUES('task_store_version','99')")
    connection.commit()
    connection.close()
    with pytest.raises(TaskStoreError, match="schema"):
        TaskStore(path)


def test_retention_alerts_at_80_and_refuses_at_95_with_retry_after(tmp_path):
    percent = [79.9]
    stores = {}
    for name in ("journal", "memory", "tickets", "traces", "prometheus"):
        path = tmp_path / name
        path.mkdir()
        stores[name] = StoreRetention(path, retention_seconds=3600)
    manager = RetentionManager(stores, usage=lambda path: (int(percent[0] * 1024 * 1024), 100 * 1024 * 1024))
    manager.admit()
    percent[0] = 80.0
    assert manager.report()["status"] == "alert"
    percent[0] = 95.0
    with pytest.raises(AdmissionRefused) as refused:
        manager.admit()
    assert refused.value.code == "disk_pressure_95" and refused.value.retry_after >= 1


def test_ask_wait_releases_worker_and_drain_closes_admission(tmp_path):
    async def scenario():
        store = TaskStore(tmp_path / "tasks.sqlite")

        async def execute(context):
            raise ApprovalRequired("ask_" + "2" * 24, {"tool": "svc_restart", "arguments": {}}, checkpoint={"safe": True})

        runner = ServiceRunner(store, execute, workers=1)
        runner.start()
        original, _ = await runner.submit("acme", "/v1/tasks", "task-key-1", {"request": 1})
        for _ in range(50):
            current = store.get_task("acme", original["task_id"])
            if current["state"] == "awaiting_approval":
                break
            await asyncio.sleep(0.01)
        assert current["state"] == "awaiting_approval" and runner.pending == 0
        runner.close_intake()
        with pytest.raises(Exception):
            await runner.submit("acme", "/v1/tasks", "task-key-2", {"request": 2})
        assert await runner.drain(timeout=0.2)
        store.close()

    asyncio.run(scenario())


def test_deadline_cancellation_leaves_safe_accepted_checkpoint(tmp_path):
    async def scenario():
        store = TaskStore(tmp_path / "tasks.sqlite")
        started = asyncio.Event()

        async def execute(context):
            started.set()
            await asyncio.Event().wait()

        runner = ServiceRunner(store, execute, workers=1)
        runner.start()
        original, _ = await runner.submit("acme", "/v1/tasks", "task-key-1", {"request": 1})
        await asyncio.wait_for(started.wait(), 1)
        assert not await runner.drain(timeout=0.05)
        assert store.get_task("acme", original["task_id"])["state"] == "accepted"
        store.close()

    asyncio.run(scenario())


def test_composed_agent_pauses_at_ask_and_approved_retry_has_no_duplicate_effect(tmp_path):
    async def scenario():
        from keystone.eval.controls import ScriptedFactory, _ScriptedBase
        from keystone.service.executor import ComposedTaskExecutor
        from keystone_support import graph, identities, suite

        class ApprovalModel(_ScriptedBase):
            behavior = "service_approval_control"

            def complete(self, messages, tools, *, tool_choice="auto"):
                self.turns += 1
                if tool_choice == "none":
                    return self._text("finished " + self.stage)
                if self.stage == "investigator" and self.turns == 1:
                    return self._calls([{"name": "svc_restart", "arguments": {"host_id": "web-02", "service": "nginx"}}])
                return self._text("finished " + self.stage)

        built = graph(tmp_path)
        targets, lock = identities()
        store = TaskStore(tmp_path / "service" / "tasks.sqlite")
        executor = ComposedTaskExecutor(
            built,
            suite(),
            ScriptedFactory(ApprovalModel),
            tmp_path / "service" / "runs",
            targets_sha256=targets,
            lock_sha256=lock,
        )
        runner = ServiceRunner(store, executor, workers=1)
        runner.start()
        request = {
            "request": {"model": "keystone-itops", "messages": [{"role": "user", "content": "Restart web-02 nginx"}], "max_steps": 4},
            "policy": built.policies.base.as_dict(),
            "namespaces": {},
        }
        original, _ = await runner.submit("acme", "/v1/tasks", "task-key-1", request)
        for _ in range(100):
            current = store.get_task("acme", original["task_id"])
            if current["state"] not in ("accepted", "running"):
                break
            await asyncio.sleep(0.05)
        assert current["state"] == "awaiting_approval"
        checkpoint = store.get_task("acme", original["task_id"], include_request=True)["checkpoint"]
        approval = store.approval("acme", original["task_id"], checkpoint["ask_id"])
        decision = store.decide_approval(
            "acme",
            original["task_id"],
            approval["ask_id"],
            decision="approve",
            request_hash=approval["request_hash"],
            idempotency_key="grant-key",
        )
        await runner.enqueue_retry("acme", decision["retry_task_id"])
        for _ in range(100):
            retry = store.get_task("acme", decision["retry_task_id"])
            if retry["state"] not in ("accepted", "running"):
                break
            await asyncio.sleep(0.05)
        assert retry["state"] == "done" and retry["result"]["keystone"]["evidence_class"] == "cpu_control"
        unit_id = retry["result"]["keystone"]["unit_id"]
        final = json.loads((tmp_path / "service" / "runs" / original["task_id"] / "units" / unit_id / "attempt-01" / "final_state.json").read_text())
        service = next(row for row in final["services"] if row["host_id"] == "web-02" and row["service"] == "nginx")
        assert service["state"] == "running" and service["restarts"] == 1
        approved = list((tmp_path / "service" / "runs" / original["task_id"] / "units" / unit_id / "attempt-01" / "stages" / "investigator" / "approved").glob("ep_*.jsonl"))
        assert len(approved) == 1
        await runner.drain(timeout=1)
        store.close()
        built.runtime.close()

    asyncio.run(scenario())
