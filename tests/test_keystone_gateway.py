from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from keystone.gateway.app import create_app
from keystone.gateway.auth import new_api_key
from keystone.gateway.quotas import QuotaConfig, QuotaManager
from keystone.gateway.tenants import parse_tenants
from keystone.service.lifecycle import ServiceLifecycle
from keystone.service.runner import ApprovalRequired, ServiceRunner
from keystone.service.store import TaskStore
from keystone.toolhost.policy import base_task_policy


def directory():
    policy = base_task_policy().as_dict()
    rows, keys = [], {}
    for tenant in ("acme", "globex"):
        key, record = new_api_key(iterations=100_000)
        keys[tenant] = key
        rows.append(
            {
                "tenant_id": tenant,
                "api_key_hash": record.as_dict(),
                "models": ["keystone-itops"],
                "adapters": [],
                "policy": policy,
                "ceilings": {"max_tokens": 512, "max_steps": 8, "max_tool_calls": 12},
                "quota": {"requests_per_second": 100, "burst": 100, "concurrency": 4, "max_queued_tasks": 16},
                "namespaces": {"memory": "memory/{tenant}", "kb": "kb/{tenant}", "tickets": "tickets/{tenant}", "traces": "traces/{tenant}"},
                "retention_class": "standard",
            }
        )
    return parse_tenants(json.dumps({"schema_version": 1, "tenants": rows}), ceiling=base_task_policy()), keys


def wait(client, key, task_id, state="done"):
    for _ in range(100):
        response = client.get(f"/v1/tasks/{task_id}", headers={"Authorization": f"Bearer {key}"})
        task = response.json()
        if task["state"] == state:
            return task
        time.sleep(0.02)
    raise AssertionError(f"task {task_id} did not reach {state}: {task}")


def make_service(tmp_path: Path):
    tenants, keys = directory()
    store = TaskStore(tmp_path / "tasks.sqlite")
    active = set()

    @contextlib.asynccontextmanager
    async def resources(context):
        active.add(context.task_id)
        try:
            yield None
        finally:
            active.remove(context.task_id)

    async def execute(context):
        current = store.get_task(context.tenant_id, context.task_id)
        prompt = context.request["request"]["messages"][-1]["content"]
        if "ask" in prompt and current["retry_of"] is None:
            request = {"tool": "svc_restart", "arguments": {"host_id": "web-02", "service": "nginx"}}
            ask_id = "ask_" + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]
            raise ApprovalRequired(ask_id, request, checkpoint={"prefix": 1})
        return {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}

    runner = ServiceRunner(store, execute, resources=resources, workers=2)
    lifecycle = ServiceLifecycle(runner, measured_p99_step_seconds=0.05, drain_margin_seconds=0.05)
    app = create_app(tenants, runner, lifecycle, body_limit=1024, sync_timeout=2)
    return tenants, keys, store, runner, lifecycle, app, active


def auth(key):
    return {"Authorization": f"Bearer {key}"}


def test_sync_chat_async_idempotency_sse_and_cross_tenant_404(tmp_path):
    tenants, keys, store, runner, lifecycle, app, active = make_service(tmp_path)
    with TestClient(app) as client:
        body = {"model": "keystone-itops", "messages": [{"role": "user", "content": "hello"}]}
        response = client.post("/v1/chat/completions", headers=auth(keys["acme"]), json=body)
        assert response.status_code == 200 and response.json()["choices"][0]["message"]["content"] == "ok"
        response = client.post("/v1/tasks", headers={**auth(keys["acme"]), "Idempotency-Key": "same-key-1"}, json=body)
        assert response.status_code == 202
        task_id = response.json()["task_id"]
        original = response.json()
        repeated = client.post("/v1/tasks", headers={**auth(keys["acme"]), "Idempotency-Key": "same-key-1"}, json=body)
        assert repeated.json()["task_id"] == task_id and repeated.json()["created_at"] == original["created_at"]
        changed = {**body, "max_tokens": 128}
        conflict = client.post("/v1/tasks", headers={**auth(keys["acme"]), "Idempotency-Key": "same-key-1"}, json=changed)
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "idempotency_conflict"
        wait(client, keys["acme"], task_id)
        foreign = client.get(f"/v1/tasks/{task_id}", headers=auth(keys["globex"]))
        unknown = client.get("/v1/tasks/kst_000000000000000000000000", headers=auth(keys["globex"]))
        assert foreign.status_code == unknown.status_code == 404 and foreign.json() == unknown.json()
        events = client.get(f"/v1/tasks/{task_id}/events", headers=auth(keys["acme"]))
        assert events.status_code == 200 and "hello" not in events.text
        first_id = int(events.text.split("id: ", 1)[1].split("\n", 1)[0])
        replay = client.get(f"/v1/tasks/{task_id}/events", headers={**auth(keys["acme"]), "Last-Event-ID": str(first_id)})
        assert f"id: {first_id + 1}" in replay.text and f"id: {first_id}\n" not in replay.text
    store.close()


def test_typed_request_auth_body_quota_and_not_ready_errors(tmp_path):
    tenants, keys, store, runner, lifecycle, app, active = make_service(tmp_path)
    body = {"model": "keystone-itops", "messages": [{"role": "user", "content": "hello"}]}
    with TestClient(app) as client:
        assert client.post("/v1/tasks", headers=auth(keys["acme"]), json=body).status_code == 400
        assert client.post("/v1/tasks", json=body).status_code == 401
        unsupported = {**body, "tenant_id": "globex"}
        response = client.post("/v1/tasks", headers={**auth(keys["acme"]), "Idempotency-Key": "key-12345"}, json=unsupported)
        assert response.status_code == 400 and response.json()["error"]["code"] == "unsupported_request_field"
        large = {"model": "keystone-itops", "messages": [{"role": "user", "content": "x" * 2000}]}
        assert client.post("/v1/tasks", headers={**auth(keys["acme"]), "Idempotency-Key": "key-12346"}, json=large).status_code == 413
        tenants.quotas = QuotaManager({"acme": QuotaConfig(0.01, 1, 1, 4), "globex": QuotaConfig(100, 100, 1, 4)})
        first = client.post("/v1/chat/completions", headers=auth(keys["acme"]), json=body)
        assert first.status_code == 200
        limited = client.post("/v1/chat/completions", headers=auth(keys["acme"]), json=body)
        assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
        lifecycle.dependencies["model"] = lambda: False
        assert client.get("/readyz").status_code == 503
        runner.close_intake()
        refused = client.post("/v1/chat/completions", headers=auth(keys["globex"]), json=body)
        assert refused.status_code == 503 and refused.json()["error"]["code"] == "service_draining"
    store.close()


def test_ask_releases_resources_and_exact_one_shot_approval_creates_linked_retry(tmp_path):
    tenants, keys, store, runner, lifecycle, app, active = make_service(tmp_path)
    with TestClient(app) as client:
        body = {"model": "keystone-itops", "messages": [{"role": "user", "content": "ask for restart"}]}
        response = client.post("/v1/tasks", headers={**auth(keys["acme"]), "Idempotency-Key": "approval-task"}, json=body)
        task_id = response.json()["task_id"]
        waiting = wait(client, keys["acme"], task_id, "awaiting_approval")
        for _ in range(20):
            if not active:
                break
            time.sleep(0.01)
        assert not active
        checkpoint = store.get_task("acme", task_id, include_request=True)["checkpoint"]
        approval = store.approval("acme", task_id, checkpoint["ask_id"])
        assert approval["request"]["tool"] == "svc_restart"
        foreign = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={**auth(keys["globex"]), "Idempotency-Key": "foreign-approval"},
            json={"decision": "approve", "request_hash": approval["request_hash"]},
        )
        assert foreign.status_code == 409
        mismatch = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={**auth(keys["acme"]), "Idempotency-Key": "wrong-hash"},
            json={"decision": "approve", "request_hash": "0" * 64},
        )
        assert mismatch.status_code == 409
        decision = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={**auth(keys["acme"]), "Idempotency-Key": "approval-once"},
            json={"decision": "approve", "request_hash": approval["request_hash"]},
        )
        assert decision.status_code == 202
        retry_id = decision.json()["retry_task_id"]
        assert retry_id and store.get_task("acme", retry_id)["retry_of"] == task_id
        wait(client, keys["acme"], retry_id)
        repeated = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={**auth(keys["acme"]), "Idempotency-Key": "approval-once"},
            json={"decision": "approve", "request_hash": approval["request_hash"]},
        )
        assert repeated.json()["retry_task_id"] == retry_id
        consumed = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={**auth(keys["acme"]), "Idempotency-Key": "approval-twice"},
            json={"decision": "approve", "request_hash": approval["request_hash"]},
        )
        assert consumed.status_code == 409 and not active
    store.close()


def test_sse_heartbeats_are_bounded_and_use_the_declared_interval(tmp_path):
    from keystone.gateway.tasks import event_stream

    async def scenario():
        store = TaskStore(tmp_path / "events.sqlite")
        original, _ = store.create_task("acme", "/v1/tasks", "event-key", {"request": 1})
        stream = event_stream(store, "acme", original["task_id"], heartbeat_seconds=0.1, max_seconds=0.2)
        first = await asyncio.wait_for(stream.__anext__(), 0.1)
        started = time.monotonic()
        second = await asyncio.wait_for(stream.__anext__(), 0.2)
        assert first.startswith("id: 1") and second == ": heartbeat\n\n"
        assert time.monotonic() - started >= 0.07
        await stream.aclose()
        store.close()

    asyncio.run(scenario())
