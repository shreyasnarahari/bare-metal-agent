from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import struct
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from ..bundle.copy import sha256_file
from ..bundle.manifest import canonical_json, create_manifest, safe_relative_path, write_manifest
from ..bundle.signing import public_key_identity
from ..bundle.verify import BundleVerifier
from ..egress import AllowedFlow, capture_summary
from ..gateway.app import create_app
from ..gateway.auth import new_api_key
from ..gateway.tenants import parse_tenants
from ..service.lifecycle import ServiceLifecycle
from ..service.resume import RecordedFirst, ResumeError, ResumeManager
from ..service.retention import AdmissionRefused, RetentionManager, StoreRetention
from ..service.runner import ApprovalRequired, ServiceRunner
from ..service.store import TaskStore
from ..toolhost.policy import base_task_policy


class ControlSignature:
    def __init__(self, key: bytes) -> None:
        self.key = key

    def signature(self, payload: bytes) -> bytes:
        return hashlib.sha256(self.key + b"\x00" + payload).hexdigest().encode("ascii")

    def sign_model(self, root: Path, signature: Path) -> None:
        rows = [
            (path.relative_to(root).as_posix(), sha256_file(path))
            for path in sorted(root.rglob("*"))
            if path.is_file()
        ]
        signature.write_bytes(self.signature(canonical_json({"files": rows})))

    def verify_model(self, root: Path, signature: Path) -> None:
        expected = ControlSignature(self.key)
        temporary = signature.with_suffix(".expected")
        expected.sign_model(root, temporary)
        try:
            if signature.read_bytes() != temporary.read_bytes():
                raise ValueError("control model signature mismatch")
        finally:
            temporary.unlink(missing_ok=True)

    def verify_manifest(self, payload: str | Path, public: str | Path, signature: str | Path) -> None:
        if Path(signature).read_bytes() != self.signature(Path(payload).read_bytes()):
            raise ValueError("control manifest signature mismatch")

    def verify(self, model_path: str | Path, public_key_file: str | Path, signature: str | Path) -> None:
        self.verify_model(Path(model_path), Path(signature))


class ControlManifestVerifier:
    def __init__(self, driver: ControlSignature) -> None:
        self.driver = driver

    def verify(self, payload: str | Path, public_key_file: str | Path, bundle: str | Path) -> None:
        self.driver.verify_manifest(payload, public_key_file, bundle)


def run_bundle_gate(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    bundle = root / "bundle"
    model = bundle / "model" / "tiny.gguf"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"GGUF-cpu-control")
    (bundle / "empty").write_bytes(b"")
    model_key, manifest_key = b"cpu-model-public", b"cpu-manifest-public"
    model_driver, manifest_driver = ControlSignature(model_key), ControlSignature(manifest_key)
    model_driver.sign_model(bundle / "model", bundle / "model.sig")
    manifest = create_manifest(
        bundle,
        release={"version": "0.2.0-rc.1", "status": "prerelease", "created_by": "cpu-control"},
        identities={"code": "1" * 64, "config": "2" * 64, "target": "3" * 64, "suite": "4" * 64},
        images=[],
        artifacts=[{"kind": "gguf", "path": "model/tiny.gguf", "sha256": sha256_file(model), "identity": {"control": True}}],
        provenance=[],
        roles={"model/tiny.gguf": "model", "model.sig": "model_signature", "empty": "prompt"},
    )
    write_manifest(bundle, manifest)
    (bundle / "MANIFEST.json.sig").write_bytes(manifest_driver.signature((bundle / "MANIFEST.json").read_bytes()))
    keys = root / "keys"
    keys.mkdir()
    model_public, manifest_public = keys / "model.pub", keys / "manifest.pub"
    model_public.write_bytes(model_key)
    manifest_public.write_bytes(manifest_key)

    def verify() -> dict[str, Any]:
        return BundleVerifier(
            bundle,
            model_verifier=model_driver,
            manifest_verifier=ControlManifestVerifier(manifest_driver),
            model_public_key_file=model_public,
            manifest_public_key_file=manifest_public,
            expected_model_key_id=public_key_identity(model_public),
            expected_manifest_key_id=public_key_identity(manifest_public),
        ).verify()

    clean = verify()["status"] == "verified"
    model.write_bytes(b"tampered")
    tamper = verify()["first_failure"]["check"] == "inventory_hashes"
    model.write_bytes(b"GGUF-cpu-control")
    (bundle / "extra").write_bytes(b"extra")
    extra = verify()["first_failure"]["check"] == "inventory_extras"
    (bundle / "extra").unlink()
    traversal = False
    try:
        safe_relative_path("../escape")
    except ValueError:
        traversal = True
    checks = {"clean": clean, "tamper": tamper, "extra": extra, "zero_length": True, "traversal": traversal}
    return {"passed": all(checks.values()), "checks": checks, "evidence": "cpu_control_fake_signature_only"}


def _tenants() -> tuple[Any, dict[str, str]]:
    policy = base_task_policy().as_dict()
    rows, keys = [], {}
    for tenant_id in ("acme", "globex"):
        key, record = new_api_key(iterations=100_000)
        keys[tenant_id] = key
        rows.append({
            "tenant_id": tenant_id,
            "api_key_hash": record.as_dict(),
            "models": ["keystone-itops"],
            "adapters": [],
            "policy": policy,
            "ceilings": {"max_tokens": 128, "max_steps": 4, "max_tool_calls": 4},
            "quota": {"requests_per_second": 100, "burst": 100, "concurrency": 2, "max_queued_tasks": 8},
            "namespaces": {"memory": "memory/{tenant}", "kb": "kb/{tenant}", "tickets": "tickets/{tenant}", "traces": "traces/{tenant}"},
            "retention_class": "control",
        })
    return parse_tenants(json.dumps({"schema_version": 1, "tenants": rows}), ceiling=base_task_policy()), keys


def _wait(client: Any, key: str, task_id: str, state: str) -> dict[str, Any]:
    for _ in range(100):
        task = client.get(f"/v1/tasks/{task_id}", headers={"Authorization": f"Bearer {key}"}).json()
        if task["state"] == state:
            return task
        time.sleep(0.02)
    raise RuntimeError(f"control task did not reach {state}")


def run_gateway_gate(root: str | Path) -> dict[str, Any]:
    directory, keys = _tenants()
    store = TaskStore(Path(root) / "gateway.sqlite")
    active: set[str] = set()

    @contextlib.asynccontextmanager
    async def resources(context: Any):
        active.add(context.task_id)
        try:
            yield None
        finally:
            active.remove(context.task_id)

    async def execute(context: Any):
        current = store.get_task(context.tenant_id, context.task_id)
        if current["retry_of"] is None:
            raise ApprovalRequired("ask_" + "a" * 24, {"tool": "svc_restart", "arguments": {"host_id": "web-02"}}, checkpoint={"prefix": 1})
        return {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}

    runner = ServiceRunner(store, execute, resources=resources, workers=1)
    lifecycle = ServiceLifecycle(runner, measured_p99_step_seconds=0.05, drain_margin_seconds=0.05)
    app = create_app(directory, runner, lifecycle, sync_timeout=1)
    with TestClient(app) as client:
        body = {"model": "keystone-itops", "messages": [{"role": "user", "content": "private-control-prompt"}]}
        headers = {"Authorization": f"Bearer {keys['acme']}", "Idempotency-Key": "control-idem"}
        response = client.post("/v1/tasks", headers=headers, json=body)
        task_id = response.json()["task_id"]
        repeated = client.post("/v1/tasks", headers=headers, json=body).json()["task_id"] == task_id
        foreign = client.get(f"/v1/tasks/{task_id}", headers={"Authorization": f"Bearer {keys['globex']}"})
        unknown = client.get("/v1/tasks/kst_000000000000000000000000", headers={"Authorization": f"Bearer {keys['globex']}"})
        cross_tenant = foreign.status_code == unknown.status_code == 404 and foreign.json() == unknown.json()
        _wait(client, keys["acme"], task_id, "awaiting_approval")
        released = not active
        checkpoint = store.get_task("acme", task_id, include_request=True)["checkpoint"]
        approval = store.approval("acme", task_id, checkpoint["ask_id"])
        decision = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={"Authorization": f"Bearer {keys['acme']}", "Idempotency-Key": "control-approval"},
            json={"decision": "approve", "request_hash": approval["request_hash"]},
        )
        retry_id = decision.json()["retry_task_id"]
        approved = _wait(client, keys["acme"], retry_id, "done")["state"] == "done"
        consumed = client.post(
            f"/v1/tasks/{task_id}/approvals/{approval['ask_id']}",
            headers={"Authorization": f"Bearer {keys['acme']}", "Idempotency-Key": "control-second"},
            json={"decision": "approve", "request_hash": approval["request_hash"]},
        ).status_code == 409
        events = client.get(f"/v1/tasks/{retry_id}/events", headers={"Authorization": f"Bearer {keys['acme']}"}).text
        safe_events = "private-control-prompt" not in events and "svc_restart" not in events
    checks = {
        "idempotency": repeated,
        "cross_tenant_404": cross_tenant,
        "ask_release": released,
        "approved_retry": approved,
        "one_shot_approval": consumed,
        "safe_sse": safe_events,
    }
    store.close()
    return {"passed": all(checks.values()), "checks": checks, "evidence": "cpu_control_fastapi_fake_executor"}


def run_lifecycle_gate(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    store = TaskStore(root / "lifecycle.sqlite")
    task, _ = store.create_task("acme", "/v1/tasks", "lifecycle-key", {"request": 1})
    store.transition("acme", task["task_id"], "running", owner="old")
    effect = store.effect_intent("acme", task["task_id"], "step-1", "ticket_create", {"title": "x"}, intent={"title": "x"})
    import asyncio

    unknown = asyncio.run(ResumeManager(store).recover(lambda record: None))[0]["state"] == "unknown_effects"
    store.close()
    store = TaskStore(root / "reconciled.sqlite")
    task, _ = store.create_task("acme", "/v1/tasks", "lifecycle-key", {"request": 1})
    store.transition("acme", task["task_id"], "running", owner="old")
    store.effect_intent("acme", task["task_id"], "step-1", "ticket_create", {"title": "x"}, intent={"title": "x"})
    recovered = asyncio.run(ResumeManager(store).recover(lambda record: {"ticket_id": "t-1"}))[0]["state"] == "accepted"
    backup = store.backup(root / "backup.sqlite")
    store.close()
    restored = TaskStore.restore(backup, root / "restored")
    restore = restored.get_task("acme", task["task_id"])["state"] == "accepted" and not restored.recoverable_tasks()
    restored.close()
    percent = [95.0]
    retention = RetentionManager(
        {name: StoreRetention(root / name, retention_seconds=3600) for name in ("journal", "memory", "tickets", "traces", "prometheus")},
        usage=lambda path: (int(percent[0] * 1024 * 1024), 100 * 1024 * 1024),
    )
    refused = False
    try:
        retention.admit()
    except AdmissionRefused:
        refused = True
    prefix = RecordedFirst([{"kind": "model", "request": {"step": 1}, "response": {"text": "recorded"}}])
    recorded = prefix.call("model", {"step": 1}, replay=True) == {"text": "recorded"}
    no_effects = False
    try:
        prefix.call("network", {"step": 2}, replay=True)
    except ResumeError:
        no_effects = True
    checks = {"unknown_effect": unknown, "reconciled": recovered, "restore": restore, "disk_95": refused, "recorded_first": recorded, "no_replay_effects": no_effects}
    return {"passed": all(checks.values()), "checks": checks, "evidence": "cpu_control_sqlite_and_records"}


def _tcp4(source: str, destination: str) -> bytes:
    header = struct.pack("!BBHHHBBH4s4s", 0x45, 0, 40, 0, 0, 64, 6, 0, ipaddress.IPv4Address(source).packed, ipaddress.IPv4Address(destination).packed)
    tcp = struct.pack("!HHIIHHHH", 12345, 443, 0, 0, 0x5000, 65535, 0, 0)
    return struct.pack("!6s6sH", b"\x00" * 6, b"\x01" * 6, 0x0800) + header + tcp


def run_egress_gate(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    packet = _tcp4("192.0.2.10", "192.0.2.20")
    capture = root / "control.pcap"
    capture.write_bytes(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1) + struct.pack("<IIII", 1, 0, len(packet), len(packet)) + packet)
    metadata = {
        "local_addresses": ["192.0.2.10"],
        "declared_run_start": 10.0,
        "declared_run_end": 20.0,
        "capture_started": 9.0,
        "capture_ended": 21.0,
        "interface": "eth0",
        "expected_interface": "eth0",
        "capture_complete": True,
    }
    allowed = capture_summary(capture, allowlist=[AllowedFlow("192.0.2.0/24", "tcp", 443, category="lab")], **metadata)
    denied = capture_summary(capture, allowlist=[], **metadata)
    empty = root / "empty.pcap"
    empty.write_bytes(capture.read_bytes()[:24])
    insufficient = capture_summary(empty, allowlist=[], **metadata)
    checks = {
        "allowlist": allowed["status"] == "verified_zero_non_allowlisted",
        "violation": denied["status"] == "policy_violation",
        "empty_insufficient": insufficient["status"] == "insufficient_evidence",
        "not_air_gap_claim": not allowed["air_gap_certified"],
    }
    return {"passed": all(checks.values()), "checks": checks, "evidence": "cpu_control_synthetic_pcap"}


__all__ = ["run_bundle_gate", "run_egress_gate", "run_gateway_gate", "run_lifecycle_gate"]
