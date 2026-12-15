from __future__ import annotations

import hashlib
import os
import secrets
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import httpx

from ..gateway.auth import new_api_key
from ..manifest import atomic_write_json
from ..process import ProcessSpec, ProcessSupervisor, ReadinessProbe, llama_server_argv


def write_secret(path: str | Path, value: str) -> Path:
    if not value or len(value) > 4096:
        raise ValueError("secret value has an invalid length")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        output.write(value)
        output.flush()
        os.fsync(output.fileno())
    temporary.chmod(0o600)
    os.replace(temporary, destination)
    destination.chmod(0o600)
    return destination


def provision_tenants(root: str | Path, policy: Mapping[str, Any]) -> dict[str, Path]:
    root = Path(root)
    configuration = root / "tenants.json"
    keys = {name: root / "secrets" / f"{name}.key" for name in ("acme", "globex")}
    if configuration.exists() and all(path.exists() for path in keys.values()):
        return {"configuration": configuration, **keys}
    if configuration.exists() or any(path.exists() for path in keys.values()):
        raise ValueError("tenant provisioning is partial; inspect it before replacing any records")
    rows = []
    for tenant_id, key_path in keys.items():
        raw, record = new_api_key()
        write_secret(key_path, raw)
        rows.append(
            {
                "tenant_id": tenant_id,
                "api_key_hash": record.as_dict(),
                "models": ["keystone-itops"],
                "adapters": [],
                "policy": dict(policy),
                "ceilings": {"max_tokens": 512, "max_steps": 8, "max_tool_calls": 12},
                "quota": {"requests_per_second": 4.0, "burst": 8, "concurrency": 2, "max_queued_tasks": 8},
                "namespaces": {
                    "memory": "memory/{tenant}",
                    "kb": "kb/{tenant}",
                    "tickets": "tickets/{tenant}",
                    "traces": "traces/{tenant}",
                },
                "retention_class": "live-unscored",
            }
        )
    atomic_write_json(configuration, {"schema_version": 1, "tenants": rows})
    return {"configuration": configuration, **keys}


def write_service_record(
    path: str | Path,
    *,
    project_root: Path,
    profile: str,
    capacity_plan: Mapping[str, Any] | None,
    model_url: str,
    local_key_file: Path,
    tokenizer: str,
    tokenizer_revision: str,
    model_identity: Mapping[str, Any],
    slot_context: int,
    embedding_cache: Path,
    tenants_file: Path,
    storage_root: Path,
    mirror_root: Path | None,
    process_sha256: str,
    network_sha256: str,
    listen_port: int,
    measured_p99: float | None = None,
) -> Path:
    document = {
        "version": 1,
        "config": {"path": str(project_root / "configs" / "keystone" / "keystone.yaml"), "project_root": str(project_root)},
        "profile": profile,
        "capacity_plan": dict(capacity_plan) if capacity_plan is not None else None,
        "model": {
            "base_url": model_url,
            "api_key_file": str(local_key_file),
            "tokenizer": tokenizer,
            "tokenizer_revision": tokenizer_revision,
            "identity": dict(model_identity),
            "slot_context": slot_context,
        },
        "embedding": {"cache_dir": str(embedding_cache), "offline": True},
        "service": {
            "tenants": str(tenants_file),
            "storage_root": str(storage_root),
            "mirror_root": str(mirror_root) if mirror_root is not None else None,
            "bundle_sha256": None,
            "network_sha256": network_sha256,
            "process_sha256": process_sha256,
            "public_key_id": "process-mode-no-bundle-signature",
            "management_hosts": ["127.0.0.1"],
            "process_mode": True,
            "sync_timeout_seconds": 300,
            "measured_p99_step_seconds": measured_p99,
            "drain_margin_seconds": 1.0,
            "workers": 2,
            "max_pending": 16,
            "retention_days": {"journal": 30, "memory": 30, "tickets": 90, "traces": 7, "prometheus": 15},
        },
        "listen": {"host": "127.0.0.1", "port": listen_port, "ssl_key_file": None, "ssl_cert_file": None},
    }
    atomic_write_json(Path(path), document)
    return Path(path)


def model_spec(
    *,
    server_binary: Path,
    model: Path,
    binary_sha256: str,
    help_text: str,
    extra_args: list[str],
    port: int,
    local_key_file: Path,
    total_context: int,
    total_slots: int,
    log_environment: Mapping[str, str],
    startup_timeout: float = 900,
) -> ProcessSpec:
    argv = llama_server_argv(
        server_binary,
        model,
        [
            "--jinja",
            "-ngl",
            "99",
            "-c",
            str(total_context),
            "--parallel",
            str(total_slots),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            "secret-file:local-key",
            *extra_args,
        ],
        help_text=help_text,
    )
    return ProcessSpec(
        name="keystone-model",
        argv=tuple(argv),
        environment=log_environment,
        cwd=server_binary.parent,
        readiness=ReadinessProbe(port=port, path="/health", timeout_seconds=1),
        startup_timeout=startup_timeout,
        measured_p99_step_seconds=None,
        drain_margin_seconds=5,
        binary_sha256=binary_sha256,
        secret_files={"secret-file:local-key": str(local_key_file)},
    )


def core_spec(*, service_record: Path, profile: str, project_root: Path, port: int, environment: Mapping[str, str], measured_p99: float) -> ProcessSpec:
    return ProcessSpec(
        name="keystone-core",
        argv=(sys.executable, "-m", "keystone.cli", "up", "--profile", profile, "--child", "core", "--service-record", str(service_record)),
        environment={"PATH": "/usr/bin:/bin", "HOME": str(project_root), "PYTHONPATH": str(project_root / "src"), **dict(environment)},
        readiness=ReadinessProbe(port=port, path="/healthz", timeout_seconds=1),
        startup_timeout=300,
        measured_p99_step_seconds=measured_p99,
        drain_margin_seconds=5,
        binary_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
    )


def fake_process_supervisor(root: str | Path, *, port: int) -> tuple[ProcessSupervisor, Path]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    script = root / "fake_server.py"
    script.write_text(
        "from http.server import BaseHTTPRequestHandler,HTTPServer\n"
        "import sys\n"
        "class Handler(BaseHTTPRequestHandler):\n"
        "    def do_GET(self):\n"
        "        if self.path in ('/health','/healthz','/readyz'):\n"
        "            body=b'{\"status\":\"ready\"}'\n"
        "            self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)\n"
        "        else:\n"
        "            self.send_response(404); self.end_headers()\n"
        "    def log_message(self,*args): pass\n"
        f"HTTPServer(('127.0.0.1',{port}),Handler).serve_forever()\n",
        encoding="utf-8",
    )
    spec = ProcessSpec(
        name="keystone-fake-core",
        argv=(sys.executable, str(script)),
        environment={"PATH": "/usr/bin:/bin", "HOME": str(root)},
        readiness=ReadinessProbe(port=port, path="/readyz", timeout_seconds=0.5),
        startup_timeout=2,
        measured_p99_step_seconds=0.05,
        drain_margin_seconds=0.05,
        binary_sha256=hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
    )
    return ProcessSupervisor([spec], log_directory=root / "logs"), script


def api_client(base_url: str, key_file: Path, *, timeout: float = 300) -> httpx.Client:
    return httpx.Client(
        base_url=base_url,
        headers={"Authorization": "Bearer " + Path(key_file).read_text(encoding="utf-8").strip()},
        timeout=timeout,
        trust_env=False,
    )


def submit_task(client: httpx.Client, prompt: str) -> dict[str, Any]:
    response = client.post(
        "/v1/tasks",
        json={"model": "keystone-itops", "messages": [{"role": "user", "content": prompt}]},
        headers={"Idempotency-Key": "smoke-" + secrets.token_hex(16)},
    )
    if response.status_code != 202:
        raise RuntimeError(f"task admission returned {response.status_code}")
    return response.json()


def wait_task(client: httpx.Client, task_id: str, states: tuple[str, ...], *, timeout: float = 300) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/v1/tasks/{task_id}")
        if response.status_code != 200:
            raise RuntimeError(f"task read returned {response.status_code}")
        task = response.json()
        if task["state"] in states:
            return task
        if task["state"] in ("failed", "cancelled", "unknown_effects", "infrastructure_retries_exhausted"):
            raise RuntimeError(f"task ended in {task['state']}")
        time.sleep(0.1)
    raise TimeoutError("task wait exceeded its bound")


def approve_task(client: httpx.Client, waiting: Mapping[str, Any]) -> dict[str, Any]:
    approval = waiting["approval"]
    response = client.post(
        f"/v1/tasks/{waiting['task_id']}/approvals/{approval['ask_id']}",
        json={"decision": "approve", "request_hash": approval["request_hash"]},
        headers={"Idempotency-Key": "smoke-approval-" + secrets.token_hex(16)},
    )
    if response.status_code != 202:
        raise RuntimeError(f"approval returned {response.status_code}")
    retry_id = response.json()["retry_task_id"]
    return wait_task(client, retry_id, ("done",))


__all__ = [
    "api_client",
    "approve_task",
    "core_spec",
    "fake_process_supervisor",
    "model_spec",
    "provision_tenants",
    "submit_task",
    "wait_task",
    "write_secret",
    "write_service_record",
]
