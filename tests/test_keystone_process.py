from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from keystone.bundle.copy import sha256_file
from keystone.process import (
    OFFLINE_FLAGS,
    ProcessError,
    ProcessSpec,
    ProcessSupervisor,
    llama_server_argv,
    local_artifact,
    offline_environment,
)

ROOT = Path(__file__).parent.parent


def spec(tmp_path: Path, script: Path, *args: str, readiness=None, secret_files=None) -> ProcessSpec:
    arguments = list(args)
    if secret_files:
        arguments.extend(["--api-key", next(iter(secret_files))])
    return ProcessSpec(
        name="fake-server",
        argv=(sys.executable, str(script), *arguments),
        environment={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        readiness=readiness,
        startup_timeout=0.2,
        measured_p99_step_seconds=0.05,
        drain_margin_seconds=0.05,
        binary_sha256=sha256_file(sys.executable),
        secret_files=secret_files or {},
    )


def test_offline_environment_rejects_secrets_and_cache_misses(tmp_path):
    environment = offline_environment({"PATH": "/usr/bin:/bin", "HF_HOME": str(tmp_path)})
    assert all(environment[key] == "1" for key in OFFLINE_FLAGS)
    with pytest.raises(ProcessError):
        offline_environment({"HF_TOKEN": "secret"})
    artifact = tmp_path / "model.gguf"
    artifact.write_bytes(b"GGUF")
    assert local_artifact(artifact, expected_sha256=sha256_file(artifact)) == artifact
    with pytest.raises(ProcessError, match="cache miss"):
        local_artifact(artifact, expected_sha256="0" * 64)


def test_llama_offline_flag_requires_actual_help_support():
    old = (ROOT / "tests" / "fixtures" / "keystone" / "process" / "help-b5401.txt").read_text()
    new = (ROOT / "tests" / "fixtures" / "keystone" / "process" / "help-offline.txt").read_text()
    argv = llama_server_argv("/bin/llama-server", "/models/q.gguf", ["--parallel", "2"], help_text=old)
    assert "--offline" not in argv
    argv = llama_server_argv("/bin/llama-server", "/models/q.gguf", [], help_text=new)
    assert argv[-1] == "--offline"
    with pytest.raises(ProcessError):
        llama_server_argv("/bin/llama-server", "/models/q.gguf", ["--trust-remote-code"], help_text=new)


def test_owned_process_start_ready_stop_and_secret_file_placeholder(tmp_path):
    ready = tmp_path / "ready"
    script = tmp_path / "server.py"
    script.write_text(
        "import pathlib,sys,time\n"
        "assert sys.argv[3] == 'test-local-key'\n"
        "pathlib.Path(sys.argv[1]).write_text('ready')\n"
        "while True: time.sleep(1)\n",
        encoding="utf-8",
    )
    secret = tmp_path / "local-key"
    secret.write_text("test-local-key", encoding="utf-8")
    process = spec(
        tmp_path,
        script,
        str(ready),
        readiness=lambda: ready.exists(),
        secret_files={"secret-file:local-key": str(secret)},
    )
    supervisor = ProcessSupervisor([process], log_directory=tmp_path / "logs")
    supervisor.start_all()
    assert ready.exists() and supervisor.check() == []
    assert "test-local-key" not in json.dumps({"argv": process.argv, "secret_files": process.secret_files})
    supervisor.stop_all()
    assert [event["event"] for event in supervisor.events] == ["started", "ready", "stopped"]


def test_one_bounded_infrastructure_restart_and_complete_cleanup(tmp_path):
    count = tmp_path / "count"
    ready = tmp_path / "ready"
    script = tmp_path / "server.py"
    script.write_text(
        "import pathlib,sys,time\n"
        "count = pathlib.Path(sys.argv[1]); n = int(count.read_text()) if count.exists() else 0\n"
        "count.write_text(str(n + 1))\n"
        "if n == 0: raise SystemExit(1)\n"
        "pathlib.Path(sys.argv[2]).write_text('ready')\n"
        "while True: time.sleep(1)\n",
        encoding="utf-8",
    )
    process = spec(tmp_path, script, str(count), str(ready), readiness=lambda: ready.exists())
    supervisor = ProcessSupervisor([process], log_directory=tmp_path / "logs")
    supervisor.start_all()
    assert count.read_text() == "2" and supervisor.check() == []
    supervisor.stop_all()
    assert any(event.get("restart") == 1 for event in supervisor.events)


def test_readiness_failure_never_leaves_owned_processes(tmp_path):
    script = tmp_path / "server.py"
    script.write_text("import time\nwhile True: time.sleep(1)\n", encoding="utf-8")
    process = spec(tmp_path, script, readiness=lambda: False)
    supervisor = ProcessSupervisor([process], log_directory=tmp_path / "logs")
    with pytest.raises(ProcessError, match="ready"):
        supervisor.start_all()
    assert supervisor._owned == {} and len([event for event in supervisor.events if event["event"] == "started"]) == 2


def test_compose_is_single_runtime_least_privilege_and_gateway_only_published():
    compose = (ROOT / "deployment" / "docker-compose.yml").read_text()
    assert "agent:" not in compose and "network_mode: host" not in compose and "pid: host" not in compose
    assert "--privileged" not in compose and compose.count("ports:") == 1
    assert 'read_only: true' in compose and 'cap_drop: ["ALL"]' in compose and "no-new-privileges:true" in compose
    assert "internal: true" in compose and "networks: [tools, lab]" in compose
    assert "KEYSTONE_TOTAL_CONTEXT" in compose and "KEYSTONE_TOTAL_SLOTS" in compose and '"--jinja"' in compose
    assert '"-ngl", "99"' in compose and '"--require-tier", "T2"' in compose
    for dockerfile in (ROOT / "deployment" / "images").glob("*.Dockerfile"):
        text = dockerfile.read_text()
        assert "USER 10001:10001" in text and "ARG KEYSTONE_" in text and "pip install" not in text


def test_service_process_factory_fake_backed_end_to_end(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from keystone.eval.controls import NullStageModel, ScriptedFactory
    from keystone.service import factory
    from keystone.service.process_mode import provision_tenants, write_secret, write_service_record
    from keystone.toolhost.policy import base_task_policy
    from keystone_support import graph, suite
    from toolsmith.prompting import ChatPromptRenderer

    built = graph(tmp_path / "graph")
    monkeypatch.setattr(factory.KeystoneRuntime, "from_config", lambda *args, **kwargs: built.runtime)
    monkeypatch.setattr(factory, "compose", lambda *args, **kwargs: built)
    monkeypatch.setattr(factory, "prepare_offline", lambda graph: {"offline": True})
    monkeypatch.setattr(factory, "load_suite", lambda path: suite())
    monkeypatch.setattr(factory, "SteadyhandServiceFactory", lambda *args, **kwargs: ScriptedFactory(NullStageModel))
    monkeypatch.setattr(factory.ServiceProcess, "_model_ready", staticmethod(lambda base_url, api_key: True))
    monkeypatch.setattr(ChatPromptRenderer, "from_pretrained", classmethod(lambda cls, *args, **kwargs: object()))
    import tidemark.embeddings

    monkeypatch.setattr(tidemark.embeddings, "HFEmbeddingProvider", lambda *args, **kwargs: object())
    tenants = provision_tenants(tmp_path / "tenants", base_task_policy().as_dict())
    local_key = write_secret(tmp_path / "secrets" / "local.key", "fake-local-key")
    record = write_service_record(
        tmp_path / "service-record.json",
        project_root=ROOT,
        profile="laptop-cpu",
        capacity_plan=None,
        model_url="http://127.0.0.1:1",
        local_key_file=local_key,
        tokenizer="Qwen/Qwen3-8B",
        tokenizer_revision="b968826d9c46dd6066d109eabc6255188de91218",
        model_identity={"control": True},
        slot_context=16384,
        embedding_cache=tmp_path / "hf-cache",
        tenants_file=tenants["configuration"],
        storage_root=tmp_path / "service",
        mirror_root=None,
        process_sha256="1" * 64,
        network_sha256="2" * 64,
        listen_port=18080,
        measured_p99=0.05,
    )
    service = factory.ServiceProcess(record)
    key = tenants["acme"].read_text()
    with TestClient(service.app) as client:
        assert client.get("/readyz").status_code == 200
        response = client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": "keystone-itops", "messages": [{"role": "user", "content": "Inspect web-02"}]},
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"][0]["message"]["content"] == "No action taken."
    assert service._closed is True
