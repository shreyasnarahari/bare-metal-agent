from __future__ import annotations

import dataclasses
import hashlib
import os
import uuid
from pathlib import Path
from typing import Any, Mapping

import httpx
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.prompting import ChatPromptRenderer
from toolsmith.protocols import QWEN3_PROFILE

from ..composer import KeystoneResources, compose, prepare_offline
from ..config import SecretResolver, load_config, load_targets, verify_lock
from ..eval.suite import load_suite
from ..gateway.app import create_app
from ..gateway.auth import TLSAccessPolicy
from ..gateway.tenants import load_tenants
from ..manifest import atomic_write_json
from ..process import MISSING_LIVE_INPUTS
from ..runtime import KeystoneRuntime
from ..types import EvidenceClass, KeystoneError
from . import SERVICE_MANIFEST_VERSION
from .executor import ComposedTaskExecutor
from .lifecycle import ServiceLifecycle
from .live import SteadyhandServiceFactory
from .resume import VerifiedMirror
from .retention import RetentionManager, StoreRetention
from .runner import ServiceRunner
from .store import TaskStore

SERVICE_RECORD_VERSION = 1


class ServiceRecordError(KeystoneError):
    pass


def _read(path: str | Path) -> Any:
    try:
        return strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJSONError) as exc:
        raise ServiceRecordError("service record must be strict UTF-8 JSON", pointer=str(path)) from exc


def _fields(value: Mapping[str, Any], expected: set[str], pointer: str) -> None:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise ServiceRecordError("unknown or missing service-record fields", pointer=pointer)


def _secret(path: str | Path) -> str:
    candidate = Path(path)
    try:
        value = candidate.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        raise ServiceRecordError("secret file cannot be read", code="missing_secret_file") from exc
    if not 8 <= len(value) <= 4096:
        raise ServiceRecordError("secret file has an invalid length", code="missing_secret_file")
    return value


def _capacity(value: Mapping[str, Any] | None) -> Any:
    from tidemark.eval.serving import CapacityPlan

    if value is None:
        return None
    fields = {field.name for field in dataclasses.fields(CapacityPlan)}
    if set(value) != fields:
        raise ServiceRecordError("capacity plan does not contain the complete measured shape", pointer="/capacity_plan")
    return CapacityPlan(**dict(value))


class ServiceProcess:
    def __init__(self, record_path: str | Path) -> None:
        offline_process_environment()
        self.record_path = Path(record_path)
        record = _read(record_path)
        _fields(
            record,
            {"version", "config", "profile", "capacity_plan", "model", "embedding", "service", "listen"},
            "",
        )
        if record["version"] != SERVICE_RECORD_VERSION:
            raise ServiceRecordError("unsupported service record", pointer="/version")
        config_document = record["config"]
        _fields(config_document, {"path", "project_root"}, "/config")
        model = record["model"]
        _fields(
            model,
            {"base_url", "api_key_file", "tokenizer", "tokenizer_revision", "identity", "slot_context"},
            "/model",
        )
        embedding = record["embedding"]
        _fields(embedding, {"cache_dir", "offline"}, "/embedding")
        if embedding["offline"] is not True:
            raise ServiceRecordError("service embedding must be offline", pointer="/embedding/offline")
        service = record["service"]
        _fields(
            service,
            {
                "tenants",
                "storage_root",
                "mirror_root",
                "bundle_sha256",
                "network_sha256",
                "process_sha256",
                "public_key_id",
                "management_hosts",
                "process_mode",
                "sync_timeout_seconds",
                "measured_p99_step_seconds",
                "drain_margin_seconds",
                "workers",
                "max_pending",
                "retention_days",
            },
            "/service",
        )
        listen = record["listen"]
        _fields(listen, {"host", "port", "ssl_key_file", "ssl_cert_file"}, "/listen")
        if service["process_mode"]:
            if listen["host"] not in ("127.0.0.1", "::1") or listen["ssl_key_file"] is not None or listen["ssl_cert_file"] is not None:
                raise ServiceRecordError("process mode must bind loopback without a public TLS listener", pointer="/listen")
        elif listen["ssl_key_file"] is None or listen["ssl_cert_file"] is None:
            raise ServiceRecordError("production requires TLS certificate file references", pointer="/listen")
        if not 1 <= listen["port"] <= 65535:
            raise ServiceRecordError("invalid listener port", pointer="/listen/port")
        self.listen = dict(listen)
        self.config = load_config(
            config_document["path"],
            record["profile"],
            project_root=config_document["project_root"],
        )
        capacity_plan = _capacity(record["capacity_plan"])
        capacity = {"status": "recorded_measured_shape", "evidence": "service_record"}
        runtime = KeystoneRuntime.from_config(self.config, capacity_plan=capacity_plan, capacity=capacity)
        from tidemark.embeddings import BGE_SMALL_EN_V15, HFEmbeddingProvider

        embedder = HFEmbeddingProvider(
            BGE_SMALL_EN_V15,
            cache_dir=embedding["cache_dir"],
            token=None,
            threads=self.config.get("/runtime/embedding_threads"),
            batch_size=self.config.get("/embedding/batch_size"),
        )
        storage_root = Path(service["storage_root"])
        graph = compose(
            self.config,
            KeystoneResources(
                runtime=runtime,
                embedding=embedder,
                cache_root=storage_root / "cache",
                evidence_class=EvidenceClass.LIVE_UNSCORED,
            ),
            SecretResolver.from_config(self.config),
        )
        prepare_offline(graph)
        suite = load_suite(self.config.path("/evaluation/suite"))
        renderer = ChatPromptRenderer.from_pretrained(model["tokenizer"], revision=model["tokenizer_revision"])
        client_factory = SteadyhandServiceFactory(
            model["base_url"],
            _secret(model["api_key_file"]),
            renderer=renderer,
            profile=QWEN3_PROFILE,
            model_identity=model["identity"],
            max_tokens=self.config.get("/sampling/max_tokens"),
            slot_context=model["slot_context"],
        )
        targets_sha256 = load_targets(self.config.path("/evaluation/targets"))[1]
        lock_sha256 = verify_lock(self.config.path("/evaluation/lock"))["lock_sha256"]
        self.store = TaskStore(storage_root / "service" / "tasks.sqlite")
        executor = ComposedTaskExecutor(
            graph,
            suite,
            client_factory,
            storage_root / "service" / "runs",
            targets_sha256=targets_sha256,
            lock_sha256=lock_sha256,
        )
        retention_days = service["retention_days"]
        if not isinstance(retention_days, dict) or set(retention_days) != {"journal", "memory", "tickets", "traces", "prometheus"}:
            raise ServiceRecordError("retention_days must separately declare all five stores", pointer="/service/retention_days")
        retention_paths = {
            name: StoreRetention(storage_root / name, retention_seconds=int(retention_days[name]) * 86400)
            for name in ("journal", "memory", "tickets", "traces", "prometheus")
        }
        for retention in retention_paths.values():
            retention.path.mkdir(parents=True, exist_ok=True)
        retention = RetentionManager(retention_paths)
        self.runner = ServiceRunner(
            self.store,
            executor,
            retention=retention,
            workers=service["workers"],
            max_pending=service["max_pending"],
        )
        self.graph = graph
        self.mirror = VerifiedMirror(service["mirror_root"]) if service["mirror_root"] is not None else None
        self.lifecycle = ServiceLifecycle(
            self.runner,
            dependencies={"model": lambda: self._model_ready(model["base_url"], _secret(model["api_key_file"]))},
            storage_paths={"service": storage_root / "service"},
            flush_callbacks=[self._flush],
            measured_p99_step_seconds=service["measured_p99_step_seconds"],
            drain_margin_seconds=service["drain_margin_seconds"],
        )
        directory = load_tenants(service["tenants"], ceiling=graph.policies.base)
        self.service_manifest = self._manifest(graph, directory, service)
        self.app = create_app(
            directory,
            self.runner,
            self.lifecycle,
            tls=TLSAccessPolicy(production=not service["process_mode"], management_hosts=tuple(service["management_hosts"])),
            sync_timeout=service["sync_timeout_seconds"],
        )
        runtime.start()
        self._closed = False

    @staticmethod
    def _model_ready(base_url: str, api_key: str) -> bool:
        try:
            with httpx.Client(trust_env=False, timeout=1.0) as client:
                response = client.get(base_url.rstrip("/") + "/health", headers={"Authorization": f"Bearer {api_key}"})
                return response.is_success
        except httpx.HTTPError:
            return False

    def _manifest(self, graph: Any, directory: Any, service: Mapping[str, Any]) -> dict[str, Any]:
        tenant_path = Path(service["tenants"])
        document = {
            "version": SERVICE_MANIFEST_VERSION,
            "config_sha256": graph.config.config_hash,
            "graph": graph.identity(),
            "tenant_policy_schema_sha256": hashlib.sha256(tenant_path.read_bytes()).hexdigest(),
            "tenant_key_ids": sorted(directory.by_key_id),
            "public_key_id": service["public_key_id"],
            "bundle_sha256": service["bundle_sha256"],
            "network_allowlist_sha256": service["network_sha256"],
            "process_build_sha256": service["process_sha256"],
            "storage_schema": 1,
            "retention": {"days": dict(service["retention_days"]), "stores": ["journal", "memory", "tickets", "traces", "prometheus"]},
            "missing_inputs": MISSING_LIVE_INPUTS,
        }
        path = Path(service["storage_root"]) / "service" / "SERVICE_MANIFEST.json"
        if path.exists():
            if _read(path) != document:
                raise ServiceRecordError("service manifest differs on reopen", code="service_identity_mismatch")
        else:
            atomic_write_json(path, document)
        return document

    def _flush(self) -> None:
        self.graph.runtime.close()
        if self.mirror is not None:
            backup = self.store.path.parent / "backups" / f"tasks-{uuid.uuid4().hex}.sqlite"
            self.store.backup(backup)
            self.mirror.mirror(
                {
                    "tasks.sqlite": backup,
                    "SERVICE_MANIFEST.json": self.store.path.parent / "SERVICE_MANIFEST.json",
                }
            )
            self.mirror.close()
        self.store.close()
        self._closed = True

    def close(self) -> None:
        if not self._closed:
            self.graph.runtime.close()
            if self.mirror is not None:
                self.mirror.close()
            self.store.close()
            self._closed = True


def offline_process_environment() -> None:
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "VLLM_NO_USAGE_STATS": "1",
            "DO_NOT_TRACK": "1",
        }
    )


__all__ = ["SERVICE_RECORD_VERSION", "ServiceProcess", "ServiceRecordError", "offline_process_environment"]
