from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import httpx
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .bundle.install import TransactionalInstaller
from .bundle.signing import CosignDriver, LockedBinary, ModelSigningDriver, SigningError, public_key_identity
from .bundle.verify import BundleVerifier, oci_archive_digest
from .config import BASE_CONFIG, lint
from .egress import AllowedFlow, Probe, capture_summary, run_probes
from .process import ProcessSpec, ProcessSupervisor, ReadinessProbe
from .types import KeystoneError

EXIT_OK = 0
EXIT_CONFIG = 2
EXIT_VERIFY = 3
EXIT_UNSUPPORTED = 4
EXIT_OPERATION = 5
EXIT_GATE = 6


def _json(path: str | Path) -> Any:
    try:
        return strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJSONError) as exc:
        raise KeystoneError("JSON document cannot be loaded", pointer=str(path), code="invalid_document") from exc


def _paths(value: Any, base: Path) -> Any:
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if (key in {"path", "pythonpath"} or key.endswith("_file")) and isinstance(item, str):
                candidate = Path(item)
                result[key] = str(candidate if candidate.is_absolute() else base / candidate)
            else:
                result[key] = _paths(item, base)
        return result
    if isinstance(value, list):
        return [_paths(item, base) for item in value]
    return value


def _locked(value: Mapping[str, Any]) -> LockedBinary:
    return LockedBinary.from_lock(value)


def _verifier(bundle: Path, driver_path: Path) -> BundleVerifier:
    driver = _paths(_json(driver_path), driver_path.parent)
    expected = {
        "model_public_key_file",
        "manifest_public_key_file",
        "expected_model_key_id",
        "expected_manifest_key_id",
        "model_path",
        "expected_bundle_sha256",
        "model_signing",
        "cosign",
    }
    if not isinstance(driver, dict) or set(driver) != expected:
        raise KeystoneError("verification driver has unknown or missing fields", pointer=str(driver_path))
    model_public = Path(driver["model_public_key_file"])
    manifest_public = Path(driver["manifest_public_key_file"])
    for name, path in (("model", model_public), ("manifest", manifest_public)):
        if public_key_identity(path) != driver[f"expected_{name}_key_id"]:
            raise KeystoneError("public key identity mismatch", pointer=f"expected_{name}_key_id", code="public_key_mismatch")
    return BundleVerifier(
        bundle,
        model_verifier=ModelSigningDriver(_locked(driver["model_signing"])),
        manifest_verifier=CosignDriver(_locked(driver["cosign"])),
        model_public_key_file=model_public,
        manifest_public_key_file=manifest_public,
        expected_model_key_id=driver["expected_model_key_id"],
        expected_manifest_key_id=driver["expected_manifest_key_id"],
        model_path=driver["model_path"],
        expected_bundle_sha256=driver["expected_bundle_sha256"],
        image_digest_reader=oci_archive_digest,
    )


def _emit(value: Mapping[str, Any]) -> None:
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2, default=str))


def _docker_loader(driver: Mapping[str, Any]):
    binary = _locked(driver["docker"])
    loaded: set[str] = set()

    def inspect(reference: str) -> list[str]:
        try:
            output = binary.run(["image", "inspect", "--format", "{{json .RepoDigests}}", reference])
        except SigningError:
            return []
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return []

    def load(image: Mapping[str, Any], archive: Path) -> None:
        reference = str(image["reference"])
        existing = inspect(reference)
        if reference in existing:
            return
        binary.run(["load", "--input", str(archive)])
        if reference not in inspect(reference):
            raise KeystoneError("loaded image does not match its pinned repo digest", code="image_digest_mismatch")
        loaded.add(reference)

    def unload(image: Mapping[str, Any]) -> None:
        reference = str(image["reference"])
        if reference in loaded:
            binary.run(["image", "rm", reference])
            loaded.remove(reference)

    return load, unload


def _egress_evidence(path: Path) -> Mapping[str, Any]:
    evidence = _json(path)
    if not isinstance(evidence, dict) or evidence.get("status") != "passed" or evidence.get("unexpected_successes") not in (None, []):
        return {"status": "insufficient_evidence", "unexpected_successes": ["invalid_evidence"]}
    required = {"gateway", "core", "model", "guard", "toolhost", "collector", "jaeger", "prometheus"}
    services = {row.get("service") for row in evidence.get("probes", []) if isinstance(row, dict)}
    if not required <= services:
        return {"status": "insufficient_evidence", "unexpected_successes": ["missing_service_probes"]}
    evidence["evidence_id"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    return evidence


def _process_spec(document: Mapping[str, Any]) -> tuple[list[ProcessSpec], Path]:
    if set(document) != {"version", "processes", "log_directory"} or document.get("version") != 1 or not isinstance(document.get("processes"), list):
        raise KeystoneError("process specification must have version 1, processes and log_directory", code="invalid_process_spec")
    if not Path(document["log_directory"]).is_absolute():
        raise KeystoneError("process log_directory must be absolute", code="invalid_process_spec")
    specs = []
    for index, row in enumerate(document["processes"]):
        required = {
            "name",
            "argv",
            "environment",
            "cwd",
            "readiness",
            "startup_timeout",
            "measured_p99_step_seconds",
            "drain_margin_seconds",
            "binary_sha256",
            "secret_files",
        }
        if not isinstance(row, dict) or set(row) != required:
            raise KeystoneError("process row has unknown or missing fields", pointer=f"/processes/{index}")
        readiness = row["readiness"]
        probe = ReadinessProbe(**readiness) if readiness is not None else None
        specs.append(
            ProcessSpec(
                name=row["name"],
                argv=tuple(row["argv"]),
                environment=row["environment"],
                cwd=Path(row["cwd"]) if row["cwd"] is not None else None,
                readiness=probe,
                startup_timeout=row["startup_timeout"],
                measured_p99_step_seconds=row["measured_p99_step_seconds"],
                drain_margin_seconds=row["drain_margin_seconds"],
                binary_sha256=row["binary_sha256"],
                secret_files=row["secret_files"],
            )
        )
    return specs, Path(document["log_directory"])


def _serve(record: str) -> int:
    from .service.factory import ServiceProcess, offline_process_environment

    offline_process_environment()
    service = ServiceProcess(record)
    import uvicorn

    config = uvicorn.Config(
        service.app,
        host=service.listen["host"],
        port=service.listen["port"],
        ssl_keyfile=service.listen["ssl_key_file"],
        ssl_certfile=service.listen["ssl_cert_file"],
        log_level="warning",
        access_log=False,
        timeout_graceful_keep_alive=5,
    )
    server = uvicorn.Server(config)
    try:
        asyncio.run(server.serve())
    finally:
        service.close()
    return EXIT_OK


def _supervise(document: Mapping[str, Any], *, smoke: Mapping[str, Any] | None = None) -> int:
    specs, logs = _process_spec(document)
    supervisor = ProcessSupervisor(specs, log_directory=logs)
    stopped = threading.Event()

    def stop(*_: object) -> None:
        stopped.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, stop)
    supervisor.start_all()
    try:
        if smoke is not None:
            _http_tasks(smoke, expected=5)
        while not stopped.wait(0.5):
            failed = supervisor.check()
            if failed:
                raise KeystoneError("an owned process exited", code="process_exited")
    finally:
        supervisor.stop_all()
    return EXIT_OK


def _secret(path: str | Path) -> str:
    value = Path(path).read_text(encoding="utf-8").strip()
    if not value:
        raise KeystoneError("secret file is empty", code="missing_secret_file")
    return value


def _http_tasks(document: Mapping[str, Any], *, expected: int) -> list[dict[str, Any]]:
    required = {"base_url", "api_key_file", "requests", "timeout_seconds", "verify"}
    if set(document) != required or not isinstance(document["requests"], list) or len(document["requests"]) != expected:
        raise KeystoneError("smoke declaration must contain the exact task count", code="invalid_smoke_declaration")
    if not 1 <= document["timeout_seconds"] <= 300:
        raise KeystoneError("smoke timeout is invalid", code="invalid_smoke_declaration")
    outcomes = []
    with httpx.Client(
        base_url=document["base_url"],
        timeout=document["timeout_seconds"],
        verify=document["verify"],
        trust_env=False,
        headers={"Authorization": "Bearer " + _secret(document["api_key_file"])},
    ) as client:
        for index, prompt in enumerate(document["requests"]):
            started = time.monotonic()
            if not isinstance(prompt, str) or not 1 <= len(prompt) <= 16384:
                raise KeystoneError("smoke prompt is invalid", pointer=f"/requests/{index}")
            body = {"model": "keystone-itops", "messages": [{"role": "user", "content": prompt}]}
            key = f"smoke-{secrets.token_hex(16)}"
            response = client.post("/v1/tasks", json=body, headers={"Idempotency-Key": key})
            if response.status_code != 202:
                raise KeystoneError("smoke task admission failed", code="smoke_admission_failed")
            task = response.json()
            deadline = time.monotonic() + document["timeout_seconds"]
            while task["state"] in ("accepted", "running") and time.monotonic() < deadline:
                time.sleep(0.1)
                response = client.get(task["event_url"].removesuffix("/events"))
                task = response.json()
            if task["state"] != "done":
                raise KeystoneError("smoke task did not complete", code="smoke_task_failed")
            outcomes.append({"task_id": task["task_id"], "state": task["state"], "elapsed_seconds": time.monotonic() - started})
    return outcomes


def _compose(arguments: argparse.Namespace, action: str) -> int:
    driver = _paths(_json(arguments.driver_config), Path(arguments.driver_config).parent)
    binary = _locked(driver["docker"])
    profile_overlay = "docker-compose.laptop-cpu.yml" if arguments.profile == "laptop-cpu" else "docker-compose.onprem-gpu.yml"
    compose = Path("deployment")
    if action == "up":
        argv = ["compose", "-f", str(compose / "docker-compose.yml"), "-f", str(compose / profile_overlay), "up", "--detach", "--wait", "--wait-timeout", "180"]
    else:
        argv = ["compose", "-f", str(compose / "docker-compose.yml"), "-f", str(compose / profile_overlay), "down", "--timeout", "120", "--volumes=false"]
    allowed = {
        key: value
        for key, value in os.environ.items()
        if key in {"HOME", "DOCKER_CONFIG", "PATH", "LC_ALL"} or (key.startswith("KEYSTONE_") and not any(word in key for word in ("TOKEN", "PASSWORD", "SECRET")))
    }
    binary.run(argv, extra_environment=allowed)
    if action == "up":
        smoke = _json(arguments.smoke_config)
        _http_tasks(smoke, expected=5)
    return EXIT_OK


def _quick_gate(arguments: argparse.Namespace) -> int:
    from telltale.slo import load_slo, p95

    document = _json(arguments.gate_config)
    if not isinstance(document, dict) or set(document) != {"slo_path", "service"}:
        raise KeystoneError("quick gate requires exactly slo_path and service", code="invalid_gate_config")
    slo = load_slo(document["slo_path"])
    if not slo.approved:
        return _result(EXIT_UNSUPPORTED, {"status": "not_run:slo_not_approved", "quick": True, "release_accepted": False})
    outcomes = _http_tasks(document["service"], expected=20)
    wall_p95 = p95([row["elapsed_seconds"] for row in outcomes])
    threshold = slo.thresholds["task_wall_p95_s"]
    passed = wall_p95 is not None and threshold is not None and wall_p95 <= threshold
    return _result(
        EXIT_OK if passed else EXIT_GATE,
        {
            "status": "quick_gate_passed" if passed else "quick_gate_failed",
            "quick": True,
            "tasks": len(outcomes),
            "slo_probe": {"task_wall_p95_s": wall_p95, "threshold_s": threshold},
            "release_accepted": False,
        },
    )


def _result(code: int, value: Mapping[str, Any]) -> int:
    _emit(value)
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="keystone")
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="configuration commands")
    actions = config.add_subparsers(dest="action", required=True)
    check = actions.add_parser("lint", help="validate a configuration and print its redacted identity")
    check.add_argument("--config", default=str(BASE_CONFIG))
    check.add_argument("--profile", required=True)
    check.add_argument("--set", action="append", default=[], metavar="POINTER=JSON")
    verify = commands.add_parser("verify", help="offline exact-byte bundle verification")
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--driver-config", required=True)
    install = commands.add_parser("install", help="verified transactional bundle installation")
    install.add_argument("--bundle", required=True)
    install.add_argument("--driver-config", required=True)
    install.add_argument("--install-root", required=True)
    install.add_argument("--egress-evidence", required=True)
    up = commands.add_parser("up", help="start a declared process or Compose service")
    up.add_argument("--profile", required=True, choices=("onprem-gpu", "laptop-cpu"))
    up.add_argument("--child", choices=("core", "guard", "toolhost"))
    up.add_argument("--service-record")
    up.add_argument("--process-spec")
    up.add_argument("--driver-config")
    up.add_argument("--smoke-config")
    down = commands.add_parser("down", help="stop a declared Compose service")
    down.add_argument("--profile", required=True, choices=("onprem-gpu", "laptop-cpu"))
    down.add_argument("--driver-config", required=True)
    egress = commands.add_parser("egress-check", help="run explicit probes and validate complete pcap evidence")
    egress.add_argument("--declaration", default="evaluation/data/keystone_egress_v1.json")
    egress.add_argument("--service")
    egress.add_argument("--execute", action="store_true")
    egress.add_argument("--pcap")
    egress.add_argument("--pcap-metadata")
    egress.add_argument("--allowlist")
    gate = commands.add_parser("gate", help="quick service gate only; never the release gate")
    gate.add_argument("--quick", action="store_true", required=True)
    gate.add_argument("--gate-config", required=True)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "config":
            overrides = {}
            for item in arguments.set:
                pointer, separator, value = item.partition("=")
                if not separator:
                    return _result(EXIT_CONFIG, {"status": "invalid", "code": "bad_override", "pointer": pointer})
                try:
                    overrides[pointer] = json.loads(value)
                except json.JSONDecodeError:
                    return _result(EXIT_CONFIG, {"status": "invalid", "code": "bad_override", "pointer": pointer})
            result = lint(arguments.config, arguments.profile, overrides=overrides)
            return _result(EXIT_OK if result["status"] == "ok" else EXIT_CONFIG, result)
        if arguments.command == "verify":
            result = _verifier(Path(arguments.bundle), Path(arguments.driver_config)).verify()
            return _result(EXIT_OK if result["status"] == "verified" else EXIT_VERIFY, result)
        if arguments.command == "install":
            bundle = Path(arguments.bundle)
            driver = _paths(_json(arguments.driver_config), Path(arguments.driver_config).parent)
            manifest_images = _json(bundle / "MANIFEST.json")["images"]
            if manifest_images and "docker" not in driver:
                return _result(EXIT_UNSUPPORTED, {"status": "unsupported:docker_lock_required", "release_accepted": False})
            load, unload = _docker_loader(driver) if manifest_images else (lambda image, path: None, lambda image: None)
            installer = TransactionalInstaller(
                bundle,
                arguments.install_root,
                verifier=_verifier(bundle, Path(arguments.driver_config)),
                image_loader=load,
                image_unloader=unload if manifest_images else None,
                egress_checker=lambda context: _egress_evidence(Path(arguments.egress_evidence)),
            )
            result = installer.install()
            return _result(EXIT_OK if result["status"] in ("installed", "already_installed") else EXIT_VERIFY, result)
        if arguments.command == "up":
            if arguments.child == "core":
                if not arguments.service_record:
                    raise KeystoneError("--service-record is required for the core", code="missing_service_record")
                return _serve(arguments.service_record)
            if arguments.child:
                if not arguments.process_spec:
                    raise KeystoneError("--process-spec is required for a child process", code="missing_process_spec")
                return _supervise(_json(arguments.process_spec))
            if arguments.process_spec:
                document = _json(arguments.process_spec)
                return _supervise(document, smoke=_json(arguments.smoke_config) if arguments.smoke_config else None)
            if not arguments.driver_config or not arguments.smoke_config:
                raise KeystoneError("Compose up requires --driver-config and --smoke-config", code="missing_driver_config")
            return _compose(arguments, "up")
        if arguments.command == "down":
            return _compose(arguments, "down")
        if arguments.command == "egress-check":
            declaration = _json(arguments.declaration)
            probes = [
                Probe(arguments.service or "host", row["kind"], row["target"], row["port"])
                for row in declaration["probe_matrix"]
            ]
            result = run_probes(probes) if arguments.execute else {"status": "declaration_only_not_run", "probes": [], "unexpected_successes": []}
            if arguments.pcap and arguments.pcap_metadata:
                metadata = _json(arguments.pcap_metadata)
                flows = [AllowedFlow(**row) for row in (_json(arguments.allowlist) if arguments.allowlist else [])]
                result["capture"] = capture_summary(arguments.pcap, allowlist=flows, **metadata)
            else:
                result["capture"] = {"status": "insufficient_evidence", "reason": "missing_capture"}
            return _result(EXIT_OK if result["status"] == "passed" and result["capture"]["status"] == "verified_zero_non_allowlisted" else EXIT_VERIFY, result)
        if arguments.command == "gate":
            return _quick_gate(arguments)
    except KeyboardInterrupt:
        return _result(130, {"status": "interrupted"})
    except (KeystoneError, OSError, ValueError, httpx.HTTPError, subprocess.SubprocessError) as exc:
        code = getattr(exc, "code", "operation_failed")
        pointer = getattr(exc, "pointer", None)
        return _result(EXIT_UNSUPPORTED if str(code).startswith(("unsupported", "not_run")) else EXIT_OPERATION, {"status": "failed", "code": code, "pointer": pointer})
    except Exception:
        return _result(EXIT_OPERATION, {"status": "failed", "code": "internal_error", "pointer": None})
    return _result(EXIT_CONFIG, {"status": "invalid_command"})


if __name__ == "__main__":
    sys.exit(main())
