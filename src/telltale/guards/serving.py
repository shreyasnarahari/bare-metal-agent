"""Guard serving: exact local model files, the separated guard environment, the Qwen3Guard server, and load latency.

**Models.** ``verify_model_dir`` checks a local directory against the complete pinned file inventory in
``evaluation/locks/telltale.json`` (``guards.models.<key>.files``: every file's size and SHA-256, weights included) and
refuses anything else as ``unsupported:guard_identity``. No file is downloaded while scoring.

**Environments.** ``guard_environment`` provisions (or checks ``TELLTALE_GUARD_PYTHON`` against) the locked,
hash-pinned, wheel-only CPython 3.12 environment for the prompt-injection classifier and Presidio/spaCy
(``guards.environment``: ``huggingface-hub<1`` there). vLLM keeps part 2's environment (``huggingface-hub>=2``).
``check_separated`` refuses a guard environment that is the vLLM one, holds vLLM, or holds the archived LLM Guard;
the Hub constraint conflict is never resolved by upgrading one side.

**Qwen3Guard.** ``guard_server`` launches the pinned Qwen3Guard-Gen-0.6B with vLLM at the measured guard context and
sequence bound (part 2's co-host fit decides whether it fits beside the agent at all; an impossible shape stays
``did_not_fit``). It serves ``/v1/completions`` on loopback only; requests go through the runtime's vLLM admission.

**Latency under load.** ``latency_under_load`` measures guard calls while a caller-supplied agent load runs, after
excluded warmups, and reports nearest-rank p50/p95 with the load's own evidence. It asserts no target.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..locks import load_lock

GUARD_ENV_PYTHON = "3.12"
FORBIDDEN_PACKAGES = ("llm-guard", "vllm")
PROBE = """import importlib.metadata as m, json, sys, sysconfig
print(json.dumps([list(sys.version_info[:2]),sysconfig.get_path('purelib'),
 {d.name.lower().replace('_','-'):d.version for d in m.distributions()}]))"""


def guards_lock(lock: Any = None) -> Mapping[str, Any]:
    return (lock or load_lock()).document["guards"]


def file_sha256(path: str | Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def verify_model_dir(key: str, directory: str | Path, *, lock: Any = None) -> dict[str, Any]:
    """Every pinned file present with its exact size and SHA-256 (module docstring)."""
    models = guards_lock(lock)["models"]
    if key not in models:
        raise ValueError(f"unsupported:guard_identity: no locked guard model {key!r}")
    model, directory = models[key], Path(directory)
    for name, pin in model["files"].items():
        path = directory / name
        if not path.is_file() or path.stat().st_size != pin["size"] or file_sha256(path) != pin["sha256"]:
            raise ValueError(f"unsupported:guard_identity:{name}")
    return {"key": key, "repo": model["repo"], "revision": model["revision"], "files": len(model["files"]),
            "verified": True, "identity_sha256": identity_sha256(key, lock=lock)}


def identity_sha256(key: str, *, lock: Any = None, extra: Mapping[str, Any] | None = None) -> str:
    """A guard's identity hash: its locked repository, revision and file inventory (plus any declared settings)."""
    model = guards_lock(lock)["models"][key]
    value = {"key": key, "repo": model["repo"], "revision": model["revision"], "files": model["files"],
             "extra": dict(extra or {})}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _probe(python: str | Path, env: Mapping[str, str]) -> tuple[list[int], str, dict[str, str]]:
    version, site, installed = json.loads(subprocess.check_output([str(python), "-I", "-c", PROBE], env=dict(env)))
    return version, site, installed


def guard_environment(directory: str | Path, python: str | Path | None = None, *, lock: Any = None) -> tuple[Path, dict[str, Any]]:
    """Provision (``uv``, hash-pinned wheels only, no dependency resolution) or check the guard environment."""
    spec = guards_lock(lock)["environment"]
    packages, urls = spec["packages"], spec["url_wheels"]
    env = {"PATH": os.environ["PATH"], "HOME": str(Path.home()), "PYTHONNOUSERSITE": "1"}
    if not python:
        target = Path(directory).resolve() / "guard"
        python = target / "bin" / "python"
        if not Path(python).exists():
            subprocess.run(["uv", "venv", "--python", spec["python"], str(target)], env=env, check=True)
            requirements = target / "requirements.txt"
            lines = [f"{name} --hash=sha256:{digest}\n" for name, digest in packages.items()]
            lines += [f"{item['name']} @ {item['url']} --hash=sha256:{item['sha256']}\n" for item in urls]
            requirements.write_text("".join(lines))
            command = ["uv", "pip", "install", "--python", str(python), "--require-hashes", "--only-binary", ":all:",
                       "--no-deps", "-r", str(requirements)]
            if spec.get("extra_index_url"):
                command[3:3] = ["--extra-index-url", spec["extra_index_url"], "--index-strategy", "unsafe-best-match"]
            subprocess.run(command, check=True, env=env)
    version, _, installed = _probe(python, env)
    expected = dict(name.split("==") for name in packages)
    expected.update({item["name"]: item["version"] for item in urls})
    if version != [int(part) for part in spec["python"].split(".")] or installed != expected:
        raise ValueError("unsupported:environment_mismatch")
    return Path(python), check_separated(installed, lock=lock)


def check_separated(installed: Mapping[str, str], *, lock: Any = None) -> dict[str, Any]:
    """The guard environment holds no vLLM or archived LLM Guard and keeps ``huggingface-hub<2`` (module docstring)."""
    found = sorted(set(installed) & set(FORBIDDEN_PACKAGES))
    if found:
        raise ValueError(f"unsupported:environment_mismatch: the guard environment must not hold {found}")
    hub = installed.get("huggingface-hub")
    vllm_hub = next((p.split("==")[1] for p in (lock or load_lock()).document["observability"]["environments"]["vllm"]
                     if p.startswith("huggingface-hub==")), None)
    if hub is None or int(hub.split(".")[0]) >= 2 or vllm_hub is None or int(vllm_hub.split(".")[0]) < 2:
        raise ValueError("unsupported:environment_mismatch: the Hub constraint must stay split across environments")
    return {"guard_huggingface_hub": hub, "vllm_huggingface_hub": vllm_hub, "separated": True,
            "llm_guard": False, "vllm_in_guard_env": False}


def guard_server(python: str | Path, directory: str | Path, api_key: str, log_path: str | Path, *, context: int,
                 max_num_seqs: int, gpu_memory_utilization: float, port: int, otlp_port: int | None = None) -> Any:
    """The pinned Qwen3Guard-Gen-0.6B under vLLM at a measured shape (loopback only)."""
    from whetstone.serving import VllmServer

    verify_model_dir("qwen3guard-gen-0.6b", directory)
    return VllmServer(python, directory, api_key, log_path, alias="qwen3guard-gen-0.6b", max_model_len=context,
                      max_num_seqs=max_num_seqs, dtype="float16", gpu_memory_utilization=gpu_memory_utilization,
                      port=port, otlp_port=otlp_port)


def nearest_rank(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q * len(ordered)) - 1)]


def latency_under_load(check: Callable[[], Any], load: Callable[[threading.Event], Mapping[str, Any]], *,
                       samples: int = 50, warmup: int = 2, clock: Callable[[], float] = time.monotonic,
                       evidence: str = "live") -> dict[str, Any]:
    """Guard-call latency while ``load`` runs (until the event is set); warmups are excluded and kept visible."""
    stop, outcome = threading.Event(), {}

    def run_load() -> None:
        outcome.update(load(stop))

    worker = threading.Thread(target=run_load, name="telltale-guard-load", daemon=True)
    worker.start()
    latencies, errors = [], []
    try:
        for index in range(warmup + samples):
            started = clock()
            try:
                check()
            except Exception as exc:  # noqa: BLE001 - recorded; a failed call is never a latency sample
                errors.append(type(exc).__name__)
                continue
            if index >= warmup:
                latencies.append((clock() - started) * 1000)
    finally:
        stop.set()
        worker.join(timeout=600)
    status = "measured" if latencies and not errors else "incomplete" if latencies else "unsupported:guard_backend"
    return {"status": status, "samples": len(latencies), "warmups_excluded": warmup, "errors": errors[:16],
            "p50_ms": nearest_rank(latencies, 0.5), "p95_ms": nearest_rank(latencies, 0.95), "load": dict(outcome),
            "evidence": evidence, "targets_asserted": False}


__all__ = ["GUARD_ENV_PYTHON", "check_separated", "file_sha256", "guard_environment", "guard_server", "guards_lock",
           "identity_sha256", "latency_under_load", "nearest_rank", "verify_model_dir"]
