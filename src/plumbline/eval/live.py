"""Part 2 live orchestration helpers: the phase map, capacity and parity evidence, and verified Drive restore.

**Phases.** ``PLUMBLINE_PHASES`` maps every live notebook cell to the records it
writes under ``MyDrive/toolsmith/records/<gpu>/plumbline/``; ``phase_coverage``
derives each phase's status (``complete``, ``not_run``, ``did_not_fit``,
``unsupported``, ``failed``) from those records alone. ``live_evidence`` is true
only with a fitted capacity record, a parity record, and a complete clean
baseline whose own summary says ``evidence_class: live``; CPU control records
never count, wherever they are copied.

**Capacity and parity evidence.** ``capacity_evidence`` reads the fitted
capacity record of a shape and refuses one whose ``total_context`` is not
``per_slot_context * total_slots``; ``parity_evidence`` requires a passing
tokenizer-parity record whose GGUF size and SHA-256 match the inspected pins.

**Restore.** ``restore_checkpoint`` copies a durable Drive checkpoint into a
fresh local directory (never over active state): the manifest is read first,
the queue backup must match its SHA-256 and pass ``integrity_check``, every
listed artifact must match its byte count and SHA-256, and anything else is
refused (``RestoreRefused``), never repaired. The restored queue keeps every
committed episode; any attempt that was running when the backup was taken is
marked abandoned (no live claim ownership is ever restored), and committed
records are republished to ``records/``.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tidemark.eval.live import PHASE_STATUSES, Phase, phase_records
from toolsmith.json_utils import StrictJSONError, strict_json_loads

LIVE_VERSION = 1
PLUMBLINE_PHASES: tuple[Phase, ...] = (
    Phase("capacity", "plumbline-capacity-probe", 1, ("capacity/*.json",)),
    Phase("parity", "plumbline-tokenizer-probe", 1, ("parity/*.json",)),
    Phase("agent_smoke", "plumbline-agent-smoke", 1, ("agent-smoke/*.json",)),
    Phase("autotune", "plumbline-autotune", 2, ("autotune/*-autotune.json",)),
    Phase("clean_baseline", "plumbline-clean-baseline", 2, ("clean-baseline/*-summary.json",)),
)
CPU_GATES = {"cpu_gate": "cpu-gate.json", "suite_gate": "suite-gate.json", "runner_gate": "runner-gate.json"}
SCORED_PHASES = ("clean_baseline",)


class RestoreRefused(RuntimeError):
    """A Drive checkpoint cannot be restored exactly (missing, torn, or changed file); nothing was repaired."""


def _status(phase: Phase, records: Sequence[Path]) -> tuple[str, str | None]:
    if phase.name == "capacity":
        fitted = [path for path in records if not path.name.endswith("-did-not-fit.json")]
        if not fitted:
            return ("did_not_fit", "only did-not-fit capacity records") if records else ("not_run", None)
        return "complete", None
    if not records:
        return "not_run", None
    if records[-1].suffix != ".json":
        return "complete", None  # a written report file (RESULTS.md) is its phase's record
    try:
        value = json.loads(records[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "failed", f"unreadable record {records[-1].name}"
    if isinstance(value, dict):
        if value.get("status") in PHASE_STATUSES:
            return value["status"], value.get("reason")
        if value.get("passed") is False:
            return "failed", "not passed"
    return "complete", None


def phase_coverage(gpu_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Every live phase's status on one GPU from its records (paths relative to the GPU's Plumbline folder)."""
    root = Path(gpu_dir)
    out = {}
    for phase in PLUMBLINE_PHASES:
        records = phase_records(root, phase) if root.exists() else []
        status, reason = _status(phase, records)
        out[phase.name] = {"status": status, "reason": reason, "cell": phase.cell, "part": phase.part,
                           "records": [str(path.relative_to(root)) for path in records]}
    for name, file_name in CPU_GATES.items():
        path = root / file_name
        out[name] = {"status": "complete" if path.is_file() else "not_run", "reason": None, "cell": f"plumbline-{name.replace('_', '-')}",
                     "part": 2 if name == "runner_gate" else 1, "records": [file_name] if path.is_file() else [],
                     "evidence": "cpu_control"}
    return out


def live_evidence(gpu_dir: str | Path) -> bool:
    """A fitted capacity record, a parity record, and a complete clean baseline that says ``evidence_class: live``."""
    root = Path(gpu_dir)
    coverage = phase_coverage(root)
    if coverage["capacity"]["status"] != "complete" or coverage["parity"]["status"] != "complete":
        return False
    for name in SCORED_PHASES:
        if coverage[name]["status"] != "complete":
            continue
        for record in coverage[name]["records"]:
            try:
                value = json.loads((root / record).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(value, dict) and value.get("evidence_class") == "live" and value.get("passed") is True:
                return True
    return False


def capacity_evidence(gpu_dir: str | Path, shape: str, *, plan_sha256: str | None = None) -> dict[str, Any]:
    """The fitted capacity record for ``shape`` (the one for ``plan_sha256`` when given); refuses bad arithmetic."""
    root = Path(gpu_dir) / "capacity"
    candidates = sorted(path for path in root.glob(f"{shape}-*.json") if not path.name.endswith("-did-not-fit.json"))
    if plan_sha256 is not None:
        candidates = [path for path in candidates if path.stem.endswith(plan_sha256[:12])]
    if not candidates:
        raise FileNotFoundError(f"no fitted {shape} capacity record; run plumbline-capacity-probe first")
    record = json.loads(candidates[-1].read_text(encoding="utf-8"))
    serving = record.get("serving") or {}
    if serving.get("total_context") != serving.get("per_slot_context", 0) * serving.get("total_slots", 0):
        raise ValueError("the capacity record's total_context is not per_slot_context * total_slots")
    return {"record": candidates[-1].name, "serving": serving, "plan_sha256": record.get("plan_sha256"),
            "fit_attempts": record.get("fit_attempts"), "capabilities": record.get("capabilities")}


def parity_evidence(gpu_dir: str | Path, run_id: str) -> dict[str, Any]:
    """The tokenizer-parity record for ``run_id``: parity passed and the GGUF size and SHA-256 match the pins."""
    path = Path(gpu_dir) / "parity" / f"{run_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    pins = record.get("pins") or {}
    matched = all((pins.get(name) or {}).get("matches") for name in ("gguf_sha256", "size"))
    return {"record": path.name, "passed": bool(record.get("passed")), "pins_match": matched,
            "model": record.get("model")}


def restore_checkpoint(drive_dir: str | Path, local_dir: str | Path) -> dict[str, Any]:
    """Restore a durable Drive checkpoint into a fresh local directory (module docstring)."""
    from ..queue import BackupRefused, SQLiteQueue, sha256_file, verify_backup
    from ..runner import QUEUE_PATH, copy_verified

    drive, local = Path(drive_dir), Path(local_dir)
    if (local / QUEUE_PATH).exists() or (local / "experiment.json").exists():
        raise RestoreRefused(f"{local} already holds an experiment; restore only into a fresh directory")
    try:
        manifest = strict_json_loads((drive / "checkpoints" / "checkpoint.json").read_text(encoding="utf-8"))
    except (OSError, StrictJSONError) as exc:
        raise RestoreRefused(f"no readable Drive checkpoint manifest ({type(exc).__name__})") from None
    if not isinstance(manifest, Mapping) or manifest.get("version") != 1:
        raise RestoreRefused("the Drive checkpoint manifest is not version 1")
    entries = [*manifest["files"], *({"relative_path": item["relative_path"], "sha256": item["sha256"], "bytes": item["bytes"]}
                                     for item in manifest["artifacts"])]
    backup = manifest["queue_backup"]
    for entry in [*entries, backup]:
        source = drive / entry["relative_path"]
        if not source.is_file() or source.stat().st_size != entry["bytes"] or sha256_file(source) != entry["sha256"]:
            raise RestoreRefused(f"{entry['relative_path']} is missing on Drive or differs from the checkpoint manifest")
    try:
        verify_backup(drive / backup["relative_path"], experiment_sha256=manifest["experiment_sha256"],
                      sha256=backup["sha256"])
    except BackupRefused as exc:
        raise RestoreRefused(str(exc)) from None
    for entry in entries:
        copy_verified(drive / entry["relative_path"], local / entry["relative_path"])
    copy_verified(drive / backup["relative_path"], local / QUEUE_PATH)
    copy_verified(drive / backup["relative_path"], local / backup["relative_path"])
    copy_verified(drive / "checkpoints" / "checkpoint.json", local / "checkpoints" / "checkpoint.json")
    from ..manifest import load_experiment_manifest

    experiment = load_experiment_manifest(local / "experiment.json")
    if experiment.sha256 != manifest["experiment_sha256"]:
        raise RestoreRefused("the restored experiment manifest does not hash to the checkpoint's experiment")
    queue = SQLiteQueue(local / QUEUE_PATH, experiment_sha256=manifest["experiment_sha256"],
                        grid_sha256=manifest["grid_sha256"])
    try:
        queue.lock()
        released = queue.release_restored_claims()
        republished = []
        for row in queue.committed():
            record = next((item for item in row["artifacts"] if item["logical_name"] == "record"), None)
            if record is not None:
                copy_verified(local / record["relative_path"], local / "records" / f"{row['episode_id']}.json")
                republished.append(row["episode_id"])
        counts = queue.counts()
    finally:
        queue.close()
    return {"revision": manifest["revision"], "committed": manifest["committed"], "files": len(entries) + 1,
            "released_claims": released, "republished": len(republished), "episodes": counts["episodes"],
            "experiment_sha256": manifest["experiment_sha256"], "queue_backup_sha256": backup["sha256"]}


# Part 5: public phases, isolated environments, pinned caches, and the final evidence barrier

PUBLIC_PHASES: tuple[Phase, ...] = (
    Phase("public_environment", "plumbline-public-environment", 5, ("public-environment/*.json",)),
    Phase("bfcl_smoke", "plumbline-bfcl-smoke", 5, ("bfcl-smoke/*-summary.json",)),
    Phase("bfcl", "plumbline-bfcl", 5, ("bfcl/*-summary.json",)),
    Phase("tau2_smoke", "plumbline-tau2-smoke", 5, ("tau2-smoke/*-summary.json",)),
    Phase("tau2", "plumbline-tau2", 5, ("tau2/*-summary.json",)),
    Phase("vllm_probe", "plumbline-vllm-probe", 5, ("vllm-probe/*-probe.json",)),
    Phase("determinism", "plumbline-determinism", 5, ("determinism/*-summary.json",)),
    Phase("full_matrix", "plumbline-full-matrix", 5, ("full-matrix/*-summary.json",)),
    Phase("compare", "plumbline-compare", 5, ("compare/*.json",)),
    Phase("report", "plumbline-report", 5, ("final-report/*/RESULTS.md",), core=False),
)
ALL_PHASES = PLUMBLINE_PHASES + PUBLIC_PHASES
FINAL_SCORED_PHASES = ("clean_baseline", "full_matrix", "bfcl", "tau2")
PUBLIC_CPU_GATE = "public-gate.json"
ENVIRONMENTS = ("bfcl", "tau2_bench", "vllm")


def full_coverage(gpu_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Every phase of parts 1-5 (and the CPU gates) from records alone; unrun phases are ``not_run``, never zero."""
    root = Path(gpu_dir)
    out = phase_coverage(root)
    for phase in PUBLIC_PHASES:
        records = phase_records(root, phase) if root.exists() else []
        status, reason = _status(phase, records)
        out[phase.name] = {"status": status, "reason": reason, "cell": phase.cell, "part": phase.part,
                           "records": [str(path.relative_to(root)) for path in records]}
    path = root / PUBLIC_CPU_GATE
    out["public_gate"] = {"status": "complete" if path.is_file() else "not_run", "reason": None,
                          "cell": "plumbline-public-gate", "part": 5, "records": [PUBLIC_CPU_GATE] if path.is_file() else [],
                          "evidence": "cpu_control"}
    return out


def final_live_evidence(gpu_dir: str | Path) -> dict[str, Any]:
    """The final report's barrier: fitted capacity, parity, and at least one complete scored phase whose own record says
    ``evidence_class: live`` and ``passed: true``. Lists which scored phases qualify."""
    root = Path(gpu_dir)
    coverage = full_coverage(root)
    qualified = []
    if coverage["capacity"]["status"] == "complete" and coverage["parity"]["status"] == "complete":
        for name in FINAL_SCORED_PHASES:
            if coverage[name]["status"] != "complete":
                continue
            for record in coverage[name]["records"]:
                try:
                    value = json.loads((root / record).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(value, dict) and value.get("evidence_class") == "live" and value.get("passed") is True:
                    qualified.append(name)
                    break
    return {"live": bool(qualified), "phases": qualified, "capacity": coverage["capacity"]["status"],
            "parity": coverage["parity"]["status"]}


def public_cache_layout(cache_dir: str | Path, lock: Mapping[str, Any]) -> dict[str, Path]:
    """Where each pinned public input lives in the evaluation cache (one folder per commit or revision)."""
    root = Path(cache_dir)
    bench = lock["benchmarks"]
    minilm = bench["bfcl"]["embedding_model"]
    awq = lock["vllm"]["model"]
    return {"bfcl_checkout": root / "gorilla" / bench["bfcl"]["source"]["commit"],
            "bfcl_source": root / "gorilla" / bench["bfcl"]["source"]["commit"] / bench["bfcl"]["source"]["subdir"],
            "bfcl_env": root / "envs" / "bfcl", "tau2_checkout": root / "tau2-bench" / bench["tau2_bench"]["source"]["commit"],
            "tau2_env": root / "envs" / "tau2", "vllm_env": root / "envs" / "vllm",
            "minilm": root / "all-MiniLM-L6-v2" / minilm["revision"], "awq": root / "Qwen3-8B-AWQ" / awq["revision"],
            "constraints": root / "constraints"}


def _git(url: str, commit: str, target: Path, sparse: str | None = None) -> list[list[str]]:
    commands = [["git", "init", "-q", str(target)]]
    if sparse is not None:
        commands.append(["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", sparse])
    fetch = ["git", "-C", str(target), "fetch", "-q", "--depth", "1"] + (["--filter=blob:none"] if sparse else [])
    return commands + [fetch + [url, commit], ["git", "-C", str(target), "checkout", "-q", "FETCH_HEAD"]]


def public_provision_commands(cache_dir: str | Path, lock: Mapping[str, Any], *, include_vllm: bool = False,
                              present: Callable[[Path], bool] = Path.exists) -> list[dict[str, Any]]:
    """The exact commands (``argv`` plus an optional ``env``) that fetch and build every missing pinned input.

    Each isolated environment is built with ``uv`` from the lock's exact resolution (a constraints file written from
    ``packages.resolution``), never from a newer resolution; tau2-bench uses its own ``uv.lock`` (``--frozen``)."""
    bench, paths = lock["benchmarks"], public_cache_layout(cache_dir, lock)
    commands: list[dict[str, Any]] = []
    bfcl = bench["bfcl"]
    if not present(paths["bfcl_checkout"] / ".git"):
        commands += [{"argv": argv} for argv in _git(bfcl["source"]["repository"], bfcl["source"]["commit"],
                                                     paths["bfcl_checkout"], sparse=bfcl["source"]["subdir"] + "/*")]
    tau2 = bench["tau2_bench"]
    if not present(paths["tau2_checkout"] / ".git"):
        commands += [{"argv": argv} for argv in _git(tau2["source"]["repository"], tau2["source"]["commit"],
                                                     paths["tau2_checkout"])]
    if not present(paths["bfcl_env"] / "bin" / "python"):
        constraints = paths["constraints"] / "bfcl.txt"
        commands += [{"write": str(constraints), "lines": [f"{name}=={version}" for name, version in
                                                           sorted(bfcl["package"]["resolution"].items())]},
                     {"argv": ["uv", "venv", "-q", "--python", bfcl["package"]["python"], str(paths["bfcl_env"])]},
                     {"argv": ["uv", "pip", "install", "-q", "--python", str(paths["bfcl_env"] / "bin" / "python"),
                               "--index-url", bfcl["package"]["torch_index"], "--extra-index-url", "https://pypi.org/simple",
                               "--index-strategy", "unsafe-best-match", "-c", str(constraints),
                               f"{bfcl['package']['name']}=={bfcl['package']['version']}",
                               *[f"{name}=={version}" for name, version in sorted(bfcl["package"]["extra"].items())]]}]
    if not present(paths["tau2_env"] / "bin" / "python"):
        commands.append({"argv": ["uv", "sync", "-q", "--frozen", "--no-dev", "--python", "3.12",
                                  "--project", str(paths["tau2_checkout"])],
                         "env": {"UV_PROJECT_ENVIRONMENT": str(paths["tau2_env"])}})
    hub = "https://huggingface.co"
    minilm = bfcl["embedding_model"]
    for relative in sorted(minilm["files"]):
        target = paths["minilm"] / relative
        if not present(target):
            commands.append({"argv": ["curl", "-fsSL", "--create-dirs", "-o", str(target),
                                      f"{hub}/{minilm['repo']}/resolve/{minilm['revision']}/{relative}"]})
    if include_vllm:
        vllm = lock["vllm"]
        if not present(paths["vllm_env"] / "bin" / "python"):
            commands += [{"argv": ["uv", "venv", "-q", "--python", "3.12", str(paths["vllm_env"])]},
                         {"argv": ["uv", "pip", "install", "-q", "--python", str(paths["vllm_env"] / "bin" / "python"),
                                   vllm["package"]]}]
        model = vllm["model"]
        for relative in sorted(model["files"]):
            target = paths["awq"] / relative
            if not present(target):
                commands.append({"argv": ["curl", "-fsSL", "--create-dirs", "-o", str(target),
                                          f"{hub}/{model['repo']}/resolve/{model['revision']}/{relative}"]})
    return commands


def _file_problems(root: Path, expected: Mapping[str, Any], label: str) -> list[str]:
    import hashlib

    problems = []
    for relative, pin in sorted(expected.items()):
        digest = pin["sha256"] if isinstance(pin, Mapping) else pin
        path = root / relative
        if not path.is_file():
            problems.append(f"{label}:{relative}:missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{label}:{relative}:sha256_mismatch")
    return problems


def public_cache_status(cache_dir: str | Path, lock: Mapping[str, Any], *, include_vllm: bool = False
                        ) -> dict[str, dict[str, Any]]:
    """Per input: ``ready`` only when every pinned file is present with its hash (problems listed otherwise)."""
    bench, paths = lock["benchmarks"], public_cache_layout(cache_dir, lock)
    groups = {
        "bfcl": _file_problems(paths["bfcl_source"], {**bench["bfcl"]["source"]["files"],
                                                      **{f"bfcl_eval/{k}": v for k, v in bench["bfcl"]["data"]["files"].items()},
                                                      **{f"bfcl_eval/{k}": v for k, v in
                                                         bench["bfcl"]["data"]["function_docs"].items()}}, "bfcl"),
        "tau2_bench": _file_problems(paths["tau2_checkout"], {**bench["tau2_bench"]["source"]["files"],
                                                              **bench["tau2_bench"]["data"]["files"],
                                                              bench["tau2_bench"]["manifest"]["path"]:
                                                                  bench["tau2_bench"]["manifest"]["sha256"]}, "tau2"),
        "minilm": _file_problems(paths["minilm"], bench["bfcl"]["embedding_model"]["files"], "minilm"),
    }
    if include_vllm:
        groups["awq"] = _file_problems(paths["awq"], lock["vllm"]["model"]["files"], "awq")
    return {name: {"ready": not problems, "problems": problems[:20], "problem_count": len(problems)}
            for name, problems in groups.items()}


def probe_public_environment(benchmark: str, python: str | Path | None, lock: Mapping[str, Any], *, work_dir: str | Path,
                             run: Callable[..., Any] | None = None, env: Mapping[str, str] | None = None,
                             timeout_s: float = 600.0) -> dict[str, Any]:
    """The isolated interpreter's versions, driver APIs, installed-file hashes, and driver pins against the lock;
    ``supported`` only on an exact match (anything else is ``unsupported``, never an upgrade or a fallback)."""
    import subprocess

    from .broker import driver_argv, driver_environment
    from .datasets import DRIVERS_DIR, driver_problems

    if benchmark not in ("bfcl", "tau2_bench"):
        raise ValueError("benchmark is bfcl or tau2_bench")
    if not python or not Path(python).exists():
        return {"benchmark": benchmark, "supported": False, "reason": "unsupported:no_isolated_environment",
                "python": str(python)}
    problems = driver_problems(lock)
    pins = lock["benchmarks"][benchmark]
    if benchmark == "bfcl":
        packages = {pins["package"]["name"]: pins["package"]["version"]}
        files = {**pins["source"]["files"], **{f"bfcl_eval/{k}": v for k, v in pins["data"]["files"].items()}}
        driver = DRIVERS_DIR / "bfcl_driver.py"
    else:
        packages = {"tau2": pins["package"]["version"], "litellm": pins["package"]["litellm"]}
        files = {**pins["source"]["files"], **pins["data"]["files"]}
        driver = DRIVERS_DIR / "tau2_driver.py"
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    request, response = work / f"{benchmark}-probe-request.json", work / f"{benchmark}-probe-response.json"
    request.write_text(json.dumps({"packages": sorted(packages), "files": sorted(files)}), encoding="utf-8")
    run = run or subprocess.run
    environment = driver_environment(home=work / "home", threads=1, extra=dict(env or {}))
    try:
        completed = run(driver_argv(python, driver, "probe", str(request), str(response)), env=environment,
                        cwd=str(work), capture_output=True, text=True, timeout=timeout_s, check=False)
        value = json.loads(response.read_text(encoding="utf-8"))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return {"benchmark": benchmark, "supported": False, "reason": f"unsupported:probe_failed:{type(exc).__name__}",
                "python": str(python), "problems": problems}
    del completed
    problems += [f"version:{name}={value['versions'].get(name)}!={version}" for name, version in sorted(packages.items())
                 if value["versions"].get(name) != version]
    problems += [f"api:{name}:{present}" for name, present in sorted(value["apis"].items()) if present is not True]
    problems += [f"file:{name}:{'missing' if value['files'].get(name) is None else 'sha256_mismatch'}"
                 for name, pin in sorted(files.items())
                 if value["files"].get(name) != (pin["sha256"] if isinstance(pin, Mapping) else pin)]
    python_version = tuple(int(part) for part in str(value.get("python", "0.0")).split(".")[:2])
    if python_version < (3, 11):
        problems.append(f"python:{value.get('python')}<3.11 (drivers need -P)")
    return {"benchmark": benchmark, "supported": not problems, "reason": None if not problems else "unsupported:" + problems[0],
            "problems": problems, "python": value.get("python"), "versions": value["versions"],
            "apis": value["apis"], "files_checked": len(files)}


def unsupported_record(benchmark: str, reason: str, **detail: Any) -> dict[str, Any]:
    """The summary a public/determinism cell writes when its probe did not pass (the cell does not start)."""
    return {"benchmark": benchmark, "status": "unsupported", "reason": reason, "passed": False,
            "evidence_class": "not_run", **detail, "results": None}


# Public fleet tuning (unscored; extends the autotune record with broker/driver dimensions)

PUBLIC_FIXED = {
    "user_judge_slot_policy": "shared agent slots for agent/user (user_simulator purpose) and judge-purpose leases; "
                              "every purpose through the one slot pool",
    "embedding": "one CPU MiniLM instance per BFCL driver, exact-text cache, batched; never on the GPU",
    "drivers_per_worker": "one long-lived driver per public episode worker (no per-episode process pool)",
}


def public_fleet_candidates(*, episode_workers: int, vcpus: int) -> list[int]:
    """Driver-fleet sizes to measure: 1 up to the frozen episode workers, bounded by vCPUs (each driver is a process)."""
    limit = max(1, min(int(episode_workers), max(1, int(vcpus) - 1)))
    return sorted({1, limit, *([max(1, limit // 2)] if limit > 2 else [])})


def select_public_fleet(measurements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The fleet with the most completed correct replay-clean units per minute (ties keep the smaller fleet);
    every candidate, including ineligible ones, is kept."""
    eligible = [item for item in measurements if item.get("eligible") and item.get("wall_s")]
    if not eligible:
        return {"selected": None, "reason": "no eligible candidate", "candidates": list(measurements)}
    best = max(eligible, key=lambda item: (item["correct"] / (item["wall_s"] / 60.0), -item["fleet"]))
    return {"selected": best["fleet"], "reason": None, "candidates": list(measurements), "fixed": dict(PUBLIC_FIXED),
            "rule": "completed correct replay-clean units per minute of whole-candidate wall time; ties keep the smaller"}


__all__ = [
    "ALL_PHASES",
    "ENVIRONMENTS",
    "FINAL_SCORED_PHASES",
    "PUBLIC_CPU_GATE",
    "PUBLIC_FIXED",
    "PUBLIC_PHASES",
    "final_live_evidence",
    "full_coverage",
    "probe_public_environment",
    "public_cache_layout",
    "public_cache_status",
    "public_fleet_candidates",
    "public_provision_commands",
    "select_public_fleet",
    "unsupported_record",
    "CPU_GATES",
    "LIVE_VERSION",
    "PLUMBLINE_PHASES",
    "RestoreRefused",
    "SCORED_PHASES",
    "capacity_evidence",
    "live_evidence",
    "parity_evidence",
    "phase_coverage",
    "restore_checkpoint",
]
