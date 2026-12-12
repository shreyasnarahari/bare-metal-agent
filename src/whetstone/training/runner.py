"""Notebook parent. Only sanitized file paths and immutable settings cross the worker boundary."""
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from plumbline.runner import copy_verified, write_json_durably

from .capacity import choose_dtype
from .config import ARMS, TrainingConfig, checked, read, require
from .environment import clean_env, provision
from .replay import replay
from .tuning import candidates, freeze


def execute(python, root, job):
    write_json_durably(root / "request.json", job)
    result = subprocess.run([str(python), "-s", "-P", "-m", "whetstone.training.driver", str(root / "request.json")],
                            env=clean_env(), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if result.returncode == 2 and (root / "failure.json").exists():
        return read(root / "failure.json")
    if result.returncode:
        return {"status": "infrastructure"}
    if job["mode"] == "environment":
        return {"status": "ready", "environment": read(root / "environment.json")}
    return replay(root)


def run_phase(phase, *, local, records, gpu, affinity, serving=False, env=None, worker=execute):
    require(not serving, "serving_active")
    require(gpu in ("t4", "l4") and affinity in ("pinned", "work_conserving"), "invalid_shape")
    env = os.environ if env is None else env
    if phase == "report":
        reports = {}
        for path in sorted(local.glob(f"ws4-*-{gpu}*/report.json")):
            if path.name == "report.json" and (path.parent / "identity.json").exists():
                from ..packing import verify_shards

                report = replay(path.parent)
                pack = local / f"ws3-packing-{gpu}"
                manifest = checked(read(pack / "data-manifest.json"))
                require(report["identity"]["manifest"] == manifest["sha256"])
                shards = checked(read(pack / "shards.json"))
                require(shards["sha256"] == manifest["shards"]["sha256"])
                verify_shards(pack, shards)
                if report["identity"]["config"]["affinity"] == affinity:
                    reports[path.parent.name] = {k: report[k] for k in ("steps", "validation", "blocking", "peak_bytes",
                                                                          "tokens_per_second", "adapter_sha256")}
        return {"status": "recorded" if reports else "not_run", "runs": reports}
    if not env.get("WHETSTONE_TRAIN_PYTHON") and not env.get("WHETSTONE_WHEELHOUSE"):
        return {"status": "not_run", "reason": "unsupported:environment"}
    python = env.get("WHETSTONE_TRAIN_PYTHON") or provision(local / "training-env", Path(env["WHETSTONE_WHEELHOUSE"]))
    require(Path(python).absolute() != Path(sys.executable).absolute(), "unsupported:environment")
    env_root = local / f"ws4-environment-{gpu}"
    if phase == "environment":
        return worker(python, env_root, dict(mode=phase, drive=str(records / env_root.name)))
    environment = read(env_root / "environment.json")
    require(phase in ("smoke", "tune", "main"), "invalid_phase")
    pack = local / f"ws3-packing-{gpu}"
    if not (pack / "data-manifest.json").exists():
        return {"status": "not_run", "reason": "sealed_manifest_required"}
    manifest = checked(read(pack / "data-manifest.json"))
    require(manifest["evidence_class"] == "live" and manifest["decontamination"]["verdict"] == "zero")
    frozen_name = f"ws4-frozen-{gpu}-{affinity}.json"
    frozen = None
    if phase == "main":
        frozen = checked(read(local / frozen_name))
        selected = frozen["selected"]
        require(selected["manifest"] == manifest["sha256"] and selected["environment"] == environment)
    dtype = choose_dtype(environment["probes"]["qlora"])
    base = TrainingConfig(phase, gpu, dtype, affinity=affinity, packed=phase != "smoke" and manifest["packing"]["packed"])
    if phase == "tune":
        smoke = replay(local / TrainingConfig("smoke", gpu, dtype, affinity=affinity).run_id)
        require(not smoke["blocking"] and smoke["identity"]["manifest"] == manifest["sha256"])
        configs = candidates(base, os.cpu_count() or 1)
    elif phase == "main":
        arms = env.get("WHETSTONE_TRAIN_ARMS", "main").split(",")
        require(len(set(arms)) == len(arms) and set(arms) <= ARMS.keys(), "invalid_arm")
        shape = selected["config"]
        configs = [TrainingConfig(phase, gpu, ARMS[a].get("dtype", dtype), arm=a, affinity=affinity,
                                  batch=shape["batch"], workers=shape["workers"], packed=shape["packed"]) for a in arms]
    else:
        configs = [base]
    results = []
    for config in configs:
        root = local / config.run_id
        weights = "WHETSTONE_8B_DIR" if config.arm == "upper8b" else "WHETSTONE_MODEL_DIR"
        if not env.get(weights) or not env.get("WHETSTONE_TOKENIZER_DIR"):
            return {"status": "not_run", "reason": "model_files_required"}
        job = dict(mode=phase, spec=asdict(config), environment=environment, local=str(local),
                   tokenizer=env["WHETSTONE_TOKENIZER_DIR"], weights=env[weights], drive=str(records / config.run_id),
                   freeze_name=frozen_name, frozen=frozen["sha256"] if frozen else None)
        for attempt in range(2):
            outcome = worker(python, root, job)
            if outcome["status"] != "infrastructure":
                break
            if (root / "started.json").exists() and not (root / "latest.json").exists():
                break
        if outcome["status"] == "infrastructure" and attempt:
            outcome = {"status": "infrastructure_retries_exhausted"}
        results.append(outcome)
        if outcome["status"] != "completed" and phase == "tune":
            results[-1] = dict(outcome, config=config.record())
            if outcome["status"] == "did_not_fit":
                break
    summary = {"version": 1, "phase": phase, "scored": False, "outcomes": results}
    path = local / f"ws4-{phase}-{gpu}-{affinity}.json"
    write_json_durably(path, summary)
    copy_verified(path, records / path.name)
    if phase == "tune":
        result = freeze(results)
        path = local / frozen_name
        if path.exists():
            require(read(path) == result, "frozen_shape_changed")
        write_json_durably(path, result)
        copy_verified(path, records / path.name)
        return {"status": "frozen", "sha256": result["sha256"], "config": result["selected"]["config"]}
    return {"status": "completed" if all(r["status"] == "completed" and not r["blocking"] for r in results)
            else "blocked", "runs": [{k: r[k] for k in ("status", "blocking", "steps", "peak_bytes",
                                                        "tokens_per_second") if k in r} for r in results]}
