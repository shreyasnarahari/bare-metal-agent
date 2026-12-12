"""Offline entry point for the isolated Python 3.12 environment. No training or server startup."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from plumbline.runner import write_json_durably

from ..corpus import build_corpus, replay_corpus
from ..harvest import discover, document
from ..normalize import Rejected, check
from ..rendering import RenderError, build_training_template, load_student
from ..runtime import WhetstoneRuntime
from .renderer_gate import run_parity


def launch(mode, *, plan, local, records, gpu, seed=20261212, env=None):
    """The serving kernel never imports the training stack or passes its credentials."""
    env = os.environ if env is None else env
    keys = ("WHETSTONE_TRAIN_PYTHON", "WHETSTONE_TOKENIZER_DIR", "WHETSTONE_SOURCE_DIR")
    missing = [key for key in keys if not env.get(key)]
    if missing:
        return {"status": "not_run", "missing": missing}
    if mode not in ("harvest", "renderer"):
        raise ValueError("unknown trace phase")
    run_id = f"ws2-{mode}-{gpu}"
    root = Path(local) / run_id
    config = {"version": 1, "mode": mode, "plan": plan.as_dict(), "seed": seed, "run_id": run_id,
              "tokenizer": env[keys[1]], "inputs": env[keys[2]], "mirror": str(Path(records) / run_id)}
    write_json_durably(root / "local-config.json", config)
    worker_env = {key: env[key] for key in ("HOME", "PATH", "LD_LIBRARY_PATH") if key in env}
    worker_env.update(PYTHONPATH=str(Path(__file__).resolve().parents[2]), HF_HUB_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
    result = subprocess.run([env[keys[0]], "-m", __name__, str(root)], env=worker_env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if result.returncode == 2 and (root / "failure.json").exists():
        failure = document(root / "failure.json")
        return {"status": "failed", "reason": failure["reason"]}
    if result.returncode:
        raise RuntimeError(f"{run_id} failed. Check the isolated environment and local inputs.")
    return document(root / "report.json")


def run(root):
    from tidemark.eval.serving import CapacityPlan

    started = time.monotonic()
    config = document(root / "local-config.json")
    capacity = CapacityPlan.from_dict(config["plan"])
    check(capacity.as_dict() == config["plan"], "did_not_fit", "plan")
    check(capacity.per_slot_context >= 16384 and capacity.total_context == capacity.per_slot_context * capacity.total_slots,
          "did_not_fit", "context")
    tokenizer = load_student(Path(config["tokenizer"]))
    identity = build_training_template(tokenizer)
    sources = list(discover(Path(config["inputs"])))
    check(sources, "source_unavailable", "inputs")
    suite = None
    if any(s.source_kind == "plumbline" for s in sources):
        from plumbline.suite import load_suite
        suite = load_suite()
    mirror = Path(config["mirror"])
    samples = root / "resource_samples.jsonl"
    with WhetstoneRuntime.from_capacity(capacity, sampler_path=samples, disk_path=str(root)) as runtime:
        runtime.set_phase("report")
        if config["mode"] == "renderer":
            evidence = run_parity(sources, tokenizer, identity, runtime=runtime, root=root, seed=config["seed"], suite=suite)
            files = ("selection.json", "parity.json", "mask.html")
        else:
            evidence = build_corpus(root, sources, tokenizer, identity, runtime=runtime, drive=mirror, suite=suite)
            evidence.update(replay_corpus(root, sources, tokenizer, identity, suite=suite))
            files = ()
        metrics = {"runtime": runtime.record(), "stats": runtime.stats(),
                   "utilization": runtime.utilization(("report",), warmup_s=0)}
        write_json_durably(root / "resources.json", metrics)
        for name in (*files, "resources.json"):
            runtime.drive_copy(root / name, mirror / name).result()
    from plumbline.runner import copy_verified
    if samples.exists():
        copy_verified(samples, mirror / samples.name)
    passed = evidence.get("m2") == "passed" if config["mode"] == "renderer" else not evidence["blocked"]
    report = dict(evidence, run_id=config["run_id"], status="passed" if passed else "failed",
                  scored=False, phase_wall_s=time.monotonic() - started)
    write_json_durably(root / "report.json", report)
    copy_verified(root / "report.json", mirror / "report.json")


if __name__ == "__main__":
    import sys
    directory = Path(sys.argv[1])
    try:
        run(directory)
    except (Rejected, RenderError) as exc:
        write_json_durably(directory / "failure.json", {"reason": exc.code})
        sys.exit(2)
