"""Run-owned immutable trainer snapshots with verified manifest-last mirrors."""

import os
import shutil
import tempfile
from pathlib import Path

from plumbline.runner import copy_verified, write_json_durably
from toolsmith.evaluation.models import canonical_hash
from .config import checked, digest, read, require

INVALID = "checkpoint_invalid"
REQUIRED = {"adapter_config.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt",
            "trainer_state.json", "progress.json", "rng_state.pth", "tokenizer_config.json", "training_args.bin"}


def files(root):
    result = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), INVALID)
        if path.is_file() and path != root / "seal.json":
            result[str(path.relative_to(root))] = [path.stat().st_size, digest(path)]
    return result


def verify(root, identity, step):
    try:
        seal = checked(read(root / "seal.json"), INVALID)
        require(seal["identity"] == identity and seal["step"] == step and seal["files"] == files(root), INVALID)
        required = REQUIRED | ({"scaler.pt"} if identity["config"]["dtype"] == "fp16" else set())
        require(all(seal["files"].get(name, [0])[0] > 0 for name in required), INVALID)
        state = read(root / "trainer_state.json")
        require(state["global_step"] == step and state["log_history"] == seal["log"], INVALID)
        return seal
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(INVALID) from exc


def latest(root, identity):
    try:
        return _latest(root, identity)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        raise ValueError(INVALID) from exc


def _latest(root, identity):
    pointer = root / "latest.json"
    paths = list(root.glob("step-*"))
    if not pointer.exists():
        require(not paths, INVALID)
        return None
    info = read(pointer)
    step = info["step"]
    require(type(step) is int and step > 0 and max((int(p.name[5:]) for p in paths), default=0) == step, INVALID)
    path = root / f"step-{step}"
    require(verify(path, identity, step)["sha256"] == info["sha256"], INVALID)
    return path


def publish(source, root, identity, step, *, restore=False):
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"step-{step}"
    previous = latest(root, identity)
    if previous:
        old = read(previous / "seal.json")
        require(old["step"] <= step, INVALID)
        if old["step"] == step:
            require(restore and verify(source, identity, step) == old, INVALID)
            return previous
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        if restore:
            seal = verify(source, identity, step)
        else:
            seal = dict(version=1, identity=identity, step=step, files=files(source),
                        log=read(source / "trainer_state.json")["log_history"])
            seal["sha256"] = canonical_hash(seal)
        for name in seal["files"]:
            copy_verified(source / name, stage / name)
        write_json_durably(stage / "seal.json", seal)
        verify(stage, identity, step)
        os.replace(stage, target)
    write_json_durably(root / "latest.json", {"step": step, "sha256": seal["sha256"]})
    for stale in sorted(root.glob("step-*"), key=lambda p: int(p.name[5:]))[:-2]:
        verify(stale, identity, int(stale.name[5:]))
        shutil.rmtree(stale)
    return target


def restore(local, drive, identity):
    current, durable = latest(local, identity), latest(drive, identity)
    if durable:
        step = read(durable / "seal.json")["step"]
        if not current or read(current / "seal.json")["step"] <= step:
            return publish(durable, local, identity, step, restore=True)
    if current:
        publish(current, drive, identity, read(current / "seal.json")["step"], restore=True)
    return current
