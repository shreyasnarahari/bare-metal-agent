"""Small deterministic CPU checkpoint and replay control."""

from pathlib import Path
from tempfile import TemporaryDirectory

from plumbline.runner import write_json_durably
from toolsmith.evaluation.models import canonical_hash
from ..training.capacity import choose_dtype
from ..training.checkpoints import REQUIRED, publish, restore, verify
from ..training.config import TrainingConfig, read, require
from ..training.replay import replay, summarize
from ..training.tuning import freeze
from ..training.validation import diagnostics, paired


def fake_checkpoint(root, identity, step):
    folder = root / f"fake-{step}"
    folder.mkdir(parents=True)
    for name in REQUIRED | {"scaler.pt"}:
        (folder / name).write_text("synthetic")
    write_json_durably(folder / "trainer_state.json", dict(global_step=step,
                       log_history=[{"step": n, "loss": 1.0} for n in range(1, step+1)]))
    write_json_durably(folder / "progress.json", {"cursor": step*16})
    return folder


def run_training_gate():
    dtype = choose_dtype({"fp16": True, "bf16": False})
    config = TrainingConfig("smoke", "cpu", dtype)
    identity = dict(config=config.record(), evidence_class="cpu_control", steps=50, samples=500)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        drive, local = root/"drive", root/"local"
        publish(fake_checkpoint(root, identity, 25), drive, identity, 25)
        first = restore(local, drive, identity)
        require(read(first / "progress.json")["cursor"] == 400)
        final = publish(fake_checkpoint(root, identity, 50), local, identity, 50)
        evidence = dict(resumed=[25], tokens=800, examples=800, seconds=1, peak_bytes=1)
        report = summarize(identity, read(final / "seal.json"), evidence)
        for name, data in (("identity", identity), ("evidence", evidence), ("report", dict(report, sha256=canonical_hash(report)))):
            write_json_durably(local / f"{name}.json", data)
        require(replay(local)["steps"] == 50)
        (first / "rng_state.pth").write_text("tampered")
        try:
            verify(first, identity, 25)
        except ValueError as exc:
            require(str(exc) == "checkpoint_invalid")
        else:
            raise AssertionError("tampered RNG accepted")
        scores = [dict(report, identity=i, correct=i, tasks=2, workload="fixture", replay_clean=True)
                  for i in (1, 2)]
        require(freeze(scores)["selected"] == 2)
        require(diagnostics([1]*10 + [5]) == ["loss_spike"])
        result = paired([dict(id="a", source="public:fixture", family="held", split="validation", base=1, adapter=2)],
                        ["held"])
        require(result["blocking"] == ["validation_not_improved"])
    return dict(passed=True, evidence="cpu_control", live_results="not_run", simulated_steps=50,
                restored_step=25, tamper_detected=True)
