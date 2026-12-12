import pytest

from whetstone.eval.training_gate import fake_checkpoint
from whetstone.training.checkpoints import latest, publish, restore
from whetstone.training.config import read


@pytest.mark.parametrize("file", ["rng_state.pth", "optimizer.pt", "adapter_model.safetensors", "trainer_state.json",
                                   "scheduler.pt", "scaler.pt", "progress.json"])
def test_torn_or_foreign_checkpoint(tmp_path, file):
    local, drive = tmp_path/"local", tmp_path/"drive"
    identity = {"config": {"dtype": "fp16"}}
    path = publish(fake_checkpoint(tmp_path, identity, 25), drive, identity, 25)
    assert read(restore(local, drive, identity)/"progress.json")["cursor"] == 400
    with pytest.raises(ValueError, match="checkpoint_invalid"):
        latest(drive, dict(identity, foreign=True))
    (path/file).write_bytes(b"torn")
    with pytest.raises(ValueError, match="checkpoint_invalid"):
        restore(local, drive, identity)


def test_latest_retains_two_and_refuses_rollback(tmp_path):
    local = tmp_path/"local"
    identity = {"config": {"dtype": "fp16"}}
    for step in (25, 50, 75):
        publish(fake_checkpoint(tmp_path, identity, step), local, identity, step)
        if step == 50:
            previous = (local/"latest.json").read_bytes()
    assert not (local/"step-25").exists()
    (local/"latest.json").write_bytes(previous)
    with pytest.raises(ValueError, match="checkpoint_invalid"):
        latest(local, identity)
