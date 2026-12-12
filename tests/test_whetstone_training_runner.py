import pytest

from whetstone.eval.training_gate import run_training_gate
from whetstone.training.config import TrainingConfig
from whetstone.training.runner import execute, run_phase
from whetstone.training.tuning import candidates, freeze


def test_cpu_gate_cannot_be_a_live_result():
    assert run_training_gate()["live_results"] == "not_run"


def test_tuning_only_ranks_correct_replay_clean_work():
    base = dict(tasks=5, seconds=60, workload="same", status="completed", replay_clean=True,
                tokens_per_second=2, examples_per_second=1)
    rows = [dict(base, correct=1, identity=1), dict(base, correct=5, identity=2, replay_clean=False),
            dict(base, correct=3, identity=3), dict(status="did_not_fit")]
    assert freeze(rows)["selected"] == 3
    assert len(candidates(TrainingConfig("tune", "l4", "bf16"), 2)) == 3
    with pytest.raises(ValueError):
        freeze([rows[1], rows[-1]])


def test_safe_worker_and_serving_guard(monkeypatch, tmp_path):
    for name in ("HF_TOKEN", "LOCAL_KEY"):
        monkeypatch.setenv(name, "canary")
    def fake(args, **kwargs):
        assert args[1:3] == ["-s", "-P"] and "canary" not in str((args, kwargs))
        return type("Result", (), {"returncode": 1})
    monkeypatch.setattr("subprocess.run", fake)
    assert execute("isolated", tmp_path, {})["status"] == "infrastructure"
    params = dict(local=tmp_path, records=tmp_path, gpu="t4", affinity="pinned", env={})
    with pytest.raises(ValueError, match="serving_active"):
        run_phase("environment", serving=True, **params)
    assert run_phase("environment", **params)["status"] == "not_run"
