import os
import subprocess
import pytest

from whetstone.training.capacity import TrainingFit, choose_dtype, environment
from whetstone.training.config import PINS, TrainingConfig
from whetstone.training.environment import clean_env


def test_probe_requires_arithmetic_and_separate_packages():
    assert choose_dtype(dict(fp16=True, bf16=False)) == "fp16"
    with pytest.raises(ValueError, match="unsupported:bf16"):
        choose_dtype(dict(fp16=True), "bf16")
    with pytest.raises(ValueError, match="did_not_fit"):
        choose_dtype({})
    packages = dict(PINS, pyarrow="21", **{"huggingface-hub": "1.32.0"})
    assert not environment(packages, "3.12")
    for bad in ({"vllm":"0.34.0"}, {"torch":"2.0"}, {"huggingface-hub":"2.0"}):
        with pytest.raises(ValueError):
            environment(packages | bad, "3.12")


def test_estimate_never_claims_measurement():
    model = dict(hidden_size=2560, num_hidden_layers=36, vocab_size=151936, num_key_value_heads=8, head_dim=128)
    fit = TrainingFit.estimate(model, TrainingConfig("main", "t4", "fp16").record(), 1000)
    assert fit.measured_peak is None and fit.estimated_bytes["logits"] == 4*8192*151936


@pytest.mark.skipif(not all(os.getenv(k) for k in ("WHETSTONE_TRAIN_PYTHON", "WHETSTONE_EVAL_CACHE")),
                    reason="requires pinned training environment and evaluation cache")
def test_real_cuda_package_probe():
    subprocess.run([os.environ["WHETSTONE_TRAIN_PYTHON"], "-s", "-P", "-c",
                    "from whetstone.training.environment import probe; assert any(probe()['probes']['qlora'].values())"],
                   env=clean_env(), check=True)
