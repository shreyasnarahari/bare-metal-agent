from pathlib import Path

import pytest
from whetstone.training.config import read
from whetstone.training.validation import diagnostics, paired

CASES = read(Path(__file__).parent/"fixtures/whetstone/training/cases.json")


def test_paired_nll_and_spikes():
    row = CASES["pair"]
    assert not paired([row], CASES["held_out"])["blocking"]
    assert paired([dict(row, adapter=3)], ["held"])["blocking"] == ["validation_not_improved"]
    assert diagnostics(CASES["losses"]) == ["loss_spike"]
    assert diagnostics([float("nan")]) == ["non_finite_loss"]


@pytest.mark.parametrize("change", [dict(split="train"), dict(split="test"), dict(source="own"), dict(family="train")])
def test_refuse_leakage(change):
    with pytest.raises(ValueError, match="validation_leakage"):
        paired([CASES["pair"] | change], ["held"])
