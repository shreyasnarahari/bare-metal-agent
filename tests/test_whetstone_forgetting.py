import pytest
from whetstone.eval.forgetting import declaration, score


def test_frozen_slices_and_strict_filters():
    plan=declaration()
    assert plan["official"] is False and plan["margin"]==0.02
    assert len(plan["tasks"]["mmlu_pro"]["ids"])==70
    assert all(len(v)==5 for v in plan["tasks"]["mmlu_pro"]["shots"].values())
    assert score("mmlu_pro","C","the answer is (C)")["correct"]
    assert not score("mmlu_pro","C","C")["correct"]
    assert score("gsm8k","#### 1200","#### 1,200")["correct"]
    assert score("gsm8k","#### 42","42")==dict(status="scored",correct=False,flexible=True)
    assert score("chat",None,"uncertain")["status"]=="judge_invalid"


def test_instructions_strict_and_loose_kept_separate():
    result=dict(prompt_level_strict_acc=False,prompt_level_loose_acc=True,
                inst_level_strict_acc=[True,False],inst_level_loose_acc=[True,True])
    assert not score("ifeval",None,"",official=result)["correct"]
    with pytest.raises(ValueError):
        score("ifeval",None,"",official=dict(result,prompt_level_strict_acc=True))
