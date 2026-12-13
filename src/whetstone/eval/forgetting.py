"""Frozen regression slices. Only the declared primary filter enters the gate."""
import re
from ..training.config import read, require, digest
from ..profiles import ROOT, load_lock

PATH = ROOT / "evaluation/data/whetstone_forgetting_v1.json"


def declaration():
    require(digest(PATH) == load_lock().document["evaluation"]["slice_sha256"], "slice_mismatch")
    return read(PATH)


def score(task, answer, response, *, official=None):
    if task == "mmlu_pro":
        match = re.search(r"answer is \(?([A-J])\)?", response)
        return dict(status="scored", correct=bool(match and match[1].upper() == answer.upper()))
    if task == "gsm8k":
        def number(text):
            return text.replace(",", "").rstrip(".")
        match = re.search(r"#### (\-?[0-9.,]+)", response)
        flexible = re.findall(r"-?[0-9][0-9,.]*", response)
        gold = number(answer.split("#### ")[-1].strip())
        return dict(status="scored", correct=bool(match and number(match[1]) == gold),
                    flexible=bool(flexible and number(flexible[-1]) == gold))
    if task == "ifeval":
        require(official and set(official) == {f"{k}_level_{m}_acc" for k in ("prompt","inst")
                                               for m in ("strict","loose")}, "harness_failure")
        for mode in ("strict","loose"):
            flags = official[f"inst_level_{mode}_acc"]
            require(flags and all(type(x) is bool for x in flags)
                    and all(flags) is official[f"prompt_level_{mode}_acc"], "harness_failure")
        return dict(status="scored", correct=official["prompt_level_strict_acc"], **official)
    require(task == "chat", "unsupported")
    if response not in ("pass", "fail"):
        return dict(status="judge_invalid", correct=None)
    return dict(status="scored", cohort="local_judge_noncomparable", correct=response == "pass")
