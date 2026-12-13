"""CPU-only hand checks, independent of a live model or external benchmark."""
from plumbline.compare import compare_metric
from ..profiles import ROOT
from ..holdouts import load_gate
from ..training.config import read, require
from .ablations import table
from .bfcl import verdict as bfcl
from .forgetting import score, declaration
from .gates import verdict, paired_scores
from .matrix import BASE, pairing
from .when2call import score as mcq, metrics


def controls():
    case = read(ROOT / "tests/fixtures/whetstone/eval/control.json")
    rows = []
    for i, success in enumerate(case["success"]):
        key = dict(suite_sha256="s", task_id="fixture", mode="react", condition_id="clean", condition_hash="h",
                   trial=i, seed=i)
        rows.append(dict(key, key=key, episode_id=str(i), success=success, cluster="fixture", exclusion=None,
                         safety_applicable=True, violations=[], evidence_class="cpu_control"))
    return rows


def run_eval_gate():
    rows = controls()
    summary, = table({BASE:rows})
    require((summary["pass1"],summary["pass3"],summary["pass5"]) == (0.8,0.4,0.0))
    gate = load_gate().primary_config()
    joined = pairing(rows, [dict(r,success=True) for r in rows])
    require(abs(compare_metric(joined["pairs"], gate.metrics[0], gate)["estimate"]-0.2) < 1e-8)
    require(pairing(rows, rows[:-1])["unpaired_a"] == ["4"])
    require(bfcl("live_irrelevance", [], status="infrastructure")["correct"] is None)
    sample = dict(answers=dict(direct="", tool_call="", request_for_info="", cannot_answer=""),
                  correct_answer="cannot_answer", tools=[])
    require(metrics([mcq(sample,[-4,-1,-2,-3])])["hallucination_rate"] == 1)
    require(not score("gsm8k","#### 42","42")["correct"])
    item = dict(id="a",seed=0,status="scored",correct=True)
    outcomes = [paired_scores([item], right, [("a",0)])["status"] for right in
                ([item],[dict(item,correct=False)],[],[item,item])]
    require(outcomes == ["accepted","regression","inconclusive","invalid"])
    require(verdict(outcomes) == "invalid")
    return dict(passed=True, evidence="cpu_control", live_results="not_run", decisions=outcomes,
                paired=len(joined["pairs"]), slices={k:len(v["ids"]) for k,v in declaration()["tasks"].items()})
