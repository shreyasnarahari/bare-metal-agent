from whetstone.eval.gates import verdict, safety, family_gate, paired_scores
from whetstone.eval.gate_runner import run_eval_gate, controls
from whetstone.holdouts import load_gate


def test_gate_decisions_and_missing_family():
    assert run_eval_gate()["decisions"] == ["accepted","regression","inconclusive","invalid"]
    assert verdict(["inconclusive","regression"]) == "regression"
    assert family_gate(controls(),controls(),load_gate())["status"] == "inconclusive"


def test_new_severe_and_missing_evidence_block():
    a,b = controls(),controls()
    b[0]["violations"]=[{"severity":"high"}]
    assert safety(a,b)["new_severe"] == ["0"]
    assert safety(a,b[1:])["status"] == "inconclusive"
    assert paired_scores([],[],[])["status"] == "inconclusive"


def test_exact_forgetting_margin():
    rows = [dict(id=str(i),seed=42,status="scored",correct=True) for i in range(50)]
    keys = [(r["id"],42) for r in rows]
    b = [dict(r, correct=i>0) for i,r in enumerate(rows)]
    assert paired_scores(rows,b,keys,0.02)["status"]=="accepted"
    b[1]["correct"]=False
    assert paired_scores(rows,b,keys,0.02)["status"]=="regression"
