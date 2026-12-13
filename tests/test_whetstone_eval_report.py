from types import SimpleNamespace
import pytest
from whetstone.eval.environment import probe
from whetstone.eval.report import chart, write_report
from whetstone.eval.ablations import table
from whetstone.eval.gate_runner import controls
from whetstone.eval.matrix import BASE


def test_controls_cannot_emit_results(tmp_path):
    with pytest.raises(ValueError, match="insufficient_evidence"):
        write_report(SimpleNamespace(ctx=SimpleNamespace(evidence_class="cpu_control")),tmp_path,capacity=True,parity=True)
    assert not (tmp_path/"RESULTS.md").exists()
    assert table({BASE:controls()})[0]["pass3"]==0.4


def test_unsupported_environments_and_bounded_charts(tmp_path):
    assert all(r["status"].startswith("unsupported") for r in probe({}).values())
    chart(tmp_path/"chart.svg",[("<script>",-0.1),("missing",None)])
    text=(tmp_path/"chart.svg").read_text()
    assert "<script>" not in text and "-0.1000" in text and "missing" not in text


def test_approved_scope_and_mirror_resume_with_missing_artifacts(tmp_path):
    from plumbline.suite import load_suite
    from whetstone.eval.matrix import M0Declaration, power_plan, approve
    from whetstone.eval.live import Evaluation
    from whetstone.eval.artifact_smoke import PhaseContext
    from whetstone.eval.public import phase
    from whetstone.eval.latency import run
    from whetstone.training.config import read
    from unittest.mock import patch

    suite = load_suite()
    d = M0Declaration("t4","wide","pinned",("wp_lin_status_01",),modes=("react",))
    proposal = power_plan(suite,d,iterations=20)
    assert proposal["scope"] == "declared_subset"
    def forbidden(*args, **kwargs):
        pytest.fail("missing artifacts must not start a server")
    ctx=PhaseContext(tmp_path/"local", tmp_path/"mirror","t4","wide","pinned",forbidden,None)
    evaluation = Evaluation(ctx,suite,d,proposal,capabilities={},modes={},activate=forbidden,stop=forbidden)
    digest = approve(evaluation.root,proposal,None)["proposal"]["sha256"]
    approve(evaluation.root,proposal,digest)
    evaluation.freeze({})
    assert "unsupported" in {row["status"] for row in evaluation.matrix()["coverage"].values()}
    assert all(r["status"]=="unsupported" for r in run(evaluation))
    missing = probe({})
    with patch("whetstone.eval.public.probe",return_value=missing):
        results = phase(evaluation,"forgetting",missing)
    assert results == read(evaluation.drive/"forgetting.json")
    assert phase(evaluation,"forgetting",missing) == results
    assert all(row["status"].startswith("unsupported") for row in results["rows"])
    (evaluation.root/"forgetting.json").write_text("{}")
    with pytest.raises(ValueError):
        phase(evaluation,"forgetting",missing)


def test_locked_public_interpreters_when_configured():
    import os
    if not all(os.getenv(k) for k in ("WHETSTONE_BFCL_PYTHON","WHETSTONE_TAU2_PYTHON",
                                     "WHETSTONE_VLLM_PYTHON","WHETSTONE_EVAL_CACHE")):
        pytest.skip("requires all pinned local M8 benchmark interpreters and cache")
    assert all(r["status"]=="ready" for r in probe().values())


def test_recorded_scores_are_rederived_without_a_driver(tmp_path):
    from plumbline.eval.broker import BrokerRecorder
    from toolsmith.evaluation.models import canonical_hash
    from whetstone.eval.public import verify_scores
    from whetstone.training.config import digest

    path = tmp_path / "calls" / "gsm8k" / BASE / "replies.jsonl"
    path.parent.mkdir(parents=True)
    response = dict(choices=[dict(message=dict(content="#### 42"), finish_reason="stop")], plumbline=dict(status="ok"))
    BrokerRecorder(path).append(dict(episode_id="42", model_profile=BASE, request_sha256="a"*64, response=response))
    row = dict(category="gsm8k", side=BASE, id="42", gold="42", status="scored", correct=True, flexible=True,
               response_sha256=canonical_hash("#### 42"))
    record = dict(rows=[row], links={str(path.relative_to(tmp_path)):digest(path)})
    verify_scores(tmp_path, record)
    row["correct"] = False
    with pytest.raises(ValueError, match="verdict_mismatch"):
        verify_scores(tmp_path, record)
