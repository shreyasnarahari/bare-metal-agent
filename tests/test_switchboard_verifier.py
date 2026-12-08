import asyncio

from switchboard.eval.orchestrator_gate import run_planted_verifier


def test_planted_verifier_cases_report_observed_denominators_and_judge_last():
    report = asyncio.run(run_planted_verifier())
    assert report["passed"]
    assert report["metrics"]["catch"]["numerator"] == report["metrics"]["catch"]["denominator"] == 7
    assert report["metrics"]["false_reject"]["numerator"] == 0
    assert report["metrics"]["false_reject"]["denominator"] == 1
    assert report["cases"]["false_pass_control"]["judge_calls"] == 0
    assert report["cases"]["judge_unavailable"]["verdict"] == "infrastructure"
