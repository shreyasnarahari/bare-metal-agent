from switchboard.eval.conflicts import tasks
from switchboard.eval.orchestrator_gate import run_scripted_conflicts


def test_five_orchestrated_conflicts_replay_in_both_modes(tmp_path):
    summary = run_scripted_conflicts(tmp_path)
    ids = [case["id"] for case in tasks()]
    assert summary["passed"] and not summary["setup_failures"]
    assert summary["counts"]["off"]["missed"] == {"count": 5, "ids": ids}
    assert summary["counts"]["on"]["prevented"] == {"count": 5, "ids": ids}
    assert summary["counts"]["on"]["false_conflicts"]["count"] == 0
    for row in summary["rows"]:
        assert row["controls"] == {"positive": True, "negative": True}
        assert row["off"]["ledger_version"] == 0 and row["on"]["ledger_version"] == 1
        assert row["off"]["journal_semantic_sha256"] != row["on"]["journal_semantic_sha256"]
