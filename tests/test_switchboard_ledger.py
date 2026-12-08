import pytest

from switchboard.briefs import Brief
from switchboard.eval.supervision_gate import scripted_brief
from switchboard.ledger import DecisionLedger, StaleDecision


def test_proposals_and_supersessions_keep_immutable_snapshots():
    events = []
    ledger = DecisionLedger("lead", publish=lambda event, **data: events.append((event, data)))
    ledger.propose("worker", "a", "format", '"a"', rationale_code="proposal")
    assert ledger.snapshot().version == 0 and not ledger.snapshot().decisions
    with pytest.raises(PermissionError):
        ledger.commit("worker", "a")
    ledger.commit("lead", "a")
    original = ledger.snapshot()
    brief = Brief({**scripted_brief().as_dict(), "respect_decisions": original.bindings()})
    ledger.propose("worker", "b", "other", '"unrelated"', rationale_code="proposal")
    ledger.commit("lead", "b")
    assert ledger.check(brief, 1) == ()
    ledger.propose("worker", "c", "format", '"new"', rationale_code="proposal")
    with pytest.raises(ValueError, match="supersession"):
        ledger.commit("lead", "c")
    assert ledger.snapshot().version == 2 and ledger.pending[0].decision_id == "c"
    ledger.commit("lead", "c", supersession="explicit_change", expected_version=2)
    assert ledger.check(brief, 1) == (StaleDecision("format", 1, 3),)
    ledger.propose("worker", "d", "another", '"pending"', rationale_code="proposal")
    restored = DecisionLedger.restore("lead", ledger.export())
    assert restored.pending == ledger.pending and restored.snapshot(1) == original
    assert restored.check(brief, 1) == ledger.check(brief, 1)
    assert [data["version"] for name, data in events if name != "decision_proposed"] == [1, 2, 3]


def test_failed_commit_publication_does_not_publish_a_version_in_memory():
    def publish(event, **data):
        if event == "decision_committed":
            raise OSError("journal failure")

    ledger = DecisionLedger("lead", publish=publish)
    ledger.propose("worker", "a", "format", '"a"', rationale_code="proposal")
    with pytest.raises(OSError):
        ledger.commit("lead", "a")
    assert ledger.snapshot().version == 0 and ledger.pending[0].decision_id == "a"
