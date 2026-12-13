from types import SimpleNamespace
import pytest
from plumbline.eval.datasets import TAU2_DOMAINS
from whetstone.eval.tau2 import DOMAINS, rescore, profiles


def test_telecom_is_additive_and_requires_dual_tools():
    assert "telecom" in DOMAINS and "telecom" not in TAU2_DOMAINS
    unit=SimpleNamespace(profile="student",item_ids=["id"],control=None)
    evidence=dict(profiles=profiles("student"),termination_reason="user_error",reward_info={"reward":0})
    with pytest.raises(ValueError):
        rescore(unit,"telecom",evidence)
    evidence.update(user_tool_sync=True,dual_tools=True)
    assert rescore(unit,"telecom",evidence)["items"][0]["status"]=="harness_failure"
    evidence["termination_reason"]="infrastructure_error"
    assert rescore(unit,"telecom",evidence)["outcome"]=="infrastructure"
