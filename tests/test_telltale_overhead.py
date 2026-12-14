import json

import pytest

from telltale.eval.load_gate import FIXTURES
from telltale.eval.overhead import compare, study


def test_pairs():
    base = json.loads((FIXTURES / "tuning/paired.json").read_text())
    changed = dict(base, arm="head100", rows=[dict(base["rows"][0], wall_ms=104, steps_ms=[19, 85])])
    result = compare(base, changed)
    assert result["task_percent"]["median"] == 4 and result["step_ms"]["median"] == 2
    assert result["step_ms"]["p99"] == 5 and result["target_met"] is None
    with pytest.raises(ValueError, match="configuration_changed"):
        compare(base, dict(changed, resources={"policy": "work_conserving"}))
    with pytest.raises(ValueError, match="content"):
        compare(base, dict(changed, arm="content"))
    with pytest.raises(ValueError, match="insufficient"):
        compare(base, dict(changed, rows=[]))


def test_no_content_call():
    def run(group, arm):
        assert arm != "content"
        return dict(status="unsupported")

    result = study(run)
    assert len(result["guards"]) == 5 and result["tracing"]["content"]["status"] == "unsupported"
