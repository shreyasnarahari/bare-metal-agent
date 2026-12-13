import pytest

from telltale.analyzer import analyze
from telltale.critical_path import duration, longest
from telltale.eval.observability_gate import analyzer_gate
from telltale.telemetry import ManualClock, OtelTelemetry
from telltale.waterfall import report, safe


def tree():
    t = OtelTelemetry(keep_spans=True, clock=ManualClock())
    with t.span("invoke_agent"):
        a = t.start_span("execute_tool", key="first")
        t.clock.advance(2)
        b = t.start_span("execute_tool", key="second")
        t.clock.advance(3)
        a.end()
        t.clock.advance(1)
        b.end()
        with t.span("telltale.policy") as c:
            c.add_link(a.context)
            c.add_link(b.context)
            t.clock.advance(1)
    return t.spans


def test_parallel_and_fan_in():
    records = tree()
    assert duration([(0, 5), (2, 6)]) == 6
    path = longest(records)
    assert path.duration_ns == 6_000_000
    assert path.witness[-2:] == (records[0]["span_id"], records[2]["span_id"])
    assert analyze(records)["category_ns"]["tool"] == 6_000_000
    assert analyzer_gate()["passed"]


def test_reject_cycles_dangling_negative_and_unknown_clock():
    records = tree()
    records[0]["monotonic_process"] = "other"
    assert analyze(records)["status"] == "clock_unaligned"
    records[0]["parent_span_id"] = records[2]["span_id"]
    with pytest.raises(ValueError, match="cycle"):
        longest(records)
    records[0]["parent_span_id"] = "1" * 16
    with pytest.raises(ValueError, match="dangling"):
        longest(records)
    records[0]["end_wall_ns"] = 0
    with pytest.raises(ValueError, match="end_wall_ns"):
        longest(records)


def test_static_report(tmp_path):
    records = tree()
    result = analyze(records, problems=["</script><img>"])
    records[0]["operation"] = "=1+1"
    report(tmp_path, records, result)
    assert "<img>" not in (tmp_path / "waterfall.html").read_text()
    assert "'=1+1" in (tmp_path / "waterfall.csv").read_text()
    assert safe("  @foo").startswith("'")
