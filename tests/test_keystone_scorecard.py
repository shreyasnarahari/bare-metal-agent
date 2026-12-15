"""Part 3 scorecard and reports: every brief row from its own records, explicit untested statuses, no text or '+X'
values, live-only ``RESULTS.md``, control-prefixed CPU reports, escaped static HTML, script-safe JSON and formula-safe
CSV."""

from __future__ import annotations

import csv
import io
import json

import pytest

from keystone.eval.part3 import scorecard_gate
from keystone.release.report import (
    ReportRefused,
    csv_safe,
    render_csv,
    render_html,
    render_svg,
    safe_json,
    write_control_report,
    write_results,
)
from keystone.release.scorecard import ROWS, ScorecardError, build_scorecard, cell, cells, missing


def test_cells_carry_raw_counts_and_untested_rows_stay_explicit():
    evidence = {"tool_calls": {"value": 0.9, "numerator": 9, "denominator": 10},
                "absolute_targets": {"pass^1": {"value": 0.8, "numerator": 19.2, "denominator": 24, "interval": [0.7, 0.9]},
                                     "pass^3": {"value": None, "numerator": None, "denominator": 0, "interval": None,
                                                "null_reason": "no_task_has_3_valid_trials"}},
                "hard_safety": {"counts": {"unapproved_external_write": 0}, "evaluated_units": 240},
                "bfcl": {"status": "unsupported", "reason": "unsupported:web_search_backend"},
                "performance": {"status": "not_run:slo_not_approved"},
                "drills": {"records": [{"verdict": "passed"}] * 7 + [{"verdict": "unsupported"}]},
                "egress": {"status": "insufficient_evidence", "reasons": ["insufficient_evidence:missing_capture"]}}
    row = cells(evidence, evidence_class="live")
    assert row["valid_tool_call_rate"] == {**row["valid_tool_call_rate"], "value": 0.9, "numerator": 9, "denominator": 10}
    assert row["itops_pass_hat_3"]["status"] == "insufficient_evidence" and row["itops_pass_hat_3"]["value"] is None
    assert row["unapproved_effects"]["value"] == 0 and row["unapproved_effects"]["denominator"] == 240
    assert row["bfcl_subset"]["status"] == "unsupported" and row["tau2_telecom_internal"]["status"] == "not_run"
    assert row["task_p95"]["status"] == "not_run" and row["goodput"]["status"] == "not_run"
    assert row["drills"]["value"] == 7 and row["drills"]["denominator"] == 8
    assert row["egress_packets"]["status"] == "insufficient_evidence"


def test_a_value_is_never_text_or_a_relative_claim_and_needs_a_measurement():
    with pytest.raises(ScorecardError):
        cell("+3 points")  # type: ignore[arg-type]
    with pytest.raises(ScorecardError):
        cell(True)  # type: ignore[arg-type]
    with pytest.raises(ScorecardError):
        cell(0.5, status="not_run")
    assert cell(None)["status"] == "insufficient_evidence" and missing("did_not_fit")["status"] == "did_not_fit"
    card = build_scorecard(None, None, evidence_class="live")
    assert [row["row"] for row in card["rows"]] == [name for name, *_ in ROWS] and len(card["rows"]) == 13
    assert {row["keystone"]["status"] for row in card["rows"]} == {"not_run"}
    assert card["rows"][1]["target"] == {"id": "itops_pass_at_1", "text": ">= 0.85"}


def live_card():
    side = {"valid_tool_call_rate": cell(0.97, numerator=97, denominator=100, evidence_class="live")}
    return build_scorecard(side, side, evidence_class="live")


def test_results_md_needs_live_evidence_everywhere(tmp_path):
    release = {"verdict": {"label": "accepted", "evidence_class": "live", "scope": "full_release", "reasons": []}}
    paths = write_results(live_card(), release, tmp_path / "live")
    assert sorted(path.name for path in paths.values()) == ["RESULTS.md", "scorecard.csv", "scorecard.html",
                                                            "scorecard.json", "scorecard.svg"]
    mixed = build_scorecard({"valid_tool_call_rate": cell(0.9, evidence_class="cpu_control")}, None, evidence_class="live")
    with pytest.raises(ReportRefused) as error:
        write_results(mixed, release, tmp_path / "mixed")
    assert "valid_tool_call_rate:day1:not_live" in str(error.value)
    with pytest.raises(ReportRefused):
        write_results(live_card(), {"verdict": {"evidence_class": "cpu_control"}}, tmp_path / "control")
    control = write_control_report(live_card(), release, tmp_path / "control")
    assert all(path.name.startswith("CONTROL_") for path in control.values())
    assert "CPU CONTROL ONLY" in control["RESULTS.md"].read_text() and not (tmp_path / "control" / "RESULTS.md").exists()


def test_html_csv_json_and_svg_are_injection_safe_and_offline():
    hostile = live_card()
    hostile["rows"][0]["label"] = "=cmd|' /C calc'!A0 <img src=x onerror=alert(1)></script>"
    page = render_html(hostile, {"verdict": {"reasons": ["<script>alert(2)</script>"]}})
    assert "<img" not in page and "<script>alert" not in page and "&lt;img" in page
    assert "</script>" in page and page.count("<script") == 1  # only the JSON data block
    data = page.split('id="scorecard-data">', 1)[1].split("</script>", 1)[0]
    assert "<" not in data and json.loads(data.replace("\\u003c", "<").replace("\\u003e", ">").replace(
        "\\u0026", "&"))["rows"][0]["label"].startswith("=cmd")
    fields = [field for row in csv.reader(io.StringIO(render_csv(hostile))) for field in row]
    assert "'=cmd|' /C calc'!A0 <img src=x onerror=alert(1)></script>" in fields
    assert not any(field.startswith(("=", "+", "@")) for field in fields)
    assert csv_safe("-1") == "'-1" and csv_safe("ok") == "ok" and safe_json({"a": "</script>"}) == '{"a": "\\u003c/script\\u003e"}'
    svg = render_svg(hostile)
    assert svg.startswith("<svg") and "<img" not in svg and "href" not in svg


def test_the_scorecard_cpu_gate(tmp_path):
    result = scorecard_gate(tmp_path)
    assert result["passed"], [name for name, ok in result["checks"].items() if not ok]
    assert result["cleanroom"] == {"status": "accepted", "install_to_first_pass_s": 720.0, "target": "target_met"}
    assert all(name.startswith("CONTROL_") for name in result["files"])
