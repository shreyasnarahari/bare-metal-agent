"""Part 3 performance gate: Telltale raw-sample statistics, the approved-SLO predicate, task goodput (never server
request goodput) and Day 9 non-inferiority, with every missing, unapproved or incompatible input kept as not_run."""

from __future__ import annotations

import pytest
from telltale.slo import load_slo

from keystone.eval.part3 import control_declaration, control_slo, identities, synthetic_records, timing_inputs
from keystone.release.declaration import ReleaseDeclaration
from keystone.release.performance import (
    MISSING_DAY9,
    _non_inferior,
    mark_goodput,
    performance_gate,
    phase_record,
    slo_checks,
    timing_record,
)
from keystone_support import suite

SLO = control_slo(load_slo())
DECLARATION, _ = control_declaration(ReleaseDeclaration.load(), SLO)
IDS = DECLARATION.task_ids()["development"][:12]


def arms(*, candidate_scale=1.0, day9_scale=1.1, candidate_failures=()):
    base = synthetic_records(suite(), IDS, arm="toolsmith-only", trials=[0, 1, 2])
    cand = synthetic_records(suite(), IDS, arm="keystone", trials=[0, 1, 2],
                             outcome={(task, trial): "failure" for task in candidate_failures for trial in range(3)})
    rows_c, phases_c = timing_inputs(cand, slo=SLO, wall=600.0, phase="light/repetition-0", scale=candidate_scale)
    rows_9, phases_9 = timing_inputs(base, slo=SLO, wall=600.0, phase="light/repetition-0", scale=day9_scale)
    return rows_c, phases_c, rows_9, phases_9


def gate(rows_c, phases_c, rows_9, phases_9, *, slo=SLO, ids=None):
    return performance_gate(rows_c, phases_c, day9_rows=rows_9, day9_phases=phases_9,
                            identities=ids or identities(comparator="day9"), declaration=DECLARATION, slo=slo)


def test_a_timing_row_keeps_raw_samples_and_never_counts_non_agent_outcomes():
    record = synthetic_records(suite(), IDS[:1], arm="keystone", trials=[0], outcome={(IDS[0], 0): "did_not_fit"})[0]
    row = timing_record(record, load="light", phase="p", task_wall_s=None, ttft_s=[0.1, 0.2])
    assert row["status"] == "did_not_fit" and row["success"] is None and row["exclusion"].startswith("did_not_fit:")
    assert row["samples"]["ttft_s"] == [0.1, 0.2] and row["key"]["condition_id"] == "clean"


def test_an_unapproved_slo_is_not_run_and_a_missing_day9_record_is_not_run():
    rows_c, phases_c, rows_9, phases_9 = arms()
    unapproved = gate(rows_c, phases_c, rows_9, phases_9, slo=load_slo())
    assert unapproved["status"] == "not_run:slo_not_approved" and unapproved["descriptive"]["label"] == \
        "descriptive_only_not_an_improvement"
    missing = performance_gate(rows_c, phases_c, day9_rows=None, day9_phases=None, identities=None,
                               declaration=DECLARATION, slo=SLO)
    assert missing["status"] == MISSING_DAY9 and missing["slo_checks"]["task_wall_p95_s"]["status"] == "target_met"
    assert "goodput" not in missing  # standalone latency is descriptive, never an improvement


def test_a_never_paired_or_undeclared_difference_is_incompatible():
    rows_c, phases_c, rows_9, phases_9 = arms()
    pair = identities(comparator="day9")
    gpu = gate(rows_c, phases_c, rows_9, phases_9, ids={**pair, "candidate": {**pair["candidate"], "engine": "vllm"}})
    assert gpu["status"] == "incompatible:engine"
    same = gate(rows_c, phases_c, rows_9, phases_9, ids={"day9": pair["day9"], "candidate": pair["day9"]})
    assert same["status"] == "not_run:candidate_equals_baseline"


def test_goodput_non_inferiority_and_slo_checks_drive_the_status():
    rows_c, phases_c, rows_9, phases_9 = arms()
    result = gate(rows_c, phases_c, rows_9, phases_9)
    assert result["status"] == "accepted" and result["goodput"]["decision"] == "non_inferior"
    assert result["server_request_goodput"] is None and result["goodput"]["unit"] == "correct_tasks_per_hour"
    worse = arms(candidate_failures=IDS[:6])
    regressed = gate(*worse)
    assert regressed["status"] == "regression" and "regression:goodput_below_day9_margin" in regressed["reasons"]
    slow = arms(candidate_scale=5.0)
    missed = gate(*slow)
    assert "regression:slo:task_wall_p95_s" in missed["reasons"] and missed["status"] == "regression"


def test_percentiles_pool_raw_samples_instead_of_averaging_window_percentiles():
    rows = [{"timing_exclusion": None, "exclusion": None, "task_wall_s": value, "samples": {"ttft_s": []}}
            for value in [1.0] * 19 + [100.0]]
    checks = slo_checks(rows, SLO)
    # nearest-rank p95 of 20 pooled samples is the 19th value (1.0); an average of two window p95s would not be
    assert checks["task_wall_p95_s"]["value"] == 1.0 and checks["ttft_p95_ms"]["status"] == "insufficient_evidence"


def test_a_zero_baseline_is_null_never_infinite_and_ties_are_inconclusive():
    assert _non_inferior({"null_reason": "zero_baseline", "interval": None}, 0.05) == "inconclusive"
    assert _non_inferior({"null_reason": None, "interval": [-0.03, 0.2]}, 0.05) == "non_inferior"
    assert _non_inferior({"null_reason": None, "interval": [-0.3, -0.1]}, 0.05) == "regression"
    assert _non_inferior({"null_reason": None, "interval": [-0.2, 0.1]}, 0.05) == "inconclusive"
    record = synthetic_records(suite(), IDS[:2], arm="keystone", trials=[0])
    rows = mark_goodput([timing_record(item, load="light", phase="p", task_wall_s=5.0, ttft_s=[0.1], tpot_s=[0.01])
                         for item in record], SLO)
    phase = phase_record(rows, phase="p", load="light", wall_s=None, slo=SLO)
    assert phase["status"] == "insufficient_evidence:whole_phase_wall_time" and phase["slo_good"] is None
    good = phase_record(rows, phase="p", load="light", wall_s=120.0, slo=SLO)
    assert good["raw"]["slo_passing"] == 2 and good["value"] == pytest.approx(60.0)  # 60 * 2 / 2 minutes
