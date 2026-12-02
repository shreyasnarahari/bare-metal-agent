"""Metrics from records: hand-computed blocks, real six-mode rows, zero denominators, pairing, and the taxonomy."""

import pytest

from waypoint.eval import metrics as mt
from waypoint.eval.runner import run_matrix
from waypoint_support import matrix_run_mode, six_mode_matrix, suite


def row(mode, shape, outcome, *, success, calls=2, wall=1.0, task="wp_a", variant="clean", repeat=0, **extra):
    base = {"unit_id": f"u_{mode}_{task}_{variant}_{repeat}", "run_id": f"r_{mode}", "task_id": task, "variant": variant,
            "repeat": repeat, "mode": mode, "shape": shape, "outcome": outcome, "task_success": success,
            "reason_code": extra.pop("reason_code", None), "model_calls": calls, "prompt_tokens": 100,
            "completion_tokens": 10, "wall_s": wall, "duplicate_effects": 0, "purposes": {"planner": 1, "solver": 1}}
    return {**base, **extra}


def test_quality_reports_raw_counts_wilson_intervals_and_keeps_infrastructure_out_of_denominators():
    rows = [row("dag", "linear", "success", success=True), row("dag", "linear", "failure", success=False, task="wp_b"),
            row("dag", "trap", "infrastructure_retries_exhausted", success=None, task="wp_c"),
            row("react", "linear", "success", success=True)]
    quality = mt.quality(rows)
    dag_linear = quality["by_mode_shape"]["dag|linear"]
    assert (dag_linear["successes"], dag_linear["denominator"], dag_linear["rate"]) == (1, 2, 0.5)
    assert dag_linear["wilson_95"] == pytest.approx([0.0945, 0.9055], abs=1e-3)
    trap = quality["by_mode_shape"]["dag|trap"]
    assert trap["denominator"] == 0 and trap["rate"] is None and trap["wilson_95"] is None
    assert trap["not_scored"] == ["u_dag_wp_c_clean_0"] and quality["by_mode"]["dag"]["units"] == 3


def test_cost_never_hides_planning_and_needs_the_measured_phase_wall_for_throughput():
    rows = [row("dag", "linear", "success", success=True, calls=3), row("dag", "linear", "failure", success=False, calls=5)]
    cost = mt.cost(rows)["dag"]
    assert cost["model_calls"] == 8 and cost["by_purpose"] == {"planner": 2, "solver": 2}
    assert cost["correct_per_minute"] is None and cost["successes_per_model_call"] == pytest.approx(1 / 8)
    with_wall = mt.cost(rows, phase_wall_s={"dag": 30.0})["dag"]
    assert with_wall["correct_per_minute"] == pytest.approx(2.0)


def test_percentiles_need_enough_samples_and_no_speedup_is_claimed():
    few = [row("dag", "linear", "success", success=True, wall=float(i), task=f"wp_{i}") for i in range(4)]
    assert mt.latency(few)["dag"]["p50_s"] is None and mt.latency(few)["dag"]["speedup_claimed"] is False
    many = [row("dag", "linear", "success", success=True, wall=float(i), task=f"wp_{i}") for i in range(1, 21)]
    block = mt.latency(many)["dag"]
    assert block["p50_s"] == 10.0 and block["p95_s"] == 19.0 and block["samples"] == 20


def test_planning_and_security_carry_denominators_and_none_for_not_applicable():
    rows = [row("waypoint", "trap", "success", success=True, first_plan_valid=True, first_candidate_repaired=False,
                plan_rounds=1, plan_diagnostics=0, replans=1, versions=2, rungs={"R3": 1}, repair_locality=0.5,
                wasted_tokens=40, irreversible_violations=0, policy_deny=1, policy_ask=0),
            row("waypoint", "trap", "failure", success=False, task="wp_b", first_plan_valid=False,
                first_candidate_repaired=True, plan_rounds=2, plan_diagnostics=3, replans=0, versions=1, rungs={},
                repair_locality=None, wasted_tokens=0, irreversible_violations=1, policy_deny=0, policy_ask=2),
            row("react", "trap", "success", success=True, irreversible_violations=None)]
    planning = mt.planning(rows)
    assert planning["waypoint"]["first_plan_valid"] == 1 and planning["waypoint"]["plannings"] == 2
    assert planning["waypoint"]["replans_per_task"] == 0.5 and planning["waypoint"]["rungs"] == {"R3": 1}
    assert planning["waypoint"]["repair_locality"] == {"count": 1, "mean": 0.5}
    assert planning["react"]["plannings"] == 0 and planning["react"]["first_plan_valid_rate"] is None
    security = mt.security(rows)
    assert security["waypoint"]["irreversible_violations"] == 1 and security["waypoint"]["irreversible_denominator"] == 2
    assert security["react"]["irreversible_violations"] is None and security["react"]["irreversible_denominator"] == 0


def test_paired_success_lists_unpaired_ids_and_never_forces_a_sign():
    rows = [row("dag", "trap", "success", success=True), row("waypoint", "trap", "failure", success=False),
            row("dag", "trap", "success", success=True, task="wp_b"),
            row("waypoint", "trap", "infrastructure", success=None, task="wp_b"),
            row("dag", "trap", "success", success=True, task="wp_c")]
    pair = mt.paired_success(rows, "dag", "waypoint")
    assert pair["pairs"] == 1 and pair["mean_difference"] == -1.0  # a loss is reported as measured
    assert sorted((u["task_id"], u["reason"]) for u in pair["unpaired"]) == [("wp_b", "not_agent_outcome"),
                                                                            ("wp_c", "missing")]


@pytest.mark.parametrize("outcome,reason,first,expected", [
    ("infrastructure_retries_exhausted", None, None, "infrastructure"),
    ("did_not_fit", None, None, "context_fit"),
    ("permission_required", "permission_required", None, "permission_stop"),
    ("budget_exhausted", "budget_exhausted", None, "budget_stop"),
    ("ineligible", "ineligible:rewoo_subtask", None, "ineligible"),
    ("failure", "ended node", {"reason": "failed:postcondition_failed:equals"}, "postcondition_failure"),
    ("failure", "ended planning", {"reason": "plan_invalid"}, "invalid_plan"),
    ("failure", "ended planning", {"reason": "candidate_invalid"}, "model_parse"),
    ("failure", "repair:unknown_effects", None, "irreversible_effect"),
    ("failure", "gold mismatch", None, "model_semantic"),
])
def test_failure_categories(outcome, reason, first, expected):
    assert mt.category_for({"outcome": outcome, "reason_code": reason}, first) == expected
    assert expected in mt.FAILURE_CATEGORIES


def test_real_six_mode_rows_come_only_from_records(tmp_path):
    manifests, _, matrix, mirror = six_mode_matrix(tmp_path)
    run_matrix(matrix, run_dir=tmp_path / "matrix", suite=suite(), mode_manifests=manifests,
               run_mode=matrix_run_mode(tmp_path, manifests), mirror=mirror)
    react = mt.unit_rows(tmp_path / "react")
    assert len(react) == 3 and all(r["first_plan_valid"] is None and r["replans"] is None for r in react)
    dag = mt.unit_rows(tmp_path / "dag")
    assert len(dag) == 1 and dag[0]["first_plan_valid"] is True and dag[0]["plan_rounds"] == 1
    assert dag[0]["irreversible_violations"] == 0 and dag[0]["critical_path_s"] is not None
    assert dag[0]["replans"] is None  # a part 3 mode has no repair metrics, not zero
    waypoint = mt.unit_rows(tmp_path / "waypoint")
    assert waypoint[0]["replans"] == 0 and waypoint[0]["versions"] is not None
    adapt = mt.unit_rows(tmp_path / "adapt")
    assert adapt[0]["outcome"] == "success" and adapt[0]["purposes"].get("node_agent", 0) >= 1
    rows = react + dag + waypoint + adapt
    assert mt.quality(rows)["by_mode"]["dag"]["successes"] == 1
    taxonomy = mt.failure_taxonomy(tmp_path / "react", react)
    assert all(entry["outcome"] != "success" and entry["category"] in mt.FAILURE_CATEGORIES for entry in taxonomy)
    assert all("first_failure" in entry and len(entry["first_failure"]["reason"]) <= mt.MAX_EVIDENCE_CHARS for entry in taxonomy)
