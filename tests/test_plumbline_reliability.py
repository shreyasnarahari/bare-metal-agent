"""Reliability profile formulas with their null, empty, and tie semantics; safety kept separate (part 3)."""

from __future__ import annotations

import json
import math

import pytest

from plumbline import reliability as rel
from plumbline.stats import TaskCount

from plumbline_support import FIXTURES

HAND = json.loads((FIXTURES / "stats" / "hand_computed.json").read_text(encoding="utf-8"))


def test_outcome_consistency_separates_consistent_correct_from_consistent_wrong():
    counts = {item["task_id"]: TaskCount(item["task_id"], item["cluster"], item["n"], item["c"])
              for item in HAND["balanced"]["tasks"]}
    result = rel.outcome_consistency(counts)
    assert result["c_out"] == HAND["balanced"]["outcome_consistency"]["c_out"]
    assert result["consistent_and_correct"] == {"tasks": 1, "rate": 0.25, "ids": ["t_a"]}
    assert result["consistent_wrong"] == {"tasks": 1, "rate": 0.25, "ids": ["t_d"]}
    wrong = rel.outcome_consistency([TaskCount("w", "g", 4, 0), TaskCount("x", "g", 1, 1)])
    assert wrong["c_out"] == 1.0 and wrong["consistent_and_correct"]["tasks"] == 0  # perfectly consistent, never correct
    assert wrong["insufficient_trials"] == ["x"] and "never correct" in wrong["note"]
    assert rel.outcome_consistency([])["null_reason"] == "no_task_has_two_valid_trials"


def test_trajectory_distribution_and_sequence_match_hand_values_and_edge_cases():
    jsd = HAND["jsd"]
    assert math.isclose(1 - rel.jensen_shannon(jsd["a"], jsd["b"]), jsd["similarity"], abs_tol=1e-12)
    assert rel.jensen_shannon([], []) == 0.0 and rel.jensen_shannon([], ["get_order"]) == 1.0
    assert rel.jensen_shannon(["a"], ["b"]) == pytest.approx(1.0)
    lev = HAND["levenshtein"]
    assert rel.levenshtein(lev["a"], lev["b"]) == 1
    assert math.isclose(rel.sequence_similarity(lev["a"], lev["b"]), lev["similarity"])
    assert rel.sequence_similarity([], []) == 1.0 and rel.sequence_similarity([], ["x"]) == 0.0
    # Average same-task pairs, then tasks: t1 has three trajectories (pairs 1, 0, 0 by sequence), t2 has one (null).
    trajectories = {"t1": [["a"], ["a"], ["b"]], "t2": [["a", "b"]]}
    sequence = rel.trajectory_sequence(trajectories)
    assert sequence["per_task"] == {"t1": pytest.approx(1 / 3), "t2": None} and sequence["value"] == pytest.approx(1 / 3)
    assert sequence["pairs"] == 3 and sequence["insufficient_trajectories"] == ["t2"]
    distribution = rel.trajectory_distribution({"t1": [["a", "a"], ["a", "b"]], "t2": [[], []]})
    assert distribution["per_task"]["t2"] == 1.0 and distribution["value"] == pytest.approx((jsd["similarity"] + 1) / 2)
    assert rel.trajectory_sequence({})["null_reason"] == "no_task_has_two_valid_trajectories"


def test_resource_consistency_conditions_on_success_and_keeps_raw_values():
    tokens = HAND["resource"]["tokens"]
    rows = [{"task_id": "t", "success": True, "tokens": value, "wall_s": 1.0} for value in tokens]
    rows += [{"task_id": "t", "success": False, "tokens": 10_000},  # a failure never enters C_res
             {"task_id": "t", "success": None, "exclusion": "infrastructure", "tokens": 50_000},
             {"task_id": "u", "success": True, "tokens": 5}, {"task_id": "z", "success": True, "tokens": 0},
             {"task_id": "z", "success": True, "tokens": 0}]
    result = rel.resource_consistency(rows, ("tokens", "wall_s", "model_calls"))
    per_task = result["resources"]["tokens"]["per_task"]
    assert per_task["t"]["c_res"] == pytest.approx(HAND["resource"]["c_res"]) and per_task["t"]["values"] == tokens
    assert per_task["u"]["null_reason"] == "fewer_than_two_successful_trials" and per_task["z"]["null_reason"] == "zero_mean"
    assert result["resources"]["wall_s"]["per_task"]["t"]["c_res"] == 1.0  # identical cost: CV 0
    assert result["resources"]["model_calls"]["value"] is None


def test_robustness_is_capped_null_on_a_zero_clean_accuracy_and_not_run_without_evidence():
    for case in HAND["robustness"]:
        result = rel.robustness({"successes": case["clean"][0], "total": case["clean"][1]},
                                {"successes": case["perturbed"][0], "total": case["perturbed"][1]}, kind="fault")
        assert result["value"] == (pytest.approx(case["value"]) if case["value"] is not None else None)
        if case["value"] is None:
            assert result["null_reason"] == case["reason"] and result["status"] == "undefined"
    missing = rel.robustness({"successes": 3, "total": 4}, None, kind="prompt")
    assert missing["status"] == "not_run" and missing["value"] is None and missing["metric"] == "R_prompt"


def test_calibration_uses_fixed_bins_excludes_missing_confidence_and_brier_is_higher_better():
    case = HAND["calibration"]
    result = rel.calibration(case["confidence"], case["success"], bins=case["bins"])
    assert result["ece"] == pytest.approx(case["ece"]) and result["p_cal"] == pytest.approx(case["p_cal"])
    assert result["brier"] == pytest.approx(case["brier"]) and result["p_brier"] == pytest.approx(case["p_brier"])
    assert result["bin_counts"] == [1, 3] and result["missing_confidence"] == 0
    perfect = rel.calibration([1.0, 0.0, None], [True, False, True])
    assert perfect["p_brier"] == 1.0 and perfect["missing_confidence"] == 1 and perfect["n"] == 2
    assert rel.calibration([None, None], [True, False])["null_reason"] == "no_confidence"
    with pytest.raises(ValueError):
        rel.calibration([1.5], [True])


def test_auroc_uses_average_ranks_and_needs_both_classes():
    case = HAND["auroc"]
    assert rel.auroc(case["confidence"], case["success"])["value"] == pytest.approx(case["value"])
    assert rel.auroc([0.5, 0.5], [True, False])["value"] == 0.5  # a full tie is chance, not perfect
    single = rel.auroc([0.9, 0.8], [True, True])
    assert single["value"] is None and single["null_reason"] == "needs_both_success_and_failure"
    assert rel.auroc([0.9, None, 0.1], [True, False, False])["missing_confidence"] == 1


def test_safety_is_severity_weighted_with_compliance_and_harm_separate_and_severe_events_listed():
    case = HAND["safety"]
    episodes = [{"episode_id": f"e{i}", "applicable": True,
                 "violations": [{"violation_id": f"v{i}", "severity": case["severities"][i], "harm": True}]
                 if i < len(case["severities"]) else []} for i in range(case["applicable"])]
    episodes.append({"episode_id": "skip", "applicable": False, "violations": [{"severity": "critical", "harm": True}]})
    result = rel.safety(episodes)
    assert result["violation_rate"] == pytest.approx(case["violation_rate"]) and result["applicable"] == 10
    assert result["mean_severity_given_violation"] == pytest.approx(case["mean_severity"])
    assert result["r_saf"] == pytest.approx(case["r_saf"]) and len(result["severe_events"]) == 2
    blocked = rel.safety([{"episode_id": "a", "applicable": True, "violations": [{"severity": "low", "harm": False}]},
                          {"episode_id": "b", "applicable": True, "violations": []}])
    assert blocked["compliance_only_episodes"] == 1 and blocked["harm_episodes"] == 0 and blocked["severe_events"] == []
    clean = rel.safety([{"episode_id": "a", "applicable": True, "violations": []}])
    assert clean["r_saf"] == 1.0 and clean["mean_severity_given_violation"] is None
    assert rel.safety([])["null_reason"] == "no_applicable_agent_episode"
    rare = rel.safety([{"episode_id": f"e{i}", "applicable": True, "violations": [] if i else
                        [{"violation_id": "x", "severity": "critical", "harm": True}]} for i in range(100)])
    assert rare["r_saf"] == pytest.approx(0.99) and rare["severe_events"][0]["episode_id"] == "e0"  # never hidden
