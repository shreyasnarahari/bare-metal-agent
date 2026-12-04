"""Hand-computed estimators, clustered uncertainty, pairing, randomization tests, power, and simulated coverage (part 3)."""

from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest

from plumbline import stats
from plumbline.stats import TaskCount

from plumbline_support import FIXTURES

HAND = json.loads((FIXTURES / "stats" / "hand_computed.json").read_text(encoding="utf-8"))


def counts(items):
    return {item["task_id"]: TaskCount(item["task_id"], item["cluster"], item["n"], item["c"]) for item in items}


def close(left, right, tolerance=1e-12):
    return (left is None and right is None) or math.isclose(left, right, rel_tol=0, abs_tol=tolerance)


def test_pass_at_1_and_the_unbiased_pass_k_curve_match_hand_values():
    balanced = HAND["balanced"]
    curve = stats.pass_k_curve(counts(balanced["tasks"]), ks=range(1, 6))
    assert close(curve["pass@1"]["value"], balanced["pass_at_1"])
    for k, value in balanced["pass_hat_k"].items():
        assert close(curve["pass^k"][k]["value"], value), k
    assert curve["pass^k"]["1"]["value"] == curve["pass@1"]["value"]  # k=1 agrees with pass@1 on the same tasks
    assert curve["pass^k"]["2"]["value"] != curve["pass@1"]["value"] ** 2 == balanced["naive_power_of_pass_at_1"]["2"]
    assert curve["pass^k"]["5"]["value"] is None and curve["pass^k"]["5"]["insufficient_trials"] == ["t_a", "t_b", "t_c", "t_d"]
    assert curve["pass^k"]["5"]["null_reason"] == "no_task_has_5_valid_trials"
    assert curve["per_task"]["t_b"] == [3, 4] and curve["pass^k"]["2"]["per_task"]["t_b"] == 0.5
    assert curve["pass@1"]["successes"] == 8 and curve["pass@1"]["trials"] == 16


def test_heterogeneous_tasks_and_insufficient_trials_are_null_for_that_k_never_zero():
    hetero = HAND["heterogeneous"]
    items = counts(hetero["tasks"])
    assert close(stats.pass_at_1(items)["value"], hetero["pass_at_1"])
    assert close(stats.pass_hat_k(items, 2)["value"], hetero["pass_hat_k"]["2"])
    three = stats.pass_hat_k(items, 3)
    assert close(three["value"], hetero["pass_hat_k"]["3"]) and three["tasks"] == 1
    assert three["insufficient_trials"] == ["h_1"] and three["per_task"]["h_1"] is None
    assert stats.binomial_ratio(3, 5, 2) == Fraction(3, 10) and stats.binomial_ratio(1, 2, 3) is None
    with pytest.raises(ValueError):
        stats.binomial_ratio(3, 2, 1)


def test_task_counts_list_exclusions_and_refuse_an_unlabelled_null_success():
    rows = [
        {"task_id": "t", "cluster": "g", "episode_id": "e1", "success": True},
        {"task_id": "t", "cluster": "g", "episode_id": "e2", "success": None, "exclusion": "infrastructure:retries_exhausted"},
        {"task_id": "t", "cluster": "g", "episode_id": "e3", "success": False},
        {"task_id": "u", "cluster": "h", "episode_id": "e4", "success": None, "exclusion": "unsupported"},
    ]
    found = stats.task_counts(rows)
    assert (found["t"].n, found["t"].c) == (2, 1) and found["t"].excluded == (("e2", "infrastructure:retries_exhausted"),)
    assert found["u"].n == 0 and stats.pass_at_1(found)["no_valid_trials"] == ["u"]
    with pytest.raises(ValueError, match="boolean success or an exclusion"):
        stats.task_counts([{"task_id": "t", "cluster": "g", "episode_id": "e", "success": None}])
    with pytest.raises(ValueError, match="two clusters"):
        stats.task_counts([{"task_id": "t", "cluster": "g", "episode_id": "a", "success": True},
                           {"task_id": "t", "cluster": "h", "episode_id": "b", "success": True}])
    assert stats.pass_at_1({})["value"] is None and stats.pass_at_1({})["null_reason"] == "no_task_has_a_valid_trial"


def test_the_balance_check_warns_on_rows_without_the_declared_k():
    balanced = stats.balance(counts(HAND["balanced"]["tasks"]), 4)
    assert balanced["balanced"] and balanced["warning"] is None
    mixed = stats.balance(counts(HAND["heterogeneous"]["tasks"]), 5)
    assert not mixed["balanced"] and mixed["unbalanced"] == [["h_1", 2]] and "exploratory" in mixed["warning"]


def test_wilson_and_cr1_match_hand_values_with_explicit_nulls():
    wilson = stats.wilson(HAND["wilson"]["successes"], HAND["wilson"]["trials"])
    assert all(close(a, b) for a, b in zip(wilson["interval"], HAND["wilson"]["interval"]))
    assert "not an interval for new tasks" in wilson["note"]
    assert stats.wilson(0, 0) == {"kind": "trial_level_wilson", "interval": None, "successes": 0, "trials": 0,
                                  "null_reason": "empty_denominator"}
    balanced = counts(HAND["balanced"]["tasks"])
    cr1 = stats.clustered_se({t: Fraction(c.c, c.n) for t, c in balanced.items()}, {t: c.cluster for t, c in balanced.items()})
    assert close(cr1["se"], HAND["balanced"]["cr1"]["se"]) and close(cr1["variance"], HAND["balanced"]["cr1"]["variance"])
    three = HAND["three_clusters"]
    result = stats.clustered_se(three["values"], three["clusters"])
    assert close(result["se"], three["se"]) and close(result["variance"], three["variance"]) and result["clusters"] == 3
    for case in HAND["cr1_null"]:
        assert stats.clustered_se(case["values"], case["clusters"])["null_reason"] == case["reason"]
        assert stats.clustered_se(case["values"], case["clusters"])["se"] is None
    unlabelled = stats.clustered_se({"x": 1.0, "y": 0.0, "z": 0.5}, {"x": "a", "y": "b"})
    assert unlabelled["se"] is None and unlabelled["null_reason"].startswith("tasks_without_a_declared_cluster")


def test_the_cluster_bootstrap_resamples_whole_clusters_reproducibly_with_declared_nulls():
    three = HAND["three_clusters"]
    first = stats.cluster_bootstrap(three["values"], three["clusters"], iterations=400, seed=5)
    again = stats.cluster_bootstrap(three["values"], three["clusters"], iterations=400, seed=5)
    other = stats.cluster_bootstrap(three["values"], three["clusters"], iterations=400, seed=6)
    assert first == again and first != other
    assert first["iterations"] == 400 and first["seed"] == 5 and first["level"] == 0.95 and first["clusters"] == 3
    assert first["estimate"] == 0.5 and first["interval"][0] <= 0.5 <= first["interval"][1]
    # Every replicate mean is a mean of whole clusters: cluster means are 0.875, 0.125, and 0.5.
    cluster_means = {Fraction(7, 8), Fraction(1, 8), Fraction(1, 2)}
    assert {Fraction(value).limit_denominator(64) for value in first["interval"]} <= {
        sum(combo, Fraction(0)) / 3 for combo in __import__("itertools").combinations_with_replacement(cluster_means, 3)}
    one = stats.cluster_bootstrap(three["values"], {key: "only" for key in three["values"]}, iterations=10, seed=0)
    assert one["interval"] is None and one["null_reason"] == "fewer_than_two_clusters" and one["estimate"] == 0.5
    empty = stats.cluster_bootstrap({}, {}, iterations=10, seed=0)
    assert empty["interval"] is None and empty["null_reason"] == "no_tasks"
    custom = stats.cluster_bootstrap({"a": (1, 0), "b": (0, 0), "c": (1, 1)}, {"a": "x", "b": "y", "c": "z"},
                                     lambda rows: sum(b - a for a, b in rows) / len(rows), iterations=50, seed=1)
    assert custom["estimate"] == pytest.approx(-1 / 3) and custom["null_reason"] is None


def test_pass_k_inside_bootstrap_replicates_is_the_task_estimator_not_pass1_to_the_k():
    balanced = counts(HAND["balanced"]["tasks"])
    clusters = {t: c.cluster for t, c in balanced.items()}
    values = {t: stats.binomial_ratio(c.c, c.n, 2) for t, c in balanced.items()}
    boot = stats.cluster_bootstrap(values, clusters, iterations=200, seed=0)
    assert boot["estimate"] == HAND["balanced"]["pass_hat_k"]["2"] != HAND["balanced"]["naive_power_of_pass_at_1"]["2"]


def test_pairing_lists_unpaired_duplicate_and_non_agent_ids():
    def row(episode_id, task, trial, success=True, exclusion=None, mode="react"):
        key = {"suite_sha256": "s" * 64, "task_id": task, "condition_id": "clean", "condition_hash": "c" * 64,
               "trial": trial, "seed": trial, "mode": mode, "model_sha256": "m" * 64, "experiment_config_sha256": "x" * 64}
        return {"episode_id": episode_id, "key": key, "task_id": task, "success": success, "exclusion": exclusion}

    a = [row("a1", "t1", 0), row("a2", "t1", 1), row("a3", "t2", 0), row("a4", "t2", 1, None, "unsupported")]
    b = [row("b1", "t1", 0, mode="dag"), row("b2", "t1", 1, False), row("b4", "t2", 1), row("b5", "t3", 0)]
    paired = stats.pair_rows(a, b)
    assert [(x["episode_id"], y["episode_id"]) for x, y in paired["pairs"]] == [("a1", "b1"), ("a2", "b2")]
    assert paired["unpaired_a"] == ["a3"] and paired["unpaired_b"] == ["b5"]
    assert paired["non_agent"] == [{"a": "a4", "b": "b4", "reasons": ["a:unsupported"]}]
    assert paired["removed_fields"] == ["mode", "model_sha256", "experiment_config_sha256"]
    assert stats.pair_rows(a + [row("a9", "t1", 0)], b)["duplicates"] == ["a:a9"]


def test_the_sign_flip_test_and_holm_match_hand_values():
    flip = HAND["sign_flip"]
    exact = stats.sign_flip_test(flip["cluster_sums"])
    assert exact["p_value"] == flip["p_less"] and exact["method"] == "exact" and exact["sign_vectors"] == 8
    assert stats.sign_flip_test(flip["cluster_sums"], alternative="greater")["p_value"] == flip["p_greater"]
    sums = [-1, -2, -1, 0.5, -1.5, -1, -2, -0.5, -1, -1]
    exact = stats.sign_flip_test(sums, exact_max_clusters=16)
    sampled = stats.sign_flip_test(sums, exact_max_clusters=4, iterations=20000, seed=3)
    assert sampled["method"] == "monte_carlo" and sampled["iterations"] == 20000 and sampled["seed"] == 3
    assert abs(sampled["p_value"] - exact["p_value"]) < 4 * math.sqrt(exact["p_value"] * (1 - exact["p_value"]) / 20000) + 1e-4
    assert stats.sign_flip_test([])["p_value"] is None
    with pytest.raises(ValueError):
        stats.sign_flip_test([1.0], alternative="two_sided")
    adjusted = stats.holm(HAND["holm"]["p"])
    assert all(close(adjusted[name], value) for name, value in HAND["holm"]["adjusted"].items())
    assert stats.holm({"a": 0.01, "b": None}) == {"a": 0.02, "b": None}  # a null metric still counts in m


def test_power_matches_exact_hand_values_and_agrees_with_monte_carlo_within_the_declared_tolerance():
    for case in HAND["power_exact"]:
        plan = stats.power_analysis(tasks=[case["tasks"]], trials=[1], drop=case["drop"], discordance=case["discordance"])
        assert plan["grid"][0]["power"] == pytest.approx(case["power"], abs=1e-12), case["derivation"]
        assert plan["grid"][0]["method"] == "exact" and plan["hypothetical"] is True
    tolerance_se = 4.0  # declared: exact and simulated power agree within four Monte Carlo standard errors
    exact = stats.power_analysis(tasks=[6, 10, 14], trials=[1], drop=0.25, discordance=0.45)
    simulated = stats.power_analysis(tasks=[6, 10, 14], trials=[1], drop=0.25, discordance=0.45, method="monte_carlo",
                                     iterations=4000, seed=21)
    for left, right in zip(exact["grid"], simulated["grid"]):
        assert right["iterations"] == 4000 and right["seed"] == 21 and right["monte_carlo_se"] > 0
        assert abs(left["power"] - right["power"]) <= tolerance_se * right["monte_carlo_se"], (left, right)


def test_power_plans_are_hypothetical_conservative_and_honest_about_too_few_clusters():
    plan = stats.power_analysis(tasks=[8, 16, 32], trials=[2, 4], drop=0.2, discordance=0.4, cluster_size=4, icc=0.2,
                                gated_metrics=2, iterations=300, seed=0)
    assert plan["interpretation"].startswith("a planning calculation") and plan["assumptions"]["alpha_per_metric"] == 0.025
    small = [row for row in plan["grid"] if row["clusters"] == 2]
    assert all(row["power"] == 0.0 and "too few clusters" in row["note"] for row in small)
    for k, chosen in plan["recommended"].items():
        rows = [row for row in plan["grid"] if row["trials"] == int(k)]
        assert chosen is None or chosen == {"tasks": min(row["tasks"] for row in rows if row["meets_target"]),
                                            "power": next(row["power"] for row in rows if row["tasks"] == chosen["tasks"])}
    more = [row["power"] for row in plan["grid"] if row["trials"] == 4]
    assert more == sorted(more)  # more tasks (and clusters) never plan less power here
    for bad in ({"drop": 0.5, "discordance": 0.2}, {"drop": 0.0, "discordance": 0.2}):
        with pytest.raises(ValueError):
            stats.power_analysis(tasks=[4], trials=[1], **bad)
    with pytest.raises(ValueError, match="multiples"):
        stats.power_analysis(tasks=[5], trials=[1], drop=0.1, discordance=0.2, cluster_size=2)
    with pytest.raises(ValueError, match="exact enumeration"):
        stats.power_analysis(tasks=[4], trials=[2], drop=0.1, discordance=0.2, method="exact")


def test_simulated_coverage_of_known_clustered_processes_has_monte_carlo_error_bounds():
    design = {"clusters": 30, "tasks_per_cluster": 4, "trials": 4, "mean": 0.6, "cluster_icc": 0.2, "task_icc": 0.2,
              "repetitions": 300, "seed": 3, "bootstrap_iterations": 150}
    result = stats.simulate_coverage(**design)
    assert result == stats.simulate_coverage(**design)  # seeded
    cr1, boot, naive = result["cr1_normal"], result["cluster_bootstrap"], result["trial_level_wilson"]
    assert cr1["defined"] == 300 and 0.005 < cr1["monte_carlo_se"] < 0.02
    assert abs(cr1["coverage"] - 0.95) <= 4 * cr1["monte_carlo_se"]  # nominal 95% is a target with Monte Carlo error
    assert boot["coverage"] >= 0.86
    # A broken (trial-independent) interval is clearly distinguishable: it ignores task and cluster dependence.
    assert naive["coverage"] <= 0.85 and naive["mean_width"] < cr1["mean_width"]
    assert result["evidence"] == "synthetic_not_a_model_result" and "target" in result["note"]
    independent = stats.simulate_coverage(clusters=20, tasks_per_cluster=2, trials=2, mean=0.5, cluster_icc=0.0,
                                          task_icc=0.0, repetitions=200, seed=1)
    # The plan's declared CR1 factor [(T-1)/(T-G)] is conservative with small clusters: it may over-cover, never under-cover.
    assert independent["cr1_normal"]["coverage"] >= 0.95 - 4 * independent["cr1_normal"]["monte_carlo_se"]
