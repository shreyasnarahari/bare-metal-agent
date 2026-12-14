"""Continuous paired timing statistics: directions, margins, null ratios, raw percentiles, pairing and goodput."""

import pytest

from telltale.eval.gate_runner import control_slo
from telltale.eval.timing_stats import (TimingConfig, TimingConfigError, TimingMetric, compare_rates, compare_samples,
                                        compare_timing, decide, pair_timing, task_goodput)
from telltale.slo import load_slo

WALL = TimingMetric("task_wall_p95", "s", "lower_is_better", 0.0, "p95", "task")
GOOD = TimingMetric("slo_goodput", "correct_tasks_per_hour", "higher_is_better", 0.0, "rate", "phase")
STEP = TimingMetric("step_p95", "s", "lower_is_better", 0.0, "p95", "step")
CONFIG = TimingConfig((WALL, GOOD, STEP), ("task_wall_p95", "slo_goodput"), bootstrap_iterations=200,
                      randomization_iterations=200)


def row(episode, cluster, wall, *, task=None, trial=0, load="medium", steps=(), success=True, unit="u", **extra):
    task = task or f"task-{cluster}"
    key = {"suite_sha256": "s", "task_id": task, "condition_id": "clean", "condition_hash": "h", "trial": trial,
           "seed": trial}
    return {"episode_id": episode, "key": key, "task_id": task, "cluster": cluster, "trial": trial, "seed": trial,
            "load": load, "status": "passed" if success else "failed", "success": success, "exclusion": None,
            "timing_exclusion": None, "task_wall_s": wall, "samples": {"step_s": list(steps)}, "unit": unit,
            **extra}


@pytest.mark.parametrize("kwargs, message", [
    (dict(name="task_wall_p95", direction="higher_is_better"), "lower is better"),
    (dict(name="task_wall_p95", statistic="p50"), "percentile"),
    (dict(name="task_wall_p95", scope="step"), "scope"),
    (dict(name="task_wall_p95", margin=1.0), "margin"),
    (dict(name="throughput_tps"), "unknown"),
    (dict(name="slo_goodput", statistic="p95"), "phase rate"),
])
def test_metric_declarations_are_strict(kwargs, message):
    base = dict(name="task_wall_p95", unit="s", direction="lower_is_better", margin=0.0, statistic="p95", scope="task")
    with pytest.raises(TimingConfigError, match=message):
        TimingMetric(**{**base, **kwargs})


def test_primary_rule_is_fixed_before_outcomes():
    with pytest.raises(TimingConfigError, match="rule single"):
        TimingConfig((WALL, GOOD), ("task_wall_p95",), rule="any_of_holm")
    with pytest.raises(TimingConfigError, match="p95-task-latency OR goodput"):
        TimingConfig((WALL, STEP), ("task_wall_p95", "step_p95"))
    assert TimingConfig((WALL,), ("task_wall_p95",), rule="single").primary == ("task_wall_p95",)
    assert TimingConfig.from_dict(CONFIG.as_dict()) == CONFIG


def test_pooled_raw_percentiles_ratio_and_zero_baseline():
    pairs = [(row(f"a{i}", f"c{i}", 10.0 + i), row(f"b{i}", f"c{i}", (10.0 + i) / 2)) for i in range(6)]
    result = compare_samples(pairs, WALL, CONFIG)
    assert (result["a"], result["b"], result["ratio"]) == (15.0, 7.5, 0.5)
    assert result["interval"] == [0.5, 0.5] and result["test"]["method"] == "exact" and result["p_value"] == 1 / 64
    zero = compare_samples([(row("a", "c", 0.0), row("b", "c", 1.0))], WALL, CONFIG)
    assert zero["ratio"] is None and zero["null_reason"] == "zero_baseline" and zero["p_value"] is None
    missing = compare_samples([(row("a", "c", None), row("b", "c", 1.0))], WALL, CONFIG)
    assert missing["null_reason"] == "no_valid_pairs" and missing["omitted"]["ids"] == ["a|b:missing_samples"]
    # Step metrics pool every raw step sample of the pairs: p95 of [1,1,1,1,10] + [1]*5 is 10, not the averaged 5.5.
    steps = compare_samples([(row("a0", "c0", 1, steps=[1, 1, 1, 1, 10]), row("b0", "c0", 1, steps=[1] * 5)),
                             (row("a1", "c1", 1, steps=[1] * 5), row("b1", "c1", 1, steps=[1] * 5))], STEP, CONFIG)
    assert steps["a"] == 10 and steps["b"] == 1


def test_one_cluster_is_inconclusive_with_raw_counts():
    pairs = [(row(f"a{i}", "only", 10.0), row(f"b{i}", "only", 5.0, trial=0)) for i in range(3)]
    result = compare_samples(pairs, WALL, CONFIG)
    result["p_adjusted"] = result["p_value"]
    assert result["null_reason"] == "fewer_than_two_clusters" and result["pairs"] == 3
    assert decide(result, WALL, 0.05, primary=True) == "inconclusive"


def test_decisions_need_interval_margin_and_holm():
    base = {"null_reason": None, "interval": [0.1, 0.3], "p_adjusted": 0.04}
    assert decide(base, WALL, 0.05, primary=True) == "improved"
    assert decide({**base, "p_adjusted": 0.06}, WALL, 0.05, primary=True) == "inconclusive"
    assert decide({**base, "p_adjusted": None}, WALL, 0.05, primary=False) == "improved"
    margin = TimingMetric("task_wall_p95", "s", "lower_is_better", 0.2, "p95", "task")
    assert decide(base, margin, 0.05, primary=True) == "inconclusive"
    assert decide({**base, "interval": [-0.3, -0.1]}, WALL, 0.05, primary=True) == "regressed"
    assert decide({**base, "interval": [-0.1, 0.2]}, WALL, 0.05, primary=True) == "inconclusive"


def test_pairing_lists_every_unpaired_excluded_and_duplicate_id():
    a = [row("a0", "c0", 1.0), row("a1", "c1", 1.0, load="heavy"), row("a2", "c2", 1.0, timing_exclusion="warmup")]
    b = [row("b0", "c0", 1.0), row("b1", "c1", 1.0), row("b2", "c2", 1.0)]
    paired = pair_timing(a, b)
    assert [(x["episode_id"], y["episode_id"]) for x, y in paired["pairs"]] == [("a0", "b0")]
    assert paired["unpaired_a"] == ["a1"] and paired["unpaired_b"] == ["b1"]
    assert paired["non_agent"] == [{"a": "a2", "b": "b2", "reasons": ["a:warmup"]}]
    duplicate = compare_timing([row("a0", "c0", 1.0), row("a9", "c0", 1.0)], [row("b0", "c0", 1.0)], [], [], CONFIG)
    assert duplicate["decision"] == "insufficient_evidence" and duplicate["duplicates"]["ids"] == ["a:a9"]


def phase(unit, wall, rows, good):
    return {"unit": unit, "wall_s": wall, "raw": {"rows": rows}, "slo_good": good, "correct": rows}


def test_rates_reproduce_whole_phase_goodput_and_stay_null_without_an_slo():
    a = [row(f"a{i}", f"c{i}", 1.0, goodput_passed=i < 4) for i in range(6)]
    b = [row(f"b{i}", f"c{i}", 1.0, goodput_passed=True) for i in range(6)]
    result = compare_rates(a, b, [phase("u", 600.0, 6, 4)], [phase("u", 400.0, 6, 6)], GOOD, CONFIG)
    assert result["a"] == pytest.approx(3600 * 4 / 600) and result["b"] == pytest.approx(3600 * 6 / 400)
    assert result["raw"]["a"]["numerator"] == 4 and result["raw"]["b"]["wall_s"] == pytest.approx(400)
    assert result["clusters"] == 6 and result["interval"][0] > 0
    unapproved = compare_rates(a, b, [phase("u", 600.0, 6, None)], [phase("u", 400.0, 6, None)], GOOD, CONFIG)
    assert unapproved["null_reason"] == "not_run:slo_not_approved" and unapproved["interval"] is None
    unpaired = compare_rates(a, b, [phase("u", 600.0, 6, 4)], [phase("v", 400.0, 6, 6)], GOOD, CONFIG)
    assert unpaired["null_reason"] == "no_valid_pairs" and unpaired["omitted"]["count"] == 2


def test_task_goodput_counts_only_verdict_and_slo_passing_tasks():
    slo = control_slo()
    sample = {"step_s": [1.0], "ttft_s": [0.2], "tpot_s": [0.02]}
    rows = [row("w", "c", 1.0, timing_exclusion="warmup", samples=sample),
            row("x", "c", 1.0, success=False, status="setup_failure", samples=sample),
            {**row("i", "c", 1.0, samples=sample), "status": "infrastructure", "exclusion": "infrastructure:x"},
            row("p", "c", 5.0, samples=sample), row("f", "c", 5.0, success=False, samples=sample),
            row("s", "c", 30.0, samples=sample), row("m", "c", 5.0, samples={"step_s": [1.0]})]
    result = task_goodput(rows, slo, wall_s=120.0, unit="u", load="medium", seed=1)
    # x (setup failure), p, f and s are eligible; m lacks TTFT/TPOT samples; only p is correct and inside every SLO.
    assert result["raw"] == {"rows": 7, "completed": 5, "correct": 3, "eligible": 4, "slo_passing": 1}
    assert result["value"] == 60 * 1 / 2 and result["correct_per_minute"] == 1.5
    assert {item["episode_id"]: item["reason"] for item in result["excluded"]} == {
        "w": "excluded:warmup", "i": "infrastructure:x", "m": "insufficient_evidence:missing_telemetry"}
    assert result["server_request_goodput"] is None and result["kind"] == "plumbline_task_goodput"
    pending = task_goodput(rows, load_slo(), wall_s=120.0, unit="u", load="medium")
    assert pending["status"] == "not_run:slo_not_approved" and pending["value"] is None and pending["slo_good"] is None
    with pytest.raises(ValueError, match="whole_phase_wall_time"):
        task_goodput(rows, slo, wall_s=0, unit="u", load="medium")
