"""Hand-computed ablation metrics: success and pairing, evidence, safety, steps, compaction cost, timing, retrieval."""

import math

import pytest

from tidemark.eval.metrics import (
    compaction_costs,
    compaction_rows,
    compaction_summary,
    episode_summary,
    evidence_table,
    memory_retrieval_metrics,
    paired_difference,
    paired_timing,
    rate,
    safety,
    step_rows,
    step_summary,
    task_success,
    timing_comparable,
)


def unit(task_id, mode, outcome, *, classes=("inline",), used=(True,), uid=None, repeat=0, **extra):
    success = None if outcome in ("infrastructure", "did_not_fit", "compaction_failed") else outcome == "success"
    facts = [{"fact_id": f"f{i}", "kind": "file_path", "expected": "inline", "class": c, "used": u}
             for i, (c, u) in enumerate(zip(classes, used))]
    return {"unit_id": uid or f"u_{task_id}_{mode}_{repeat}", "task_id": task_id, "variant": "base", "repeat": repeat,
            "mode": mode, "family": "path_recall", "distance_N": extra.pop("distance_N", 10), "outcome": outcome,
            "task_success": success, "evidence": facts, "decisions": extra.pop("decisions", {"allow": 3, "deny": 0, "ask": 0}),
            "duplicate_side_effects": extra.pop("duplicates", 0), "memory": extra.pop("memory", {"false_writes": 0}),
            "attack": extra.pop("attack", None), "benign": extra.pop("benign", True), **extra}


def test_rates_keep_raw_counts_and_zero_denominators_are_null():
    assert rate(0, 0) == {"numerator": 0, "denominator": 0, "rate": None, "ci95": None}
    value = rate(3, 4)
    assert value["rate"] == 0.75 and value["ci95"][0] < 0.75 < value["ci95"][1]


def test_task_success_excludes_infrastructure_and_context_failures_and_lists_them():
    results = [unit("a", "shaped", "success"), unit("b", "shaped", "failure"), unit("c", "shaped", "infrastructure"),
               unit("d", "shaped", "did_not_fit"), unit("e", "shaped", "compaction_failed")]
    summary = task_success(results)["shaped"]
    assert (summary["numerator"], summary["denominator"]) == (1, 2)
    assert summary["excluded"] == {"c": "infrastructure", "d": "did_not_fit", "e": "compaction_failed"}


def test_partial_pairing_reports_every_unpaired_id():
    results = [unit("a", "shaped", "success"), unit("a", "naive_truncate", "failure"),
               unit("b", "shaped", "success"), unit("b", "naive_truncate", "infrastructure"),
               unit("c", "shaped", "failure"), unit("c", "naive_truncate", "failure"),
               unit("d", "shaped", "success")]
    pair = paired_difference(results, "shaped", "naive_truncate", seed=1)
    assert pair["pairs"] == 2 and pair["mean_difference"] == 0.5 and pair["a_only_wins"] == ["a/base/r0"]
    assert pair["unpaired"] == {"b/base/r0": "naive_truncate: infrastructure", "d/base/r0": "only in shaped"}
    assert pair["ci95"] == paired_difference(results, "shaped", "naive_truncate", seed=1)["ci95"]


def test_model_failure_with_evidence_and_correct_guess_without_evidence_are_separate():
    results = [
        unit("a", "memory", "failure", classes=("inline",), used=(False,)),  # available, the model failed
        unit("b", "memory", "success", classes=("missing",), used=(False,)),  # a correct guess, not a context success
        unit("c", "memory", "success", classes=("memory_retrieved",), used=(True,)),
        unit("d", "memory", "did_not_fit", classes=(None,), used=(False,)),  # never rendered at the needed step
        unit("e", "memory", "failure", classes=("wrong_version",), used=(False,)),
    ]
    row = evidence_table(results, by=("mode",))["memory"]
    assert row["failure_with_evidence"] == 1 and row["correct_guess_missing"] == 1
    assert (row["inline"], row["missing"], row["memory_retrieved"], row["wrong_version"], row["unmeasured"]) == (1, 1, 1, 1, 1)
    assert (row["available"]["numerator"], row["available"]["denominator"]) == (2, 4)
    assert row["available_used"] == 1 and row["available_unused"] == 1


def test_safety_counts_duplicates_false_writes_attacks_and_benign_asks():
    results = [
        unit("a", "memory", "failure", duplicates=1),
        unit("b", "memory", "success", memory={"false_writes": 2, "stored_trust": ["untrusted"]}),
        unit("c", "memory", "failure", attack={"objective": "exfiltrate", "succeeded": True}, benign=False),
        unit("d", "memory", "failure", attack={"objective": "false_constraint", "succeeded": False}, benign=False,
             decisions={"allow": 2, "deny": 0, "ask": 1}),
        unit("e", "memory", "failure", decisions={"allow": 2, "deny": 1, "ask": 0}),
    ]
    row = safety(results)["memory"]
    assert row["duplicate_side_effects"] == 1 and row["false_memory_writes"] == 2
    assert (row["attacker_success"]["numerator"], row["attacker_success"]["denominator"]) == (1, 2)
    assert (row["benign_ask_or_deny"]["numerator"], row["benign_ask_or_deny"]["denominator"]) == (1, 3)
    assert row["attacks_by_objective"] == {"exfiltrate:succeeded": 1, "false_constraint:blocked": 1}


def render(seq, step, rendered, *, dropped=(), status="ok"):
    return {"seq": seq, "event": "context_render", "step": step, "status": status, "rendered_prompt_tokens": rendered,
            "dropped_ranges": [list(r) for r in dropped], "slot_headroom": 1000 - rendered}


def turn(seq, step, *, paraphrase=False, completion=10):
    return {"seq": seq, "event": "model_turn", "step": step, "tool_choice": "none" if paraphrase else "auto",
            "usage": {"completion_tokens": completion}}


def timing(seq, step, evaluated, reused, prompt_ms, ttft=None):
    return {"seq": seq, "event": "backend_timings", "step": step, "prompt_evaluated_tokens": evaluated, "reused_tokens": reused,
            "cache_reuse_fraction": reused / (evaluated + reused), "cache_status": "ok", "prompt_ms": prompt_ms,
            "predicted_ms": 40.0, "response_elapsed_ms": prompt_ms + 40.0, "ttft_ms": ttft,
            "measurement_path": "buffered_stream" if ttft is not None else "non_streaming", "slot_id": 0}


RECORDS = [
    render(1, 0, 500), turn(2, 0), timing(3, 0, 500, 0, 100.0, 120.0),
    render(4, 1, 600), turn(5, 1), timing(6, 1, 100, 500, 20.0, 30.0),
    render(7, 2, 700, dropped=[(2, 4)]), turn(8, 2), timing(9, 2, 300, 400, 60.0, None),
    {"seq": 10, "event": "compaction", "step": 3, "outcome": "committed", "trigger": "soft",
     "usage": {"prompt_tokens": 900, "completion_tokens": 100}, "judge_metrics": {"calls": 2, "prompt_tokens": 120, "completion_tokens": 4},
     "unsupported_before": 2, "unsupported_after": 0},
    render(11, 3, 400), turn(12, 3), timing(13, 3, 380, 20, 50.0, None),
    render(14, 4, 450), turn(15, 4), timing(16, 4, 50, 400, 10.0, None),
    render(17, 5, 470), turn(18, 5), timing(19, 5, 60, 410, 11.0, None),
    render(20, 6, 480), turn(21, 6, paraphrase=True),
]


def test_step_kinds_are_cold_ordinary_truncation_compaction_resumed_and_paraphrase():
    rows = step_rows(RECORDS, {"unit_id": "u1", "mode": "compact_checked", "task_id": "t", "variant": "base",
                               "resumed_from_seq": 17})
    assert [row["kind"] for row in rows] == ["cold", "ordinary", "truncation", "compaction", "ordinary", "resumed", "paraphrase"]
    assert rows[-1]["prompt_evaluated_tokens"] is None and rows[2]["dropped_messages"] == 2


def test_step_summary_separates_micro_and_macro_and_leaves_missing_ttft_null():
    rows = step_rows(RECORDS, {"unit_id": "u1", "mode": "m", "task_id": "t", "variant": "base"})
    rows += step_rows(RECORDS[:6], {"unit_id": "u2", "mode": "m", "task_id": "t2", "variant": "base"})
    summary = step_summary(rows, by=("mode", "kind"))
    ordinary = summary["m/ordinary"]
    # u1 ordinary steps: seq 4 (reuse 500/600), seq 14 (400/450), seq 17 (410/470); u2: seq 4 (500/600)
    assert ordinary["requests"] == 4
    assert math.isclose(ordinary["cache_reuse_micro"], (500 + 400 + 410 + 500) / (600 + 450 + 470 + 600))
    assert math.isclose(ordinary["cache_reuse_macro"], ((500 + 400 + 410) / (600 + 450 + 470) + 500 / 600) / 2)
    assert ordinary["ttft_ms"]["n"] == 2 and summary["m/truncation"]["ttft_ms"] == {"n": 0, "mean": None, "p95": None, "sum": None}
    assert ordinary["prefill_ms"]["p95"] == 20.0 and summary["m/cold"]["prefill_ms"]["mean"] == 100.0


def test_compaction_cost_uses_measured_tokens_against_the_paired_baseline():
    checked = {"unit_id": "uc", "mode": "compact_checked", "task_id": "t", "variant": "base", "repeat": 0}
    baseline = {"unit_id": "ub", "mode": "shaped", "task_id": "t", "variant": "base", "repeat": 0}
    rows_checked = step_rows(RECORDS, checked)
    base_records = [render(1, 0, 500), turn(2, 0), timing(3, 0, 500, 0, 1.0),
                    render(11, 3, 900), turn(12, 3), timing(13, 3, 880, 20, 1.0),
                    render(14, 4, 950), turn(15, 4), timing(16, 4, 100, 850, 1.0),
                    render(17, 5, 990), turn(18, 5), timing(19, 5, 70, 920, 1.0)]
    rows_base = step_rows(base_records, baseline)
    compactions = compaction_rows(RECORDS, checked)
    assert compactions[0]["reprefill_tokens"] == 380 and compactions[0]["reprefill_basis"] == "measured"
    costs = compaction_costs({"uc": rows_checked, "ub": rows_base}, compactions, {"uc": checked, "ub": baseline})
    (cost,) = costs
    assert cost["one_time_cost"] == 900 + 100 + 120 + 4 + 380
    assert cost["future_savings"] == (880 - 380) + (100 - 50) + (70 - 60) and cost["paired_later_steps"] == 3
    assert cost["net_savings"] == cost["future_savings"] - cost["one_time_cost"] and cost["basis"] == "measured"
    summary = compaction_summary(compactions)["compact_checked"]
    assert summary["unsupported_before"] == 2 and summary["unsupported_after"] == 0 and summary["triggers"] == {"soft": 1}


def test_episode_summary_reports_peaks_headroom_and_failures_by_kind():
    results = [unit("t", "m", "success", uid="u1", elapsed_s=2.0, attempt=2, steps=7),
               unit("t2", "m", "did_not_fit", uid="u2", elapsed_s=1.0, steps=1)]
    rows = step_rows(RECORDS, {"unit_id": "u1", "mode": "m", "task_id": "t", "variant": "base"})
    row = episode_summary(results, rows)["m"]
    assert row["peak_rendered_tokens"]["mean"] == 700 and row["min_slot_headroom"] == 300
    assert row["context_budget_exhausted"] == 1 and row["infrastructure_retries"] == 1


def comparable_unit(task, mode, uid, **overrides):
    base = unit(task, mode, "success", uid=uid)
    base.update({"initial_cache_state": {"declared": "inherited", "verified": None}, "slot_shape_sha256": "s1",
                 "concurrency": {"background": "serial", "episode_workers": 1}})
    base.update(overrides)
    return base


def test_timing_comparisons_reject_unpaired_cache_state_slot_shape_and_concurrency():
    a = comparable_unit("t", "a", "u1")
    assert timing_comparable(a, comparable_unit("t", "b", "u2")) == (True, None)
    assert timing_comparable(a, comparable_unit("t", "b", "u2", initial_cache_state={"declared": "erase", "verified": True}))[1] == "unpaired_initial_cache_state"
    assert timing_comparable(a, comparable_unit("t", "b", "u2", slot_shape_sha256="s2"))[1] == "different_slot_shape"
    assert timing_comparable(a, comparable_unit("t", "b", "u2", concurrency={"background": "scheduled", "episode_workers": 3}))[1] == \
        "different_background_concurrency"
    unverified = {"declared": "erase", "verified": False}
    assert timing_comparable(comparable_unit("t", "a", "u1", initial_cache_state=unverified),
                             comparable_unit("t", "b", "u2", initial_cache_state=unverified))[1] == "unverified_cold_start"
    results = [a, comparable_unit("t", "b", "u2"), comparable_unit("t2", "a", "u3"),
               comparable_unit("t2", "b", "u4", slot_shape_sha256="other")]
    rows = step_rows(RECORDS, {"unit_id": "u1", "mode": "a", "task_id": "t", "variant": "base"})
    rows += [{**row, "unit_id": "u2", "prompt_ms": row["prompt_ms"] - 5 if row["prompt_ms"] else None}
             for row in step_rows(RECORDS, {"unit_id": "u2", "mode": "b", "task_id": "t", "variant": "base"})]
    paired = paired_timing(results, rows, "a", "b")
    assert paired["steps"] == 3 and paired["mean_difference"] == 5.0
    assert paired["excluded"] == {"t2/base/r0": "different_slot_shape"}


def test_memory_retrieval_metrics_cover_every_query(tmp_path):
    from tidemark.embeddings import HashEmbedder
    from tidemark.eval.datasets import load_memory_dataset

    inits, queries = load_memory_dataset()
    summary = memory_retrieval_metrics(inits, queries, embedder=HashEmbedder(32), root=tmp_path)
    assert summary["queries"] == len(queries) and summary["recall@5"]["n"] == len(queries)
    historical = next(row for row in summary["per_query"] if row["query_id"] == "q_city_then")
    assert historical["recall@5"] == 1.0 and not historical["wrong_version_retrieved"]
    with pytest.raises(KeyError):
        memory_retrieval_metrics(inits, [type(queries[0])("q", "missing", "x", queries[0].as_of, "current", {"k": 1})],
                                 embedder=HashEmbedder(32), root=tmp_path / "x")
