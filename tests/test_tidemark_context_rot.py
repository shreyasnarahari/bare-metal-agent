"""The local needle probe: length and position controls, scoring, and the predeclared knee rule."""

import pytest

from tidemark.eval.context_rot import (
    DEPTHS,
    NEEDLES,
    NOTE,
    REFERENCE,
    KneeRule,
    build_case,
    build_grid,
    filler_sentences,
    find_knee,
    grid_identity,
    score_answer,
    split_ids,
    summarize,
)
from tidemark.tokenizer import RegexTokenizer

TOKENIZER = RegexTokenizer()


def count(text):
    return len(TOKENIZER.encode(text))


def test_the_reference_is_pinned_and_the_harness_says_it_is_not_official():
    assert REFERENCE["commit"] == "af80a08018f2b7257c0336d04bcd02f936088106" and REFERENCE["license"] == "MIT"
    assert "not the official" in NOTE and DEPTHS == tuple(range(0, 101, 10))


def test_length_and_position_are_controlled_and_the_filler_is_constant():
    cases = {depth: build_case(NEEDLES[0], 1200, depth, 0, count=count) for depth in (0, 50, 100)}
    assert all(abs(case.token_count - 1200) <= 60 for case in cases.values())
    offsets = [cases[depth].needle_token_offset for depth in (0, 50, 100)]
    assert offsets == sorted(offsets) and offsets[0] < 80 and cases[100].needle_token_offset > 1000
    for case in cases.values():
        assert case.prompt.count(NEEDLES[0]["needle"]) == 1
    # The irrelevant text is the same for every question at one seed; another seed changes it.
    other = build_case(NEEDLES[1], 1200, 50, 0, count=count)
    assert filler_sentences(0, 5) == filler_sentences(0, 5) != filler_sentences(1, 5)
    assert cases[50].prompt.split(NEEDLES[0]["needle"])[0][-200:] == other.prompt.split(NEEDLES[1]["needle"])[0][-200:]
    with pytest.raises(ValueError):
        build_case(NEEDLES[0], 1200, 55, 0, count=count)


def test_the_grid_is_deterministic_and_identified():
    grid = build_grid((400, 800), count=count, depths=(0, 100), seeds=(0, 1), needles=NEEDLES[:2])
    assert len(grid) == 2 * 2 * 2 * 2 and [c.case_id for c in grid] == [c.case_id for c in build_grid(
        (800, 400), count=count, depths=(0, 100), seeds=(0, 1), needles=NEEDLES[:2])]
    identity = grid_identity((800, 400), (0, 100), (0, 1), TOKENIZER.identity())
    assert identity["lengths"] == [400, 800] and identity["harness"] == "tidemark_needle_v1"
    assert "prompt" not in grid[0].as_record() and len(grid[0].as_record()["prompt_sha256"]) == 64


def test_answers_are_scored_by_exact_phrase():
    assert score_answer("They rehearse in the cellar, below the hall.", "in the cellar")
    assert not score_answer("in the attic", "in the cellar") and score_answer("Painted GREEN.", "green")


def rows_with(accuracy):
    """Cases at 1000/2000/4000/8000 tokens, 10 each, ``accuracy[length]`` of them correct."""
    rows = []
    for length, correct in accuracy.items():
        for index in range(10):
            rows.append({"approximate_input_length": length, "needle_depth": DEPTHS[index], "token_count": length,
                         "correct": index < correct, "prompt_ms": float(length) / 10})
    return rows


def test_the_knee_uses_the_shortest_length_as_reference_never_the_best():
    lengths = (1000, 2000, 4000, 8000)
    rule = KneeRule(fraction=0.9, safety=0.8)
    # 2000 scores best; the rule still compares against 1000 (the declared reference).
    summary = summarize(rows_with({1000: 8, 2000: 10, 4000: 7, 8000: 1}))
    knee = find_knee(summary, lengths, rule, declared_sha256=rule.sha256())
    assert knee["reference_length"] == 1000 and knee["reference_accuracy"] == 0.8
    assert knee["knee_length"] == 8000 and knee["proposed_soft_limit"] == int(4000 * 0.8)
    assert summary["by_length"]["1000"]["n"] == 10 and summary["by_length"]["8000"]["prefill_ms_mean"] == 800.0
    flat = find_knee(summarize(rows_with({1000: 9, 2000: 9, 4000: 9, 8000: 9})), lengths, rule)
    assert flat["knee_length"] is None and flat["proposed_soft_limit"] is None
    with pytest.raises(ValueError, match="declared before the run"):
        find_knee(summary, lengths, KneeRule(fraction=0.5), declared_sha256=rule.sha256())
    with pytest.raises(ValueError):
        KneeRule(reference="best_observed_length")


def test_held_out_ids_are_split_deterministically():
    ids = [f"task_{i:02d}" for i in range(20)]
    split = split_ids(ids, seed=4)
    assert split == split_ids(list(reversed(ids)), seed=4)
    assert not set(split["tuning"]) & set(split["held_out"]) and sorted(split["tuning"] + split["held_out"]) == ids
    assert len(split["held_out"]) == 10 and split_ids(ids, seed=5)["held_out"] != split["held_out"]


def test_answer_rows_score_cases_and_keep_failed_requests_apart():
    from tidemark.eval.context_rot import answer_rows

    cases = build_grid((400,), count=count, depths=(0, 100), needles=NEEDLES[:2])

    def complete(case):
        if case.needle_depth == 100 and case.needle_id == "n2":
            raise TimeoutError("slow server")
        return ("The answer: " + case.answer if case.needle_depth == 0 else "I am not sure.",
                {"prompt_evaluated_tokens": case.token_count, "prompt_ms": 12.5, "ttft_ms": None})

    rows = answer_rows(cases, complete)
    assert [row["correct"] for row in rows] == [True, True, False, None]
    assert rows[0]["prompt_evaluated_tokens"] == cases[0].token_count and "error" in rows[3]
    assert summarize(rows)["unanswered"] == 1
