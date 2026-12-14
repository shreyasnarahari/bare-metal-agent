import pytest

from telltale.eval.contract_gate import approved_copy
from telltale.eval.tuning import UNITS, campaign, rank, score
from telltale.slo import SLOConfig, content_sha256, load_slo
from telltale.tuning import (
    AXES,
    GRID,
    REFERENCE,
    TuneCandidate,
    factorial,
    one_factor,
    vllm_flags,
)


def approved():
    doc = load_slo().document
    doc = approved_copy(doc, {k: 30 for k in doc["thresholds"]})
    return SLOConfig(doc, content_sha256(doc), "a" * 64)


def unit(candidate, load, seed):
    summary = dict(
        status="ok",
        arrival=dict(e2el_including_client_queue=1, warmup=False),
        steps=[dict(ttft_ms=31 if load == "high" else 1, tpot_ms=1)],
    )
    return dict(
        status="ok",
        load=load,
        seed=seed,
        evidence_class="live",
        complete=True,
        config_sha256=candidate.sha256,
        wall_s=10 if load == "low" else 5,
        rows=[
            dict(
                task="test",
                mode="react",
                trial=0,
                seed=seed,
                replay_clean=True,
                status="passed",
                correct=True,
                summary=summary,
            )
        ],
    )


EXPECTED = {seed: [("test", "react", 0, seed)] for seed in GRID["seeds"]}


def test_all_axes_bounded():
    for default in (REFERENCE, {k: v[0] for k, v in AXES.items()}):
        candidates = one_factor(default)
        assert len(candidates) + 4 <= GRID["max_candidates"]
        assert all(sum(default[k] != v for k, v in c.settings) == 1 for c in candidates[1:])
        assert len(factorial(default, dict(max_num_seqs=8, structure="dag", kv_cache_dtype="fp8"))) == 4
    with pytest.raises(ValueError):
        factorial(REFERENCE, dict(structure="dag"))


def test_measured_numerator_whole_time_and_failure_visibility():
    c = TuneCandidate.make(REFERENCE)
    rows = [unit(c, *u) for u in UNITS]
    result = score(c, rows, approved(), EXPECTED)
    assert result["numerator"] == 6 and result["wall_s"] == 60 and result["rate"] == 6
    assert not score(c, rows[:-1], approved(), EXPECTED)["eligible"]
    assert score(c, rows, load_slo(), EXPECTED)["rate"] == 9
    rows[0]["status"] = "did_not_fit"
    assert score(c, rows, approved(), EXPECTED)["status"] == "did_not_fit"
    assert rank([dict(result, config_sha256="b"), dict(result, config_sha256="a")])[0]["config_sha256"] == "a"


def test_unapproved_campaign():
    report = campaign(REFERENCE, unit, load_slo(), EXPECTED)
    assert report["selected"] and report["goodput_winner"] == "not_run:slo_not_approved"
    assert len(report["candidates"]) <= GRID["max_candidates"]


def test_speculation_requires_probe():
    c = TuneCandidate.make({**{k: v[0] for k, v in AXES.items()}, "speculation": "ngram"})
    with pytest.raises(ValueError, match="unsupported"):
        vllm_flags(c)
