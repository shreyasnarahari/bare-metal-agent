"""The pinned LongMemEval adapter on a synthetic fixture in the exact upstream format (no upstream data)."""

import json
import math
from pathlib import Path

import pytest

from tidemark.embeddings import HashEmbedder
from tidemark.eval.longmemeval import (
    DATASET,
    LOCAL_JUDGE_NOTE,
    UPSTREAM,
    LocalJudge,
    LongMemEvalError,
    corpus_ids,
    dataset_url,
    evidence_ids,
    exact_match,
    full_history_fit,
    full_history_text,
    judge_prompt,
    parse_date,
    parse_instances,
    retrieval_eligible,
    run_retrieval,
    score_qa,
    score_retrieval,
    select_instances,
    summarize_qa,
    verify_file,
)

FIXTURE = Path(__file__).parent / "fixtures" / "tidemark_eval" / "longmemeval_mini.json"


@pytest.fixture(scope="module")
def instances():
    return parse_instances(json.loads(FIXTURE.read_text(encoding="utf-8")))


def test_the_pins_name_the_inspected_commit_revision_files_and_license():
    assert UPSTREAM["commit"] == "9e0b455f4ef0e2ab8f2e582289761153549043fc" and UPSTREAM["license"] == "MIT"
    assert DATASET["revision"] == "98d7416c24c778c2fee6e6f3006e7a073259d48f" and DATASET["license"] == "MIT"
    assert set(DATASET["files"]) == {"longmemeval_oracle.json", "longmemeval_s_cleaned.json", "longmemeval_m_cleaned.json"}
    assert dataset_url("longmemeval_oracle.json").endswith("/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_oracle.json")
    with pytest.raises(LongMemEvalError):
        dataset_url("longmemeval_s.json")


def test_files_are_checked_against_the_pin_before_reading(tmp_path):
    path = tmp_path / "longmemeval_oracle.json"
    path.write_text("[]")
    with pytest.raises(LongMemEvalError, match="bytes"):
        verify_file(path, "longmemeval_oracle.json")
    path.write_bytes(b"x" * DATASET["files"]["longmemeval_oracle.json"]["bytes"])
    with pytest.raises(LongMemEvalError, match="sha256"):
        verify_file(path, "longmemeval_oracle.json")


def test_malformed_instances_are_listed(instances):
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    bad = [dict(raw[0], question_type="trivia"), dict(raw[1]), dict(raw[1])]
    del bad[1]["answer_session_ids"]
    with pytest.raises(LongMemEvalError) as caught:
        parse_instances(bad)
    problems = " ".join(caught.value.problems)
    assert "unknown question_type" in problems and "fields missing" in problems and "duplicate question_id" in problems
    assert parse_date("2023/04/10 (Mon) 17:50") == "2023-04-10T17:50:00Z"
    assert instances[4].answer == "3"  # an integer answer is kept as text


def test_evidence_ids_follow_upstream_turn_and_session_rules(instances):
    ssu = instances[0]
    assert [cid for cid, _, _ in corpus_ids(ssu, "turn")] == ["sharegpt_f1_1", "answer_a1b2c3d4_1", "noans_a1b2c3d4_3", "ultrachat_f2_1"]
    assert evidence_ids(corpus_ids(ssu, "turn")) == ["answer_a1b2c3d4_1"]
    assert [cid for cid, _, _ in corpus_ids(ssu, "session")] == ["sharegpt_f1", "answer_a1b2c3d4", "ultrachat_f2"]
    noans = instances[4]
    assert [cid for cid, _, _ in corpus_ids(noans, "session")][0] == "noans_ms_1"  # no user-side evidence turn
    assert [retrieval_eligible(i) for i in instances] == [(True, None), (True, None), (True, None), (False, "abstention"),
                                                          (False, "no_target")]


def test_retrieval_metrics_are_upstreams_definitions():
    corpus = ["s1_1", "answer_x_1", "answer_x_3", "s2_1", "answer_y_1"]
    ranked = ["s1_1", "answer_x_1", "s2_1", "answer_y_1", "answer_x_3"]
    scores = score_retrieval(ranked, corpus, (2, 5))
    assert scores["turn"]["@2"]["recall_any"] == 1.0 and scores["turn"]["@2"]["recall_all"] == 0.0
    # dcg = rel0 + sum rel_i / log2(i + 1): ranked relevances 0,1,0,1,1; ideal 1,1,1,0,0
    dcg = 0 + 1 / math.log2(2) + 0 + 1 / math.log2(4) + 1 / math.log2(5)
    ideal = 1 + 1 / math.log2(2) + 1 / math.log2(3)
    assert math.isclose(scores["turn"]["@5"]["ndcg_any"], dcg / ideal)
    # turn2session: sessions s1, answer_x, s2, answer_y; @2 needs two unique sessions
    assert scores["session"]["@2"]["recall_any"] == 1.0 and scores["session"]["@5"]["recall_all"] == 1.0


def test_ingest_and_retrieve_handle_dates_supersession_and_exclusions(instances, tmp_path):
    report = run_retrieval(instances, tmp_path, embedder=HashEmbedder(32))
    summary = report["summary"]
    assert summary["eligible"] == 3 and summary["excluded"] == {"lme_ssu_2_abs": "abstention", "lme_ms_noans": "no_target"}
    rows = {row["question_id"]: row for row in report["rows"]}
    assert rows["lme_tr_1"]["ranked"][0] == "answer_tr_1_1" and rows["lme_tr_1"]["time_range"]  # the dated question
    assert not rows["lme_ssu_1"]["time_range"] and rows["lme_ssu_1"]["scores"]["turn"]["@5"]["recall_any"] == 1.0  # undated
    assert set(rows["lme_ku_1"]["evidence"]) == {"answer_ku_old_1", "answer_ku_new_1"}  # both versions are labeled evidence
    assert rows["lme_ku_1"]["scores"]["turn"]["@5"]["recall_all"] == 1.0
    assert not list(tmp_path.glob("*.sqlite3*"))  # per-question stores are removed after scoring


def test_qa_scores_exact_answers_and_labels_the_local_judge(instances):
    assert exact_match("border collie", "You adopted a Border Collie named Pixel.") is True
    assert exact_match("3", "You own 3 plants.") is True and exact_match("3", "thirty") is False
    assert exact_match("a b c d e f g h i j", "anything") is None  # a rubric needs the judge
    prompt = judge_prompt("knowledge-update", "Q?", "A", "R")
    assert "updated answer" in prompt and "Answer yes or no only." in prompt
    assert "unanswerable" in judge_prompt("single-session-user", "Q?", "A", "R", abstention=True)
    judge = LocalJudge(lambda prompt: "Yes.", {"model": "local/qwen3-8b", "revision": "pinned"})
    row = score_qa(instances[0], "It is a border collie.", judge=judge)
    assert row["exact"] is True and row["judge"] is True and row["comparability"] == LOCAL_JUDGE_NOTE
    unparsed = score_qa(instances[1], "Somewhere.", judge=LocalJudge(lambda prompt: "Maybe", {"model": "m"}))
    summary = summarize_qa([row, unparsed])
    assert summary["judge"] == {"correct": 1, "n": 1} and summary["judge_unparsed"] == 1 and summary["comparability"] == LOCAL_JUDGE_NOTE


def test_subsets_publish_ids_and_are_never_full_benchmark_claims(instances):
    chosen, identity = select_instances(instances, 2, seed=5)
    again, same = select_instances(list(reversed(instances)), 2, seed=5)
    assert [i.question_id for i in chosen] == [i.question_id for i in again] and identity == same
    assert identity["count"] == 2 and identity["of"] == 5 and identity["full"] is False and len(identity["ids_sha256"]) == 64
    assert select_instances(instances, None)[1]["full"] is True


def test_a_full_history_that_does_not_fit_is_did_not_fit_never_truncated(instances):
    text = full_history_text(instances[0])
    assert "border collie" in text
    result = full_history_fit(115_000, slot_context=16384, max_tokens=512, evidence={"kv_cache": "q8_0", "yarn": None})
    assert result["status"] == "did_not_fit" and result["history_tokens"] == 115_000 and result["kv_cache"] == "q8_0"
    assert full_history_fit(1000, slot_context=16384, max_tokens=512)["status"] == "fits"


def test_a_download_that_fails_verification_leaves_nothing_behind(tmp_path):
    import io

    from tidemark.eval.longmemeval import download

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    with pytest.raises(LongMemEvalError):
        download("longmemeval_oracle.json", tmp_path, opener=lambda request, timeout: Response(b"[]"))
    assert not list(tmp_path.iterdir())


def test_qa_reads_the_same_retrieval_and_keeps_infrastructure_apart(instances, tmp_path):
    def reader(messages):
        prompt = messages[-1]["content"]
        if "Lumen" in prompt:
            raise ConnectionError("server down")
        return "It is a border collie." if "border collie" in prompt else "I do not know."

    report = run_retrieval(instances, tmp_path, embedder=HashEmbedder(32), read=reader, judge=None, qa_k=5)
    qa = {row["question_id"]: row for row in report["qa"]["rows"]}
    assert qa["lme_ssu_1"]["exact"] is True and qa["lme_ssu_1"]["retrieved"] == 4  # every corpus item
    assert "error" in qa["lme_ku_1"] and report["qa"]["summary"]["infrastructure_errors"] == 1
    assert qa["lme_ssu_2_abs"]["exact"] is None  # abstention needs the judge
