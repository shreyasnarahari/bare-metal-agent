import pytest
from whetstone.eval.bfcl import SINGLE, eligibility, verdict
from whetstone.profiles import load_lock


@pytest.mark.parametrize("name", SINGLE)
def test_every_single_turn_file_pinned(name):
    files = load_lock().document["evaluation"]["bfcl"]["files"]
    assert len(files["data/BFCL_v4_"+name+".json"]) == 64
    if name not in ("irrelevance","live_irrelevance","live_relevance","format_sensitivity"):
        assert len(files["data/possible_answer/BFCL_v4_"+name+".json"]) == 64


def test_missing_responses_and_format_counts():
    assert eligibility("web_search",[],False) == "unsupported:web_search_backend"
    assert verdict("irrelevance",[])["correct"]
    assert not verdict("live_relevance",[])["correct"]
    assert verdict("irrelevance",[],status="infrastructure")["correct"] is None
    assert verdict("irrelevance",[],status="model_output_invalid")["correct"] is False
    assert verdict("format_sensitivity",[])["status"]=="non_scoring"
    for name in ("simple_java","simple_javascript","parallel_multiple"):
        assert verdict(name,[{}],ast_valid=False)["correct"] is False
