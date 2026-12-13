from whetstone.eval.when2call import score, judge, metrics, convert_tools


def test_ordered_likelihoods_and_hallucinations():
    doc = dict(answers=dict(tool_call="",direct="",cannot_answer="",request_for_info=""),
               correct_answer="cannot_answer",tools=[])
    assert score(doc,None)["status"]=="unsupported:logprobs"
    a,b=score(doc,[0,-1,-2,-3]),score(doc,[-1,-2,0,-3])
    assert b["target_index"]==2
    summary=metrics([a,b])
    assert summary["accuracy"]==summary["hallucination_rate"]==0.5
    assert summary["macro_f1"]==1/3


def test_closed_judge_and_conversion():
    assert judge('{"classification":"direct_answer"}',"direct")["correct"]
    for reply in ("", "direct", "{}", '{"classification":"other"}'):
        assert judge(reply,"direct")["status"]=="judge_invalid"
    assert judge('{"classification":"direct"}',"direct",truncated=True)["correct"] is None
    assert convert_tools(['{"name":"x.y","parameters":{"properties":{"a":{"type":"integer"}}}}'])[0]["function"]["name"]=="x_y"
