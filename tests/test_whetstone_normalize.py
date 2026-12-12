import json

import pytest

from steadyhand.journal import read_journal
from whetstone.eval.harvest_gate import GOLDEN
from whetstone.normalize import Rejected, assistant, placeholder, project, screen
from whetstone.visualize import public_cases


def test_placeholders_are_stable_and_preserve_task_values():
    text = "/home/test/out.txt PID=452 hostname=internal 2030-10-10T08:55:55Z ord_1001 120 INR 2030-10-10"
    result = placeholder(text)
    assert result == placeholder(text)
    assert all(piece not in result for piece in ("/home", "452 ", "internal", "T08:55"))
    assert result.endswith("ord_1001 120 INR 2030-10-10")
    assert placeholder("/home/test/out.txt") in result
    assert "Users" not in placeholder(r"C:\Users\test\output")


@pytest.mark.parametrize("secret", ["hf_" + "a"*34, "Authorization: Bearer private", "api_key=sensitive",
                                    '{"password":"secret"}', "<think>hidden</think>", "environment: private"])
def test_quarantine_never_reports_payload(secret):
    with pytest.raises(Rejected) as caught:
        screen(secret)
    assert caught.value.code == "secret_like_content"
    assert secret not in json.dumps(caught.value.record("ep_1"))


def test_native_arguments_are_strict_and_only_visible_fields_survive():
    case = public_cases()[1]
    message = case["messages"][1]
    event = dict(seq=1, assistant_message=message, kind="tool_calls", error_code=None, repair_attempts=0,
                 raw_output="never copy", tool_choice="auto")
    message["reasoning_content"] = "hidden"
    function = message["tool_calls"][0]["function"]
    function["arguments"] = '{ "id" : "A" }'
    result = assistant(event, case["tools"])
    assert result["tool_calls"][0]["function"]["arguments"] == '{"id":"A"}'
    assert "hidden" not in str(result) and "never copy" not in str(result)
    for bad in ('{"id":"A","id":"B"}', '{"id":NaN}', '{"id":42}', '[]', '{}'):
        function["arguments"] = bad
        with pytest.raises(Rejected, match="tool_schema_invalid"):
            assistant(event, case["tools"])


@pytest.mark.parametrize("key,value", [("step", 2), ("tool_call_id", "other"), ("tool", "other"),
                                       ("arguments_sha256", "0"*64), ("seq", 40)])
def test_chain_requires_exact_call_order_and_links(key, value):
    from steadyhand import build_registry
    events = read_journal(GOLDEN)
    events[3][key] = value
    with pytest.raises(Rejected, match="broken_message_chain"):
        project(events, build_registry().schemas(), {"call_status": events[3]["content"]})
