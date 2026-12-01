import json

import pytest
from fastapi.testclient import TestClient
from openai.types.chat import ChatCompletion

from toolsmith.api import APIError, ChatCompletionRequest, ToolsmithService, create_app
from toolsmith.backends import CompletionTruncatedError
from toolsmith.parsing import Qwen3ToolCallParser
from toolsmith.recording import JsonlRecorder
from toolsmith.repair import RepairPolicy


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


class FakeRenderer:
    def __init__(self):
        self.calls = []

    def render(self, messages, tools=(), *, enable_thinking=None):
        self.calls.append((messages, tools, enable_thinking))
        return "rendered prompt"


class FakeClient:
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, prompt, **settings):
        self.calls.append((prompt, settings))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def make_service(*responses, recorder=None):
    client = FakeClient(*responses)
    renderer = FakeRenderer()
    parser = Qwen3ToolCallParser(lambda: "call_test")
    service = ToolsmithService(
        client,
        renderer,
        parser=parser,
        recorder=recorder,
        repair_policy=RepairPolicy(max_repairs=0),
    )
    return service, client, renderer


def request(**overrides):
    values = {
        "messages": [{"role": "user", "content": "Weather in Paris?"}],
        "tools": [WEATHER_TOOL],
        "max_tokens": 128,
        "temperature": 0.0,
        "seed": 7,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    values.update(overrides)
    return ChatCompletionRequest(**values)


def test_text_response_matches_openai_sdk_model():
    service, client, renderer = make_service(
        {"content": "It is sunny.", "timings": {"prompt_n": 20, "predicted_n": 4}}
    )

    response = service.chat(request(tools=[]))
    parsed = ChatCompletion.model_validate(response)

    assert parsed.choices[0].message.content == "It is sunny."
    assert parsed.choices[0].finish_reason == "stop"
    assert parsed.usage.total_tokens == 24
    assert client.calls[0] == (
        "rendered prompt",
        {"max_tokens": 128, "temperature": 0.0, "seed": 7},
    )
    assert renderer.calls[0][1] == []


def test_tool_call_and_tool_result_round_trip():
    service, client, renderer = make_service(
        {
            "content": '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
            "tokens_evaluated": 30,
            "tokens_predicted": 12,
        },
        {"content": "Paris is 22 degrees and sunny."},
    )

    first = service.chat(
        request(chat_template_kwargs={"enable_thinking": False})
    )
    assistant = first["choices"][0]["message"]
    assert first["choices"][0]["finish_reason"] == "tool_calls"
    assert assistant["tool_calls"] == [
        {
            "id": "call_test",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]
    assert renderer.calls[0][1] == [WEATHER_TOOL]
    assert renderer.calls[0][2] is False

    messages = [
        {"role": "user", "content": "Weather in Paris?"},
        assistant,
        {
            "role": "tool",
            "tool_call_id": "call_test",
            "content": json.dumps({"temperature": 22, "condition": "sunny"}),
        },
    ]
    second = service.chat(request(messages=messages))

    assert second["choices"][0]["message"]["content"] == "Paris is 22 degrees and sunny."
    assert renderer.calls[1][0] == messages
    assert len(client.calls) == 2


def test_duplicate_tools_unanswered_calls_and_blank_text_fail():
    duplicate, client, _ = make_service({"content": "unused"})
    with pytest.raises(APIError, match="Duplicate tool name"):
        duplicate.chat(request(tools=[WEATHER_TOOL, WEATHER_TOOL]))
    assert client.calls == []

    unanswered, _, _ = make_service({"content": "unused"})
    with pytest.raises(APIError, match="tool call had a result"):
        unanswered.chat(request(messages=[
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
                }],
            },
            {"role": "user", "content": "And now?"},
        ]))

    blank, _, _ = make_service({"content": " \n\t"})
    with pytest.raises(APIError) as caught:
        blank.chat(request(tool_choice="none"))
    assert caught.value.code == "empty_model_response"


def test_recorder_saves_raw_and_openai_responses(tmp_path):
    path = tmp_path / "records" / "gate.jsonl"
    recorder = JsonlRecorder(path, secrets=["secret-key"])
    service, _, _ = make_service({"content": "Done"}, recorder=recorder)

    service.chat(request(tools=[]))

    record = json.loads(path.read_text())
    assert record["event"] == "chat_completion"
    assert record["raw_prompt"] == "rendered prompt"
    assert record["raw_response"] == {"content": "Done"}
    assert record["response"]["choices"][0]["message"]["content"] == "Done"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"stream_options": {"include_usage": True}}, "stream_options"),
        ({"tool_choice": "sometimes"}, "tool_choice"),
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"chat_template_kwargs": {"unknown": True}}, "Unsupported"),
    ],
)
def test_unsupported_options_fail_loudly(overrides, message):
    service, _, _ = make_service({"content": "unused"})

    with pytest.raises(APIError, match=message):
        service.chat(request(**overrides))


def test_truncation_is_an_explicit_api_error():
    service, _, _ = make_service(CompletionTruncatedError({"content": "partial"}))

    with pytest.raises(APIError) as caught:
        service.chat(request())

    assert caught.value.code == "completion_truncated"


def test_fastapi_route_and_openai_error_shape():
    service, _, _ = make_service({"content": "Done"})
    client = TestClient(create_app(service))

    valid = client.post(
        "/v1/chat/completions",
        json={"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "Hi"}]},
    )
    invalid = client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "Hi"}], "tool_choice": "required"},
    )
    missing_messages = client.post("/v1/chat/completions", json={})

    assert valid.status_code == 200
    assert valid.json()["object"] == "chat.completion"
    assert invalid.status_code == 400
    assert invalid.json()["error"]["type"] == "invalid_request_error"
    assert missing_messages.status_code == 400
    assert missing_messages.json()["error"]["code"] == "invalid_request"


@pytest.mark.parametrize(
    ("choice", "content", "root", "finish_reason"),
    [
        ("auto", "No tool needed", "root ::= plain-text | tool-calls", "stop"),
        ("none", "No tool needed", "root ::= plain-text", "stop"),
        (
            "required",
            '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
            "root ::= tool-calls",
            "tool_calls",
        ),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>',
            "root ::= tool-",
            "tool_calls",
        ),
    ],
)
def test_tool_choice_modes_send_expected_grammar(choice, content, root, finish_reason):
    service, client, _ = make_service({"content": content})

    result = service.chat(request(tool_choice=choice))

    settings = client.calls[0][1]
    assert settings["grammar"].startswith(root)
    assert settings["max_tokens"] == 128
    assert result["choices"][0]["finish_reason"] == finish_reason


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (
            '<tool_call>{"name":"get_weather","arguments":{"city":3}}</tool_call>',
            "schema_validation_failed",
        ),
        (
            '<tool_call>{"name":"unknown","arguments":{}}</tool_call>',
            "unknown_tool",
        ),
        ("No call", "tool_choice_violation"),
    ],
)
def test_required_output_validation_failures_are_server_errors(content, code):
    service, _, _ = make_service({"content": content})

    with pytest.raises(APIError) as caught:
        service.chat(request(tool_choice="required"))

    assert caught.value.code == code
    assert caught.value.status_code == 500


def test_unknown_tool_is_rejected_in_auto_mode():
    service, _, _ = make_service(
        {"content": '<tool_call>{"name":"unknown","arguments":{}}</tool_call>'}
    )

    with pytest.raises(APIError) as caught:
        service.chat(request())

    assert caught.value.code == "unknown_tool"


@pytest.mark.parametrize(
    "content",
    [
        '<tool_call>{"name":"unknown","arguments":{}}</tool_call>',
        '<tool_call>{"name":"get_weather","arguments":{"city":3}}</tool_call>',
        " \n\t",
    ],
)
def test_model_output_errors_keep_raw_output_out_of_the_http_body(content):
    service, _, _ = make_service({"content": content})

    with pytest.raises(APIError) as caught:
        service.chat(request())

    assert caught.value.raw_output == content
    assert "raw_output" not in json.dumps(caught.value.body())


def test_request_and_truncation_errors_have_no_raw_output():
    truncated, _, _ = make_service(CompletionTruncatedError({"content": "partial"}))
    with pytest.raises(APIError) as caught:
        truncated.chat(request())
    assert caught.value.raw_output is None

    invalid, _, _ = make_service({"content": "unused"})
    with pytest.raises(APIError) as caught:
        invalid.chat(request(tool_choice="sometimes"))
    assert caught.value.raw_output is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"chat_template_kwargs": {}},
        {"chat_template_kwargs": {"enable_thinking": True}},
    ],
)
def test_tool_grammars_require_thinking_to_be_disabled(overrides):
    service, client, renderer = make_service({"content": "unused"})

    with pytest.raises(APIError) as caught:
        service.chat(request(**overrides))

    assert caught.value.code == "thinking_with_grammar_unsupported"
    assert client.calls == []
    assert renderer.calls == []


def test_invalid_named_choice_and_unsupported_schema_fail_before_generation():
    service, client, _ = make_service({"content": "unused"})

    with pytest.raises(APIError) as caught:
        service.chat(request(tool_choice={"type": "function", "function": {"name": "missing"}}))
    assert caught.value.code == "invalid_tool_choice"

    unsupported = json.loads(json.dumps(WEATHER_TOOL))
    unsupported["function"]["parameters"]["properties"]["city"]["pattern"] = "^Paris$"
    with pytest.raises(APIError) as caught:
        service.chat(request(tools=[unsupported]))
    assert caught.value.code == "unsupported_schema"
    assert "/properties/city/pattern" in str(caught.value)
    assert client.calls == []


def test_required_without_tools_fails_before_generation():
    service, client, _ = make_service({"content": "unused"})

    with pytest.raises(APIError) as caught:
        service.chat(request(tools=[], tool_choice="required"))

    assert caught.value.code == "invalid_tool_choice"
    assert client.calls == []


def test_recorder_saves_grammar_and_validation_metadata(tmp_path):
    recorder = JsonlRecorder(tmp_path / "grammar.jsonl")
    service, client, _ = make_service(
        {
            "content": '<tool_call>{"name":"get_weather","arguments":{"city":"Paris"}}</tool_call>'
        },
        recorder=recorder,
    )

    service.chat(request(tool_choice="required"))

    record = json.loads((tmp_path / "grammar.jsonl").read_text())
    assert record["grammar_sha256"]
    assert record["grammar"] == client.calls[0][1]["grammar"]
    assert record["grammar_mode"] == "required"
    assert record["tool_choice"] == {"mode": "required"}
    assert record["validation"] == "passed"
    assert record["outcome"] == "success"


class FakeStreamingBackend:
    def __init__(self, events):
        self.events = events
        self.calls = []

    def stream_complete(self, prompt, **settings):
        self.calls.append(settings)
        return iter([dict(event) for event in self.events])


def _streaming_service(recorder=None):
    from toolsmith.parsing import Qwen3IncrementalParser

    backend = FakeStreamingBackend([
        {"content": "Hello ", "stop": False},
        {"content": "world", "stop": False},
        {"content": "", "stop": True, "timings": {"prompt_n": 3, "predicted_n": 2}},
    ])
    service = ToolsmithService(backend, FakeRenderer(), recorder=recorder,
                               parser_factory=lambda thinking: Qwen3IncrementalParser(lambda: "call_test", expect_thinking=thinking))
    return service, backend


def _stable(lines):
    chunks = []
    for line in lines:
        payload = line[len("data: "):].strip()
        if payload == "[DONE]":
            chunks.append(payload)
            continue
        chunk = json.loads(payload)
        chunk.pop("id", None)
        chunk.pop("created", None)
        chunks.append(chunk)
    return chunks


def test_chat_stream_id_slot_is_optional_and_the_default_path_is_unchanged(tmp_path):
    stream_request = request(tools=[], stream=True, stream_options={"include_usage": True})
    legacy, legacy_backend = _streaming_service(JsonlRecorder(tmp_path / "legacy.jsonl"))
    explicit_none, none_backend = _streaming_service(JsonlRecorder(tmp_path / "none.jsonl"))
    pinned, pinned_backend = _streaming_service(JsonlRecorder(tmp_path / "pinned.jsonl"))

    legacy_lines = list(legacy.chat_stream(stream_request))
    none_lines = list(explicit_none.chat_stream(stream_request, id_slot=None))
    pinned_lines = list(pinned.chat_stream(stream_request, id_slot=3))

    assert legacy_backend.calls == [{"max_tokens": 128, "temperature": 0.0, "seed": 7}]  # no id_slot key at all
    assert none_backend.calls == legacy_backend.calls
    assert pinned_backend.calls == [{**legacy_backend.calls[0], "id_slot": 3}]
    assert _stable(legacy_lines) == _stable(none_lines) == _stable(pinned_lines)
    assert _stable(legacy_lines)[-1] == "[DONE]"

    def recorded(path):
        record = json.loads(path.read_text().splitlines()[0])
        record.pop("recorded_at")
        return record

    assert recorded(tmp_path / "legacy.jsonl") == recorded(tmp_path / "none.jsonl") == recorded(tmp_path / "pinned.jsonl")


def test_chat_keeps_pinning_every_attempt_to_one_slot():
    service, client, _ = make_service({"content": "It is sunny."})
    service.chat(request(tools=[]), id_slot=1)
    assert client.calls[0][1]["id_slot"] == 1
