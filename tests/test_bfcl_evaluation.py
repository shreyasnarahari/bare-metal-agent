import pytest

from toolsmith.api import APIError, ChatCompletionRequest, ToolsmithService
from toolsmith.evaluation.bfcl_adapter import (
    constraint_support,
    decoded_calls,
    eligible_ids,
    openai_message_to_bfcl_result,
    result_entry,
)
from toolsmith.evaluation.bfcl_handler import decode_standardized_result
from toolsmith.evaluation.bfcl_runner import BFCLRunner, register_handlers_for_score_dir
from toolsmith.evaluation.models import CaseResult, Mode, RunConfig
from toolsmith.evaluation.policies import (
    DeferredSchemaValidator,
    repair_eligible,
    reuse_grammar_result,
    service_options,
)
from toolsmith.protocols import QWEN3_PROFILE, QWEN35_PROFILE, ToolProtocol

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}


def response(content=None, calls=None):
    message = {"role": "assistant", "content": content}
    if calls is not None:
        message["tool_calls"] = calls
    return {
        "choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }


def test_bfcl_result_and_decoder_match_openai_fc_shape():
    raw = response(
        calls=[{
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }]
    )
    entry = result_entry("simple_python_1", raw, latency=1.5)

    assert entry["id"] == "simple_python_1"
    assert entry["result"] == [{"get_weather": '{"city":"Paris"}'}]
    assert decode_standardized_result(entry["result"]) == [
        {"get_weather": {"city": "Paris"}}
    ]
    assert decoded_calls(raw) == [{"name": "get_weather", "arguments": {"city": "Paris"}}]
    assert entry["input_token_count"] == 10


def test_irrelevance_text_stays_text_and_non_list_decode_fails():
    assert openai_message_to_bfcl_result({"content": "No tool"}) == "No tool"
    with pytest.raises(TypeError):
        decode_standardized_result("No tool")


def test_unsupported_schema_has_pointer_and_is_not_eligible():
    bad = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "pattern": "^Paris$"}},
                "additionalProperties": False,
            },
        },
    }
    support = constraint_support([bad], ToolProtocol.QWEN3)

    assert not support.eligible
    assert support.error["pointer"] == "/properties/city/pattern"
    assert not eligible_ids([
        CaseResult("x", "simple", "m", "grammar", "constraint_unsupported")
    ])


class FakeCompletions:
    def create(self, **kwargs):
        self.kwargs = kwargs
        return type("Response", (), {"model_dump": lambda self: response(
            calls=[{
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
            }]
        )})()


class FakeOpenAI:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": FakeCompletions()})()


def test_score_entries_keep_failed_ids_for_full_runs():
    from toolsmith.evaluation.bfcl_runner import score_entries

    success = CaseResult(
        "simple_python_0", "simple_python", "m", "thinking", "success",
        metadata={"bfcl_result": {"id": "simple_python_0", "result": []}},
    )
    failed = CaseResult(
        "simple_python_1", "simple_python", "m", "thinking", "error",
        error={"code": "backend_error", "message": "timed out"},
    )
    unsupported = CaseResult(
        "simple_python_2", "simple_python", "m", "grammar", "constraint_unsupported",
    )

    full = score_entries([success, failed, unsupported], full=True)
    partial = score_entries([success, failed, unsupported], full=False)

    assert [entry["id"] for entry in full] == [
        "simple_python_0", "simple_python_1", "simple_python_2",
    ]
    assert full[1]["result"] == "[toolsmith generation failed]"
    assert [entry["id"] for entry in partial] == ["simple_python_0", "simple_python_1"]


def test_bfcl_runner_records_case_errors_without_aborting():
    class Broken:
        def create(self, **kwargs):
            raise APIError("schema failed", code="schema_validation_failed")

    client = type("Client", (), {"chat": type("Chat", (), {"completions": Broken()})()})()
    runner = BFCLRunner(
        client,
        RunConfig("run", "bfcl", "Qwen/Qwen3-8B", Mode.GRAMMAR),
        tools_converter=lambda functions: [WEATHER],
    )
    entry = {"id": "simple_python_1", "question": [[{"role": "user", "content": "Paris?"}]], "function": []}

    result = runner.execute(entry)

    assert result.status == "error"
    assert result.error["code"] == "schema_validation_failed"
    assert result.case_id == "simple_python_1"


def test_bfcl_runner_writes_standard_result_metadata():
    runner = BFCLRunner(
        FakeOpenAI(),
        RunConfig("run", "bfcl", "Qwen/Qwen3-8B", Mode.GRAMMAR),
        tools_converter=lambda functions: [WEATHER],
    )
    entry = {"id": "simple_python_1", "question": [[{"role": "user", "content": "Paris?"}]], "function": []}

    result = runner.execute(entry)

    assert result.status == "success"
    assert result.metadata["bfcl_result"]["result"][0]["get_weather"]
    assert result.grammar_sha256


def test_prompt_policy_defers_schema_without_compiling_pattern():
    class Client:
        def complete(self, prompt, **settings):
            self.settings = settings
            return {"content": "Done"}

    class Renderer:
        def render(self, messages, tools=(), *, enable_thinking=None):
            return "prompt"

    client = Client()
    service = ToolsmithService(client, Renderer(), **service_options(Mode.PROMPT, defer_bfcl_schema=True))
    request = ChatCompletionRequest(
        messages=[{"role": "user", "content": "Hi"}],
        tools=[{
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "string", "pattern": "^x$"}},
                    "additionalProperties": False,
                },
            },
        }],
        chat_template_kwargs={"enable_thinking": False},
    )

    assert service.chat(request)["choices"][0]["message"]["content"] == "Done"
    assert "grammar" not in client.settings
    assert isinstance(DeferredSchemaValidator, type)


def test_score_dir_directories_are_registered_before_bfcl_reloads_them(tmp_path, monkeypatch):
    # A previous kernel left thinking scores on disk. Scoring prompt must still
    # register that directory, because BFCL's leaderboard walk looks it up.
    score_dir = tmp_path / "bfcl-score"
    (score_dir / "toolsmith-qwen3-thinking").mkdir(parents=True)
    (score_dir / "toolsmith_qwen35_prompt").mkdir()
    (score_dir / "data_overall.csv").write_text("not a model\n")
    registered = []
    monkeypatch.setattr(
        "toolsmith.evaluation.bfcl_handler.register_handler",
        lambda registry_name, *, model_name: registered.append((registry_name, model_name)),
    )

    register_handlers_for_score_dir(
        str(score_dir),
        current_registry="toolsmith-qwen3-prompt",
        current_model=QWEN3_PROFILE.model,
    )

    assert ("toolsmith-qwen3-prompt", QWEN3_PROFILE.model) in registered
    assert ("toolsmith-qwen3-thinking", QWEN3_PROFILE.model) in registered
    # Underscores are what BFCL turns back into slashes for the lookup.
    assert ("toolsmith/qwen35/prompt", QWEN35_PROFILE.model) in registered
    assert all(name != "data_overall.csv" for name, _ in registered)


def test_repair_reuse_never_retries_backend_or_truncation():
    base = dict(case_id="x", category="simple", model="m", mode="grammar", status="error")
    assert not repair_eligible(CaseResult(**base, error={"code": "backend_error"}))
    assert not repair_eligible(CaseResult(**base, error={"code": "completion_truncated"}))
    assert repair_eligible(CaseResult(**base, error={"code": "invalid_tool_call"}))
    assert reuse_grammar_result(
        CaseResult(
            **{**base, "status": "success"},
            parse_valid=True,
            schema_valid=True,
            semantic_valid=True,
        )
    )
    missed = CaseResult(
        **{**base, "status": "success"},
        parse_valid=True,
        schema_valid=True,
        semantic_valid=False,
    )
    assert not reuse_grammar_result(missed)
    assert repair_eligible(missed)
