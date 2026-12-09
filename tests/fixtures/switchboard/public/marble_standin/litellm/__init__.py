"""Stand-in of the LiteLLM surface MARBLE uses. ``completion`` refuses: the driver must replace it."""

from litellm.types.utils import Message


def completion(**kwargs):
    raise RuntimeError(f"hosted LiteLLM completion reached for model {kwargs.get('model')!r}")


class _Choice:
    def __init__(self, value):
        self.index = value.get("index", 0)
        self.finish_reason = value.get("finish_reason")
        self.message = Message(**value["message"])


class ModelResponse:
    def __init__(self, **value):
        self.id, self.model = value.get("id"), value.get("model")
        self.choices = [_Choice(choice) for choice in value.get("choices", [])]
        self.usage = dict(value.get("usage") or {})


def token_counter(model=None, messages=None):
    return sum(len(str(m.get("content") or "")) // 4 for m in messages or [])
