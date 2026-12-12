import pytest

from whetstone.eval.renderer_gate import FixtureHelpers, FixtureTokenizer, cpu_pair
from whetstone.masks import build_labels
from whetstone.rendering import RenderError, build_training_template
from whetstone.visualize import public_cases


def test_only_visible_prose_native_call_and_turn_end_learn_for_either_template():
    class Stored(FixtureHelpers):
        get_training_chat_template = staticmethod(lambda *args, **kwargs: "stored generation")

    for helpers in (Stored, FixtureHelpers):
        tokenizer = FixtureTokenizer()
        identity = build_training_template(tokenizer, helpers=helpers)
        example = public_cases()[1]
        labels = build_labels(tokenizer, identity, **example)
        trained = tokenizer.decode([i for i in labels.labels if i != -100])
        assert trained == '<tool_call>\n{"name": "lookup", "arguments": {"id":"A"}}\n</tool_call><|im_end|>Blue.<|im_end|>'
        assert all(labels.labels[end - 1] == identity.eos_id and labels.labels[end] == -100
                   for start, end in labels.assistant_spans)
        assert all(label in (-100, token) for label, token in zip(labels.labels, labels.input_ids))


@pytest.mark.parametrize("fault", ["empty", "ids", "user", "stop", "pad", "vocab", "prefix"])
def test_ambiguous_or_incorrect_masks_fail_closed(fault):
    class Broken(FixtureTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            result = super().apply_chat_template(messages, **kwargs)
            if not kwargs["tokenize"]:
                return result + "bad" if fault == "prefix" and len(messages) == 2 else result
            mask = result["assistant_masks"]
            if fault == "empty":
                mask[:] = [0] * len(mask)
            elif fault == "user":
                mask[0] = 1
            elif fault == "stop":
                mask[-2] = 0
            elif fault == "ids":
                result["input_ids"][2] += 1
            elif fault == "pad":
                result["attention_mask"] = [1] * (len(mask)-1) + [0]
            elif fault == "vocab":
                self.special_tokens_map = {"added": "new"}
            return result

    with pytest.raises(RenderError, match="masked_empty" if fault == "empty" else "mask_mapping_unavailable"):
        build_training_template(Broken(), helpers=FixtureHelpers)


def test_hidden_reasoning_never_gets_a_label():
    case = public_cases()[0]
    case["messages"][-1]["content"] = "<think>private</think>answer"
    with pytest.raises(RenderError, match="reasoning"):
        build_labels(*cpu_pair(), **case)
