"""Cross-check Transformers' generation mask against independently tokenized serving prefixes."""

from __future__ import annotations

import re
from dataclasses import dataclass

from toolsmith.evaluation.models import canonical_hash
from toolsmith.prompting import render_with_token_spans
from toolsmith.protocols import ToolProtocol

from .rendering import RenderError, TemplateIdentity, digest, render_pair, special_tokens


@dataclass(frozen=True)
class Labels:
    input_ids: list[int]
    labels: list[int]
    assistant_spans: list[tuple[int, int]]
    prompt_sha256: str
    status: str = "ok"

    def evidence(self):
        return {"prompt_sha256": self.prompt_sha256, "ids_sha256": canonical_hash(self.input_ids),
                "labels_sha256": canonical_hash(self.labels), "token_count": len(self.input_ids),
                "mask_count": sum(end - start for start, end in self.assistant_spans)}


def require(condition, field):
    if not condition:
        raise RenderError("mask_mapping_unavailable", field)


def build_labels(tokenizer, identity: TemplateIdentity, messages, tools=()) -> Labels:
    assistants = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if not assistants:
        raise RenderError("masked_empty", "assistant")
    for i in assistants:
        content = messages[i].get("content") or ""
        require(not re.search(r"</?think\b|<\|im_(?:start|end)\|>", content, re.I), "reasoning")
    renderer, prepared, prompt = render_pair(tokenizer, identity, messages, tools)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    # Consecutive tool responses share a Qwen user block. Only take boundaries
    # either side of whole assistant messages, never inside that block.
    boundaries = [(str(n), n) for n in sorted({n for i in assistants for n in (i, i + 1)})]
    proof = render_with_token_spans(renderer, messages, tools, boundaries=boundaries,
                                    encode=encode, protocol=ToolProtocol.QWEN3)
    require(proof.status == "ok", "prefix")
    ids = list(encode(prompt))
    require(proof.text.startswith(prompt) and list(proof.token_ids[:len(ids)]) == ids, "generation_prompt")
    output = tokenizer.apply_chat_template(messages, tools=prepared or None, chat_template=identity.training,
                                           tokenize=True, return_dict=True, return_assistant_tokens_mask=True,
                                           add_generation_prompt=False)
    mask = output.get("assistant_masks")
    require(mask is not None and len(mask) == len(ids) and all(m in (0, 1) for m in mask), "assistant_masks")
    if not any(mask):
        raise RenderError("masked_empty", "assistant_masks")
    require(list(output["input_ids"]) == ids, "input_ids")
    require(list(output.get("attention_mask", [1] * len(ids))) == [1] * len(ids), "padding")
    expected, labels, spans = [0] * len(ids), [-100] * len(ids), []
    newline = list(encode("\n"))
    for i in assistants:
        require(i > 0, "assistant_prefix")
        header = renderer.render(messages[:i], prepared, add_generation_prompt=True)
        prefix = list(encode(header))
        start = len(prefix)
        left, right = proof.span(str(i + 1))
        require(prompt.startswith(header) and ids[:start] == prefix and left < start < right, "assistant_prefix")
        end = right - len(newline)
        require(ids[end:right] == newline and start < end and ids[end - 1] == identity.eos_id
                and identity.eos_id not in ids[start:end - 1] and identity.trl_stop_trained, "stop_token")
        # TRL's stored patch marks the separator too. Verify its exact mask,
        # then exclude only that proven separator from our training labels.
        marked_end = right if identity.patch == "trl_stored" else end
        expected[start:marked_end] = [1] * (marked_end - start)
        labels[start:end] = ids[start:end]
        spans.append((start, end))
    require(list(mask) == expected, "assistant_masks")
    require(len(tokenizer) == identity.vocab_size and special_tokens(tokenizer) == identity.special_tokens_sha256
            and tokenizer.chat_template == identity.source, "vocabulary")
    return Labels(ids, labels, spans, digest(prompt))
