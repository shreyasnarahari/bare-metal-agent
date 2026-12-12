"""The student serving template and the separately identified training template."""

from __future__ import annotations

import hashlib
import sys
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.prompting import ChatPromptRenderer, request_tools

from .profiles import load_lock, verify_template

TRL_COMMIT = "39c749ed9ce139c594b4e8540fecd0b3cbcf19c9"
TRANSFORMERS_COMMIT = "a906d3c4b65095f2308b6a6a193e934d03b8eb5d"
TRL_UTILS = "7c8dfa565ef9780a46c55374cf9a0098458ab38431797604bce8dc6f58b1369d"
STORED_PATCH = "48e17aa3caf5bf20075b6e7366864ee943e00b6f0752aadfe8b670c2ab0291a5"
FALLBACK = "qwen3_instruct_2507_assistant_v1"
STOP = "<|im_end|>"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class RenderError(ValueError):
    def __init__(self, code: str, field: str):
        self.code, self.field = code, field
        super().__init__(f"{code} ({field})")


@dataclass(frozen=True)
class TemplateIdentity:
    source: str
    training: str
    patch: str
    tokenizer_sha256: str
    special_tokens_sha256: str
    vocab_size: int
    eos_id: int
    trl_stop_trained: bool
    eos_supplement: int | None
    live: bool
    render_parity_sha256: str = ""

    @property
    def source_template_sha256(self):
        return digest(self.source)

    @property
    def training_template_sha256(self):
        return digest(self.training)

    def record(self):
        result = asdict(self)
        for name in ("source", "training"):
            result[name + "_template_sha256"] = digest(result.pop(name))
        return dict(result, trl_commit=TRL_COMMIT if self.live else None,
                    transformers_commit=TRANSFORMERS_COMMIT if self.live else None)


def fallback_template(source: str) -> str:
    """Split only the Qwen assistant header and terminator expressions."""
    head = r"{{- '<|im_start|>' + message.role + '\n' + content }}"
    tail = r"{{- '<|im_end|>\n' }}"
    assistant, boundary, tools = source.partition('{%- elif message.role == "tool" %}')
    if assistant.count(head) != 1 or assistant.count(tail) != 1 or assistant.index(head) >= assistant.index(tail):
        raise RenderError("mask_mapping_unavailable", "template")
    return assistant.replace(head, r"{{- '<|im_start|>' + message.role + '\n' }}{% generation %}{{ content }}").replace(
        tail, r"{{- '<|im_end|>' }}{% endgeneration %}{{ '\n' }}") + boundary + tools


def special_tokens(tokenizer):
    return canonical_hash([tokenizer.special_tokens_map, tokenizer.get_added_vocab(), tokenizer.eos_token_id])


def load_student(directory: Path):
    """Load only the locked local files. Never fetch anything from a worker or during replay."""
    pin = load_lock().source("base4b")
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        path = directory / name
        expected = pin["files"][name]
        if path.stat().st_size != expected["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
            raise RenderError("template_mismatch", name)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    # A snapshot may also contain sidecars overriding the locked added vocabulary.
    import json
    config = json.loads((directory / "tokenizer_config.json").read_text(encoding="utf-8"))
    added = {item["content"]: int(key) for key, item in config["added_tokens_decoder"].items()}
    if tokenizer.get_added_vocab() != added or len(tokenizer) != max(added.values()) + 1:
        raise RenderError("template_mismatch", "vocabulary")
    return tokenizer


def build_training_template(tokenizer, *, helpers=None) -> TemplateIdentity:
    """Injected helpers always produce CPU-only evidence."""
    live = helpers is None
    source = tokenizer.chat_template
    size, specials = len(tokenizer), special_tokens(tokenizer)
    if live:
        pin = load_lock()
        verify_template("base4b", source, pin)
        if sys.version_info[:2] != (3, 12) or version("trl") != "1.19.0" or version("transformers") != "5.18.0":
            raise RenderError("mask_mapping_unavailable", "training_environment")
        from trl import chat_template_utils as helpers

        if hashlib.sha256(Path(helpers.__file__).read_bytes()).hexdigest() != TRL_UTILS:
            raise RenderError("mask_mapping_unavailable", "trl.chat_template_utils")
        tokenizer_sha = pin.source_pin("base4b")["tokenizer_sha256"]
    else:
        tokenizer_sha = digest("cpu_fixture")
    try:
        patch = helpers.get_training_chat_template(tokenizer, require_prefix_preservation=False)
    except ValueError as exc:
        if "patching is not supported for this template" not in str(exc):
            raise RenderError("mask_mapping_unavailable", "trl") from None
        patch = None
    if live and patch is not None and digest(patch) != STORED_PATCH:
        raise RenderError("template_mismatch", "trl.patch")
    training = fallback_template(source) if patch is None else patch
    if not helpers.is_chat_template_stop_token_trained(tokenizer, chat_template=training):
        raise RenderError("mask_mapping_unavailable", "stop_token")
    eos = tokenizer.eos_token_id
    if tokenizer.encode(STOP, add_special_tokens=False) != [eos]:
        raise RenderError("mask_mapping_unavailable", "eos_token_id")
    supplement = helpers.get_chat_template_end_of_turn_token_id(tokenizer, chat_template=training)
    identity = TemplateIdentity(source, training, FALLBACK if patch is None else "trl_stored", tokenizer_sha,
                                specials, size, eos, True, supplement, live)
    from .masks import build_labels
    from .visualize import public_cases

    evidence = []
    for case in public_cases():
        labels = build_labels(tokenizer, identity, case["messages"], case["tools"])
        evidence.append(labels.evidence())
    return replace(identity, render_parity_sha256=canonical_hash(evidence))


def render_pair(tokenizer: Any, identity: TemplateIdentity, messages, tools):
    if tokenizer.chat_template != identity.source:
        raise RenderError("template_mismatch", "source")
    prepared = request_tools(tools)
    renderer = ChatPromptRenderer(tokenizer)
    prompt = renderer.render(messages, prepared, add_generation_prompt=False)
    training = tokenizer.apply_chat_template(messages, tools=prepared or None, chat_template=identity.training,
                                             tokenize=False, add_generation_prompt=False)
    if prompt != training:
        raise RenderError("template_mismatch", "prompt")
    return renderer, prepared, prompt
