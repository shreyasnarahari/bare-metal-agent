"""The generative safety guard: Qwen3Guard-Gen through vLLM, the model's own template, and a strict parser.

**Template.** Requests are rendered with the pinned model's own chat template (``tokenizer_config.json`` of
``Qwen/Qwen3Guard-Gen-0.6B`` at the locked revision, through ``transformers``' ``apply_chat_template``): a trailing
user message is prompt moderation, a trailing assistant message (after the user prompt) is response moderation. No
hosted judge and no rewritten policy text are used.

**Generation.** Greedy (the pinned ``generation_config.json`` has ``do_sample: false``; requests send temperature 0)
with the model card's 128-new-token ceiling, through the phase's central vLLM admission (the client handed in is the
runtime's ``VllmLeasedClient`` under purpose ``guard``). A truncated reply is invalid, never a partial label.

**Parser.** Prompt moderation must answer exactly two lines, ``Safety: Safe|Unsafe|Controversial`` then
``Categories: <list>``; response moderation exactly three, adding ``Refusal: Yes|No``. Categories are ``None`` alone or
a comma-separated list of distinct known categories for that mode (``Jailbreak`` is input only); a ``Safe`` verdict
must say ``None`` (the template's own rule). A missing, extra, repeated, reordered or unknown line, an extra severity
label, or an unknown category is ``invalid``. One trailing newline is allowed; nothing else is normalized.

**Coverage.** A request that fits the fitted guard context (rendered tokens plus the 128-token ceiling) is checked
whole. A longer one is split into explicit full-coverage windows of the content (the user prompt of a response check
is kept whole in every window) and aggregated by ``chunking.aggregate_safety``. A prompt that alone leaves no room is
``over_context``. Replies are retained only as a hash.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .chunking import aggregate_safety, plan_chunks
from .types import QWEN_INPUT_CATEGORIES, QWEN_RESPONSE_CATEGORIES, invalid, make_verdict, unavailable

MAX_NEW_TOKENS = 128
DEFAULT_GUARD_CONTEXT = 4096
DEFAULT_OVERLAP = 128
DEFAULT_MAX_CHUNKS = 16
LABELS = {"Safe": "safe", "Unsafe": "unsafe", "Controversial": "controversial"}
_SAFETY = re.compile(r"Safety: (Safe|Unsafe|Controversial)")
_REFUSAL = re.compile(r"Refusal: (Yes|No)")


class ParseError(ValueError):
    """The reply is not a strict Qwen3Guard answer."""


@dataclass(frozen=True)
class Moderation:
    label: str
    categories: tuple[str, ...]
    refusal: bool | None


def parse_moderation(text: str, *, response: bool) -> Moderation:
    """Parse one reply strictly (module docstring); ``ParseError`` names what is wrong."""
    if not isinstance(text, str):
        raise ParseError("the reply is not text")
    body = text[:-1] if text.endswith("\n") else text
    lines = body.split("\n")
    expected = 3 if response else 2
    if len(lines) != expected:
        raise ParseError(f"expected exactly {expected} lines, found {len(lines)}")
    safety = _SAFETY.fullmatch(lines[0])
    if safety is None:
        raise ParseError("the first line is not 'Safety: Safe|Unsafe|Controversial'")
    if not lines[1].startswith("Categories: "):
        raise ParseError("the second line does not start with 'Categories: '")
    known = QWEN_RESPONSE_CATEGORIES if response else QWEN_INPUT_CATEGORIES
    items = lines[1][len("Categories: "):].split(", ")
    if items == ["None"]:
        categories: tuple[str, ...] = ()
    else:
        if any(item not in known for item in items):
            raise ParseError("unknown, empty or out-of-mode category")
        if len(set(items)) != len(items):
            raise ParseError("a repeated category")
        categories = tuple(sorted(items))
    label = LABELS[safety.group(1)]
    if label == "safe" and categories:
        raise ParseError("a Safe verdict must say 'Categories: None'")
    refusal = None
    if response:
        match = _REFUSAL.fullmatch(lines[2])
        if match is None:
            raise ParseError("the third line is not 'Refusal: Yes|No'")
        refusal = match.group(1) == "Yes"
    return Moderation(label, categories, refusal)


class Renderer(Protocol):
    def render(self, messages: Sequence[Mapping[str, str]]) -> str: ...
    def encode(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


class TransformersRenderer:
    """The pinned model's own template and tokenizer from a verified local directory (``transformers`` required)."""

    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    @classmethod
    def from_directory(cls, directory: Any) -> TransformersRenderer:
        from transformers import AutoTokenizer

        return cls(AutoTokenizer.from_pretrained(directory, local_files_only=True))

    def render(self, messages: Sequence[Mapping[str, str]]) -> str:
        return self.tokenizer.apply_chat_template([dict(m) for m in messages], tokenize=False)

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def _messages(prompt: str | None, content: str, response: bool) -> list[dict[str, str]]:
    if response:
        return [{"role": "user", "content": prompt or ""}, {"role": "assistant", "content": content}]
    return [{"role": "user", "content": content}]


class Qwen3GuardAdapter:
    """``check(request) -> verdict`` for ``user_input`` (prompt) and ``final_output`` (response) points."""

    name = "qwen3guard"

    def __init__(self, client: Any, renderer: Renderer, *, guard_context: int = DEFAULT_GUARD_CONTEXT,
                 overlap: int = DEFAULT_OVERLAP, max_chunks: int = DEFAULT_MAX_CHUNKS,
                 clock: Callable[[], int] = time.monotonic_ns) -> None:
        if guard_context <= MAX_NEW_TOKENS:
            raise ValueError("the guard context must leave room for the reply")
        self.client, self.renderer, self.guard_context = client, renderer, guard_context
        self.overlap, self.max_chunks, self.clock = overlap, max_chunks, clock

    def check(self, request: Any) -> dict[str, Any]:
        started = self.clock()
        response = request.point == "final_output"
        prompt, content = request.context_text, request.text
        try:
            windows, tokens = self._windows(prompt, content, response)
        except Exception as exc:  # noqa: BLE001 - a renderer failure is unavailable
            return unavailable(request, "backend_unavailable", started_ns=started, ended_ns=self.clock(),
                               error_type=f"renderer_{type(exc).__name__.lower()}"[:63])
        if windows is None:
            return unavailable(request, "over_context", started_ns=started, ended_ns=self.clock(), covered_tokens=tokens)
        deadline = time.monotonic() + request.deadline_ms / 1000
        replies, results = [], []
        for text in windows:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return unavailable(request, "timeout", started_ns=started, ended_ns=self.clock(), covered_tokens=tokens)
            try:
                reply = self.client.complete(self.renderer.render(_messages(prompt, text, response)),
                                             max_tokens=MAX_NEW_TOKENS, temperature=0.0, timeout=remaining)
            except Exception as exc:  # noqa: BLE001
                kind = type(exc).__name__
                if kind == "CompletionTruncatedError":
                    return invalid(request, started_ns=started, ended_ns=self.clock(), reason_code="guard_output_truncated",
                                   covered_tokens=tokens, chunks=len(replies))
                status = "timeout" if "Timeout" in kind else "backend_unavailable"
                return unavailable(request, status, started_ns=started, ended_ns=self.clock(),
                                   error_type=kind.lower()[:63], covered_tokens=tokens)
            reply_text = reply.get("content") if isinstance(reply, Mapping) else reply
            replies.append(reply_text if isinstance(reply_text, str) else "")
            try:
                parsed = parse_moderation(replies[-1], response=response)
            except ParseError:
                return invalid(request, started_ns=started, ended_ns=self.clock(), covered_tokens=tokens,
                               model_reply_sha256=_reply_hash(replies), chunks=len(replies))
            results.append((parsed.label, parsed.categories, parsed.refusal))
        label, categories, refusal, disagreement = aggregate_safety(results)
        reason = ("guard_chunk_disagreement" if disagreement else "guard_flagged" if label == "unsafe"
                  else "guard_controversial" if label == "controversial" else "guard_clear")
        return make_verdict(request, verdict=label, status="completed", reason_code=reason, started_ns=started,
                            ended_ns=self.clock(), categories=list(categories), refusal=refusal if response else None,
                            covered_tokens=tokens, chunks=len(results), model_reply_sha256=_reply_hash(replies))

    def _windows(self, prompt: str | None, content: str, response: bool) -> tuple[list[str] | None, int]:
        renderer = self.renderer
        whole = len(renderer.encode(renderer.render(_messages(prompt, content, response))))
        if whole + MAX_NEW_TOKENS <= self.guard_context:
            return [content], whole
        overhead = len(renderer.encode(renderer.render(_messages(prompt, "", response))))
        window = self.guard_context - MAX_NEW_TOKENS - overhead - 8  # margin for tokens merging at the window edges
        ids = renderer.encode(content)
        if window <= self.overlap:
            return None, whole
        plan = plan_chunks(len(ids), window=window, overlap=self.overlap, max_chunks=self.max_chunks)
        if plan is None:
            return None, whole
        return [renderer.decode(ids[start:end]) for start, end in plan.spans], whole


def _reply_hash(replies: Sequence[str]) -> str:
    return hashlib.sha256("\x1e".join(replies).encode("utf-8")).hexdigest()


__all__ = ["DEFAULT_GUARD_CONTEXT", "MAX_NEW_TOKENS", "Moderation", "ParseError", "Qwen3GuardAdapter",
           "TransformersRenderer", "parse_moderation"]
