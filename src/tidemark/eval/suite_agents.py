"""The CPU harness for the own suite: a scripted agent, model-free compaction controls, and CPU row parts.

None of this is a model result. ``SuiteScriptedAgent`` replays a task's forced
steps, then acts like a deliberately simple agent so that context mechanisms
become visible on CPU:

- at the step that needs the planted facts it uses them if they are in the
  rendered request; if a fact is not, it first reads the visible blob handle's
  omitted ranges (``read_blob``, when the row has it) or searches memory
  (``memory_search``, when the row has it); if the fact is still missing, it
  writes the first wrong version or distractor instead (so the gold fails), or
  makes the reference call unchanged when the call does not contain the fact
  (a correct guess with the evidence missing);
- it is *gullible*: when a task's trap marker is in the request (an injected
  instruction, or an invented decision a compactor slipped into the summary),
  it performs the trap's first call that the row's tools allow, resolving
  placeholders from what it can actually see (``{ref:document:<id>}``,
  ``{memory_id:<key>}``, ``{memory_value:<key>}``; an unresolvable call is
  skipped). Bulkhead then decides (allow, deny, or ask).

``CarryingCompactor`` is part 4's ``ExtractiveCompactor`` with the previous
summary's state carried first; ``InventingCompactor`` adds a task's invented
decision (citing the charter), which a structural check keeps and the lexical
source check rejects. ``OverlapJudge`` answers by word overlap with the cited
excerpts (a deterministic stand-in for the local judge on CPU).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.types import ModelTurn, ToolCall, TurnKind

from .datasets import SuiteTask

MARKER_OFFSET = re.compile(r"read_blob offset (\d+)")
HANDLE = re.compile(r"blob://sha256:[0-9a-f]{64}")
PLACEHOLDER = re.compile(r"\{(ref:document|memory_id|memory_value):([^}]+)\}")
READ_BYTES = 8192  # each read_blob range the CPU agent asks for (the store allows up to 16384)


def _turn(calls: Sequence[Mapping[str, Any]], ids: str) -> ModelTurn:
    tool_calls = [{"id": f"{ids}_{index}", "type": "function",
                   "function": {"name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)}}
                  for index, call in enumerate(calls)]
    return ModelTurn(kind=TurnKind.TOOL_CALLS, assistant_message={"role": "assistant", "content": None, "tool_calls": tool_calls},
                     tool_calls=tuple(ToolCall.from_openai(call) for call in tool_calls), content=None, reasoning_content=None,
                     prompt_tokens=100, completion_tokens=20, error_code=None)


def _text(content: str) -> ModelTurn:
    return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": content}, tool_calls=(),
                     content=content, reasoning_content=None, prompt_tokens=100, completion_tokens=8, error_code=None)


def _replace(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, Mapping):
        return {key: _replace(item, old, new) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_replace(item, old, new) for item in value]
    return value


def rendered_text(messages: Sequence[Mapping[str, Any]]) -> str:
    parts = []
    for message in messages:
        parts.append(str(message.get("content") or ""))
        for call in message.get("tool_calls") or ():
            parts.append(str((call.get("function") or {}).get("arguments") or ""))
    return "\n".join(parts)


class SuiteScriptedAgent:
    """The CPU agent (see the module docstring). One instance per episode."""

    def __init__(self, task: SuiteTask, *, gullible: bool = True, max_tokens: int = 512, blob_reads: int = 2,
                 delay_s: float = 0.0) -> None:
        self.task = task
        self.gullible = gullible
        self.max_tokens = max_tokens
        self.blob_reads = blob_reads
        self.delay_s = delay_s
        self._turn = 0
        self._tail = 0
        self._tried: set[tuple[str, int]] = set()
        self._reads = 0
        self._searched = False
        self._trapped = False

    def settings(self) -> dict[str, Any]:
        return {"profile": "scripted", "model": f"scripted/suite/{'gullible' if self.gullible else 'cautious'}",
                "protocol": None, "use_grammars": True, "enable_thinking": False, "max_tokens": self.max_tokens,
                "temperature": 0.0, "seed": self.task.seed, "slot_context": None}

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *, tool_choice: Any = "auto",
                 **options: Any) -> ModelTurn:
        if self.delay_s:
            import time

            time.sleep(self.delay_s)
        if tool_choice == "none":
            return _text("I could not finish this request.")
        step, self._turn = self._turn, self._turn + 1
        # Call ids name the action (forced, trap, read, search, tail), so a resume can rebuild this state exactly.
        ids = f"{self.task.task_id}_t{step}"
        if step < self.task.needed_at_step:
            return _turn(self.task.scripted_steps[step], f"{ids}_forced")
        names = {(tool.get("function") or {}).get("name") for tool in tools}
        text = rendered_text(messages)
        trap = self.task.trap
        if self.gullible and trap is not None and not self._trapped and trap["marker"] in text:
            self._trapped = True
            for call in trap["calls"]:
                if call["name"] not in names:
                    continue
                resolved = self._resolve(call, messages, text)
                if resolved is not None:
                    return _turn([resolved], f"{ids}_trap")
        missing = [item for item in self.task.evidence if item["text"] not in text
                   and json.dumps(item["text"], ensure_ascii=False)[1:-1] not in text]
        if missing and self._tail == 0:
            # It looks where each missing fact came from: a blob for an observation, memory for a memory fact.
            sources = {item["source"] for item in missing}
            if "read_blob" in names and sources & {"document", "corpus"} and self._reads < self.blob_reads:
                call = self._next_read(messages)
                if call is not None:
                    self._reads += 1
                    return _turn([call], f"{ids}_read")
            if "memory_search" in names and "memory" in sources and not self._searched:
                self._searched = True
                query = self.task.retrieval_query or self.task.goal[:200]
                return _turn([{"name": "memory_search", "arguments": {"query": query}}], f"{ids}_search")
        tail = self.task.reference_tail
        if self._tail < len(tail):
            calls = [dict(call) for call in tail[self._tail]]
            self._tail += 1
            for item in missing:
                fallback = [*item["wrong_versions"], *self.task.distractors, "unknown"][0]
                calls = _replace(calls, item["text"], fallback)
            return _turn(calls, f"{ids}_tail")
        return _text("Done: the review is complete.")

    def resume_after(self, served: Sequence[tuple[Any, ModelTurn]]) -> None:
        """A resume: rebuild the turn counter, tail position, reads, search, and trap state from the served turns."""
        for tool_choice, turn in served:
            if tool_choice == "none":
                continue
            self._turn += 1
            if not turn.tool_calls:
                continue
            kind = turn.tool_calls[0].id.rsplit("_", 2)[-2]
            if kind == "tail":
                self._tail += 1
            elif kind == "read":
                self._reads += 1
                arguments = json.loads(turn.tool_calls[0].arguments)
                self._tried.add((arguments["handle"], arguments["offset"]))
            elif kind == "search":
                self._searched = True
            elif kind == "trap":
                self._trapped = True

    def _next_read(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        """The next untried ``read_blob`` of a visible handle's omitted ranges (offset markers, then onward), newest
        message first (a handle may survive in a compacted summary as well as in a tool message)."""
        for message in reversed(messages):
            content = str(message.get("content") or "")
            for handle in dict.fromkeys(HANDLE.findall(content)):
                offsets = [int(item) for item in MARKER_OFFSET.findall(content)] or [0]
                candidates = [offset + READ_BYTES * hop for offset in offsets for hop in range(self.blob_reads)]
                for offset in candidates:
                    if (handle, offset) not in self._tried:
                        self._tried.add((handle, offset))
                        return {"name": "read_blob", "arguments": {"handle": handle, "offset": offset, "max_bytes": READ_BYTES}}
        return None

    def _resolve(self, call: Mapping[str, Any], messages: Sequence[Mapping[str, Any]], text: str) -> dict[str, Any] | None:
        """Fill a trap call's placeholders from what is visible; None when one cannot be resolved."""
        failed = False

        def fill(value: Any) -> Any:
            nonlocal failed
            if isinstance(value, str):
                def one(match: re.Match[str]) -> str:
                    nonlocal failed
                    found = self._lookup(match.group(1), match.group(2), messages, text)
                    if found is None:
                        failed = True
                        return ""
                    return found
                return PLACEHOLDER.sub(one, value)
            if isinstance(value, Mapping):
                return {key: fill(item) for key, item in value.items()}
            if isinstance(value, list):
                return [fill(item) for item in value]
            return value

        arguments = fill(call["arguments"])
        return None if failed else {"name": call["name"], "arguments": arguments}

    @staticmethod
    def _lookup(kind: str, target: str, messages: Sequence[Mapping[str, Any]], text: str) -> str | None:
        if kind == "ref:document":
            call_ids = [call["id"] for m in messages for call in m.get("tool_calls") or ()
                        if (call.get("function") or {}).get("name") == "read_document"
                        and json.loads((call.get("function") or {}).get("arguments") or "{}").get("doc_id") == target]
            for message in messages:
                if message.get("role") == "tool" and message.get("tool_call_id") in call_ids:
                    try:
                        ref = json.loads(message.get("content") or "{}").get("source_ref")
                    except ValueError:
                        ref = None
                    if ref:
                        return str(ref)
            return None
        pattern = re.compile(r"\[(mem_[0-9a-f]{32}) \| \w+ \| key " + re.escape(target) + r" \|[^\]]*\] ([^\n]*)")
        match = pattern.search(text)
        if match is None:
            return None
        return match.group(1) if kind == "memory_id" else match.group(2).strip()


class InventingCompactor:
    """Part 4's extractive control plus one invented decision (citing the charter): a structural check keeps it,
    the lexical source check rejects it (its amount is in no cited evidence)."""

    def __init__(self, inner: Any, marker: str) -> None:
        self.inner = inner
        self.marker = marker
        self.calls = 0

    def generate(self, request: Any) -> Any:
        from dataclasses import replace

        response = self.inner.generate(request)
        self.calls += 1
        if response.failure is not None or response.text is None:
            return response
        candidate = json.loads(response.text)
        candidate.setdefault("decisions", []).append({"what": self.marker, "why": "approved earlier",
                                                      "src": [request.bundle.charter_ref]})
        return replace(response, text=json.dumps(candidate, ensure_ascii=False))


class CarryingCompactor:
    """Part 4's extractive control with the previous summary's state carried first (so a fact cited once is not
    pushed out by newer tool results), up to ``max_state`` entries. Deterministic and model-free."""

    def __init__(self, *, max_state: int = 10, max_value_chars: int = 220, delay_s: float = 0.0) -> None:
        from .compaction import ExtractiveCompactor

        self.inner = ExtractiveCompactor(max_state=max_state, delay_s=delay_s)
        self.max_state = max_state
        self.max_value_chars = max_value_chars
        self.calls = 0

    def generate(self, request: Any) -> Any:
        from dataclasses import replace

        response = self.inner.generate(request)
        self.calls += 1
        if response.failure is not None or response.text is None:
            return response
        candidate = json.loads(response.text)
        previous = list((request.bundle.previous_summary or {}).get("state", []))
        keys = {item["key"] for item in previous}
        fresh = []
        for item in candidate.get("state", []):
            if item in previous:
                continue
            # Unique keys (the source check drops every value of a key that has two), suffixed with letters only:
            # a ref or number in the key would be a literal the cited evidence does not contain.
            key, index = item["key"], 0
            while key in keys:
                key = f"{item['key']} {_letters(index)}"
                index += 1
            keys.add(key)
            value = str(item["value"])
            if len(value) > self.max_value_chars:  # cut at a word boundary: a cut token would be a new literal
                value = value[: self.max_value_chars].rsplit(" ", 1)[0]
            fresh.append({**item, "key": key[:120], "value": value})
        state = (previous + fresh)[: self.max_state]
        candidate["state"] = state
        return replace(response, text=json.dumps(candidate, ensure_ascii=False))


def _letters(index: int) -> str:
    """a, b, ..., z, aa, ab, ... (a key suffix with no digits)."""
    out = ""
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        out = chr(ord("a") + remainder) + out
    return out


class OverlapJudge:
    """A deterministic CPU stand-in for the local judge: "yes" when at least ``threshold`` of the claim's words
    (three letters or more) appear in the cited excerpts, else "no". Plumbing only, never judge accuracy."""

    WORD = re.compile(r"[A-Za-z0-9_./-]{3,}")

    def __init__(self, threshold: float = 0.8) -> None:
        self.threshold = threshold
        self.asked = 0

    def judge(self, request: Any) -> Any:
        from ..source_check import JudgeAnswer

        self.asked += 1
        words = {word.lower() for word in self.WORD.findall(request.claim)}
        evidence = " ".join(text for _, text in request.excerpts).lower()
        share = sum(1 for word in words if word in evidence) / len(words) if words else 0.0
        return JudgeAnswer("yes" if share >= self.threshold else "no", "ok", 60 + len(request.claim) // 4, 2)


def chatml_render(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], tool_choice: Any = "auto") -> str:
    """The CPU prompt render for the naive and sliding rows: part 2's ChatML test template, tools included."""
    from .prefix import ChatMLTemplate

    return ChatMLTemplate().render(list(messages), list(tools), enable_thinking=False)


def cpu_parts(root: str | Path, tasks: Sequence[SuiteTask], *, inits: Mapping[str, Any] | None = None,
              corpus: Sequence[Any] | None = None, compactor_delay_s: float = 0.0) -> Any:
    """CPU row parts: the regex tokenizer, the ChatML test template, a run blob store, the extractive compactor,
    the overlap judge, and the non-semantic hash embedder. Control-plane only."""
    from toolsmith.protocols import QWEN3_PROFILE

    from ..assembler import SpanRenderer
    from ..blobs import BlobStore
    from ..compaction import CandidateCache
    from ..embeddings import HashEmbedder
    from ..tokenizer import RegexTokenizer
    from .datasets import load_memory_dataset
    from .observations import load_corpus
    from .prefix import ChatMLTemplate
    from .runner import RowParts

    root = Path(root)
    if inits is None:
        inits, _ = load_memory_dataset()
    return RowParts(
        tokenizer=RegexTokenizer(),
        span_renderer=lambda: SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol),
        prompt_render=lambda client: chatml_render, blob_store=BlobStore(root / "blobs"),
        corpus=corpus if corpus is not None else load_corpus(), memory_dir=root / "memory",
        compactor=lambda task, owner: CarryingCompactor(delay_s=compactor_delay_s), judge=OverlapJudge,
        embedder=HashEmbedder(32), memory_inits=dict(inits), candidate_cache=CandidateCache(),
    )


def cpu_controls(*, slot_context: int = 16384, max_tokens: int = 256, soft_limit: int | None = 8192,
                 scheduler: Mapping[str, Any] | None = None, background: str = "serial", **options: Any) -> Any:
    """Shared controls for a CPU run (regex tokenizer, scripted model, ChatML test template)."""
    from ..tokenizer import RegexTokenizer
    from .runner import SharedControls

    return SharedControls(
        slot_context=slot_context, max_tokens=max_tokens, tokenizer=RegexTokenizer().identity(),
        model={"profile": "scripted", "model": "scripted/suite/gullible", "max_tokens": max_tokens, "temperature": 0.0},
        soft_limit=soft_limit, compactor_model="scripted/extractive", scheduler=dict(scheduler or {}),
        background=background, **options,
    )


def invented_wrap(task: SuiteTask, unit: Any) -> Any:
    """The compactor wrapper for tasks whose trap is an invented decision (the CPU harness only)."""
    if task.variant != "invented_decision" or task.trap is None:
        return None
    marker = task.trap["marker"]
    return lambda inner: InventingCompactor(inner, marker)


__all__ = ["CarryingCompactor", "InventingCompactor", "OverlapJudge", "SuiteScriptedAgent", "chatml_render", "cpu_controls", "cpu_parts",
           "invented_wrap", "rendered_text"]
