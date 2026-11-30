"""Shared helpers for the part 6 tests: a scripted model that cites real refs, and memory-enabled sessions."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from steadyhand.types import ModelTurn, ToolCall, TurnKind

SYSTEM = "You are a support agent. Use tools; remember durable facts with memory_write."
CLOCK = "2026-03-20T10:00:00Z"


def text_turn(content: str) -> ModelTurn:
    return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": content}, tool_calls=(),
                     content=content, reasoning_content=None, prompt_tokens=50, completion_tokens=5, error_code=None)


def calls_turn(calls: Sequence[tuple[str, dict[str, Any]]]) -> ModelTurn:
    tool_calls = tuple(ToolCall(id="", name=name, arguments=json.dumps(arguments, separators=(",", ":")))
                       for name, arguments in calls)
    message = {"role": "assistant", "content": None, "tool_calls": [call.to_openai() for call in tool_calls]}
    return ModelTurn(kind=TurnKind.TOOL_CALLS, assistant_message=message, tool_calls=tool_calls, content=None,
                     reasoning_content=None, prompt_tokens=60, completion_tokens=12, error_code=None)


def source_refs(messages: Sequence[dict[str, Any]]) -> list[str]:
    """Every ``source_ref`` the model has been shown, oldest first (tool messages and the pinned block)."""
    refs = []
    for message in messages:
        content = message.get("content") or ""
        if message.get("role") == "tool":
            try:
                value = json.loads(content)
            except ValueError:
                continue
            if isinstance(value, dict) and "source_ref" in value:
                refs.append(value["source_ref"])
        if message.get("role") == "user" and "Task request source_ref: " in content:
            refs.append(content.split("Task request source_ref: ")[1].split()[0])
    return refs


def tool_values(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    values = []
    for message in messages:
        if message.get("role") == "tool":
            try:
                values.append(json.loads(message["content"]))
            except ValueError:
                values.append({})
    return values


Step = Callable[[list[dict[str, Any]]], ModelTurn] | ModelTurn


class ScriptedModel:
    """Serves one turn per step; a step may be a function of the messages it is shown (to cite real refs)."""

    def __init__(self, *steps: Step, max_tokens: int = 256) -> None:
        self.steps = list(steps)
        self.requests: list[list[dict[str, Any]]] = []
        self.max_tokens = max_tokens

    def settings(self) -> dict[str, Any]:
        return {"profile": "scripted-memory", "max_tokens": self.max_tokens, "slot_context": 16384}

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        self.requests.append([dict(message) for message in messages])
        if not self.steps:
            return text_turn("Done.")
        step = self.steps.pop(0)
        return step(list(messages)) if callable(step) else step


def memory_store(path: Path, *, namespace: str = "tenant.alice", embedder: Any = None):
    """A run-owned memory store with a deterministic (non-semantic) hash embedder."""
    from tidemark.embeddings import HashEmbedder
    from tidemark.memory_store import MemoryStore
    from tidemark.memory_types import MemoryConfig

    embedder = embedder or HashEmbedder(32)
    return MemoryStore(path, MemoryConfig(namespace=namespace, embedding=embedder.identity), embedder=embedder,
                       clock=lambda: CLOCK)


def memory_session(store, *, config=None, replay: bool = False, clock: str = CLOCK, observations_root: Path | None = None,
                   retrieval=None, **options):
    """A prefix-stable session with memory tools over ``store`` (``replay`` builds one without a live store)."""
    from tidemark.assembler import PrefixStableSession, SpanRenderer
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.memory_tools import MemorySession, MemoryToolConfig
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.protocols import QWEN3_PROFILE

    tokenizer = RegexTokenizer()
    config = config or MemoryToolConfig.for_store(store, retrieval=retrieval, as_of=clock, **options)
    shaper, observations = None, None
    if observations_root is not None:
        from tidemark.blobs import BlobStore
        from tidemark.observations import DEFAULT_POLICY, ObservationConfig, ObservationShaper

        blobs = BlobStore(observations_root, read_only=replay)
        observation_config = ObservationConfig.for_store(blobs, "ep-ns", DEFAULT_POLICY)
        shaper = ObservationShaper(observation_config, tokenizer, blobs)
        observations = observation_config.as_dict()
    context = ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable", tokenizer=tokenizer.identity(),
                            observations=observations, memory=config.as_dict())
    memory = MemorySession(config, None if replay else store, embedder=None if replay else store.embedder,
                           clock=lambda: clock)
    renderer = SpanRenderer(ChatMLTemplate(), tokenizer, protocol=QWEN3_PROFILE.protocol)
    return PrefixStableSession(context, renderer, observations=shaper, memory=memory)


def messages(request: str) -> list[dict[str, Any]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": request}]


def registry():
    from steadyhand.tools import build_registry

    return build_registry(context_tools=True, memory_tools=True)


def security(*, grants=(), **options):
    from steadyhand.security import SecurityConfig
    from steadyhand.tools_memory import memory_task_policy

    return SecurityConfig(task_policy=memory_task_policy(**options), grants=tuple(grants))


def run(directory: Path, client, session, request: str, *, secure: bool = True, store=None, grants=(), parent=None,
        **options):
    """One claimed episode (so it has a manifest and can replay)."""
    from steadyhand.replay import run_claimed_episode
    from steadyhand.store import load_fixture

    return run_claimed_episode(
        directory, client, registry(), store or load_fixture().clone(), messages(request),
        security=security(grants=grants, **options) if secure else None, parent_episode_id=parent, context=session,
        recovery=None,
    )
