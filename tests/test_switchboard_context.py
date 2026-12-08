from tidemark.types import ContextConfig
from tidemark.assembler import SpanRenderer
from tidemark.tokenizer import RegexTokenizer
from toolsmith.protocols import QWEN3_PROFILE

from switchboard.context import FROZEN_SYSTEM, RoleContext, prefix_evidence
from switchboard.eval.supervision_gate import _Renderer


def test_per_worker_sessions_and_prefix_evidence_are_independent():
    tokenizer = RegexTokenizer()
    renderer = _Renderer()
    config = ContextConfig(4096, 64, strategy="prefix_stable", tokenizer=tokenizer.identity(),
                           allowed_tool_names=("example",))
    first = RoleContext(config, SpanRenderer(renderer, tokenizer, protocol=QWEN3_PROFILE.protocol))
    second = RoleContext(config, SpanRenderer(renderer, tokenizer, protocol=QWEN3_PROFILE.protocol))
    tools = [{"type": "function", "function": {"name": "example", "parameters": {"type": "object"}}}]
    messages = [{"role": "system", "content": FROZEN_SYSTEM}, {"role": "user", "content": "Worker A"}]
    first.validate(messages, tools)
    assert first is not second and first.assembler is not second.assembler
    assert second.state is None
    evidence = prefix_evidence(renderer, tokenizer, tools)
    assert evidence["worker_prefix"]["tokens"] > 0 and evidence["worker_prefix"]["bytes"] > 0
    assert evidence["cross_role_tool_divergence"] and evidence["cache_reuse"] == "unconfirmed"
