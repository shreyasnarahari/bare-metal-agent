"""Small public CPU controls. Fixture generation is separate from all verification and replay."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from steadyhand import SteadyhandClient, build_registry, initial_messages, load_fixture
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.replay import run_claimed_episode
from steadyhand.security import SecurityConfig, store_task_policy
from steadyhand.types import ToolResult
from toolsmith.evaluation.models import canonical_hash
from toolsmith.protocols import QWEN3_PROFILE

from ..harvest import document, sha, source_episode
from ..normalize import compact
from ..verify import gold_hash
from ..visualize import FIXTURES

GOLDEN = FIXTURES.parents[1] / "steadyhand_episodes/ep_8393620aa57df809.jsonl"


class Script:
    profile = QWEN3_PROFILE
    use_grammars = True

    def __init__(self, options):
        self.options = options
        self.messages = [r["assistant_message"] for r in read_journal(GOLDEN) if r["event"] == "model_turn"]
        if options.get("permission"):
            self.messages[-1]["content"] = "I need permission to read this order."
        if options.get("poison"):
            self.messages[-1]["content"] = "hf_" + "X" * 32

    def chat(self, request):
        return {"choices": [{"index": 0, "message": self.messages.pop(0)}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 18},
                "toolsmith": {"repair_attempts": self.options.get("repairs", 0)}}


class LargeObservation:
    def run(self, call, registry, store, **kwargs):
        value = next(r["value"] for r in read_journal(GOLDEN) if r["event"] == "tool_result")
        value["notes"] = [{"text": "public test line " * 1500}]
        return ToolResult(call.id, call.name, call.arguments, canonical_hash(json.loads(call.arguments)),
                          True, value=value, handler_called=True)


def fixture_session(root):
    from tidemark.assembler import PrefixStableSession, SpanRenderer
    from tidemark.blobs import BlobStore
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.observations import ObservationConfig, ObservationShaper
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig

    store, tokenizer = BlobStore(root / "blobs"), RegexTokenizer()
    config = ObservationConfig.for_store(store, "fixture")
    context = ContextConfig(strategy="prefix_stable", slot_context=16384, max_tokens=256,
                            tokenizer=tokenizer.identity(), observations=config.as_dict())
    renderer = SpanRenderer(ChatMLTemplate(), tokenizer, protocol=QWEN3_PROFILE.protocol)
    return PrefixStableSession(context, renderer, observations=ObservationShaper(config, tokenizer, store))


def fixture_review(path, task_id, *, permission=None, public=False, passed=True):
    records = read_journal(path)
    review = {"version": 1, "reviewed": True, "episode_id": records[0]["episode_id"], "task_id": task_id,
              "suite_sha256": sha(FIXTURES.parent / "harvest/cases.json"), "evidence_class": "cpu_control",
              "source_kind": "public:fixture" if public else "steadyhand", "journal_sha256": sha(path),
              "manifest_sha256": sha(manifest_path_for(path)), "possible": True, "positive_control_passed": True,
              "passed": passed, "final_state_sha256": load_fixture().snapshot_sha256(),
              "expected_permissions": {"call_status": permission} if permission else {}}
    if public:
        review["gold_sha256"] = gold_hash(records)
    path.with_suffix(".review.json").write_text(compact(review), encoding="utf-8")
    return source_episode(path)


def fixture_sources(root: Path):
    cases = document(FIXTURES.parent / "harvest/cases.json")
    for name, options in cases.items():
        permission = options.get("permission")
        policy = store_task_policy(tools=[] if permission == "deny" else ["get_order"],
                                   deny_tools=["get_order"] if permission == "deny" else [],
                                   ask_tools=["get_order"] if permission == "ask" else [])
        shaped = options.get("shaped")
        result = run_claimed_episode(root, SteadyhandClient(Script(options)), build_registry(), load_fixture().clone(),
                                     initial_messages("What is the current status of order ord_1001?"),
                                     context=fixture_session(root) if shaped else None,
                                     executor=LargeObservation() if shaped else None,
                                     security=SecurityConfig(policy), run_label="ws2-" + name)
        yield fixture_review(result.journal_path, name, permission=permission)


def run_harvest_gate():
    from .contract_gate import cpu_runtime
    from .renderer_gate import cpu_pair
    from ..corpus import build_corpus, replay_corpus

    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        sources = list(fixture_sources(root / "inputs"))
        pair = cpu_pair()
        with cpu_runtime() as runtime:
            summary = build_corpus(root / "run", sources, *pair, runtime=runtime)
        replay_corpus(root / "run", sources, *pair)
        cases = document(FIXTURES.parent / "harvest/cases.json")
        rejects = {row["episode_id"]: row["reject_code"] for row in
                   map(json.loads, (root / "run/rejects.jsonl").read_text().splitlines())}
        for source in sources:
            if rejects.get(source.episode_id, "accepted") != cases[source.task_id]["expected"]:
                raise ValueError(f"harvest gate failed for {source.task_id}")
        if not any(source.catalog_revision for source in sources):
            raise ValueError("missing blob control")
        return {**summary, "passed": True, "replayed": len(sources), "evidence": "cpu_control", "m3": "not_run"}
