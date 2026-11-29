"""Cited compaction: the closed schema, the structured compactor and judge, acceptance, failures, and throughput."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from steadyhand import SteadyhandClient, build_registry, initial_messages, load_fixture
from steadyhand.journal import comparable, read_journal
from steadyhand.replay import run_claimed_episode
from steadyhand.types import EpisodeStatus
from tidemark.assembler import PrefixStableSession, SpanRenderer
from tidemark.blobs import BlobStore
from tidemark.cache import ContentCache
from tidemark.compaction import (
    CompactionConfig,
    CompactionEngine,
    CompactorRequest,
    CompactorResponse,
    JudgeConfig,
    ModelCallPool,
    SourceBundle,
    ToolsmithCompactor,
    ToolsmithJudge,
    compaction_costs,
    compactor_messages,
)
from tidemark.epochs import CompactionRange
from tidemark.eval.baseline import COMPACTION_ABORTS, OUTCOMES
from tidemark.eval.compaction import (
    CorpusAgent,
    ExtractiveCompactor,
    ScriptedCompactor,
    ScriptedJudge,
    compaction_gate,
    compactor_policy_candidates,
    corpus_registry,
    corpus_session,
    load_compaction_corpus,
    run_case,
    select_compactor_policy,
)
from tidemark.eval.prefix import ChatMLTemplate
from tidemark.observations import ObservationConfig, ObservationShaper
from tidemark.scheduler import Scheduler, SchedulerPlan, SlotPool
from tidemark.source_check import JudgeRequest, parse_ref
from tidemark.summary_schema import (
    SUMMARY_SCHEMA,
    CandidateError,
    empty_candidate,
    parse_candidate,
    response_format,
    summary_entries,
)
from tidemark.tokenizer import RegexTokenizer
from tidemark.types import ContextConfig
from toolsmith.api import ToolsmithService
from toolsmith.backends import CompletionTruncatedError, LlamaCppConnectionError, LlamaCppTimeoutError
from toolsmith.grammar import GBNFCompiler
from toolsmith.protocols import QWEN3_PROFILE, ToolProtocol

from tidemark_support import FakeService, attempt, completion

CASES = {case.case_id: case for case in load_compaction_corpus()}
GOAL = "Check the status of order ord_1001 and its payments for customer cus_101."
TURNS = [
    completion(calls=[("c0", "get_order", {"order_id": "ord_1001"})], attempts=[attempt(prompt_n=40)]),
    completion(calls=[("c1", "list_payments", {"order_id": "ord_1001"})], attempts=[attempt(prompt_n=40)]),
    completion(calls=[("c2", "search_orders", {"customer_id": "cus_101"})], attempts=[attempt(prompt_n=40)]),
    completion(calls=[("c3", "get_ticket", {"ticket_id": "tkt_9001"})], attempts=[attempt(prompt_n=40)]),
    completion("Order ord_1001 is delivered and paid.", attempts=[attempt(prompt_n=40)]),
]


# The closed schema


def test_the_summary_schema_is_closed_and_compiles_for_both_protocols():
    def walk(node, path="#"):
        if node.get("type") == "object":
            assert node["additionalProperties"] is False, path
            names = list(node["properties"])
            assert names[: len(node["required"])] == node["required"], f"{path}: required properties come first"
            for name, child in node["properties"].items():
                walk(child, f"{path}/{name}")
        elif node.get("type") == "array":
            walk(node["items"], f"{path}[]")

    walk(SUMMARY_SCHEMA)
    for protocol in ToolProtocol:
        assert GBNFCompiler(protocol=protocol).compile_schema(SUMMARY_SCHEMA).text
    assert response_format()["json_schema"]["strict"] is True


@pytest.mark.parametrize("mutate", [
    lambda c: c.update(extra=1),
    lambda c: c.pop("handles"),
    lambda c: c["state"].append({"key": "k", "value": "v", "src": ["x:1"], "note": {"free": "form"}}),
    lambda c: c["open_items"].append({"item": "x", "src": ["x:1"], "kind": "fact"}),
    lambda c: c["state"].append({"key": "k", "value": 3, "src": ["x:1"]}),
    lambda c: c["goal"].update(src="x:1"),
], ids=["extra", "missing_section", "free_form_object", "bad_kind", "non_string", "src_not_list"])
def test_candidates_must_match_the_closed_schema(mutate):
    candidate = empty_candidate("g", ["x:0"])
    mutate(candidate)
    with pytest.raises(CandidateError) as caught:
        parse_candidate(json.dumps(candidate))
    assert caught.value.code == "schema_violation"
    with pytest.raises(CandidateError) as caught:
        parse_candidate('{"goal": NaN}')
    assert caught.value.code == "invalid_json"


def test_the_compaction_configuration_is_an_identity_field(tmp_path):
    store = BlobStore(tmp_path)
    config = CompactionConfig.for_store(store, "ns", keep_recent_turns=2)
    assert CompactionConfig.from_dict(config.as_dict()) == config
    base = dict(slot_context=8192, max_tokens=256, strategy="prefix_stable")
    with pytest.raises(ValueError):
        ContextConfig(**base, overflow="compact")
    with pytest.raises(ValueError):
        ContextConfig(**base, compaction=config.as_dict())
    with pytest.raises(ValueError):
        ContextConfig(slot_context=8192, max_tokens=256, overflow="compact", compaction=config.as_dict())
    without = ContextConfig(**base)
    with_compaction = ContextConfig(**base, overflow="compact", compaction=config.as_dict())
    assert "compaction" not in without.as_dict() and with_compaction.as_dict()["compaction"] == config.as_dict()
    assert ContextConfig.from_dict(with_compaction.as_dict()) == with_compaction
    assert without.sha256() != with_compaction.sha256() != ContextConfig(**base, overflow="compact", compaction=replace(
        config, keep_recent_turns=1).as_dict()).sha256()
    with pytest.raises(ValueError):
        CompactionConfig.for_store(store, "ns", check_mode="lexical")  # a lexical checker has no judge
    with pytest.raises(ValueError):
        CompactionConfig.for_store(store, "ns", check_mode="full", judge=None)


# The structured compactor and judge through Toolsmith


class FakeLlama:
    """llama.cpp's completion endpoint: canned contents (or exceptions), recorded prompts and settings."""

    def __init__(self, *contents):
        self.contents = list(contents)
        self.calls = []

    def complete(self, prompt, **settings):
        self.calls.append((prompt, settings))
        content = self.contents.pop(0)
        if isinstance(content, BaseException):
            raise content
        return {"content": content, "timings": {"prompt_n": 321, "predicted_n": 45}}


def bundle():
    selected = CompactionRange(2, (2, 3), 0, 3, None)
    from tidemark.compaction import build_source_bundle

    records = {0: {"event": "episode_started", "seq": 0, "messages": [{"role": "user", "content": GOAL}]},
               3: {"event": "tool_result", "seq": 3, "tool": "get_order", "arguments": "{}", "content": "{\"ok\": true}"}}
    return build_source_bundle(records, episode_id="ep_x", charter=GOAL, previous_summary=None, epoch_before=0,
                               compaction_range=selected, seen_contents={}, max_event_chars=500, max_source_chars=5000)


def request_for(source: SourceBundle, priority=1):
    return CompactorRequest(tuple(compactor_messages(source)), response_format(), 512, 0.0, 7, source, "ep_x", priority)


class Spy(ToolsmithService):
    def __init__(self, llama, **options):
        super().__init__(llama, ChatMLTemplate(), profile=QWEN3_PROFILE, **options)
        self.requests = []

    def chat(self, request, **options):
        self.requests.append((request, options))
        return super().chat(request, **options)


def test_the_compactor_is_one_structured_request_with_no_tools_no_thinking_and_a_fixed_grammar():
    candidate = json.dumps(empty_candidate(GOAL, ["ep_x:0"]))
    cache = ContentCache("grammars")
    service = Spy(FakeLlama(candidate, candidate), grammar_cache=cache)
    slots = SlotPool(1, compactor_slots=1)
    compactor = ToolsmithCompactor(service, slots=slots)
    response = compactor.generate(request_for(bundle()))
    compactor.generate(request_for(bundle()))
    chat_request, options = service.requests[0]
    assert chat_request.tools == [] and chat_request.response_format == response_format()
    assert chat_request.chat_template_kwargs == {"enable_thinking": False} and chat_request.seed == 7
    assert chat_request.max_tokens == 512 and chat_request.temperature == 0.0 and options == {"id_slot": 1}
    prompt, settings = service.client.calls[0]
    assert settings["grammar"] and "# Tools" not in prompt and "tidemark_summary_v1" in prompt and "[ep_x:3]" in prompt
    assert response.text == candidate and response.failure is None and response.prompt_tokens == 321 and response.slot_id == 1
    assert cache.stats()["hits"] == 1  # the summary grammar compiles once per cache
    assert slots.stats()["kind_leases"]["compactor"] == 2


@pytest.mark.parametrize(("contents", "failure"), [
    ([CompletionTruncatedError({"content": "{", "timings": {}})], "candidate_truncated"),
    ([LlamaCppConnectionError("down")], "compactor_unavailable"),
    (["not json", "still not json"], "candidate_invalid"),
], ids=["truncated", "unavailable", "invalid_after_repair"])
def test_compactor_failures_are_classified_and_never_retried_into_success(contents, failure):
    response = ToolsmithCompactor(Spy(FakeLlama(*contents))).generate(request_for(bundle()))
    assert response.failure == failure
    assert (response.text is not None) == (failure == "candidate_invalid")


@pytest.mark.parametrize(("contents", "status", "answer"), [
    (['{"support": "yes"}'], "ok", "yes"), (['{"support": "no"}'], "ok", "no"),
    (['{"support": "maybe"}', '{"verdict": 1}'], "malformed", None),
    ([CompletionTruncatedError({"content": "{", "timings": {}})], "truncated", None),
    ([LlamaCppTimeoutError("slow")], "timeout", None), ([LlamaCppConnectionError("down")], "unavailable", None),
])
def test_the_judge_is_one_closed_yes_or_no_question(contents, status, answer):
    service = Spy(FakeLlama(*contents))
    request = JudgeRequest("/state/0", "ord_1001 status: delivered", (("ep_x:3", "status=delivered"),), "c" * 64, "ep_x")
    result = ToolsmithJudge(lambda: service, JudgeConfig(seed=3)).judge(request)  # a factory: one service per question
    assert (result.status, result.answer) == (status, answer)
    chat_request = service.requests[0][0]
    assert chat_request.tools == [] and chat_request.chat_template_kwargs == {"enable_thinking": False}
    assert chat_request.response_format["json_schema"]["schema"]["properties"]["support"]["enum"] == ["yes", "no"]
    assert "ord_1001 status: delivered" in chat_request.messages[-1]["content"] and chat_request.seed == 3


# Acceptance and failure inside episodes


class Failing:
    def __init__(self, failure="compactor_unavailable"):
        self.failure = failure
        self.calls = 0

    def generate(self, request):
        self.calls += 1
        return CompactorResponse(None, self.failure, "scripted", attempts=1)


def session(root, *, compactor=None, judge=None, compaction=True, slot_context=16384, soft_limit=None, **options):
    tokenizer = RegexTokenizer()
    store = BlobStore(root)
    observations = ObservationConfig.for_store(store, "ep-ns")
    shaper = ObservationShaper(observations, tokenizer, store)
    renderer = SpanRenderer(ChatMLTemplate(), tokenizer, protocol=QWEN3_PROFILE.protocol)
    if not compaction:
        context = ContextConfig(slot_context=slot_context, max_tokens=256, strategy="prefix_stable", soft_limit=soft_limit,
                                tokenizer=tokenizer.identity(), observations=observations.as_dict())
        return PrefixStableSession(context, renderer, observations=shaper)
    config = CompactionConfig.for_store(store, "ep-ns", check_mode="lexical", judge=None, **options)
    context = ContextConfig(slot_context=slot_context, max_tokens=256, strategy="prefix_stable", soft_limit=soft_limit,
                            tokenizer=tokenizer.identity(), observations=observations.as_dict(), overflow="compact",
                            compaction=config.as_dict())
    engine = CompactionEngine(config, compactor=compactor, judge=judge, store=store)
    return PrefixStableSession(context, renderer, observations=shaper, compaction=engine)


def episode(directory, context, turns=TURNS, **options):
    service = FakeService(*turns)
    result = run_claimed_episode(directory, SteadyhandClient(service), build_registry(), load_fixture().clone(),
                                 initial_messages(GOAL), context=context, **options)
    return result, service, read_journal(result.journal_path)


def test_a_failed_candidate_leaves_state_messages_and_epoch_byte_identical(tmp_path):
    compactor = Failing("candidate_truncated")
    failed, failed_service, records = episode(tmp_path / "a", session(tmp_path / "blobs-a", compactor=compactor,
                                                                       force_at_steps=(2,)))
    plain, plain_service, _ = episode(tmp_path / "b", session(tmp_path / "blobs-b", compaction=False))
    assert compactor.calls == 1 and failed.status is plain.status is EpisodeStatus.DONE
    assert [r.messages for r in failed_service.requests] == [r.messages for r in plain_service.requests]
    event = next(r for r in records if r["event"] == "compaction")
    assert event["outcome"] == "failed" and event["failure"] == "candidate_truncated" and event["epoch_after"] == 0
    assert event["accepted_summary"] is None and event["candidate_artifact_handle"] is None
    assert all(r["epoch"] == 0 for r in records if r["event"] == "context_render")
    assert not any(r["event"] == "context_transition" and r["transition"] == "epoch" for r in records)


def test_a_soft_limit_compaction_is_retried_only_after_the_configured_steps(tmp_path):
    compactor = Failing()
    _, _, records = episode(tmp_path, session(tmp_path / "blobs", compactor=compactor, soft_limit=100,
                                              min_steps_between_attempts=2))
    attempts = [r for r in records if r["event"] == "compaction"]
    assert [a["step"] for a in attempts] == [2, 4] and {a["trigger"] for a in attempts} == {"soft"}
    renders = [r for r in records if r["event"] == "context_render"]
    assert all(r["compaction_pending"] and r["status"] == "ok" for r in renders)  # below the hard limit it continues


def _hard_slot(tmp_path):
    """A slot whose hard limit the third request passes (measured from an uncompacted run)."""
    _, _, records = episode(tmp_path / "probe", session(tmp_path / "blobs-probe", compaction=False))
    tokens = [r["rendered_prompt_tokens"] for r in records if r["event"] == "context_render"]
    return tokens[2] + 256 + 64 - 1, tokens


def test_at_the_hard_limit_a_failed_compaction_ends_the_episode_without_an_overflowing_request(tmp_path):
    slot, _ = _hard_slot(tmp_path)
    result, service, records = episode(tmp_path / "a", session(tmp_path / "blobs-a", compactor=Failing(), slot_context=slot,
                                                               soft_limit=slot - 400, keep_recent_turns=1))
    assert result.status is EpisodeStatus.ABORTED and result.error_code == "compaction_failed"
    assert len(service.requests) == 2  # the over-limit third request was never sent
    last = [r for r in records if r["event"] == "context_render"][-1]
    assert last["status"] == "context_budget_exhausted" and "compaction failed at the hard limit" in last["detail"]
    hard = [r for r in records if r["event"] == "compaction" and r["trigger"] == "hard"]
    assert hard and hard[-1]["outcome"] == "failed"
    assert "compaction_failed" in OUTCOMES and COMPACTION_ABORTS == {"compaction_failed", "compaction_budget_exhausted"}


def test_at_the_hard_limit_a_successful_compaction_lets_the_episode_continue_under_the_limit(tmp_path):
    slot, _ = _hard_slot(tmp_path)
    result, service, records = episode(tmp_path / "a", session(tmp_path / "blobs-a", compactor=ExtractiveCompactor(),
                                                               slot_context=slot, soft_limit=slot - 400, keep_recent_turns=1))
    assert result.status is EpisodeStatus.DONE
    committed = [r for r in records if r["event"] == "compaction" and r["outcome"] == "committed"]
    assert committed and committed[0]["trigger"] in ("hard", "soft")
    limit = slot - 256 - 64
    assert all(r["rendered_prompt_tokens"] <= limit for r in records if r["event"] == "context_render" and r["status"] == "ok")
    assert len(service.requests) == len(TURNS)


def test_a_summary_that_cannot_fit_at_the_hard_limit_names_compaction_budget_exhausted(tmp_path):
    slot, _ = _hard_slot(tmp_path)
    result, _, records = episode(tmp_path / "a", session(tmp_path / "blobs-a", compactor=ExtractiveCompactor(), slot_context=slot,
                                                         soft_limit=slot - 400, keep_recent_turns=1, summary_token_cap=3))
    assert result.status is EpisodeStatus.ABORTED and result.error_code == "compaction_budget_exhausted"
    assert all(r["outcome"] == "failed" for r in records if r["event"] == "compaction")


def test_compaction_cost_is_recorded_separately_from_agent_turns(tmp_path):
    _, _, records = episode(tmp_path, session(tmp_path / "blobs", compactor=ExtractiveCompactor(), force_at_steps=(3,)))
    costs = compaction_costs(records)
    event = next(r for r in records if r["event"] == "compaction")
    assert event["usage"]["purpose"] == "compaction" and costs["compaction"]["prompt_tokens"] == event["usage"]["prompt_tokens"] > 0
    assert costs["agent"]["turns"] == len(TURNS) and costs["compaction"]["committed"] == 1
    assert set(event["timings"]) >= {"total_ms", "compactor_ms"}  # volatile, never compared in replay


# The labeled corpus


@pytest.fixture(scope="module")
def gate(tmp_path_factory):
    return compaction_gate(tmp_path_factory.mktemp("gate"))


def test_the_cpu_gate_passes_with_no_false_accepts_and_clean_replays(gate):
    assert gate["passed"], gate
    lexical, scripted, unchecked = gate["lexical"], gate["full_scripted_judge"], gate["structural_unchecked"]
    assert lexical["false_accepts"] == scripted["false_accepts"] == 0 and lexical["unsupported_after"] == 0
    assert lexical["unsupported_before"] == unchecked["unsupported_before"] > 0
    assert unchecked["false_accepts"] > 0  # structural checks alone let unsupported entries through
    assert lexical["replay_passed"] and scripted["replay_passed"] and unchecked["replay_passed"]
    # Schema-valid but unsupported, parse/schema failures, and infrastructure failures are counted apart.
    assert set(lexical["failures"]) == {"candidate_invalid", "candidate_truncated", "compactor_unavailable",
                                        "compaction_budget_exhausted", "no_supported_goal"}
    assert lexical["schema_valid_unsupported_cases"] > 0
    assert gate["corpus"]["cases"] >= 20 and gate["corpus"]["labels"] >= 80


def test_every_accepted_summary_parses_and_every_retained_entry_cites_valid_refs(tmp_path):
    for case_id in ("supported_core", "handles", "carried_and_laundered", "oversized_summary"):
        run = run_case(CASES[case_id], tmp_path, mode="lexical", replay=False)
        episode_id = run.records[0]["episode_id"]
        for event in (r for r in run.records if r["event"] == "compaction" and r["outcome"] == "committed"):
            entries = summary_entries(parse_candidate(json.dumps(event["accepted_summary"])))
            for entry in entries:
                assert entry.src, (case_id, entry.path)
                for ref in entry.src:
                    parsed = parse_ref(ref)
                    assert parsed is not None and parsed[0] == episode_id and parsed[1] <= event["compacted_through_seq"]


# Throughput without semantic drift


def test_a_due_hard_compaction_is_served_before_earlier_waiters():
    pool = SlotPool(1, affinity="work_conserving")
    held = pool.acquire("busy")
    order = []
    threads = []
    for owner, kind, priority in (("a", "agent", 1), ("j", "judge", 1), ("h", "compactor", 0)):
        def take(owner=owner, kind=kind, priority=priority):
            lease = pool.acquire(owner, kind, priority=priority)
            order.append(owner)
            time.sleep(0.01)
            pool.release(lease)
        threads.append(threading.Thread(target=take))
        threads[-1].start()
        while pool.snapshot()["model_waiting"] < len(threads):
            time.sleep(0.001)
    pool.release(held)
    for thread in threads:
        thread.join(5)
    assert order == ["h", "a", "j"]


def test_shared_compaction_on_all_pinned_slots_uses_the_episode_slot_instead_of_deadlocking():
    pool = SlotPool(2, affinity="pinned")
    for owner in ("e1", "e2"):
        pool.release(pool.acquire(owner))  # both slots are now pinned to their episodes
    leases = []
    with ThreadPoolExecutor(2) as workers:
        for future in [workers.submit(pool.acquire, owner, "compactor", 2.0) for owner in ("e1", "e2")]:
            leases.append(future.result(timeout=5))
    assert sorted(lease.slot_id for lease in leases) == [0, 1] and pool.migrations == 0
    for lease in leases:
        pool.release(lease)


def test_a_dedicated_compactor_slot_keeps_compaction_off_agent_slots():
    pool = SlotPool(1, compactor_slots=1, affinity="pinned")
    agent = pool.acquire("e1")
    compactor = pool.acquire("e1", "compactor", 1.0)
    assert (agent.slot_id, compactor.slot_id) == (0, 1)
    pool.release(compactor)
    judge = pool.acquire("e1", "judge", 1.0)
    assert judge.slot_id == 1
    pool.release(judge)
    pool.release(agent)


class LeasedJudge:
    def __init__(self, inner, slots, owner):
        self.inner, self.slots, self.owner = inner, slots, owner

    def judge(self, request):
        with self.slots.lease(self.owner, "judge"):
            return self.inner.judge(request)


class LeasedCompactor:
    def __init__(self, inner, slots, owner):
        self.inner, self.slots, self.owner = inner, slots, owner

    def generate(self, request):
        with self.slots.lease(self.owner, "compactor", priority=request.priority):
            time.sleep(0.08)
            return self.inner.generate(request)


class SlowAgent(CorpusAgent):
    """Model calls that take longer than the CPU work between them, as GPU calls do."""

    def complete(self, *args, **kwargs):
        time.sleep(0.06)
        return super().complete(*args, **kwargs)


def _run(cases, root, scheduler=None, pool=None, seed=None):
    """Run the cases (serially, or through ``scheduler``). ``seed`` reuses another run's catalog identities, so the
    two runs' configurations, episode ids, and epoch ids are the same and only scheduling differs."""
    journals = {}

    def work(case, owner):
        catalog = root / case.case_id / "blobs" / "_catalog" / "catalog.jsonl"
        if seed is not None:
            catalog.parent.mkdir(parents=True)
            header = (seed / case.case_id / "blobs" / "_catalog" / "catalog.jsonl").read_text().splitlines()[0]
            catalog.write_text(header + "\n")
        store = BlobStore(root / case.case_id / "blobs")
        slots = scheduler.slots if scheduler is not None else None
        judge = ScriptedJudge(case, delay_s=0.1 if slots is not None else 0.0)
        compactor = ScriptedCompactor(case)
        if slots is not None:
            judge, compactor = LeasedJudge(judge, slots, owner), LeasedCompactor(compactor, slots, owner)
        context = corpus_session(case, store, "full", compactor=compactor, judge=judge, call_pool=pool)
        agent = SlowAgent(case) if slots is not None else CorpusAgent(case)
        client = scheduler.client(agent, owner, pass_slot=False) if scheduler is not None else agent
        result = run_claimed_episode(root / case.case_id / "journals", client, corpus_registry(case), load_fixture().clone(),
                                     initial_messages(case.charter), context=context)
        journals[case.case_id] = read_journal(result.journal_path)
        return case.case_id

    if scheduler is None:
        for case in cases:
            work(case, case.case_id)
    else:
        scheduler.run_episodes(cases, work, key=lambda case: case.case_id)
    return journals


def _content(records):
    return [comparable(r) for r in records]


@pytest.mark.parametrize(("gpu", "slots", "policy"), [("t4", 2, "shared"), ("t4", 2, "dedicated"), ("l4", 4, "shared"),
                                                       ("l4", 4, "dedicated")])
def test_concurrent_episodes_fill_the_slots_and_keep_summaries_and_event_order_identical(tmp_path, gpu, slots, policy):
    names = ("supported_core", "status_contradiction", "negation", "paraphrase_and_false_reject", "judge_unavailable",
             "carried_and_laundered", "handles", "path_error_contradiction")
    cases = [CASES[name] for name in names]
    serial = _run(cases, tmp_path / "serial")
    candidate = next(c for c in compactor_policy_candidates(slots) if c.policy == policy)
    plan = SchedulerPlan(agent_slots=candidate.agent_slots, compactor_slots=candidate.compactor_slots,
                         affinity="work_conserving", episode_workers=slots + 2)
    pool = ModelCallPool(candidate.judge_workers + 1, queue_bound=4)
    with Scheduler(plan, cpu_executor=lambda: ThreadPoolExecutor(1)) as scheduler:
        concurrent = _run(cases, tmp_path / "concurrent", scheduler, pool, seed=tmp_path / "serial")
        stats = scheduler.slots.stats()
    pool.close()
    for name in names:
        assert _content(serial[name]) == _content(concurrent[name]), name
    assert stats["max_busy"] == plan.usable_slots  # every slot was in use at some point
    assert stats["kind_leases"]["judge"] > 0 and stats["kind_leases"]["compactor"] >= len(names)
    assert pool.stats["max_waiting"] <= pool.queue_bound and pool.stats["completed"] == pool.stats["submitted"]


def test_the_compactor_policy_candidates_and_selection():
    assert [c.policy for c in compactor_policy_candidates(1)] == ["shared"]
    t4 = compactor_policy_candidates(2)
    assert [(c.policy, c.agent_slots, c.compactor_slots) for c in t4] == [("shared", 2, 0), ("dedicated", 1, 1)]
    measured = [{"policy": t4[0].as_dict(), "tasks_per_minute": 10.0, "correct": True},
                {"policy": t4[1].as_dict(), "tasks_per_minute": 12.0, "correct": False}]
    assert select_compactor_policy(measured)["selected"]["policy"] == "shared"  # an incorrect run never wins
    measured[1]["correct"] = True
    assert select_compactor_policy(measured)["selected"]["policy"] == "dedicated"
    measured[1]["tasks_per_minute"] = 10.0
    assert select_compactor_policy(measured)["selected"]["policy"] == "shared"  # ties keep the shared policy
    assert select_compactor_policy([{**m, "correct": False} for m in measured])["selected"] is None


def test_candidates_are_shared_only_across_the_declared_support_ablation(tmp_path):
    from tidemark.compaction import CachingCompactor, CandidateCache

    case = CASES["supported_core"]
    cache = CandidateCache()
    with pytest.raises(ValueError):
        CachingCompactor(ScriptedCompactor(case), cache, model="m", ablation="task_success")

    class Never:
        def generate(self, request):
            raise AssertionError("the unchecked mode must reuse the checked mode's candidate")

    events = {}
    for mode, inner in (("lexical", ScriptedCompactor(case)), ("structural", Never())):
        store = BlobStore(tmp_path / mode / "blobs")
        context = corpus_session(case, store, mode, compactor=CachingCompactor(inner, cache, model="m", ablation="support_check"))
        result = run_claimed_episode(tmp_path / mode / "journals", CorpusAgent(case), corpus_registry(case), load_fixture().clone(),
                                     initial_messages(case.charter), context=context)
        events[mode] = (result.episode_id, next(r for r in read_journal(result.journal_path) if r["event"] == "compaction"))
    (checked_id, checked), (unchecked_id, unchecked) = events["lexical"], events["structural"]
    assert checked_id != unchecked_id and cache.hits == 1
    assert "origin" not in checked["usage"] and unchecked["usage"]["origin"] == "cache"
    assert all(ref.startswith(unchecked_id + ":") for r in unchecked["entry_results"] for ref in r["src"])
    assert [r["entry_path"] for r in checked["entry_results"]] == [r["entry_path"] for r in unchecked["entry_results"]]
