"""M0 baselines: declarations and scope labels, per-profile broker construction with grammar and thinking, recorded replies,
six-mode cohort runs with exact K=5 pairing, record-only summaries with listed exclusions, infrastructure outside agent
denominators, resume and Drive restore, no-effect replay, tamper detection, and hand-computed estimators."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

from plumbline.stats import TaskCount, pass_at_1, pass_hat_k
from tidemark.scheduler import SchedulerPlan
from whetstone.eval.baselines import (
    M0Declaration,
    build_cohort_run,
    cohort_broker_factory,
    m0_summary,
    pairing,
    render_m0_markdown,
    restore_cohort,
    run_m0_cohort,
    thinking_reference,
    write_m0_report,
)
from whetstone.eval.contract_gate import CountingReference, gate_broker
from whetstone.manifest import WhetstoneManifestMismatch
from whetstone.profiles import NonThinkingRenderer, ThinkingUnsupported, cohort, load_lock
from whetstone.replay import RecordedLlamaClient, read_model_calls, replay_run, request_sha256, verify_evidence
from whetstone.runtime import WhetstoneRuntime

ROOT = Path(__file__).resolve().parent.parent
LOCK = load_lock()
TASKS = ("wp_lin_status_01", "wp_lin_sandbox_count_01")
MODES = ("react", "dag")
COHORTS = ("base4b-grammar", "base8b-nothink-grammar", "base8b-think-nogrammar")


@lru_cache(maxsize=1)
def identities():
    from plumbline.suite import load_suite
    from whetstone.holdouts import load_gate, load_holdout

    return load_suite(), load_holdout(), load_gate()


def runtime(workers=2):
    plan = SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=2, episode_workers=workers, prefetch_depth=1)
    return WhetstoneRuntime(plan, cpu_executor=lambda: ThreadPoolExecutor(1))


def build(declaration, cohort_id, root, *, block_size=2):
    suite, holdout, gate = identities()
    return build_cohort_run(declaration, cohort_id, suite=suite, lock=LOCK, holdout=holdout, gate=gate, root=root,
                            block_size=block_size, serving={}, scheduler={}, evidence_class="cpu_control",
                            code={"identity": "whetstone-baseline-tests"})


def test_the_declaration_is_identical_across_cohorts_and_labels_subsets():
    suite = identities()[0]
    full = M0Declaration("l4", "wide", "pinned", tuple(task.task_id for task in suite.tasks))
    scope = full.scope(suite)
    assert scope["label"] == "full_m0" and scope["episodes_per_cohort"] == 36 * 6 * 5 and full.trials == 5
    assert full.as_dict()["seeds"] == [0, 1, 2, 3, 4]
    assert full.run_id("base8b-think-nogrammar") == "ws1-m0-base8b-think-nogrammar-l4-wide"
    configs = [full.run_config(item, block_size=4) for item in full.cohorts]
    assert len({(c.task_ids, c.modes, c.trials, c.order_seed) for c in configs}) == 1
    assert full.max_tokens_for(cohort("base4b-grammar")) == 512 and full.max_tokens_for(cohort("base8b-think-nogrammar")) == 2048
    small = M0Declaration("t4", "wide", "work_conserving", TASKS, modes=MODES, trials=5, cohorts=COHORTS[:2])
    scope = small.scope(suite)
    assert scope["label"] == "declared_subset" and scope["omitted_modes"] == ["plan_solve", "rewoo", "adapt", "waypoint"]
    assert scope["omitted_cohorts"] == ["base4b-nogrammar", "base8b-nothink-nogrammar", "base8b-think-nogrammar"]
    assert small.run_id("base4b-grammar").endswith("-wc")
    assert M0Declaration("t4", "wide", "pinned", tuple(t.task_id for t in suite.tasks), trials=4).scope(suite)["label"] == \
        "declared_subset"
    with pytest.raises(Exception, match="not declared"):
        M0Declaration("t4", "wide", "pinned", TASKS, cohorts=("base4b-think",))
    with pytest.raises(ValueError, match="duplicates"):
        M0Declaration("t4", "wide", "pinned", TASKS, cohorts=("base4b-grammar", "base4b-grammar"))
    with pytest.raises(KeyError):
        small.run_id("base8b-think-nogrammar")


def test_cohort_runs_share_tasks_seeds_and_decoding_and_differ_only_in_model(tmp_path):
    declaration = M0Declaration("t4", "wide", "pinned", TASKS, modes=MODES, trials=5, cohorts=COHORTS)
    runs = {item: build(declaration, item, tmp_path / item) for item in COHORTS}
    student, teacher = runs["base4b-grammar"].experiment, runs["base8b-nothink-grammar"].experiment
    assert student.task_ids == teacher.task_ids and student.seeds == teacher.seeds == (0, 1, 2, 3, 4)
    assert student.generation == teacher.generation and student.model != teacher.model
    assert student.model["profile"] == "qwen3-4b-instruct-2507" and student.model["renderer"] == "non_thinking_guard"
    assert teacher.model["renderer"] == "canonical"
    assert student.experiment_config_sha256 == teacher.experiment_config_sha256  # decoding and config identical
    assert runs["base8b-think-nogrammar"].experiment.generation["agent"]["enable_thinking"] is True
    assert runs["base8b-think-nogrammar"].max_tokens == 2048
    assert set(runs["base4b-grammar"].mode_manifests) == set(MODES)
    assert runs["base4b-grammar"].mode_manifests["react"].evidence == "cpu_scripted_control_plane"


class FakeLlama:
    def __init__(self):
        self.prompts = []

    def complete(self, prompt, **settings):
        self.prompts.append((prompt, settings))
        return {"content": "Done.", "tokens_evaluated": 1, "tokens_predicted": 1, "stop": True}


class Spec:
    def __init__(self, mode="react", episode_id="pl_000000000000000000000001", seed=3, task_id="wp_lin_status_01"):
        self.mode, self.episode_id, self.seed, self.task_id = mode, episode_id, seed, task_id


class Renderer:
    tokenizer = None

    def __init__(self):
        self.kwargs = []

    def render(self, messages, tools=(), **kwargs):
        self.kwargs.append(kwargs)
        return json.dumps({"messages": messages})


def test_per_profile_brokers_carry_the_profile_renderer_grammar_thinking_and_seed(tmp_path):
    llama = FakeLlama()
    renderer = Renderer()
    with runtime() as phase:
        broker = cohort_broker_factory("base4b-grammar", llama, renderer, runtime=phase, max_tokens=512,
                                       slot_context=16384, record_root=tmp_path / "calls")(Spec())
        client = broker.react_client_factory(None, "clean", "owner")
        settings = client.settings()
        assert settings["profile"] == "qwen3-4b-instruct-2507" and settings["model"] == "Qwen/Qwen3-4B-Instruct-2507"
        assert settings["use_grammars"] is True and settings["enable_thinking"] is False and settings["seed"] == 3
        assert isinstance(client.service.renderer, NonThinkingRenderer)
        assert isinstance(client.service.client, RecordedLlamaClient)
        assert broker.react_client_factory.pass_slot is True and broker.runtime is phase.waypoint
        turn = client.complete([{"role": "user", "content": "status?"}], [])
        assert turn.content == "Done." and renderer.kwargs == [{}]  # enable_thinking never reaches the template
        service = broker.plan_service_factory(None, "planner")
        assert service.use_grammars is True and service.profile.name == "qwen3-4b-instruct-2507"
        subtask = broker.subtask_client_factory(None, None, None, "node")
        assert subtask.settings()["enable_thinking"] is False
        think = cohort_broker_factory("base8b-think-nogrammar", llama, renderer, runtime=phase,
                                      max_tokens=2048)(Spec(seed=1))
        think_settings = think.react_client_factory(None, "clean", "owner").settings()
        assert think_settings["profile"] == "qwen3" and think_settings["use_grammars"] is False
        assert think_settings["enable_thinking"] is True
        assert think.plan_service_factory(None, "planner").use_grammars is False
        nogrammar = cohort_broker_factory("base4b-nogrammar", llama, renderer, runtime=phase)(Spec())
        assert nogrammar.react_client_factory(None, "clean", "o").settings()["enable_thinking"] is False
    with pytest.raises(ThinkingUnsupported):
        NonThinkingRenderer(renderer).render([], [], enable_thinking=True)


def test_recorded_replies_are_served_by_request_hash_and_occurrence_before_live_calls(tmp_path):
    from toolsmith.backends import CompletionTruncatedError

    class Live:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt, **settings):
            self.calls += 1
            if prompt == "long":
                raise CompletionTruncatedError({"content": "cut", "stop": True})
            return {"content": f"reply {self.calls}"}

    path = tmp_path / "pl_x.jsonl"
    PROMPT = "<|im_start|>user status of ord_2002?<|im_end|>"
    live = Live()
    first = RecordedLlamaClient(live, path)
    assert first.complete(PROMPT, seed=1, id_slot=0)["content"] == "reply 1"
    assert first.complete(PROMPT, seed=1, id_slot=1)["content"] == "reply 2"  # second occurrence of the same request
    with pytest.raises(CompletionTruncatedError):
        first.complete("long", seed=1)
    resumed = RecordedLlamaClient(live, path)
    assert resumed.complete(PROMPT, seed=1, id_slot=5)["content"] == "reply 1"  # slot ids are not identity
    assert resumed.complete(PROMPT, seed=1)["content"] == "reply 2"
    with pytest.raises(CompletionTruncatedError):
        resumed.complete("long", seed=1)
    assert live.calls == 3 and resumed.served == 3 and resumed.live == 0
    assert resumed.complete(PROMPT, seed=1)["content"] == "reply 4" and resumed.live == 1  # a new occurrence goes live
    assert resumed.complete(PROMPT, seed=2)["content"] == "reply 5"  # different settings, different request
    assert PROMPT not in path.read_text()  # prompts are never stored, only their hashes
    path.write_text(path.read_text() + '{"torn"')  # a killed process's torn last line is tolerated
    assert RecordedLlamaClient(live, path).complete(PROMPT, seed=1)["content"] == "reply 1"
    assert request_sha256('{"id": "call_0123456789abcdef01234567"}', {}) == \
        request_sha256('{"id": "call_aaaaaaaaaaaaaaaaaaaaaaaa"}', {})


def test_the_thinking_stand_in_emits_an_empty_think_block_for_the_parser():
    suite = identities()[0]
    plain, thinking = thinking_reference(False), thinking_reference(True)
    task = suite.source_task("wp_lin_status_01")
    prompt = json.dumps({"messages": [{"role": "user", "content": task.goal}], "tools": []})
    assert not plain(task).complete(prompt)["content"].startswith("<think>")
    assert thinking(task).complete(prompt)["content"].startswith("<think>\n\n</think>")


@pytest.fixture(scope="module")
def m0(tmp_path_factory):
    """Three cohorts over two tasks (one sandbox task the CPU path cannot run), react and dag, K=5, on one runtime."""
    suite = identities()[0]
    root = tmp_path_factory.mktemp("whetstone-m0")
    declaration = M0Declaration("t4", "wide", "pinned", TASKS, modes=MODES, trials=5, cohorts=COHORTS)
    roots, summaries, counters = {}, {}, {}
    with runtime() as phase:
        for item in COHORTS:
            run = build(declaration, item, root / declaration.run_id(item), block_size=phase.plan.workers)
            counters[item] = CountingReference(suite, cohort(item).thinking)
            summaries[item] = run_m0_cohort(run, suite=suite, runtime=phase, drive_dir=root / "drive" / run.run_id,
                                            log=lambda message: None,
                                            broker_for=gate_broker(item, ROOT, suite=suite, run=run, runtime=phase,
                                                                   counter=counters[item]))
            roots[item] = run.root
        stats = phase.stats()
    return root, declaration, roots, summaries, counters, stats


def test_cohort_runs_commit_every_declared_episode_with_exclusions_listed(m0):
    root, declaration, roots, summaries, counters, stats = m0
    for item, summary in summaries.items():
        assert summary["passed"] and summary["evidence_class"] == "cpu_control"
        assert summary["evidence"] == "cpu_control_plane_not_a_model_result"
        assert summary["episodes"] == {"declared": 20, "committed": 20, "pending": 0}
        assert summary["statuses"] == {"passed": 10, "unsupported": 10}  # the sandbox task needs a proven backend
        assert summary["per_mode"]["react"]["agent_denominator"] == 5
        assert len(summary["listed"]["unsupported"]) == 10 and summary["replay"]["ok"]
        assert summary["grades"]["grades"] == 20 and summary["mirror"]["durable"] and summary["whetstone_mirror"]["durable"]
        assert summary["recorded_model_calls"]["episodes"] == 5  # react episodes on the store task
        assert verify_evidence(roots[item])["ok"]
    assert sum(stats["model_calls_by_purpose"].values()) > 0 and stats["slots"]["leases"] > 0


def test_the_record_only_summary_has_exact_k5_pairs_listed_exclusions_and_a_control_label(m0, tmp_path):
    root, declaration, roots, summaries, counters, stats = m0
    suite = identities()[0]
    summary = m0_summary(roots, suite, declaration=declaration, bootstrap_iterations=200)
    assert summary["evidence_class"] == "cpu_control" and summary["report_kind"] == "cpu_control_report"
    assert summary["scope"]["label"] == "declared_subset"
    student = summary["cohorts"]["base4b-grammar"]
    assert student["committed_episodes"] == student["declared_episodes"] == 20
    assert student["agent_denominator"] == 10 and len(student["excluded"]) == 10
    assert {row["status"] for row in student["excluded"]} == {"unsupported"}
    react = student["modes"]["react"]
    assert react["valid_trials"] == 5 and react["pass@1"]["value"] == 1.0
    assert set(react["pass^k"]) == {f"pass^{k}" for k in range(1, 6)} and react["pass^k"]["pass^5"]["value"] == 1.0
    assert react["excluded"] and react["excluded"][0]["reason"] == "excluded:unsupported"
    pairs = summary["pairs"]["nothink/grammar"]
    assert (pairs["a"], pairs["b"]) == ("base8b-nothink-grammar", "base4b-grammar")
    for mode in MODES:
        item = pairs["modes"][mode]
        assert item["exact_k"] and item["tasks_with_all_k_paired"] == 1 and item["pairs"] == 5
        assert len(item["non_agent"]) == 5  # the unsupported sandbox cells pair by key but never enter a difference
    assert summary["pairs"]["nothink/nogrammar"]["status"] == "not_run"
    assert summary["unpaired_cohorts"] == ["base8b-think-nogrammar"]
    markdown = render_m0_markdown(summary)
    assert "not model results" in markdown and "declared_subset" in markdown and "| base4b-grammar | react | 5 |" in markdown
    paths = write_m0_report(summary, tmp_path / "report")
    assert json.loads(paths["summary"].read_text())["report_kind"] == "cpu_control_report"
    missing = m0_summary({"base4b-grammar": roots["base4b-grammar"]}, suite, declaration=declaration,
                         bootstrap_iterations=50)
    assert missing["cohorts"]["base8b-nothink-grammar"]["status"] == "not_run"


def test_replay_is_model_free_effect_free_and_tampering_fails_at_the_exact_field(m0, tmp_path):
    root, declaration, roots, summaries, counters, stats = m0
    suite = identities()[0]
    calls = sum(sum(counter.calls.values()) for counter in counters.values())
    for item in COHORTS:
        result = replay_run(roots[item], suite)
        assert result["ok"] and not any(result["effects"].values()) and result["grades"]["ok"]
    assert sum(sum(counter.calls.values()) for counter in counters.values()) == calls  # replay made no model call
    copy = tmp_path / "copy"
    shutil.copytree(roots["base4b-grammar"], copy)
    record = sorted((copy / "records").glob("pl_*.json"))[0]
    value = json.loads(record.read_text())
    value["status"] = "failed"
    record.write_text(json.dumps(value))
    result = replay_run(copy, suite)
    assert not result["ok"] and result["first_difference"].startswith("queue:")
    copy2 = tmp_path / "copy2"
    shutil.copytree(roots["base4b-grammar"], copy2)
    calls_file = sorted((copy2 / "model_calls").glob("*.jsonl"))[0]
    calls_file.write_text(calls_file.read_text().replace("\"truncated\": false", "\"truncated\": true", 1))
    result = replay_run(copy2, suite)
    assert not result["ok"] and result["evidence"]["field"] == f"model_calls/{calls_file.name}"


def test_a_changed_declaration_refuses_to_resume_the_same_run(m0):
    root, declaration, roots, summaries, counters, stats = m0
    suite = identities()[0]
    changed = replace(declaration, max_tokens=256)
    run = build(changed, "base4b-grammar", roots["base4b-grammar"])
    with runtime() as phase:
        with pytest.raises(WhetstoneManifestMismatch) as raised:
            run_m0_cohort(run, suite=suite, runtime=phase, broker_for=lambda spec: None, log=lambda message: None)
    assert raised.value.field.startswith("generation.agent.max_tokens")


def test_interrupted_runs_resume_with_recorded_replies_and_a_drive_restore_makes_no_call(tmp_path):
    from plumbline.runner import SimulatedCrash

    suite = identities()[0]
    declaration = M0Declaration("t4", "wide", "pinned", ("wp_lin_status_01",), modes=("react",), trials=2,
                                cohorts=("base8b-nothink-grammar",))
    run_id = declaration.run_id("base8b-nothink-grammar")
    drive = tmp_path / "drive" / run_id
    counter = CountingReference(suite, False)
    fired = []

    def crash(point, spec):
        if point == "after_agent" and not fired:
            fired.append(point)
            raise SimulatedCrash(point)

    with runtime(workers=1) as phase:
        run = build(declaration, "base8b-nothink-grammar", tmp_path / "local" / run_id, block_size=1)
        broker = gate_broker("base8b-nothink-grammar", ROOT, suite=suite, run=run, runtime=phase, counter=counter)
        with pytest.raises(SimulatedCrash):
            run_m0_cohort(run, suite=suite, runtime=phase, broker_for=broker, drive_dir=drive, crash=crash,
                          log=lambda message: None)
        before = Counter(counter.calls)
        resumed = run_m0_cohort(run, suite=suite, runtime=phase, broker_for=broker, drive_dir=drive,
                                log=lambda message: None)
    crashed_episode = next(key for key in before)
    assert resumed["passed"] and resumed["statuses"] == {"passed": 2}
    assert counter.calls[crashed_episode] == before[crashed_episode]  # its replies were served, never requested again
    assert sum(read_model_calls(run.root).values()) == sum(counter.calls.values())
    restored_root = tmp_path / "restored" / run_id
    restored = restore_cohort(drive, restored_root)
    assert restored["committed"] == 2 and restored["whetstone_files"] >= 2
    assert restore_cohort(drive, restored_root) is None  # never over an existing experiment
    again_counter = CountingReference(suite, False)
    with runtime(workers=1) as phase:
        again_run = replace(run, root=restored_root)
        again = run_m0_cohort(again_run, suite=suite, runtime=phase, log=lambda message: None,
                              broker_for=gate_broker("base8b-nothink-grammar", ROOT, suite=suite, run=again_run,
                                                     runtime=phase, counter=again_counter))
    assert again["passed"] and not again_counter.calls and replay_run(restored_root, suite)["ok"]


def test_infrastructure_failures_are_bounded_retried_and_never_enter_an_agent_denominator(tmp_path):
    import httpx

    from plumbline.eval.runner import EchoRenderer

    suite = identities()[0]
    declaration = M0Declaration("t4", "wide", "pinned", ("wp_lin_status_01",), modes=("react",), trials=1,
                                cohorts=("base4b-grammar",))

    class Down:
        calls = 0

        def complete(self, prompt, **settings):
            Down.calls += 1
            raise httpx.ConnectError("connection refused")

    with runtime(workers=1) as phase:
        run = build(declaration, "base4b-grammar", tmp_path / declaration.run_id("base4b-grammar"), block_size=1)
        broker = cohort_broker_factory("base4b-grammar", Down(), EchoRenderer(), runtime=phase, max_tokens=512,
                                       pass_slot=False)
        summary = run_m0_cohort(run, suite=suite, runtime=phase, broker_for=broker, max_attempts=2,
                                log=lambda message: None)
    assert summary["statuses"] == {"infrastructure_retries_exhausted": 1}
    assert summary["attempts"]["total"] == 2 and summary["per_mode"]["react"]["agent_denominator"] == 0
    report = m0_summary({"base4b-grammar": run.root}, suite, declaration=declaration, bootstrap_iterations=50)
    cohort_summary = report["cohorts"]["base4b-grammar"]
    assert cohort_summary["agent_denominator"] == 0 and cohort_summary["excluded"][0]["status"] == \
        "infrastructure_retries_exhausted"
    assert cohort_summary["modes"]["react"]["pass@1"]["value"] is None


def test_hand_computed_estimators_and_clustered_pairing():
    counts = [TaskCount("t1", "store.refunds", 5, 3), TaskCount("t2", "store.notes", 5, 5)]
    assert pass_hat_k(counts, 2)["value"] == pytest.approx((3 / 10 + 1.0) / 2)  # C(3,2)/C(5,2) = 0.3
    assert pass_hat_k(counts, 5)["value"] == pytest.approx(0.5)
    assert pass_at_1(counts)["value"] == pytest.approx((0.6 + 1.0) / 2)

    def row(task, trial, success, episode, cluster="store.refunds", exclusion=None, mode="react"):
        return {"task_id": task, "trial": trial, "success": success, "episode_id": episode, "cluster": cluster,
                "exclusion": exclusion, "mode": mode,
                "key": {"suite_sha256": "s", "task_id": task, "condition_id": "clean", "condition_hash": "h",
                        "trial": trial, "seed": trial}}

    a = [row("t1", trial, True, f"a{trial}") for trial in range(5)]
    b = [row("t1", trial, trial != 4, f"b{trial}") for trial in range(4)] + [row("t2", 0, True, "b-extra")]
    result = pairing(a, b, trials=5)["react"]
    assert result["pairs"] == 4 and result["unpaired_a"] == ["a4"] and result["unpaired_b"] == ["b-extra"]
    assert result["exact_k"] is False and result["tasks_with_all_k_paired"] == 0
    full = pairing(a, [row("t1", trial, True, f"c{trial}") for trial in range(5)], trials=5)["react"]
    assert full["exact_k"] and full["tasks_with_all_k_paired"] == 1
