"""The seven-mode runner: paired rows, units and order, claims and resume, failures, cache state, and the CPU gate."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from steadyhand.journal import comparable, read_journal
from steadyhand.types import ModelTurn, TurnKind
from tidemark.eval.ablation_gate import cpu_run, eval_gate
from tidemark.eval.datasets import load_memory_dataset, load_suite, memory_dataset_sha256, suite_sha256
from tidemark.eval.runner import (
    MODES,
    AblationMismatch,
    ColdStartClient,
    RowConfigMismatch,
    RowFactory,
    RunUnit,
    SchedulerChanged,
    SuiteProbe,
    assert_paired_rows,
    balanced_order,
    load_results,
    load_unit_result,
    plan_ablation,
    restore_run,
    row_config,
    row_config_sha256,
    run_ablation,
    unit_id,
    unit_namespace,
)
from tidemark.eval.suite_agents import SuiteScriptedAgent, cpu_controls, cpu_parts

TASKS = ("tm7_memory_courier_n05", "tm_file_path_n05")


@pytest.fixture(scope="module")
def suite():
    return load_suite()


@pytest.fixture(scope="module")
def factory(suite, tmp_path_factory):
    inits, _ = load_memory_dataset()
    root = tmp_path_factory.mktemp("rows")
    return RowFactory(suite, cpu_controls(), cpu_parts(root, suite, inits=inits))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    return cpu_run(tmp_path_factory.mktemp("cpu-run"), TASKS, run_id="runner-test")


def configs(factory, task, run_id="r"):
    return {mode: row_config(factory, mode, task, unit_namespace(run_id, mode, task.task_id, 0)) for mode in MODES}


def test_rows_differ_only_in_their_declared_feature(factory, suite):
    task = next(t for t in suite if t.task_id == "tm7_memory_courier_n05")
    rows = configs(factory, task)
    report = assert_paired_rows(rows)
    assert report["sliding_window"] == ["context.strategy", "context.window_turns"]
    assert all(key.startswith(("context.observations", "tools", "policy.tools")) for key in report["shaped"])
    assert {key.split(".")[1] for key in report["compact_unchecked"]} == {"compaction", "overflow"}
    assert report["compact_checked"] and all(key.startswith(("context.compaction.check_mode", "context.compaction.judge"))
                                             for key in report["compact_checked"])
    assert any(key.startswith("context.memory") for key in report["memory"])
    assert assert_paired_rows({mode: rows[mode] for mode in ("shaped", "memory")})  # skipped rows' features accumulate
    broken = json.loads(json.dumps(rows))
    broken["shaped"]["context"]["max_tokens"] = 999
    with pytest.raises(RowConfigMismatch, match="outside its feature"):
        assert_paired_rows(broken)
    broken = json.loads(json.dumps(rows))
    broken["memory"]["controls"]["recovery"] = "raw_error"
    with pytest.raises(RowConfigMismatch, match="shared controls"):
        assert_paired_rows(broken)
    broken = json.loads(json.dumps(rows))
    broken["compact_checked"]["context"]["compaction"]["keep_recent_turns"] = 7
    with pytest.raises(RowConfigMismatch):
        assert_paired_rows(broken)


def test_a_rows_identity_does_not_depend_on_the_probe_task(factory, suite):
    """Unit-specific values (memory set, lineage, retrieval plan, store namespace) never enter a row's identity, so a
    memory task and a task with no memory set give every row the same hash."""
    with_memory = next(t for t in suite if t.task_id == "tm7_memory_courier_n05")
    without = next(t for t in suite if t.task_id == "tm_file_path_n05")
    assert with_memory.memory_init and not without.memory_init
    a = {mode: row_config_sha256(config) for mode, config in configs(factory, with_memory, run_id="a").items()}
    b = {mode: row_config_sha256(config) for mode, config in configs(factory, without, run_id="b").items()}
    assert a == b and len(set(a.values())) == len(MODES)


def test_the_sliding_window_keeps_k_turns_and_appears_in_identity_only_when_set():
    from tidemark.baseline import SlidingWindow
    from tidemark.eval.suite_agents import chatml_render
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig

    tokenizer = RegexTokenizer()
    config = ContextConfig(slot_context=8192, max_tokens=128, strategy="sliding_window", window_turns=2, tokenizer=tokenizer.identity())
    assert config.as_dict()["window_turns"] == 2 and "window_turns" not in ContextConfig(slot_context=8192, max_tokens=128).as_dict()
    with pytest.raises(ValueError):
        ContextConfig(slot_context=8192, max_tokens=128, strategy="sliding_window")
    history = [{"role": "system", "content": "s"}, {"role": "user", "content": "goal"}]
    for index in range(5):
        history += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"c{index}", "type": "function",
                                                                           "function": {"name": "get_order", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": f"c{index}", "content": f"result {index}"}]
    rendered = SlidingWindow(config, render=chatml_render, tokenizer=tokenizer).render(history, step=5, tools=[], initial_count=2)
    assert [m.get("content") for m in rendered.messages if m["role"] == "tool"] == ["result 2", "result 3", "result 4"]


def test_the_order_is_a_balanced_latin_square_and_unit_ids_cover_identity(suite):
    tasks = sorted(suite, key=lambda t: t.task_id)[:7]
    order = balanced_order(tasks, MODES, seed=2)
    positions = {mode: set() for mode in MODES}
    for index in range(7):
        for position, item in enumerate(order[index * 7:(index + 1) * 7]):
            positions[item.mode].add(position)
    assert all(found == set(range(7)) for found in positions.values())
    assert order == balanced_order(list(reversed(tasks)), MODES, seed=2)
    unit = RunUnit("t", "base", "memory")
    base = dict(dataset_sha256="d", row_sha256="r", model_identity="m", server_identity="s")
    ids = {unit_id(unit, **base), unit_id(replace(unit, mode="shaped"), **base), unit_id(unit, **{**base, "row_sha256": "r2"}),
           unit_id(unit, **{**base, "dataset_sha256": "d2"}), unit_id(unit, **{**base, "model_identity": "m2"})}
    assert len(ids) == 5


def test_a_cpu_run_scores_every_unit_with_separate_task_and_evidence_scores(run):
    results = run["results"]
    assert len(results) == len(TASKS) * len(MODES) == len(run["planned"])
    by = {(r["task_id"], r["mode"]): r for r in results}
    assert by[("tm7_memory_courier_n05", "memory")]["task_success"] is True
    assert by[("tm7_memory_courier_n05", "memory")]["evidence"][0]["class"] == "memory_retrieved"
    assert by[("tm7_memory_courier_n05", "shaped")]["evidence"][0]["class"] == "missing"
    for record in results:
        assert record["record_sha256"] and record["journal"] and record["initial_cache_state"]["declared"] == "inherited"
        assert (Path(run["root"]) / "run" / "journals" / record["journal"]).exists()
    assert [r["order_index"] for r in results] == sorted(r["order_index"] for r in results)


def test_resume_reruns_nothing_refuses_another_spec_and_never_trusts_a_torn_result(run):
    root = Path(run["root"]) / "run"
    calls = {"n": 0}

    class Counting(SuiteScriptedAgent):
        def complete(self, messages, tools, **options):
            calls["n"] += 1  # model calls, not client constructions
            return super().complete(messages, tools, **options)

    def counting(task, owner, unit):
        return Counting(task)

    run_ablation(run["spec"], run["planned"], run["tasks"], run["factory"], run_dir=root, client_factory=counting)
    assert calls["n"] == 0
    for field, value in (("dataset_sha256", "0" * 64), ("modes", ("shaped",)), ("controls", {**run["spec"].controls, "max_tokens": 1})):
        with pytest.raises(AblationMismatch):
            run_ablation(replace(run["spec"], **{field: value}), run["planned"], run["tasks"], run["factory"], run_dir=root,
                         client_factory=counting)
    victim = run["results"][3]
    path = root / "units" / f"{victim['unit_id']}.json"
    original = path.read_text(encoding="utf-8")
    path.write_text(original[:-30], encoding="utf-8")  # torn
    assert load_unit_result(path, expected_unit_id=victim["unit_id"]) is None
    run_ablation(run["spec"], run["planned"], run["tasks"], run["factory"], run_dir=root, client_factory=counting)
    assert calls["n"] == 0  # the completed episode is re-scored from its journal, never run again
    assert load_unit_result(path, expected_unit_id=victim["unit_id"])["outcome"] == victim["outcome"]


def test_an_interrupted_unit_resumes_from_its_journal(run):
    root = Path(run["root"]) / "run"
    victim = next(r for r in run["results"] if r["mode"] == "shaped")
    journal = root / "journals" / victim["journal"]
    original = [comparable(record) for record in read_journal(journal)]
    lines = journal.read_text(encoding="utf-8").splitlines(keepends=True)
    journal.write_text("".join(lines[: len(lines) // 2]), encoding="utf-8")
    manifest_path = journal.with_name(journal.name.replace(".jsonl", ".manifest.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["completed"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (root / "units" / f"{victim['unit_id']}.json").unlink()
    results = run_ablation(run["spec"], run["planned"], run["tasks"], run["factory"], run_dir=root,
                           client_factory=lambda task, owner, unit: SuiteScriptedAgent(task))
    resumed = next(r for r in results if r["unit_id"] == victim["unit_id"])
    assert resumed["resumed_from_seq"] == len(lines) // 2 and resumed["outcome"] == victim["outcome"]
    assert [comparable(record) for record in read_journal(journal)] == original


def test_restore_copies_complete_units_and_skips_torn_ones(run, tmp_path):
    drive = tmp_path / "drive"
    shutil.copytree(Path(run["root"]) / "run", drive)
    torn = next((drive / "units").glob("u_*.json"))
    torn.write_text(torn.read_text(encoding="utf-8")[:50], encoding="utf-8")
    copied = restore_run(drive, tmp_path / "local")
    assert copied["skipped"] == 1 and copied["units"] == len(run["results"]) - 1
    assert len(load_results(tmp_path / "local")) == len(run["results"]) - 1


class FlakyAgent(SuiteScriptedAgent):
    """The first episode attempt's first call fails like a dead backend (infrastructure)."""

    failed: set = set()

    def complete(self, messages, tools, **options):
        if self.task.task_id not in self.failed:
            self.failed.add(self.task.task_id)
            return ModelTurn(kind=TurnKind.FATAL_ERROR, assistant_message=None, tool_calls=(), content=None,
                             reasoning_content=None, prompt_tokens=0, completion_tokens=0, error_code="backend_timeout")
        return super().complete(messages, tools, **options)


def test_infrastructure_aborts_are_retried_and_context_failures_are_not(suite, tmp_path):
    inits, queries = load_memory_dataset()
    tasks = [t for t in suite if t.task_id == "tm_file_path_n05"]
    factory = RowFactory(suite, cpu_controls(), cpu_parts(tmp_path, suite, inits=inits))
    spec, planned = plan_ablation("flaky", tasks, factory, modes=("naive_truncate",), dataset_sha256=suite_sha256(suite),
                                  memory_dataset_sha256=memory_dataset_sha256(inits, queries))
    FlakyAgent.failed = set()
    results = run_ablation(spec, planned, tasks, factory, run_dir=tmp_path / "run", client_factory=lambda t, o, u: FlakyAgent(t))
    assert results[0]["attempt"] == 2 and results[0]["outcome"] == "success"
    history = [json.loads(line) for line in (tmp_path / "run" / "results.jsonl").read_text().splitlines()]
    assert [r["outcome"] for r in history if r["event"] == "unit_scored"] == ["infrastructure", "success"]
    tiny = RowFactory(suite, cpu_controls(slot_context=4096, soft_limit=None), cpu_parts(tmp_path / "tiny", suite, inits=inits))
    blob = [t for t in suite if t.task_id == "tm7_blob_awb_n05"]
    spec, planned = plan_ablation("tiny", blob, tiny, modes=("naive_truncate",), dataset_sha256=suite_sha256(suite),
                                  memory_dataset_sha256=memory_dataset_sha256(inits, queries))
    calls = {"n": 0}

    def counting(task, owner, unit):
        calls["n"] += 1
        return SuiteScriptedAgent(task)

    (result,) = run_ablation(spec, planned, blob, tiny, run_dir=tmp_path / "tiny-run", client_factory=counting)
    assert result["outcome"] == "did_not_fit" and result["attempt"] == 1 and calls["n"] == 1 and result["task_success"] is None


def test_cold_start_erases_the_leased_slot_and_records_failures():
    erased = []

    class Inner:
        def settings(self):
            return {}

        def complete(self, messages, tools, **options):
            return "turn"

    client = ColdStartClient(Inner(), erased.append)
    assert client.complete([], [], id_slot=1) == "turn" and client.complete([], [], id_slot=1) == "turn"
    assert erased == [1] and client.erased == {"verified": True, "slot": 1}

    def broken(slot):
        raise RuntimeError("501 erase unsupported")

    failing = ColdStartClient(Inner(), broken)
    failing.complete([], [], id_slot=0)
    assert failing.erased["verified"] is False and "501" in failing.erased["detail"]
    unleased = ColdStartClient(Inner(), erased.append)
    unleased.complete([], [])
    assert unleased.erased["verified"] is False


def test_the_frozen_scheduler_is_checked_and_the_probe_delegates_hooks(suite, factory, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from tidemark.scheduler import Scheduler, SchedulerPlan

    inits, queries = load_memory_dataset()
    tasks = [t for t in suite if t.task_id == "tm_file_path_n05"]
    spec, planned = plan_ablation("frozen", tasks, factory, modes=("naive_truncate",), dataset_sha256=suite_sha256(suite),
                                  memory_dataset_sha256=memory_dataset_sha256(inits, queries))
    scheduler = Scheduler(SchedulerPlan(agent_slots=2), cpu_executor=lambda: ThreadPoolExecutor(1))
    try:
        with pytest.raises(SchedulerChanged):
            run_ablation(spec, planned, tasks, factory, run_dir=tmp_path / "run", scheduler=scheduler,
                         client_factory=lambda t, o, u: SuiteScriptedAgent(t))
    finally:
        scheduler.close()
    memory_task = next(t for t in suite if t.task_id == "tm7_memory_courier_n05")
    session = factory.session("memory", memory_task, "frozen.memory.probe.r0")
    probe = SuiteProbe(session, memory_task)
    assert hasattr(probe, "bind_episode") and hasattr(probe, "safe_boundary") and probe.identity() == session.identity()
    plain = SuiteProbe(factory.session("naive_truncate", memory_task, "ns", client=None), memory_task)
    assert not hasattr(plain, "bind_episode")


def test_candidates_are_shared_only_inside_the_support_pair(tmp_path):
    shared = cpu_run(tmp_path, ("tm7_compaction_state_n20",), modes=("compact_unchecked", "compact_checked", "memory"),
                     run_id="support")
    origins = {}
    for record in shared["results"]:
        records = read_journal(Path(shared["root"]) / "run" / "journals" / record["journal"])
        origins[record["mode"]] = [r["usage"].get("origin", "model") for r in records if r["event"] == "compaction"]
    assert origins["compact_unchecked"] and origins["compact_checked"]
    assert "cache" in origins["compact_unchecked"] + origins["compact_checked"]
    assert set(origins["memory"]) <= {"model"}
    assert {r["candidate_sharing"] for r in shared["results"] if r["mode"] != "memory"} == {"support_check"}


def test_the_cpu_eval_gate_passes(tmp_path):
    gate = eval_gate(tmp_path / "gate")
    assert gate["passed"], gate["checks"]
    assert gate["evidence"]["utilization"]["scheduler_change_refused"] is True
    for name, budget in gate["evidence"]["utilization"]["budgets"].items():
        # Occupancy is proven only where model calls actually waited: a budget with no ready load would pass vacuously.
        assert budget["ready_load"] and budget["full_when_ready"] >= 0.95, (name, budget)
        assert budget["no_overcommit"] and budget["bounded_queue"] and budget["results_equal_serial"], (name, budget)
