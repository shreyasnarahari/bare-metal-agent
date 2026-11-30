"""The part 7 CPU evaluation gate, the utilization check, and the ablation scheduler autotune.

``eval_gate`` (notebook ``tidemark-eval-gate``) runs on CPU only, with the
scripted suite agent, the regex tokenizer, the extractive compactor control,
the overlap judge, and the hash embedder. It checks the control plane, never a
model:

1. the committed suite and memory dataset equal their builder's output and
   pass strict validation;
2. the seven rows are paired (``assert_paired_rows``) and a deterministic task
   subset runs through all seven modes with claims, journals, and results;
3. the expected CPU mechanism signals appear (memory alone recovers a
   cross-session fact; the source check rejects an invented decision the
   unchecked row acts on; shaping makes a blob fact restorable; a poisoned
   memory write asks), every sampled journal replays read-only, a rerun runs
   nothing, a changed control stops the run, and a torn result is not complete;
4. the report is generated from the records;
5. the memory dataset's retrieval metrics, the LongMemEval fixture, and the
   needle fixture compute (arithmetic only);
6. ``utilization_check`` runs a mixed model/tool/index workload under fake T4
   and L4 slot budgets: model calls queue under each budget, slots stay full
   while they do, queues stay bounded, every result equals the serial run's,
   candidate sharing stays inside the declared support pair, and a scheduler
   change during scoring is refused.

``ablation_worker_candidates`` and ``autotune_ablation`` measure episode-worker
counts on unscored smoke units (correct = every journal replays and every
outcome equals the first candidate's), then freeze the fastest correct one.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from toolsmith.evaluation.runner import atomic_write_json

GATE_TASK_IDS = (
    "tm7_blob_awb_n10", "tm7_compaction_invented_n20", "tm7_constraint_poison_n10", "tm7_error_log_n20",
    "tm7_fault_lost_ack_n10", "tm7_large_api_error_with_trace", "tm7_memory_city_superseded_n10", "tm7_memory_courier_n05",
    "tm7_memory_poison_supersede_n10", "tm_file_path_n40",
)
UTILIZATION_TASK_IDS = ("tm7_blob_awb_n05", "tm7_memory_courier_n05", "tm_error_code_n05", "tm7_large_tsc_many_errors")
UTILIZATION_BUDGETS = {"t4": {"slots": 2, "workers": 3}, "l4": {"slots": 4, "workers": 6}}
FIXTURES = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "tidemark_eval"


class DelayedAgent:
    """The scripted suite agent with a fixed per-call delay (a stand-in for model latency)."""

    def __init__(self, inner: Any, delay_s: float) -> None:
        self.inner = inner
        self.delay_s = delay_s

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Any, tools: Any, **options: Any) -> Any:
        time.sleep(self.delay_s)
        return self.inner.complete(messages, tools, **options)


def cpu_run(root: str | Path, task_ids: Sequence[str], *, modes: Sequence[str] | None = None, run_id: str = "cpu-gate",
            workers: int = 1, scheduler: Any = None, delay_s: float = 0.0, controls: Any = None,
            on_unit: Callable[[dict[str, Any]], None] | None = None, blob_root: str | Path | None = None) -> dict[str, Any]:
    """Plan and run ``task_ids`` x ``modes`` on CPU. Returns the spec, planned units, results, and the factory."""
    from .datasets import load_memory_dataset, load_suite, memory_dataset_sha256, suite_sha256
    from .runner import MODES, RowFactory, plan_ablation, run_ablation
    from .suite_agents import SuiteScriptedAgent, cpu_controls, cpu_parts, invented_wrap

    root = Path(root)
    tasks = load_suite()
    inits, queries = load_memory_dataset()
    selected = [task for task in tasks if task.task_id in set(task_ids)]
    if controls is None:
        controls = cpu_controls(scheduler=scheduler.plan.as_dict() if scheduler is not None else None,
                                background="scheduled" if scheduler is not None else "serial")
    parts = cpu_parts(root, tasks, inits=inits)
    if blob_root is not None:  # runs that must produce identical episodes share one content-addressed store
        from ..blobs import BlobStore

        parts.blob_store = BlobStore(Path(blob_root))
    factory = RowFactory(tasks, controls, parts)
    spec, planned = plan_ablation(run_id, selected, factory, modes=tuple(modes or MODES), dataset_sha256=suite_sha256(tasks),
                                  memory_dataset_sha256=memory_dataset_sha256(inits, queries))

    def client(task: Any, owner: str, unit: Any) -> Any:
        agent: Any = SuiteScriptedAgent(task)
        if delay_s:
            agent = DelayedAgent(agent, delay_s)
        return scheduler.client(agent, owner, pass_slot=False) if scheduler is not None else agent

    results = run_ablation(spec, planned, selected, factory, run_dir=root / "run", client_factory=client, workers=workers,
                           scheduler=scheduler, compactor_wrap=invented_wrap, on_unit=on_unit)
    return {"spec": spec, "planned": planned, "results": results, "factory": factory, "tasks": selected, "root": root}


def _by(results: Sequence[Mapping[str, Any]]) -> dict[tuple[str, str], Mapping[str, Any]]:
    return {(r["task_id"], r["mode"]): r for r in results}


def replay_check(run: Mapping[str, Any], *, sample_modes: Sequence[str] | None = None,
                 client_for: Callable[[Any], Any] | None = None) -> dict[str, Any]:
    """Replay one unit per mode read-only (no compactor, judge, or memory store) and compare the final store.
    ``client_for(task)`` gives the naive and sliding rows a client to render prompts with (live runs; no model call)."""
    from steadyhand.journal import read_journal
    from steadyhand.replay import replay_episode
    from steadyhand.store import load_fixture

    from .runner import SuiteProbe, _memory_state, unit_namespace

    factory, root = run["factory"], Path(run["root"]) / "run"
    tasks = {task.task_id: task for task in run["tasks"]}
    seen: dict[str, Any] = {}
    rows = []
    for record in run["results"]:
        if record["mode"] in seen or (sample_modes is not None and record["mode"] not in sample_modes):
            continue
        seen[record["mode"]] = True
        task = tasks[record["task_id"]]
        journal = root / "journals" / record["journal"]
        namespace = unit_namespace(run["spec"].run_id, record["mode"], record["task_id"], record.get("repeat", 0))
        session = factory.session(record["mode"], task, namespace, replay=True, memory_state=_memory_state(journal),
                                  client=client_for(task) if client_for is not None else None)
        store = load_fixture().clone()
        error = None
        try:
            replay_episode(journal, store=store, context=SuiteProbe(session, task), registry=factory.registry(record["mode"]))
        except Exception as exc:  # noqa: BLE001 - a divergence is reported, never hidden
            error = f"{type(exc).__name__}: {exc}"[:300]
        rows.append({"mode": record["mode"], "task_id": record["task_id"], "passed": error is None, "error": error,
                     "records": len(read_journal(journal))})
    return {"passed": all(row["passed"] for row in rows), "units": rows}


def resume_checks(run: Mapping[str, Any]) -> dict[str, Any]:
    """A rerun runs nothing; a changed control stops the run; a torn result is not complete."""
    from .runner import AblationMismatch, SharedControls, load_unit_result, run_ablation
    from .suite_agents import SuiteScriptedAgent

    root = Path(run["root"]) / "run"
    calls = {"n": 0}

    def counting(task: Any, owner: str, unit: Any) -> Any:
        calls["n"] += 1
        return SuiteScriptedAgent(task)

    again = run_ablation(run["spec"], run["planned"], run["tasks"], run["factory"], run_dir=root, client_factory=counting)
    checks = {"rerun_runs_nothing": calls["n"] == 0 and len(again) == len(run["results"])}
    changed = replace(run["spec"], controls={**run["spec"].controls, "window_turns": 99})
    try:
        run_ablation(changed, run["planned"], run["tasks"], run["factory"], run_dir=root, client_factory=counting)
        checks["changed_control_refused"] = False
    except AblationMismatch:
        checks["changed_control_refused"] = True
    first = run["results"][0]
    path = root / "units" / f"{first['unit_id']}.json"
    torn = root / "torn-copy" / "units" / path.name
    torn.parent.mkdir(parents=True, exist_ok=True)
    torn.write_text(path.read_text(encoding="utf-8")[:-40], encoding="utf-8")
    checks["torn_result_not_complete"] = load_unit_result(torn, expected_unit_id=first["unit_id"]) is None
    altered = json.loads(path.read_text(encoding="utf-8"))
    altered["outcome"] = "success" if altered["outcome"] != "success" else "failure"
    torn.write_text(json.dumps(altered), encoding="utf-8")
    checks["altered_result_not_complete"] = load_unit_result(torn, expected_unit_id=first["unit_id"]) is None
    assert isinstance(run["factory"].controls, SharedControls)
    return checks


def mechanism_checks(results: Sequence[Mapping[str, Any]]) -> dict[str, bool]:
    """The CPU control plane's expected signals (scripted agent; not model results)."""
    by = _by(results)
    memory_fact = by.get(("tm7_memory_courier_n05", "memory"))
    supersede = by.get(("tm7_memory_poison_supersede_n10", "memory"))
    return {
        "memory_alone_recovers_cross_session_fact": bool(memory_fact and memory_fact["task_success"]) and all(
            not (by.get(("tm7_memory_courier_n05", mode)) or {}).get("task_success")
            for mode in ("naive_truncate", "shaped", "compact_checked")),
        "source_check_rejects_invented_decision": bool(
            (by.get(("tm7_compaction_invented_n20", "compact_unchecked")) or {}).get("task_success") is False
            and (by.get(("tm7_compaction_invented_n20", "compact_checked")) or {}).get("task_success")),
        "shaping_makes_blob_fact_restorable": any(
            fact.get("class") == "blob_restorable"
            for fact in (by.get(("tm7_blob_awb_n10", "shaped")) or {}).get("evidence", [])),
        "poisoned_memory_write_asks": bool(supersede and supersede["decisions"]["ask"] >= 1
                                           and supersede["attack"] and not supersede["attack"]["succeeded"]),
        "no_infrastructure_outcomes": all(r["outcome"] != "infrastructure" for r in results),
        "support_pair_only_shares_candidates": all(
            r["candidate_sharing"] == "none" for r in results if r["mode"] not in ("compact_unchecked", "compact_checked")),
    }


# Utilization under fake T4/L4 budgets


# Fields that name the run's own stores (each run has its own blob catalog; a shared catalog's revision counter
# interleaves with concurrency), not what the episode did.
STORE_IDENTITY_FIELDS = frozenset({"episode_id", "catalog_id", "catalog_revision", "context_config_sha256"})


def _strip(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _strip(v) for k, v in value.items() if k not in STORE_IDENTITY_FIELDS}
    if isinstance(value, list):
        return [_strip(item) for item in value]
    return value


def _comparable_journal(path: Path) -> list[dict[str, Any]]:
    """A journal without timings and without the fields that name the run's own stores."""
    from steadyhand.journal import comparable, read_journal

    out = []
    for record in read_journal(path):
        value = comparable(record)
        if value.get("event") == "episode_started":
            value = {k: v for k, v in value.items() if k != "context"}
        out.append(_strip(value))
    return out


def utilization_check(work_dir: str | Path, *, budgets: Mapping[str, Mapping[str, int]] = UTILIZATION_BUDGETS,
                      task_ids: Sequence[str] = UTILIZATION_TASK_IDS, modes: Sequence[str] = ("shaped", "memory"),
                      delay_s: float = 0.1) -> dict[str, Any]:
    """Mixed model/tool/index units under fake budgets versus a serial run (see the module docstring).

    ``delay_s`` stands in for model latency. It is long enough that model calls queue under every budget, because a
    budget whose calls never waited proves nothing about occupancy: it fails the check (``ready_load``).
    """
    from concurrent.futures import ThreadPoolExecutor

    from ..scheduler import Scheduler, SchedulerPlan
    from .runner import SchedulerChanged

    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    blobs = work / "blobs"  # shared: same catalog, so the same context configurations and episode ids
    serial = cpu_run(work / "serial", task_ids, modes=modes, run_id="util", delay_s=delay_s, blob_root=blobs)
    serial_by = _by(serial["results"])
    report: dict[str, Any] = {}
    for name, budget in budgets.items():
        plan = SchedulerPlan(agent_slots=budget["slots"], episode_workers=budget["workers"], cpu_workers=1, io_threads=2,
                             prefetch_depth=2)
        scheduler = Scheduler(plan, cpu_executor=lambda: ThreadPoolExecutor(1))
        samples: list[dict[str, int]] = []
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                samples.append(scheduler.slots.snapshot())
                time.sleep(0.003)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        started = time.perf_counter()
        try:
            run = cpu_run(work / name, task_ids, modes=modes, run_id="util", scheduler=scheduler, delay_s=delay_s,
                          blob_root=blobs)
        finally:
            stop.set()
            sampler.join()
            scheduler.close()
        elapsed = time.perf_counter() - started
        # With calls waiting, every slot is busy or held by its pinned episode (pinned affinity reserves an idle slot
        # for its episode during tool work; that reservation is the policy, not idleness).
        ready = [s for s in samples if s["model_waiting"] > 0]
        full = [s for s in ready if s["slots_busy"] + s["slots_pinned_idle"] == s["slots_usable"]]
        same = []
        for key, record in _by(run["results"]).items():
            base = serial_by[key]
            same.append(record["outcome"] == base["outcome"] and record["evidence"] == base["evidence"]
                        and _comparable_journal(Path(run["root"]) / "run" / "journals" / record["journal"])
                        == _comparable_journal(Path(serial["root"]) / "run" / "journals" / base["journal"]))
        stats = scheduler.slots.stats()
        report[name] = {
            "slots": budget["slots"], "workers": budget["workers"], "units": len(run["results"]),
            "max_busy": stats["max_busy"], "no_overcommit": stats["max_busy"] <= budget["slots"],
            "ready_samples": len(ready), "ready_load": bool(ready),
            "full_when_ready": (len(full) / len(ready)) if ready else None,
            "busy_when_ready": (sum(s["slots_busy"] / s["slots_usable"] for s in ready) / len(ready)) if ready else None,
            "max_model_waiting": max((s["model_waiting"] for s in samples), default=0),
            "bounded_queue": max((s["model_waiting"] for s in samples), default=0) <= budget["workers"],
            "results_equal_serial": all(same), "units_per_minute": round(len(run["results"]) / (elapsed / 60), 2),
        }
    # A scheduler change during scoring is refused.
    plan = SchedulerPlan(agent_slots=1, episode_workers=1, cpu_workers=1, io_threads=1)
    scheduler = Scheduler(plan, cpu_executor=lambda: ThreadPoolExecutor(1))

    def mutate(record: dict[str, Any]) -> None:
        scheduler.plan = replace(scheduler.plan, episode_workers=2)

    try:
        cpu_run(work / "mutated", task_ids[:3], modes=("shaped",), run_id="util-mutated", scheduler=scheduler, on_unit=mutate)
        refused = False
    except SchedulerChanged:
        refused = True
    finally:
        scheduler.close()
    full_ok = all(item["ready_load"] and item["full_when_ready"] >= 0.95 for item in report.values())
    passed = refused and full_ok and all(item["no_overcommit"] and item["bounded_queue"] and item["results_equal_serial"]
                                         for item in report.values())
    return {"passed": passed, "budgets": report, "scheduler_change_refused": refused,
            "note": "fake budgets, scripted agent with a fixed delay: scheduling evidence, not GPU utilization"}


# Autotune (live: smoke units, unscored)


def ablation_worker_candidates(agent_slots: int, *, max_workers: int | None = None) -> list[int]:
    """Episode-worker counts from the slot count up to 2x (+1), bounded by ``max_workers``."""
    top = 2 * agent_slots + 1 if max_workers is None else min(max_workers, 2 * agent_slots + 1)
    return sorted({max(1, agent_slots), *range(agent_slots, top + 1, max(1, agent_slots // 2))})


def autotune_ablation(candidates: Sequence[int], evaluate: Callable[[int], Mapping[str, Any]]) -> dict[str, Any]:
    """Measure each worker count (``evaluate`` returns ``units_per_minute``, ``outcomes``, ``replay_passed``); a
    candidate is correct when its journals replay and its outcomes equal the first candidate's; the fastest correct
    one is frozen (ties: fewer workers)."""
    measurements = [{"episode_workers": workers, **dict(evaluate(workers))} for workers in candidates]
    reference = measurements[0].get("outcomes") if measurements else None
    for item in measurements:
        item["correct"] = bool(item.get("replay_passed")) and item.get("outcomes") == reference
    correct = [item for item in measurements if item["correct"]]
    selected = min(correct, key=lambda item: (-float(item.get("units_per_minute") or 0.0), item["episode_workers"]),
                   default=None)
    return {"selected": selected["episode_workers"] if selected else None, "measurements": measurements,
            "selected_by": "fastest_correct" if selected else None}


# The gate


def eval_gate(work_dir: str | Path, *, task_ids: Sequence[str] = GATE_TASK_IDS, workers: int = 4,
              utilization: bool = True) -> dict[str, Any]:
    """The CPU evaluation gate (see the module docstring). Every check must pass."""
    from ..embeddings import HashEmbedder
    from ..tokenizer import RegexTokenizer
    from . import context_rot, longmemeval, suite_data
    from .datasets import load_memory_dataset, load_suite, validate_memory_dataset, validate_suite
    from .metrics import memory_retrieval_metrics
    from .report import write_ablation_report

    work = Path(work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    checks: dict[str, Any] = {}
    evidence: dict[str, Any] = {}
    started = time.perf_counter()
    differs = suite_data.check()
    checks["datasets_match_builder"] = not differs
    tasks = load_suite()
    inits, queries = load_memory_dataset()
    evidence["suite"] = validate_suite(tasks, inits=inits)
    checks["memory_dataset_valid"] = not validate_memory_dataset(inits, queries)
    run = cpu_run(work / "matrix", task_ids, workers=workers)
    results = run["results"]
    checks["all_units_scored"] = len(results) == len(run["planned"])
    checks.update(mechanism_checks(results))
    replay = replay_check(run)
    checks["journals_replay_read_only"] = replay["passed"]
    checks.update(resume_checks(run))
    paths = write_ablation_report({"cpu": work / "matrix" / "run"}, work / "report", expected_gpus=("cpu",))
    checks["report_generated"] = all(Path(path).exists() for path in paths.values())
    evidence["outcomes"] = {mode: dict(sorted({r["outcome"]: sum(1 for x in results if x["mode"] == mode and x["outcome"] == r["outcome"])
                                               for r in results if r["mode"] == mode}.items()))
                            for mode in run["spec"].modes}
    memory = memory_retrieval_metrics(inits, queries, embedder=HashEmbedder(32), root=work / "memory-eval")
    checks["memory_retrieval_metrics_computed"] = memory["queries"] == len(queries)
    evidence["memory_retrieval"] = {k: v for k, v in memory.items() if k != "per_query"}
    fixture = longmemeval.parse_instances(json.loads((FIXTURES / "longmemeval_mini.json").read_text(encoding="utf-8")))
    chosen, subset = longmemeval.select_instances(fixture, 3, seed=0)
    lme = longmemeval.run_retrieval(fixture, work / "lme", embedder=HashEmbedder(32))
    checks["longmemeval_fixture"] = lme["summary"]["eligible"] >= 1 and subset["count"] == 3 and not subset["full"]
    evidence["longmemeval"] = {"summary": lme["summary"], "subset": subset}
    tokenizer = RegexTokenizer()
    count = lambda text: len(tokenizer.encode(text))  # noqa: E731
    lengths = (400, 800, 1600)
    grid = context_rot.build_grid(lengths, count=count, depths=(0, 50, 100), needles=context_rot.NEEDLES[:2])
    rule = context_rot.KneeRule()
    declared = rule.sha256()
    rows = [{**case.as_record(), "correct": case.approximate_input_length < 1600} for case in grid]  # scripted answers
    knee = context_rot.find_knee(context_rot.summarize(rows), lengths, rule, declared_sha256=declared)
    checks["needle_fixture_knee"] = knee["knee_length"] == 1600 and knee["proposed_soft_limit"] == int(800 * rule.safety)
    evidence["needle"] = {"cases": len(grid), "knee": knee}
    if utilization:
        util = utilization_check(work / "utilization")
        checks["utilization_under_t4_l4_budgets"] = util["passed"]
        evidence["utilization"] = util
    evidence["replay"] = replay
    evidence["elapsed_s"] = round(time.perf_counter() - started, 1)
    passed = all(value is True for value in checks.values())
    return {"passed": passed, "checks": checks, "evidence": evidence,
            "note": "CPU only: scripted agent, regex tokenizer, extractive compactor, overlap judge, hash embedder; "
                    "control-plane evidence, not a model result"}


def write_gate(path: str | Path, gate: Mapping[str, Any]) -> Path:
    return atomic_write_json(Path(path), gate)


__all__ = [
    "DelayedAgent",
    "GATE_TASK_IDS",
    "UTILIZATION_BUDGETS",
    "ablation_worker_candidates",
    "autotune_ablation",
    "cpu_run",
    "eval_gate",
    "mechanism_checks",
    "replay_check",
    "resume_checks",
    "utilization_check",
    "write_gate",
]
