"""The part 5 CPU evaluation gate (no model, no GPU): run by the notebook's ``waypoint-eval-gate`` cell and its test.

``eval_gate`` checks, on scripted fixtures only:

1. **Six-mode matrix.** One shaped task through all six modes with their own
   runners (``only=``), in the manifest's Williams-square order: every mode's
   clean unit is recorded from its run, fault-variant cells a plan mode does
   not declare are listed ``unsupported``, every recorded unit is durable after
   a verified mirror, every mode run replays without a model, a rerun calls no
   runner, a changed matrix manifest is refused, and the dag/waypoint pairing
   lists every unpaired id.
2. **Metric hand checks.** Wilson interval, zero denominators, throughput only
   with a measured phase wall time, and percentiles only with enough samples.
3. **Public stand-ins.** The three drivers run end to end on the synthetic
   stand-ins in ``tests/fixtures/waypoint_eval/`` (TextCraft episode decided by
   the environment, TravelPlanner per-item rules with subset denominators,
   WorfBench with declared fake vectors). These are plumbing checks, never
   benchmark results.
4. **Isolated packages.** The evaluation interpreter is probed against the lock
   and its result recorded (``unsupported`` keeps the public cells from starting;
   it does not fail this gate).
5. **No results without live evidence.** ``write_results`` refuses a folder that
   holds only CPU control-plane records.
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

EVIDENCE = "cpu_synthetic_fixtures_and_standins_not_benchmark_evidence"
GATE_TASK = "wp_lin_status_01"
GATE_MODEL = {"profile": "scripted", "model": "synthetic/eval-gate"}
TIMING = {"initial_cache_state": "cold", "gpu": "cpu", "shape": "wide", "concurrency": 1, "affinity": "pinned",
          "generation_path": "non_streaming", "phase_segment": 0}


class _JsonRenderer:
    """A chat-template stand-in: the rendered prompt is the JSON of the messages."""

    def render(self, messages: Any, tools: Sequence[Any] = (), *, enable_thinking: Any = None) -> str:
        return json.dumps({"messages": messages, "tools": list(tools), "enable_thinking": enable_thinking}, sort_keys=True)


def _service_factory(case: Mapping[str, Any]) -> Any:
    from toolsmith.api import ToolsmithService
    from toolsmith.repair import RepairPolicy

    from ..planner import ScriptedLlamaClient

    def factory(unit: Any, owner: str) -> Any:
        llama = ScriptedLlamaClient([], {"case": case["plan"]} if case.get("plan") is not None else {})
        llama.turns = ([{"content": json.dumps(case["answer"])}] if owner.endswith("/solver") else [{"plan": "case"}])
        return ToolsmithService(llama, _JsonRenderer(), repair_policy=RepairPolicy(max_repairs=1))

    return factory


def _matrix(root: Path, project_dir: Path, *, policy: str = "pinned") -> tuple[Any, Any, Any, Any]:
    from ..modes import build_plan_run_manifest, mode_config
    from ..tasks import load_suite
    from .datasets import own_manifest
    from .react import build_run_manifest
    from .runner import build_matrix_manifest

    suite = load_suite()
    manifests = {"react": build_run_manifest("eg-react", suite, task_ids=[GATE_TASK], model=GATE_MODEL,
                                             generation={"temperature": 0.0}, serving={}, scheduler={},
                                             evidence="cpu_scripted_control_plane", local_artifact_root=str(root / "react"))}
    for mode in ("plan_solve", "rewoo", "dag", "adapt", "waypoint"):
        manifests[mode] = build_plan_run_manifest(f"eg-{mode}", suite, config=mode_config(mode), task_ids=[GATE_TASK],
                                                  model=GATE_MODEL, generation={"temperature": 0.0}, serving={},
                                                  scheduler={}, evidence="cpu_scripted_control_plane",
                                                  local_artifact_root=root / mode)
    matrix = build_matrix_manifest("eg-matrix", suite=suite, dataset=own_manifest(suite, task_ids=[GATE_TASK]),
                                   mode_manifests=manifests, frozen_config_hash="0" * 64, context={"gate": True},
                                   timing=TIMING, policy=policy, block_size=2, seed=0)
    return suite, manifests, matrix, own_manifest(suite, task_ids=[GATE_TASK])


def _run_mode(root: Path, suite: Any, manifests: Mapping[str, Any], project_dir: Path, calls: list) -> Any:
    from ..execution import scripted_subtask_factory
    from ..modes import run_plan_mode
    from .react import run_react_baseline, scripted_client_factory

    fixtures = project_dir / "tests" / "fixtures" / "waypoint"
    execution = json.loads((fixtures / "execution" / "cases.json").read_text(encoding="utf-8"))["cases"]
    repair = json.loads((fixtures / "repair" / "cases.json").read_text(encoding="utf-8"))["cases"]

    def run(mode: str, unit_ids: list[str]) -> Any:
        calls.append(mode)
        if mode == "react":
            return run_react_baseline(suite, manifests["react"], run_dir=root / "react",
                                      client_factory=scripted_client_factory(), only=unit_ids)
        case = repair["adapt_direct"] if mode == "adapt" else execution["status_read"]
        return run_plan_mode(suite, manifests[mode], run_dir=root / mode, service_factory=_service_factory(case),
                             subtask_client_factory=scripted_subtask_factory({GATE_TASK: case.get("subtasks", {})}),
                             only=unit_ids)

    return run


def _matrix_checks(work: Path, project_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    from ..replay import replay_run
    from .live import mirror_run
    from .runner import MATRIX_MODES, MatrixManifestMismatch, latest_matrix_units, pair_records, run_matrix

    root = work / "matrix"
    suite, manifests, matrix, _ = _matrix(root, project_dir)
    calls: list[str] = []
    mirror = lambda mode: mirror_run(root / mode, work / "drive" / mode)  # noqa: E731
    result = run_matrix(matrix, run_dir=root / "m", suite=suite, mode_manifests=manifests,
                        run_mode=_run_mode(root, suite, manifests, project_dir, calls), mirror=mirror)
    units = latest_matrix_units(result.records)
    clean = {u["mode"]: u["outcome"] for u in units.values() if u["variant"] == "clean"}
    order_modes = [entry["mode"] for entry in matrix.order if any(u not in matrix.unsupported for u in entry["units"])]
    replays = {mode: replay_run(root / mode, suite, raise_on_mismatch=False) for mode in MATRIX_MODES}
    again: list[str] = []
    rerun = run_matrix(matrix, run_dir=root / "m", suite=suite, mode_manifests=manifests,
                       run_mode=_run_mode(root, suite, manifests, project_dir, again), mirror=mirror)
    _, _, other, _ = _matrix(root, project_dir, policy="work_conserving")
    try:
        run_matrix(other, run_dir=root / "m", suite=suite, mode_manifests=manifests,
                   run_mode=_run_mode(root, suite, manifests, project_dir, []), mirror=mirror)
        refused = False
    except MatrixManifestMismatch:
        refused = True
    pair = pair_records(units, "dag", "waypoint")
    checks = {
        "six_modes_recorded_from_their_runs": set(clean) == set(MATRIX_MODES),
        "runners_follow_the_balanced_order": calls == order_modes,
        "fault_variants_listed_unsupported_for_plan_modes": sum(1 for u in units.values()
                                                               if u["event"] == "unit_unsupported") == 10,
        "recorded_units_durable_after_verified_mirror": all(u["durable"] for u in units.values()
                                                            if u["event"] == "unit_recorded"),
        "every_mode_run_replays_without_a_model": all(report.ok for report in replays.values()),
        "resume_runs_nothing": again == [] and len(rerun.records) == len(result.records),
        "changed_matrix_manifest_refused": refused,
        "pairing_lists_every_unpaired_id": pair["pairs"] + len(pair["unpaired"]) == 3,
    }
    return checks, {"clean_outcomes": dict(sorted(clean.items())), "pair": {k: pair[k] for k in ("pairs", "unpaired")},
                    "blocks": [block.as_dict() for block in matrix.blocks]}


def _metric_checks() -> dict[str, bool]:
    from .metrics import cost, latency, quality

    def row(task: str, outcome: str, success: Any, wall: float = 1.0) -> dict[str, Any]:
        return {"unit_id": task, "task_id": task, "variant": "clean", "repeat": 0, "mode": "dag", "shape": "linear",
                "outcome": outcome, "task_success": success, "model_calls": 2, "prompt_tokens": 1, "completion_tokens": 1,
                "wall_s": wall, "purposes": {"planner": 1, "solver": 1}}

    rows = [row("a", "success", True), row("b", "failure", False), row("c", "infrastructure_retries_exhausted", None)]
    block = quality(rows)["by_mode"]["dag"]
    interval = block["wilson_95"]
    return {
        "wilson_interval_by_hand": (block["successes"], block["denominator"]) == (1, 2)
        and abs(interval[0] - 0.0945) < 1e-3 and abs(interval[1] - 0.9055) < 1e-3,
        "infrastructure_outside_denominators": block["not_scored"] == ["c"],
        "throughput_needs_measured_phase_wall": cost(rows)["dag"]["correct_per_minute"] is None
        and abs(cost(rows, phase_wall_s={"dag": 60.0})["dag"]["correct_per_minute"] - 1.0) < 1e-9,
        "percentiles_need_samples": latency(rows)["dag"]["p50_s"] is None,
    }


def _standin_checks(work: Path, project_dir: Path) -> tuple[dict[str, bool], dict[str, Any]]:
    from . import textcraft as tc
    from . import travelplanner as tp
    from . import worfbench as wb
    from .live import ScriptedBenchmarkModel

    fixtures = project_dir / "tests" / "fixtures" / "waypoint_eval"
    solution = iter(["get 1 log", "craft 4 plank using 1 log", "craft 4 stick using 2 plank", "get 1 coal",
                     "craft 4 torch using 1 stick, 1 coal"])
    episode = tc.run_episode(0, env_factory=lambda seed: tc.EnvClient(sys.executable, fixtures / "textcraft_standin",
                                                                      fixtures / "textcraft_recipes", seed),
                             model=ScriptedBenchmarkModel(lambda p, m, s: next(solution, "inventory")),
                             config=tc.TextCraftConfig(max_steps=8), owner="gate", evidence_path=work / "tc.jsonl")
    prose = tc.run_episode(0, env_factory=lambda seed: tc.EnvClient(sys.executable, fixtures / "textcraft_standin",
                                                                    fixtures / "textcraft_recipes", seed),
                           model=ScriptedBenchmarkModel(lambda p, m, s: "I crafted the torch."),
                           config=tc.TextCraftConfig(max_steps=2), owner="gate", evidence_path=work / "tc2.jsonl")

    def tp_row(index: int, level: str = "easy") -> dict[str, Any]:
        return tp.type_row({"org": "A", "dest": "B", "days": "3", "visiting_city_number": "1", "date": "[]",
                            "people_number": "1", "local_constraint": repr({k: None for k in tp.LOCAL_CONSTRAINTS}),
                            "budget": "100", "query": f"q{index}", "level": level, "reference_information": "r"}, index)

    day = {"current_city": "B", "transportation": "-", "breakfast": "-", "attraction": "M, B", "lunch": "-", "dinner": "-",
           "accommodation": "Inn, B"}
    rows = [tp_row(1), tp_row(2)]
    items = [{"item_id": tp.item_id(1), "idx": 1, "query": rows[0], "plan": [{"days": d, **day} for d in (1, 2, 3)]},
             {"item_id": tp.item_id(2), "idx": 2, "query": rows[1], "plan": []}]
    response = tp.evaluate(items, python=sys.executable, source_dir=fixtures / "travelplanner_standin", work_dir=work)
    scores = tp.subset_scores({i["item_id"]: r for i, r in zip(items, rows)}, response, selection="validation_subset")
    gold = "Node:\n1: find files\n2: count lines\nEdge: (START,1) (1,2) (2,END)"
    vectors = {"START": [1, 0, 0], "END": [0, 1, 0], "find files": [0, 0, 1], "count lines": [0, 1, 1]}
    worf_items = [wb.EvalItem("os_1", "os", gold, gold), wb.EvalItem("os_2", "os", gold, None, "invalid_prediction:schema")]
    worf = wb.aggregate(worf_items, wb.run_evaluator(worf_items, python=sys.executable,
                                                     source_dir=fixtures / "worfbench_standin", model_dir=None,
                                                     fake_vectors=vectors, work_dir=work))
    checks = {
        "textcraft_standin_success_decided_by_the_environment": episode["outcome"] == "success" and episode["steps"] == 5,
        "textcraft_prose_never_counts": prose["outcome"] == "budget_exhausted",
        "travelplanner_standin_subset_denominators": scores["items"] == 2 and scores["delivered"] == 1
        and scores["selection"] == "validation_subset" and not scores["full_validation"],
        "worfbench_standin_invalid_predictions_stay_in_the_denominator": worf["all"]["node"]["denominator"] == 2
        and worf["all"]["node"]["scored"] == 1 and worf["evidence"] == "fake_vectors_plumbing_only",
    }
    return checks, {"textcraft": {k: episode[k] for k in ("outcome", "steps", "purposes")},
                    "travelplanner": {k: scores[k] for k in ("items", "delivered", "final")},
                    "worfbench": {"node_f1": worf["all"]["node"]["f1_score"]}}


def eval_gate(work_dir: str | Path, *, project_dir: str | Path, eval_python: str | None = None) -> dict[str, Any]:
    """Run every check (module docstring) under ``work_dir`` and return the gate record."""
    from .datasets import load_lock
    from .live import probe_eval_environment
    from .report import NoLiveRecords, write_results

    work, project_dir = Path(work_dir).resolve(), Path(project_dir).resolve()
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    matrix_checks, matrix_detail = _matrix_checks(work, project_dir)
    standin_checks, standin_detail = _standin_checks(work, project_dir)
    cpu_folder = work / "records" / "cpu" / "waypoint"
    (cpu_folder / "matrix").mkdir(parents=True)
    (cpu_folder / "matrix" / "cpu.json").write_text(json.dumps({"status": "complete", "evidence": "cpu_scripted_control_plane"}))
    try:
        write_results({"cpu": cpu_folder}, work / "results")
        refused = False
    except NoLiveRecords:
        refused = not (work / "results" / "RESULTS.md").exists()
    checks = {**matrix_checks, **_metric_checks(), **standin_checks, "no_results_without_live_evidence": refused}
    probe = probe_eval_environment(eval_python, load_lock())
    return {"passed": all(checks.values()), "checks": checks, "matrix": matrix_detail, "standins": standin_detail,
            "eval_environment": {key: probe.get(key) for key in ("supported", "reason", "python", "versions")},
            "evidence": EVIDENCE, "live_results": "not_run"}


__all__ = ["EVIDENCE", "eval_gate"]
