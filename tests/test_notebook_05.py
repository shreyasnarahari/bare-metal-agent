"""Structure, shared cells, both real CPU gates, and fake-backed live-cell wiring of the Waypoint notebook."""

import ast
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "05_waypoint.ipynb"
TOOLSMITH_NOTEBOOK = ROOT / "notebooks" / "01_toolsmith.ipynb"
STEADYHAND_NOTEBOOK = ROOT / "notebooks" / "02_steadyhand.ipynb"
SHARED_SETUP_CELLS = ("environment", "drive-and-secrets", "install-project", "hardware")
SHARED_RUNTIME_CELLS = ("steadyhand-runtime", "steadyhand-server-stop", "cleanup")
LIVE_CELLS = ("waypoint-capacity-probe", "waypoint-tokenizer-probe", "waypoint-planner-probe", "waypoint-server-features",
              "waypoint-dag-smoke", "waypoint-repair-smoke", "waypoint-adapt-depth", "waypoint-six-mode-smoke",
              "waypoint-autotune", "waypoint-react-baseline", "waypoint-baseline-report", "waypoint-scheduler-report",
              "waypoint-own-matrix", "waypoint-textcraft", "waypoint-travelplanner", "waypoint-worfbench", "waypoint-report")
PART1_MODULES = {"waypoint.tasks", "waypoint.eval.react", "waypoint.eval.tuning", "waypoint.eval.report", "waypoint.replay",
                 "waypoint.runtime", "waypoint.manifest", "waypoint.journal", "waypoint.types"}
PART2_MODULES = {"waypoint.planir", "waypoint.plan_schema", "waypoint.planner", "waypoint.check", "waypoint.types_check",
                 "waypoint.preflight", "waypoint.tool_contracts"}
PART3_MODULES = {"waypoint.artifacts", "waypoint.refs", "waypoint.security", "waypoint.streaming", "waypoint.context",
                 "waypoint.scheduler", "waypoint.execution", "waypoint.modes"}
PART4_MODULES = {"waypoint.monitor", "waypoint.judge", "waypoint.repair", "waypoint.versions", "waypoint.decompose",
                 "waypoint.adapt"}
PART5_MODULES = {"waypoint.eval", "waypoint.eval.gate", "waypoint.eval.datasets", "waypoint.eval.runner", "waypoint.eval.metrics",
                 "waypoint.eval.live", "waypoint.eval.textcraft", "waypoint.eval.travelplanner", "waypoint.eval.worfbench"}
ALLOWED_MODULES = PART1_MODULES | PART2_MODULES | PART3_MODULES | PART4_MODULES | PART5_MODULES
FAKE_HF, FAKE_LOCAL = "hf-fake-token-0123456789", "local-fake-key-0123456789"
SYNTHETIC_PLAN = json.loads((ROOT / "tests" / "fixtures" / "waypoint" / "plans" / "valid_linear_read.json").read_text())["plan"]


def load(path=NOTEBOOK_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def notebook_source(cell_id, path=NOTEBOOK_PATH):
    return "".join(next(cell for cell in load(path)["cells"] if cell["id"] == cell_id)["source"])


def run_cell(cell_id, namespace):
    exec(compile(notebook_source(cell_id), f"{NOTEBOOK_PATH}:{cell_id}", "exec"), namespace)
    return namespace


def test_the_cells_are_valid_unique_ordered_and_have_no_outputs():
    notebook = load()
    ids = [cell["id"] for cell in notebook["cells"]]

    assert ids == [
        "introduction",
        "environment",
        "drive-and-secrets",
        "install-project",
        "hardware",
        "waypoint-plan",
        "waypoint-runtime-notes",
        "waypoint-settings",
        "steadyhand-runtime",
        "waypoint-cpu-gate",
        "waypoint-baseline-gate",
        "waypoint-plan-gate",
        "waypoint-execution-gate",
        "waypoint-repair-gate",
        "waypoint-eval-gate",
        "waypoint-live-notes",
        "waypoint-capacity-probe",
        "waypoint-tokenizer-probe",
        "waypoint-planner-probe",
        "waypoint-server-features",
        "waypoint-dag-smoke",
        "waypoint-repair-smoke",
        "waypoint-adapt-depth",
        "waypoint-six-mode-smoke",
        "waypoint-autotune",
        "waypoint-react-baseline",
        "waypoint-baseline-report",
        "waypoint-scheduler-report",
        "waypoint-own-matrix",
        "waypoint-textcraft",
        "waypoint-travelplanner",
        "waypoint-worfbench",
        "waypoint-report",
        "steadyhand-server-stop",
        "cleanup",
    ]
    assert len(ids) == len(set(ids))
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            assert source.startswith("# "), cell["id"]
            ast.parse(source, filename=f"{NOTEBOOK_PATH}:{cell['id']}")


def test_shared_cells_match_their_canonical_notebooks_byte_for_byte():
    for cell_id in SHARED_SETUP_CELLS:
        assert notebook_source(cell_id) == notebook_source(cell_id, TOOLSMITH_NOTEBOOK), cell_id
    for cell_id in SHARED_RUNTIME_CELLS:
        assert notebook_source(cell_id) == notebook_source(cell_id, STEADYHAND_NOTEBOOK), cell_id


def test_the_introduction_and_plan_describe_scope_evidence_and_delivery():
    intro = notebook_source("introduction")
    assert all(name in intro for name in (
        "01_toolsmith.ipynb", "02_steadyhand.ipynb", "03_bulkhead.ipynb", "04_tidemark.ipynb",
    ))
    assert "Waypoint/Handoff.md" in intro and "tests/test_notebook_05.py" in intro
    assert "parts 1 to 5 implemented and CPU-verified" in intro and "live T4/L4 review pending" in intro
    assert "src/waypoint/" in intro and "part 5 pending" not in intro
    assert "two_stage_thinking" in intro and "all six CPU gates" in intro
    assert "six-mode paired" in intro and "isolated evaluation environment" in intro and "refuses to write without live records" in intro
    assert "R0–R5" in intro and "`waypoint`" in intro and "`adapt`" in intro and "judge last" in intro
    assert all(mode in intro for mode in ("`plan_solve`", "`rewoo`", "`dag`")) and "never runs a provisional node" in intro
    assert "No live GPU run" in intro and "byte for byte" in intro and "waypoint-capacity-probe" in intro

    plan = notebook_source("waypoint-plan")
    assert all(f"{part}." in plan for part in range(1, 6))
    assert plan.count("**Implemented (CPU-verified); live T4/L4 review pending.**") == 5
    assert "implementation commit" in plan and "separate pre-GPU Handoff commit" in plan
    assert "before the user's separate GPU run" in plan and "pushed_acceptance_pending" in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "user reviews GPU results and fixes independently" in plan
    assert "never blocks the next numbered implementation part" in plan
    assert "Unrelated dirty files" in plan


def test_the_runtime_notes_require_detected_capacity_and_useful_frozen_execution():
    notes = notebook_source("waypoint-runtime-notes")
    assert "detected capabilities" in notes and "Qwen3-8B Q4_K_M" in notes
    assert "two T4 slots" in notes and "four L4 slots" in notes and "32K" in notes
    assert "total_context = per_slot_context * total_slots" in notes
    assert "did_not_fit" in notes and "separate explicit profile" in notes
    assert "Autotune" in notes and "frozen before scoring" in notes and "correct replay-clean tasks" in notes
    assert "pinned" in notes and "work_conserving" in notes and "artificial work" in notes
    assert "shared bounded CPU process pools" in notes and "RAM-bounded prefetch" in notes
    assert "CPU-resident" in notes and "95%" in notes and "85%" in notes
    assert "model-ready" in notes and "CPU-ready" in notes and "whole-phase wall time" in notes


def test_no_secret_values_later_part_imports_or_destructive_commands_in_the_source():
    source = "\n".join("".join(cell["source"]) for cell in load()["cells"])
    assert "userdata.get(name)" in source
    assert "hf_" not in source.replace("hf_source", "").replace("hf-cache", "")
    assert "reset', '--hard" not in source and "fuser" not in source and "sys.modules" not in source
    for cell in load()["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        waypoint = {module for module in modules if module == "waypoint" or module.startswith("waypoint.")}
        assert waypoint <= ALLOWED_MODULES, (cell["id"], waypoint - ALLOWED_MODULES)  # cells import no later-part API
        if cell["id"] in (*SHARED_SETUP_CELLS, *SHARED_RUNTIME_CELLS):
            continue
        for line in "".join(cell["source"]).splitlines():
            if "print(" in line or "atomic_write_json(" in line:
                assert "HF_TOKEN" not in line and "LOCAL_KEY" not in line


def test_functions_declare_the_module_state_they_reassign():
    module_state, functions = set(), []
    for cell in load()["cells"]:
        if cell["cell_type"] != "code":
            continue
        tree = ast.parse("".join(cell["source"]))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                module_state.update(t.id for t in node.targets if isinstance(t, ast.Name) and t.id.isupper())
        functions.extend((cell["id"], node) for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))
    undeclared = []
    for cell_id, function in functions:
        declared = {name for node in ast.walk(function) if isinstance(node, ast.Global) for name in node.names}
        assigned = {node.id for node in ast.walk(function) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        undeclared += [f"{cell_id}:{function.name}:{name}" for name in sorted((assigned & module_state) - declared)]
    assert undeclared == []


def test_the_settings_cell_selects_qwen3_and_derives_local_and_per_gpu_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("WAYPOINT_PHASE", raising=False)
    monkeypatch.delenv("WAYPOINT_RUN_ID", raising=False)
    monkeypatch.delenv("WAYPOINT_AFFINITY", raising=False)
    monkeypatch.setenv("WAYPOINT_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "records" / "t4"}
    run_cell("waypoint-settings", namespace)

    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide"
    assert namespace["WAYPOINT_PHASE"] == "qwen3/wide" and namespace["WAYPOINT_SHAPE"] == "wide"
    assert namespace["WAYPOINT_AFFINITY"] == "pinned" and namespace["WAYPOINT_MAX_TOKENS"] == 512
    assert namespace["WAYPOINT_RUN_ID"] == "wp1-react-v1-t4-wide"
    assert namespace["WAYPOINT_RECORDS"] == tmp_path / "records" / "t4" / "waypoint"
    assert namespace["WAYPOINT_RECORDS"].is_dir() and namespace["WAYPOINT_LOCAL"].is_dir()

    monkeypatch.setenv("WAYPOINT_PHASE", "qwen3/tall")
    monkeypatch.setenv("WAYPOINT_AFFINITY", "work_conserving")
    tall = run_cell("waypoint-settings", dict(namespace))
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/tall" and tall["WAYPOINT_RUN_ID"] == "wp1-react-v1-t4-tall-wc"

    monkeypatch.setenv("WAYPOINT_AFFINITY", "both")
    with pytest.raises(ValueError, match="never mixed"):
        run_cell("waypoint-settings", dict(namespace))
    monkeypatch.setenv("WAYPOINT_PHASE", "qwen35/wide")
    with pytest.raises(ValueError, match="separate explicit profiles"):
        run_cell("waypoint-settings", dict(namespace))


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    """The settings cell, the CPU gate, and the baseline gate, run once on this host (sandbox only if proven here)."""
    tmp = tmp_path_factory.mktemp("gates")
    saved = {name: os.environ.get(name) for name in ("WAYPOINT_LOCAL", "WAYPOINT_PHASE", "WAYPOINT_RUN_ID", "WAYPOINT_AFFINITY",
                                                     "WAYPOINT_EVAL_PYTHON")}
    os.environ["WAYPOINT_LOCAL"] = str(tmp / "local")
    for name in ("WAYPOINT_PHASE", "WAYPOINT_RUN_ID", "WAYPOINT_AFFINITY", "WAYPOINT_EVAL_PYTHON"):
        os.environ.pop(name, None)
    namespace = {"PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp / "records" / "t4", "os": os, "Path": Path, "json": json,
                 "shutil": shutil, "time": time}
    try:
        for cell_id in ("waypoint-settings", "waypoint-cpu-gate", "waypoint-baseline-gate", "waypoint-plan-gate",
                        "waypoint-execution-gate", "waypoint-repair-gate", "waypoint-eval-gate"):
            run_cell(cell_id, namespace)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    namespace["_tmp"] = tmp
    return namespace


def test_the_cpu_gate_executes_existing_components_and_the_shaped_suite(gated):
    status = gated["WAYPOINT_STATUS"]
    assert status["passed"] is True and status["implementation_present"] is True
    assert status["implementation_status"] == "parts_1_to_5_implemented_live_review_pending"
    assert status["existing_suite"]["tasks"] == 60 and status["golden_replays"] == 3
    assert status["scripted_baseline"] == {"tasks_run": 2, "replayed": 2, "evidence": "cpu_scripted_control_only"}
    assert status["existing_tool_grammar"]["tool"] == "get_order"
    for gpu, slots in (("t4", 2), ("l4", 4)):
        capacity = status["synthetic_capacity_checks"][gpu]
        assert capacity["total_slots"] == slots and capacity["per_slot_context"] == 16384
        assert capacity["total_context"] == capacity["per_slot_context"] * capacity["total_slots"]
        assert capacity["impossible_candidate"] == "did_not_fit"
    assert status["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert status["waypoint_suite"]["tasks"] == 36
    assert status["waypoint_suite"]["shapes"] == {"fan_out_fan_in": 9, "linear": 10, "needs_discovery": 9, "trap": 8}
    assert status["new_suite_sample"] == {"tasks_run": 4, "succeeded": 4, "replayed": 4, "evidence": "cpu_scripted_control_only"}
    assert status["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "waypoint" / "cpu-gate.json").read_text(encoding="utf-8"))
    assert saved == status


def test_the_baseline_gate_runs_every_unit_and_records_control_plane_evidence(gated):
    gate = gated["WAYPOINT_BASELINE_GATE"]
    assert gate["passed"] is True and all(gate["checks"].values()), gate["checks"]
    assert gate["units"] == 73 and gate["replayed"] + gate["outcomes"].get("unsupported", 0) == 73
    sandbox = gate["sandbox"]
    if sandbox["backend"] is None:
        assert gate["outcomes"]["unsupported"] == 8 and sandbox["references"]["status"] == "untested"
    else:
        assert "unsupported" not in gate["outcomes"] and sandbox["references"]["status"] == "executed_sandbox"
    assert gate["fake_capacity"]["t4/wide"] == {"fits": True, "per_slot_context": 16384, "agent_slots": 2, "total_context": 32768}
    assert gate["fake_capacity"]["l4/tall"]["per_slot_context"] == 32768
    assert gate["fake_capacity"]["t4/impossible"] == {"fits": False, "reason": "did_not_fit"}
    assert gate["evidence"] == "cpu_scripted_control_only" and gate["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "waypoint" / "baseline-gate.json").read_text(encoding="utf-8"))
    assert saved == gate


def test_the_plan_gate_checks_every_defect_both_profiles_replay_and_no_tool_effect(gated):
    gate = gated["WAYPOINT_PLAN_GATE"]
    assert gate["passed"] is True and all(gate["checks"].values()), gate["checks"]
    assert gate["fixtures"]["defects"] >= 45 and gate["fixtures"]["valid"] >= 4
    for code in ("cycle", "forward_ref", "dangling_ref", "unknown_output", "bad_pointer", "type_mismatch", "unknown_tool",
                 "invalid_literal", "effect_mismatch", "missing_resource", "irreversible_before_verify", "policy_deny",
                 "policy_ask", "deferred_ref_invalid", "budget_exceeded"):
        assert code in gate["fixtures"]["codes"], code
    assert set(gate["grammar_sha256"]) == {"qwen3", "qwen35"}
    planner = gate["planner"]
    assert planner["infrastructure"] == 1 and planner["first_plan_valid"] == 2 and planner["first_candidate_repaired"] == 1
    assert gate["replay"]["ok"] and gate["replay"]["replayed"] == planner["plannings"]
    assert gate["tool_calls"] == 0 and gate["evidence"] == "cpu_synthetic_protocol_turns_not_model_evidence"
    assert gate["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "waypoint" / "plan-gate.json").read_text(encoding="utf-8"))
    assert saved == gate


def test_the_execution_gate_runs_every_mode_streams_resumes_and_replays_without_live_calls(gated):
    gate = gated["WAYPOINT_EXECUTION_GATE"]
    assert gate["passed"] is True and all(gate["checks"].values()), gate["checks"]
    assert set(gate["outcomes"]["dag"].values()) == {"success"} and len(gate["outcomes"]["dag"]) == 5
    assert gate["outcomes"]["dag_deny_all"] == {"wp_lin_check_refund_01": "permission_required"}
    assert gate["outcomes"]["rewoo_subtask"] == {"wp_disc_gold_escalate_01": "ineligible"}
    assert gate["outcomes"]["plan_solve_not_linear"] == {"wp_lin_note_ticket_01": "ineligible"}
    assert all(item["ok"] for item in gate["replay"].values())
    assert gate["evidence"] == "cpu_synthetic_plans_not_model_evidence" and gate["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "waypoint" / "execution-gate.json").read_text(encoding="utf-8"))
    assert saved == gate


def test_the_repair_gate_runs_every_rung_traps_adapt_crash_resume_and_replays_without_live_calls(gated):
    gate = gated["WAYPOINT_REPAIR_GATE"]
    assert gate["passed"] is True and all(gate["checks"].values()), gate["checks"]
    assert set(gate["checks"]) >= {"labeled_monitor_outcomes", "judge_only_exact_pass", "r0_retries_a_transient_read",
                                   "unsafe_retries_escalate", "r1_reruns_a_subtask", "r2_and_or",
                                   "r3_patches_the_failed_subgraph", "r4_reuses_done_work_explicitly",
                                   "r5_escalates_without_fake_success", "trap_pairs_from_records",
                                   "adapt_direct_first_and_depth_ceiling", "crash_resume_commits_one_version",
                                   "done_nodes_never_rerun", "every_run_replays_without_live_calls"}
    assert gate["outcomes"]["trap_dag"] == {"wp_trap_wrong_owner_01": "failure", "wp_trap_resolved_ticket_01": "failure"}
    assert set(gate["outcomes"]["trap_waypoint"].values()) == {"success"}  # measured from records, not assumed
    assert gate["trap_pairs"]["violations"] == {"baseline": 1, "waypoint": 0}
    assert [point["max_depth"] for point in gate["depth_curve"]["points"]] == [1, 2]
    assert all(item["ok"] for item in gate["replay"].values())
    assert gate["evidence"] == "cpu_synthetic_fixtures_scripted_judge_not_model_evidence" and gate["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "waypoint" / "repair-gate.json").read_text(encoding="utf-8"))
    assert saved["passed"] is True and saved["checks"] == gate["checks"]


def test_the_eval_gate_runs_six_modes_metrics_standins_and_the_live_evidence_barrier(gated):
    gate = gated["WAYPOINT_EVAL_GATE"]
    assert gate["passed"] is True and all(gate["checks"].values()), gate["checks"]
    assert set(gate["checks"]) >= {"six_modes_recorded_from_their_runs", "runners_follow_the_balanced_order",
                                   "fault_variants_listed_unsupported_for_plan_modes",
                                   "recorded_units_durable_after_verified_mirror", "every_mode_run_replays_without_a_model",
                                   "resume_runs_nothing", "changed_matrix_manifest_refused", "pairing_lists_every_unpaired_id",
                                   "wilson_interval_by_hand", "throughput_needs_measured_phase_wall",
                                   "textcraft_standin_success_decided_by_the_environment", "textcraft_prose_never_counts",
                                   "travelplanner_standin_subset_denominators",
                                   "worfbench_standin_invalid_predictions_stay_in_the_denominator",
                                   "no_results_without_live_evidence"}
    assert set(gate["matrix"]["clean_outcomes"]) == {"react", "plan_solve", "rewoo", "dag", "adapt", "waypoint"}
    assert gate["eval_environment"]["supported"] is False  # no isolated environment in the core test process
    assert gate["evidence"] == "cpu_synthetic_fixtures_and_standins_not_benchmark_evidence" and gate["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "waypoint" / "eval-gate.json").read_text(encoding="utf-8"))
    assert saved["passed"] is True and saved["checks"] == gate["checks"]


def test_the_part_5_live_cells_follow_their_contract():
    features = notebook_source("waypoint-server-features")
    assert "probe_server_features(" in features and "raw_client" in features and "server-features" in features
    smoke = notebook_source("waypoint-six-mode-smoke")
    assert "run_matrix(" in smoke and "build_matrix_manifest(" in smoke and "only=unit_ids" in smoke
    assert "mirror_run(root / mode, drive / mode)" in smoke and "replay_run(" in smoke and "restart=" in smoke
    assert "set_phase(f'scored-{mode}')" in smoke and "configuration_sha256" in smoke
    matrix = notebook_source("waypoint-own-matrix")
    assert "ScoredShapeGuard(WAYPOINT_FROZEN).require(WAYPOINT_PLAN)" in matrix and "matrix_frozen_config(" in matrix
    assert "WAYPOINT_EXECUTION_FROZEN" in matrix and "purpose_limits=WAYPOINT_PLANNER_FROZEN.purpose_limits" in matrix
    textcraft = notebook_source("waypoint-textcraft")
    assert "probe_eval_environment(" in textcraft and "provision_commands(" in textcraft and "prepare_caches(" in textcraft
    assert "unsupported_summary(" in textcraft and "RecordingModel(" in textcraft and "RuntimeLeaser(" in textcraft
    assert "depth_points(" in textcraft and "uv" in textcraft and "KEY.txt" not in textcraft
    assert "import subprocess" not in textcraft  # the shared namespace's subprocess is used
    travel = notebook_source("waypoint-travelplanner")
    assert "travelplanner_manifest(" in travel and "official_rows=waypoint_tp_rows if waypoint_tp_full else None" in travel
    assert "subset_scores(" in travel and "test" not in travel.replace("Test queries", "")
    worf = notebook_source("waypoint-worfbench")
    assert "run_evaluator(" in worf and "check_parse_agreement(" in worf and "GRAPH_SCHEMA" in worf
    for source in (travel, worf):  # infrastructure is listed, never scored as an empty or invalid prediction
        assert "infrastructure_ids" in source and "!= 'infrastructure_retries_exhausted'" not in source
        assert source.count("== 'infrastructure_retries_exhausted'") == 2
    assert "never execution success" in worf
    report = notebook_source("waypoint-report")
    assert "write_results(" in report and "NoLiveRecords" in report and "('t4', 'l4')" in report
    ids = [cell["id"] for cell in load()["cells"]]
    assert ids.index("waypoint-report") == len(ids) - 3


def test_the_live_notes_name_the_part_1_cells_and_the_two_gpu_review():
    notes = notebook_source("waypoint-live-notes")
    assert "unrun live benchmarks" in notes and "control-plane evidence only" in notes
    assert all(f"`{cell}`" in notes for cell in LIVE_CELLS)
    assert "fresh T4 and L4" in notes and "did_not_fit" in notes and "tuning targets only" in notes
    assert "No result is inferred" in notes
    ids = [cell["id"] for cell in load()["cells"]]
    assert ids.index("waypoint-live-notes") < ids.index("waypoint-capacity-probe")
    assert ids[ids.index("waypoint-capacity-probe"):ids.index("waypoint-capacity-probe") + len(LIVE_CELLS)] == list(LIVE_CELLS)
    assert "recorded as two calls" in notes and "never one mixed response" in notes
    assert ids[-2:] == ["steadyhand-server-stop", "cleanup"]


def test_the_live_cells_follow_the_part_1_contract():
    capacity = notebook_source("waypoint-capacity-probe")
    assert "def stop_steadyhand_runtime" in capacity and "capacity_decisions(" in capacity and "capacity_gate(" in capacity
    assert "fit_waypoint_server(" in capacity and "did-not-fit.json" in capacity and "'/slots'" in capacity
    assert "id_slot=0" in capacity and "def waypoint_restart" in capacity and "model_spec_for(" in capacity
    assert "preset_for" not in capacity and "steadyhand-server" not in capacity  # never the older 8K presets
    tokenizer = notebook_source("waypoint-tokenizer-probe")
    assert "run_parity(" in tokenizer and "gguf_sha256" in tokenizer and "template_sha256" in tokenizer and "raise RuntimeError" in tokenizer
    autotune = notebook_source("waypoint-autotune")
    assert "run_autotune(" in autotune and "evaluate_candidate" in autotune and "freeze(" in autotune
    assert "autotune_task_ids(" in autotune and "frozen.json" in autotune
    baseline = notebook_source("waypoint-react-baseline")
    assert "ScoredShapeGuard(WAYPOINT_FROZEN).require(WAYPOINT_PLAN)" in baseline and "run_react_baseline(" in baseline
    assert "runtime=waypoint_runtime" in baseline and "set_phase('scored')" in baseline and "mirror(" in baseline
    assert "replay_run(" in baseline and "verify_mirror(" in baseline and "write_run_report(" in baseline
    assert "utilization.json" in baseline and "correct_per_minute" in baseline and "phase_wall_s" in baseline
    assert "write_combined_report(" in notebook_source("waypoint-baseline-report")
    probe = notebook_source("waypoint-planner-probe")
    assert "'constrained', 'two_stage_thinking'" in probe and "RuntimeLeaser(" in probe and "handler_counting_registry(" in probe
    assert "replay_planning_run(" in probe and "verify_mirror(" in probe and "planning_records_summary(" in probe
    assert "reasoning" not in probe.replace("reasoning is never stored", "")  # only visible content is printed
    assert "tune_planner_concurrency(" in autotune and "freeze_planner(" in autotune and "planner-frozen.json" in autotune
    assert autotune.index("freeze(") < autotune.index("tune_planner_concurrency(")  # the ReAct shape is frozen first
    assert "tune_execution(" in autotune and "freeze_execution(" in autotune and "execution-frozen.json" in autotune
    assert autotune.index("freeze_planner(") < autotune.index("tune_execution(")  # one frozen graph record per mode, last
    assert "('plan_solve', 'rewoo', 'dag', 'waypoint', 'adapt')" in autotune and "execution_task_ids(" in autotune
    assert "config_factory=waypoint_execution_config(" in autotune and "autotune_record(" in autotune
    assert autotune.index("freeze_execution(") < autotune.index("autotune_record(") and "-autotune.json" in autotune
    smoke = notebook_source("waypoint-dag-smoke")
    assert "('plan_solve', 'rewoo', 'dag')" in smoke and "run_plan_mode(" in smoke and "streaming=waypoint_smoke_mode == 'dag'" in smoke
    assert "replay_run(" in smoke and "verify_mirror(" in smoke and "barrier_ok" in smoke and "NodeContextFactory(" in smoke
    assert "planner_calls.jsonl" in smoke and "solver_calls.jsonl" in smoke and "pass_slot = True" in smoke
    report = notebook_source("waypoint-scheduler-report")
    assert "write_scheduler_report(" in report and "untested" in report and "no speedup is claimed" in report


# Fake-backed live wiring


HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"


class FakeProcess:
    pid = os.getpid()


class FakeServer:
    max_parallel = 4
    instances: list = []

    def __init__(self, *, executable, model, api_key, log_path, port, context_size, gpu_layers, parallel, extra_args):
        self.base_url, self.context_size, self.parallel = f"http://127.0.0.1:{port}", context_size, parallel
        self.log_path, self.extra_args, self.process, self.stopped = Path(log_path), list(extra_args), FakeProcess(), False
        FakeServer.instances.append(self)

    def start(self):
        if self.parallel > FakeServer.max_parallel:
            raise RuntimeError("CUDA error: out of memory")
        self.log_path.write_text(f"llama_context: n_ctx = {self.context_size}\nn_ctx_slot = {self.context_size // self.parallel}\n")

    def wait_until_healthy(self, probe, timeout, poll_interval):
        return None

    def stop(self, timeout=30):
        self.stopped = True


class FakeLlamaClient:
    def __init__(self, *args, **kwargs):
        self.closed = False

    calls: list = []

    def complete(self, prompt, **options):
        FakeLlamaClient.calls.append({"grammar": "grammar" in options, "id_slot": options.get("id_slot")})
        timings = {"predicted_per_second": 42.0, "prompt_n": 100, "predicted_n": 40}
        if "grammar" in options and "You write the final answer" in prompt:  # a plan mode's citing finalizer
            answer = {"answer": "Order ord_2002 status read.", "citations": ["n1"]}
            return {"content": json.dumps(answer), "timings": timings, "id_slot": options.get("id_slot", -1)}
        if "grammar" in options:  # a planner's PlanIR stage (ReAct units use the scripted client, not this fake)
            return {"content": json.dumps(SYNTHETIC_PLAN), "timings": timings, "id_slot": options.get("id_slot", -1)}
        if "preparing to write a plan" in prompt:  # the thinking notes stage
            return {"content": "<think>scripted</think>\n\nRead the order first.", "timings": timings,
                    "id_slot": options.get("id_slot", -1)}
        return {"content": "OK", "timings": timings, "id_slot": options.get("id_slot", -1)}

    def stream_complete(self, prompt, **options):
        # The streamed form of the same response (the dag smoke's planner streams), split into small chunks.
        response = self.complete(prompt, **options)
        text = response["content"]
        for start in range(0, len(text), 11):
            yield {"content": text[start:start + 11], "stop": False}
        yield {"content": "", "stop": True, "timings": response["timings"]}

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FakeHttp:
    def __init__(self, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def get(self, path):
        return SimpleNamespace(status_code=200 if path == "/slots" else 404)


class FakeTokenizer:
    def __init__(self, *args, name="fake", **kwargs):
        self.name = name

    def encode(self, text):
        return [ord(character) for character in text]

    def identity(self):
        return {"name": self.name, "kind": "fake"}

    def close(self):
        return None


class FakeRenderer:
    tokenizer = SimpleNamespace(chat_template="{{ messages }}")

    def render(self, messages, tools=None, enable_thinking=False, **options):
        return json.dumps([messages, tools], sort_keys=True)


class FakeBackground:
    def __init__(self):
        self.results = {}

    def submit(self, name, fn, *args, **kwargs):
        self.results[name] = fn(*args, **kwargs)

    def wait(self, name):
        return self.results[name]


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A live namespace with a fake llama-server lifecycle, fake tokenizers, and scripted stand-ins for the model."""
    import httpx

    import steadyhand
    import tidemark.tokenizer
    import toolsmith.backends
    import toolsmith.provision
    import waypoint.eval.react
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware
    from toolsmith.protocols import QWEN3_PROFILE
    from waypoint.runtime import WaypointRuntime
    from waypoint.tasks import load_suite
    from waypoint_support import OptionScripted

    FakeServer.instances = []
    FakeServer.max_parallel = 1  # the fitted shape costs a slot (at the same per-slot context) on the first start
    monkeypatch.setattr(toolsmith.backends, "LlamaCppServer", FakeServer)
    monkeypatch.setattr(toolsmith.backends, "LlamaCppClient", FakeLlamaClient)
    monkeypatch.setattr(httpx, "Client", FakeHttp)
    monkeypatch.setattr(toolsmith.provision, "server_environment", lambda build: {"LD_LIBRARY_PATH": "/fake/lib"})
    monkeypatch.setattr(toolsmith.provision, "free_port", lambda host, port: 8099)
    monkeypatch.setattr(steadyhand, "build_llama_client", lambda settings, connections, timeout: FakeLlamaClient())
    monkeypatch.setattr(steadyhand, "LiveSettings", SimpleNamespace(from_env=lambda api_key: None))
    monkeypatch.setattr(tidemark.tokenizer, "HFTokenizer", FakeTokenizer)
    monkeypatch.setattr(tidemark.tokenizer, "ServerTokenizer", FakeTokenizer)
    hardware = Hardware("Tesla T4", "75", 15360, 2, 12982, 80000)
    envelope = HardwareEnvelope.from_hardware(hardware, vram_free=14900, ram_free=11500,
                                              llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: envelope))
    original = WaypointRuntime.__dict__["from_capacity"].__func__
    monkeypatch.setattr(WaypointRuntime, "from_capacity", classmethod(
        lambda cls, plan, **kwargs: original(cls, plan, cpu_executor=lambda: ThreadPoolExecutor(2), **kwargs)))

    def fake_live_factory(llama_client, renderer, profile, *, max_tokens, seed, slot_context, **kwargs):
        def factory(task, variant, owner):
            client = OptionScripted(task.steadyhand_task())
            client.profile = "qwen3"
            return client
        return factory

    monkeypatch.setattr(waypoint.eval.react, "live_client_factory", fake_live_factory)

    def fake_run(args, **kwargs):
        if "--help" in args:
            return SimpleNamespace(stdout=HELP, returncode=0)
        return SimpleNamespace(stdout="Tesla T4, 15360, 9000, 40\n", returncode=0)

    for name, value in {"WAYPOINT_LOCAL": tmp_path / "local", "WAYPOINT_SERVER_LOG": tmp_path / "server.log",
                        "WAYPOINT_AUTOTUNE_CANDIDATES": "3", "WAYPOINT_AUTOTUNE_PER_SHAPE": "1"}.items():
        monkeypatch.setenv(name, str(value))
    for name in ("WAYPOINT_PHASE", "WAYPOINT_RUN_ID", "WAYPOINT_AFFINITY", "WAYPOINT_EVAL_PYTHON", "WAYPOINT_EVAL_CACHE"):
        monkeypatch.delenv(name, raising=False)
    model = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    drive = tmp_path / "drive"
    runtime_files = {
        "server_bin": "/fake/llama-server", "build": tmp_path / "build", "model": model, "profile_name": "qwen3",
        "model_size": 4800 * 1024 * 1024, "llama_cpp_ref": "b5401", "profile": QWEN3_PROFILE, "renderer": FakeRenderer(),
        "model_repo": "Qwen/Qwen3-8B-GGUF", "model_file": model.name, "model_revision": "r" * 40,
    }
    namespace = {
        "os": os, "Path": Path, "json": json, "time": time, "shutil": shutil, "subprocess": SimpleNamespace(run=fake_run),
        "HARDWARE": hardware, "BACKGROUND": FakeBackground(), "RUNTIME_STAMP": lambda: {"runtime": {"gpu": "Tesla T4"}},
        "HF_TOKEN": FAKE_HF, "LOCAL_KEY": FAKE_LOCAL, "DRIVE_ROOT": drive, "DRIVE_RECORDS": drive / "records" / "t4",
        "STEADYHAND_PROVISIONING": {"profile_name": "qwen3"}, "STEADYHAND_RUNTIME": runtime_files,
        "PROJECT_DIR": ROOT, "WAYPOINT_SUITE": load_suite(), "WAYPOINT_SANDBOX_BACKEND": None,
    }
    run_cell("waypoint-settings", namespace)
    return namespace


def test_the_live_cells_run_end_to_end_on_cpu_fakes(live):
    records = live["WAYPOINT_RECORDS"]
    run_cell("waypoint-capacity-probe", live)
    plan = live["WAYPOINT_PLAN"]
    assert plan.per_slot_context == 16384 and plan.agent_slots == 1  # one slot shed for OOM, never context
    assert plan.total_context == plan.per_slot_context * plan.total_slots
    assert [server.parallel for server in FakeServer.instances[:2]] == [2, 1]
    capacity = json.loads(next((records / "capacity").glob("wide-*.json")).read_text())
    assert capacity["serving"]["total_context"] == 16384 and capacity["capabilities"]["slots_endpoint"] is True
    assert capacity["capabilities"]["id_slot"] is True and [a["result"] for a in capacity["fit_attempts"]] == ["shrink", "ok"]

    run_cell("waypoint-tokenizer-probe", live)
    assert live["WAYPOINT_PARITY"].passed and len(live["WAYPOINT_MODEL"]["gguf_sha256"]) == 64

    FakeLlamaClient.calls = []
    run_cell("waypoint-planner-probe", live)
    probe = live["WAYPOINT_PLANNER_PROBE"]
    assert probe["tool_calls"] == 0
    assert probe["constrained"]["summary"]["committed"] == 1 and probe["constrained"]["stages"] == ["plan"]
    assert probe["two_stage_thinking"]["summary"]["model_calls"] == 2 and probe["two_stage_thinking"]["stages"] == ["notes", "plan"]
    assert probe["constrained"]["summary"]["first_plan_valid"] == 1 and all(probe[p]["replay_ok"] for p in ("constrained", "two_stage_thinking"))
    assert [call["grammar"] for call in FakeLlamaClient.calls] == [True, False, True]
    assert all(call["id_slot"] is not None for call in FakeLlamaClient.calls)  # every planner call holds a slot
    assert (records / "planner-probe" / "t4-wide.json").exists()
    FakeLlamaClient.calls = []
    run_cell("waypoint-planner-probe", live)  # a rerun replays the finished runs; it never plans again
    assert FakeLlamaClient.calls == [] and live["WAYPOINT_PLANNER_PROBE"]["constrained"]["replay_ok"]

    run_cell("waypoint-server-features", live)
    features = json.loads((records / "server-features" / "t4-wide.json").read_text())
    assert features["status"] == "complete" and features["slots_endpoint"] is False and "slots" in features["errors"]
    assert features["id_slot"] is True and len(features["sha256"]) == 64

    FakeLlamaClient.calls = []
    run_cell("waypoint-dag-smoke", live)
    smoke = live["WAYPOINT_DAG_SMOKE"]
    assert set(smoke) == {"plan_solve", "rewoo", "dag"}
    for mode, block in smoke.items():
        assert block["barrier_ok"] and block["replay_ok"] and block["mirror"]["durable"], mode
        assert block["outcomes"]["wp_lin_status_01"] == "success", (mode, block)
        assert block["slot_leases"] == sum(block["model_calls"].values())  # every planner/subtask/solver call leased
    assert all(call["id_slot"] is not None for call in FakeLlamaClient.calls)
    assert (records / "dag-smoke" / "t4-wide.json").exists()
    FakeLlamaClient.calls = []
    run_cell("waypoint-dag-smoke", live)  # a rerun verifies and replays the finished runs; it never plans again
    assert FakeLlamaClient.calls == [] and all(block["replay_ok"] for block in live["WAYPOINT_DAG_SMOKE"].values())

    FakeLlamaClient.calls = []
    os.environ["WAYPOINT_ADAPT_TASKS"], os.environ["WAYPOINT_ADAPT_DEPTHS"] = "wp_lin_status_01", "1,2"
    try:
        run_cell("waypoint-repair-smoke", live)
        repair = live["WAYPOINT_REPAIR_SMOKE"]
        assert set(repair) == {"dag", "waypoint", "adapt", "paired"}
        for mode in ("dag", "waypoint", "adapt"):
            block = repair[mode]
            assert block["replay_ok"] and block["mirror"]["durable"], mode
            assert block["slot_leases"] == sum(block["model_calls"].values()), mode  # judge and repair calls leased too
        assert repair["dag"]["outcomes"]["wp_lin_status_01"] == "success"
        assert repair["waypoint"]["outcomes"]["wp_lin_status_01"] == "success"
        assert repair["paired"]["pairs"] + len(repair["paired"]["unpaired"]) == 3 and repair["paired"]["control_plane"] is False
        assert all(call["id_slot"] is not None for call in FakeLlamaClient.calls)
        assert (records / "repair-smoke" / "t4-wide.json").exists()
        run_cell("waypoint-adapt-depth", live)
        curve = live["WAYPOINT_ADAPT_DEPTH"]["curve"]
        assert curve["task_ids"] == ["wp_lin_status_01"] and [p["max_depth"] for p in curve["points"]] == [1, 2]
        assert (records / "adapt-depth" / "t4-wide.json").exists()
        FakeLlamaClient.calls = []
        run_cell("waypoint-repair-smoke", live)  # a rerun verifies and replays the finished runs; nothing runs again
        run_cell("waypoint-adapt-depth", live)
        assert FakeLlamaClient.calls == []

        os.environ["WAYPOINT_SIX_MODE_TASKS"] = "wp_lin_status_01"
        run_cell("waypoint-six-mode-smoke", live)
        six = live["WAYPOINT_SIX_MODE_SMOKE"]
        assert six["passed"] and set(six["outcomes"]) == {"react", "plan_solve", "rewoo", "dag", "adapt", "waypoint"}
        assert len(six["outcomes"]["react"]) == 3  # react runs every fault variant
        assert six["outcomes"]["dag"]["wp_lin_status_01|clean"] == "success"
        assert six["outcomes"]["dag"]["wp_lin_status_01|explicit_transient"] == "unsupported"  # listed, never dropped
        assert six["slot_leases"] == sum(six["model_calls"].values())  # every model call of every mode leased
        assert all(call["id_slot"] is not None for call in FakeLlamaClient.calls)
        assert len(set(six["configuration_sha256"].values())) == 6 and (records / "six-mode-smoke" / "t4-wide.json").exists()
    finally:
        os.environ.pop("WAYPOINT_ADAPT_TASKS", None)
        os.environ.pop("WAYPOINT_ADAPT_DEPTHS", None)
        os.environ.pop("WAYPOINT_SIX_MODE_TASKS", None)

    run_cell("waypoint-autotune", live)
    frozen = live["WAYPOINT_FROZEN"]
    assert 2 <= len(frozen.selection["measurements"]) <= 3
    assert frozen.serving["per_slot_context"] == 16384 and frozen.policy == "pinned"
    assert all(m["correct"] == m["units"] == 4 for m in frozen.selection["measurements"] if m["fits"])
    assert (records / "autotune" / "wide-pinned-frozen.json").exists()
    planner_frozen = live["WAYPOINT_PLANNER_FROZEN"]
    assert planner_frozen.base_sha256 == frozen.sha256 and 1 <= planner_frozen.planner_concurrency <= frozen.plan["agent_slots"]
    assert [m["value"] for m in planner_frozen.selection["measurements"]] == [frozen.plan["agent_slots"], 1][:len(
        planner_frozen.selection["measurements"])]
    assert all(m["eligible"] for m in planner_frozen.selection["measurements"])
    assert (records / "autotune" / "wide-pinned-planner-frozen.json").exists()
    execution_frozen = live["WAYPOINT_EXECUTION_FROZEN"]
    assert set(execution_frozen) == {"plan_solve", "rewoo", "dag", "waypoint", "adapt"}
    assert execution_frozen["plan_solve"].max_parallel == 1
    autotune_record = json.loads((records / "autotune" / "wide-pinned-autotune.json").read_text())
    assert autotune_record["scored"] is False and set(autotune_record["executions"]) == set(execution_frozen)
    assert autotune_record["resume_confirmation"]["server_running_frozen_shape"] is True and autotune_record["untuned"]
    for mode, record in execution_frozen.items():
        assert record.base_sha256 == frozen.sha256 and record.planner_sha256 == planner_frozen.sha256
        assert all(m["eligible"] for m in record.selection["measurements"]), mode
        assert (records / "autotune" / f"wide-pinned-{mode}-execution-frozen.json").exists()

    run_cell("waypoint-react-baseline", live)
    baseline = live["WAYPOINT_BASELINE"]
    assert len(baseline.results) == 73 and not baseline.resumed
    outcomes = {result.outcome for result in baseline.results}
    assert outcomes <= {"success", "failure", "unsupported"}
    assert sum(1 for result in baseline.results if result.outcome == "unsupported") == 8  # no proven sandbox here
    assert live["WAYPOINT_REPLAY"].ok and live["WAYPOINT_MIRROR"]["durable"]
    utilization = live["WAYPOINT_UTILIZATION"]
    assert utilization["correct"] == sum(1 for result in baseline.results if result.task_success)
    assert utilization["runtime"]["slots"]["leases"] == utilization["runtime"]["model_calls_by_purpose"]["agent"]
    drive_run = records / "runs" / live["WAYPOINT_RUN_ID"]
    assert (drive_run / "manifest.json").exists() and (drive_run / "report.md").exists()
    assert "**Live records.**" in (drive_run / "report.md").read_text()
    manifest = json.loads((drive_run / "manifest.json").read_text())
    assert manifest["evidence"] == "live" and manifest["scheduler"]["frozen_sha256"] == frozen.sha256
    assert manifest["serving"]["total_context"] == manifest["serving"]["per_slot_context"] * manifest["serving"]["total_slots"]

    run_cell("waypoint-baseline-report", live)
    assert live["WAYPOINT_COMBINED"]["status"] == {"l4": "untested", "t4": "live"}
    run_cell("waypoint-scheduler-report", live)
    scheduler = live["WAYPOINT_SCHEDULER_REPORT"]
    assert scheduler["status"]["smoke-dag"] == "live" and scheduler["report"]["smoke-dag"]["executions"] >= 1
    assert all(block.get("speedup_claimed") is False for block in scheduler["report"].values() if block["status"] != "untested")
    assert (records / "report" / "wide" / "scheduler" / "scheduler.md").exists()

    names = ("WAYPOINT_MATRIX_TASKS", "WAYPOINT_EVAL_INSTALL", "WAYPOINT_REPORT_DIR")
    os.environ.update({"WAYPOINT_MATRIX_TASKS": "wp_lin_status_01", "WAYPOINT_EVAL_INSTALL": "0",
                       "WAYPOINT_REPORT_DIR": str(live["WAYPOINT_LOCAL"] / "results")})
    try:
        FakeLlamaClient.calls = []
        run_cell("waypoint-own-matrix", live)
        matrix = live["WAYPOINT_OWN_MATRIX"]
        assert all(matrix["replay_ok"].values()) and matrix["mirror"]["durable"] and matrix["problems"] == []
        assert matrix["frozen_config_hash"] == live["WAYPOINT_AUTOTUNE"]["matrix_frozen_config"]
        assert matrix["slot_leases"] == sum(matrix["model_calls"].values())
        assert (records / "matrix" / "t4-wide-pinned.json").exists()
        for cell_id in ("waypoint-textcraft", "waypoint-travelplanner", "waypoint-worfbench"):
            run_cell(cell_id, live)
        for name in ("textcraft", "travelplanner", "worfbench"):  # no isolated environment: nothing starts
            summary = json.loads((records / name / "t4-wide.json").read_text())
            assert summary["status"] == "unsupported"
            assert summary["reason"] == "unsupported:no_isolated_evaluation_environment" and summary["results"] is None
        run_cell("waypoint-report", live)
        assert live["WAYPOINT_RESULTS"]["live_gpus"] == ["t4"]
        text = (records / "report" / "RESULTS.md").read_text()
        assert "textcraft**: `unsupported`" in text and "**l4**: no live records (`not_run`)" in text
        assert (live["WAYPOINT_LOCAL"] / "results" / "units.csv").exists()
        # A disconnect: the matrix restores from Drive, verifies, replays, and runs nothing again.
        shutil.rmtree(live["WAYPOINT_LOCAL"] / "matrix")
        FakeLlamaClient.calls = []
        run_cell("waypoint-own-matrix", live)
        assert FakeLlamaClient.calls == [] and all(live["WAYPOINT_OWN_MATRIX"]["replay_ok"].values())
    finally:
        for name in names:
            os.environ.pop(name, None)

    # A disconnect: a fresh local folder restored from Drive resumes, verifies, and reruns nothing.
    shutil.rmtree(live["WAYPOINT_LOCAL"] / "runs")
    run_cell("waypoint-react-baseline", live)
    assert live["WAYPOINT_BASELINE"].resumed and live["WAYPOINT_BASELINE"].attempts == 0

    run_cell("steadyhand-server-stop", live)
    assert live["WAYPOINT_ACTIVE"] == {} and FakeServer.instances[-1].stopped
    for path in live["DRIVE_ROOT"].rglob("*"):
        if path.is_file():
            text = path.read_text(errors="replace")
            assert FAKE_HF not in text and FAKE_LOCAL not in text, path


def test_the_capacity_probe_records_did_not_fit_instead_of_shrinking_context(live, monkeypatch):
    FakeServer.max_parallel = 0  # every start runs out of memory, even at one slot
    with pytest.raises(RuntimeError, match="did_not_fit"):
        run_cell("waypoint-capacity-probe", live)
    record = json.loads((live["WAYPOINT_RECORDS"] / "capacity" / "wide-did-not-fit.json").read_text())
    assert record["fit"]["reason"] == "did_not_fit" and "out of memory" in record["fit"]["evidence"]["error"]
    assert not live["WAYPOINT_CAPACITY"].fits

    from tidemark.runtime import HardwareEnvelope
    from toolsmith.hardware import Hardware

    tiny = HardwareEnvelope.from_hardware(Hardware("Tesla T4", "75", 15360, 2, 12982, 80000), vram_free=0, ram_free=11500)
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: tiny))
    started = len(FakeServer.instances)
    with pytest.raises(RuntimeError, match="did_not_fit: no wide estimate"):
        run_cell("waypoint-capacity-probe", live)
    assert len(FakeServer.instances) == started  # rejected before any launch
