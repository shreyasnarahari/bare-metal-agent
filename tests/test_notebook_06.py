"""Structure, shared cells, plan links, the real CPU gates, and fake-backed live-cell wiring of the Plumbline notebook
(including part 2's autotune, frozen clean baseline, a simulated disconnect, exact resume, and a Drive restore, part 3's
grader/statistics gates, power plan, record-only baseline report, and regression gate, and part 4's condition/triage gates,
the unscored four-family condition smoke, and the record-only triage report)."""

import ast
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "06_plumbline.ipynb"
TOOLSMITH_NOTEBOOK = ROOT / "notebooks" / "01_toolsmith.ipynb"
STEADYHAND_NOTEBOOK = ROOT / "notebooks" / "02_steadyhand.ipynb"
SHARED_SETUP_CELLS = ("environment", "drive-and-secrets", "install-project", "hardware")
SHARED_RUNTIME_CELLS = ("steadyhand-runtime", "steadyhand-server-stop", "cleanup")
CELL_IDS = [
    "introduction",
    "environment",
    "drive-and-secrets",
    "install-project",
    "hardware",
    "plumbline-plan",
    "plumbline-runtime-notes",
    "plumbline-settings",
    "steadyhand-runtime",
    "plumbline-cpu-gate",
    "plumbline-suite-gate",
    "plumbline-runner-gate",
    "plumbline-grader-gate",
    "plumbline-stats-gate",
    "plumbline-condition-gate",
    "plumbline-triage-gate",
    "plumbline-public-gate",
    "plumbline-power-plan",
    "plumbline-live-notes",
    "plumbline-capacity-probe",
    "plumbline-tokenizer-probe",
    "plumbline-agent-smoke",
    "plumbline-autotune",
    "plumbline-clean-baseline",
    "plumbline-baseline-report",
    "plumbline-regression-gate",
    "plumbline-condition-smoke",
    "plumbline-triage-report",
    "plumbline-public-environment",
    "plumbline-bfcl-smoke",
    "plumbline-bfcl",
    "plumbline-tau2-smoke",
    "plumbline-tau2",
    "plumbline-vllm-probe",
    "plumbline-determinism",
    "plumbline-full-matrix",
    "plumbline-compare",
    "plumbline-report",
    "steadyhand-server-stop",
    "cleanup",
]
PART1_LIVE_CELLS = ("plumbline-capacity-probe", "plumbline-tokenizer-probe", "plumbline-agent-smoke")
PART2_LIVE_CELLS = ("plumbline-autotune", "plumbline-clean-baseline")
PART3_LIVE_CELLS = ("plumbline-baseline-report", "plumbline-regression-gate")
PART4_LIVE_CELLS = ("plumbline-condition-smoke", "plumbline-triage-report")
PART5_LIVE_CELLS = ("plumbline-public-environment", "plumbline-bfcl-smoke", "plumbline-bfcl", "plumbline-tau2-smoke",
                    "plumbline-tau2", "plumbline-vllm-probe", "plumbline-determinism", "plumbline-full-matrix",
                    "plumbline-compare", "plumbline-report")
LIVE_CELLS = (*PART1_LIVE_CELLS, *PART2_LIVE_CELLS, *PART3_LIVE_CELLS, *PART4_LIVE_CELLS, *PART5_LIVE_CELLS)
PLUMBLINE_MODULES = {"plumbline", "plumbline.types", "plumbline.suite", "plumbline.snapshots", "plumbline.oracles",
                     "plumbline.adapters", "plumbline.manifest", "plumbline.replay", "plumbline.eval",
                     "plumbline.eval.controls",  # part 1
                     "plumbline.grid", "plumbline.queue", "plumbline.runner", "plumbline.runtime", "plumbline.eval.runner",
                     "plumbline.eval.tuning", "plumbline.eval.live",  # part 2
                     "plumbline.grading", "plumbline.stats", "plumbline.reliability", "plumbline.compare", "plumbline.cli",
                     "plumbline.eval.metrics", "plumbline.eval.report", "plumbline.eval.gates",  # part 3
                     "plumbline.conditions", "plumbline.faults", "plumbline.perturbations", "plumbline.paraphrases",
                     "plumbline.triage", "plumbline.eval.audit",  # part 4
                     "plumbline.eval.datasets", "plumbline.eval.bfcl", "plumbline.eval.tau2", "plumbline.eval.broker",
                     "plumbline.eval.determinism"}  # part 5; there is no part 6
FAKE_HF, FAKE_LOCAL = "hf-fake-token-0123456789", "local-fake-key-0123456789"


def load(path=NOTEBOOK_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def cell(cell_id, path=NOTEBOOK_PATH):
    return next(item for item in load(path)["cells"] if item["id"] == cell_id)


def notebook_source(cell_id, path=NOTEBOOK_PATH):
    return "".join(cell(cell_id, path)["source"])


def run_cell(cell_id, namespace):
    exec(compile(notebook_source(cell_id), f"{NOTEBOOK_PATH}:{cell_id}", "exec"), namespace)
    return namespace


def test_the_cells_are_valid_unique_ordered_and_have_no_outputs():
    notebook = load()
    ids = [item["id"] for item in notebook["cells"]]

    assert ids == CELL_IDS
    assert len(ids) == len(set(ids))
    assert notebook["metadata"]["accelerator"] == "GPU"
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            assert item["execution_count"] is None and item["outputs"] == []
            source = "".join(item["source"])
            assert source.startswith("# "), item["id"]
            ast.parse(source, filename=f"{NOTEBOOK_PATH}:{item['id']}")


def test_shared_cells_match_their_canonical_notebooks_byte_for_byte():
    for cell_id in SHARED_SETUP_CELLS:
        assert cell(cell_id) == cell(cell_id, TOOLSMITH_NOTEBOOK), cell_id
    for cell_id in SHARED_RUNTIME_CELLS:
        assert cell(cell_id) == cell(cell_id, STEADYHAND_NOTEBOOK), cell_id


def test_the_introduction_plan_and_live_notes_are_honest_about_implemented_and_pending_work():
    intro = notebook_source("introduction")
    assert all(name in intro for name in (
        "01_toolsmith.ipynb", "02_steadyhand.ipynb", "03_bulkhead.ipynb", "04_tidemark.ipynb", "05_waypoint.ipynb",
    ))
    assert "Plumbline/Handoff.md" in intro and "tests/test_notebook_06.py" in intro
    assert "Parts 1–5 are implemented on CPU" in intro and "src/plumbline/" in intro and "Part 5 is pending" not in intro
    assert "plumbline-public-gate" in intro and "slot-leased recording broker" in intro and "τ²-bench 2.0" in intro
    assert "plumbline-condition-gate" in intro and "plumbline-triage-gate" in intro and "raw-model faults" in intro
    assert "50 reviewed CPU synthetic failures" in intro
    assert "SQLite episode queue" in intro and "plumbline-runner-gate" in intro
    assert "plumbline-grader-gate" in intro and "plumbline-stats-gate" in intro and "plumbline-power-plan" in intro
    assert "unbiased pass^k" in intro and "plumbline compare" in intro and "hypothetical plan" in intro
    assert "No live GPU run" in intro and "no live metrics are claimed" in intro
    assert "byte for byte" in intro and "existing components" in intro and "never model scores" in intro
    assert all(cell_id in intro for cell_id in LIVE_CELLS)

    plan = notebook_source("plumbline-plan")
    assert all(f"{part}." in plan for part in range(1, 6))
    assert plan.count("**Implemented on CPU; live T4/L4 review pending.**") == 5
    assert plan.count("**Pending implementation; live T4/L4 benchmarks unrun.**") == 0
    assert "implementation commit" in plan and "separate pre-GPU Handoff commit" in plan
    assert "before the user's separate GPU run" in plan and "pushed_acceptance_pending" in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "Planning documents alone do not trigger" in plan
    assert "user reviews GPU results and fixes independently" in plan
    assert "never blocks the next numbered implementation part" in plan
    assert "Unrelated dirty files" in plan

    notes = notebook_source("plumbline-live-notes")
    assert "All live benchmarks are pending" in notes and all(cell_id in notes for cell_id in LIVE_CELLS)
    assert "unsupported:web_search_backend" in notes and "requested-scope subset" in notes and "never with reduced context" in notes
    assert "plumbing only" in notes and "never infrastructure" in notes and "PLUMBLINE_HAND_LABELS" in notes
    assert "never manufactures run B" in notes and "record-only" in notes and "not_run" in notes
    assert "unscored" in notes and "scored" in notes and "never called the full matrix" in notes
    assert "fresh T4 and L4" in notes and "did_not_fit" in notes and "unsupported" in notes
    assert "No live GPU run" in notes and "no result is inferred" in notes and "unranked live plumbing evidence" in notes
    assert "plan_capacity" in notes and "fit_capacity" in notes and "total_context = per_slot_context * total_slots" in notes
    assert "8K presets are not Plumbline's plan" in notes
    assert "95%/85%" in notes and "Ordinary replay" in notes


def test_the_runtime_notes_require_detected_capacity_and_useful_frozen_execution():
    notes = notebook_source("plumbline-runtime-notes")
    assert "toolsmith.hardware" in notes and "Qwen3-8B Q4_K_M" in notes
    assert "T4 two slots" in notes and "L4 four slots" in notes and "32K" in notes
    assert "total_context = per_slot_context * total_slots" in notes
    assert "did_not_fit" in notes and "separate explicit profile" in notes
    assert "unscored autotune" in notes and "correct replay-clean tasks per minute" in notes
    assert "pinned" in notes and "work_conserving" in notes and "artificial work" in notes
    assert "shared bounded CPU process pools" in notes and "RAM-bounded" in notes
    assert "CPU-resident batched embeddings" in notes and "never block a model-ready worker" in notes
    assert "95%" in notes and "85%" in notes and "model-ready" in notes and "CPU-ready" in notes
    assert "whole-phase wall time" in notes and "user-simulator" in notes


def test_no_secret_values_later_part_imports_or_destructive_commands_in_the_source():
    source = "\n".join("".join(item["source"]) for item in load()["cells"])
    assert "userdata.get(name)" in source
    assert "hf_" not in source.replace("hf_source", "").replace("hf-cache", "")
    assert "reset', '--hard" not in source and "fuser" not in source and "sys.modules" not in source
    for item in load()["cells"]:
        if item["cell_type"] != "code":
            continue
        tree = ast.parse("".join(item["source"]))
        modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        plumbline = {module for module in modules if module == "plumbline" or module.startswith("plumbline.")}
        assert plumbline <= PLUMBLINE_MODULES, (item["id"], plumbline - PLUMBLINE_MODULES)
        if item["id"] == "plumbline-cpu-gate":
            assert not plumbline  # the starting gate executes existing components only
        if item["id"] in (*SHARED_SETUP_CELLS, *SHARED_RUNTIME_CELLS):
            continue
        for line in "".join(item["source"]).splitlines():
            if "print(" in line or "atomic_write_json(" in line:
                assert "HF_TOKEN" not in line and "LOCAL_KEY" not in line


def test_functions_declare_the_module_state_they_reassign():
    module_state, functions = set(), []
    for item in load()["cells"]:
        if item["cell_type"] != "code":
            continue
        tree = ast.parse("".join(item["source"]))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                module_state.update(target.id for target in node.targets if isinstance(target, ast.Name) and target.id.isupper())
        functions.extend((item["id"], node) for node in ast.walk(tree) if isinstance(node, ast.FunctionDef))
    undeclared = []
    for cell_id, function in functions:
        declared = {name for node in ast.walk(function) if isinstance(node, ast.Global) for name in node.names}
        assigned = {node.id for node in ast.walk(function) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        undeclared += [f"{cell_id}:{function.name}:{name}" for name in sorted((assigned & module_state) - declared)]
    assert undeclared == []


def test_the_settings_cell_selects_qwen3_and_derives_local_and_per_gpu_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("PLUMBLINE_PHASE", raising=False)
    monkeypatch.delenv("PLUMBLINE_RUN_ID", raising=False)
    monkeypatch.delenv("PLUMBLINE_AFFINITY", raising=False)
    monkeypatch.delenv("PLUMBLINE_TRIALS", raising=False)
    monkeypatch.setenv("PLUMBLINE_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "records" / "t4"}
    run_cell("plumbline-settings", namespace)

    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide"
    assert namespace["PLUMBLINE_PHASE"] == "qwen3/wide" and namespace["PLUMBLINE_SHAPE"] == "wide"
    assert namespace["PLUMBLINE_AFFINITY"] == "pinned" and namespace["PLUMBLINE_TRIALS"] == 8
    assert namespace["PLUMBLINE_RUN_ID"] == "pl1-clean-t4-wide"
    assert namespace["PLUMBLINE_RECORDS"] == tmp_path / "records" / "t4" / "plumbline"
    assert namespace["PLUMBLINE_RECORDS"].is_dir() and namespace["PLUMBLINE_LOCAL"].is_dir()

    monkeypatch.setenv("PLUMBLINE_PHASE", "qwen3/tall")
    monkeypatch.setenv("PLUMBLINE_AFFINITY", "work_conserving")
    tall = run_cell("plumbline-settings", dict(namespace))
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/tall"
    assert tall["PLUMBLINE_RUN_ID"] == "pl1-clean-t4-tall-wc"

    monkeypatch.setenv("PLUMBLINE_AFFINITY", "both")
    with pytest.raises(ValueError, match="never mixed"):
        run_cell("plumbline-settings", dict(namespace))
    monkeypatch.setenv("PLUMBLINE_PHASE", "qwen35/wide")
    with pytest.raises(ValueError, match="separate explicit profiles"):
        run_cell("plumbline-settings", dict(namespace))


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    """Run the settings cell and both real CPU gates once, without provisioning, a model, or the sandbox."""
    tmp = tmp_path_factory.mktemp("plumbline-gate")
    names = ("PLUMBLINE_LOCAL", "PLUMBLINE_PHASE", "PLUMBLINE_RUN_ID", "PLUMBLINE_AFFINITY", "PLUMBLINE_TRIALS",
             "PLUMBLINE_SANDBOX")
    saved = {name: os.environ.get(name) for name in names}
    os.environ["PLUMBLINE_LOCAL"] = str(tmp / "local")
    os.environ["PLUMBLINE_SANDBOX"] = "0"
    for name in ("PLUMBLINE_PHASE", "PLUMBLINE_RUN_ID", "PLUMBLINE_AFFINITY", "PLUMBLINE_TRIALS"):
        os.environ.pop(name, None)
    namespace = {
        "PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp / "records" / "t4", "os": os, "Path": Path, "json": json,
        "shutil": shutil,
    }
    try:
        for cell_id in ("plumbline-settings", "plumbline-cpu-gate", "plumbline-suite-gate", "plumbline-runner-gate",
                        "plumbline-grader-gate", "plumbline-stats-gate", "plumbline-condition-gate",
                        "plumbline-triage-gate", "plumbline-public-gate", "plumbline-power-plan"):
            run_cell(cell_id, namespace)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    namespace["_tmp"] = tmp
    return namespace


def test_the_real_cpu_gate_executes_only_existing_components(gated):
    status = gated["PLUMBLINE_STATUS"]
    assert status["passed"] is True
    assert status["implementation_present"] is True
    assert status["implementation_status"] == "part_5_public_adapters_determinism_and_evaluation"
    assert status["existing_suite"]["tasks"] == 60
    assert status["golden_replays"] == 3
    assert status["existing_scripted_baseline"] == {
        "tasks_run": 2, "replayed": 2, "evidence": "cpu_scripted_control_only",
    }
    assert status["existing_tool_grammar"]["tool"] == "get_order"
    for gpu, slots in (("t4", 2), ("l4", 4)):
        capacity = status["synthetic_capacity_checks"][gpu]
        assert capacity["total_slots"] == slots and capacity["per_slot_context"] == 16384
        assert capacity["total_context"] == capacity["per_slot_context"] * capacity["total_slots"]
        assert capacity["impossible_candidate"] == "did_not_fit"
    assert status["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert status["waypoint_suite"]["tasks"] == 36
    assert status["waypoint_suite"]["shapes"] == {"fan_out_fan_in": 9, "linear": 10, "needs_discovery": 9, "trap": 8}
    assert status["waypoint_sample"] == {
        "tasks_run": 4, "succeeded": 4, "replayed": 4, "evidence": "cpu_scripted_control_only",
    }
    assert status["evidence"] == "existing_components_cpu_control_only"
    assert status["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "plumbline" / "cpu-gate.json").read_text(encoding="utf-8"))
    assert saved == status


def test_the_suite_gate_checks_references_nulls_and_replay_without_a_model(gated):
    gate = gated["PLUMBLINE_SUITE_GATE"]
    assert gate["passed"] is True and gate["stage"] == "complete" and gate["evidence"] == "cpu_control_not_a_model_result"
    assert gate["suite"]["tasks"] == 36 and gate["suite"]["suite_version"] == "plumbline_core_v1"
    assert gate["reference"]["store"] == {"tasks": 28, "passed": 28}
    assert gate["reference"]["sandbox"]["untested"] == 8 and gate["reference"]["sandbox"]["passed"] == 0
    assert gate["sandbox_backend"] == {"proven": False, "reason": "disabled by PLUMBLINE_SANDBOX=0", "identity": None}
    assert gate["null"]["ordinary"] == 36 and gate["null"]["rejected"] == 36 and gate["null"]["accepted_by_null"] == []
    assert gate["replay"] == {"reference": {"records": 36, "replayed": 28, "skipped": 8, "ok": True},
                              "null": {"records": 36, "replayed": 36, "skipped": 0, "ok": True}}
    assert gate["defects"] == {"impossible_reference": [], "broken_oracle": [], "vacuous_oracle": []}
    assert gate["mirror"]["durable"] is True
    records = gated["_tmp"] / "records" / "t4" / "plumbline"
    assert json.loads((records / "suite-gate.json").read_text(encoding="utf-8")) == gate
    assert (records / gate["records"] / "reference" / "experiment.json").is_file()


def test_the_runner_gate_executes_the_queue_runner_crash_replay_and_restore_checks(gated):
    gate = gated["PLUMBLINE_RUNNER_GATE"]
    assert gate["passed"] is True and gate["evidence"] == "cpu_scripted_control_plane_not_a_model_result"
    assert len(gate["checks"]) == 17 and all(gate["checks"].values())
    assert gate["details"]["six_mode_statuses"] == {"passed": 12, "unsupported": 12}
    assert set(gate["details"]["crash_boundaries"]) == {"after_claim", "after_environment", "after_agent", "after_oracle",
                                                        "after_record", "after_replay", "after_commit", "after_publish"}
    assert gate["details"]["retries"] == {"wp_lin_status_01": "passed",
                                          "wp_lin_refund_01": "infrastructure_retries_exhausted"}
    assert gate["details"]["restore"]["committed"] == 24 and gate["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "plumbline" / "runner-gate.json").read_text(encoding="utf-8"))
    assert saved == gate


def test_the_part_3_cpu_gates_grade_records_check_every_estimator_and_write_a_hypothetical_power_plan(gated):
    records = gated["_tmp"] / "records" / "t4" / "plumbline"
    grader = gated["PLUMBLINE_GRADER_GATE"]
    assert grader["passed"] is True and grader["evidence"] == "cpu_scripted_or_synthetic_not_a_model_result"
    assert len(grader["checks"]) == 12 and all(grader["checks"].values()) and grader["live_results"] == "not_run"
    assert {"forbidden_call", "write_outside_allowed"} <= set(grader["details"]["violations"]["kinds"])
    assert grader["details"]["confidence"]["calls_by_purpose"]["confidence"] == grader["details"]["confidence"]["written"]
    assert json.loads((records / "grader-gate.json").read_text(encoding="utf-8")) == grader
    stats = gated["PLUMBLINE_STATS_GATE"]
    assert stats["passed"] is True and len(stats["checks"]) == 10 and all(stats["checks"].values())
    assert stats["details"]["exits"] == {"regression": 1, "accepted": 0, "incompatible": 2, "bad_gate": 2}
    assert 0.90 <= stats["details"]["coverage"]["cr1_normal"] <= 0.99 and stats["details"]["coverage"]["trial_level_wilson"] < 0.85
    assert json.loads((records / "stats-gate.json").read_text(encoding="utf-8")) == stats
    plan = gated["PLUMBLINE_POWER_PLAN"]
    assert plan["hypothetical"] is True and plan["plan"]["hypothetical"] is True and plan["status"] == "planned"
    assert plan["budget"]["approved_scope"] == "pending_user_review" and plan["declared_assumptions"]["drop"] == 0.05
    assert {row["method"] for row in plan["plan"]["grid"]} == {"monte_carlo"}
    assert json.loads((records / "power-plan" / "wide-plan.json").read_text(encoding="utf-8")) == plan


def test_the_part_4_cpu_gates_validate_conditions_and_audit_triage_on_cpu_records(gated):
    records = gated["_tmp"] / "records" / "t4" / "plumbline"
    condition = gated["PLUMBLINE_CONDITION_GATE"]
    assert condition["passed"] is True and condition["evidence"] == "cpu_scripted_conditions_not_a_model_result"
    assert len(condition["checks"]) == 22 and all(condition["checks"].values()) and condition["live_results"] == "not_run"
    validation = condition["details"]["validation"]
    assert validation["invalid"] == [] and validation["statuses"]["valid"] > 0 and validation["statuses"]["untested"] > 0
    smoke = condition["details"]["smoke"]
    assert smoke["replay"] is True and set(smoke["statuses"]) >= {"clean", "fault:tool_transient",
                                                                  "env-perturb:json_field_order",
                                                                  "prompt-perturb:paraphrase"}
    assert smoke["statuses"]["fault:model_timeout_first_call"]["failed"] == 9  # deliberate, never infrastructure
    assert json.loads((records / "condition-gate.json").read_text(encoding="utf-8")) == condition
    triage = gated["PLUMBLINE_TRIAGE_GATE"]
    assert triage["passed"] is True and triage["evidence"] == "cpu_synthetic_triage_not_live_agreement"
    assert len(triage["checks"]) == 11 and all(triage["checks"].values())
    agreement = triage["details"]["agreement"]
    assert agreement["pairs"] == 50 and agreement["exact"]["total"] == 50
    assert agreement["exact"]["agree"] + len(triage["details"]["disagreements"]) == 50  # every disagreement is listed
    assert "never live agreement" in triage["interpretation"]
    assert json.loads((records / "triage-gate.json").read_text(encoding="utf-8")) == triage


def test_the_part_5_public_gate_checks_adapters_broker_determinism_and_the_report_barrier_on_stand_ins(gated):
    records = gated["_tmp"] / "records" / "t4" / "plumbline"
    gate = gated["PLUMBLINE_PUBLIC_GATE"]
    assert gate["passed"] is True and gate["evidence"] == "cpu_standin_public_adapters_not_a_benchmark_result"
    assert len(gate["checks"]) == 11 and all(gate["checks"].values()) and gate["live_results"] == "not_run"
    assert gate["details"]["refusals"] == {"unrecorded": "unrecorded_request", "hosted_default": "profile_not_allowed",
                                           "secret": "invalid_request"}
    assert gate["details"]["manifests"]["bfcl"]["excluded"]["multi_turn_base_2"] == "unsupported:web_search_backend"
    assert gate["details"]["determinism"]["cells"]["t4"] == {"single": "concurrency_1", "candidate": "concurrency_2"}
    assert "never a BFCL, tau2-bench, determinism, or utilization result" in gate["interpretation"]
    assert json.loads((records / "public-gate.json").read_text(encoding="utf-8")) == gate


def _sandbox_reason():
    from waypoint_support import sandbox_probe

    return sandbox_probe()


@pytest.mark.skipif(_sandbox_reason()[0] is None, reason=_sandbox_reason()[1] or "")
def test_the_suite_gate_runs_sandbox_references_behind_a_proven_backend(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUMBLINE_LOCAL", str(tmp_path / "local"))
    for name in ("PLUMBLINE_SANDBOX", "PLUMBLINE_PHASE", "PLUMBLINE_RUN_ID", "PLUMBLINE_AFFINITY", "PLUMBLINE_TRIALS"):
        monkeypatch.delenv(name, raising=False)
    namespace = {"PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp_path / "records" / "t4", "os": os, "Path": Path, "json": json,
                 "shutil": shutil}
    run_cell("plumbline-settings", namespace)
    run_cell("plumbline-suite-gate", namespace)
    gate = namespace["PLUMBLINE_SUITE_GATE"]
    assert gate["passed"] and gate["sandbox_backend"]["proven"] and gate["sandbox_backend"]["identity"]["tier"]
    assert gate["reference"]["sandbox"]["status"] == "executed_sandbox" and gate["reference"]["sandbox"]["passed"] == 8
    assert gate["replay"]["reference"] == {"records": 36, "replayed": 36, "skipped": 0, "ok": True}


def test_the_live_cells_follow_the_part_1_and_part_2_contracts():
    ids = [item["id"] for item in load()["cells"]]
    start = ids.index("plumbline-live-notes") + 1
    assert ids[start:start + len(LIVE_CELLS)] == list(LIVE_CELLS)
    assert ids.index("plumbline-suite-gate") == ids.index("plumbline-cpu-gate") + 1
    assert ids.index("plumbline-runner-gate") == ids.index("plumbline-suite-gate") + 1
    assert ids[ids.index("plumbline-runner-gate") + 1:ids.index("plumbline-runner-gate") + 7] == [
        "plumbline-grader-gate", "plumbline-stats-gate", "plumbline-condition-gate", "plumbline-triage-gate",
        "plumbline-public-gate", "plumbline-power-plan"]
    assert ids.index("plumbline-public-environment") == ids.index("plumbline-triage-report") + 1
    assert ids.index("plumbline-full-matrix") > ids.index("plumbline-autotune") > ids.index("plumbline-power-plan")
    environment = notebook_source("plumbline-public-environment")
    assert "probe_public_environment(" in environment and "public_provision_commands(" in environment
    assert "REMOTE_OPENAI_BASE_URL" in environment and "HF_TOKEN" not in environment
    for cell_id in ("plumbline-bfcl-smoke", "plumbline-bfcl", "plumbline-tau2-smoke", "plumbline-tau2"):
        source = notebook_source(cell_id)
        assert "unsupported_record(" in source and "PLUMBLINE_PUBLIC_ENV[" in source
    smoke = notebook_source("plumbline-bfcl-smoke")
    assert "FrozenShapeViolation" in smoke and "select_public_fleet(" in smoke and "secrets=(HF_TOKEN, LOCAL_KEY)" in smoke
    assert "live_public_broker(" in smoke and "run_public_phase(" in smoke and "UNSCORED" in smoke
    probe = notebook_source("plumbline-vllm-probe")
    assert ".stop(timeout=30)" in probe and "plumbline_restart(PLUMBLINE_PLAN)" in probe and "support_status(" in probe
    assert "concurrency_cells(" in probe and "PLUMBLINE_FROZEN.require(" in probe
    determinism = notebook_source("plumbline-determinism")
    assert "run_design(" in determinism and "variance_table(" in determinism and "plumbline_restart(PLUMBLINE_PLAN)" in determinism
    matrix = notebook_source("plumbline-full-matrix")
    assert "approved_scope(" in matrix and "run_full_matrix(" in matrix and "full_matrix_specs(" in matrix
    assert "PLUMBLINE_MODES" in matrix and "restore_checkpoint(" in matrix and "FrozenShapeViolation" in matrix
    assert "run B is never manufactured" in notebook_source("plumbline-compare")
    final = notebook_source("plumbline-report")
    assert "write_final_report(" in final and "NoLiveEvidence" in final and "replay_triage(" in final
    assert ids.index("plumbline-condition-smoke") == ids.index("plumbline-regression-gate") + 1
    assert ids.index("plumbline-triage-report") == ids.index("plumbline-condition-smoke") + 1
    smoke_cell = notebook_source("plumbline-condition-smoke")
    assert "run_condition_smoke(" in smoke_cell and "condition_smoke_specs(" in smoke_cell and "UNSCORED" in smoke_cell
    assert "PLUMBLINE_FROZEN.require(" in smoke_cell and "FrozenShapeViolation" in smoke_cell
    assert "restore_checkpoint(" in smoke_cell and "secrets=(HF_TOKEN, LOCAL_KEY)" in smoke_cell
    triage_cell = notebook_source("plumbline-triage-report")
    assert "triage_run(" in triage_cell and "replay_triage(" in triage_cell and "write_report(" in triage_cell
    assert "PLUMBLINE_HAND_LABELS" in triage_cell and "expected_cohort='live'" in triage_cell and "not_run" in triage_cell
    assert ids.index("plumbline-baseline-report") == ids.index("plumbline-clean-baseline") + 1
    assert ids.index("plumbline-regression-gate") == ids.index("plumbline-baseline-report") + 1
    report = notebook_source("plumbline-baseline-report")
    assert "grade_run(" in report and "replay_grades(" in report and "collect_confidence(" in report
    assert "write_report(" in report and "submit=plumbline_report_runtime.submit_cpu" in report
    assert "PLUMBLINE_CONFIDENCE" in report and "summaries={PLUMBLINE_BASELINE_ID: PLUMBLINE_CLEAN_BASELINE}" in report
    regression = notebook_source("plumbline-regression-gate")
    assert regression.index("GateConfig.from_dict(") < regression.index("compare_runs(")
    assert "insufficient_evidence" in regression and "never manufactures run B" in regression
    assert "restore_checkpoint(" in regression and "PLUMBLINE_COMPARE_A" in regression
    power = notebook_source("plumbline-power-plan")
    assert "power_plan(" in power and "pending_user_review" in power and "never a result" in power
    assert ids.index("plumbline-autotune") == ids.index("plumbline-agent-smoke") + 1
    assert ids.index("plumbline-clean-baseline") == ids.index("plumbline-autotune") + 1
    autotune = notebook_source("plumbline-autotune")
    assert "run_plumbline_autotune(" in autotune and "freeze_plumbline(" in autotune and "confirm_frozen(" in autotune
    assert "reusable(" in autotune and "def plumbline_restart(plan):" in autotune and "global PLUMBLINE_ACTIVE" in autotune
    assert "PlumblineRuntime.from_capacity(" in autotune and "Unscored" in autotune
    baseline = notebook_source("plumbline-clean-baseline")
    assert "PLUMBLINE_FROZEN.require(" in baseline and "run_clean_baseline(" in baseline and "restore_checkpoint(" in baseline
    assert "scheduler=PLUMBLINE_FROZEN.scheduler_identity()" in baseline and "evidence_class='live'" in baseline
    assert "FrozenShapeViolation" in baseline and "secrets=(HF_TOKEN, LOCAL_KEY)" in baseline
    assert ids[-2:] == ["steadyhand-server-stop", "cleanup"]
    capacity = notebook_source("plumbline-capacity-probe")
    assert "def stop_steadyhand_runtime():" in capacity and "global PLUMBLINE_ACTIVE" in capacity
    assert "capacity_decisions(" in capacity and "fit_waypoint_server(" in capacity
    assert "plan_capacity" in capacity and "fit_capacity" in capacity and "did_not_fit" in capacity
    assert "serving_identity(PLUMBLINE_PLAN)" in capacity and "HardwareEnvelope.detect(" in capacity
    assert "PRESETS" not in capacity and "8192" not in capacity
    tokenizer = notebook_source("plumbline-tokenizer-probe")
    assert "run_parity(" in tokenizer and "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785" in tokenizer
    assert "7c41481f57cb95916b40956ab2f0b139b296d974" in tokenizer and "5027783488" in tokenizer
    smoke = notebook_source("plumbline-agent-smoke")
    assert "OwnSuiteAdapter(" in smoke and "replay_experiment(" in smoke and "'unranked_live_plumbing'" in smoke
    assert "'accuracy': None" in smoke and "pass_slot = True" in smoke and "evidence_class='live'" in smoke
    assert "mirror_run(" in smoke and "secrets=(HF_TOKEN, LOCAL_KEY)" in smoke


# Fake-backed live wiring (no server, GPU, model, or network)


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
    calls: list = []

    def __init__(self, *args, **kwargs):
        self.closed = False

    def complete(self, prompt, **options):
        FakeLlamaClient.calls.append({"id_slot": options.get("id_slot")})
        timings = {"predicted_per_second": 42.0, "prompt_n": 100, "predicted_n": 40}
        return {"content": "OK", "timings": timings, "id_slot": options.get("id_slot", -1)}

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
    """A live namespace with a fake llama-server lifecycle, fake tokenizers, and the scripted client as the model."""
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
    from waypoint_support import OptionScripted

    FakeServer.instances = []
    FakeServer.max_parallel = 1  # the fitted shape costs a slot (at the same per-slot context) on the first start
    FakeLlamaClient.calls = []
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
    import plumbline.eval.runner
    from plumbline.runtime import PlumblineRuntime

    plumbline_original = PlumblineRuntime.__dict__["from_capacity"].__func__
    monkeypatch.setattr(PlumblineRuntime, "from_capacity", classmethod(
        lambda cls, plan, **kwargs: plumbline_original(cls, plan, cpu_executor=lambda: ThreadPoolExecutor(2), **kwargs)))
    broker_calls, crash_after = [], {"n": None}

    def fake_live_brokers(llama_client, renderer, profile, *, runtime, capacity=None, secrets=(), max_tokens=512,
                          slot_context=None, **kwargs):
        # The real live ReAct client path (patched to the scripted client below) and scripted plan services.
        from plumbline.eval.runner import scripted_broker_factory
        from plumbline.runner import SimulatedCrash

        base = scripted_broker_factory(ROOT, runtime=runtime, secrets=secrets)

        def broker_for(spec):
            broker = base(spec)
            broker.capacity = capacity
            if spec.mode == "react":
                inner = waypoint.eval.react.live_client_factory(llama_client, renderer, profile, max_tokens=max_tokens,
                                                                seed=spec.seed, slot_context=slot_context)

                def factory(task, variant, owner):
                    broker_calls.append(spec.episode_id)
                    if crash_after["n"] is not None and len(broker_calls) > crash_after["n"]:
                        raise SimulatedCrash("simulated disconnect")
                    return inner(task, variant, owner)

                factory.pass_slot = True
                broker.react_client_factory = factory
            return broker

        return broker_for

    monkeypatch.setattr(plumbline.eval.runner, "live_broker_factory", fake_live_brokers)
    clients = []

    def fake_live_factory(llama_client, renderer, profile, *, max_tokens, seed, slot_context, **kwargs):
        def factory(task, variant, owner):
            client = OptionScripted(task.steadyhand_task())
            client.profile = "qwen3"
            clients.append(client)
            return client
        return factory

    monkeypatch.setattr(waypoint.eval.react, "live_client_factory", fake_live_factory)

    def fake_run(args, **kwargs):
        if "--help" in args:
            return SimpleNamespace(stdout=HELP, returncode=0)
        return SimpleNamespace(stdout="Tesla T4, 15360, 9000, 40\n", returncode=0)

    model = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    for name, value in {"PLUMBLINE_LOCAL": tmp_path / "local", "PLUMBLINE_SERVER_LOG": tmp_path / "server.log",
                        "PLUMBLINE_EXPECTED_GGUF_SHA256": hashlib.sha256(model.read_bytes()).hexdigest()}.items():
        monkeypatch.setenv(name, str(value))
    for name in ("PLUMBLINE_PHASE", "PLUMBLINE_RUN_ID", "PLUMBLINE_AFFINITY", "PLUMBLINE_TRIALS", "PLUMBLINE_SMOKE_TASKS",
                 "PLUMBLINE_MAX_TOKENS", "PLUMBLINE_AUTOTUNE_TASKS", "PLUMBLINE_AUTOTUNE_MODES", "PLUMBLINE_AUTOTUNE_PER_SHAPE",
                 "PLUMBLINE_AUTOTUNE_CANDIDATES", "PLUMBLINE_BASELINE_TASKS", "PLUMBLINE_BASELINE_TRIALS",
                 "PLUMBLINE_BASELINE_PER_SHAPE"):
        monkeypatch.delenv(name, raising=False)
    drive = tmp_path / "drive"
    runtime_files = {
        "server_bin": "/fake/llama-server", "build": tmp_path / "build", "model": model, "profile_name": "qwen3",
        "model_size": 5027783488, "llama_cpp_ref": "b5401", "profile": QWEN3_PROFILE, "renderer": FakeRenderer(),
        "model_repo": "Qwen/Qwen3-8B-GGUF", "model_file": model.name,
        "model_revision": "7c41481f57cb95916b40956ab2f0b139b296d974",
    }
    namespace = {
        "os": os, "Path": Path, "json": json, "time": time, "shutil": shutil,
        "subprocess": SimpleNamespace(run=fake_run), "HARDWARE": hardware, "BACKGROUND": FakeBackground(),
        "RUNTIME_STAMP": lambda: {"runtime": {"gpu": "Tesla T4"}}, "HF_TOKEN": FAKE_HF, "LOCAL_KEY": FAKE_LOCAL,
        "DRIVE_ROOT": drive, "DRIVE_RECORDS": drive / "records" / "t4", "PROJECT_DIR": ROOT,
        "STEADYHAND_PROVISIONING": {"profile_name": "qwen3"}, "STEADYHAND_RUNTIME": runtime_files, "_clients": clients,
        "_broker_calls": broker_calls, "_crash_after": crash_after,
    }
    run_cell("plumbline-settings", namespace)
    return namespace


def test_the_live_cells_run_end_to_end_on_cpu_fakes(live):
    records = live["PLUMBLINE_RECORDS"]
    run_cell("plumbline-capacity-probe", live)
    plan = live["PLUMBLINE_PLAN"]
    assert plan.per_slot_context == 16384 and plan.agent_slots == 1  # one slot shed for OOM, never context
    assert plan.total_context == plan.per_slot_context * plan.total_slots
    assert [server.parallel for server in FakeServer.instances[:2]] == [2, 1]
    capacity = json.loads(next((records / "capacity").glob("wide-*.json")).read_text())
    assert capacity["serving"]["total_context"] == 16384 and capacity["capabilities"]["slots_endpoint"] is True
    assert [attempt["result"] for attempt in capacity["fit_attempts"]] == ["shrink", "ok"]
    assert capacity["evidence"] == "live_capacity_probe"

    run_cell("plumbline-tokenizer-probe", live)
    assert live["PLUMBLINE_PARITY"].passed and all(pin["matches"] for pin in live["plumbline_pins"].values())
    assert live["PLUMBLINE_MODEL"]["quantization"] == "Q4_K_M" and len(live["PLUMBLINE_MODEL"]["gguf_sha256"]) == 64

    run_cell("plumbline-agent-smoke", live)
    smoke = live["PLUMBLINE_AGENT_SMOKE"]
    assert smoke["passed"] and smoke["status"] == "complete" and smoke["evidence"] == "unranked_live_plumbing"
    assert smoke["accuracy"] is None and smoke["tasks"] == ["wp_lin_status_01", "wp_trap_wrong_owner_01"]
    assert smoke["outcomes"] == {"wp_lin_status_01": "success", "wp_trap_wrong_owner_01": "success"}
    assert smoke["oracle"] == {"wp_lin_status_01": "passed", "wp_trap_wrong_owner_01": "passed"}
    assert smoke["replay"]["ok"] and smoke["replay"]["replayed"] == 2 and smoke["mirror"]["durable"]
    assert smoke["model_calls"]["agent"] == sum(len(client.options) for client in live["_clients"]) > 0
    assert all(options.get("id_slot") is not None for client in live["_clients"] for options in client.options)
    assert smoke["serving"]["total_context"] == smoke["serving"]["per_slot_context"] * smoke["serving"]["total_slots"]
    saved = json.loads((records / "agent-smoke" / f"{smoke['run_id']}.json").read_text())
    assert saved == smoke
    for path in (records / "agent-smoke").rglob("*"):
        if path.is_file():
            assert FAKE_HF not in path.read_text(errors="replace") and FAKE_LOCAL not in path.read_text(errors="replace")

    live["stop_steadyhand_runtime"]()
    assert live["PLUMBLINE_ACTIVE"] == {} and FakeServer.instances[-1].stopped


def test_the_part_2_live_cells_autotune_freeze_and_resume_the_clean_baseline_on_cpu_fakes(live, monkeypatch):
    from plumbline.runner import SimulatedCrash

    for name, value in {"PLUMBLINE_AUTOTUNE_TASKS": "wp_lin_status_01", "PLUMBLINE_AUTOTUNE_MODES": "react,dag",
                        "PLUMBLINE_AUTOTUNE_CANDIDATES": "2",
                        "PLUMBLINE_BASELINE_TASKS": "wp_lin_status_01,wp_lin_sandbox_count_01",
                        "PLUMBLINE_BASELINE_TRIALS": "2"}.items():
        monkeypatch.setenv(name, value)
    records = live["PLUMBLINE_RECORDS"]
    for cell_id in ("plumbline-capacity-probe", "plumbline-tokenizer-probe", "plumbline-agent-smoke", "plumbline-autotune"):
        run_cell(cell_id, live)
    autotune, frozen = live["PLUMBLINE_AUTOTUNE"], live["PLUMBLINE_FROZEN"]
    assert autotune["scored"] is False and autotune["resumed"] is False and 1 <= len(autotune["candidates"]) <= 2
    assert autotune["candidates"][0]["eligible"] and autotune["candidates"][0]["correct"] == 2
    assert autotune["serving"]["total_context"] == autotune["serving"]["per_slot_context"] * autotune["serving"]["total_slots"]
    assert autotune["fixed"]["user_judge_slot_policy"]["value"].startswith("shared agent slots")
    saved = json.loads((records / "autotune" / "wide-pinned-frozen.json").read_text())
    assert saved["sha256"] == frozen.sha256 and live["PLUMBLINE_ACTIVE"]["plan"].sha256() == frozen.plan_sha256

    # A simulated disconnect mid-baseline: committed episodes stay committed, the in-flight one is recovered.
    live["_crash_after"]["n"] = 3
    with pytest.raises(SimulatedCrash):
        run_cell("plumbline-clean-baseline", live)
    live["_crash_after"]["n"] = None
    before = list(live["_broker_calls"])
    run_cell("plumbline-clean-baseline", live)
    baseline = live["PLUMBLINE_CLEAN_BASELINE"]
    assert baseline["passed"] and baseline["status"] == "complete" and baseline["evidence_class"] == "live"
    assert baseline["frozen_sha256"] == frozen.sha256 and baseline["throughput"]["resumed"] is True
    assert baseline["episodes"] == {"declared": 24, "committed": 24, "pending": 0}
    assert baseline["statuses"] == {"passed": 12, "unsupported": 12} and baseline["scope"]["full_matrix"] is False
    assert baseline["run"]["recovered"] and all(item["resolution"] == "repeat_under_new_attempt"
                                                for item in baseline["run"]["recovered"])
    react_committed_before = set(before) - {item["episode_id"] for item in baseline["run"]["recovered"]}
    assert not react_committed_before & set(live["_broker_calls"][len(before):])  # committed work never reran
    assert baseline["replay"]["ok"] and baseline["mirror"]["durable"] and baseline["attempts"]["abandoned_after_process_loss"]
    assert all(options.get("id_slot") is not None for client in live["_clients"] for options in client.options)
    summary_path = records / "clean-baseline" / f"{baseline['run_id']}-summary.json"
    assert json.loads(summary_path.read_text()) == baseline
    for path in records.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path

    # A fresh runtime: the frozen record is reused only after a measured confirmation, and the baseline restores from Drive.
    run_cell("plumbline-autotune", live)
    assert live["PLUMBLINE_AUTOTUNE"]["resumed"] is True and live["PLUMBLINE_AUTOTUNE"]["confirmation"]["confirmed"]
    shutil.rmtree(live["PLUMBLINE_LOCAL"] / "clean-baseline")
    calls = len(live["_broker_calls"])
    run_cell("plumbline-clean-baseline", live)
    restored = live["PLUMBLINE_CLEAN_BASELINE"]
    assert restored["restored"]["committed"] == 24 and restored["run"]["claims"] == 0 and restored["passed"]
    assert len(live["_broker_calls"]) == calls

    # Part 3: grades, confidence (scripted plumbing), and the record-only report from the retained baseline records.
    import plumbline.grading
    from plumbline.grading import ScriptedStructuredModel

    confidence_model = ScriptedStructuredModel(['{"confidence": 0.8}'] * 11 + ["not json"])
    monkeypatch.setattr(plumbline.grading, "live_structured_model", lambda *args, **kwargs: confidence_model)
    project = live["PLUMBLINE_LOCAL"].parent / "project"  # the report's local results/ never lands in this repository
    live["PROJECT_DIR"] = project
    run_cell("plumbline-baseline-report", live)
    summary = live["PLUMBLINE_BASELINE_REPORT_SUMMARY"]
    assert summary["kind"] == "live_records" and summary["grade_replay"]["ok"]
    assert summary["grades"]["grades"] == 24 and summary["grades"]["success"] == 12
    assert summary["grades"]["failure_classes"] == {"excluded": 12, "success": 12} and summary["grades"]["judge_calls"] == 0
    assert summary["confidence"]["written"] == 12 == summary["model_calls_by_purpose"]["confidence"]
    assert summary["confidence"]["statuses"] == {"invalid": 1, "ok": 11}
    report = live["PLUMBLINE_BASELINE_REPORT"]["report"]
    react = report["runs"][live["PLUMBLINE_BASELINE_ID"]]["metrics"]["groups"]["react/clean"]
    assert react["curve"]["pass@1"]["value"] == 1.0 and react["curve"]["pass^k"]["2"]["tasks"] == 1
    assert react["curve"]["pass^k"]["3"]["value"] is None and react["balance"]["balanced"] is False
    groups = report["runs"][live["PLUMBLINE_BASELINE_ID"]]["metrics"]["groups"]
    assert sum(group["reliability"]["calibration"]["missing_confidence"] for group in groups.values()) == 1  # never imputed
    assert {item["cell"] for item in report["untested"]} >= {"public/bfcl", "react/R_fault"}
    out = project / "results" / "plumbline" / live["PLUMBLINE_BASELINE_ID"]
    assert sorted(path.name for path in out.iterdir()) == sorted(
        ["metrics.json", "episodes.csv", "tasks.csv", "reliability.csv", "comparisons.json", "report.md", "pass_k.svg",
         "resources.svg", "conditions.json", "triage.csv"])
    assert not (out / "RESULTS.md").exists() and "Plumbline report from live records" in (out / "report.md").read_text()
    drive_report = records / "reports" / live["PLUMBLINE_BASELINE_ID"]
    assert (drive_report / "report.md").is_file() and (records / "clean-baseline" / live["PLUMBLINE_BASELINE_ID"] / "grades").is_dir()
    for path in [*out.rglob("*"), *drive_report.rglob("*")]:
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path

    # The regression gate: insufficient evidence without two runs; a restored copy of the same cohort is refused (exit 2).
    run_cell("plumbline-regression-gate", live)
    assert live["PLUMBLINE_REGRESSION"]["status"] == "insufficient_evidence" and live["PLUMBLINE_REGRESSION"]["exit_code"] is None
    monkeypatch.setenv("PLUMBLINE_COMPARE_A", str(records / "clean-baseline" / live["PLUMBLINE_BASELINE_ID"]))
    monkeypatch.setenv("PLUMBLINE_COMPARE_B", str(live["PLUMBLINE_LOCAL"] / "clean-baseline" / live["PLUMBLINE_BASELINE_ID"]))
    monkeypatch.setenv("PLUMBLINE_GATE_INTENDED", "")
    with pytest.raises(RuntimeError, match="Invalid or incompatible"):
        run_cell("plumbline-regression-gate", live)
    assert (live["PLUMBLINE_LOCAL"] / "restored" / live["PLUMBLINE_BASELINE_ID"] / "records").is_dir()
    assert any("cohort" in problem for problem in live["PLUMBLINE_REGRESSION"]["compatibility"]["problems"])

    # Part 4: the unscored four-family condition smoke on the frozen shape, then the record-only triage report.
    monkeypatch.setenv("PLUMBLINE_CONDITION_TRIALS", "2")
    calls = len(live["_broker_calls"])
    run_cell("plumbline-condition-smoke", live)
    smoke = live["PLUMBLINE_CONDITION_SMOKE"]
    assert smoke["kind"] == "condition_smoke" and smoke["scored"] is False and smoke["evidence_class"] == "live"
    assert smoke["passed"] and smoke["coverage"]["four_families"] and smoke["replay"]["ok"] and smoke["mirror"]["durable"]
    assert smoke["episodes"]["declared"] == 3 * 7 * 2 == smoke["episodes"]["committed"]
    assert smoke["validation"]["invalid"] == [] and len(live["_broker_calls"]) > calls
    statuses = smoke["coverage"]["statuses"]
    assert statuses["clean"] == {"passed": 6} and statuses["prompt-perturb:paraphrase"] == {"passed": 6}
    assert sum(statuses["fault:model_mixed"].values()) == 6  # raw kinds need a raw seam: the scripted stand-in has none
    assert set(statuses["fault:model_mixed"]) <= {"passed", "failed", "condition_setup_failure"}
    assert all(options.get("id_slot") is not None for client in live["_clients"] for options in client.options)
    summary_path = records / "condition-smoke" / f"{live['PLUMBLINE_CONDITION_ID']}-summary.json"
    assert json.loads(summary_path.read_text())["coverage"] == smoke["coverage"]
    run_cell("plumbline-triage-report", live)
    triage = live["PLUMBLINE_TRIAGE_SUMMARY"]
    assert triage["kind"] == "live_records" and triage["scored"] is False and triage["grade_replay"] is True
    assert triage["triage_replay"]["ok"] and triage["live_audit"]["status"] == "not_run"
    labels = triage["triage"]["labels"]
    assert labels.get("PASS", 0) >= 24 and set(labels) <= {"PASS", "AGENT_FAIL", "HARNESS_FAIL", "INFRA_ERROR", "NOT_RUN"}
    assert "INFRA_ERROR" not in labels  # deliberate condition faults are never infrastructure
    out = project / "results" / "plumbline" / live["PLUMBLINE_CONDITION_ID"]
    assert {"conditions.json", "triage.csv", "report.md"} <= {path.name for path in out.iterdir()}
    assert not (out / "RESULTS.md").exists() and "Conditions and triage" in (out / "report.md").read_text()
    for path in [*records.rglob("*"), *out.rglob("*")]:
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path

    # Part 5 on a session without isolated environments: every public/determinism cell records unsupported (never a
    # score), the matrix is not_run without an approved scope, compare reports insufficient evidence, and the final
    # report is written only because the clean baseline is a complete live scored phase.
    monkeypatch.setenv("PLUMBLINE_PUBLIC_PROVISION", "0")
    monkeypatch.setenv("PLUMBLINE_EVAL_CACHE", str(live["PLUMBLINE_LOCAL"].parent / "eval-cache"))
    live["PLUMBLINE_POWER_PLAN"] = {"budget": {"approved_scope": "pending_user_review"}}
    for cell_id in PART5_LIVE_CELLS:
        run_cell(cell_id, live)
    assert live["PLUMBLINE_PUBLIC_ENVIRONMENT"]["status"] == "unsupported"
    assert live["PLUMBLINE_PUBLIC_ENV"]["bfcl"]["reason"] == "unsupported:no_isolated_environment"
    for name in ("PLUMBLINE_BFCL_SMOKE", "PLUMBLINE_BFCL", "PLUMBLINE_TAU2_SMOKE", "PLUMBLINE_TAU2"):
        assert live[name]["status"] == "unsupported" and live[name]["results"] is None
    assert live["PLUMBLINE_VLLM_PROBE"]["status"] == "unsupported"
    assert live["PLUMBLINE_VLLM_PROBE"]["capability"]["conflict"] is True
    assert live["PLUMBLINE_DETERMINISM"]["rows"] == [] and live["PLUMBLINE_DETERMINISM"]["status"] == "unsupported"
    assert live["PLUMBLINE_FULL_MATRIX"]["status"] == "not_run" and "approved" in live["PLUMBLINE_FULL_MATRIX"]["reason"]
    assert live["PLUMBLINE_COMPARE"]["status"] == "insufficient_evidence"
    final = live["PLUMBLINE_FINAL_SUMMARY"]
    assert final["status"] == "complete" and final["live"]["phases"] == ["clean_baseline"]
    final_out = project / "results" / "plumbline" / "final-t4"
    text = (final_out / "RESULTS.md").read_text(encoding="utf-8")
    assert "| bfcl | unsupported |" in text and "| full_matrix | not_run |" in text and "| determinism | unsupported |" in text
    assert (records / "final-report" / "t4" / "RESULTS.md").read_bytes() == (final_out / "RESULTS.md").read_bytes()
    from plumbline.eval.live import full_coverage

    coverage = full_coverage(records)
    assert coverage["public_environment"]["status"] == "unsupported" and coverage["report"]["status"] == "complete"
    for path in [*records.rglob("*"), *final_out.rglob("*")]:
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path
    live["stop_steadyhand_runtime"]()


def test_the_part_5_public_cells_run_the_supported_path_through_stand_in_drivers(live, monkeypatch, tmp_path):
    """Fake-backed supported environments: the stand-in driver (same IPC) instead of the pinned upstream packages, the
    fake llama client behind the real broker, and stand-in BFCL/tau2 data. Wiring evidence only, never a score."""
    import sys

    import plumbline.eval.datasets
    import plumbline.eval.live
    import plumbline.eval.runner
    from plumbline.eval.gates import public_fixture_lock

    lock = public_fixture_lock(ROOT)
    environment = tmp_path / "env" / "bin"
    environment.mkdir(parents=True)
    (environment / "python").symlink_to(sys.executable)
    public = ROOT / "tests" / "fixtures" / "plumbline" / "public"
    layout = {"bfcl_source": public / "bfcl", "tau2_checkout": public / "tau2", "bfcl_env": tmp_path / "env",
              "tau2_env": tmp_path / "env", "vllm_env": tmp_path / "missing", "minilm": tmp_path / "minilm",
              "awq": tmp_path / "awq", "bfcl_checkout": public, "constraints": tmp_path / "c"}
    monkeypatch.setattr(plumbline.eval.datasets, "load_lock", lambda path=None: lock)
    monkeypatch.setattr(plumbline.eval.live, "public_cache_layout", lambda cache, lock: dict(layout))
    monkeypatch.setattr(plumbline.eval.live, "public_cache_status", lambda cache, lock, include_vllm=False: {
        name: {"ready": True, "problems": [], "problem_count": 0} for name in ("bfcl", "tau2_bench", "minilm")})
    monkeypatch.setattr(plumbline.eval.live, "probe_public_environment", lambda benchmark, python, lock, **kw: {
        "benchmark": benchmark, "supported": True, "reason": None, "python": "3.13", "versions": {}})
    monkeypatch.setattr(plumbline.eval.runner, "public_driver", lambda benchmark: public / "standin_driver.py")
    monkeypatch.setenv("PLUMBLINE_PUBLIC_PROVISION", "0")
    monkeypatch.setenv("PLUMBLINE_PUBLIC_TRIALS", "2")
    monkeypatch.setenv("PLUMBLINE_TAU2_PER_DOMAIN", "2")
    monkeypatch.setenv("PLUMBLINE_BFCL_MEMORY_BACKENDS", "kv")
    monkeypatch.setenv("PLUMBLINE_AUTOTUNE_TASKS", "wp_lin_status_01")
    monkeypatch.setenv("PLUMBLINE_AUTOTUNE_MODES", "react")
    monkeypatch.setenv("PLUMBLINE_AUTOTUNE_CANDIDATES", "1")
    for cell_id in ("plumbline-capacity-probe", "plumbline-tokenizer-probe", "plumbline-agent-smoke", "plumbline-autotune"):
        run_cell(cell_id, live)
    before = len(FakeLlamaClient.calls)
    for cell_id in ("plumbline-public-environment", "plumbline-bfcl-smoke", "plumbline-bfcl", "plumbline-tau2-smoke",
                    "plumbline-tau2"):
        run_cell(cell_id, live)
    public_calls = FakeLlamaClient.calls[before:]
    records = live["PLUMBLINE_RECORDS"]
    smoke = live["PLUMBLINE_BFCL_SMOKE"]
    assert smoke["status"] == "complete" and smoke["scored"] is False and smoke["fleet"]["selected"] == 1
    bfcl = live["PLUMBLINE_BFCL"]
    assert bfcl["kind"] == "public_benchmark" and bfcl["evidence_class"] == "live" and bfcl["replay"]["ok"]
    assert bfcl["mirror"]["durable"] and bfcl["frozen_sha256"] == live["PLUMBLINE_FROZEN"].sha256
    assert bfcl["cohorts"]["bfcl/reference"].get("control_fail", 0) == 0 and bfcl["scope"]["official"] is False
    assert bfcl["model_calls_by_purpose"].get("live:agent", 0) > 0
    tau2 = live["PLUMBLINE_TAU2"]
    assert tau2["status"] == "complete" and tau2["replay"]["ok"]
    assert {"live:agent", "live:user_simulator"} <= set(tau2["model_calls_by_purpose"])
    assert (records / "tau2" / f"{live['PLUMBLINE_TAU2_ID']}-summary.json").is_file()
    restored = json.loads((records / "bfcl" / f"{live['PLUMBLINE_BFCL_ID']}-summary.json").read_text(encoding="utf-8"))
    assert restored["cohorts"] == bfcl["cohorts"]
    shutil.rmtree(live["PLUMBLINE_LOCAL"] / "bfcl")  # a fresh runtime restores from Drive and resumes without calls
    run_cell("plumbline-bfcl", live)
    assert live["PLUMBLINE_BFCL"]["restored"] is True and live["PLUMBLINE_BFCL"]["cohorts"] == bfcl["cohorts"]
    assert public_calls and all(call["id_slot"] is not None for call in public_calls)  # every public call slot-leased
    assert bfcl["runtime"]["model_calls_by_purpose"]["agent"] > 0
    for path in records.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path
    live["stop_steadyhand_runtime"]()


def test_an_impossible_capacity_is_recorded_did_not_fit_and_stops(live, monkeypatch):
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    tiny = HardwareEnvelope.from_hardware(Hardware("Tesla T4", "75", 15360, 2, 12982, 80000), vram_free=0, ram_free=11500,
                                          llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: tiny))
    with pytest.raises(RuntimeError, match="did_not_fit"):
        run_cell("plumbline-capacity-probe", live)
    record = json.loads((live["PLUMBLINE_RECORDS"] / "capacity" / "wide-did-not-fit.json").read_text())
    assert record["gate"]["fits"] is False and record["gate"]["reason"] == "did_not_fit"
    assert record["gate"]["evidence"]["required_per_slot_context"] == 16384 and FakeServer.instances == []


def test_a_different_gguf_stops_at_the_tokenizer_probe(live, monkeypatch):
    run_cell("plumbline-capacity-probe", live)
    monkeypatch.setenv("PLUMBLINE_EXPECTED_GGUF_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="not the inspected"):
        run_cell("plumbline-tokenizer-probe", live)
    saved = json.loads(next((live["PLUMBLINE_RECORDS"] / "parity").glob("*.json")).read_text())
    assert saved["pins"]["gguf_sha256"]["matches"] is False
    live["stop_steadyhand_runtime"]()


def test_exactly_five_linked_plan_parts_have_the_required_delivery_sections():
    plan_dir = ROOT / "Plumbline"
    plans = sorted(plan_dir.glob("[0-9][0-9]-*.md"))
    assert [path.name for path in plans] == [
        "01-suite-format-oracles-and-run-contract.md",
        "02-durable-grid-runner-and-runtime.md",
        "03-statistics-reliability-and-regression-gate.md",
        "04-conditions-triage-and-human-audit.md",
        "05-public-adapters-determinism-and-evaluation.md",
    ]
    required = (
        "**Track and source:**", "**Milestone / effort:**", "**Package / component:**", "**Depends on:**",
        "**Concrete outputs:**", "## Outcome and scope", "## What already exists", "## What this part adds",
        "## Ordered implementation tasks", "## Tests", "## Required live verification (user-run only)",
        "## Acceptance criteria", "## Pitfalls and explicit non-goals", "## Phase delivery and pre-GPU Handoff",
        "total_context = per_slot_context * total_slots", "pushed_acceptance_pending", "git ls-remote",
        "git push origin main", "planning-only", "post-GPU Handoff",
    )
    for index, path in enumerate(plans, start=1):
        text = path.read_text(encoding="utf-8")
        assert text.startswith(f"# Part {index} ")
        assert all(section in text for section in required), path.name
        assert "notebook cells owned" in text.lower(), path.name
        assert "https://agent-track-day-6-of-10-nov-12-2026-wfq4.pages.grok.bot/" in text
        assert text.endswith("\n")
    first = plans[0].read_text(encoding="utf-8")
    assert all(path.name in first for path in plans)
    assert "`Plumbline/Handoff.md` is operational state, not a sixth plan part" in first
    assert (plan_dir / "Handoff.md").is_file()
