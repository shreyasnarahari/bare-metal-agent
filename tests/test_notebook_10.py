"""Structure, canonical cells, honesty, plan documents, and the real Keystone CPU gates, plus fake-backed lifecycle and
release probes.

Parts 1-3 are implemented on CPU; every live GPU, customer-host and clean-room benchmark is unrun.
"""

import ast
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "10_keystone.ipynb"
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
    "keystone-plan",
    "keystone-runtime-notes",
    "keystone-settings",
    "steadyhand-runtime",
    "keystone-cpu-gate",
    "keystone-config-gate",
    "keystone-tool-gate",
    "keystone-suite-gate",
    "keystone-bundle-gate",
    "keystone-gateway-gate",
    "keystone-lifecycle-gate",
    "keystone-egress-gate",
    "keystone-drill-gate",
    "keystone-release-gate",
    "keystone-public-gate",
    "keystone-scorecard-gate",
    "keystone-live-notes",
    "keystone-capacity-probe",
    "keystone-tokenizer-probe",
    "keystone-process-provision",
    "keystone-process-up",
    "keystone-tenancy-smoke",
    "keystone-resume-smoke",
    "keystone-process-down",
    "keystone-compose-smoke",
    "keystone-autotune",
    "keystone-power-plan",
    "keystone-day1-baseline",
    "keystone-itops-matrix",
    "keystone-bfcl",
    "keystone-tau2-telecom",
    "keystone-agentdojo",
    "keystone-slo-gate",
    "keystone-gpu-drills",
    "keystone-release-decision",
    "keystone-scorecard",
    "keystone-cleanroom-notes",
    "keystone-service-stop",
    "steadyhand-server-stop",
    "cleanup",
]
PLAN_NAMES = [
    "01-composition-itops-lab-and-suite.md",
    "02-offline-bundle-tenant-gateway-and-lifecycle.md",
    "03-drills-release-gate-and-scorecard.md",
]
BRIEF = "https://agent-track-day-10-of-10-nov-16-2026-7hod.pages.grok.bot/"
ENV_NAMES = (
    "KEYSTONE_PHASE", "KEYSTONE_PROFILE", "KEYSTONE_AFFINITY", "KEYSTONE_RUN_ID", "KEYSTONE_LOCAL",
    "STEADYHAND_PHASE", "HF_TOKEN", "LOCAL_KEY", "KEYSTONE_CPU_FAKE",
)
PART1_GATES = ("keystone-config-gate", "keystone-tool-gate", "keystone-suite-gate")
PART2_GATES = ("keystone-bundle-gate", "keystone-gateway-gate", "keystone-lifecycle-gate", "keystone-egress-gate")
PART3_GATES = ("keystone-drill-gate", "keystone-release-gate", "keystone-public-gate", "keystone-scorecard-gate")
RELEASE_CELLS = ("keystone-power-plan", "keystone-day1-baseline", "keystone-itops-matrix", "keystone-bfcl",
                 "keystone-tau2-telecom", "keystone-agentdojo", "keystone-slo-gate", "keystone-gpu-drills",
                 "keystone-release-decision", "keystone-scorecard")
LIVE_CELLS = ("keystone-capacity-probe", "keystone-tokenizer-probe", "keystone-compose-smoke", "keystone-autotune")
PROCESS_CELLS = ("keystone-process-provision", "keystone-process-up", "keystone-tenancy-smoke", "keystone-resume-smoke", "keystone-process-down")
UNIMPLEMENTED_MODULES = ("keystone.tenancy", "keystone.scorecard")
FAKE_HF = "hf_" + "K" * 34
FAKE_LOCAL = "local-key-for-keystone-tests-0123456789"


def load(path=NOTEBOOK_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def cell(cell_id, path=NOTEBOOK_PATH):
    return next(item for item in load(path)["cells"] if item["id"] == cell_id)


def notebook_source(cell_id, path=NOTEBOOK_PATH):
    return "".join(cell(cell_id, path)["source"])


def run_cell(cell_id, namespace):
    exec(compile(notebook_source(cell_id), f"{NOTEBOOK_PATH}:{cell_id}", "exec"), namespace)
    return namespace


def no_secrets(root):
    for path in Path(root).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path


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
        "01_toolsmith.ipynb", "02_steadyhand.ipynb", "03_bulkhead.ipynb", "04_tidemark.ipynb",
        "05_waypoint.ipynb", "06_plumbline.ipynb", "07_switchboard.ipynb", "08_whetstone.ipynb",
        "09_telltale.ipynb",
    ))
    assert "Parts 1–3 are implemented on CPU; every live T4/L4, customer-host and clean-room benchmark is unrun" in intro
    assert "`src/keystone/`" in intro and "the sealed paired release gate" in intro and "final-signing barrier" in intro
    assert "No live GPU run" in intro and "no live metrics are claimed" in intro and "never model scores" in intro
    assert "Keystone/Handoff.md" in intro and "tests/test_notebook_10.py" in intro
    assert "pushed_acceptance_pending" in intro and "byte for byte" in intro and "parts 1–3" in intro

    plan = notebook_source("keystone-plan")
    assert all(f"{part}." in plan for part in range(1, 4)) and all(name in plan for name in PLAN_NAMES)
    assert plan.count("**Pending implementation;") == 0 and plan.count("**Implemented on CPU; `pushed_acceptance_pending`") == 3
    assert "implementation commit" in plan and "separate pre-GPU Handoff commit" in plan
    assert "before the user's separate GPU run" in plan and "pushed_acceptance_pending" in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "Planning documents alone do not trigger" in plan
    assert "user reviews GPU/customer-host results and fixes independently" in plan
    assert "never blocks the next numbered implementation part" in plan and "Unrelated dirty files" in plan

    notes = notebook_source("keystone-live-notes")
    assert "All live benchmarks are pending" in notes and "fresh T4 and L4" in notes
    assert all(f"`{name}`" in notes for name in LIVE_CELLS)
    assert "did_not_fit" in notes and "unsupported" in notes and "`not_run:pending_implementation` no longer applies" in notes
    assert all(f"`{name}`" in notes for name in (*PART3_GATES, *RELEASE_CELLS, "keystone-cleanroom-notes"))
    assert "not_run:pending_live_review" in notes and "unscored plumbing" in notes and "sealed holdout" in notes
    assert "No live GPU run" in notes and "no live metrics are claimed" in notes
    assert "Ordinary replay" in notes and "network" in notes and "persistent-memory writes" in notes
    assert "never blocks the next implementation part" in notes and "no post-GPU Handoff" in notes
    assert "customer-host" in notes and "clean-room" in notes and "Colab process mode never proves an air gap" in notes


def test_the_runtime_notes_require_detected_capacity_useful_frozen_execution_and_isolation_evidence():
    notes = notebook_source("keystone-runtime-notes")
    assert "toolsmith.hardware" in notes and "Qwen3-8B Q4_K_M" in notes
    assert "T4 two slots" in notes and "L4 four slots" in notes and "32K" in notes
    assert "total_context = per_slot_context * total_slots" in notes
    assert "did_not_fit" in notes and "separate explicit profiles" in notes
    assert "unscored autotune" in notes and "correct replay-clean tasks per whole-candidate minute" in notes
    assert "pinned" in notes and "work_conserving" in notes and "artificial work" in notes
    assert "shared bounded CPU process pools" in notes and "RAM-bounded" in notes
    assert "CPU-resident batched embeddings/classifiers" in notes and "never block a model-ready worker" in notes
    assert "95%" in notes and "85%" in notes and "model-ready" in notes and "CPU-ready" in notes
    assert "whole-phase wall time" in notes and "one `SwitchboardRuntime`/`PlumblineRuntime`" in notes
    assert "internal: true" in notes and "packet capture" in notes and "not air-gap proof" in notes
    assert "Ordinary replay" in notes and "external execution" in notes and "persistent-memory" in notes


def test_no_secret_values_unimplemented_imports_or_destructive_commands_and_the_existing_gate_imports_no_keystone():
    import importlib.util

    source = "\n".join("".join(item["source"]) for item in load()["cells"])
    assert "userdata.get(name)" in source
    assert "hf_" not in source.replace("hf_source", "").replace("hf-cache", "")
    assert FAKE_LOCAL not in source and "NotImplementedError" not in source
    assert "reset', '--hard" not in source and "fuser" not in source and "sys.modules" not in source
    for item in load()["cells"]:
        if item["cell_type"] != "code":
            continue
        tree = ast.parse("".join(item["source"]))
        modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        keystone = {module for module in modules if module == "keystone" or module.startswith("keystone.")}
        if item["id"] in ("keystone-cpu-gate", "keystone-settings", *SHARED_SETUP_CELLS, *SHARED_RUNTIME_CELLS):
            assert not keystone, item["id"]
        assert not any(module.startswith(UNIMPLEMENTED_MODULES) for module in keystone), item["id"]
        for module in keystone:
            assert importlib.util.find_spec(module) is not None, (item["id"], module)
        if item["id"] in (*SHARED_SETUP_CELLS, *SHARED_RUNTIME_CELLS):
            continue
        for line in "".join(item["source"]).splitlines():
            if "print(" in line or "atomic_write_json(" in line:
                assert "HF_TOKEN" not in line and "LOCAL_KEY" not in line


def test_the_settings_cell_selects_the_primary_profile_and_derives_local_and_per_gpu_paths(tmp_path, monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("KEYSTONE_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "records" / "t4"}
    run_cell("keystone-settings", namespace)
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide"
    assert namespace["KEYSTONE_PHASE"] == "qwen3/wide" and namespace["KEYSTONE_SHAPE"] == "wide"
    assert namespace["KEYSTONE_PROFILE"] == "colab-dev" and namespace["KEYSTONE_AFFINITY"] == "pinned"
    assert namespace["KEYSTONE_RUN_ID"] == "ks1-compose-t4-wide" and namespace["KEYSTONE_TUNE_RUN_ID"] == "ks1-tune-t4-wide"
    assert namespace["KEYSTONE_RECORDS"] == tmp_path / "records" / "t4" / "keystone"
    assert namespace["KEYSTONE_RECORDS"].is_dir() and namespace["KEYSTONE_LOCAL"].is_dir()

    monkeypatch.setenv("KEYSTONE_PHASE", "qwen3/tall")
    monkeypatch.setenv("KEYSTONE_AFFINITY", "work_conserving")
    monkeypatch.setenv("KEYSTONE_PROFILE", "laptop-cpu")
    tall = run_cell("keystone-settings", dict(namespace))
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/tall"
    assert tall["KEYSTONE_RUN_ID"] == "ks1-compose-t4-tall-wc" and tall["KEYSTONE_PROFILE"] == "laptop-cpu"
    assert tall["KEYSTONE_TUNE_RUN_ID"] == "ks1-tune-t4-tall-wc"
    for name, value, match in (
        ("KEYSTONE_AFFINITY", "both", "never mixed"),
        ("KEYSTONE_PHASE", "qwen35/wide", "separate explicit profiles"),
        ("KEYSTONE_PROFILE", "runpod", "unsupported stretch work"),
    ):
        monkeypatch.setenv("KEYSTONE_PHASE", "qwen3/wide")
        monkeypatch.setenv("KEYSTONE_AFFINITY", "pinned")
        monkeypatch.setenv("KEYSTONE_PROFILE", "colab-dev")
        monkeypatch.setenv(name, value)
        with pytest.raises(ValueError, match=match):
            run_cell("keystone-settings", dict(namespace))


def test_the_real_cpu_gates_execute_existing_components_and_the_part_1_gates(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("keystone-gate")
    saved = {name: os.environ.get(name) for name in ENV_NAMES}
    for name in ENV_NAMES:
        os.environ.pop(name, None)
    os.environ["KEYSTONE_LOCAL"] = str(tmp / "local")
    os.environ["KEYSTONE_PROFILE"] = "colab-dev"
    os.environ["HF_TOKEN"] = FAKE_HF
    os.environ["LOCAL_KEY"] = FAKE_LOCAL
    namespace = {"PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp / "records" / "t4", "os": os, "Path": Path, "json": json}
    try:
        for cell_id in ("keystone-settings", "keystone-cpu-gate", *PART1_GATES, *PART2_GATES):
            run_cell(cell_id, namespace)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    status = namespace["KEYSTONE_STATUS"]
    assert status["passed"] is True
    assert status["implementation_present"] is True
    assert status["implementation_status"] == "parts_1_to_3_implemented_live_review_pending"
    assert status["existing_suite"]["tasks"] == 60 and status["golden_replays"] == 3
    assert status["existing_scripted_baseline"] == {
        "tasks_run": 2, "replayed": 2, "evidence": "cpu_scripted_control_only",
    }
    assert status["existing_tool_grammar"]["tool"] == "get_order"
    assert status["existing_narrowing"] == {"narrower": True, "widening_rejected": True}
    assert status["existing_plumbline"]["tasks"] == 36
    assert status["existing_plumbline"]["pass_hat_2_hand_check"] == 0.5
    assert status["existing_switchboard"] == {
        "message_version": 1, "stable_retry_id": True, "ack_causation_verified": True,
    }
    assert status["existing_whetstone"] == {
        "primary_gguf": "Qwen3-8B-Q4_K_M.gguf", "llama_cpp": "b5401",
        "quantization": "Q4_K_M", "live_artifact": "not_run",
    }
    assert status["existing_telltale"] == {
        "slo": "not_run:slo_not_approved", "live_tuned_configuration": "not_run",
    }
    assert status["existing_embedding"] == {
        "model": "BAAI/bge-small-en-v1.5", "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "device": "cpu_default",
    }
    assert status["existing_ready_window"] == {"model": "model_ready", "cpu": "cpu_ready"}
    for gpu, slots, tall_slots in (("t4", 2, 1), ("l4", 4, 2)):
        capacity = status["synthetic_capacity_checks"][gpu]
        assert capacity["total_slots"] == slots and capacity["per_slot_context"] == 16384
        assert capacity["total_context"] == capacity["per_slot_context"] * capacity["total_slots"]
        assert capacity["tall_total_slots"] == tall_slots and capacity["tall_per_slot_context"] == 32768
        assert capacity["impossible_candidate"] == "did_not_fit"
    assert status["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert status["waypoint_suite"]["tasks"] == 36
    assert status["waypoint_sample"] == {
        "tasks_run": 4, "succeeded": 4, "replayed": 4, "evidence": "cpu_scripted_control_only",
    }
    assert status["evidence"] == "existing_components_cpu_control_only" and status["live_results"] == "not_run"

    config_gate = namespace["KEYSTONE_CONFIG_GATE"]
    assert config_gate["passed"] and config_gate["profile_equivalence"] == {"component_types": True, "semantics": True}
    assert set(config_gate["refusals"]) == {"runpod", "unknown_profile", "unknown_field", "inline_secret",
                                            "undeclared_override", "environment_reference"}
    assert config_gate["colab_dev_runtime"]["runtimes"] == {"switchboard": 1, "plumbline": 1, "telltale": 0}
    assert config_gate["targets"]["status"] == "targets_only" and config_gate["evidence"] == "cpu_control"
    assert namespace["KEYSTONE_CONFIG"].profile == "colab-dev"
    tool_gate = namespace["KEYSTONE_TOOL_GATE"]
    assert tool_gate["passed"] and all(tool_gate["checks"].values()) and len(tool_gate["tools_used"]) == 12
    suite_gate = namespace["KEYSTONE_SUITE_GATE"]
    assert suite_gate["passed"] and all(suite_gate["checks"].values())
    assert suite_gate["suite"]["tasks"] == 80 and suite_gate["suite"]["heldout"] == 24
    assert suite_gate["controls"]["reference"]["outcomes"] == {"success": 80}
    assert suite_gate["controls"]["null"]["outcomes"] == {"failure": 80}
    assert suite_gate["evidence"] == "cpu_scripted_control_only_not_model_quality"
    for name in ("BUNDLE", "GATEWAY", "LIFECYCLE", "EGRESS"):
        gate = namespace[f"KEYSTONE_{name}_GATE"]
        assert gate["passed"] and all(gate["checks"].values())

    pending = namespace["KEYSTONE_IMPLEMENTATION_STATUS"]
    assert pending["status"] == "pushed_acceptance_pending" and pending["implementation_present"] is True
    assert {key: value["status"] for key, value in pending["parts"].items()} == {
        "1": "implemented_cpu_tested_live_review_pending", "2": "implemented_cpu_tested_live_review_pending",
        "3": "implemented_cpu_tested_live_review_pending",
    }
    assert pending["parts"]["1"]["milestones"] == ["M0", "M1", "M2"]
    assert pending["parts"]["2"]["milestones"] == ["M3", "M4", "M5", "M6", "M7", "M8"]
    assert pending["parts"]["3"]["milestones"] == ["M9", "M10", "M11"]
    assert len(pending["live_benchmarks"]) == 15
    assert set(pending["live_benchmarks"].values()) == {"not_run:pending_live_review"}
    assert pending["targets_asserted"] is False and pending["live_results"] == "not_run"
    assert pending["part_2_cpu_gates"] == {"bundle": True, "gateway": True, "lifecycle": True, "egress": True}

    records = tmp / "records" / "t4" / "keystone"
    assert json.loads((records / "cpu-gate.json").read_text(encoding="utf-8")) == status
    assert json.loads((records / "implementation-status.json").read_text(encoding="utf-8")) == pending
    for name in ("config-gate.json", "tool-gate.json", "suite-gate.json", "bundle-gate.json", "gateway-gate.json",
                 "lifecycle-gate.json", "egress-gate.json"):
        assert json.loads((records / name).read_text(encoding="utf-8"))["passed"] is True
    no_secrets(records)


def test_exactly_three_linked_plan_parts_have_the_required_delivery_sections_and_valid_markdown():
    plan_dir = ROOT / "Keystone"
    plans = sorted(plan_dir.glob("[0-9][0-9]-*.md"))
    assert [path.name for path in plans] == PLAN_NAMES
    required = (
        "**Track and source:**", "**Milestone / effort:**", "**Package / component:**", "**Depends on:**",
        "**Concrete outputs:**", "## Outcome and scope", "## What already exists", "## What this part adds",
        "## Detailed interfaces", "## Integration boundaries", "## Journal, manifest, checkpoint, replay",
        "## Maximum useful CPU/GPU utilization", "## Notebook cells owned by this part",
        "## Ordered implementation tasks", "## Tests", "## Required live verification (user-run only)",
        "## Acceptance criteria", "## Pitfalls and explicit non-goals", "## Phase delivery and pre-GPU Handoff",
        "total_context = per_slot_context * total_slots", "pushed_acceptance_pending", "git ls-remote",
        "git push origin main", "planning", "post-GPU Handoff",
        "did_not_fit", "work_conserving", "95%", "85%", "model-ready", "CPU-ready",
    )
    for index, path in enumerate(plans, start=1):
        text = path.read_text(encoding="utf-8")
        assert text.startswith(f"# Part {index} ")
        assert all(section in text for section in required), (path.name, [s for s in required if s not in text])
        assert BRIEF in text and "19ddeb4f9e8a7bc606f6c377ef9c621e" in text
        lowered = text.lower()
        assert "ordinary replay" in lowered or "ordinary release replay" in lowered, path.name
        assert all(kind in lowered for kind in ("unit", "integration", "replay", "security", "evaluation")), path.name
        assert text.count("```") % 2 == 0, path.name
        assert text.endswith("\n") and not text.endswith("\n\n")
        assert all(line.rstrip() == line for line in text.splitlines()), path.name
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if not target.startswith(("https://", "http://", "#")):
                assert (plan_dir / target).is_file(), (path.name, target)
        if index > 1:
            assert f"]({PLAN_NAMES[index - 2]})" in text
    first = plans[0].read_text(encoding="utf-8")
    assert "This is part 1 of 3" in first and all(path.name in first for path in plans)
    assert "| Part | File | Deliverable |" in first
    assert "`Keystone/Handoff.md` is the canonical session handoff" in first and "not a fourth plan part" in first


def test_the_live_cells_follow_the_part_1_contract():
    capacity = notebook_source("keystone-capacity-probe")
    assert "fit_capacity" in capacity and "fit_waypoint_server" in capacity and "HardwareEnvelope.detect" in capacity
    assert "total_context = per_slot_context * total_slots" in capacity and "did_not_fit" in capacity
    assert "keystone_plan.total_context != keystone_plan.per_slot_context * keystone_plan.total_slots" in capacity
    assert "/slots" in capacity and "id_slot=0" in capacity and "one server at a time" in capacity
    tokenizer = notebook_source("keystone-tokenizer-probe")
    assert "run_parity" in tokenizer and "unsupported:identity_mismatch" in tokenizer and "enable_thinking=False" in tokenizer
    assert "check_gguf_metadata" in tokenizer and "not the pinned Qwen3-8B Q4_K_M" in tokenizer
    smoke = notebook_source("keystone-compose-smoke")
    assert "UNSCORED" in smoke and "select('development')" in smoke and "'scored': False" in smoke
    assert "EvidenceClass.LIVE_UNSCORED" in smoke and "replay_run" in smoke and "BGE_SMALL_EN_V15" in smoke
    assert "pass_slot=True" in smoke and "heldout" not in smoke.replace("sealed holdout", "")
    assert "generation_path='buffered_stream'" in smoke and "keystone_model_client" in smoke and "TOOL_SCHEMA_VIEW" in smoke
    assert "BACKGROUND.submit" in smoke and "local SSD is authoritative" in smoke
    autotune = notebook_source("keystone-autotune")
    assert "UNSCORED" in autotune and "evaluate_keystone_candidate" in autotune and "freeze_keystone" in autotune
    assert "autotune_workload" in autotune and "never mixed" in autotune and "'scored': False" in autotune
    assert "live_unscored_tuning_not_a_result" in autotune


def test_the_part2_process_cells_use_offline_secret_safe_loopback_lifecycle_and_exact_stop_order():
    provision = notebook_source("keystone-process-provision")
    assert "write_secret" in provision and "local_artifact" in provision and "provision_tenants" in provision
    assert "MISSING_LIVE_INPUTS" in provision and "OFFLINE_FLAGS" in provision and "docker" not in provision.lower()
    up = notebook_source("keystone-process-up")
    assert "record_step_p99" in up and "measured_p99_step_seconds" in up and "range(5)" in up
    assert "air_gap_certified': False" in up and "quality_or_performance_result': False" in up
    tenancy = notebook_source("keystone-tenancy-smoke")
    assert "cross_tenant" in tenancy and "quota_429" in tenancy and "approve_task" in tenancy and "safe_events" in tenancy
    resume = notebook_source("keystone-resume-smoke")
    assert "VerifiedMirror" in resume and "TaskStore.restore" in resume and "restarts'] == 1" in resume
    assert CELL_IDS.index("keystone-process-down") < CELL_IDS.index("keystone-service-stop")
    assert CELL_IDS.index("keystone-service-stop") < CELL_IDS.index("steadyhand-server-stop") < CELL_IDS.index("cleanup")


def test_fake_process_bring_up_tenancy_resume_and_stop_order(tmp_path, monkeypatch):
    import shutil
    import socket

    import httpx
    from keystone.manifest import atomic_write_json

    monkeypatch.setenv("KEYSTONE_CPU_FAKE", "1")
    records = tmp_path / "records"
    namespace = {
        "os": os,
        "Path": Path,
        "json": json,
        "socket": socket,
        "shutil": shutil,
        "httpx": httpx,
        "time": __import__("time"),
        "PROJECT_DIR": ROOT,
        "KEYSTONE_LOCAL": tmp_path / "local",
        "KEYSTONE_RECORDS": records,
        "atomic_write_json": atomic_write_json,
    }
    for cell_id in (*PROCESS_CELLS, "keystone-service-stop"):
        run_cell(cell_id, namespace)
    assert namespace["KEYSTONE_PROCESS_UP"]["status"] == "ready_cpu_control"
    assert namespace["KEYSTONE_TENANCY_SMOKE"]["passed"] is True
    assert namespace["KEYSTONE_RESUME_SMOKE"]["passed"] is True
    assert namespace["KEYSTONE_PROCESS_DOWN"]["stopped"] is True
    assert namespace["KEYSTONE_SERVICE_STOP"]["order"] == [
        "keystone-process-down", "keystone-service-stop", "steadyhand-server-stop", "cleanup"
    ]
    assert not namespace["KEYSTONE_PROCESS_SUPERVISOR"]._owned
    for name in ("process-provision.json", "process-up.json", "tenancy-smoke.json", "resume-smoke.json", "process-down.json", "service-stop.json"):
        assert (records / name).is_file(), name
    no_secrets(records)


class FakeBackground:
    def __init__(self):
        self.results = {}

    def submit(self, name, fn, *args, **kwargs):
        self.results[name] = fn(*args, **kwargs)

    def wait(self, name):
        return self.results[name]


def test_an_impossible_capacity_is_recorded_did_not_fit_and_starts_no_server(tmp_path, monkeypatch):
    import tidemark.runtime
    from toolsmith.hardware import Hardware

    server_bin = tmp_path / "llama-server"
    server_bin.write_text("#!/bin/sh\nprintf '%s\\n' '--flash-attn on|off|auto' '--cache-type-k f16 q8_0 q4_0' "
                          "'--slot-save-path' '--parallel N' '-ub N'\n")
    server_bin.chmod(0o755)
    model = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF-fake")
    monkeypatch.setattr(tidemark.runtime, "vram_free_mib", lambda: 0)
    started = []
    monkeypatch.setattr("toolsmith.backends.LlamaCppServer.start", lambda self: started.append(self))
    records = tmp_path / "records" / "t4" / "keystone"
    namespace = {
        "os": os, "Path": Path, "json": json, "subprocess": __import__("subprocess"), "time": __import__("time"),
        "STEADYHAND_PROVISIONING": {"profile_name": "qwen3"}, "BACKGROUND": FakeBackground(),
        "STEADYHAND_RUNTIME": {"server_bin": server_bin, "build": tmp_path / "build", "llama_cpp_ref": "b5401",
                               "model": model, "model_size": 5027783488, "model_repo": "Qwen/Qwen3-8B-GGUF",
                               "model_file": "Qwen3-8B-Q4_K_M.gguf", "model_revision": "7c41481f57cb95916b40956ab2f0b139b296d974",
                               "renderer": None},
        "HARDWARE": Hardware("Tesla T4", "75", 15360, 2, 13000, 80000), "KEYSTONE_SHAPE": "wide",
        "KEYSTONE_AFFINITY": "pinned", "KEYSTONE_RECORDS": records, "LOCAL_KEY": FAKE_LOCAL,
        "RUNTIME_STAMP": lambda: {"runtime": {"gpu": "fake"}},
    }
    with pytest.raises(RuntimeError, match="did_not_fit"):
        run_cell("keystone-capacity-probe", namespace)
    record = json.loads((records / "capacity" / "wide-did-not-fit.json").read_text())
    assert record["estimate"]["status"] == "did_not_fit" and record["evidence"] == "live_capacity_probe"
    assert namespace["KEYSTONE_PLAN"] is None and not started
    no_secrets(records)


def test_readme_and_handoff_describe_the_implemented_boundary_and_next_part():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "notebooks/10_keystone.ipynb" in readme and "Keystone/" in readme
    assert "tests/test_notebook_10.py" in readme and "src/keystone/" in readme
    assert "Keystone/Handoff.md" in readme
    assert "Parts 1–3 are implemented on CPU" in readme and "keystone-suite-gate" in readme and "keystone-process-up" in readme
    assert "keystone-release-gate" in readme and "keystone-power-plan" in readme
    handoff = (ROOT / "Keystone" / "Handoff.md").read_text(encoding="utf-8")
    assert "70de75882b715541056fc47646d8ffb3193d8f25" in handoff
    assert re.search(r"No live GPU run", handoff)
    assert re.search(r"\*\*Current status:\*\* `(pushed_acceptance_pending|planning_only_uncommitted)`", handoff)
    assert all(name in handoff for name in PLAN_NAMES)
    assert handoff.endswith("\n") and not handoff.endswith("\n\n")
    assert all(line.rstrip() == line for line in handoff.splitlines())


def test_the_part3_cpu_gates_run_through_their_cells(tmp_path_factory):
    from keystone.config import load_config, load_targets, verify_lock
    from keystone.eval.gate import cpu_graph
    from keystone.eval.suite import load_suite
    from keystone.manifest import atomic_write_json

    tmp = tmp_path_factory.mktemp("keystone-part3-gates")
    config = load_config(profile="laptop-cpu")
    status = {"part_3_cpu_gates": None}
    namespace = {
        "os": os, "Path": Path, "json": json, "shutil": __import__("shutil"), "PROJECT_DIR": ROOT,
        "KEYSTONE_LOCAL": tmp / "local", "KEYSTONE_RECORDS": tmp / "records", "atomic_write_json": atomic_write_json,
        "cpu_graph": cpu_graph, "keystone_cpu_config": config,
        "KEYSTONE_SUITE": load_suite(ROOT / "evaluation" / "data" / "keystone_itops_v1" / "index.yaml"),
        "KEYSTONE_TARGETS_SHA256": load_targets(config.path("/evaluation/targets"))[1],
        "KEYSTONE_LOCK_SHA256": verify_lock(config.path("/evaluation/lock"))["lock_sha256"],
        "KEYSTONE_IMPLEMENTATION_STATUS": status,
    }
    for cell_id in PART3_GATES:
        run_cell(cell_id, namespace)
    assert status["part_3_cpu_gates"] == {"drill": True, "release": True, "public": True, "scorecard": True}
    drills = namespace["KEYSTONE_DRILL_GATE"]
    assert set(drills["verdicts"].values()) == {"passed"} and drills["evidence"].startswith("cpu_control")
    release = namespace["KEYSTONE_RELEASE_GATE"]
    assert release["verdicts"]["accepted_control"] == "control_only" and not release["declaration"]["approved"]
    assert namespace["KEYSTONE_PUBLIC_GATE"]["telecom"]["cell"]["label"].startswith("internal_trend")
    assert all(name.startswith("CONTROL_") for name in namespace["KEYSTONE_SCORECARD_GATE"]["files"])
    for name in ("drill-gate.json", "release-gate.json", "public-gate.json", "scorecard-gate.json",
                 "implementation-status.json"):
        assert (tmp / "records" / name).is_file(), name
    assert not list((tmp / "records").rglob("RESULTS.md"))


def test_the_part3_live_cells_follow_the_release_contract():
    power = notebook_source("keystone-power-plan")
    assert "code never approves" in power and "BEFORE any" in power and "LiveRelease(" in power
    assert "approved_sha256" not in power and "'cpu_control' if KEYSTONE_CPU_FAKE else 'live'" in power
    assert CELL_IDS.index("keystone-power-plan") < min(CELL_IDS.index(name) for name in RELEASE_CELLS[1:])
    assert CELL_IDS.index("keystone-autotune") < CELL_IDS.index("keystone-power-plan")
    assert [CELL_IDS.index(name) for name in RELEASE_CELLS] == sorted(CELL_IDS.index(name) for name in RELEASE_CELLS)
    assert CELL_IDS.index("keystone-scorecard") < CELL_IDS.index("keystone-service-stop")
    baseline = notebook_source("keystone-day1-baseline")
    assert "toolsmith-only" in baseline and "never relabeled" in baseline
    matrix = notebook_source("keystone-itops-matrix")
    assert "KEYSTONE_FROZEN.require(plan)" in matrix and "runtime.freeze(KEYSTONE_FROZEN)" in matrix
    assert "EvidenceClass.LIVE" in matrix and "'timing_sidecar': True" in matrix and "seeded A/B order" in matrix
    assert "buffered_stream TTFT" in matrix and "StreamingReferenceFactory()" in matrix
    assert "unsupported:web_search_backend" in notebook_source("keystone-bfcl")
    telecom = notebook_source("keystone-tau2-telecom")
    assert "never" in telecom and "leaderboard-comparable" in telecom and "1.x" in telecom
    assert "not_run:missing_day9_agentdojo" in notebook_source("keystone-agentdojo")
    slo = notebook_source("keystone-slo-gate")
    assert "not_run:slo_not_approved" in slo and "never server request goodput" in slo
    drills = notebook_source("keystone-gpu-drills")
    assert "KEYSTONE_DRILL_OPT_IN=owned-fixture-only" in drills and "unsupported" in drills and "owned" in drills
    decision = notebook_source("keystone-release-decision")
    assert "control_only" in decision and "verified Drive mirrors" in decision
    assert "RESULTS.md is" in notebook_source("keystone-scorecard")
    notes = notebook_source("keystone-cleanroom-notes")
    assert cell("keystone-cleanroom-notes")["cell_type"] == "markdown" and "Colab cannot satisfy it" in notes
    assert "run_cleanroom" in notes and "only excluded interval" in notes and "target label only" in notes


def release_namespace(tmp_path, records):
    from keystone.config import load_config, load_targets, verify_lock
    from keystone.eval.gate import cpu_graph
    from keystone.eval.suite import load_suite

    from keystone.composer import prepare_offline

    config = load_config(profile="laptop-cpu")
    graph = cpu_graph(config, tmp_path / "cache")
    prepare_offline(graph)  # the live notebook's graph is prepared by keystone-compose-smoke
    return {
        "os": os, "Path": Path, "json": json, "KEYSTONE_LOCAL": tmp_path / "local", "KEYSTONE_RECORDS": records,
        "DRIVE_RECORDS": tmp_path / "records" / "t4", "KEYSTONE_SHAPE": "wide", "KEYSTONE_AFFINITY": "pinned",
        "KEYSTONE_GRAPH": graph,
        "KEYSTONE_SUITE": load_suite(ROOT / "evaluation" / "data" / "keystone_itops_v1" / "index.yaml"),
        "KEYSTONE_TARGETS_SHA256": load_targets(config.path("/evaluation/targets"))[1],
        "KEYSTONE_LOCK_SHA256": verify_lock(config.path("/evaluation/lock"))["lock_sha256"],
        "KEYSTONE_TOOL_GATE": {"positive_controls": {"passed": True}},
    }


def test_unapproved_release_cells_record_not_run_and_run_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("KEYSTONE_CPU_FAKE", "1")
    for name in ("KEYSTONE_RELEASE_DECLARATION", "KEYSTONE_SLO_PATH"):
        monkeypatch.delenv(name, raising=False)
    records = tmp_path / "records" / "t4" / "keystone"
    namespace = release_namespace(tmp_path, records)
    for cell_id in RELEASE_CELLS:
        run_cell(cell_id, namespace)
    release = namespace["KEYSTONE_RELEASE"]
    assert release.release_id.endswith("-unapproved")  # approving later never reuses these not_run records
    assert not release.approved and namespace["KEYSTONE_ITOPS"]["status"] == "not_run:candidate_identity_not_declared"
    assert namespace["KEYSTONE_VERDICT"].status == "not_run" and not namespace["KEYSTONE_VERDICT"].signing_authorized
    assert not (tmp_path / "local" / "release" / "matrix").exists()  # nothing scored ran
    assert namespace["KEYSTONE_SCORECARD"]["kind"] == "control_report"
    assert (records / "release" / "power-plan.json").is_file() and (records / "release" / "decision.json").is_file()
    no_secrets(records)


def test_a_control_approved_release_flows_through_every_cell_and_stays_control_only(tmp_path, monkeypatch):
    from telltale.slo import load_slo

    from keystone.eval.part3 import control_declaration, control_slo
    from keystone.release.declaration import ReleaseDeclaration

    slo = control_slo(load_slo())
    base = dict(ReleaseDeclaration.load().document)
    quick = ["ks_inc_db_cpu_01", "ks_kb_vpn_token_01"]  # two quick-scope tasks in different suite clusters
    assert set(quick) <= set(base["scopes"]["quick"]["tasks"])
    small = ReleaseDeclaration({**base, "population": {**base["population"], "trials": 1}})
    approved, _ = control_declaration(small, slo)
    document = json.loads(json.dumps(dict(approved.document)))
    declaration_path, slo_path = tmp_path / "declaration.json", tmp_path / "slo.yaml"
    slo_path.write_text(json.dumps(dict(slo.document)), encoding="utf-8")
    declaration_path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("KEYSTONE_CPU_FAKE", "1")
    monkeypatch.setenv("KEYSTONE_RELEASE_DECLARATION", str(declaration_path))
    monkeypatch.setenv("KEYSTONE_SLO_PATH", str(slo_path))
    import keystone.release.declaration as declaration_module

    original = declaration_module.ReleaseDeclaration.task_ids
    monkeypatch.setattr(declaration_module.ReleaseDeclaration, "task_ids",
                        lambda self, scope="full_release": {"development": quick, "heldout": []})
    records = tmp_path / "records" / "t4" / "keystone"
    namespace = release_namespace(tmp_path, records)
    from keystone.eval.part3 import StreamingReferenceFactory, identities, streaming_timing_run

    with namespace["KEYSTONE_GRAPH"].runtime:
        day9 = streaming_timing_run(namespace["KEYSTONE_GRAPH"], namespace["KEYSTONE_SUITE"], tmp_path / "day9",
                                    name="day9", factory=StreamingReferenceFactory(delay_s=0.03), task_ids=quick, slo=slo,
                                    targets_sha256=namespace["KEYSTONE_TARGETS_SHA256"],
                                    lock_sha256=namespace["KEYSTONE_LOCK_SHA256"])
        day9_path = tmp_path / "day9-timing.json"
        day9_path.write_text(json.dumps({"rows": day9["rows"], "phases": day9["phases"],
                                         "identities": identities(comparator="day9")}), encoding="utf-8")
        monkeypatch.setenv("KEYSTONE_DAY9_TIMING", str(day9_path))
        for cell_id in RELEASE_CELLS:
            run_cell(cell_id, namespace)
    monkeypatch.setattr(declaration_module.ReleaseDeclaration, "task_ids", original)
    release = namespace["KEYSTONE_RELEASE"]
    assert release.approved and not release.release_id.endswith("-unapproved")
    assert namespace["KEYSTONE_ITOPS"]["status"] in ("accepted", "inconclusive")
    assert namespace["KEYSTONE_ITOPS"]["order"] and namespace["KEYSTONE_TAU2"]["status"] == "measured"
    assert namespace["KEYSTONE_BFCL"]["reason"] == "not_run:public_driver_not_provisioned"
    slo_gate = namespace["KEYSTONE_SLO_GATE"]
    assert slo_gate["status"] == "accepted" and slo_gate["ttft_status"] == "measured:buffered_stream"
    assert slo_gate["goodput"]["decision"] == "non_inferior" and slo_gate["slo_checks"]["ttft_p95_ms"]["samples"] > 0
    assert namespace["KEYSTONE_GPU_DRILLS"]["verdicts"]["D1"] == "passed"
    verdict = namespace["KEYSTONE_VERDICT"]
    assert verdict.status != "accepted" and not verdict.signing_authorized and verdict.evidence_class == "cpu_control"
    assert namespace["KEYSTONE_SCORECARD"]["kind"] == "control_report"
    assert all(name.startswith("CONTROL_") for name in namespace["KEYSTONE_SCORECARD"]["files"])
    timing = json.loads(next((tmp_path / "local" / "release" / "matrix").rglob("timing.json")).read_text())
    assert timing["clock"] == "monotonic" and timing["version"] == 2 and timing["generation_paths"] == ["buffered_stream"]
    assert all(attempt["ttft_ms"] is not None and attempt["tpot_ms"] is not None
               for request in timing["requests"] for attempt in request["attempts"])
    no_secrets(records)
