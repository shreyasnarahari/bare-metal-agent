"""Structure, canonical cells, honesty, plan documents, the real CPU and contract gates, and fake-backed live wiring of the
Whetstone notebook (parts 1 through 6 implemented on CPU; every live run pending)."""

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "08_whetstone.ipynb"
TOOLSMITH_NOTEBOOK = ROOT / "notebooks" / "01_toolsmith.ipynb"
STEADYHAND_NOTEBOOK = ROOT / "notebooks" / "02_steadyhand.ipynb"
SHARED_SETUP_CELLS = ("environment", "drive-and-secrets", "install-project", "hardware")
SHARED_RUNTIME_CELLS = ("steadyhand-runtime", "steadyhand-server-stop", "cleanup")
LIVE_CELLS = ("whetstone-capacity-probe", "whetstone-tokenizer-probe", "whetstone-baseline-autotune",
              "whetstone-m0-baselines", "whetstone-m0-report", "whetstone-template-parity", "whetstone-harvest-smoke",
              "whetstone-public-data", "whetstone-teacher-autotune", "whetstone-rejection-sample", "whetstone-decontaminate",
              "whetstone-corpus-report", "whetstone-packing-gate")
CELL_IDS = [
    "introduction",
    "environment",
    "drive-and-secrets",
    "install-project",
    "hardware",
    "whetstone-plan",
    "whetstone-runtime-notes",
    "whetstone-settings",
    "steadyhand-runtime",
    "whetstone-cpu-gate",
    "whetstone-contract-gate",
    "whetstone-harvest-gate", "whetstone-renderer-gate", "whetstone-mask-visualizer", "whetstone-data-gate",
    "whetstone-live-notes",
    *LIVE_CELLS,
    "whetstone-training-gate", "whetstone-training-environment", "whetstone-train-smoke",
    "whetstone-train-autotune", "whetstone-train-main", "whetstone-training-report",
    "whetstone-export-gate", "whetstone-export", "whetstone-serving-probe", "whetstone-adapter-smoke",
    "whetstone-serving-autotune", "whetstone-artifact-report",
    "whetstone-eval-gate",
    "whetstone-power-plan",
    "whetstone-public-environment",
    "whetstone-eval-autotune",
    "whetstone-m8-matrix",
    "whetstone-ablations",
    "whetstone-public-evals",
    "whetstone-forgetting",
    "whetstone-latency",
    "whetstone-regression-gate",
    "whetstone-report",
    "steadyhand-server-stop",
    "cleanup",
]
PLAN_NAMES = [
    "01-run-contract-model-profiles-and-m0-baselines.md",
    "02-verified-traces-renderer-and-loss-mask.md",
    "03-teacher-data-decontamination-mix-and-packing.md",
    "04-lora-qlora-smoke-and-main-training.md",
    "05-adapter-export-and-serving.md",
    "06-paired-ablations-forgetting-and-report.md",
]
BRIEF = "https://agent-track-day-8-of-10-nov-14-2026-rd22.pages.grok.bot/"
FAKE_HF = "hf_" + "W" * 34
FAKE_LOCAL = "local-key-for-whetstone-tests-0123456789"
ENV_NAMES = ("WHETSTONE_PHASE", "WHETSTONE_RUN_ID", "WHETSTONE_AFFINITY", "WHETSTONE_TRIALS", "WHETSTONE_MAX_SEQ_LENGTH",
             "WHETSTONE_MAX_TOKENS", "WHETSTONE_THINK_MAX_TOKENS", "WHETSTONE_M0_PROFILES", "WHETSTONE_M0_COHORTS",
             "WHETSTONE_M0_TASKS", "WHETSTONE_M0_MODES", "WHETSTONE_AUTOTUNE_TASKS", "WHETSTONE_AUTOTUNE_MODES",
             "WHETSTONE_AUTOTUNE_PER_SHAPE", "WHETSTONE_AUTOTUNE_CANDIDATES", "WHETSTONE_BOOTSTRAP_ITERATIONS",
             "WHETSTONE_REPORT_DIR", "WHETSTONE_SERVER_LOG", "WHETSTONE_LOCAL")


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
        "01_toolsmith.ipynb", "02_steadyhand.ipynb", "03_bulkhead.ipynb", "04_tidemark.ipynb",
        "05_waypoint.ipynb", "06_plumbline.ipynb", "07_switchboard.ipynb",
    ))
    assert "Parts 1–6 are implemented on CPU. Live acceptance is pending" in intro
    assert "no exported artifact" in intro and "50-task artifact smoke" in intro
    assert "no corpus built from live data" in intro and "unpacked fallback" in intro
    assert "src/whetstone/" in intro and "no trained adapter" in intro
    assert "No live GPU run" in intro and "no live metrics are claimed" in intro and "never model scores" in intro
    assert "Plumbline/Handoff.md" in intro and "Whetstone/Handoff.md" in intro
    assert "tests/test_notebook_08.py" in intro and "byte for byte" in intro
    assert "Qwen3-4B-Instruct-2507" in intro and "implemented and unrun" in intro

    plan = notebook_source("whetstone-plan")
    assert all(f"{part}." in plan for part in range(1, 7)) and all(name in plan for name in PLAN_NAMES)
    assert plan.count("**Implemented on CPU; live T4/L4 benchmarks unrun.**") == 6
    assert plan.count("**Pending implementation; live T4/L4 benchmarks unrun.**") == 0
    assert "implementation commit" in plan and "separate pre-GPU Handoff commit" in plan
    assert "before the user's separate GPU run" in plan and "pushed_acceptance_pending" in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "Planning documents alone do not trigger" in plan
    assert "user reviews GPU results and fixes independently" in plan
    assert "never blocks the next numbered implementation part" in plan and "Unrelated dirty files" in plan

    notes = notebook_source("whetstone-live-notes")
    assert "Part 1's live cells are implemented and unrun" in notes and "is complete on CPU and every live benchmark is pending" in notes
    assert "WHETSTONE_CONVERT_PYTHON" in notes and "WHETSTONE_VLLM_PYTHON" in notes and "never posted" in notes
    assert "never batched together" in notes and "never as a zero score" in notes and "NF4 training base" in notes
    assert "HF_TOKEN" in notes and "WHETSTONE_BFCL_SOURCE" in notes and "insufficient_evidence" in notes
    assert "never a hosted endpoint" in notes and "never accuracy" in notes and "unpacked fallback" in notes
    for cell_id in (*LIVE_CELLS, "whetstone-rejection-sample", "whetstone-decontaminate",
                    "whetstone-packing-gate", "whetstone-train-smoke", "whetstone-train-main", "whetstone-export",
                    "whetstone-adapter-smoke", "whetstone-m8-matrix", "whetstone-public-evals", "whetstone-forgetting",
                    "whetstone-latency", "whetstone-regression-gate", "whetstone-report"):
        assert f"`{cell_id}`" in notes
    assert "fresh T4 and L4" in notes and "did_not_fit" in notes and "unsupported" in notes
    assert "total_context = per_slot_context * total_slots" in notes and "before context" in notes
    assert "M0 K=5" in notes and "500-samples/50-steps" in notes and "200-episode zero-diff" in notes
    assert "50-task artifact smoke" in notes and "pass@1/3/5" in notes and "declared subset" in notes
    assert "unscored" in notes and "scored" in notes and "never accuracy or throughput" in notes
    assert "No live GPU run" in notes and "no live metrics are claimed" in notes
    assert "Ordinary replay" in notes and "network" in notes and "persistent-memory writes" in notes
    assert "recorded model replies are served before any live call" in notes


def test_the_runtime_notes_require_detected_capacity_useful_frozen_execution_and_separate_training_environments():
    notes = notebook_source("whetstone-runtime-notes")
    assert "toolsmith.hardware" in notes and "Qwen3-8B Q4_K_M" in notes and "Qwen3-4B-Instruct-2507" in notes
    assert "T4 two slots" in notes and "L4 four slots" in notes and "32K" in notes
    assert "total_context = per_slot_context * total_slots" in notes
    assert "did_not_fit" in notes and "separate explicit profiles" in notes
    assert "8,192-token" in notes and "never silently truncated" in notes
    assert "unscored autotune" in notes and "correct replay-clean tasks per minute" in notes
    assert "pinned" in notes and "work_conserving" in notes and "artificial work" in notes
    assert "shared bounded CPU process pools" in notes and "RAM-bounded" in notes
    assert "CPU-resident batched embeddings" in notes and "never block a model-ready worker" in notes
    assert "95%" in notes and "85%" in notes and "model-ready" in notes and "CPU-ready" in notes
    assert "whole-phase wall time" in notes and "teacher" in notes and "user-simulator" in notes
    assert "huggingface-hub<2" in notes and "huggingface-hub>=2" in notes
    assert "Stop serving before training" in notes and "format_sensitivity" in notes


def test_no_secret_values_or_destructive_commands_and_the_existing_component_gate_imports_no_whetstone():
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
        if item["id"] in ("whetstone-cpu-gate", *SHARED_SETUP_CELLS, *SHARED_RUNTIME_CELLS):
            assert not any(module == "whetstone" or module.startswith("whetstone.") for module in modules), item["id"]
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


def test_the_settings_cell_selects_the_primary_baseline_student_m0_declaration_and_per_gpu_paths(tmp_path, monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("WHETSTONE_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "records" / "t4"}
    run_cell("whetstone-settings", namespace)
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide"
    assert namespace["WHETSTONE_PHASE"] == "qwen3/wide" and namespace["WHETSTONE_SHAPE"] == "wide"
    assert namespace["WHETSTONE_STUDENT"] == "Qwen/Qwen3-4B-Instruct-2507"
    assert namespace["WHETSTONE_AFFINITY"] == "pinned" and namespace["WHETSTONE_TRIALS"] == 5
    assert namespace["WHETSTONE_MAX_SEQ_LENGTH"] == 8192 and namespace["WHETSTONE_MAX_TOKENS"] == 512
    assert namespace["WHETSTONE_THINK_MAX_TOKENS"] == 2048
    assert namespace["WHETSTONE_M0_PROFILES"] == ("base4b", "base8b")
    assert namespace["WHETSTONE_M0_COHORTS"] == ("base4b-grammar", "base4b-nogrammar", "base8b-nothink-grammar",
                                                 "base8b-nothink-nogrammar", "base8b-think-nogrammar")
    assert namespace["WHETSTONE_M0_TASKS"] is None and namespace["WHETSTONE_M0_MODES"] is None  # the full declaration
    assert namespace["WHETSTONE_RUN_ID"] == "ws1-m0-t4-wide"
    assert namespace["WHETSTONE_LOCK"].source_pin("base4b")["revision"] == "cdbee75f17c01a7cc42f958dc650907174af0554"
    assert namespace["WHETSTONE_RECORDS"] == tmp_path / "records" / "t4" / "whetstone"
    assert namespace["WHETSTONE_RECORDS"].is_dir() and namespace["WHETSTONE_LOCAL"].is_dir()
    monkeypatch.setenv("WHETSTONE_PHASE", "qwen3/tall")
    monkeypatch.setenv("WHETSTONE_AFFINITY", "work_conserving")
    monkeypatch.setenv("WHETSTONE_M0_PROFILES", "base8b")
    tall = run_cell("whetstone-settings", dict(namespace))
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/tall" and tall["WHETSTONE_RUN_ID"] == "ws1-m0-t4-tall-wc"
    assert tall["WHETSTONE_M0_COHORTS"] == ("base8b-nothink-grammar", "base8b-nothink-nogrammar", "base8b-think-nogrammar")
    for name, value, match in (("WHETSTONE_AFFINITY", "both", "never mixed"), ("WHETSTONE_TRIALS", "4", "K=5"),
                               ("WHETSTONE_TRIALS", "8", "K=5"), ("WHETSTONE_PHASE", "qwen35/wide", "separate explicit profiles"),
                               ("WHETSTONE_M0_PROFILES", "base9b", "declared profiles"),
                               ("WHETSTONE_M0_COHORTS", "base4b-think", "not declared")):
        monkeypatch.setenv("WHETSTONE_PHASE", "qwen3/wide")
        monkeypatch.setenv("WHETSTONE_AFFINITY", "pinned")
        monkeypatch.setenv("WHETSTONE_TRIALS", "5")
        monkeypatch.setenv("WHETSTONE_M0_PROFILES", "base4b,base8b")
        monkeypatch.delenv("WHETSTONE_M0_COHORTS", raising=False)
        monkeypatch.setenv(name, value)
        with pytest.raises(Exception, match=match):
            run_cell("whetstone-settings", dict(namespace))


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    """Run settings, the real existing-component CPU gate, and the real part 1 contract gate once."""
    tmp = tmp_path_factory.mktemp("whetstone-gate")
    saved = {name: os.environ.get(name) for name in ENV_NAMES}
    for name in ENV_NAMES:
        os.environ.pop(name, None)
    os.environ["WHETSTONE_LOCAL"] = str(tmp / "local")
    namespace = {"PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp / "records" / "t4", "os": os, "Path": Path, "json": json}
    try:
        for cell_id in ("whetstone-settings", "whetstone-cpu-gate", "whetstone-contract-gate",
                        "whetstone-harvest-gate", "whetstone-renderer-gate", "whetstone-mask-visualizer",
                        "whetstone-data-gate"):
            run_cell(cell_id, namespace)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    namespace["_tmp"] = tmp
    return namespace


def test_the_real_cpu_gate_executes_existing_components_and_records_part_1(gated):
    status = gated["WHETSTONE_STATUS"]
    assert status["passed"] is True and status["implementation_present"] is True
    assert status["implementation_status"] == "part_1_implemented_cpu"
    assert status["existing_suite"]["tasks"] == 60 and status["golden_replays"] == 3
    assert status["existing_scripted_baseline"] == {"tasks_run": 2, "replayed": 2, "evidence": "cpu_scripted_control_only"}
    assert status["existing_tool_grammar"]["tool"] == "get_order"
    assert status["existing_plumbline"]["tasks"] == 36 and status["existing_plumbline"]["pass_hat_2_hand_check"] == 0.5
    assert status["existing_plumbline"]["public_lock_benchmarks"] == ["bfcl", "tau2_bench"]
    assert status["existing_plumbline"]["public_driver_pins_match"] is True
    for model in ("student", "teacher"):
        for gpu, slots in (("t4", 2), ("l4", 4)):
            capacity = status["synthetic_capacity_checks"][model][gpu]
            assert capacity["total_slots"] == slots and capacity["per_slot_context"] == 16384
            assert capacity["total_context"] == capacity["per_slot_context"] * capacity["total_slots"]
            assert capacity["impossible_candidate"] == "did_not_fit"
    assert status["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert status["m0_baselines"] == status["training"] == status["adapters"] == "not_run"
    assert status["evidence"] == "existing_components_cpu_control_only" and status["live_results"] == "not_run"
    records = gated["_tmp"] / "records" / "t4" / "whetstone"
    assert json.loads((records / "cpu-gate.json").read_text(encoding="utf-8")) == status


def test_the_real_contract_gate_proves_the_part_1_contract_on_cpu(gated):
    contract = gated["WHETSTONE_CONTRACT"]
    assert contract["passed"] is True and all(contract["checks"].values())
    assert contract["evidence"] == "cpu_control_plane_not_a_model_result" and contract["live_results"] == "not_run"
    assert len(contract["checks"]) == 16
    details = contract["details"]
    assert details["holdout"]["held_out"] == ["sandbox.data_and_code", "store.refunds", "store.refusal_traps"]
    assert details["holdout"]["held_fraction"] == 0.375
    assert details["capacity"]["evidence"] == "fake_envelopes_not_live_hardware"
    assert details["m0"]["scope"] == "declared_subset" and set(details["m0"]["cohorts"]) == {
        "base4b-grammar", "base8b-nothink-grammar", "base8b-think-nogrammar"}
    assert details["m0"]["resume"]["live_calls_after_resume"] == details["m0"]["resume"]["live_calls_before_resume"]
    assert all(not any(effects.values()) for effects in details["m0"]["replay_effects"].values())
    records = gated["_tmp"] / "records" / "t4" / "whetstone"
    assert json.loads((records / "contract-gate.json").read_text(encoding="utf-8"))["passed"] is True


def test_the_live_cells_follow_the_part_1_contract():
    ids = [item["id"] for item in load()["cells"]]
    assert ids.index("whetstone-contract-gate") == ids.index("whetstone-cpu-gate") + 1
    start = ids.index("whetstone-live-notes") + 1
    assert ids[start:start + len(LIVE_CELLS)] == list(LIVE_CELLS) and "whetstone-live-status" not in ids
    assert ids[-2:] == ["steadyhand-server-stop", "cleanup"]
    capacity = notebook_source("whetstone-capacity-probe")
    assert "def stop_steadyhand_runtime():" in capacity and "global WHETSTONE_ACTIVE" in capacity
    assert "capacity_matrix(" in capacity and "fit_waypoint_server(" in capacity and "did_not_fit" in capacity
    assert "HardwareEnvelope.detect(" in capacity and "shapes=('wide', 'tall')" in capacity and "8192" not in capacity
    assert "plan_capacity" in capacity and "fit_capacity" in capacity and "one server runs at a time" in capacity
    tokenizer = notebook_source("whetstone-tokenizer-probe")
    assert "run_parity(" in tokenizer and "verify_template(" in tokenizer and "check_gguf_metadata(" in tokenizer
    assert "ThinkingUnsupported" in tokenizer and "(False, True)" in tokenizer
    autotune = notebook_source("whetstone-baseline-autotune")
    assert "tune_profile(" in autotune and "freeze_profile(" in autotune and "confirm_frozen(" in autotune
    assert "reusable(" in autotune and "def whetstone_restart(plan):" in autotune and "Unscored" in autotune
    assert "require_profile_frozen(" in autotune and "WhetstoneRuntime.from_capacity(" in autotune
    m0 = notebook_source("whetstone-m0-baselines")
    assert "M0Declaration(" in m0 and "run_m0_cohort(" in m0 and "restore_cohort(" in m0
    assert "stage='scored'" in m0 and "frozen=whetstone_frozen" in m0 and "record_root=" in m0
    assert "secrets=(HF_TOKEN, LOCAL_KEY)" in m0 and "evidence_class='live'" in m0
    report = notebook_source("whetstone-m0-report")
    assert "m0_summary(" in report and "write_m0_report(" in report and "verify_evidence(" in report


# Fake-backed live wiring (no server, GPU, model, or network)

HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"
STUDENT_TEMPLATE = "{% for message in messages %}{{ message.role }}: {{ message.content }}{% endfor %}"
TEACHER_TEMPLATE = "{% if enable_thinking %}think{% endif %}{% for message in messages %}{{ message.content }}{% endfor %}"


class FakeProcess:
    pid = os.getpid()


class FakeServer:
    max_parallel = 4
    instances: list = []

    def __init__(self, *, executable, model, api_key, log_path, port, context_size, gpu_layers, parallel, extra_args):
        self.base_url, self.context_size, self.parallel, self.model = f"http://127.0.0.1:{port}", context_size, parallel, model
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
    """The fake llama-server: probe prompts answer OK; agent prompts (the fake renderer's JSON) follow each task's reference
    through Plumbline's raw stand-in, with an empty think block when the request asked for thinking."""

    agent_calls: list = []
    tasks: dict = {}
    episodes: dict = {}  # the reference stand-in is stateful per episode: one per (task, trial seed, thinking)

    def __init__(self, *args, **kwargs):
        self.closed = False

    def complete(self, prompt, **options):
        from whetstone.eval.baselines import thinking_reference

        try:
            payload = json.loads(prompt)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and "messages" in payload:
            text = " ".join(str(message.get("content")) for message in payload["messages"] if message.get("role") == "user")
            task = next(task for goal, task in FakeLlamaClient.tasks.items() if goal in text)
            thinking = bool(payload.get("enable_thinking"))
            FakeLlamaClient.agent_calls.append({"task": task.task_id, "thinking": thinking, "id_slot": options.get("id_slot")})
            key = (task.task_id, options.get("seed"), thinking)
            if key not in FakeLlamaClient.episodes or not any(m.get("role") == "assistant" for m in payload["messages"]):
                FakeLlamaClient.episodes[key] = thinking_reference(thinking)(task)  # a new episode's first turn
            return FakeLlamaClient.episodes[key].complete(prompt, **options)
        return {"content": "OK", "timings": {"predicted_per_second": 42.0, "prompt_n": 100, "predicted_n": 40},
                "id_slot": options.get("id_slot", -1)}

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
        from tidemark.tokenizer import RegexTokenizer

        return RegexTokenizer().encode(text)

    def identity(self):
        return {"name": self.name, "kind": "fake"}

    def close(self):
        return None


class FakeRenderer:
    """A chat-template stand-in that renders JSON (including the thinking request) and exposes a template string."""

    def __init__(self, template):
        self.tokenizer = SimpleNamespace(chat_template=template)

    def render(self, messages, tools=(), *, enable_thinking=None, add_generation_prompt=True):
        return json.dumps({"messages": messages, "tools": list(tools or ()), "enable_thinking": enable_thinking},
                          sort_keys=True, ensure_ascii=False)


class FakeBackground:
    def __init__(self):
        self.results, self.submitted = {}, []

    def submit(self, name, fn, *args, **kwargs):
        self.submitted.append(name)
        self.results[name] = fn(*args, **kwargs)

    def wait(self, name):
        return self.results[name]


def write_header(path, context_length, hidden_size):
    """A minimal valid GGUF header with the embedded architecture numbers the tokenizer probe checks."""
    entries = [("general.architecture", 8, "qwen3"), ("qwen3.block_count", 4, 36), ("qwen3.attention.head_count_kv", 4, 8),
               ("qwen3.attention.key_length", 4, 128), ("qwen3.context_length", 4, context_length),
               ("qwen3.embedding_length", 4, hidden_size)]
    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(entries)))
    for key, kind, value in entries:
        out += struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", kind)
        out += struct.pack("<Q", len(value)) + value.encode() if kind == 8 else struct.pack("<I", value)
    path.write_bytes(bytes(out))
    return path


def fake_lock(student, teacher, *, student_template=STUDENT_TEMPLATE):
    """The real lock with only the serving-file hashes, embedded facts, and templates pointed at the fakes."""
    from whetstone.profiles import Lock, load_lock, template_identity

    real = load_lock()
    document = copy.deepcopy(dict(real.document))
    for path, entry, source, template, context in (
            (student, "student_gguf", "student_hf", student_template, 262144),
            (teacher, "teacher_gguf", "teacher_hf", TEACHER_TEMPLATE, 40960)):
        serving = document["models"][entry]["serving_file"]
        document["models"][entry]["files"][serving]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        document["models"][entry]["embedded"] = {"context_length": context}
        document["models"][source]["template"] = {"source": "fake", **template_identity(template)}
    return Lock(document, real.file_sha256)


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A live namespace with a fake llama-server lifecycle, fake tokenizers, fake provisioning, and the reference stand-in
    model behind the real WhetstoneRuntime, cohort brokers, Plumbline queue, grading, replay, and Drive mirrors."""
    import httpx

    import steadyhand
    import tidemark.tokenizer
    import toolsmith.backends
    import toolsmith.provision
    from plumbline.suite import load_suite
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware
    from toolsmith.prompting import ChatPromptRenderer
    from toolsmith.protocols import QWEN3_PROFILE
    from whetstone.runtime import WhetstoneRuntime

    FakeServer.instances = []
    FakeServer.max_parallel = 1  # the fitted shape costs a slot (at the same per-slot context) on the first start
    FakeLlamaClient.agent_calls, FakeLlamaClient.episodes = [], {}
    suite = load_suite()
    FakeLlamaClient.tasks = {suite.source_task(task.task_id).goal: suite.source_task(task.task_id) for task in suite.tasks}
    student = write_header(tmp_path / "base4b-Qwen3-4B-Instruct-2507-Q4_K_M.gguf", 262144, 2560)
    teacher = write_header(tmp_path / "Qwen3-8B-Q4_K_M.gguf", 40960, 4096)
    provisioned = []

    def fake_ensure(gguf, **kwargs):
        provisioned.append({"repo": gguf.repo, "revision": gguf.revision, "file": gguf.filename, "size": gguf.size,
                            "drive": kwargs["drive_path"].name})
        return student

    monkeypatch.setattr(toolsmith.backends, "LlamaCppServer", FakeServer)
    monkeypatch.setattr(toolsmith.backends, "LlamaCppClient", FakeLlamaClient)
    monkeypatch.setattr(httpx, "Client", FakeHttp)
    monkeypatch.setattr(toolsmith.provision, "server_environment", lambda build: {"LD_LIBRARY_PATH": "/fake/lib"})
    monkeypatch.setattr(toolsmith.provision, "free_port", lambda host, port: 8099)
    monkeypatch.setattr(toolsmith.provision, "ensure_gguf", fake_ensure)
    monkeypatch.setattr(ChatPromptRenderer, "from_pretrained",
                        classmethod(lambda cls, name, **kwargs: FakeRenderer(STUDENT_TEMPLATE)))
    monkeypatch.setattr(steadyhand, "build_llama_client", lambda settings, connections, timeout: FakeLlamaClient())
    monkeypatch.setattr(steadyhand, "LiveSettings", SimpleNamespace(from_env=lambda api_key: None))
    monkeypatch.setattr(tidemark.tokenizer, "HFTokenizer", FakeTokenizer)
    monkeypatch.setattr(tidemark.tokenizer, "ServerTokenizer", FakeTokenizer)
    hardware = Hardware("Tesla T4", "75", 15360, 2, 12982, 80000)
    envelope = HardwareEnvelope.from_hardware(hardware, vram_free=14900, ram_free=11500,
                                              llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: envelope))
    original = WhetstoneRuntime.__dict__["from_capacity"].__func__
    monkeypatch.setattr(WhetstoneRuntime, "from_capacity", classmethod(
        lambda cls, plan, **kwargs: original(cls, plan, cpu_executor=lambda: ThreadPoolExecutor(2),
                                             **{**kwargs, "disk_path": str(tmp_path)})))

    def fake_run(args, **kwargs):
        if "--help" in args:
            return SimpleNamespace(stdout=HELP, returncode=0)
        return SimpleNamespace(stdout="Tesla T4, 15360, 9000, 40\n", returncode=0)

    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in {"WHETSTONE_LOCAL": tmp_path / "local", "WHETSTONE_SERVER_LOG": tmp_path / "server.log",
                        "WHETSTONE_REPORT_DIR": tmp_path / "results", "WHETSTONE_M0_TASKS": "wp_lin_status_01",
                        "WHETSTONE_M0_MODES": "react", "WHETSTONE_AUTOTUNE_TASKS": "wp_lin_status_01",
                        "WHETSTONE_AUTOTUNE_MODES": "react", "WHETSTONE_AUTOTUNE_CANDIDATES": "2",
                        "WHETSTONE_BOOTSTRAP_ITERATIONS": "100"}.items():
        monkeypatch.setenv(name, str(value))
    drive = tmp_path / "drive"
    background = FakeBackground()
    runtime_files = {
        "server_bin": "/fake/llama-server", "build": tmp_path / "build", "model": teacher, "profile_name": "qwen3",
        "model_size": 5027783488, "llama_cpp_ref": "b5401", "profile": QWEN3_PROFILE,
        "renderer": FakeRenderer(TEACHER_TEMPLATE), "model_repo": "Qwen/Qwen3-8B-GGUF", "model_file": teacher.name,
        "model_revision": "7c41481f57cb95916b40956ab2f0b139b296d974",
    }
    namespace = {
        "os": os, "Path": Path, "json": json, "time": time, "shutil": shutil,
        "subprocess": SimpleNamespace(run=fake_run), "HARDWARE": hardware, "BACKGROUND": background,
        "RUNTIME_STAMP": lambda: {"runtime": {"gpu": "Tesla T4"}}, "HF_TOKEN": FAKE_HF, "LOCAL_KEY": FAKE_LOCAL,
        "DRIVE_ROOT": drive, "DRIVE_RECORDS": drive / "records" / "t4", "DRIVE_MODEL_CACHE": drive / "models",
        "PROJECT_DIR": ROOT, "STEADYHAND_PROVISIONING": {"profile_name": "qwen3"}, "STEADYHAND_RUNTIME": runtime_files,
        "_provisioned": provisioned, "_student": student, "_teacher": teacher, "_tmp": tmp_path,
    }
    run_cell("whetstone-settings", namespace)
    namespace["WHETSTONE_LOCK"] = fake_lock(student, teacher)
    return namespace


def no_secrets(root):
    for path in Path(root).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path


def test_the_live_m0_cells_run_end_to_end_on_cpu_fakes_and_a_rerun_restores_from_drive(live):
    records = live["WHETSTONE_RECORDS"]
    assert live["_provisioned"] == [{"repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF",
                                     "revision": "a06e946bb6b655725eafa393f4a9745d460374c9",
                                     "file": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "size": 2497281120,
                                     "drive": "a06e946bb6b6-Qwen3-4B-Instruct-2507-Q4_K_M.gguf"}]
    run_cell("whetstone-capacity-probe", live)
    for key in ("base4b", "base8b"):
        plan = live["WHETSTONE_PLANS"][key]
        assert plan.per_slot_context == 16384 and plan.agent_slots == 1  # one slot shed for OOM, never context
        assert plan.total_context == plan.per_slot_context * plan.total_slots
        capacity = json.loads(next((records / "capacity").glob(f"{key}-wide-*.json")).read_text())
        assert [attempt["result"] for attempt in capacity["fit_attempts"]] == ["shrink", "ok"]
        assert capacity["capabilities"]["slots_endpoint"] is True and capacity["capabilities"]["id_slot"] is True
    estimates = json.loads((records / "capacity" / "wide-estimates.json").read_text())["summary"]
    assert set(estimates["base4b"]) == {"wide", "tall"} and estimates["base8b"]["tall"]["per_slot_context"] == 32768
    assert {server.model for server in FakeServer.instances} == {live["_student"], live["_teacher"]}
    assert all(server.stopped for server in FakeServer.instances)  # one server at a time

    run_cell("whetstone-tokenizer-probe", live)
    checks = live["WHETSTONE_MODEL_CHECKS"]
    assert checks["base4b"]["thinking_guard"] == "refused" and checks["base8b"]["thinking_guard"] is None
    assert all(all(pin["matches"] for pin in value["pins"].values()) and not value["problems"] for value in checks.values())
    assert set(live["WHETSTONE_PARITY"]) == {("base4b", None), ("base8b", False), ("base8b", True)}
    assert checks["base4b"]["template"]["enable_thinking_switch"] is False

    run_cell("whetstone-baseline-autotune", live)
    for key in ("base4b", "base8b"):
        record, frozen = live["WHETSTONE_AUTOTUNE"][key], live["WHETSTONE_FROZEN"][key]
        assert record["scored"] is False and record["resumed"] is False and 1 <= len(record["candidates"]) <= 2
        assert record["candidates"][0]["eligible"] and record["candidates"][0]["correct"] == 1
        assert record["serving"]["total_context"] == record["serving"]["per_slot_context"] * record["serving"]["total_slots"]
        assert json.loads((records / "autotune" / f"{key}-wide-pinned-frozen.json").read_text())["sha256"] == frozen.sha256
        assert frozen.model["profile"] == live["WHETSTONE_LOCK"].model_identity(key).profile

    run_cell("whetstone-m0-baselines", live)
    m0 = live["WHETSTONE_M0"]
    assert set(m0) == set(live["WHETSTONE_M0_COHORTS"])
    for cohort_id, summary in m0.items():
        assert summary["passed"] and summary["evidence_class"] == "live" and summary["statuses"] == {"passed": 5}
        assert summary["frozen_sha256"] == live["WHETSTONE_FROZEN"][cohort_id.split("-")[0]].sha256
        assert summary["recorded_model_calls"]["episodes"] == 5 and summary["whetstone_mirror"]["durable"]
        assert summary["serving"]["total_context"] == summary["serving"]["per_slot_context"] * summary["serving"]["total_slots"]
    think_calls = [call for call in FakeLlamaClient.agent_calls if call["thinking"]]
    assert think_calls and all(call["id_slot"] is not None for call in FakeLlamaClient.agent_calls)
    calls = len(FakeLlamaClient.agent_calls)

    run_cell("whetstone-m0-report", live)
    report = live["WHETSTONE_M0_REPORT"]
    assert report["report_kind"] == "live_m0_report" and report["scope"]["label"] == "declared_subset"
    assert report["pairs"]["nothink/grammar"]["modes"]["react"]["exact_k"]
    assert report["pairs"]["nothink/nogrammar"]["modes"]["react"]["exact_k"]
    assert report["unpaired_cohorts"] == ["base8b-think-nogrammar"]
    assert all(value["ok"] for value in live["WHETSTONE_EVIDENCE"].values())
    assert (live["_tmp"] / "results" / live["WHETSTONE_RUN_ID"] / "m0-report.md").is_file()
    assert (records / "reports" / live["WHETSTONE_RUN_ID"] / "m0-summary.json").is_file()
    no_secrets(live["WHETSTONE_LOCAL"])
    no_secrets(records)

    # Committed queue records must win over loose journals, and an M0 pass is still excluded.
    from whetstone.harvest import discover
    from whetstone.normalize import Rejected
    from whetstone.verify import plumbline_record, verify

    sources = list(discover(live["WHETSTONE_LOCAL"] / "m0"))
    assert len(sources) == 25 and all(s.source_kind == "plumbline" for s in sources)
    assert plumbline_record(sources[0], live["WHETSTONE_SUITE"]).status == "passed"
    with pytest.raises(Rejected, match="eval_task_excluded"):
        verify(sources[0])

    # A fresh runtime with an empty SSD: every cohort comes back from Drive and resumes with no model call.
    shutil.rmtree(live["WHETSTONE_LOCAL"] / "m0")
    run_cell("whetstone-m0-baselines", live)
    assert all(summary["passed"] and summary["restored"]["committed"] == 5 for summary in live["WHETSTONE_M0"].values())
    assert len(FakeLlamaClient.agent_calls) == calls
    live["stop_steadyhand_runtime"]()
    assert live["WHETSTONE_ACTIVE"] == {}

    # Reusing the frozen shapes needs a measured confirmation on this session's server.
    run_cell("whetstone-baseline-autotune", live)
    assert all(record["resumed"] and record["confirmation"]["confirmed"] for record in live["WHETSTONE_AUTOTUNE"].values())


def test_an_impossible_capacity_is_recorded_did_not_fit_and_stops(live, monkeypatch):
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    tiny = HardwareEnvelope.from_hardware(Hardware("Tesla T4", "75", 15360, 2, 12982, 80000), vram_free=0,
                                          ram_free=11500, llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: tiny))
    with pytest.raises(RuntimeError, match="did_not_fit"):
        run_cell("whetstone-capacity-probe", live)
    for key in ("base4b", "base8b"):
        record = json.loads((live["WHETSTONE_RECORDS"] / "capacity" / f"{key}-wide-did-not-fit.json").read_text())
        assert record["estimate"]["status"] == "did_not_fit" and record["estimate"]["per_slot_context"] == 16384
    assert not FakeServer.instances


def test_a_different_gguf_or_template_stops_at_the_tokenizer_probe(live):
    run_cell("whetstone-capacity-probe", live)
    good = live["WHETSTONE_LOCK"]
    live["WHETSTONE_LOCK"] = fake_lock(live["_student"], live["_tmp"] / "server.log")  # another teacher hash
    with pytest.raises(RuntimeError, match="not the inspected pin"):
        run_cell("whetstone-tokenizer-probe", live)
    assert live["WHETSTONE_MODEL_CHECKS"]["base8b"]["pins"]["sha256"]["matches"] is False
    live["WHETSTONE_LOCK"] = fake_lock(live["_student"], live["_teacher"], student_template=STUDENT_TEMPLATE + " ")
    with pytest.raises(RuntimeError, match="template differs"):
        run_cell("whetstone-tokenizer-probe", live)
    problems = live["WHETSTONE_MODEL_CHECKS"]["base4b"]["problems"]
    assert problems == [{"field": "student_hf.template.sha256", "reason_code": "template_mismatch"}]
    live["WHETSTONE_LOCK"] = good
    live["stop_steadyhand_runtime"]()


def test_exactly_six_linked_plan_parts_have_the_required_delivery_sections_and_valid_markdown():
    plan_dir = ROOT / "Whetstone"
    plans = sorted(plan_dir.glob("[0-9][0-9]-*.md"))
    assert [path.name for path in plans] == PLAN_NAMES
    required = (
        "**Track and source:**", "**Milestone / effort:**", "**Package / component:**", "**Depends on:**",
        "**Concrete outputs:**", "## Outcome and scope", "## What already exists", "## What this part adds",
        "## Ordered implementation tasks", "## Tests", "## Required live verification (user-run only)",
        "## Acceptance criteria", "## Pitfalls and explicit non-goals", "## Phase delivery and pre-GPU Handoff",
        "total_context = per_slot_context * total_slots", "pushed_acceptance_pending", "git ls-remote",
        "git push origin main", "planning-only", "post-GPU Handoff", "Ordinary replay",
        "did_not_fit", "work_conserving", "95%", "85%", "model-ready", "CPU-ready",
    )
    for index, path in enumerate(plans, start=1):
        text = path.read_text(encoding="utf-8")
        assert text.startswith(f"# Part {index} ")
        assert all(section in text for section in required), path.name
        assert "notebook cells owned" in text.lower(), path.name
        assert BRIEF in text
        lowered = text.lower()
        assert "unit" in lowered and "integration" in lowered and "security" in lowered and "evaluation" in lowered
        assert text.count("```") % 2 == 0, path.name
        assert text.endswith("\n") and not text.endswith("\n\n")
        assert all(line.rstrip() == line for line in text.splitlines()), path.name
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if not target.startswith(("https://", "http://", "#")):
                assert (plan_dir / target).is_file(), (path.name, target)
        if index > 1:
            assert f"]({PLAN_NAMES[index - 2]})" in text
    first = plans[0].read_text(encoding="utf-8")
    assert "This is part 1 of 6" in first and all(path.name in first for path in plans)
    assert "| Part | File | Deliverable |" in first
    assert "`Whetstone/Handoff.md` will be operational state" in first and "not a seventh plan part" in first
    handoff = plan_dir / "Handoff.md"
    if handoff.exists():  # created by the part 1 implementation's publication procedure
        text = handoff.read_text(encoding="utf-8")
        assert "pushed_acceptance_pending" in text and PLAN_NAMES[1] in text
        assert "No live" in text or "no live" in text


def test_readme_and_handoffs_describe_the_implemented_boundary_without_losing_prior_state():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "notebooks/08_whetstone.ipynb" in readme and "Whetstone/" in readme
    assert "tests/test_notebook_08.py" in readme and "src/whetstone/" in readme
    assert "pending" in readme and "Whetstone/Handoff.md" in readme and "whetstone-contract-gate" in readme
    handoff = (ROOT / "Plumbline" / "Handoff.md").read_text(encoding="utf-8")
    for sha in ("8ef6c649887b1307db47a3f1f1e5778eea7f3ed7", "63b6b39b33d6ca1831e22bd0daee4670d6259037",
                "16971140c3a259d555ab42db60cd3004d68aa934", "0f4ca933aeb263f632919c89f18ecb9bf5ac9f70"):
        assert sha in handoff
    assert "Switchboard/01-actor-kernel-and-runtime.md" in handoff
    assert "Whetstone/01-run-contract-model-profiles-and-m0-baselines.md" in handoff
    assert "planning_only_uncommitted" in handoff and "Superseded for Whetstone" in handoff


def test_trace_gates_and_public_visualization(gated):
    harvest = gated["WHETSTONE_HARVEST_GATE"]
    assert harvest["accepted"] == 4 and harvest["replayed"] == 6 and harvest["m3"] == "not_run"
    assert harvest["rejects"] == {"repair_attempt": 1, "secret_like_content": 1}
    assert gated["WHETSTONE_RENDERER_GATE"]["m2"] == "not_run"
    html = gated["WHETSTONE_MASK_HTML"].read_text()
    assert "<mark>" in html and FAKE_HF not in html and FAKE_LOCAL not in html and "<script>" not in html


def test_trace_cells_stop_server_require_verified_records_and_surface_failures(tmp_path, monkeypatch, capsys):
    import whetstone.eval.traces as traces

    calls = []
    ns = dict(stop_steadyhand_runtime=lambda: calls.append("stop"), WHETSTONE_MODEL_CHECKS={}, json=json,
              WHETSTONE_EVIDENCE={}, WHETSTONE_DECLARATION=SimpleNamespace(cohorts=["student"]),
              WHETSTONE_PLANS={"base4b": object()}, WHETSTONE_LOCAL=tmp_path, WHETSTONE_RECORDS=tmp_path,
              DRIVE_RECORDS=tmp_path / "t4", HF_TOKEN=FAKE_HF, LOCAL_KEY=FAKE_LOCAL)
    with pytest.raises(RuntimeError, match="tokenizer"):
        run_cell("whetstone-template-parity", ns)
    ns["WHETSTONE_MODEL_CHECKS"]["base4b"] = {"parity": {"None": {"passed": True}}}
    with pytest.raises(RuntimeError, match="M0"):
        run_cell("whetstone-template-parity", ns)
    ns["WHETSTONE_EVIDENCE"]["student"] = {"ok": True}

    def launch(mode, **kwargs):
        assert FAKE_HF not in str(kwargs) and FAKE_LOCAL not in str(kwargs)
        calls.append(mode)
        return {"status": "failed" if mode == "renderer" else "passed"}

    monkeypatch.setattr(traces, "launch", launch)
    with pytest.raises(RuntimeError, match="Trace verification"):
        run_cell("whetstone-template-parity", ns)
    run_cell("whetstone-harvest-smoke", ns)
    assert calls == ["stop", "stop", "stop", "renderer", "stop", "harvest"]
    out = capsys.readouterr().out
    assert FAKE_HF not in out and FAKE_LOCAL not in out


def test_the_real_part_3_data_and_packing_gates(gated):
    data, packing = gated["WHETSTONE_DATA_GATE"], gated["WHETSTONE_PACKING_GATE"]
    assert data["passed"] and data["evidence"] == "cpu_control_not_a_model_or_corpus_result" and data["live_results"] == "not_run"
    assert data["m4"] == data["m5"] == "not_run"
    assert data["teacher"]["yield"]["outcomes"] == {"accepted": 12, "failed": 10, "unknown_effects": 2}
    assert data["teacher"]["resume_live_calls"] == 0 and data["teacher"]["replay"]["ok"]
    assert data["public"]["license_refusals"]["apigen_mt_5k"] == "ineligible:license_non_commercial"
    assert data["decontamination"]["verdict"] == "zero" and data["decontamination"]["augmentation"] == {
        "clean": "accepted", "evaluation_copy": "contaminated"}
    assert data["mix"]["ws3-corpus-mix-1k-a10"]["status"] == "insufficient_data"
    assert packing["passed"] and packing["decision"]["packed"] is False
    assert packing["decision"]["reason"] == "unsafe_packing:attention_probe_not_run"
    records = gated["_tmp"] / "records" / "t4" / "whetstone"
    assert json.loads((records / "data-gate.json").read_text())["passed"] is True
    assert json.loads((records / "packing-gate.json").read_text())["passed"] is True


class FakePlan:
    total_slots, per_slot_context = 2, 16384

    def as_dict(self):
        return {"profile": "base8b", "slots": 2, "per_slot_context": 16384}


class FakeFrozen:
    def require(self, plan):
        assert plan.as_dict()["profile"] == "base8b"


class FakeRuntime:
    def __init__(self, calls, stage, frozen):
        self.calls, self.stage, self.frozen = calls, stage, frozen

    def __enter__(self):
        self.calls.append(f"runtime:{self.stage}")
        return self

    def __exit__(self, *exc):
        return None

    def record(self, plan=None):
        return {"runtime": "fake", "slots": 2}

    def stats(self):
        return {"whetstone_calls_by_purpose": {"teacher": 3}}

    def utilization(self, phases, warmup_s=0):
        return None

    def set_phase(self, phase):
        self.calls.append(f"phase:{phase}")


def test_the_part_3_live_cells_run_on_fakes_surface_gated_failures_and_block_on_contamination(tmp_path, monkeypatch, capsys):
    import whetstone.eval.data_gate as data_gate
    import whetstone.eval.packing_gate as packing_gate
    from toolsmith.evaluation.runner import atomic_write_json

    calls, launches = [], []

    def public_phase(root, *, token, cache):
        assert token == FAKE_HF
        (root / "public").mkdir(parents=True, exist_ok=True)
        (root / "public" / "toolace.jsonl").write_text("{}\n")
        manifest = {"sources": {"toolace": {"status": "adapted", "records": {"path": "toolace.jsonl", "accepted": 1}},
                                "xlam_fc_60k": {"status": "not_run", "reason": "not_run:file_unverified"}},
                    "failures": {"xlam_fc_60k": "public_data.xlam_fc_60k"}, "sha256": "p" * 64}
        for name in ("public.json", "downloads.json"):
            (root / name).write_text(json.dumps(manifest))
        return manifest

    def teacher_phase(root, *, client_factory, paraphraser, runtime, capability, candidates, episode_workers,
                      variant_limit=None, templates=None):
        calls.append(("teacher", candidates, episode_workers, variant_limit, paraphraser is not None))
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / "accepted.jsonl").write_text("")
        accepted = 3 * episode_workers + candidates
        return {"evidence": "data_yield_not_model_accuracy", "candidates": 8, "accepted": accepted, "outcomes": {},
                "reasons": {}, "by_family": {}, "paraphrases": {}, "replay": {"ok": True}, "scope": "all_templates",
                "config_sha256": "c" * 64}

    def decontamination_phase(root, record_paths, sources, *, reviews_path=None):
        calls.append(("decontaminate", sorted(Path(path).name for path in record_paths)))
        contamination = {"verdict": "insufficient_evidence", "sha256": "d" * 64, "config": {}, "index": {}}
        for name, text in (("index/manifest.json", "{}"), ("screen/decisions.jsonl", ""),
                           ("screen/contamination.json", json.dumps(contamination)), ("screen/kept.jsonl", "")):
            (Path(root) / name).parent.mkdir(parents=True, exist_ok=True)
            (Path(root) / name).write_text(text)
        return {"verdict": "insufficient_evidence", "blocks_training": True, "not_indexed": ["bfcl", "tau2"],
                "replay": {"ok": True}}

    def launch(mode, **kwargs):
        assert FAKE_HF not in str(kwargs) and FAKE_LOCAL not in str(kwargs)
        launches.append(mode)
        if mode == "corpus":
            arm = {"label": "ws3-corpus-mix-15k-a10", "config_sha256": "m" * 64, "targets": {"verified_own": 9000},
                   "actual": {"verified_own": 120}, "actual_shares": {"verified_own": 1.0}, "deviations": {},
                   "status": "insufficient_data", "reason": "insufficient_data:verified_own", "rows": 120,
                   "sample_ids_sha256": "s" * 64}
            directory = kwargs["records"] / "ws3-corpus-t4"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "arms.json").write_text(json.dumps([arm]))
            return {"status": "passed", "template": {"source_template_sha256": "t" * 64}, "over_context": 1,
                    "render_rejects": 0}
        return {"status": "passed", "decision": {"packed": False, "reason": "unsafe_packing:compute_capability_75_below_80"},
                "shards": {"raw": {"sha256": "r" * 64}, "packed": None, "sha256": "s" * 64}}

    monkeypatch.setattr(data_gate, "public_phase", public_phase)
    monkeypatch.setattr(data_gate, "teacher_phase", teacher_phase)
    monkeypatch.setattr(data_gate, "decontamination_phase", decontamination_phase)
    monkeypatch.setattr(data_gate, "evaluation_sources", lambda *args, **kwargs: {})
    monkeypatch.setattr(data_gate, "eval_only_files", lambda *args, **kwargs: {})
    monkeypatch.setattr(packing_gate, "launch", launch)
    monkeypatch.delenv("WHETSTONE_BFCL_SOURCE", raising=False)
    records = tmp_path / "records" / "t4" / "whetstone"
    # Give the fake candidates equal elapsed time so filesystem jitter cannot change the winner.
    clock = SimpleNamespace(monotonic=iter(range(8)).__next__)
    ns = dict(os=os, json=json, Path=Path, time=clock, atomic_write_json=atomic_write_json, HF_TOKEN=FAKE_HF,
              LOCAL_KEY=FAKE_LOCAL, WHETSTONE_LOCAL=tmp_path / "local", WHETSTONE_RECORDS=records,
              DRIVE_RECORDS=tmp_path / "records" / "t4", WHETSTONE_SHAPE="wide", WHETSTONE_AFFINITY="pinned",
              stop_steadyhand_runtime=lambda: calls.append("stop"), WHETSTONE_CAPABILITIES={"base8b": {"build": "fake"}},
              WHETSTONE_ACTIVE={"profile": "base8b", "client": object(), "renderer": object(), "model_profile": None},
              whetstone_activate=lambda key, plan: calls.append(("activate", key)),
              whetstone_runtime_for=lambda plan, root, stage="autotune", frozen=None: FakeRuntime(calls, stage, frozen))
    with pytest.raises(RuntimeError, match="capacity probe"):
        run_cell("whetstone-teacher-autotune", dict(ns))
    ns.update(WHETSTONE_PLANS={"base8b": FakePlan()}, WHETSTONE_FROZEN={"base8b": FakeFrozen()})
    with pytest.raises(RuntimeError, match="teacher-autotune first"):
        run_cell("whetstone-rejection-sample", dict(ns))
    for cell_id in ("whetstone-public-data", "whetstone-teacher-autotune", "whetstone-rejection-sample",
                    "whetstone-decontaminate", "whetstone-corpus-report", "whetstone-packing-gate"):
        run_cell(cell_id, ns)
    assert ns["WHETSTONE_TEACHER_AUTOTUNE"]["selected"] == {"candidates": 8, "episode_workers": 4}
    assert ns["WHETSTONE_TEACHER_AUTOTUNE"]["scored"] is False
    teacher_calls = [call for call in calls if isinstance(call, tuple) and call[0] == "teacher"]
    assert all(call[3] == 8 and not call[4] for call in teacher_calls[:4])  # bounded, paraphrase-free autotune subset
    assert teacher_calls[-1] == ("teacher", 8, 4, None, True)  # generation uses the frozen settings
    assert "runtime:scored" in calls and "phase:scored" in calls
    assert calls.index("stop") > calls.index(teacher_calls[-1]) and calls.count("stop") == 3
    assert ("decontaminate", ["accepted.jsonl", "toolace.jsonl"]) in calls
    assert launches == ["corpus", "packing"]
    manifest = ns["WHETSTONE_DATA_MANIFEST"]
    assert manifest["trainable_arms"] == [] and "decontamination:insufficient_evidence" in manifest["blocking"]
    assert manifest["evidence_class"] == "live" and manifest["packing"]["packed"] is False
    for path in ("ws3-public-t4/public.json", "ws3-teacher-t4-wide/resources.json", "teacher/wide-pinned-frozen.json",
                 "ws3-decontamination-t4/screen/contamination.json", "ws3-packing-t4/data-manifest.json"):
        assert (records / path).is_file(), path
    out = capsys.readouterr().out
    assert "public_data.xlam_fc_60k" in out and "Training is blocked" in out
    assert FAKE_HF not in out and FAKE_LOCAL not in out


def test_training_cells_stop_before_workers_and_keep_report_model_free(tmp_path, monkeypatch):
    from whetstone.training import runner
    calls = []

    def worker(name, **kwargs):
        assert not kwargs["serving"]
        calls.append(name)
        return {"status": "completed"}

    monkeypatch.setattr(runner, "run_phase", worker)
    state = dict(json=json, WHETSTONE_LOCAL=tmp_path, WHETSTONE_RECORDS=tmp_path, DRIVE_RECORDS=tmp_path / "t4",
                 WHETSTONE_AFFINITY="pinned", atomic_write_json=lambda *args: None,
                 stop_steadyhand_runtime=lambda: calls.append("stop"))
    for key in ("training-gate", "training-environment", "train-smoke", "train-autotune", "train-main", "training-report"):
        run_cell("whetstone-" + key, state)
    assert state["WHETSTONE_TRAINING_GATE"]["live_results"] == "not_run"
    assert calls == ["stop", "environment", "stop", "smoke", "stop", "tune", "stop", "main", "report"]


def test_the_export_gate_cell_runs_the_real_cpu_gate(tmp_path):
    written = {}
    state = dict(json=json, WHETSTONE_RECORDS=tmp_path,
                 atomic_write_json=lambda path, value: written.update({path.name: value}))
    run_cell("whetstone-export-gate", state)
    gate = state["WHETSTONE_EXPORT_GATE"]
    assert gate["passed"] and gate["evidence"] == "cpu_control" and gate["live_results"] == "not_run"
    assert gate["rows"] == ["lora-q4km", "merged-q4km", "merged-q8_0", "vllm-peft"] and gate["drive_restored"]
    assert gate["load_failure"] == "did_not_fit" and gate["m1_dual_server"] == {"smoke-qlora": True}
    assert gate["clients"]["default_payload"] == "unchanged" and gate["clients"]["probed_adapter_id"] == 3
    assert gate["rerun_smoke_live_calls"] == 0 and gate["mixed_adapter_batches"] is False
    assert "merged-q8_0" not in [key.split("/")[1] for key, status in gate["autotune"].items() if status == "frozen"]
    assert written["export-gate.json"] == gate


def _fixture_lock(pin, gguf):
    q4, q8 = gguf["Q4_K_M"], gguf["Q8_0"]
    return SimpleNamespace(
        source=lambda profile: pin,
        gguf=lambda profile: {"repo": q4["repo"], "revision": q4["revision"], "quantization": "Q4_K_M",
                              "serving_file": q4["file"], "alternates": {"Q8_0": q8["file"]},
                              "files": {p["file"]: {"bytes": p["bytes"], "sha256": p["sha256"]} for p in (q4, q8)}})


def test_the_export_cell_stops_serving_converts_on_fake_tools_and_keeps_secrets_out(tmp_path, monkeypatch, capsys):
    from whetstone import export, profiles
    from whetstone.eval import export_gate as gate

    local, records = tmp_path / "local", tmp_path / "records"
    model_dir, pin = gate.base_model(tmp_path / "hf")
    gate.training_run(local, gate.write_adapter(tmp_path / "adapter"), gpu="t4")
    tools, gguf = gate.toolchain(tmp_path, model_dir, pin)
    converters = gate.FakeConverters(model_dir)
    real, real_lock = export.run_export, load_lock_real()
    monkeypatch.setattr(profiles, "load_lock", lambda *args: _fixture_lock(pin, gguf))
    monkeypatch.setattr(export, "LLAMA_CPP_PIN", dict(tools.pins))
    monkeypatch.setattr(export, "run_export", lambda **kwargs: real(**kwargs, runner=converters))
    monkeypatch.setenv("WHETSTONE_CONVERT_PYTHON", str(tools.convert_python))
    monkeypatch.setenv("WHETSTONE_LLAMA_CPP_DIR", str(tools.llama_cpp))
    monkeypatch.setenv("WHETSTONE_MODEL_DIR", str(model_dir))
    calls = []
    state = dict(os=os, json=json, Path=Path, WHETSTONE_LOCAL=local, WHETSTONE_RECORDS=records,
                 DRIVE_RECORDS=tmp_path / "t4", WHETSTONE_AFFINITY="pinned", WHETSTONE_LOCK=real_lock,
                 stop_steadyhand_runtime=lambda: calls.append("stop"), HF_TOKEN=FAKE_HF, LOCAL_KEY=FAKE_LOCAL,
                 BACKGROUND=SimpleNamespace(wait=lambda name: str(tools.base_ggufs["Q4_K_M"])))
    run_cell("whetstone-export", state)
    result = state["WHETSTONE_EXPORT"]
    assert calls == ["stop"] and result["status"] == "exported"
    assert result["adapters"]["main-qlora-r32"]["status"] == "not_run"
    assert set(result["adapters"]["smoke-qlora"]["rows"]) == {"peft", "lora-q4km", "vllm-peft"}
    for path in records.rglob("*.json"):
        text = path.read_text()
        assert FAKE_HF not in text and FAKE_LOCAL not in text
    out = capsys.readouterr().out
    assert FAKE_HF not in out and FAKE_LOCAL not in out
    monkeypatch.setattr(export, "run_export", lambda **kwargs: {"status": "blocked", "adapters": {}})
    with pytest.raises(RuntimeError, match="Export blocked"):
        run_cell("whetstone-export", state)


def load_lock_real():
    from whetstone.profiles import load_lock

    return load_lock()


def test_the_serving_cells_share_one_launcher_and_the_report_never_starts_a_server(tmp_path, monkeypatch):
    import toolsmith.provision as provision
    from whetstone.eval import artifact_smoke

    phases = []
    monkeypatch.setattr(artifact_smoke, "run_artifact_phase",
                        lambda name, ctx: phases.append((name, ctx)) or {"status": "completed", "artifacts": {},
                                                                         "m1_dual_server": {}, "families_with_smoke": [],
                                                                         "mixed_adapter_batches": False, "note": ""})
    monkeypatch.setattr(provision, "gpu_query", lambda field: "8.9")
    monkeypatch.setattr(provision, "free_port", lambda host, preferred: preferred)
    monkeypatch.setenv("WHETSTONE_VLLM_PYTHON", "/isolated/vllm/bin/python")
    monkeypatch.setenv("WHETSTONE_MODEL_DIR", str(tmp_path / "hf"))
    calls = []
    waits = {"whetstone-student-gguf": str(tmp_path / "student.gguf"), "whetstone-student-renderer": object()}
    state = dict(os=os, json=json, Path=Path, WHETSTONE_LOCAL=tmp_path, WHETSTONE_RECORDS=tmp_path / "records",
                 DRIVE_RECORDS=tmp_path / "l4", WHETSTONE_SHAPE="wide", WHETSTONE_AFFINITY="pinned",
                 WHETSTONE_LOCK=load_lock_real(), LOCAL_KEY=FAKE_LOCAL, STEADYHAND_RUNTIME={"server_bin": tmp_path / "s"},
                 WHETSTONE_HELP="help", WHETSTONE_BUDGET=None, whetstone_query_gpu=lambda: {},
                 BACKGROUND=SimpleNamespace(wait=waits.__getitem__), stop_steadyhand_runtime=lambda: calls.append("stop"))
    with pytest.raises(RuntimeError, match="whetstone-capacity-probe"):
        run_cell("whetstone-serving-probe", dict(state))
    state["WHETSTONE_ENVELOPE"] = object()
    for key in ("serving-probe", "adapter-smoke", "serving-autotune", "artifact-report"):
        run_cell("whetstone-" + key, state)
    assert calls == ["stop"] and [name for name, _ in phases] == ["probe", "smoke", "autotune", "report"]
    launcher = state["WHETSTONE_LAUNCHER"]
    assert phases[0][1] is phases[1][1] is phases[2][1] and phases[0][1].launch is launcher
    assert launcher.vllm_dtype == "bfloat16" and launcher.port == 8093 and FAKE_LOCAL not in repr(launcher)
    assert launcher.vllm_python == Path("/isolated/vllm/bin/python") and phases[0][1].runtime_factory is not None
    report = phases[3][1]
    assert report.renderer is None
    with pytest.raises(RuntimeError, match="never starts a server"):
        report.launch({})


def test_eval_gate_is_a_real_control_and_precedes_approval(tmp_path):
    ns = dict(json=json, WHETSTONE_RECORDS=tmp_path, atomic_write_json=lambda *args: None)
    run_cell("whetstone-eval-gate", ns)
    assert ns["WHETSTONE_EVAL_GATE"]["paired"] == 5
    assert ns["WHETSTONE_EVAL_GATE"]["live_results"] == "not_run"
    assert "WHETSTONE_APPROVED_POWER_SHA256" in notebook_source("whetstone-power-plan")
    assert CELL_IDS[-3] == "whetstone-report"
