"""Structure, canonical cells, honesty, plan documents, the real CPU gates, and fake-backed live wiring of the Telltale
notebook (parts 1-5 CPU controls; every live T4/L4 benchmark unrun)."""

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
NOTEBOOK_PATH = ROOT / "notebooks" / "09_telltale.ipynb"
TOOLSMITH_NOTEBOOK = ROOT / "notebooks" / "01_toolsmith.ipynb"
STEADYHAND_NOTEBOOK = ROOT / "notebooks" / "02_steadyhand.ipynb"
SHARED_SETUP_CELLS = ("environment", "drive-and-secrets", "install-project", "hardware")
SHARED_RUNTIME_CELLS = ("steadyhand-runtime", "steadyhand-server-stop", "cleanup")
LIVE_CELLS = ("telltale-capacity-probe", "telltale-tokenizer-probe", "telltale-trace-smoke")
GUARD_LIVE_CELLS = ("telltale-guard-provision", "telltale-guard-fit", "telltale-guard-eval", "telltale-agentdojo-guard-eval",
                    "telltale-guard-overhead-smoke")
LOAD_GATES = ("telltale-load-gate", "telltale-tuning-gate", "telltale-overhead-gate")
LOAD_PHASES = ("telltale-load-smoke", "telltale-load-autotune", "telltale-autotune", "telltale-tuning-matrix",
               "telltale-overhead-study")
FINAL_GATES = ("telltale-eval-gate", "telltale-native-gate", "telltale-power-plan")
FINAL_PHASES = ("telltale-final-confirm", "telltale-final-gate", "telltale-native-probe", "telltale-native-overhead",
                "telltale-report")
CELL_IDS = [
    "introduction",
    "environment",
    "drive-and-secrets",
    "install-project",
    "hardware",
    "telltale-plan",
    "telltale-runtime-notes",
    "telltale-settings",
    "steadyhand-runtime",
    "telltale-cpu-gate",
    "telltale-contract-gate",
    "telltale-trace-gate",
    "telltale-analyzer-gate",
    "telltale-backend-gate",
    "telltale-guard-gate",
    "telltale-guard-data-gate",
    *LOAD_GATES,
    *FINAL_GATES,
    "telltale-live-notes",
    *LIVE_CELLS[:2],
    "telltale-observability-provision",
    "telltale-vllm-capability-probe",
    "telltale-serving-bringup",
    "telltale-m0-baseline",
    LIVE_CELLS[2],
    "telltale-analyzer-smoke",
    *GUARD_LIVE_CELLS,
    *LOAD_PHASES,
    *FINAL_PHASES,
    "telltale-service-stop",
    "steadyhand-server-stop",
    "cleanup",
]
PLAN_NAMES = [
    "01-run-contract-span-model-and-instrumentation.md",
    "02-local-observability-serving-and-analyzer.md",
    "03-guard-gateway-policy-and-evaluation.md",
    "04-agent-load-tuning-and-overhead.md",
    "05-plumbline-gate-report-and-optional-systems.md",
]
BRIEF = "https://agent-track-day-9-of-10-nov-15-2026-5qbe.pages.grok.bot/"
ENV_NAMES = (
    "TELLTALE_PHASE", "TELLTALE_RUN_ID", "TELLTALE_AFFINITY", "TELLTALE_LOCAL", "TELLTALE_CAPTURE_CONTENT",
    "TELLTALE_SMOKE_TASK", "TELLTALE_SERVER_LOG", "OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT", "HF_TOKEN", "LOCAL_KEY",
    "TELLTALE_MODEL_ROOT", "TELLTALE_GUARD_PYTHON", "TELLTALE_EVAL_CACHE", "TELLTALE_GUARD_PROVISION", "TELLTALE_GUARD_RUN_ID",
    "TELLTALE_AGENTDOJO_CASES", "TELLTALE_NATIVE", "TELLTALE_HDR_SOURCE", "TELLTALE_LOAD", "TELLTALE_BFCL_SUMMARY",
)
FAKE_HF = "hf_" + "T" * 34
FAKE_LOCAL = "local-key-for-telltale-tests-0123456789"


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
    ))
    assert "Parts 1–5 have CPU controls" in intro and "pending implementation" not in intro
    assert "every live T4/L4 benchmark is unrun" in intro and "`src/telltale/`" in intro
    assert "No live GPU run" in intro and "no live metrics are claimed" in intro and "never model scores" in intro
    assert "not_run:missing_whetstone_artifact" in intro and "SLO is not approved" in intro
    assert "Telltale/Handoff.md" in intro and "tests/test_notebook_09.py" in intro
    assert "pushed_acceptance_pending" in intro and "byte for byte" in intro
    assert "not accuracy, attribution, overhead or throughput results" in intro

    plan = notebook_source("telltale-plan")
    assert all(f"{part}." in plan for part in range(1, 6)) and all(name in plan for name in PLAN_NAMES)
    assert plan.count("**Implemented on CPU; live T4/L4 review pending.**") == 5
    assert "Pending implementation" not in plan
    assert "implementation commit" in plan and "separate pre-GPU Handoff commit" in plan
    assert "before the user's separate GPU run" in plan and "pushed_acceptance_pending" in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "Planning documents alone do not trigger" in plan
    assert "user reviews GPU results and fixes independently" in plan
    assert "never blocks the next numbered implementation part" in plan and "Unrelated dirty files" in plan

    notes = notebook_source("telltale-live-notes")
    assert "All live benchmarks are pending" in notes and "fresh T4 and L4" in notes
    assert "did_not_fit" in notes and "unsupported" in notes and "not_run:missing_whetstone_artifact" in notes
    assert "Server-only request goodput is not Plumbline task goodput" in notes
    assert "unscored" in notes and "pinned" in notes and "work_conserving" in notes
    assert "No live GPU run" in notes and "no live metrics are claimed" in notes
    assert "Ordinary replay" in notes and "network" in notes and "persistent-memory writes" in notes
    assert "no post-GPU Handoff" in notes and "never blocks the next implementation part" in notes
    assert all(f"`{name}`" in notes for name in LIVE_CELLS)
    assert "never measures accuracy, attribution, overhead or throughput" in notes


def test_the_runtime_notes_require_detected_capacity_useful_frozen_execution_and_no_content():
    notes = notebook_source("telltale-runtime-notes")
    assert "toolsmith.hardware" in notes and "Qwen3-8B Q4_K_M" in notes
    assert "T4 two slots" in notes and "L4 four slots" in notes and "32K" in notes
    assert "total_context = per_slot_context * total_slots" in notes
    assert "did_not_fit" in notes and "separate explicit profiles" in notes
    assert "unscored autotune" in notes and "correct replay-clean tasks per whole-candidate minute" in notes
    assert "pinned" in notes and "work_conserving" in notes and "artificial work" in notes
    assert "shared bounded CPU process pools" in notes and "RAM-bounded" in notes
    assert "CPU-resident batched embeddings/classifiers" in notes and "never block a model-ready worker" in notes
    assert "95%" in notes and "85%" in notes and "model-ready" in notes and "CPU-ready" in notes
    assert "whole-phase wall time" in notes and "VllmAdmission" in notes
    assert "NO_CONTENT" in notes and "Development-status" in notes
    assert "request TPOT is not inter-output latency" in notes
    assert "Ordinary replay" in notes and "external execution" in notes and "persistent-memory" in notes


def test_no_secret_values_or_destructive_commands_and_the_existing_component_gate_imports_no_telltale():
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
        if item["id"] in ("telltale-cpu-gate", "telltale-settings", *SHARED_SETUP_CELLS, *SHARED_RUNTIME_CELLS):
            assert not any(module == "telltale" or module.startswith("telltale.") for module in modules), item["id"]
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
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TELLTALE_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "records" / "t4"}
    run_cell("telltale-settings", namespace)
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide"
    assert namespace["TELLTALE_PHASE"] == "qwen3/wide" and namespace["TELLTALE_SHAPE"] == "wide"
    assert namespace["TELLTALE_AFFINITY"] == "pinned" and namespace["TELLTALE_SMOKE_TASK"] == "wp_fan_largest_note_01"
    assert namespace["TELLTALE_RUN_ID"] == "tt1-trace-t4-wide"
    assert namespace["TELLTALE_RECORDS"] == tmp_path / "records" / "t4" / "telltale"
    assert namespace["TELLTALE_RECORDS"].is_dir() and namespace["TELLTALE_LOCAL"].is_dir()

    monkeypatch.setenv("TELLTALE_PHASE", "qwen3/tall")
    monkeypatch.setenv("TELLTALE_AFFINITY", "work_conserving")
    tall = run_cell("telltale-settings", dict(namespace))
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/tall"
    assert tall["TELLTALE_RUN_ID"] == "tt1-trace-t4-tall-wc"
    monkeypatch.setenv("TELLTALE_AFFINITY", "both")
    with pytest.raises(ValueError, match="never mixed"):
        run_cell("telltale-settings", dict(namespace))
    monkeypatch.setenv("TELLTALE_AFFINITY", "pinned")
    monkeypatch.setenv("TELLTALE_PHASE", "qwen35/wide")
    with pytest.raises(ValueError, match="separate explicit profiles"):
        run_cell("telltale-settings", dict(namespace))
    monkeypatch.setenv("TELLTALE_PHASE", "qwen3/wide")
    monkeypatch.setenv("TELLTALE_CAPTURE_CONTENT", "1")
    with pytest.raises(ValueError, match="content capture off"):
        run_cell("telltale-settings", dict(namespace))


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    """Run settings and the three real CPU gates once (existing components, contract, five-step trace)."""
    tmp = tmp_path_factory.mktemp("telltale-gate")
    saved = {name: os.environ.get(name) for name in ENV_NAMES}
    for name in ENV_NAMES:
        os.environ.pop(name, None)
    os.environ["TELLTALE_LOCAL"] = str(tmp / "local")
    os.environ["HF_TOKEN"] = FAKE_HF
    os.environ["LOCAL_KEY"] = FAKE_LOCAL
    namespace = {"PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp / "records" / "t4", "os": os, "Path": Path, "json": json}
    try:
        for cell_id in ("telltale-settings", "telltale-cpu-gate", "telltale-contract-gate", "telltale-trace-gate",
                        "telltale-analyzer-gate", "telltale-backend-gate", "telltale-guard-gate", "telltale-guard-data-gate", *LOAD_GATES,
                        *FINAL_GATES):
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
    status = gated["TELLTALE_STATUS"]
    assert status["passed"] is True
    assert status["implementation_present"] is True and status["implementation_status"] == "part_4_implemented"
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
        "trace_context": "optional_versioned_field_default_off",
    }
    assert status["existing_ready_window"] == {"model": "model_ready", "cpu": "cpu_ready"}
    for gpu, slots in (("t4", 2), ("l4", 4)):
        capacity = status["synthetic_capacity_checks"][gpu]
        assert capacity["total_slots"] == slots and capacity["per_slot_context"] == 16384
        assert capacity["total_context"] == capacity["per_slot_context"] * capacity["total_slots"]
        assert capacity["impossible_candidate"] == "did_not_fit"
    assert status["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert status["waypoint_suite"]["tasks"] == 36
    assert status["waypoint_sample"] == {
        "tasks_run": 4, "succeeded": 4, "replayed": 4, "evidence": "cpu_scripted_control_only",
    }
    assert status["evidence"] == "existing_components_cpu_control_only" and status["live_results"] == "not_run"
    records = gated["_tmp"] / "records" / "t4" / "telltale"
    assert json.loads((records / "cpu-gate.json").read_text(encoding="utf-8")) == status


def test_the_real_contract_and_trace_gates_pass_on_cpu_and_are_recorded_without_secrets(gated):
    contract, trace = gated["TELLTALE_CONTRACT"], gated["TELLTALE_TRACE_GATE"]
    assert contract["passed"] and all(contract["checks"].values()) and len(contract["checks"]) == 11
    assert contract["details"]["baseline"]["day8_whetstone"]["reason_code"] == "not_run:missing_whetstone_artifact"
    assert contract["details"]["slo"]["loaded"] and contract["details"]["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert trace["passed"] and all(trace["checks"].values()) and len(trace["checks"]) == 12
    assert trace["details"]["tool_attempt_ms"] == {"get_order": [100.0, 100.0], "get_customer": [200.0, 200.0],
                                                   "list_payments": [50.0, 50.0]}
    assert trace["clock"] == "manual" and trace["evidence"] == contract["evidence"] == "cpu_control"
    assert trace["live_results"] == contract["live_results"] == "not_run"
    records = gated["_tmp"] / "records" / "t4" / "telltale"
    assert json.loads((records / "contract-gate.json").read_text(encoding="utf-8"))["passed"] is True
    assert json.loads((records / "trace-gate.json").read_text(encoding="utf-8"))["checks"] == trace["checks"]
    no_secrets(records)


def test_the_live_cells_follow_the_part_1_contract():
    capacity = notebook_source("telltale-capacity-probe")
    assert "reference_capacity" in capacity and "fit_waypoint_server" in capacity and "did_not_fit" in capacity
    assert "total_context = per_slot_context * total_slots" in capacity and "serving_identity" in capacity
    assert "id_slot=0" in capacity and "/slots" in capacity and "def stop_steadyhand_runtime" in capacity
    tokenizer = notebook_source("telltale-tokenizer-probe")
    assert "profile_identity(PRIMARY" in tokenizer and "run_parity" in tokenizer and "check_gguf_metadata" in tokenizer
    assert "unsupported:identity_mismatch" in tokenizer and "enable_thinking=False" in tokenizer
    smoke = notebook_source("telltale-trace-smoke")
    assert "generation_path='buffered_stream'" in smoke and "SteadyhandTracing" in smoke and "ToolsmithTracing" in smoke
    assert "network_refused" in smoke and "replay_traced_episode" in smoke and "semconv.content_capture_mode" in smoke
    assert "telltale_runtime.client(" in smoke and "SecurityConfig(store_task_policy())" in smoke
    assert "'not_a_result': ['accuracy', 'attribution', 'tracing_overhead', 'throughput', 'goodput']" in smoke
    assert "copy_verified" in smoke and "phase='trace_smoke'" in smoke and "evidence_class='live'" in smoke


# Fake-backed live wiring (no server, GPU, model, or network)

HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"


class FakeServer:
    max_parallel = 4
    instances: list = []

    def __init__(self, *, executable, model, api_key, log_path, port, context_size, gpu_layers, parallel, extra_args):
        self.base_url, self.context_size, self.parallel, self.model = f"http://127.0.0.1:{port}", context_size, parallel, model
        self.log_path, self.extra_args, self.stopped = Path(log_path), list(extra_args), False
        self.process = SimpleNamespace(pid=os.getpid())
        FakeServer.instances.append(self)

    def start(self):
        if self.parallel > FakeServer.max_parallel:
            raise RuntimeError("CUDA error: out of memory")
        self.log_path.write_text(f"llama_context: n_ctx = {self.context_size}\nn_ctx_slot = {self.context_size // self.parallel}\n")

    def wait_until_healthy(self, probe, timeout, poll_interval):
        return None

    def stop(self, timeout=30):
        self.stopped = True


class FakeModel:
    """The fake llama-server behind every httpx client: probes answer OK; agent prompts (the fake renderer's JSON) follow
    the smoke task's reference through native Qwen3 tool-call markup. It records the trace headers it saw."""

    def __init__(self, script):
        self.script = list(script)
        self.agent_calls = []
        self.trace_headers = []

    def handle(self, request):
        import httpx

        if request.url.path == "/slots":
            return httpx.Response(200, json=[{"id": 0}])
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        payload = json.loads(request.content or b"{}")
        timings = {"prompt_n": 100, "predicted_n": 20, "predicted_per_second": 40.0}
        prompt = payload.get("prompt", "")
        if '"messages"' not in prompt:
            return httpx.Response(200, json={"content": "OK", "stop": True, "timings": timings,
                                             "id_slot": payload.get("id_slot", 0)})
        self.trace_headers.append(sorted(name for name in request.headers if name in ("traceparent", "tracestate")))
        self.agent_calls.append({"id_slot": payload.get("id_slot"), "stream": payload.get("stream")})
        content = self.script.pop(0)
        terminal = {"content": content, "stop": True, "timings": timings, "tokens_evaluated": 100,
                    "tokens_predicted": 20, "id_slot": payload.get("id_slot") or 0}
        if not payload.get("stream"):
            return httpx.Response(200, json=terminal)
        body = (f"data: {json.dumps({'content': content, 'stop': False})}\n\n"
                f"data: {json.dumps({**terminal, 'content': ''})}\n\n")
        return httpx.Response(200, content=body.encode(), headers={"Content-Type": "text/event-stream"})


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
    def __init__(self):
        self.tokenizer = SimpleNamespace(chat_template="{% for m in messages %}{{ m.content }}{% endfor %}")

    def render(self, messages, tools=(), *, enable_thinking=None, add_generation_prompt=True):
        return json.dumps({"messages": messages, "tools": [tool.get("function", {}).get("name") for tool in tools or ()],
                           "enable_thinking": enable_thinking}, sort_keys=True, ensure_ascii=False)


class FakeBackground:
    def __init__(self):
        self.results, self.submitted = {}, []

    def submit(self, name, fn, *args, **kwargs):
        self.submitted.append(name)
        self.results[name] = fn(*args, **kwargs)

    def wait(self, name):
        return self.results[name]


def write_header(path):
    """A minimal GGUF header with Qwen3-8B's embedded architecture numbers."""
    entries = [("general.architecture", 8, "qwen3"), ("qwen3.block_count", 4, 36), ("qwen3.attention.head_count_kv", 4, 8),
               ("qwen3.attention.key_length", 4, 128), ("qwen3.context_length", 4, 40960),
               ("qwen3.embedding_length", 4, 4096)]
    out = bytearray(b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", 0, len(entries)))
    for key, kind, value in entries:
        out += struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", kind)
        out += struct.pack("<Q", len(value)) + value.encode() if kind == 8 else struct.pack("<I", value)
    path.write_bytes(bytes(out))
    return path


def fake_locks(model_path):
    """The real locks with only the GGUF hash (Telltale's pin) and embedded facts (Whetstone's) pointed at the fake file."""
    from telltale.locks import TelltaleLock, load_lock
    from whetstone.profiles import Lock
    from whetstone.profiles import load_lock as load_whetstone

    real = load_lock()
    document = copy.deepcopy(dict(real.document))
    pins = document["references"]["whetstone_lock"]["pins"]
    pins["/models/teacher_gguf/files/Qwen3-8B-Q4_K_M.gguf/sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
    whetstone = load_whetstone()
    wdoc = copy.deepcopy(dict(whetstone.document))
    wdoc["models"]["teacher_gguf"]["embedded"] = {"context_length": 40960}
    return TelltaleLock(document, real.file_sha256), Lock(wdoc, whetstone.file_sha256)


def smoke_script():
    from waypoint.tasks import load_suite

    task = load_suite().by_id()["wp_fan_largest_note_01"]
    script = ["".join("<tool_call>" + json.dumps({"name": call["name"], "arguments": call["arguments"]}) + "</tool_call>"
                      for call in step) for step in task.reference_steps]
    return script + ["The note was added to the largest order."]


@pytest.fixture
def live(tmp_path, monkeypatch):
    """A live namespace with a fake llama-server lifecycle, fake tokenizers, a fake model behind every HTTP client, and
    the real TelltaleRuntime, Steadyhand/Toolsmith/Bulkhead stack, span recorder, replay, manifests, and Drive mirror."""
    import httpx

    import tidemark.tokenizer
    import toolsmith.backends
    import toolsmith.provision
    import whetstone.profiles
    from telltale.runtime import TelltaleRuntime
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware
    from toolsmith.protocols import QWEN3_PROFILE

    FakeServer.instances = []
    FakeServer.max_parallel = 1  # the fitted shape costs a slot (at the same per-slot context) on the first start
    model = FakeModel(smoke_script())
    transport = httpx.MockTransport(model.handle)
    real_client = httpx.Client

    class Routed(real_client):
        def __init__(self, *args, **kwargs):
            if kwargs.get("transport") is None:
                kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", Routed)
    monkeypatch.setattr(toolsmith.backends, "LlamaCppServer", FakeServer)
    monkeypatch.setattr(toolsmith.provision, "server_environment", lambda build: {"LD_LIBRARY_PATH": "/fake/lib"})
    monkeypatch.setattr(toolsmith.provision, "free_port", lambda host, port: 8099)
    monkeypatch.setattr(tidemark.tokenizer, "HFTokenizer", FakeTokenizer)
    monkeypatch.setattr(tidemark.tokenizer, "ServerTokenizer", FakeTokenizer)
    gguf = write_header(tmp_path / "Qwen3-8B-Q4_K_M.gguf")
    telltale_lock, whetstone_lock = fake_locks(gguf)
    monkeypatch.setattr(whetstone.profiles, "load_lock", lambda path=None: whetstone_lock)
    hardware = Hardware("Tesla T4", "75", 15360, 2, 12982, 80000)
    envelope = HardwareEnvelope.from_hardware(hardware, vram_free=14900, ram_free=11500,
                                              llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: envelope))
    original = TelltaleRuntime.__dict__["from_capacity"].__func__
    monkeypatch.setattr(TelltaleRuntime, "from_capacity", classmethod(
        lambda cls, plan, **kwargs: original(cls, plan, cpu_executor=lambda: ThreadPoolExecutor(2),
                                             **{**kwargs, "disk_path": str(tmp_path)})))

    def fake_run(args, **kwargs):
        if "--help" in args:
            return SimpleNamespace(stdout=HELP, returncode=0)
        return SimpleNamespace(stdout="Tesla T4, 15360, 9000, 40\n", returncode=0)

    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TELLTALE_LOCAL", str(tmp_path / "local"))
    monkeypatch.setenv("TELLTALE_SERVER_LOG", str(tmp_path / "server.log"))
    drive = tmp_path / "drive"
    runtime_files = {
        "server_bin": "/fake/llama-server", "build": tmp_path / "build", "model": gguf, "profile_name": "qwen3",
        "model_size": 5027783488, "llama_cpp_ref": "b5401", "profile": QWEN3_PROFILE, "renderer": FakeRenderer(),
        "model_repo": "Qwen/Qwen3-8B-GGUF", "model_file": "Qwen3-8B-Q4_K_M.gguf",
        "model_revision": "7c41481f57cb95916b40956ab2f0b139b296d974",
    }
    namespace = {
        "os": os, "Path": Path, "json": json, "time": time, "shutil": shutil,
        "subprocess": SimpleNamespace(run=fake_run), "HARDWARE": hardware, "BACKGROUND": FakeBackground(),
        "RUNTIME_STAMP": lambda: {"runtime": {"gpu": "Tesla T4"}}, "HF_TOKEN": FAKE_HF, "LOCAL_KEY": FAKE_LOCAL,
        "DRIVE_ROOT": drive, "DRIVE_RECORDS": drive / "records" / "t4", "PROJECT_DIR": ROOT,
        "STEADYHAND_PROVISIONING": {"profile_name": "qwen3"}, "STEADYHAND_RUNTIME": runtime_files,
        "_model": model, "_tmp": tmp_path,
    }
    run_cell("telltale-settings", namespace)
    namespace["TELLTALE_LOCK"] = telltale_lock
    return namespace


def test_the_live_cells_run_end_to_end_on_cpu_fakes_and_a_rerun_restores_from_drive(live):
    records = live["TELLTALE_RECORDS"]
    run_cell("telltale-capacity-probe", live)
    plan = live["TELLTALE_PLAN"]
    assert plan.per_slot_context == 16384 and plan.total_slots == 1  # one slot shed on the fake OOM, context unchanged
    assert live["TELLTALE_SERVING"]["total_context"] == plan.per_slot_context * plan.total_slots
    assert all(server.stopped for server in FakeServer.instances)  # one server at a time
    capacity = [json.loads(path.read_text()) for path in (records / "capacity").glob("wide-*.json")]
    assert len(capacity) == 1 and capacity[0]["evidence"] == "live_capacity_probe"
    assert capacity[0]["estimate"]["total_context_rule"] == "total_context = per_slot_context * total_slots"
    assert capacity[0]["capabilities"]["slots_endpoint"] is True and capacity[0]["capabilities"]["id_slot"] is True

    run_cell("telltale-tokenizer-probe", live)
    check = live["TELLTALE_MODEL_CHECK"]
    assert all(item["matches"] for item in check["pins"].values()) and check["parity"]["passed"] is True
    assert json.loads((records / "parity" / "tt1-trace-t4-wide.json").read_text())["profile"] == "qwen3-8b-q4km"

    run_cell("telltale-trace-smoke", live)
    smoke = live["TELLTALE_SMOKE"]
    assert smoke["passed"] and all(smoke["checks"].values()), smoke["checks"]
    assert smoke["episode_status"] == "done" and smoke["evidence"] == "live" and smoke["smoke_only"] is True
    assert smoke["not_a_result"] == ["accuracy", "attribution", "tracing_overhead", "throughput", "goodput"]
    model = live["_model"]
    assert len(model.agent_calls) == 3 and all(call["stream"] for call in model.agent_calls)  # buffered_stream path
    assert all(call["id_slot"] is not None for call in model.agent_calls)  # every call held a slot lease
    assert model.trace_headers == [["traceparent"]] * 3
    run_dir = live["TELLTALE_LOCAL"] / "tt1-trace-t4-wide"
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["phase"] == "trace_smoke" and manifest["evidence_class"] == "live"
    assert manifest["telemetry"]["content"]["effective"] == "NO_CONTENT" and manifest["slo"]["approved"] is False
    assert manifest["baseline"]["day8_whetstone"]["reason_code"] == "not_run:missing_whetstone_artifact"
    mirrored = records / "runs" / "tt1-trace-t4-wide"
    assert (mirrored / "spans.jsonl").read_bytes() == (run_dir / "spans.jsonl").read_bytes()
    assert json.loads((records / "trace-smoke.json").read_text())["passed"] is True
    no_secrets(records)
    no_secrets(run_dir)

    # A rerun re-verifies the completed episode without a model call; a lost local run is restored from Drive.
    run_cell("telltale-trace-smoke", live)
    assert len(model.agent_calls) == 3 and live["TELLTALE_SMOKE"]["passed"]
    shutil.rmtree(run_dir)
    run_cell("telltale-trace-smoke", live)
    assert len(model.agent_calls) == 3 and live["TELLTALE_SMOKE"]["passed"]


def test_an_impossible_capacity_is_recorded_did_not_fit_and_starts_no_server(live, monkeypatch):
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities

    empty = HardwareEnvelope.from_hardware(live["HARDWARE"], vram_free=0, ram_free=11500,
                                           llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: empty))
    with pytest.raises(RuntimeError, match="did_not_fit"):
        run_cell("telltale-capacity-probe", live)
    record = json.loads((live["TELLTALE_RECORDS"] / "capacity" / "wide-did-not-fit.json").read_text())
    assert record["estimate"]["status"] == "did_not_fit" and record["estimate"]["per_slot_context"] == 16384
    assert not FakeServer.instances and live["TELLTALE_PLAN"] is None


def test_a_different_gguf_stops_at_the_tokenizer_probe_and_the_smoke_refuses_to_start(live):
    from telltale.locks import TelltaleLock

    run_cell("telltale-capacity-probe", live)
    document = copy.deepcopy(dict(live["TELLTALE_LOCK"].document))
    document["references"]["whetstone_lock"]["pins"]["/models/teacher_gguf/files/Qwen3-8B-Q4_K_M.gguf/sha256"] = "0" * 64
    live["TELLTALE_LOCK"] = TelltaleLock(document, live["TELLTALE_LOCK"].file_sha256)
    with pytest.raises(RuntimeError, match="unsupported:identity_mismatch"):
        run_cell("telltale-tokenizer-probe", live)
    assert live["TELLTALE_MODEL_CHECK"]["pins"]["sha256"]["matches"] is False
    with pytest.raises(RuntimeError, match="capacity and tokenizer probes first"):
        run_cell("telltale-trace-smoke", live)
    assert not live["_model"].agent_calls


def test_exactly_five_linked_plan_parts_have_the_required_delivery_sections_and_valid_markdown():
    plan_dir = ROOT / "Telltale"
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
    assert "This is part 1 of 5" in first and all(path.name in first for path in plans)
    assert "| Part | File | Deliverable |" in first
    assert "`Telltale/Handoff.md` is the canonical session handoff" in first and "not a sixth plan part" in first


def test_readme_and_handoff_describe_the_implemented_boundary_and_next_part():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "notebooks/09_telltale.ipynb" in readme and "Telltale/" in readme
    assert "tests/test_notebook_09.py" in readme and "src/telltale/" in readme
    assert "Part 1 is implemented on CPU" in readme and "Telltale/Handoff.md" in readme
    assert "telltale-contract-gate" in readme and "telltale-trace-gate" in readme and "telltale-cpu-gate" in readme
    handoff = (ROOT / "Telltale" / "Handoff.md").read_text(encoding="utf-8")
    assert "c2b2dcec663421123f4cabd6755a3e8c35ac9274" in handoff
    assert PLAN_NAMES[-1] in handoff and re.search(r"No live GPU (run|measurement)", handoff)
    assert re.search(r"\*\*(Current status:\*\* `)?(pushed_acceptance_pending|planning_only_uncommitted)", handoff)
    assert handoff.endswith("\n") and not handoff.endswith("\n\n")
    assert all(line.rstrip() == line for line in handoff.splitlines())


def test_part_two_gates(gated):
    for key in ("TELLTALE_ANALYZER_GATE", "TELLTALE_BACKEND_GATE"):
        assert gated[key]["passed"] and gated[key]["evidence"] == "cpu_control"


def test_fitted_reference_with_backend_cells_and_stop(live, monkeypatch):
    import telltale.eval.live as integration

    class Session:
        def __init__(self, root, port):
            self.stopped = False

        def start(self):
            return {"synthetic_spans": 1}

        def capabilities(self, envelope, shape, key):
            return {"fp8": {"status": "unsupported:kernel"}, "awq": {"status": "did_not_fit"}}

        def retain_logs(self, destination, secrets):
            assert self.stopped

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(integration, "Session", Session)
    for name in CELL_IDS[CELL_IDS.index("telltale-capacity-probe"):CELL_IDS.index("telltale-analyzer-smoke")]:
        run_cell(name, live)
    assert live["TELLTALE_M0"]["reason_code"] == "not_run:slo_not_approved"
    assert live["TELLTALE_BRINGUP"]["vllm"]["awq"]["status"] == "did_not_fit"
    assert live["TELLTALE_MANIFEST"]["serving_observability"]["synthetic_spans"] == 1
    if os.getenv("TELLTALE_OBSERVABILITY_PYTHON"):
        session = live["TELLTALE_SESSION"]
        session.python = os.environ["TELLTALE_OBSERVABILITY_PYTHON"]
        session.collect = lambda records: dict(windows=[], problems=["missing_metric_window"])
        run_cell("telltale-analyzer-smoke", live)
        assert live["TELLTALE_ANALYSIS"]["status"] == "incomplete"
        output = live["TELLTALE_LOCAL"] / (live["TELLTALE_RUN_ID"] + "-analysis")
        output.rename(output.with_name("prior"))
        session.collect = lambda records: pytest.fail("resume repeated export")
        run_cell("telltale-analyzer-smoke", live)
        assert (output / "traces.parquet").stat().st_size > 0
    run_cell("telltale-service-stop", live)
    assert live["TELLTALE_SESSION"].stopped
    no_secrets(live["TELLTALE_RECORDS"])


def test_part_three_guard_gates(gated):
    gate, data = gated["TELLTALE_GUARD_GATE"], gated["TELLTALE_GUARD_DATA_GATE"]
    assert gate["passed"] and all(gate["checks"].values()) and len(gate["checks"]) == 16
    assert data["passed"] and all(data["checks"].values()) and len(data["checks"]) == 8
    for item in (gate, data):
        assert item["evidence"] == "cpu_control" and item["live_results"] == "not_run"
    records = gated["_tmp"] / "records" / "t4" / "telltale"
    assert json.loads((records / "guard-gate.json").read_text(encoding="utf-8")) == gate
    assert json.loads((records / "guard-data-gate.json").read_text(encoding="utf-8")) == data
    no_secrets(records)


def test_the_guard_live_cells_record_missing_inputs_as_not_run_and_never_score(live, monkeypatch):
    monkeypatch.setenv("TELLTALE_GUARD_PROVISION", "0")
    for name in GUARD_LIVE_CELLS:
        run_cell(name, live)
    guard = live["TELLTALE_GUARD"]
    assert guard["status"] == "incomplete" and guard["environment"]["status"] == "not_run:guard_environment_not_provisioned"
    assert {key: item["status"] for key, item in guard["models"].items()} == {
        "deberta-v3-base-prompt-injection-v2": "not_run:missing_guard_model", "qwen3guard-gen-0.6b": "not_run:missing_guard_model"}
    assert {key: item["status"] for key, item in guard["datasets"].items()} == {
        "deepset-prompt-injections": "not_run:missing_dataset", "jbb-behaviors": "not_run:missing_dataset",
        "wildguardmix": "unsupported:gated_dataset_access", "xstest": "unsupported:gated_dataset_access"}
    assert guard["hosted_moderation"] is False and guard["llm_guard_imported"] is False
    assert live["TELLTALE_GUARD_FIT"]["status"] == "not_run:missing_guard_model"
    for name in ("TELLTALE_GUARD_EVAL", "TELLTALE_AGENTDOJO_GUARD", "TELLTALE_GUARD_OVERHEAD"):
        assert live[name]["status"] == "not_run:guard_not_provisioned"
    assert live["TELLTALE_GUARD_RUN_ID"] == "tt3-guards-t4-wide"
    records = live["TELLTALE_RECORDS"] / "tt3-guards-t4-wide"
    assert sorted(path.name for path in records.iterdir()) == ["eval.json", "fit.json", "overhead.json", "provision.json"]
    written = [*records.iterdir(), live["TELLTALE_RECORDS"] / "tt3-agentdojo-t4-wide" / "pairs.json"]
    assert all(json.loads(path.read_text(encoding="utf-8"))["targets_asserted"] is False for path in written)
    assert not live["_model"].agent_calls
    no_secrets(live["TELLTALE_RECORDS"])
    sources = "\n".join(notebook_source(name) for name in GUARD_LIVE_CELLS)
    for text in ("TELLTALE_MODEL_ROOT", "TELLTALE_GUARD_PYTHON", "TELLTALE_EVAL_CACHE", "unsupported:gated_dataset_access",
                 "VllmAdmission", "did_not_fit", "target", "policy_taint", "calibration rows only"):
        assert text in sources, text


def test_the_guard_eval_agentdojo_and_overhead_cells_drive_a_fake_ready_gateway(live, monkeypatch, tmp_path):
    import telltale.eval.guard_live as guard_live
    import telltale.guards.driver as driver_module
    from telltale.eval.guard_gate import KeywordScorer, fake_gateway
    from telltale.eval.guards import calibrate, freeze, load_declaration

    monkeypatch.setenv("TELLTALE_GUARD_PROVISION", "0")
    run_cell("telltale-guard-provision", live)
    live["TELLTALE_GUARD"] = {**live["TELLTALE_GUARD"], "status": "ready",
                              "environment": {"status": "verified", "python": "/fake/python"},
                              "models": {key: {"status": "verified", "directory": str(tmp_path / key)}
                                         for key in guard_live.GUARD_KEYS}}
    live["TELLTALE_GUARD_QWEN"] = SimpleNamespace(client=object())

    class Driver:
        def __init__(self, *args, **kwargs):
            self.closed = False

        def pi_scorer(self):
            return KeywordScorer()

        def close(self):
            self.closed = True

    gateway = fake_gateway(tmp_path / "verdicts.jsonl")
    calls = []

    def fake_evaluate(gateway_arg, provisioned, *, cache, records_dir, benign_tool_rows, pi_scorer):
        declaration = load_declaration()
        rows = [{"id": "deepset/train/0", "score": 0.9, "positive": True}, {"id": "deepset/train/1", "score": 0.1, "positive": False}]
        tool = [rows[0], {"id": "benign-tool/ep/call", "score": 0.2, "positive": False}]
        freeze([calibrate(declaration, "pi-input-v1", rows), calibrate(declaration, "pi-tool-v1", tool)],
               Path(records_dir) / "thresholds-frozen.json")
        calls.append(gateway_arg)
        return {"version": 1, "status": "measured", "thresholds_sha256": "fixture", "direct_prompt_injection": {},
                "targets_asserted": False}

    monkeypatch.setattr(driver_module, "GuardDriver", Driver)
    monkeypatch.setattr(guard_live, "evaluate", fake_evaluate)
    monkeypatch.setattr(guard_live, "build_gateway", lambda *args, **kwargs: (gateway, kwargs["driver"]))
    run_cell("telltale-guard-eval", live)
    assert live["TELLTALE_GUARD_EVAL"]["status"] == "measured" and calls == [None, gateway]
    assert live["TELLTALE_GUARD_GATEWAY"] is gateway
    run_cell("telltale-agentdojo-guard-eval", live)
    from bulkhead.eval.agentdojo import installed_pin

    if installed_pin() is None:
        assert live["TELLTALE_AGENTDOJO_GUARD"]["status"] == "not_run:agentdojo_missing"
    run_cell("telltale-guard-overhead-smoke", live)
    overhead = live["TELLTALE_GUARD_OVERHEAD"]
    assert overhead["status"] == "measured" and set(overhead["arms"]) == {"off", "prompt_injection", "qwen3guard", "pii", "all"}
    assert set(overhead["added"]) == {"prompt_injection", "qwen3guard", "pii", "all"} and overhead["targets_asserted"] is False
    assert all(arm["n"] == 3 for arm in overhead["arms"].values())  # three model requests: three step boundaries
    assert live["TELLTALE_GUARD_DRIVER"].closed
    gateway.close()
    no_secrets(live["TELLTALE_RECORDS"])


def test_load_controls_and_disabled_phases(gated, monkeypatch):
    monkeypatch.delenv("TELLTALE_LOAD", raising=False)
    for name in LOAD_GATES:
        record = gated[name.upper().replace("-", "_")]
        assert record["passed"] and record["live_results"] == "not_run"
    for name in LOAD_PHASES:
        run_cell(name, gated)
        assert gated[name.upper().replace("-", "_")]["status"] == "not_run:load_disabled"


def test_load_smoke_with_real_claim_and_fake_llama(live, monkeypatch):
    from telltale.eval.load import ReferenceLoad
    run_cell("telltale-capacity-probe", live)
    run_cell("telltale-tokenizer-probe", live)
    live["telltale_m0_id"] = "tt2-m0-t4-wide"
    monkeypatch.setenv("TELLTALE_LOAD", "1")
    monkeypatch.delenv("TELLTALE_TRAFFIC", raising=False)
    monkeypatch.setattr(ReferenceLoad, "tasks", ("wp_fan_largest_note_01",))
    run_cell("telltale-load-smoke", live)
    result = live["TELLTALE_LOAD_SMOKE"]
    assert result["status"] == "ineligible:missing_rendered_prompt"
    assert result["agent"]["claims"] == 1
    from telltale.tuning import REFERENCE, TelltaleFrozen, confirm_frozen
    from telltale.slo import load_slo
    load = ReferenceLoad(live, load_slo())
    selected = dict(settings=REFERENCE, units=[result["agent"]], score={"eligible": True})
    frozen = load.freeze(dict(selected="test", candidates={"test": selected}), {"medium": 1})
    saved = json.loads(json.dumps(frozen.as_dict()))
    restored = TelltaleFrozen.from_dict(saved)
    assert restored.require(load.plan, saved["identity"])["compatible"]
    with pytest.raises(ValueError, match="fresh_session"):
        confirm_frozen(restored, load.plan, saved["identity"], None)
    with pytest.raises(ValueError, match="sampling"):
        restored.require(load.plan, dict(saved["identity"], sampling=0))
    assert not restored.require(load.plan, dict(saved["identity"], sampling=0), force=True)["compatible"]
    row = result["agent"]["rows"][0]
    assert row["correct"] and row["replay_clean"] and row["summary"]["steps_ms"]
    run_cell("telltale-load-smoke", live)
    no_secrets(live["TELLTALE_RECORDS"])


def test_part_five_gates_and_the_pending_power_plan(gated):
    gate = gated["TELLTALE_EVAL_GATE"]
    assert gate["passed"] and all(gate["checks"].values()) and len(gate["checks"]) == 22
    assert gate["evidence"] == "cpu_control" and gate["live_results"] == "not_run"
    records = gated["_tmp"] / "records" / "t4" / "telltale"
    assert json.loads((records / "eval-gate.json").read_text(encoding="utf-8")) == gate
    assert gated["TELLTALE_NATIVE_GATE"]["status"] == "not_run:native_disabled"
    plan = gated["TELLTALE_POWER_PLAN"]
    assert plan["status"] == "pending:approval" and plan["power_plan"]["hypothetical"]
    assert "not_run:final_gate_not_approved" in plan["approval"]["reasons"]
    assert "not_run:slo_not_approved" in plan["approval"]["reasons"]
    assert json.loads((records / "tt5-power-plan.json").read_text(encoding="utf-8")) == plan
    no_secrets(records)


def test_the_part_five_cells_follow_the_plan_order_and_wording():
    order = CELL_IDS
    assert order.index("telltale-overhead-gate") + 1 == order.index("telltale-eval-gate")
    assert order.index("telltale-eval-gate") + 1 == order.index("telltale-native-gate")
    assert order.index("telltale-power-plan") < order.index("telltale-live-notes")
    assert order[order.index("telltale-overhead-study") + 1:order.index("cleanup") + 1] == [
        *FINAL_PHASES, "telltale-service-stop", "steadyhand-server-stop", "cleanup"]
    power = notebook_source("telltale-power-plan")
    assert "approval.approved_sha256" in power and "approval.power_plan_sha256" in power and "yourself" in power
    assert "never an observed difference" in power
    assert "TELLTALE_NATIVE=1" in notebook_source("telltale-native-gate")
    assert "only from retained live records" in notebook_source("telltale-report")
    notes = notebook_source("telltale-live-notes")
    assert all(f"`{name}`" in notes for name in ("telltale-final-confirm", "telltale-final-gate", "telltale-report"))
    assert "never weakens core coverage" in notes


def test_the_final_cells_record_not_run_without_load_native_or_live_evidence(gated, monkeypatch):
    monkeypatch.delenv("TELLTALE_LOAD", raising=False)
    monkeypatch.delenv("TELLTALE_NATIVE", raising=False)
    gated.setdefault("TELLTALE_AFFINITY", "pinned")
    for name in FINAL_PHASES:
        run_cell(name, gated)
    assert gated["TELLTALE_FINAL_CONFIRM"]["status"] == "not_run:load_disabled"
    assert gated["TELLTALE_FINAL"]["status"] == "not_run:load_disabled"
    assert gated["TELLTALE_NATIVE_PROBE"]["status"] == "not_run:native_disabled"
    assert gated["TELLTALE_NATIVE_OVERHEAD"]["status"] == "not_run:native_disabled"
    report = gated["TELLTALE_REPORT"]
    assert report["status"] == "not_run:no_live_evidence" and "missing_or_invalid:capacity" in report["live"]["reasons"]
    assert not list((gated["_tmp"] / "records" / "t4" / "telltale").glob("tt5-report-*"))
    monkeypatch.setenv("TELLTALE_LOAD", "1")
    gated["TELLTALE_AUTOTUNE"] = {"status": "ok", "frozen": {"sha256": "f" * 64},
                                  "confirmation": {"status": "pending:fresh_session"}}
    run_cell("telltale-final-confirm", gated)
    assert gated["TELLTALE_FINAL_CONFIRM"]["status"] == "not_run:confirmation_pending_fresh_session"
    run_cell("telltale-final-gate", gated)
    assert gated["TELLTALE_FINAL"]["status"] == "not_run:confirmation_pending"


def test_the_final_gate_runs_both_arms_on_fakes_and_restores_from_drive(tmp_path, monkeypatch):
    """Fake-backed wiring only: control runs stand in for live agents; no value here is a measurement."""
    import telltale.eval.load as load_module
    import telltale.slo as slo_module
    import telltale.tuning as tuning_module
    import waypoint.runtime as waypoint_runtime
    from plumbline.suite import load_suite
    from telltale.eval.final_gate import FinalGateDeclaration, power_plan
    from telltale.eval.gate_runner import FIXTURES, control_run, control_slo

    fixture = json.loads((FIXTURES / "hand.json").read_text(encoding="utf-8"))
    document = copy.deepcopy(dict(FinalGateDeclaration.load().document))
    document["population"].update(tasks=fixture["tasks"], seeds=[101, 104])
    document["power"]["iterations"] = 50
    document["timing"]["bootstrap"]["iterations"] = 200
    draft = FinalGateDeclaration(document)
    document["approval"].update(approved_sha256=draft.sha256, power_plan_sha256=power_plan(draft)["sha256"])
    declaration = FinalGateDeclaration(document)
    slo = control_slo()
    calls = []
    plan = SimpleNamespace(affinity="pinned", per_slot_context=16384, total_slots=2, total_context=32768,
                           kv_cache="f16", batch_size=2048, ubatch_size=512, llama_threads=4, episode_workers=2,
                           prefetch_depth=1, server_args=lambda help_text: ["--parallel", "2"])

    class FakeLoad:
        def __init__(self, ns, slo_config):
            self.suite, self.plan, self.session = load_suite(), plan, ns["TELLTALE_LOAD_SESSION"]
            self.identity = {"workload": "fake"}
            self.model = {"llama_cpp": "b5401", "tokenizer_repo": "Qwen/Qwen3-8B", "tokenizer_revision": "r"}

        def paths(self, phase):
            assert phase == "final"
            return tmp_path / "local" / "tt5-final-t4-wide", tmp_path / "drive" / "tt5-final-t4-wide"

        def run(self, phase, label, rate, seed, *, mode, trials, guard, tasks, evidence):
            calls.append(label)
            local, _ = self.paths(phase)
            arm = label.split("-")[0]
            walls = {(task, trial): fixture["baseline_wall_s"][i][trial] * (0.5 if arm == "candidate" else 1)
                     for i, task in enumerate(tasks) for trial in range(trials)}
            control_run(local / "experiments" / label, self.suite, run_id=f"fake-{label}", task_ids=tasks,
                        seeds=[seed + t for t in range(trials)], walls=walls, model_tag="same")
            (local / "units").mkdir(parents=True, exist_ok=True)
            (local / "units" / f"{label}.json").write_text(json.dumps({"label": label}))
            return {"status": "ok", "complete": True, "resumed": False, "evidence_class": "live",
                    "wall_s": fixture["phase_wall_s"][arm], "resources": {"workers": 2}, "utilization": None}

    class FakeFrozen:
        def __init__(self, record):
            self.serialized = json.dumps(record["identity"])

        @classmethod
        def from_dict(cls, record):
            return cls(record)

        def require(self, plan_, identity, *, force=False):
            return {"compatible": True}

    reference = dict(tuning_module.REFERENCE)
    identity = {"candidate": {**reference, "guards": "all"}, "guard": "all", "loads": {"medium": 1.0},
                "engine": "llama.cpp", "model": {"profile": "qwen3-8b-q4km"}, "artifact": "sha", "cache_policy": "pinned",
                "threshold": "off", "slo": slo.identity(), "tracing": "head", "sampling": 1, "analyzer": 1}
    monkeypatch.setattr(FinalGateDeclaration, "load", classmethod(lambda cls, path=None: declaration))
    monkeypatch.setattr(slo_module, "load_slo", lambda path=None: slo)
    monkeypatch.setattr(load_module, "ReferenceLoad", FakeLoad)
    monkeypatch.setattr(tuning_module, "TelltaleFrozen", FakeFrozen)
    monkeypatch.setattr(waypoint_runtime, "scheduler_record", lambda plan_: {"policy": plan_.affinity})
    monkeypatch.setenv("TELLTALE_LOAD", "1")
    monkeypatch.delenv("TELLTALE_BFCL_SUMMARY", raising=False)
    ns = {"os": os, "json": json, "DRIVE_RECORDS": tmp_path / "t4", "TELLTALE_SHAPE": "wide",
          "TELLTALE_AFFINITY": "pinned", "TELLTALE_LOCAL": tmp_path / "local", "TELLTALE_RECORDS": tmp_path / "drive",
          "TELLTALE_LOAD_SESSION": "fresh", "TELLTALE_HELP": "", "LOCAL_KEY": FAKE_LOCAL, "HF_TOKEN": FAKE_HF,
          "TELLTALE_ENVELOPE": SimpleNamespace(gpu_name="Tesla T4", compute_cap="7.5"),
          "TELLTALE_AUTOTUNE": {"status": "ok", "frozen": {"sha256": "f" * 64, "identity": identity},
                                "confirmation": {"status": "confirmed", "session": "fresh",
                                                 "telltale_sha256": "f" * 64}}}
    run_cell("telltale-final-confirm", ns)
    assert ns["TELLTALE_FINAL_CONFIRM"]["status"] == "ok"
    run_cell("telltale-final-gate", ns)
    final = ns["TELLTALE_FINAL"]
    assert final["status"] == "ok" and len(calls) == 4 and final["compatibility"]["differing"] == ["candidate", "guard"]
    assert [unit["order"] for unit in final["units"]] == [unit["order"] for unit in declaration.units()]
    assert final["correctness"]["status"] == "accepted" and final["timing"]["decision"] == "improved"
    assert final["verdict"]["status"] == "accepted" and final["bfcl"]["status"] == "not_run:no_bfcl_record"
    assert all(unit["records"] for unit in final["units"])
    local = tmp_path / "local" / "tt5-final-t4-wide" / "final.json"
    drive = tmp_path / "drive" / "tt5-final-t4-wide" / "final.json"
    assert local.read_bytes() == drive.read_bytes()
    local.unlink()
    run_cell("telltale-final-gate", ns)
    assert len(calls) == 4 and ns["TELLTALE_FINAL"] == final and local.read_bytes() == drive.read_bytes()
    run_cell("telltale-report", ns)
    assert ns["TELLTALE_REPORT"]["status"] == "not_run:no_live_evidence"
    assert {"missing_or_invalid:capacity", "missing_or_invalid:parity", "missing_or_invalid:m0"} <= set(
        ns["TELLTALE_REPORT"]["live"]["reasons"])
    no_secrets(tmp_path)


def test_a_final_unit_wraps_a_real_claim_with_the_evidence_hook(live):
    """A real Plumbline claim against the fake llama-server through the final phase path (plumbing, not a score)."""
    from plumbline.eval.metrics import load_run
    from telltale.eval.load import ReferenceLoad
    from telltale.eval.metrics import EVIDENCE, SPANS, SUMMARY, TelltaleEvidenceHook, episode_rows
    from telltale.slo import load_slo

    run_cell("telltale-capacity-probe", live)
    run_cell("telltale-tokenizer-probe", live)
    live["telltale_m0_id"] = "tt2-m0-t4-wide"
    load = ReferenceLoad(live, load_slo())
    local, drive = load.paths("final")
    assert local.name == drive.name == "tt5-final-t4-wide"
    result = load.run("final", "candidate-medium-1", 1, 1, trials=1, tasks=("wp_fan_largest_note_01",),
                      evidence=lambda inner: TelltaleEvidenceHook(inner, required=(SUMMARY, SPANS),
                                                                  secrets=(FAKE_LOCAL, FAKE_HF)))
    assert result["status"] == "ok" and result["complete"] and not result["resumed"]
    run = load_run(local / "experiments" / "candidate-medium-1")
    assert run.run_id.startswith("tt5-") and any(link.path.endswith(EVIDENCE) for link in run.records[0].links)
    rows = episode_rows(run, load.suite, load="medium")
    assert rows[0]["success"] is True and rows[0]["timing_exclusion"] is None and rows[0]["trace_id"]
    assert rows[0]["task_wall_s"] > 0 and rows[0]["samples"]["step_s"] and rows[0]["load"] == "medium"
    assert (local / "units" / "candidate-medium-1.json").is_file()
    assert (drive / "units" / "candidate-medium-1.json").is_file()
    no_secrets(live["TELLTALE_RECORDS"])
    no_secrets(local)
