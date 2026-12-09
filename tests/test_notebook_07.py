"""Structure, canonical cells, honesty, plan documents, the real CPU and kernel gates, and fake-backed live-cell wiring
(capacity, tokenizer, unscored kernel smoke with a Drive restore, bounded autotune with a confirmed reuse, and the part 5
public-environment, scored matrix, ledger, budget, MAST, MARBLE, router, heterogeneous, and report cells) of the
Switchboard notebook."""

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "07_switchboard.ipynb"
TOOLSMITH_NOTEBOOK = ROOT / "notebooks" / "01_toolsmith.ipynb"
STEADYHAND_NOTEBOOK = ROOT / "notebooks" / "02_steadyhand.ipynb"
SHARED_SETUP_CELLS = ("environment", "drive-and-secrets", "install-project", "hardware")
SHARED_RUNTIME_CELLS = ("steadyhand-runtime", "steadyhand-server-stop", "cleanup")
LIVE_CELLS = ("switchboard-capacity-probe", "switchboard-tokenizer-probe", "switchboard-kernel-smoke",
              "switchboard-supervision-smoke", "switchboard-orchestrator-smoke", "switchboard-ledger-smoke",
              "switchboard-topology-smoke", "switchboard-topology-report", "switchboard-public-environment",
              "switchboard-autotune")
SCORED_CELLS = ("switchboard-matrix", "switchboard-ledger-matrix", "switchboard-budget-curve", "switchboard-mast",
                "switchboard-marble", "switchboard-router", "switchboard-heterogeneous-probe", "switchboard-report")
PART_2_GATES = ("switchboard-supervision-gate", "switchboard-brief-gate", "switchboard-replay-gate")
PART_3_GATES = ("switchboard-orchestrator-gate", "switchboard-ledger-gate")
PART_4_GATES = ("switchboard-topology-gate", "switchboard-suite-gate")
PART_5_GATES = ("switchboard-eval-gate", "switchboard-public-gate", "switchboard-router-gate", "switchboard-power-plan")
CELL_IDS = [
    "introduction",
    "environment",
    "drive-and-secrets",
    "install-project",
    "hardware",
    "switchboard-plan",
    "switchboard-runtime-notes",
    "switchboard-settings",
    "steadyhand-runtime",
    "switchboard-cpu-gate",
    "switchboard-kernel-gate",
    *PART_2_GATES,
    *PART_3_GATES,
    *PART_4_GATES,
    *PART_5_GATES,
    "switchboard-live-notes",
    *LIVE_CELLS,
    *SCORED_CELLS,
    "steadyhand-server-stop",
    "cleanup",
]
PLAN_NAMES = [
    "01-actor-kernel-and-runtime.md",
    "02-supervision-briefs-and-security.md",
    "03-orchestrator-artifacts-ledger-verifier.md",
    "04-five-topologies-and-task-suite.md",
    "05-matrix-mast-marble-router-and-report.md",
]
FAKE_HF = "hf_" + "N" * 30
FAKE_LOCAL = "local-" + "m" * 26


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
        "05_waypoint.ipynb", "06_plumbline.ipynb",
    ))
    assert "Parts 1–5 of 5 run on CPU." in intro and "Part 5 is pending" not in intro
    assert "held-out rule router" in intro and "record-only report" in intro
    assert "src/switchboard/" in intro and "least-privilege Steadyhand workers" in intro
    assert "No live GPU run" in intro and "no live metrics are claimed" in intro and "never model scores" in intro
    assert "Plumbline/Handoff.md" in intro and "Switchboard/Handoff.md" in intro
    assert "tests/test_notebook_07.py" in intro and "byte for byte" in intro

    plan = notebook_source("switchboard-plan")
    assert all(f"{part}." in plan for part in range(1, 6)) and all(name in plan for name in PLAN_NAMES)
    assert plan.count("**Implemented on CPU; live T4/L4 review pending.**") == 5
    assert plan.count("**Pending implementation; live T4/L4 benchmarks unrun.**") == 0
    assert plan.index("**Implemented on CPU") < plan.index("2. **Supervision")
    assert "implementation commit" in plan and "separate pre-GPU Handoff commit" in plan
    assert "before the user's separate GPU run" in plan and "pushed_acceptance_pending" in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "Planning documents alone do not trigger" in plan
    assert "user reviews GPU results and fixes independently" in plan
    assert "never blocks the next numbered implementation part" in plan and "Unrelated dirty files" in plan

    notes = notebook_source("switchboard-live-notes")
    assert all(f"`{cell_id}`" in notes for cell_id in (*LIVE_CELLS, *SCORED_CELLS))
    assert "fresh T4 and L4" in notes and "did_not_fit" in notes and "unsupported" in notes
    assert "total_context = per_slot_context * total_slots" in notes and "never context" in notes
    assert "unscored control-plane evidence" in notes and "never accuracy or throughput" in notes
    assert "40-task × five-topology × K=4" in notes and "planned, not completed runs" in notes
    assert "30 user-reviewed failed-trace labels" in notes and "unsupported:docker_sudo_required" in notes
    assert "Ordinary replay" in notes and "network" in notes and "persistent-memory writes" in notes
    assert "No live GPU run" in notes and "no live metrics are claimed" in notes


def test_the_runtime_notes_require_detected_capacity_and_useful_frozen_execution():
    notes = notebook_source("switchboard-runtime-notes")
    assert "toolsmith.hardware" in notes and "Qwen3-8B Q4_K_M" in notes
    assert "T4 two slots" in notes and "L4 four slots" in notes and "32K" in notes
    assert "total_context = per_slot_context * total_slots" in notes
    assert "did_not_fit" in notes and "separate explicit profiles" in notes
    assert "unscored autotune" in notes and "correct replay-clean tasks per minute" in notes
    assert "pinned" in notes and "work_conserving" in notes and "artificial work" in notes
    assert "shared bounded CPU process pools" in notes and "RAM-bounded" in notes
    assert "CPU-resident batched embeddings" in notes and "never block a model-ready worker" in notes
    assert "95%" in notes and "85%" in notes and "model-ready" in notes and "CPU-ready" in notes
    assert "whole-phase wall time" in notes and "lead, worker" in notes and "verifier" in notes


def test_no_secret_values_unimplemented_imports_or_destructive_commands_in_the_source():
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
        for module in modules:
            if module == "switchboard" or module.startswith("switchboard."):
                assert importlib.util.find_spec(module) is not None, (item["id"], module)  # no later-part import
        if item["id"] in ("switchboard-cpu-gate",):
            assert not any(module.startswith("switchboard") for module in modules)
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
    for name in ("SWITCHBOARD_PHASE", "SWITCHBOARD_RUN_ID", "SWITCHBOARD_AFFINITY", "SWITCHBOARD_TRIALS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SWITCHBOARD_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "records" / "t4"}
    run_cell("switchboard-settings", namespace)
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide"
    assert namespace["SWITCHBOARD_PHASE"] == "qwen3/wide" and namespace["SWITCHBOARD_SHAPE"] == "wide"
    assert namespace["SWITCHBOARD_AFFINITY"] == "pinned" and namespace["SWITCHBOARD_TRIALS"] == 4
    assert namespace["SWITCHBOARD_RUN_ID"] == "sb1-kernel-t4-wide"
    assert namespace["SWITCHBOARD_RECORDS"] == tmp_path / "records" / "t4" / "switchboard"
    assert namespace["SWITCHBOARD_RECORDS"].is_dir() and namespace["SWITCHBOARD_LOCAL"].is_dir()
    monkeypatch.setenv("SWITCHBOARD_PHASE", "qwen3/tall")
    monkeypatch.setenv("SWITCHBOARD_AFFINITY", "work_conserving")
    tall = run_cell("switchboard-settings", dict(namespace))
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/tall" and tall["SWITCHBOARD_RUN_ID"] == "sb1-kernel-t4-tall-wc"
    monkeypatch.setenv("SWITCHBOARD_AFFINITY", "both")
    with pytest.raises(ValueError, match="never mixed"):
        run_cell("switchboard-settings", dict(namespace))
    monkeypatch.setenv("SWITCHBOARD_PHASE", "qwen35/wide")
    with pytest.raises(ValueError, match="separate explicit profiles"):
        run_cell("switchboard-settings", dict(namespace))


@pytest.fixture(scope="module")
def gated(tmp_path_factory):
    """Run the settings, the real existing-component CPU gate, and the real kernel gate once (heap tracing off here;
    the kernel tests cover traced runs)."""
    tmp = tmp_path_factory.mktemp("switchboard-gate")
    names = ("SWITCHBOARD_LOCAL", "SWITCHBOARD_PHASE", "SWITCHBOARD_RUN_ID", "SWITCHBOARD_AFFINITY", "SWITCHBOARD_TRIALS",
             "SWITCHBOARD_TRACE_HEAP", "SWITCHBOARD_APPROVED_SCOPE", "SWITCHBOARD_APPROVED_BY")
    saved = {name: os.environ.get(name) for name in names}
    os.environ["SWITCHBOARD_LOCAL"] = str(tmp / "local")
    for name in names[1:]:
        os.environ.pop(name, None)
    os.environ["SWITCHBOARD_TRACE_HEAP"] = "0"
    namespace = {"PROJECT_DIR": ROOT, "DRIVE_RECORDS": tmp / "records" / "t4", "os": os, "Path": Path, "json": json}
    try:
        for cell_id in ("switchboard-settings", "switchboard-cpu-gate", "switchboard-kernel-gate", *PART_2_GATES,
                        *PART_3_GATES, *PART_4_GATES, *PART_5_GATES):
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
    status = gated["SWITCHBOARD_STATUS"]
    assert status["passed"] is True and status["implementation_present"] is True
    assert status["implementation_status"] == "part_1_actor_kernel_implemented_cpu"
    assert status["existing_suite"]["tasks"] == 60 and status["golden_replays"] == 3
    assert status["existing_scripted_baseline"] == {"tasks_run": 2, "replayed": 2, "evidence": "cpu_scripted_control_only"}
    assert status["existing_tool_grammar"]["tool"] == "get_order"
    assert status["existing_narrowing"] == {"narrower": True, "widening_rejected": True}
    assert status["existing_plumbline"] == {"suite_version": "plumbline_core_v1", "tasks": 36, "pass_hat_2_hand_check": 0.5}
    for gpu, slots in (("t4", 2), ("l4", 4)):
        capacity = status["synthetic_capacity_checks"][gpu]
        assert capacity["total_slots"] == slots and capacity["per_slot_context"] == 16384
        assert capacity["total_context"] == capacity["per_slot_context"] * capacity["total_slots"]
        assert capacity["impossible_candidate"] == "did_not_fit"
    assert status["capacity_evidence"] == "fake_envelopes_not_live_hardware"
    assert status["waypoint_sample"] == {"tasks_run": 4, "succeeded": 4, "replayed": 4, "evidence": "cpu_scripted_control_only"}
    assert status["evidence"] == "existing_components_cpu_control_only" and status["live_results"] == "not_run"
    saved = json.loads((gated["_tmp"] / "records" / "t4" / "switchboard" / "cpu-gate.json").read_text(encoding="utf-8"))
    assert saved == status


def test_the_real_kernel_gate_proves_the_part_1_milestones_with_bounded_evidence(gated):
    gate = gated["SWITCHBOARD_KERNEL_GATE"]
    assert gate["passed"] and all(gate["checks"].values()) and gate["model_results"] is None
    flow = gate["flow"]
    assert flow["agents"] == 50 and flow["counts"]["accepted"] == 10_000 == flow["counts"]["unique_deliveries"]
    assert flow["counts"]["duplicate_deliveries"] == 0 and flow["kernel"]["handled"] == 10_000
    assert flow["counts"]["deduplicated"] > 0 and flow["counts"]["block_events"] > 0
    assert flow["kernel"]["max_queue_messages"] <= flow["bounds"]["max_messages"]
    assert flow["memory"]["tracemalloc_peak_mib"] is None and flow["memory"]["rss_max_mib_after"] > 0
    cycle = gate["cycle"]
    assert cycle["outcome"] == "deadlock" and cycle["witness"]["agents"] == ["agent_a", "agent_b", "agent_c"]
    assert cycle["wall_s"] < cycle["deadline_s"]
    for name in ("flow", "cycle"):
        replay = gate["replay"][name]
        assert replay["ok"] and replay["effects"] == {"writes": 0, "network": 0, "processes": 0}
        assert replay["semantic_sha256"] == replay["recorded_semantic_sha256"] == gate[name]["semantic_sha256"]
        assert gate["mirror"][name]["durable"]
    assert gate["resume"]["passed"] and gate["resume"]["checks"]["semantically_identical"]
    assert gate["evidence"] == "cpu_scripted_control_plane"
    records = gated["_tmp"] / "records" / "t4" / "switchboard"
    assert json.loads((records / "kernel-gate.json").read_text()) == json.loads(json.dumps(gate, default=str))
    assert (records / "kernel-gate" / Path(gate["records"]).name / "flow" / "team.jsonl").is_file()


def test_the_live_cells_follow_the_part_1_contract():
    ids = [item["id"] for item in load()["cells"]]
    start = ids.index("switchboard-live-notes") + 1
    assert ids[start:start + len(LIVE_CELLS)] == list(LIVE_CELLS)
    assert ids.index("switchboard-kernel-gate") == ids.index("switchboard-cpu-gate") + 1
    start = ids.index("switchboard-kernel-gate") + 1
    expected_gates = PART_2_GATES + PART_3_GATES + PART_4_GATES + PART_5_GATES
    assert ids[start:start + len(expected_gates)] == list(expected_gates)
    start = ids.index("switchboard-autotune") + 1
    assert ids[start:start + len(SCORED_CELLS)] == list(SCORED_CELLS)
    assert ids.index("switchboard-public-environment") < ids.index("switchboard-autotune") < ids.index("switchboard-matrix")
    assert ids[-2:] == ["steadyhand-server-stop", "cleanup"] and "switchboard-live-status" not in ids
    assert ids[-3] == "switchboard-report"
    capacity = notebook_source("switchboard-capacity-probe")
    assert "def stop_steadyhand_runtime():" in capacity and "global SWITCHBOARD_ACTIVE" in capacity
    assert "team_capacity(" in capacity and "fit_waypoint_server(" in capacity and "capacity_summary(" in capacity
    assert "plan_capacity" in capacity and "fit_capacity" in capacity and "did_not_fit" in capacity
    assert "HardwareEnvelope.detect(" in capacity and "PRESETS" not in capacity and "8192" not in capacity
    tokenizer = notebook_source("switchboard-tokenizer-probe")
    assert "run_parity(" in tokenizer and "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785" in tokenizer
    assert "7c41481f57cb95916b40956ab2f0b139b296d974" in tokenizer and "5027783488" in tokenizer
    smoke = notebook_source("switchboard-kernel-smoke")
    assert "run_smoke_teams(" in smoke and "SwitchboardRuntime.from_capacity(" in smoke and "SteadyhandClient(" in smoke
    assert "'unscored_live_plumbing'" in smoke and "'accuracy': None" in smoke and "evidence_class='live_unscored'" in smoke
    assert "secrets=(HF_TOKEN, LOCAL_KEY)" in smoke and "drive_root=" in smoke and "mirror_team_run(" in smoke
    autotune = notebook_source("switchboard-autotune")
    assert "run_switchboard_autotune(" in autotune and "tune_control_slot(" in autotune
    assert "freeze_switchboard(" in autotune and "confirm_frozen(" in autotune and "reusable(" in autotune
    assert "def switchboard_restart(plan):" in autotune and "global SWITCHBOARD_ACTIVE" in autotune and "Unscored" in autotune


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
    def __init__(self, *args, **kwargs):
        self.closed = False
        self.supervised_calls = []

    def complete(self, prompt, **options):
        if "grammar" in options and "timeout" in options:
            import re
            from steadyhand.store import load_fixture
            from steadyhand.tools import get_order
            from switchboard.eval.conflicts import tasks

            self.supervised_calls.append(options)
            if ("ord_200" in prompt or "Evidence from completed plan steps" in prompt
                    or "Lead role. Return a concise plan" in prompt):
                from switchboard.eval.topology_gate import ScriptedTopologyBackend

                return ScriptedTopologyBackend().complete(prompt, **options)
            content = '{"answer":"ok"}'
            match = re.search(r"Look up order (ord_\d+) using get_order.*?(order\d\d).*?order (\w+) field", prompt)
            conflict = re.search(r"Conflict case (\w+) worker ([01])\.", prompt)
            if "Lead role." in prompt:
                content = '{"order":"forward"}'
            elif "JSON verdict" in prompt:
                content = '{"verdict":"pass"}'
            elif match:
                order, identifier, field = match.groups()
                if '"role": "tool"' in prompt:
                    content = json.dumps({"input": identifier, "value": get_order(load_fixture(), order)[field]})
                else:
                    content = '<tool_call>' + json.dumps({"name": "get_order", "arguments": {"order_id": order}}) + '</tool_call>'
            elif conflict:
                case, worker = conflict.groups()
                task = next(task for task in tasks() if task["id"] == case)
                value = task["a"][1] if worker == "0" or "convention" in prompt else task["b"][1]
                content = json.dumps({"value": json.dumps(value, separators=(",", ":"))})
            return {"content": content, "tokens_predicted": 3, "timings": {"cache_n": 0}}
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
    """A live namespace with a fake llama-server lifecycle and fake tokenizers; the model is the scripted smoke client
    behind the real SwitchboardRuntime, LiveModelPort, kernel, journal, and replay."""
    import httpx

    import steadyhand
    import steadyhand.client
    import tidemark.tokenizer
    import toolsmith.backends
    import toolsmith.provision
    from switchboard.eval.kernel_gate import ScriptedSmokeClient
    from switchboard.runtime import SwitchboardRuntime
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware
    from toolsmith.protocols import QWEN3_PROFILE

    FakeServer.instances = []
    FakeServer.max_parallel = 1  # the fitted shape costs a slot (at the same per-slot context) on the first start
    clients = []
    real_steadyhand_client = steadyhand.client.SteadyhandClient

    def fake_client(service, **options):
        if service is not None:
            return real_steadyhand_client(service, **options)
        client = ScriptedSmokeClient()
        clients.append(client)
        return client

    monkeypatch.setattr(toolsmith.backends, "LlamaCppServer", FakeServer)
    monkeypatch.setattr(toolsmith.backends, "LlamaCppClient", FakeLlamaClient)
    monkeypatch.setattr(httpx, "Client", FakeHttp)
    monkeypatch.setattr(toolsmith.provision, "server_environment", lambda build: {"LD_LIBRARY_PATH": "/fake/lib"})
    monkeypatch.setattr(toolsmith.provision, "free_port", lambda host, port: 8099)
    monkeypatch.setattr(steadyhand, "build_llama_client", lambda settings, connections, timeout: FakeLlamaClient())
    monkeypatch.setattr(steadyhand, "LiveSettings", SimpleNamespace(from_env=lambda api_key: None))
    monkeypatch.setattr(steadyhand.client, "SteadyhandClient", fake_client)
    monkeypatch.setattr(steadyhand.client, "worker_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(tidemark.tokenizer, "HFTokenizer", FakeTokenizer)
    monkeypatch.setattr(tidemark.tokenizer, "ServerTokenizer", FakeTokenizer)
    hardware = Hardware("Tesla T4", "75", 15360, 2, 12982, 80000)
    envelope = HardwareEnvelope.from_hardware(hardware, vram_free=14900, ram_free=11500,
                                              llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: envelope))
    original = SwitchboardRuntime.__dict__["from_capacity"].__func__
    monkeypatch.setattr(SwitchboardRuntime, "from_capacity", classmethod(
        lambda cls, plan, **kwargs: original(cls, plan, cpu_executor=lambda: ThreadPoolExecutor(2), **kwargs)))

    def fake_run(args, **kwargs):
        if "--help" in args:
            return SimpleNamespace(stdout=HELP, returncode=0)
        return SimpleNamespace(stdout="Tesla T4, 15360, 9000, 40\n", returncode=0)

    model = tmp_path / "Qwen3-8B-Q4_K_M.gguf"
    model.write_bytes(b"GGUF" + b"\0" * 64)
    for name, value in {"SWITCHBOARD_LOCAL": tmp_path / "local", "SWITCHBOARD_SERVER_LOG": tmp_path / "server.log",
                        "SWITCHBOARD_EXPECTED_GGUF_SHA256": hashlib.sha256(model.read_bytes()).hexdigest()}.items():
        monkeypatch.setenv(name, str(value))
    for name in ("SWITCHBOARD_PHASE", "SWITCHBOARD_RUN_ID", "SWITCHBOARD_AFFINITY", "SWITCHBOARD_TRIALS",
                 "SWITCHBOARD_MAX_TOKENS", "SWITCHBOARD_SMOKE_TEAMS", "SWITCHBOARD_AUTOTUNE_TEAMS",
                 "SWITCHBOARD_AUTOTUNE_CANDIDATES", "SWITCHBOARD_APPROVED_SCOPE", "SWITCHBOARD_APPROVED_BY",
                 "SWITCHBOARD_MARBLE_EGRESS", "SWITCHBOARD_MARBLE_SHIMS", "SWITCHBOARD_HETEROGENEOUS",
                 "SWITCHBOARD_MAST_LABELS", "SWITCHBOARD_BWRAP"):
        monkeypatch.delenv(name, raising=False)
    import bulkhead.probe

    monkeypatch.setenv("SWITCHBOARD_PUBLIC_PROVISION", "0")  # never fetch or build in tests
    monkeypatch.setenv("SWITCHBOARD_EVAL_CACHE", str(tmp_path / "eval-cache"))
    monkeypatch.setattr(bulkhead.probe, "resolve_bwrap", lambda explicit: None)  # no real host probe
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
    }
    run_cell("switchboard-settings", namespace)
    return namespace


def no_secrets(root):
    for path in Path(root).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert FAKE_HF.encode() not in data and FAKE_LOCAL.encode() not in data, path


def test_the_live_cells_run_end_to_end_on_cpu_fakes_and_a_rerun_restores_from_drive(live):
    records = live["SWITCHBOARD_RECORDS"]
    run_cell("switchboard-capacity-probe", live)
    plan = live["SWITCHBOARD_PLAN"]
    assert plan.per_slot_context == 16384 and plan.agent_slots == 1  # one slot shed for OOM, never context
    assert plan.total_context == plan.per_slot_context * plan.total_slots
    assert [server.parallel for server in FakeServer.instances[:2]] == [2, 1]
    capacity = json.loads(next((records / "capacity").glob("wide-*.json")).read_text())
    assert capacity["serving"]["total_context"] == 16384 and capacity["capabilities"]["slots_endpoint"] is True
    assert [attempt["result"] for attempt in capacity["fit_attempts"]] == ["shrink", "ok"]

    run_cell("switchboard-tokenizer-probe", live)
    assert live["SWITCHBOARD_PARITY"].passed and all(pin["matches"] for pin in live["switchboard_pins"].values())

    run_cell("switchboard-kernel-smoke", live)
    smoke = live["SWITCHBOARD_KERNEL_SMOKE"]
    assert smoke["passed"] and smoke["evidence"] == "unscored_live_plumbing" and smoke["accuracy"] is None
    assert smoke["roles_leased"] == {"lead": 2, "verifier": 2, "worker": 4}
    assert smoke["model_calls_by_purpose"] == {"agent": 6, "judge": 2}
    assert all(team["replay_ok"] and team["previous_state"] == "empty" for team in smoke["teams"])
    assert all(options.get("id_slot") == 0 for client in live["_clients"] for options in client.options)
    assert smoke["serving"]["total_context"] == smoke["serving"]["per_slot_context"] * smoke["serving"]["total_slots"]
    assert all(smoke["mirror_durable"].values())
    assert json.loads((records / "kernel-smoke" / f"{smoke['run_id']}.json").read_text()) == json.loads(
        json.dumps(smoke, default=str))
    no_secrets(live["SWITCHBOARD_LOCAL"])
    no_secrets(records)

    # A fresh runtime with an empty SSD: teams come back from Drive and replay; no model call is made again.
    calls = sum(len(client.options) for client in live["_clients"])
    shutil.rmtree(live["SWITCHBOARD_LOCAL"] / "kernel-smoke")
    run_cell("switchboard-kernel-smoke", live)
    rerun = live["SWITCHBOARD_KERNEL_SMOKE"]
    assert rerun["passed"] and all(team["previous_state"] == "finished" and team["restored_from_drive"]
                                   and team["model_calls"] == 0 for team in rerun["teams"])
    assert sum(len(client.options) for client in live["_clients"]) == calls

    live["stop_steadyhand_runtime"]()
    assert live["SWITCHBOARD_ACTIVE"] == {} and FakeServer.instances[-1].stopped


def test_the_autotune_freezes_a_shape_and_reuses_it_only_after_confirmation(live, monkeypatch):
    for name, value in {"SWITCHBOARD_AUTOTUNE_TEAMS": "1", "SWITCHBOARD_AUTOTUNE_CANDIDATES": "2"}.items():
        monkeypatch.setenv(name, value)
    records = live["SWITCHBOARD_RECORDS"]
    for cell_id in LIVE_CELLS:
        run_cell(cell_id, live)
    smoke = live["SWITCHBOARD_ORCHESTRATOR_SMOKE"]
    assert smoke["correct"] and smoke["mirror_durable"] and len(smoke["merge"]["merged"]) == 12
    assert smoke["occupancy"]["peak_simultaneous_worker_generations"] == 1
    assert live["SWITCHBOARD_LEDGER_SMOKE"]["counts"]["on"]["prevented"]["count"] == 5
    topology = live["SWITCHBOARD_TOPOLOGY_SMOKE"]
    assert topology["correct"] and topology["scored"] is False and len(topology["units"]) == 5
    assert {row["topology"] for row in topology["units"]} == {"sas", "sas_roles", "orchestrator", "pipeline", "ensemble"}
    assert "Independent T4 and L4 acceptance is pending" in live["switchboard_control_report"]
    model_calls = len(live["SWITCHBOARD_ACTIVE"]["client"].supervised_calls)
    shutil.rmtree(live["switchboard_topology_local"])
    run_cell("switchboard-topology-smoke", live)
    assert live["SWITCHBOARD_TOPOLOGY_SMOKE"]["correct"]
    assert len(live["SWITCHBOARD_ACTIVE"]["client"].supervised_calls) == model_calls
    autotune, frozen = live["SWITCHBOARD_AUTOTUNE"], live["SWITCHBOARD_FROZEN"]
    assert autotune["scored"] is False and autotune["resumed"] is False and 1 <= len(autotune["candidates"]) <= 2
    assert autotune["candidates"][0]["eligible"] and autotune["candidates"][0]["correct"] == 1
    assert autotune["control_slot"] == "shared" and len(autotune["control_slot_candidates"]) == 1  # one slot: shared only
    assert autotune["serving"]["total_context"] == autotune["serving"]["per_slot_context"] * autotune["serving"]["total_slots"]
    saved = json.loads((records / "autotune" / "wide-pinned-frozen.json").read_text())
    assert saved["sha256"] == frozen.sha256 and live["SWITCHBOARD_ACTIVE"]["plan"].sha256() == frozen.plan_sha256
    run_cell("switchboard-autotune", live)
    assert live["SWITCHBOARD_AUTOTUNE"]["resumed"] is True and live["SWITCHBOARD_AUTOTUNE"]["confirmation"]["confirmed"]
    assert live["SWITCHBOARD_FROZEN"].sha256 == frozen.sha256
    no_secrets(records)


def test_an_impossible_capacity_is_recorded_did_not_fit_and_stops(live, monkeypatch):
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    tiny = HardwareEnvelope.from_hardware(Hardware("Tesla T4", "75", 15360, 2, 12982, 80000), vram_free=0,
                                          ram_free=11500, llama=LlamaCapabilities.from_help(HELP, build="b5401"))
    monkeypatch.setattr(HardwareEnvelope, "detect", classmethod(lambda cls, **kwargs: tiny))
    with pytest.raises(RuntimeError, match="did_not_fit"):
        run_cell("switchboard-capacity-probe", live)
    record = json.loads((live["SWITCHBOARD_RECORDS"] / "capacity" / "wide-did-not-fit.json").read_text())
    assert record["gate"]["reason"] == "did_not_fit" and not FakeServer.instances


def test_a_different_gguf_stops_at_the_tokenizer_probe(live, monkeypatch):
    run_cell("switchboard-capacity-probe", live)
    monkeypatch.setenv("SWITCHBOARD_EXPECTED_GGUF_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="not the inspected Qwen3-8B Q4_K_M"):
        run_cell("switchboard-tokenizer-probe", live)
    live["stop_steadyhand_runtime"]()


def test_exactly_five_linked_plan_parts_have_the_required_delivery_sections():
    plan_dir = ROOT / "Switchboard"
    plans = sorted(plan_dir.glob("[0-9][0-9]-*.md"))
    assert [path.name for path in plans] == PLAN_NAMES
    required = (
        "**Track and source:**", "**Milestone / effort:**", "**Package / component:**", "**Depends on:**",
        "**Concrete outputs:**", "## Outcome and scope", "## What already exists", "## What this part adds",
        "## Ordered implementation tasks", "## Tests", "## Required live verification (user-run only)",
        "## Acceptance criteria", "## Pitfalls and explicit non-goals", "## Phase delivery and pre-GPU Handoff",
        "total_context = per_slot_context * total_slots", "pushed_acceptance_pending", "git ls-remote",
        "git push origin main", "planning-only", "post-GPU Handoff", "Ordinary replay",
    )
    for index, path in enumerate(plans, start=1):
        text = path.read_text(encoding="utf-8")
        assert text.startswith(f"# Part {index} ")
        assert all(section in text for section in required), path.name
        assert "notebook cells owned" in text.lower(), path.name
        assert "https://agent-track-day-7-of-10-nov-13-2026-6juz.pages.grok.bot/" in text
        assert text.count("```") % 2 == 0, path.name
        assert text.endswith("\n") and not text.endswith("\n\n")
        assert all(line.rstrip() == line for line in text.splitlines()), path.name
        if index > 1:
            assert f"]({PLAN_NAMES[index - 2]})" in text
    first = plans[0].read_text(encoding="utf-8")
    assert all(path.name in first for path in plans)
    assert "`Switchboard/Handoff.md` will be operational state" in first and "not a sixth plan part" in first
    handoff = plan_dir / "Handoff.md"
    if handoff.exists():  # created by the part 1 delivery, after the implementation commit
        text = handoff.read_text(encoding="utf-8")
        assert "pushed_acceptance_pending" in text and "02-supervision-briefs-and-security.md" in text
        assert "No live" in text or "no live" in text


def test_readme_and_handoffs_describe_the_implemented_boundary():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "notebooks/07_switchboard.ipynb" in readme and "Switchboard/" in readme
    assert "tests/test_notebook_07.py" in readme and "part 1" in readme.lower()
    assert "src/switchboard/" in readme and "pending" in readme
    handoff = (ROOT / "Plumbline" / "Handoff.md").read_text(encoding="utf-8")
    assert "8ef6c649887b1307db47a3f1f1e5778eea7f3ed7" in handoff
    assert "63b6b39b33d6ca1831e22bd0daee4670d6259037" in handoff
    assert "Switchboard/01-actor-kernel-and-runtime.md" in handoff


def test_part_2_cpu_cells_verify_briefs_unknown_effects_and_replay(gated):
    assert gated["SWITCHBOARD_SUPERVISION_GATE"]["checks"]["unknown_tool_effect"]
    assert gated["SWITCHBOARD_BRIEF_GATE"]["checks"]["widening"]
    assert all(gated["SWITCHBOARD_REPLAY_GATE"]["identical"])


def test_supervision_smoke_cancels_claimed_child_and_replays_from_drive(live):
    run_cell("switchboard-capacity-probe", live)
    run_cell("switchboard-tokenizer-probe", live)
    run_cell("switchboard-kernel-smoke", live)
    run_cell("switchboard-supervision-smoke", live)
    smoke = live["SWITCHBOARD_SUPERVISION_SMOKE"]
    assert smoke["passed"] and smoke["cancel_acknowledged"] and smoke["outcome"] == "cancelled"
    assert smoke["claims"] == smoke["slots_busy"] == 0
    assert smoke["replay"]["complete"] and not any(smoke["replay"]["effects"].values())
    client = live["SWITCHBOARD_ACTIVE"]["client"]
    assert len(client.supervised_calls) == 1 and client.supervised_calls[0]["id_slot"] == 0
    shutil.rmtree(live["SWITCHBOARD_LOCAL"] / "supervision-smoke")
    run_cell("switchboard-supervision-smoke", live)
    assert live["SWITCHBOARD_SUPERVISION_SMOKE"]["previous_state"] == "finished"
    assert len(client.supervised_calls) == 1
    no_secrets(live["SWITCHBOARD_RECORDS"])
    live["stop_steadyhand_runtime"]()


def test_part_3_cpu_cells_run_the_real_orchestrator_and_ledger_controls(gated):
    assert gated["SWITCHBOARD_ORCHESTRATOR_GATE"]["passed"]
    assert gated["SWITCHBOARD_LEDGER_GATE"]["counts"]["off"]["missed"]["count"] == 5
    assert gated["SWITCHBOARD_LEDGER_GATE"]["counts"]["on"]["prevented"]["count"] == 5


def test_part_4_cells_validate_source_controls_and_equal_caps(gated):
    assert gated["SWITCHBOARD_TOPOLOGY_GATE"]["passed"]
    assert len(gated["SWITCHBOARD_SUITE_GATE"]["main_ids"]) == 40
    assert len(gated["SWITCHBOARD_SUITE_GATE"]["conflict_ids"]) == 5


def test_part_5_cpu_cells_run_the_matrix_public_router_gates_and_a_hypothetical_power_plan(gated):
    for name in ("SWITCHBOARD_EVAL_GATE", "SWITCHBOARD_PUBLIC_GATE", "SWITCHBOARD_ROUTER_GATE"):
        assert gated[name]["passed"] and all(gated[name]["checks"].values()), name
        assert "not_a" in gated[name]["evidence"]
    assert gated["SWITCHBOARD_EVAL_GATE"]["planned"] == {"main": 800, "ledger": 40}
    plan = gated["SWITCHBOARD_POWER_PLAN"]
    assert plan["hypothetical"] is True and plan["status"] == "planned" and plan["approved_scope"] is None
    records = gated["_tmp"] / "records" / "t4" / "switchboard"
    for name in ("eval-gate.json", "public-gate.json", "router-gate.json", "power-plan.json"):
        assert (records / name).is_file()
    from switchboard.eval.live import final_live_evidence

    assert final_live_evidence(records)["live"] is False  # CPU gate records never count as live evidence


def test_part_5_live_cells_run_on_fakes_with_unsupported_public_paths_resume_and_report(live, monkeypatch, tmp_path):
    for name, value in {"SWITCHBOARD_AUTOTUNE_TEAMS": "1", "SWITCHBOARD_AUTOTUNE_CANDIDATES": "1",
                        "SWITCHBOARD_APPROVED_SCOPE": "wp_sb_parallel_orders:1", "SWITCHBOARD_APPROVED_BY": "test-reviewer",
                        "SWITCHBOARD_LEDGER_TRIALS": "1", "SWITCHBOARD_BUDGET_TASKS": "wp_sb_parallel_orders",
                        "SWITCHBOARD_BUDGET_CAPS": "65536"}.items():
        monkeypatch.setenv(name, value)
    records = live["SWITCHBOARD_RECORDS"]
    run_cell("switchboard-power-plan", live)
    assert live["SWITCHBOARD_POWER_PLAN"]["status"] == "approved"
    assert live["SWITCHBOARD_POWER_PLAN"]["approved_scope"]["label"] == "declared_subset"
    for cell_id in LIVE_CELLS:
        run_cell(cell_id, live)
    environment = live["SWITCHBOARD_PUBLIC_ENVIRONMENT"]
    assert environment["scenarios"]["database"]["reason"] == "unsupported:docker_sudo_required"
    assert all(item["status"] == "unsupported" for item in environment["scenarios"].values())
    assert environment["mast"]["status"] == "unsupported" and environment["sandbox"] is None
    for cell_id in SCORED_CELLS[:-1]:
        run_cell(cell_id, live)
    matrix = live["SWITCHBOARD_MATRIX"]
    assert matrix["status"] == "complete" and matrix["scope"] == "declared_subset" and matrix["committed"] == 5
    assert matrix["planned_units"] == 5 and matrix["evidence_class"] == "live" and matrix["resumed"] is False
    assert live["SWITCHBOARD_LEDGER_MATRIX"]["run_units"] == 10
    assert list(live["SWITCHBOARD_BUDGET_CURVE"]["segments"]) == ["65536"]
    assert live["SWITCHBOARD_MAST"]["status"] == "not_run"
    assert json.loads((records / "mast" / "sb5-mast-t4" / "selection.json").read_text())["count"] == 0
    marble = live["SWITCHBOARD_MARBLE"]
    assert marble["database"]["reason"] == "unsupported:docker_sudo_required"
    assert all(item["status"] == "unsupported" and item["scope"]["official"] is False for item in marble.values())
    assert live["SWITCHBOARD_ROUTER"]["status"] == "not_run"
    assert live["SWITCHBOARD_HETEROGENEOUS"]["status"] == "not_run" and live["SWITCHBOARD_HETEROGENEOUS"]["primary"] is False
    from switchboard.eval.live import phase_coverage

    coverage = phase_coverage(records)
    assert coverage["matrix"]["status"] == "complete" and coverage["router"]["status"] == "not_run"
    # A fresh local root restores the matrix from Drive and replays every sealed unit without a model call.
    calls = len(live["SWITCHBOARD_ACTIVE"]["client"].supervised_calls)
    shutil.rmtree(live["SWITCHBOARD_MATRIX_LOCAL"])
    run_cell("switchboard-matrix", live)
    assert live["SWITCHBOARD_MATRIX"]["resumed"] is True and live["SWITCHBOARD_MATRIX"]["committed"] == 5
    assert live["SWITCHBOARD_MATRIX"]["throughput"]["correct_per_minute"] is None
    assert len(live["SWITCHBOARD_ACTIVE"]["client"].supervised_calls) == calls
    # The fakes write capacity, parity, and a complete live-labelled matrix, so the report path runs end to end here.
    live["PROJECT_DIR"] = tmp_path / "project"
    run_cell("switchboard-report", live)
    paths = live["SWITCHBOARD_REPORT"]["paths"]
    from switchboard.eval.report import REPORT_FILES

    assert sorted(paths) == sorted(REPORT_FILES) and all(path.is_file() for path in paths.values())
    text = paths["RESULTS.md"].read_text(encoding="utf-8")
    assert "## 10. Limitations" in text and "never results" in text
    assert paths["success_by_topology.svg"].read_text().startswith("<svg")
    assert (records / "final-report" / "sb5-report-t4-wide" / "RESULTS.md").is_file()
    no_secrets(records)
    no_secrets(live["SWITCHBOARD_LOCAL"])
