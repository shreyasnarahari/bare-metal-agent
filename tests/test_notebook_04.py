"""Structure, shared cells, the CPU gates, and the live cells of the Tidemark notebook (parts 1-8)."""

import ast
import json
import os
from pathlib import Path

ROOT = Path(__file__).parent.parent
NOTEBOOK_PATH = ROOT / "notebooks" / "04_tidemark.ipynb"
TOOLSMITH_NOTEBOOK = ROOT / "notebooks" / "01_toolsmith.ipynb"
STEADYHAND_NOTEBOOK = ROOT / "notebooks" / "02_steadyhand.ipynb"
SHARED_SETUP_CELLS = ("environment", "drive-and-secrets", "install-project", "hardware")
LIVE_CELLS = (
    "tidemark-capacity-probe", "tidemark-tokenizer-probe", "tidemark-utilization-smoke",
    "tidemark-baseline", "tidemark-baseline-report", "tidemark-prefix-smoke", "tidemark-observation-benchmark",
    "tidemark-compaction-smoke", "tidemark-memory-smoke", "tidemark-session-smoke", "tidemark-slot-smoke",
    "tidemark-ablations", "tidemark-longmemeval", "tidemark-context-rot",
)
PART8_CELLS = ("tidemark-live-gate", "tidemark-cache-probe", "tidemark-autotune", "tidemark-smoke", "tidemark-report")


def load(path=NOTEBOOK_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def notebook_source(cell_id, path=NOTEBOOK_PATH):
    return "".join(next(cell for cell in load(path)["cells"] if cell["id"] == cell_id)["source"])


def test_the_cells_are_valid_ordered_and_have_no_outputs():
    notebook = load()
    ids = [cell["id"] for cell in notebook["cells"]]

    assert ids == [
        "introduction",
        "environment",
        "drive-and-secrets",
        "install-project",
        "hardware",
        "tidemark-plan",
        "tidemark-cpu-gate",
        "tidemark-prefix-gate",
        "tidemark-observation-gate",
        "tidemark-compaction-gate",
        "tidemark-memory-gate",
        "tidemark-security-gate",
        "tidemark-session-gate",
        "tidemark-eval-gate",
        "tidemark-live-gate",
        "tidemark-runtime-notes",
        "tidemark-settings",
        "steadyhand-runtime",
        "tidemark-capacity-probe",
        "tidemark-tokenizer-probe",
        "tidemark-cache-probe",
        *LIVE_CELLS[2:11],
        "tidemark-live-notes",
        "tidemark-autotune",
        "tidemark-smoke",
        *LIVE_CELLS[11:],
        "tidemark-report",
        "steadyhand-server-stop",
        "cleanup",
    ]
    assert notebook["metadata"]["accelerator"] == "GPU"
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            assert source.startswith("# "), cell["id"]
            ast.parse(source, filename=f"{NOTEBOOK_PATH}:{cell['id']}")


def test_setup_cells_match_toolsmith_and_runtime_and_cleanup_match_steadyhand():
    for cell_id in SHARED_SETUP_CELLS:
        assert notebook_source(cell_id) == notebook_source(cell_id, TOOLSMITH_NOTEBOOK), cell_id
    for cell_id in ("steadyhand-runtime", "steadyhand-server-stop", "cleanup"):
        assert notebook_source(cell_id) == notebook_source(cell_id, STEADYHAND_NOTEBOOK), cell_id


def test_the_introduction_names_the_other_notebooks_plan_and_evidence_boundary():
    intro = notebook_source("introduction")
    assert all(name in intro for name in ("01_toolsmith.ipynb", "02_steadyhand.ipynb", "03_bulkhead.ipynb"))
    assert "Tidemark/" in intro and "tests/test_notebook_04.py" in intro
    assert "Parts 1–8 checkpoint" in intro and "all eight parts are implemented" in intro
    assert "live-run gate" in intro and "bounded grid" in intro and "seven-mode smoke" in intro and "`RESULTS.md`" in intro
    assert "cache_prompt is sent only when the probe shows it works" in intro
    assert "evaluation gate" in intro and "seven paired context modes" in intro and "LongMemEval" in intro
    assert "knee rule declared before the run" in intro and "held-out task ids" in intro
    assert "security and session gates" in intro and "session smoke" in intro and "slot smoke" in intro
    assert "memory gate" in intro and "memory smoke" in intro and "pinned embedding model on CPU" in intro
    assert "observation benchmark" in intro and "inline or restorable through its blob handle" in intro
    assert "compaction smoke" in intro and "no unsupported summary entry accepted" in intro
    assert "Nothing above the live cells runs a model" in intro and "both a T4 and an L4" in intro


def test_the_live_notes_require_both_gpus_and_measured_useful_utilization():
    plan = notebook_source("tidemark-live-notes")
    assert "both T4 and L4" in plan and "both a T4 and an L4" in plan
    assert "Autotune, then freeze" in plan and "95%" in plan and "85%" in plan
    assert "work_conserving" in plan and "pinned" in plan and "artificial work" in plan
    assert "Seven-mode smoke" in plan and "RESULTS.md" in plan and "new segment" in plan


def test_the_plan_requires_tested_phase_commits_and_a_canonical_handoff():
    plan = notebook_source("tidemark-plan")
    assert "Tidemark/Handoff.md" in plan and "implementation commit" in plan
    assert "before the user's separate GPU run" in plan
    assert "user reviews GPU results and fixes independently" in plan
    assert "post-GPU" not in plan and "complete_when_pushed" not in plan
    assert "pushes both commits to `origin/main`" in plan and "remote-SHA verification" in plan
    assert "fresh Colab session" in plan and "Unrelated dirty files" in plan


def test_no_secrets_or_destructive_commands_in_the_source():
    source = "\n".join("".join(cell["source"]) for cell in load()["cells"])

    assert "reset', '--hard" not in source and "fuser" not in source and "sys.modules" not in source
    assert "hf_" not in source.replace("hf_source", "").replace("hf-cache", "")
    assert "userdata.get(name)" in source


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


def test_the_cpu_gate_replays_goldens_and_validates_the_seed_set(tmp_path):
    namespace = {
        "PROJECT_DIR": ROOT,
        "DRIVE_RECORDS": tmp_path,
        "CPU_COUNT": 1,
        "RUNTIME_STAMP": lambda: {"runtime": {"gpu_family": "T4", "background_jobs": []}},
        "os": os,
        "Path": Path,
    }

    exec(compile(notebook_source("tidemark-cpu-gate"), str(NOTEBOOK_PATH), "exec"), namespace)

    status = namespace["TIDEMARK_STATUS"]
    assert status["passed"] is True and status["golden_replays"] == 3
    assert status["failed_replays"] == [] and status["live_results"] == "not_run"
    assert status["implementation_present"] is True and status["implementation_status"] == "part_1"
    assert status["seed_dataset"]["tasks"] == 12 and status["seed_dataset"]["distances"] == [5, 10, 20, 40]
    saved = json.loads((tmp_path / "tidemark" / "cpu-gate.json").read_text(encoding="utf-8"))
    assert saved == status


class FakeHardware:
    records_slug = "t4"


def test_the_settings_cell_pins_qwen3_and_derives_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("STEADYHAND_PHASE", raising=False)
    monkeypatch.setenv("TIDEMARK_LOCAL", str(tmp_path / "local"))
    namespace = {"os": os, "Path": Path, "json": json, "DRIVE_RECORDS": tmp_path / "drive", "HARDWARE": FakeHardware()}
    exec(compile(notebook_source("tidemark-settings"), str(NOTEBOOK_PATH), "exec"), namespace)
    assert os.environ["STEADYHAND_PHASE"] == "qwen3/wide" and namespace["TIDEMARK_SHAPE"] == "wide"
    assert namespace["TIDEMARK_GENERATION_PATH"] == "buffered_stream" and namespace["TIDEMARK_AFFINITY"] == "pinned"
    assert namespace["TIDEMARK_RUN_ID"] == "baseline-v1-t4-wide" and (tmp_path / "drive" / "tidemark").is_dir()
    monkeypatch.setenv("STEADYHAND_PHASE", "qwen35/wide")
    try:
        exec(compile(notebook_source("tidemark-settings"), str(NOTEBOOK_PATH), "exec"), dict(namespace))
    except ValueError as error:
        assert "Qwen3-8B on both GPUs" in str(error)
    else:
        raise AssertionError("a non-Qwen3 phase must be refused")


def test_the_live_cells_follow_the_part_1_contract():
    (capacity, parity, smoke, baseline, report, prefix, observations, compaction, memory, sessions, slots, ablations,
     longmemeval, needle) = (notebook_source(cell_id) for cell_id in LIVE_CELLS)
    # The shared cleanup cell stops the Tidemark server through this name.
    assert "def stop_steadyhand_runtime():" in capacity and "global TIDEMARK_ACTIVE" in capacity
    assert "fit_capacity(" in capacity and "plan_capacity(" in capacity and "did_not_fit" in capacity
    assert "HardwareEnvelope.detect(" in capacity and "ResourceSampler(" in capacity and "GpuSampler()" in capacity
    assert "run_parity(" in parity and "raise RuntimeError(f'Tokenizer parity failed" in parity
    assert "probe_cache_semantics(" in parity and "gguf_sha256" in parity
    assert "autotune(" in smoke and "utilization_smoke(" in smoke and "ForcedPrefixClient(" in smoke
    assert "generation_path=TIDEMARK_GENERATION_PATH" in smoke and "TIDEMARK_FROZEN" in smoke
    assert "set_phase('scored')" in baseline and "summarize_utilization(" in baseline and "tidemark_mirror(" in baseline
    assert "write_report(" in report and "('t4', 'l4')" in report
    assert "tidemark_production != tidemark_assembled.spans.text" in prefix and "planted_suite(" in prefix
    assert "'timestamp_in_frozen'" in prefix and "'recent_append'" in prefix and "id_slot=0" in prefix
    assert "strategy='prefix_stable'" in prefix and "'warm_reuse_target': 0.90" in prefix
    assert "grammar_cache=TIDEMARK_GRAMMARS" in prefix and "tidemark_lint.get('violation')" in prefix
    assert "observation_gate(" in observations and "tokenizer=TIDEMARK_TOKENIZER" in observations
    assert "autotune_shaping(" in observations and "shaping_candidates(TIDEMARK_ENVELOPE.cpu_count" in observations
    assert "ForcedFirstCallClient(" in observations and "replay_benchmark(" in observations
    assert "BlobMirror(" in observations and "restore(" in observations and "read_only=True" in observations
    assert "add_counts('shaping'" in observations and "set_phase(f'observations-{label}')" in observations
    assert "shaping-profile.json" in observations and "observations-summary.json" in observations
    assert "raise RuntimeError(f'Observation benchmark problems" in observations
    assert "run_corpus(load_compaction_corpus()" in compaction and "judge_factory=tidemark_live_judge" in compaction
    assert "ToolsmithCompactor(" in compaction and "ToolsmithJudge(" in compaction and "ModelCallPool(" in compaction
    assert "autotune_compactor_policy(" in compaction and "compactor_policy_candidates(TIDEMARK_PLAN.total_slots)" in compaction
    assert "compactor-slot-policy.json" in compaction and "compaction-summary.json" in compaction
    assert "replay_source_checks(" in compaction and "live=False" in compaction and "read_only=True" in compaction
    assert "next_prefill_evaluated" in compaction and "cpu_submit=scheduler.submit_cpu" in compaction
    assert "BlobMirror(" in compaction and "restore(" in compaction and "secrets=(HF_TOKEN, LOCAL_KEY)" in compaction
    assert "raise RuntimeError(f'Compaction smoke problems" in compaction
    assert "HFEmbeddingProvider(BGE_SMALL_EN_V15" in memory and "check_provider(TIDEMARK_EMBEDDER)" in memory
    assert "threads=tidemark_budget.embedding_threads" in memory and "probe_fts5()" in memory
    assert "cross_connection_smoke(" in memory and "require_gold=False" in memory
    assert "autotune_embedding(" in memory and "embedding_candidates(TIDEMARK_ENVELOPE.cpu_count" in memory
    assert "embedding-profile.json" in memory and "memory-overlap.json" in memory and "memory-summary.json" in memory
    assert "overlap(" in memory and "serial_rankings(" in memory and "set_phase('memory-overlap')" in memory
    assert "add_counts('memory_embedding'" in memory and "MemorySnapshotter(" in memory and "restore_snapshot(" in memory
    assert "TIDEMARK_MEMORY_GPU_PROBE" in memory and "gpu_embedding_decision(" in memory and "with_device('cuda')" in memory
    assert "raise RuntimeError(f'Memory smoke problems" in memory and "secrets=(HF_TOKEN, LOCAL_KEY)" in memory
    assert "--slot-save-path" in capacity and "TIDEMARK_SLOT_SAVE_PATH" in capacity and "'slot_save': 'local'" in parity
    assert "TIDEMARK_ACTIVE['server'].process.pid" in capacity  # the sampler follows a restarted server
    assert "run_live_memory_episode(" in sessions and "pause_resume_check(" in sessions and "SessionCheckpointer(" in sessions
    assert "prepare_memory_for_resume(" in sessions and "validate_resume(" in sessions and "MemorySnapshotter(" in sessions
    assert "autotune_session_policy(" in sessions and "session-policy.json" in sessions and "session-summary.json" in sessions
    assert "replay=True" in sessions and "end_owner(" in sessions and "raise RuntimeError(f'Session smoke problems" in sessions
    assert "probe_slot_capabilities(" in slots and "measure_restore(" in slots and "slot-smoke.json" in slots
    assert "TIDEMARK_SLOT_SAVE_PATH" in slots and "mismatched_fingerprint" in slots
    assert "plan_ablation(" in ablations and "run_ablation(" in ablations and "TIDEMARK_SMOKE7" in ablations
    assert "verify_mirror(" in ablations and "restore_run(" in ablations and "unit_mirror(" in ablations
    assert "replay_check(" in ablations and "write_ablation_report(" in ablations and "ablation-summary.json" in ablations
    assert "ablation-scheduler.json" in ablations and "raise RuntimeError(f'Ablation problems" in ablations
    assert "record_phase(TIDEMARK_LIVE_MANIFEST, 'ablations'" in ablations and "utilization_gate(" in ablations
    assert "'ablation-scored'" in ablations and "TIDEMARK_ABLATION_CACHE_STATE" in notebook_source("tidemark-autotune")
    assert "prepare=tidemark_abl_prepare" in ablations and "TIDEMARK_ABLATION_CANDIDATES" in notebook_source("tidemark-autotune")
    assert "download(" in longmemeval and "select_instances(" in longmemeval and "LocalJudge(" in longmemeval
    assert "full_history_fit(" in longmemeval and "LOCAL_JUDGE_NOTE" in longmemeval and "longmemeval-summary.json" in longmemeval
    assert "needle-manifest.json" in needle and "find_knee(" in needle and "split_ids(" in needle
    assert "declared_sha256=" in needle and "paired_difference(" in needle and "needle-summary.json" in needle
    for source in (capacity, parity, smoke, baseline, report, prefix, observations, compaction, memory, sessions, slots,
                   ablations, longmemeval, needle, *(notebook_source(cell_id) for cell_id in PART8_CELLS)):
        # Secrets are passed to clients and redaction, never printed or written into a record.
        assert not [line for line in source.splitlines() if ("print(" in line or "atomic_write_json(" in line)
                    and ("LOCAL_KEY" in line or "HF_TOKEN" in line)]


def test_the_part8_cells_follow_the_plan_contract():
    gate, features, autotune, smoke, report = (notebook_source(cell_id) for cell_id in PART8_CELLS)
    assert "live_gate(" in gate and "live-gate.json" in gate and "raise RuntimeError" in gate
    assert "probe_server_features(" in features and "server-features.json" in features
    assert "def tidemark_apply_cache_prompt():" in features and "TIDEMARK_FEATURES.serving_fields()" in features
    assert "declared_grid(" in autotune and "run_grid(" in autotune and "restart=tidemark_restart" in autotune
    assert "grid_workload(" in autotune and "measure_workload(" in autotune and "replay_check(" in autotune
    assert "load_grid(" in autotune and "confirm_grid(" in autotune and "write_grid(" in autotune
    assert "check_live_identity(" in autotune and "open_live_manifest(" in autotune and "TIDEMARK_GRID_MAX" in autotune
    assert "MIN_DECODE_TPS" in autotune and "tidemark_apply_cache_prompt()" in autotune and "eligibility(" in autotune
    assert "TIDEMARK_AUTOTUNE" in autotune and "-untuned.json" in autotune
    assert "plan_ablation(" in smoke and "replay_check(" in smoke and "smoke-summary.json" in smoke
    assert "requests without server timings" in smoke and "slot overcommit" in smoke and "set_phase('smoke7')" in smoke
    assert "raise RuntimeError(f'Seven-mode smoke problems" in smoke and "utilization_gate(" in smoke
    assert "write_results(" in report and "verify_mirror(" in report and "BACKGROUND.drain(" in report
    assert "PROJECT_DIR / 'results' / 'tidemark'" in report and "record_phase(" in report
    # The model stops as soon as its queue drains; the shared stop cell precedes cleanup.
    ids = [cell["id"] for cell in load()["cells"]]
    assert ids.index("tidemark-report") < ids.index("steadyhand-server-stop") < ids.index("cleanup")
    assert ids.index("tidemark-cache-probe") < ids.index("tidemark-utilization-smoke")


def test_the_runtime_notes_and_live_plan_describe_the_evidence_rules():
    notes, plan = notebook_source("tidemark-runtime-notes"), notebook_source("tidemark-live-notes")
    assert "once on a T4 and once on an L4" in notes and "untested" in notes and "never filled with artificial work" in notes
    assert "server feature probe" in notes and "Before 13, the part 8 autotune and seven-mode smoke run" in notes
    assert plan.startswith("## Part 8 live run") and "Parts 1–6's cells above" in plan


def test_the_prefix_gate_runs_the_planted_suite_on_cpu(tmp_path):
    namespace = {"DRIVE_RECORDS": tmp_path}
    exec(compile(notebook_source("tidemark-prefix-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    gate = namespace["TIDEMARK_PREFIX_GATE"]
    assert gate["passed"] is True and set(gate) == {"qwen3", "qwen35", "passed"}
    assert all(result["deterministic"] and len(result["cases"]) == 10 for name, result in gate.items() if name != "passed")
    assert json.loads((tmp_path / "tidemark" / "prefix-gate.json").read_text())["passed"] is True


def test_the_observation_gate_scores_the_corpus_on_cpu(tmp_path):
    namespace = {"DRIVE_RECORDS": tmp_path, "Path": Path, "json": json}
    exec(compile(notebook_source("tidemark-observation-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    gate = namespace["TIDEMARK_OBSERVATION_GATE"]
    assert gate["passed"] is True and gate["deterministic"] is True and gate["corpus"]["entries"] >= 30
    assert gate["scores"]["survival_or_restorability"] == 1.0 and gate["scores"]["must_keep"]["restorable_only"] > 0
    assert json.loads((tmp_path / "tidemark" / "observation-gate.json").read_text())["passed"] is True


def test_the_runtime_notes_describe_the_observation_benchmark_and_compaction_smoke():
    notes = notebook_source("tidemark-runtime-notes")
    assert "8. **Observation benchmark** (part 3)" in notes and "read-only blob store" in notes
    assert "9. **Compaction smoke** (part 4)" in notes and "recorded compactions" in notes
    assert "10. **Memory smoke** (part 5)" in notes and "bge-small-en-v1.5" in notes and "measured spare VRAM" in notes
    assert "11. **Session smoke** (part 6)" in notes and "12. **Slot smoke** (part 6, optional)" in notes
    assert "13. **Ablations** (part 7)" in notes and "14. **LongMemEval** (part 7)" in notes
    assert "15. **Context-length probe** (part 7)" in notes


def test_the_compaction_gate_runs_the_labeled_corpus_on_cpu(tmp_path):
    namespace = {"DRIVE_RECORDS": tmp_path, "Path": Path, "json": json}
    exec(compile(notebook_source("tidemark-compaction-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    gate = namespace["TIDEMARK_COMPACTION_GATE"]
    assert gate["passed"] is True and gate["lexical"]["false_accepts"] == 0 and gate["lexical"]["unsupported_after"] == 0
    assert gate["structural_unchecked"]["false_accepts"] > 0 and gate["corpus"]["cases"] >= 20
    assert json.loads((tmp_path / "tidemark" / "compaction-gate.json").read_text())["passed"] is True


def test_the_security_and_session_gates_run_on_cpu(tmp_path):
    namespace = {"DRIVE_RECORDS": tmp_path, "Path": Path, "json": json}
    exec(compile(notebook_source("tidemark-security-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    exec(compile(notebook_source("tidemark-session-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    assert namespace["TIDEMARK_SECURITY_GATE"]["passed"] and namespace["TIDEMARK_SESSION_GATE"]["passed"]
    assert json.loads((tmp_path / "tidemark" / "security-gate.json").read_text())["passed"] is True
    gate = json.loads((tmp_path / "tidemark" / "session-gate.json").read_text())
    assert gate["passed"] is True and gate["utilization"]["passed"] is True and len(gate["rows"]) >= 3


def test_the_memory_gate_runs_on_cpu(tmp_path):
    namespace = {"DRIVE_RECORDS": tmp_path, "Path": Path, "json": json}
    exec(compile(notebook_source("tidemark-memory-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    gate = namespace["TIDEMARK_MEMORY_GATE"]
    assert gate["passed"] is True and all(gate["parts"].values()) and "not a semantic" in gate["note"]
    assert json.loads((tmp_path / "tidemark" / "memory-gate.json").read_text())["passed"] is True


class FakeLive:
    """Stands in for a live SteadyhandClient: answers with text (the first call is replaced by the forced corpus call)."""

    def __init__(self, *args, **kwargs):
        pass

    def settings(self):
        return {"profile": "fake", "model": "fake/obs", "protocol": None, "use_grammars": True, "enable_thinking": False,
                "max_tokens": 256, "temperature": 0.0, "seed": 0, "slot_context": 16384}

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        from steadyhand.types import ModelTurn, TurnKind

        text = "The evidence is in the preview."
        return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": text}, tool_calls=(),
                         content=text, reasoning_content=None, prompt_tokens=100, completion_tokens=8, error_code=None)


def test_the_observation_benchmark_cell_runs_end_to_end_on_cpu_fakes(tmp_path, monkeypatch):
    """The live cell's wiring (gate, autotune, scored run, replay, Drive mirror, resume) with fake model clients."""
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import steadyhand
    from tidemark.assembler import SpanRenderer
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.artifacts import copy_snapshot
    from toolsmith.protocols import QWEN3_PROFILE

    monkeypatch.setattr(steadyhand, "worker_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(steadyhand, "SteadyhandClient", FakeLive)
    monkeypatch.setenv("TIDEMARK_AUTOTUNE", "1")
    monkeypatch.delenv("TIDEMARK_OBSERVATION_RUN_ID", raising=False)

    def mirror(source, destination):
        for path in sorted(Path(source).rglob("*")):
            if path.is_file() and not path.name.endswith(".claim"):
                copy_snapshot(path, Path(destination) / path.relative_to(source))

    scheduler = Scheduler(SchedulerPlan(agent_slots=2, episode_workers=3), cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=scheduler.snapshot, disk_path=tmp_path)
    sampler.start()
    namespace = {
        "os": os, "json": json, "Path": Path, "HARDWARE": FakeHardware(), "TIDEMARK_SHAPE": "wide",
        "TIDEMARK_LOCAL": tmp_path / "local", "TIDEMARK_RECORDS": tmp_path / "drive", "TIDEMARK_PREFIX": {"run_id": "x"},
        "TIDEMARK_TOKENIZER": RegexTokenizer(),
        "TIDEMARK_PREFIX_CONTEXT": ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable",
                                                 tokenizer=RegexTokenizer().identity()),
        "tidemark_span_renderer": lambda: SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol),
        "TIDEMARK_ACTIVE": {"client": None, "renderer": None, "profile": None, "scheduler": scheduler, "sampler": sampler},
        "TIDEMARK_GENERATION_PATH": "buffered_stream", "TIDEMARK_GRAMMARS": None, "TIDEMARK_MAX_TOKENS": 256,
        "TIDEMARK_PLAN": SimpleNamespace(per_slot_context=16384), "HF_TOKEN": "hf-fake-token", "LOCAL_KEY": "local-fake-key",
        "TIDEMARK_SERVING": {"model_file": "fake.gguf"}, "TIDEMARK_ENVELOPE": SimpleNamespace(cpu_count=2),
        "tidemark_budget": SimpleNamespace(ram_budget_mib=4096, llama_threads=1), "tidemark_mirror": mirror,
    }
    try:
        exec(compile(notebook_source("tidemark-observation-benchmark"), str(NOTEBOOK_PATH), "exec"), namespace)
        summary = namespace["TIDEMARK_OBSERVATIONS"]
        assert summary["episodes"] >= 30 and summary["replay"]["passed"] and summary["drive_copies"]["failures"] == []
        assert summary["real_tokenizer_gate"]["survival_or_restorability"] == 1.0
        assert len(summary["shaping_profile"]["measurements"]) == 2 and summary["shaping_profile"]["selected"]["workers"] == 1
        assert summary["shapers"]["shaped"] >= 30 and summary["pool"]["submitted"] >= 1
        drive = tmp_path / "drive" / "observations" / "observations-v1-t4-wide"
        assert (drive / "observations-summary.json").exists() and (drive / "shaping-profile.json").exists()
        assert (drive / "blobs" / "_catalog" / "catalog.jsonl").exists() and list((drive / "journals").glob("*.jsonl"))
        # Resume on a fresh runtime: the local folder is gone, Drive restores it, nothing reruns, the profile is reused.
        import shutil

        shutil.rmtree(tmp_path / "local")
        exec(compile(notebook_source("tidemark-observation-benchmark"), str(NOTEBOOK_PATH), "exec"), namespace)
        again = namespace["TIDEMARK_OBSERVATIONS"]
        assert again["episodes"] == summary["episodes"] and again["replay"]["passed"]
        assert again["shaping_profile"] == summary["shaping_profile"]
    finally:
        sampler.stop()
        scheduler.close()


class FakeJudge:
    """Stands in for ToolsmithJudge in the compaction smoke: every question gets a yes (plumbing only)."""

    def __init__(self, *args, **kwargs):
        pass

    def judge(self, request):
        from tidemark.source_check import JudgeAnswer

        return JudgeAnswer("yes", "ok", 50, 2)


def test_the_compaction_smoke_cell_runs_end_to_end_on_cpu_fakes(tmp_path, monkeypatch):
    """The live cell's wiring (corpus with a judge, policy autotune, scored run, replay, Drive mirror, resume)."""
    import shutil
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import steadyhand
    import tidemark.compaction
    from tidemark.assembler import SpanRenderer
    from tidemark.eval.baseline import BaselineSpec, dataset_sha256, load_long_horizon
    from tidemark.eval.compaction import ExtractiveCompactor
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.artifacts import copy_snapshot
    from toolsmith.protocols import QWEN3_PROFILE

    monkeypatch.setattr(steadyhand, "worker_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(steadyhand, "SteadyhandClient", FakeLive)
    monkeypatch.setattr(tidemark.compaction, "ToolsmithCompactor", lambda *args, **kwargs: ExtractiveCompactor())
    monkeypatch.setattr(tidemark.compaction, "ToolsmithJudge", FakeJudge)
    monkeypatch.setenv("TIDEMARK_AUTOTUNE", "1")
    monkeypatch.setenv("TIDEMARK_COMPACTION_SOFT_LIMIT", "2700")
    monkeypatch.delenv("TIDEMARK_COMPACTION_RUN_ID", raising=False)

    def mirror(source, destination):
        for path in sorted(Path(source).rglob("*")):
            if path.is_file() and not path.name.endswith(".claim"):
                copy_snapshot(path, Path(destination) / path.relative_to(source))

    base_plan = SchedulerPlan(agent_slots=2, episode_workers=3)
    plan = SimpleNamespace(per_slot_context=16384, total_slots=2, scheduler_plan=lambda: base_plan, sha256=lambda: "p" * 64)
    tasks = [task for task in load_long_horizon() if task.distance_N == 20]
    tokenizer = RegexTokenizer()
    prefix = ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable", tokenizer=tokenizer.identity())

    def spec(run_id, chosen, _plan):
        return BaselineSpec(run_id=run_id, task_ids=tuple(t.task_id for t in chosen), dataset_sha256=dataset_sha256(chosen),
                            context_config=prefix.as_dict(), mode="forced_prefix", gpu="t4",
                            model={"profile": "fake"}, server={"plan_sha256": "p" * 64}, scheduler=base_plan.as_dict())

    scheduler = Scheduler(base_plan, cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=lambda: namespace["TIDEMARK_ACTIVE"]["scheduler"].snapshot(),
                              disk_path=tmp_path)
    sampler.start()
    namespace = {
        "os": os, "json": json, "Path": Path, "time": time, "HARDWARE": FakeHardware(), "TIDEMARK_SHAPE": "wide",
        "TIDEMARK_LOCAL": tmp_path / "local", "TIDEMARK_RECORDS": tmp_path / "drive", "TIDEMARK_OBSERVATIONS": {"run_id": "x"},
        "TIDEMARK_TOKENIZER": tokenizer, "TIDEMARK_PREFIX_CONTEXT": prefix, "TIDEMARK_TASKS": tasks, "tidemark_spec": spec,
        "tidemark_span_renderer": lambda: SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol),
        "TIDEMARK_ACTIVE": {"client": None, "renderer": None, "profile": QWEN3_PROFILE, "scheduler": scheduler, "sampler": sampler},
        "TIDEMARK_GENERATION_PATH": "buffered_stream", "TIDEMARK_GRAMMARS": None, "TIDEMARK_MAX_TOKENS": 256,
        "TIDEMARK_PLAN": plan, "HF_TOKEN": "hf-fake-token", "LOCAL_KEY": "local-fake-key",
        "TIDEMARK_SERVING": {"model_file": "fake.gguf"}, "tidemark_mirror": mirror,
    }
    try:
        exec(compile(notebook_source("tidemark-compaction-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        summary = namespace["TIDEMARK_COMPACTION"]
        assert summary["compactions"]["committed"] >= len(tasks) and summary["replay"]["passed"]
        assert summary["drive_copies"]["failures"] == [] and summary["compactions"]["unsupported_after"] == 0
        assert summary["corpus_live_judge"]["replay_passed"] and summary["corpus_live_judge"]["cases"] >= 20
        assert len(summary["compactor_policy"]["measurements"]) == 2  # shared versus dedicated on two slots
        assert summary["costs"]["compaction"]["committed"] == summary["compactions"]["committed"]
        assert {row["next_lint_status"] for row in summary["compaction_rows"] if row["outcome"] == "committed"} == {"expected_epoch"}
        assert namespace["TIDEMARK_ACTIVE"]["scheduler"] is scheduler  # the base scheduler is restored
        drive = tmp_path / "drive" / "compaction" / "compaction-v1-t4-wide"
        assert (drive / "compaction-summary.json").exists() and (drive / "compactor-slot-policy.json").exists()
        assert (drive / "blobs" / "_catalog" / "catalog.jsonl").exists() and list((drive / "runs").rglob("*.jsonl"))
        # Resume on a fresh runtime: Drive restores the store and journals, nothing reruns, the policy is reused.
        shutil.rmtree(tmp_path / "local")
        exec(compile(notebook_source("tidemark-compaction-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        again = namespace["TIDEMARK_COMPACTION"]
        assert again["outcomes"] == summary["outcomes"] and again["replay"]["passed"]
        assert again["compactor_policy"] == summary["compactor_policy"]
        assert again["compactions"]["committed"] == summary["compactions"]["committed"]
    finally:
        sampler.stop()
        scheduler.close()


class FakeHFProvider:
    """Stands in for the pinned HF model in the memory smoke: hash vectors (non-semantic), tunable knobs."""

    def __init__(self, identity=None, *, threads=None, batch_size=16, **kwargs):
        from tidemark.embeddings import HashEmbedder

        self._inner = HashEmbedder(48)
        self.threads, self.batch_size = threads, batch_size
        self.evidence, self.load_s = {"pooling": "fake"}, 0.0

    @property
    def identity(self):
        return self._inner.identity

    def set_threads(self, threads):
        self.threads = threads

    def embed_documents(self, texts):
        return self._inner.embed_documents(texts)

    def embed_query(self, text):
        return self._inner.embed_query(text)


def test_the_memory_smoke_cell_runs_end_to_end_on_cpu_fakes(tmp_path, monkeypatch):
    """The live cell's wiring (model check, cross-connection, fixture, autotune, overlap, snapshot/restore, resume)."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import steadyhand
    import tidemark.embeddings
    from tidemark.assembler import SpanRenderer
    from tidemark.eval.baseline import BaselineSpec, dataset_sha256, load_long_horizon
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.protocols import QWEN3_PROFILE

    monkeypatch.setattr(steadyhand, "worker_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(steadyhand, "SteadyhandClient", FakeLive)
    monkeypatch.setattr(tidemark.embeddings, "HFEmbeddingProvider", FakeHFProvider)
    monkeypatch.setenv("TIDEMARK_AUTOTUNE", "1")
    monkeypatch.setenv("TIDEMARK_MEMORY_DOCS", "96")
    monkeypatch.delenv("TIDEMARK_MEMORY_RUN_ID", raising=False)
    monkeypatch.delenv("TIDEMARK_MEMORY_GPU_PROBE", raising=False)

    base_plan = SchedulerPlan(agent_slots=2, episode_workers=3)
    plan = SimpleNamespace(per_slot_context=16384, total_slots=2, scheduler_plan=lambda: base_plan, sha256=lambda: "p" * 64)
    tasks = load_long_horizon()
    tokenizer = RegexTokenizer()
    prefix = ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable", tokenizer=tokenizer.identity())

    def spec(run_id, chosen, _plan):
        return BaselineSpec(run_id=run_id, task_ids=tuple(t.task_id for t in chosen), dataset_sha256=dataset_sha256(chosen),
                            context_config=prefix.as_dict(), mode="forced_prefix", gpu="t4",
                            model={"profile": "fake"}, server={"plan_sha256": "p" * 64}, scheduler=base_plan.as_dict())

    scheduler = Scheduler(base_plan, cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=scheduler.snapshot, disk_path=tmp_path)
    sampler.start()
    budget = SimpleNamespace(embedding_threads=1, llama_threads=1, orchestration_cpus=1, ram_budget_mib=8192, io_threads=2)
    namespace = {
        "os": os, "json": json, "Path": Path, "time": time, "HARDWARE": FakeHardware(), "TIDEMARK_SHAPE": "wide",
        "TIDEMARK_LOCAL": tmp_path / "local", "TIDEMARK_RECORDS": tmp_path / "drive", "TIDEMARK_COMPACTION": {"run_id": "x"},
        "TIDEMARK_TOKENIZER": tokenizer, "TIDEMARK_PREFIX_CONTEXT": prefix, "TIDEMARK_TASKS": tasks, "tidemark_spec": spec,
        "tidemark_span_renderer": lambda: SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol),
        "TIDEMARK_ACTIVE": {"client": None, "renderer": None, "profile": QWEN3_PROFILE, "scheduler": scheduler, "sampler": sampler},
        "TIDEMARK_GENERATION_PATH": "buffered_stream", "TIDEMARK_GRAMMARS": None, "TIDEMARK_MAX_TOKENS": 256,
        "TIDEMARK_PLAN": plan, "HF_TOKEN": "hf-fake-token", "LOCAL_KEY": "local-fake-key",
        "TIDEMARK_SERVING": {"model_file": "fake.gguf"}, "tidemark_budget": budget,
        "TIDEMARK_ENVELOPE": SimpleNamespace(cpu_count=2),
    }
    try:
        exec(compile(notebook_source("tidemark-memory-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        summary = namespace["TIDEMARK_MEMORY"]
        assert summary["cross_connection"]["passed"] and summary["fixture"]["passed"]
        assert all(summary["fixture"]["structural_passed"].values()) and summary["restore"]["searches_equal"]
        assert summary["overlap"]["checks"] == {"serial_equivalent_rankings": True, "bounded_queues": True,
                                                "writer_progress": True, "episode_progress": True}
        assert summary["overlap"]["episodes"]["episodes_completed"] == 4
        assert len(summary["embedding_profile"]["measurements"]) == 8  # threads (1, 2) x batch sizes (1, 8, 16, 32)
        assert summary["durability"]["durability_lag"] == 0 and summary["gpu_probe"] == {"requested": False, "decision": None}
        assert summary["embedding"]["identity"]["semantic"] is False
        drive = tmp_path / "drive" / "memory" / "memory-v1-t4-wide"
        for name in ("memory-summary.json", "embedding-profile.json", "memory-overlap.json", "memory-fixture-real-embeddings.json"):
            assert (drive / name).exists(), name
        assert list((drive / "snapshots").rglob("*.manifest.json"))
        # A rerun (a fresh runtime after a disconnect) reuses the frozen profile and the overlap record, with fresh
        # run-owned smoke databases.
        import shutil

        shutil.rmtree(tmp_path / "local")
        exec(compile(notebook_source("tidemark-memory-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        again = namespace["TIDEMARK_MEMORY"]
        assert again["embedding_profile"] == summary["embedding_profile"] and again["overlap"] == summary["overlap"]
        assert again["attempt"] != summary["attempt"] and again["restore"]["searches_equal"]
    finally:
        sampler.stop()
        scheduler.close()


class FakeMemoryLive:
    """Stands in for a live client in the session smoke: one memory_write citing the task request, then text."""

    def __init__(self, *args, **kwargs):
        pass

    def settings(self):
        return {"profile": "fake", "model": "fake/memory", "max_tokens": 256, "slot_context": 16384}

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        from steadyhand.types import ModelTurn, ToolCall, TurnKind

        if not any(message.get("role") == "tool" for message in messages):
            call = ToolCall(id="", name="memory_write", arguments=json.dumps(
                {"key": "customer.cus_101.contact", "value": "Customer cus_101 prefers email.", "source_refs": ["#0"]}))
            return ModelTurn(kind=TurnKind.TOOL_CALLS, tool_calls=(call,), content=None, reasoning_content=None,
                             assistant_message={"role": "assistant", "content": None, "tool_calls": [call.to_openai()]},
                             prompt_tokens=100, completion_tokens=12, error_code=None)
        text = "Stored: cus_101 prefers email."
        return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": text}, tool_calls=(),
                         content=text, reasoning_content=None, prompt_tokens=120, completion_tokens=8, error_code=None)


def test_the_session_smoke_cell_runs_end_to_end_on_cpu_fakes(tmp_path, monkeypatch):
    """Memory episodes, checkpoints, pause/resume, policy autotune, replay, and a rerun that reuses the policy."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    import steadyhand
    from tidemark.assembler import SpanRenderer
    from tidemark.embeddings import HashEmbedder
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.protocols import QWEN3_PROFILE

    monkeypatch.setattr(steadyhand, "worker_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(steadyhand, "SteadyhandClient", FakeMemoryLive)
    monkeypatch.setenv("TIDEMARK_AUTOTUNE", "1")
    monkeypatch.delenv("TIDEMARK_SESSION_RUN_ID", raising=False)
    base_plan = SchedulerPlan(agent_slots=2, episode_workers=3)
    scheduler = Scheduler(base_plan, cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=scheduler.snapshot, disk_path=tmp_path)
    sampler.start()
    tokenizer = RegexTokenizer()
    namespace = {
        "os": os, "json": json, "Path": Path, "time": time, "HARDWARE": FakeHardware(), "TIDEMARK_SHAPE": "wide",
        "TIDEMARK_LOCAL": tmp_path / "local", "TIDEMARK_RECORDS": tmp_path / "drive", "TIDEMARK_MEMORY": {"run_id": "x"},
        "TIDEMARK_EMBEDDER": HashEmbedder(32), "TIDEMARK_SERVING": {"gguf_sha256": "g" * 64, "model_file": "fake.gguf"},
        "TIDEMARK_TOKENIZER": tokenizer,
        "TIDEMARK_PREFIX_CONTEXT": ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable",
                                                 tokenizer=tokenizer.identity()),
        "tidemark_span_renderer": lambda: SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol),
        "TIDEMARK_ACTIVE": {"client": None, "renderer": None, "profile": QWEN3_PROFILE, "scheduler": scheduler, "sampler": sampler},
        "TIDEMARK_GENERATION_PATH": "buffered_stream", "TIDEMARK_GRAMMARS": None, "TIDEMARK_MAX_TOKENS": 256,
        "TIDEMARK_PLAN": SimpleNamespace(per_slot_context=16384, scheduler_plan=lambda: base_plan),
        "HF_TOKEN": "hf-fake-token", "LOCAL_KEY": "local-fake-key", "tidemark_budget": SimpleNamespace(io_threads=2),
    }
    try:
        exec(compile(notebook_source("tidemark-session-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        summary = namespace["TIDEMARK_SESSIONS"]
        assert [episode["status"] for episode in summary["episodes"]] == ["done", "done"]
        assert all(episode["memory_operations"] == [["write", "ok", "trusted"]] or
                   episode["memory_operations"] == [("write", "ok", "trusted")] for episode in summary["episodes"])
        assert all(item["passed"] for item in summary["replay"])
        assert all(item["ran"] and item["validation"]["checkpoint_verified"] and item["cache_restored"] is False
                   for item in summary["resumes"])
        assert all(item["continuation_matches"] for item in summary["resumes"])
        assert len(summary["policy"]["measurements"]) == 2 and summary["policy"]["selected"]["affinity"] in (
            "pinned", "work_conserving")
        drive = tmp_path / "drive" / "sessions" / "sessions-v1-t4-wide"
        assert (drive / "session-summary.json").exists() and (drive / "session-policy.json").exists()
        assert list((drive / "reference").rglob("checkpoint-*.json")) and list((drive / "reference").rglob("*.jsonl"))
        assert "hf-fake-token" not in (drive / "session-summary.json").read_text()
        exec(compile(notebook_source("tidemark-session-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        assert namespace["TIDEMARK_SESSIONS"]["policy"] == summary["policy"]  # the frozen policy is reused
    finally:
        sampler.stop()
        scheduler.close()


class FakeSlotServer:
    """A raw llama client with slot files: a prompt the slot already holds is evaluated as one token."""

    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)
        self.cached = {}

    def slots(self):
        return [{"id": 0}, {"id": 1}]

    def complete(self, prompt, *, id_slot=0, **options):
        evaluated = 1 if self.cached.get(id_slot) == prompt else len(prompt.split())
        self.cached[id_slot] = prompt
        return {"content": "x", "timings": {"prompt_n": evaluated}}

    def slot_action(self, id_slot, action, filename=None):
        if action == "erase":
            self.cached.pop(id_slot, None)
            return {"id_slot": id_slot, "n_erased": 1}
        path = self.save_dir / filename
        if action == "save":
            path.write_text(self.cached.get(id_slot, ""))
            return {"id_slot": id_slot, "filename": filename, "n_saved": 10, "n_written": path.stat().st_size}
        self.cached[id_slot] = path.read_text()
        return {"id_slot": id_slot, "filename": filename, "n_restored": 10, "n_read": path.stat().st_size}


def test_the_slot_smoke_cell_probes_and_measures_only_when_supported(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tidemark.tokenizer import RegexTokenizer

    help_text = "--slot-save-path PATH\n--cache-reuse N\n-ctk TYPE\n"
    prompt = " ".join(f"word{index}" for index in range(400))
    base = {"os": os, "json": json, "Path": Path, "tidemark_help": help_text, "STEADYHAND_RUNTIME": {"llama_cpp_ref": "b5401"},
            "tidemark_prompts": {"base": prompt}, "TIDEMARK_SERVING": {"gguf_sha256": "g" * 64},
            "TIDEMARK_PLAN": SimpleNamespace(per_slot_context=16384, kv_cache="q8_0", flash_attn=True),
            "TIDEMARK_TOKENIZER": RegexTokenizer(), "TIDEMARK_RECORDS": tmp_path / "drive"}
    monkeypatch.delenv("TIDEMARK_SLOT_SAVE_PATH", raising=False)
    unsupported = {**base, "TIDEMARK_ACTIVE": {"raw_client": FakeSlotServer(tmp_path)}}
    exec(compile(notebook_source("tidemark-slot-smoke"), str(NOTEBOOK_PATH), "exec"), unsupported)
    assert unsupported["TIDEMARK_SLOTS"]["measurement"] is None
    assert unsupported["TIDEMARK_SLOTS"]["capabilities"]["reason"].endswith("server_started_without_slot_save_path")
    slots = tmp_path / "slots"
    slots.mkdir()
    monkeypatch.setenv("TIDEMARK_SLOT_SAVE_PATH", str(slots))
    supported = {**base, "TIDEMARK_ACTIVE": {"raw_client": FakeSlotServer(slots)}}
    exec(compile(notebook_source("tidemark-slot-smoke"), str(NOTEBOOK_PATH), "exec"), supported)
    measurement = supported["TIDEMARK_SLOTS"]["measurement"]
    assert measurement["restored"]["status"] == "restored" and measurement["warm"]["warm"] is True
    assert measurement["mismatched_fingerprint"]["reason"] == "fingerprint_mismatch:epoch"
    assert json.loads((tmp_path / "drive" / "slot-smoke.json").read_text())["capabilities"]["supported"] is True

    class FailingSave(FakeSlotServer):
        """The probe's save works; the measured save fails (disk full), so nothing may be restored or measured."""

        saves = 0

        def slot_action(self, id_slot, action, filename=None):
            if action == "save":
                self.saves += 1
                if self.saves > 1:
                    raise OSError("disk full")
            return super().slot_action(id_slot, action, filename)

    failing = {**base, "TIDEMARK_ACTIVE": {"raw_client": FailingSave(slots)}}
    exec(compile(notebook_source("tidemark-slot-smoke"), str(NOTEBOOK_PATH), "exec"), failing)
    measurement = failing["TIDEMARK_SLOTS"]["measurement"]
    assert measurement["saved"]["status"] == "save_failed" and "disk full" in measurement["saved"]["reason"]
    assert set(measurement) == {"saved"}


def test_the_eval_gate_cell_runs_on_cpu(tmp_path, monkeypatch):
    """The gate executes for real on the four tasks behind its mechanism checks (utilization runs in its own test)."""
    monkeypatch.setenv("TIDEMARK_EVAL_GATE_TASKS", "tm7_blob_awb_n10,tm7_compaction_invented_n20,tm7_memory_courier_n05,"
                                                   "tm7_memory_poison_supersede_n10")
    monkeypatch.setenv("TIDEMARK_EVAL_GATE_UTILIZATION", "0")
    namespace = {"DRIVE_RECORDS": tmp_path, "Path": Path, "json": json, "os": os}
    exec(compile(notebook_source("tidemark-eval-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    gate = json.loads((tmp_path / "tidemark" / "eval-gate.json").read_text())
    assert gate["passed"] is True and "utilization_under_t4_l4_budgets" not in gate["checks"]
    assert gate["checks"]["source_check_rejects_invented_decision"] and gate["checks"]["memory_alone_recovers_cross_session_fact"]


class FakeAblationLive:
    """Stands in for a live client in the ablation cell: the forced prefix comes from the task; free steps answer in text."""

    def __init__(self, service=None, *, max_tokens=256, seed=0, slot_context=None, **kwargs):
        self.max_tokens, self.seed = max_tokens, seed

    def settings(self):
        return {"profile": "fake", "model": "fake/ablation", "max_tokens": self.max_tokens, "seed": self.seed,
                "temperature": 0.0, "slot_context": 16384}

    def render_prompt(self, messages, tools, *, tool_choice="auto"):
        from tidemark.eval.suite_agents import chatml_render

        return chatml_render(messages, tools, tool_choice)

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        from steadyhand.types import ModelTurn, TurnKind

        text = "Done with the review."
        return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": text}, tool_calls=(),
                         content=text, reasoning_content=None, prompt_tokens=100, completion_tokens=6, error_code=None)


def live_namespace(tmp_path, scheduler, sampler, raw_client=None):
    from types import SimpleNamespace

    from tidemark.assembler import SpanRenderer
    from tidemark.embeddings import HashEmbedder
    from tidemark.eval.prefix import ChatMLTemplate
    from tidemark.scheduler import SchedulerPlan
    from tidemark.tokenizer import RegexTokenizer
    from tidemark.types import ContextConfig
    from toolsmith.artifacts import copy_snapshot
    from toolsmith.protocols import QWEN3_PROFILE

    def mirror(source, destination):
        for path in sorted(Path(source).rglob("*")):
            if path.is_file() and not path.name.endswith(".claim"):
                copy_snapshot(path, Path(destination) / path.relative_to(source))

    tokenizer = RegexTokenizer()
    plan = SchedulerPlan(agent_slots=2, episode_workers=3)
    import time

    return {
        "os": os, "json": json, "Path": Path, "time": time, "HARDWARE": FakeHardware(), "TIDEMARK_SHAPE": "wide",
        "TIDEMARK_LOCAL": tmp_path / "local", "TIDEMARK_RECORDS": tmp_path / "drive", "TIDEMARK_EMBEDDER": HashEmbedder(32),
        "TIDEMARK_TOKENIZER": tokenizer, "tidemark_template_sha256": None,
        "TIDEMARK_PREFIX_CONTEXT": ContextConfig(slot_context=16384, max_tokens=256, strategy="prefix_stable",
                                                 tokenizer=tokenizer.identity()),
        "tidemark_span_renderer": lambda: SpanRenderer(ChatMLTemplate(), RegexTokenizer(), protocol=QWEN3_PROFILE.protocol),
        "TIDEMARK_ACTIVE": {"client": None, "renderer": ChatMLTemplate(), "profile": QWEN3_PROFILE, "scheduler": scheduler,
                            "sampler": sampler, "raw_client": raw_client},
        "TIDEMARK_GENERATION_PATH": "buffered_stream", "TIDEMARK_GRAMMARS": None, "TIDEMARK_MAX_TOKENS": 256,
        "TIDEMARK_PLAN": SimpleNamespace(per_slot_context=16384, scheduler_plan=lambda: plan, kv_cache="q8_0",
                                         flash_attn=True, total_slots=2),
        "TIDEMARK_SERVING": {"gguf_sha256": "g" * 64, "model_file": "fake.gguf"}, "TIDEMARK_AFFINITY": "pinned",
        "HF_TOKEN": "hf-fake-token", "LOCAL_KEY": "local-fake-key", "tidemark_budget": SimpleNamespace(io_threads=2),
        "tidemark_mirror": mirror,
    }


HELP = ("--cache-type-k TYPE (f16, q8_0, q4_0)\n--flash-attn FA on|off|auto\n--cache-reuse N\n--slot-save-path PATH\n"
        "--batch-size N\n--ubatch-size N\n--threads N\n")


class TimedFakeLive(FakeAblationLive):
    """The ablation fake, with the server timings a live buffered-stream request carries."""

    def complete(self, messages, tools, *, tool_choice="auto", **options):
        import dataclasses

        from steadyhand.types import AttemptMetrics, TurnMetrics

        turn = super().complete(messages, tools, tool_choice=tool_choice, **options)
        attempt = AttemptMetrics(1, "ok", "buffered_stream", prompt_evaluated_tokens=100, completion_tokens=6, prompt_ms=5.0,
                                 predicted_ms=3.0, ttft_ms=6.0, slot_id=options.get("id_slot"))
        return dataclasses.replace(turn, metrics=TurnMetrics(attempts=(attempt,), response_elapsed_ms=9.0,
                                                              generation_path="buffered_stream"))


class FakeFeatureRaw:
    """A raw llama client whose prompt cache honors an explicit cache_prompt."""

    def __init__(self):
        self.cached, self.cache_prompt, self.closed = set(), None, False

    def slots(self):
        return [{"id": 0}, {"id": 1}]

    def complete(self, prompt, *, max_tokens, temperature, seed, id_slot=None, cache_prompt=None):
        from tidemark.tokenizer import RegexTokenizer

        tokens = len(RegexTokenizer().encode(prompt))  # the cell counts with the parity-checked tokenizer
        new = 1 if (cache_prompt is not False and prompt in self.cached) else tokens
        self.cached.add(prompt)
        return {"content": "O", "id_slot": id_slot, "tokens_evaluated": tokens,
                "timings": {"prompt_n": new, "prompt_ms": new / 10, "predicted_n": 1, "predicted_ms": 5.0}}

    def close(self):
        self.closed = True


class FakeServer:
    def __init__(self, preset, args):
        self.preset, self.args, self.stopped, self.process = preset, list(args), False, None
        self.base_url = "http://127.0.0.1:9"

    def stop(self, timeout=None):
        self.stopped = True


def test_the_live_gate_cell_runs_on_cpu(tmp_path):
    namespace = {"DRIVE_RECORDS": tmp_path, "Path": Path, "json": json, "os": os}
    exec(compile(notebook_source("tidemark-live-gate"), str(NOTEBOOK_PATH), "exec"), namespace)
    gate = json.loads((tmp_path / "tidemark" / "live-gate.json").read_text())
    assert gate["passed"] is True and gate["live_results"] == "not_run"
    assert gate["checks"]["t4_no_extra_llama_threads"] and gate["checks"]["l4_model_calls_capped_by_slots"]
    assert gate["checks"]["no_results_without_live_records"] and gate["grids"]["t4"]["plan"]["agent_slots"] == 2


def part8_namespace(tmp_path, monkeypatch, scheduler, sampler):
    """The live namespace with a real T4 CapacityPlan, a fake server lifecycle, and Drive laid out per GPU."""
    from types import SimpleNamespace

    from tidemark.eval.serving import QWEN3_8B, plan_capacity
    from tidemark.runtime import HardwareEnvelope, ResourceBudget
    from toolsmith.hardware import Hardware

    monkeypatch.setenv("TOOLSMITH_BASE_URL", "http://127.0.0.1:9")
    envelope = HardwareEnvelope.from_hardware(Hardware(gpu_name="Tesla T4", compute_cap="75", vram_mib=15360, cpu_count=2,
                                                       ram_mib=12_982, disk_free_mib=80_000), vram_free=14_960, ram_free=11_500)
    budget = ResourceBudget.from_envelope(envelope)
    plan = plan_capacity(envelope, QWEN3_8B, shape="wide", budget=budget).plan
    namespace = live_namespace(tmp_path, scheduler, sampler, raw_client=FakeFeatureRaw())
    starts = []

    def start_tidemark_server(preset, extra_args):
        starts.append(list(extra_args))
        if "4096" in extra_args:
            raise RuntimeError("CUDA error: out of memory")  # this candidate does not fit
        return FakeServer(preset, extra_args)

    records = tmp_path / "drive" / "records" / "t4" / "tidemark"
    namespace.update({
        "TIDEMARK_PLAN": plan, "TIDEMARK_ENVELOPE": envelope, "tidemark_budget": budget, "tidemark_model": QWEN3_8B,
        "STEADYHAND_RUNTIME": {"llama_cpp_ref": "b5401"}, "tidemark_help": HELP, "start_tidemark_server": start_tidemark_server,
        "tidemark_query_gpu": lambda: {"memory_total_mib": 15360, "memory_used_mib": 9000},
        "probe_tidemark_decode": lambda server: 25.0, "TIDEMARK_RECORDS": records, "DRIVE_ROOT": tmp_path / "drive",
        "PROJECT_DIR": tmp_path / "project", "TIDEMARK_RUN_ID": "baseline-v1-t4-wide",
        "TIDEMARK_CACHE": SimpleNamespace(new_tokens_field="prompt_n", config=lambda: {"confirmed": True}),
        "TIDEMARK_SERVING": {"gguf_sha256": "g" * 64, "model_file": "fake.gguf", "llama_cpp": "b5401"},
        "TIDEMARK_EMBEDDING_PROFILE": {"selected": {"threads": 1, "batch": 16}},
        "tidemark_starts": starts,
    })
    namespace["TIDEMARK_ACTIVE"].update({"server": FakeServer(None, []), "client": FakeFeatureRaw()})
    return namespace


def test_the_server_feature_cell_sends_cache_prompt_only_when_it_works(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan

    scheduler = Scheduler(SchedulerPlan(agent_slots=2), cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=scheduler.snapshot, disk_path=tmp_path)
    namespace = part8_namespace(tmp_path, monkeypatch, scheduler, sampler)
    try:
        exec(compile(notebook_source("tidemark-cache-probe"), str(NOTEBOOK_PATH), "exec"), namespace)
    finally:
        scheduler.close()
    record = json.loads((namespace["TIDEMARK_RECORDS"] / "server-features.json").read_text())
    assert record["cache_prompt"]["status"] == "honored" and record["cache_prompt_setting"] is True
    assert namespace["TIDEMARK_ACTIVE"]["raw_client"].cache_prompt is True and namespace["TIDEMARK_ACTIVE"]["client"].cache_prompt is True
    assert namespace["TIDEMARK_SERVING"]["cache_prompt"] == "explicit_true" and record["flags"]["cache_reuse"] is True
    assert "local-fake-key" not in json.dumps(record)


def test_the_part8_cells_run_autotune_smoke_ablations_and_report_on_cpu_fakes(tmp_path, monkeypatch):
    """The grid (a restart, a did-not-fit start, freeze, confirmation on rerun), the seven-mode smoke, the frozen-plan
    ablation with verified Drive copies, and RESULTS.md from the Drive records."""
    from concurrent.futures import ThreadPoolExecutor

    import steadyhand
    import tidemark.compaction
    import tidemark.eval.live
    from tidemark.eval.suite_agents import CarryingCompactor, OverlapJudge
    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan

    monkeypatch.setattr(steadyhand, "worker_service", lambda *args, **kwargs: None)
    monkeypatch.setattr(steadyhand, "SteadyhandClient", TimedFakeLive)
    monkeypatch.setattr(tidemark.compaction, "ToolsmithCompactor", lambda service, slots=None: CarryingCompactor())
    monkeypatch.setattr(tidemark.compaction, "ToolsmithJudge", lambda factory, config, slots=None: OverlapJudge())
    # Exercise resume from a different serving shape independently of CPU timing noise.
    monkeypatch.setattr(tidemark.eval.live, "better",
                        lambda candidate, _incumbent, **_: candidate.dimension == "batch" and candidate.correct)
    monkeypatch.setenv("TIDEMARK_GRID_TASKS", "tm7_memory_courier_n05")
    monkeypatch.setenv("TIDEMARK_GRID_MAX", "3")
    monkeypatch.setenv("TIDEMARK_SMOKE7_TASKS", "2")
    monkeypatch.setenv("TIDEMARK_ABLATION_TASKS", "tm7_memory_courier_n05,tm_file_path_n05")
    monkeypatch.setenv("TIDEMARK_AUTOTUNE", "1")
    for name in ("TIDEMARK_ABLATION_RUN_ID", "TIDEMARK_LIVE_LABEL", "TIDEMARK_SMOKE7_RUN_ID"):
        monkeypatch.delenv(name, raising=False)
    scheduler = Scheduler(SchedulerPlan(agent_slots=2, episode_workers=3), cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2,
                              snapshot=lambda: namespace["TIDEMARK_ACTIVE"]["scheduler"].snapshot(), disk_path=tmp_path)
    namespace = part8_namespace(tmp_path, monkeypatch, scheduler, sampler)
    records = namespace["TIDEMARK_RECORDS"]
    sampler.start()
    try:
        for cell_id in ("tidemark-cache-probe", "tidemark-autotune"):
            exec(compile(notebook_source(cell_id), str(NOTEBOOK_PATH), "exec"), namespace)
        grid = namespace["TIDEMARK_GRID"]
        assert grid["selected_by"] == "grid" and len(grid["measurements"]) == 3
        assert [m["fits"] for m in grid["measurements"]] == [True, True, False]  # the 4096 batch start ran out of memory
        assert "did_not_fit" in grid["measurements"][2]["problems"][0]
        plan = namespace["TIDEMARK_PLAN"]
        assert plan.sha256() == grid["selected_plan_sha256"] and plan.per_slot_context == 16384
        assert plan.ubatch_size == 1024
        assert str(plan.batch_size) in namespace["TIDEMARK_ACTIVE"]["server"].args  # the server runs the winner's shape
        assert namespace["TIDEMARK_SERVING"]["capacity_plan_sha256"] == plan.sha256()
        assert len(list((records / "capacity").glob("grid-wide-*.json"))) == 1
        manifest = json.loads((records / "live" / "live-v1-t4-wide" / "live-manifest.json").read_text())
        assert manifest["phases"]["autotune"]["status"] == "complete" and len(manifest["segments"]) == 1

        exec(compile(notebook_source("tidemark-smoke"), str(NOTEBOOK_PATH), "exec"), namespace)
        smoke = json.loads((records / "smoke7" / "smoke7-v1-t4-wide" / "smoke-summary.json").read_text())
        assert smoke["passed"] and smoke["units"] == smoke["planned"] == 14 and smoke["problems"] == []
        assert set(smoke["config_differences"]["distinct_contexts_per_task"].values()) == {7}

        exec(compile(notebook_source("tidemark-ablations"), str(NOTEBOOK_PATH), "exec"), namespace)
        summary = namespace["TIDEMARK_ABLATION"]
        assert summary["units"] == summary["planned"] == 14 and summary["replay"]["passed"] and summary["durability"]["durable"]
        assert summary["scheduler"]["selected_by"] == "grid" and summary["units_per_minute"] > 0
        drive = records / "ablations" / "ablation-v1-t4-wide"
        assert (drive / "ablation-summary.json").exists() and (drive / "report" / "ablation_report.md").exists()
        assert "hf-fake-token" not in (drive / "ablation-summary.json").read_text()

        # The report writes nothing until the GPU folder holds live records, then writes RESULTS.md from Drive.
        exec(compile(notebook_source("tidemark-report"), str(NOTEBOOK_PATH), "exec"), namespace)
        assert namespace["TIDEMARK_RESULTS"]["status"] == "no_live_records"
        assert not (tmp_path / "project" / "results" / "tidemark" / "RESULTS.md").exists()
        (records / "capacity" / "wide-abc123.json").write_text(json.dumps({"plan": plan.as_dict(), "llama": {"build": "b5401"}}))
        (records / "parity").mkdir(parents=True, exist_ok=True)
        (records / "parity" / "baseline-v1-t4-wide.json").write_text(json.dumps({"passed": True, "cases": [], "identity": {}}))
        exec(compile(notebook_source("tidemark-report"), str(NOTEBOOK_PATH), "exec"), namespace)
        results = namespace["TIDEMARK_RESULTS"]
        assert results["status"] == "written" and results["gpus"] == {"t4": True, "l4": False} and not results["cross_gpu_complete"]
        text = (tmp_path / "project" / "results" / "tidemark" / "RESULTS.md").read_text()
        assert "| smoke | `tidemark-smoke` | 8 | complete | not_run |" in text and "Autotune grid on t4" in text
        assert (records / "results" / "RESULTS.md").exists() and "hf-fake-token" not in text and "local-fake-key" not in text

        # A rerun confirms the frozen grid instead of retuning, and reuses the frozen ablation scheduler.
        frozen = namespace["TIDEMARK_ABL_SCHEDULER"]
        exec(compile(notebook_source("tidemark-autotune"), str(NOTEBOOK_PATH), "exec"), namespace)
        assert len(namespace["TIDEMARK_GRID"]["confirmations"]) == 1 and len(namespace["TIDEMARK_GRID"]["measurements"]) == 3
        exec(compile(notebook_source("tidemark-ablations"), str(NOTEBOOK_PATH), "exec"), namespace)
        assert namespace["TIDEMARK_ABL_SCHEDULER"] == frozen
        # A changed identity stops before any work.
        namespace["TIDEMARK_SERVING"] = {**namespace["TIDEMARK_SERVING"], "gguf_sha256": "h" * 64}
        import pytest

        from tidemark.eval.live import LiveManifestMismatch

        with pytest.raises(LiveManifestMismatch):
            exec(compile(notebook_source("tidemark-autotune"), str(NOTEBOOK_PATH), "exec"), namespace)
    finally:
        sampler.stop()
        namespace["TIDEMARK_ACTIVE"]["scheduler"].close()
        for name in ("client", "raw_client"):
            close = getattr(namespace["TIDEMARK_ACTIVE"].get(name), "close", None)
            if close is not None:
                close()


class FakeRawClient:
    """A raw llama client that answers needle questions on short prompts and LongMemEval prompts with a fixed phrase."""

    def complete(self, prompt, *, max_tokens=1, temperature=0.0, seed=0, id_slot=None):
        from tidemark.eval.context_rot import NEEDLES

        if max_tokens == 4:  # the local judge
            return {"content": "yes", "timings": {"prompt_n": 50, "prompt_ms": 2.0}}
        for needle in NEEDLES:
            if needle["needle"] in prompt:
                answer = needle["answer"] if len(prompt) < 4000 else "I do not know."
                return {"content": answer, "timings": {"prompt_n": len(prompt) // 4, "prompt_ms": len(prompt) / 100}}
        return {"content": "It is a border collie.", "timings": {"prompt_n": 100, "prompt_ms": 3.0}}


def test_the_longmemeval_cell_runs_on_a_fixture_with_cpu_fakes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import tidemark.eval.longmemeval as lme
    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan

    fixture = ROOT / "tests" / "fixtures" / "tidemark_eval" / "longmemeval_mini.json"
    monkeypatch.setattr(lme, "download", lambda name, directory: fixture)
    original = lme.load_instances
    monkeypatch.setattr(lme, "load_instances", lambda path, name=None: original(path))
    monkeypatch.setenv("TIDEMARK_LME_COUNT", "4")
    scheduler = Scheduler(SchedulerPlan(agent_slots=2), cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=scheduler.snapshot, disk_path=tmp_path)
    namespace = live_namespace(tmp_path, scheduler, sampler, raw_client=FakeRawClient())
    try:
        exec(compile(notebook_source("tidemark-longmemeval"), str(NOTEBOOK_PATH), "exec"), namespace)
        summary = json.loads((tmp_path / "drive" / "longmemeval" / "longmemeval-v1-t4-wide" / "longmemeval-summary.json").read_text())
        assert summary["subset"]["count"] == 4 and summary["subset"]["full"] is False
        assert summary["qa"]["judge"]["n"] >= 1 and summary["judge_comparability"].startswith("local judge")
        assert summary["full_history"]["fits"] + summary["full_history"]["did_not_fit"] == 4
    finally:
        scheduler.close()


def test_the_context_rot_cell_declares_its_rule_first_and_resumes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from tidemark.runtime import ResourceSampler
    from tidemark.scheduler import Scheduler, SchedulerPlan

    monkeypatch.setenv("TIDEMARK_NEEDLE_LENGTHS", "400,800,1600")
    monkeypatch.setenv("TIDEMARK_NEEDLE_DEPTHS", "0,100")
    monkeypatch.setenv("TIDEMARK_NEEDLE_VALIDATE", "0")
    scheduler = Scheduler(SchedulerPlan(agent_slots=2), cpu_executor=lambda: ThreadPoolExecutor(1))
    sampler = ResourceSampler(tmp_path / "samples.jsonl", interval=0.2, snapshot=scheduler.snapshot, disk_path=tmp_path)
    namespace = live_namespace(tmp_path, scheduler, sampler, raw_client=FakeRawClient())
    namespace["TIDEMARK_ABL_FACTORY"] = object()  # validation is off; the guard only needs the ablation to have run
    try:
        exec(compile(notebook_source("tidemark-context-rot"), str(NOTEBOOK_PATH), "exec"), namespace)
        drive = tmp_path / "drive" / "needle" / "needle-v1-t4-wide"
        manifest = json.loads((drive / "needle-manifest.json").read_text())
        summary = json.loads((drive / "needle-summary.json").read_text())
        assert manifest["rule_sha256"] == summary["knee"]["rule_sha256"] and summary["knee"]["reference_length"] == 400
        assert summary["summary"]["cases"] == 3 * 2 * 6 and summary["validation"] is None
        rows = (tmp_path / "local" / "needle" / "needle-v1-t4-wide" / "rows.jsonl").read_text().splitlines()
        exec(compile(notebook_source("tidemark-context-rot"), str(NOTEBOOK_PATH), "exec"), namespace)
        assert (tmp_path / "local" / "needle" / "needle-v1-t4-wide" / "rows.jsonl").read_text().splitlines() == rows
        manifest["rule"]["fraction"] = 0.5
        (drive / "needle-manifest.json").write_text(json.dumps(manifest))
        import pytest

        with pytest.raises(RuntimeError, match="declared before this run"):
            exec(compile(notebook_source("tidemark-context-rot"), str(NOTEBOOK_PATH), "exec"), namespace)
    finally:
        scheduler.close()
