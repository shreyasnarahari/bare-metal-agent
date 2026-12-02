"""Part 5 live orchestration on CPU: phases, live-evidence barrier, capacity shapes, the isolated environment probe,
provisioning, cache checks, leased benchmark calls, recorded replay, and the autotune/frozen records."""

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from waypoint.eval import live
from waypoint.eval.datasets import load_lock

HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"


def write(path: Path, value) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) if not isinstance(value, str) else value)
    return path


def test_phase_coverage_reads_statuses_from_records(tmp_path):
    coverage = live.phase_coverage(tmp_path / "missing")
    assert set(coverage) == {phase.name for phase in live.WAYPOINT_PHASES} and {c["status"] for c in coverage.values()} == {"not_run"}
    write(tmp_path / "capacity" / "wide-did-not-fit.json", {"fit": {"reason": "did_not_fit"}})
    write(tmp_path / "textcraft" / "t4-wide.json", live.unsupported_summary("textcraft", "unsupported:no_isolated_evaluation_environment"))
    write(tmp_path / "six-mode-smoke" / "t4-wide.json", {"passed": False, "problems": ["replay mismatch"]})
    coverage = live.phase_coverage(tmp_path)
    assert coverage["capacity"]["status"] == "did_not_fit"
    assert coverage["textcraft"] == {**coverage["textcraft"], "status": "unsupported",
                                     "reason": "unsupported:no_isolated_evaluation_environment"}
    assert coverage["six_mode_smoke"]["status"] == "failed" and "replay mismatch" in coverage["six_mode_smoke"]["reason"]
    assert [p.cell for p in live.WAYPOINT_PHASES][-1] == "waypoint-report"


def test_live_evidence_needs_capacity_parity_and_a_live_scored_record(tmp_path):
    write(tmp_path / "capacity" / "wide-abc.json", {"serving": {}})
    write(tmp_path / "parity" / "run.json", {"passed": True})
    assert not live.live_evidence(tmp_path)
    write(tmp_path / "matrix" / "t4-wide-pinned.json", {"status": "complete", "evidence": "cpu_scripted_control_plane"})
    assert not live.live_evidence(tmp_path)  # CPU control-plane records never count
    write(tmp_path / "runs" / "wp1" / "manifest.json", {"evidence": "live"})
    write(tmp_path / "runs" / "wp1-mirror.json", {"durable": True})
    assert live.live_evidence(tmp_path)


@pytest.mark.parametrize("gpu,shape,slots,total", [("t4", "wide", 2, 32768), ("t4", "tall", 1, 32768),
                                                   ("l4", "wide", 4, 65536), ("l4", "tall", 2, 65536)])
def test_fake_envelopes_shed_slots_never_context(gpu, shape, slots, total):
    from tidemark.eval.live import FAKE_ENVELOPES, _fake_envelope
    from waypoint.runtime import REQUIRED_CONTEXT, capacity_decisions, capacity_gate, model_spec_for

    envelope = _fake_envelope(**FAKE_ENVELOPES[gpu])
    gate, plan = capacity_gate(capacity_decisions(envelope, model_spec_for("qwen3"), shape=shape, help_text=HELP), shape=shape)
    assert gate.fits and plan.per_slot_context == REQUIRED_CONTEXT[shape] and plan.total_slots == slots
    assert plan.total_context == plan.per_slot_context * plan.total_slots == total


def test_a_card_that_cannot_hold_one_slot_is_did_not_fit():
    from tidemark.eval.live import _fake_envelope
    from waypoint.runtime import capacity_decisions, capacity_gate, model_spec_for

    small = _fake_envelope(name="Tesla T4", vram=6000, cpus=2, ram=12982, ram_free=11500, disk=80000)
    gate, plan = capacity_gate(capacity_decisions(small, model_spec_for("qwen3"), shape="wide", help_text=HELP), shape="wide")
    assert not gate.fits and gate.reason == "did_not_fit" and plan is None
    with pytest.raises(ValueError, match="explicit profile"):
        model_spec_for("qwen35")


def test_the_environment_probe_requires_exact_direct_pins(tmp_path):
    lock = load_lock()
    assert live.probe_eval_environment(None, lock)["reason"] == "unsupported:no_isolated_evaluation_environment"
    python = write(tmp_path / "python", "")
    versions = {**lock["packages"]["direct"], "huggingface-hub": "1.33.0", "torch": "2.15.0+cpu", "transformers": "5.24.1"}
    apis = {"gymnasium.Env": True, "networkx.all_topological_sorts": True}

    def fake_run(versions_override, python_version="3.12.4"):
        payload = {"python": python_version, "versions": {**versions, **versions_override}, "apis": apis}
        return lambda *a, **k: SimpleNamespace(stdout=json.dumps(payload) + "\n", returncode=0)

    assert live.probe_eval_environment(python, lock, run=fake_run({}))["supported"] is True
    mismatch = live.probe_eval_environment(python, lock, run=fake_run({"networkx": "3.7"}))
    assert not mismatch["supported"] and mismatch["reason"] == "unsupported:version:networkx=3.7!=3.4.2"
    hub = live.probe_eval_environment(python, lock, run=fake_run({"huggingface-hub": "2.1.0"}))
    assert hub["problems"] == ["constraint:huggingface-hub=2.1.0"]
    old = live.probe_eval_environment(python, lock, run=fake_run({}, python_version="3.10.12"))
    assert any(p.startswith("python:3.10.12") for p in old["problems"])


def test_provisioning_fetches_exact_pins_once_and_caches_are_hash_checked(tmp_path):
    lock = load_lock()
    commands = live.provision_commands(tmp_path, lock)
    flat = [" ".join(c) for c in commands]
    for commit in ("ecdc4ab0030b4be9be122622d8ea78f8c59c44c4", "98f73a461676cec96ee24eaf28476e6a0e5bf91e",
                   "38a6455557128dffceae9a08ffd745f04a4a9d03", "1b7a1d48b0343c0b8da80604598707df428dc32a"):
        assert any(commit in line and " fetch " in line for line in flat), commit
    assert any("/resolve/c0edcef5486863c597a7a070c0fa1860430c6343/validation.csv" in line for line in flat)
    assert any("/resolve/e8c3b32edf5434bc2275fc9bab85f82640a19130/model.safetensors" in line for line in flat)
    assert all("test" not in Path(c[-1]).name for c in commands if c[0] == "curl")  # never the test split
    assert all("KEY.txt" not in line and "openai" not in line for line in flat)
    assert live.provision_commands(tmp_path, lock, present=lambda path: True) == []
    status = live.public_cache_status(tmp_path, lock)
    assert set(status) == {"textcraft", "travelplanner", "worfbench"} and not any(s["ready"] for s in status.values())
    assert all(s["problem_count"] > 0 for s in status.values())


def test_structural_schemas_compile_and_drop_only_bounds():
    from toolsmith.grammar import GBNFCompiler
    from waypoint.eval.textcraft import DECOMPOSE_SCHEMA
    from waypoint.eval.travelplanner import itinerary_schema
    from waypoint.eval.worfbench import GRAPH_SCHEMA

    for schema in (GRAPH_SCHEMA, itinerary_schema(5), DECOMPOSE_SCHEMA):
        structural = live.structural_schema(schema)
        assert "minItems" not in json.dumps(structural) and "pattern" not in json.dumps(structural)
        assert json.dumps(structural).count('"required"') == json.dumps(schema).count('"required"')
        GBNFCompiler().compile_schema(structural)
    assert live.structural_schema(None) is None


class Leaser:
    def __init__(self):
        self.leases = []

    @contextmanager
    def leased(self, owner, purpose):
        self.leases.append((owner, purpose.value))
        yield SimpleNamespace(slot_id=len(self.leases) % 2)


def test_benchmark_calls_hold_a_lease_per_purpose_through_the_toolsmith_service():
    from toolsmith.api import ToolsmithService
    from toolsmith.repair import RepairPolicy
    from waypoint.planner import ScriptedLlamaClient
    from waypoint_support import JsonRenderer

    llama = ScriptedLlamaClient([], {})
    llama.turns = [{"content": json.dumps({"nodes": [{"id": "n1", "goal": "Find files", "deps": []}]})},
                   {"content": "get 1 log"}, {"error": "backend"}]
    services = []

    def service_factory(owner):
        services.append(owner)
        return ToolsmithService(llama, JsonRenderer(), repair_policy=RepairPolicy(max_repairs=1))

    from waypoint.eval.worfbench import GRAPH_SCHEMA

    leaser = Leaser()
    model = live.LeasedBenchmarkModel(service_factory, leaser, model="Qwen/Qwen3-8B")
    graph = model.call("planner", [{"role": "user", "content": "plan"}], GRAPH_SCHEMA, owner="u1", max_tokens=256)
    assert graph["status"] == "ok" and json.loads(graph["content"])["nodes"][0]["id"] == "n1"
    action = model.call("agent", [{"role": "user", "content": "act"}], None, owner="u1", max_tokens=32)
    assert action == {**action, "status": "ok", "content": "get 1 log"}
    assert leaser.leases == [("u1", "planner"), ("u1", "agent")]
    assert all(call.get("id_slot") is not None for call in llama.calls)


def test_recorded_calls_are_served_first_and_replay_refuses_unrecorded_calls(tmp_path):
    from waypoint.eval.live import RecordingModel, ScriptedBenchmarkModel

    inner = ScriptedBenchmarkModel(lambda purpose, messages, schema: "inventory")
    first = RecordingModel(inner, tmp_path / "calls.jsonl")
    messages = [{"role": "user", "content": "act"}]
    for _ in range(2):
        assert first.call("agent", messages, None, owner="u", max_tokens=8)["content"] == "inventory"
    assert first.live_calls == 2 and inner.calls["agent"] == 2
    resumed = RecordingModel(inner, tmp_path / "calls.jsonl")
    for _ in range(2):
        resumed.call("agent", messages, None, owner="u", max_tokens=8)
    assert resumed.live_calls == 0 and inner.calls["agent"] == 2  # served from the records, by occurrence
    replay = RecordingModel(inner, tmp_path / "calls.jsonl", allow_live=False)
    replay.call("agent", messages, None, owner="u", max_tokens=8)
    replay.call("agent", messages, None, owner="u", max_tokens=8)
    with pytest.raises(RuntimeError, match="not recorded"):
        replay.call("agent", messages, None, owner="u", max_tokens=8)


def test_the_autotune_record_and_frozen_matrix_hash_name_every_component():
    frozen = SimpleNamespace(policy="pinned", sha256="a" * 64, serving={"per_slot_context": 16384}, plan={"agent_slots": 2},
                             selection={"measurements": [{"index": 0, "fits": True}, {"index": 1, "fits": False}]})
    planner = SimpleNamespace(sha256="b" * 64, planner_concurrency=2, selection={"measurements": []})
    executions = {mode: SimpleNamespace(sha256=mode[0] * 64, node_workers=4, max_parallel=1 if mode == "plan_solve" else 4,
                                        selection={"measurements": []})
                  for mode in ("plan_solve", "rewoo", "dag", "waypoint", "adapt")}
    record = live.autotune_record(frozen, planner, executions, capacity={"per_slot_context": 16384}, resumed=False)
    assert record["scored"] is False and record["status"] == "complete" and len(record["shape"]["did_not_fit"]) == 1
    assert set(record["executions"]) == {"plan_solve", "rewoo", "dag", "waypoint", "adapt"}
    assert record["untuned"] and record["fixed"] and record["policy"] == "pinned"
    base = live.matrix_frozen_config(frozen, planner, executions)
    changed = {**executions, "dag": SimpleNamespace(sha256="z" * 64)}
    assert len(base) == 64 and live.matrix_frozen_config(frozen, planner, changed) != base


def test_mirror_and_restore_skip_claims_and_never_overwrite_active_state(tmp_path):
    run, drive = tmp_path / "local" / "run", tmp_path / "drive" / "run"
    write(run / "manifest.json", {"x": 1})
    write(run / "units.jsonl", "{}\n")
    write(run / "claims" / "u.claim", "")
    verified = live.mirror_run(run, drive)
    assert verified["durable"] and not (drive / "claims").exists()
    assert not live.restore_run(run, drive)  # the local copy exists: never restored over
    fresh = tmp_path / "fresh" / "run"
    assert live.restore_run(fresh, drive) and (fresh / "units.jsonl").exists()
