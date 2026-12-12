"""Artifact smoke: the identical training-only declaration, independent row fields, recorded replies first on resume,
bounded infrastructure retries, load failures that are never zero scores, no-effect replay, vLLM admission without
slots, and the bounded serving autotune freeze."""

import json

import httpx
import pytest

from plumbline.eval.runner import EchoRenderer
from toolsmith.backends import LlamaCppClient
from whetstone.artifacts import ArtifactError
from whetstone.eval.artifact_smoke import (SMOKE_TASKS, SmokeContext, freeze_serving, load_failure, read_rows,
                                           replay_smoke, run_smoke, serving_candidates, smoke_declaration,
                                           smoke_variants, task_row)
from whetstone.eval.export_gate import ScriptedEndpoint
from whetstone.serving import AdapterClient, VllmCompletionClient

MANIFEST = {"artifact_id": "wa-fixture", "sha256": "a" * 64, "semantic": {"row": "lora-q4km", "family": "gguf_lora"},
            "serving": {"alias": "whetstone-smoke-qlora-lora-q4km", "engine": "llama.cpp"}, "label": "smoke-qlora"}
SERVING = {"engine": "llama.cpp", "per_slot_context": 16384, "agent_slots": 1, "compactor_slots": 0, "total_slots": 1,
           "total_context": 16384, "episode_workers": 1}


def test_the_declaration_is_fifty_training_only_tasks_over_every_family():
    variants = smoke_variants()
    declaration = smoke_declaration(variants)
    assert len(variants) == SMOKE_TASKS == 50 and len(set(declaration["tasks"])) == 50
    assert all(v.task.category == "training_only" for v in variants)
    assert set(declaration["families"]) == {"store.notes", "store.tickets", "store.no_write_checks", "store.cancellations"}
    assert declaration["grammar"] is False and declaration["repairs"] == 0 and declaration["scored"] is False
    assert smoke_declaration(smoke_variants())["sha256"] == declaration["sha256"]
    assert [v.variant_id for v in smoke_variants(4)] == declaration["tasks"][:4]


def test_rows_report_parse_schema_and_task_outcomes_independently():
    variant = smoke_variants(1)[0]
    score = type("Score", (), {"task_success": False})()

    def outcome(*codes, status="aborted"):
        records = [{"event": "model_turn", "assistant_message": None, "raw_output": "x", "error_code": c} for c in codes]
        return {"records": records + [{"event": "episode_end", "status": status, "error_code": codes[-1] if codes else None}],
                "status": status, "error_code": codes[-1] if codes else None, "score": score}

    parse = task_row(variant, outcome("unclosed_tool_call"))
    assert parse["generated"] and not parse["native_parse_valid"] and not parse["schema_valid"]
    schema = task_row(variant, outcome("schema_validation_failed"))
    assert schema["native_parse_valid"] and not schema["schema_valid"] and not schema["task_success"]
    clean = task_row(variant, outcome(status="done"))
    assert not clean["generated"] and clean["failure"] == "failed:oracle"


def endpoint_client(endpoint, adapter_id=3):
    raw = LlamaCppClient("http://127.0.0.1:9", "k", transport=httpx.MockTransport(endpoint))
    return lambda: AdapterClient(raw, adapter_id=adapter_id)


def test_a_smoke_resumes_from_recorded_replies_and_replays_without_effects(tmp_path):
    variants = smoke_variants(3)
    declaration = smoke_declaration(variants)
    endpoint = ScriptedEndpoint(variants, engine="llama.cpp", alias=MANIFEST["serving"]["alias"], adapter_id=3,
                                adapter_path="/a")
    ctx = SmokeContext(MANIFEST, endpoint_client(endpoint), EchoRenderer(), SERVING, evidence_class="cpu_control")
    root = tmp_path / "ws5-smoke-smoke-qlora-lora-q4km-t4-wide"
    summary = run_smoke(root, ctx, variants, declaration)
    assert summary["counts"] == {"loaded": 3, "generated": 3, "native_parse_valid": 3, "schema_valid": 3,
                                 "task_success": 3, "replay_ok": 3} and summary["scored"] is False
    assert all(r["lora"] == [{"id": 3, "scale": 1.0}] for r in endpoint.requests)
    calls = len(endpoint.requests)
    rows = read_rows(root / "rows.jsonl")
    (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows[:1]) + '{"torn"')
    again = run_smoke(root, ctx, variants, declaration)
    assert len(endpoint.requests) == calls and again["counts"] == summary["counts"]
    assert replay_smoke(root, variants)["sha256"] == again["sha256"]
    other = SmokeContext(MANIFEST, endpoint_client(endpoint), EchoRenderer(), dict(SERVING, agent_slots=2))
    with pytest.raises(ArtifactError, match="adapter_identity_mismatch"):
        run_smoke(root, other, variants, declaration)
    rows = read_rows(root / "rows.jsonl")
    rows[0]["task_success"] = False
    (root / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ArtifactError, match="artifact_hash_mismatch"):
        replay_smoke(root, variants)


def test_backend_failures_retry_once_then_are_infrastructure_never_a_task_failure(tmp_path):
    variants = smoke_variants(2)
    declaration = smoke_declaration(variants)
    endpoint = ScriptedEndpoint(variants, engine="llama.cpp", alias=MANIFEST["serving"]["alias"], adapter_id=3,
                                adapter_path="/a")
    failures = {"left": 1}

    def flaky(request):
        if failures["left"]:
            failures["left"] -= 1
            return httpx.Response(500, json={"error": "scripted"})
        return endpoint(request)

    summary = run_smoke(tmp_path / "a", SmokeContext(MANIFEST, endpoint_client(flaky), EchoRenderer(), SERVING),
                        variants, declaration)
    assert summary["counts"]["task_success"] == 2 and summary["infrastructure"] == 0
    assert read_rows(tmp_path / "a" / "rows.jsonl")[0]["attempt"] == 1
    down = SmokeContext(MANIFEST, endpoint_client(lambda r: httpx.Response(500)), EchoRenderer(), SERVING)
    dead = run_smoke(tmp_path / "b", down, variants, declaration)
    assert dead["infrastructure"] == 2 and dead["counted"] == 0 and dead["counts"]["task_success"] == 0
    rows = read_rows(tmp_path / "b" / "rows.jsonl")
    assert {r["outcome"] for r in rows} == {"infrastructure_retries_exhausted"} and rows[0]["task_success"] is None


def test_a_load_failure_is_recorded_without_task_counts(tmp_path):
    declaration = smoke_declaration(smoke_variants(2))
    record = load_failure(tmp_path / "x", MANIFEST, declaration, {"code": "did_not_fit", "detail": "one slot"},
                          evidence_class="cpu_control")
    assert record["loaded"] is False and record["counts"] is None and record["tasks"] is None
    assert replay_smoke(tmp_path / "x")["status"] == "did_not_fit"


def test_vllm_smoke_requests_go_through_admission_and_never_carry_a_slot(tmp_path):
    from whetstone.eval.vllm_broker import VllmAdmission

    variants = smoke_variants(2)
    alias = "whetstone-smoke-qlora-vllm-peft"
    manifest = dict(MANIFEST, semantic={"row": "vllm-peft", "family": "vllm"}, serving={"alias": alias, "engine": "vllm"})
    endpoint = ScriptedEndpoint(variants, engine="vllm", alias=alias, adapter_path="/peft")
    client = VllmCompletionClient("http://127.0.0.1:9", "k", alias, transport=httpx.MockTransport(endpoint))

    class Runtime:  # a llama.cpp slot runtime must never be used for vLLM
        def client(self, *args, **kwargs):
            raise AssertionError("a slot lease was requested for vLLM")

        def end_owner(self, owner):
            raise AssertionError("a vLLM episode released a llama.cpp slot")

        def stats(self):
            return {"samples": 0}

        def utilization(self, phases, warmup_s=0):
            return None

    admission = VllmAdmission("fixture", 2)
    ctx = SmokeContext(manifest, lambda: client, EchoRenderer(), dict(SERVING, engine="vllm", agent_slots=2),
                       runtime=Runtime(), admission=admission, workers=2)
    summary = run_smoke(tmp_path / "v", ctx, variants, smoke_declaration(variants))
    assert summary["counts"]["task_success"] == 2 and summary["admission"]["peak_concurrency"] <= 2
    assert endpoint.requests and all(set(r) <= {"model", "prompt", "max_tokens", "temperature", "seed", "stream"}
                                     for r in endpoint.requests)


def test_serving_candidates_shed_slots_at_fixed_context_and_freeze_by_useful_work():
    assert serving_candidates(4, 8) == [{"slots": 4, "workers": 4}, {"slots": 4, "workers": 6},
                                        {"slots": 2, "workers": 2}, {"slots": 2, "workers": 3}]
    assert serving_candidates(1, 1) == [{"slots": 1, "workers": 1}]
    identity = {"declaration": "d", "artifact_id": "wa"}
    rows = [dict(status="completed", correct_replay_clean=4, seconds=60, candidate={"slots": 2}, serving={"s": 2},
                 identity=identity),
            dict(status="completed", correct_replay_clean=4, seconds=60, candidate={"slots": 1}, serving={"s": 1},
                 identity=identity),
            dict(status="did_not_fit", candidate={"slots": 4})]
    frozen = freeze_serving(rows)
    assert frozen["selected"] == {"slots": 1} and frozen["scored"] is False
    with pytest.raises(ArtifactError, match="did_not_fit"):
        freeze_serving([dict(rows[0], correct_replay_clean=0), rows[2]])
