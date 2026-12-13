"""Run contract identities: the additive lock against Plumbline/Whetstone, explicit model profiles, the closed trace
schema, manifest first-difference diagnostics, the M0 baseline declaration and resolver, and the phase runtime (fake
T4/L4/tall/impossible fits, total-context arithmetic, slots before context, every purpose admitted, vLLM without slot
ids, no nested pools, Drive off the model-ready path, frozen-shape violations)."""

from __future__ import annotations

import copy
import json
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from telltale.eval.baseline import baseline_status, declare_baseline, resolve_baseline
from telltale.eval.contract_gate import fake_envelope, run_contract_gate
from telltale.locks import LOCK_PATH, LockError, TelltaleLock, check_lock, load_lock, resolve_pointer, verify_lock
from telltale.manifest import (
    MANIFEST_FIELDS,
    SCHEMA_PATH,
    ManifestMismatch,
    build_manifest,
    check_trace_schema,
    first_difference,
    manifest_sha256,
    open_manifest,
    schema_text,
    telemetry_identity,
    trace_schema,
)
from telltale import semconv
from telltale.profiles import PRIMARY, PROFILES, profile, profile_identity, timing_comparable
from telltale.slo import load_slo
from telltale.types import TelltaleError

ROOT = Path(__file__).resolve().parent.parent
ENVELOPES = json.loads((ROOT / "tests" / "fixtures" / "telltale" / "envelopes.json").read_text())


# Lock and profiles


def test_the_lock_verifies_against_the_existing_locks_byte_for_byte():
    lock = load_lock()
    report = verify_lock(lock)
    assert report["verified"] and set(report["references"]) == {"plumbline_lock", "whetstone_lock"}
    assert lock.identity()["genai_commit"] == semconv.GENAI_SEMCONV_COMMIT
    otel = lock.document["packages"]["opentelemetry"]
    assert otel["api"] == "opentelemetry-api==1.46.1" and otel["semantic_conventions"].endswith("0.67b1")
    assert otel["status"] == "live_environment_only_not_core"
    assert lock.document["brief"]["canvas_revision"] == "0a668f40893131cd8f3725a52967051d"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "opentelemetry" not in pyproject  # no mandatory core dependency


def test_a_changed_upstream_lock_or_pin_is_named(tmp_path):
    lock = load_lock()
    root = tmp_path / "root"
    (root / "evaluation" / "locks").mkdir(parents=True)
    for name in ("plumbline.json", "whetstone.json"):
        shutil.copy(ROOT / "evaluation" / "locks" / name, root / "evaluation" / "locks" / name)
    assert verify_lock(lock, root=root)["verified"]
    document = copy.deepcopy(dict(lock.document))
    document["references"]["whetstone_lock"]["pins"]["/llama_cpp/ref"] = "b9999"
    with pytest.raises(LockError) as error:
        verify_lock(TelltaleLock(document, lock.file_sha256), root=root)
    assert error.value.field == "references/whetstone_lock/pins/llama_cpp/ref"
    document["references"]["whetstone_lock"]["pins"] = {"/no/such/pointer": 1}
    with pytest.raises(LockError, match="has no"):
        verify_lock(TelltaleLock(document, lock.file_sha256), root=root)
    (root / "evaluation" / "locks" / "plumbline.json").write_text("{}", encoding="utf-8")
    with pytest.raises(LockError) as error:
        verify_lock(lock, root=root)
    assert error.value.field == "references/plumbline_lock/file_sha256"


@pytest.mark.parametrize("mutate, field", [
    (lambda d: d.update(extra=1), "lock"),
    (lambda d: d.update(version=2), "version"),
    (lambda d: d["semconv"].update(genai_commit="0" * 40), "semconv/genai_commit"),
    (lambda d: d["w3c"].update(propagated_headers=["traceparent", "baggage"]), "w3c"),
    (lambda d: d["packages"]["opentelemetry"].update(status="core"), "packages/opentelemetry"),
    (lambda d: d["models"]["qwen3-8b-fp8"].update(revision="main"), "models/qwen3-8b-fp8/revision"),
    (lambda d: d["references"]["plumbline_lock"].update(file_sha256="x"), "references/plumbline_lock/file_sha256"),
])
def test_a_malformed_lock_is_refused(mutate, field):
    document = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    mutate(document)
    with pytest.raises(LockError) as error:
        check_lock(document)
    assert error.value.field == field


def test_json_pointers_resolve_with_escapes():
    document = {"a": {"b/c": [10, {"d~e": 5}]}}
    assert resolve_pointer(document, "/a/b~1c/1/d~0e") == 5
    for pointer in ("a", "/a/x", "/a/b~1c/9"):
        with pytest.raises(KeyError):
            resolve_pointer(document, pointer)


def test_profiles_are_explicit_and_cross_engine_pairs_are_refused():
    lock = load_lock()
    primary = profile_identity(PRIMARY, lock)
    assert primary == {
        "profile": "qwen3-8b-q4km", "role": "primary_reference", "engine": "llama.cpp", "engine_version": "b5401",
        "quantization": "Q4_K_M", "status": "reference", "repo": "Qwen/Qwen3-8B-GGUF",
        "revision": "7c41481f57cb95916b40956ab2f0b139b296d974", "file": "Qwen3-8B-Q4_K_M.gguf", "bytes": 5027783488,
        "sha256": "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785", "tokenizer_repo": "Qwen/Qwen3-8B",
        "tokenizer_revision": "b968826d9c46dd6066d109eabc6255188de91218", "llama_cpp": "b5401"}
    assert profile_identity("qwen3-8b-awq", lock)["revision"] == "4da05a8edb55c6046cce958586c33b61da07bb79"
    assert profile_identity("qwen3-8b-fp8", lock)["revision"] == "220b46e3b2180893580a4454f21f22d3ebb187d3"
    assert profile_identity("qwen3-4b-fp8-whetstone-lora", lock)["artifact"] is None
    assert profile("qwen3-4b-fp8-whetstone-lora").status == "requires_retained_artifact"
    for alias in ("qwen", "Qwen3", "base", "latest", "qwen35", "qwen3.5-9b", "Qwen3.5-9B-GGUF"):
        with pytest.raises(TelltaleError) as error:
            profile(alias)
        assert error.value.reason_code == "unsupported:separate_profile_required"
    assert timing_comparable(PRIMARY, PRIMARY) == (True, None)
    assert timing_comparable(PRIMARY, "qwen3-8b-awq") == (False, "cross_engine")
    assert timing_comparable("qwen3-8b-fp8", "qwen3-8b-awq") == (False, "cross_quantization")
    assert set(PROFILES) == {"qwen3-8b-q4km", "qwen3-8b-fp8", "qwen3-8b-awq", "qwen3-4b-instruct-2507-fp8",
                             "qwen3-4b-fp8-whetstone-lora"}


# Trace schema and manifests


def test_the_trace_schema_file_is_exactly_the_code_schema(tmp_path):
    assert SCHEMA_PATH.read_text(encoding="utf-8") == schema_text()
    identity = check_trace_schema()
    assert identity["version"] == 1 and len(identity["file_sha256"]) == 64
    schema = trace_schema()
    assert schema["operations"]["telltale.policy"] == "policy" and "server" in schema["categories"]
    assert schema["correlation"]["keys"] == ["trace_id", "span_id"]
    changed = json.loads(schema_text())
    changed["statuses"].append("maybe")
    path = tmp_path / "schema.json"
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ManifestMismatch) as error:
        check_trace_schema(path)
    assert error.value.field == "trace_schema/statuses"


def manifest(**overrides):
    lock = load_lock()
    fields = dict(run_id="tt1-trace-t4-wide", phase="trace_smoke", evidence_class="live", slo=load_slo().identity(),
                  lock=lock.identity(), profile=profile_identity(PRIMARY, lock),
                  telemetry=telemetry_identity(mode="local", content=semconv.content_capture_mode({}),
                                               queue_capacity=4096, journal_correlation=True),
                  runtime={"telltale_runtime": 1}, shape="wide", affinity="pinned",
                  baseline={"reference": {"status": "not_run"}}, code={"commit": "a" * 40, "telltale_version": "0.1.0"},
                  created_at="2026-12-13T00:00:00Z")
    fields.update(overrides)
    return build_manifest(**fields)


def test_a_manifest_pins_every_identity_and_names_the_first_difference(tmp_path):
    value = manifest()
    assert tuple(sorted(value)) == tuple(sorted(MANIFEST_FIELDS)) and value["version"] == 1
    assert value["telemetry"]["content"]["effective"] == "NO_CONTENT" and value["telemetry"]["sampling"] == 1.0
    path = tmp_path / "manifest.json"
    open_manifest(path, value)
    assert open_manifest(path, manifest(created_at="2027-01-01T00:00:00Z")) == value  # created_at is not identity
    assert manifest_sha256(value) == manifest_sha256(manifest(created_at="2027-01-01T00:00:00Z"))
    for changed, field in ((manifest(shape="tall"), "/shape/shape"), (manifest(affinity="work_conserving"),
                                                                       "/shape/affinity"),
                           (manifest(code={"commit": "b" * 40, "telltale_version": "0.1.0"}), "/code/commit"),
                           (manifest(runtime={"telltale_runtime": 2}), "/runtime/telltale_runtime")):
        with pytest.raises(ManifestMismatch) as error:
            open_manifest(path, changed)
        assert error.value.field == field
    assert first_difference({"a": [1, 2]}, {"a": [1, 3]}) == "/a/1" and first_difference({"a": 1}, {"a": 1}) is None
    for bad in (dict(phase="results"), dict(shape="huge"), dict(affinity="both"), dict(run_id="bad id")):
        with pytest.raises(ValueError):
            manifest(**bad)
    with pytest.raises(ValueError, match="never carry content"):
        telemetry_identity(mode="local", content={"effective": "SPAN_ONLY"}, queue_capacity=1, journal_correlation=True)


# Baseline


def test_the_baseline_is_declared_before_outcomes_and_never_invented(tmp_path):
    slo, lock = load_slo(), load_lock()
    declaration = declare_baseline(slo, lock)
    assert declaration["slo_sha256"] == slo.sha256 and declaration["lock_sha256"] == lock.file_sha256
    assert declaration["baselines"]["reference"]["model"]["profile"] == PRIMARY
    assert declaration["baselines"]["day8_whetstone"]["model"]["profile"] == "qwen3-4b-fp8-whetstone-lora"
    resolved = resolve_baseline(declaration)
    assert baseline_status(resolved) == {
        "day8_whetstone": {"status": "not_run", "reason_code": "not_run:missing_whetstone_artifact"},
        "reference": {"status": "not_run", "reason_code": "not_run:live_gpu_pending"}}
    assert resolved["evidence"] == "declaration_and_identity_only_no_results"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert resolve_baseline(declaration, artifact_root=empty)["baselines"]["day8_whetstone"]["reason_code"] == \
        "not_run:missing_whetstone_artifact"
    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    (corrupt / "manifest.json").write_text('{"version": 1, "sha256": "x"}', encoding="utf-8")
    outcome = resolve_baseline(declaration, artifact_root=corrupt)["baselines"]["day8_whetstone"]
    assert outcome["status"] == "unsupported" and outcome["field"].startswith("artifact/")
    frozen = resolve_baseline(declaration, frozen_run={"run_id": "tt1-trace-l4-wide", "manifest_sha256": "a" * 64})
    assert frozen["baselines"]["reference"]["status"] == "resolved"
    assert frozen["baselines"]["day8_whetstone"]["reason_code"] == "not_run:missing_whetstone_artifact"
    for key in ("ttft_ms", "goodput", "pass1", "score"):
        typed = copy.deepcopy(declaration)
        typed["baselines"]["reference"][key] = 1.0
        with pytest.raises(TelltaleError) as error:
            resolve_baseline(typed)
        assert error.value.field.endswith(key)
    with pytest.raises(TelltaleError):
        resolve_baseline(declaration, frozen_run={"goodput": 12.0})
    incomplete = copy.deepcopy(declaration)
    del incomplete["baselines"]["reference"]["cache_state"]
    assert resolve_baseline(incomplete)["baselines"]["reference"]["field"] == "cache_state"


# Runtime and capacity


@pytest.mark.parametrize("name", sorted(ENVELOPES["expected"]))
def test_fake_envelopes_fit_the_reference_or_record_did_not_fit(name):
    from tidemark.runtime import ResourceBudget

    from telltale.runtime import capacity_record, reference_capacity

    envelope = fake_envelope(ROOT, name)
    for shape, (status, context, slots) in ENVELOPES["expected"][name].items():
        record = capacity_record(reference_capacity(envelope, shape=shape, help_text=ENVELOPES["help"],
                                                    budget=ResourceBudget.from_envelope(envelope)))
        assert (record["status"], record["per_slot_context"], record["total_slots"]) == (status, context, slots)
        assert record["total_context"] == record["per_slot_context"] * record["total_slots"]
        assert record["total_context_rule"] == "total_context = per_slot_context * total_slots"
        if status == "did_not_fit":
            assert record["plan_sha256"] is None and record["evidence"]["envelope"] is not None


def test_slots_shrink_before_context():
    from telltale.runtime import reference_capacity

    plan = reference_capacity(fake_envelope(ROOT, "l4"), shape="wide", help_text=ENVELOPES["help"]).plan
    smaller = plan.shrink()
    assert smaller.per_slot_context == plan.per_slot_context == 16384
    assert smaller.total_slots == plan.total_slots - 1
    assert smaller.total_context == smaller.per_slot_context * smaller.total_slots


def test_vllm_capacity_has_no_slot_ids_and_accounts_for_total_context():
    from telltale.runtime import vllm_capacity_record

    record = vllm_capacity_record(max_model_len=32768, max_num_seqs=2, kv_bytes_per_token=73728)
    assert record["slot_ids"] is None and record["total_context"] == 65536 == record["max_model_len"] * 2
    assert record["kv_estimate_mib"] == 4608 and record["evidence"] == "admission_hint_until_measured"
    with pytest.raises(ValueError):
        vllm_capacity_record(max_model_len=0, max_num_seqs=1)


def small_runtime(**options):
    from tidemark.scheduler import SchedulerPlan

    from telltale.runtime import TelltaleRuntime

    plan = SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=2, episode_workers=3, prefetch_depth=2)
    return TelltaleRuntime(plan, cpu_executor=lambda: ThreadPoolExecutor(2), **options)


def test_every_purpose_goes_through_one_admission_path_and_undeclared_ones_are_refused():
    from telltale.runtime import MODEL_PURPOSES, TELLTALE_PURPOSES

    with small_runtime() as runtime:
        for purpose in MODEL_PURPOSES:
            with runtime.leased(f"owner-{purpose}", purpose) as lease:
                assert lease.slot_id is not None
            runtime.end_owner(f"owner-{purpose}")
        with pytest.raises(ValueError, match="not declared"):
            with runtime.leased("owner", "free_lunch"):
                pass
        counts = runtime.snapshot_counts()
        record = runtime.record()
    assert all(counts[f"telltale_{name}_calls"] == 1 for name in TELLTALE_PURPOSES)
    assert record["telltale_purposes"] == {name: "agent_slot_lease_via_plumbline_admission"
                                           for name in TELLTALE_PURPOSES}
    assert record["vllm"] is None


def test_guard_clients_hold_a_slot_lease_and_vllm_never_gets_a_slot_id():
    from whetstone.eval.vllm_broker import VllmAdmission

    seen = []

    class Inner:
        def settings(self):
            return {}

        def complete(self, messages, tools=(), **options):
            seen.append(options.get("id_slot"))
            return "turn"

    class Raw:
        def complete(self, prompt, **settings):
            seen.append(("vllm", settings.get("id_slot")))
            return {"content": "x"}

    with pytest.raises(TypeError):
        small_runtime(vllm=object())
    with small_runtime(vllm=VllmAdmission("vllm-a", 1)) as runtime:
        assert runtime.client(Inner(), "guard-owner", purpose="guard").complete([]) == "turn"
        client = runtime.vllm_client(Raw(), "owner", purpose="agent")
        client.complete("p")
        with pytest.raises(ValueError, match="never forwarded"):
            client.complete("p", id_slot=1)
        record = runtime.record()
        stats = runtime.stats()
    assert isinstance(seen[0], int) and seen[1] == ("vllm", None)
    assert record["vllm"] == {"server_id": "vllm-a", "max_num_seqs": 1, "slot_ids": None, "affinity": "work_conserving"}
    assert stats["vllm"]["requests"] == 1 and stats["telltale_calls_by_purpose"]["vllm_agent"] == 1


def test_no_nested_pools_and_drive_copies_run_on_the_io_pool(tmp_path):
    from waypoint.runtime import NestedPoolError

    source = tmp_path / "a.json"
    source.write_text("{}", encoding="utf-8")
    with small_runtime() as runtime:
        copied = runtime.drive_copy(source, tmp_path / "drive" / "a.json").result(timeout=30)
        names = runtime.submit_io(lambda: threading.current_thread().name).result(timeout=30)
        assert (tmp_path / "drive" / "a.json").read_text() == "{}" and copied["bytes"] == 2
        assert threading.current_thread().name not in names

        def nested():
            return runtime.submit_cpu(sum, [1]).result()

        with pytest.raises(NestedPoolError):
            runtime.submit_cpu(nested).result(timeout=30)


def test_a_scored_runtime_requires_the_frozen_record():
    from telltale.runtime import FrozenShapeViolation, TelltaleRuntime

    with pytest.raises(FrozenShapeViolation):
        small_runtime(stage="scored")

    from telltale.runtime import reference_capacity

    plan = reference_capacity(fake_envelope(ROOT, "l4"), shape="wide", help_text=ENVELOPES["help"]).plan

    class Frozen:
        runtime = {"telltale_runtime": 999}

        def require(self, capacity_plan):
            return None

    with pytest.raises(FrozenShapeViolation, match="differs from the frozen runtime record"):
        TelltaleRuntime.from_capacity(plan, stage="scored", frozen=Frozen(), cpu_executor=lambda: ThreadPoolExecutor(1))
    with TelltaleRuntime.from_capacity(plan, stage="autotune", cpu_executor=lambda: ThreadPoolExecutor(1)) as control:
        exact = control.record(plan)

    class Matching(Frozen):
        runtime = exact

    with TelltaleRuntime.from_capacity(plan, stage="scored", frozen=Matching(),
                                       cpu_executor=lambda: ThreadPoolExecutor(1)) as scored:
        assert scored.stage == "scored" and scored.record(plan) == exact


def test_the_contract_gate_passes_every_check(tmp_path):
    report = run_contract_gate(tmp_path)
    assert report["passed"], report["problems"]
    assert report["evidence"] == "cpu_control" and report["live_results"] == "not_run"
    assert report["details"]["capacity_evidence"] == "fake_envelopes_not_live_hardware"
