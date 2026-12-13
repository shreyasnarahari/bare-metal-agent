"""The part 1 contract gate (CPU control evidence, never a model result).

It checks, on CPU and before any outcome exists: the strict SLO declaration (unapproved, so scored goodput is
``not_run:slo_not_approved``; malformed, null-as-zero, and digest-mismatched approvals refused; goodput arithmetic on
an approved *temporary* copy only), the additive lock against the Plumbline and Whetstone locks (a changed upstream pin
is named by its pointer), explicit profiles (aliases and other models refused, cross-engine/cross-quantization timing
pairs refused), the closed trace schema, manifest first-difference diagnostics, the M0 baseline declaration (a missing
Whetstone artifact stays ``not_run:missing_whetstone_artifact``, typed-in results refused), the content default,
strict W3C rules, fake-envelope capacity (T4/L4 wide and tall, impossible shapes ``did_not_fit``, total-context
arithmetic, vLLM without slot ids), one admission path for every purpose, and telemetry bounds (queue drops with
oldest-wait evidence, exporter outage, fail-closed redaction).
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .. import semconv
from ..context import ContextError, extract, outbound_headers, parse_traceparent
from ..locks import LockError, load_lock, verify_lock
from ..manifest import ManifestMismatch, build_manifest, check_trace_schema, open_manifest, telemetry_identity
from ..profiles import PRIMARY, profile, profile_identity, timing_comparable
from ..slo import NOT_APPROVED, SLOError, TaskObservation, check_document, content_sha256, goodput, load_slo
from ..types import TelltaleError

ROOT = Path(__file__).resolve().parents[3]


def fake_envelope(project_dir: str | Path, name: str) -> Any:
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    data = json.loads((Path(project_dir) / "tests" / "fixtures" / "telltale" / "envelopes.json").read_text())
    item = data["envelopes"][name]
    hardware = Hardware(item["gpu"], item["compute_cap"], item["vram_mib"], item["cpus"], item["ram_mib"],
                        item["disk_mib"])
    return HardwareEnvelope.from_hardware(hardware, vram_free=item["vram_free_mib"], ram_free=item["ram_free_mib"],
                                          llama=LlamaCapabilities.from_help(data["help"], build=data["build"]))


def _raises(action: Callable[[], Any], error: type[BaseException] | tuple[type[BaseException], ...],
            text: str | None = None) -> bool:
    try:
        action()
    except error as exc:
        return text is None or text in str(exc) or text in str(getattr(exc, "field", "") or "")
    return False


def approved_copy(document: dict[str, Any], values: dict[str, float]) -> dict[str, Any]:
    """A complete, approved *copy* for arithmetic checks only (the committed file stays unapproved)."""
    clone = copy.deepcopy(document)
    for name, value in values.items():
        clone["thresholds"][name]["value"] = value
    clone["approval"] = {"approved_sha256": content_sha256(clone), "approved_by": "cpu-control-copy",
                         "approved_utc": "2026-12-13T00:00:00Z"}
    return clone


def _slo_checks(directory: Path) -> dict[str, Any]:
    from ..slo import SLOConfig

    slo = load_slo()
    document = json.loads(json.dumps(slo.document))
    bad_unit = copy.deepcopy(document)
    bad_unit["thresholds"]["ttft_p95_ms"]["unit"] = "s"
    extra = copy.deepcopy(document)
    extra["typed_in_result"] = 1
    values = {"ttft_p95_ms": 500.0, "tpot_p95_ms": 50.0, "task_wall_p95_s": 30.0, "guard_added_p95_ms": 80.0}
    approved = approved_copy(document, values)
    config = SLOConfig(approved, content_sha256(approved), "0" * 64)
    wrong_digest = copy.deepcopy(approved)
    wrong_digest["thresholds"]["task_wall_p95_s"]["value"] = 31.0
    observations = [
        TaskObservation("t1", "passed", True, ttft_ms=(100.0, 200.0), tpot_ms=(20.0,), wall_s=10.0),
        TaskObservation("t2", "passed", True, ttft_ms=(100.0, 900.0), tpot_ms=(20.0,), wall_s=10.0),
        TaskObservation("t3", "failed", False, ttft_ms=(100.0,), tpot_ms=(20.0,), wall_s=10.0),
        TaskObservation("t4", "passed", True, ttft_ms=(), tpot_ms=(20.0,), wall_s=10.0),
        TaskObservation("t5", "infrastructure", None),
        TaskObservation("w0", "passed", True, ttft_ms=(1.0,), tpot_ms=(1.0,), wall_s=1.0, warmup=True),
    ]
    result = goodput(observations, config, whole_phase_wall_s=120.0)
    unapproved = goodput(observations, slo, whole_phase_wall_s=120.0)
    return {
        "loaded": slo.identity()["scoring_status"] == NOT_APPROVED and not slo.complete,
        "unapproved_refuses": unapproved["status"] == NOT_APPROVED and unapproved["value"] is None,
        "malformed_refused": _raises(lambda: check_document(bad_unit), SLOError, "unit")
        and _raises(lambda: check_document(extra), SLOError, "unexpected"),
        "digest_mismatch_unapproved": not SLOConfig(wrong_digest, content_sha256(wrong_digest), "0" * 64).approved,
        "goodput_hand_check": result["numerator"] == 1 and result["denominator"] == 3
        and result["value"] == 30.0 and {item["task_id"] for item in result["excluded"]} == {"t4", "t5", "w0"},
        "goodput": {key: result[key] for key in ("numerator", "denominator", "value", "unit", "excluded")},
    }


def run_contract_gate(directory: str | Path, *, project_dir: str | Path | None = None) -> dict[str, Any]:
    """Run every contract check in ``directory``; returns checks, details, and the evidence class."""
    from tidemark.runtime import ResourceBudget
    from tidemark.scheduler import SchedulerPlan
    from whetstone.eval.vllm_broker import VllmAdmission

    from ..recording import SpanRecorder
    from ..runtime import TelltaleRuntime, capacity_record, reference_capacity, vllm_capacity_record
    from ..telemetry import ManualClock, OtelTelemetry
    from .baseline import baseline_status, declare_baseline, resolve_baseline

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    project = Path(project_dir) if project_dir is not None else ROOT
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}
    problems: dict[str, str] = {}

    def check(name: str, test: Callable[[], Any]) -> None:
        try:
            value = test()
        except Exception as exc:
            checks[name] = False
            problems[name] = f"{type(exc).__name__}: {exc}"[:300]
            return
        checks[name] = bool(value)

    slo_details: dict[str, Any] = {}

    def slo() -> bool:
        slo_details.update(_slo_checks(directory))
        return all(value for key, value in slo_details.items() if key != "goodput")

    check("slo_strict", slo)
    details["slo"] = slo_details
    lock = load_lock()

    def lock_checks() -> bool:
        verified = verify_lock(lock, root=project)
        scratch = directory / "lock-root"
        for name in ("plumbline.json", "whetstone.json"):
            (scratch / "evaluation" / "locks").mkdir(parents=True, exist_ok=True)
            shutil.copy(project / "evaluation" / "locks" / name, scratch / "evaluation" / "locks" / name)
        changed = scratch / "evaluation" / "locks" / "whetstone.json"
        changed.write_text(changed.read_text(encoding="utf-8").replace('"ref": "b5401"', '"ref": "b5402"'),
                           encoding="utf-8")
        details["lock"] = verified
        return verified["verified"] and _raises(lambda: verify_lock(lock, root=scratch), LockError, "file_sha256")

    check("lock_verified", lock_checks)

    def profiles() -> bool:
        primary = profile_identity(PRIMARY, lock)
        details["primary_profile"] = primary
        return (primary["file"] == "Qwen3-8B-Q4_K_M.gguf" and primary["llama_cpp"] == "b5401"
                and _raises(lambda: profile("qwen"), TelltaleError, "profile")
                and _raises(lambda: profile("qwen35"), TelltaleError, "profile")
                and timing_comparable(PRIMARY, "qwen3-8b-fp8") == (False, "cross_engine")
                and timing_comparable("qwen3-8b-awq", "qwen3-8b-fp8") == (False, "cross_quantization"))

    check("profiles_explicit", profiles)
    schema: dict[str, Any] = {}
    check("trace_schema", lambda: bool(schema.update(check_trace_schema()) or schema))

    def manifests() -> bool:
        content = semconv.content_capture_mode({})
        base = dict(run_id="tt1-contract", phase="contract_gate", evidence_class="cpu_control",
                    slo=load_slo().identity(), lock=lock.identity(), profile=profile_identity(PRIMARY, lock),
                    telemetry=telemetry_identity(mode="local", content=content, queue_capacity=4096,
                                                 journal_correlation=True),
                    runtime=None, shape="wide", affinity="pinned", baseline={"reference": "not_run"},
                    code={"commit": None, "telltale_version": "test"}, trace_schema_identity=schema)
        path = directory / "manifest.json"
        open_manifest(path, build_manifest(**base))
        open_manifest(path, build_manifest(**base, created_at="2030-01-01T00:00:00Z"))
        changed = build_manifest(**{**base, "profile": {**base["profile"], "revision": "0" * 40}})
        mixed = _raises(lambda: build_manifest(**{**base, "affinity": "both"}), ValueError, "never mixed")
        return _raises(lambda: open_manifest(path, changed), ManifestMismatch, "/profile/revision") and mixed

    check("manifest_first_difference", manifests)

    def baseline() -> bool:
        declaration = declare_baseline(load_slo(), lock)
        resolved = resolve_baseline(declaration)
        broken = directory / "artifact"
        broken.mkdir(exist_ok=True)
        (broken / "manifest.json").write_text('{"version": 1}', encoding="utf-8")
        corrupt = resolve_baseline(declaration, artifact_root=broken)
        details["baseline"] = baseline_status(resolved)
        typed = copy.deepcopy(declaration)
        typed["baselines"]["reference"]["ttft_ms"] = 120.0
        return (resolved["baselines"]["day8_whetstone"]["reason_code"] == "not_run:missing_whetstone_artifact"
                and resolved["baselines"]["reference"]["reason_code"] == "not_run:live_gpu_pending"
                and corrupt["baselines"]["day8_whetstone"]["status"] == "unsupported"
                and _raises(lambda: resolve_baseline(typed), TelltaleError, "ttft_ms"))

    check("baseline_declared", baseline)
    check("content_default", lambda: semconv.content_capture_mode({})["effective"] == "NO_CONTENT"
          and semconv.content_capture_mode({"OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "bogus"})["invalid_fell_back"]
          and semconv.content_capture_mode({"OTEL_INSTRUMENTATION_GENAI_CAPTURE_CONTENT": "SPAN_AND_EVENT"})[
              "spans_carry_content"] is False
          and _raises(lambda: semconv.content_capture_mode({"TELLTALE_CAPTURE_CONTENT": "1"}), semconv.SemconvError,
                      "content_store_not_declared")
          and _raises(lambda: semconv.check_value("gen_ai.input.messages", "x"), semconv.SemconvError, "content"))
    good = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
    check("w3c_strict", lambda: parse_traceparent(good).span_id == "b" * 16
          and all(_raises(lambda value=value: parse_traceparent(value), ContextError) for value in (
              "00-" + "A" * 32 + "-" + "b" * 16 + "-01", "00-" + "0" * 32 + "-" + "b" * 16 + "-01",
              "00-" + "a" * 32 + "-" + "0" * 16 + "-01", "01-" + "a" * 32 + "-" + "b" * 16 + "-01",
              "00-" + "a" * 32 + "-" + "b" * 16 + "-02", good + "-extra"))
          and extract({"traceparent": "garbage"}, strict=False) is None
          and _raises(lambda: outbound_headers({"traceparent": good, "authorization": "x"}), ContextError))

    capacity: dict[str, Any] = {}

    def capacity_checks() -> bool:
        data = json.loads((project / "tests" / "fixtures" / "telltale" / "envelopes.json").read_text())
        for name, shapes in data["expected"].items():
            envelope = fake_envelope(project, name)
            for shape, (status, context, slots) in shapes.items():
                record = capacity_record(reference_capacity(envelope, shape=shape, help_text=data["help"],
                                                            budget=ResourceBudget.from_envelope(envelope)))
                capacity.setdefault(name, {})[shape] = {k: record[k] for k in (
                    "status", "per_slot_context", "total_slots", "total_context")}
                if (record["status"], record["per_slot_context"], record["total_slots"]) != (status, context, slots):
                    return False
                if record["total_context"] != record["per_slot_context"] * record["total_slots"]:
                    return False
        vllm = vllm_capacity_record(max_model_len=16384, max_num_seqs=4)
        capacity["vllm_example"] = vllm
        return vllm["slot_ids"] is None and vllm["total_context"] == 65536

    check("capacity_fake_envelopes", capacity_checks)
    details["capacity"] = capacity
    details["capacity_evidence"] = "fake_envelopes_not_live_hardware"

    def admission() -> bool:
        plan = SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=2, episode_workers=3, prefetch_depth=2)
        vllm = VllmAdmission("vllm-control", 2)
        with TelltaleRuntime(plan, vllm=vllm, cpu_executor=lambda: ThreadPoolExecutor(2)) as runtime:
            with runtime.leased("owner-a", "guard") as lease:
                guarded = lease.slot_id is not None
            refused = _raises(lambda: runtime.leased("owner-a", "undeclared").__enter__(), ValueError, "not declared")

            class Raw:
                def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
                    return {"content": "ok", "id_slot": settings.get("id_slot")}

            client = runtime.vllm_client(Raw(), "owner-b")
            reply = client.complete("p")
            no_slot = _raises(lambda: client.complete("p", id_slot=0), ValueError, "never forwarded")
            counts = runtime.snapshot_counts()
            record = runtime.record()
        details["runtime_counts"] = {key: value for key, value in counts.items() if key != "telltale_vllm"}
        return (guarded and refused and no_slot and reply["id_slot"] is None and counts["telltale_guard_calls"] == 1
                and counts["telltale_vllm_agent_calls"] == 1 and record["vllm"]["slot_ids"] is None)

    check("one_admission_path", admission)

    def bounds() -> bool:
        class Blocked:
            def __init__(self) -> None:
                import threading

                self.release = threading.Event()

            def export(self, records: Any) -> None:
                self.release.wait(5)
                raise ConnectionError("collector down")

        exporter = Blocked()
        recorder = SpanRecorder(directory / "bounded.jsonl", capacity=2, exporter=exporter)
        clock = ManualClock()
        telemetry = OtelTelemetry(recorder, clock=clock)
        for index in range(8):
            span = telemetry.start_span("execute_tool", key=f"bounded:{index}", parent=None)
            span.end()
        exporter.release.set()
        recorder.close()
        health = recorder.health()
        secret = SpanRecorder(directory / "secret.jsonl", synchronous=True, secrets=("supersecretvalue123",))
        refused = OtelTelemetry(secret, clock=clock)
        span = refused.start_span("execute_tool", key="secret", parent=None,
                                  attributes={"gen_ai.tool.name": "supersecretvalue123"})
        span.end()
        details["telemetry_bounds"] = {"queue": health, "redaction": secret.health()}
        return (health["counts"]["dropped"] >= 1 and health["oldest_wait_ms"] is not None
                and "telemetry_degraded:exporter_unavailable" in health["reasons"]
                and secret.health()["counts"]["redaction_failures"] == 1 and secret.health()["counts"]["written"] == 0
                and (not (directory / "secret.jsonl").exists() or (directory / "secret.jsonl").read_text() == ""))

    check("telemetry_bounds", bounds)
    return {"passed": all(checks.values()), "checks": checks, "problems": problems, "details": details,
            "evidence": "cpu_control", "live_results": "not_run"}


__all__ = ["approved_copy", "fake_envelope", "run_contract_gate"]
