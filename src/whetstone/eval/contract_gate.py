"""The part 1 CPU contract gate: real identities, holdout, gate, profiles, fake-envelope capacity, and a fake-backed M0.

``run_contract_gate`` executes, on CPU only:

1. **Lock.** ``load_lock`` and ``verify_lock_sources``: every model repository pinned at a full commit with its
   complete inventory, the canonical student template (2,630 characters, no thinking switch, no generation markers),
   the prequantized repository's different template marked non-default, and the data/source hashes re-checked.
2. **Holdout and gate.** ``validate_holdout`` (eight reviewed families, three held out, the store rule re-derived,
   every evaluation id ineligible for SFT, Steadyhand ids under review), the synthetic public-row family checks
   (unmapped rows quarantined, held-out families never ``train``, assignment stable under renamed tools and
   paraphrases), and ``validate_gate`` (the primary non-inferiority ``GateConfig``, Holm family gates, no-drop
   public gates, latency as a target only).
3. **Profiles.** The student/teacher identities and ``ModelSpec`` arithmetic, every declared refusal (student
   thinking, grammar with thinking, an undeclared profile, alias names, a wrong GGUF size), and the non-thinking
   renderer guard.
4. **Capacity.** Fake T4/L4/tight/no-VRAM envelopes for student and teacher at wide and tall shapes:
   ``total_context = per_slot_context * total_slots``, slots shed before context, impossible shapes ``did_not_fit``.
5. **Manifest.** Write once, reopen identically, refuse each declared edit at its dotted field, ignore ``created_at``.
6. **Fake-backed M0.** Two grammar-matched cohorts and the thinking cohort over one task, all six modes, K=2, through
   ``run_m0_cohort`` on a CPU ``WhetstoneRuntime`` with the CPU stand-in brokers: exact pairing, record-only summary
   labelled a CPU-control declared subset, no-effect replay, tamper detection at exact fields, an interrupted run that
   resumes with recorded replies served before any live call, and a Drive restore that resumes with no call at all.
7. **Legacy.** Importing Whetstone leaves the existing profiles, Plumbline modes, Waypoint purposes, and registry
   hashes unchanged.

Everything here is control-plane evidence (``cpu_control_plane_not_a_model_result``); no live result is claimed.
"""

from __future__ import annotations

import json
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

GATE_EVIDENCE = "cpu_control_plane_not_a_model_result"
GATE_TASK = "wp_lin_status_01"
GATE_COHORTS = ("base4b-grammar", "base8b-nothink-grammar", "base8b-think-nogrammar")
FIXTURES = Path("tests") / "fixtures" / "whetstone" / "contract"


def fixture(project_dir: str | Path, name: str) -> Any:
    return json.loads((Path(project_dir) / FIXTURES / name).read_text(encoding="utf-8"))


def fake_envelope(project_dir: str | Path, name: str) -> Any:
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    data = fixture(project_dir, "envelopes.json")
    item = data["envelopes"][name]
    hardware = Hardware(item["gpu"], item["compute_cap"], item["vram_mib"], item["cpus"], item["ram_mib"], item["disk_mib"])
    return HardwareEnvelope.from_hardware(hardware, vram_free=item["vram_free_mib"], ram_free=item["ram_free_mib"],
                                          llama=LlamaCapabilities.from_help(data["help"], build=data["build"]))


def _raises(make: Any, error: type[BaseException], match: str | None = None) -> bool:
    try:
        make()
    except error as exc:
        return match is None or match in str(exc)
    return False


def legacy_identity() -> dict[str, Any]:
    """Identities that must not change when Whetstone is imported or disabled."""
    from plumbline.grid import PLUMBLINE_MODES
    from toolsmith.protocols import QWEN3_PROFILE, QWEN35_PROFILE
    from waypoint.eval.react import policy_identity, registry_identity
    from waypoint.types import Purpose

    return {"qwen3": repr(QWEN3_PROFILE), "qwen35": repr(QWEN35_PROFILE), "modes": list(PLUMBLINE_MODES),
            "purposes": [item.value for item in Purpose], "registry": registry_identity(), "policy": policy_identity()}


def cpu_runtime(plan_workers: int = 2, *, sampler_path: Path | None = None) -> Any:
    """A small CPU ``WhetstoneRuntime`` (thread executor) whose episode workers equal the grid's block size."""
    from tidemark.scheduler import SchedulerPlan

    from ..runtime import WhetstoneRuntime

    plan = SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=2, episode_workers=plan_workers, prefetch_depth=1)
    options: dict[str, Any] = {"cpu_executor": lambda: ThreadPoolExecutor(1)}
    if sampler_path is not None:
        options.update(sampler_path=sampler_path, sampler_interval=0.05)
    return WhetstoneRuntime(plan, stage="control", **options)


class CountingReference:
    """Counts live raw-client calls per episode (the CPU stand-in wrapped by the cohort's recorded client)."""

    def __init__(self, suite: Any, thinking: bool) -> None:
        from .baselines import thinking_reference

        self.suite, self.reference, self.calls = suite, thinking_reference(thinking), Counter()

    def __call__(self, spec: Any) -> Any:
        inner = self.reference(self.suite.source_task(spec.task_id))
        counter, key = self.calls, spec.episode_id

        class Counted:
            def __getattr__(self, name: str) -> Any:
                return getattr(inner, name)

            def complete(self, prompt: str, **settings: Any) -> Any:
                counter[key] += 1
                return inner.complete(prompt, **settings)

        return Counted()


def gate_broker(cohort_id: str, project_dir: Path, *, suite: Any, run: Any, runtime: Any, counter: CountingReference) -> Any:
    from dataclasses import replace as dc_replace

    from plumbline.eval.runner import EchoRenderer, scripted_broker_factory

    from ..profiles import cohort
    from .baselines import cohort_broker_factory

    scripted = scripted_broker_factory(project_dir, runtime=runtime)
    return cohort_broker_factory(cohort(cohort_id), None, EchoRenderer(), runtime=runtime, max_tokens=run.max_tokens,
                                 record_root=run.root / "model_calls", pass_slot=False, llama_for=counter,
                                 plan_brokers=lambda spec: dc_replace(scripted(spec), max_tokens=run.max_tokens))


def run_contract_gate(work_dir: str | Path, *, project_dir: str | Path) -> dict[str, Any]:
    """The part 1 CPU contract gate (module docstring); scripted and fake evidence only."""
    from plumbline.runner import SimulatedCrash
    from plumbline.suite import load_suite
    from tidemark.runtime import ResourceBudget

    from ..holdouts import UNMAPPED, load_gate, load_holdout, validate_gate, validate_holdout
    from ..manifest import WhetstoneManifest, WhetstoneManifestMismatch, open_manifest
    from ..profiles import (
        M0_COHORTS,
        STUDENT_PROFILE,
        Cohort,
        NonThinkingRenderer,
        ProfileCatalog,
        ThinkingUnsupported,
        load_lock,
        verify_lock_sources,
    )
    from ..replay import EvidenceMismatch, read_model_calls, replay_run, verify_evidence
    from ..runtime import capacity_matrix, capacity_summary
    from ..types import ConfigurationError, IdentityMismatch, check_name
    from .baselines import M0Declaration, build_cohort_run, m0_summary, restore_cohort, run_m0_cohort

    started = time.monotonic()
    work, project = Path(work_dir), Path(project_dir)
    work.mkdir(parents=True, exist_ok=True)
    before = legacy_identity()
    checks: dict[str, bool] = {}
    details: dict[str, Any] = {}

    # 1. Lock.
    lock = load_lock(project / "evaluation" / "locks" / "whetstone.json")
    sources = verify_lock_sources(lock, root=project)
    student = lock.source_pin("base4b")["template"]
    prequantized = lock.entry("student_prequantized")
    checks["lock_pins_complete_inventories_and_sources"] = sources["passed"] and all(
        len(lock.entry(name)["files"]) >= 5 for name in ("student_hf", "student_gguf", "student_prequantized",
                                                         "teacher_hf", "teacher_gguf"))
    checks["student_template_is_canonical_non_thinking"] = student["chars"] == 2630 and not student[
        "enable_thinking_switch"] and not student["generation_markers"] and prequantized["default"] is False and \
        prequantized["template"]["sha256"] != student["sha256"]
    details["lock"] = {"file_sha256": lock.file_sha256, "files_checked": sorted(sources["files"])}

    # 2. Holdout and gate.
    holdout = load_holdout(project / "evaluation" / "data" / "whetstone_holdout_v1.json")
    validated = validate_holdout(holdout, root=project)
    gate = load_gate(project / "evaluation" / "data" / "whetstone_gate_v1.json")
    gate_summary = validate_gate(gate, holdout)
    # Keep the worker path usable even when an editable install spells the mount differently.
    index = project / "evaluation" / "data" / "plumbline_core_v1" / "index.yaml"
    suite = replace(load_suite(index), path=str(index.resolve()))
    rows = fixture(project, "public_rows.json")["rows"]
    families_ok = all(holdout.family_for(row["operations"], refused=row["refused"]) == row["family"] for row in rows)
    roles = {}
    for index in range(400):
        for family in holdout.families:
            roles.setdefault(family, Counter())[holdout.public_role("synthetic", f"row-{index:04d}", family)] += 1
    held_never_train = all(roles[family]["train"] == 0 for family in holdout.held_out)
    train_has_splits = all(set(roles[family]) == {"train", "validation", "test"} for family in holdout.families
                           if family not in holdout.held_out)
    stable = holdout.public_role("synthetic", "row-0001", "store.refunds") == holdout.public_role(
        "synthetic", "row-0001", holdout.family_for({"payment.refund", "order.read"}))
    checks["holdout_validates_with_three_of_eight_families_held_out"] = validated["passed"] and \
        validated["held_out"] == ["sandbox.data_and_code", "store.refunds", "store.refusal_traps"] and \
        validated["held_fraction"] >= 0.3 and validated["store_rule_rederived"] == 28
    checks["every_evaluation_episode_is_ineligible_for_sft"] = all(
        holdout.training_eligibility(task.task_id)[0] == "ineligible" for task in suite.tasks) and all(
        holdout.training_eligibility(task_id)[1].startswith("requires_review:") for task_id in holdout.review_ids)
    checks["unmapped_rows_quarantine_and_held_families_never_train"] = families_ok and held_never_train and \
        train_has_splits and stable and holdout.public_role("synthetic", "row-x", UNMAPPED) == UNMAPPED
    checks["gate_is_preregistered_and_pinned_to_the_holdout"] = gate_summary["passed"] and \
        gate_summary["metrics"]["pass@1"]["margin"] == 0.01 and gate_summary["latency"] == "target_not_ship_assumption"
    details["holdout"] = {key: validated[key] for key in ("file_sha256", "held_out", "held_fraction", "evaluation_ids",
                                                         "review_required")}
    details["gate"] = {key: gate_summary[key] for key in ("file_sha256", "primary_gate_sha256", "family_gate_sha256")}

    # 3. Profiles and refusals.
    catalog = ProfileCatalog(lock).describe()
    refusals = fixture(project, "refusals.json")
    errors = {"ThinkingUnsupported": ThinkingUnsupported, "ConfigurationError": ConfigurationError}
    cohort_refusals = all(_raises(lambda case=case: Cohort(case["cohort_id"], case["profile"], case["grammar"],
                                                           case["thinking"]), errors[case["error"]], case["match"])
                          for case in refusals["cohorts"])
    alias_refusals = all(_raises(lambda name=name: check_name(name, "cohort"), ValueError, "alias")
                         for name in refusals["aliases"])
    guard = NonThinkingRenderer(_RecordingRenderer())
    guard.render([{"role": "user", "content": "x"}], [], enable_thinking=False)
    guard_ok = guard.inner.kwargs == [{}] and _raises(lambda: guard.render([], [], enable_thinking=True),
                                                      ThinkingUnsupported)
    size_refused = _raises(lambda: lock.model_spec("base4b", gguf_bytes=2497280256), IdentityMismatch)
    spec = lock.model_spec("base4b")
    checks["profiles_are_explicit_and_refuse_impossible_configurations"] = cohort_refusals and alias_refusals and \
        guard_ok and size_refused and STUDENT_PROFILE.thinking_by_default is False and \
        spec.weights_mib == -(-2497281120 // (1024 * 1024)) and (spec.n_layer, spec.n_kv_head, spec.head_dim) == (36, 8, 128) \
        and len(M0_COHORTS) == 5
    details["profiles"] = catalog

    # 4. Fake-envelope capacity.
    data = fixture(project, "envelopes.json")
    capacity: dict[str, Any] = {}
    capacity_ok = True
    for name, expected in data["expected"].items():
        envelope = fake_envelope(project, name)
        matrix = capacity_matrix(envelope, lock, profiles=("base4b", "base8b"), help_text=data["help"],
                                 budget=ResourceBudget.from_envelope(envelope))
        summary = capacity_summary(matrix)
        capacity[name] = summary
        for key, shapes in expected.items():
            for shape, (status, context, slots) in shapes.items():
                got = summary[key][shape]
                capacity_ok &= (got["status"], got["per_slot_context"], got["total_slots"]) == (status, context, slots)
                capacity_ok &= got["total_context"] == got["per_slot_context"] * got["total_slots"]
                plan = matrix[key][shape].plan
                if plan is not None and plan.agent_slots > 1:
                    capacity_ok &= plan.shrink().per_slot_context == plan.per_slot_context
    checks["fake_envelope_capacity_sheds_slots_before_context_and_records_did_not_fit"] = capacity_ok
    details["capacity"] = {"evidence": "fake_envelopes_not_live_hardware", "summary": capacity}

    # 5-6. Fake-backed M0 with manifests, replay, tamper detection, resume, and Drive restore.
    declaration = M0Declaration("t4", "wide", "pinned", (GATE_TASK,), trials=2, cohorts=GATE_COHORTS)
    roots, summaries, counters = {}, {}, {}
    m0_root = work / "m0"
    with cpu_runtime(sampler_path=m0_root / "resource_samples.jsonl") as runtime:
        for cohort_id in GATE_COHORTS:
            root = m0_root / declaration.run_id(cohort_id)
            run = build_cohort_run(declaration, cohort_id, suite=suite, lock=lock, holdout=holdout, gate=gate, root=root,
                                   block_size=runtime.plan.workers, serving={}, scheduler={}, evidence_class="cpu_control",
                                   code={"identity": "whetstone-contract-gate"})
            counters[cohort_id] = CountingReference(suite, run.cohort.thinking)
            summaries[cohort_id] = run_m0_cohort(
                run, suite=suite, broker_for=gate_broker(cohort_id, project, suite=suite, run=run, runtime=runtime,
                                                         counter=counters[cohort_id]),
                runtime=runtime, drive_dir=work / "drive" / run.run_id, log=lambda message: None)
            roots[cohort_id] = root
        stats = runtime.stats()
    m0 = m0_summary(roots, suite, declaration=declaration, bootstrap_iterations=200)
    replays = {cohort_id: replay_run(root, suite) for cohort_id, root in roots.items()}
    first = roots[GATE_COHORTS[0]]
    reopened = open_manifest(first / "whetstone.json", WhetstoneManifest.from_dict(
        {**json.loads((first / "whetstone.json").read_text(encoding="utf-8")), "created_at": "2030-01-01T00:00:00+00:00"}))
    edits_ok = True
    for edit in refusals["manifest_edits"]:
        value = json.loads((first / "whetstone.json").read_text(encoding="utf-8"))
        target = value
        for part in edit["path"][:-1]:
            target = target[part]
        target[edit["path"][-1]] = edit["value"]
        try:
            open_manifest(first / "whetstone.json", WhetstoneManifest.from_dict(value))
            edits_ok = False
        except WhetstoneManifestMismatch as exc:
            edits_ok &= exc.field == edit["field"]
        except ValueError:
            edits_ok = False
    checks["manifests_are_immutable_and_name_the_first_differing_field"] = edits_ok and \
        reopened.sha256 == summaries[GATE_COHORTS[0]]["whetstone_manifest_sha256"]
    pairs = m0["pairs"]["nothink/grammar"]["modes"]
    checks["fake_backed_m0_runs_every_mode_with_exact_pairing_and_a_control_label"] = all(
        summary["passed"] and summary["statuses"] == {"passed": 12} for summary in summaries.values()) and all(
        item["exact_k"] and item["pairs"] == 2 for item in pairs.values()) and len(pairs) == 6 and \
        m0["scope"]["label"] == "declared_subset" and m0["report_kind"] == "cpu_control_report" and \
        m0["unpaired_cohorts"] == ["base8b-think-nogrammar"]
    checks["every_m0_call_is_slot_leased_through_one_runtime"] = sum(stats["model_calls_by_purpose"].values()) > 0
    checks["replay_has_no_model_tool_process_network_memory_training_or_drive_effect"] = all(
        item["ok"] and not any(item["effects"].values()) for item in replays.values())

    tampered = work / "tampered"
    shutil.copytree(first, tampered)
    record = sorted((tampered / "records").glob("pl_*.json"))[0]
    value = json.loads(record.read_text(encoding="utf-8"))
    value["status"] = "failed"
    record.write_text(json.dumps(value), encoding="utf-8")
    tampered_replay = replay_run(tampered, suite)
    torn = work / "torn"
    shutil.copytree(first, torn)
    grade = sorted((torn / "grades").glob("pl_*.json"))[0]
    grade.write_bytes(grade.read_bytes()[:-7])
    torn_field = None
    try:
        verify_evidence(torn)
    except EvidenceMismatch as exc:
        torn_field = exc.field
    checks["tampered_and_torn_evidence_fail_at_exact_fields"] = not tampered_replay["ok"] and \
        torn_field == f"grades/{grade.name}"

    # Interrupted resume (recorded replies first) and Drive restore (no call at all).
    single = M0Declaration("t4", "wide", "pinned", (GATE_TASK,), modes=("react",), trials=1, cohorts=("base4b-grammar",))
    resume_root = work / "resume" / single.run_id("base4b-grammar")
    drive_dir = work / "resume-drive" / single.run_id("base4b-grammar")
    counter = CountingReference(suite, False)
    with cpu_runtime(plan_workers=1) as runtime:
        run = build_cohort_run(single, "base4b-grammar", suite=suite, lock=lock, holdout=holdout, gate=gate,
                               root=resume_root, block_size=1, serving={}, scheduler={}, evidence_class="cpu_control",
                               code={"identity": "whetstone-contract-gate"})
        broker = gate_broker("base4b-grammar", project, suite=suite, run=run, runtime=runtime, counter=counter)
        fired: list[str] = []

        def crash(point: str, spec: Any) -> None:
            if point == "after_agent" and not fired:
                fired.append(point)
                raise SimulatedCrash(point)

        crashed = _raises(lambda: run_m0_cohort(run, suite=suite, broker_for=broker, runtime=runtime,
                                                drive_dir=drive_dir, crash=crash, log=lambda message: None),
                          SimulatedCrash)
        live_before = sum(counter.calls.values())
        resumed = run_m0_cohort(run, suite=suite, broker_for=broker, runtime=runtime, drive_dir=drive_dir,
                                log=lambda message: None)
        live_after = sum(counter.calls.values())
    recorded = read_model_calls(resume_root)
    checks["interrupted_runs_resume_with_recorded_replies_before_live_calls"] = crashed and resumed["passed"] and \
        resumed["statuses"] == {"passed": 1} and live_after == live_before and sum(recorded.values()) == live_before
    restored_root = work / "restored" / single.run_id("base4b-grammar")
    restored = restore_cohort(drive_dir, restored_root)
    restore_counter = CountingReference(suite, False)
    with cpu_runtime(plan_workers=1) as runtime:
        run_again = replace(run, root=restored_root)
        again = run_m0_cohort(run_again, suite=suite, runtime=runtime, log=lambda message: None,
                              broker_for=gate_broker("base4b-grammar", project, suite=suite, run=run_again,
                                                     runtime=runtime, counter=restore_counter))
    checks["drive_restore_resumes_without_any_model_call"] = restored is not None and restored["committed"] == 1 and \
        again["passed"] and not restore_counter.calls and replay_run(restored_root, suite)["ok"]

    # 7. Legacy unchanged.
    checks["legacy_profiles_modes_purposes_and_registries_are_unchanged"] = legacy_identity() == before

    details["m0"] = {"scope": m0["scope"]["label"], "cohorts": {key: value["statuses"] for key, value in summaries.items()},
                     "pairs": {mode: item["pairs"] for mode, item in pairs.items()},
                     "model_calls_by_purpose": stats["model_calls_by_purpose"],
                     "recorded_replies": {key: value["recorded_model_calls"] for key, value in summaries.items()},
                     "resume": {"live_calls_before_resume": live_before, "live_calls_after_resume": live_after,
                                "recorded": sum(recorded.values())},
                     "replay_effects": {key: value["effects"] for key, value in replays.items()},
                     "tampered_first_difference": tampered_replay["first_difference"], "torn_field": torn_field}
    details["seconds"] = round(time.monotonic() - started, 3)
    return {"passed": all(checks.values()), "evidence": GATE_EVIDENCE, "checks": checks, "details": details,
            "live_results": "not_run"}


class _RecordingRenderer:
    """Records the keyword arguments the guard forwards (the template must never see ``enable_thinking``)."""

    def __init__(self) -> None:
        self.kwargs: list[dict[str, Any]] = []
        self.tokenizer = None

    def render(self, messages: Any, tools: Any = (), **kwargs: Any) -> str:
        self.kwargs.append(dict(kwargs))
        return json.dumps({"messages": messages, "tools": list(tools)})


__all__ = ["GATE_COHORTS", "GATE_EVIDENCE", "GATE_TASK", "CountingReference", "cpu_runtime", "fake_envelope", "fixture",
           "gate_broker", "legacy_identity", "run_contract_gate"]
