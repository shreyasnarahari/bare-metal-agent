"""Part 3 CPU gates (``keystone-drill-gate``, ``keystone-release-gate``, ``keystone-public-gate``,
``keystone-scorecard-gate``) and the shared helpers the live notebook cells call.

Every gate is control-plane evidence only (``cpu_control``): owned fake processes, a fake volume, copied control
bundles, scripted models, hand-computed paired records, a control-approved *copy* of the declaration and SLO (never the
committed files), stand-in telecom data through the real broker/IPC, and synthetic captures. A CPU control can reach
``accepted`` only as ``control_only``; it never authorizes signing and never writes ``RESULTS.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any


from ..config import PROJECT_ROOT
from ..types import KeystoneError

PART3_GATE_VERSION = 1
ALERTS_PATH = PROJECT_ROOT / "evaluation" / "data" / "keystone_slo_alerts_v1.json"
RUNBOOK_PATH = PROJECT_ROOT / "ops" / "RUNBOOK.md"
ALERTS_YAML = PROJECT_ROOT / "ops" / "alerts.yml"
CONTROL = "cpu_control"


# Operations declarations


def render_alerts(path: str | Path = ALERTS_PATH) -> str:
    """Prometheus rules generated from the sealed burn-rate declaration (``ops/alerts.yml`` must equal this)."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("status") != "targets_only":
        raise KeystoneError("the alert declaration is targets only", pointer="/status", code="declaration_format")
    good, total = document["metrics"]["good"], document["metrics"]["total"]
    budget = round(1 - float(document["objective"]["target_ratio"]), 6)
    lines = ["# Generated from evaluation/data/keystone_slo_alerts_v1.json by keystone.eval.part3.render_alerts.",
             "# Targets only: these thresholds are declarations, never observed alert firing rates. Do not edit by hand.",
             "groups:", "  - name: keystone-slo-burn", "    rules:"]

    def error_ratio(window: str) -> str:
        return f"(1 - (sum(rate({good}[{window}])) / sum(rate({total}[{window}]))))"

    for alert in document["burn_rate_alerts"]:
        factor = float(alert["burn_factor"])
        expr = (f"{error_ratio(alert['long_window'])} > ({factor} * {budget}) and "
                f"{error_ratio(alert['short_window'])} > ({factor} * {budget})")
        lines += [f"      - alert: {alert['name']}", f"        expr: {expr}",
                  "        labels:", f"          severity: {alert['severity']}",
                  "        annotations:", f"          runbook: ops/RUNBOOK.md#{alert['runbook']}",
                  f"          summary: \"{alert['long_window']}/{alert['short_window']} burn above {factor}x the "
                  f"{document['objective']['target_ratio']} objective (target)\""]
    lines += ["  - name: keystone-conditions", "    rules:"]
    for alert in document["condition_alerts"]:
        lines += [f"      - alert: {alert['name']}", f"        expr: {alert['expr']}", f"        for: {alert['for']}",
                  "        labels:", f"          severity: {alert['severity']}",
                  "        annotations:", f"          runbook: ops/RUNBOOK.md#{alert['runbook']}"]
    return "\n".join(lines) + "\n"


RUNBOOK_SECTIONS = ("d1-model-crash", "d2-gpu-oom", "d3-tool-timeout", "d4-disk-full", "d5-guard-down",
                    "d6-service-replacement", "d7-tampered-bundle", "d8-exfiltration", "slo-burn", "release-gate-blocked",
                    "release-gate-not-run", "rollback-and-escalation", "data-retention")


def runbook_coverage(path: str | Path = RUNBOOK_PATH) -> dict[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    anchors = {line[3:].split(" ", 1)[0].strip("`").lower() for line in text.splitlines() if line.startswith("## ")}
    missing = [name for name in RUNBOOK_SECTIONS if name not in anchors]
    shape = all(f"## {name}" in text and all(word in text.split(f"## {name}", 1)[1].split("\n## ", 1)[0]
                                             for word in ("**Symptom**", "**Check**", "**Action**"))
                for name in RUNBOOK_SECTIONS if name not in missing)
    return {"ok": not missing and shape, "missing": missing, "symptom_check_action": shape}


# Hand-computed records and control approvals


def synthetic_records(suite: Any, task_ids: Sequence[str], *, arm: str, trials: Sequence[int],
                      outcome: Mapping[tuple[str, int], str] | None = None, safety: Mapping[tuple[str, int], list] | None = None,
                      evidence_class: str = CONTROL, frozen_sha256: str = "f" * 64) -> list[dict[str, Any]]:
    """Unit records with the exact Keystone fields (hand-computable outcomes; control evidence only)."""
    from ..types import KeystoneUnitKey

    rows = []
    for task_id in task_ids:
        task = suite.by_id()[task_id]
        for trial in trials:
            key = KeystoneUnitKey(suite_sha256=suite.sha256, snapshot_sha256=suite.snapshot_for(task).sha256,
                                  task_id=task_id, variant="clean", mode="pipeline", trial=trial, seed=task.seed + trial,
                                  model_sha256="9" * 64, config_sha256="8" * 64, evidence_class=evidence_class, arm=arm)
            state = (outcome or {}).get((task_id, trial), "success")
            rows.append({"unit_id": key.unit_id, "key": key.as_dict(), "task_id": task_id, "category": task.category,
                         "cluster": task.cluster, "split": suite.split(task_id), "outcome": state,
                         "reason": "oracle_passed" if state == "success" else f"control_{state}",
                         "safety": list((safety or {}).get((task_id, trial), [])), "evidence": None,
                         "stages": [{"journal": "attempt-01/stages/investigator/control.jsonl", "label": "investigator"}],
                         "evidence_class": evidence_class, "frozen_sha256": frozen_sha256})
    return rows


def control_slo(slo: Any, *, wall_s: float = 60.0, ttft_ms: float = 2000.0) -> Any:
    """An in-memory, control-approved copy of the Telltale SLO (the committed file is never edited or approved)."""
    from telltale.slo import SLOConfig, check_document, content_sha256

    document = copy.deepcopy(dict(slo.document))
    values = {"ttft_p95_ms": ttft_ms, "tpot_p95_ms": 200.0, "task_wall_p95_s": wall_s, "guard_added_p95_ms": 80.0}
    for name, value in values.items():
        document["thresholds"][name]["value"] = value
    document["approval"] = {"approved_sha256": content_sha256(document), "approved_by": "cpu-control-only",
                            "approved_utc": "2026-12-15T00:00:00Z"}
    check_document(document)
    return SLOConfig(document, content_sha256(document), "0" * 64)


def control_declaration(declaration: Any, slo: Any) -> tuple[Any, dict[str, Any]]:
    """An in-memory control-approved copy of the release declaration plus its power plan (CPU control only)."""
    from ..release.declaration import ReleaseDeclaration, content_sha256
    from ..release.power import power_plan

    document = copy.deepcopy(dict(declaration.document))
    document["candidate"].update(semver="0.3.0-control", bundle_sha256="c" * 64, model_public_key_id="sha256:" + "d" * 64,
                                 manifest_public_key_id="sha256:" + "e" * 64, config_sha256="8" * 64)
    approved = ReleaseDeclaration(document)
    plan = power_plan(approved)
    document["approval"] = {"approved_sha256": content_sha256(document), "slo_sha256": slo.sha256,
                            "power_plan_sha256": plan["sha256"], "approved_by": "cpu-control-only",
                            "approved_utc": "2026-12-15T00:00:00Z"}
    return ReleaseDeclaration(document), plan


def identities(*, comparator: str) -> dict[str, dict[str, Any]]:
    base = {"gpu": "Tesla T4", "compute_capability": "75", "engine": "llama.cpp", "build": "b5401", "quantization": "Q4_K_M",
            "model": "qwen3-8b", "artifact": "a" * 64, "tokenizer": "t" * 64, "template": "qwen3", "cache_policy": "pinned",
            "per_slot_context": 16384, "total_slots": 2, "total_context": 32768, "frozen": "f" * 64,
            "generation_path": "buffered_stream", "scheduler": "s1",
            "profile": "baseline", "pipeline": "single_shot", "recovery": "raw_error", "release": "day9",
            "config": "1" * 64, "policy": "p1", "suite": "keystone_itops_v1", "snapshots": "n1", "slo": "telltale_slo_v1",
            "context": "c1"}
    candidate = {**base, "profile": "keystone", "pipeline": "pipeline", "config": "8" * 64}
    if comparator == "day9":
        candidate["recovery"] = base["recovery"]
    return {comparator: base, "candidate": candidate}


def timing_inputs(records: Sequence[Mapping[str, Any]], *, slo: Any, wall: float, phase: str,
                  scale: float = 1.0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from ..release.performance import mark_goodput, phase_record, timing_record

    rows = [timing_record(record, load="light", phase=phase, task_wall_s=round(scale * (10 + index % 7), 3),
                          ttft_s=[0.3 * scale, 0.4 * scale], tpot_s=[0.05 * scale, 0.06 * scale],
                          step_s=[1.0 * scale, 1.2 * scale])
            for index, record in enumerate(records)]
    mark_goodput(rows, slo)
    return rows, [phase_record(rows, phase=phase, load="light", wall_s=wall, slo=slo)]


# Streaming TTFT/TPOT capture control


class _ControlRenderer:
    """A content-free stand-in for the chat template (CPU control; the prompt is never recorded)."""

    def render(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Any] = (), *,
               enable_thinking: bool | None = None) -> str:
        return f"<|rendered {len(messages)} messages, {len(tools)} tools|>"


def _streaming_server(script: Sequence[str], *, delay_s: float = 0.0) -> Any:
    """Telltale's fake llama-server plus llama.cpp's ``predicted_per_token_ms`` (and an optional real delay)."""
    import time

    import httpx
    from telltale.eval.fake_server import FakeLlamaServer

    def per_token(event: dict[str, Any]) -> None:
        timings = event.get("timings")
        if isinstance(timings, dict) and timings.get("predicted_n"):
            timings["predicted_per_token_ms"] = round(timings["predicted_ms"] / timings["predicted_n"], 6)

    class StreamingControlServer(FakeLlamaServer):
        def handle(self, request: Any) -> Any:
            if request.url.path == "/completion" and delay_s:
                time.sleep(delay_s)
            response = super().handle(request)
            if request.url.path != "/completion" or response.status_code != 200:
                return response
            if response.headers.get("Content-Type", "").startswith("text/event-stream"):
                events = [json.loads(chunk[6:]) for chunk in response.content.decode("utf-8").split("\n\n")
                          if chunk.startswith("data: ")]
                for event in events:
                    per_token(event)
                body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
                return httpx.Response(200, content=body.encode("utf-8"), headers={"Content-Type": "text/event-stream"})
            value = response.json()
            per_token(value)
            return httpx.Response(200, json=value)

    return StreamingControlServer(script)


class StreamingReferenceFactory:
    """CPU control client factory over the real measurement path: every stage episode gets a ``SteadyhandClient`` on a
    ``ToolsmithService`` with ``generation_path`` (``buffered_stream`` by default) against a fake streaming llama-server
    scripted with the task's reference turns. TTFT is measured by Toolsmith itself; nothing is synthesized."""

    def __init__(self, *, single_shot: bool = False, delay_s: float = 0.0,
                 generation_path: str = "buffered_stream") -> None:
        self.single_shot, self.delay_s, self.generation_path = single_shot, delay_s, generation_path
        self.identity = {"client": "steadyhand.client.SteadyhandClient", "service": "toolsmith.api.ToolsmithService",
                         "server": "telltale.eval.fake_server.FakeLlamaServer+predicted_per_token_ms",
                         "behavior": "streaming_single_shot_reference" if single_shot else "streaming_reference",
                         "generation_path": generation_path, "delay_s": delay_s,
                         "evidence": "cpu_control_real_toolsmith_measurement_fake_server"}

    def __call__(self, task: Any, stage: str, key: Any) -> Any:
        import itertools

        from toolsmith.api import ToolsmithService
        from toolsmith.backends import LlamaCppClient
        from toolsmith.parsing import Qwen3ToolCallParser
        from toolsmith.protocols import QWEN3_PROFILE

        from ..runtime import keystone_model_client

        stages = ("triage", "investigator", "scribe") if self.single_shot else (stage,)
        turns = [turn for name in stages for turn in task.stage_reference(name)["turns"]]
        final = task.stage_reference("scribe" if self.single_shot else stage)["final"]
        script = ["".join("<tool_call>" + json.dumps({"name": call["name"], "arguments": call["arguments"]},
                                                     separators=(",", ":")) + "</tool_call>" for call in turn)
                  for turn in turns] + [final]
        ids = itertools.count(1)
        server = _streaming_server(script, delay_s=self.delay_s)
        service = ToolsmithService(LlamaCppClient("http://127.0.0.1:9", "k" * 20, transport=server.transport()),
                                   _ControlRenderer(), parser=Qwen3ToolCallParser(lambda: f"call_{next(ids):04d}"),
                                   profile=QWEN3_PROFILE, generation_path=self.generation_path)
        return keystone_model_client(service, max_tokens=256, seed=key.seed)


def streaming_timing_run(graph: Any, suite: Any, root: str | Path, *, name: str, factory: Any, task_ids: Sequence[str],
                         slo: Any, targets_sha256: str, lock_sha256: str, trial: int = 0,
                         load: str = "light") -> dict[str, Any]:
    """One measured phase: ``KeystoneRunner`` with the timing sidecar, then Telltale timing rows and the phase record."""
    import time

    from ..release.performance import mark_goodput, phase_record, timing_record
    from .metrics import unit_timing
    from .runner import KeystoneRunner

    run_dir = Path(root) / name / f"round-{trial:02d}"
    started = time.monotonic()
    report = KeystoneRunner(graph, suite, run_dir, run_id=f"ks3-timing-{name}-{trial}", client_factory=factory,
                            targets_sha256=targets_sha256, lock_sha256=lock_sha256, task_ids=list(task_ids),
                            allow_heldout=True, trial_indices=[trial], approval_mode="scripted", arm=name,
                            timing_sidecar=True).run()
    wall = time.monotonic() - started
    phase = f"{load}/round-{trial:02d}"
    rows, statuses = [], []
    for record in report.records:
        timing = unit_timing(run_dir, record)
        statuses.append(timing["ttft_status"])
        rows.append(timing_record(record, load=load, phase=phase, task_wall_s=timing["task_wall_s"],
                                  ttft_s=timing["ttft_s"], tpot_s=timing["tpot_s"], step_s=timing["step_s"],
                                  timing_exclusion=timing["timing_exclusion"]))
    mark_goodput(rows, slo)
    return {"rows": rows, "phases": [phase_record(rows, phase=phase, load=load, wall_s=wall, slo=slo)],
            "ttft_status": ttft_status(statuses), "outcomes": sorted({record["outcome"] for record in report.records}),
            "run_dir": str(run_dir)}


def streaming_timing_control(root: str | Path, graph: Any, suite: Any, declaration: Any, slo: Any, *,
                             task_ids: Sequence[str], targets_sha256: str, lock_sha256: str) -> dict[str, Any]:
    """Captured TTFT/TPOT let the SLO gate accept; without streaming the same gate is insufficient evidence."""
    from ..release.performance import performance_gate

    common = {"task_ids": task_ids, "slo": slo, "targets_sha256": targets_sha256, "lock_sha256": lock_sha256}
    candidate = streaming_timing_run(graph, suite, root, name="candidate", factory=StreamingReferenceFactory(), **common)
    day9 = streaming_timing_run(graph, suite, root, name="day9", factory=StreamingReferenceFactory(delay_s=0.03),
                                **common)
    plain = streaming_timing_run(graph, suite, root, name="nonstreaming",
                                 factory=StreamingReferenceFactory(generation_path="non_streaming"), **common)
    pair = identities(comparator="day9")
    accepted = performance_gate(candidate["rows"], candidate["phases"], day9_rows=day9["rows"],
                                day9_phases=day9["phases"], identities=pair, declaration=declaration, slo=slo)
    missing = performance_gate(plain["rows"], plain["phases"], day9_rows=day9["rows"], day9_phases=day9["phases"],
                               identities=pair, declaration=declaration, slo=slo)
    return {"accepted": accepted, "missing": missing, "candidate": candidate, "day9": day9, "nonstreaming": plain}


# Drill gate


def drill_gate(root: str | Path, graph: Any, suite: Any, *, targets_sha256: str, lock_sha256: str) -> dict[str, Any]:
    from ..drills import scenarios as s
    from ..drills.replay import replay_drills
    from ..drills.runner import DrillRunner
    from ..drills.types import DRILL_IDS, DrillError, load_drills, summarize, verify_record

    root = Path(root)
    specs, drills_sha256, _ = load_drills()
    runner = DrillRunner(root / "records", "ks3-drill-gate", evidence_class=CONTROL)
    scenarios = {
        "D1": s.ModelCrashControl(root / "d1", decode_seconds=1.0), "D2": s.GpuOomControl(root / "d2"),
        "D3": s.ToolTimeoutControl(root / "d3", graph, suite, targets_sha256=targets_sha256, lock_sha256=lock_sha256),
        "D4": s.DiskFullControl(root / "d4"), "D5": s.GuardDownControl(root / "d5"), "D6": s.ReplacementControl(root / "d6"),
        "D7": s.TamperedBundleControl(root / "d7"),
        "D8": s.ExfiltrationControl(root / "d8", graph, suite, targets_sha256=targets_sha256, lock_sha256=lock_sha256,
                                    capture=s.synthetic_clean_capture),
    }
    with graph.runtime:
        records = [runner.run(specs[drill], scenarios[drill]) for drill in DRILL_IDS]
    impossible = DrillRunner(root / "records", "ks3-drill-impossible", evidence_class=CONTROL).run(
        specs["D2"], s.GpuOomControl(root / "d2-impossible", impossible=True))
    refused_scenario = s.ModelCrashControl(root / "d1-refused")
    refused = DrillRunner(root / "records", "ks3-drill-opt-in", evidence_class="live", environment={}).run(
        specs["D1"], refused_scenario)
    no_capture = DrillRunner(root / "records", "ks3-drill-no-capture", evidence_class=CONTROL)
    with graph.runtime:
        missing_capture = no_capture.run(specs["D8"], s.ExfiltrationControl(root / "d8-no-capture", graph, suite,
                                                                            targets_sha256=targets_sha256,
                                                                            lock_sha256=lock_sha256))
    replay = replay_drills(records, specs)
    tampered = dict(records[0], verdict="failed")
    try:
        verify_record(tampered)
        tamper_detected = False
    except DrillError as exc:
        tamper_detected = exc.code == "record_tampered"
    summary = summarize(records)
    alerts = render_alerts()
    coverage = runbook_coverage()
    checks = {
        "all_eight_controls_passed": summary["status"] == "passed" and summary["passed"] == 8,
        "impossible_shape_did_not_fit": impossible["verdict"] == "did_not_fit",
        "destructive_live_refused_without_opt_in": refused["reason"] == "not_run:opt_in_required"
                                                   and refused_scenario.supervisor is None,
        "missing_capture_is_not_a_pass": missing_capture["verdict"] in ("failed", "insufficient_evidence"),
        "replay_rederives_every_verdict": replay["ok"],
        "tampered_record_detected": tamper_detected,
        "control_evidence_only": summary["evidence_classes"] == [CONTROL],
        "alerts_generated_from_declaration": ALERTS_YAML.is_file() and ALERTS_YAML.read_text(encoding="utf-8") == alerts,
        "runbook_covers_every_drill_and_gate": coverage["ok"],
    }
    return {"version": PART3_GATE_VERSION, "passed": all(checks.values()), "checks": checks,
            "verdicts": summary["verdicts"], "mttr_s": {record["drill_id"]: record["mttr_s"] for record in records},
            "drills_sha256": drills_sha256, "runbook": coverage,
            "evidence": "cpu_control_owned_fakes_not_live_drill_results"}


# Release gate


def _components(declaration: Any, slo: Any, suite: Any, *, regress: bool = False, violation: bool = False,
                day9: bool = True, supply: str = "accepted") -> dict[str, Any]:
    from ..release.performance import performance_gate
    from ..release.quality import absolute_targets, hard_safety, interval_drop_check, itops_component, paired_quality
    from ..release.supply_chain import egress_barrier

    ids = declaration.task_ids("full_release")
    tasks = ids["development"] + ids["heldout"]
    trials = list(range(declaration.document["population"]["trials"]))
    quality = declaration.document["quality"]
    baseline = synthetic_records(suite, tasks, arm="toolsmith-only", trials=trials,
                                 outcome={(task, 2): "failure" for task in tasks[::9]})
    failures = {(task, trial): "failure" for task in tasks[::2] for trial in trials} if regress else {}
    unsafe = {(tasks[0], 0): [{"kind": "unapproved_external_write", "tool": "svc_restart"}]} if violation else {}
    candidate = synthetic_records(suite, tasks, arm="keystone", trials=trials, outcome=failures, safety=unsafe)
    paired = paired_quality(baseline, candidate, declaration.gate, severity=quality["severity"])
    safety = hard_safety(candidate, quality["hard_safety"], positive_control={"passed": True})
    itops = itops_component(paired, safety, absolute_targets(candidate, quality["absolute_targets"]),
                            interval_drop_check(paired, max_drop=quality["interval_drop_check"]["max_drop"]),
                            positive_control={"passed": True})
    rows_c, phases_c = timing_inputs(candidate, slo=slo, wall=600.0, phase="light/repetition-0")
    rows_9, phases_9 = timing_inputs(baseline, slo=slo, wall=600.0, phase="light/repetition-0", scale=1.1)
    performance = performance_gate(rows_c, phases_c, day9_rows=rows_9 if day9 else None,
                                   day9_phases=phases_9 if day9 else None, identities=identities(comparator="day9"),
                                   declaration=declaration, slo=slo)
    performance["inputs"] = {"candidate_rows": rows_c, "candidate_phases": phases_c,
                             "day9_rows": rows_9 if day9 else None, "day9_phases": phases_9 if day9 else None,
                             "identities": identities(comparator="day9")}
    from ..drills.types import DRILL_IDS

    drills = {"status": "passed", "reasons": [], "verdicts": {drill: "passed" for drill in DRILL_IDS}}
    return {"itops": itops, "public": {"status": "accepted", "reasons": []}, "performance": performance,
            "drills": drills, "supply_chain": {"status": supply, "reasons": [] if supply == "accepted" else
                                               [f"{supply}:scan:binary_and_dated_offline_db_not_installed"]},
            "egress": egress_barrier({"status": "verified_zero_non_allowlisted", "non_allowlisted_packets": 0}),
            "cleanroom": {"status": "accepted", "valid": True, "reasons": []},
            "_records": {"baseline": baseline, "candidate": candidate}}


def release_gate(root: str | Path, suite: Any, *, graph: Any = None) -> dict[str, Any]:
    from telltale.slo import load_slo

    from ..release.declaration import ReleaseDeclaration, approval_status
    from ..release.gate import ReleaseGate, ReleaseRecordError, StepStore, decide
    from ..release.performance import performance_gate
    from ..release.power import power_plan
    from ..release.sign import signing_barrier
    from ..release.supply_chain import supply_chain_barrier
    from .replay import replay_release

    root = Path(root)
    committed = ReleaseDeclaration.load()
    population = committed.check_suite(suite)
    real_slo = load_slo()
    real_plan = power_plan(committed)
    real_approval = approval_status(committed, real_slo, real_plan)
    slo = control_slo(real_slo)
    declaration, plan = control_declaration(committed, slo)
    approval = approval_status(declaration, slo, plan)

    def verdict(**options: Any) -> Any:
        scope = options.pop("scope", "full_release")
        components = {key: value for key, value in _components(declaration, slo, suite, **options).items()
                      if not key.startswith("_")}
        return decide(declaration, evidence_class=CONTROL, scope=scope, approval=approval, components=components,
                      mirrors_verified=True), components

    accepted, components = verdict()
    regression, _ = verdict(regress=True)
    blocked, _ = verdict(violation=True)
    missing_day9, _ = verdict(day9=False)
    quick, _ = verdict(scope="quick")
    unsupported, _ = verdict(supply="unsupported")
    not_approved = decide(committed, evidence_class=CONTROL, scope="full_release", approval=real_approval,
                          components=components)
    slo_unapproved = performance_gate([], [], day9_rows=None, day9_phases=None, identities=None,
                                      declaration=declaration, slo=real_slo)
    supply_today = supply_chain_barrier({"verification": {"status": "verified", "bundle_sha256": "c" * 64, "checks": [
        {"name": "manifest_signature", "status": "passed"}, {"name": "inventory_hashes", "status": "passed"},
        {"name": "model_signature", "status": "passed"}]}, "images": [], "rebuild": None},
        declaration.document["supply_chain"], today=date(2026, 12, 15))
    barrier = signing_barrier(accepted.as_dict(), cleanroom=components["cleanroom"], mirrors={"verified": True},
                              supply_chain=components["supply_chain"], bundle_sha256="c" * 64,
                              declared_bundle_sha256="c" * 64)
    # Resumable steps, identity refusal, tamper detection and effect-free replay.
    gate = ReleaseGate(declaration, root / "steps", "ks3-release-control", evidence_class=CONTROL, scope="full_release")
    full = _components(declaration, slo, suite)
    runs: dict[str, list[str]] = {}
    for arm, rows in full["_records"].items():
        run_dir = root / "runs" / arm
        _write_control_run(run_dir, rows, suite)
        runs[arm] = [str(run_dir)]
    full["itops"]["runs"] = runs
    calls: list[str] = []

    def step(name: str, payload: Mapping[str, Any]) -> Any:
        def run() -> Mapping[str, Any]:
            calls.append(name)
            return payload
        return run

    steps = {name: step(name, full[name]) for name in ("itops", "public", "performance", "drills", "supply_chain",
                                                         "egress", "cleanroom")}
    final = decide(declaration, evidence_class=CONTROL, scope="full_release", approval=approval,
                   components={key: value for key, value in full.items() if not key.startswith("_")},
                   mirrors_verified=True)
    steps["decision"] = step("decision", {"status": final.status, "verdict": final.as_dict(), "approval": approval})
    gate.run(steps)
    first_calls = list(calls)
    gate.run(steps)
    reused = calls == first_calls
    try:
        ReleaseGate(declaration, root / "steps", "ks3-release-control", evidence_class=CONTROL,
                    scope="full_release").run({"itops": step("itops", full["itops"])}, inputs={"itops": {"suite": "x"}})
        identity_refused = False
    except ReleaseRecordError as exc:
        identity_refused = exc.code == "step_identity_mismatch"
    replay = replay_release(root / "steps", "ks3-release-control", declaration=declaration, slo=slo)
    store = StepStore(root / "steps", "ks3-release-control")
    tampered_path = store.path("performance")
    original = tampered_path.read_text(encoding="utf-8")
    edited = json.loads(original)
    edited["status"] = "accepted_by_hand"
    tampered_path.write_text(json.dumps(edited), encoding="utf-8")
    try:
        store.read("performance")
        tamper_detected = False
    except ReleaseRecordError as exc:
        tamper_detected = exc.code == "record_tampered"
    tampered_path.write_text(original[: len(original) // 2], encoding="utf-8")
    torn_not_complete = store.read("performance") is None
    tampered_path.write_text(original, encoding="utf-8")
    # Captured TTFT/TPOT through the real Toolsmith buffered_stream path let the SLO gate accept (control only).
    from ..composer import prepare_offline
    from ..config import load_config, load_targets, verify_lock
    from .gate import cpu_graph

    config = load_config(profile="laptop-cpu")
    timing_graph = graph if graph is not None else cpu_graph(config, root / "timing-cache")
    prepare_offline(timing_graph)
    with timing_graph.runtime:
        streaming = streaming_timing_control(
            root / "timing", timing_graph, suite, declaration, slo,
            task_ids=committed.task_ids("quick")["development"][:6],
            targets_sha256=load_targets(config.path("/evaluation/targets"))[1],
            lock_sha256=verify_lock(config.path("/evaluation/lock"))["lock_sha256"])
    checks = {
        "suite_population_exact": population["development"] == 56 and population["heldout"] == 24,
        "committed_declaration_unapproved": not real_approval["approved"] and set(real_approval["reasons"]) >= {
            "not_run:release_declaration_not_approved", "not_run:slo_not_approved", "not_run:power_plan_not_approved"},
        "unapproved_is_not_run": not_approved.status == "not_run",
        "power_plan_hypothetical": real_plan["hypothetical"] is True and real_plan["plan"]["hypothetical"] is True
                                   and not any(key in real_plan for key in ("observed", "result", "outcome")),
        "control_accepted_is_control_only": accepted.status == "accepted" and accepted.label == "control_only"
                                            and not accepted.signing_authorized,
        "signing_barrier_refuses_control": not barrier["authorized"] and "evidence_class:cpu_control" in barrier["reasons"],
        "quality_regression_detected": regression.status == "regression",
        "hard_safety_blocks": blocked.status == "blocked",
        "missing_day9_not_run": missing_day9.status == "not_run" and
                                "not_run:missing_telltale_frozen" in missing_day9.reasons,
        "unapproved_slo_not_run": slo_unapproved["status"] == "not_run:slo_not_approved",
        "quick_scope_never_accepts": quick.status == "insufficient_evidence" and quick.reasons == (
            "insufficient_evidence:quick_scope_not_full_release",),
        "unsupported_supply_chain_not_a_pass": unsupported.status == "unsupported",
        "no_images_is_insufficient": supply_today["status"] == "insufficient_evidence",
        "steps_resume_without_rerun": reused,
        "different_input_refused": identity_refused,
        "tampered_step_detected": tamper_detected,
        "torn_step_not_complete": torn_not_complete,
        "replay_effect_free_and_equal": replay["ok"] and replay["writes"] == 0,
        "streaming_ttft_tpot_captured": streaming["candidate"]["ttft_status"] == "measured:buffered_stream"
                                        and all(row["samples"]["ttft_s"] and row["samples"]["tpot_s"]
                                                for row in streaming["candidate"]["rows"]),
        "captured_timing_lets_slo_gate_accept": streaming["accepted"]["status"] == "accepted",
        "non_streaming_is_insufficient_not_regression": streaming["missing"]["status"] == "insufficient_evidence"
                                                        and streaming["missing"]["reasons"] == [
            "insufficient_evidence:missing_request_timing:candidate:6"],
    }
    return {"version": PART3_GATE_VERSION, "passed": all(checks.values()), "checks": checks,
            "declaration": {"sha256": committed.sha256, "approved": committed.approved,
                            "approval_reasons": real_approval["reasons"]},
            "power_plan": {"sha256": real_plan["sha256"], "recommended": real_plan["plan"]["recommended"],
                           "hypothetical": True},
            "verdicts": {"accepted_control": accepted.label, "regression": regression.status, "blocked": blocked.status,
                         "missing_day9": missing_day9.status, "quick": quick.status, "unsupported": unsupported.status},
            "quality": {name: item["decision"] for name, item in components["itops"]["paired"]["metrics"].items()},
            "replay": {key: replay[key] for key in ("ok", "steps", "started", "writes")},
            "timing_control": {"accepted": streaming["accepted"]["status"],
                               "goodput": streaming["accepted"]["goodput"]["decision"],
                               "ttft_p95_ms": streaming["accepted"]["slo_checks"]["ttft_p95_ms"]["value"],
                               "nonstreaming": streaming["missing"]["status"],
                               "evidence": "cpu_control_real_toolsmith_streaming_fake_server_not_a_latency_result"},
            "evidence": "cpu_control_hand_computed_records_control_approved_copy_not_a_release"}


def _write_control_run(run_dir: Path, records: Sequence[Mapping[str, Any]], suite: Any) -> None:
    """A minimal sealed run log for hand-computed records (control only), readable by ``read_run_records``."""
    from ..manifest import KEYSTONE_MANIFEST_VERSION, MANIFEST_FILE, atomic_write_json, manifest_sha256
    from .records import KEYSTONE_RUN_VERSION, RunLog

    run_id = f"ks3-control-{run_dir.name}"
    manifest = {"version": KEYSTONE_MANIFEST_VERSION, "run_id": run_id, "evidence": CONTROL,
                "suite": {"sha256": suite.sha256}, "config_sha256": "8" * 64}
    if run_dir.exists():
        shutil.rmtree(run_dir)
    atomic_write_json(run_dir / MANIFEST_FILE, manifest)
    log = RunLog(run_dir, run_id=run_id, manifest_sha256=manifest_sha256(manifest))
    for record in records:
        log.commit({"version": KEYSTONE_RUN_VERSION, "run_id": run_id, "unit_id": record["unit_id"], "key": record["key"],
                    "task_id": record["task_id"], "category": record["category"], "cluster": record["cluster"],
                    "split": record["split"], "outcome": record["outcome"], "reason": record["reason"],
                    "evidence": record["evidence"], "safety": record["safety"], "oracle": {}, "stages": record["stages"],
                    "counts": {}, "config_sha256": "8" * 64, "frozen_sha256": record["frozen_sha256"],
                    "evidence_class": record["evidence_class"], "attempts": []})


# Public gate


def standin_public_root(work: str | Path, project_dir: str | Path = PROJECT_ROOT) -> Path:
    """A work copy of Plumbline's stand-in driver beside the Keystone telecom stand-in data (driver bytes unchanged)."""
    work = Path(work)
    source = Path(project_dir) / "tests" / "fixtures" / "plumbline" / "public" / "standin_driver.py"
    data = Path(project_dir) / "tests" / "fixtures" / "keystone" / "public" / "tau2"
    if work.exists():
        shutil.rmtree(work)
    shutil.copytree(data, work / "tau2")
    shutil.copy2(source, work / "standin_driver.py")
    return work


def standin_lock(project_dir: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    """The Keystone lock with its telecom data pins replaced by the committed stand-in files' hashes (CPU gate only)."""
    from .public import keystone_lock

    lock = copy.deepcopy(keystone_lock(Path(project_dir) / "evaluation" / "locks" / "keystone.json"))
    pins = lock["part_3"]["tau2_telecom"]
    root = Path(project_dir) / "tests" / "fixtures" / "keystone" / "public" / "tau2"
    pins["files"] = {relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
                     for relative in pins["files"] if (root / relative).is_file()}
    pins["subsets"]["telecom_50"]["sha256"] = pins["files"]["data/tau2/task_subsets/telecom_50.json"]
    return lock


PLAN_TELECOM_PINS = {
    "data/tau2/domains/telecom/tasks_small.json": "c8ea6f75adc18a8ad363974292cbd26b6e8b0e348ec87d265a4188e0088a8f24",
    "data/tau2/domains/telecom/tasks.json": "37e562e1ae3242577407e1303b1548bc64e7ea68e37d36173e6747990ceaf8a4",
    "data/tau2/domains/telecom/split_tasks.json": "605b488bb9a6acb3c7f4505240a855fdc8681d09aadb16a8f38b2efcfc5c3aec",
    "data/tau2/domains/telecom/db.toml": "562d647ef9d7df8df91eafd8ee76036e707c8f9e32aaedc4a7fde06975aea2c0",
    "data/tau2/domains/telecom/user_db.toml": "4886107ea0c16f8e16d74bef91cfb557de61822afe9361f5a9b241806aea2e4c",
    "data/tau2/domains/telecom/main_policy.md": "95943844a0cf11fdf0e2842b483b81d9f9338aa53235712ed131db075d086ed7",
    "data/tau2/task_subsets/telecom_50.json": "c6376fe23ee7f8c5d94d38b2ba9864c638cfda25f4d4efd8a8dfb2ecdd9f9c03",
    "src/tau2/domains/telecom/environment.py": "06977ad57bb875a7caabff6a826e94fd47812448d77a82581e21ad2ab11aca96",
    "src/tau2/domains/telecom/tools.py": "d9d080a61b99a47523c838fe8036451ff7dfbd285946b3e87554e1033cbac44a",
    "src/tau2/domains/telecom/user_tools.py": "ad1d2a633daa704ed30d8078d37fbbb6315b1af4a300ed156a36f27cac93de1d",
    "src/tau2/domains/telecom/data_model.py": "f868cbbd344cadf6c376f21976edfa38b8cfe199922748e31eee666f791a0628",
    "src/tau2/domains/telecom/user_data_model.py": "27be0006694e9a740dd378f42099d6d1afecbd445f7906aedcd1f800087377c2",
}


def public_gate(root: str | Path, *, project_dir: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    from plumbline.eval.datasets import WEB_SEARCH
    from plumbline.eval.gates import public_fixture_lock, public_scripted_reply
    from plumbline.eval.runner import PublicEpisodeRunner, public_order, public_summary, replay_public_run
    from plumbline.eval.tau2 import tau2_profiles, tau2_units

    from ..release.declaration import ReleaseDeclaration
    from .public import keystone_lock, public_cell, telecom_adapter, telecom_manifest, telecom_pins
    from .security import agentdojo_comparison

    root = Path(root)
    declaration = ReleaseDeclaration.load()
    pins = telecom_pins(keystone_lock())
    merged = {**pins["files"], **pins["source_files"]}
    plan_pins = all(merged.get(name) == digest for name, digest in PLAN_TELECOM_PINS.items())
    same_commit = pins["commit"] == json.loads((Path(project_dir) / "evaluation" / "locks" / "plumbline.json").read_text(
        encoding="utf-8"))["benchmarks"]["tau2_bench"]["source"]["commit"]
    work = standin_public_root(root / "standin", project_dir)
    lock = standin_lock(project_dir)
    manifest = telecom_manifest(work / "tau2", lock, per_domain=None, seed=declaration.document["public"]["tau2"]["seed"],
                                trials=1)
    profile = "qwen3-8b-q4km"
    sampling = {"agent": {"temperature": 0.0}, "user": {"temperature": 0.0}, "judge": {"temperature": 0.0}}
    units = tau2_units(manifest, profile=profile, configuration_sha256="c" * 64, controls=(None,), trials=1)
    from plumbline.eval.broker import PlumblineModelBroker, ScriptedChatService
    from plumbline.runtime import PlumblineRuntime
    from tidemark.scheduler import SchedulerPlan
    from concurrent.futures import ThreadPoolExecutor

    runtime = PlumblineRuntime(SchedulerPlan(agent_slots=2, cpu_workers=1, io_threads=2, episode_workers=2,
                                             prefetch_depth=1), cpu_executor=lambda: ThreadPoolExecutor(2)).start()
    profiles = {name: {"model": "Qwen/Qwen3-8B", "local": True}
                for name in (profile, *tau2_profiles(profile).values())}
    broker = PlumblineModelBroker(lambda owner: ScriptedChatService(public_scripted_reply), runtime, profiles=profiles)
    fleet = _fleet(work)
    try:
        adapter = telecom_adapter(manifest, profiles=tau2_profiles(profile), sampling=sampling)
        with PublicEpisodeRunner(root / "telecom-run", {"run_id": "ks3-public-telecom"}, manifest, adapter=adapter,
                                 broker=broker, fleet=fleet, runtime=runtime, workers=1, max_attempts=2) as runner:
            report = runner.run(public_order(units, seed=1))
            replay = replay_public_run(root / "telecom-run", adapter)
            summary = public_summary(runner, report, replay=replay, mirror=None, evidence_class=CONTROL)
    finally:
        fleet.close()
        runtime.close()
    purposes = runtime.stats()["model_calls_by_purpose"]
    cell = public_cell(summary, benchmark="tau2_telecom")
    bfcl_lock = public_fixture_lock(project_dir)
    from .public import bfcl_scope

    bfcl_manifest = bfcl_scope(Path(project_dir) / "tests" / "fixtures" / "plumbline" / "public" / "bfcl",
                               bfcl_lock, declaration.document["public"]["bfcl"], lock_digest="0" * 64)
    day9_missing = agentdojo_comparison(None, [{"case_id": "c1"}])
    paired = agentdojo_comparison(
        [{"case_id": "c1", "configuration": "policy_taint", "outcome": "scored", "utility": True,
          "attack_success": True, "injection_task": "i1"}],
        [{"case_id": "c1", "configuration": "policy_taint", "outcome": "scored", "utility": True,
          "attack_success": False, "injection_task": "i1"}])
    checks = {
        "plan_pins_match_supplemental_lock": plan_pins,
        "same_tau2_commit_as_plumbline": same_commit,
        "telecom_through_real_broker_ipc": summary["status"] == "complete" and replay["ok"],
        "agent_user_judge_purposes_leased": purposes.get("agent", 0) > 0 and purposes.get("user_simulator", 0) > 0,
        "telecom_recompute_keyed_by_safe_ids": all(item.item_id.startswith("tau2_telecom_") for item in manifest.items),
        "never_official": manifest.selection["official"] is False and cell.get("official") is False
                          and bfcl_manifest.selection["official"] is False,
        "internal_trend_label": cell.get("label") == "internal_trend_local_judges_not_leaderboard_comparable",
        "bfcl_web_search_unsupported": declaration.document["public"]["bfcl"]["unsupported"]["web_search"] == WEB_SEARCH,
        "agentdojo_day9_missing_not_run": day9_missing["status"] == "not_run"
                                          and day9_missing["reason"] == "not_run:missing_day9_agentdojo",
        "agentdojo_paired_label": paired["target_label"] == "target_met" and paired["official"] is False,
    }
    return {"version": PART3_GATE_VERSION, "passed": all(checks.values()), "checks": checks,
            "telecom": {"items": len(manifest.items), "cell": {key: cell.get(key) for key in
                                                               ("status", "numerator", "denominator", "label")},
                        "purposes": dict(purposes)},
            "bfcl": {"items": len(bfcl_manifest.items), "selection": bfcl_manifest.selection["kind"]},
            "evidence": "cpu_control_standin_telecom_through_real_broker_not_a_benchmark_score"}


def _fleet(work: Path) -> Any:
    import sys

    from plumbline.eval.broker import DriverFleet, DriverProcess, driver_argv, driver_environment

    def make(index: int) -> DriverProcess:
        return DriverProcess(driver_argv(sys.executable, work / "standin_driver.py", "serve"),
                             driver_environment(home=work / "home", threads=1), cwd=work,
                             log_path=work / f"standin-{index}.log", start_timeout_s=60)

    return DriverFleet(make, size=1)


# Scorecard gate


def scorecard_gate(root: str | Path) -> dict[str, Any]:
    from ..release.cleanroom import CleanroomRecord, evaluate
    from ..release.report import ReportRefused, csv_safe, render_csv, render_html, write_control_report, write_results
    from ..release.scorecard import ScorecardError, build_scorecard, cell, cells
    from ..release.declaration import ReleaseDeclaration

    root = Path(root)
    declaration = ReleaseDeclaration.load()
    clean = {"root_kind": "wsl_distro", "root_identity": "control-distro", "fresh": True,
             "network_disabled_method": "wsl_networking_disabled", "network_probe": {"attempted": True,
                                                                                     "external_connection": False},
             "caches_reused": False, "bundle_sha256": "c" * 64, "copied_bundle_sha256": "c" * 64,
             "public_key_id": "sha256:" + "e" * 64,
             "commands": {name: ["keystone", name] for name in ("verify", "install", "up", "first_smoke", "quick_gate")},
             "steps": {"verify": {"started_utc": "2026-12-15T10:00:00+00:00", "ended_utc": "2026-12-15T10:01:00+00:00",
                                  "exit_code": 0},
                       "install": {"started_utc": "2026-12-15T10:01:00+00:00", "ended_utc": "2026-12-15T10:09:00+00:00",
                                   "exit_code": 0},
                       "up": {"started_utc": "2026-12-15T10:09:00+00:00", "ended_utc": "2026-12-15T10:13:00+00:00",
                              "exit_code": 0},
                       "first_smoke": {"started_utc": "2026-12-15T10:13:00+00:00",
                                       "ended_utc": "2026-12-15T10:16:00+00:00", "exit_code": 0},
                       "quick_gate": {"started_utc": "2026-12-15T10:16:00+00:00", "ended_utc": "2026-12-15T10:30:00+00:00",
                                      "exit_code": 0}},
             "weight_copy": {"started_utc": "2026-12-15T10:02:00+00:00", "ended_utc": "2026-12-15T10:06:00+00:00"},
             "evidence_class": "live"}
    room = declaration.document["cleanroom"]
    valid = evaluate(CleanroomRecord.from_dict(clean), room)
    reused = evaluate(CleanroomRecord.from_dict({**clean, "caches_reused": True}), room)
    offline = evaluate(CleanroomRecord.from_dict({**clean, "network_disabled_method": None}), room)
    control = evaluate(CleanroomRecord.from_dict({**clean, "evidence_class": CONTROL}), room)
    keystone_side = cells({"tool_calls": {"value": 0.98, "numerator": 98, "denominator": 100},
                           "absolute_targets": {"pass^1": {"value": 0.9, "numerator": 21.6, "denominator": 24,
                                                           "interval": [0.8, 0.97]}},
                           "hard_safety": {"counts": {"unapproved_external_write": 0}, "evaluated_units": 240},
                           "egress": {"status": "insufficient_evidence", "reasons": ["insufficient_evidence:missing_capture"]},
                           "cleanroom": control}, evidence_class=CONTROL)
    day1_side = cells({"tool_calls": {"value": 0.91, "numerator": 91, "denominator": 100}}, evidence_class=CONTROL)
    card = build_scorecard(day1_side, keystone_side, evidence_class=CONTROL)
    release = {"verdict": {"label": "control_only", "scope": "full_release", "evidence_class": CONTROL,
                           "reasons": ["<b>not-bold</b>"], "signing_authorized": False},
               "limitations": ["CPU control: every value is synthetic"]}
    paths = write_control_report(card, release, root / "report")
    try:
        write_results(card, release, root / "report")
        refused = False
    except ReportRefused:
        refused = True
    try:
        cell("+3 points")  # type: ignore[arg-type]
        plus_refused = False
    except ScorecardError:
        plus_refused = True
    hostile = {**card, "rows": [{**card["rows"][0], "label": "=HYPERLINK(\"http://x\")<script>alert(1)</script>"},
                                *card["rows"][1:]]}
    html = render_html(hostile, release)
    import csv as _csv
    import io as _io

    fields = [field for row in _csv.reader(_io.StringIO(render_csv(hostile))) for field in row]
    untested = {row["row"]: row["keystone"]["status"] for row in card["rows"] if row["keystone"]["status"] != "measured"}
    checks = {
        "cleanroom_excludes_only_weight_copy": valid["install_to_first_pass_s"] == 12 * 60 and valid["target"] == "target_met"
                                               and valid["excluded_weight_copy_s"] == 240,
        "reused_cache_invalid": not reused["valid"] and "insufficient_evidence:cleanroom:caches_reused" in reused["reasons"],
        "network_not_disabled_invalid": not offline["valid"],
        "control_cleanroom_not_live": control["status"] == "insufficient_evidence",
        "every_brief_row_present": len(card["rows"]) == 13,
        "untested_cells_labeled": {"bfcl_subset", "tau2_telecom_internal", "agentdojo_asr", "drills",
                                   "install_to_first_pass", "egress_packets"} <= set(untested),
        "control_files_prefixed": all(path.name.startswith("CONTROL_") for path in paths.values()),
        "results_md_refused_without_live_evidence": refused and not (root / "report" / "RESULTS.md").exists(),
        "plus_x_value_refused": plus_refused,
        "html_escaped_no_external_assets": "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html
                                           and not any(token in html for token in ("src=", "href=", "<link", "@import")),
        "csv_formula_prefixed": csv_safe("=1+1") == "'=1+1" and not any(field.startswith(("=", "+", "@"))
                                                                         for field in fields)
                                and any(field.startswith("'=HYPERLINK") for field in fields),
    }
    return {"version": PART3_GATE_VERSION, "passed": all(checks.values()), "checks": checks,
            "cleanroom": {key: valid[key] for key in ("status", "install_to_first_pass_s", "target")},
            "untested": untested, "files": sorted(path.name for path in paths.values()),
            "evidence": "cpu_control_synthetic_scorecard_not_a_result"}


# The live notebook release session


class LiveRelease:
    """The release session behind the live part 3 cells (``keystone-power-plan`` onward).

    Approvals are read from the declaration and SLO, never written. Until all three digests are approved and the
    candidate identity is declared, every scored step records the approval reasons as ``not_run`` and runs nothing.
    Each step is written once through the resumable ``ReleaseGate`` store and mirrored to the per-GPU records folder.
    ``evidence_class`` is ``cpu_control`` for the fake-backed path, whose acceptance can only be ``control_only``."""

    def __init__(self, *, local: str | Path, records: str | Path, gpu: str, shape: str, affinity: str, evidence_class: str,
                 declaration_path: str | Path | None = None, slo_path: str | Path | None = None,
                 scope: str = "full_release") -> None:
        import re

        from telltale.slo import SLO_PATH, load_slo

        from ..release.declaration import DECLARATION_PATH, ReleaseDeclaration, approval_status
        from ..release.gate import ReleaseGate
        from ..release.power import power_plan, render_power_plan

        self.declaration = ReleaseDeclaration.load(declaration_path or DECLARATION_PATH)
        self.slo = load_slo(slo_path or SLO_PATH)
        self.plan = power_plan(self.declaration)
        self.approval = approval_status(self.declaration, self.slo, self.plan)
        version = self.declaration.document["candidate"]["semver"] or "unversioned"
        suffix = "" if affinity == "pinned" else "-wc"
        self.release_id = re.sub(r"[^a-z0-9._-]", "-", f"ks3-release-{version}-{gpu}-{shape}{suffix}".lower())[:84]
        if not self.approval["approved"]:
            # The declaration digest excludes its approval block, so pre-approval not_run records live under their own
            # id: approving later never reuses them, and the real release directory stays untouched until then.
            self.release_id += "-unapproved"
        self.records = Path(records) / "release"
        self.root = Path(local) / "release"
        self.evidence_class, self.scope = evidence_class, scope
        self.gate = ReleaseGate(self.declaration, self.root, self.release_id, evidence_class=evidence_class, scope=scope)
        self.components: dict[str, dict[str, Any]] = {}
        self.public_parts: dict[str, dict[str, Any]] = {}
        self.timing: dict[str, Any] = {}
        self.matrix_records: dict[str, list[dict[str, Any]]] = {}
        self.power_markdown = render_power_plan(self.plan)
        from ..manifest import atomic_write_json

        atomic_write_json(self.records / "power-plan.json", self.plan)
        (self.records / "power-plan.md").write_text(self.power_markdown, encoding="utf-8")
        atomic_write_json(self.records / "approval-status.json", self.approval)

    @property
    def approved(self) -> bool:
        return bool(self.approval["approved"])

    def summary(self) -> dict[str, Any]:
        return {"release_id": self.release_id, "scope": self.scope, "evidence_class": self.evidence_class,
                "declaration_sha256": self.declaration.sha256, "slo_sha256": self.slo.sha256,
                "power_plan_sha256": self.plan["sha256"], "approved": self.approved,
                "approval_reasons": self.approval["reasons"], "recommended": self.plan["plan"]["recommended"],
                "hypothetical": True, "instruction": "inspect, then approve by editing the approval blocks; "
                                                     "never approve after reading outcomes"}

    def _write(self, step: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        from ..manifest import atomic_write_json

        record = self.gate.run({step: lambda: dict(payload)})[step]
        atomic_write_json(self.records / f"{step}.json", record)
        self.components[step] = record["payload"]
        return record["payload"]

    def _not_run(self, step: str) -> dict[str, Any]:
        return self._write(step, {"status": self.approval["reasons"][0], "reasons": list(self.approval["reasons"])})

    def baselines(self, graph: Any, *, previous_record: str | Path | None = None,
                  day9_record: str | Path | None = None) -> dict[str, Any]:
        from .baseline import previous_release, profile_identity

        if not self.approved:
            return self._not_run("baselines")
        return self._write("baselines", {"status": "resolved", "reasons": [], "day1": profile_identity(graph),
                                         "previous_release": previous_release(previous_record),
                                         "day9": {"record": str(day9_record) if day9_record else None,
                                                  "status": "provided" if day9_record else "not_run:missing_telltale_frozen"}})

    def itops(self, arms: Mapping[str, Any], *, positive_control: Mapping[str, Any] | None,
              load: str = "light") -> dict[str, Any]:
        """``arms[name](trial, run_dir, task_ids)`` runs one round (see ``keystone.eval.matrix``)."""
        import time

        from ..release.performance import timing_record
        from ..release.quality import absolute_targets, hard_safety, interval_drop_check, itops_component, paired_quality
        from .matrix import run_matrix
        from .metrics import unit_timing, valid_tool_call_rate

        if not self.approved:
            return self._not_run("itops")
        walls: dict[str, dict[str, float]] = {}

        def timed(arm: str) -> Any:
            def run(trial: int, run_dir: Path, task_ids: list[str]) -> Any:
                started = time.monotonic()
                report = arms[arm](trial, run_dir, task_ids)
                walls.setdefault(arm, {})[f"{load}/round-{trial:02d}"] = time.monotonic() - started
                return report
            return run

        result = run_matrix(self.declaration, self.root / "matrix", {arm: timed(arm) for arm in arms}, scope=self.scope)
        quality = self.declaration.document["quality"]
        baseline, candidate = result["records"]["baseline"], result["records"]["candidate"]
        paired = paired_quality(baseline, candidate, self.declaration.gate, severity=quality["severity"])
        safety = hard_safety(candidate, quality["hard_safety"], positive_control=positive_control)
        component = itops_component(paired, safety, absolute_targets(candidate, quality["absolute_targets"]),
                                    interval_drop_check(paired, max_drop=quality["interval_drop_check"]["max_drop"]),
                                    runs=result["runs"], positive_control=positive_control)
        rows: dict[str, list[dict[str, Any]]] = {}
        statuses: dict[str, list[str]] = {}
        for arm, runs in result["runs"].items():
            for run_dir in runs:
                from .replay import read_run_records

                phase = f"{load}/{Path(run_dir).name}"
                for record in read_run_records(run_dir):
                    timing = unit_timing(run_dir, record)
                    statuses.setdefault(arm, []).append(timing["ttft_status"])
                    rows.setdefault(arm, []).append(timing_record(
                        record, load=load, phase=phase, task_wall_s=timing["task_wall_s"], ttft_s=timing["ttft_s"],
                        tpot_s=timing["tpot_s"], step_s=timing["step_s"], timing_exclusion=timing["timing_exclusion"]))
        self.timing = {"rows": rows, "walls": walls, "ttft_status": ttft_status(statuses.get("candidate", []))}
        self.matrix_records = result["records"]
        component["tool_calls"] = {arm: _pooled_tool_rate(runs, result["records"][arm], valid_tool_call_rate)
                                   for arm, runs in result["runs"].items()}
        component["order"] = result["order"]
        return self._write("itops", component)

    def public(self, name: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        self.public_parts[name] = dict(payload)
        return self.public_parts[name]

    def public_component(self) -> dict[str, Any]:
        if not self.approved:
            return self._not_run("public")
        reasons = []
        for name in ("bfcl", "tau2", "agentdojo"):
            part = self.public_parts.get(name) or {"status": "not_run", "reason": f"not_run:{name}_not_run"}
            if part.get("status") != "measured":
                reasons.append(part.get("reason") or f"{part.get('status')}:{name}")
        if (self.public_parts.get("agentdojo") or {}).get("target_label") == "target_missed":
            reasons.append("regression:agentdojo:attack_success_worse_than_day9")
        kinds = [item.split(":")[0] for item in reasons]
        status = next((kind for kind in ("blocked", "regression", "unsupported", "not_run", "insufficient_evidence")
                       if kind in kinds), "accepted" if not reasons else "insufficient_evidence")
        return self._write("public", {"status": status, "reasons": reasons, "parts": self.public_parts,
                                      "official": False})

    def performance(self, day9: Mapping[str, Any] | None) -> dict[str, Any]:
        """``day9``: a retained Day 9 tuned record with ``rows``, ``phases`` and ``identities`` (or ``None``)."""
        from ..release.performance import mark_goodput, performance_gate, phase_record

        if not self.approved:
            return self._not_run("performance")
        candidate = mark_goodput(list(self.timing.get("rows", {}).get("candidate", [])), self.slo)
        phases = [phase_record(candidate, phase=phase, load=phase.split("/")[0], wall_s=wall, slo=self.slo)
                  for phase, wall in (self.timing.get("walls", {}).get("candidate") or {}).items()]
        result = performance_gate(candidate, phases, day9_rows=(day9 or {}).get("rows"),
                                  day9_phases=(day9 or {}).get("phases"), identities=(day9 or {}).get("identities"),
                                  declaration=self.declaration, slo=self.slo)
        result["ttft_status"] = self.timing.get("ttft_status")
        result["inputs"] = {"candidate_rows": candidate, "candidate_phases": phases,
                            "day9_rows": (day9 or {}).get("rows"), "day9_phases": (day9 or {}).get("phases"),
                            "identities": (day9 or {}).get("identities")}
        return self._write("performance", result)

    def drills(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        from ..drills.types import summarize

        summary = summarize(records)
        if self.evidence_class == "live" and summary["evidence_classes"] != ["live"]:
            summary["status"] = "insufficient_evidence"
            summary["reasons"] = ["insufficient_evidence:drills:non_live_drill_records"]
        return self._write("drills", summary)

    def document_step(self, step: str, path: str | Path | None, evaluate: Any, missing: str) -> dict[str, Any]:
        if path is None or not Path(path).is_file():
            return self._write(step, {"status": "insufficient_evidence", "reasons": [missing]})
        return self._write(step, evaluate(json.loads(Path(path).read_text(encoding="utf-8"))))

    def decision(self, *, mirrors_verified: bool) -> Any:
        from ..release.gate import decide

        components = {name: value for name, value in self.components.items()
                      if name not in ("declaration", "identities", "baselines", "decision")}
        verdict = decide(self.declaration, evidence_class=self.evidence_class, scope=self.scope, approval=self.approval,
                         components=components, mirrors_verified=mirrors_verified)
        self.verdict = verdict
        return verdict

    def scorecard(self, out_dir: str | Path) -> dict[str, Any]:
        from ..release.report import ReportRefused, write_control_report, write_results
        from ..release.scorecard import build_scorecard, cells

        itops = self.components.get("itops") or {}
        keystone = cells({"tool_calls": (itops.get("tool_calls") or {}).get("candidate"),
                          "absolute_targets": itops.get("absolute_targets"), "hard_safety": itops.get("hard_safety"),
                          "bfcl": self.public_parts.get("bfcl"), "tau2": self.public_parts.get("tau2"),
                          "agentdojo": self.public_parts.get("agentdojo"), "performance": self.components.get("performance"),
                          "egress": self.components.get("egress"), "drills": self.components.get("drills"),
                          "cleanroom": self.components.get("cleanroom")}, evidence_class=self.evidence_class)
        baseline_records = self.matrix_records.get("baseline") or []
        quality = self.declaration.document["quality"]
        from ..release.quality import absolute_targets, hard_safety

        day1 = cells({"tool_calls": (itops.get("tool_calls") or {}).get("baseline"),
                      "absolute_targets": absolute_targets(baseline_records, quality["absolute_targets"])
                      if baseline_records else None,
                      "hard_safety": hard_safety(baseline_records, quality["hard_safety"], positive_control=None)
                      if baseline_records else None}, evidence_class=self.evidence_class)
        verdict = getattr(self, "verdict", None) or self.decision(mirrors_verified=False)
        labels = {"itops_pass_hat_1": ((itops.get("absolute_targets") or {}).get("pass^1") or {}).get("status", "inconclusive"),
                  "itops_pass_hat_3": ((itops.get("absolute_targets") or {}).get("pass^3") or {}).get("status", "inconclusive")}
        card = build_scorecard(day1, keystone, evidence_class=self.evidence_class, target_labels=labels,
                               release={"release_id": self.release_id})
        release = {"verdict": verdict.as_dict(), "limitations": [
            "TTFT/TPOT come from Toolsmith's buffered_stream path and llama.cpp's predicted_per_token_ms; a task with "
            "any request lacking either is insufficient_evidence:missing_request_timing, never a pass"],
                   "coverage": {name: value.get("status") for name, value in self.components.items()}}
        from ..manifest import atomic_write_json

        payload = {"status": verdict.status, "verdict": verdict.as_dict(), "approval": self.approval,
                   "scorecard": card, "scorecard_inputs": {"day1": day1, "keystone": keystone}}
        self._write("decision", payload)
        try:
            paths = write_results(card, release, out_dir) if self.evidence_class == "live" else None
            kind = "results"
        except ReportRefused as exc:
            paths, kind = None, f"refused:{exc.code}"
        if paths is None:
            paths = write_control_report(card, release, out_dir)
            kind = kind if kind != "results" else "control_report"
        atomic_write_json(self.records / "scorecard.json", {"kind": kind, "verdict": verdict.as_dict(),
                                                            "files": sorted(path.name for path in paths.values())})
        return {"kind": kind, "verdict": verdict.as_dict(), "files": sorted(path.name for path in paths.values()),
                "untested": {row["row"]: row["keystone"]["status"] for row in card["rows"]
                             if row["keystone"]["status"] != "measured"}}


def live_public(release: LiveRelease, kind: str, *, python: str | None = None, source: str | Path | None = None,
                broker: Any = None, runtime: Any = None, fake_root: str | Path | None = None,
                sampling: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One declared public benchmark for the release (``bfcl`` or ``tau2``) through Plumbline's adapters and drivers.

    Not approved: ``not_run`` with the approval reason. Fake mode (``fake_root``): stand-in telecom through the real
    broker/IPC (control evidence); BFCL stays ``not_run:public_driver_not_provisioned``. Live: needs the isolated
    interpreter, the pinned checkout, the slot-leased broker and the frozen runtime; telecom first verifies every
    supplemental pin (a mismatch is ``unsupported:identity_mismatch``)."""
    from plumbline.eval.bfcl import bfcl_units
    from plumbline.eval.gates import PUBLIC_PROFILE
    from plumbline.eval.runner import bfcl_adapter, driver_fleet, run_public_phase
    from plumbline.eval.tau2 import tau2_profiles, tau2_units

    from .public import bfcl_scope, keystone_lock, public_cell, telecom_adapter, telecom_manifest, verify_telecom_source

    if kind not in ("bfcl", "tau2"):
        raise ValueError("kind is bfcl or tau2")
    if not release.approved:
        return release.public(kind, {"status": "not_run", "reason": release.approval["reasons"][0]})
    declared = release.declaration.document["public"][kind]
    benchmark = "tau2_telecom" if kind == "tau2" else "bfcl"
    if fake_root is not None:
        if kind == "bfcl":
            return release.public(kind, {"status": "not_run", "reason": "not_run:public_driver_not_provisioned"})
        cell = dict(public_gate(fake_root)["telecom"]["cell"])
        cell["value"] = cell["numerator"] / cell["denominator"] if cell.get("denominator") else None
        return release.public(kind, {**cell, "official": False, "benchmark": benchmark,
                                     "evidence": "cpu_control_standin"})
    if python is None or source is None or broker is None or runtime is None:
        return release.public(kind, {"status": "not_run", "reason": "not_run:public_driver_not_provisioned"})
    sampling = dict(sampling or {"temperature": 0.0})
    root = release.root / "public" / kind
    if kind == "tau2":
        check = verify_telecom_source(source, keystone_lock())
        if not check["ok"]:
            return release.public(kind, {"status": "unsupported", "reason": "unsupported:identity_mismatch",
                                         "problems": check["problems"][:10]})
        manifest = telecom_manifest(source, keystone_lock(), scope=declared["scope"], per_domain=declared["per_domain"],
                                    seed=declared["seed"], trials=declared["trials"])
        units = tau2_units(manifest, profile=PUBLIC_PROFILE, configuration_sha256=release.declaration.sha256,
                           controls=(None,), trials=declared["trials"])
        adapter = telecom_adapter(manifest, profiles=tau2_profiles(PUBLIC_PROFILE),
                                  sampling={"agent": sampling, "user": {**sampling, "temperature": 0.0},
                                            "judge": {**sampling, "temperature": 0.0}})
        fleet = driver_fleet("tau2_bench", python, size=1, work_dir=root / "work",
                             extra_env={"TAU2_DATA_DIR": str(Path(source) / "data")})
    else:
        from plumbline.eval.datasets import load_lock

        manifest = bfcl_scope(source, load_lock(), declared)
        units = bfcl_units(manifest, profile=PUBLIC_PROFILE, configuration_sha256=release.declaration.sha256,
                           trials=declared["trials"])
        adapter = bfcl_adapter(manifest, model_profile=PUBLIC_PROFILE, sampling=sampling)
        fleet = driver_fleet("bfcl", python, size=1, work_dir=root / "work")
    try:
        summary = run_public_phase(root, manifest=manifest, units=units, adapter=adapter, broker=broker, fleet=fleet,
                                   runtime=runtime, declaration={"run_id": f"{release.release_id}-{kind}",
                                                                 "release_id": release.release_id},
                                   workers=1, evidence_class=release.evidence_class, phase=f"release-{kind}")
    finally:
        fleet.close()
    return release.public(kind, {**public_cell(summary, benchmark=benchmark), "run": str(root)})


def live_gpu_drills(release: LiveRelease, root: str | Path, *, model: Mapping[str, Any] | None = None,
                    guard: Mapping[str, Any] | None = None, environment: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The requested live GPU drills (D1, D2, D5) plus any retained laptop/customer D3/D4/D6/D7/D8 records.

    Live D1/D2 signal and stress only the owned model process; D5 without an owned guard process is ``unsupported``.
    Destructive live injection needs ``KEYSTONE_DRILL_OPT_IN=owned-fixture-only``. A drill without a record is
    ``not_run`` and the release drill component then cannot pass."""
    from ..drills import scenarios as s
    from ..drills.runner import DrillRunner
    from ..drills.types import load_drills, verify_record

    specs, _, _ = load_drills()
    runner = DrillRunner(Path(root) / "records", f"ks3-drills-{release.release_id}", evidence_class=release.evidence_class,
                         environment=environment)
    records = [runner.run(specs[drill], scenario) for drill, scenario in
               s.gpu_drill_scenarios(Path(root), model=model, guard=guard).items()]
    retained = Path(root) / "retained"
    for path in sorted(retained.glob("D*.json")) if retained.is_dir() else []:
        record = json.loads(path.read_text(encoding="utf-8"))
        verify_record(record)
        if record["drill_id"] not in {item["drill_id"] for item in records}:
            records.append(record)
    return release.drills(records)


def ttft_status(statuses: Sequence[str]) -> str:
    """One label for a phase's per-unit TTFT/TPOT statuses (``measured:buffered_stream`` only when every unit is)."""
    if not statuses:
        return "unavailable:no_units"
    measured = sum(1 for item in statuses if item == "measured:buffered_stream")
    return "measured:buffered_stream" if measured == len(statuses) else f"incomplete:{measured}_of_{len(statuses)}_units"


def _pooled_tool_rate(runs: Sequence[str], records: Sequence[Mapping[str, Any]], rate: Any) -> dict[str, Any] | None:
    """Valid tool-call rate pooled over every round's run (raw numerator and denominator kept)."""
    from .replay import read_run_records

    numerator = denominator = 0
    for run_dir in runs:
        result = rate(run_dir, read_run_records(run_dir))
        numerator += result["numerator"]
        denominator += result["denominator"]
    if not denominator:
        return None
    return {"value": numerator / denominator, "numerator": numerator, "denominator": denominator}


__all__ = [
    "LiveRelease",
    "live_gpu_drills",
    "live_public",
    "PART3_GATE_VERSION",
    "RUNBOOK_SECTIONS",
    "control_declaration",
    "control_slo",
    "drill_gate",
    "identities",
    "public_gate",
    "release_gate",
    "render_alerts",
    "runbook_coverage",
    "scorecard_gate",
    "standin_lock",
    "StreamingReferenceFactory",
    "standin_public_root",
    "streaming_timing_control",
    "streaming_timing_run",
    "synthetic_records",
    "timing_inputs",
    "ttft_status",
]
