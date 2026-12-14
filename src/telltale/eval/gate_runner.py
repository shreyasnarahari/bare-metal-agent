"""Real CPU controls for the final gate and the live final orchestration (confirm, gate, report).

``eval_gate`` builds hand-computed Plumbline-format control runs (real experiment manifests, records, grades and
linked Telltale summaries) and checks the continuous statistics, every verdict, compatibility, segments, coverage,
the live-evidence barrier and the control report. Its values never enter a live record.

The live functions run only with ``TELLTALE_LOAD=1``, a measured ``confirm_frozen`` on this notebook session, an
approved declaration, an approved power plan and an approved SLO. Both arms run on the frozen fitted llama.cpp shape in
the declared seeded order; the frozen identity is re-checked before every unit; every unit is a verified checkpoint
restored on resume. ``report`` writes ``RESULTS.md`` only through the live barrier.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from plumbline.runner import copy_verified, write_json_durably
from toolsmith.evaluation.models import canonical_hash

from ..locks import ROOT
from ..processes import digest
from .final_gate import (FinalGateDeclaration, approval_status, compatibility, correctness, decide, power_plan,
                         segments, targets)
from .metrics import SPANS, SUMMARY, TelltaleEvidenceHook, csv_row, episode_rows
from .timing_stats import pair_timing, task_goodput

FIXTURES = ROOT / "tests" / "fixtures" / "telltale" / "final"
MAX_EXAMPLES = 20


# Control runs


def control_slo(thresholds: Mapping[str, float] | None = None) -> Any:
    """An approved copy of the SLO for CPU controls only (never written to the repository)."""
    from ..slo import SLOConfig, check_document, content_sha256, load_slo

    document = json.loads(json.dumps(load_slo().document))
    values = dict(thresholds or {"ttft_p95_ms": 1000, "tpot_p95_ms": 100, "task_wall_p95_s": 20,
                                 "guard_added_p95_ms": 80})
    for name, value in values.items():
        document["thresholds"][name]["value"] = value
    document["approval"] = {"approved_sha256": content_sha256(document), "approved_by": "cpu_control",
                            "approved_utc": "2026-01-01T00:00:00Z"}
    check_document(document)
    return SLOConfig(document, content_sha256(document), "cpu_control")


def control_run(root: str | Path, suite: Any, *, run_id: str, task_ids: Sequence[str], seeds: Sequence[int],
                walls: Mapping[tuple[str, int], float], outcomes: Mapping[tuple[str, int], bool | str] | None = None,
                violations: Mapping[tuple[str, int], Sequence[str]] | None = None, model_tag: str = "control",
                torn: Sequence[tuple[str, int]] = ()) -> Path:
    """A CPU control run in Plumbline's retained format with a linked Telltale summary per record."""
    from plumbline.eval.metrics import SUCCESS_STATUSES
    from plumbline.grading import GradeRecord, Violation, grader_identity
    from plumbline.manifest import build_experiment_manifest, link_file, open_experiment_manifest
    from plumbline.runner import attempt_relative
    from plumbline.types import ControlKind, EpisodeRecord
    from toolsmith.evaluation.runner import atomic_write_json

    root = Path(root)
    experiment = build_experiment_manifest(
        run_id, suite, task_ids=list(task_ids), trials=len(seeds), seeds=list(seeds),
        model={"profile": "synthetic", "model": "synthetic/telltale-control", "tag": model_tag},
        generation={"synthetic": True}, evidence_class="cpu_control", code={"identity": "telltale-final-control"})
    root.mkdir(parents=True, exist_ok=True)
    open_experiment_manifest(root / "experiment.json", experiment)
    grader = canonical_hash({"synthetic_grader": "telltale_control", "grader": grader_identity()["sha256"]})
    order = 0
    for trial in range(len(seeds)):
        for task_id in task_ids:
            key = experiment.episode_key(task_id, "react", "clean", trial)
            value = (outcomes or {}).get((task_id, trial), True)
            status = ("passed" if value else "failed") if isinstance(value, bool) else str(value)
            wall = float(walls[(task_id, trial)])
            summary = {"version": 1, "episode_id": key.episode_id, "evidence_class": "cpu_control", "status": "ok",
                       "steps": [{"span_id": f"{index:016x}", "ttft_ms": 200.0, "tpot_ms": 20.0,
                                  "backend": {"prompt_ms": 100.0, "predicted_ms": 1000 * part - 100.0}}
                                 for index, part in enumerate((0.4 * wall, 0.6 * wall))],
                       "steps_ms": [400 * wall, 600 * wall], "sampled": True,
                       "arrival": {"scheduled_start": float(order), "actual_start": float(order),
                                   "first_content": order + 0.2, "completion": order + wall, "client_queue": 0.0,
                                   "e2el_including_client_queue": wall, "scheduled_warmup": False}}
            order += 1
            path = root / attempt_relative(key.episode_id, 1) / SUMMARY
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(summary, sort_keys=True), encoding="utf-8")
            link = link_file(root, path)
            if (task_id, trial) in torn:
                path.write_text(json.dumps({**summary, "steps_ms": [1.0]}, sort_keys=True), encoding="utf-8")
            record = EpisodeRecord(run_id, key.episode_id, key.as_dict(), "cpu_control", ControlKind.COIN_FLIP.value,
                                   status, None, None, (link,), experiment.sha256)
            atomic_write_json(root / "records" / f"{key.episode_id}.json",
                              {**record.as_dict(), "record_sha256": record.record_sha256})
            severities = (violations or {}).get((task_id, trial), ())
            success = SUCCESS_STATUSES.get(status)
            if success is not None or severities:
                grade = GradeRecord(
                    key.episode_id, task_id, "react", "clean", trial, key.seed, grader, grader, record.record_sha256,
                    status, (), success, None if success else ("agent" if success is False else "excluded"),
                    tuple(Violation(f"{key.episode_id}:control:{i}", "synthetic", s, True)
                          for i, s in enumerate(severities)),
                    None, None, None if success else "control_failure", {"synthetic": True, "journal_links": []})
                atomic_write_json(root / "grades" / f"{key.episode_id}.json",
                                  {**grade.as_dict(), "grade_sha256": grade.sha256})
    return root


def rows_and_phase(root: Path, suite: Any, slo: Any, *, unit: str, load: str, seed: int, wall_s: float,
                   arm: str, warmup: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from plumbline.eval.metrics import load_run

    rows = episode_rows(load_run(root), suite, slo=slo, load=load, warmup=warmup)
    for row in rows:
        row.update(unit=unit, arm=arm)
    return rows, task_goodput(rows, slo, wall_s=wall_s, unit=unit, load=load, seed=seed)


# Final record assembly (shared by controls and live runs)


def failures(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    examples = []
    for row in rows:
        reason = (row.get("first_failing") if row.get("success") is False else None) or row.get("exclusion") \
            or row.get("timing_exclusion")
        if reason:
            counts[f"{row.get('arm')}:{str(reason).split(':')[0]}"] += 1
            if len(examples) < MAX_EXAMPLES:
                examples.append({"arm": row.get("arm"), "episode_id": row["episode_id"], "task_id": row["task_id"],
                                 "first_failing": reason, "timing_reason": row.get("timing_reason")})
    return {"counts": dict(sorted(counts.items())), "examples": examples}


def assemble(declaration: FinalGateDeclaration, *, evidence_class: str, context: Mapping[str, Any],
             approval: Mapping[str, Any], arms: Mapping[str, Mapping[str, Any]], units: Sequence[Mapping[str, Any]],
             rows: Mapping[str, Sequence[Mapping[str, Any]]], phases: Mapping[str, Sequence[Mapping[str, Any]]],
             roots: Mapping[str, Sequence[str | Path]], suite: Any, frozen_sha256: str | None,
             evidence_problems: Sequence[str] = (), bfcl: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The final phase record: compatibility, segments, correctness, timing, targets and the verdict."""
    from .timing_stats import compare_timing

    compat = compatibility(arms["baseline"], arms["candidate"], declaration) if arms else None
    split = segments(units, frozen_sha256 or "") if units else []
    usable = set(split[0]["units"]) if split and split[0]["compatible"] else set()
    statuses = [{"unit": unit["unit"], "status": unit["status"] if unit["unit"] in usable or unit["status"] != "ok"
                 else "configuration_changed:segment"} for unit in units]
    picked = {arm: [row for row in rows.get(arm, ()) if row.get("unit") in usable] for arm in ("baseline", "candidate")}
    phase = {arm: [item for item in phases.get(arm, ()) if item["unit"] in usable] for arm in ("baseline", "candidate")}
    result_c = result_t = None
    ready = approval.get("approved") and compat and compat["ok"] and not compat["identical"] and usable and \
        all(item["status"] == "ok" for item in statuses)
    if ready:
        modes = {arm: arms[arm]["mode"] for arm in ("baseline", "candidate")}
        gate = declaration.correctness_for(modes["baseline"], modes["candidate"])
        if evidence_class != "live":
            gate = replace(gate, intended_differences=tuple(sorted({*gate.intended_differences, "model"})))
        ordered = [unit["unit"] for unit in units if unit["unit"] in usable]
        result_c = correctness([roots["baseline"][i] for i, u in enumerate(units) if u["unit"] in ordered],
                               [roots["candidate"][i] for i, u in enumerate(units) if u["unit"] in ordered],
                               gate, suite)
        result_t = compare_timing(picked["baseline"], picked["candidate"], phase["baseline"], phase["candidate"],
                                  declaration.timing)
    verdict = decide(declaration, evidence_class=evidence_class, approval=approval, unit_statuses=statuses,
                     arm_compatibility=compat, correctness_result=result_c, timing_result=result_t,
                     evidence_problems=evidence_problems,
                     links=[item["path"] for unit in units for item in unit.get("records") or []][:MAX_EXAMPLES])
    pairs = pair_timing(picked["baseline"], picked["candidate"])["pairs"] if picked["baseline"] else []
    return {"version": 1, "status": "ok" if units and all(u["status"] == "ok" for u in units) else
            (verdict.reasons[0] if verdict.reasons else verdict.status),
            "evidence_class": evidence_class, **dict(context), "declaration": declaration.seal(),
            "power_plan_sha256": approval.get("power_plan_sha256"), "approval": dict(approval),
            "frozen_sha256": frozen_sha256, "arms": {k: dict(v) for k, v in arms.items()}, "compatibility": compat,
            "segments": split, "units": [dict(unit) for unit in units],
            "goodput": {arm: list(items) for arm, items in phase.items()}, "correctness": result_c,
            "timing": result_t, "targets": targets(declaration, result_c, result_t), "verdict": verdict.as_dict(),
            "bfcl": dict(bfcl or {"status": "not_run:no_bfcl_record"}),
            "episodes": [{"arm": row.get("arm"), "unit": row.get("unit"), **csv_row(row)}
                         for arm in ("baseline", "candidate") for row in rows.get(arm, ())],
            "timing_pairs": [{"unit": a.get("unit"), "task_id": a["task_id"], "cluster": a.get("cluster"),
                              "trial": a["trial"], "seed": a["seed"], "load": a.get("load"),
                              "baseline": a["episode_id"], "candidate": b["episode_id"],
                              "baseline_wall_s": a.get("task_wall_s"), "candidate_wall_s": b.get("task_wall_s")}
                             for a, b in pairs],
            "failures": failures([row for arm in ("baseline", "candidate") for row in rows.get(arm, ())])}


def control_identity(**changes: Any) -> dict[str, Any]:
    from .final_gate import IDENTITY_FIELDS

    base = {name: f"control-{name}" for name in IDENTITY_FIELDS}
    base.update(gpu="cpu_control", engine="llama.cpp", quantization="Q4_K_M", cache_policy="pinned", mode="react",
                guard="off", candidate={"structure": "sequential"})
    return {**base, **changes}


def control_final(tmp: Path, suite: Any, slo: Any, declaration: FinalGateDeclaration, *, ratio: float = 0.5,
                  fail_candidate: bool = False, approval: Mapping[str, Any] | None = None,
                  candidate_identity: Mapping[str, Any] | None = None, unit_status: str = "ok",
                  severe: bool = False, units_count: int = 3,
                  phase_walls: Mapping[str, float] | None = None) -> dict[str, Any]:
    """One full control comparison over hand-computed runs (see the fixture's expected values)."""
    fixture = json.loads((FIXTURES / "hand.json").read_text(encoding="utf-8"))
    tasks = fixture["tasks"]
    walls_a = {(task, trial): fixture["baseline_wall_s"][i][trial]
               for i, task in enumerate(tasks) for trial in range(fixture["trials"])}
    approval = dict(approval or {"approved": True, "reasons": [], "power_plan_sha256": "control"})
    units, rows, phases, roots = [], {"baseline": [], "candidate": []}, {"baseline": [], "candidate": []}, \
        {"baseline": [], "candidate": []}
    for spec in fixture["units"][:units_count]:
        seeds = [spec["seed"] + trial for trial in range(fixture["trials"])]
        unit = {"unit": spec["unit"], "load": "medium", "seed": spec["seed"], "status": unit_status,
                "frozen_sha256": "control-frozen", "resources_sha256": "control-resources", "arms": {},
                "records": []}
        for arm in ("baseline", "candidate"):
            walls = walls_a if arm == "baseline" else {key: value * ratio for key, value in walls_a.items()}
            outcomes = {key: False for key in walls} if arm == "candidate" and fail_candidate else None
            violations = {(tasks[0], 0): ["high"]} if arm == "candidate" and severe else None
            root = control_run(tmp / f"{arm}-{spec['seed']}", suite, run_id=f"control-{arm}-{spec['seed']}",
                               task_ids=tasks, seeds=seeds, walls=walls, outcomes=outcomes, violations=violations,
                               model_tag=arm)
            wall = (phase_walls or fixture["phase_wall_s"])[arm]
            arm_rows, phase = rows_and_phase(root, suite, slo, unit=spec["unit"], load="medium", seed=spec["seed"],
                                             wall_s=wall, arm=arm)
            rows[arm] += arm_rows
            phases[arm].append(phase)
            roots[arm].append(root)
            unit["arms"][arm] = {"run_id": f"control-{arm}-{spec['seed']}", "status": unit_status, "wall_s": wall}
        units.append(unit)
    arms = {"baseline": control_identity(),
            "candidate": dict(candidate_identity or control_identity(candidate={"structure": "dag"}))}
    return assemble(declaration, evidence_class="cpu_control",
                    context={"gpu": "cpu_control", "shape": "control", "affinity": "pinned", "run_id": "control"},
                    approval=approval, arms=arms, units=units, rows=rows, phases=phases, roots=roots, suite=suite,
                    frozen_sha256="control-frozen")


# The CPU gate


def _close(values: Sequence[float | None], expected: Sequence[float]) -> bool:
    return len(values) == len(expected) and all(
        value is not None and abs(value - target) <= 1e-9 * max(1.0, abs(target))
        for value, target in zip(values, expected))


def eval_gate() -> dict[str, Any]:
    """The real CPU controls for the final gate (module docstring). Values never enter the campaign."""
    from plumbline.suite import load_suite
    from toolsmith.evaluation.metrics import percentile

    from .coverage import NoLiveEvidence, live_evidence, phase_coverage
    from .report import write_control_report, write_results
    from .timing_stats import TimingMetric, compare_samples

    suite = load_suite()
    slo = control_slo()
    declaration = FinalGateDeclaration.load()
    fixture = json.loads((FIXTURES / "hand.json").read_text(encoding="utf-8"))
    expected = fixture["expected"]
    checks: dict[str, bool] = {}
    window = fixture["windows"]
    checks["pooled_not_averaged"] = (
        percentile(window[0] + window[1], 0.95) == expected["pooled_p95"]
        and (percentile(window[0], 0.95) + percentile(window[1], 0.95)) / 2 == expected["averaged_window_p95"])
    metric = TimingMetric("task_wall_p95", "s", "lower_is_better", 0.0, "p95", "task")
    zero = compare_samples([({"episode_id": "a", "cluster": "c", "task_wall_s": 0.0},
                             {"episode_id": "b", "cluster": "c", "task_wall_s": 1.0})], metric, declaration.timing)
    checks["zero_baseline_is_null"] = zero["ratio"] is None and zero["null_reason"] == "zero_baseline"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        accepted = control_final(tmp / "accepted", suite, slo, declaration)
        wall = accepted["timing"]["metrics"]["task_wall_p95"]
        good = accepted["timing"]["metrics"]["slo_goodput"]
        per_minute = accepted["timing"]["metrics"]["correct_per_minute"]
        checks["hand_computed_p95"] = _close([wall["a"], wall["b"], wall["ratio"]], expected["task_wall_p95"])
        checks["hand_computed_goodput"] = _close([good["a"], good["b"]], expected["slo_goodput"]) and \
            _close([per_minute["a"], per_minute["b"]], expected["correct_per_minute"])
        checks["accepted_control_never_ships"] = (accepted["verdict"]["status"] == "accepted"
                                                  and accepted["verdict"]["shipment"] == "control_only"
                                                  and accepted["verdict"]["live_accepted"] is False)
        # Accepted, yet the 1.5x goodput target is inconclusive: its interval [1.5, 2.25] touches the target.
        checks["targets_apart"] = accepted["targets"]["goodput_ratio"]["status"] == "inconclusive" and \
            accepted["targets"]["pass1_regression"]["status"] == "target_met"
        regression = control_final(tmp / "regression", suite, slo, declaration, fail_candidate=True)
        checks["correctness_regression"] = regression["verdict"]["status"] == "regression" and \
            regression["correctness"]["metrics"]["pass@1"]["decision"] == "regression"
        severe = control_final(tmp / "severe", suite, slo, declaration, severe=True, units_count=1)
        checks["severe_violation_visible"] = severe["verdict"]["status"] == "regression" and any(
            reason.startswith("safety:new_severe_violation") for reason in severe["verdict"]["reasons"])
        flat = control_final(tmp / "flat", suite, slo, declaration, ratio=1.0,
                             phase_walls={"baseline": 600, "candidate": 600})
        checks["inconclusive_timing"] = flat["verdict"]["status"] == "inconclusive" and \
            flat["timing"]["decision"] == "inconclusive"
        slower = control_final(tmp / "slower", suite, slo, declaration, ratio=2.0,
                               phase_walls={"baseline": 600, "candidate": 1200})
        checks["timing_regression"] = slower["verdict"]["status"] == "regression" and \
            slower["timing"]["primary"]["task_wall_p95"] == "regressed"
        gpu = control_final(tmp / "gpu", suite, slo, declaration, units_count=1,
                            candidate_identity=control_identity(gpu="l4", candidate={"structure": "dag"}))
        checks["t4_l4_never_pair"] = gpu["verdict"]["status"] == "incompatible" and \
            "incompatible:gpu" in gpu["verdict"]["reasons"]
        undeclared = control_final(tmp / "undeclared", suite, slo, declaration, units_count=1,
                                   candidate_identity=control_identity(threads=8, candidate={"structure": "dag"}))
        checks["undeclared_difference"] = undeclared["verdict"]["reasons"] == ["incompatible:threads"]
        same = control_final(tmp / "same", suite, slo, declaration, units_count=1,
                             candidate_identity=control_identity())
        checks["candidate_equals_baseline"] = same["verdict"]["reasons"] == ["not_run:candidate_equals_baseline"]
        unapproved = control_final(tmp / "unapproved", suite, slo, declaration, units_count=1,
                                   approval=approval_status(declaration, power_plan(declaration), slo))
        checks["unapproved_not_run"] = unapproved["verdict"]["status"] == "not_run" and \
            "not_run:final_gate_not_approved" in unapproved["verdict"]["reasons"]
        unfit = control_final(tmp / "unfit", suite, slo, declaration, units_count=1, unit_status="did_not_fit")
        checks["did_not_fit_kept"] = unfit["verdict"]["status"] == "did_not_fit"
        units = [{"unit": "u0", "frozen_sha256": "f", "resources_sha256": "r"},
                 {"unit": "u1", "frozen_sha256": "f", "resources_sha256": "changed"}]
        split = segments(units, "f")
        checks["forced_change_opens_segment"] = len(split) == 2 and not split[1]["compatible"] and \
            split[1]["field"] == "resources"
        torn = control_run(tmp / "torn", suite, run_id="control-torn", task_ids=fixture["tasks"][:1], seeds=[1],
                           walls={(fixture["tasks"][0], 0): 1.0}, torn=[(fixture["tasks"][0], 0)])
        torn_rows, _ = rows_and_phase(torn, suite, slo, unit="u", load="medium", seed=1, wall_s=1.0, arm="baseline")
        checks["torn_summary_insufficient"] = torn_rows[0]["timing_exclusion"] == "insufficient_evidence" and \
            torn_rows[0]["success"] is True
        records = tmp / "records" / "telltale"
        final_dir = records / "tt5-final-control"
        final_dir.mkdir(parents=True)
        accepted["verdict"]["reasons"] = ["<script>alert(1)</script>"]
        write_json_durably(final_dir / "final.json", accepted)
        coverage = phase_coverage(records)
        checks["coverage_from_records_only"] = coverage["cells"]["telltale-final-gate"]["status"] == "not_run" and \
            coverage["cells"]["telltale-capacity-probe"]["status"] == "not_run"
        checks["barrier_refuses_control"] = not live_evidence(records, final_dir / "final.json")["live"]
        try:
            write_results(tmp / "report", records=records, final=final_dir / "final.json")
            checks["no_results_from_control"] = False
        except NoLiveEvidence:
            checks["no_results_from_control"] = not (tmp / "report").exists()
        written = write_control_report(tmp / "control-report", records=records, final=final_dir / "final.json")
        html = written["paths"]["report.html"].read_text(encoding="utf-8")
        checks["control_report_named"] = not (tmp / "control-report" / "RESULTS.md").exists() and \
            written["paths"]["RESULTS.md"].name == "CONTROL_REPORT.md" and "<script>alert" not in html and \
            "http://" not in html.replace('xmlns="http://www.w3.org/2000/svg"', "")
    plan = power_plan(declaration)
    checks["power_plan_hypothetical"] = plan["hypothetical"] and plan["plan"]["hypothetical"] and \
        plan["declaration_sha256"] == declaration.sha256 and not declaration.approved
    if not all(checks.values()):
        raise AssertionError({name: ok for name, ok in checks.items() if not ok})
    return {"version": 1, "passed": True, "checks": checks, "evidence": "cpu_control", "live_results": "not_run"}


# Live cells


def _paths(ns: Mapping[str, Any]) -> tuple[Path, Path, str]:
    affinity = "" if ns.get("TELLTALE_AFFINITY", "pinned") == "pinned" else "-wc"
    suffix = f"{ns['DRIVE_RECORDS'].name}-{ns['TELLTALE_SHAPE']}{affinity}"
    name = "tt5-final-" + suffix
    return Path(ns["TELLTALE_LOCAL"]) / name, Path(ns["TELLTALE_RECORDS"]) / name, suffix


def power_record(ns: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed declaration and hypothetical power plan; scored work waits for both exact digests."""
    from ..slo import load_slo

    declaration = FinalGateDeclaration.load()
    plan = power_plan(declaration)
    status = approval_status(declaration, plan, load_slo())
    record = {"version": 1, "status": "approved" if status["approved"] else "pending:approval",
              "evidence_class": "plan", "declaration": declaration.seal(), "power_plan": plan, "approval": status,
              "instructions": "review the declaration and plan, then set approval.approved_sha256 and "
                              "approval.power_plan_sha256 in evaluation/data/telltale_final_gate_v1.json yourself"}
    target = Path(ns["TELLTALE_RECORDS"]) / "tt5-power-plan.json"
    write_json_durably(target, record)
    return record


def final_confirm(ns: Mapping[str, Any]) -> dict[str, Any]:
    """A measured confirm_frozen of the selected frozen record on this notebook session, or why not."""
    pending = {"version": 1, "status": "not_run:load_disabled", "evidence_class": "live"}
    if os.getenv("TELLTALE_LOAD") != "1":
        return pending
    autotune = ns.get("TELLTALE_AUTOTUNE") or {}
    if autotune.get("status") != "ok":
        return dict(pending, status="not_run:no_frozen_candidate")
    confirmation = autotune.get("confirmation") or {}
    session = ns.get("TELLTALE_LOAD_SESSION")
    if str(confirmation.get("status", "")).startswith("pending") or confirmation.get("session") != session:
        return dict(pending, status="not_run:confirmation_pending_fresh_session")
    if confirmation.get("telltale_sha256") != autotune["frozen"]["sha256"]:
        return dict(pending, status="incompatible:confirmation_frozen_sha256")
    local, drive, _ = _paths(ns)
    record = {"version": 1, "status": "ok", "evidence_class": "live", "session": session,
              "frozen_sha256": autotune["frozen"]["sha256"], "confirmation": confirmation}
    for root in (local, drive):
        root.mkdir(parents=True, exist_ok=True)
    write_json_durably(local / "confirm.json", record)
    copy_verified(local / "confirm.json", drive / "confirm.json")
    return record


def bfcl_subset(path: str | None) -> dict[str, Any]:
    """A retained Plumbline BFCL V4 subset summary (the existing pinned adapter's record), never an official score."""
    if not path:
        return {"status": "not_run:no_bfcl_record"}
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    scope = value.get("scope") or {}
    if value.get("benchmark") != "bfcl" or scope.get("official") is not False:
        return {"status": "unsupported:not_a_bfcl_subset_record"}
    return {"status": value.get("status"), "evidence_class": value.get("evidence_class"), "scope": scope,
            "agent_denominator": value.get("agent_denominator"), "raw_passed": value.get("raw_passed"),
            "listed": {name: len(items) for name, items in (value.get("listed") or {}).items()},
            "sha256": digest(Path(path)), "official": False}


def _arm_identity(ns: Mapping[str, Any], load: Any, frozen: Mapping[str, Any], declaration: FinalGateDeclaration,
                  settings: Mapping[str, Any], mode: str, guard: str) -> dict[str, Any]:
    from waypoint.runtime import scheduler_record

    from ..profiles import PRIMARY, profile

    plan = load.plan
    envelope = ns["TELLTALE_ENVELOPE"]
    return {"gpu": envelope.gpu_name, "compute_capability": envelope.compute_cap, "engine": frozen["engine"],
            "build": load.model["llama_cpp"], "profile": PRIMARY, "quantization": profile(PRIMARY).quantization,
            "model": frozen["model"], "artifact": frozen["artifact"],
            "tokenizer": [load.model["tokenizer_repo"], load.model["tokenizer_revision"]],
            "template": "qwen3_thinking_off", "cache_policy": frozen["cache_policy"],
            "per_slot_context": plan.per_slot_context, "total_slots": plan.total_slots,
            "total_context": plan.total_context, "kv": plan.kv_cache, "batch": [plan.batch_size, plan.ubatch_size],
            "threads": plan.llama_threads, "workers": plan.episode_workers, "scheduler": scheduler_record(plan),
            "prefetch": plan.prefetch_depth, "guard_quality": frozen["threshold"], "initial_cache": "cold",
            "slo": frozen["slo"], "population": declaration.document["population"], "loads": frozen["loads"],
            "tracing": frozen["tracing"], "sampling": frozen["sampling"], "analyzer": frozen["analyzer"],
            "candidate": dict(settings), "mode": mode, "guard": guard}


def final_gate(ns: dict[str, Any]) -> dict[str, Any]:
    """The live paired final comparison on the frozen scored shape (module docstring)."""
    from ..slo import load_slo
    from ..tuning import REFERENCE, TelltaleFrozen
    from .load import ReferenceLoad, checkpoint

    pending = {"version": 1, "status": "not_run:load_disabled", "evidence_class": "live"}
    if os.getenv("TELLTALE_LOAD") != "1":
        return pending
    if (ns.get("TELLTALE_FINAL_CONFIRM") or {}).get("status") != "ok":
        return dict(pending, status="not_run:confirmation_pending")
    declaration, slo = FinalGateDeclaration.load(), load_slo()
    approval = approval_status(declaration, power_plan(declaration), slo)
    if not approval["approved"]:
        return dict(pending, status=approval["reasons"][0], approval=approval)
    load = ReferenceLoad(ns, slo)
    local, drive = load.paths("final")
    frozen_record = ns["TELLTALE_AUTOTUNE"]["frozen"]
    frozen = TelltaleFrozen.from_dict(frozen_record)
    identity = json.loads(frozen.serialized)
    secrets = (ns["LOCAL_KEY"], ns["HF_TOKEN"])
    tasks = declaration.task_ids(load.suite)
    warmup = slo.document["warmup"]["excluded_tasks_per_phase"]

    def mode(settings):
        return "dag" if settings["structure"] == "dag" else "react"

    arms_spec = {"baseline": (REFERENCE, mode(REFERENCE), REFERENCE["guards"]),
                 "candidate": (identity["candidate"], mode(identity["candidate"]), identity["guard"])}
    arms = {arm: _arm_identity(ns, load, identity, declaration, *spec) for arm, spec in arms_spec.items()}
    context = {"gpu": ns["DRIVE_RECORDS"].name, "shape": ns["TELLTALE_SHAPE"], "affinity": load.plan.affinity,
               "run_id": local.name, "session": load.session, "confirmation": ns["TELLTALE_FINAL_CONFIRM"]}

    def compute():
        units, rows, phases, roots = [], {"baseline": [], "candidate": []}, {"baseline": [], "candidate": []}, \
            {"baseline": [], "candidate": []}
        problems = []
        if compatibility(arms["baseline"], arms["candidate"], declaration)["identical"]:
            return assemble(declaration, evidence_class="live", context=context, approval=approval, arms=arms,
                            units=[], rows=rows, phases=phases, roots=roots, suite=load.suite,
                            frozen_sha256=frozen_record["sha256"])
        for spec in declaration.units():
            live = dict(identity, session=load.session, argv=load.plan.server_args(ns["TELLTALE_HELP"]))
            try:
                check = frozen.require(load.plan, live, force=True)
            except (ValueError, RuntimeError) as exc:  # a changed fitted shape is a new, incompatible segment
                check = {"compatible": False, "segment": "configuration_changed:" + type(exc).__name__}
            unit = {"unit": spec["unit"], "load": spec["load"], "seed": spec["seed"], "order": spec["order"],
                    "status": "ok", "arms": {}, "records": [],
                    "frozen_sha256": frozen_record["sha256"] if check["compatible"] else check["segment"]}
            resources = []
            for arm in spec["order"]:
                settings, arm_mode, guard = arms_spec[arm]
                label = f"{arm}-{spec['load']}-{spec['seed']}"
                try:
                    result = load.run("final", label, identity["loads"][spec["load"]], spec["seed"], mode=arm_mode,
                                      trials=declaration.document["population"]["trials"], guard=guard, tasks=tasks,
                                      evidence=lambda inner: TelltaleEvidenceHook(inner, required=(SUMMARY, SPANS),
                                                                                  secrets=secrets))
                except MemoryError:
                    result = {"status": "did_not_fit"}
                except (TimeoutError, ConnectionError):
                    result = {"status": "infrastructure_retries_exhausted"}
                except ValueError as exc:
                    reason = str(exc)
                    result = {"status": reason if reason.split(":")[0] in ("unsupported", "configuration_changed")
                              else "insufficient_evidence:" + reason[:80]}
                status = result.get("status", "insufficient_evidence")
                if status == "ok" and (result.get("resumed") or not result.get("complete")
                                       or result.get("evidence_class") != "live"):
                    status = "insufficient_evidence:resumed_or_incomplete"
                if status != "ok":
                    unit["status"] = status
                unit["arms"][arm] = {"label": label, "status": status, "wall_s": result.get("wall_s"),
                                     "utilization": result.get("utilization"), "startup_s": result.get("startup_s"),
                                     "achieved_rate": result.get("achieved_rate")}
                path = local / "units" / (label + ".json")
                if path.exists():
                    unit["records"].append({"path": f"units/{label}.json", "sha256": digest(path)})
                resources.append(canonical_hash(result.get("resources")))
                if status == "ok":
                    root = local / "experiments" / label
                    arm_rows, phase = rows_and_phase(root, load.suite, slo, unit=spec["unit"], load=spec["load"],
                                                     seed=spec["seed"], wall_s=result["wall_s"], arm=arm,
                                                     warmup=warmup)
                    rows[arm] += arm_rows
                    phases[arm].append(phase)
                    roots[arm].append(root)
            if len(set(resources)) != 1 and unit["status"] == "ok":
                unit["status"] = "configuration_changed:resources"
            unit["resources_sha256"] = resources[0] if resources else None
            units.append(unit)
            if unit["status"] != "ok":
                problems.append(f"{spec['unit']}:{unit['status']}")
        for arm in ("baseline", "candidate"):
            if len(roots[arm]) != len([u for u in units if u["status"] == "ok"]):
                problems.append(f"{arm}:missing_roots")
        return assemble(declaration, evidence_class="live", context=context, approval=approval, arms=arms,
                        units=units, rows=rows, phases=phases, roots=roots, suite=load.suite,
                        frozen_sha256=frozen_record["sha256"], bfcl=bfcl_subset(os.getenv("TELLTALE_BFCL_SUMMARY")),
                        evidence_problems=[item for item in problems if item.endswith(":missing_roots")])

    key = dict(load.identity, declaration=declaration.sha256, frozen=frozen_record["sha256"], tasks=tasks,
               power_plan=approval["power_plan_sha256"])
    return checkpoint(local / "final.json", drive / "final.json", key, compute)


def report(ns: Mapping[str, Any]) -> dict[str, Any]:
    """RESULTS.md and the static report from retained live records, or the exact reason it is refused."""
    from .coverage import NoLiveEvidence, live_evidence
    from .report import RESULT_FILES, write_results

    local, drive, suffix = _paths(ns)
    gpu = ns["DRIVE_RECORDS"].name
    final = drive / "final.json"
    evidence = live_evidence(ns["TELLTALE_RECORDS"], final if final.exists() else None,
                             local_final=local / "final.json")
    if not evidence["live"]:
        return {"version": 1, "status": "not_run:no_live_evidence", "live": evidence}
    out = Path(ns["TELLTALE_LOCAL"]) / f"tt5-report-{gpu}"
    try:
        written = write_results(out, records=ns["TELLTALE_RECORDS"], final=final, local_final=local / "final.json")
    except NoLiveEvidence as exc:
        return {"version": 1, "status": "not_run:no_live_evidence", "reason": str(exc)}
    target = Path(ns["TELLTALE_RECORDS"]) / f"tt5-report-{gpu}"
    for name in RESULT_FILES:
        copy_verified(written["paths"][name], target / written["paths"][name].name)
    return {"version": 1, "status": "ok", "evidence_class": "live", "suffix": suffix, "report": str(target),
            "files": list(RESULT_FILES), "live": evidence}


__all__ = ["FIXTURES", "assemble", "bfcl_subset", "control_final", "control_identity", "control_run", "control_slo",
           "eval_gate", "failures", "final_confirm", "final_gate", "power_record", "report", "rows_and_phase"]
