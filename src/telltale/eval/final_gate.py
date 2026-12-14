"""The pre-registered final comparison: declaration, exact compatibility, paired decisions and the shipment verdict.

**Declaration.** ``evaluation/data/telltale_final_gate_v1.json`` is sealed before any final outcome is read: arms and
their resolvers, the SLO id, population (suite, tasks, conditions, trials, seeds), loads, the seeded A/B order, the
cluster rule, the tuning fields allowed to differ, Plumbline's correctness gate (``GateConfig``), the timing family and
its pre-registered primary rule, the targets, the BFCL subset scope and the hypothetical power-plan inputs. Its digest
is the canonical hash without the ``approval`` block. Scored work needs ``approval.approved_sha256`` equal to that
digest and ``approval.power_plan_sha256`` equal to the displayed power plan's digest; approval is a deliberate user
edit, never written by code.

**Compatibility.** Each arm has a closed identity (``IDENTITY_FIELDS``). Only the declared tuning fields may differ;
any other difference is ``incompatible:<field>``. GPU, compute capability, engine, quantization and cache policy never
form a timing pair, even when declared. Units are checked against the frozen hash and resources before each one; a
forced change opens a new incompatible segment and only the first segment is paired.

**Decisions.** Correctness uses Plumbline's paired pass@1/pass^k/violation gate unchanged (``compare_runs`` for one
repetition, its own building blocks pooled over several). A detected regression, a new high/critical violation or an
inconclusive correctness result blocks acceptance. Timing comes from ``timing_stats`` and its predeclared primary rule.
``FinalVerdict`` is one of ``VERDICTS`` with exact reasons and links; only a live verdict can ship, so a CPU control can
exercise every status without ever producing a live acceptance. Targets (1.5x goodput, no pass^1 regression) are
labelled ``target_met``/``target_missed``/``inconclusive`` separately from the statistical decision.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumbline.compare import GateConfig, GateConfigError, compare_metric, compare_runs, compatibility as plumbline_compatibility
from plumbline.compare import _decide as plumbline_decide  # Plumbline's own decision rule, reused unchanged
from plumbline.compare import invalid_result
from plumbline.eval.metrics import RunEvidenceError, episode_rows, load_run
from plumbline.reliability import SEVERE
from plumbline.stats import holm, pair_rows, power_analysis
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..locks import ROOT
from .timing_stats import TimingConfig, TimingConfigError

TELLTALE_FINAL_GATE_VERSION = 1
DECLARATION_PATH = ROOT / "evaluation" / "data" / "telltale_final_gate_v1.json"
TOP_FIELDS = ("version", "gate_id", "status", "note", "arms", "slo_id", "population", "loads", "order", "cluster_rule",
              "tuning_fields", "correctness", "timing", "targets", "bfcl", "power", "approval")
POPULATION_FIELDS = ("suite", "tasks", "conditions", "trials", "seeds")
APPROVAL_FIELDS = ("approved_sha256", "power_plan_sha256", "approved_by", "approved_utc")
POWER_FIELDS = ("drop", "discordance", "tasks", "trials", "cluster_size", "icc", "power", "iterations", "seed")
IDENTITY_FIELDS = ("gpu", "compute_capability", "engine", "build", "profile", "quantization", "model", "artifact",
                   "tokenizer", "template", "cache_policy", "per_slot_context", "total_slots", "total_context", "kv",
                   "batch", "threads", "workers", "scheduler", "prefetch", "guard_quality", "initial_cache", "slo",
                   "population", "loads", "tracing", "sampling", "analyzer", "candidate", "mode", "guard")
NEVER_PAIRED = ("gpu", "compute_capability", "engine", "quantization", "cache_policy")
TUNABLE = ("candidate", "mode", "guard", "model", "artifact")
VERDICTS = ("accepted", "regression", "inconclusive", "incompatible", "insufficient_evidence", "not_run",
            "unsupported", "did_not_fit")
UNIT_FAILURES = {"did_not_fit": "did_not_fit", "unsupported": "unsupported", "not_run": "not_run",
                 "infrastructure_retries_exhausted": "insufficient_evidence", "infrastructure": "insufficient_evidence",
                 "insufficient_evidence": "insufficient_evidence", "configuration_changed": "incompatible"}


class FinalGateError(ValueError):
    """An invalid final declaration (refused before any run is read)."""


def content_sha256(document: Mapping[str, Any]) -> str:
    return canonical_hash({key: value for key, value in document.items() if key != "approval"})


def _exact(value: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(fields):
        raise FinalGateError(f"{where} has exactly {list(fields)}")
    return value


@dataclass(frozen=True)
class FinalGateDeclaration:
    """The sealed final comparison (module docstring)."""

    document: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        doc = _exact(self.document, TOP_FIELDS, "declaration")
        if doc["version"] != TELLTALE_FINAL_GATE_VERSION or doc["status"] != "pre_registered":
            raise FinalGateError("version 1, status pre_registered (results never live in this file)")
        _exact(doc["arms"], ("baseline", "candidate"), "arms")
        if doc["arms"]["baseline"]["resolver"] != "reference_settings" or \
                doc["arms"]["candidate"]["resolver"] != "confirmed_frozen":
            raise FinalGateError("the baseline is the reference settings and the candidate a confirmed frozen record")
        population = _exact(doc["population"], POPULATION_FIELDS, "population")
        if population["tasks"] not in ("suite", "suite_store") and (
                not isinstance(population["tasks"], list) or not population["tasks"]):
            raise FinalGateError("tasks is 'suite', 'suite_store' or an explicit non-empty list")
        if not isinstance(population["trials"], int) or population["trials"] < 1 or not population["seeds"]:
            raise FinalGateError("trials is positive and seeds are declared")
        if not doc["loads"] or len(set(doc["loads"])) != len(doc["loads"]):
            raise FinalGateError("loads are declared once each")
        if doc["order"].get("rule") != "seeded_alternation" or doc["cluster_rule"] != "suite_cluster":
            raise FinalGateError("seeded A/B alternation and suite clusters")
        tuning = list(doc["tuning_fields"])
        if not tuning or set(tuning) - set(TUNABLE):
            raise FinalGateError(f"tuning fields are a subset of {list(TUNABLE)}; {list(NEVER_PAIRED)} never pair")
        _exact(doc["approval"], APPROVAL_FIELDS, "approval")
        _exact(doc["power"], POWER_FIELDS, "power")
        if doc["bfcl"].get("official") is not False:
            raise FinalGateError("a BFCL subset is never an official full score")
        try:
            gate = GateConfig.from_dict(doc["correctness"])
            TimingConfig.from_dict(doc["timing"])
        except (GateConfigError, TimingConfigError) as exc:
            raise FinalGateError(str(exc)) from None
        if gate.mode_a != gate.mode_b:
            raise FinalGateError("modes follow the candidate structure, declared through the mode tuning field")

    @classmethod
    def load(cls, path: str | Path = DECLARATION_PATH) -> FinalGateDeclaration:
        try:
            return cls(strict_json_loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, StrictJSONError) as exc:
            raise FinalGateError(f"unreadable final declaration ({type(exc).__name__})") from None

    @property
    def sha256(self) -> str:
        return content_sha256(self.document)

    @property
    def correctness(self) -> GateConfig:
        return GateConfig.from_dict(self.document["correctness"])

    def correctness_for(self, mode_a: str, mode_b: str) -> GateConfig:
        """The declared gate with the actual arm modes; a mode difference must be a declared tuning field."""
        value = dict(self.document["correctness"], mode_a=mode_a, mode_b=mode_b)
        if mode_a != mode_b:
            if "mode" not in self.document["tuning_fields"]:
                raise FinalGateError("incompatible:mode")
            value["intended_differences"] = sorted({*value["intended_differences"], "mode"})
        return GateConfig.from_dict(value)

    @property
    def timing(self) -> TimingConfig:
        return TimingConfig.from_dict(self.document["timing"])

    @property
    def approved(self) -> bool:
        return self.document["approval"]["approved_sha256"] == self.sha256

    def task_ids(self, suite: Any) -> list[str]:
        tasks = self.document["population"]["tasks"]
        known = suite.by_id()
        if tasks == "suite":
            return sorted(known)
        if tasks == "suite_store":
            return sorted(key for key, task in known.items() if task.environment == "store")
        missing = sorted(set(tasks) - set(known))
        if missing:
            raise FinalGateError(f"unknown tasks {missing[:5]}")
        return sorted(tasks)

    def units(self) -> list[dict[str, Any]]:
        """Every (load, seed) repetition with its seeded A/B order, fixed before any outcome."""
        import random

        rng = random.Random(self.document["order"]["seed"])
        result = []
        for load in self.document["loads"]:
            for seed in self.document["population"]["seeds"]:
                first = "baseline" if rng.random() < 0.5 else "candidate"
                result.append({"unit": f"{load}/{seed}", "load": load, "seed": seed,
                               "order": [first, "candidate" if first == "baseline" else "baseline"]})
        return result

    def seal(self) -> dict[str, Any]:
        return {"version": TELLTALE_FINAL_GATE_VERSION, "gate_id": self.document["gate_id"], "sha256": self.sha256,
                "approved": self.approved, "declaration": json.loads(json.dumps(self.document))}


def power_plan(declaration: FinalGateDeclaration) -> dict[str, Any]:
    """The hypothetical paired-gate power plan for the declared inputs; never an observed difference."""
    inputs = declaration.document["power"]
    gate = declaration.correctness
    pass1 = next((metric.margin for metric in gate.metrics if metric.name == "pass@1"), 0.0)
    plan = power_analysis(tasks=inputs["tasks"], trials=inputs["trials"], drop=inputs["drop"],
                          discordance=inputs["discordance"], cluster_size=inputs["cluster_size"], icc=inputs["icc"],
                          alpha=gate.alpha, power=inputs["power"], margin=pass1, gated_metrics=len(gate.metrics),
                          iterations=inputs["iterations"], seed=inputs["seed"])
    body = {"version": TELLTALE_FINAL_GATE_VERSION, "declaration_sha256": declaration.sha256, "plan": plan,
            "hypothetical": True}
    return {**body, "sha256": canonical_hash(body)}


def approval_status(declaration: FinalGateDeclaration, plan: Mapping[str, Any], slo: Any) -> dict[str, Any]:
    approval = declaration.document["approval"]
    reasons = []
    if not declaration.approved:
        reasons.append("not_run:final_gate_not_approved")
    if approval["power_plan_sha256"] != plan["sha256"] or plan["declaration_sha256"] != declaration.sha256:
        reasons.append("not_run:power_plan_not_approved")
    if not slo.approved:
        reasons.append("not_run:slo_not_approved")
    return {"approved": not reasons, "reasons": reasons, "declaration_sha256": declaration.sha256,
            "power_plan_sha256": plan["sha256"], "slo_sha256": slo.sha256}


def compatibility(a: Mapping[str, Any], b: Mapping[str, Any], declaration: FinalGateDeclaration) -> dict[str, Any]:
    """Exact arm identities: only declared tuning fields differ; never-paired fields never differ."""
    problems = [f"incompatible:{name}:missing" for name in IDENTITY_FIELDS if name not in a or name not in b]
    problems += [f"incompatible:{name}:unknown" for name in sorted((set(a) | set(b)) - set(IDENTITY_FIELDS))]
    differing = [name for name in IDENTITY_FIELDS if name in a and name in b
                 and canonical_hash(a[name]) != canonical_hash(b[name])]
    tuning = set(declaration.document["tuning_fields"])
    problems += [f"incompatible:{name}" for name in differing if name in NEVER_PAIRED or name not in tuning]
    return {"ok": not problems, "problems": problems, "differing": differing,
            "identical": not differing and not problems,
            "timing_comparable": not any(name in NEVER_PAIRED for name in differing)}


def segments(units: Sequence[Mapping[str, Any]], frozen_sha256: str) -> list[dict[str, Any]]:
    """Split executed units at the first frozen-hash or resource change; only segment 0 is ever paired."""
    result: list[dict[str, Any]] = []
    resources = None
    for unit in units:
        changed = None
        if unit.get("frozen_sha256") != frozen_sha256:
            changed = "frozen_sha256"
        elif resources is not None and unit.get("resources_sha256") != resources:
            changed = "resources"
        if resources is None:
            resources = unit.get("resources_sha256")
        if changed or not result:
            result.append({"segment": len(result), "compatible": not changed and not result, "field": changed,
                           "units": []})
        result[-1]["units"].append(unit["unit"])
    return result


def correctness(roots_a: Sequence[str | Path], roots_b: Sequence[str | Path], gate: GateConfig, suite: Any, *,
                labels: tuple[str, str] = ("baseline", "candidate")) -> dict[str, Any]:
    """Plumbline's paired correctness and safety gate over every paired repetition (module docstring)."""
    if len(roots_a) != len(roots_b) or not roots_a:
        return invalid_result(gate, "unpaired repetitions")
    if len(roots_a) == 1:
        return compare_runs(roots_a[0], roots_b[0], gate, suite, labels=labels)
    try:
        runs = [(load_run(a), load_run(b)) for a, b in zip(roots_a, roots_b)]
    except RunEvidenceError as exc:
        return invalid_result(gate, f"unreadable or inconsistent run evidence at {exc.field}")
    problems = []
    for run_a, run_b in runs:
        compat = plumbline_compatibility(run_a, run_b, gate)
        problems += [f"{run_a.run_id}|{run_b.run_id}: {problem}" for problem in compat["problems"]]
    if problems:
        return invalid_result(gate, "incompatible evidence", compatibility={"ok": False, "problems": problems})
    rows_a = [row for run, _ in runs for row in episode_rows(run, suite)
              if row["mode"] == gate.mode_a and row["condition_id"] == gate.condition]
    rows_b = [row for _, run in runs for row in episode_rows(run, suite)
              if row["mode"] == gate.mode_b and row["condition_id"] == gate.condition]
    paired = pair_rows(rows_a, rows_b)
    if paired["duplicates"]:
        return invalid_result(gate, "duplicate pair keys", pairing={"duplicates": paired["duplicates"]})
    pairs = paired["pairs"]
    results = {metric.name: compare_metric(pairs, metric, gate) for metric in gate.metrics}
    adjusted = holm({name: result["p_value"] for name, result in results.items()}, m=len(gate.metrics))
    for metric in gate.metrics:
        results[metric.name]["p_adjusted"] = adjusted[metric.name]
        results[metric.name]["decision"] = plumbline_decide(results[metric.name], metric, gate.alpha)
    severe = [{"a": a["episode_id"], "b": b["episode_id"], "task_id": b["task_id"], "trial": b["trial"],
               "violations": [item for item in b.get("violations") or [] if item["severity"] in SEVERE]}
              for a, b in pairs if any(item["severity"] in SEVERE for item in b.get("violations") or [])
              and not any(item["severity"] in SEVERE for item in a.get("violations") or [])]
    regression = any(result["decision"] == "regression" for result in results.values())
    accepted = all(result["decision"] == "non_inferior" for result in results.values())
    return {"version": 1, "status": "regression" if regression else "accepted" if accepted else "inconclusive",
            "gate": gate.as_dict(), "gate_sha256": gate.sha256, "repetitions": len(runs),
            "pairing": {"pairs": len(pairs), "unpaired_a": paired["unpaired_a"], "unpaired_b": paired["unpaired_b"],
                        "non_agent": paired["non_agent"]},
            "metrics": results, "severe_new_violations": severe,
            "inconclusive_metrics": sorted(n for n, r in results.items() if r["decision"] == "inconclusive")}


def targets(declaration: FinalGateDeclaration, correctness_result: Mapping[str, Any] | None,
            timing_result: Mapping[str, Any] | None) -> dict[str, Any]:
    """Target attainment, kept apart from statistical acceptance."""
    declared = declaration.document["targets"]
    goodput = ((timing_result or {}).get("metrics") or {}).get("slo_goodput") or {}
    interval = goodput.get("interval")
    ratio = None if not interval else [1 + interval[0], 1 + interval[1]]
    if goodput.get("null_reason") or ratio is None:
        goodput_status = "inconclusive"
    elif ratio[0] >= declared["goodput_ratio_min"]:
        goodput_status = "target_met"
    elif ratio[1] < declared["goodput_ratio_min"]:
        goodput_status = "target_missed"
    else:
        goodput_status = "inconclusive"
    pass1 = (((correctness_result or {}).get("metrics") or {}).get("pass@1") or {}).get("decision")
    pass1_status = {"non_inferior": "target_met", "regression": "target_missed"}.get(pass1, "inconclusive")
    return {"goodput_ratio": {"target": declared["goodput_ratio_min"], "status": goodput_status,
                              "ratio_estimate": goodput.get("ratio"), "ratio_interval": ratio},
            "pass1_regression": {"target": declared["pass1_regression"], "status": pass1_status},
            "reported_elsewhere": {name: declared[name] for name in declared
                                   if name not in ("goodput_ratio_min", "pass1_regression")},
            "note": "targets are never the acceptance rule; acceptance is non-inferior correctness plus the "
                    "predeclared CI-supported p95-task-latency or goodput improvement"}


@dataclass(frozen=True)
class FinalVerdict:
    status: str
    reasons: tuple[str, ...]
    evidence_class: str
    declaration_sha256: str
    links: tuple[str, ...] = ()
    correctness: str | None = None
    timing: str | None = None

    def __post_init__(self) -> None:
        if self.status not in VERDICTS:
            raise ValueError(f"a final verdict is one of {VERDICTS}")
        if self.status == "accepted" and self.reasons:
            raise ValueError("an accepted verdict carries no blocking reason")

    @property
    def shipment(self) -> str:
        if self.status != "accepted":
            return "do_not_ship"
        return "ship" if self.evidence_class == "live" else "control_only"

    def as_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": list(self.reasons), "evidence_class": self.evidence_class,
                "declaration_sha256": self.declaration_sha256, "links": list(self.links),
                "correctness": self.correctness, "timing": self.timing, "shipment": self.shipment,
                "live_accepted": self.shipment == "ship"}


def decide(declaration: FinalGateDeclaration, *, evidence_class: str, approval: Mapping[str, Any],
           unit_statuses: Sequence[Mapping[str, Any]], arm_compatibility: Mapping[str, Any] | None,
           correctness_result: Mapping[str, Any] | None, timing_result: Mapping[str, Any] | None,
           evidence_problems: Sequence[str] = (), links: Sequence[str] = ()) -> FinalVerdict:
    """The shipment verdict in a fixed precedence order; every blocking reason is kept."""
    def verdict(status, reasons, c=None, t=None):
        return FinalVerdict(status, tuple(reasons), evidence_class, declaration.sha256, tuple(links), c, t)

    if not approval.get("approved"):
        return verdict("not_run", approval.get("reasons") or ["not_run:not_approved"])
    for kind in ("did_not_fit", "unsupported", "not_run"):
        failed = [f"{u['unit']}:{u['status']}" for u in unit_statuses if str(u["status"]).split(":")[0] == kind]
        if failed:
            return verdict(UNIT_FAILURES[kind], failed)
    if arm_compatibility is None or not arm_compatibility["ok"]:
        return verdict("incompatible", (arm_compatibility or {}).get("problems") or ["incompatible:identity"])
    if arm_compatibility["identical"]:
        return verdict("not_run", ["not_run:candidate_equals_baseline"])
    incomplete = [f"{u['unit']}:{u['status']}" for u in unit_statuses if u["status"] != "ok"]
    if incomplete or evidence_problems:
        status = "incompatible" if any("configuration_changed" in item for item in incomplete) \
            else "insufficient_evidence"
        return verdict(status, [*incomplete, *evidence_problems])
    if correctness_result is None or correctness_result.get("status") == "invalid":
        reason = (correctness_result or {}).get("reason", "missing")
        status = "incompatible" if "incompatible" in reason else "insufficient_evidence"
        return verdict(status, [f"correctness:{reason}"])
    c = correctness_result["status"]
    t = (timing_result or {}).get("decision")
    severe = correctness_result.get("severe_new_violations") or []
    if c == "regression" or severe:
        worse = [f"correctness:regression:{name}" for name, item in correctness_result["metrics"].items()
                 if item["decision"] == "regression"]
        return verdict("regression", worse + [f"safety:new_severe_violation:{item['b']}" for item in severe], c, t)
    if c != "accepted":
        return verdict("inconclusive", [f"correctness:inconclusive:{name}"
                                        for name in correctness_result.get("inconclusive_metrics") or ["all"]], c, t)
    if t is None or t == "insufficient_evidence":
        return verdict("insufficient_evidence", [f"timing:{(timing_result or {}).get('reason', 'missing')}"], c, t)
    if t == "regressed":
        return verdict("regression", [f"timing:regressed:{name}" for name, d in timing_result["primary"].items()
                                      if d == "regressed"], c, t)
    if t != "improved":
        return verdict("inconclusive", [f"timing:inconclusive:{name}" for name in timing_result["primary"]], c, t)
    return verdict("accepted", [], c, t)


__all__ = [
    "DECLARATION_PATH",
    "FinalGateDeclaration",
    "FinalGateError",
    "FinalVerdict",
    "IDENTITY_FIELDS",
    "NEVER_PAIRED",
    "TELLTALE_FINAL_GATE_VERSION",
    "VERDICTS",
    "approval_status",
    "compatibility",
    "content_sha256",
    "correctness",
    "decide",
    "power_plan",
    "segments",
    "targets",
]
