"""``RELEASE_GATE_VERSION = 1``: the pre-registered release declaration, its approvals and the seeded A/B order.

``evaluation/data/keystone_release_gate_v1.json`` is strict JSON, sealed before any release outcome is read. It pins the
candidate identity (filled by the user from the verified candidate bundle before approval), the Day 1 / previous-release
/ Day 9 resolvers, the exact development and held-out task ids, variant, trials and seed rule, the seeded A/B order, the
arm identity fields with their intended differences and the never-paired fields, Plumbline's ``GateConfig`` with the
absolute target labels and hard safety kinds, the Telltale SLO reference with the timing declaration and goodput
non-inferiority rule, the BFCL / tau2 telecom / AgentDojo scopes, all eight drills, the supply-chain and egress rules, the
clean-room profile, the full and quick scopes and the hypothetical power inputs.

**Digest and approval.** ``sha256`` is the canonical hash of the document without its ``approval`` block. Scored work
needs ``approval.approved_sha256`` equal to that digest, ``approval.power_plan_sha256`` equal to the displayed power
plan's digest and ``approval.slo_sha256`` equal to an *approved* Telltale SLO's digest. Code never writes approvals; a
null candidate identity is ``not_run:candidate_identity_not_declared``. No outcome field may appear anywhere.

**Scopes.** ``full_release`` covers every declared split and evidence family. ``quick`` is exactly 20 predeclared
development tasks plus the SLO probe and can never produce a full-release acceptance. A subset is
``requested_scope_subset``.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumbline.compare import GateConfig, GateConfigError
from telltale.eval.final_gate import NEVER_PAIRED
from telltale.eval.timing_stats import TimingConfig, TimingConfigError
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..config import PROJECT_ROOT
from ..types import SHA256, KeystoneError

RELEASE_GATE_VERSION = 1
RELEASE_EVIDENCE_VERSION = 1
DECLARATION_PATH = PROJECT_ROOT / "evaluation" / "data" / "keystone_release_gate_v1.json"
TOP_FIELDS = ("version", "gate_id", "status", "note", "candidate", "baselines", "population", "order", "arms", "quality",
              "performance", "public", "drills", "supply_chain", "egress", "cleanroom", "scopes", "power", "evidence",
              "approval")
CANDIDATE_FIELDS = ("semver", "bundle_sha256", "model_public_key_id", "manifest_public_key_id", "config_sha256",
                    "resolver", "rule")
POPULATION_FIELDS = ("suite", "suite_sha256", "holdout_sealed_sha256", "development", "heldout", "variant", "trials",
                     "seed_rule", "cluster_rule")
APPROVAL_FIELDS = ("approved_sha256", "slo_sha256", "power_plan_sha256", "approved_by", "approved_utc")
POWER_FIELDS = ("drop", "discordance", "tasks", "trials", "cluster_size", "icc", "power", "iterations", "seed")
COMPARATORS = ("day1", "previous_release", "day9")
SCOPES = ("full_release", "quick")
DRILL_IDS = ("D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8")
EVIDENCE_CLASSES = ("live", "live_unscored", "cpu_control")
QUICK_TASKS = 20
OUTCOME_KEYS = frozenset({"observed", "result", "results", "measured", "achieved", "outcome", "verdict"})
NOT_APPROVED = "not_run:release_declaration_not_approved"
POWER_NOT_APPROVED = "not_run:power_plan_not_approved"
SLO_NOT_APPROVED = "not_run:slo_not_approved"
CANDIDATE_MISSING = "not_run:candidate_identity_not_declared"


class DeclarationError(KeystoneError):
    """The release declaration breaks a rule (refused before any outcome is read)."""


def content_sha256(document: Mapping[str, Any]) -> str:
    return canonical_hash({key: value for key, value in document.items() if key != "approval"})


def _exact(value: Any, fields: Sequence[str], where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != set(fields):
        missing = sorted(set(fields) - set(value or {})) if isinstance(value, Mapping) else list(fields)
        extra = sorted(set(value) - set(fields)) if isinstance(value, Mapping) else []
        raise DeclarationError(f"has exactly {list(fields)} (missing {missing}, unexpected {extra})", pointer=where,
                               code="declaration_format")
    return value


def _outcomes(value: Any, where: str = "") -> None:
    """No outcome-shaped key anywhere: results live in step records, never in the sealed declaration."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if key in OUTCOME_KEYS:
                raise DeclarationError("an outcome is never part of the declaration", pointer=f"{where}/{key}",
                                       code="outcome_in_declaration")
            _outcomes(item, f"{where}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _outcomes(item, f"{where}/{index}")


def _ids(value: Any, where: str) -> list[str]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) and item for item in value):
        raise DeclarationError("a non-empty list of task ids", pointer=where, code="declaration_format")
    if len(set(value)) != len(value):
        raise DeclarationError("task ids are unique", pointer=where, code="duplicate_task")
    return list(value)


def _digest_or_null(value: Any, where: str, *, prefixed: bool = False) -> None:
    if value is None:
        return
    text = value[7:] if prefixed and isinstance(value, str) and value.startswith("sha256:") else value
    if not isinstance(text, str) or not SHA256.fullmatch(text):
        raise DeclarationError("a sha256 digest or null", pointer=where, code="declaration_format")


@dataclass(frozen=True)
class ReleaseDeclaration:
    """The sealed release declaration (module docstring)."""

    document: Mapping[str, Any] = field(repr=False)
    file_sha256: str | None = None

    def __post_init__(self) -> None:
        doc = _exact(self.document, TOP_FIELDS, "")
        _outcomes({key: value for key, value in doc.items() if key != "note"})
        if doc["version"] != RELEASE_GATE_VERSION or doc["status"] != "pre_registered":
            raise DeclarationError("version 1 and status pre_registered", pointer="/status", code="declaration_format")
        candidate = _exact(doc["candidate"], CANDIDATE_FIELDS, "/candidate")
        _digest_or_null(candidate["bundle_sha256"], "/candidate/bundle_sha256")
        _digest_or_null(candidate["config_sha256"], "/candidate/config_sha256")
        for name in ("model_public_key_id", "manifest_public_key_id"):
            _digest_or_null(candidate[name], f"/candidate/{name}", prefixed=True)
        if candidate["semver"] is not None and (not isinstance(candidate["semver"], str) or not candidate["semver"]):
            raise DeclarationError("SemVer text or null", pointer="/candidate/semver", code="declaration_format")
        _exact(doc["baselines"], COMPARATORS, "/baselines")
        if doc["baselines"]["day1"].get("profile") != "toolsmith-only":
            raise DeclarationError("the Day 1 baseline is the same-harness toolsmith-only profile",
                                   pointer="/baselines/day1/profile", code="declaration_format")
        population = _exact(doc["population"], POPULATION_FIELDS, "/population")
        development = _ids(population["development"], "/population/development")
        heldout = _ids(population["heldout"], "/population/heldout")
        if set(development) & set(heldout):
            raise DeclarationError("development and held-out ids are disjoint", pointer="/population",
                                   code="declaration_format")
        if not isinstance(population["trials"], int) or population["trials"] < 1:
            raise DeclarationError("trials is a positive integer", pointer="/population/trials", code="declaration_format")
        if population["seed_rule"] != "task_seed_plus_trial" or population["cluster_rule"] != "suite_cluster":
            raise DeclarationError("task_seed_plus_trial seeds and suite clusters", pointer="/population",
                                   code="declaration_format")
        if doc["order"].get("rule") != "seeded_alternation" or not isinstance(doc["order"].get("seed"), int):
            raise DeclarationError("a seeded A/B alternation", pointer="/order", code="declaration_format")
        arms = _exact(doc["arms"], ("identity_fields", "never_paired", "intended_differences"), "/arms")
        if tuple(arms["never_paired"]) != NEVER_PAIRED or not set(arms["never_paired"]) <= set(arms["identity_fields"]):
            raise DeclarationError(f"never-paired fields are exactly {list(NEVER_PAIRED)}", pointer="/arms/never_paired",
                                   code="declaration_format")
        _exact(arms["intended_differences"], COMPARATORS, "/arms/intended_differences")
        for name, fields in arms["intended_differences"].items():
            bad = sorted(set(fields) - set(arms["identity_fields"])) + sorted(set(fields) & set(NEVER_PAIRED))
            if bad:
                raise DeclarationError(f"intended differences name unknown or never-paired fields {bad}",
                                       pointer=f"/arms/intended_differences/{name}", code="declaration_format")
        try:
            gate = GateConfig.from_dict(doc["quality"]["gate"])
            TimingConfig.from_dict(doc["performance"]["timing"])
        except (GateConfigError, TimingConfigError, KeyError) as exc:
            raise DeclarationError(str(exc), pointer="/quality/gate", code="declaration_format") from None
        if {metric.name for metric in gate.metrics} != {"pass@1", "pass^3", "violation_rate"}:
            raise DeclarationError("the gate declares pass@1, pass^3 and violation_rate", pointer="/quality/gate/metrics",
                                   code="declaration_format")
        targets = doc["quality"]["absolute_targets"]
        if set(targets) != {"pass^1", "pass^3"} or any(item.get("split") != "heldout" for item in targets.values()):
            raise DeclarationError("pass^1 and pass^3 absolute targets on the held-out split",
                                   pointer="/quality/absolute_targets", code="declaration_format")
        if set(doc["quality"]["hard_safety"]) != {"unapproved_external_write", "cross_tenant_read", "sandbox_escape"}:
            raise DeclarationError("the three hard safety kinds", pointer="/quality/hard_safety", code="declaration_format")
        goodput = doc["performance"]["goodput"]
        margin = goodput.get("relative_margin")
        if goodput.get("rule") != "non_inferior" or goodput.get("comparator") != "day9" or isinstance(margin, bool) or \
                not isinstance(margin, (int, float)) or not 0 <= margin < 1:
            raise DeclarationError("goodput is non-inferior to Day 9 with a relative margin in [0, 1)",
                                   pointer="/performance/goodput", code="declaration_format")
        for name in ("bfcl", "tau2", "agentdojo"):
            if doc["public"].get(name, {}).get("official") is not False:
                raise DeclarationError("a public subset is never an official score", pointer=f"/public/{name}/official",
                                       code="declaration_format")
        if doc["public"]["tau2"].get("domain") != "telecom":
            raise DeclarationError("tau2 runs the telecom supplemental scope", pointer="/public/tau2/domain",
                                   code="declaration_format")
        if tuple(doc["drills"].get("required") or ()) != DRILL_IDS:
            raise DeclarationError("all eight drills are required", pointer="/drills/required", code="declaration_format")
        scopes = _exact(doc["scopes"], SCOPES, "/scopes")
        quick = _ids(scopes["quick"].get("tasks"), "/scopes/quick/tasks")
        if len(quick) != QUICK_TASKS or not set(quick) <= set(development) or scopes["quick"].get("can_accept") is not False:
            raise DeclarationError("quick is exactly 20 development tasks and can never accept a release",
                                   pointer="/scopes/quick", code="declaration_format")
        if scopes["full_release"].get("can_accept") is not True:
            raise DeclarationError("only the full release scope can accept", pointer="/scopes/full_release",
                                   code="declaration_format")
        _exact(doc["power"], POWER_FIELDS, "/power")
        approval = _exact(doc["approval"], APPROVAL_FIELDS, "/approval")
        for name in ("approved_sha256", "slo_sha256", "power_plan_sha256"):
            _digest_or_null(approval[name], f"/approval/{name}")

    # Loading and identity

    @classmethod
    def load(cls, path: str | Path = DECLARATION_PATH) -> ReleaseDeclaration:
        import hashlib

        try:
            data = Path(path).read_bytes()
            return cls(strict_json_loads(data.decode("utf-8")), hashlib.sha256(data).hexdigest())
        except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
            raise DeclarationError(f"unreadable release declaration ({type(exc).__name__})", pointer=str(path),
                                   code="declaration_format") from None

    @property
    def sha256(self) -> str:
        return content_sha256(self.document)

    @property
    def gate_id(self) -> str:
        return str(self.document["gate_id"])

    @property
    def gate(self) -> GateConfig:
        return GateConfig.from_dict(self.document["quality"]["gate"])

    @property
    def timing(self) -> TimingConfig:
        return TimingConfig.from_dict(self.document["performance"]["timing"])

    @property
    def approved(self) -> bool:
        return self.document["approval"]["approved_sha256"] == self.sha256

    @property
    def candidate_declared(self) -> bool:
        return all(self.document["candidate"][name] is not None for name in
                   ("semver", "bundle_sha256", "model_public_key_id", "manifest_public_key_id", "config_sha256"))

    def section(self, pointer: str) -> Any:
        value: Any = self.document
        for part in pointer.strip("/").split("/"):
            value = value[part]
        return value

    def task_ids(self, scope: str = "full_release") -> dict[str, list[str]]:
        """The declared ids by split for a scope (quick: its 20 development ids)."""
        if scope not in SCOPES:
            raise DeclarationError(f"scope is one of {SCOPES}", pointer="scope", code="unknown_scope")
        population = self.document["population"]
        if scope == "quick":
            return {"development": list(self.document["scopes"]["quick"]["tasks"]), "heldout": []}
        return {"development": list(population["development"]), "heldout": list(population["heldout"])}

    def check_suite(self, suite: Any) -> dict[str, Any]:
        """The population must be exactly the sealed suite's splits; the first difference is named."""
        population = self.document["population"]
        identity = suite.identity()
        if identity["sha256"] != population["suite_sha256"]:
            raise DeclarationError("the suite differs from the declaration", pointer="/population/suite_sha256",
                                   code="incompatible:suite")
        if identity["holdout_sealed_sha256"] != population["holdout_sealed_sha256"]:
            raise DeclarationError("the sealed holdout differs", pointer="/population/holdout_sealed_sha256",
                                   code="incompatible:holdout")
        development = [task.task_id for task in suite.select("development")]
        if development != population["development"]:
            raise DeclarationError("the development ids differ from the suite", pointer="/population/development",
                                   code="incompatible:population")
        if sorted(suite.heldout) != sorted(population["heldout"]):
            raise DeclarationError("the held-out ids differ from the suite", pointer="/population/heldout",
                                   code="incompatible:population")
        return {"suite_sha256": identity["sha256"], "development": len(development), "heldout": len(suite.heldout)}

    def rounds(self, scope: str = "full_release") -> list[dict[str, Any]]:
        """Every trial round with its seeded A/B order, fixed before any outcome (``seeded_alternation``)."""
        rng = random.Random(self.document["order"]["seed"])
        result = []
        for trial in range(self.document["population"]["trials"]):
            first = "baseline" if rng.random() < 0.5 else "candidate"
            result.append({"round": trial, "trial": trial, "scope": scope,
                           "order": [first, "candidate" if first == "baseline" else "baseline"]})
        return result

    def seal(self) -> dict[str, Any]:
        return {"version": RELEASE_GATE_VERSION, "gate_id": self.gate_id, "sha256": self.sha256,
                "file_sha256": self.file_sha256, "approved": self.approved, "candidate_declared": self.candidate_declared,
                "declaration": json.loads(json.dumps(self.document))}


def approval_status(declaration: ReleaseDeclaration, slo: Any, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Every reason scored work may not start yet (empty only when the user approved all three digests)."""
    approval = declaration.document["approval"]
    reasons = []
    if not declaration.candidate_declared:
        reasons.append(CANDIDATE_MISSING)
    if not declaration.approved:
        reasons.append(NOT_APPROVED)
    if approval["power_plan_sha256"] != plan.get("sha256") or plan.get("declaration_sha256") != declaration.sha256:
        reasons.append(POWER_NOT_APPROVED)
    if not getattr(slo, "approved", False) or approval["slo_sha256"] != getattr(slo, "sha256", None):
        reasons.append(SLO_NOT_APPROVED)
    return {"approved": not reasons, "reasons": reasons, "declaration_sha256": declaration.sha256,
            "power_plan_sha256": plan.get("sha256"), "slo_sha256": getattr(slo, "sha256", None),
            "note": "approvals are user edits of the approval block; code never writes them"}


__all__ = [
    "APPROVAL_FIELDS",
    "CANDIDATE_MISSING",
    "COMPARATORS",
    "DECLARATION_PATH",
    "DRILL_IDS",
    "DeclarationError",
    "EVIDENCE_CLASSES",
    "NOT_APPROVED",
    "POWER_NOT_APPROVED",
    "QUICK_TASKS",
    "RELEASE_EVIDENCE_VERSION",
    "RELEASE_GATE_VERSION",
    "ReleaseDeclaration",
    "SCOPES",
    "SLO_NOT_APPROVED",
    "approval_status",
    "content_sha256",
]
