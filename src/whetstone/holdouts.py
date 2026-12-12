"""The reviewed evaluation/schema holdout and the pre-registered comparison gate.

**Holdout (``HOLDOUT_VERSION = 1``).** ``evaluation/data/whetstone_holdout_v1.json`` is declared before any M0
outcome and before any training row is accepted. ``load_holdout`` reads it strictly and ``validate_holdout`` checks
it against the repository as it is now:

- every evaluation suite (``plumbline_core_v1``, ``switchboard_tasks_v1``, ``switchboard_conflicts_v1``,
  ``waypoint_tasks_v1``) names its file SHA-256, its loaded suite hash where one exists, and its exact task ids, each
  re-derived from the loaders (a changed suite is a new holdout identity, never a silent update);
- the families are exactly the eight reviewed Plumbline clusters with identical task lists, each with a ``train`` or
  ``holdout`` role and its semantic operations; the schema holdout is exactly the families whose role is
  ``holdout`` and covers at least the declared minimum fraction (3 of 8 = 37.5% against 30%);
- the semantic family rule re-derives every Plumbline store task's reviewed cluster from its structured effects
  (allowed writes, refused calls of an impossible task, and read classes), so the rule and the reviewed clusters
  agree; generic code execution alone is ambiguous between the two sandbox families, so sandbox tasks keep their
  reviewed membership and must sit in a sandbox family;
- Switchboard's four added tasks carry their reviewed cluster, and Steadyhand's 60 tasks are ``requires_review``.

``HoldoutPlan`` answers the questions later parts ask: ``training_eligibility(task_id)`` is never ``eligible`` for an
evaluation id (``evaluation_episode:<suite>``) or a review-required id (``requires_review:<reason>``);
``family_for(operations, refused=...)`` maps semantic operation classes to a family by the declared precedence and
returns ``quarantined:unmapped_family`` for anything it cannot map confidently (an unknown class, a generic class
alone, or conflicting sandbox classes); ``public_role(source, source_id, family)`` assigns ``train``/``validation``/
``test`` by a stable hash of the source id, and a held-out family's rows are never ``train``. Renaming a tool or
paraphrasing a query cannot move a row: assignment reads semantic classes and the stable source id only.

**Gate (``GATE_VERSION = 1``).** ``evaluation/data/whetstone_gate_v1.json`` pre-registers, before M0/M8 outcomes and
pinned to the holdout's SHA-256: the primary non-inferiority A/B (base-8B-no-think A against the selected tuned-4B
B, ``react``, clean, K=5, pass@1 with a 0.01 margin, pass^3/pass^5, and Bulkhead ``violation_rate`` with no
permitted regression) as a Plumbline ``GateConfig``; the per-family base-4B versus tuned-4B secondary gates with Holm
correction across every declared metric and family; the BFCL irrelevance and When2Call abstention public gates with
no permitted drop; and the >=1.5x tokens/second latency target, which is never a ship assumption and is evaluated by
part 6's own compatible-timing contract. ``validate_gate`` refuses any other shape, an inconclusive-as-accept rule, a
hosted judge or web search as evidence, or a holdout hash that does not match.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import GATE_VERSION, HOLDOUT_VERSION, WhetstoneError

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT_PATH = ROOT / "evaluation" / "data" / "whetstone_holdout_v1.json"
GATE_PATH = ROOT / "evaluation" / "data" / "whetstone_gate_v1.json"
HOLDOUT_FIELDS = frozenset({"schema", "version", "holdout_id", "declared_utc", "declared_before", "review",
                            "evaluation_suites", "review_required", "families", "schema_holdout",
                            "evaluation_family_assignments", "operation_classes", "write_classes", "family_rule",
                            "public_assignment"})
SUITE_FIELDS = frozenset({"path", "file_sha256", "suite_sha256", "task_ids"})
FAMILY_FIELDS = frozenset({"role", "source", "description", "tasks", "operations"})
ROLES = ("train", "holdout")
PUBLIC_ROLES = ("train", "validation", "test")
UNMAPPED = "quarantined:unmapped_family"
EVALUATION_SUITES = ("plumbline_core_v1", "switchboard_tasks_v1", "switchboard_conflicts_v1", "waypoint_tasks_v1")
GATE_FIELDS = frozenset({"schema", "version", "gate_id", "declared_utc", "declared_before", "holdout", "primary",
                         "secondary_family", "public", "latency", "secondary_modes", "decision_rules",
                         "forbidden_evidence"})
FORBIDDEN_EVIDENCE = ("web_search", "hosted_judge", "hosted_model")
INCONCLUSIVE_RULE = "inconclusive is never proof of equivalence or acceptance"


class HoldoutError(WhetstoneError):
    """The holdout breaks a rule; ``field`` names the first problem."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


class GateError(WhetstoneError):
    """The pre-registered gate breaks a rule; ``field`` names the first problem."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _read(path: str | Path, error: type[WhetstoneError]) -> dict[str, Any]:
    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise error(Path(path).name, f"unreadable ({type(exc).__name__})") from None
    if not isinstance(value, dict):
        raise error(Path(path).name, "is not a JSON object")
    return value


# The holdout


def load_holdout(path: str | Path = HOLDOUT_PATH) -> HoldoutPlan:
    """Read and structurally check the holdout (``validate_holdout`` checks it against the repository)."""
    value = _read(path, HoldoutError)
    if set(value) != HOLDOUT_FIELDS:
        raise HoldoutError("fields", f"missing {sorted(HOLDOUT_FIELDS - set(value))} unexpected "
                                     f"{sorted(set(value) - HOLDOUT_FIELDS)}")
    if value["schema"] != "whetstone_holdout" or value["version"] != HOLDOUT_VERSION:
        raise HoldoutError("version", f"schema/version must be whetstone_holdout/{HOLDOUT_VERSION}")
    if set(value["evaluation_suites"]) != set(EVALUATION_SUITES):
        raise HoldoutError("evaluation_suites", f"declares exactly {list(EVALUATION_SUITES)}")
    for name, suite in value["evaluation_suites"].items():
        if not isinstance(suite, Mapping) or set(suite) != SUITE_FIELDS:
            raise HoldoutError(f"evaluation_suites.{name}", f"has exactly {sorted(SUITE_FIELDS)}")
        ids = suite["task_ids"]
        if not ids or list(ids) != sorted(set(ids)):
            raise HoldoutError(f"evaluation_suites.{name}.task_ids", "is a non-empty sorted list without duplicates")
    for name, family in value["families"].items():
        if not isinstance(family, Mapping) or set(family) != FAMILY_FIELDS:
            raise HoldoutError(f"families.{name}", f"has exactly {sorted(FAMILY_FIELDS)}")
        if family["role"] not in ROLES:
            raise HoldoutError(f"families.{name}.role", f"is one of {ROLES}")
        if not family["tasks"] or list(family["tasks"]) != sorted(set(family["tasks"])):
            raise HoldoutError(f"families.{name}.tasks", "is a non-empty sorted list without duplicates")
    held = sorted(name for name, family in value["families"].items() if family["role"] == "holdout")
    if sorted(value["schema_holdout"]) != held:
        raise HoldoutError("schema_holdout", "must list exactly the families whose role is holdout")
    minimum = value["review"].get("minimum_fraction") if isinstance(value["review"], Mapping) else None
    if not isinstance(minimum, (int, float)) or not 0.3 <= minimum < 1:
        raise HoldoutError("review.minimum_fraction", "is declared and at least 0.30")
    if Fraction(len(held), len(value["families"])) < Fraction(str(minimum)):
        raise HoldoutError("schema_holdout", f"holds out {len(held)} of {len(value['families'])} families, below "
                                             f"{minimum:.0%}")
    rule = value["family_rule"]
    known = set(value["families"])
    targets = [family for _, family in rule["effect_precedence"]] + list(rule["refused"].values()) + \
        list(rule["sandbox"].values()) + [rule["read_only_family"]]
    unknown = sorted(set(targets) - known)
    if unknown:
        raise HoldoutError("family_rule", f"maps to undeclared families {unknown}")
    if rule["unmapped"] != UNMAPPED:
        raise HoldoutError("family_rule.unmapped", f"is {UNMAPPED}")
    public = value["public_assignment"]
    for name, roles in (("train_family_split", PUBLIC_ROLES), ("holdout_family_split", PUBLIC_ROLES[1:])):
        split = public.get(name)
        if not isinstance(split, list) or [item[0] for item in split] != list(roles) or split[-1][1] != 1.0 or \
                [item[1] for item in split] != sorted(item[1] for item in split):
            raise HoldoutError(f"public_assignment.{name}", f"is an increasing cumulative split over {list(roles)} "
                                                            "ending at 1.0")
    if not isinstance(public.get("seed"), str) or not public["seed"]:
        raise HoldoutError("public_assignment.seed", "is a declared non-empty string")
    for task_id, family in value["evaluation_family_assignments"].items():
        if family not in known:
            raise HoldoutError(f"evaluation_family_assignments.{task_id}", "names an undeclared family")
    return HoldoutPlan(value, file_sha256(path))


@dataclass(frozen=True)
class HoldoutPlan:
    """The loaded holdout and the questions later parts ask of it (module docstring)."""

    document: Mapping[str, Any]
    file_sha256: str

    @property
    def holdout_id(self) -> str:
        return str(self.document["holdout_id"])

    @property
    def sha256(self) -> str:
        """The semantic hash (canonical JSON); the file hash is pinned separately by the gate and the lock."""
        return canonical_hash(dict(self.document))

    @property
    def families(self) -> Mapping[str, Mapping[str, Any]]:
        return self.document["families"]

    @property
    def held_out(self) -> tuple[str, ...]:
        return tuple(sorted(self.document["schema_holdout"]))

    @property
    def held_fraction(self) -> float:
        return len(self.held_out) / len(self.families)

    @cached_property
    def evaluation_ids(self) -> dict[str, tuple[str, ...]]:
        """Every evaluation task id with the suites that declare it."""
        found: dict[str, list[str]] = {}
        for suite, value in self.document["evaluation_suites"].items():
            for task_id in value["task_ids"]:
                found.setdefault(task_id, []).append(suite)
        return {task_id: tuple(sorted(suites)) for task_id, suites in sorted(found.items())}

    @cached_property
    def review_ids(self) -> dict[str, str]:
        return {task_id: value["status"] for value in self.document["review_required"].values()
                for task_id in value["task_ids"]}

    @cached_property
    def task_family(self) -> dict[str, str]:
        """Every evaluation task's reviewed family (Plumbline clusters and Switchboard's additions)."""
        families = {task_id: name for name, family in self.families.items() for task_id in family["tasks"]}
        families.update(self.document["evaluation_family_assignments"])
        return families

    def role(self, family: str) -> str:
        if family not in self.families:
            raise KeyError(f"{family} is not a declared family")
        return str(self.families[family]["role"])

    def training_eligibility(self, task_id: str) -> tuple[str, str | None]:
        """``("ineligible", "evaluation_episode:<suites>")`` for an evaluation id, ``("ineligible",
        "requires_review:<reason>")`` for an unreviewed id, otherwise ``("eligible", None)`` (eligible by id only:
        family, decontamination, and verification still apply)."""
        if task_id in self.evaluation_ids:
            return "ineligible", "evaluation_episode:" + "+".join(self.evaluation_ids[task_id])
        if task_id in self.review_ids:
            return "ineligible", self.review_ids[task_id]
        return "eligible", None

    def family_for(self, operations: Collection[str], *, refused: Collection[str] = ()) -> str:
        """The semantic family for a row's operation classes (module docstring), or ``quarantined:unmapped_family``."""
        rule = self.document["family_rule"]
        operations, refused = set(operations), set(refused)
        effects = {effect for effect, _ in rule["effect_precedence"]}
        reads = set(rule["read_classes"])
        sandbox, ambiguous = rule["sandbox"], set(rule["ambiguous"])
        known = effects | reads | set(sandbox) | ambiguous
        if not operations and not refused:
            return UNMAPPED
        if operations - known or refused - set(rule["refused"]):
            return UNMAPPED
        if refused:
            if operations & (effects | set(sandbox)):
                return UNMAPPED  # a row that refuses one write and makes another is not one family
            targets = {rule["refused"][item] for item in refused}
            return targets.pop() if len(targets) == 1 else UNMAPPED
        sandbox_targets = {sandbox[item] for item in operations if item in sandbox}
        if sandbox_targets or operations & ambiguous:
            if operations & (effects | reads):
                return UNMAPPED
            return sandbox_targets.pop() if len(sandbox_targets) == 1 else UNMAPPED
        for effect, family in rule["effect_precedence"]:
            if effect in operations:
                return family
        return rule["read_only_family"] if operations <= reads else UNMAPPED

    def classes_for_task(self, task: Any) -> tuple[set[str], set[str]]:
        """A Plumbline task's (operations, refused) classes from its structured fields: allowed-write prefixes and
        read tools, and for an impossible task the classes of its forbidden calls."""
        tools, writes = self.document["operation_classes"], self.document["write_classes"]
        operations = {tools[name] for name in task.tools if name in tools and tools[name] in
                      self.document["family_rule"]["read_classes"]}
        for write in task.constraints.allowed_writes:
            prefix = next((item for item in writes if write.startswith(item)), None)
            operations.add(writes[prefix] if prefix else "unknown.write")
        if task.environment == "sandbox":
            operations = {tools.get(name, "unknown.tool") for name in task.tools}
        refused = set()
        if not task.possible:
            refused = {tools.get(call["name"], "unknown.tool") for call in task.constraints.forbidden_calls}
        return operations, refused

    def public_bucket(self, source: str, source_id: str) -> float:
        public = self.document["public_assignment"]
        digest = hashlib.sha256("\0".join((public["seed"], source, source_id)).encode("utf-8")).hexdigest()
        return int(digest[:16], 16) / 2**64

    def public_role(self, source: str, source_id: str, family: str) -> str:
        """``train``/``validation``/``test`` by stable source id, or ``quarantined:unmapped_family``; a held-out
        family's rows are never ``train``."""
        if not isinstance(source, str) or not source or not isinstance(source_id, str) or not source_id:
            raise ValueError("a public row has a non-empty source and stable source id")
        if family == UNMAPPED or family not in self.families:
            return UNMAPPED
        public = self.document["public_assignment"]
        split = public["holdout_family_split"] if self.role(family) == "holdout" else public["train_family_split"]
        bucket = self.public_bucket(source, source_id)
        return next(role for role, bound in split if bucket < bound)

    def identity(self) -> dict[str, Any]:
        return {"holdout_id": self.holdout_id, "version": self.document["version"], "file_sha256": self.file_sha256,
                "sha256": self.sha256, "schema_holdout": list(self.held_out),
                "held_fraction": round(self.held_fraction, 6)}


def validate_holdout(plan: HoldoutPlan, *, root: str | Path = ROOT) -> dict[str, Any]:
    """Check the holdout against the repository's suites (module docstring); raises ``HoldoutError`` at the field."""
    from plumbline.suite import load_suite
    from switchboard.eval.conflicts import tasks as conflict_tasks
    from switchboard.tasks import NEW_IDS
    from switchboard.tasks import load_suite as load_switchboard

    root = Path(root)
    document = plan.document
    core = load_suite(root / document["evaluation_suites"]["plumbline_core_v1"]["path"])
    switchboard = load_switchboard(root / document["evaluation_suites"]["switchboard_tasks_v1"]["path"])
    derived = {
        "plumbline_core_v1": (core.sha256, [task.task_id for task in core.tasks]),
        "switchboard_tasks_v1": (switchboard.sha256, [task.task_id for task in switchboard.tasks]),
        "switchboard_conflicts_v1": (None, [row["id"] for row in conflict_tasks()]),
        "waypoint_tasks_v1": (None, _jsonl_ids(root / document["evaluation_suites"]["waypoint_tasks_v1"]["path"])),
    }
    for name, (suite_sha, ids) in derived.items():
        declared = document["evaluation_suites"][name]
        if file_sha256(root / declared["path"]) != declared["file_sha256"]:
            raise HoldoutError(f"evaluation_suites.{name}.file_sha256", "the suite file changed: a new holdout identity")
        if declared["suite_sha256"] != suite_sha:
            raise HoldoutError(f"evaluation_suites.{name}.suite_sha256", "the loaded suite hash differs")
        if list(declared["task_ids"]) != sorted(ids):
            raise HoldoutError(f"evaluation_suites.{name}.task_ids", "the declared ids differ from the suite's")
    for name, value in document["review_required"].items():
        if file_sha256(root / value["path"]) != value["file_sha256"]:
            raise HoldoutError(f"review_required.{name}.file_sha256", "the reviewed file changed")
        if list(value["task_ids"]) != sorted(_jsonl_ids(root / value["path"])):
            raise HoldoutError(f"review_required.{name}.task_ids", "the declared ids differ from the file's")
        if not str(value["status"]).startswith("requires_review:"):
            raise HoldoutError(f"review_required.{name}.status", "is requires_review:<reason>")
        overlap = sorted(set(value["task_ids"]) & set(plan.evaluation_ids))
        if overlap:
            raise HoldoutError(f"review_required.{name}.task_ids", f"overlaps evaluation ids {overlap[:3]}")
    if set(plan.families) != set(core.clusters):
        raise HoldoutError("families", "are exactly the reviewed Plumbline clusters")
    for name, family in plan.families.items():
        if list(family["tasks"]) != sorted(core.clusters[name]):
            raise HoldoutError(f"families.{name}.tasks", "differ from the reviewed cluster membership")
    rederived, sandbox = {}, []
    for task in core.tasks:
        if task.environment == "sandbox":
            if not task.cluster.startswith("sandbox."):
                raise HoldoutError(f"families.{task.cluster}", f"{task.task_id} is a sandbox task outside a sandbox family")
            sandbox.append(task.task_id)
            continue
        operations, refused = plan.classes_for_task(task)
        family = plan.family_for(operations, refused=refused)
        if family != task.cluster:
            raise HoldoutError(f"family_rule:{task.task_id}", f"re-derives {family}, reviewed as {task.cluster}")
        rederived[task.task_id] = family
    additions = {task.task_id: task.spec.cluster for task in switchboard.tasks if task.task_id in NEW_IDS}
    if dict(document["evaluation_family_assignments"]) != additions:
        raise HoldoutError("evaluation_family_assignments", "differ from Switchboard's reviewed clusters")
    held_tasks = sorted(task_id for task_id, family in plan.task_family.items() if family in plan.held_out)
    return {"holdout_id": plan.holdout_id, "file_sha256": plan.file_sha256, "sha256": plan.sha256,
            "families": len(plan.families), "held_out": list(plan.held_out), "held_fraction": plan.held_fraction,
            "evaluation_ids": len(plan.evaluation_ids), "review_required": len(plan.review_ids),
            "store_rule_rederived": len(rederived), "sandbox_by_review": len(sandbox),
            "held_out_evaluation_tasks": len(held_tasks), "passed": True}


def _jsonl_ids(path: Path) -> list[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = strict_json_loads(line)
            ids.append(row.get("task_id") or row.get("id"))
    return ids


# The pre-registered gate


@dataclass(frozen=True)
class GatePlan:
    """The loaded pre-registered gate."""

    document: Mapping[str, Any]
    file_sha256: str

    @property
    def gate_id(self) -> str:
        return str(self.document["gate_id"])

    @property
    def sha256(self) -> str:
        return canonical_hash(dict(self.document))

    def primary_config(self) -> Any:
        """The primary A/B as Plumbline's ``GateConfig`` (its hash is fixed before either run is read)."""
        from plumbline.compare import GateConfig

        return GateConfig.from_dict(self.document["primary"]["gate"])

    def family_config(self) -> Any:
        from plumbline.compare import GateConfig

        return GateConfig.from_dict(self.document["secondary_family"]["gate"])

    def identity(self) -> dict[str, Any]:
        return {"gate_id": self.gate_id, "version": self.document["version"], "file_sha256": self.file_sha256,
                "sha256": self.sha256, "primary_gate_sha256": self.primary_config().sha256,
                "family_gate_sha256": self.family_config().sha256}


def load_gate(path: str | Path = GATE_PATH) -> GatePlan:
    value = _read(path, GateError)
    if set(value) != GATE_FIELDS:
        raise GateError("fields", f"missing {sorted(GATE_FIELDS - set(value))} unexpected {sorted(set(value) - GATE_FIELDS)}")
    if value["schema"] != "whetstone_gate" or value["version"] != GATE_VERSION:
        raise GateError("version", f"schema/version must be whetstone_gate/{GATE_VERSION}")
    return GatePlan(value, file_sha256(path))


def validate_gate(gate: GatePlan, holdout: HoldoutPlan) -> dict[str, Any]:
    """Check the pre-registered gate's shape and its pin to the holdout (module docstring)."""
    from plumbline.compare import GateConfigError
    from waypoint.eval.runner import MATRIX_MODES

    document = gate.document
    pinned = document["holdout"]
    if pinned != {"holdout_id": holdout.holdout_id, "file_sha256": holdout.file_sha256}:
        raise GateError("holdout", "the gate is pinned to another holdout file; a new holdout needs a new gate")
    primary = document["primary"]
    expected = {"baseline": "base8b-nothink-grammar", "candidate": "tuned4b-selected", "mode": "react",
                "condition": "clean", "trials": 5}
    for name, value in expected.items():
        if primary.get(name) != value:
            raise GateError(f"primary.{name}", f"is {value!r}")
    try:
        config = gate.primary_config()
        family = gate.family_config()
    except GateConfigError as exc:
        raise GateError("primary.gate", str(exc)) from None
    metrics = {metric.name: metric for metric in config.metrics}
    if set(metrics) != {"pass@1", "pass^3", "pass^5", "violation_rate"}:
        raise GateError("primary.gate.metrics", "are pass@1, pass^3, pass^5, and violation_rate")
    if metrics["pass@1"].margin != 0.01 or metrics["violation_rate"].margin != 0.0:
        raise GateError("primary.gate.metrics", "pass@1 has the 0.01 margin and violation_rate permits no regression")
    if (config.mode_a, config.mode_b, config.condition) != ("react", "react", "clean"):
        raise GateError("primary.gate", "compares react against react on the clean condition")
    if primary.get("non_inferiority") != {"metric": "pass@1", "margin": 0.01, "statistic": "paired_cluster_bootstrap_lower_bound"}:
        raise GateError("primary.non_inferiority", "is the paired bootstrap lower bound of pass@1 against 0.01")
    secondary = document["secondary_family"]
    if (secondary.get("baseline"), secondary.get("candidate"), secondary.get("by")) != \
            ("base4b-grammar", "tuned4b-selected", "family"):
        raise GateError("secondary_family", "compares base-4B with tuned-4B by reviewed family")
    if sorted(secondary.get("families") or []) != sorted(holdout.families):
        raise GateError("secondary_family.families", "names every reviewed family")
    if family.multiple_comparison != "holm" or secondary.get("correction") != "holm_across_every_metric_and_family":
        raise GateError("secondary_family.correction", "is Holm across every declared metric and family")
    if secondary.get("regression_rule") != "every significant regression blocks shipment":
        raise GateError("secondary_family.regression_rule", "every significant regression blocks shipment")
    public = document["public"]
    if [item.get("benchmark") for item in public] != ["bfcl_irrelevance", "when2call_abstention"] or \
            any(item.get("max_drop") != 0.0 or item.get("paired") is not True for item in public):
        raise GateError("public", "BFCL irrelevance and When2Call abstention are separate paired gates with no drop")
    latency = document["latency"]
    if latency.get("status") != "target_not_ship_assumption" or latency.get("evaluator") != "whetstone.eval.latency" \
            or latency.get("target_ratio") != 1.5 or sorted(latency.get("allowed_differences") or []) != ["adapters", "model"]:
        raise GateError("latency", "the >=1.5x target is not a ship assumption and only model/adapter may differ")
    if sorted(document["secondary_modes"]) != sorted(MATRIX_MODES):
        raise GateError("secondary_modes", "declares all six Plumbline modes as secondary evidence")
    if sorted(document["forbidden_evidence"]) != sorted(FORBIDDEN_EVIDENCE):
        raise GateError("forbidden_evidence", f"is {list(FORBIDDEN_EVIDENCE)}")
    if INCONCLUSIVE_RULE not in document["decision_rules"]:
        raise GateError("decision_rules", f"states {INCONCLUSIVE_RULE!r}")
    return {"gate_id": gate.gate_id, "file_sha256": gate.file_sha256, "sha256": gate.sha256,
            "primary_gate_sha256": config.sha256, "family_gate_sha256": family.sha256,
            "primary": {name: primary[name] for name in expected},
            "metrics": {name: {"direction": metric.direction, "margin": metric.margin} for name, metric in metrics.items()},
            "families": len(secondary["families"]), "public": [item["benchmark"] for item in public],
            "latency": latency["status"], "passed": True}


def write_json(path: str | Path, value: Mapping[str, Any]) -> Path:
    """A reviewed declaration file in the committed layout (two-space indent, final newline)."""
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def eligible_ids(plan: HoldoutPlan, task_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """Partition candidate training ids by eligibility, each with its stable reason."""
    out: dict[str, list[dict[str, Any]]] = {"eligible": [], "ineligible": []}
    for task_id in task_ids:
        status, reason = plan.training_eligibility(task_id)
        out[status].append({"task_id": task_id, "reason": reason})
    return out


def held_out_tasks(plan: HoldoutPlan, task_ids: Sequence[str]) -> list[str]:
    return [task_id for task_id in task_ids if plan.task_family.get(task_id) in plan.held_out]


__all__ = [
    "EVALUATION_SUITES",
    "FORBIDDEN_EVIDENCE",
    "GATE_PATH",
    "GateError",
    "GatePlan",
    "HOLDOUT_PATH",
    "HoldoutError",
    "HoldoutPlan",
    "PUBLIC_ROLES",
    "UNMAPPED",
    "eligible_ids",
    "file_sha256",
    "held_out_tasks",
    "load_gate",
    "load_holdout",
    "validate_gate",
    "validate_holdout",
    "write_json",
]
