"""Predeclared one-factor M8 comparisons. Scope is fixed before opening evidence."""
from dataclasses import asdict, dataclass
from pathlib import Path

from plumbline.grid import PLUMBLINE_MODES
from plumbline.runner import write_json_durably
from plumbline.stats import PAIR_KEY_FIELDS, pair_key as key_for, pair_rows, power_analysis
from toolsmith.evaluation.models import canonical_hash

from ..profiles import COHORTS, load_lock
from ..holdouts import load_gate, load_holdout
from ..training.config import checked, read, require
from .baselines import M0Declaration

BASE = "base4b-grammar"
REFERENCE = "base8b-nothink-grammar"
SELECTED = "tuned4b-selected"
PAIR = (*PAIR_KEY_FIELDS, "mode")


@dataclass(frozen=True)
class Arm:
    name: str
    cohort: str
    training: str | None = None
    artifact: str = "base_gguf"
    control: str | None = None


def arms():
    rows = [Arm(name, name) for name in COHORTS]
    rows += [Arm(SELECTED, BASE, "main", "lora-q4km", REFERENCE),
             Arm("grammar-off", "base4b-nogrammar", "main", "lora-q4km", SELECTED)]
    for name in ("rank8", "rank128", "size1000", "size4000", "size16000", "own", "public", "a0",
                 "lora-bf16", "upper8b"):
        control = {"own": "a0", "public": "size4000", "a0": "size4000"}.get(name, SELECTED)
        rows.append(Arm(name, REFERENCE if name == "upper8b" else BASE, name, "lora-q4km", control))
    rows.extend(Arm(name, BASE, "main", name, SELECTED) for name in ("merged-q4km", "merged-q8_0"))
    return rows


def pair_key(row):
    return key_for(row["key"], PAIR)


def pairing(left, right):
    for r in [*left, *right]:
        require(r["key"]["mode"] == r["mode"] and r["key"]["task_id"] == r["task_id"]
                and r["key"]["trial"] == r["trial"] and r["key"]["seed"] == r["seed"]
                and (type(r["success"]) is bool or r["success"] is None), "invalid_evidence")
    return pair_rows(left, right, fields=PAIR)


def immutable(path, body):
    sealed = dict(body, sha256=canonical_hash(body))
    if path.exists():
        require(read(path) == sealed, "frozen_shape_changed")
    else:
        write_json_durably(path, sealed)
    return sealed


def power_plan(suite, declaration, *, iterations=2000):
    d = declaration
    require(d.trials == 5 and len(set(d.task_ids)) == len(d.task_ids) > 0
            and set(d.task_ids) <= set(suite.by_id()) and "react" in d.modes
            and len(d.modes) == len(set(d.modes)) and set(d.modes) <= set(PLUMBLINE_MODES), "invalid_scope")
    clusters = {task: suite.by_id()[task].cluster for task in d.task_ids}
    size = max(n for n in range(1, max(list(clusters.values()).count(c) for c in set(clusters.values())) + 1)
               if len(clusters) % n == 0)
    analysis = power_analysis(tasks=[len(clusters)], trials=[5], drop=0.05, discordance=0.2,
                              cluster_size=size, icc=0.1, margin=0.01, gated_metrics=4,
                              iterations=iterations, method="monte_carlo", seed=42)
    return dict(version=1, hypothetical=True, suite=suite.sha256, declaration=d.as_dict(), clusters=clusters,
                scope="full" if d.scope(suite)["label"] == "full_m0" else "declared_subset",
                arms=[asdict(a) for a in arms()], lock=load_lock().sha256, gate=load_gate().sha256,
                holdout=load_holdout().sha256, assumptions=analysis, mc_error_bound=0.5 / iterations**0.5)


def approve(root, plan, approval):
    proposal = immutable(root / "power.json", plan)
    if approval != proposal["sha256"]:
        return dict(status="approval_required", proposal=proposal)
    return immutable(root / "approved.json", dict(status="approved", power=proposal["sha256"]))


def require_approved(root, plan):
    proposal = checked(read(root / "power.json"))
    approval = checked(read(root / "approved.json"))
    require(proposal == dict(plan, sha256=canonical_hash(plan)) and approval["status"] == "approved"
            and approval["power"] == proposal["sha256"], "approval_required")
    return proposal["sha256"]


@dataclass(frozen=True)
class Frozen:
    sha256: str
    policy: str = "pinned"

    def require(self, shape):
        require(canonical_hash(shape) == self.sha256, "frozen_shape_changed")


@dataclass(frozen=True)
class M8Declaration(M0Declaration):
    arm: str = SELECTED

    def run_id(self, cohort_id):
        return f"ws6-{self.arm}-{self.gpu}-{self.shape}" + ("-wc" if self.affinity == "work_conserving" else "")
