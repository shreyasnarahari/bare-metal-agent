"""Same-harness baselines: the Day 1 ``toolsmith-only`` single-shot profile and the previous-release resolver.

**toolsmith-only.** The brief's Day 1 profile inside Keystone's own harness: the same suite, snapshots, lab, tasks,
seeds, model client, registry (12 governed tools and schemas), Bulkhead approval boundary and independent oracles, but
one single-shot episode per task holding every registered tool (no triage/scribe pipeline, no Waypoint, no memory, no
guards) with Steadyhand's ``raw_error`` strategy (errors go back to the model unrepaired). The episode runs under the
``investigator`` stage name so it leases the worker role through the one runtime. It is a Keystone *evaluation profile*:
Toolsmith's own defaults are untouched. Units carry ``arm="toolsmith-only"`` and pair with Keystone units on the exact
pair fields. Existing Day 1 or BFCL records are never relabeled as this baseline.

**previous release.** ``previous_release`` resolves a retained, verified previous-release record (bundle digest,
SemVer, run roots); without one it is ``not_run:no_previous_release`` and never a pass.

``SingleShotReferenceModel`` is a CPU control only: it plays a task's triage, investigator and scribe reference turns in
one episode so the baseline path can be exercised without a model.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..composer import PipelineSpec
from ..toolhost.policy import build_policies
from .controls import ReferenceStageModel, ScriptedFactory
from .runner import KeystoneRunner

PROFILE = "toolsmith-only"
ARM = "toolsmith-only"
STAGE = "investigator"
RECOVERY = "raw_error"
TOPOLOGY = "single_shot"
GUIDANCE = {STAGE: "Handle the whole request yourself in one session: look things up, act only through the governed "
                   "tools (every remediation needs a human approval) and record the outcome on the right ticket."}
INTENDED_DIFFERENCES = ("profile", "pipeline", "recovery", "config")


def toolsmith_only_graph(graph: Any) -> Any:
    """The same graph with one single-shot stage holding every registered tool (module docstring)."""
    names = tuple(graph.registry.names())
    pipeline = PipelineSpec(TOPOLOGY, ((STAGE, "worker", names),))
    policies = build_policies({STAGE: names}, approval_mode=graph.policies.approval_mode.value,
                              required_tier=graph.policies.base.required_tier, lab_adapter=graph.policies.lab_adapter,
                              stage_roles={STAGE: "worker"})
    return dataclasses.replace(graph, pipeline=pipeline, policies=policies)


def profile_identity(graph: Any) -> dict[str, Any]:
    baseline = toolsmith_only_graph(graph)
    return {"profile": PROFILE, "arm": ARM, "pipeline": baseline.pipeline.as_dict(), "recovery": RECOVERY,
            "guidance_sha256": canonical_hash(GUIDANCE), "intended_differences": list(INTENDED_DIFFERENCES),
            "same_as_candidate": ["suite", "snapshots", "lab", "tasks", "seeds", "registry", "schemas", "oracles",
                                  "approval_boundary", "model_client"],
            "not_composed": ["waypoint", "memory", "guards", "multi_stage_pipeline"],
            "note": "a Keystone evaluation profile; Toolsmith's default behaviour is unchanged"}


def day1_runner(graph: Any, suite: Any, run_dir: str | Path, *, run_id: str, client_factory: Any, targets_sha256: str,
                lock_sha256: str, task_ids: Sequence[str], trial_indices: Sequence[int], approval_mode: str | None = None,
                allow_heldout: bool = True, timing_sidecar: bool = False) -> KeystoneRunner:
    baseline = toolsmith_only_graph(graph)
    return KeystoneRunner(baseline, suite, run_dir, run_id=run_id, client_factory=client_factory,
                          targets_sha256=targets_sha256, lock_sha256=lock_sha256, task_ids=list(task_ids),
                          allow_heldout=allow_heldout, arm=ARM, approval_mode=approval_mode, trial_indices=trial_indices,
                          stage_guidance=GUIDANCE, recovery=RECOVERY, timing_sidecar=timing_sidecar,
                          extra_manifest={"profile": profile_identity(graph)})


class SingleShotReferenceModel(ReferenceStageModel):
    """CPU control: every reference stage's turns in one episode, then the scribe's final text."""

    behavior = "single_shot_reference"

    def __init__(self, task: Any, stage: str, seed: int) -> None:
        super().__init__(task, "triage", seed)
        self.stage = stage
        self.script = [list(turn) for name in ("triage", "investigator", "scribe")
                       for turn in task.stage_reference(name)["turns"]]
        self.final = task.stage_reference("scribe")["final"]


def single_shot_reference_factory() -> ScriptedFactory:
    factory = ScriptedFactory(SingleShotReferenceModel)
    factory.identity = {**factory.identity, "behavior": SingleShotReferenceModel.behavior}
    return factory


def previous_release(record: str | Path | None) -> dict[str, Any]:
    """A verified previous-release record or ``not_run:no_previous_release`` (module docstring)."""
    if record is None or not Path(record).is_file():
        return {"status": "not_run:no_previous_release", "reasons": ["not_run:no_previous_release"]}
    value = json.loads(Path(record).read_text(encoding="utf-8"))
    required = ("semver", "bundle_sha256", "verification", "run_roots")
    missing = [name for name in required if name not in value]
    if missing:
        return {"status": "insufficient_evidence", "reasons": [f"insufficient_evidence:previous_release:{missing[0]}"]}
    if (value["verification"] or {}).get("status") != "verified" or \
            (value["verification"] or {}).get("bundle_sha256") != value["bundle_sha256"]:
        return {"status": "insufficient_evidence", "reasons": ["insufficient_evidence:previous_release:not_verified"]}
    return {"status": "resolved", "reasons": [], "semver": value["semver"], "bundle_sha256": value["bundle_sha256"],
            "run_roots": list(value["run_roots"])}


__all__ = [
    "ARM",
    "GUIDANCE",
    "INTENDED_DIFFERENCES",
    "PROFILE",
    "RECOVERY",
    "SingleShotReferenceModel",
    "day1_runner",
    "previous_release",
    "profile_identity",
    "single_shot_reference_factory",
    "toolsmith_only_graph",
]
