"""Exact arm compatibility: only declared intended differences may differ; never-paired fields never pair.

An arm identity is a closed mapping over the declaration's ``arms.identity_fields`` (GPU, compute capability, engine,
build, quantization, model, artifact, tokenizer, template, cache policy, per-slot context, slots, total context, frozen
resources, scheduler, profile, pipeline, recovery, release, configuration, policy, suite, snapshots, SLO and context).
For a comparator (``day1``, ``previous_release``, ``day9``) every differing field must be one of that comparator's
intended differences; GPU, compute capability, engine, quantization and cache policy never form a pair even if declared.
Identical arms are ``not_run:candidate_equals_baseline``.

``unit_compatibility`` checks the two arms' unit records: the same suite, snapshots, variant, trial/seed pairs and task
set, one evidence class each and an unchanged frozen-resource hash within each arm (a change inside a pair opens an
incompatible segment). Every unpaired task id is listed, never dropped.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from telltale.eval.final_gate import NEVER_PAIRED
from toolsmith.evaluation.models import canonical_hash

from .declaration import COMPARATORS, ReleaseDeclaration

MAX_LISTED = 12


def compatibility(baseline: Mapping[str, Any], candidate: Mapping[str, Any], declaration: ReleaseDeclaration, *,
                  comparator: str) -> dict[str, Any]:
    if comparator not in COMPARATORS:
        raise ValueError(f"comparator is one of {COMPARATORS}")
    fields = tuple(declaration.document["arms"]["identity_fields"])
    intended = set(declaration.document["arms"]["intended_differences"][comparator])
    problems = [f"incompatible:{name}:missing" for name in fields if name not in baseline or name not in candidate]
    problems += [f"incompatible:{name}:unknown" for name in sorted((set(baseline) | set(candidate)) - set(fields))]
    differing = [name for name in fields if name in baseline and name in candidate
                 and canonical_hash(baseline[name]) != canonical_hash(candidate[name])]
    problems += [f"incompatible:{name}" for name in differing if name in NEVER_PAIRED or name not in intended]
    identical = not differing and not problems
    return {"comparator": comparator, "ok": not problems and not identical, "problems": problems,
            "differing": differing, "identical": identical,
            "status": "not_run:candidate_equals_baseline" if identical else ("compatible" if not problems else
                                                                            problems[0]),
            "unused_intended_differences": sorted(intended - set(differing)),
            "timing_comparable": not any(name in NEVER_PAIRED for name in differing)}


def _listed(values: Sequence[str]) -> dict[str, Any]:
    values = sorted(values)
    return {"count": len(values), "ids": values[:MAX_LISTED], "more": max(0, len(values) - MAX_LISTED)}


def unit_compatibility(records_a: Sequence[Mapping[str, Any]], records_b: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Unit-level pairing invariants between two arms (module docstring)."""
    problems: list[str] = []

    def side(records: Sequence[Mapping[str, Any]], label: str) -> dict[str, Any]:
        keys = [record["key"] for record in records]
        frozen = sorted({str(record.get("frozen_sha256")) for record in records})
        classes = sorted({record["evidence_class"] for record in records})
        if len(frozen) > 1:
            problems.append(f"incompatible:{label}:frozen_changed_within_arm")
        if len(classes) > 1:
            problems.append(f"incompatible:{label}:mixed_evidence_classes")
        return {"suites": {key["suite_sha256"] for key in keys}, "variants": {key["variant"] for key in keys},
                "tasks": {key["task_id"] for key in keys},
                "pairs": {(key["task_id"], key["snapshot_sha256"], key["trial"], key["seed"]) for key in keys},
                "classes": classes}

    if not records_a or not records_b:
        return {"ok": False, "problems": ["insufficient_evidence:empty_arm"], "unpaired_tasks": _listed([])}
    a, b = side(records_a, "a"), side(records_b, "b")
    if a["suites"] != b["suites"] or len(a["suites"]) != 1:
        problems.append("incompatible:suite")
    if a["variants"] != b["variants"]:
        problems.append("incompatible:variant")
    if a["classes"] != b["classes"]:
        problems.append("incompatible:evidence_class")
    unpaired = sorted(a["tasks"] ^ b["tasks"])
    snapshot_mismatch = sorted({task for task, snapshot, trial, seed in a["pairs"] ^ b["pairs"]} - set(unpaired))
    if snapshot_mismatch:
        problems.append("incompatible:snapshot_trial_or_seed")
    return {"ok": not problems, "problems": problems, "unpaired_tasks": _listed(unpaired),
            "snapshot_trial_or_seed_mismatch": _listed(snapshot_mismatch)}


__all__ = ["compatibility", "unit_compatibility"]
