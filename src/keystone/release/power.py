"""The hypothetical power plan for the paired release gate: a planning calculation, never observed performance.

``power_plan`` runs Plumbline's ``power_analysis`` (paired Bernoulli discordance model, one-sided cluster sign-flip test at
Holm's most stringent alpha) on the declaration's ``power`` inputs and the gate's alpha, pass@1 margin and metric count.
Its digest is what the user approves in ``approval.power_plan_sha256``; changing any declaration field changes the plan's
``declaration_sha256`` and invalidates that approval. The plan carries ``hypothetical: true`` and no observed field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from plumbline.stats import power_analysis
from toolsmith.evaluation.models import canonical_hash

from .declaration import RELEASE_GATE_VERSION, ReleaseDeclaration

POWER_PLAN_VERSION = 1


def power_plan(declaration: ReleaseDeclaration) -> dict[str, Any]:
    inputs = declaration.document["power"]
    gate = declaration.gate
    margin = next((metric.margin for metric in gate.metrics if metric.name == "pass@1"), 0.0)
    plan = power_analysis(tasks=inputs["tasks"], trials=inputs["trials"], drop=inputs["drop"],
                          discordance=inputs["discordance"], cluster_size=inputs["cluster_size"], icc=inputs["icc"],
                          alpha=gate.alpha, power=inputs["power"], margin=margin, gated_metrics=len(gate.metrics),
                          iterations=inputs["iterations"], seed=inputs["seed"])
    body = {"version": POWER_PLAN_VERSION, "gate_version": RELEASE_GATE_VERSION, "declaration_sha256": declaration.sha256,
            "plan": plan, "hypothetical": True,
            "interpretation": "a planning calculation under hypothesized effects; never an observed difference or result"}
    return {**body, "sha256": canonical_hash(body)}


def render_power_plan(plan: Mapping[str, Any]) -> str:
    """A short Markdown table of the hypothetical grid and the digests the user must approve."""
    lines = [f"# Hypothetical release-gate power plan `{plan['sha256'][:16]}`", "",
             f"Declaration `{plan['declaration_sha256'][:16]}`. Hypothetical only; no outcome was read.", "",
             "| tasks | trials | clusters | method | power | meets target |", "|---|---|---|---|---|---|"]
    for row in plan["plan"]["grid"]:
        lines.append(f"| {row['tasks']} | {row['trials']} | {row['clusters']} | {row['method']} | {row['power']:.3f} | "
                     f"{'yes' if row['meets_target'] else 'no'} |")
    return "\n".join(lines) + "\n"


__all__ = ["POWER_PLAN_VERSION", "power_plan", "render_power_plan"]
