"""The paired own-suite matrix: every declared task x trial for both arms, in the declaration's seeded A/B order.

Each trial round is one run per arm (``KeystoneRunner`` with ``trial_indices=[round]``), so a unit's seed is
``task.seed + trial`` on both sides and the two arms pair exactly on suite, snapshot, task, variant, trial and seed. The
order of the two arms inside each round comes from ``ReleaseDeclaration.rounds`` (``seeded_alternation``), fixed before
any outcome. Held-out ids run only in a frozen scored selection (``allow_heldout``) and are never used for tuning. No
resource setting changes between the arms of a round; a forced change is recorded by the runtime as a new segment and
that round is incompatible. The returned records stay linked to their run directories; nothing here grades or scores.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..release.declaration import ReleaseDeclaration

MATRIX_VERSION = 1
ARMS = ("baseline", "candidate")


def plan(declaration: ReleaseDeclaration, *, scope: str = "full_release") -> dict[str, Any]:
    ids = declaration.task_ids(scope)
    rounds = declaration.rounds(scope)
    return {"version": MATRIX_VERSION, "scope": scope, "task_ids": ids["development"] + ids["heldout"],
            "development": ids["development"], "heldout": ids["heldout"], "rounds": rounds,
            "variant": declaration.document["population"]["variant"],
            "units_per_arm": len(rounds) * (len(ids["development"]) + len(ids["heldout"]))}


def run_matrix(declaration: ReleaseDeclaration, root: str | Path,
               arms: Mapping[str, Callable[[int, Path, list[str]], Any]], *, scope: str = "full_release") -> dict[str, Any]:
    """Run every round in its seeded order; ``arms[name](trial, run_dir, task_ids)`` returns a ``RunReport``."""
    if set(arms) != set(ARMS):
        raise ValueError(f"the matrix runs exactly the arms {ARMS}")
    layout = plan(declaration, scope=scope)
    records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}
    runs: dict[str, list[str]] = {arm: [] for arm in ARMS}
    executed: list[dict[str, Any]] = []
    for item in layout["rounds"]:
        for arm in item["order"]:
            run_dir = Path(root) / arm / f"round-{item['trial']:02d}"
            report = arms[arm](item["trial"], run_dir, list(layout["task_ids"]))
            records[arm] += report.records
            runs[arm].append(str(run_dir))
            executed.append({"round": item["round"], "arm": arm, "run_dir": str(run_dir), "units": len(report.records),
                             "reused": len(report.reused), "executed": len(report.executed)})
    return {"version": MATRIX_VERSION, "plan": layout, "order": executed, "records": records, "runs": runs}


__all__ = ["ARMS", "MATRIX_VERSION", "plan", "run_matrix"]
