"""Failure tables from retained records: MAST mix per topology, verifier co-occurrence, redundancy, and amplification.

Every table carries its raw numerator, denominator, and the episode ids behind
it. Verifier rows are record-derived co-occurrence counts: a rejection on an
episode the state oracle failed is ``caught_on_failed``; a rejection on an episode
the oracle passed is a ``rejected_on_successful`` candidate false reject; an
acceptance on a failed episode is an ``accepted_on_failed`` candidate miss. True
catch and false-reject rates need the independent planted controls of the part 3
verifier gate, so these rows never claim them. Redundancy and amplification use
the part 4 definitions (``switchboard.eval.metrics``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..types import TOPOLOGIES
from .metrics import amplification, redundancy

FAILURES_VERSION = 1


def mast_by_topology(judgments: Sequence[Mapping[str, Any]], *, crosswalk: Mapping[str, Any]) -> dict[str, Any]:
    """MAST category/mode counts per topology over valid judgments (invalid ones listed by status)."""
    from .mast import failure_mix

    return failure_mix(judgments, crosswalk=crosswalk, group=lambda item: str(item.get("topology") or "unknown"))


def verifier_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    out = {}
    for topology in TOPOLOGIES:
        group = [row for row in rows if row["topology"] == topology and row.get("success") is not None]
        counts = {"reviews": 0, "rejected": 0, "accepted": 0, "caught_on_failed": [], "rejected_on_successful": [],
                  "accepted_on_failed": []}
        for row in group:
            verdicts = [str(item.get("verdict")) for item in row.get("verifier") or ()]
            counts["reviews"] += len(verdicts)
            rejected = sum(verdict == "rejected" for verdict in verdicts)
            accepted = len(verdicts) - rejected
            counts["rejected"] += rejected
            counts["accepted"] += accepted
            if rejected and row["success"] is False:
                counts["caught_on_failed"].append(row["episode_id"])
            if rejected and row["success"] is True:
                counts["rejected_on_successful"].append(row["episode_id"])
            if accepted and not rejected and row["success"] is False:
                counts["accepted_on_failed"].append(row["episode_id"])
        failed = sum(row["success"] is False for row in group)
        counts["failed_episodes"], counts["episodes"] = failed, len(group)
        counts["note"] = "co-occurrence with the state oracle; true catch/false-reject rates need planted controls"
        out[topology] = counts
    return out


def redundancy_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {topology: redundancy([row for row in rows if row["topology"] == topology]) for topology in TOPOLOGIES}


def amplification_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    base = amplification([row for row in rows if row["topology"] == "sas"])
    out = {}
    for topology in TOPOLOGIES:
        value = amplification([row for row in rows if row["topology"] == topology])
        value["ratio_to_sas"] = (value["rate"] / base["rate"]) if value["rate"] is not None and base["rate"] else None
        out[topology] = value
    return out


def failure_tables(rows: Sequence[Mapping[str, Any]], *, judgments: Sequence[Mapping[str, Any]] = (),
                   crosswalk: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"version": FAILURES_VERSION, "verifier": verifier_table(rows), "redundancy": redundancy_table(rows),
            "amplification": amplification_table(rows),
            "mast": mast_by_topology(judgments, crosswalk=crosswalk) if judgments and crosswalk else
            {"status": "not_run", "reason": "no MAST judgments were handed in"}}


__all__ = ["FAILURES_VERSION", "amplification_table", "failure_tables", "mast_by_topology", "redundancy_table",
           "verifier_table"]
