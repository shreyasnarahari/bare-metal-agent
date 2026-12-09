"""Use Plumbline's real estimators with Switchboard-owned keys and records."""

from __future__ import annotations

from collections import defaultdict
from statistics import fmean
from typing import Any, Iterable, Mapping

from plumbline import reliability, stats
from plumbline.eval.metrics import group_metrics

from .grid import PAIR_FIELDS
from .metrics import amplification, costs
from .records import TeamEpisodeRecord


def generic_rows(records: Iterable[TeamEpisodeRecord]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        row = record.plumbline_row()
        row.update(key=dict(record.pair), tokens=row["tokens_total"], model_calls=row["calls_total"])
        rows.append(row)
    return rows


def paired(left: list[Mapping[str, Any]], right: list[Mapping[str, Any]]) -> dict[str, Any]:
    found = stats.pair_rows(left, right, fields=PAIR_FIELDS)
    accepted, incompatible, unpaired = [], [], []
    for a, b in found["pairs"]:
        if a["compatibility"] != b["compatibility"] or a["cluster"] != b["cluster"]:
            incompatible.append({"a": a["episode_id"], "b": b["episode_id"], "reason": "identity_mismatch"})
        else:
            accepted.append((a, b))
    return {**found, "pairs": accepted, "incompatible": incompatible}


def summarize(records: Iterable[TeamEpisodeRecord], *, declared_k: int, iterations: int = 200,
              seed: int = 0) -> dict[str, Any]:
    rows = generic_rows(records)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["topology"]].append(row)
    baseline = groups.get("sas", [])
    base_amp = amplification(baseline)["rate"]
    summaries, p_values = {}, {}
    for topology, group in sorted(groups.items()):
        comparison = paired(baseline, group) if topology != "sas" else {"pairs": []}
        differences: dict[str, list[float]] = defaultdict(list)
        clusters = {}
        for a, b in comparison["pairs"]:
            differences[a["task_id"]].append(int(b["success"]) - int(a["success"]))
            clusters[a["task_id"]] = a["cluster"]
        means = {identifier: fmean(values) for identifier, values in differences.items()}
        sums: dict[str, float] = defaultdict(float)
        for identifier, value in means.items():
            sums[clusters[identifier]] += value
        flip = stats.sign_flip_test(list(sums.values()), seed=seed) if sums else None
        p_values[topology] = flip["p_value"] if flip is not None else None
        amp = amplification(group)
        amp["ratio_to_sas"] = amp["rate"] / base_amp if amp["rate"] is not None and base_amp else None
        summaries[topology] = {
            "metrics": group_metrics(group, declared_k=declared_k, bootstrap_iterations=iterations, seed=seed),
            "families": {name: group_metrics([row for row in group if row["family"] == name],
                                            declared_k=declared_k, bootstrap_iterations=iterations, seed=seed)
                         for name in sorted({row["family"] for row in group})},
            "costs": costs(group, comparison["pairs"]), "amplification": amp,
            "resources": reliability.resource_consistency(group),
            "comparison": {**{k: v for k, v in comparison.items() if k != "pairs"},
                           "paired_ids": [[a["episode_id"], b["episode_id"]] for a, b in comparison["pairs"]],
                           "clustered_se": stats.clustered_se(means, clusters),
                           "interval": stats.cluster_bootstrap(means, clusters, iterations=iterations, seed=seed),
                           "sign_flip": flip},
        }
    return {"scope": "switchboard", "topologies": summaries, "holm": stats.holm(p_values),
            "evidence_classes": sorted({row["evidence_class"] for row in rows})}


def power_plan(**options: Any) -> dict[str, Any]:
    return stats.power_analysis(**options)
