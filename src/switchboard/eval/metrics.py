"""Paired costs, worker read redundancy, and independently labeled amplification."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Mapping, Sequence


def redundancy(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    duplicate = total = 0
    effects = []
    for row in rows:
        readers: dict[tuple[str, str, str], str] = {}
        for call in row.get("worker_actions", ()):
            if call["effect"] != "read":
                effects.append({"episode_id": row["episode_id"], **call})
                continue
            if call["purpose"] != "worker":
                continue
            total += 1
            if not call["ok"]:
                continue
            identity = call["tool"].strip().lower(), call["arguments_sha256"], call["result_sha256"]
            if identity in readers:
                duplicate += readers[identity] != call["agent"]
            else:
                readers[identity] = call["agent"]
    return {"duplicates": duplicate, "reads": total, "rate": duplicate / total if total else None, "effects": effects}


def amplification(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    eligible = [row for row in rows if not row["exclusion"] and row.get("substep_wrong")]
    failures = [row["episode_id"] for row in eligible if row["success"] is False]
    return {"numerator": len(failures), "denominator": len(eligible),
            "rate": len(failures) / len(eligible) if eligible else None,
            "wrong_final_ids": failures, "wrong_substep_ids": [row["episode_id"] for row in eligible]}


def costs(rows: Sequence[Mapping[str, Any]], pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, Any]:
    tokens = sum(row["tokens_total"] for row in rows)
    successes = sum(row["success"] is True for row in rows)
    total_base = sum(a["tokens_total"] for a, _ in pairs)
    total_compare = sum(b["tokens_total"] for _, b in pairs)
    paired = [{"baseline": a["episode_id"], "topology": b["episode_id"],
               "overhead_pct": (b["tokens_total"] - a["tokens_total"]) / a["tokens_total"] * 100
               if a["tokens_total"] > 0 else None} for a, b in pairs]
    families: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        families[row["family"]].append(row)
    return {"successes": successes, "tokens_total": tokens,
            "charged_tokens": sum(row.get("charged_tokens", row["tokens_total"]) for row in rows),
            "calls_total": sum(row["calls_total"] for row in rows), "wall_s": sum(row["wall_s"] for row in rows),
            "efficiency": successes / (tokens / 1000) if tokens else None, "paired_overhead": paired,
            "overhead_pct": (total_compare - total_base) / total_base * 100 if total_base else None,
            "families": {name: {"successes": sum(r["success"] is True for r in group),
                                "tokens_total": sum(r["tokens_total"] for r in group),
                                "calls_total": sum(r["calls_total"] for r in group),
                                "wall_s": sum(r["wall_s"] for r in group)} for name, group in sorted(families.items())},
            "redundancy": redundancy(rows)}
