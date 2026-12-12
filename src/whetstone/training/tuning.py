"""Only useful, replay-clean work contributes to selection."""
from dataclasses import replace
from toolsmith.evaluation.models import canonical_hash
from .config import require


def candidates(config, cpus):
    return [replace(config, batch=b, workers=min(w, cpus)) for b, w in ((1, 1), (2, 2), (4, 4))]


def freeze(rows):
    eligible = []
    for row in rows:
        if row["status"] != "completed" or row.get("blocking") or not row.get("replay_clean"):
            continue
        require(row["seconds"] > 0 and 0 <= row["correct"] <= row["tasks"], "invalid_measurement")
        if row["correct"]:
            row["correct_per_minute"] = 60 * row["correct"] / row["seconds"]
            eligible.append(row)
    require(eligible, "did_not_fit")
    require(len({r["workload"] for r in eligible}) == 1, "workload_changed")
    selected = max(eligible, key=lambda r: (r["correct_per_minute"], r["examples_per_second"], r["tokens_per_second"]))
    body = {"version": 1, "scored": False, "candidates": rows, "selected": selected["identity"]}
    return dict(body, sha256=canonical_hash(body))
