"""Paired next-token validation and predeclared loss diagnostics."""
import math
from collections import defaultdict
from statistics import median, mean

from .config import require


def diagnostics(losses):
    require(losses, "empty_log")
    if any(not math.isfinite(x) for x in losses):
        return ["non_finite_loss"]
    return ["loss_spike"] if any(losses[i] > 4 * median(losses[i-10:i]) for i in range(10, len(losses))) else []


def paired(rows, held_out):
    families, seen = defaultdict(list), set()
    for row in rows:
        key = row["id"]
        require(key not in seen and row["family"] in held_out and row["split"] == "validation"
                and row["source"].startswith("public:"), "validation_leakage")
        seen.add(key)
        require(all(math.isfinite(row[k]) and row[k] >= 0 for k in ("base", "adapter")), "non_finite_loss")
        families[row["family"]].append(row["adapter"] - row["base"])
    require(set(families) == set(held_out) and seen, "validation_missing")
    delta = {k: mean(v) for k, v in families.items()}
    return {"examples": len(seen), "delta_nll": delta,
            "blocking": [] if mean(delta.values()) < 0 else ["validation_not_improved"]}


def nll(model, row, torch):
    ids = torch.tensor([row["input_ids"]], device="cuda")
    labels = torch.tensor([row["labels"]], device="cuda")
    with torch.no_grad():
        return model(input_ids=ids, labels=labels, use_cache=False).loss.float().item()
