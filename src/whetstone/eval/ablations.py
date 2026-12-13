"""Per-mode denominators and failure attribution for the one-factor comparisons."""
from collections import Counter
from plumbline.eval.metrics import group_metrics
from .matrix import arms, pairing


def table(groups):
    output = []
    for arm in arms():
        rows = groups.get(arm.name, [])
        for mode in sorted({r["mode"] for r in rows}):
            items = [r for r in rows if r["mode"] == mode]
            control = [r for r in groups.get(arm.control, []) if r["mode"] == mode]
            joined = pairing(control, items) if arm.control else {}
            counts = group_metrics(items, declared_k=5, ks=(1, 3, 5))
            curve = counts["curve"]
            failures = Counter(r.get("first_failing") or "unclassified" for r in items if r["success"] is False)
            output.append(dict(arm=arm.name, mode=mode, control=arm.control, artifact=arm.artifact,
                               grammar=arm.cohort.endswith("-grammar"), rows=len(items), valid=counts["valid_trials"],
                               successes=sum(r["success"] is True for r in items), excluded=counts["excluded"],
                               pass1=curve["pass@1"]["value"], pass3=curve["pass^k"]["3"]["value"],
                               pass5=curve["pass^k"]["5"]["value"], raw=curve["per_task"], intervals=counts["bootstrap"],
                               paired=len(joined.get("pairs", [])), unmatched={k:v for k,v in joined.items() if k!="pairs"},
                               failures=dict(failures), format_errors=sum(v for k,v in failures.items()
                               if any(w in k for w in ("parse","syntax","schema","model_output_invalid"))),
                               semantic_errors=sum(v for k,v in failures.items() if "semantic" in k or "state" in k)))
    return output
