"""Record-only release tables. Publish the Markdown last and only for complete live evidence."""
import csv
import html
import json
from collections import Counter
from ..training.config import digest
from pathlib import Path

from plumbline.runner import write_json_durably
from toolsmith.evaluation.models import canonical_hash
from ..training.config import checked, read, require
from .ablations import table
from .gates import evaluate
from .matrix import BASE, REFERENCE, SELECTED
from .public import decisions, verify_scores
from .when2call import metrics


def derive(evaluation):
    roots, groups, coverage = evaluation.evidence()
    freeze = evaluation.frozen()
    def retained(name):
        record = checked(read(evaluation.root / name))
        require(record["freeze"] == freeze["sha256"], "invalid_evidence")
        for filename, sha in record.get("links", {}).items():
            path = evaluation.root / filename
            require(path.resolve().is_relative_to(evaluation.root.resolve()) and not path.is_symlink()
                    and digest(path) == sha, "invalid_evidence")
        if name in ("public.json", "forgetting.json"):
            verify_scores(evaluation.root, record)
        return record
    public = retained("public.json")["rows"]
    memory = retained("forgetting.json")["rows"]
    latency = [retained(f"latency-{n}.json") for n in (1,4,8)]
    from plumbline.eval.runner import replay_public_run, bfcl_adapter, tau2_adapter
    from .latency import compare
    from .tau2 import profiles
    for row in public:
        if row.get("manifest_sha256"):
            name, side = row["category"], row["side"]
            adapter = (bfcl_adapter(None, model_profile=side, sampling={}) if name=="bfcl"
                       else tau2_adapter(None, profiles=profiles(side), sampling={}))
            result = replay_public_run(evaluation.root / "interactive" / name / side, adapter)
            require(result["ok"] and result == row["replay"], "invalid_evidence")
    for row in latency:
        if row["status"] == "paired":
            require(all(row[k] == v for k,v in compare(*row["measurements"]).items()), "invalid_timing")
    comparisons = evaluate(roots, groups, evaluation.suite, decisions(public, memory))
    return dict(scope=evaluation.plan["scope"], coverage=coverage, freeze=freeze, groups=groups, public=public,
                forgetting=memory, latency=latency, comparisons=comparisons, ablations=table(groups))


def csv_table(path, rows):
    fields = sorted({k for row in rows for k in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v, sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def chart(path, values):
    actual = [(label, value) for label,value in values if value is not None]
    size = max([abs(value) for _,value in actual]+[1])
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{60+24*len(actual)}">',
             '<rect width="100%" height="100%" fill="white"/>']
    if not actual:
        parts.append('<text x="10" y="30">No eligible measurements</text>')
    for i,(label,value) in enumerate(actual):
        y, width = 25+i*24, 235*abs(value)/size
        x = 650-width if value<0 else 650
        color = "#953721" if value<0 else "#15705e"
        parts.extend([f'<text x="10" y="{y}">{html.escape(label)}</text>',
                      f'<rect x="{x}" y="{y-13}" width="{width}" height="15" fill="{color}"/>',
                      f'<text x="900" y="{y}">{value:.4f}</text>'])
    path.write_text("".join(parts)+"</svg>\n", encoding="utf-8")


def write_report(evaluation, output, *, capacity, parity):
    require(capacity is True and parity is True and evaluation.ctx.evidence_class == "live_unscored",
            "insufficient_evidence")
    data = derive(evaluation)
    groups, comparisons = data["groups"], data["comparisons"]
    require({BASE, REFERENCE, SELECTED} <= groups.keys() and all(groups.values()) and
            all(r["evidence_class"] == "live" for rows in groups.values() for r in rows), "insufficient_evidence")
    decision = checked(read(evaluation.root / "gate.json"))
    require(decision["evidence"] == canonical_hash(data) and decision["status"] == comparisons["status"], "invalid_evidence")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    episodes = [dict(row, arm=arm) for arm, rows in groups.items() for row in rows]
    csv_table(output/"episodes.csv",episodes)
    for name in ("ablations","public","forgetting","latency"):
        csv_table(output/(name+".csv"),data[name])
    write_json_durably(output/"comparisons.json",comparisons)
    summary = {k:data[k] for k in ("scope","coverage","freeze","ablations","latency")}
    summary["when2call"] = {side:metrics([r for r in data["public"] if r["category"]=="when2call"
                                         and r.get("side")==side]) for side in (BASE,SELECTED)}
    summary["protocol"] = evaluation.plan
    summary["ifeval"] = {}
    for side in (BASE,SELECTED):
        items = [r for r in data["forgetting"] if r["category"]=="ifeval" and r.get("side")==side]
        for mode in ("strict","loose"):
            for level in ("prompt","inst"):
                key = f"{level}_level_{mode}_acc"
                scores = [flag for r in items if key in r for flag in (r[key] if level=="inst" else [r[key]])]
                summary["ifeval"][side+"/"+key] = dict(correct=sum(scores), denominator=len(scores))
    write_json_durably(output/"metrics.json",summary)
    rows = data["ablations"]
    chart(output/"pass_k.svg",[(f"{r['arm']} {r['mode']} k={k}",r[f"pass{k}"]) for r in rows for k in (1,3,5)])
    chart(output/"semantic_vs_format.svg",[(f"{r['arm']} {r['mode']} {k}",r[k]) for r in rows
                                           for k in ("format_errors","semantic_errors")])
    chart(output/"forgetting.svg",[(k,v.get("delta")) for k,v in comparisons["external"].items()
                                   if k in ("mmlu_pro","gsm8k","ifeval","chat")])
    chart(output/"utilization.svg",[(name+"/"+k, v) for name, item in data["coverage"].items()
          for k,v in (item.get("utilization") or {}).items() if type(v) in (float,int) and "target" not in k])
    lines = ["# Whetstone paired evaluation", f"**{comparisons['status']}** · {data['scope']} · {evaluation.ctx.gpu}",
             "## Coverage", "The measured baseline comes from M0. K=5. See metrics.json for frozen model, data, "
             "artifact and runtime identities. Missing or unpaired evidence blocks shipment."]
    lines.extend(f"- {name} — {row['status']}" for name,row in data["coverage"].items())
    lines += ["## M0 and M8 by mode", "|Arm|Mode|Passed / eligible|pass@1|pass^3|pass^5|", "|---|---|---|---|---|---|"]
    for r in rows:
        values = "|".join("—" if r[k] is None else f"{r[k]:.4f}" for k in ("pass1","pass3","pass5"))
        lines.append(f"|{r['arm']}|{r['mode']}|{r['successes']}/{r['valid']}|{values}|")
    lines += ["## Paired decisions", "See comparisons.json for cluster intervals, Holm corrections, family slices and "
              "new safety violations. See ablations.csv for exclusions, unmatched IDs and per-task counts.",
              "## Training, grammar and artifact ablations", "Keep grammar-on syntax separate from semantic failures. "
              "Rank, source, size, abstention, method, adapter over Q4 and merged Q4/Q8 rows retain separate identities.",
              "![Pass curves](pass_k.svg)", "![Failure classes](semantic_vs_format.svg)",
              "## Public and forgetting coverage", "Format sensitivity has no aggregate weight. Local judges, τ² users "
              "and fixed slices do not establish leaderboard scores. Flexible GSM8K extraction is diagnostic only."]
    for name in ("public","forgetting"):
        counts = Counter((r["category"], r["status"]) for r in data[name])
        lines.extend(f"- {category} — {status} ({n})" for (category,status),n in sorted(counts.items()))
    lines.extend(f"- {k} — {v['status']}, paired change {v.get('delta','unavailable')}" for k,v in comparisons["external"].items())
    lines += ["![Forgetting](forgetting.svg)", "## Compatible latency", "1.5× is an external target."]
    lines.extend(f"- Concurrency {r['concurrency']} — {r['status']}, ratio {r.get('ratio','unavailable')}" for r in data["latency"])
    lines += ["![Utilization](utilization.svg)", "## Safety, provenance and review", "Review new violations, exclusions, "
              "zero residual contamination, source licenses and the upstream hosted synthesis history. Non-commercial "
              "datasets are excluded. Check the raw journals, timing compatibility and resource windows on each GPU "
              "before release. Inconclusive evidence cannot establish non-inferiority."]
    (output / "RESULTS.md").write_text("\n\n".join(lines).replace("|\n\n|","|\n|")+"\n", encoding="utf-8")
    return dict(status=comparisons["status"], path=str(output/"RESULTS.md"))


def regression(evaluation):
    data = derive(evaluation)
    return evaluation.retain("gate.json",dict(status=data["comparisons"]["status"], evidence=canonical_hash(data),
                                                ship=data["comparisons"]["ship"]))
