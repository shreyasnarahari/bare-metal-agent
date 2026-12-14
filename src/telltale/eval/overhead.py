"""Recompute paired changes from raw, non-aggregated measurements."""

import math
import random
from statistics import median

from ..load.spec import number
from ..overhead import STUDY, pairs


def distribution(samples):
    ordered = sorted(samples)
    return dict(
        n=len(samples),
        median=median(samples),
        p95=ordered[math.ceil(0.95 * len(samples)) - 1],
        p99=ordered[math.ceil(0.99 * len(samples)) - 1],
    )


def phase_metrics(phase):
    rows = phase["rows"]
    clean = [r for r in rows if r["correct"] and r["replay_clean"]]
    minutes = number(phase["wall_s"], positive=True) / 60
    good = None
    if phase.get("approved_slo_sha256") and all(type(r.get("meets_slo")) is bool for r in clean):
        good = sum(r["meets_slo"] for r in clean) / minutes
    return dict(
        correct_per_minute=len(clean) / minutes,
        goodput=good,
        sampled=sum(r["sampled"] for r in rows) / len(rows),
        dropped=sum(r["dropped"] for r in rows) / len(rows),
        overlap_ms=sum(r["guard_overlap_ms"] for r in rows),
    )


def compare(control, treatment):
    paired = pairs(control, treatment)
    if control.get("approved_slo_sha256") != treatment.get("approved_slo_sha256"):
        raise ValueError("configuration_changed:slo")
    tasks, steps, relative, short = [], [], [], []
    for a, b in paired:
        base = number(a["wall_ms"], positive=True)
        change = number(b["wall_ms"], positive=True) - base
        tasks.append(change)
        relative.append(100 * change / base)
        if not a["steps_ms"] or len(a["steps_ms"]) != len(b["steps_ms"]):
            raise ValueError("insufficient_evidence:steps")
        steps.extend(number(y) - number(x) for x, y in zip(a["steps_ms"], b["steps_ms"]))
        if b.get("short_input"):
            short.extend(map(number, b["guard_latency_ms"]))
    cfg = STUDY["bootstrap"]
    rng = random.Random(cfg["seed"])
    boot = sorted(median(rng.choices(tasks, k=len(tasks))) for _ in range(cfg["draws"]))
    enough = len(tasks) >= STUDY["minimum_pairs"]
    result = dict(
        status="measured" if enough else "insufficient_evidence",
        task_ms=distribution(tasks),
        step_ms=distribution(steps),
        task_percent=distribution(relative),
        median_ci95_ms=[boot[int(0.025 * len(boot))], boot[math.ceil(0.975 * len(boot)) - 1]],
        control=phase_metrics(control),
        treatment=phase_metrics(treatment),
        target_met=None,
    )
    if enough and treatment["evidence_class"] == "live":
        arm = treatment["arm"]
        targets = STUDY["targets"]
        if arm == "head100":
            result["target_met"] = median(relative) <= targets["head100_percent"]
        if arm == "qwen3guard" and len(short) >= STUDY["minimum_pairs"]:
            result["short_ms"] = distribution(short)
            result["target_met"] = result["short_ms"]["p95"] <= targets["qwen3guard_short_ms"]
        if arm == "all":
            result["target_met"] = result["step_ms"]["p95"] <= targets["all_ms"]
    return result


def study(measure, *, controlled_store=False):
    results = {}
    for group in ("tracing", "guards"):
        arms = {}
        for arm in STUDY[group]:
            if arm == "content" and not controlled_store:
                arms[arm] = {"status": "unsupported"}
                continue
            record = measure(group, arm)
            arms[arm] = record
            if record["status"] == "ok" and arm != "off" and arms["off"]["status"] == "ok":
                try:
                    record["comparison"] = compare(arms["off"], record)
                except ValueError as exc:
                    record["comparison"] = {"status": str(exc).split(":")[0]}
        results[group] = arms
    return results
