"""Record-only attribution. Server totals lacking timestamps are never positioned on the timeline."""

import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .critical_path import duration, graph, longest
from .metrics import compare_ttft
from .slo import meets_slo

CATEGORIES = ("prefill", "decode", "vllm_queue", "tool", "guard", "policy", "agent_overhead")
MAX_SKEW = 5_000_000


@dataclass(frozen=True)
class ClockEvidence:
    host: str
    boot: str
    process: str
    wall_ns: int
    monotonic_ns: int
    interval_ns: int
    uncertainty_ns: int
    skew_ns: int = 0
    synchronized: bool = False

    @classmethod
    def capture(cls, process, interval_ns):
        before = time.monotonic_ns()
        wall = time.time_ns()
        after = time.monotonic_ns()
        return cls(
            socket.gethostname(),
            Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            process,
            wall,
            (before + after) // 2,
            interval_ns,
            after - before,
        )


def aligned(records, clocks):
    processes = {r["monotonic_process"] for r in records}
    if any(
        r["clock_quality"] == "resumed_segment"
        or abs(r["end_wall_ns"] - r["start_wall_ns"] - r["duration_ns"]) > MAX_SKEW
        for r in records
    ):
        return False
    offsets = [r["start_wall_ns"] - r["monotonic_start_ns"] for r in records]
    if len(processes) == 1 and max(offsets) - min(offsets) > MAX_SKEW:
        return False
    if len(processes) == 1 and not clocks:
        return True
    if processes != {c.process for c in clocks} or any(
        c.uncertainty_ns < 0 or c.uncertainty_ns + abs(c.skew_ns) > MAX_SKEW for c in clocks
    ):
        return False
    if len({(c.host, c.boot) for c in clocks}) > 1 and not all(c.synchronized for c in clocks):
        return False
    return all(
        abs(r["start_wall_ns"] - r["monotonic_start_ns"] - c.wall_ns + c.monotonic_ns) <= MAX_SKEW
        for r in records
        for c in clocks
        if r["monotonic_process"] == c.process
    )


def analyze(records, *, windows=(), clocks=(), timings=None, problems=(), observation=None, slo=None):
    graph(records)
    roots = [r for r in records if not r["parent_span_id"]]
    if len(roots) != 1:
        raise ValueError("/spans/root")
    root = roots[0]
    start, end = root["start_wall_ns"], root["end_wall_ns"]
    wall = end - start
    issues = list(problems)
    if not aligned(records, clocks):
        return {
            "version": 1,
            "status": "clock_unaligned",
            "critical_path": None,
            "attributed_fraction": None,
            "excluded": [root["span_id"]],
            "task_wall_ns": root["duration_ns"],
        }
    intervals = {key: [] for key in CATEGORIES}
    steps = []
    for r in sorted(records, key=lambda row: row["start_wall_ns"]):
        sid = r["span_id"]
        a, b = r["start_wall_ns"], r["end_wall_ns"]
        if a < start or b > end:
            issues.append(f"{sid}:outside_root")
            continue
        if any(r["dropped"].values()):
            issues.append(f"{sid}:telemetry_dropped")
        category = r["category"]
        if category in ("planning", "memory"):
            category = "agent_overhead"
        if category in intervals:
            intervals[category].append((a, b))
        if r["category"] == "model" and "telltale.attempt" in r["attributes"]:
            values = (timings or {}).get(sid, {})
            steps.append(
                {
                    "span_id": sid,
                    "ttft": compare_ttft(
                        r["attributes"].get("telltale.client_ttft_ms"), values.get("server_ttft_ms")
                    ),
                    "tpot_ms": values.get("predicted_per_token_ms", values.get("tpot_ms")),
                    "itl_ms": values.get("itl_ms"),
                    "prefill_ms": values.get("prompt_ms"),
                    "decode_ms": values.get("predicted_ms"),
                    "queue_ms": values.get("queue_ms"),
                }
            )
    if not windows:
        issues.append("missing_metric_window")
    for w in windows:
        a, b = w["start_ns"], w["end_ns"]
        if not start <= a <= b <= end:
            raise ValueError("/windows/interval")
        if w["category"] is not None:
            intervals[w["category"]].append((a, b))
    for step in steps:
        if step["ttft"]["client_ms"] is None or step["tpot_ms"] is None:
            issues.append(step["span_id"] + ":missing_request_timing")
    budgets = {k: duration(v) for k, v in intervals.items()}
    explained = duration(pair for group in intervals.values() for pair in group)
    budgets["unexplained"] = wall - explained
    if not wall:
        issues.append("zero_wall")
    verdict = meets_slo(observation, slo) if observation and slo and slo.approved and not issues else None
    return {
        "version": 1,
        "status": "incomplete" if issues else "ok",
        "task_wall_ns": wall,
        "steps": steps,
        "category_ns": budgets,
        "fractions": {k: v / wall if wall else None for k, v in budgets.items()},
        "critical_path": asdict(longest(records)),
        "unexplained_ns": wall - explained,
        "attributed_fraction": explained / wall if wall and not issues else None,
        "excluded": issues,
        "slo": verdict,
        "goodput_inputs": asdict(observation) if observation else None,
    }
