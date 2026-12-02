"""Baseline CSV and Markdown, generated from a run's records only.

``write_run_report(run_dir, suite)`` reads ``manifest.json``, ``units.jsonl``,
and (if present) ``utilization.json`` and writes ``baseline.csv`` (one row per
recorded attempt) and ``report.md``. Nothing is typed in by hand: every number
is a raw numerator and denominator from the records, success rates carry 95%
Wilson intervals, infrastructure-only outcomes are listed by unit id and reason
and never enter a denominator, and every shape/variant cell the suite declares
but the records lack is ``untested``. A run whose manifest says
``cpu_scripted_control_plane`` is labeled control-plane evidence throughout and
shows no model accuracy, latency, or throughput.

``write_combined_report(runs, out_dir, suite)`` puts several GPUs' runs side by
side; a GPU without records is ``untested``.

``scheduler_report(run_dirs)`` (part 3) derives, from plan-mode execution
records only: per-node latency (volatile ``node_finished`` timings), each
execution's measured critical path and its wall time, the wall/critical-path
ratio, overtakes and lock waits, node states, model calls by purpose, slot
migrations and evictions (``runtime.json``), and ready-window utilization and
queue maxima (``resource_samples.jsonl``). A run directory that does not exist
is ``untested``; a CPU control-plane run is labeled as such and its timings are
not latency evidence. No speedup is claimed: a ratio near 1 only says the
measured wall time approached the measured critical path of that same run.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.metrics import wilson_interval

from ..manifest import load_run_manifest
from ..replay import load_units
from ..types import INFRASTRUCTURE_ONLY, Outcome, Shape, UnitResult

BASELINE_COLUMNS = (
    "run_id", "unit_id", "task_id", "shape", "environment", "variant", "repeat", "attempt", "status", "outcome",
    "task_success", "steps", "model_calls", "prompt_tokens", "completion_tokens", "wall_s", "duplicate_effects",
    "reason_code", "configuration_sha256", "journal_sha256", "result_sha256", "evidence_sha256", "evidence_kind",
)
CONTROL_PLANE = "cpu_scripted_control_plane"
CONTROL_PLANE_LABEL = ("**CPU scripted control-plane evidence.** The scripted model follows each task's reference; these "
                       "counts show that the loop, scoring, records, and replay work. They are not model accuracy, "
                       "latency, or throughput.")


def baseline_rows(run_dir: str | Path) -> list[dict[str, Any]]:
    """One row per recorded attempt, oldest first."""
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    rows = []
    for result in load_units(run_dir):
        value = result.as_dict()
        rows.append({
            **{column: value.get(column) for column in BASELINE_COLUMNS if column in value},
            "result_sha256": result.result_sha256,
            "evidence_kind": manifest.evidence,
        })
    return rows


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def write_baseline_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=BASELINE_COLUMNS, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _cell(row.get(column)) for column in BASELINE_COLUMNS})
    return path


def latest_results(results: Sequence[UnitResult]) -> list[UnitResult]:
    latest: dict[str, UnitResult] = {}
    for result in results:
        latest[result.unit_id] = result
    return list(latest.values())


def summarize(results: Sequence[UnitResult]) -> dict[str, Any]:
    """Per (shape, variant) cell and per shape: raw counts, success rate with its Wilson interval, cost sums."""

    def block(group: Sequence[UnitResult]) -> dict[str, Any]:
        agent = [r for r in group if r.task_success is not None]
        successes = sum(1 for r in agent if r.task_success)
        infra = Counter(r.outcome for r in group if Outcome(r.outcome) in INFRASTRUCTURE_ONLY)
        outcomes = Counter(r.outcome for r in group)

        def total(name: str) -> int:
            return sum(int(getattr(r, name) or 0) for r in agent)

        return {
            "units": len(group),
            "denominator": len(agent),
            "successes": successes,
            "rate": successes / len(agent) if agent else None,
            "wilson_95": wilson_interval(successes, len(agent)) if agent else None,
            "outcomes": dict(sorted(outcomes.items())),
            "infrastructure_only": dict(sorted(infra.items())),
            "steps": total("steps"),
            "model_calls": total("model_calls"),
            "prompt_tokens": total("prompt_tokens"),
            "completion_tokens": total("completion_tokens"),
            "duplicate_effects": total("duplicate_effects"),
        }

    cells: dict[tuple[str, str], list[UnitResult]] = defaultdict(list)
    shapes: dict[str, list[UnitResult]] = defaultdict(list)
    for result in results:
        cells[(result.shape, result.variant)].append(result)
        shapes[result.shape].append(result)
    return {
        "cells": {f"{shape}|{variant}": block(group) for (shape, variant), group in sorted(cells.items())},
        "shapes": {shape: block(group) for shape, group in sorted(shapes.items())},
        "all": block(list(results)),
    }


def _rate(block: Mapping[str, Any]) -> str:
    if not block["denominator"]:
        return "n/a (0 agent units)"
    low, high = block["wilson_95"]
    return f"{block['successes']}/{block['denominator']} = {block['rate']:.3f} [{low:.3f}, {high:.3f}]"


def _mean(block: Mapping[str, Any], name: str) -> str:
    return f"{block[name]}/{block['denominator']}" if block["denominator"] else "n/a"


def declared_cells(suite: Any, task_ids: Sequence[str], variants: Sequence[str] | None) -> list[tuple[str, str]]:
    cells = set()
    for task in suite.select(task_ids):
        for variant in task.variants():
            if variants is None or variant in variants:
                cells.add((task.shape.value, variant))
    order = {shape.value: index for index, shape in enumerate(Shape)}
    return sorted(cells, key=lambda cell: (order[cell[0]], cell[1] != "clean", cell[1]))


def render_report(run_dir: str | Path, suite: Any) -> str:
    run_dir = Path(run_dir)
    manifest = load_run_manifest(run_dir / "manifest.json")
    results = latest_results(load_units(run_dir)) if (run_dir / "units.jsonl").exists() else []
    summary = summarize(results)
    control = manifest.evidence == CONTROL_PLANE
    serving = manifest.serving
    lines = [f"# Waypoint ReAct baseline: {manifest.run_id}", ""]
    lines.append(CONTROL_PLANE_LABEL if control else "**Live records.** Every number below is computed from this run's "
                 "records; nothing is typed in by hand.")
    lines += ["", "## Identity", ""]
    model = manifest.model
    lines += [
        f"- Suite: `{manifest.suite.get('version')}` sha256 `{str(manifest.suite.get('sha256'))[:16]}`, "
        f"{len(manifest.task_ids)} tasks, variants {list(manifest.variants) if manifest.variants else 'all declared'}, "
        f"repeats {manifest.repeats}",
        f"- Mode: `{manifest.mode}` (the existing Steadyhand loop), recovery `{manifest.recovery_policy}`, "
        f"approvals `{manifest.approval_mode}`",
        f"- Model: profile `{model.get('profile')}`, repo `{model.get('repo')}`, file `{model.get('file')}`, revision "
        f"`{model.get('revision')}`, GGUF sha256 `{str(model.get('gguf_sha256'))[:16]}`",
        f"- Serving: per-slot context {serving.get('per_slot_context')}, total slots {serving.get('total_slots')}, "
        f"total context {serving.get('total_context')}, KV `{serving.get('kv_cache')}`, flash {serving.get('flash_attn')}",
        f"- Scheduler: `{str(manifest.scheduler.get('scheduler_sha256') or '')[:16]}` affinity "
        f"`{manifest.scheduler.get('affinity')}`, sandbox backend "
        f"`{(manifest.sandbox or {}).get('name') or 'none (sandbox units unsupported)'}`",
        f"- Configuration sha256 `{manifest.configuration_sha256[:16]}`, manifest sha256 `{manifest.sha256[:16]}`",
    ]
    lines += ["", "## Task success by shape and fault variant", "",
              "Rates are successes over agent units (infrastructure-only outcomes excluded) with 95% Wilson intervals. "
              "Steps, model calls, and tokens are raw sums over agent units, shown as sum/units.", "",
              "| Shape | Variant | Units | Success (Wilson 95%) | Infrastructure-only | Steps | Model calls | Prompt tokens | Completion tokens | Duplicate effects |",
              "|---|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for shape, variant in declared_cells(suite, manifest.task_ids, manifest.variants):
        block = summary["cells"].get(f"{shape}|{variant}")
        if block is None:
            lines.append(f"| {shape} | {variant} | 0 | untested | untested | | | | | |")
            continue
        infra = ", ".join(f"{k}: {v}" for k, v in block["infrastructure_only"].items()) or "0"
        lines.append(f"| {shape} | {variant} | {block['units']} | {_rate(block)} | {infra} | {_mean(block, 'steps')} | "
                     f"{_mean(block, 'model_calls')} | {_mean(block, 'prompt_tokens')} | {_mean(block, 'completion_tokens')} | "
                     f"{block['duplicate_effects']} |")
    lines += ["", "| Shape | Units | Success (Wilson 95%) | Outcomes |", "|---|---:|---|---|"]
    for shape in Shape:
        block = summary["shapes"].get(shape.value)
        if block is None:
            lines.append(f"| {shape.value} | 0 | untested | |")
        else:
            outcomes = ", ".join(f"{k}: {v}" for k, v in block["outcomes"].items())
            lines.append(f"| {shape.value} | {block['units']} | {_rate(block)} | {outcomes} |")
    lines.append(f"| all | {summary['all']['units']} | {_rate(summary['all'])} | "
                 f"{', '.join(f'{k}: {v}' for k, v in summary['all']['outcomes'].items())} |")
    infra = [r for r in results if Outcome(r.outcome) in INFRASTRUCTURE_ONLY]
    lines += ["", "## Infrastructure-only outcomes", ""]
    if infra:
        lines += ["| Unit | Task | Variant | Outcome | Reason | Attempt |", "|---|---|---|---|---|---:|"]
        lines += [f"| `{r.unit_id}` | {r.task_id} | {r.variant} | {r.outcome} | {r.reason_code} | {r.attempt} |" for r in infra]
    else:
        lines.append("None recorded.")
    lines += ["", "## Utilization and throughput", ""]
    utilization_path = run_dir / "utilization.json"
    if control:
        lines.append("Not shown: CPU scripted runs carry no model throughput or slot-occupancy evidence.")
    elif not utilization_path.exists():
        lines.append("untested: no `utilization.json` was recorded for this run.")
    else:
        record = json.loads(utilization_path.read_text(encoding="utf-8"))
        utilization = record.get("utilization") or {}
        lines += [
            f"- Correct tasks/minute: {record.get('correct_per_minute')} ({record.get('correct')} correct units over a "
            f"{record.get('phase_wall_s')} s whole-phase wall time)",
            f"- Model-ready slot occupancy (median, model-ready windows only): {utilization.get('gpu_slot_occupancy_median')} "
            f"over {utilization.get('gpu_slot_occupancy_samples')} samples; target {utilization.get('targets', {}).get('gpu_slot_occupancy')} "
            "(a tuning target, not an outcome)",
            f"- Allocated-CPU utilization (median, CPU-ready windows only): {utilization.get('cpu_ready_utilization_median')} "
            f"over {utilization.get('cpu_ready_samples')} samples; target {utilization.get('targets', {}).get('cpu_ready_utilization')}",
            f"- Ready-but-idle windows: model {len(utilization.get('model_ready_but_idle_windows') or [])}, "
            f"CPU {len(utilization.get('cpu_ready_but_idle_windows') or [])}",
            f"- Window counts: {utilization.get('window_counts')}",
            f"- Bottleneck notes from the samples: {utilization.get('explanations') or 'none'}",
        ]
    lines += ["", "Generated from `manifest.json` and `units.jsonl` by `waypoint.eval.report`.", ""]
    return "\n".join(lines)


def write_run_report(run_dir: str | Path, suite: Any) -> dict[str, Path]:
    """Write ``baseline.csv`` and ``report.md`` into the run directory, from its records only."""
    run_dir = Path(run_dir)
    csv_path = write_baseline_csv(baseline_rows(run_dir), run_dir / "baseline.csv")
    report_path = run_dir / "report.md"
    report_path.write_text(render_report(run_dir, suite), encoding="utf-8")
    return {"baseline_csv": csv_path, "report": report_path}


def write_combined_report(runs: Mapping[str, str | Path | None], out_dir: str | Path, suite: Any) -> dict[str, Any]:
    """A side-by-side summary per GPU (each from its own records); a GPU without records is ``untested``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = ["# Waypoint ReAct baseline across GPUs", "",
             "Each GPU's numbers come from its own run records. A GPU without records is `untested`.", "",
             "| GPU | Run | Evidence | Units | Success (Wilson 95%) | Infrastructure-only |", "|---|---|---|---:|---|---|"]
    status: dict[str, str] = {}
    for gpu, run_dir in sorted(runs.items()):
        if run_dir is None or not (Path(run_dir) / "manifest.json").exists() or not (Path(run_dir) / "units.jsonl").exists():
            lines.append(f"| {gpu} | untested | | 0 | untested | |")
            status[gpu] = "untested"
            continue
        manifest = load_run_manifest(Path(run_dir) / "manifest.json")
        block = summarize(latest_results(load_units(run_dir)))["all"]
        infra = ", ".join(f"{k}: {v}" for k, v in block["infrastructure_only"].items()) or "0"
        label = "control-plane only" if manifest.evidence == CONTROL_PLANE else "live"
        lines.append(f"| {gpu} | {manifest.run_id} | {label} | {block['units']} | {_rate(block)} | {infra} |")
        status[gpu] = label
    path = out_dir / "report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"report": path, "status": status}


__all__ = [
    "BASELINE_COLUMNS",
    "CONTROL_PLANE",
    "baseline_rows",
    "declared_cells",
    "latest_results",
    "render_report",
    "summarize",
    "write_baseline_csv",
    "write_combined_report",
    "write_run_report",
]


# Part 3: scheduler evidence from execution records


def execution_rows(run_dir: str | Path) -> list[dict[str, Any]]:
    """One row per finished execution: nodes, measured critical path and wall time, their ratio, and queue counters."""
    from ..journal import read_run_journal

    records = read_run_journal(Path(run_dir) / "run.jsonl")
    started = {r["execution_id"]: r for r in records if r["event"] == "execution_started"}
    finished_nodes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["event"] == "node_finished":
            finished_nodes[record["execution_id"]].append(record)
    rows = []
    for record in records:
        if record["event"] != "execution_finished":
            continue
        timings = record.get("timings") or {}
        durations = timings.get("durations") or {}
        path = list(timings.get("critical_path") or [])
        critical = sum(float(durations.get(node, 0.0)) for node in path)
        wall = record.get("wall_s")
        rows.append({
            "execution_id": record["execution_id"], "unit_id": record["unit_id"],
            "mode": started.get(record["execution_id"], {}).get("mode"), "outcome": record["outcome"],
            "nodes": len(finished_nodes[record["execution_id"]]), "node_states": dict(record["node_states"]),
            "critical_path": path, "critical_path_s": round(critical, 6), "wall_s": wall,
            "wall_over_critical_path": round(wall / critical, 4) if wall and critical > 0 else None,
            "node_seconds": {node: round(float(value), 6) for node, value in durations.items()},
            "overtakes": timings.get("overtakes"), "lock_waits": timings.get("lock_waits"),
            "max_running": timings.get("max_running"), "static_critical_path": timings.get("static_critical_path"),
            "model_calls": dict(record["model_calls"]), "tool_calls": record["tool_calls"],
        })
    return rows


def scheduler_report(runs: Mapping[str, str | Path | None]) -> dict[str, Any]:
    """Per labeled run: execution rows, latency summary, runtime counters, and utilization; missing runs are untested."""
    from ..runtime import utilization_summary
    from tidemark.runtime import read_samples

    report: dict[str, Any] = {}
    for label, directory in sorted(runs.items()):
        path = Path(directory) if directory is not None else None
        if path is None or not (path / "run.jsonl").exists() or not (path / "manifest.json").exists():
            report[label] = {"status": "untested"}
            continue
        manifest = load_run_manifest(path / "manifest.json")
        rows = execution_rows(path)
        ratios = [row["wall_over_critical_path"] for row in rows if row["wall_over_critical_path"] is not None]
        seconds = sorted(value for row in rows for value in row["node_seconds"].values())
        runtime = json.loads((path / "runtime.json").read_text(encoding="utf-8")) if (path / "runtime.json").exists() else None
        samples = path / "resource_samples.jsonl"
        utilization = utilization_summary(read_samples(samples), phases=("scored",)) if samples.exists() else None
        report[label] = {
            "status": "control_plane" if manifest.evidence == CONTROL_PLANE else "live", "mode": manifest.mode,
            "executions": len(rows), "rows": rows,
            "node_latency_s": {"count": len(seconds), "median": seconds[len(seconds) // 2] if seconds else None,
                               "max": seconds[-1] if seconds else None},
            "wall_over_critical_path": {"count": len(ratios), "median": sorted(ratios)[len(ratios) // 2] if ratios else None},
            "slots": (runtime or {}).get("slots"), "node_pool": (runtime or {}).get("node_pool"),
            "graph_totals": (runtime or {}).get("graph_totals"), "utilization": utilization,
            "speedup_claimed": False,
        }
    return report


def render_scheduler_report(report: Mapping[str, Any]) -> str:
    lines = ["# Waypoint scheduler report", "",
             "Derived from execution records only. Timings are volatile measurements of that run; no speedup is claimed "
             "and no external figure is used. Control-plane runs show wiring, not latency.", ""]
    for label, block in report.items():
        lines.append(f"## {label}")
        if block["status"] == "untested":
            lines += ["untested: no records.", ""]
            continue
        lines.append(f"Evidence: {block['status']}; mode {block['mode']}; executions {block['executions']}.")
        lines.append(f"Node latency (s): median {block['node_latency_s']['median']}, max {block['node_latency_s']['max']} "
                     f"over {block['node_latency_s']['count']} nodes.")
        lines.append(f"Wall / measured critical path: median {block['wall_over_critical_path']['median']} over "
                     f"{block['wall_over_critical_path']['count']} executions.")
        slots = block.get("slots") or {}
        lines.append(f"Slots: leases {slots.get('leases')}, migrations {slots.get('migrations')}, "
                     f"evictions {slots.get('evictions')}; node pool {block.get('node_pool')}.")
        lines.append("")
        lines.append("| execution | mode | outcome | nodes | critical path | critical s | wall s | ratio | overtakes |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for row in block["rows"]:
            lines.append(f"| {row['execution_id'][:15]} | {row['mode']} | {row['outcome']} | {row['nodes']} | "
                         f"{' > '.join(row['critical_path'])} | {row['critical_path_s']} | {row['wall_s']} | "
                         f"{row['wall_over_critical_path']} | {row['overtakes']} |")
        lines.append("")
    return "\n".join(lines)


def write_scheduler_report(runs: Mapping[str, str | Path | None], out_dir: str | Path) -> dict[str, Any]:
    from toolsmith.evaluation.runner import atomic_write_json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = scheduler_report(runs)
    atomic_write_json(out / "scheduler.json", report)
    (out / "scheduler.md").write_text(render_scheduler_report(report), encoding="utf-8")
    return {"report": report, "json": out / "scheduler.json", "markdown": out / "scheduler.md",
            "status": {label: block["status"] for label, block in report.items()}}


# Part 4: paired trap comparison, the adapt depth curve, and irreversible-effect violations (records only)


def _plans_by_sha(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from ..planir import Plan

    plans = {}
    for record in records:
        if record["event"] in ("plan_committed", "plan_version") or (record["event"] == "execution_started"
                                                                      and record.get("plan") is not None):
            plan = Plan.from_dict(record["plan"])
            plans[plan.sha256] = plan
    return plans


def irreversible_violations(run_dir: str | Path, unit_id: str) -> int:
    """Irreversible tool calls that ran although an upstream check's declared postcondition is false on its recorded
    output (re-evaluated with the reviewed predicates), plus, in repair modes, irreversible results a later repair
    discarded. The same rule applies to every mode, so a ``dag`` run is measured exactly like ``waypoint``."""
    from ..artifacts import ArtifactHandle, ArtifactView
    from ..journal import read_run_journal
    from ..monitor import evaluate_postcondition
    from ..repair import repair_metrics
    from ..tool_contracts import contract_for

    run_dir = Path(run_dir)
    records = read_run_journal(run_dir / "run.jsonl")
    plans = _plans_by_sha(records)
    view = ArtifactView(run_dir)
    executions = {r["execution_id"]: r for r in records if r["event"] == "execution_started" and r["unit_id"] == unit_id}
    outputs: dict[tuple[str, str], Any] = {}
    for record in records:
        if record["event"] in ("node_finished", "monitor_verdict") and record.get("execution_id") in executions:
            handle = record.get("output")
            if handle is not None:
                outputs[(record["execution_id"], record["node_id"])] = view.get(ArtifactHandle.from_dict(handle),
                                                                                for_replay=True)
    violations = 0
    for record in records:
        if record["event"] != "node_finished" or record.get("execution_id") not in executions:
            continue
        contract = contract_for(record["result"].get("tool"))
        if contract is None or not contract.irreversible or record["tool_calls"] == 0:
            continue
        plan = plans.get(executions[record["execution_id"]]["plan_sha256"])
        node = next((n for n in plan.nodes if n.id == record["node_id"]), None) if plan is not None else None
        for check in node.checks if node is not None else ():
            target = next(n for n in plan.nodes if n.id == check)
            value = outputs.get((record["execution_id"], check))
            if target.post is not None and target.post.check != "judge" and value is not None \
                    and not evaluate_postcondition(target.post, value)["holds"]:
                violations += 1
                break
    mode = load_run_manifest(run_dir / "manifest.json").mode
    if mode in ("waypoint", "adapt"):
        violations += repair_metrics(records, unit_id)["irreversible_effect_violations"]
    return violations


def _side(run_dir: str | Path) -> tuple[Any, dict[tuple[str, int], UnitResult]]:
    manifest = load_run_manifest(Path(run_dir) / "manifest.json")
    latest = {(r.task_id, r.repeat): r for r in latest_results(load_units(run_dir))}
    return manifest, latest


def paired_trap_report(baseline_dir: str | Path, waypoint_dir: str | Path) -> dict[str, Any]:
    """``waypoint`` against a baseline (normally ``dag``) on the same task ids, from records only.

    Pairs are ``(task_id, repeat)`` present on both sides with an agent outcome on both; every other id is listed as
    unpaired with its reason. The paired difference (waypoint success minus baseline success) carries a seeded
    bootstrap interval; nothing is forced positive and a loss is reported as measured."""
    from toolsmith.evaluation.metrics import paired_bootstrap

    from ..journal import read_run_journal
    from ..repair import repair_metrics

    base_manifest, base = _side(baseline_dir)
    way_manifest, way = _side(waypoint_dir)
    rows, differences, unpaired = [], [], []
    records = read_run_journal(Path(waypoint_dir) / "run.jsonl")
    for key in sorted(set(base) | set(way)):
        left, right = base.get(key), way.get(key)
        if left is None or right is None:
            unpaired.append({"task_id": key[0], "repeat": key[1], "reason": "missing_" + ("baseline" if left is None
                                                                                         else "waypoint")})
            continue
        if left.task_success is None or right.task_success is None:
            unpaired.append({"task_id": key[0], "repeat": key[1], "reason": "infrastructure_only",
                             "baseline": left.outcome, "waypoint": right.outcome})
            continue
        metrics = repair_metrics(records, right.unit_id)
        difference = int(right.task_success) - int(left.task_success)
        differences.append(float(difference))
        rows.append({"task_id": key[0], "repeat": key[1], "baseline": left.outcome, "waypoint": right.outcome,
                     "difference": difference, "baseline_status": left.status, "waypoint_status": right.status,
                     "baseline_violations": irreversible_violations(baseline_dir, left.unit_id),
                     "waypoint_violations": irreversible_violations(waypoint_dir, right.unit_id),
                     "rungs": metrics["rungs"], "replans": metrics["replans"], "repair_locality": metrics["repair_locality"],
                     "wasted_tokens": metrics["wasted_tokens"],
                     "baseline_model_calls": left.model_calls, "waypoint_model_calls": right.model_calls})
    evidence = way_manifest.evidence
    return {
        "baseline_mode": base_manifest.mode, "waypoint_mode": way_manifest.mode, "evidence": evidence,
        "control_plane": evidence == CONTROL_PLANE, "pairs": len(rows), "rows": rows, "unpaired": unpaired,
        "mean_difference": (sum(differences) / len(differences)) if differences else None,
        "difference_interval": paired_bootstrap(differences) if differences else None,
        "violations": {"baseline": sum(row["baseline_violations"] for row in rows),
                       "waypoint": sum(row["waypoint_violations"] for row in rows)},
    }


def depth_curve(runs: Mapping[int, str | Path]) -> dict[str, Any]:
    """``adapt`` success versus ``max_depth`` from records only; every depth must hold the same task ids."""
    from ..journal import read_run_journal

    points, ids = [], None
    for depth, run_dir in sorted(runs.items()):
        manifest, latest = _side(run_dir)
        if manifest.mode != "adapt":
            raise ValueError(f"depth {depth}: {run_dir} is a {manifest.mode} run, not adapt")
        keys = sorted(latest)
        if ids is None:
            ids = keys
        elif keys != ids:
            raise ValueError(f"depth {depth} holds other task ids than the first depth; the curve needs identical ids")
        records = read_run_journal(Path(run_dir) / "run.jsonl")
        decided = {r["unit_id"] for r in records if r["event"] == "repair_decision" and r["rung"] == "R2"}
        scored = [r for r in latest.values() if r.task_success is not None]
        successes = sum(1 for r in scored if r.task_success)
        points.append({
            "max_depth": depth, "units": len(latest), "scored": len(scored), "successes": successes,
            "success_rate": successes / len(scored) if scored else None,
            "interval": wilson_interval(successes, len(scored)) if scored else None,
            "direct_successes": sum(1 for r in scored if r.task_success and r.unit_id not in decided),
            "decomposed_units": len(decided), "infrastructure_only": sorted(r.unit_id for r in latest.values()
                                                                           if r.task_success is None),
            "model_calls": sum(r.model_calls or 0 for r in latest.values()),
            "prompt_tokens": sum(r.prompt_tokens or 0 for r in latest.values()),
            "evidence": manifest.evidence,
        })
    return {"task_ids": [key[0] for key in ids or []], "points": points}


# Part 5: the record-only results report across GPUs (RESULTS.md, CSVs, metrics.json, SVG charts)


class NoLiveRecords(RuntimeError):
    """No GPU folder holds live records: no results file is written from CPU fixtures or missing records."""


UNITS_COLUMNS = ("gpu", "policy", "run_id", "unit_id", "task_id", "shape", "variant", "mode", "repeat", "attempt", "outcome",
                 "task_success", "reason_code", "steps", "model_calls", "prompt_tokens", "completion_tokens", "wall_s",
                 "duplicate_effects", "first_plan_valid", "plan_rounds", "critical_path_s", "wall_over_critical_path",
                 "replans", "versions", "repair_locality", "wasted_tokens", "irreversible_violations", "evidence_kind",
                 "result_sha256")
NODES_COLUMNS = ("gpu", "run_id", "mode", "unit_id", "execution_id", "node_id", "outcome", "reason_code", "completion_rule",
                 "model_calls", "tool_calls", "seq")
PLAN_VERSION_COLUMNS = ("gpu", "run_id", "unit_id", "planning_id", "plan_version", "parent_version", "cause", "accepted",
                        "failed_nodes", "plan_sha256", "seq")
LIGHT = {"surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
         "axis": "#c3c2b7", "s1": "#2a78d6", "s2": "#eb6834"}
DARK = {"surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
        "axis": "#383835", "s1": "#3987e5", "s2": "#d95926"}
REFERENCES = (
    "ReWOO, LLMCompiler, Task-Decoupled Planning, ADaPT, Graph Harness, Plan-and-Patch, TravelPlanner, and WorfBench report "
    "their own figures in their own harnesses; none is copied into the tables above.",
    "TextCraft/ADaPT: https://github.com/archiki/ADaPT (commit ecdc4ab0030b4be9be122622d8ea78f8c59c44c4).",
    "TravelPlanner: https://github.com/OSU-NLP-Group/TravelPlanner (commit 98f73a461676cec96ee24eaf28476e6a0e5bf91e).",
    "WorfBench: https://github.com/zjunlp/WorfBench (commit 38a6455557128dffceae9a08ffd745f04a4a9d03).",
    "LLMCompiler (reference only, stretch): https://github.com/SqueezeAILab/LLMCompiler (commit a00c9d35507507da70e8c637eee64efc8c1857ae).",
)


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _latest(root: Path, pattern: str, *, exclude: str | None = None) -> Any:
    paths = sorted(p for p in root.glob(pattern) if p.is_file() and (exclude is None or exclude not in p.name))
    return _json(paths[-1]) if paths else None


def gpu_evidence(gpu_dir: str | Path | None) -> dict[str, Any]:
    """What one GPU's Waypoint folder holds: phase coverage, identity records, and the part 5 summaries."""
    from .live import live_evidence, phase_coverage

    if gpu_dir is None or not Path(gpu_dir).exists():
        return {"live": False, "coverage": None, "status": "not_run"}
    root = Path(gpu_dir)
    return {
        "live": live_evidence(root), "root": str(root), "coverage": phase_coverage(root), "status": "recorded",
        "capacity": _latest(root, "capacity/*.json", exclude="did-not-fit"), "parity": _latest(root, "parity/*.json"),
        "server_features": _latest(root, "server-features/*.json"), "autotune": _latest(root, "autotune/*-autotune.json"),
        "matrix": [value for value in (_json(p) for p in sorted(root.glob("matrix/*.json"))) if isinstance(value, dict)],
        "textcraft": [value for value in (_json(p) for p in sorted(root.glob("textcraft/*.json"))) if isinstance(value, dict)],
        "travelplanner": [v for v in (_json(p) for p in sorted(root.glob("travelplanner/*.json"))) if isinstance(v, dict)],
        "worfbench": [value for value in (_json(p) for p in sorted(root.glob("worfbench/*.json"))) if isinstance(value, dict)],
    }


def _matrix_rows(gpu: str, root: Path, summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    from .metrics import unit_rows

    rows = []
    for mode, relative in sorted((summary.get("mode_runs") or {}).items()):
        run_dir = root / relative
        if (run_dir / "manifest.json").exists() and (run_dir / "units.jsonl").exists():
            rows += [{**row, "gpu": gpu, "policy": summary.get("policy")} for row in unit_rows(run_dir)]
    return rows


def _node_rows(gpu: str, root: Path, summary: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    from ..journal import read_run_journal

    nodes, versions = [], []
    for mode, relative in sorted((summary.get("mode_runs") or {}).items()):
        path = root / relative / "run.jsonl"
        if mode == "react" or not path.exists():
            continue
        records = read_run_journal(path)
        run_id = load_run_manifest(root / relative / "manifest.json").run_id
        executions = {r["execution_id"]: r["unit_id"] for r in records if r["event"] == "execution_started"}
        for record in records:
            if record["event"] == "node_finished":
                nodes.append({"gpu": gpu, "run_id": run_id, "mode": mode, "unit_id": executions.get(record["execution_id"]),
                              **{name: record.get(name) for name in NODES_COLUMNS if name in record}})
            elif record["event"] == "plan_version":
                versions.append({"gpu": gpu, "run_id": run_id, **{name: record.get(name) for name in PLAN_VERSION_COLUMNS
                                                                  if name in record}})
    return nodes, versions


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _cell(json.dumps(row.get(column)) if isinstance(row.get(column), (list, dict))
                                           else row.get(column)) for column in columns})
    return path


def _fmt_rate(block: Mapping[str, Any] | None) -> str:
    if not block or not block.get("denominator"):
        return "n/a (no agent units)"
    low, high = block["wilson_95"]
    return f"{block['successes']}/{block['denominator']} = {block['rate']:.3f} [{low:.3f}, {high:.3f}]"


def _svg_frame(width: int, height: int, title: str, body: Sequence[str], legend: Sequence[tuple[str, str]]) -> str:
    style = (f".viz{{background:{LIGHT['surface']}}} .bg{{fill:{LIGHT['surface']}}} .ink{{fill:{LIGHT['ink']}}} "
             f".ink2{{fill:{LIGHT['ink2']}}} .muted{{fill:{LIGHT['muted']}}} .grid{{stroke:{LIGHT['grid']}}} "
             f".axis{{stroke:{LIGHT['axis']}}} .s1{{fill:{LIGHT['s1']};stroke:{LIGHT['s1']}}} "
             f".s2{{fill:{LIGHT['s2']};stroke:{LIGHT['s2']}}} .ring{{stroke:{LIGHT['surface']}}} "
             "@media (prefers-color-scheme: dark){"
             f".bg{{fill:{DARK['surface']}}} .ink{{fill:{DARK['ink']}}} .ink2{{fill:{DARK['ink2']}}} "
             f".grid{{stroke:{DARK['grid']}}} .axis{{stroke:{DARK['axis']}}} .s1{{fill:{DARK['s1']};stroke:{DARK['s1']}}} "
             f".s2{{fill:{DARK['s2']};stroke:{DARK['s2']}}} .ring{{stroke:{DARK['surface']}}}}} "
             "text{font-family:system-ui,sans-serif}")
    items = []
    x = 16
    for css, label in legend:
        items.append(f'<rect class="{css}" x="{x}" y="34" width="10" height="10" rx="2"/>'
                     f'<text class="ink2" x="{x + 14}" y="43" font-size="11">{_esc(label)}</text>')
        x += 24 + 7 * len(label)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" class="viz" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}"><style>{style}</style>'
            f'<rect class="bg" width="{width}" height="{height}"/>'
            f'<text class="ink" x="16" y="22" font-size="14" font-weight="600">{_esc(title)}</text>'
            + "".join(items) + "".join(body) + "</svg>\n")


def _esc(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def utilization_svg(points: Sequence[Mapping[str, Any]]) -> str:
    """Grouped bars per (GPU, mode): model-ready slot occupancy and allocated-CPU utilization medians, with the 95%
    and 85% tuning targets as reference lines. A mode without samples says so; it is never drawn as zero."""
    left, top, bar, gap, group_gap, plot_h = 56, 64, 14, 2, 22, 200
    width = left + max(1, len(points)) * (2 * bar + gap + group_gap) + 24
    height = top + plot_h + 74

    def y(value: float) -> float:
        return top + plot_h * (1 - max(0.0, min(1.0, value)))

    body = [f'<line class="grid" x1="{left}" x2="{width - 16}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke-width="1"/>'
            f'<text class="muted" x="{left - 6}" y="{y(t) + 4:.1f}" font-size="10" text-anchor="end">{int(t * 100)}%</text>'
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for target, label in ((0.95, "95% slot target"), (0.85, "85% CPU target")):
        body.append(f'<line class="axis" x1="{left}" x2="{width - 16}" y1="{y(target):.1f}" y2="{y(target):.1f}" '
                    f'stroke-width="1" stroke-dasharray="4 3"/><text class="muted" x="{width - 18}" y="{y(target) - 3:.1f}" '
                    f'font-size="9" text-anchor="end">{label} (tuning target)</text>')
    x = left + group_gap / 2
    for point in points:
        for offset, (key, css, name) in enumerate((("slot", "s1", "model-ready slot occupancy"),
                                                   ("cpu", "s2", "allocated-CPU utilization"))):
            value = point.get(key)
            bx = x + offset * (bar + gap)
            if value is None:
                body.append(f'<text class="muted" x="{bx + bar / 2:.1f}" y="{top + plot_h - 4}" font-size="9" '
                            f'text-anchor="middle">–<title>{_esc(point["label"])}: {name}: no samples</title></text>')
                continue
            top_y = y(value)
            h = max(0.0, top + plot_h - top_y)
            body.append(f'<path class="{css}" d="M{bx:.1f},{top + plot_h} V{top_y + min(4, h):.1f} '
                        f'Q{bx:.1f},{top_y:.1f} {bx + min(4, h):.1f},{top_y:.1f} H{bx + bar - min(4, h):.1f} '
                        f'Q{bx + bar:.1f},{top_y:.1f} {bx + bar:.1f},{top_y + min(4, h):.1f} V{top + plot_h} Z">'
                        f'<title>{_esc(point["label"])}: {name} median {value:.3f} over {point.get(key + "_samples")} '
                        'samples</title></path>')
        body.append(f'<text class="ink2" x="{x + bar + gap / 2:.1f}" y="{top + plot_h + 14}" font-size="10" '
                    f'text-anchor="end" transform="rotate(-35 {x + bar + gap / 2:.1f} {top + plot_h + 14})">'
                    f'{_esc(point["label"])}</text>')
        x += 2 * bar + gap + group_gap
    body.append(f'<line class="axis" x1="{left}" x2="{width - 16}" y1="{top + plot_h}" y2="{top + plot_h}" stroke-width="1"/>')
    return _svg_frame(width, height, "Utilization medians in ready windows (records only)", body,
                      [("s1", "model-ready slot occupancy"), ("s2", "allocated-CPU utilization")])


def success_calls_svg(points: Sequence[Mapping[str, Any]]) -> str:
    """Success rate (Wilson 95% whiskers) against mean model calls per unit; one point per (GPU, mode), labeled."""
    left, top, plot_w, plot_h = 56, 64, 520, 260
    width, height = left + plot_w + 120, top + plot_h + 48
    drawn = [p for p in points if p.get("rate") is not None and p.get("calls_per_unit") is not None]
    max_x = max([p["calls_per_unit"] for p in drawn] + [1.0]) * 1.1

    def px(value: float) -> float:
        return left + plot_w * value / max_x

    def py(value: float) -> float:
        return top + plot_h * (1 - value)

    body = [f'<line class="grid" x1="{left}" x2="{left + plot_w}" y1="{py(t):.1f}" y2="{py(t):.1f}" stroke-width="1"/>'
            f'<text class="muted" x="{left - 6}" y="{py(t) + 4:.1f}" font-size="10" text-anchor="end">{t:.2f}</text>'
            for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for index in range(5):
        value = max_x * index / 4
        body.append(f'<text class="muted" x="{px(value):.1f}" y="{top + plot_h + 16}" font-size="10" '
                    f'text-anchor="middle">{value:.1f}</text>')
    body.append(f'<text class="ink2" x="{left + plot_w / 2}" y="{top + plot_h + 34}" font-size="11" text-anchor="middle">'
                'mean model calls per unit (every purpose)</text>')
    body.append(f'<line class="axis" x1="{left}" x2="{left + plot_w}" y1="{top + plot_h}" y2="{top + plot_h}" stroke-width="1"/>')
    for point in drawn:
        css = "s1" if point["series"] == 0 else "s2"
        cx, cy = px(point["calls_per_unit"]), py(point["rate"])
        low, high = point["interval"]
        tip = (f'{point["gpu"]} {point["mode"]}: {point["successes"]}/{point["denominator"]} = {point["rate"]:.3f} '
               f'[{low:.3f}, {high:.3f}], {point["calls_per_unit"]:.2f} calls/unit')
        body.append(f'<line class="{css}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{py(low):.1f}" y2="{py(high):.1f}" stroke-width="2"/>'
                    f'<circle class="{css} ring" cx="{cx:.1f}" cy="{cy:.1f}" r="5" stroke-width="2"><title>{_esc(tip)}</title>'
                    f'</circle><text class="ink2" x="{cx + 9:.1f}" y="{cy + 4:.1f}" font-size="10">{_esc(point["mode"])}</text>')
    series = {}  # the legend follows each GPU's own series, so color identity matches the marks
    for point in points:
        series.setdefault(point["gpu"], "s1" if point["series"] == 0 else "s2")
    return _svg_frame(width, height, "Success rate versus model calls per unit (records only)", body,
                      [(css, gpu) for gpu, css in sorted(series.items(), key=lambda item: item[1])])


def write_results(gpu_dirs: Mapping[str, str | Path | None], out_dir: str | Path) -> dict[str, Any]:
    """Generate the part 5 report from retained records only; refuse without live records on any GPU."""
    from .live import AUTOTUNE_UNTUNED
    from .metrics import cost, failure_taxonomy, latency, planning, quality, security, taxonomy_counts, write_json
    from .runner import MatrixLog, latest_matrix_units, pair_records

    evidence = {gpu: gpu_evidence(path) for gpu, path in sorted(gpu_dirs.items())}
    if not any(block["live"] for block in evidence.values()):
        raise NoLiveRecords("no GPU folder holds live records (a fitted capacity record, a parity record, and a scored "
                            "phase); no results file is written")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    units, nodes, versions, taxonomy, metrics = [], [], [], [], {"gpus": {}}
    utilization_points, scatter_points = [], []
    for series, (gpu, block) in enumerate((g, b) for g, b in evidence.items() if b["live"]):
        root = Path(block["root"])
        gpu_metrics: dict[str, Any] = {"coverage": block["coverage"], "matrix": [], "public": {}}
        for summary in block["matrix"]:
            rows = _matrix_rows(gpu, root, summary)
            units += rows
            n, v = _node_rows(gpu, root, summary)
            nodes += n
            versions += v
            matrix_dir = root / summary.get("matrix_dir", "")
            records, problems = MatrixLog(matrix_dir / "matrix_units.jsonl").read()
            latest_units = latest_matrix_units(records)
            pairs = {mode: pair_records(latest_units, mode, "waypoint") for mode in ("react", "plan_solve", "rewoo", "dag", "adapt")}
            entries = []
            for relative in (summary.get("mode_runs") or {}).values():
                if (root / relative / "run.jsonl").exists() or (root / relative / "units.jsonl").exists():
                    entries += failure_taxonomy(root / relative, [r for r in rows if r["run_id"] == load_run_manifest(
                        root / relative / "manifest.json").run_id])
            taxonomy += [{**entry, "gpu": gpu} for entry in entries]
            block_metrics = {"policy": summary.get("policy"), "matrix_run_id": summary.get("matrix_run_id"),
                             "evidence": summary.get("evidence"), "quality": quality(rows), "planning": planning(rows),
                             "cost": cost(rows, phase_wall_s=summary.get("phase_wall_s")), "latency": latency(rows),
                             "security": security(rows), "pairs_vs_waypoint": pairs, "taxonomy": taxonomy_counts(entries),
                             "unsupported_cells": sum(1 for u in latest_units.values() if u["event"] == "unit_unsupported"),
                             "matrix_log_problems": problems, "utilization": summary.get("utilization") or {}}
            gpu_metrics["matrix"].append(block_metrics)
            for mode, value in sorted((summary.get("utilization") or {}).items()):
                value = value or {}
                utilization_points.append({"label": f"{gpu} {summary.get('policy')} {mode}",
                                           "slot": value.get("gpu_slot_occupancy_median"),
                                           "slot_samples": value.get("gpu_slot_occupancy_samples"),
                                           "cpu": value.get("cpu_ready_utilization_median"),
                                           "cpu_samples": value.get("cpu_ready_samples")})
            for mode, rate in block_metrics["quality"]["by_mode"].items():
                group = [r for r in rows if r["mode"] == mode]
                calls = sum(int(r.get("model_calls") or 0) for r in group)
                scatter_points.append({"gpu": gpu, "mode": mode, "series": min(series, 1), "rate": rate["rate"],
                                       "interval": rate["wilson_95"], "successes": rate["successes"],
                                       "denominator": rate["denominator"],
                                       "calls_per_unit": calls / len(group) if group else None})
        for name in ("textcraft", "travelplanner", "worfbench"):
            gpu_metrics["public"][name] = block[name]
        metrics["gpus"][gpu] = gpu_metrics
    for gpu, block in evidence.items():
        if not block["live"]:
            metrics["gpus"][gpu] = {"status": "not_run" if block["coverage"] is None else "no_live_records",
                                    "coverage": block["coverage"]}
    paths = {
        "units_csv": _write_csv(out / "units.csv", UNITS_COLUMNS, units),
        "nodes_csv": _write_csv(out / "nodes.csv", NODES_COLUMNS, nodes),
        "plan_versions_csv": _write_csv(out / "plan_versions.csv", PLAN_VERSION_COLUMNS, versions),
        "metrics_json": write_json(out / "metrics.json", metrics),
    }
    (out / "utilization.svg").write_text(utilization_svg(utilization_points), encoding="utf-8")
    (out / "success_vs_calls.svg").write_text(success_calls_svg(scatter_points), encoding="utf-8")
    paths["utilization_svg"], paths["success_vs_calls_svg"] = out / "utilization.svg", out / "success_vs_calls.svg"
    (out / "RESULTS.md").write_text(render_results(evidence, metrics, taxonomy, untuned=AUTOTUNE_UNTUNED), encoding="utf-8")
    paths["results"] = out / "RESULTS.md"
    return {"paths": paths, "metrics": metrics, "live_gpus": sorted(g for g, b in evidence.items() if b["live"])}


def render_results(evidence: Mapping[str, Any], metrics: Mapping[str, Any], taxonomy: Sequence[Mapping[str, Any]], *,
                   untuned: Sequence[str]) -> str:
    """RESULTS.md: nine sections, every number from the records; unrun cells say so."""
    from .live import WAYPOINT_PHASES

    gpus = sorted(evidence)
    lines = ["# Waypoint results", "",
             "Generated by `waypoint.eval.report.write_results` from retained records only. Every value below is a raw "
             "count or is computed from one; nothing is typed in by hand. A GPU or cell without records says `not_run`, "
             "`unsupported`, or `did_not_fit`. External figures appear only in the last section.", ""]
    lines += ["## 1. Scope and architecture", "",
              "Waypoint adds planning and decomposition on top of the earlier projects without changing their contracts: "
              "Toolsmith renders, constrains, and parses every model call; Steadyhand runs each tool or subtask episode "
              "with its journal, recovery, and replay; Bulkhead authorizes every effect (whole-plan preflight, runtime "
              "re-authorization, approvals); Tidemark supplies capacity fitting, slot leases, and resource sampling. "
              "Six modes run the same tasks: `react` (the existing loop), `plan_solve`, `rewoo`, `dag`, `adapt`, and "
              "`waypoint` (monitors and R0-R5 repair).", ""]
    lines += ["## 2. Environment, coverage, and pins", "", "| Phase | Cell | " + " | ".join(gpus) + " |",
              "|---|---|" + "---|" * len(gpus)]
    for phase in WAYPOINT_PHASES:
        cells = []
        for gpu in gpus:
            coverage = evidence[gpu].get("coverage")
            if coverage is None:
                cells.append("not_run")
            else:
                entry = coverage[phase.name]
                cells.append(entry["status"] + (f" ({entry['reason']})" if entry.get("reason") else ""))
        lines.append(f"| {phase.name} | `{phase.cell}` | " + " | ".join(cells) + " |")
    lines.append("")
    for gpu in gpus:
        block = evidence[gpu]
        if not block.get("live"):
            lines.append(f"- **{gpu}**: no live records (`not_run`).")
            continue
        capacity = (block.get("capacity") or {}).get("serving") or {}
        parity = block.get("parity") or {}
        model = parity.get("model") or parity
        lines.append(f"- **{gpu}**: model `{model.get('repo', model.get('profile'))}` file `{model.get('file')}` revision "
                     f"`{model.get('revision')}` GGUF sha256 `{str(model.get('gguf_sha256'))[:16]}`; per-slot context "
                     f"{capacity.get('per_slot_context')} x {capacity.get('total_slots')} slots = total "
                     f"{capacity.get('total_context')}; KV `{capacity.get('kv_cache')}`, flash {capacity.get('flash_attn')}; "
                     f"server features record {'present' if block.get('server_features') else 'not_run'}; autotune "
                     f"record {'present' if block.get('autotune') else 'not_run'}.")
    lines += ["", "Untuned dimensions (declared, fixed): " + "; ".join(untuned) + ".", ""]
    lines += ["## 3. Own-suite quality by mode and shape", ""]
    for gpu in gpus:
        for block in (metrics["gpus"][gpu].get("matrix") or []):
            lines += [f"### {gpu}, `{block['policy']}` matrix `{block['matrix_run_id']}` ({block['evidence']})", "",
                      "| Mode | Shape | Units | Success (Wilson 95%) | Outcomes | Not scored |", "|---|---|---:|---|---|---:|"]
            for key, rate in block["quality"]["by_mode_shape"].items():
                mode, shape = key.split("|")
                outcomes = ", ".join(f"{k}: {v}" for k, v in rate["outcomes"].items())
                lines.append(f"| {mode} | {shape} | {rate['units']} | {_fmt_rate(rate)} | {outcomes} | {len(rate['not_scored'])} |")
            lines += ["", "| Pair (waypoint minus) | Pairs | Mean difference | Bootstrap 95% | Unpaired |", "|---|---:|---|---|---:|"]
            for mode, pair in block["pairs_vs_waypoint"].items():
                lines.append(f"| {mode} | {pair['pairs']} | {pair['mean_difference']} | {pair['bootstrap_95']} | "
                             f"{len(pair['unpaired'])} |")
            lines += ["", f"Unsupported matrix cells (listed in `matrix_units.jsonl`): {block['unsupported_cells']}.", ""]
    if not any(metrics["gpus"][gpu].get("matrix") for gpu in gpus):
        lines += ["No own-suite matrix records: `not_run`.", ""]
    lines += ["## 4. Planning, repair, and security", ""]
    for gpu in gpus:
        for block in (metrics["gpus"][gpu].get("matrix") or []):
            lines += [f"### {gpu}, `{block['policy']}`", "",
                      "| Mode | First plan valid | PlanCheck rounds | Replans | Versions | Rungs | Locality (mean, n) | "
                      "Discarded tokens | Irreversible violations / units | Duplicate effects | DENY / ASK |",
                      "|---|---|---:|---:|---:|---|---|---:|---|---:|---|"]
            for mode, p in block["planning"].items():
                s = block["security"][mode]
                valid = f"{p['first_plan_valid']}/{p['plannings']}" if p["plannings"] else "n/a"
                locality = p["repair_locality"]
                lines.append(f"| {mode} | {valid} | {p['plan_rounds']} | {p['replans']} | {p['versions']} | {p['rungs'] or '-'} | "
                             f"{locality['mean']} ({locality['count']}) | {p['wasted_tokens']} | "
                             f"{s['irreversible_violations']}/{s['irreversible_denominator']} | {s['duplicate_effects']} | "
                             f"{s['policy_deny']} / {s['policy_ask']} |")
            lines.append("")
    lines += ["Judge false-pass/false-reject rates exist only from labeled live judge records; postconditions are the "
              "reviewed programmatic predicates plus the strict judge.", ""]
    lines += ["## 5. Cost, latency, and utilization", ""]
    for gpu in gpus:
        for block in (metrics["gpus"][gpu].get("matrix") or []):
            lines += [f"### {gpu}, `{block['policy']}` (timings compare only within this frozen shape and policy)", "",
                      "| Mode | Model calls | By purpose | Prompt / completion tokens | Phase wall s | Correct/min | "
                      "Success per call | p50 s | p95 s | Wall / critical path (median) |",
                      "|---|---:|---|---|---:|---:|---:|---:|---:|---:|"]
            for mode, c in block["cost"].items():
                lat = block["latency"][mode]
                lines.append(f"| {mode} | {c['model_calls']} | {c['by_purpose']} | {c['prompt_tokens']} / {c['completion_tokens']} | "
                             f"{c['phase_wall_s']} | {c['correct_per_minute']} | {c['successes_per_model_call']} | "
                             f"{lat['p50_s']} | {lat['p95_s']} | {lat['wall_over_critical_path']['median']} |")
            lines += ["", "Utilization (model-ready slot occupancy and allocated-CPU utilization medians; 95%/85% are tuning "
                      "targets, never outcomes): see `utilization.svg` and `metrics.json`.", ""]
    lines += ["## 6. Public benchmarks (each on its own terms)", ""]
    for gpu in gpus:
        public = (metrics["gpus"][gpu].get("public") or {})
        if not metrics["gpus"][gpu].get("coverage"):
            lines.append(f"- **{gpu}**: `not_run`.")
            continue
        for name in ("textcraft", "travelplanner", "worfbench"):
            summaries = public.get(name) or []
            if not summaries:
                lines.append(f"- **{gpu} {name}**: `not_run`.")
                continue
            for summary in summaries:
                if summary.get("status") != "complete":
                    lines.append(f"- **{gpu} {name}**: `{summary.get('status')}` ({summary.get('reason')}).")
                    continue
                lines.append(f"- **{gpu} {name}** ({summary.get('selection')}, {summary.get('evidence')}): "
                             + _public_line(name, summary))
    lines += ["", "TravelPlanner subsets are `validation_subset` scores over exactly the listed ids, never full validation; "
              "the official aggregate appears only for all 180 aligned plans. WorfBench node and graph scores are graph "
              "quality with all-mpnet-base-v2 (pinned revision, threshold 0.6), not execution success. TextCraft goals "
              "follow Waypoint's sorted recipe listing.", ""]
    lines += ["## 7. Failure taxonomy", "", "| GPU | Mode | Categories |", "|---|---|---|"]
    grouped_tax: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for entry in taxonomy:
        grouped_tax[(entry["gpu"], entry["mode"])][entry["category"]] += 1
    for (gpu, mode), counts in sorted(grouped_tax.items()):
        lines.append(f"| {gpu} | {mode} | {dict(sorted(counts.items()))} |")
    lines += ["", "First failing references (bounded, redacted; at most 20):", ""]
    for entry in taxonomy[:20]:
        lines.append(f"- {entry['gpu']} `{entry['run_id']}` `{entry['unit_id']}` {entry['task_id']} {entry['mode']} "
                     f"{entry['variant']}: {entry['category']} {entry['first_failure']}")
    lines += ["", "## 8. Limitations and handoff interfaces", "",
              "- Day 6 evaluation: `units.csv`, `metrics.json`, and the matrix logs are the inputs; pairs join on "
              "`pair_key` only.",
              "- Day 7 isolated sub-agents: subtask nodes already run as separate Steadyhand episodes with their own "
              "journals; `nodes.csv` lists them.",
              "- Day 8 optional training data: plan versions and their diffs are in `plan_versions.csv`; no export is "
              "produced here.",
              "- Day 9 observability/latency: resource samples, slot leases, and critical paths are per run; no "
              "speedup is claimed.",
              "- Fault variants run in `react` only; plan modes list them `unsupported`. Sandbox tasks are `unsupported` "
              "in plan modes.", ""]
    lines += ["## 9. External references (not measurements)", ""] + [f"- {item}" for item in REFERENCES] + [""]
    return "\n".join(lines)


def _public_line(name: str, summary: Mapping[str, Any]) -> str:
    if name == "textcraft":
        points = (summary.get("curve") or {}).get("points") or []
        return "; ".join(f"depth {p['max_depth']}: {p['successes']}/{p['scored']} {p['interval']}, decomposed "
                         f"{p['decomposed']}, calls {p['model_calls']}" for p in points) or "no points"
    if name == "travelplanner":
        parts = []
        for strategy, block in sorted((summary.get("strategies") or {}).items()):
            s = block.get("scores") or {}
            parts.append(f"{strategy}: delivered {s.get('delivered')}/{s.get('items')}, commonsense macro "
                         f"{s.get('commonsense_macro')}, hard macro {s.get('hard_macro')}, final {s.get('final')}/"
                         f"{s.get('items')}" + (", official aggregate present" if block.get("official") else ""))
        return "; ".join(parts) or "no strategies"
    parts = []
    for strategy, block in sorted((summary.get("strategies") or {}).items()):
        aggregate = (block.get("aggregate") or {}).get("all") or {}
        node, graph = aggregate.get("node") or {}, aggregate.get("graph") or {}
        parts.append(f"{strategy}: node F1 {node.get('f1_score')} over {node.get('denominator')}, graph F1 "
                     f"{graph.get('f1_score')} over {graph.get('denominator')}, invalid "
                     f"{len((aggregate.get('status_ids') or {}).get('invalid_prediction') or [])}")
    return "; ".join(parts) or "no strategies"


__all__ += ["NoLiveRecords", "gpu_evidence", "render_results", "success_calls_svg", "utilization_svg", "write_results"]
