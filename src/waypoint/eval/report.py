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
