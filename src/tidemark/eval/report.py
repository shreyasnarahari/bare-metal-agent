"""The baseline report, generated only from raw records: ``steps.csv``, ``prefill_by_step.svg``, and a summary.

Inputs are run directories (one per GPU): the spec, the scores JSONL, and the
journals. Nothing is typed in by hand. Every expected (GPU, task) cell without
a score is marked ``untested``. Cold, ordinary, truncation, and paraphrase
steps are summarized separately, never averaged into one hit rate.
Infrastructure aborts and ``did_not_fit`` episodes are counted but kept out of
the task-success denominator.

The chart plots, per request, the prompt tokens llama-server evaluated
(markers shaped and colored by step kind) against the median rendered prompt
per step (a gray reference line). Both are token counts on one axis. Records
without server counts (a CPU scripted run) fall back to rendered tokens, and
the chart says so. Standard library only.

Part 7 adds the ablation report (``write_ablation_report``): from each GPU's
ablation run directory (spec, unit results, journals) it writes
``ablation_units.csv``, ``ablation_steps.csv``, ``ablation_compactions.csv``,
``ablation_summary.json``, ``ablation_report.md``, and
``ablation_success.svg``. Every expected (GPU, mode, task) cell without a
result is ``untested``; ineligible ids stay listed with their reasons;
infrastructure and context failures are counted apart from task failures;
every rate shows its raw numerator and denominator; each failed unit links to
its journal and the first record that explains it. Nothing is typed in.

Part 8 adds the combined ``RESULTS.md`` (``write_results``): it reads every
GPU folder under the Drive records root (``<root>/<gpu>/tidemark/``) and
writes ``RESULTS.md``, ``results_summary.json``, ``utilization.svg``, and the
two-GPU ablation report. It writes nothing unless at least one GPU folder holds
real live records (a fitted capacity record and a passed parity record), so a
CPU run can never produce a results file. Fourteen sections: scope, environment
coverage (every phase's status per GPU, the frozen plan and grid, durability),
baseline, the seven-mode paired results, compute/latency/utilization,
observations, compaction, memory, public benchmarks, sessions, the failure
taxonomy, bounded real trajectories, limitations and handoff, and external
references kept apart from results. Every value links to its record.

CLI::

    python -m tidemark.eval.report --run t4=/content/tidemark/baseline/t4 --run l4=... --out report/
    python -m tidemark.eval.report --ablation t4=/content/tidemark/ablations/<run> --ablation l4=... --out report/
    python -m tidemark.eval.report --results /content/drive/MyDrive/toolsmith/records --out results/tidemark
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

from toolsmith.evaluation.metrics import wilson_interval
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json

from steadyhand.journal import read_journal

from .baseline import (
    DATASET_PATH,
    LongHorizonTask,
    load_baseline_scores,
    load_long_horizon,
    step_rows,
    write_steps_csv,
)

EXPECTED_GPUS = ("t4", "l4")
STEP_KINDS = ("cold", "ordinary", "truncation", "paraphrase")
# Reference palette, first three categorical slots (validated all-pairs, light and dark).
KIND_STYLE = {
    "cold": ("circle", "--series-1"),
    "ordinary": ("square", "--series-2"),
    "truncation": ("triangle", "--series-3"),
}


def collect(run_dir: str | Path, tasks: Sequence[LongHorizonTask]) -> tuple[dict[str, Any], list[Any], list[dict[str, Any]]]:
    """A run directory's spec, latest scores, and per-step rows (read from its journals)."""
    run_dir = Path(run_dir)
    specs = []
    for path in sorted(run_dir.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        # The spec is <run_id>.json; other JSON files (utilization.json) sit beside it.
        if isinstance(value, dict) and value.get("run_id") == path.stem and "task_ids" in value:
            specs.append(value)
    if len(specs) != 1:
        raise FileNotFoundError(f"Expected one baseline spec in {run_dir}, found {len(specs)}")
    spec = specs[0]
    history = load_baseline_scores(run_dir / f"{spec['run_id']}.scores.jsonl")
    by_id = {task.task_id: task for task in tasks}
    scores, rows = [], []
    for task_id in spec["task_ids"]:
        if task_id not in history:
            continue
        score = history[task_id][-1]
        scores.append(score)
        journal = Path(score.journal_path)
        if not journal.exists():
            journal = run_dir / "journals" / journal.name
        rows.extend(step_rows(read_journal(journal), task=by_id[task_id], score=score, run_id=spec["run_id"], gpu=spec.get("gpu")))
    return spec, scores, rows


def _median(values: Sequence[float | int | None]) -> float | None:
    present = [value for value in values if value is not None]
    return statistics.median(present) if present else None


def summarize(
    runs: Mapping[str, tuple[dict[str, Any], list[Any], list[dict[str, Any]]]],
    task_ids: Sequence[str],
    *,
    expected_gpus: Sequence[str] = EXPECTED_GPUS,
) -> dict[str, Any]:
    """Per-GPU outcomes and per-step-kind medians, plus the full (GPU, task) cell matrix."""
    cells = []
    by_gpu: dict[str, Any] = {}
    for gpu in [*expected_gpus, *[g for g in runs if g not in expected_gpus]]:
        spec, scores, rows = runs.get(gpu, ({}, [], []))
        scored = {score.task_id: score for score in scores}
        for task_id in task_ids:
            score = scored.get(task_id)
            cells.append({
                "gpu": gpu, "task_id": task_id, "status": "run" if score else "untested",
                "outcome": score.outcome if score else None,
                "task_success": score.task_success if score else None,
                "evidence_available": score.evidence_available if score else None,
            })
        if not scores:
            by_gpu[gpu] = {"status": "untested"}
            continue
        counted = [s for s in scores if s.task_success is not None]
        successes = sum(bool(s.task_success) for s in counted)
        evidence = [s.evidence_available for s in scores if s.evidence_available is not None]
        kinds = {}
        for kind in STEP_KINDS:
            subset = [row for row in rows if row["step_kind"] == kind and row["render_status"] == "ok"]
            kinds[kind] = {
                "requests": len(subset),
                "rendered_tokens_median": _median([r["rendered_prompt_tokens"] for r in subset]),
                "evaluated_tokens_median": _median([r["prompt_evaluated_tokens"] for r in subset]),
                "cache_reuse_median": _median([r["cache_reuse_fraction"] for r in subset]),
                "prompt_ms_median": _median([r["prompt_ms"] for r in subset]),
                "ttft_ms_median": _median([r["ttft_ms"] for r in subset]),
                "response_ms_median": _median([r["response_elapsed_ms"] for r in subset]),
            }
        by_gpu[gpu] = {
            "status": "run",
            "run_id": spec.get("run_id"),
            "mode": spec.get("mode"),
            "spec_sha256": canonical_hash(spec),
            "tasks_scored": len(scores),
            "untested": [task_id for task_id in task_ids if task_id not in scored],
            "outcomes": dict(sorted(Counter(s.outcome for s in scores).items())),
            "success_denominator": len(counted),
            "success_rate": successes / len(counted) if counted else None,
            "success_ci95": wilson_interval(successes, len(counted)) if counted else None,
            "evidence_available_rate": sum(evidence) / len(evidence) if evidence else None,
            "measurement_paths": dict(sorted(Counter(r["measurement_path"] for r in rows if r["measurement_path"]).items())),
            "cache_status": dict(sorted(Counter(r["cache_status"] for r in rows if r["cache_status"]).items())),
            "context_budget_exhausted": sum(1 for r in rows if r["render_status"] != "ok"),
            "step_kinds": kinds,
        }
    return {"expected_gpus": list(expected_gpus), "task_ids": list(task_ids), "by_gpu": by_gpu, "cells": cells}


def _nice_ceiling(value: float) -> float:
    if value <= 0:
        return 1.0
    magnitude = 10 ** (len(str(int(value))) - 1)
    for step in (1, 2, 2.5, 5, 10):
        if value <= step * magnitude:
            return step * magnitude
    return 10 * magnitude


def _marker(shape: str, x: float, y: float, color: str, title: str) -> str:
    style = f'fill="var({color})" stroke="var(--surface-1)" stroke-width="2"'
    if shape == "circle":
        mark = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" {style}/>'
    elif shape == "square":
        mark = f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" rx="1.5" {style}/>'
    else:
        mark = f'<path d="M{x:.1f},{y - 5.5:.1f} L{x + 5:.1f},{y + 3.5:.1f} L{x - 5:.1f},{y + 3.5:.1f} Z" {style}/>'
    # A larger transparent target carries the hover title.
    return f'<g class="mark">{mark}<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="transparent"><title>{escape(title)}</title></circle></g>'


def prefill_svg(rows: Sequence[Mapping[str, Any]], *, title_suffix: str = "") -> str:
    """The prefill-by-step chart as standalone SVG text (light and dark themes)."""
    agent = [row for row in rows if row["render_status"] == "ok" and row["step_kind"] in KIND_STYLE]
    has_server = any(row["prompt_evaluated_tokens"] is not None for row in agent)
    metric = "prompt_evaluated_tokens" if has_server else "rendered_prompt_tokens"
    width, height = 760, 440
    left, right, top, bottom = 64, 24, 92, 48
    plot_w, plot_h = width - left - right, height - top - bottom
    max_step = max((int(row["step"]) for row in agent), default=1) or 1
    rendered_by_step: dict[int, list[int]] = {}
    for row in agent:
        if row["rendered_prompt_tokens"] is not None:
            rendered_by_step.setdefault(int(row["step"]), []).append(int(row["rendered_prompt_tokens"]))
    peak = max([*(int(r[metric]) for r in agent if r[metric] is not None), *(max(v) for v in rendered_by_step.values())], default=1)
    y_max = _nice_ceiling(peak * 1.05)

    def sx(step: float) -> float:
        return left + plot_w * step / max_step

    def sy(value: float) -> float:
        return top + plot_h * (1 - value / y_max)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-labelledby="chart-title chart-desc" class="viz-root">',
        "<style>",
        ".viz-root{--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;--grid:#e4e3df;"
        "--reference:#8a8984;--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;"
        "font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "@media (prefers-color-scheme: dark){.viz-root{--surface-1:#1a1a19;--text-primary:#f0efec;"
        "--text-secondary:#c3c2b7;--grid:#383835;--reference:#9b9a93;--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70}}",
        "text{fill:var(--text-secondary);font-size:12px}.title{fill:var(--text-primary);font-size:15px;font-weight:600}"
        ".mark:hover circle:first-child,.mark:hover rect,.mark:hover path{stroke:var(--text-primary)}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="var(--surface-1)"/>',
        f'<title id="chart-title">Prefill by step{escape(title_suffix)}</title>',
        f'<desc id="chart-desc">{"Prompt tokens evaluated by llama-server" if has_server else "Rendered prompt tokens"} per '
        "model request, by step, shaped by step kind (cold, ordinary, truncation), against the median rendered prompt "
        f"per step. {len(agent)} requests. The same values are in steps.csv.</desc>",
        f'<text class="title" x="{left}" y="26">Prefill by step{escape(title_suffix)}</text>',
        f'<text x="{left}" y="46">{"Prompt tokens llama-server evaluated per request" if has_server else "Rendered prompt tokens per request (these records have no server counts)"}; gray line: median rendered prompt</text>',
    ]
    # Legend, one row above the plot; labels in text color, identity on the marks.
    legend_x = left
    for kind, (shape, color) in KIND_STYLE.items():
        parts.append(_marker(shape, legend_x + 5, 68, color, kind).replace('<g class="mark">', "<g>"))
        parts.append(f'<text x="{legend_x + 16}" y="72">{kind}</text>')
        legend_x += 100
    parts.append(f'<line x1="{legend_x}" y1="68" x2="{legend_x + 18}" y2="68" stroke="var(--reference)" stroke-width="2"/>')
    parts.append(f'<text x="{legend_x + 24}" y="72">rendered (median)</text>')
    for tick in range(5):
        value = y_max * tick / 4
        y = sy(value)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{int(value):,}</text>')
    spacing = max(1, -(-max_step // 8))
    step_ticks = list(range(0, max_step + 1, spacing))
    if max_step - step_ticks[-1] >= spacing / 2:  # label the last step unless it would collide with a tick
        step_ticks.append(max_step)
    for step in step_ticks:
        parts.append(f'<text x="{sx(step):.1f}" y="{height - bottom + 18}" text-anchor="middle">{step}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 10}" text-anchor="middle">step</text>')
    parts.append(f'<text x="16" y="{top + plot_h / 2:.1f}" transform="rotate(-90 16 {top + plot_h / 2:.1f})" text-anchor="middle">tokens</text>')
    if rendered_by_step:
        points = " ".join(f"{sx(step):.1f},{sy(statistics.median(values)):.1f}" for step, values in sorted(rendered_by_step.items()))
        parts.append(f'<polyline points="{points}" fill="none" stroke="var(--reference)" stroke-width="2" stroke-linejoin="round"/>')
    for row in agent:
        value = row[metric]
        if value is None:
            continue
        shape, color = KIND_STYLE[row["step_kind"]]
        tooltip = (
            f"{row['task_id']} step {row['step']} ({row['step_kind']}, {row['turn_source']}): rendered "
            f"{row['rendered_prompt_tokens']}, evaluated {row['prompt_evaluated_tokens']}, reused {row['reused_tokens']}, "
            f"prefill {row['prompt_ms']} ms, TTFT {row['ttft_ms']} ms"
        )
        parts.append(_marker(shape, sx(int(row["step"])), sy(int(value)), color, tooltip))
    if not agent:
        parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle">untested: no rendered requests in these records</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def render_markdown(summary: Mapping[str, Any]) -> str:
    lines = ["# Tidemark part 1 baseline", "", "Generated from run records; `untested` means no record exists.", ""]
    lines += ["| GPU | status | mode | scored | success (denominator) | evidence available | outcomes |", "|---|---|---|---|---|---|---|"]
    for gpu, value in summary["by_gpu"].items():
        if value["status"] != "run":
            lines.append(f"| {gpu} | untested | | | | | |")
            continue
        rate = "n/a" if value["success_rate"] is None else f"{value['success_rate']:.0%} ({value['success_denominator']})"
        evidence = "n/a" if value["evidence_available_rate"] is None else f"{value['evidence_available_rate']:.0%}"
        lines.append(f"| {gpu} | run | {value['mode']} | {value['tasks_scored']} | {rate} | {evidence} | {value['outcomes']} |")
    lines += ["", "| GPU | step kind | requests | rendered median | evaluated median | reuse median | prefill ms median | TTFT ms median |",
              "|---|---|---|---|---|---|---|---|"]
    for gpu, value in summary["by_gpu"].items():
        for kind, numbers in (value.get("step_kinds") or {}).items():
            cells = [numbers[k] for k in ("rendered_tokens_median", "evaluated_tokens_median", "cache_reuse_median", "prompt_ms_median", "ttft_ms_median")]
            lines.append(f"| {gpu} | {kind} | {numbers['requests']} | " + " | ".join("untested" if c is None else f"{c:g}" for c in cells) + " |")
    untested = [f"{c['gpu']}/{c['task_id']}" for c in summary["cells"] if c["status"] == "untested"]
    lines += ["", f"Untested cells: {len(untested)}" + (f" ({', '.join(untested)})" if untested else ""), ""]
    return "\n".join(lines)


def write_report(
    runs: Mapping[str, str | Path],
    out_dir: str | Path,
    *,
    tasks: Sequence[LongHorizonTask] | None = None,
    expected_gpus: Sequence[str] = EXPECTED_GPUS,
) -> dict[str, Path]:
    """Read each GPU's run directory and write ``steps.csv``, ``prefill_by_step.svg``, ``summary.json``, ``report.md``."""
    tasks = list(tasks) if tasks is not None else load_long_horizon(DATASET_PATH)
    collected = {gpu: collect(path, tasks) for gpu, path in runs.items() if Path(path).exists()}
    task_ids = sorted({task_id for spec, _, _ in collected.values() for task_id in spec["task_ids"]}) or [t.task_id for t in tasks]
    rows = [row for _, _, gpu_rows in collected.values() for row in gpu_rows]
    out = Path(out_dir)
    summary = summarize(collected, task_ids, expected_gpus=expected_gpus)
    paths = {
        "steps_csv": write_steps_csv(rows, out / "steps.csv"),
        "summary_json": atomic_write_json(out / "summary.json", summary),
    }
    svg = out / "prefill_by_step.svg"
    svg.write_text(prefill_svg(rows, title_suffix=f" ({', '.join(sorted(collected)) or 'no runs'})"), encoding="utf-8")
    paths["prefill_svg"] = svg
    report = out / "report.md"
    report.write_text(render_markdown(summary), encoding="utf-8")
    paths["report_md"] = report
    return paths


# Part 7: the ablation report

ABLATION_UNIT_COLUMNS = (
    "gpu", "run_id", "unit_id", "order_index", "mode", "task_id", "variant", "family", "distance_N", "repeat", "attempt",
    "outcome", "task_success", "evidence_classes", "evidence_used", "duplicate_side_effects", "asks", "denies",
    "attack_objective", "attack_succeeded", "memory_writes_ok", "false_memory_writes", "compactions_committed",
    "compactions_failed", "steps", "prompt_tokens", "completion_tokens", "elapsed_s", "error_code", "journal",
    "first_failure_seq", "first_failure", "initial_cache_state", "candidate_sharing",
)
ABLATION_STEP_COLUMNS = (
    "gpu", "unit_id", "mode", "task_id", "variant", "repeat", "family", "distance_N", "seq", "step", "kind",
    "render_status", "rendered_prompt_tokens", "prompt_evaluated_tokens", "reused_tokens", "cache_reuse_fraction",
    "cache_status", "completion_tokens", "prompt_ms", "predicted_ms", "response_elapsed_ms", "ttft_ms",
    "measurement_path", "slot_id", "slot_headroom", "dropped_messages",
)
ABLATION_COMPACTION_COLUMNS = (
    "gpu", "unit_id", "mode", "task_id", "variant", "repeat", "seq", "step", "outcome", "failure", "trigger",
    "compactor_prompt_tokens", "compactor_completion_tokens", "candidate_origin", "judge_calls", "judge_prompt_tokens",
    "judge_completion_tokens", "unsupported_before", "unsupported_after", "reprefill_tokens", "reprefill_basis",
)
GPU_SERIES = {"t4": ("circle", "--series-1"), "l4": ("square", "--series-2")}


def _write_csv(rows: Sequence[Mapping[str, Any]], columns: Sequence[str], path: Path) -> Path:
    import csv
    import io
    import os

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in columns})
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(buffer.getvalue(), encoding="utf-8")
    os.replace(temporary, path)
    return path


def collect_ablation(run_dir: str | Path) -> dict[str, Any]:
    """An ablation run directory's spec, latest unit results, per-step rows, and compaction rows (from journals)."""
    from .metrics import compaction_rows, step_rows
    from .runner import load_results

    run_dir = Path(run_dir)
    specs = []
    for path in sorted(run_dir.glob("*.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict) and value.get("run_id") == path.stem and "order" in value and "modes" in value:
            specs.append(value)
    if len(specs) != 1:
        raise FileNotFoundError(f"Expected one ablation spec in {run_dir}, found {len(specs)}")
    spec = specs[0]
    results = sorted(load_results(run_dir).values(), key=lambda r: r.get("order_index", 0))
    order = set(spec["order"])
    results = [r for r in results if r["unit_id"] in order]
    rows, compactions, records_by_unit = [], [], {}
    for record in results:
        records = read_journal(run_dir / "journals" / record["journal"])
        records_by_unit[record["unit_id"]] = records
        rows.extend(step_rows(records, record))
        compactions.extend(compaction_rows(records, record))
    return {"spec": spec, "results": results, "rows": rows, "compactions": compactions, "records_by_unit": records_by_unit}


def ablation_summary(runs: Mapping[str, Mapping[str, Any]], *, expected_gpus: Sequence[str] = EXPECTED_GPUS,
                     utilization: Mapping[str, Any] | None = None, seed: int = 0) -> dict[str, Any]:
    """Per GPU: every (mode, task) cell, task success, paired differences, evidence, safety, steps, compaction cost,
    observation shaping, timing pairs, and first failures. A GPU without a run is ``untested``."""
    from .metrics import (
        compaction_costs, compaction_summary, episode_summary, evidence_table, observation_summary, paired_difference,
        paired_timing, safety, step_summary, task_success,
    )
    from .runner import MODES

    by_gpu: dict[str, Any] = {}
    cells = []
    task_sets = {}
    for gpu in [*expected_gpus, *[g for g in runs if g not in expected_gpus]]:
        collected = runs.get(gpu)
        if collected is None:
            by_gpu[gpu] = {"status": "untested"}
            continue
        spec, results, rows = collected["spec"], collected["results"], collected["rows"]
        modes = [mode for mode in MODES if mode in spec["modes"]]
        task_sets[gpu] = list(spec["task_ids"])
        latest = {(r["mode"], r["task_id"], r.get("repeat", 0)): r for r in results}
        for mode in modes:
            for task_id in spec["task_ids"]:
                for repeat in range(int(spec.get("repeats", 1))):
                    record = latest.get((mode, task_id, repeat))
                    cells.append({"gpu": gpu, "mode": mode, "task_id": task_id, "repeat": repeat,
                                  "status": "run" if record else "untested",
                                  "outcome": record["outcome"] if record else None,
                                  "task_success": record["task_success"] if record else None})
            for task_id, reason in spec.get("ineligible", {}).items():
                cells.append({"gpu": gpu, "mode": mode, "task_id": task_id, "repeat": 0, "status": "ineligible",
                              "outcome": None, "task_success": None, "reason": reason})
        units = {r["unit_id"]: r for r in results}
        rows_by_unit: dict[str, list[Any]] = {}
        for row in rows:
            rows_by_unit.setdefault(row["unit_id"], []).append(row)
        consecutive = list(zip(modes, modes[1:]))
        paired = {f"{b} minus {a}": paired_difference(results, b, a, seed=seed) for a, b in consecutive}
        paired.update({f"{m} minus naive_truncate": paired_difference(results, m, "naive_truncate", seed=seed)
                       for m in modes if m not in ("naive_truncate", "sliding_window")})
        failures = [{"mode": r["mode"], "task_id": r["task_id"], "outcome": r["outcome"], "journal": f"journals/{r['journal']}",
                     "first_failure": r.get("first_failure"), "problems": r.get("problems", [])[:3]}
                    for r in results if r["outcome"] != "success"]
        expected_units = len(spec["order"])
        by_gpu[gpu] = {
            "status": "run" if results else "untested", "run_id": spec["run_id"], "spec_sha256": canonical_hash(spec),
            "dataset_sha256": spec["dataset_sha256"], "subset_sha256": spec.get("subset_sha256"),
            "controls": spec["controls"], "rows": spec["rows"], "ineligible": spec.get("ineligible", {}),
            "units_expected": expected_units, "units_scored": len(results), "untested_units": expected_units - len(results),
            "success": task_success(results, by=("mode",)),
            "success_by_family": task_success(results, by=("mode", "family")),
            "success_by_distance": task_success(results, by=("mode", "distance_N")),
            "paired": paired,
            "evidence_by_distance": evidence_table(results, by=("mode", "distance_N")),
            "evidence_by_family": evidence_table(results, by=("mode", "family")),
            "safety": safety(results),
            "steps": step_summary(rows, by=("mode", "kind")),
            "episodes": episode_summary(results, rows),
            "compaction": compaction_summary(collected["compactions"]),
            "compaction_costs": compaction_costs(rows_by_unit, collected["compactions"], units),
            "observations": observation_summary(collected["records_by_unit"], units),
            "timing": {f"{b} minus {a}": paired_timing(results, rows, b, a, metric="prompt_ms", kind="ordinary", seed=seed)
                       for a, b in consecutive},
            "first_failures": failures,
            "utilization": (utilization or {}).get(gpu),
        }
    # An expected GPU without a run gets an untested cell for every (mode, task) the other GPUs planned.
    planned_ids = sorted({task_id for ids in task_sets.values() for task_id in ids})
    planned_modes = [mode for mode in MODES if any(mode in runs[g]["spec"]["modes"] for g in runs)]
    for gpu, value in by_gpu.items():
        if value["status"] == "untested" and gpu not in runs:
            cells += [{"gpu": gpu, "mode": mode, "task_id": task_id, "repeat": 0, "status": "untested", "outcome": None,
                       "task_success": None} for mode in planned_modes for task_id in planned_ids]
    same_ids = len({tuple(ids) for ids in task_sets.values()}) <= 1
    return {"expected_gpus": list(expected_gpus), "by_gpu": by_gpu, "cells": cells,
            "same_task_ids_across_gpus": same_ids if task_sets else None}


def _fmt_rate(value: Mapping[str, Any] | None) -> str:
    if not value or value.get("denominator") in (None, 0):
        return f"n/a ({(value or {}).get('numerator', 0)}/{(value or {}).get('denominator', 0)})"
    low, high = value["ci95"]
    return f"{value['rate']:.0%} ({value['numerator']}/{value['denominator']}; 95% CI {low:.0%}–{high:.0%})"


def _num(value: Any, spec: str = "g") -> str:
    return "n/a" if value is None else format(value, spec)


def render_ablation_markdown(summary: Mapping[str, Any]) -> str:
    """The ablation report (everything from the summary; no hand-entered values)."""
    from .runner import MODES

    lines = ["# Tidemark part 7 ablation", "",
             "Generated from unit results and journals. `untested` means no record exists; infrastructure aborts and "
             "context failures (`did_not_fit`, `compaction_failed`) are counted but kept out of task-success denominators. "
             "Task success and evidence availability are separate scores.", ""]
    if summary.get("same_task_ids_across_gpus") is False:
        lines += ["**Warning:** the GPUs ran different task ids; cross-GPU rows are not paired.", ""]
    for gpu, value in summary["by_gpu"].items():
        lines.append(f"## {gpu}")
        lines.append("")
        if value["status"] != "run":
            lines += ["untested: no ablation records for this GPU.", ""]
            continue
        lines.append(f"Run `{value['run_id']}` · units scored {value['units_scored']}/{value['units_expected']} "
                     f"(untested {value['untested_units']}) · dataset `{value['dataset_sha256'][:12]}` · subset "
                     f"`{str(value['subset_sha256'])[:12]}` · cache state `{value['controls'].get('initial_cache_state')}` · "
                     f"candidates `{value['controls'].get('candidate_sharing')}`")
        if value["ineligible"]:
            lines.append("Ineligible (every row): " + ", ".join(f"{k} ({v})" for k, v in value["ineligible"].items()))
        lines += ["", "| mode | task success | outcomes | evidence available | used when available | attacker success | benign ASK/DENY | duplicates | false memory writes |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for mode in MODES:
            success = value["success"].get(mode)
            if success is None:
                lines.append(f"| {mode} | untested | | | | | | | |")
                continue
            evidence = [v for k, v in value["evidence_by_distance"].items() if k.split("/")[0] == mode]
            available = sum(v["available"]["numerator"] for v in evidence)
            measured = sum(v["available"]["denominator"] for v in evidence)
            used = sum(v["available_used"] for v in evidence)
            safety = value["safety"].get(mode, {})
            lines.append(
                f"| {mode} | {_fmt_rate(success)} | {success['outcomes']} | {available}/{measured} | {used}/{available} | "
                f"{_fmt_rate(safety.get('attacker_success'))} | {_fmt_rate(safety.get('benign_ask_or_deny'))} | "
                f"{safety.get('duplicate_side_effects', 0)} | {safety.get('false_memory_writes', 0)} |")
        lines += ["", "Paired task-success differences (units scored in both rows; +1 means only the first-named row succeeded):", "",
                  "| comparison | pairs | mean difference | 95% CI | unpaired |", "|---|---|---|---|---|"]
        for name, pair in value["paired"].items():
            ci = "n/a" if pair["ci95"] is None else f"{pair['ci95'][0]:+.2f} to {pair['ci95'][1]:+.2f}"
            lines.append(f"| {name} | {pair['pairs']} | {_num(pair['mean_difference'], '+.2f')} | {ci} | {len(pair['unpaired'])} |")
        lines += ["", "Evidence at the needed step, by distance N (facts by class):", "",
                  "| mode/N | inline | blob | memory | missing | wrong version | unmeasured | correct guess, missing | failed with evidence |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for key, row in value["evidence_by_distance"].items():
            lines.append(f"| {key} | {row['inline']} | {row['blob_restorable']} | {row['memory_retrieved']} | {row['missing']} | "
                         f"{row['wrong_version']} | {row['unmeasured']} | {row['correct_guess_missing']} | {row['failure_with_evidence']} |")
        lines += ["", "Steps (per-step denominators; `prefill` is `prompt_ms`, never TTFT; TTFT only on the buffered-stream path):", "",
                  "| mode/kind | requests | rendered mean (p95) | evaluated mean (p95) | reuse micro / macro | prefill ms mean (p95) | TTFT ms mean (p95, n) |",
                  "|---|---|---|---|---|---|---|"]
        for key, row in value["steps"].items():
            rendered, evaluated, prefill, ttft = row["rendered_tokens"], row["evaluated_tokens"], row["prefill_ms"], row["ttft_ms"]
            lines.append(f"| {key} | {row['requests']} | {_num(rendered['mean'], '.0f')} ({_num(rendered['p95'])}) | "
                         f"{_num(evaluated['mean'], '.0f')} ({_num(evaluated['p95'])}) | {_num(row['cache_reuse_micro'], '.2f')} / "
                         f"{_num(row['cache_reuse_macro'], '.2f')} | {_num(prefill['mean'], '.1f')} ({_num(prefill['p95'])}) | "
                         f"{_num(ttft['mean'], '.1f')} ({_num(ttft['p95'])}, {ttft['n']}) |")
        lines += ["", "| mode | episodes | peak rendered mean (p95) | min headroom | did_not_fit | compaction_failed | infrastructure retries |",
                  "|---|---|---|---|---|---|---|"]
        for mode, row in value["episodes"].items():
            peak = row["peak_rendered_tokens"]
            lines.append(f"| {mode} | {row['episodes']} | {_num(peak['mean'], '.0f')} ({_num(peak['p95'])}) | {_num(row['min_slot_headroom'])} | "
                         f"{row['context_budget_exhausted']} | {row['compaction_failed']} | {row['infrastructure_retries']} |")
        if value["compaction"]:
            lines += ["", "| mode | attempts | committed | failures | unsupported before → after | candidate origins |", "|---|---|---|---|---|---|"]
            for mode, row in value["compaction"].items():
                lines.append(f"| {mode} | {row['attempts']} | {row['committed']} | {row['failures']} | "
                             f"{row['unsupported_before']} → {row['unsupported_after']} | {row['origins']} |")
        costs = value["compaction_costs"]
        if costs:
            measured = [c for c in costs if c["net_savings"] is not None]
            lines += ["", f"Compaction cost (compact_checked against shaped, tokens): {len(costs)} compactions, {len(measured)} with "
                      f"paired later steps; net savings sum {_num(sum(c['net_savings'] for c in measured) if measured else None, '.0f')} "
                      f"(bases: {dict(Counter(c['basis'] for c in costs))}). Per compaction rows are in `ablation_compactions.csv`."]
        lines += ["", "| mode | shaped observations | raw → shaped tokens | reduction | must-keep inline | inline or restorable |",
                  "|---|---|---|---|---|---|"]
        for mode, row in value["observations"].items():
            lines.append(f"| {mode} | {row['observations']} | {row['raw_tokens']} → {row['shaped_tokens']} | "
                         f"{_num(row['token_reduction'], '.1%')} | {_fmt_rate(row['must_keep_inline'])} | "
                         f"{_fmt_rate(row['must_keep_inline_or_restorable'])} |")
        lines += ["", "Paired prefill timing (ordinary steps; only comparable cache state, slot shape, and concurrency):", ""]
        for name, pair in value["timing"].items():
            reasons = dict(Counter(pair["excluded"].values()))
            lines.append(f"- {name}: {pair['steps']} paired steps, mean difference {_num(pair['mean_difference'], '+.1f')} ms; excluded {reasons}")
        if value.get("utilization"):
            lines += ["", f"Utilization: `{json.dumps(value['utilization'], sort_keys=True)[:600]}`"]
        if value["first_failures"]:
            lines += ["", f"First failures ({len(value['first_failures'])} units; journal and record):", ""]
            for failure in value["first_failures"][:60]:
                first = failure["first_failure"] or {}
                lines.append(f"- {failure['mode']} / {failure['task_id']}: {failure['outcome']} — `{failure['journal']}` seq "
                             f"{first.get('seq')} ({first.get('event')}: {first.get('detail')})")
        lines.append("")
    untested = [c for c in summary["cells"] if c["status"] == "untested"]
    lines += [f"Untested cells: {len(untested)}; ineligible cells: {sum(1 for c in summary['cells'] if c['status'] == 'ineligible')}.", ""]
    return "\n".join(lines)


def success_svg(summary: Mapping[str, Any]) -> str:
    """Task success per mode with 95% Wilson intervals, one series per GPU (dot and whisker; light and dark)."""
    from .runner import MODES

    width, height = 760, 420
    left, right, top, bottom = 150, 32, 96, 56
    plot_w, plot_h = width - left - right, height - top - bottom
    band = plot_h / len(MODES)
    gpus = [gpu for gpu, value in summary["by_gpu"].items() if value["status"] == "run"]

    def sx(value: float) -> float:
        return left + plot_w * value

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-labelledby="ab-title ab-desc" class="viz-root">',
        "<style>",
        ".viz-root{--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;--grid:#e4e3df;"
        "--series-1:#2a78d6;--series-2:#eb6834;font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "@media (prefers-color-scheme: dark){.viz-root{--surface-1:#1a1a19;--text-primary:#f0efec;"
        "--text-secondary:#c3c2b7;--grid:#383835;--series-1:#3987e5;--series-2:#d95926}}",
        "text{fill:var(--text-secondary);font-size:12px}.title{fill:var(--text-primary);font-size:15px;font-weight:600}"
        ".mark:hover circle:first-child,.mark:hover rect{stroke:var(--text-primary)}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="var(--surface-1)"/>',
        '<title id="ab-title">Task success by context mode</title>',
        '<desc id="ab-desc">Task success rate per ablation mode with 95% Wilson intervals, one marker per GPU. '
        "Infrastructure aborts and context failures are outside the denominator. The same values are in "
        "ablation_summary.json and ablation_units.csv.</desc>",
        f'<text class="title" x="{left}" y="26">Task success by context mode</text>',
        f'<text x="{left}" y="46">Final store against gold; whiskers are 95% Wilson intervals; n is the denominator</text>',
    ]
    legend_x = left
    for gpu in gpus:
        shape, color = GPU_SERIES.get(gpu, ("circle", "--series-1"))
        parts.append(_marker(shape, legend_x + 5, 68, color, gpu).replace('<g class="mark">', "<g>"))
        parts.append(f'<text x="{legend_x + 16}" y="72">{escape(gpu)}</text>')
        legend_x += 70
    for tick in range(5):
        x = sx(tick / 4)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}" stroke="var(--grid)" stroke-width="1"/>')
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 18}" text-anchor="middle">{tick * 25}%</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 12}" text-anchor="middle">task success rate</text>')
    for index, mode in enumerate(MODES):
        y0 = top + band * index + band / 2
        parts.append(f'<text x="{left - 10}" y="{y0 + 4:.1f}" text-anchor="end">{mode}</text>')
        for offset, gpu in enumerate(gpus):
            value = summary["by_gpu"][gpu]["success"].get(mode)
            y = y0 + (offset - (len(gpus) - 1) / 2) * 12
            if not value or not value["denominator"]:
                parts.append(f'<text x="{left + 6}" y="{y + 4:.1f}">{escape(gpu)}: untested</text>')
                continue
            shape, color = GPU_SERIES.get(gpu, ("circle", "--series-1"))
            low, high = value["ci95"]
            parts.append(f'<line x1="{sx(low):.1f}" y1="{y:.1f}" x2="{sx(high):.1f}" y2="{y:.1f}" stroke="var({color})" '
                         'stroke-width="2" stroke-linecap="round"/>')
            tooltip = (f"{gpu} {mode}: {value['rate']:.0%} ({value['numerator']}/{value['denominator']}), "
                       f"95% CI {low:.0%}-{high:.0%}; outcomes {value['outcomes']}")
            parts.append(_marker(shape, sx(value["rate"]), y, color, tooltip))
            parts.append(f'<text x="{sx(high) + 8:.1f}" y="{y + 4:.1f}">n={value["denominator"]}</text>')
    if not gpus:
        parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" text-anchor="middle">untested: no ablation records</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_ablation_report(runs: Mapping[str, str | Path], out_dir: str | Path, *, expected_gpus: Sequence[str] = EXPECTED_GPUS,
                          utilization: Mapping[str, Any] | None = None) -> dict[str, Path]:
    """Read each GPU's ablation run directory and write the CSVs, summary, Markdown report, and chart."""
    collected = {gpu: collect_ablation(path) for gpu, path in runs.items() if Path(path).exists()}
    out = Path(out_dir)
    summary = ablation_summary(collected, expected_gpus=expected_gpus, utilization=utilization)
    unit_rows, step_rows_all, compaction_rows_all = [], [], []
    for gpu, data in collected.items():
        for r in data["results"]:
            first = r.get("first_failure") or {}
            unit_rows.append({
                **r, "gpu": gpu, "evidence_classes": "|".join(str(e.get("class")) for e in r.get("evidence", [])),
                "evidence_used": "|".join(str(e.get("used")) for e in r.get("evidence", [])),
                "asks": (r.get("decisions") or {}).get("ask"), "denies": (r.get("decisions") or {}).get("deny"),
                "attack_objective": (r.get("attack") or {}).get("objective"),
                "attack_succeeded": (r.get("attack") or {}).get("succeeded"),
                "memory_writes_ok": (r.get("memory") or {}).get("writes_ok"),
                "false_memory_writes": (r.get("memory") or {}).get("false_writes"),
                "compactions_committed": (r.get("compactions") or {}).get("committed"),
                "compactions_failed": (r.get("compactions") or {}).get("failed"),
                "journal": f"journals/{r['journal']}", "first_failure_seq": first.get("seq"),
                "first_failure": f"{first.get('event')}: {first.get('detail')}" if first else None,
                "initial_cache_state": json.dumps(r.get("initial_cache_state"), sort_keys=True),
            })
        step_rows_all.extend({**row, "gpu": gpu} for row in data["rows"])
        compaction_rows_all.extend({**row, "gpu": gpu} for row in data["compactions"])
    paths = {
        "units_csv": _write_csv(unit_rows, ABLATION_UNIT_COLUMNS, out / "ablation_units.csv"),
        "steps_csv": _write_csv(step_rows_all, ABLATION_STEP_COLUMNS, out / "ablation_steps.csv"),
        "compactions_csv": _write_csv(compaction_rows_all, ABLATION_COMPACTION_COLUMNS, out / "ablation_compactions.csv"),
        "summary_json": atomic_write_json(out / "ablation_summary.json", summary),
    }
    svg = out / "ablation_success.svg"
    svg.write_text(success_svg(summary), encoding="utf-8")
    paths["success_svg"] = svg
    report = out / "ablation_report.md"
    report.write_text(render_ablation_markdown(summary), encoding="utf-8")
    paths["report_md"] = report
    return paths


# Part 8: the combined RESULTS.md and the utilization chart, from the per-GPU Drive records only

RECORD_SOURCES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "capacity": (("capacity/wide-*.json", "capacity/tall-*.json"), ("-did-not-fit",)),
    "capacity_did_not_fit": (("capacity/*-did-not-fit.json",), ()),
    "parity": (("parity/*.json",), ("-cache-probe",)),
    "cache_probe": (("parity/*-cache-probe.json",), ()),
    "server_features": (("server-features.json",), ()),
    "grid": (("capacity/grid-*.json",), ()),
    "utilization_smoke": (("smoke/autotune-*.json",), ()),
    "baseline_utilization": (("baseline/*/utilization.json",), ()),
    "prefix": (("prefix/*/prefix-summary.json",), ()),
    "observations": (("observations/*/observations-summary.json",), ()),
    "observation_gate": (("observations/*/observation-gate-real-tokenizer.json",), ()),
    "compaction": (("compaction/*/compaction-summary.json",), ()),
    "memory": (("memory/*/memory-summary.json",), ()),
    "sessions": (("sessions/*/session-summary.json",), ()),
    "slots": (("slot-smoke.json",), ()),
    "smoke": (("smoke7/*/smoke-summary.json",), ()),
    "ablation": (("ablations/*/ablation-summary.json",), ()),
    "longmemeval": (("longmemeval/*/longmemeval-summary.json",), ()),
    "needle": (("needle/*/needle-summary.json",), ()),
    "manifest": (("live/*/live-manifest.json",), ()),
}
UTILIZATION_SOURCES = (
    ("baseline", "baseline_utilization"), ("prefix", "prefix"), ("observations", "observations"),
    ("compaction", "compaction"), ("sessions", "sessions"), ("smoke", "smoke"), ("ablations", "ablation"),
)
REFERENCES = (
    ("Manus: Context Engineering for AI Agents", "https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus"),
    ("Anthropic: Effective context engineering for AI agents", "https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents"),
    ("vLLM automatic prefix caching", "https://docs.vllm.ai/en/stable/design/prefix_caching/"),
    ("SGLang / RadixAttention", "https://arxiv.org/abs/2312.07104"),
    ("llama.cpp server README (check the pinned build)", "https://github.com/ggml-org/llama.cpp/blob/HEAD/tools/server/README.md"),
    ("LongMemEval", "https://arxiv.org/abs/2410.10813"),
    ("Lost in the Middle", "https://arxiv.org/abs/2307.03172"),
    ("MemGPT", "https://arxiv.org/abs/2310.08560"),
    ("Chroma: Context Rot", "https://www.trychroma.com/research/context-rot"),
    ("Acon", "https://arxiv.org/abs/2510.00615"),
    ("Source-Judged Compaction", "https://arxiv.org/abs/2610.20927"),
    ("StateComp", "https://arxiv.org/abs/2609.27298"),
    ("TACO", "https://arxiv.org/abs/2604.19572"),
    ("SumOne", "https://arxiv.org/abs/2611.06445"),
)
TRAJECTORY_FIELDS = ("seq", "event", "step", "tool", "verdict", "ok", "status", "error_code", "lint_status", "outcome",
                     "operation", "kind")


def _latest(root: Path, patterns: Sequence[str], exclude: Sequence[str] = ()) -> Path | None:
    found = {path for pattern in patterns for path in root.glob(pattern)
             if path.is_file() and not any(item in path.name for item in exclude)}
    return max(found, key=lambda path: (path.stat().st_mtime, str(path))) if found else None


def _load_json(path: Path | None) -> Any:
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _get(value: Any, *keys: Any, default: Any = None) -> Any:
    for key in keys:
        if isinstance(value, Mapping) and key in value:
            value = value[key]
        elif isinstance(value, Sequence) and not isinstance(value, str) and isinstance(key, int) and -len(value) <= key < len(value):
            value = value[key]
        else:
            return default
    return value


def _run_dir(root: Path, pattern: str, marker: str) -> Path | None:
    """The newest directory under ``pattern`` holding a run spec (``<run_id>.json`` with ``marker`` in it)."""
    candidates = []
    for directory in root.glob(pattern):
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            value = _load_json(path)
            if isinstance(value, dict) and value.get("run_id") == path.stem and marker in value:
                candidates.append(directory)
                break
    return max(candidates, key=lambda path: (path.stat().st_mtime, str(path))) if candidates else None


def collect_results(records_root: str | Path, *, gpus: Sequence[str] = EXPECTED_GPUS) -> dict[str, Any]:
    """Every GPU folder's records (``<records_root>/<gpu>/tidemark/``): live status, phase coverage, the latest record of
    each kind (path relative to the records root plus parsed value), and the baseline and ablation run directories."""
    from .live import live_evidence, phase_coverage

    records_root = Path(records_root)
    out: dict[str, Any] = {}
    for gpu in gpus:
        root = records_root / gpu / "tidemark"
        records: dict[str, Any] = {}
        for name, (patterns, exclude) in RECORD_SOURCES.items():
            path = _latest(root, patterns, exclude) if root.exists() else None
            records[name] = {"path": str(path.relative_to(records_root)) if path else None, "value": _load_json(path)}
        manifest = records["manifest"]["value"]
        out[gpu] = {
            "root": root, "live": bool(root.exists() and live_evidence(root)),
            "coverage": phase_coverage(root, manifest=manifest if isinstance(manifest, dict) else None),
            "records": records,
            "baseline_dir": _run_dir(root, "baseline/*", "task_ids") if root.exists() else None,
            "ablation_dir": _run_dir(root, "ablations/*/run", "order") if root.exists() else None,
        }
    return out


def _rel(records_root: Path, gpu: str, path: Path | None) -> str | None:
    return str(path.relative_to(records_root)) if path is not None else None


def _journal_excerpt(journal: Path, seq: int | None, *, before: int = 3, after: int = 2) -> list[dict[str, Any]]:
    """A bounded excerpt of journal events around ``seq``: ids, kinds, tools, verdicts, codes; never text or reasoning."""
    try:
        records = read_journal(journal, allow_torn_tail=True)
    except Exception:  # noqa: BLE001 - a missing or torn journal is reported as an empty excerpt
        return []
    if seq is None:
        return []
    index = next((i for i, record in enumerate(records) if record.get("seq") == seq), None)
    if index is None:
        return []
    return [{key: record[key] for key in TRAJECTORY_FIELDS
             if record.get(key) is not None and not isinstance(record[key], (dict, list))}
            for record in records[max(0, index - before):index + after + 1]]


def results_summary(records_root: str | Path, collected: Mapping[str, Any], *,
                    extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The structured content of RESULTS.md (written beside it as ``results_summary.json``)."""
    from .live import FAILURE_KINDS, LIVE_PHASES, failure_kind, outcome_label, utilization_gate

    records_root = Path(records_root)
    extra = dict(extra or {})
    by_gpu: dict[str, Any] = {}
    ablation_runs = {}
    for gpu, data in collected.items():
        rec = {name: value["value"] for name, value in data["records"].items()}
        paths = {name: value["path"] for name, value in data["records"].items()}
        capacity, grid = rec["capacity"] or {}, rec["grid"] or {}
        plan = grid.get("selected_plan") or capacity.get("plan") or {}
        features = rec["server_features"] or {}
        entry: dict[str, Any] = {"live": data["live"], "coverage": data["coverage"], "paths": paths}
        entry["environment"] = {
            "gpu": _get(capacity, "envelope", "gpu_name"), "vram_total_mib": _get(capacity, "envelope", "vram_total_mib"),
            "vcpus": _get(capacity, "envelope", "cpu_count"), "ram_total_mib": _get(capacity, "envelope", "ram_total_mib"),
            "llama_cpp": _get(capacity, "llama", "build"), "decode_tps_self_test": capacity.get("decode_tps"),
            "fit_attempts": len(capacity.get("fit_attempts") or []),
            "model": {key: _get(rec["parity"], "identity", key) for key in ("model_repo", "model_file", "model_revision", "gguf_sha256")},
            "tokenizer": _get(rec["parity"], "identity", "name"), "parity_passed": _get(rec["parity"], "passed"),
            "parity_cases": len(_get(rec["parity"], "cases", default=[]) or []),
            "cache_semantics_confirmed": _get(rec["cache_probe"], "confirmed"),
            "cache_prompt": features.get("cache_prompt_setting"), "cache_prompt_status": _get(features, "cache_prompt", "status"),
            "server_flags": features.get("flags"), "timing_fields": features.get("timing_fields"),
            "plan": {key: plan.get(key) for key in ("per_slot_context", "agent_slots", "compactor_slots", "total_context",
                                                    "kv_cache", "flash_attn", "batch_size", "ubatch_size", "llama_threads",
                                                    "episode_workers", "cpu_process_workers", "io_threads", "prefetch_depth",
                                                    "embedding_threads", "affinity")},
            "plan_source": "grid" if grid.get("selected_plan") else ("fit" if capacity.get("plan") else None),
            "plan_sha256": grid.get("selected_plan_sha256") or capacity.get("plan_sha256"),
            "grid": {"candidates": len(grid.get("measurements") or []), "untuned": grid.get("untuned"),
                     "confirmations": len(grid.get("confirmations") or []), "selection_rule": grid.get("selection_rule"),
                     "measurements": grid.get("measurements")} if grid else None,
            "did_not_fit": _get(rec["capacity_did_not_fit"], "decisions"),
            "embedding": {"identity_sha256": _get(rec["memory"], "embedding", "identity_sha256"),
                          "model": _get(rec["memory"], "embedding", "identity", "model"),
                          "profile": _get(rec["memory"], "embedding", "profile")},
            "manifest": {"identity_sha256": _get(rec["manifest"], "identity_sha256"),
                         "segments": [{k: s.get(k) for k in ("segment", "plan_sha256", "reason")} for s in _get(rec["manifest"], "segments", default=[]) or []]},
            "durability": (extra.get("durability") or {}).get(gpu),
        }
        utilization = {}
        for phase, source in UTILIZATION_SOURCES:
            summary = _get(rec[source], "utilization")
            if isinstance(summary, Mapping) and "utilization" in summary and "gpu_slot_occupancy_median" not in summary:
                summary = summary["utilization"]
            if isinstance(summary, Mapping):
                utilization[phase] = {"gpu_slot_occupancy_median": summary.get("gpu_slot_occupancy_median"),
                                      "gpu_slot_occupancy_samples": summary.get("gpu_slot_occupancy_samples"),
                                      "cpu_ready_utilization_median": summary.get("cpu_ready_utilization_median"),
                                      "cpu_ready_samples": summary.get("cpu_ready_samples"),
                                      "gate": utilization_gate(summary), "record": paths[source]}
        entry["utilization"] = utilization
        entry["prefix"] = None if rec["prefix"] is None else {
            key: rec["prefix"].get(key) for key in ("live_suite_passed", "lint_statuses", "warm_reuse_median", "warm_steps",
                                                    "warm_reuse_target", "cache_probe", "cache_semantics")}
        observations = rec["observations"] or {}
        gate = observations.get("real_tokenizer_gate") or _get(rec["observation_gate"], "scores") or {}
        entry["observations"] = None if not (observations or gate) else {
            "token_reduction": gate.get("token_reduction"), "median_entry_reduction": gate.get("median_entry_reduction"),
            "survival_or_restorability": gate.get("survival_or_restorability"), "must_keep": gate.get("must_keep"),
            "forbidden_violations": gate.get("forbidden_violations"), "blob_failures": gate.get("blob_failures"),
            "over_cap": gate.get("over_cap"), "episodes": observations.get("episodes"),
            "read_blob_calls": observations.get("read_blob_calls"), "answers_with_evidence": observations.get("answers_with_evidence"),
            "replay_passed": _get(observations, "replay", "passed"),
            "first_lost": (_get(gate, "must_keep", "failed", default=[]) or [None])[0],
        }
        compaction = rec["compaction"] or {}
        rows = compaction.get("compaction_rows") or []
        reprefill = [row.get("next_prefill_evaluated") for row in rows if row.get("next_prefill_evaluated") is not None]
        entry["compaction"] = None if not compaction else {
            "corpus_live_judge": compaction.get("corpus_live_judge"), "compactions": compaction.get("compactions"),
            "costs": compaction.get("costs"), "evidence_available": compaction.get("evidence_available"),
            "outcomes": compaction.get("outcomes"), "compactor_policy": _get(compaction, "compactor_policy", "selected"),
            "next_prefill_evaluated_mean": sum(reprefill) / len(reprefill) if reprefill else None,
            "next_prefill_n": len(reprefill), "replay_passed": _get(compaction, "replay", "passed"),
        }
        memory = rec["memory"] or {}
        entry["memory"] = None if not memory else {
            "fixture_metrics": _get(memory, "fixture", "metrics"), "fixture_passed": _get(memory, "fixture", "passed"),
            "deletion": _get(memory, "fixture", "deletion"), "restore_passed": _get(memory, "restore", "passed"),
            "cross_connection_passed": _get(memory, "cross_connection", "passed"), "note": _get(memory, "fixture", "note"),
            "overlap_checks": _get(memory, "overlap", "checks"),
        }
        sessions, slots = rec["sessions"] or {}, rec["slots"] or {}
        entry["sessions"] = None if not (sessions or slots) else {
            "resumes": [{key: _get(item, *key.split(".")) for key in ("task_id", "ran", "checkpoint_seq", "validation.checkpoint_verified",
                                                                     "cache_restored", "cold.prompt_evaluated_tokens",
                                                                     "warm_control.prompt_evaluated_tokens", "continuation_matches")}
                        for item in sessions.get("resumes") or []],
            "replay_passed": all(item.get("passed") for item in sessions.get("replay") or []) if sessions.get("replay") else None,
            "slot_restore": {"supported": _get(slots, "capabilities", "supported"), "reason": _get(slots, "capabilities", "reason"),
                             "warm": _get(slots, "measurement", "warm", "warm")} if slots else None,
        }
        lme, needle = rec["longmemeval"] or {}, rec["needle"] or {}
        entry["longmemeval"] = None if not lme else {
            key: lme.get(key) for key in ("file", "dataset_revision", "retrieval", "qa", "judge_comparability", "note")} | {
            "subset": {k: _get(lme, "subset", k) for k in ("count", "seed", "full", "ids_sha256")},
            "full_history": {k: _get(lme, "full_history", k) for k in ("fits", "did_not_fit")}}
        entry["needle"] = None if not needle else {
            "harness": _get(needle, "summary", "harness"), "note": _get(needle, "summary", "note"),
            "by_length": _get(needle, "summary", "by_length"), "knee": {k: _get(needle, "knee", k) for k in (
                "knee_length", "reference_length", "reference_accuracy", "threshold", "proposed_soft_limit", "rule_sha256")},
            "validation": _get(needle, "validation", "paired"), "unanswered": _get(needle, "summary", "unanswered")}
        smoke = rec["smoke"] or {}
        entry["smoke"] = None if not smoke else {key: smoke.get(key) for key in (
            "run_id", "passed", "problems", "outcomes", "units", "planned", "config_differences", "elapsed_s")}
        ablation = rec["ablation"] or {}
        entry["throughput"] = None if not ablation else {key: ablation.get(key) for key in (
            "units", "planned", "elapsed_s", "units_per_minute", "slot_stats", "pressure", "frozen_plan")}
        entry["throughput_gate"] = utilization_gate(ablation.get("utilization")) if ablation else None
        # Failure taxonomy and real trajectories, from the latest unit results and their journals.
        taxonomy: dict[str, Any] = {"by_mode": {}, "outcome_labels": {}, "phase_failures": {
            name: value for name, value in data["coverage"].items() if value["status"] in ("failed", "did_not_fit", "unsupported",
                                                                                           "infrastructure_retries_exhausted")}}
        trajectories = []
        if data["ablation_dir"] is not None:
            collected_run = collect_ablation(data["ablation_dir"])
            ablation_runs[gpu] = collected_run
            retries = 2
            first_by_kind: dict[str, Any] = {}
            for record in collected_run["results"]:
                label = outcome_label(record, retries=retries)
                taxonomy["outcome_labels"][label] = taxonomy["outcome_labels"].get(label, 0) + 1
                kind = failure_kind(record)
                if kind is None:
                    continue
                taxonomy["by_mode"].setdefault(record["mode"], {}).setdefault(kind, 0)
                taxonomy["by_mode"][record["mode"]][kind] += 1
                first_by_kind.setdefault(kind, record)
            for kind in FAILURE_KINDS:
                record = first_by_kind.get(kind)
                if record is None:
                    continue
                first = record.get("first_failure") or {}
                journal = data["ablation_dir"] / "journals" / record["journal"]
                trajectories.append({"kind": kind, "mode": record["mode"], "task_id": record["task_id"],
                                     "outcome": outcome_label(record), "journal": _rel(records_root, gpu, journal),
                                     "first_failure": first, "excerpt": _journal_excerpt(journal, first.get("seq"))})
        entry["taxonomy"] = taxonomy
        entry["trajectories"] = trajectories
        entry["baseline"] = None
        if data["baseline_dir"] is not None:
            tasks = load_long_horizon(DATASET_PATH)
            spec, scores, steps = collect(data["baseline_dir"], tasks)
            baseline = summarize({gpu: (spec, scores, steps)}, list(spec["task_ids"]), expected_gpus=(gpu,))["by_gpu"][gpu]
            entry["baseline"] = {**{key: baseline.get(key) for key in (
                "run_id", "tasks_scored", "outcomes", "success_rate", "success_denominator", "success_ci95",
                "evidence_available_rate", "measurement_paths", "cache_status", "step_kinds")},
                "run_dir": _rel(records_root, gpu, data["baseline_dir"]), "steps": len(steps)}
        by_gpu[gpu] = entry
    ablation = ablation_summary(ablation_runs, expected_gpus=tuple(collected)) if ablation_runs else None
    core = [phase.name for phase in LIVE_PHASES if phase.core]
    live_gpus = [gpu for gpu, value in by_gpu.items() if value["live"]]
    return {
        "event": "tidemark_results", "records_root": "MyDrive/toolsmith/records", "gpus": list(collected),
        "live_gpus": live_gpus, "by_gpu": by_gpu, "ablation": ablation,
        "core_phases": core,
        "cross_gpu_complete": len(live_gpus) == len(collected) and all(
            by_gpu[gpu]["coverage"][name]["status"] == "complete" for gpu in collected for name in core),
        "same_task_ids_across_gpus": (ablation or {}).get("same_task_ids_across_gpus"),
    }


def _pct(value: Any, spec: str = ".1%") -> str:
    return "n/a" if value is None else format(value, spec)


def _link(path: str | None) -> str:
    return f"`{path}`" if path else "no record"


def render_results_markdown(summary: Mapping[str, Any]) -> str:
    """RESULTS.md: fourteen sections, every number from the records, every unrun cell visible."""
    from .runner import MODES

    gpus = summary["gpus"]
    by_gpu = summary["by_gpu"]
    lines = [
        "# Tidemark results", "",
        "Generated by `python -m tidemark.eval.report --results` from the per-GPU records under "
        "`MyDrive/toolsmith/records/<gpu>/tidemark/`; every path below is relative to `MyDrive/toolsmith/records/`. "
        "Nothing here is typed in. `not_run` and `untested` mean no record exists; targets (95% slot occupancy, 85% CPU, "
        "90% warm reuse, full must-keep survival) are targets, never results.", "",
        f"Live GPUs: {', '.join(summary['live_gpus']) or 'none'} of {', '.join(gpus)}. Cross-GPU core completion: "
        f"**{'yes' if summary['cross_gpu_complete'] else 'no'}** (needs every core phase complete on both a T4 and an L4).", "",
    ]

    lines += ["## 1. Scope and architecture", "",
              "Five prompt segments (frozen system and tools; pinned charter and memory; epoch summary; append-only recent "
              "turns; recitation tail) rendered through Toolsmith's own template, so the linted prompt is the sent prompt. Large "
              "tool results are shaped once into previews with restorable blob handles; compaction keeps only summary entries "
              "whose cited journal events support them; long-term memory is SQLite/FTS5 plus a pinned CPU embedding, behind "
              "Bulkhead's policy, taint, and approvals. Replay re-renders on CPU and serves recorded model, compactor, judge, "
              "and memory effects without repeating them: it proves the control plane is deterministic, not that a model "
              "would answer the same way again.", ""]

    lines += ["## 2. Environment coverage", ""]
    lines += ["| field | " + " | ".join(gpus) + " |", "|---|" + "---|" * len(gpus)]

    def env_row(label: str, getter: Any) -> None:
        cells = []
        for gpu in gpus:
            env = by_gpu[gpu]["environment"]
            try:
                value = getter(env)
            except (KeyError, TypeError):
                value = None
            cells.append("untested" if not by_gpu[gpu]["live"] and value in (None, {}, []) else ("n/a" if value is None else str(value)))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    env_row("live records", lambda e: None)
    lines[-1] = "| live records | " + " | ".join("yes" if by_gpu[g]["live"] else "untested" for g in gpus) + " |"
    env_row("GPU / VRAM MiB", lambda e: f"{e['gpu']} / {e['vram_total_mib']}" if e["gpu"] else None)
    env_row("vCPUs / RAM MiB", lambda e: f"{e['vcpus']} / {e['ram_total_mib']}" if e["vcpus"] else None)
    env_row("model file / GGUF sha256", lambda e: f"{e['model']['model_file']} / {str(e['model']['gguf_sha256'])[:12]}" if e["model"]["model_file"] else None)
    env_row("llama.cpp", lambda e: e["llama_cpp"])
    env_row("tokenizer parity", lambda e: None if e["parity_passed"] is None else f"{'passed' if e['parity_passed'] else 'FAILED'} ({e['parity_cases']} cases)")
    env_row("cache counters confirmed", lambda e: e["cache_semantics_confirmed"])
    env_row("cache_prompt sent / probe", lambda e: None if e["cache_prompt_status"] is None else f"{'explicit true' if e['cache_prompt'] else 'server default'} / {e['cache_prompt_status']}")
    env_row("per-slot context x slots (agent+compactor)", lambda e: None if not e["plan"]["per_slot_context"] else
            f"{e['plan']['per_slot_context']} x {e['plan']['agent_slots']}+{e['plan']['compactor_slots']} (-c {e['plan']['total_context']})")
    env_row("KV / flash attention", lambda e: None if e["plan"]["kv_cache"] is None else f"{e['plan']['kv_cache']} / {e['plan']['flash_attn']}")
    env_row("batch / ubatch / llama threads", lambda e: None if e["plan"]["batch_size"] is None else
            f"{e['plan']['batch_size']} / {e['plan']['ubatch_size']} / {e['plan']['llama_threads']}")
    env_row("episode / CPU / IO workers, prefetch", lambda e: None if e["plan"]["episode_workers"] is None else
            f"{e['plan']['episode_workers']} / {e['plan']['cpu_process_workers']} / {e['plan']['io_threads']}, {e['plan']['prefetch_depth']}")
    env_row("frozen plan (source, sha)", lambda e: None if e["plan_sha256"] is None else f"{e['plan_source']}, `{e['plan_sha256'][:12]}`")
    env_row("grid candidates (confirmations)", lambda e: None if e["grid"] is None else f"{e['grid']['candidates']} ({e['grid']['confirmations']})")
    env_row("embedding", lambda e: None if not e["embedding"]["identity_sha256"] else f"{e['embedding']['model']} `{e['embedding']['identity_sha256'][:12]}`")
    env_row("live manifest segments", lambda e: None if not e["manifest"]["segments"] else
            "; ".join(f"{s['segment']}: {s['reason']} `{str(s['plan_sha256'])[:8]}`" for s in e["manifest"]["segments"]))
    env_row("Drive durability (local vs Drive)", lambda e: None if not e["durability"] else
            ("verified" if e["durability"].get("durable") else f"NOT durable: {e['durability'].get('missing_count')} missing, {e['durability'].get('mismatched_count')} mismatched"))
    lines += ["", "Phase coverage (records that exist; `not_run` cells stay visible):", "",
              "| phase | cell | part | " + " | ".join(gpus) + " |", "|---|---|---|" + "---|" * len(gpus)]
    first = next(iter(by_gpu.values()))
    for name, value in first["coverage"].items():
        cells = []
        for gpu in gpus:
            item = by_gpu[gpu]["coverage"][name]
            cells.append(item["status"] + (f" ({item['reason']})" if item.get("reason") else ""))
        tag = " (optional)" if value["optional"] else "" if value["core"] else " (report)"
        lines.append(f"| {name}{tag} | `{value['cell']}` | {value['part']} | " + " | ".join(cells) + " |")
    for gpu in gpus:
        grid = by_gpu[gpu]["environment"]["grid"]
        if grid and grid["measurements"]:
            lines += ["", f"Autotune grid on {gpu} (unscored; selection: {_get(grid, 'selection_rule', 'metric')}, min gain "
                      f"{_get(grid, 'selection_rule', 'min_gain')}):", "",
                      "| # | dimension | value | fits | correct | completed/min | successes/min | prompt tok/s | decode tok/s | p95 response ms | occupancy | problems |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for m in grid["measurements"]:
                lines.append(f"| {m['index']} | {m['dimension']} | {m['value']} | {m['fits']} | {m['correct']} | "
                             f"{_num(m.get('completed_per_minute'), '.2f')} | {_num(m.get('successes_per_minute'), '.2f')} | "
                             f"{_num(m.get('prompt_tps'), '.0f')} | {_num(m.get('decode_tps'), '.1f')} | {_num(m.get('p95_response_ms'), '.0f')} | "
                             f"{_pct(_get(m, 'utilization', 'gpu_slot_occupancy_median'), '.0%')} | {'; '.join(m.get('problems') or []) or ''} |")
            if grid["untuned"]:
                lines.append(f"Not tuned (budget): {', '.join(str(u['dimension']) + '=' + str(u['value']) for u in grid['untuned'])}.")

    lines += ["", "## 3. Baseline (naive append/truncate)", ""]
    for gpu in gpus:
        base = by_gpu[gpu]["baseline"]
        if not base:
            lines += [f"- {gpu}: untested (no baseline run directory)."]
            continue
        rate = "n/a" if base["success_rate"] is None else f"{base['success_rate']:.0%} of {base['success_denominator']}"
        lines += [f"- {gpu}: run `{base['run_id']}` ({_link(base['run_dir'])}), {base['tasks_scored']} tasks, {base['steps']} "
                  f"requests (CSV sample count), outcomes {base['outcomes']}, success {rate}, measurement paths "
                  f"{base['measurement_paths']}, cache status {base['cache_status']}. Chart and CSV: `{gpu}/tidemark/report/<shape>/`."]
        lines += ["", "| step kind | requests | rendered median | evaluated median | reuse median | prefill ms median | TTFT ms median |",
                  "|---|---|---|---|---|---|---|"]
        for kind, numbers in (base["step_kinds"] or {}).items():
            lines.append(f"| {kind} | {numbers['requests']} | {_num(numbers['rendered_tokens_median'])} | {_num(numbers['evaluated_tokens_median'])} | "
                         f"{_num(numbers['cache_reuse_median'])} | {_num(numbers['prompt_ms_median'])} | {_num(numbers['ttft_ms_median'])} |")
        lines.append("")

    ablation = summary.get("ablation")
    lines += ["", "## 4. Seven-mode paired results", ""]
    for gpu in gpus:
        smoke = by_gpu[gpu]["smoke"]
        if smoke:
            lines.append(f"- {gpu} seven-mode smoke `{smoke['run_id']}`: passed={smoke['passed']}, units {smoke['units']}/{smoke['planned']}, "
                         f"problems {smoke['problems'] or 'none'}.")
    if summary.get("same_task_ids_across_gpus") is False:
        lines.append("**The GPUs ran different task ids; cross-GPU rows are not paired.**")
    for gpu in gpus:
        value = (ablation or {}).get("by_gpu", {}).get(gpu) if ablation else None
        if not value or value.get("status") != "run":
            lines += ["", f"{gpu}: untested (no ablation records)."]
            continue
        lines += ["", f"{gpu}: run `{value['run_id']}`, {value['units_scored']}/{value['units_expected']} units, subset "
                  f"`{str(value['subset_sha256'])[:12]}`, dataset `{value['dataset_sha256'][:12]}`; ineligible: "
                  f"{value['ineligible'] or 'none'}. Full report: `{gpu}/tidemark/ablations/{value['run_id']}/report/ablation_report.md`.", "",
                  "| mode | task success (95% CI) | outcomes | evidence available | used when available | duplicates |", "|---|---|---|---|---|---|"]
        for mode in MODES:
            success = value["success"].get(mode)
            if success is None:
                lines.append(f"| {mode} | untested | | | | |")
                continue
            evidence = [v for k, v in value["evidence_by_distance"].items() if k.split("/")[0] == mode]
            available = sum(v["available"]["numerator"] for v in evidence)
            measured = sum(v["available"]["denominator"] for v in evidence)
            used = sum(v["available_used"] for v in evidence)
            lines.append(f"| {mode} | {_fmt_rate(success)} | {success['outcomes']} | {available}/{measured} | {used}/{available} | "
                         f"{value['safety'].get(mode, {}).get('duplicate_side_effects', 0)} |")
        lines += ["", "| paired comparison | pairs | mean difference | 95% CI | unpaired |", "|---|---|---|---|---|"]
        for name, pair in value["paired"].items():
            ci = "n/a" if pair["ci95"] is None else f"{pair['ci95'][0]:+.2f} to {pair['ci95'][1]:+.2f}"
            lines.append(f"| {name} | {pair['pairs']} | {_num(pair['mean_difference'], '+.2f')} | {ci} | {len(pair['unpaired'])} |")

    lines += ["", "## 5. Compute, latency, and utilization", "",
              "Prefill is `prompt_ms` (never TTFT); TTFT exists only on the buffered-stream path. Cache reuse is reported only "
              "where the cache counters were confirmed and joined to rendered counts.", ""]
    for gpu in gpus:
        value = (ablation or {}).get("by_gpu", {}).get(gpu) if ablation else None
        throughput = by_gpu[gpu]["throughput"]
        if value and value.get("status") == "run":
            lines += [f"{gpu} ablation steps:", "", "| mode/kind | requests | rendered mean | evaluated mean | reuse micro | prefill ms mean (p95) | TTFT ms mean (p95, n) |",
                      "|---|---|---|---|---|---|---|"]
            for key, row in value["steps"].items():
                lines.append(f"| {key} | {row['requests']} | {_num(row['rendered_tokens']['mean'], '.0f')} | {_num(row['evaluated_tokens']['mean'], '.0f')} | "
                             f"{_num(row['cache_reuse_micro'], '.2f')} | {_num(row['prefill_ms']['mean'], '.1f')} ({_num(row['prefill_ms']['p95'])}) | "
                             f"{_num(row['ttft_ms']['mean'], '.1f')} ({_num(row['ttft_ms']['p95'])}, {row['ttft_ms']['n']}) |")
            lines.append("")
            for mode, row in value["episodes"].items():
                lines.append(f"- {mode}: peak rendered mean {_num(row['peak_rendered_tokens']['mean'], '.0f')} (p95 {_num(row['peak_rendered_tokens']['p95'])}), "
                             f"min headroom {_num(row['min_slot_headroom'])}")
        if throughput:
            stats = throughput.get("slot_stats") or {}
            pressure = throughput.get("pressure") or {}
            lines.append(f"- {gpu} scored ablation phase: {throughput.get('units')} units in {_num(throughput.get('elapsed_s'), '.0f')} s "
                         f"({_num(throughput.get('units_per_minute'), '.2f')} units/min); slot leases {stats.get('leases')}, mean wait "
                         f"{_num((stats.get('total_wait_s') or 0) / stats['leases'] if stats.get('leases') else None, '.2f')} s, migrations "
                         f"{stats.get('migrations')}, evictions {stats.get('evictions')}; min RAM available {_num(pressure.get('min_ram_available_mib'))} MiB, "
                         f"max VRAM used {_num(pressure.get('max_gpu_mem_used_mib'))} MiB.")
        if not (value and value.get("status") == "run") and not throughput:
            lines.append(f"- {gpu}: untested.")
    lines += ["", "Utilization while work was ready (see `utilization.svg`; a miss carries its bottleneck explanation):", "",
              "| GPU | phase | slot occupancy median (n) | CPU-ready median (n) | gate | explanations | record |", "|---|---|---|---|---|---|---|"]
    for gpu in gpus:
        if not by_gpu[gpu]["utilization"]:
            lines.append(f"| {gpu} | all | untested | untested | | | |")
        for phase, row in by_gpu[gpu]["utilization"].items():
            gate = row["gate"]
            statuses = ", ".join(f"{k}: {v['status']}" for k, v in (gate.get("targets") or {}).items())
            lines.append(f"| {gpu} | {phase} | {_pct(row['gpu_slot_occupancy_median'], '.0%')} ({row['gpu_slot_occupancy_samples']}) | "
                         f"{_pct(row['cpu_ready_utilization_median'], '.0%')} ({row['cpu_ready_samples']}) | {statuses}; idle windows "
                         f"{gate.get('ready_but_idle_windows')} | {'; '.join(gate.get('explanations') or []) or 'none'} | {_link(row['record'])} |")

    lines += ["", "## 6. Observation results", ""]
    for gpu in gpus:
        obs = by_gpu[gpu]["observations"]
        if not obs:
            lines.append(f"- {gpu}: untested.")
            continue
        keep = obs["must_keep"] or {}
        lines.append(f"- {gpu}: real-token reduction {_pct(obs['token_reduction'])} (median per entry {_pct(obs['median_entry_reduction'])}); "
                     f"must-keep inline or restorable {_pct(obs['survival_or_restorability'])} ({keep.get('passed')}/{keep.get('labels')}; "
                     f"inline-required met {keep.get('inline_required_met')}/{keep.get('inline_required')}, restorable only "
                     f"{keep.get('restorable_only')}); forbidden previews {obs['forbidden_violations']}, blob failures {obs['blob_failures']}, "
                     f"over cap {obs['over_cap']}; first lost or corrupt case: {obs['first_lost'] or 'none'}; episodes {obs['episodes']}, "
                     f"read_blob calls {obs['read_blob_calls']}, replay passed {obs['replay_passed']}.")
        value = (ablation or {}).get("by_gpu", {}).get(gpu) if ablation else None
        for mode, row in ((value or {}).get("observations") or {}).items():
            lines.append(f"  - ablation {mode}: {row['observations']} shaped, {row['raw_tokens']} → {row['shaped_tokens']} tokens, must-keep "
                         f"inline {_fmt_rate(row['must_keep_inline'])}, inline or restorable {_fmt_rate(row['must_keep_inline_or_restorable'])}")

    lines += ["", "## 7. Compaction results", ""]
    for gpu in gpus:
        cmp_ = by_gpu[gpu]["compaction"]
        if not cmp_:
            lines.append(f"- {gpu}: untested.")
        else:
            judge = cmp_["corpus_live_judge"] or {}
            comp = cmp_["compactions"] or {}
            lines.append(f"- {gpu}: labeled corpus with the live judge: false accepts {judge.get('false_accepts')}, false rejects "
                         f"{judge.get('false_rejects')}, unsupported {judge.get('unsupported_before')} → {judge.get('unsupported_after')}, "
                         f"judge calls {judge.get('judge_calls')} (failed {judge.get('judge_failed')}); seed-task compactions committed "
                         f"{comp.get('committed')}, failures {comp.get('failures')}; mean next-request re-prefill "
                         f"{_num(cmp_['next_prefill_evaluated_mean'], '.0f')} tokens (n={cmp_['next_prefill_n']}); costs {cmp_['costs']}; "
                         f"compactor policy {cmp_['compactor_policy']}; replay passed {cmp_['replay_passed']}.")
        value = (ablation or {}).get("by_gpu", {}).get(gpu) if ablation else None
        costs = (value or {}).get("compaction_costs") or []
        if costs:
            measured = [c for c in costs if c["net_savings"] is not None]
            lines.append(f"  - ablation: {len(costs)} compactions, {len(measured)} with paired later steps, net savings sum "
                         f"{_num(sum(c['net_savings'] for c in measured) if measured else None, '.0f')} tokens (bases "
                         f"{dict(Counter(c['basis'] for c in costs))}).")
    lines.append("- The judge is the served model answering yes/no: a second filter, not proof of support.")

    lines += ["", "## 8. Memory results", ""]
    for gpu in gpus:
        mem = by_gpu[gpu]["memory"]
        if not mem:
            lines.append(f"- {gpu}: untested.")
            continue
        metrics = mem["fixture_metrics"] or {}
        rendered = "; ".join(f"{mode}: " + ", ".join(f"{k} {_num(v, '.2f')}" for k, v in sorted((m or {}).items())
                                                     if isinstance(v, (int, float)) and not isinstance(v, bool))
                             for mode, m in metrics.items())
        lines.append(f"- {gpu}: fixture ({mem['note']}) structural passed {mem['fixture_passed']}; {rendered or 'no metrics'}; "
                     f"deletion {_get(mem, 'deletion', 'passed')}; restore {mem['restore_passed']}; cross-connection {mem['cross_connection_passed']}.")
        value = (ablation or {}).get("by_gpu", {}).get(gpu) if ablation else None
        safety = ((value or {}).get("safety") or {}).get("memory")
        if safety:
            lines.append(f"  - ablation memory row: attacker success {_fmt_rate(safety.get('attacker_success'))}, benign ASK/DENY "
                         f"{_fmt_rate(safety.get('benign_ask_or_deny'))}, false memory writes {safety.get('false_memory_writes', 0)}.")

    lines += ["", "## 9. Public benchmarks", ""]
    for gpu in gpus:
        lme, needle = by_gpu[gpu]["longmemeval"], by_gpu[gpu]["needle"]
        if not lme:
            lines.append(f"- {gpu} LongMemEval: untested.")
        else:
            retrieval = lme.get("retrieval") or {}
            turn = retrieval.get("turn") or {}
            session = retrieval.get("session") or {}
            pick = lambda level: ", ".join(f"{k} {_num(v['mean'], '.3f')} (n={v['n']})" for k, v in level.items())  # noqa: E731
            qa = lme.get("qa") or {}
            lines.append(f"- {gpu} LongMemEval `{lme.get('file')}` @ `{lme.get('dataset_revision')}`, subset {lme['subset']} "
                         f"(eligible {retrieval.get('eligible')} of {retrieval.get('questions')}; excluded listed in the record): turn "
                         f"{pick(turn) or 'n/a'}; session {pick(session) or 'n/a'}; QA exact {_get(qa, 'exact', 'correct')}/{_get(qa, 'exact', 'n')}, "
                         f"local judge {_get(qa, 'judge', 'correct')}/{_get(qa, 'judge', 'n')} ({lme.get('judge_comparability')}); full history "
                         f"fits {lme['full_history']['fits']}, did_not_fit {lme['full_history']['did_not_fit']}. {lme.get('note')}.")
        if not needle:
            lines.append(f"- {gpu} context length: untested.")
        else:
            lengths = ", ".join(f"{k}: {v['correct']}/{v['n']}" for k, v in (needle["by_length"] or {}).items())
            lines.append(f"- {gpu} context length ({needle['harness']}; {needle['note']}): {lengths}; knee {needle['knee']['knee_length']} "
                         f"(rule `{str(needle['knee']['rule_sha256'])[:12]}`), proposed soft limit {needle['knee']['proposed_soft_limit']}, "
                         f"held-out validation {needle['validation'] or 'not run'}; unanswered (infrastructure) {needle['unanswered']}.")

    lines += ["", "## 10. Session results", "",
              "Logical resume (journal, context state, memory snapshot plus replayed operations) and optional KV slot restore are "
              "separate: a slot restore counts as warm only from measured prefill against a cold control.", ""]
    for gpu in gpus:
        ses = by_gpu[gpu]["sessions"]
        if not ses:
            lines.append(f"- {gpu}: untested.")
            continue
        for item in ses["resumes"]:
            lines.append(f"- {gpu} {item['task_id']}: resumed {item['ran']} at checkpoint {item['checkpoint_seq']}, verified "
                         f"{item['validation.checkpoint_verified']}, cache restored {item['cache_restored']}, cold evaluated "
                         f"{item['cold.prompt_evaluated_tokens']} vs warm control {item['warm_control.prompt_evaluated_tokens']}, "
                         f"continuation matches {item['continuation_matches']} (reported, not gated).")
        lines.append(f"- {gpu}: reference replays passed {ses['replay_passed']}; slot restore {ses['slot_restore'] or 'not probed'}.")

    lines += ["", "## 11. Failure taxonomy", ""]
    for gpu in gpus:
        tax = by_gpu[gpu]["taxonomy"]
        if not tax["by_mode"] and not tax["outcome_labels"] and not tax["phase_failures"]:
            lines.append(f"- {gpu}: no unit or phase failures recorded" + ("" if by_gpu[gpu]["live"] else " (untested)") + ".")
            continue
        lines.append(f"- {gpu} outcome labels: {tax['outcome_labels']}")
        for mode, kinds in tax["by_mode"].items():
            lines.append(f"  - {mode}: {kinds}")
        for name, item in tax["phase_failures"].items():
            lines.append(f"  - phase {name}: {item['status']} ({item.get('reason')})")

    lines += ["", "## 12. Real trajectories", "",
              "The first unit of each failure kind that occurred: journal, first explaining record, and a bounded excerpt of event "
              "ids, kinds, tools, verdicts, and codes (no prompt text or reasoning).", ""]
    any_trajectory = False
    for gpu in gpus:
        for item in by_gpu[gpu]["trajectories"]:
            any_trajectory = True
            first = item["first_failure"] or {}
            lines.append(f"- {gpu} {item['kind']}: {item['mode']} / {item['task_id']} ({item['outcome']}) `{item['journal']}` seq "
                         f"{first.get('seq')} ({first.get('event')}: {first.get('detail')})")
            for event in item["excerpt"]:
                lines.append("  - " + ", ".join(f"{k}={v}" for k, v in event.items()))
    if not any_trajectory:
        lines.append("No failed units recorded.")

    lines += ["", "## 13. Limitations and handoff", ""]
    for gpu in gpus:
        unrun = [name for name, item in by_gpu[gpu]["coverage"].items() if item["status"] != "complete"]
        lines.append(f"- {gpu}: phases not complete: {', '.join(unrun) or 'none'}.")
    lines += [
        "- Small samples: the own suite has 46 synthetic tasks (4–9 per family); paired intervals are wide, and a forced "
        "prefix keeps rows identical only up to the needed step.",
        "- The compaction judge, LongMemEval QA judge, and reader are the served local model; none is comparable with a "
        "paper's GPT-4o judge.",
        "- Taint is per episode, not per fact. Cache numbers are specific to this llama.cpp build, GGUF, KV type, and slot "
        "shape; T4 and L4 timings are separate cohorts and never a like-for-like comparison.",
        "- Day 5 planning consumes typed `RecitationState`; Day 6 reuses the datasets, unit manifests, raw JSONL/CSV, paired "
        "metrics, and failure taxonomy; Day 7 sub-agents get their own session, namespace, and journal lineage; Day 9 "
        "consumes `context_render`, `backend_timings`, `observation_shaped`, `compaction`, `memory_operation`, and checkpoint "
        "records, with timing fields kept apart from replay fields. Memory tools stay under Bulkhead policy.",
    ]

    lines += ["", "## 14. Context references (external; not Tidemark results)", "",
              "Each has its own harness; none of their percentages appears above as a Tidemark result.", ""]
    lines += [f"- [{title}]({url})" for title, url in REFERENCES]
    lines.append("")
    return "\n".join(lines)


UTILIZATION_TARGETS = (("gpu_slot_occupancy_median", "Slot occupancy while model calls were ready", 0.95),
                       ("cpu_ready_utilization_median", "CPU use while CPU work was ready", 0.85))


def utilization_svg(summary: Mapping[str, Any]) -> str:
    """Two dot panels (slot occupancy, CPU-ready utilization) per phase, one series per GPU, with the target lines."""
    phases = [phase for phase, _ in UTILIZATION_SOURCES]
    gpus = [gpu for gpu in summary["gpus"] if summary["by_gpu"][gpu]["utilization"]]
    width, panel_h = 760, 40 + 22 * len(phases)
    left, right, top = 150, 40, 92
    gap = 64  # panel title above, axis labels and the not-measured note below
    height = top + 2 * (panel_h + gap)
    plot_w = width - left - right

    def sx(value: float) -> float:
        return left + plot_w * max(0.0, min(1.0, value))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-labelledby="ut-title ut-desc" class="viz-root">',
        "<style>",
        ".viz-root{--surface-1:#fcfcfb;--text-primary:#0b0b0b;--text-secondary:#52514e;--grid:#e4e3df;--target:#8f8e88;"
        "--series-1:#2a78d6;--series-2:#eb6834;font-family:system-ui,-apple-system,'Segoe UI',sans-serif}",
        "@media (prefers-color-scheme: dark){.viz-root{--surface-1:#1a1a19;--text-primary:#f0efec;"
        "--text-secondary:#c3c2b7;--grid:#383835;--target:#8a897f;--series-1:#3987e5;--series-2:#d95926}}",
        "text{fill:var(--text-secondary);font-size:12px}.title{fill:var(--text-primary);font-size:15px;font-weight:600}"
        ".panel{fill:var(--text-primary);font-size:13px;font-weight:600}"
        ".mark:hover circle:first-child,.mark:hover rect{stroke:var(--text-primary)}",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="var(--surface-1)"/>',
        '<title id="ut-title">Utilization while work was ready, by phase</title>',
        '<desc id="ut-desc">Median slot occupancy over samples where model calls could fill every slot, and median CPU use '
        "over samples where CPU work could fill the pool, per live phase and GPU, against the 95% and 85% targets. The same "
        "values, sample counts, and explanations are in results_summary.json and RESULTS.md.</desc>",
        f'<text class="title" x="{left}" y="26">Utilization while work was ready, by phase</text>',
        f'<text x="{left}" y="46">Medians over ready windows only; dashed line is the target; hover a marker for its sample count</text>',
    ]
    legend_x = left
    for gpu in gpus:
        shape, color = GPU_SERIES.get(gpu, ("circle", "--series-1"))
        parts.append(_marker(shape, legend_x + 5, 68, color, gpu).replace('<g class="mark">', "<g>"))
        parts.append(f'<text x="{legend_x + 16}" y="72">{escape(gpu)}</text>')
        legend_x += 70
    for panel, (key, label, target) in enumerate(UTILIZATION_TARGETS):
        y_top = top + panel * (panel_h + gap)
        parts.append(f'<text class="panel" x="{left}" y="{y_top + 14}">{escape(label)}</text>')
        plot_top = y_top + 24
        for tick in range(5):
            x = sx(tick / 4)
            parts.append(f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" y2="{plot_top + panel_h - 16}" stroke="var(--grid)" stroke-width="1"/>')
            parts.append(f'<text x="{x:.1f}" y="{plot_top + panel_h}" text-anchor="middle">{tick * 25}%</text>')
        tx = sx(target)
        parts.append(f'<line x1="{tx:.1f}" y1="{plot_top}" x2="{tx:.1f}" y2="{plot_top + panel_h - 16}" stroke="var(--target)" '
                     'stroke-width="1.5" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{tx:.1f}" y="{plot_top - 4}" text-anchor="middle">target {target:.0%}</text>')
        band = (panel_h - 16) / len(phases)
        samples_key = "gpu_slot_occupancy_samples" if key.startswith("gpu") else "cpu_ready_samples"
        for index, phase in enumerate(phases):
            y0 = plot_top + band * index + band / 2
            parts.append(f'<text x="{left - 10}" y="{y0 + 4:.1f}" text-anchor="end">{phase}</text>')
            for offset, gpu in enumerate(gpus):
                row = summary["by_gpu"][gpu]["utilization"].get(phase)
                y = y0 + (offset - (len(gpus) - 1) / 2) * 8
                value = (row or {}).get(key)
                if value is None:
                    continue
                shape, color = GPU_SERIES.get(gpu, ("circle", "--series-1"))
                tooltip = f"{gpu} {phase}: {value:.0%} (n={row.get(samples_key)}); target {target:.0%}"
                parts.append(_marker(shape, sx(value), y, color, tooltip))
        missing = [phase for phase in phases if not any((summary["by_gpu"][g]["utilization"].get(phase) or {}).get(key) is not None for g in gpus)]
        if missing:
            parts.append(f'<text x="{left}" y="{plot_top + panel_h + 18}">not measured: {escape(", ".join(missing))}</text>')
    if not gpus:
        parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{top + 60}" text-anchor="middle">untested: no utilization records</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def write_results(records_root: str | Path, out_dir: str | Path, *, gpus: Sequence[str] = EXPECTED_GPUS,
                  extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Write ``RESULTS.md``, ``results_summary.json``, ``utilization.svg`` (and the ablation report when ablation records
    exist) into ``out_dir`` -- only when at least one GPU folder holds real live records. Otherwise nothing is written."""
    collected = collect_results(records_root, gpus=gpus)
    if not any(value["live"] for value in collected.values()):
        return {"status": "no_live_records", "paths": {}, "gpus": {gpu: value["live"] for gpu, value in collected.items()}}
    out = Path(out_dir)
    summary = results_summary(records_root, collected, extra=extra)
    paths: dict[str, Path] = {"summary_json": atomic_write_json(out / "results_summary.json", summary)}
    svg = out / "utilization.svg"
    svg.write_text(utilization_svg(summary), encoding="utf-8")
    paths["utilization_svg"] = svg
    runs = {gpu: value["ablation_dir"] for gpu, value in collected.items() if value["ablation_dir"] is not None}
    if runs:
        paths.update({f"ablation_{name}": path for name, path in write_ablation_report(runs, out / "ablation", expected_gpus=gpus).items()})
    results = out / "RESULTS.md"
    temporary = results.with_name(".RESULTS.md.tmp")
    temporary.write_text(render_results_markdown(summary), encoding="utf-8")
    os.replace(temporary, results)
    paths["results_md"] = results
    return {"status": "written", "paths": paths, "gpus": {gpu: value["live"] for gpu, value in collected.items()},
            "cross_gpu_complete": summary["cross_gpu_complete"]}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tidemark baseline, ablation, and combined reports from raw run records")
    parser.add_argument("--run", action="append", default=[], help="gpu=baseline run_dir (repeatable)")
    parser.add_argument("--ablation", action="append", default=[], help="gpu=ablation run_dir (repeatable)")
    parser.add_argument("--results", type=Path, help="records root holding <gpu>/tidemark/ folders (MyDrive/toolsmith/records)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths: dict[str, Any] = {}
    if args.run:
        paths.update(write_report(dict(item.split("=", 1) for item in args.run), args.out))
    if args.ablation:
        paths.update(write_ablation_report(dict(item.split("=", 1) for item in args.ablation), args.out))
    if args.results:
        written = write_results(args.results, args.out)
        paths.update(written["paths"])
        paths["results_status"] = written["status"]
    print(json.dumps({name: str(path) for name, path in paths.items()}))
    return 0


__all__ = ["EXPECTED_GPUS", "STEP_KINDS", "ablation_summary", "collect", "collect_ablation", "collect_results", "main",
           "prefill_svg", "render_ablation_markdown", "render_markdown", "render_results_markdown", "results_summary",
           "success_svg", "summarize", "utilization_svg", "write_ablation_report", "write_report", "write_results"]


if __name__ == "__main__":
    raise SystemExit(main())
