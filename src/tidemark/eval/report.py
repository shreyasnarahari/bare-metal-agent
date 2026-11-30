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

CLI::

    python -m tidemark.eval.report --run t4=/content/tidemark/baseline/t4 --run l4=... --out report/
    python -m tidemark.eval.report --ablation t4=/content/tidemark/ablations/<run> --ablation l4=... --out report/
"""

from __future__ import annotations

import argparse
import json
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tidemark baseline and ablation reports from raw run records")
    parser.add_argument("--run", action="append", default=[], help="gpu=baseline run_dir (repeatable)")
    parser.add_argument("--ablation", action="append", default=[], help="gpu=ablation run_dir (repeatable)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    paths: dict[str, Path] = {}
    if args.run:
        paths.update(write_report(dict(item.split("=", 1) for item in args.run), args.out))
    if args.ablation:
        paths.update(write_ablation_report(dict(item.split("=", 1) for item in args.ablation), args.out))
    print(json.dumps({name: str(path) for name, path in paths.items()}))
    return 0


__all__ = ["EXPECTED_GPUS", "STEP_KINDS", "ablation_summary", "collect", "collect_ablation", "main", "prefill_svg",
           "render_ablation_markdown", "render_markdown", "success_svg", "summarize", "write_ablation_report", "write_report"]


if __name__ == "__main__":
    raise SystemExit(main())
