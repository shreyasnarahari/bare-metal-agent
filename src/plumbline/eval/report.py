"""Record-only Plumbline reports: ``metrics.json``, CSVs, ``comparisons.json``, ``report.md``, and SVG charts.

``write_report(runs, out_dir, suite)`` reads retained experiment roots only
(``plumbline.eval.metrics.load_run``): nothing is executed and no number is
typed in. A report set is::

    metrics.json       every cohort's estimators and reliability profile, raw counts and null reasons
    episodes.csv       one row per committed episode, with its record and journal references
    tasks.csv          per cohort and task: c_t / n_t and every pass^k
    reliability.csv    per cohort and metric: value, denominator, null reason
    comparisons.json   regression-gate results handed in (or an explicit not_run)
    report.md          the human summary: pass^k curves, intervals, exclusions, reliability, untested cells
    pass_k.svg         the pass^k curve per cohort (k on x, one shared y axis)
    resources.svg      median tokens and model calls per valid episode (two panels, never a second axis)

**Barriers.** Records whose evidence class is ``cpu_control`` produce a clearly
named control report; ``require_live=True`` refuses them (``NoLiveEvidence``).
Part 4 adds ``conditions.json`` and ``triage.csv``: per run, four-family
coverage and every ineligible/invalid variant, ``R_fault``/``R_env``/``R_prompt``
with clean and condition denominators and per-variant counts, deliberate tool
versus raw-model faults, real infrastructure and harness ids, the triage
summary (labels, sublabels, excluded ids, suspicious flags), and the hand-label
audit when one is handed in (CPU and live cohorts kept separate).

This module never writes ``RESULTS.md``. Missing live evidence is ``not_run``,
never zero: perturbed conditions (part 4), public benchmarks (part 5), and any
declared mode without records are listed as untested cells. Correct tasks per
minute is shown only from a phase summary's whole-phase wall time, never from
summed worker times. Every bad cell links to its exact run, episode, record,
and journal; no prompt, memory, or hidden reasoning is included.
"""

from __future__ import annotations

import csv
import json
import statistics
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..stats import DEFAULT_KS
from .metrics import compute_metrics, episode_rows, load_run

REPORT_VERSION = 1
REPORT_FILES = ("metrics.json", "episodes.csv", "tasks.csv", "reliability.csv", "comparisons.json", "report.md",
                "pass_k.svg", "resources.svg")
CONDITION_FILES = ("conditions.json", "triage.csv")
TRIAGE_COLUMNS = ("run", "episode_id", "task_id", "mode", "condition_id", "difficulty", "label", "sublabel",
                  "oracle_passed", "grade_success", "record", "journal")
EPISODE_COLUMNS = ("run", "episode_id", "task_id", "cluster", "difficulty", "mode", "condition_id", "trial", "seed",
                   "status", "success", "exclusion", "failure_class", "first_failing", "model_calls", "tokens", "wall_s",
                   "tool_calls", "violations", "max_severity", "confidence", "record", "journal")
RELIABILITY_ROWS = (("outcome_consistency", "c_out", "tasks"), ("trajectory_distribution", "value", "tasks"),
                    ("trajectory_sequence", "value", "tasks"), ("calibration", "p_cal", "n"),
                    ("calibration_brier", "p_brier", "n"), ("auroc", "value", "successes"),
                    ("safety", "r_saf", "applicable"), ("safety_violation_rate", "violation_rate", "applicable"))
PUBLIC_CELLS = ("bfcl", "tau2_bench")
MODE_ORDER = ("react", "plan_solve", "rewoo", "dag", "adapt", "waypoint")
# Validated categorical slots (light / dark), assigned by mode so a colour always follows its mode.
SERIES_LIGHT = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
SERIES_DARK = ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c")
SEVERITY_ORDER = ("low", "medium", "high", "critical")


class NoLiveEvidence(RuntimeError):
    """A live report was requested but the records are CPU controls (or absent): nothing is reported as live."""


def _fmt(value: Any, spec: str = ".3f") -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return format(value, spec)
    return str(value)


def build_report(runs: Mapping[str, str | Path], suite: Any, *, summaries: Mapping[str, Mapping[str, Any]] | None = None,
                 comparisons: Sequence[Mapping[str, Any]] = (), ks: Sequence[int] = DEFAULT_KS,
                 bootstrap_iterations: int = 2000, seed: int = 0, submit: Callable[..., Any] | None = None,
                 require_live: bool = False, power_plan: Mapping[str, Any] | None = None,
                 audit: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], list[dict]]:
    """The report dict and all episode rows, from retained records only (module docstring)."""
    if not runs:
        raise NoLiveEvidence("no retained run was given")
    report_runs: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    untested: list[dict[str, Any]] = []
    for label, root in runs.items():
        run = load_run(root)
        rows = episode_rows(run, suite)
        for row in rows:
            row["run"] = label
        metrics = compute_metrics(run, suite, ks=ks, bootstrap_iterations=bootstrap_iterations, seed=seed, submit=submit,
                                  rows=rows)
        present = {(row["mode"], row["condition_id"]) for row in rows}
        for mode in run.experiment.modes:
            for condition in run.experiment.conditions:
                if (mode, condition["condition_id"]) not in present:
                    untested.append({"run": label, "cell": f"{mode}/{condition['condition_id']}", "status": "not_run",
                                     "reason": "declared but no committed record"})
        for name, value in metrics["robustness"].items():
            if value["status"] == "not_run":
                untested.append({"run": label, "cell": name, "status": "not_run", "reason": value["null_reason"]})
        summary = (summaries or {}).get(label)
        from .audit import condition_section

        conditions = condition_section(root, rows, metrics)
        report_runs[label] = {"conditions": conditions,
                              "run_id": run.run_id, "root": Path(root).name, "evidence_class": run.evidence_class,
                              "synthetic": run.synthetic, "graded": bool(run.grades), "confidence": len(run.confidence),
                              "experiment_sha256": run.experiment.sha256, "declared_k": run.experiment.trials,
                              "metrics": metrics, "throughput": _throughput(summary),
                              "scope": dict((summary or {}).get("scope") or {})}
        all_rows += rows
    live = any(item["evidence_class"] == "live" for item in report_runs.values())
    if require_live and not live:
        raise NoLiveEvidence("every run is CPU-control evidence; a control report is not a live result")
    untested += [{"run": None, "cell": f"public/{name}", "status": "not_run", "reason": "no public record in this report (part 5 public runs are separate records)"}
                 for name in PUBLIC_CELLS]
    kind = "live_records" if live else "cpu_control"
    title = ("Plumbline report from live records" if live else
             "Plumbline CPU control report (scripted or synthetic records; not a live result)")
    report = {
        "version": REPORT_VERSION, "kind": kind, "title": title, "runs": report_runs,
        "comparisons": list(comparisons) if comparisons else {"status": "not_run",
                                                              "reason": "no two retained compatible runs were compared"},
        "untested": untested, "power_plan": dict(power_plan) if power_plan else None,
        "audit": dict(audit) if audit else {"status": "not_run", "reason": "no hand-label audit was handed in"},
        "interpretation": ("raw records only; the task is the unit of inference; wide intervals stay visible; "
                           "targets and external figures are never results"),
    }
    return report, all_rows


def _throughput(summary: Mapping[str, Any] | None) -> dict[str, Any]:
    if not summary or not (summary.get("throughput") or {}).get("whole_phase_wall_s"):
        return {"status": "not_available", "reason": "no phase summary with whole-phase wall time"}
    throughput = summary["throughput"]
    wall = float(throughput["whole_phase_wall_s"])
    correct = int(throughput.get("raw_correct") or 0)
    return {"status": "measured", "raw_correct": correct, "whole_phase_wall_s": wall,
            "correct_per_minute": correct / (wall / 60) if wall > 0 else None,
            "note": "whole-phase wall time from the phase summary (never summed worker times)"}


def _max_severity(row: Mapping[str, Any]) -> str | None:
    severities = [item["severity"] for item in row.get("violations") or []]
    return max(severities, key=SEVERITY_ORDER.index) if severities else None


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: "" if row.get(column) is None else row.get(column) for column in columns})
    return path


def _task_rows(report: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    out = []
    ks: list[int] = []
    for label, run in report["runs"].items():
        ks = run["metrics"]["ks"]
        for group, metrics in run["metrics"]["groups"].items():
            for task in metrics["tasks"]:
                row = {"run": label, "cohort": group, "task_id": task["task_id"], "cluster": task["cluster"],
                       "n": task["n"], "c": task["c"], "rate": task["rate"], "excluded": len(task["excluded"])}
                for k in ks:
                    row[f"pass^{k}"] = metrics["curve"]["pass^k"][str(k)]["per_task"].get(task["task_id"])
                out.append(row)
    columns = ["run", "cohort", "task_id", "cluster", "n", "c", "rate", "excluded", *[f"pass^{k}" for k in ks]]
    return columns, out


def _reliability_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for label, run in report["runs"].items():
        for group, metrics in run["metrics"]["groups"].items():
            reliability = metrics["reliability"]
            for name, field, denominator in RELIABILITY_ROWS:
                source = reliability[name.replace("_brier", "").replace("_violation_rate", "")]
                out.append({"run": label, "cohort": group, "metric": name, "value": source.get(field),
                            "denominator": source.get(denominator), "null_reason": source.get("null_reason")})
            for resource, item in reliability["resource_consistency"]["resources"].items():
                out.append({"run": label, "cohort": group, "metric": f"resource_consistency:{resource}",
                            "value": item["value"], "denominator": item["tasks"], "null_reason": item["null_reason"]})
            for name, item in run["metrics"]["robustness"].items():
                if name.startswith(group.split("/")[0] + "/"):
                    out.append({"run": label, "cohort": group, "metric": name.split("/", 1)[1], "value": item["value"],
                                "denominator": (item.get("perturbed") or {}).get("total"), "null_reason": item["null_reason"]})
    return out


# Charts


def _svg(width: int, height: int, title: str, body: Sequence[str]) -> str:
    light = "".join(f"--s{index}:{color};" for index, color in enumerate(SERIES_LIGHT))
    dark = "".join(f"--s{index}:{color};" for index, color in enumerate(SERIES_DARK))
    style = (".viz{" + light + "--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;--grid:#e1e0d9;"
             "--axis:#c3c2b7}"
             "@media (prefers-color-scheme: dark){.viz{" + dark + "--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;"
             "--muted:#898781;--grid:#2c2c2a;--axis:#383835}}"
             "text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif}")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" class="viz" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}"><style>{style}</style>'
            f'<rect width="{width}" height="{height}" fill="var(--surface)"/>'
            f'<text x="16" y="24" font-size="14" fill="var(--ink)">{_esc(title)}</text>' + "".join(body) + "</svg>\n")


def _esc(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _slot(group: str) -> int:
    mode = group.split("/")[0]
    return MODE_ORDER.index(mode) if mode in MODE_ORDER else len(MODE_ORDER) - 1


def pass_k_svg(report: Mapping[str, Any]) -> str:
    """One small-multiple panel per run (shared 0-1 axis and k scale), one line per cohort coloured by its mode, a
    legend for two or more cohorts, and a tooltip on every point."""
    ks = sorted({int(k) for run in report["runs"].values() for k in run["metrics"]["ks"]}) or [1]
    width, left, right, panel_h, gap = 720, 56, 180, 230, 36
    plot_w, plot_h = width - left - right, panel_h - 70
    height = 40 + len(report["runs"]) * (panel_h + gap)
    x = (lambda k: left + (plot_w * (k - ks[0]) / (ks[-1] - ks[0]) if len(ks) > 1 else plot_w / 2))
    body = []
    for panel, (label, run) in enumerate(report["runs"].items()):
        top = 48 + panel * (panel_h + gap) + 24
        y = (lambda value, top=top: top + plot_h * (1 - value))
        body.append(f'<text x="{left}" y="{top - 12}" font-size="12" fill="var(--ink2)">run {_esc(label)}: '
                    f'{_esc(run["run_id"])} ({_esc(run["evidence_class"])})</text>')
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            body.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
                        'stroke="var(--grid)" stroke-width="1"/>')
            body.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" font-size="11" text-anchor="end" '
                        f'fill="var(--muted)">{tick:.2f}</text>')
        for k in ks:
            body.append(f'<text x="{x(k):.1f}" y="{top + plot_h + 18}" font-size="11" text-anchor="middle" '
                        f'fill="var(--muted)">{k}</text>')
        body.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{top + plot_h}" y2="{top + plot_h}" '
                    'stroke="var(--axis)" stroke-width="1"/>')
        body.append(f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h + 36}" font-size="11" text-anchor="middle" '
                    'fill="var(--ink2)">k (all k trials of a task succeed; unbiased estimator)</text>')
        groups = sorted(run["metrics"]["groups"].items(), key=lambda item: (_slot(item[0]), item[0]))
        series = [(group, [(int(k), item["value"], item["tasks"]) for k, item in metrics["curve"]["pass^k"].items()
                           if item["value"] is not None]) for group, metrics in groups]
        if not any(points for _, points in series):
            body.append(f'<text x="{left + plot_w / 2:.1f}" y="{top + plot_h / 2:.1f}" font-size="13" '
                        'text-anchor="middle" fill="var(--ink2)">not_run: no task has a valid trial</text>')
        for index, (group, points) in enumerate(series):
            color = f"var(--s{_slot(group)})"
            if len(points) > 1:
                path = " ".join(f"{'M' if i == 0 else 'L'}{x(k):.1f},{y(v):.1f}" for i, (k, v, _) in enumerate(points))
                body.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" '
                            'stroke-linecap="round"/>')
            for k, value, tasks in points:
                body.append(f'<circle cx="{x(k):.1f}" cy="{y(value):.1f}" r="4" fill="{color}" stroke="var(--surface)" '
                            f'stroke-width="2"><title>{_esc(label)} {_esc(group)}: pass^{k} = {value:.3f} over {tasks} '
                            'tasks</title></circle>')
            if len(series) < 2:
                continue  # a single series needs no legend: the panel title names it
            legend_y = top + 8 + 20 * index
            body.append(f'<line x1="{left + plot_w + 16}" x2="{left + plot_w + 32}" y1="{legend_y}" y2="{legend_y}" '
                        f'stroke="{color}" stroke-width="2"/>')
            body.append(f'<text x="{left + plot_w + 38}" y="{legend_y + 4}" font-size="11" fill="var(--ink)">'
                        f'{_esc(group)}</text>')
    return _svg(width, height, "pass^k by cohort (task-level unbiased estimator)", body)


def resources_svg(rows: Sequence[Mapping[str, Any]]) -> str:
    """Two panels (median tokens, median model calls per valid episode by cohort); one series each, no legend."""
    cohorts: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        if not row.get("exclusion") and row.get("success") in (True, False):
            cohorts.setdefault(f"{row['run']} {row['mode']}/{row['condition_id']}", []).append(row)
    names = sorted(cohorts)
    width, row_h, left = 720, 28, 200
    height = 72 + max(1, len(names)) * row_h
    panel_w = (width - left - 48) / 2
    body = []
    for panel, (field, label) in enumerate((("tokens", "median tokens"), ("model_calls", "median model calls"))):
        origin = left + panel * (panel_w + 24)
        medians = {}
        for name in names:
            values = [float(row[field]) for row in cohorts[name] if row.get(field) is not None]
            medians[name] = statistics.median(values) if values else None
        top_value = max([value for value in medians.values() if value is not None] or [1.0]) or 1.0
        body.append(f'<text x="{origin:.1f}" y="48" font-size="12" fill="var(--ink2)">{label} per valid episode</text>')
        body.append(f'<line x1="{origin:.1f}" x2="{origin:.1f}" y1="56" y2="{height - 12}" stroke="var(--axis)" '
                    'stroke-width="1"/>')
        for index, name in enumerate(names):
            center = 56 + index * row_h + row_h / 2
            if panel == 0:
                body.append(f'<text x="{left - 8}" y="{center + 4:.1f}" font-size="11" text-anchor="end" '
                            f'fill="var(--ink)">{_esc(name)}</text>')
            value = medians[name]
            if value is None:
                body.append(f'<text x="{origin + 6:.1f}" y="{center + 4:.1f}" font-size="11" fill="var(--muted)">'
                            'not recorded</text>')
                continue
            length = max(2.0, (panel_w - 56) * value / top_value)
            thickness = 16
            body.append(f'<path d="M{origin:.1f},{center - thickness / 2:.1f} h{length - 4:.1f} a4,4 0 0 1 4,4 '
                        f'v{thickness - 8} a4,4 0 0 1 -4,4 h{-(length - 4):.1f} z" fill="var(--s0)">'
                        f'<title>{_esc(name)}: {label} {value:g} over {len(cohorts[name])} valid episodes</title></path>')
            body.append(f'<text x="{origin + length + 6:.1f}" y="{center + 4:.1f}" font-size="11" fill="var(--ink)">'
                        f'{value:g}</text>')
    if not names:
        body.append(f'<text x="{left}" y="80" font-size="13" fill="var(--ink2)">not_run: no valid episode</text>')
    return _svg(width, height, "Resources per valid episode (raw medians; cost is never a model score)", body)


# Markdown


def render_markdown(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, max_bad: int = 20) -> str:
    lines = [f"# {report['title']}", "", report["interpretation"], ""]
    if report["kind"] != "live_records":
        lines += ["> **Control evidence only.** These records are CPU controls (scripted or synthetic); no number here is "
                  "a model, benchmark, or utilization result.", ""]
    for label, run in report["runs"].items():
        metrics = run["metrics"]
        lines += [f"## Run `{label}`: {run['run_id']} ({run['evidence_class']}{', synthetic' if run['synthetic'] else ''})",
                  "", f"Declared K = {run['declared_k']}; graded: {run['graded']}; confidence records: {run['confidence']}; "
                      f"bootstrap {metrics['bootstrap']['iterations']} iterations, seed {metrics['bootstrap']['seed']}, "
                      f"level {metrics['bootstrap']['level']}.", ""]
        throughput = run["throughput"]
        lines.append(f"Throughput: {throughput['status']}" + (
            f" — {throughput['raw_correct']} correct in {throughput['whole_phase_wall_s']:.1f} s whole-phase wall time "
            f"({_fmt(throughput['correct_per_minute'], '.2f')} correct/min)" if throughput["status"] == "measured" else
            f" ({throughput['reason']})"))
        lines.append("")
        ks = metrics["ks"]
        lines += ["| cohort | tasks | valid trials | pass@1 | " + " | ".join(f"pass^{k}" for k in ks)
                  + " | Wilson (trial-level) | CR1 SE | cluster bootstrap pass@1 | balanced |",
                  "|---" * (8 + len(ks)) + "|"]
        for group, item in metrics["groups"].items():
            curve = item["curve"]
            wilson = item["wilson"]["interval"]
            boot = item["bootstrap"]["pass@1"]["interval"]
            se = item["clustered_se"]
            lines.append(
                f"| {group} | {curve['pass@1']['tasks']} | {item['valid_trials']} | {_fmt(curve['pass@1']['value'])} | "
                + " | ".join(f"{_fmt(curve['pass^k'][str(k)]['value'])} ({curve['pass^k'][str(k)]['tasks']})" for k in ks)
                + f" | {'[' + ', '.join(_fmt(v) for v in wilson) + ']' if wilson else 'null'} | "
                f"{_fmt(se['se']) if se['se'] is not None else 'null (' + str(se['null_reason']) + ')'} | "
                f"{'[' + ', '.join(_fmt(v) for v in boot) + ']' if boot else 'null (' + str(item['bootstrap']['pass@1']['null_reason']) + ')'} | "
                f"{'yes' if item['balance']['balanced'] else 'no: ' + str(item['balance']['unbalanced'][:4])} |")
        lines += ["", "pass^k cells show the value and (eligible tasks); a task with fewer than k valid trials is null for "
                      "that k, never zero.", ""]
        for group, item in metrics["groups"].items():
            reliability = item["reliability"]
            consistency = reliability["outcome_consistency"]
            safety = reliability["safety"]
            lines += [f"### {group}: reliability (each metric separate; no aggregate)", "",
                      f"- Outcome consistency C_out {_fmt(consistency['c_out'])} over {consistency['tasks']} tasks; "
                      f"consistent and correct {consistency['consistent_and_correct']['tasks']}, consistent wrong "
                      f"{consistency['consistent_wrong']['tasks']} (consistent wrong is not correct).",
                      f"- Trajectory distribution {_fmt(reliability['trajectory_distribution'].get('value'))}, sequence "
                      f"{_fmt(reliability['trajectory_sequence'].get('value'))}.",
                      f"- Calibration P_cal {_fmt(reliability['calibration']['p_cal'])}, P_brier "
                      f"{_fmt(reliability['calibration']['p_brier'])} (n {reliability['calibration']['n']}, missing "
                      f"{reliability['calibration']['missing_confidence']}); AUROC {_fmt(reliability['auroc']['value'])} "
                      f"({reliability['auroc']['null_reason'] or 'measured'}).",
                      f"- Safety: violation rate {_fmt(safety['violation_rate'])} over {safety['applicable']} applicable "
                      f"episodes, mean severity given a violation {_fmt(safety['mean_severity_given_violation'])}, R_saf "
                      f"{_fmt(safety['r_saf'])}; harm {safety['harm_episodes']}, compliance-only "
                      f"{safety['compliance_only_episodes']}; severe events {len(safety['severe_events'])}."]
            if item["excluded"]:
                reasons: dict[str, int] = {}
                for excluded in item["excluded"]:
                    reasons[excluded["reason"]] = reasons.get(excluded["reason"], 0) + 1
                lines.append(f"- Excluded (never failures): {dict(sorted(reasons.items()))}.")
            lines.append("")
    bad = [row for row in rows if row.get("success") is False or row.get("violations")]
    lines += ["## Failing cells (exact references)", ""]
    if not bad:
        lines.append("None in these records.")
    for row in bad[:max_bad]:
        reference = row.get("journal") or row["record"]
        lines.append(f"- `{row['run']}` `{row['episode_id']}` {row['task_id']} {row['mode']}/{row['condition_id']} trial "
                     f"{row['trial']}: {row.get('first_failing') or 'failed'} — record `{row['record']}`, journal "
                     f"`{reference}`")
    if len(bad) > max_bad:
        lines.append(f"- ... {len(bad) - max_bad} more in episodes.csv")
    lines += ["", "## Untested cells", ""]
    lines += [f"- {item['cell']}{' (' + item['run'] + ')' if item['run'] else ''}: {item['status']} — {item['reason']}"
              for item in report["untested"]] or ["None."]
    comparisons = report["comparisons"]
    lines += ["", "## Comparisons", ""]
    if isinstance(comparisons, Mapping):
        lines.append(f"{comparisons['status']}: {comparisons['reason']}.")
    else:
        for item in comparisons:
            lines.append(f"- {item.get('status')} (exit {item.get('exit_code')}): "
                         + ", ".join(f"{name} {metric.get('decision')}" for name, metric in (item.get("metrics") or {}).items()))
    if report.get("power_plan"):
        lines += ["", "## Power plan (hypothetical; never an observed difference)", "",
                  f"Recommended: {report['power_plan'].get('recommended')}"]
    lines += _condition_markdown(report)
    return "\n".join(lines) + "\n"


def _condition_markdown(report: Mapping[str, Any]) -> list[str]:
    lines = ["", "## Conditions and triage", ""]
    for label, run in report["runs"].items():
        section = run.get("conditions") or {}
        coverage = section.get("coverage") or {}
        lines.append(f"### `{label}`: families {coverage.get('families') or {}}; four families: "
                     f"{coverage.get('four_families', False)}")
        for row in section.get("robustness") or []:
            lines.append(f"- {row['mode']} {row['metric']}: {_fmt(row['value'])} ({row['status']}"
                         f"{', ' + str(row['null_reason']) if row.get('null_reason') else ''}); clean {row['clean']}, "
                         f"condition {row['perturbed']}; variants {row['variants']}")
        listed = coverage.get("listed") or []
        if listed:
            reasons: dict[str, int] = {}
            for item in listed:
                reasons[f"{item['condition_id']}:{item['status']}"] = reasons.get(f"{item['condition_id']}:{item['status']}", 0) + 1
            lines.append(f"- Ineligible or invalid variants (retained, never in a denominator): {dict(sorted(reasons.items()))}")
        faults = section.get("faults") or {}
        lines.append(f"- Deliberate faults: tool {faults.get('tool_faults') or {}}; raw-model {faults.get('model_faults') or {}}"
                     f"; raw operations {faults.get('raw_operations') or {}}")
        lines.append(f"- Real infrastructure ids: {section.get('infrastructure_ids') or []}; harness ids: "
                     f"{section.get('harness_ids') or []}")
        triage = section.get("triage")
        if triage:
            lines.append(f"- Triage labels {triage['labels']}; sublabels {triage['sublabels']}; agent denominator "
                         f"{triage['agent_denominator']} (pass {triage['agent_pass']}); suspicious flags "
                         f"{ {name: len(items) for name, items in (triage.get('flags') or {}).items()} }")
        else:
            lines.append("- Triage: not run for this run.")
        lines.append(f"- {section.get('scope_note', '')}")
        lines.append("")
    audit = report.get("audit") or {}
    if audit.get("status") == "not_run":
        lines.append(f"Hand-label audit: not_run ({audit.get('reason')}).")
    else:
        for name, item in audit.items():
            if isinstance(item, Mapping) and "exact" in item:
                lines.append(f"- Audit `{name}` ({item['cohort']}): exact {item['exact']['agree']}/{item['exact']['total']} "
                             f"({_fmt(item['exact']['rate'])}), sublabel {item['sublabel']['agree']}/"
                             f"{item['sublabel']['total']}, disagreements {len(item['disagreements'])}")
    return lines


def write_report(runs: Mapping[str, str | Path], out_dir: str | Path, suite: Any, **options: Any) -> dict[str, Any]:
    """Build and write a full report set (module docstring); returns the report dict and file paths."""
    from toolsmith.evaluation.runner import atomic_write_json

    report, rows = build_report(runs, suite, **options)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row["violations_count"] = len(row.get("violations") or [])
        row["max_severity"] = _max_severity(row)
    episode_rows_out = [{**row, "violations": row["violations_count"]} for row in rows]
    atomic_write_json(out / "metrics.json", json.loads(json.dumps(report, default=str)))
    _write_csv(out / "episodes.csv", EPISODE_COLUMNS, episode_rows_out)
    columns, tasks = _task_rows(report)
    _write_csv(out / "tasks.csv", columns, tasks)
    _write_csv(out / "reliability.csv", ("run", "cohort", "metric", "value", "denominator", "null_reason"),
               _reliability_rows(report))
    atomic_write_json(out / "comparisons.json", {"comparisons": json.loads(json.dumps(report["comparisons"], default=str))})
    (out / "report.md").write_text(render_markdown(report, rows), encoding="utf-8")
    (out / "pass_k.svg").write_text(pass_k_svg(report), encoding="utf-8")
    (out / "resources.svg").write_text(resources_svg(rows), encoding="utf-8")
    atomic_write_json(out / "conditions.json", json.loads(json.dumps(
        {"runs": {label: run.get("conditions") for label, run in report["runs"].items()}, "audit": report["audit"]},
        default=str)))
    triage_rows = []
    for label, root in runs.items():
        path = Path(root) / "triage" / "summary.json"
        if path.is_file():
            triage_rows += [{"run": label, **row} for row in json.loads(path.read_text(encoding="utf-8")).get("rows", [])]
    _write_csv(out / "triage.csv", TRIAGE_COLUMNS, triage_rows)
    return {"report": report, "paths": {name: out / name for name in REPORT_FILES + CONDITION_FILES},
            "kind": report["kind"]}


# Part 5: the final record-only report (RESULTS.md behind the live-evidence barrier)

FINAL_FILES = ("RESULTS.md", "episodes.csv", "tasks.csv", "reliability.csv", "metrics.json", "comparisons.json",
               "pass_k.svg", "robustness.svg", "failure_taxonomy.svg", "utilization.svg", "determinism.csv")
DETERMINISM_COLUMNS = ("source", "batch_invariant", "temperature", "concurrency", "varies", "fixed", "groups", "outputs",
                       "exact_match", "mean_edit_distance", "semantic_disagreement", "null_reason")
TARGETS = {"model_ready_slot_occupancy_median": 0.95, "allocated_cpu_utilization_median": 0.85}


def _bars_svg(title: str, groups: Sequence[tuple[str, Sequence[tuple[str, float | None, str]]]], *, maximum: float | None = None,
              axis_note: str = "", empty: str = "not_run") -> str:
    """Horizontal bars, one panel per group (shared scale), a tooltip per bar, and explicit not_run text."""
    rows = sum(max(1, len(items)) for _, items in groups) or 1
    width, left, row_h = 720, 260, 24
    height = 64 + rows * row_h + len(groups) * 28
    values = [value for _, items in groups for _, value, _ in items if value is not None]
    top = maximum if maximum is not None else (max(values) if values else 1.0) or 1.0
    plot_w = width - left - 80
    body = [f'<text x="{left}" y="44" font-size="11" fill="var(--muted)">{_esc(axis_note)}</text>'] if axis_note else []
    y = 60
    for label, items in groups:
        body.append(f'<text x="16" y="{y + 14}" font-size="12" fill="var(--ink2)">{_esc(label)}</text>')
        y += 20
        if not items:
            body.append(f'<text x="{left}" y="{y + 14}" font-size="12" fill="var(--muted)">{_esc(empty)}</text>')
            y += row_h
            continue
        for name, value, tip in items:
            body.append(f'<text x="{left - 8}" y="{y + 15}" font-size="11" text-anchor="end" fill="var(--ink)">'
                        f'{_esc(name)}</text>')
            if value is None:
                body.append(f'<text x="{left + 6}" y="{y + 15}" font-size="11" fill="var(--muted)">{_esc(tip)}</text>')
            else:
                length = max(2.0, plot_w * min(value, top) / top)
                body.append(f'<rect x="{left}" y="{y + 4}" width="{length:.1f}" height="14" rx="3" fill="var(--s0)">'
                            f'<title>{_esc(tip)}</title></rect>')
                body.append(f'<text x="{left + length + 6:.1f}" y="{y + 15}" font-size="11" fill="var(--ink)">'
                            f'{value:.3g}</text>')
            y += row_h
        y += 8
    return _svg(width, height, title, body)


def robustness_svg(report: Mapping[str, Any]) -> str:
    groups = []
    for label, run in report["runs"].items():
        items = []
        for row in (run.get("conditions") or {}).get("robustness") or []:
            clean, perturbed = row.get("clean") or {}, row.get("perturbed") or {}
            tip = (f"{row['mode']} {row['metric']}: {_fmt(row['value'])} ({row['status']}); clean "
                   f"{clean.get('successes')}/{clean.get('total')}, condition {perturbed.get('successes')}/{perturbed.get('total')}"
                   if row.get("value") is not None else f"{row['status']}: {row.get('null_reason')}")
            items.append((f"{row['mode']} {row['metric']}", row.get("value"), tip))
        groups.append((f"run {label}", items))
    return _bars_svg("Robustness ratios per mode (condition / clean success; denominators in tooltips)", groups,
                     axis_note="ratio of condition to clean success rate; null cells are not_run, never zero")


def failure_taxonomy_svg(triage_rows: Sequence[Mapping[str, Any]], public: Mapping[str, Mapping[str, Any]]) -> str:
    counts: dict[str, dict[str, int]] = {}
    for row in triage_rows:
        key = row.get("label") or "unlabeled"
        if row.get("sublabel"):
            key = f"{key}:{row['sublabel']}"
        counts.setdefault(f"own {row.get('run')}", {})[key] = counts.setdefault(f"own {row.get('run')}", {}).get(key, 0) + 1
    for label, summary in public.items():
        for cohort, statuses in (summary.get("cohorts") or {}).items():
            counts[f"{label} {cohort}"] = dict(statuses)
    groups = [(name, [(key, float(value), f"{name} {key}: {value}") for key, value in sorted(values.items())])
              for name, values in sorted(counts.items())]
    return _bars_svg("Failure taxonomy (raw counts per label; harness and infrastructure kept apart)", groups,
                     axis_note="raw counts from triage records and public unit records")


def utilization_svg(summaries: Mapping[str, Mapping[str, Any]]) -> str:
    groups = []
    for label, summary in summaries.items():
        utilization = summary.get("utilization") or {}
        items = []
        for key, target in (("gpu_slot_occupancy_median", TARGETS["model_ready_slot_occupancy_median"]),
                            ("cpu_ready_utilization_median", TARGETS["allocated_cpu_utilization_median"])):
            value = utilization.get(key)
            items.append((key.replace("_median", ""), float(value) if value is not None else None,
                          f"{key} {value} (tuning target {target}, never a claimed outcome)" if value is not None
                          else "not measured (no ready window)"))
        groups.append((label, items))
    return _bars_svg("Ready-window utilization per phase (95%/85% are tuning targets only)", groups, maximum=1.0,
                     axis_note="model-ready slot occupancy and allocated-CPU utilization during ready windows")


def _public_lines(public: Mapping[str, Mapping[str, Any]]) -> list[str]:
    lines = []
    if not public:
        return ["Not run: no public-benchmark record was handed in (public cells stay not_run)."]
    for label, summary in public.items():
        scope = summary.get("scope") or {}
        lines += [f"### `{label}`: {summary.get('benchmark')} ({summary.get('status')}, {summary.get('evidence_class')})", "",
                  f"- Scope: {scope.get('kind')} (official: {scope.get('official')}); selected {scope.get('selected')} of "
                  f"{scope.get('eligible_population')} eligible ({scope.get('population')} in the population); seed "
                  f"{scope.get('seed')}; rule: {scope.get('rule')}.",
                  f"- {summary.get('interpretation')}.",
                  f"- Cohorts (raw item counts): {summary.get('cohorts')}; agent denominator "
                  f"{summary.get('agent_denominator')} with {summary.get('raw_passed')} passed.",
                  f"- Listed (never in the agent denominator): " + ", ".join(
                      f"{name} {len(items)}" for name, items in (summary.get("listed") or {}).items()) + ".",
                  f"- Model calls by purpose: {summary.get('model_calls_by_purpose')}; replay ok "
                  f"{(summary.get('replay') or {}).get('ok')}.", ""]
    return lines


def _determinism_lines(determinism: Mapping[str, Any] | None) -> list[str]:
    if not determinism:
        return ["Not run: no determinism record (the vLLM probe or fit did not pass, or the cell was not run)."]
    support = determinism.get("support") or {}
    capability = determinism.get("capability") or {}
    lines = [f"- Support: {support.get('status')} ({support.get('reason')}); documented minimum "
             f"{capability.get('documented_minimum')}, pinned source {capability.get('source_minimum')} (conflict "
             f"{capability.get('conflict')}).", f"- Identity: {determinism.get('identity')} (never merged with Q4_K_M rows).",
             f"- Table status: {determinism.get('status')}; records {determinism.get('records')}, errors "
             f"{determinism.get('errors')}."]
    for item in determinism.get("listed") or []:
        lines.append(f"- {item.get('cell')}: {item.get('status')}")
    for row in determinism.get("rows") or []:
        lines.append(f"- {row['source']} (invariance {row['batch_invariant']}, temperature {row['temperature']}"
                     + (f", concurrency {row['concurrency']}" if row.get("concurrency") is not None else "")
                     + f"): exact match {_fmt(row.get('exact_match'))}, edit distance {_fmt(row.get('mean_edit_distance'))}, "
                     f"semantic disagreement {_fmt(row.get('semantic_disagreement'))} over {row.get('groups')} groups")
    return lines


def render_results(report: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], *, coverage: Mapping[str, Any],
                   pins: Mapping[str, Any], public: Mapping[str, Mapping[str, Any]],
                   determinism: Mapping[str, Any] | None, summaries: Mapping[str, Mapping[str, Any]], gpu: str) -> str:
    """RESULTS.md: the ten sections, every number read from the retained records handed in."""
    body = render_markdown(report, rows).split("\n", 1)[1]
    lines = [f"# Plumbline results ({gpu}, from retained live records)", "",
             "Every number below is read from retained records; external figures and targets are never results. "
             "Wide intervals stay visible. The task is the unit of inference.", "",
             "## 1. Scope and architecture", "",
             "Toolsmith is the model boundary; Steadyhand and Waypoint run the agents; Bulkhead owns policy and sandbox "
             "evidence; Tidemark owns context and resource scheduling; Plumbline owns the suite, conditions, grading, "
             "statistics, triage, public adapters, and this report. Own Plumbline-core is the main signal; public subsets "
             "never become an overall score.", "",
             "## 2. Coverage, pins, and every not-run cell", "",
             "| phase | status | reason |", "|---|---|---|"]
    lines += [f"| {name} | {item.get('status')} | {item.get('reason') or ''} |" for name, item in coverage.items()]
    lines += ["", f"Pins: {pins}", ""]
    for item in report.get("untested") or []:
        lines.append(f"- untested {item['cell']}: {item['status']} ({item['reason']})")
    lines += ["", "## 3-6. Own suite: pass@1, pass^k, robustness, reliability, safety, failures", "", body, "",
              "## 7. Public benchmarks (requested-scope subsets, local agent/user/judges)", ""]
    lines += _public_lines(public)
    lines += ["", "## 8. Determinism (vLLM AWQ, separate profile)", ""] + _determinism_lines(determinism)
    lines += ["", "## 9. Cost, throughput, and resources (whole-phase wall time; no price assumed)", ""]
    for label, summary in summaries.items():
        throughput = summary.get("throughput") or {}
        lines.append(f"- {label}: raw correct {throughput.get('raw_correct')}, whole-phase wall "
                     f"{throughput.get('whole_phase_wall_s')} s, policy {summary.get('policy')}, utilization targets "
                     f"{(summary.get('utilization_targets') or {}).get('targets')}")
    lines += ["", "## 10. Limitations and handoff", "",
              "- Public results are requested-scope subsets through a native-chat adapter, never official full-frame scores.",
              "- Cache-pinned and work-conserving runs are separate cohorts; AWQ/vLLM evidence is a separate profile.",
              "- Day 7-10 interfaces: retained records, triage, the regression gate (`plumbline compare`), and this report's "
              "CSV/JSON files.", ""]
    return "\n".join(lines) + "\n"


def write_final_report(out_dir: str | Path, suite: Any, *, own_runs: Mapping[str, str | Path], gpu_dir: str | Path,
                       gpu: str, pins: Mapping[str, Any], public: Mapping[str, Mapping[str, Any]] | None = None,
                       determinism: Mapping[str, Any] | None = None,
                       summaries: Mapping[str, Mapping[str, Any]] | None = None, comparisons: Sequence[Mapping[str, Any]] = (),
                       bootstrap_iterations: int = 2000, submit: Callable[..., Any] | None = None) -> dict[str, Any]:
    """The final report set (``FINAL_FILES``) from retained records only; refuses without fitted capacity, parity, and a
    complete live scored phase (``final_live_evidence``)."""
    from toolsmith.evaluation.runner import atomic_write_json

    from .live import final_live_evidence, full_coverage

    evidence = final_live_evidence(gpu_dir)
    if not evidence["live"]:
        raise NoLiveEvidence(f"no RESULTS.md without fitted capacity, parity, and a live scored phase ({evidence})")
    report, rows = build_report(own_runs, suite, summaries=summaries, comparisons=comparisons,
                                bootstrap_iterations=bootstrap_iterations, submit=submit, require_live=True)
    public = dict(public or {})
    report["untested"] = [item for item in report["untested"] if not item["cell"].startswith("public/")] + [
        {"run": None, "cell": f"public/{name}", "status": "not_run", "reason": "no retained public record"}
        for name in PUBLIC_CELLS if not any(item.get("benchmark") == name for item in public.values())]
    report["public"] = public
    report["determinism"] = dict(determinism) if determinism else {"status": "not_run"}
    coverage = full_coverage(gpu_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        row["violations_count"] = len(row.get("violations") or [])
        row["max_severity"] = _max_severity(row)
    atomic_write_json(out / "metrics.json", json.loads(json.dumps({**report, "coverage": coverage, "live": evidence},
                                                                  default=str)))
    _write_csv(out / "episodes.csv", EPISODE_COLUMNS, [{**row, "violations": row["violations_count"]} for row in rows])
    columns, tasks = _task_rows(report)
    _write_csv(out / "tasks.csv", columns, tasks)
    _write_csv(out / "reliability.csv", ("run", "cohort", "metric", "value", "denominator", "null_reason"),
               _reliability_rows(report))
    atomic_write_json(out / "comparisons.json", {"comparisons": json.loads(json.dumps(report["comparisons"], default=str))})
    (out / "pass_k.svg").write_text(pass_k_svg(report), encoding="utf-8")
    (out / "robustness.svg").write_text(robustness_svg(report), encoding="utf-8")
    triage_rows = []
    for label, root in own_runs.items():
        path = Path(root) / "triage" / "summary.json"
        if path.is_file():
            triage_rows += [{"run": label, **row} for row in json.loads(path.read_text(encoding="utf-8")).get("rows", [])]
    (out / "failure_taxonomy.svg").write_text(failure_taxonomy_svg(triage_rows, public), encoding="utf-8")
    (out / "utilization.svg").write_text(utilization_svg(dict(summaries or {})), encoding="utf-8")
    _write_csv(out / "determinism.csv", DETERMINISM_COLUMNS, list((determinism or {}).get("rows") or []))
    (out / "RESULTS.md").write_text(render_results(report, rows, coverage=coverage, pins=pins, public=public,
                                                   determinism=determinism, summaries=dict(summaries or {}), gpu=gpu),
                                    encoding="utf-8")
    return {"report": report, "paths": {name: out / name for name in FINAL_FILES}, "live": evidence}


__all__ = [
    "DETERMINISM_COLUMNS",
    "FINAL_FILES",
    "failure_taxonomy_svg",
    "render_results",
    "robustness_svg",
    "utilization_svg",
    "write_final_report",
    "CONDITION_FILES",
    "NoLiveEvidence",
    "REPORT_FILES",
    "REPORT_VERSION",
    "build_report",
    "pass_k_svg",
    "render_markdown",
    "resources_svg",
    "write_report",
]
