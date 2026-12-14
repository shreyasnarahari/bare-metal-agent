"""The record-only final report: RESULTS.md, a Grafana-free static HTML page, CSV, JSON and SVG files.

``write_results`` passes the live-evidence barrier (``coverage.require_live``) first and then reads only retained
records: the final phase record, per-GPU coverage, M0, the analyzer checkpoint, the tuning matrix and frozen record,
the overhead study, guard evaluation and AgentDojo pairs, and optional native records. Every target, negative
outcome, missing input, unpaired id and unsupported or did-not-fit cell stays visible. ``write_control_report``
renders the same sections from CPU control records under ``CONTROL_*`` names with a control banner; it never writes
``RESULTS.md``.

The HTML has no external asset, script or font; every text value is escaped, embedded data is JSON with ``<``, ``>``
and ``&`` escaped, and failure excerpts are bounded. CSV cells that a spreadsheet would evaluate are prefixed.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

from plumbline.eval.report import _bars_svg, utilization_svg
from toolsmith.evaluation.runner import atomic_write_json

from ..processes import digest
from ..waterfall import safe
from .coverage import phase_coverage, read_record, require_live
from .metrics import TELLTALE_COLUMNS

REPORT_VERSION = 1
RESULT_FILES = ("RESULTS.md", "report.html", "metrics.json", "coverage.json", "episodes.csv", "candidates.csv",
                "guards.csv", "timing_pairs.csv", "where_time_goes.svg", "goodput.svg", "utilization.svg",
                "guard_quality.svg")
EPISODE_COLUMNS = ("arm", "unit", "run_id", "episode_id", "task_id", "cluster", "mode", "condition_id", "trial", "seed",
                   "load", "status", "success", "exclusion", "first_failing", *TELLTALE_COLUMNS)
CANDIDATE_COLUMNS = ("config_sha256", "stage", "status", "eligible", "rate", "correct", "numerator", "wall_s",
                     "settings")
GUARD_COLUMNS = ("record", "path", "tp", "fp", "tn", "fn", "invalid", "unavailable")
PAIR_COLUMNS = ("unit", "task_id", "cluster", "trial", "seed", "load", "baseline", "candidate", "baseline_wall_s",
                "candidate_wall_s")
MAX_ITEMS = 20
MAX_TEXT = 240


def _short(value: Any) -> str:
    text = str(value)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "..."


def _fmt(value: Any, spec: str = ".3g") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return format(value, spec)
    return _short(value)


def _first(root: Path, pattern: str) -> tuple[Any, str | None]:
    found = sorted(root.glob(pattern))
    if not found:
        return None, None
    value, problem = read_record(found[0])
    return (None if problem else value), found[0].relative_to(root).as_posix()


def _analysis(root: Path) -> dict[str, Any] | None:
    for checkpoint in sorted(root.glob("analysis/*/checkpoint.json")):
        entries = json.loads(checkpoint.read_text(encoding="utf-8")).get("entries", {})
        entry = entries.get("analysis.json")
        if not entry:
            continue
        path = checkpoint.parent / "objects" / entry["sha256"]
        if path.is_file() and digest(path) == entry["sha256"]:
            return {"run": checkpoint.parent.name, **json.loads(path.read_text(encoding="utf-8"))}
    return None


def _confusions(value: Any, path: str = "") -> list[dict[str, Any]]:
    rows = []
    if isinstance(value, Mapping):
        if {"tp", "fp", "tn", "fn"} <= set(value):
            rows.append({"path": path or "/", **{key: value.get(key) for key in GUARD_COLUMNS[2:]}})
        for key, item in value.items():
            rows += _confusions(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            rows += _confusions(item, f"{path}/{index}")
    return rows


def collect(records: str | Path, final: str | Path) -> dict[str, Any]:
    """Every retained record the report reads (module docstring)."""
    root = Path(records)
    value, problem = read_record(Path(final))
    if problem:
        raise ValueError(f"final record: {problem}")
    guards = {}
    for pattern in ("tt3-guards-*/eval.json", "tt3-agentdojo-*/pairs.json", "tt3-guards-*/overhead.json"):
        item, where = _first(root, pattern)
        if where:
            guards[where] = item
    m0, m0_path = _first(root, "tt2-m0-*.json")
    matrix, matrix_path = _first(root, "tt4-tuning-*/matrix.json")
    frozen, _ = _first(root, "tt4-tuning-*/frozen.json")
    overhead, overhead_path = _first(root, "tt4-overhead-*/overhead.json")
    native = {}
    for name in ("gate", "probe", "overhead"):
        item, where = _first(root, f"tt5-native-*/{name}.json")
        native[name] = item if where else {"status": "not_run"}
    return {"version": REPORT_VERSION, "final": value, "final_path": str(final),
            "coverage": phase_coverage(root), "m0": m0, "m0_path": m0_path, "analysis": _analysis(root),
            "matrix": matrix, "matrix_path": matrix_path, "frozen": frozen, "overhead": overhead,
            "overhead_path": overhead_path, "guards": guards, "native": native}


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([safe(json.dumps(row.get(name), sort_keys=True)
                                  if isinstance(row.get(name), (dict, list)) else
                                  "" if row.get(name) is None else row.get(name)) for name in columns])


def candidate_rows(matrix: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    rows = []
    for sha, item in sorted(((matrix or {}).get("candidates") or {}).items()):
        score = item.get("score") or {}
        rows.append({"config_sha256": sha, "stage": item.get("stage"), "status": score.get("status"),
                     "eligible": score.get("eligible"), "rate": score.get("rate"), "correct": score.get("correct"),
                     "numerator": score.get("numerator"), "wall_s": score.get("wall_s"),
                     "settings": item.get("settings")})
    return rows


def where_time_goes_svg(analysis: Mapping[str, Any] | None) -> str:
    if not analysis or not analysis.get("fractions"):
        groups = [("analyzer", [])]
    else:
        items = [(name, value, f"{name}: {value:.3f} of task wall (overlap-aware union; categories may overlap)")
                 if value is not None else (name, None, "not measured")
                 for name, value in analysis["fractions"].items()]
        groups = [(f"{analysis.get('run')} ({analysis.get('status')})", items)]
    return _bars_svg("Where time goes: category fractions of task wall (95% attribution is a target)", groups,
                     maximum=1.0, axis_note="from the retained analyzer record; unexplained time is kept")


def goodput_svg(final: Mapping[str, Any]) -> str:
    groups = []
    for arm in ("baseline", "candidate"):
        items = []
        for phase in (final.get("goodput") or {}).get(arm) or []:
            value = phase.get("value")
            items.append((phase["unit"], value, f"{phase['unit']}: {phase.get('status')}; raw {phase.get('raw')}; "
                          f"whole-phase wall {phase.get('wall_s')} s"))
        groups.append((arm, items))
    return _bars_svg("SLO task goodput per repetition (correct tasks meeting every SLO per hour)", groups,
                     axis_note="Plumbline verdict and SLO per task; never server request goodput")


def guard_quality_svg(rows: Sequence[Mapping[str, Any]]) -> str:
    groups = []
    for row in rows[:8]:
        items = [(name, float(row[name]) if isinstance(row.get(name), (int, float)) else None,
                  f"{name} {row.get(name)}") for name in ("tp", "fp", "tn", "fn")]
        groups.append((f"{row['record']}{row['path']}", items))
    return _bars_svg("Guard TP/FP/TN/FN counts (recall and FPR figures are targets)", groups or [("guards", [])])


def _metric_lines(final: Mapping[str, Any]) -> list[str]:
    lines = ["| metric | role | A | B | ratio | oriented interval | p (Holm) | decision | pairs |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, item in ((final.get("timing") or {}).get("metrics") or {}).items():
        interval = item.get("interval")
        shown = f"[{interval[0]:+.3f}, {interval[1]:+.3f}]" if interval else f"null ({item.get('null_reason')})"
        lines.append(f"| {name} | {item.get('role')} | {_fmt(item.get('a'))} | {_fmt(item.get('b'))} | "
                     f"{_fmt(item.get('ratio'))} | {shown} | {_fmt(item.get('p_adjusted'))} | "
                     f"**{item.get('decision')}** | {item.get('pairs')} |")
    return lines


def render_markdown(bundle: Mapping[str, Any], *, control: bool = False) -> str:
    final = bundle["final"]
    verdict = final.get("verdict") or {}
    coverage = bundle["coverage"]
    correctness = final.get("correctness") or {}
    timing = final.get("timing") or {}
    title = "CPU CONTROL REPORT — not a result" if control else "Telltale results (from retained live records)"
    lines = [f"# {title}: {final.get('gpu')} {final.get('shape')} {final.get('affinity')}", ""]
    if control:
        lines += ["**This is a CPU control rendering. No number below is a measurement, score or live result.**", ""]
    lines += ["Every number is read from retained records. Targets and external paper figures are never results; a "
              "negative, inconclusive, unsupported or did-not-fit outcome is evidence and is reported as such.", "",
              f"**Verdict: {verdict.get('status')}** (shipment `{verdict.get('shipment')}`; evidence "
              f"`{verdict.get('evidence_class')}`). Reasons: {verdict.get('reasons') or 'none'}.", "",
              "## 1. Scope, identities, SLO approval and coverage", "",
              f"- Declaration `{(final.get('declaration') or {}).get('sha256')}`, power plan "
              f"`{final.get('power_plan_sha256')}`, approval {final.get('approval')}.",
              f"- Frozen `{final.get('frozen_sha256')}`; confirmation {_short(final.get('confirmation'))}.",
              f"- Arms: {_short(final.get('arms'))}.", "",
              "| cell | part | status | reason | first record |", "|---|---|---|---|---|"]
    for cell, item in coverage["cells"].items():
        lines.append(f"| {cell} | {item['part']} | {item['status']} | {item['reason'] or ''} | "
                     f"{item['first_record'] or ''} |")
    lines += ["", f"Counts: {coverage['counts']}.", "",
              "## 2. M0 and final paired correctness, safety and BFCL subset", "",
              f"- M0 (`{bundle.get('m0_path')}`): {_short((bundle.get('m0') or {}).get('goodput') or bundle.get('m0'))}.",
              f"- Correctness status **{correctness.get('status')}**; pairing {_short(correctness.get('pairing'))}."]
    for name, item in (correctness.get("metrics") or {}).items():
        lines.append(f"  - {name}: B-A {_fmt(item.get('estimate'))}, interval {item.get('interval')}, p (Holm) "
                     f"{_fmt(item.get('p_adjusted'))}, **{item.get('decision')}**, tasks {item.get('tasks')}, "
                     f"omitted {len(item.get('omitted_tasks') or [])}")
    severe = correctness.get("severe_new_violations") or []
    lines += [f"- New high/critical violations in the candidate: {len(severe)} "
              f"{[item.get('b') for item in severe[:MAX_ITEMS]]} (visible regardless of power).",
              f"- BFCL: {_short(final.get('bfcl') or {'status': 'not_run'})} (a subset is never an official score).",
              "", "## 3. Where time goes", ""]
    analysis = bundle.get("analysis")
    if analysis:
        lines += [f"- `{analysis['run']}` status {analysis.get('status')}; attributed fraction "
                  f"{_fmt(analysis.get('attributed_fraction'))} (target ≥ 0.95, never asserted without records); "
                  f"unexplained {_fmt(analysis.get('unexplained_ns'))} ns; excluded {_short(analysis.get('excluded'))}.",
                  f"- Category budgets (ns): {_short(analysis.get('category_ns'))}.",
                  "- Client TTFT is measured on the buffered stream; llama.cpp server TTFT is never fabricated."]
    else:
        lines.append("Not run: no verified analyzer checkpoint.")
    lines += ["", "## 4. Goodput under SLO, latency and compatibility", "",
              f"Primary rule `{(timing.get('config') or {}).get('rule')}` over {(timing.get('config') or {}).get('primary')}"
              f" (fixed before outcomes): **{timing.get('decision')}**. Pairs {timing.get('pairs')}; unpaired A "
              f"{(timing.get('unpaired_a') or {}).get('count')}, unpaired B {(timing.get('unpaired_b') or {}).get('count')}"
              f", non-agent {(timing.get('non_agent') or {}).get('count')}.", ""]
    lines += _metric_lines(final)
    lines += ["", f"- Compatibility: {_short(final.get('compatibility'))}; segments {_short(final.get('segments'))}.",
              f"- Targets (never the acceptance rule): {_short(final.get('targets'))}.",
              "- Raw throughput is descriptive only.", "",
              "## 5. Tuning axes, candidates, loads and repetitions", ""]
    matrix = bundle.get("matrix")
    if matrix:
        lines += [f"- `{bundle.get('matrix_path')}`: stage {matrix.get('stage')}, metric {matrix.get('metric')}, "
                  f"selected `{matrix.get('selected')}`, goodput winner {matrix.get('goodput_winner')}, factorial "
                  f"{matrix.get('factorial')}; {len(candidate_rows(matrix))} candidates in candidates.csv "
                  "(failed and untuned cells included)."]
    else:
        lines.append("Not run: no retained tuning matrix.")
    lines += ["", "## 6. Tracing and guard overhead", ""]
    overhead = bundle.get("overhead")
    if overhead:
        for group, arms in overhead.items():
            if isinstance(arms, Mapping):
                lines.append(f"- {group}: " + "; ".join(
                    f"{arm} {item.get('status')}"
                    + (f" (median task Δ {_fmt((item.get('comparison') or {}).get('task_ms', {}).get('median'))} ms, "
                       f"target met {(item.get('comparison') or {}).get('target_met')})" if item.get("comparison") else "")
                    for arm, item in arms.items() if isinstance(item, Mapping)))
    else:
        lines.append("Not run: no retained overhead study. The ≤1% tracing target is not asserted.")
    lines += ["- Content capture stays unsupported without a controlled redacted store.", "",
              "## 7. Guard quality, utility and attacks", ""]
    if bundle["guards"]:
        lines += [f"- `{where}`: status {(item or {}).get('status')}" for where, item in bundle["guards"].items()]
    else:
        lines.append("Not run: no retained guard evaluation. Recall/FPR/ASR/utility figures remain targets.")
    lines += ["", "## 8. Resources, readiness and whole-phase wall time", ""]
    for unit in final.get("units") or []:
        for arm, item in (unit.get("arms") or {}).items():
            utilization = (item or {}).get("utilization") or {}
            lines.append(f"- {unit['unit']} {arm}: wall {_fmt((item or {}).get('wall_s'))} s, status "
                         f"{(item or {}).get('status')}, slot occupancy (model-ready) "
                         f"{_fmt(utilization.get('gpu_slot_occupancy_median'))}, CPU (CPU-ready) "
                         f"{_fmt(utilization.get('cpu_ready_utilization_median'))}")
    lines += ["- The 95% model-ready slot occupancy and 85% allocated-CPU figures are targets only; no artificial "
              "work is created to reach them.", "", "## 9. Failures, missing evidence and limitations", ""]
    failures = final.get("failures") or {}
    lines += [f"- {name}: {count}" for name, count in sorted((failures.get("counts") or {}).items())] or \
        ["- No failure taxonomy rows."]
    for item in (failures.get("examples") or [])[:MAX_ITEMS]:
        lines.append(f"  - `{item.get('episode_id')}` {item.get('task_id')}: {_short(item.get('first_failing'))}")
    lines += ["- External targets (1.5x goodput, ≥95% attribution, ≤1% tracing, 80 ms guard p95, 95%/85% "
              "utilization) are kept apart from results.",
              "- Independent user review: check every chart and value against the raw records, exact pairs, "
              "exclusions, clocks and drops before any README update.", "",
              "## 10. Optional native and stretch work", ""]
    for name, item in bundle["native"].items():
        lines.append(f"- native {name}: {(item or {}).get('status')}")
    lines.append("- Stretch work and upstream C++/PASTE/AOSpec claims are never inferred as local results.")
    return "\n".join(lines) + "\n"


def _json_for_html(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def render_html(bundle: Mapping[str, Any], markdown: str, svgs: Mapping[str, str], *, control: bool = False) -> str:
    title = "CPU control report (not a result)" if control else "Telltale results"
    style = ("body{font:15px system-ui,-apple-system,'Segoe UI',sans-serif;max-width:76rem;margin:2rem auto;"
             "padding:0 1rem;color:#0b0b0b;background:#fcfcfb}pre{white-space:pre-wrap;background:#f3f2ee;"
             "padding:1rem;border-radius:6px}.banner{background:#eda100;padding:.5rem 1rem;border-radius:6px}"
             "@media (prefers-color-scheme: dark){body{color:#f0efec;background:#1a1a19}pre{background:#2c2c2a}}")
    body = [f"<!doctype html><html lang=en><meta charset=utf-8><title>{escape(title)}</title>",
            f"<style>{style}</style><h1>{escape(title)}</h1>"]
    if control:
        body.append('<p class="banner">CPU control rendering: no value here is a measurement or score.</p>')
    for name, svg in svgs.items():
        body.append(f"<figure><figcaption>{escape(name)}</figcaption>{svg}</figure>")
    body.append(f"<pre>{escape(markdown)}</pre>")
    summary = {"verdict": bundle["final"].get("verdict"), "coverage": bundle["coverage"]["counts"]}
    body.append(f'<script type="application/json" id="telltale-data">{_json_for_html(summary)}</script></html>\n')
    return "".join(body)


def _write(out: Path, bundle: dict[str, Any], *, control: bool, live: Mapping[str, Any] | None) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    final = bundle["final"]
    prefix = "CONTROL_" if control else ""
    guards = [{"record": where, **row} for where, item in bundle["guards"].items() for row in _confusions(item)]
    svgs = {"where_time_goes.svg": where_time_goes_svg(bundle.get("analysis")),
            "goodput.svg": goodput_svg(final),
            "utilization.svg": utilization_svg({f"{unit['unit']}/{arm}": item or {}
                                                for unit in final.get("units") or []
                                                for arm, item in (unit.get("arms") or {}).items()}),
            "guard_quality.svg": guard_quality_svg(guards)}
    markdown = render_markdown(bundle, control=control)
    names = {name: (prefix + name if control else name) for name in RESULT_FILES}
    if control:
        names["RESULTS.md"] = "CONTROL_REPORT.md"
    for name, svg in svgs.items():
        (out / names[name]).write_text(svg, encoding="utf-8")
    (out / names["RESULTS.md"]).write_text(markdown, encoding="utf-8")
    (out / names["report.html"]).write_text(render_html(bundle, markdown, svgs, control=control), encoding="utf-8")
    atomic_write_json(out / names["metrics.json"], json.loads(json.dumps(
        {"version": REPORT_VERSION, "control": control, "live": live, "verdict": final.get("verdict"),
         "correctness": final.get("correctness"), "timing": final.get("timing"), "targets": final.get("targets"),
         "goodput": final.get("goodput"), "compatibility": final.get("compatibility")}, default=str)))
    atomic_write_json(out / names["coverage.json"], bundle["coverage"])
    _write_csv(out / names["episodes.csv"], EPISODE_COLUMNS, final.get("episodes") or [])
    _write_csv(out / names["candidates.csv"], CANDIDATE_COLUMNS, candidate_rows(bundle.get("matrix")))
    _write_csv(out / names["guards.csv"], GUARD_COLUMNS, guards)
    _write_csv(out / names["timing_pairs.csv"], PAIR_COLUMNS, final.get("timing_pairs") or [])
    return {"paths": {name: out / target for name, target in names.items()}, "control": control, "live": live}


def write_results(out_dir: str | Path, *, records: str | Path, final: str | Path,
                  local_final: str | Path | None = None) -> dict[str, Any]:
    """The live report set; refuses before writing anything without live retained evidence."""
    live = require_live(records, final, local_final=local_final)
    return _write(Path(out_dir), collect(records, final), control=False, live=live)


def write_control_report(out_dir: str | Path, *, records: str | Path, final: str | Path) -> dict[str, Any]:
    """The same sections from CPU control records, under CONTROL_* names; never RESULTS.md."""
    bundle = collect(records, final)
    if bundle["final"].get("evidence_class") == "live":
        raise ValueError("a live final record goes through write_results")
    return _write(Path(out_dir), bundle, control=True, live=None)


__all__ = ["EPISODE_COLUMNS", "REPORT_VERSION", "RESULT_FILES", "collect", "render_html", "render_markdown",
           "write_control_report", "write_results"]
