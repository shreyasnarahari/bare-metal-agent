"""Record-only Switchboard reports: ``RESULTS.md``, CSV/JSON tables, and SVG charts from retained live records.

``write_final_report`` reads retained records only (committed, replay-verified
episode records, the matrix/ledger/budget summaries, MAST judgments and
agreement, MARBLE unit summaries, the router evaluation, and the optional
heterogeneous record). Nothing is executed and no number is typed in. It writes::

    RESULTS.md                 the ten required sections
    episodes.csv               one row per committed episode with run, outcome, usage, and journal link
    tasks.csv                  per run, topology, and task: c_t / n_t and every pass^k
    topology.csv               per run and topology: success, interval, cost, overhead, redundancy, amplification
    metrics.json               every summary handed in, the coverage, and the live barrier
    comparisons.json           paired topology comparisons with Holm-adjusted p and unpaired ids
    mast.csv                   per topology: valid judgments and MAST category/mode counts
    router.json                the frozen router and its held-out evaluation
    success_by_topology.svg    success per topology, one panel per family, raw denominators
    tokens_vs_success.svg      mean tokens against success, one labelled point per topology
    mast_failure_mix.svg       MAST category shares per topology over valid judgments
    utilization.svg            ready-window slot occupancy and CPU utilization per phase

**Barrier.** It refuses (``NoLiveEvidence``) and writes nothing without fitted
capacity, a passed tokenizer-parity record, and a complete scored live matrix
(``switchboard.eval.live.final_live_evidence``), or when any handed-in matrix is
not live. ``write_control_report`` produces a separately named CPU control
report and never writes ``RESULTS.md``. External figures (Anthropic, Google,
MAST, OneFlow, MARBLE, Colab prices) and the 95%/85% utilization targets are
never results. Pinned and work-conserving cohorts, public subsets, and the
optional heterogeneous profile stay in separate sections.

**Charts** follow the shared Plumbline chart style (light and dark slots, one
axis, thin marks, a tooltip on every mark). Topologies keep fixed categorical
slots in ``TOPOLOGIES`` order in every chart; every bar carries a visible direct
label (three light-mode slots are below 3:1 contrast) and the CSVs are the table
view. The scatter uses one ink with a name label on every point, because five
hues cannot be separated as an all-pairs set.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any

from plumbline.eval.report import _esc, _svg, utilization_svg

from ..types import TOPOLOGIES
from .failures import failure_tables
from .matrix import FAMILIES

REPORT_VERSION = 1
REPORT_FILES = ("RESULTS.md", "episodes.csv", "tasks.csv", "topology.csv", "metrics.json", "comparisons.json", "mast.csv",
                "router.json", "success_by_topology.svg", "tokens_vs_success.svg", "mast_failure_mix.svg",
                "utilization.svg")
CONTROL_FILES = ("control-report.md", "control-metrics.json")
EPISODE_COLUMNS = ("run", "episode_id", "task_id", "topology", "family", "cluster", "trial", "seed", "outcome", "success",
                   "exclusion", "tokens_total", "charged_tokens", "calls_total", "tool_calls", "wall_s", "replay_ok",
                   "evidence_class", "journal")
TOPOLOGY_COLUMNS = ("run", "topology", "successes", "counted", "excluded", "rate", "wilson_low", "wilson_high",
                    "diff_vs_sas", "diff_low", "diff_high", "tokens_total", "calls_total", "wall_s", "efficiency",
                    "overhead_pct", "redundancy_rate", "amplification_rate", "amplification_ratio_to_sas")
TARGETS = {"model_ready_slot_occupancy_median": 0.95, "allocated_cpu_utilization_median": 0.85}
EXTERNAL_FIGURES = ("Anthropic and Google multi-agent figures", "MAST paper agreement and failure percentages",
                    "OneFlow results", "MARBLE leaderboard scores", "Colab rates and the 15-25 L4-hour estimate")


class NoLiveEvidence(RuntimeError):
    """A live report was requested without retained live records; nothing was written."""


def episode_rows(records: Sequence[Any], run: str) -> list[dict[str, Any]]:
    from .plumbline import generic_rows

    rows = generic_rows(records)
    for row, record in zip(rows, records):
        journal = next((name for name in sorted(record.links) if name.endswith("attempt.jsonl")), None)
        row.update(run=run, verifier=list(record.verifier), replay_ok=record.replay_ok,
                   journal=f"{run}/{record.episode_id}/{journal}" if journal else None)
    return rows


def _fmt(value: Any, spec: str = ".3f") -> str:
    if value is None:
        return "null"
    return format(value, spec) if isinstance(value, float) else str(value)


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in columns})


def task_rows(rows: Sequence[Mapping[str, Any]], *, declared_k: int) -> tuple[list[str], list[dict[str, Any]]]:
    from plumbline.stats import binomial_ratio

    groups: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["run"], row["topology"], row["task_id"])].append(row)
    ks = list(range(1, declared_k + 1))
    columns = ["run", "topology", "task_id", "family", "c", "n", "excluded", *[f"pass^{k}" for k in ks]]
    out = []
    for (run, topology, task), group in sorted(groups.items()):
        counted = [row for row in group if row["success"] is not None]
        c, n = sum(row["success"] is True for row in counted), len(counted)
        item = {"run": run, "topology": topology, "task_id": task, "family": group[0]["family"], "c": c, "n": n,
                "excluded": len(group) - n}
        for k in ks:
            value = binomial_ratio(c, n, k)
            item[f"pass^{k}"] = float(value) if value is not None else None
        out.append(item)
    return columns, out


def topology_rows(matrices: Mapping[str, Mapping[str, Any]], rows_by_run: Mapping[str, Sequence[Mapping[str, Any]]]
                  ) -> list[dict[str, Any]]:
    out = []
    for run, entry in matrices.items():
        estimates = (entry["summary"].get("estimates") or {}).get("topologies") or {}
        rows = rows_by_run[run]
        tables = failure_tables(rows)
        for topology in TOPOLOGIES:
            group = [row for row in rows if row["topology"] == topology]
            counted = [row for row in group if row["success"] is not None]
            item = estimates.get(topology) or {}
            wilson = ((item.get("metrics") or {}).get("wilson") or {}).get("interval") or [None, None]
            comparison = item.get("comparison") or {}
            interval = (comparison.get("interval") or {})
            costs = item.get("costs") or {}
            amp = tables["amplification"][topology]
            out.append({"run": run, "topology": topology, "successes": sum(row["success"] is True for row in counted),
                        "counted": len(counted), "excluded": len(group) - len(counted),
                        "rate": sum(row["success"] is True for row in counted) / len(counted) if counted else None,
                        "wilson_low": wilson[0], "wilson_high": wilson[1],
                        "diff_vs_sas": interval.get("estimate") if topology != "sas" else None,
                        "diff_low": (interval.get("interval") or [None, None])[0] if topology != "sas" else None,
                        "diff_high": (interval.get("interval") or [None, None])[1] if topology != "sas" else None,
                        "tokens_total": sum(row["tokens_total"] for row in group),
                        "calls_total": sum(row["calls_total"] for row in group),
                        "wall_s": round(sum(row["wall_s"] for row in group), 3), "efficiency": costs.get("efficiency"),
                        "overhead_pct": costs.get("overhead_pct") if topology != "sas" else None,
                        "redundancy_rate": tables["redundancy"][topology]["rate"], "amplification_rate": amp["rate"],
                        "amplification_ratio_to_sas": amp["ratio_to_sas"]})
    return out


def comparisons(matrices: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for run, entry in matrices.items():
        estimates = entry["summary"].get("estimates") or {}
        holm = estimates.get("holm") or {}
        for topology, item in (estimates.get("topologies") or {}).items():
            if topology == "sas":
                continue
            comparison = item.get("comparison") or {}
            out.append({"run": run, "baseline": "sas", "topology": topology,
                        "paired": len(comparison.get("paired_ids") or []), "interval": comparison.get("interval"),
                        "sign_flip": comparison.get("sign_flip"), "holm_p": holm.get(topology),
                        "unpaired": {key: comparison.get(key) for key in ("unpaired_a", "unpaired_b", "incompatible")
                                     if key in comparison},
                        "pair_construction": "suite, task, condition, trial, and seed equal; identical compatibility "
                                             "(frozen shape, tools, snapshot, cap, model, cache, client)"})
    return out


# Charts


def _slot(topology: str) -> int:
    return TOPOLOGIES.index(topology) if topology in TOPOLOGIES else 0


def success_svg(rows: Sequence[Mapping[str, Any]]) -> str:
    """One panel per family; one bar per topology (fixed slot), value and denominator labels, a tooltip per bar."""
    width, left, row_h, panel_gap = 720, 150, 22, 18
    plot_w = width - left - 120
    height = 64 + len(FAMILIES) * (len(TOPOLOGIES) * row_h + 28 + panel_gap) + 24
    body = [f'<text x="{left}" y="44" font-size="11" fill="var(--muted)">success rate over counted trials '
            '(excluded trials listed in tasks.csv; 0 to 1 on every panel)</text>']
    y = 60
    for family in FAMILIES:
        body.append(f'<text x="16" y="{y + 14}" font-size="12" fill="var(--ink2)">{_esc(family)}</text>')
        y += 24
        body.append(f'<line x1="{left}" x2="{left}" y1="{y}" y2="{y + len(TOPOLOGIES) * row_h}" stroke="var(--axis)" '
                    'stroke-width="1"/>')
        for topology in TOPOLOGIES:
            cell = [row for row in rows if row["topology"] == topology and row["family"] == family]
            counted = [row for row in cell if row["success"] is not None]
            successes = sum(row["success"] is True for row in counted)
            body.append(f'<text x="{left - 8}" y="{y + 15}" font-size="11" text-anchor="end" fill="var(--ink)">'
                        f'{_esc(topology)}</text>')
            if not counted:
                body.append(f'<text x="{left + 6}" y="{y + 15}" font-size="11" fill="var(--muted)">not_run: no counted '
                            'trial</text>')
            else:
                rate = successes / len(counted)
                length = max(2.0, plot_w * rate)
                tip = (f"{family} {topology}: {successes}/{len(counted)} counted trials succeeded; "
                       f"{len(cell) - len(counted)} excluded")
                body.append(f'<path d="M{left},{y + 4} h{length - 4:.1f} a4,4 0 0 1 4,4 v6 a4,4 0 0 1 -4,4 '
                            f'h{-(length - 4):.1f} z" fill="var(--s{_slot(topology)})"><title>{_esc(tip)}</title></path>')
                body.append(f'<text x="{left + length + 6:.1f}" y="{y + 15}" font-size="11" fill="var(--ink)">'
                            f'{rate:.2f} ({successes}/{len(counted)})</text>')
            y += row_h
        y += panel_gap
    legend_x = 16
    for topology in TOPOLOGIES:
        body.append(f'<rect x="{legend_x}" y="{height - 18}" width="10" height="10" rx="2" '
                    f'fill="var(--s{_slot(topology)})"/>')
        body.append(f'<text x="{legend_x + 14}" y="{height - 9}" font-size="11" fill="var(--ink)">{_esc(topology)}</text>')
        legend_x += 24 + 7 * len(topology)
    return _svg(width, height, "Success by topology and family (raw counted trials)", body)


def tokens_svg(rows: Sequence[Mapping[str, Any]]) -> str:
    """Mean tokens per counted trial (x) against success rate (y); one ink, a name label and tooltip on every point."""
    points = []
    for topology in TOPOLOGIES:
        counted = [row for row in rows if row["topology"] == topology and row["success"] is not None]
        if counted:
            points.append((topology, fmean(row["tokens_total"] for row in counted),
                           sum(row["success"] is True for row in counted) / len(counted), len(counted)))
    width, height, left, bottom, top = 720, 380, 64, 320, 48
    plot_w, plot_h = width - left - 140, bottom - top
    body = []
    if not points:
        body.append(f'<text x="{left}" y="{top + 40}" font-size="13" fill="var(--ink2)">not_run: no counted trial</text>')
        return _svg(width, height, "Tokens against success by topology", body)
    raw = max(point[1] for point in points) or 1.0
    magnitude = 10 ** (len(str(int(raw))) - 1)
    step = next(m * magnitude for m in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10) if m * magnitude * 4 >= raw)
    x_max = step * 4
    x = (lambda value: left + plot_w * value / x_max)
    y = (lambda value: bottom - plot_h * value)
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        body.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" stroke="var(--grid)" '
                    'stroke-width="1"/>')
        body.append(f'<text x="{left - 8}" y="{y(tick) + 4:.1f}" font-size="11" text-anchor="end" fill="var(--muted)">'
                    f'{tick:.2f}</text>')
    for index in range(5):
        value = step * index
        body.append(f'<text x="{x(value):.1f}" y="{bottom + 18}" font-size="11" text-anchor="middle" '
                    f'fill="var(--muted)">{value:,.0f}</text>')
    body.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{bottom}" y2="{bottom}" stroke="var(--axis)" stroke-width="1"/>')
    body.append(f'<text x="{left + plot_w / 2:.1f}" y="{bottom + 40}" font-size="11" text-anchor="middle" '
                'fill="var(--ink2)">mean tokens per counted trial (prompt + completion, broker usage)</text>')
    dots = [(x(tokens), y(rate)) for _, tokens, rate, _ in points]
    placed: list[tuple[float, float, float, float]] = []  # label boxes already drawn: x0, x1, y0, y1

    def clear(box: tuple[float, float, float, float], own: tuple[float, float]) -> bool:
        x0, x1, y0, y1 = box
        hits_dot = any((cx, cy) != own and x0 - 6 < cx < x1 + 6 and y0 - 6 < cy < y1 + 6 for cx, cy in dots)
        hits_label = any(x0 < b1 and x1 > b0 and y0 < c1 and y1 > c0 for b0, b1, c0, c1 in placed)
        return not hits_dot and not hits_label

    for topology, tokens, rate, n in sorted(points, key=lambda point: (point[1], point[0])):
        cx, cy = x(tokens), y(rate)
        body.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="var(--s0)" stroke="var(--surface)" '
                    f'stroke-width="2"><title>{_esc(topology)}: success {rate:.3f} over {n} counted trials; mean '
                    f'{tokens:,.0f} tokens</title></circle>')
        label_w = 7 * len(topology) + 2
        start = cx + 9
        baseline = cy + 4
        for offset in range(0, 15):  # step down until the label clears every dot and label; the point never moves
            baseline = cy + 4 + 14 * offset
            if clear((start, start + label_w, baseline - 10, baseline + 3), (cx, cy)):
                break
        placed.append((start, start + label_w, baseline - 10, baseline + 3))
        if baseline - (cy + 4) > 1:
            body.append(f'<line x1="{cx:.1f}" y1="{cy + 5:.1f}" x2="{start - 2:.1f}" y2="{baseline - 4:.1f}" '
                        'stroke="var(--muted)" stroke-width="1"/>')
        body.append(f'<text x="{start:.1f}" y="{baseline:.1f}" font-size="11" fill="var(--ink)">{_esc(topology)}</text>')
    return _svg(width, height, "Tokens against success by topology (equal caps)", body)


def mast_svg(mix: Mapping[str, Any]) -> str:
    """One panel per topology; FC1/FC2/FC3 share of valid judgments (fixed three slots), labels and denominators."""
    from .mast import CATEGORIES

    groups = [name for name in TOPOLOGIES if name in mix] + sorted(set(mix) - set(TOPOLOGIES))
    width, left, row_h = 720, 150, 20
    plot_w = width - left - 140
    height = 82 + max(1, len(groups)) * (len(CATEGORIES) * row_h + 34) + 20
    body = [f'<text x="{left}" y="44" font-size="11" fill="var(--muted)">share of valid judgments with at least one '
            'mode in the category;</text>',
            f'<text x="{left}" y="58" font-size="11" fill="var(--muted)">invalid judgments are listed in mast.csv, '
            'never counted as no</text>']
    y = 70
    if not groups:
        body.append(f'<text x="{left}" y="{y + 20}" font-size="13" fill="var(--ink2)">not_run: no MAST judgment</text>')
    for name in groups:
        bucket = mix[name]
        body.append(f'<text x="16" y="{y + 14}" font-size="12" fill="var(--ink2)">{_esc(name)} '
                    f'({bucket["valid"]} valid)</text>')
        y += 22
        for index, category in enumerate(CATEGORIES):
            count, total = bucket["categories"][category], bucket["valid"]
            body.append(f'<text x="{left - 8}" y="{y + 14}" font-size="11" text-anchor="end" fill="var(--ink)">'
                        f'{category}</text>')
            if not total:
                body.append(f'<text x="{left + 6}" y="{y + 14}" font-size="11" fill="var(--muted)">no valid judgment</text>')
            else:
                length = plot_w * count / total
                if count:
                    body.append(f'<rect x="{left}" y="{y + 3}" width="{max(4.0, length):.1f}" height="13" rx="3" '
                                f'fill="var(--s{index})"><title>{_esc(name)} {category}: {count}/{total} valid judgments'
                                '</title></rect>')
                body.append(f'<text x="{left + length + 6:.1f}" y="{y + 14}" font-size="11" fill="var(--ink)">'
                            f'{count}/{total}</text>')
            y += row_h
        y += 12
    return _svg(width, height, "MAST failure mix by topology (local judge, valid judgments only)", body)


# Markdown


def _matrix_lines(run: str, entry: Mapping[str, Any], topology: Sequence[Mapping[str, Any]]) -> list[str]:
    summary = entry["summary"]
    declaration = summary["declaration"]
    lines = [f"### Cohort `{run}` ({summary['policy']}, {summary['scope']}, {summary['status']})", "",
             f"- Declared {declaration['planned_units']} units: {len(declaration['task_ids'])} tasks x five topologies x "
             f"K={declaration['trials']}; committed {summary['committed']}; pending {len(summary['pending'])}.",
             f"- Excluded ids by reason: {json.dumps(summary['excluded'])}.", "",
             "| topology/family | successes | counted | excluded | rate | pass^k |", "|---|---|---|---|---|---|"]
    for key, cell in summary["families"].items():
        lines.append(f"| {key} | {cell['successes']} | {cell['counted']} | {cell['excluded']} | {_fmt(cell['rate'])} | "
                     f"{json.dumps(cell['pass_k'])} |")
    lines += ["", "| topology | rate | Wilson | paired diff vs sas [cluster bootstrap] | tokens | calls | overhead % | "
                  "redundancy | amplification (ratio to sas) |", "|---|---|---|---|---|---|---|---|---|"]
    for row in topology:
        if row["run"] != run:
            continue
        lines.append(f"| {row['topology']} | {_fmt(row['rate'])} ({row['successes']}/{row['counted']}) | "
                     f"[{_fmt(row['wilson_low'])}, {_fmt(row['wilson_high'])}] | {_fmt(row['diff_vs_sas'])} "
                     f"[{_fmt(row['diff_low'])}, {_fmt(row['diff_high'])}] | {row['tokens_total']} | {row['calls_total']} | "
                     f"{_fmt(row['overhead_pct'])} | {_fmt(row['redundancy_rate'])} | {_fmt(row['amplification_rate'])} "
                     f"({_fmt(row['amplification_ratio_to_sas'])}) |")
    throughput = summary["throughput"]
    lines += ["", f"- Correct tasks per minute: {_fmt(throughput['correct_per_minute'])} from {throughput['raw_correct']} "
                  f"correct over whole-phase wall {_fmt(throughput['whole_phase_wall_s'])} s.", ""]
    return lines


def render_results(*, gpu: str, coverage: Mapping[str, Any], pins: Mapping[str, Any],
                   matrices: Mapping[str, Mapping[str, Any]], topology: Sequence[Mapping[str, Any]],
                   ledger: Mapping[str, Any] | None, budget: Mapping[str, Any] | None, failures: Mapping[str, Any],
                   mast: Mapping[str, Any] | None, marble: Mapping[str, Mapping[str, Any]],
                   router: Mapping[str, Any] | None, heterogeneous: Mapping[str, Any] | None,
                   utilization: Mapping[str, Mapping[str, Any]]) -> str:
    """RESULTS.md: the ten sections, every number read from the records handed in."""
    lines = [f"# Switchboard results ({gpu}, from retained live records)", "",
             "Every number below is read from retained records. External figures and targets are never results; wide "
             "intervals and negative results stay visible. The task is the unit of inference.", "",
             "## 1. Scope, architecture, coverage, pins, and every not-run cell", "",
             "One self-hosted Qwen3-8B Q4_K_M model serves every role through Toolsmith; Steadyhand workers, Bulkhead "
             "policy, Tidemark scheduling, Waypoint planning, and Plumbline statistics sit under Switchboard's actor "
             "kernel, Briefs, artifacts, Decision Ledger, verifier, and five topologies (sas, sas_roles, orchestrator, "
             "pipeline, ensemble) at equal caps.", "", "| phase | status | reason |", "|---|---|---|"]
    lines += [f"| {name} | {item.get('status')} | {item.get('reason') or ''} |" for name, item in coverage.items()]
    lines += ["", f"Pins: `{json.dumps(pins, sort_keys=True)}`", "",
              "## 2. Topology-by-family success and pass^k (raw denominators, clustered intervals)", ""]
    for run, entry in matrices.items():
        lines += _matrix_lines(run, entry, topology)
    lines += ["## 3. Tokens, calls, wall time, overhead, efficiency, redundancy, and error amplification", "",
              "Pairs share suite, task, condition, trial, and seed with identical compatibility (frozen shape, tools, "
              "snapshot, cap, model, initial cache, client). Overhead is paired token excess over `sas`; redundancy is "
              "duplicate worker reads across agents; amplification is wrong-final over wrong-substep episodes. The "
              "per-cohort tables above carry the values; `topology.csv` and `comparisons.json` carry every pair.", "",
              "## 4. Ledger off/on, verifier, safety, and stale results", ""]
    if ledger:
        for mode in ("off", "on"):
            counts = ledger["counts"][mode]
            lines.append(f"- Ledger {mode}: " + ", ".join(f"{kind} {item['count']}" for kind, item in counts.items())
                         + f" over {ledger['paired_tasks']} paired task-trials (planned {ledger['planned_units']} units, "
                           f"run {ledger['run_units']}); setup failures {ledger['setup_failures']}.")
    else:
        lines.append("- Ledger ablation: not_run (no retained ledger-matrix summary).")
    for topology_name, item in failures["verifier"].items():
        lines.append(f"- Verifier {topology_name}: {item['reviews']} reviews, rejected {item['rejected']}; rejections on "
                     f"failed episodes {len(item['caught_on_failed'])}, on successful episodes "
                     f"{len(item['rejected_on_successful'])} (candidate false rejects), acceptances on failed episodes "
                     f"{len(item['accepted_on_failed'])}. {item['note']}.")
    lines += ["", "## 5. MAST failure mix and hand-label agreement", ""]
    if mast:
        agreement = mast.get("agreement") or {}
        lines += [f"- Judged traces: {mast.get('judged')}; listed (never counted as no): "
                  f"{json.dumps(agreement.get('listed') or {})}.",
                  f"- Hand-label pairs {agreement.get('pairs')}; exact-set agreement "
                  f"{json.dumps(agreement.get('exact_set'))}; false positives {agreement.get('false_positive')}, false "
                  f"negatives {agreement.get('false_negative')}."]
        for category, item in (agreement.get("per_category") or {}).items():
            kappa = item["kappa"]
            lines.append(f"- {category}: agreement {item['agree']}/{item['n']}, kappa {_fmt(kappa['kappa'])} over "
                         f"{kappa['n']} ({kappa['null_reason'] or 'defined'}).")
        for item in (agreement.get("disagreements") or [])[:40]:
            lines.append(f"- Disagreement {item['trace_id']} {item['mode']}: hand {item['hand']} / judge {item['judge']} "
                         f"({item.get('link')}).")
        lines.append(f"- Schema caveat: {mast.get('schema_note')}")
    else:
        lines.append("- Not run: no retained MAST judgments or 30 user hand labels.")
    lines += ["", "## 6. MARBLE requested-scope subsets (local agent and judge)", ""]
    if marble:
        for label, summary in marble.items():
            lines.append(f"- `{label}` {summary['scenario']}: {summary['status']} ({summary.get('reason')}); scope "
                         f"{json.dumps(summary['scope']['kind'])} official {summary['scope']['official']}, selected "
                         f"{summary['scope']['selected']} of {summary['scope']['population']}.")
            for protocol, item in summary.get("protocols", {}).items():
                lines.append(f"  - {protocol}: denominator {item['denominator']}, scored {item['scored']}, invalid "
                             f"{len(item['invalid_predictions'])}, mean score {_fmt(item['mean_score'])}; listed "
                             f"{json.dumps({k: len(v) for k, v in item['listed'].items()})}.")
            lines.append(f"  - {summary['local_judge']}.")
    else:
        lines.append("- Not run: no retained MARBLE summary. Database is unsupported:docker_sudo_required.")
    lines += ["", "## 7. Held-out router", ""]
    if router:
        evaluation = router.get("evaluation") or {}
        lines += [f"- Rule: `{(router.get('frozen') or {}).get('rule', {}).get('text')}`; split "
                  f"`{(router.get('frozen') or {}).get('split_sha256')}`.",
                  f"- Held-out success {json.dumps(evaluation.get('success'))}; mean regret "
                  f"{_fmt((evaluation.get('regret') or {}).get('mean'))}; missing {len(evaluation.get('missing') or [])}."]
        for name, item in (evaluation.get("comparisons") or {}).items():
            lines.append(f"- vs {name}: {item['verdict']} (mean difference {_fmt(item['mean_difference'])}, interval "
                         f"{(item['interval'] or {}).get('interval')}, unpaired {item['unpaired']}).")
    else:
        lines.append("- Not run: no frozen router evaluation.")
    lines += ["", "## 8. Utilization, ready-but-idle, whole-phase wall time, queues, and Drive lag", ""]
    for label, summary in utilization.items():
        value = summary.get("utilization") or {}
        lines.append(f"- {label}: model-ready slot occupancy median {_fmt(value.get('gpu_slot_occupancy_median'))}, "
                     f"CPU-ready utilization median {_fmt(value.get('cpu_ready_utilization_median'))}; targets "
                     f"{TARGETS} are tuning targets, never outcomes.")
    if budget:
        lines += ["", "Budget ladder (separate cap segments):", ""]
        for cap, segment in budget["segments"].items():
            lines.append(f"- cap {cap}: " + ", ".join(f"{name} {item['successes']}/{item['counted']}"
                                                      for name, item in segment["topologies"].items()))
    lines += ["", "## 9. Pinned versus work-conserving, homogeneous versus optional heterogeneous", "",
              f"- Cohorts reported separately: {', '.join(f'`{run}`' for run in matrices)}; no number combines cache hits "
              "from one policy with speed from the other.",
              f"- Heterogeneous profile: {(heterogeneous or {}).get('status', 'not_run')} "
              f"({(heterogeneous or {}).get('reason')}); never part of the primary matrix.", "",
              "## 10. Limitations, external figures, excluded work, and the review checklist", "",
              "- External figures kept apart from results: " + "; ".join(EXTERNAL_FIGURES) + ".",
              "- Excluded stretch work: asynchronous lead steering, cross-agent KV transport, a learned router, debate, "
              "A2A workers, a C++ core, LoRA, other serving stacks, MARBLE Database/Docker, and second-GPU runs.",
              "- Independent review: check every chart and value against the raw records, every excluded id, every "
              "MAST disagreement and kappa denominator, MARBLE subset labels and local-judge changes, and the router's "
              "train-only statistics.", ""]
    return "\n".join(lines) + "\n"


def _mast_rows(mix: Mapping[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    from .mast import CATEGORIES

    modes = sorted({mode for bucket in mix.values() for mode in bucket["modes"]})
    columns = ["topology", "valid", "listed", *CATEGORIES, *modes]
    rows = []
    for name, bucket in mix.items():
        rows.append({"topology": name, "valid": bucket["valid"], "listed": json.dumps(bucket["listed"]),
                     **bucket["categories"], **bucket["modes"]})
    return columns, rows


def write_final_report(out_dir: str | Path, *, gpu_dir: str | Path, gpu: str, pins: Mapping[str, Any],
                       matrices: Mapping[str, Mapping[str, Any]], ledger: Mapping[str, Any] | None = None,
                       budget: Mapping[str, Any] | None = None, mast: Mapping[str, Any] | None = None,
                       marble: Mapping[str, Mapping[str, Any]] | None = None, router: Mapping[str, Any] | None = None,
                       heterogeneous: Mapping[str, Any] | None = None,
                       utilization: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """The final report set from retained live records only (module docstring)."""
    from toolsmith.evaluation.runner import atomic_write_json

    from .live import final_live_evidence, phase_coverage

    evidence = final_live_evidence(gpu_dir)
    if not evidence["live"]:
        raise NoLiveEvidence(f"no RESULTS.md without fitted capacity, parity, and a complete scored live matrix "
                             f"({evidence['coverage'].get('matrix')})")
    if not matrices or any(entry["summary"].get("evidence_class") != "live" or not entry["summary"].get("scored")
                           or any(record.evidence_class != "live" for record in entry["records"])
                           for entry in matrices.values()):
        raise NoLiveEvidence("every handed-in matrix must be a scored live cohort")
    rows_by_run = {run: episode_rows(entry["records"], run) for run, entry in matrices.items()}
    rows = [row for group in rows_by_run.values() for row in group]
    judgments = list((mast or {}).get("judgments") or [])
    from .mast import load_crosswalk

    crosswalk = load_crosswalk() if judgments else None
    failures = failure_tables(rows, judgments=judgments, crosswalk=crosswalk)
    mix = failures["mast"] if judgments else {}
    topology = topology_rows(matrices, rows_by_run)
    coverage = phase_coverage(gpu_dir)
    summaries = dict(utilization or {})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "episodes.csv", EPISODE_COLUMNS, rows)
    declared_k = max(entry["summary"]["declaration"]["trials"] for entry in matrices.values())
    columns, tasks = task_rows(rows, declared_k=declared_k)
    _write_csv(out / "tasks.csv", columns, tasks)
    _write_csv(out / "topology.csv", TOPOLOGY_COLUMNS, topology)
    columns, mast_rows = _mast_rows(mix)
    _write_csv(out / "mast.csv", columns, mast_rows)
    atomic_write_json(out / "comparisons.json", {"comparisons": json.loads(json.dumps(comparisons(matrices), default=str))})
    atomic_write_json(out / "router.json", json.loads(json.dumps(router or {"status": "not_run"}, default=str)))
    metrics = {"version": REPORT_VERSION, "gpu": gpu, "live": evidence, "coverage": coverage, "pins": dict(pins),
               "matrices": {run: entry["summary"] for run, entry in matrices.items()}, "ledger": ledger,
               "budget": budget, "failures": failures, "mast": {k: v for k, v in (mast or {}).items() if k != "judgments"},
               "marble": dict(marble or {}), "heterogeneous": heterogeneous, "utilization": summaries,
               "targets": TARGETS, "external_figures": list(EXTERNAL_FIGURES)}
    atomic_write_json(out / "metrics.json", json.loads(json.dumps(metrics, default=str)))
    (out / "success_by_topology.svg").write_text(success_svg(rows), encoding="utf-8")
    (out / "tokens_vs_success.svg").write_text(tokens_svg(rows), encoding="utf-8")
    (out / "mast_failure_mix.svg").write_text(mast_svg(mix), encoding="utf-8")
    (out / "utilization.svg").write_text(utilization_svg(summaries), encoding="utf-8")
    (out / "RESULTS.md").write_text(render_results(
        gpu=gpu, coverage=coverage, pins=pins, matrices=matrices, topology=topology, ledger=ledger, budget=budget,
        failures=failures, mast=mast, marble=dict(marble or {}), router=router, heterogeneous=heterogeneous,
        utilization=summaries), encoding="utf-8")
    return {"paths": {name: out / name for name in REPORT_FILES}, "live": evidence}


def write_control_report(out_dir: str | Path, *, gates: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """A separately named CPU control report (never RESULTS.md)."""
    from toolsmith.evaluation.runner import atomic_write_json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Switchboard CPU control report", "", "Scripted, stand-in, and synthetic controls only. Not a live result, "
             "not a benchmark score, and not agreement on real traces.", "", "| gate | passed | evidence |",
             "|---|---|---|"]
    for name, gate in gates.items():
        lines.append(f"| {name} | {gate.get('passed')} | {gate.get('evidence')} |")
    (out / "control-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_write_json(out / "control-metrics.json", json.loads(json.dumps(dict(gates), default=str)))
    return {"paths": {name: out / name for name in CONTROL_FILES}}


__all__ = [
    "CONTROL_FILES",
    "NoLiveEvidence",
    "REPORT_FILES",
    "REPORT_VERSION",
    "comparisons",
    "episode_rows",
    "mast_svg",
    "render_results",
    "success_svg",
    "task_rows",
    "tokens_svg",
    "topology_rows",
    "write_control_report",
    "write_final_report",
]
