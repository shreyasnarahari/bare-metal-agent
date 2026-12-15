"""Report writers: ``RESULTS.md``, static HTML, CSV, JSON and SVG, generated from the scorecard and release records only.

``write_results`` refuses anything but complete live evidence (a ``control`` scorecard, a non-live verdict or a cell
whose evidence class is not ``live``); ``write_control_report`` writes the same set with a ``CONTROL_`` file prefix and a
banner. HTML escapes every text value, embeds data as script-safe JSON (``<``, ``>``, ``&`` and U+2028/9 escaped) and
loads no external asset. CSV prefixes formula-like text (``= + - @``, tab, CR) with ``'``. Reports list environment
coverage, targets versus results, raw failures, held-out scope, exclusions, limitations and links.
"""

from __future__ import annotations

import csv
import html
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..types import KeystoneError

REPORT_VERSION = 1
FORMULA = ("=", "+", "-", "@", "\t", "\r")
OUTPUTS = ("RESULTS.md", "scorecard.html", "scorecard.csv", "scorecard.json", "scorecard.svg")


class ReportRefused(KeystoneError):
    pass


def safe_json(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, default=str)
    return (text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def csv_safe(value: Any) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text.startswith(FORMULA) else text


def _show(item: Mapping[str, Any]) -> str:
    if item["status"] != "measured":
        return item["status"]
    value = item["value"]
    text = f"{value:.4g}" if isinstance(value, float) else str(value)
    if item.get("numerator") is not None and item.get("denominator") is not None:
        text += f" ({item['numerator']}/{item['denominator']})"
    return text


def render_markdown(scorecard: Mapping[str, Any], release: Mapping[str, Any], *, banner: str | None = None) -> str:
    lines = [f"# Keystone release results{' (CONTROL)' if scorecard['control'] else ''}", ""]
    if banner:
        lines += [f"> {banner}", ""]
    verdict = release.get("verdict") or {}
    lines += [f"Verdict: **{verdict.get('label', 'not_run')}** ({verdict.get('scope', '-')}, "
              f"{verdict.get('evidence_class', '-')}); signing authorized: {verdict.get('signing_authorized', False)}.", ""]
    for reason in (verdict.get("reasons") or [])[:20]:
        lines.append(f"- {reason}")
    lines += ["", "| row | Day 1 (same harness) | Keystone | target | label |", "|---|---|---|---|---|"]
    for row in scorecard["rows"]:
        target = row["target"]["text"] if row["target"] else "-"
        lines.append(f"| {row['label']} | {_show(row['day1'])} | {_show(row['keystone'])} | {target} | "
                     f"{row['target_label']} |")
    for title, key in (("Environment coverage", "coverage"), ("Exclusions", "exclusions"), ("Raw failures", "failures"),
                       ("Held-out scope", "heldout"), ("Limitations", "limitations"), ("Links", "links")):
        values = release.get(key)
        if values:
            lines += ["", f"## {title}", ""]
            items = values if isinstance(values, list) else [f"{k}: {v}" for k, v in sorted(values.items())]
            lines += [f"- {item}" for item in items[:40]]
    lines += ["", "Targets are labels from the gate that judged them; no target or upstream number is a result."]
    return "\n".join(lines) + "\n"


def render_html(scorecard: Mapping[str, Any], release: Mapping[str, Any], *, banner: str | None = None) -> str:
    def esc(value: Any) -> str:
        return html.escape("" if value is None else str(value), quote=True)

    rows = "".join(
        f"<tr><td>{esc(row['label'])}</td><td>{esc(_show(row['day1']))}</td><td>{esc(_show(row['keystone']))}</td>"
        f"<td>{esc(row['target']['text'] if row['target'] else '-')}</td><td>{esc(row['target_label'])}</td></tr>"
        for row in scorecard["rows"])
    verdict = release.get("verdict") or {}
    reasons = "".join(f"<li>{esc(reason)}</li>" for reason in (verdict.get("reasons") or [])[:20])
    title = "Keystone scorecard" + (" (CONTROL)" if scorecard["control"] else "")
    return ("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            f"<title>{esc(title)}</title><style>table{{border-collapse:collapse}}td,th{{border:1px solid #888;"
            "padding:4px}}</style></head><body>"
            f"<h1>{esc(title)}</h1>" + (f"<p><strong>{esc(banner)}</strong></p>" if banner else "") +
            f"<p>Verdict: {esc(verdict.get('label', 'not_run'))} ({esc(verdict.get('scope'))}, "
            f"{esc(verdict.get('evidence_class'))})</p><ul>{reasons}</ul>"
            "<table><thead><tr><th>row</th><th>Day 1 (same harness)</th><th>Keystone</th><th>target</th><th>label</th>"
            f"</tr></thead><tbody>{rows}</tbody></table>"
            f"<script type=\"application/json\" id=\"scorecard-data\">{safe_json(scorecard)}</script>"
            "</body></html>\n")


def render_csv(scorecard: Mapping[str, Any]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["row", "label", "unit", "side", "status", "value", "numerator", "denominator", "interval",
                     "evidence_class", "target", "target_label"])
    for row in scorecard["rows"]:
        for side in ("day1", "keystone"):
            item = row[side]
            writer.writerow([csv_safe(value) for value in (
                row["row"], row["label"], row["unit"], side, item["status"], item["value"], item["numerator"],
                item["denominator"], json.dumps(item["interval"]) if item["interval"] else "", item["evidence_class"],
                row["target"]["text"] if row["target"] else "", row["target_label"])])
    return buffer.getvalue()


def render_svg(scorecard: Mapping[str, Any]) -> str:
    bars = [(row["label"], side, row[side]["value"]) for row in scorecard["rows"] if row["unit"] == "fraction"
            for side in ("day1", "keystone") if row[side]["status"] == "measured"]
    height = 40 + 22 * max(1, len(bars))
    parts = [f"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"{height}\" role=\"img\">",
             f"<title>{html.escape('Keystone fraction rows' + (' (CONTROL)' if scorecard['control'] else ''))}</title>"]
    if not bars:
        parts.append("<text x=\"10\" y=\"24\">no measured fraction rows</text>")
    for index, (label, side, value) in enumerate(bars):
        y = 20 + 22 * index
        width = max(0.0, min(1.0, float(value))) * 300
        parts.append(f"<text x=\"4\" y=\"{y + 12}\" font-size=\"11\">{html.escape(f'{label} [{side}]'[:48])}</text>"
                     f"<rect x=\"330\" y=\"{y}\" width=\"{width:.1f}\" height=\"14\" fill=\"#4a6\"/>"
                     f"<text x=\"{334 + width:.1f}\" y=\"{y + 12}\" font-size=\"11\">{float(value):.3f}</text>")
    parts.append("</svg>\n")
    return "".join(parts)


def _write(out_dir: Path, prefix: str, scorecard: Mapping[str, Any], release: Mapping[str, Any],
           banner: str | None) -> dict[str, Path]:
    from ..manifest import atomic_write_json

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{prefix}{name}" for name in OUTPUTS}
    paths["RESULTS.md"].write_text(render_markdown(scorecard, release, banner=banner), encoding="utf-8")
    paths["scorecard.html"].write_text(render_html(scorecard, release, banner=banner), encoding="utf-8")
    paths["scorecard.csv"].write_text(render_csv(scorecard), encoding="utf-8")
    atomic_write_json(paths["scorecard.json"], {"version": REPORT_VERSION, "scorecard": scorecard,
                                                "release": json.loads(json.dumps(dict(release), default=str))})
    paths["scorecard.svg"].write_text(render_svg(scorecard), encoding="utf-8")
    return paths


def write_results(scorecard: Mapping[str, Any], release: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    verdict = release.get("verdict") or {}
    problems = []
    if scorecard.get("control") or scorecard.get("evidence_class") != "live":
        problems.append("scorecard:not_live")
    if verdict.get("evidence_class") != "live":
        problems.append("verdict:not_live")
    for row in scorecard["rows"]:
        for side in ("day1", "keystone"):
            item = row[side]
            if item["status"] == "measured" and item.get("evidence_class") != "live":
                problems.append(f"{row['row']}:{side}:not_live")
    if problems:
        raise ReportRefused("RESULTS.md is written from retained live evidence only: " + ", ".join(problems[:6]),
                            pointer="scorecard", code="not_live_evidence")
    return _write(Path(out_dir), "", scorecard, release, None)


def write_control_report(scorecard: Mapping[str, Any], release: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    banner = "CPU CONTROL ONLY: exercises the report and decision logic; no value here is a live Keystone result."
    return _write(Path(out_dir), "CONTROL_", {**scorecard, "control": True}, release, banner)


__all__ = ["OUTPUTS", "REPORT_VERSION", "ReportRefused", "csv_safe", "render_csv", "render_html", "render_markdown",
           "render_svg", "safe_json", "write_control_report", "write_results"]
