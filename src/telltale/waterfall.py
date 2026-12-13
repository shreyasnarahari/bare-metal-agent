"""Static, escaped rendering of retained rows."""

import csv
import json
from html import escape
from pathlib import Path


def safe(value):
    text = str(value)
    return (
        "'" + text
        if text.lstrip().startswith(("=", "+", "-", "@")) or text.startswith(("\t", "\r", "\n"))
        else text
    )


def report(directory, records, result):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    start = min(r["start_wall_ns"] for r in records)
    scale = max(1, max(r["end_wall_ns"] for r in records) - start)
    html = [
        "<!doctype html><meta charset=utf-8><title>Task timing</title>",
        "<style>body{font:16px system-ui;max-width:72rem;margin:3rem auto}section{display:grid;grid-template-columns:18rem auto 9rem;align-items:center}i{display:block;background:#14716e;height:1rem}pre{white-space:pre-wrap}</style>",
        "<h1>Task timing · " + escape(result["status"]) + "</h1>",
    ]

    def bar(label, offset, length):
        html.append(
            f'<section>{escape(label)}<div><i style="margin-left:{offset * 100 / scale:.4f}%;width:{length * 100 / scale:.4f}%"></i></div>{length / 1e6:.3f} ms</section>'
        )

    for name, value in result.get("category_ns", {}).items():
        bar(name, 0, value)
    html.append("<h2>Spans</h2>")
    with (directory / "waterfall.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["span_id", "operation", "status", "start_ns", "duration_ns"])
        for r in sorted(records, key=lambda x: x["start_wall_ns"]):
            writer.writerow(
                [safe(r[k]) for k in ("span_id", "operation", "status", "start_wall_ns", "duration_ns")]
            )
            bar(
                r["operation"] + " · " + r["status"],
                r["start_wall_ns"] - start,
                r["end_wall_ns"] - r["start_wall_ns"],
            )
    data = json.dumps(result, indent=2, allow_nan=False)
    (directory / "analysis.json").write_text(data + "\n")
    (directory / "waterfall.html").write_text("".join(html) + "<pre>" + escape(data) + "</pre>")
