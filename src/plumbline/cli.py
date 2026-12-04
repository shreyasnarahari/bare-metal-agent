"""``plumbline``: the record-only command line (console entry point ``plumbline = plumbline.cli:main``).

Commands (each reads retained records; none starts a model, server, or pool):

- ``plumbline compare RUN_A RUN_B --gate GATE.json [--out DIR]`` — the paired
  regression gate (``plumbline.compare``). The gate file is read and hashed
  before either run. Machine-readable JSON goes to stdout and a bounded
  Markdown summary to stderr (and both to ``--out`` when given). Exit 0:
  accepted or inconclusive with no significant regression; 1: a detected
  gated regression; 2: invalid or incompatible evidence (including a bad gate).
- ``plumbline report [LABEL=]RUN ... --out DIR`` — the record-only report set
  (``plumbline.eval.report``); ``--require-live`` refuses CPU-control records.
- ``plumbline grade RUN`` — composite grades for committed records (no judge
  model on the command line: a declared judge predicate stays ungraded).
- ``plumbline power-plan --assumptions FILE [--out FILE]`` — a hypothetical
  power plan (``plumbline.stats.power_analysis``), never an observed result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from toolsmith.json_utils import StrictJSONError, strict_json_loads


def _suite(path: str | None) -> Any:
    from .suite import load_suite

    return load_suite(path) if path else load_suite()


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, default=str)


def _compare(args: argparse.Namespace) -> int:
    from .compare import EXIT_INVALID, GateConfig, GateConfigError, compare_runs, invalid_result, render_markdown
    from .compare import write_comparison

    try:
        gate = GateConfig.load(args.gate)  # declared before either run is read
    except GateConfigError as exc:
        result = invalid_result(None, f"invalid gate configuration: {exc}")
        print(_dump(result))
        print(render_markdown(result), file=sys.stderr)
        return EXIT_INVALID
    result = compare_runs(args.run_a, args.run_b, gate, _suite(args.suite),
                          labels=(Path(args.run_a).name, Path(args.run_b).name))
    print(_dump(result))
    print(render_markdown(result), file=sys.stderr)
    if args.out:
        write_comparison(result, args.out, args.name)
    return int(result["exit_code"])


def _runs(items: Sequence[str]) -> dict[str, str]:
    runs = {}
    for item in items:
        label, _, path = item.partition("=") if "=" in item else (Path(item).name, "", item)
        if label in runs:
            raise SystemExit(f"duplicate run label {label!r}")
        runs[label] = path
    return runs


def _report(args: argparse.Namespace) -> int:
    from .eval.report import NoLiveEvidence, write_report

    summaries = {}
    for item in args.summary or ():
        label, _, path = item.partition("=")
        summaries[label] = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    comparisons = [strict_json_loads(Path(path).read_text(encoding="utf-8")) for path in args.comparison or ()]
    try:
        written = write_report(_runs(args.runs), args.out, _suite(args.suite), summaries=summaries,
                               comparisons=comparisons, bootstrap_iterations=args.bootstrap_iterations, seed=args.seed,
                               require_live=args.require_live)
    except NoLiveEvidence as exc:
        print(_dump({"status": "refused", "reason": str(exc)}))
        return 2
    print(_dump({"status": "written", "kind": written["kind"],
                 "paths": {name: str(path) for name, path in written["paths"].items()}}))
    return 0


def _grade(args: argparse.Namespace) -> int:
    from .grading import grade_run, replay_grades

    suite = _suite(args.suite)
    summary = grade_run(args.run, suite)
    summary["replay"] = replay_grades(args.run, suite)
    print(_dump(summary))
    return 0 if summary["replay"]["ok"] else 2


def _power(args: argparse.Namespace) -> int:
    from .stats import power_analysis

    try:
        assumptions = strict_json_loads(Path(args.assumptions).read_text(encoding="utf-8"))
        plan = power_analysis(**assumptions)
    except (OSError, StrictJSONError, TypeError, ValueError) as exc:
        print(_dump({"status": "invalid", "reason": str(exc)[:300]}))
        return 2
    if args.out:
        from toolsmith.evaluation.runner import atomic_write_json

        atomic_write_json(Path(args.out), plan)
    print(_dump(plan))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="plumbline", description="Plumbline record-only statistics and gates")
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="paired regression gate over two retained runs")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    compare.add_argument("--gate", required=True)
    compare.add_argument("--suite")
    compare.add_argument("--out")
    compare.add_argument("--name", default="comparison")
    compare.set_defaults(handler=_compare)
    report = commands.add_parser("report", help="record-only report set")
    report.add_argument("runs", nargs="+")
    report.add_argument("--out", required=True)
    report.add_argument("--suite")
    report.add_argument("--summary", action="append", help="LABEL=phase-summary.json (whole-phase wall time)")
    report.add_argument("--comparison", action="append", help="a comparison.json to include")
    report.add_argument("--bootstrap-iterations", type=int, default=2000)
    report.add_argument("--seed", type=int, default=0)
    report.add_argument("--require-live", action="store_true")
    report.set_defaults(handler=_report)
    grade = commands.add_parser("grade", help="composite grades for committed records, then grade replay")
    grade.add_argument("run")
    grade.add_argument("--suite")
    grade.set_defaults(handler=_grade)
    power = commands.add_parser("power-plan", help="hypothetical paired power plan")
    power.add_argument("--assumptions", required=True)
    power.add_argument("--out")
    power.set_defaults(handler=_power)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
