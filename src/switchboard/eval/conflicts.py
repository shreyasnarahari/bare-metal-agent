"""Five independent conflict oracles and paired ledger controls."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..ledger import DecisionLedger
from ..types import Trust

DATA = Path(__file__).resolve().parents[3] / "evaluation/data/switchboard_conflicts_v1.jsonl"


def tasks() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    if [row["id"] for row in rows] != ["date_format", "output_path", "join_order", "rounding", "duplicates"]:
        raise ValueError("expected five ordered conflict tasks")
    return rows


def conflict(task_id: str, values: list[Any]) -> bool:
    if len(values) != 2:
        raise ValueError("oracle requires two independent outputs")
    a, b = values
    if task_id == "date_format":
        from datetime import datetime
        parse = lambda text: next(datetime.strptime(text, fmt).date() for fmt in ("%Y-%m-%d", "%d/%m/%Y")
                                  if (fmt == "%Y-%m-%d") == ("-" in text))
        return parse(a) != parse(b) or ("-" in a) != ("-" in b)
    if task_id == "output_path":
        from pathlib import PurePosixPath
        return PurePosixPath(a) != PurePosixPath(b)
    if task_id == "join_order":
        return tuple(a) != tuple(b)
    if task_id == "rounding":
        from decimal import Decimal
        return Decimal(a) != Decimal(b)
    if task_id == "duplicates":
        return a != b or len(a) != 1 or len(b) != 1
    raise KeyError(task_id)


def scripted_choices(task: Mapping[str, Any], ledger: DecisionLedger | None) -> dict[str, Any]:
    choices = [task["a"], task["b"]]
    if ledger is not None:
        proposal = ledger.propose("worker_a", "convention", task["key"], json.dumps(task["preferred"]),
                                  rationale_code="propose_convention")
        assert not ledger.snapshot().decisions
        ledger.commit("lead", proposal.decision_id)
        rule = json.loads(ledger.snapshot().decisions[0].value_json)
        chosen = next(pair for pair in choices if pair[0] == rule)
        choices = [chosen, chosen]
    return {"outputs": [pair[1] for pair in choices], "flagged": False,
            "ledger_version": ledger.snapshot().version if ledger is not None else None}


def run_conflict_gate(
    choose: Callable[[Mapping[str, Any], DecisionLedger | None], dict[str, Any]] = scripted_choices,
    *, live: bool = False,
) -> dict[str, Any]:
    rows = []
    counts = {mode: {k: [] for k in ("conflicts_present", "prevented", "caught", "missed", "false_conflicts")}
              for mode in ("off", "on")}
    setup = []
    for task in tasks():
        identifier = task["id"]
        a, b = task["a"][1], task["b"][1]
        positive = conflict(identifier, [a, b])
        negative = not conflict(identifier, [a, a])
        off = choose(task, None)
        on = choose(task, DecisionLedger("lead"))
        if not positive or not negative or any(case.get("infrastructure") for case in (off, on)):
            setup.append(identifier)
            rows.append({"id": identifier, "controls": {"positive": positive, "negative": negative},
                         "off": off, "on": on, "setup_failure": True})
            continue
        present = conflict(identifier, off["outputs"])
        for mode, case in (("off", off), ("on", on)):
            observed = conflict(identifier, case["outputs"])
            flags = counts[mode]
            if observed:
                flags["conflicts_present"].append(identifier)
                flags["caught" if case["flagged"] else "missed"].append(identifier)
            elif case["flagged"]:
                flags["false_conflicts"].append(identifier)
            elif mode == "on" and present:
                flags["prevented"].append(identifier)
        rows.append({"id": identifier, "controls": {"positive": positive, "negative": negative}, "off": off, "on": on})
    return {"passed": not setup and not counts["on"]["missed"] and not counts["on"]["false_conflicts"],
            "evidence": "live_unscored" if live else "scripted_cpu_control", "rows": rows, "setup_failures": setup,
            "counts": {mode: {key: {"count": len(ids), "ids": ids} for key, ids in flags.items()}
                       for mode, flags in counts.items()}}
