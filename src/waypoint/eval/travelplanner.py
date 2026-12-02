"""TravelPlanner validation, sole-planning mode: pinned rows, a constrained itinerary, and the pinned evaluators.

**Inputs.** ``load_validation`` reads the pinned ``validation.csv`` (hash-checked),
types each row as upstream's ``load_dataset`` does (four integer columns; ``date``
kept as its CSV string; ``local_constraint`` a literal dict), and assigns
``idx``, the 1-based original position. ``row_problems`` lists schema problems;
such a row stays in the manifest as ineligible with its reason. Only the
validation split exists here: test queries are never loaded, converted, or
tuned on.

**Planning.** The model sees the original ``query`` and the row's declared
``reference_information`` under a generic sole-planning prompt (the output
format contract only: no constraint hints). ``direct`` is one constrained call
whose grammar (``itinerary_schema``) yields exactly the evaluator's itinerary
structure; ``plan_solve`` first emits a constrained day outline (planner), then
the itinerary (solver) with the outline as context. No format-conversion call
and no hosted API exist. A reply that does not validate is a delivered-nothing
plan (``plan: []``) with its reason, exactly as upstream scores an empty plan.

**Scoring.** ``evaluate`` runs ``drivers/travelplanner_eval.py`` in the isolated
interpreter (pinned source plus pinned database). ``subset_scores`` computes raw
rates over exactly the selected eligible ids, with upstream's per-item rules:
delivery, commonsense macro (the hard evaluation ran and every non-null
commonsense result is true: upstream skips an item without a hard evaluation
before counting it), hard macro (the hard evaluation ran and every non-null
result is true), final (both), the
commonsense micro rate over 8 checks per item, and the hard micro rate over the
constraints each item declares (budget always; room rule, cuisine, and room type
when set at medium or hard; transportation when set at hard). The upstream
``eval_score`` aggregate, whose denominators are fixed to the full split, is run
only for all 180 plans in original order (``official_scores``); a subset is
always labeled ``validation_subset`` and never shown as a full-validation score.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import os
import subprocess
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..tasks import find_secrets
from .drivers import DRIVER_FLAGS

FULL_VALIDATION = 180
INT_FIELDS = ("days", "visiting_city_number", "people_number", "budget")
QUERY_FIELDS = ("org", "dest", "days", "visiting_city_number", "date", "people_number", "local_constraint", "budget",
                "query", "level", "reference_information")
LOCAL_CONSTRAINTS = ("house rule", "cuisine", "room type", "transportation")
LEVELS = ("easy", "medium", "hard")
DAY_FIELDS = ("days", "current_city", "transportation", "breakfast", "attraction", "lunch", "dinner", "accommodation")
COMMONSENSE_KEYS = ("is_reasonable_visiting_city", "is_valid_restaurants", "is_valid_attractions", "is_valid_accommodation",
                    "is_valid_transportation", "is_valid_information_in_current_city", "is_valid_information_in_sandbox",
                    "is_not_absent")
HARD_KEYS = ("valid_cuisine", "valid_room_rule", "valid_transportation", "valid_room_type", "valid_cost")
STRATEGIES = ("direct", "plan_solve")
MAX_FIELD_CHARS = 400
DRIVER = Path(__file__).resolve().parent / "drivers" / "travelplanner_eval.py"
PROMPT_VERSION = "travelplanner-sole-v1"
SYSTEM_PROMPT = (
    "You are a travel planner. Using only the reference information given, write a day-by-day travel plan that answers "
    "the request. Reply with JSON only. Each day has: days (the day number, from 1), current_city (the city, or "
    "'from A to B' on a travel day), transportation, breakfast, attraction, lunch, dinner, accommodation. Write '-' when "
    "a field does not apply. Name every flight, restaurant, attraction, and accommodation exactly as the reference "
    "information does, as 'Name, City'; separate several attractions with ';'."
)
OUTLINE_INSTRUCTION = ("First reply with an outline only: for each day, its current_city and transportation, "
                       "as JSON {\"days\": [{\"days\": 1, \"current_city\": ..., \"transportation\": ...}]}.")
FINAL_INSTRUCTION = "Now write the full plan as JSON {\"plan\": [...]}, consistent with the outline above."


class TravelPlannerError(ValueError):
    """A TravelPlanner input or evaluator response breaks a rule."""


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def type_row(raw: Mapping[str, str], idx: int) -> dict[str, Any]:
    """One CSV row typed like upstream's loaded rows, plus ``idx`` (the 1-based original position)."""
    row: dict[str, Any] = {"idx": idx}
    for name in QUERY_FIELDS:
        value = raw.get(name)
        if name in INT_FIELDS:
            row[name] = int(value) if value not in (None, "") and str(value).lstrip("-").isdigit() else value
        elif name == "local_constraint":
            try:
                row[name] = ast.literal_eval(value) if isinstance(value, str) else value
            except (ValueError, SyntaxError):
                row[name] = value
        else:
            row[name] = value
    return row


def row_problems(row: Mapping[str, Any]) -> list[str]:
    problems = []
    for name in QUERY_FIELDS:
        if row.get(name) in (None, ""):
            problems.append(f"missing:{name}")
    for name in INT_FIELDS:
        if not isinstance(row.get(name), int) or isinstance(row.get(name), bool) or row.get(name) < 1:
            problems.append(f"not_positive_int:{name}")
    if row.get("level") not in LEVELS:
        problems.append("level")
    if row.get("days") not in (3, 5, 7):
        problems.append("days")
    constraint = row.get("local_constraint")
    if not isinstance(constraint, dict) or set(constraint) != set(LOCAL_CONSTRAINTS):
        problems.append("local_constraint")
    if find_secrets(str(row.get("query") or "")):
        problems.append("secret_like_query")
    return problems


def load_validation(path: str | Path, *, expected_sha256: str | None) -> list[dict[str, Any]]:
    """The pinned validation rows in original order; refuses other bytes or a row count other than 180."""
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise TravelPlannerError(f"{Path(path).name} is not the pinned validation file")
    csv.field_size_limit(1 << 30)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = [type_row(raw, idx) for idx, raw in enumerate(csv.DictReader(handle), start=1)]
    if len(rows) != FULL_VALIDATION:
        raise TravelPlannerError(f"expected {FULL_VALIDATION} validation rows, found {len(rows)}")
    return rows


def item_id(idx: int) -> str:
    return f"tp_val_{idx:03d}"


def row_sha256(row: Mapping[str, Any]) -> str:
    return canonical_hash({name: row[name] for name in ("idx", *QUERY_FIELDS)})


# Prompts and the constrained itinerary


def itinerary_schema(days: int) -> dict[str, Any]:
    text = {"type": "string", "minLength": 1, "maxLength": MAX_FIELD_CHARS}
    return {"type": "object", "additionalProperties": False, "required": ["plan"], "properties": {"plan": {
        "type": "array", "minItems": days, "maxItems": days,
        "items": {"type": "object", "additionalProperties": False, "required": list(DAY_FIELDS),
                  "properties": {"days": {"type": "integer", "minimum": 1, "maximum": days},
                                 **{name: text for name in DAY_FIELDS[1:]}}}}}}


def outline_schema(days: int) -> dict[str, Any]:
    text = {"type": "string", "minLength": 1, "maxLength": MAX_FIELD_CHARS}
    return {"type": "object", "additionalProperties": False, "required": ["days"], "properties": {"days": {
        "type": "array", "minItems": days, "maxItems": days,
        "items": {"type": "object", "additionalProperties": False, "required": ["days", "current_city", "transportation"],
                  "properties": {"days": {"type": "integer", "minimum": 1, "maximum": days}, "current_city": text,
                                 "transportation": text}}}}}


def prompt_sha256() -> str:
    return canonical_hash({"version": PROMPT_VERSION, "system": SYSTEM_PROMPT, "outline": OUTLINE_INSTRUCTION,
                           "final": FINAL_INSTRUCTION})


def base_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Reference information:\n{row['reference_information']}\n\nRequest: {row['query']}"}]


def parse_days(text: str | None, days: int, *, key: str, schema: Mapping[str, Any]) -> tuple[list[dict[str, Any]] | None, str | None]:
    import jsonschema

    if text is None:
        return None, "no_reply"
    try:
        value = json.loads(text)
        jsonschema.validate(value, schema)
    except (TypeError, ValueError, jsonschema.ValidationError):
        return None, "schema"
    entries = value[key]
    if [entry["days"] for entry in entries] != list(range(1, days + 1)):
        return None, "day_numbers"
    if any(find_secrets(json.dumps(entry)) for entry in entries):
        return None, "secret_like"
    return entries, None


def plan_item(row: Mapping[str, Any], strategy: str, model: Any, *, owner: str, max_tokens: int) -> dict[str, Any]:
    """One item under one strategy: the delivered plan (or ``[]`` with a reason) and every call's hashes and usage."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy is one of {STRATEGIES}")
    days = int(row["days"])
    messages = base_messages(row)
    calls = []

    def call(purpose: str, request: list[dict[str, str]], schema: Mapping[str, Any]) -> dict[str, Any]:
        reply = model.call(purpose, request, dict(schema), owner=owner, max_tokens=max_tokens)
        calls.append({"purpose": purpose, "request_sha256": canonical_hash({"messages": request, "schema": schema}),
                      "status": reply.get("status"), "response_sha256": canonical_hash(reply.get("content")),
                      "usage": dict(reply.get("usage") or {})})
        return reply

    if strategy == "plan_solve":
        outline_request = messages + [{"role": "user", "content": OUTLINE_INSTRUCTION}]
        outline_reply = call("planner", outline_request, outline_schema(days))
        outline, reason = parse_days(outline_reply.get("content") if outline_reply.get("status") == "ok" else None,
                                     days, key="days", schema=outline_schema(days))
        if outline is None:
            return {"plan": [], "reason": f"outline_invalid:{reason}", "calls": calls, "strategy": strategy}
        messages = outline_request + [{"role": "assistant", "content": json.dumps({"days": outline})},
                                      {"role": "user", "content": FINAL_INSTRUCTION}]
    reply = call("solver", messages, itinerary_schema(days))
    plan, reason = parse_days(reply.get("content") if reply.get("status") == "ok" else None, days, key="plan",
                              schema=itinerary_schema(days))
    if plan is None:
        status = reply.get("status")
        return {"plan": [], "reason": f"plan_invalid:{reason}" if status == "ok" else f"reply:{status}", "calls": calls,
                "strategy": strategy}
    return {"plan": plan, "reason": None, "calls": calls, "strategy": strategy}


# Evaluation through the isolated driver


def driver_sha256() -> str:
    return hashlib.sha256(DRIVER.read_bytes()).hexdigest()


def evaluate(items: Sequence[Mapping[str, Any]], *, python: str | Path, source_dir: str | Path,
             official_rows: Sequence[Mapping[str, Any]] | None = None, timeout_s: float = 3600.0,
             work_dir: str | Path | None = None) -> dict[str, Any]:
    """Per-item pinned evaluation of ``items`` (``item_id``, ``idx``, ``query`` row, ``plan``); with ``official_rows``,
    also upstream's full-split aggregate, which requires all 180 items in original order."""
    ids = [item["item_id"] for item in items]
    if len(set(ids)) != len(ids):
        raise TravelPlannerError("duplicate item ids in an evaluation request")
    for item in items:
        if item["item_id"] != item_id(item["idx"]) or item["query"].get("idx") != item["idx"]:
            raise TravelPlannerError(f"{item['item_id']}: the id, idx, and query row are misaligned")
    request: dict[str, Any] = {"source_dir": str(Path(source_dir).resolve()), "official": None,
                               "items": [{"item_id": item["item_id"], "idx": item["idx"],
                                          "query": {k: v for k, v in item["query"].items() if k != "idx"},
                                          "plan": item.get("plan") or None} for item in items]}
    if official_rows is not None:
        if [item["idx"] for item in items] != list(range(1, FULL_VALIDATION + 1)) or len(official_rows) != FULL_VALIDATION:
            raise TravelPlannerError("the official aggregate needs all 180 validation plans in original order")
        request["official"] = {"rows": [{k: v for k, v in row.items() if k != "idx"} for row in official_rows],
                               "plans": [{"idx": item["idx"], "query": item["query"]["query"], "plan": item.get("plan") or []}
                                         for item in items]}
    keep = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "TMPDIR") if name in os.environ}
    env = {**keep, "PYTHONHASHSEED": "0", "HF_DATASETS_OFFLINE": "1", "HF_HUB_OFFLINE": "1"}
    with tempfile.TemporaryDirectory(dir=work_dir) as scratch:
        request_path, response_path = Path(scratch) / "request.json", Path(scratch) / "response.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        completed = subprocess.run([str(python), *DRIVER_FLAGS, str(DRIVER), str(request_path), str(response_path)], env=env,
                                   cwd=scratch, capture_output=True, text=True, timeout=timeout_s, check=False)
        if completed.returncode != 0 or not response_path.exists():
            tail = (completed.stderr or completed.stdout or "")[-600:]
            raise TravelPlannerError(f"the evaluator driver failed (exit {completed.returncode}): {tail}")
        response = json.loads(response_path.read_text(encoding="utf-8"))
    if [entry["item_id"] for entry in response["items"]] != ids:
        raise TravelPlannerError("the evaluator response does not echo the request's item ids in order")
    response["request_sha256"] = canonical_hash(request)
    response["driver_sha256"] = driver_sha256()
    return response


def _all_true(named: Mapping[str, Any] | None) -> bool:
    return named is not None and all(outcome[0] is not False for outcome in named.values())


def hard_denominator(row: Mapping[str, Any]) -> int:
    """How many hard-constraint checks upstream's micro rate counts for this row (budget, plus declared constraints)."""
    constraint = row["local_constraint"]
    count = 1  # valid_cost, every level
    if row["level"] == "medium":
        count += sum(1 for key in ("house rule", "cuisine", "room type") if constraint.get(key) is not None)
    elif row["level"] == "hard":
        count += sum(1 for key in LOCAL_CONSTRAINTS if constraint.get(key) is not None)
    return count


def subset_scores(rows_by_id: Mapping[str, Mapping[str, Any]], response: Mapping[str, Any], *,
                  selection: str) -> dict[str, Any]:
    """Raw counts and rates over exactly the evaluated ids (upstream per-item rules; see the module docstring)."""
    items = response["items"]
    n = len(items)
    delivered = sum(1 for e in items if e["delivered"])
    # Upstream skips an item whose hard evaluation did not run before counting its commonsense macro pass.
    commonsense_macro = sum(1 for e in items if e.get("status") == "evaluated" and e.get("hard") is not None
                            and _all_true(e.get("commonsense")))
    hard_macro = sum(1 for e in items if e.get("status") == "evaluated" and e.get("hard") is not None and _all_true(e["hard"]))
    final = sum(1 for e in items if e.get("status") == "evaluated" and e.get("hard") is not None
                and _all_true(e.get("commonsense")) and _all_true(e["hard"]))
    commonsense_true = sum(1 for e in items for o in (e.get("commonsense") or {}).values() if o[0] is True)
    hard_true = sum(1 for e in items for o in (e.get("hard") or {}).values() if o[0] is True)
    hard_total = sum(hard_denominator(rows_by_id[e["item_id"]]) for e in items)
    checks: dict[str, Counter] = {}
    for e in items:
        for group in ("commonsense", "hard"):
            for key, outcome in (e.get(group) or {}).items():
                checks.setdefault(key, Counter())[{True: "true", False: "false", None: "null"}[outcome[0]]] += 1

    def rate(value: int, total: int) -> float | None:
        return value / total if total else None

    return {
        "selection": selection, "items": n, "full_validation": n == FULL_VALIDATION and selection == "full",
        "delivered": delivered, "delivery_rate": rate(delivered, n),
        "commonsense_macro": commonsense_macro, "commonsense_macro_rate": rate(commonsense_macro, n),
        "commonsense_micro": commonsense_true, "commonsense_micro_denominator": 8 * n,
        "commonsense_micro_rate": rate(commonsense_true, 8 * n),
        "hard_macro": hard_macro, "hard_macro_rate": rate(hard_macro, n),
        "hard_micro": hard_true, "hard_micro_denominator": hard_total, "hard_micro_rate": rate(hard_true, hard_total),
        "final": final, "final_rate": rate(final, n),
        "evaluator_errors": sorted(e["item_id"] for e in items if e.get("status") == "evaluator_error"),
        "not_delivered": sorted(e["item_id"] for e in items if not e["delivered"]),
        "checks": {key: dict(sorted(value.items())) for key, value in sorted(checks.items())},
    }


def official_scores(response: Mapping[str, Any]) -> dict[str, Any] | None:
    """Upstream's full-split aggregate, present only when all 180 aligned plans were evaluated."""
    official = response.get("official")
    return None if official is None else {"scope": "full_validation_180", **official}


__all__ = [
    "DAY_FIELDS",
    "FULL_VALIDATION",
    "STRATEGIES",
    "TravelPlannerError",
    "base_messages",
    "evaluate",
    "hard_denominator",
    "item_id",
    "itinerary_schema",
    "load_validation",
    "official_scores",
    "outline_schema",
    "parse_days",
    "plan_item",
    "prompt_sha256",
    "row_problems",
    "row_sha256",
    "subset_scores",
    "type_row",
]
