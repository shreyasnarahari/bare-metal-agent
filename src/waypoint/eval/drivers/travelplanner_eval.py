"""TravelPlanner evaluator driver: the pinned per-item constraint evaluators, and the official aggregate when allowed.

Usage (isolated interpreter only)::

    python -s -P travelplanner_eval.py REQUEST.json RESPONSE.json

The request names the pinned source directory (with the pinned ``database/``
extracted beside ``evaluation/``), the items (``item_id``, ``idx``, the typed
query row, and the plan list or null), and optionally ``official``: all 180
typed validation rows and their 180 plans in original order.

Per item, exactly as upstream ``eval_score`` does: a non-empty plan is
delivered and gets ``commonsense_constraint.evaluation(query, plan)``; the hard
evaluation runs only when commonsense ``is_not_absent`` and
``is_valid_information_in_sandbox`` both pass. An exception inside an evaluator
is recorded for that item (``evaluator_error``) instead of aborting.

``official`` runs upstream ``eval_score('validation', file)`` with its
``load_dataset`` replaced by the pinned rows (upstream calls it without a
revision and with ``force_redownload``); nothing else changes.

Reviewed shim: a stub ``gradio`` module (``utils/func.py`` imports it for its
annotation UI only). Importing the evaluators changes this process's working
directory (upstream ``os.chdir``), which is why they run here, not in the core.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import types

DRIVER_VERSION = 1


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if value is None or isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return value
    if hasattr(value, "item"):  # NumPy scalars
        value = value.item()
    if isinstance(value, bool):
        return value
    return value if isinstance(value, (str, int, float)) else str(value)


def _named(result):
    return {key: [None if outcome[0] is None else bool(outcome[0]), None if outcome[1] is None else str(outcome[1])]
            for key, outcome in result.items()}


def main(argv) -> int:
    request_path, response_path = argv[1], argv[2]
    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)
    gradio = types.ModuleType("gradio")
    gradio.Error = type("Error", (Exception,), {})
    sys.modules["gradio"] = gradio
    source = request["source_dir"]
    sys.path.insert(0, source)
    sys.path.insert(0, os.path.join(source, "evaluation"))
    import io
    import contextlib

    with contextlib.redirect_stdout(io.StringIO()):
        import commonsense_constraint
        import hard_constraint
    items = []
    for item in request["items"]:
        entry = {"item_id": item["item_id"], "idx": item["idx"], "delivered": bool(item.get("plan"))}
        if entry["delivered"]:
            try:
                commonsense = commonsense_constraint.evaluation(dict(item["query"]), item["plan"])
                entry["commonsense"] = _named(commonsense)
                if commonsense["is_not_absent"][0] and commonsense["is_valid_information_in_sandbox"][0]:
                    entry["hard"] = _named(hard_constraint.evaluation(dict(item["query"]), item["plan"]))
                else:
                    entry["hard"] = None
                entry["status"] = "evaluated"
            except Exception as exc:  # noqa: BLE001 - recorded per item
                entry["status"] = "evaluator_error"
                entry["error"] = type(exc).__name__
        else:
            entry["status"] = "not_delivered"
        items.append(entry)
    response = {"driver_version": DRIVER_VERSION, "items": items, "official": None}
    official = request.get("official")
    if official is not None:
        rows, plans = official["rows"], official["plans"]
        if len(rows) != 180 or len(plans) != 180 or [p["idx"] for p in plans] != list(range(1, 181)):
            raise SystemExit("the official aggregate needs all 180 validation plans in original order")
        spec = importlib.util.spec_from_file_location("travelplanner_official_eval", os.path.join(source, "evaluation", "eval.py"))
        module = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(module)
        module.load_dataset = lambda name, config, **kwargs: {config: [dict(row) for row in rows]}
        with tempfile.TemporaryDirectory() as scratch:
            path = os.path.join(scratch, "plans.jsonl")
            with open(path, "w", encoding="utf-8") as handle:
                for plan in plans:
                    handle.write(json.dumps({"idx": plan["idx"], "query": plan["query"], "plan": plan["plan"] or []}) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                scores, detailed = module.eval_score("validation", path)
        response["official"] = {"scores": _plain(scores), "detailed": _plain(detailed)}
    with open(response_path, "w", encoding="utf-8") as handle:
        json.dump(response, handle, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
