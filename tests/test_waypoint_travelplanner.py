"""TravelPlanner adapter: row typing and positions, the constrained itinerary, subset rules, and the isolated driver.

CPU tests use synthetic rows and the stand-in evaluator modules. The integration test runs the pinned upstream
evaluators against the pinned database when ``WAYPOINT_EVAL_PYTHON`` and ``WAYPOINT_EVAL_CACHE`` are set.
"""

import csv
import json
import os
import sys
from pathlib import Path

import pytest

from waypoint.eval import travelplanner as tp
from waypoint.eval.datasets import DatasetError, load_lock, travelplanner_manifest
from waypoint.eval.live import ScriptedBenchmarkModel

ROOT = Path(__file__).parent.parent
STANDIN = ROOT / "tests" / "fixtures" / "waypoint_eval" / "travelplanner_standin"


def raw_row(index, *, level="easy", days=3, budget=1000, cuisine=None):
    constraint = {"house rule": None, "cuisine": cuisine, "room type": None, "transportation": None}
    return {"org": "Alpha", "dest": "Beta", "days": str(days), "visiting_city_number": "1",
            "date": "['2022-03-13', '2022-03-14', '2022-03-15']", "people_number": "2",
            "local_constraint": repr(constraint), "budget": str(budget), "query": f"Plan trip {index}", "level": level,
            "reference_information": "[{'Description': 'Attractions in Beta', 'Content': 'Museum'}]"}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tp.QUERY_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_rows_are_typed_like_upstream_with_original_one_based_positions(tmp_path):
    path = write_csv(tmp_path / "validation.csv", [raw_row(i) for i in range(180)])
    rows = tp.load_validation(path, expected_sha256=tp.file_sha256(path))
    assert [row["idx"] for row in rows[:3]] == [1, 2, 3] and rows[-1]["idx"] == 180
    first = rows[0]
    assert first["days"] == 3 and first["budget"] == 1000 and isinstance(first["people_number"], int)
    assert first["date"] == "['2022-03-13', '2022-03-14', '2022-03-15']"  # kept as the CSV string, as upstream loads it
    assert first["local_constraint"] == {"house rule": None, "cuisine": None, "room type": None, "transportation": None}
    assert tp.row_problems(first) == [] and tp.item_id(first["idx"]) == "tp_val_001"


def test_other_bytes_or_another_row_count_are_refused(tmp_path):
    path = write_csv(tmp_path / "validation.csv", [raw_row(i) for i in range(180)])
    with pytest.raises(tp.TravelPlannerError, match="pinned"):
        tp.load_validation(path, expected_sha256="0" * 64)
    short = write_csv(tmp_path / "short.csv", [raw_row(i) for i in range(5)])
    with pytest.raises(tp.TravelPlannerError, match="180"):
        tp.load_validation(short, expected_sha256=None)


def test_schema_problems_make_a_row_ineligible_but_listed(tmp_path):
    bad = tp.type_row({**raw_row(0), "days": "4", "level": "extreme", "local_constraint": "{oops"}, 1)
    assert set(tp.row_problems(bad)) >= {"level", "days", "local_constraint"}
    rows = [tp.type_row(raw_row(i), i + 1) for i in range(180)]
    rows[4] = tp.type_row({**raw_row(4), "level": "extreme"}, 5)
    manifest = travelplanner_manifest(rows, lock=load_lock())
    assert manifest.selection["kind"] == "full" and len(manifest.items) == 180
    assert manifest.ineligible == {"tp_val_005": "ineligible:level"}
    subset = travelplanner_manifest(rows, lock=load_lock(), count=50, seed=0)
    assert subset.selection["kind"] == "validation_subset" and len(subset.items) == 50
    positions = [item.position for item in subset.items]
    assert positions == sorted(positions) and subset.ids == [tp.item_id(p) for p in positions]
    assert travelplanner_manifest(rows, lock=load_lock(), count=50, seed=0).sha256 == subset.sha256
    assert travelplanner_manifest(rows, lock=load_lock(), count=50, seed=1).ids != subset.ids
    with pytest.raises(DatasetError, match="misaligned"):
        subset.require(list(reversed(subset.ids[:3])))


def itinerary(days, *, attraction="Museum, Beta"):
    return [{"days": d, "current_city": "Beta", "transportation": "-", "breakfast": "-", "attraction": attraction,
             "lunch": "-", "dinner": "-", "accommodation": "Inn, Beta"} for d in range(1, days + 1)]


def test_direct_and_plan_solve_emit_the_evaluator_structure_or_an_empty_plan_with_a_reason():
    row = tp.type_row(raw_row(0), 1)
    outline = {"days": [{"days": d, "current_city": "Beta", "transportation": "-"} for d in (1, 2, 3)]}

    def script(purpose, messages, schema):
        assert messages[0]["content"] == tp.SYSTEM_PROMPT and "Request: Plan trip 0" in messages[1]["content"]
        return json.dumps(outline) if purpose == "planner" else json.dumps({"plan": itinerary(3)})

    model = ScriptedBenchmarkModel(script)
    direct = tp.plan_item(row, "direct", model, owner="u1", max_tokens=512)
    assert direct["reason"] is None and direct["plan"] == itinerary(3) and [c["purpose"] for c in direct["calls"]] == ["solver"]
    staged = tp.plan_item(row, "plan_solve", model, owner="u1", max_tokens=512)
    assert staged["plan"] == itinerary(3) and [c["purpose"] for c in staged["calls"]] == ["planner", "solver"]
    wrong_days = ScriptedBenchmarkModel(lambda p, m, s: json.dumps({"plan": itinerary(2)}))
    assert tp.plan_item(row, "direct", wrong_days, owner="u1", max_tokens=512) | {"calls": []} == {
        "plan": [], "reason": "plan_invalid:schema", "calls": [], "strategy": "direct"}
    down = ScriptedBenchmarkModel(lambda p, m, s: None)
    assert tp.plan_item(row, "direct", down, owner="u1", max_tokens=512)["reason"] == "reply:unavailable"
    with pytest.raises(ValueError):
        tp.plan_item(row, "react", model, owner="u1", max_tokens=512)


def standin_items():
    rows = [tp.type_row(raw_row(0), 1), tp.type_row(raw_row(1, level="hard", cuisine="Thai"), 2),
            tp.type_row(raw_row(2), 3), tp.type_row(raw_row(3), 4), tp.type_row(raw_row(4), 5)]
    plans = [itinerary(3), itinerary(3), [], itinerary(3, attraction="Unknown, Beta"),
             [{**day, "current_city": "explode"} for day in itinerary(3)]]
    return rows, [{"item_id": tp.item_id(r["idx"]), "idx": r["idx"], "query": r, "plan": p} for r, p in zip(rows, plans)]


def test_the_driver_scores_each_item_with_upstream_rules_and_subset_denominators(tmp_path):
    rows, items = standin_items()
    response = tp.evaluate(items, python=sys.executable, source_dir=STANDIN, work_dir=tmp_path)
    statuses = [entry["status"] for entry in response["items"]]
    assert statuses == ["evaluated", "evaluated", "not_delivered", "evaluated", "evaluator_error"]
    assert response["items"][3]["hard"] is None  # sandbox information failed: the hard evaluation does not run
    scores = tp.subset_scores({item["item_id"]: row for item, row in zip(items, rows)}, response,
                              selection="validation_subset")
    assert scores["items"] == 5 and scores["full_validation"] is False
    assert scores["delivered"] == 4 and scores["not_delivered"] == ["tp_val_003"]
    assert scores["evaluator_errors"] == ["tp_val_005"]
    assert scores["final"] == 2 and scores["final_rate"] == pytest.approx(2 / 5)
    assert scores["commonsense_micro_denominator"] == 40
    assert scores["hard_micro_denominator"] == 1 + 2 + 1 + 1 + 1  # budget for all; the hard row's cuisine too
    assert scores["checks"]["is_valid_restaurants"]["null"] == 2  # easy rows: not applicable, never counted true
    assert tp.official_scores(response) is None


def test_the_official_aggregate_needs_all_180_aligned_plans(tmp_path):
    rows, items = standin_items()
    with pytest.raises(tp.TravelPlannerError, match="180"):
        tp.evaluate(items, python=sys.executable, source_dir=STANDIN, official_rows=rows)
    full_rows = [tp.type_row(raw_row(i), i + 1) for i in range(180)]
    full = [{"item_id": tp.item_id(r["idx"]), "idx": r["idx"], "query": r, "plan": itinerary(3) if r["idx"] % 2 else []}
            for r in full_rows]
    response = tp.evaluate(full, python=sys.executable, source_dir=STANDIN, official_rows=full_rows, work_dir=tmp_path)
    official = tp.official_scores(response)
    assert official["scope"] == "full_validation_180" and official["scores"]["Delivery Rate"] == pytest.approx(90 / 180)
    with pytest.raises(tp.TravelPlannerError, match="misaligned"):
        tp.evaluate([{**full[0], "item_id": "tp_val_002"}], python=sys.executable, source_dir=STANDIN)


EVAL_PYTHON, EVAL_CACHE = os.environ.get("WAYPOINT_EVAL_PYTHON"), os.environ.get("WAYPOINT_EVAL_CACHE")


@pytest.mark.skipif(not (EVAL_PYTHON and EVAL_CACHE), reason="set WAYPOINT_EVAL_PYTHON and WAYPOINT_EVAL_CACHE")
def test_pinned_upstream_evaluators_on_pinned_rows_and_database(tmp_path):
    from waypoint.eval.live import cache_layout, public_cache_status

    lock = load_lock()
    assert public_cache_status(EVAL_CACHE, lock)["travelplanner"]["ready"]
    paths = cache_layout(EVAL_CACHE, lock)
    rows = tp.load_validation(paths["travelplanner_data"] / "validation.csv",
                              expected_sha256=lock["benchmarks"]["travelplanner"]["dataset"]["files"]["validation.csv"])
    assert sum(tp.hard_denominator(row) for row in rows) == 420  # upstream's full-split hard micro denominator
    chosen = rows[:3]
    items = [{"item_id": tp.item_id(r["idx"]), "idx": r["idx"], "query": r, "plan": []} for r in chosen]
    items[0]["plan"] = [{"days": d, "current_city": "-", "transportation": "-", "breakfast": "-", "attraction": "-",
                         "lunch": "-", "dinner": "-", "accommodation": "-"} for d in range(1, chosen[0]["days"] + 1)]
    response = tp.evaluate(items, python=EVAL_PYTHON, source_dir=paths["travelplanner_source"], work_dir=tmp_path)
    assert [entry["status"] for entry in response["items"]] == ["evaluated", "not_delivered", "not_delivered"]
    scores = tp.subset_scores({item["item_id"]: row for item, row in zip(items, chosen)}, response,
                              selection="validation_subset")
    assert scores["delivered"] == 1 and scores["final"] == 0
