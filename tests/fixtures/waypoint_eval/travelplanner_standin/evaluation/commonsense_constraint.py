"""Synthetic stand-in with the pinned function name: trivial rules over the plan (not upstream code)."""

import os

from utils.func import extract_before_parenthesis  # noqa: F401

os.chdir(os.path.dirname(os.path.abspath(__file__)))  # the pinned module changes the working directory on import

KEYS = ("is_reasonable_visiting_city", "is_valid_restaurants", "is_valid_attractions", "is_valid_accommodation",
        "is_valid_transportation", "is_valid_information_in_current_city", "is_valid_information_in_sandbox",
        "is_not_absent")


def evaluation(query_data, tested_data):
    if any(day.get("current_city") == "explode" for day in tested_data):
        raise ValueError("stand-in evaluator failure")
    complete = len(tested_data) == query_data["days"] and all(day.get("accommodation") for day in tested_data)
    result = {key: (True, None) for key in KEYS}
    result["is_not_absent"] = (complete, None if complete else "missing days")
    result["is_valid_restaurants"] = (None, None) if query_data["level"] == "easy" else (True, None)
    if any("Unknown" in day.get("attraction", "") for day in tested_data):
        result["is_valid_information_in_sandbox"] = (False, "unknown attraction")
    return result
