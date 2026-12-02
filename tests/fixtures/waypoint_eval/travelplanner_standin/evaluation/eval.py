"""Synthetic stand-in with the pinned eval_score signature; load_dataset must be replaced by the driver."""

import json

from commonsense_constraint import evaluation as commonsense_eval
from hard_constraint import evaluation as hard_eval


def load_dataset(*args, **kwargs):
    raise RuntimeError("the stand-in never downloads; the driver must supply the pinned rows")


def eval_score(set_type, file_path):
    rows = [dict(row) for row in load_dataset("osunlp/TravelPlanner", set_type)[set_type]]
    plans = [json.loads(line) for line in open(file_path, encoding="utf-8")]
    delivered = sum(1 for plan in plans if plan["plan"])
    final = 0
    for row, plan in zip(rows, plans):
        if plan["plan"]:
            commonsense = commonsense_eval(row, plan["plan"])
            if commonsense["is_not_absent"][0] and commonsense["is_valid_information_in_sandbox"][0]:
                hard = hard_eval(row, plan["plan"])
                if all(v[0] is not False for v in commonsense.values()) and all(v[0] is not False for v in hard.values()):
                    final += 1
    return {"Delivery Rate": delivered / 180, "Final Pass Rate": final / 180}, {"stand_in": True}
