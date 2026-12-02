"""Synthetic stand-in with the pinned function name (not upstream code)."""


def evaluation(query_data, tested_data):
    cost = sum(int(day.get("cost", 0)) for day in tested_data)
    cuisine = query_data["local_constraint"].get("cuisine")
    return {"valid_cuisine": (None, None) if cuisine is None else (True, None), "valid_room_rule": (None, None),
            "valid_transportation": (None, None), "valid_room_type": (None, None),
            "valid_cost": (bool(cost <= query_data["budget"]), None)}
