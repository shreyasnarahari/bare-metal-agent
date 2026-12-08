"""Classify interrupted attempts from durable effect evidence before allowing recovery."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import Enum
from typing import Any

from .briefs import ResultStatus


class Effects(str, Enum):
    NONE = "none"
    COMPLETED = "completed"
    UNKNOWN = "unknown"


def recorded_effects(records: Iterable[Mapping[str, Any]]) -> Effects:
    """An unmatched intent may have run. A timeout after dispatch is equally uncertain."""
    outstanding = set()
    completed = False
    for record in records:
        event = record["event"]
        if event == "tool_started" and record["possible_effect"]:
            outstanding.add(record["seq"])
        elif event == "tool_finished" and record["index"] in outstanding:
            effect = Effects(record["effects"])
            if effect is not Effects.UNKNOWN:
                outstanding.remove(record["index"])
            completed |= effect is Effects.COMPLETED
    if outstanding:
        return Effects.UNKNOWN
    return Effects.COMPLETED if completed else Effects.NONE


def interrupted_status(effects: Effects) -> ResultStatus:
    return ResultStatus.INFRASTRUCTURE if effects is Effects.NONE else ResultStatus.UNKNOWN_EFFECTS
