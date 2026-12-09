from collections import Counter

from switchboard.eval.grid import build_grid, williams_order
from switchboard.eval.topology_gate import run_suite_gate
from switchboard.tasks import FAMILIES, NEW_IDS, load_suite
from switchboard.types import TOPOLOGIES


def test_reviewed_suite_retains_source_identity_and_independent_controls():
    suite = load_suite()
    gate = run_suite_gate()
    assert gate["passed"] and len(gate["main_ids"]) == 40
    assert len(gate["conflict_ids"]) == len(set(gate["conflict_ids"])) == 5
    assert set(gate["families"]) == set(FAMILIES)
    for identifier in NEW_IDS:
        assert gate["controls"][identifier]["reference_passed"] is True
        assert gate["controls"][identifier]["null_passed"] is False
    assert len(suite.core.clusters) == 8
    for task in suite.tasks:
        if task.source_kind == "plumbline":
            assert task.spec.as_dict() == suite.core.by_id()[task.task_id].as_dict()
        if task.family == "tool_heavy":
            assert len(task.available_tools) >= 10
        if task.spec.environment == "sandbox":
            assert all(task.exclusion(mode) for mode in TOPOLOGIES)
    assert suite.by_id()["wp_sb_travel_chain"].exclusion("ensemble", isolated=False) == "ineligible:shared_write"


def test_williams_grid_balances_position_and_order_and_retains_exclusions():
    square = williams_order(seed=19)
    assert len(square) == 10
    assert set(Counter(x for row in square for x in zip(row, row[1:])).values()) == {2}
    for i in range(5):
        assert set(Counter(row[i] for row in square).values()) == {2}
    grid = build_grid(load_suite(), model={"profile": "qwen3"}, frozen_sha256="a"*64, trials=2)
    assert len(grid.units) == 400 and len({unit.key.sha256 for unit in grid.units}) == 400
    assert sum(bool(u.exclusion) for u in grid.units) == 80
