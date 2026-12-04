"""Grid: deterministic exact ids, seeds, and order; balanced Williams blocks; filters; invalid cells; listed omissions."""

from __future__ import annotations

import json

import pytest

from plumbline.grid import (
    CLEAN_SPEC,
    FULL_MATRIX_TRIALS,
    PLUMBLINE_MODES,
    ConditionNotExecutable,
    ConditionSpec,
    EpisodeSpec,
    GridMismatch,
    GridPlan,
    RunConfig,
    TrialSpec,
    build_experiment,
    expand_grid,
    mode_balance,
    open_grid,
)
from plumbline.types import CLEAN_CONDITION
from waypoint.eval.runner import williams_rows

from plumbline_support import core_suite

MODEL = {"profile": "scripted", "model": "synthetic/grid"}


def experiment_for(config, **identity):
    return build_experiment(config, core_suite(), model=MODEL, generation={"agent": {"temperature": 0.0}},
                            evidence_class="cpu_control", code={"identity": "grid-tests"}, **identity)


def grid_for(config, **identity):
    return expand_grid(config, experiment_for(config, **identity), core_suite())


TWO_TASKS = ("wp_lin_status_01", "wp_lin_sandbox_count_01")


def test_expansion_is_deterministic_with_exact_ids_seeds_and_order():
    config = RunConfig("pl2-grid", TWO_TASKS, TrialSpec(2, base_seed=10), block_size=2, order_seed=7)
    first, second = grid_for(config), grid_for(config)
    assert first.as_dict() == second.as_dict() and first.sha256 == second.sha256
    assert len(first.episodes) == 2 * 6 * 2 and len(set(first.order)) == 24
    assert [spec.position for spec in first.episodes] == list(range(24))
    assert {spec.seed - spec.trial for spec in first.episodes} == {10}  # trial_offset: base + trial
    experiment = experiment_for(config)
    for spec in first.episodes:
        assert spec.key == experiment.episode_key(spec.task_id, spec.mode, "clean", spec.trial)
        assert EpisodeSpec.from_dict(json.loads(json.dumps(spec.as_dict()))) == spec
    assert GridPlan.from_dict(json.loads(json.dumps({**first.as_dict(), "sha256": first.sha256}))).sha256 == first.sha256
    other = grid_for(RunConfig("pl2-grid", TWO_TASKS, TrialSpec(2, base_seed=10), block_size=2, order_seed=8))
    assert set(other.order) == set(first.order) and other.order != first.order  # order seed changes order, not ids


def test_fixed_seed_rule_and_seed_identity():
    fixed = grid_for(RunConfig("pl2-fixed", ("wp_lin_status_01",), TrialSpec(3, "fixed", 5), block_size=1,
                               modes=("react",)))
    assert [spec.seed for spec in fixed.episodes] == [5, 5, 5] and len(set(fixed.order)) == 3
    offset = grid_for(RunConfig("pl2-fixed", ("wp_lin_status_01",), TrialSpec(3, "trial_offset", 5), block_size=1,
                                modes=("react",)))
    # The seed is part of each episode's identity: trial 0 (seed 5 under both rules) is the same episode, trials 1-2 differ.
    assert fixed.by_id().keys() & offset.by_id().keys() == {spec.episode_id for spec in fixed.episodes if spec.trial == 0}


def test_blocks_follow_williams_rows_and_balance_modes():
    tasks = tuple(task.task_id for task in core_suite().tasks if task.environment == "store")[:6]
    plan = grid_for(RunConfig("pl2-balance", tasks, TrialSpec(2), block_size=2))
    rows = williams_rows(6)
    for index, block in enumerate(plan.blocks):
        assert block["modes"] == [PLUMBLINE_MODES[i] for i in rows[index % len(rows)]]
        assert len(block["cells"]) == 2
    balance = mode_balance(plan)
    assert all(counts == [1] * 6 for counts in balance["positions"].values())
    assert all(sorted(follows.values()) == [1] * 5 for follows in balance["follows"].values())
    # Within a block, episodes run mode by mode (every mode at the same concurrency).
    first = [spec for spec in plan.episodes if spec.block == 0]
    assert [spec.mode for spec in first] == [mode for mode in plan.blocks[0]["modes"] for _ in range(2)]


def test_odd_mode_counts_use_the_doubled_williams_square():
    plan = grid_for(RunConfig("pl2-odd", ("wp_lin_status_01", "wp_lin_refund_01", "wp_lin_note_ticket_01"),
                              TrialSpec(2), block_size=1, modes=("react", "dag", "rewoo")))
    assert len(plan.blocks) == 6
    balance = mode_balance(plan)
    assert all(counts == [2, 2, 2] for counts in balance["positions"].values())


def test_only_selects_exact_ids_without_changing_other_identities():
    config = RunConfig("pl2-only", TWO_TASKS, TrialSpec(2), block_size=2)
    plan = grid_for(config)
    chosen = plan.select([plan.order[5], plan.order[1]])
    assert [spec.episode_id for spec in chosen] == [plan.order[1], plan.order[5]]
    assert plan.select(None) == list(plan.episodes)
    with pytest.raises(KeyError, match="does not declare"):
        plan.select(["pl_" + "0" * 24])


def test_ineligible_cells_stay_in_the_grid_and_omissions_are_listed():
    plan = grid_for(RunConfig("pl2-listed", TWO_TASKS, TrialSpec(1), block_size=2, modes=("react", "dag")))
    sandbox = [spec for spec in plan.episodes if spec.task_id == "wp_lin_sandbox_count_01"]
    assert {spec.mode: spec.eligible for spec in sandbox} == {"react": True, "dag": False}
    assert plan.listed["ineligible"] == [{"episode_id": spec.episode_id, "task_id": spec.task_id, "mode": "dag",
                                          "condition_id": "clean", "trial": 0, "reason": spec.declared_reason}
                                         for spec in sandbox if not spec.eligible]
    assert len(plan.listed["omitted_tasks"]) == 34 and {item["reason"] for item in plan.listed["omitted_tasks"]} == {
        "outside_declared_scope"}
    assert [item["mode"] for item in plan.listed["omitted_modes"]] == ["plan_solve", "rewoo", "adapt", "waypoint"]
    assert plan.scope["full_matrix"] is False and plan.scope["label"] == "declared_subset"


def test_only_every_task_six_modes_and_k8_is_the_full_matrix():
    every = tuple(task.task_id for task in core_suite().tasks)
    full = grid_for(RunConfig("pl2-full", every, TrialSpec(FULL_MATRIX_TRIALS), block_size=3))
    assert full.scope["full_matrix"] is True and full.scope["episodes"] == 36 * 6 * 8
    assert full.scope["eligible"] == 36 * 6 * 8 - 8 * 5 * 8  # sandbox tasks stay listed in the five plan modes
    smaller = grid_for(RunConfig("pl2-full", every, TrialSpec(4), block_size=3))
    assert smaller.scope["full_matrix"] is False


def test_conditions_unknown_kinds_are_refused_and_only_clean_executes():
    assert CLEAN_SPEC.condition() == CLEAN_CONDITION and CLEAN_SPEC.executable
    assert CLEAN_SPEC.as_dict()["lambda"] == 0.0 and CLEAN_SPEC.as_dict()["epsilon"] == 0.0
    with pytest.raises(ValueError, match="unknown condition kind"):
        ConditionSpec("weather", "rainy")
    with pytest.raises(ValueError, match="exactly kind=clean"):
        ConditionSpec("clean", "clean", lam=0.1)
    with pytest.raises(ValueError, match="finite non-negative"):
        ConditionSpec("fault", "drop", lam=float("nan"))
    fault = ConditionSpec("fault", "transient_timeout", 0.1, 0.0)
    assert not fault.executable and fault.condition_id == "fault:transient_timeout"
    with pytest.raises(ConditionNotExecutable, match="not executable in part 2"):
        RunConfig("pl2-fault", ("wp_lin_status_01",), TrialSpec(1), block_size=1, conditions=(fault,))
    assert ConditionSpec.from_dict(fault.as_dict()) == fault


@pytest.mark.parametrize("make, message", [
    (lambda: RunConfig("pl2-x", (), TrialSpec(1), 1), "non-empty"),
    (lambda: RunConfig("pl2-x", ("wp_lin_status_01", "wp_lin_status_01"), TrialSpec(1), 1), "without duplicates"),
    (lambda: RunConfig("pl2-x", ("wp_lin_status_01",), TrialSpec(1), 1, modes=("react", "react")), "without duplicates"),
    (lambda: RunConfig("pl2-x", ("wp_lin_status_01",), TrialSpec(1), 0), "block_size"),
    (lambda: RunConfig("pl2-x", ("wp_lin_status_01",), TrialSpec(1), 1, conditions=(CLEAN_SPEC, CLEAN_SPEC)), "duplicate"),
    (lambda: TrialSpec(0), r"\[1, 100\]"),
    (lambda: TrialSpec(101), r"\[1, 100\]"),
    (lambda: TrialSpec(2, "random"), "seed_rule"),
    (lambda: RunConfig("pl2-x", ("wp_lin_status_01",), TrialSpec(1), 1, initial_cache_state="hot"), "initial_cache_state"),
    (lambda: RunConfig("bad id!", ("wp_lin_status_01",), TrialSpec(1), 1), "run_id"),
])
def test_invalid_configurations_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_unknown_tasks_and_mismatched_experiments_are_refused():
    config = RunConfig("pl2-check", ("wp_lin_status_01",), TrialSpec(2), block_size=1)
    experiment = experiment_for(config)
    with pytest.raises(GridMismatch, match="trials"):
        expand_grid(RunConfig("pl2-check", ("wp_lin_status_01",), TrialSpec(3), block_size=1), experiment, core_suite())
    with pytest.raises(GridMismatch, match="seeds"):
        expand_grid(RunConfig("pl2-check", ("wp_lin_status_01",), TrialSpec(2, base_seed=4), block_size=1), experiment,
                    core_suite())
    with pytest.raises(KeyError):
        build_experiment(RunConfig("pl2-check", ("wp_nope_01",), TrialSpec(1), 1), core_suite(), model=MODEL,
                         generation={}, evidence_class="cpu_control")


def test_open_grid_writes_once_and_refuses_a_different_grid(tmp_path):
    config = RunConfig("pl2-open", TWO_TASKS, TrialSpec(1), block_size=2)
    plan = grid_for(config)
    assert open_grid(tmp_path / "grid.json", plan) is plan
    assert open_grid(tmp_path / "grid.json", grid_for(config)).sha256 == plan.sha256
    other = grid_for(RunConfig("pl2-open", TWO_TASKS, TrialSpec(1), block_size=2, order_seed=3))
    with pytest.raises(GridMismatch, match="different grid"):
        open_grid(tmp_path / "grid.json", other)
    frozen = expand_grid(config, experiment_for(config), core_suite(), frozen_sha256="f" * 64)
    with pytest.raises(GridMismatch):
        open_grid(tmp_path / "grid.json", frozen)  # a different frozen shape is a different grid
