"""Part 5 matrix declarations, power plan, frozen identity, summaries, ledger pooling, and the budget ladder."""

from types import SimpleNamespace

import pytest

from switchboard.eval.matrix import (
    CONFLICT_PLANNED,
    MAIN_PLANNED,
    MatrixError,
    budget_summary,
    committed_records,
    declare_conflicts,
    declare_matrix,
    excluded,
    family_table,
    ledger_summary,
    matrix_summary,
    power_plan,
    require_frozen,
    scope_label,
)
from switchboard.tasks import load_suite
from switchboard.types import TOPOLOGIES

MODEL = {"profile": "qwen3", "model": "control", "backend": "scripted_control"}


@pytest.fixture(scope="module")
def suite():
    return load_suite()


@pytest.fixture(scope="module")
def control(tmp_path_factory, suite):
    """The five-topology scripted control under a declared one-task grid (CPU control evidence)."""
    from tidemark.scheduler import SchedulerPlan
    from toolsmith.evaluation.models import canonical_hash

    from switchboard.eval.runner import TopologyRunner
    from switchboard.eval.topology_gate import WORKLOAD, ScriptedTopologyBackend, make_control_runner
    from switchboard.runtime import SwitchboardRuntime

    root = tmp_path_factory.mktemp("matrix-control")
    script = ScriptedTopologyBackend()
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=2, affinity="work_conserving")) as runtime:
        base = make_control_runner(root / "run", runtime, script=script)
        declaration, grid = declare_matrix(suite, model=dict(base.grid.model), frozen_sha256=canonical_hash(runtime.record()),
                                           policy="pinned", trials=1, task_ids=[WORKLOAD], evidence_class="cpu_control")
        runner = TopologyRunner(root / "run", suite, grid, runtime, base.client, base.tokenizer, retries=0)
        records = runner.run()
        calls = len(script.calls)
        again = runner.run()
    return SimpleNamespace(root=root / "run", declaration=declaration, grid=grid, records=records, again=again,
                           calls=calls, script=script)


def test_the_declared_dimensions_are_800_main_and_40_ledger_units(suite):
    declaration, grid = declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="pinned",
                                       evidence_class="cpu_control")
    assert declaration.planned_units == MAIN_PLANNED == 800 == len(grid.units)
    assert declaration.scope == "full_matrix" and declaration.trials == 4 and len(declaration.task_ids) == 40
    assert sum(declaration.families.values()) == 40 and set(declaration.families) == {"parallel", "sequential", "tool_heavy"}
    conflicts = declare_conflicts()
    assert conflicts["planned_units"] == CONFLICT_PLANNED == 40 and conflicts["scope"] == "full_ablation"
    assert {(unit["task_id"], unit["ledger"]) for unit in conflicts["units"]} == {
        (task, mode) for task in ("date_format", "output_path", "join_order", "rounding", "duplicates") for mode in ("off", "on")}
    assert scope_label(40, 4) == "full_matrix" and scope_label(40, 2) == scope_label(20, 4) == "declared_subset"


def test_a_scored_matrix_needs_the_approved_power_plan_scope(suite):
    with pytest.raises(MatrixError, match="approved power plan"):
        declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="pinned", evidence_class="live")
    planned = power_plan(assumptions={"iterations": 20})
    assert planned["status"] == "planned" and planned["hypothetical"] is True and planned["approved_scope"] is None
    with pytest.raises(MatrixError, match="approved power plan"):
        declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="pinned", evidence_class="live", power_plan=planned)
    ids = [task.task_id for task in suite.tasks][:6]
    approved = power_plan(assumptions={"iterations": 20}, approved_scope={"task_ids": ids, "trials": 2}, approved_by="reviewer")
    assert approved["approved_scope"] == {"task_ids": ids, "trials": 2, "label": "declared_subset", "planned_units": 60}
    declaration, grid = declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="work_conserving", trials=2,
                                       task_ids=ids, evidence_class="live", power_plan=approved)
    assert declaration.scope == "declared_subset" and declaration.planned_units == 60 and grid.evidence_class == "live"
    assert declaration.power_plan_sha256 is not None
    with pytest.raises(MatrixError, match="differs from the approved"):
        declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="pinned", trials=2, task_ids=ids[:5],
                       evidence_class="live", power_plan=approved)
    with pytest.raises(MatrixError, match="separate cohorts"):
        declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="both", evidence_class="cpu_control")
    with pytest.raises(MatrixError, match="unknown task"):
        declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="pinned", task_ids=["nope"],
                       evidence_class="cpu_control")


def test_the_power_plan_is_hypothetical_and_never_reads_outcomes():
    plan = power_plan(assumptions={"iterations": 30, "tasks": [20, 40], "trials": [2, 4]}, budget={"hours": "user input"})
    assert plan["plan"]["hypothetical"] is True and len(plan["plan"]["grid"]) == 4
    assert all(row["monte_carlo_se"] is not None for row in plan["plan"]["grid"])
    assert plan["planned_dimensions"] == {"main": 800, "ledger": 40} and "never observed" in plan["interpretation"]
    assert power_plan(approved_scope={"task_ids": ["a"], "trials": 1}, approved_by=None,
                      assumptions={"iterations": 10})["status"] == "planned"


def test_the_frozen_identity_refuses_another_plan_runtime_or_policy(suite):
    from waypoint.eval.tuning import FrozenShapeViolation

    declaration, _ = declare_matrix(suite, model=MODEL, frozen_sha256="0" * 64, policy="pinned",
                                    evidence_class="cpu_control", task_ids=[suite.tasks[0].task_id], trials=1)

    class Frozen:
        policy = "pinned"
        runtime = {"r": 1}

        def require(self, plan, *, control_slot=None):
            if plan != "frozen" or control_slot != "shared":
                raise FrozenShapeViolation("other plan")

    runtime = SimpleNamespace(control_slot="shared", record=lambda plan=None: {"r": 1})
    with pytest.raises(FrozenShapeViolation, match="other plan"):
        require_frozen(declaration, Frozen(), runtime=runtime, plan="other")
    with pytest.raises(FrozenShapeViolation, match="other plan"):
        require_frozen(declaration, Frozen(), runtime=SimpleNamespace(control_slot="reserved", record=runtime.record),
                       plan="frozen")
    with pytest.raises(FrozenShapeViolation, match="another runtime"):
        require_frozen(declaration, Frozen(), runtime=runtime, plan="frozen")
    frozen = Frozen()
    frozen.runtime = {"r": 2}
    with pytest.raises(FrozenShapeViolation, match="frozen autotune record"):
        require_frozen(declaration, frozen, runtime=runtime, plan="frozen")


def test_the_control_matrix_summary_reads_committed_records_and_never_reruns(control):
    assert {record.key.topology for record in control.records} == set(TOPOLOGIES)
    assert len(control.script.calls) == control.calls  # the second run replayed every sealed unit
    assert [r.sha256 for r in control.again] == [r.sha256 for r in control.records]
    summary = matrix_summary(control.records, control.declaration, grid=control.grid, phase_wall_s=120.0, iterations=100)
    assert summary["status"] == "complete" and summary["passed"] and summary["committed"] == 5 and not summary["pending"]
    assert summary["evidence_class"] == "cpu_control" and summary["scored"] is False
    assert summary["throughput"]["correct_per_minute"] == pytest.approx(5 / 2)
    assert set(summary["estimates"]["topologies"]) == set(TOPOLOGIES)
    assert summary["families"]["sas/parallel"]["counted"] == 1 and summary["families"]["sas/sequential"]["counted"] == 0
    partial = matrix_summary(control.records[:3], control.declaration, grid=control.grid)
    assert partial["status"] == "partial" and len(partial["pending"]) == 2
    assert partial["throughput"]["correct_per_minute"] is None
    restored = committed_records(control.root, control.grid)
    assert [r.sha256 for r in restored] == [r.sha256 for r in control.records]


def test_a_record_from_another_grid_is_refused(control, suite):
    declaration, grid = declare_matrix(suite, model=MODEL, frozen_sha256="1" * 64, policy="pinned", trials=1,
                                       task_ids=[suite.tasks[0].task_id], evidence_class="cpu_control")
    with pytest.raises(MatrixError, match="does not belong"):
        matrix_summary(control.records, declaration, grid=grid)


def test_every_excluded_outcome_is_listed_by_reason():
    planted = [SimpleNamespace(episode_id=f"e{i}", outcome=outcome, exclusion=reason) for i, (outcome, reason) in enumerate((
        ("did_not_fit", "did_not_fit"), ("ineligible", "ineligible:shared_write"), ("unsupported", "unsupported:sandbox"),
        ("infrastructure", "backend_error"), ("infrastructure_retries_exhausted", "backend_error"),
        ("unknown_effects", "unresolved_effect_intent"), ("budget_exhausted", "budget_exhausted"), ("success", None),
        ("failure", None)))]
    listed = excluded(planted)
    assert listed == {"budget_exhausted": ["e6"], "did_not_fit": ["e0"], "ineligible": ["e1"], "infrastructure": ["e3"],
                      "infrastructure_retries_exhausted": ["e4"], "unknown_effects": ["e5"], "unsupported": ["e2"]}


def test_the_family_table_keeps_raw_denominators_and_unbiased_pass_k():
    rows = [{"topology": "sas", "family": "parallel", "task_id": "t1", "cluster": "c", "episode_id": f"e{i}",
             "success": value, "exclusion": None if value is not None else "infrastructure"}
            for i, value in enumerate((True, True, False, None))]
    table = family_table(rows, declared_k=4)
    cell = table["sas/parallel"]
    assert (cell["successes"], cell["counted"], cell["excluded"]) == (2, 3, 1)
    assert cell["pass_k"]["1"] == pytest.approx(2 / 3) and cell["pass_k"]["2"] == pytest.approx(1 / 3)
    assert cell["pass_k"]["4"] is None and table["pipeline/tool_heavy"]["rate"] is None


def test_ledger_trials_pool_by_mode_with_paired_ids():
    def trial(missed, prevented):
        return {"counts": {"off": {k: {"ids": missed if k in ("conflicts_present", "missed") else []}
                                   for k in ("conflicts_present", "prevented", "caught", "missed", "false_conflicts")},
                           "on": {k: {"ids": prevented if k == "prevented" else []}
                                  for k in ("conflicts_present", "prevented", "caught", "missed", "false_conflicts")}},
                "rows": [{"id": task, "off": {"run_id": f"off-{task}", "flagged": False},
                          "on": {"run_id": f"on-{task}", "flagged": False}} for task in ("a", "b", "c", "d", "e")],
                "setup_failures": []}

    summary = ledger_summary([trial(["a", "b"], ["a", "b"]), trial(["c"], ["c"])], declared=declare_conflicts(trials=2))
    assert summary["status"] == "complete" and summary["run_units"] == summary["planned_units"] == 20
    assert summary["counts"]["off"]["missed"] == {"count": 3, "ids": ["t0:a", "t0:b", "t1:c"]}
    assert summary["counts"]["on"]["prevented"]["count"] == 3 and summary["paired_tasks"] == 10
    assert summary["rates"]["off"] == {"conflict_rate": 0.3, "denominator": 10}
    short = ledger_summary([trial([], [])], declared=declare_conflicts(trials=2))
    assert short["status"] == "partial" and short["run_units"] == 10


def test_budget_segments_stay_separate_and_on_the_declared_ladder(control):
    summary = budget_summary({8192: control.records[:2], 65536: control.records})
    assert list(summary["segments"]) == ["8192", "65536"]
    assert summary["segments"]["65536"]["topologies"]["sas"]["counted"] == 1
    assert "never pooled" in summary["note"]
    with pytest.raises(MatrixError, match="ladder"):
        budget_summary({1000: control.records})
