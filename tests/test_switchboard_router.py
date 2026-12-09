"""The held-out rule router: outcome-free split, train-only features, frozen rule, regret, and honest comparisons."""

import json
from pathlib import Path

import pytest

from switchboard.eval.gates import router_inputs
from switchboard.eval.router import (
    ALWAYS_TEAM,
    RouterError,
    RouterRule,
    evaluate_router,
    family_sas_rates,
    fit_router,
    outcome_table,
    plan_shape,
    recorded_plan,
    rule_grid,
    split_tasks,
    task_features,
)

FIXTURE = Path(__file__).parent / "fixtures" / "switchboard" / "router" / "records.json"


@pytest.fixture(scope="module")
def fixture():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def fitted(fixture):
    split = split_tasks([(task["task_id"], task["family"]) for task in fixture["tasks"]])
    train, test, clusters, train_rows, test_rows, rates = router_inputs(fixture, split)
    frozen = fit_router(train, train_rows, split=split, family_rates=rates)
    return {"split": split, "train": train, "test": test, "clusters": clusters, "train_rows": train_rows,
            "test_rows": test_rows, "rates": rates, "frozen": frozen}


def test_the_split_reads_ids_and_families_only_and_is_stratified_and_hashed():
    from switchboard.tasks import load_suite

    tasks = [(task.task_id, task.family) for task in load_suite().tasks]
    split = split_tasks(tasks)
    assert len(split["train"]) == len(split["test"]) == 20 and not set(split["train"]) & set(split["test"])
    assert split == split_tasks(list(reversed(tasks))) and split["sha256"] != split_tasks(tasks, seed=1)["sha256"]
    for family, item in split["by_family"].items():
        total = sum(1 for _, name in tasks if name == family)
        assert len(item["train"]) + len(item["test"]) == total and abs(len(item["train"]) - len(item["test"])) <= 1
    with pytest.raises(RouterError):
        split_tasks([("a", "x"), ("a", "y")], train=1)
    with pytest.raises(RouterError):
        split_tasks([("a", "x")], train=1)


def test_plan_shape_measures_width_and_depth_and_refuses_cycles():
    assert plan_shape(None) == {"width": None, "depth": None}
    wide = {"nodes": [{"id": f"n{i}", "deps": []} for i in range(4)] + [{"id": "j", "deps": ["n0", "n1"]}]}
    assert plan_shape(wide) == {"width": 4, "depth": 2}
    chain = {"nodes": [{"id": f"n{i}", "deps": [f"n{i - 1}"] if i else []} for i in range(5)]}
    assert plan_shape(chain) == {"width": 1, "depth": 5}
    with pytest.raises(RouterError, match="cycle"):
        plan_shape({"nodes": [{"id": "a", "deps": ["b"]}, {"id": "b", "deps": ["a"]}]})


def test_recorded_plan_reads_the_first_committed_planir(tmp_path):
    journal = tmp_path / "a01" / "waypoint" / "journal.jsonl"
    journal.parent.mkdir(parents=True)
    rows = [{"event": "run_started"}, {"event": "plan_committed", "plan": {"nodes": [{"id": "n1", "deps": []}]}},
            {"event": "plan_committed", "plan": {"nodes": []}}]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows) + "not json plan_committed\n", encoding="utf-8")
    assert recorded_plan(tmp_path) == {"nodes": [{"id": "n1", "deps": []}]}
    assert recorded_plan(tmp_path / "missing") is None


def test_features_use_training_rows_only(fixture, fitted):
    rates = family_sas_rates(fixture["rows"], fitted["split"]["train"])
    assert rates == fitted["rates"]
    train_ids = set(fitted["split"]["train"])
    counted = [row for row in fixture["rows"] if row["topology"] == "sas" and row["task_id"] in train_ids
               and row["success"] is not None and row["family"] == "tool_heavy"]
    assert rates["tool_heavy"]["trials"] == len(counted) and rates["tool_heavy"]["rate"] == 1.0
    assert rates["parallel"]["rate"] == 0.0
    feature = task_features(task_id="x", family="parallel", tool_count=6, plan=None, family_rates=rates)
    assert feature == {"task_id": "x", "plan_width": None, "plan_depth": None, "tool_count": 6, "family": "parallel",
                       "family_sas_rate": 0.0}
    table = outcome_table(fixture["rows"], [fixture["rows"][5]["task_id"]])
    excluded_cell = table[(fixture["rows"][5]["task_id"], fixture["rows"][5]["topology"])]
    assert excluded_cell["trials"] == 3  # the planted infrastructure trial is never counted


def test_fitting_refuses_leakage_and_freezes_an_explainable_rule(fixture, fitted):
    split, frozen = fitted["split"], fitted["frozen"]
    with pytest.raises(RouterError, match="held-out rows"):
        fit_router(fitted["train"], fitted["train_rows"] + fitted["test_rows"], split=split, family_rates=fitted["rates"])
    with pytest.raises(RouterError, match="exactly the training"):
        fit_router({**fitted["train"], **fitted["test"]}, fitted["train_rows"], split=split, family_rates=fitted["rates"])
    assert frozen.split_sha256 == split["sha256"] and frozen.train_ids == tuple(split["train"])
    assert frozen.training["success"] == 1.0 and frozen.objective["lambda"] == 0.01
    assert frozen.sha256 == fit_router(fitted["train"], fitted["train_rows"], split=split,
                                       family_rates=fitted["rates"]).sha256
    rule = frozen.router()
    assert rule.text().startswith("if ") and rule.conditions == 2
    assert rule_grid(fitted["train"]) and all(isinstance(item, RouterRule) for item in rule_grid(fitted["train"])[:5])
    with pytest.raises(RouterError):
        RouterRule(None, None, "sas", None, "pipeline")


def test_held_out_evaluation_reports_regret_and_paired_fixed_rule_comparisons(fitted):
    frozen = fitted["frozen"]
    with pytest.raises(RouterError, match="held-out"):
        evaluate_router(frozen, fitted["train"], fitted["train_rows"], clusters=fitted["clusters"])
    result = evaluate_router(frozen, fitted["test"], fitted["test_rows"], clusters=fitted["clusters"], iterations=300)
    assert result["success"]["rate"] == 1.0 and result["regret"] == {"mean": 0.0, "tasks": 20}
    assert set(result["comparisons"]) == {"always_sas", f"always_{ALWAYS_TEAM}"}
    assert all(item["verdict"] == "win" and item["unpaired"] == [] for item in result["comparisons"].values())
    assert result["correct_per_minute"]["value"] is not None and "not a whole-phase" in result["correct_per_minute"]["basis"]
    chosen = {item["task_id"]: item["selected"] for item in result["tasks"]}
    same = [dict(row, success=True) if row["success"] is not None and row["topology"] in ("sas", ALWAYS_TEAM,
                                                                                        chosen[row["task_id"]])
            else row for row in fitted["test_rows"]]
    tie = evaluate_router(frozen, fitted["test"], same, clusters=fitted["clusters"], iterations=300)
    assert all(item["verdict"] == "inconclusive" for item in tie["comparisons"].values())
    missing_task = next(iter(chosen))
    dropped = [row for row in fitted["test_rows"] if not (row["task_id"] == missing_task
                                                          and row["topology"] == chosen[missing_task])]
    partial = evaluate_router(frozen, fitted["test"], dropped, clusters=fitted["clusters"], iterations=100)
    assert partial["missing"] == [{"task_id": missing_task, "selected": chosen[missing_task],
                                   "reason": "no counted recorded outcome"}]
    no_baseline = [row for row in fitted["test_rows"] if not (row["topology"] == "sas" and row["task_id"] != missing_task
                                                              and chosen[row["task_id"]] != "sas")][:]
    unpaired = evaluate_router(frozen, fitted["test"], no_baseline, clusters=fitted["clusters"], iterations=100)
    assert unpaired["comparisons"]["always_sas"]["unpaired"]
