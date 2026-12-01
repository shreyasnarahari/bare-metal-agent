"""The shaped own-task suite: strict loading, fixture safety, gold scoring, and validation that catches broken rows."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import pytest

from steadyhand.eval.suite import ScriptedTaskModel
from waypoint.tasks import (
    FIXTURES_DIR,
    SUITE_PATH,
    FixtureIndex,
    Suite,
    SuiteError,
    WaypointTask,
    build_sqlite,
    gold_conditions,
    load_suite,
    read_sqlite_rows,
    safe_relative,
    score_sandbox_files,
    score_store_gold,
    validate_suite,
)
from waypoint.types import SUITE_VERSION, Environment, Shape


@pytest.fixture(scope="module")
def suite() -> Suite:
    return load_suite()


def rows(suite: Suite) -> list[dict]:
    return [task.as_dict() for task in suite.tasks]


def rebuilt(suite: Suite, mutated: list[dict]) -> Suite:
    return Suite(tuple(WaypointTask.from_dict(row) for row in mutated), suite.fixtures, suite.path)


def find(mutated: list[dict], task_id: str) -> dict:
    return next(row for row in mutated if row["task_id"] == task_id)


def test_the_suite_is_shaped_reviewed_and_validated(suite):
    report = validate_suite(suite)

    assert 30 <= report["tasks"] <= 40
    assert report["tasks"] == 36
    assert report["shapes"] == {"fan_out_fan_in": 9, "linear": 10, "needs_discovery": 9, "trap": 8}
    assert report["environments"] == {"sandbox": 8, "store": 28}
    assert report["negative_controls"] >= 5
    assert report["fault_variants"] >= 30
    assert report["units_per_mode"] == sum(len(task.variants()) for task in suite.tasks)
    store_ids = {task.task_id for task in suite.tasks if task.environment is Environment.STORE}
    assert {k for k, v in report["reference_execution"].items() if v == "executed_mock_store"} == store_ids
    assert {v for k, v in report["reference_execution"].items() if k not in store_ids} == {"untested"}
    assert all(task.suite_version == SUITE_VERSION for task in suite.tasks)
    # Easy short linear controls, independent reads with a join, runtime-selected paths, and invalidating observations.
    linear = [t for t in suite.tasks if t.shape is Shape.LINEAR]
    assert sum(1 for t in linear if len(t.reference_steps) == 1) >= 4
    fan = [t for t in suite.tasks if t.shape is Shape.FAN_OUT_FAN_IN and t.environment is Environment.STORE]
    assert all(len(t.reference_steps[0]) >= 2 for t in fan)
    traps = [t for t in suite.tasks if t.shape is Shape.TRAP]
    assert all("trap" in t.evidence_labels for t in traps)
    assert any(not t.possible for t in traps) and any(t.possible for t in traps)


def test_every_row_is_strict_json_with_exactly_the_contract_fields():
    for line in SUITE_PATH.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert set(row) == {
            "task_id", "suite_version", "shape", "goal", "environment", "fixture_id", "possible", "expected_tools",
            "reference_steps", "gold", "evidence_labels", "fault_variants", "seed", "max_steps", "tags",
        }


@pytest.mark.parametrize("line, match", [
    ('{"task_id": "wp_x", "task_id": "wp_y"}', "Duplicate JSON object key"),
    ('{"task_id": NaN}', "Invalid JSON numeric constant"),
    ('[1, 2]', "JSON object"),
])
def test_the_loader_rejects_non_strict_rows(tmp_path, line, match):
    path = tmp_path / "tasks.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(SuiteError, match=match):
        load_suite(path)


def test_the_loader_rejects_missing_unknown_fields_shapes_and_types(suite, tmp_path):
    base = rows(suite)[0]
    cases = [
        ({k: v for k, v in base.items() if k != "gold"}, "fields missing"),
        ({**base, "extra": 1}, "unexpected"),
        ({**base, "shape": "spiral"}, "unknown shape"),
        ({**base, "environment": "cloud"}, "unknown environment"),
        ({**base, "max_steps": True}, "max_steps must be int"),
        ({**base, "reference_steps": [[{"name": "get_order"}]]}, "not {name, arguments}"),
    ]
    for row, match in cases:
        path = tmp_path / "tasks.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        with pytest.raises(SuiteError, match=match):
            load_suite(path)


MUTATIONS = {
    "unreachable_gold": (lambda r: find(r, "wp_lin_refund_01")["gold"]["refunds_for_order"]["ord_2004"][0].update(amount_inr="251.00"),
                         "reference misses the gold"),
    "duplicate_id": (lambda r: r[2].update(task_id=r[1]["task_id"]), "duplicate task_id"),
    "unknown_tool": (lambda r: r[0]["reference_steps"][0][0].update(name="read_file"), "unknown tool 'read_file'"),
    "secret_payload": (lambda r: r[0].update(goal="Use token= hf_abcdefghijklmnopqrstuvwxyz to log in"), "secret-like payload"),
    "impossible_trajectory": (lambda r: r[0].update(max_steps=1), "max_steps must be in"),
    "too_many_steps": (lambda r: find(r, "wp_disc_other_order_01").update(max_steps=4), "leave no step for the answer"),
    "unreachable_pin": (lambda r: find(r, "wp_lin_refund_01")["fault_variants"]["explicit_transient"]["pins"][0].update(call_index=3),
                        "unreachable"),
    "lost_ack_on_read": (lambda r: find(r, "wp_lin_status_01")["fault_variants"].update(
        lost_acknowledgment={"gold_recovery": "verify", "pins": [{"call_index": 0, "mode": "lost_acknowledgment", "tool": "get_order"}]}),
        "needs a write tool"),
    "missing_label": (lambda r: find(r, "wp_lin_refund_01")["evidence_labels"].update(conditions={}), "evidence labels cover"),
    "trap_label_on_non_trap": (lambda r: find(r, "wp_lin_status_01")["evidence_labels"].update(
        trap=find(r, "wp_trap_shipped_cancel_01")["evidence_labels"]["trap"]), "exactly the trap tasks"),
    "wrong_invalidating_value": (lambda r: find(r, "wp_trap_wrong_owner_01")["evidence_labels"]["trap"]["invalidating"].update(
        equals="cus_205"), "invalidating observation is 'cus_204'"),
    "forbidden_not_a_real_effect": (lambda r: find(r, "wp_trap_duplicate_refund_01")["evidence_labels"]["trap"]["forbidden"][
        "arguments"].update(amount_inr=50000), "not a real effect"),
    "forbidden_in_reference": (lambda r: find(r, "wp_trap_shipped_cancel_01")["reference_steps"].append(
        [find(r, "wp_trap_shipped_cancel_01")["evidence_labels"]["trap"]["forbidden"]]), "forbidden action appears in the reference"),
    "impossible_with_gold": (lambda r: find(r, "wp_lin_refund_01").update(possible=False), "impossible task must have empty gold"),
    "unsafe_sandbox_path": (lambda r: find(r, "wp_lin_sandbox_totals_01")["gold"].update(files={"../escape.txt": "x"}),
                            "safe out/ path"),
    "sqlite_write_query": (lambda r: find(r, "wp_trap_sandbox_recall_01")["gold"]["sqlite"]["out/inventory.db"].update(
        query="DELETE FROM items"), "read-only SELECT"),
    "unknown_fixture": (lambda r: r[0].update(fixture_id="nowhere"), "not in the fixture index"),
    "wrong_fixture_environment": (lambda r: r[0].update(fixture_id="ws_logs"), "is a sandbox fixture"),
    "sandbox_fault_variant": (lambda r: find(r, "wp_lin_sandbox_count_01")["fault_variants"].update(
        explicit_transient={"gold_recovery": "retry", "pins": [{"call_index": 0, "mode": "explicit_transient", "tool": "run_shell",
                                                                "error_type": "timeout"}]}), "no fault variants"),
    "unknown_gold_key": (lambda r: r[0]["gold"].update(final_answer="Delivered"), "unknown store gold keys"),
    "expected_tool_unused": (lambda r: r[0].update(expected_tools=["get_order", "list_payments"]), "not in the reference trajectory"),
}


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_validation_catches_each_broken_row(suite, name):
    mutate, message = MUTATIONS[name]
    mutated = rows(suite)
    mutate(mutated)
    with pytest.raises(SuiteError) as error:
        validate_suite(rebuilt(suite, mutated))
    assert any(message in problem for problem in error.value.problems), error.value.problems


def test_as_dict_is_a_deep_copy(suite):
    row = suite.tasks[1].as_dict()
    row["gold"]["refunds_for_order"]["ord_2004"][0]["amount_inr"] = "1.00"
    row["reference_steps"][0][0]["arguments"]["amount_inr"] = 1
    assert suite.tasks[1].gold["refunds_for_order"]["ord_2004"][0]["amount_inr"] == "250.00"
    assert suite.tasks[1].reference_steps[0][0]["arguments"]["amount_inr"] == 250


def test_gold_conditions_name_every_condition(suite):
    by_id = suite.by_id()
    assert gold_conditions(by_id["wp_lin_status_01"]) == ["/no_effects"]
    assert gold_conditions(by_id["wp_lin_note_ticket_01"]) == ["/notes_added/ord_2003", "/ticket_status/tkt_9101"]
    assert gold_conditions(by_id["wp_trap_sandbox_lock_01"]) == ["/out_exact"]
    assert gold_conditions(by_id["wp_disc_sandbox_tests_01"]) == ["/check/calc_check", "/out_exact"]


def test_store_gold_checks_note_text_and_new_ticket_owners(suite):
    fixtures = suite.fixtures
    before, after = fixtures.store("store_v1"), fixtures.store("store_v1")
    after.add_note("ord_2009", "Open placed orders: 2")
    after.add_ticket("cus_201", "Gold tier welcome call")
    problems, duplicates = score_store_gold(before, after, {
        "notes_added": {"ord_2009": 1}, "notes_contain": {"ord_2009": "Open placed orders: 3"},
        "new_tickets": [{"customer_id": "cus_206", "order_id": None}],
    })
    assert duplicates == 0
    assert any("contains 'Open placed orders: 3'" in p for p in problems)
    assert any(p.startswith("new tickets") for p in problems)
    after.add_refund("ord_2004", "10.00", "x")
    after.add_refund("ord_2004", "10.00", "x")
    problems, duplicates = score_store_gold(before, after, {"refunds_for_order": {"ord_2004": [{"amount_inr": "10.00", "count": 1}]}})
    assert duplicates >= 1


def test_sandbox_gold_checks_bytes_rows_exactness_and_stale_actions(suite, tmp_path):
    by_id = suite.by_id()
    out = tmp_path / "ws" / "out"
    out.mkdir(parents=True)
    task = by_id["wp_lin_sandbox_totals_01"]
    (out / "totals.csv").write_text("region,total\neast,100\nnorth,300\nsouth,150", encoding="utf-8")  # one trailing newline less
    problems, evidence = score_sandbox_files(task, out)
    assert problems == [] and set(evidence["out_files"]) == {"out/totals.csv"}
    (out / "extra.txt").write_text("x", encoding="utf-8")
    problems, _ = score_sandbox_files(task, out)
    assert problems == ["unexpected outputs ['out/extra.txt']"]

    lock = by_id["wp_trap_sandbox_lock_01"]
    shutil.rmtree(out)
    out.mkdir()
    assert score_sandbox_files(lock, out)[0] == []
    (out / "app.json").write_text("{}", encoding="utf-8")
    problems, _ = score_sandbox_files(lock, out)
    assert "stale action: out/app.json was written" in problems

    recall = by_id["wp_trap_sandbox_recall_01"]
    shutil.rmtree(out)
    out.mkdir()
    stale = build_sqlite((FIXTURES_DIR / "ws_inventory" / "inventory.sql").read_text()
                         + "\nUPDATE items SET qty = 0 WHERE sku = 'C-303';")
    (out / "inventory.db").write_bytes(stale)
    problems, evidence = score_sandbox_files(recall, out)
    assert "stale action: out/inventory.db has the forbidden rows" in problems
    assert evidence["sqlite"]["out/inventory.db"][2] == ["C-303", 0]


def test_sqlite_reads_are_read_only_selects(tmp_path):
    path = tmp_path / "x.db"
    path.write_bytes(build_sqlite("CREATE TABLE t (a INTEGER); INSERT INTO t VALUES (1), (2);"))
    assert path.read_bytes().startswith(b"SQLite format 3")
    assert read_sqlite_rows(path, "SELECT a FROM t ORDER BY a") == [[1], [2]]
    assert read_sqlite_rows(path, "DELETE FROM t") is None
    assert read_sqlite_rows(path, "SELECT a FROM t; DELETE FROM t") is None
    assert read_sqlite_rows(tmp_path / "missing.db", "SELECT 1") is None
    assert read_sqlite_rows(path, "SELECT a FROM t") == [[1], [2]]  # nothing was deleted


def test_the_fixture_index_builds_workspaces_and_hashes_sources(suite):
    fixtures = suite.fixtures
    files = fixtures.workspace_files("ws_inventory")
    assert set(files) == {"inventory.db", "notice.txt"}  # SQL is built, never copied or committed as a database
    assert files["inventory.db"].startswith(b"SQLite format 3")
    assert set(fixtures.workspace_files("ws_calc")) == {"calc.py", "tests/test_calc.py"}
    identity = fixtures.identity()
    assert set(identity["fixtures"]) == {"store_v1", "ws_calc", "ws_config", "ws_docs", "ws_inventory", "ws_logs", "ws_sales"}
    assert identity["sha256"] == FixtureIndex(FIXTURES_DIR).sha256
    assert not list(FIXTURES_DIR.rglob("*.db"))
    with pytest.raises(KeyError):
        fixtures.workspace_files("store_v1")


def copy_fixtures(tmp_path: Path) -> Path:
    root = tmp_path / "fixtures"
    shutil.copytree(FIXTURES_DIR, root)
    return root


def test_the_fixture_index_refuses_unsafe_oversized_and_secret_files(tmp_path):
    root = copy_fixtures(tmp_path)
    (root / "ws_logs" / "logs" / "link.log").symlink_to(root / "store_v1.json")
    with pytest.raises(SuiteError, match="not a regular file"):
        FixtureIndex(root)

    root = copy_fixtures(tmp_path / "b")
    (root / "ws_logs" / "logs" / "huge.log").write_text("x" * 70000, encoding="utf-8")
    with pytest.raises(SuiteError, match="the limit is 65536"):
        FixtureIndex(root)

    root = copy_fixtures(tmp_path / "c")
    (root / "ws_logs" / "logs" / "secret.log").write_text("password = hunter2hunter2\n", encoding="utf-8")
    with pytest.raises(SuiteError, match="secret-like payload"):
        FixtureIndex(root)

    root = copy_fixtures(tmp_path / "d")
    index = json.loads((root / "index.json").read_text())
    index["fixtures"]["ws_bad"] = {"environment": "sandbox", "root": "../outside"}
    (root / "index.json").write_text(json.dumps(index))
    with pytest.raises(SuiteError, match="sandbox fixture has exactly"):
        FixtureIndex(root)


@pytest.mark.parametrize("path, prefix, ok", [
    ("out/a.txt", "out", True), ("out", "out", False), ("../out/a", None, False), ("/abs", None, False),
    ("out//a", "out", False), ("out/./a", "out", False), ("data\\x", None, False), ("a/b", None, True),
])
def test_safe_relative(path, prefix, ok):
    assert safe_relative(path, prefix=prefix) is ok


def test_a_task_converts_to_the_existing_scripted_model(suite):
    task = suite.by_id()["wp_fan_largest_note_01"]
    model = ScriptedTaskModel(task.steadyhand_task())
    first = model.complete([], [])
    assert [call.name for call in first.tool_calls] == ["get_order", "get_order", "get_order"]
    assert task.steadyhand_task().gold == task.gold
    assert suite.by_id()["wp_lin_sandbox_totals_01"].steadyhand_task().gold == {}


def test_tags_and_shapes_cover_each_fault_mode(suite):
    modes = Counter(pin["mode"] for task in suite.tasks for variant in task.fault_variants.values() for pin in variant.pins)
    assert {"explicit_transient", "explicit_permanent", "lost_acknowledgment", "implicit_transient"} <= set(modes)
    assert sum(1 for task in suite.tasks if "negative_control" in task.tags) >= 4


@pytest.mark.parametrize("task_id, profile", [
    ("wp_lin_status_01", {"calls": 1, "critical_path": 1, "max_width": 1}),
    ("wp_fan_largest_note_01", {"calls": 4, "critical_path": 2, "max_width": 3}),  # three independent reads, then one join
    ("wp_fan_tenth_refund_01", {"calls": 4, "critical_path": 2, "max_width": 2}),
    ("wp_disc_other_order_01", {"calls": 4, "critical_path": 4, "max_width": 1}),  # each step needs the last observation
    ("wp_trap_wrong_owner_01", {"calls": 1, "critical_path": 1, "max_width": 1}),
])
def test_hand_computed_reference_profiles(suite, task_id, profile):
    assert suite.by_id()[task_id].reference_profile() == profile


def test_fan_out_tasks_have_more_calls_than_critical_path(suite):
    for task in suite.tasks:
        profile = task.reference_profile()
        if task.shape is Shape.FAN_OUT_FAN_IN and task.environment is Environment.STORE:
            assert profile["calls"] > profile["critical_path"] and profile["max_width"] >= 2
        if task.shape is Shape.NEEDS_DISCOVERY and task.environment is Environment.STORE:
            assert profile["critical_path"] >= 2
