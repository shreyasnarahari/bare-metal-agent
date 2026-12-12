"""The reviewed holdout and the pre-registered gate: every assignment, evaluation-id ineligibility, review-required ids,
semantic family rules and quarantine, stable public roles, gate margins and directions, and refusals of edited files."""

from __future__ import annotations

import copy
import functools
import json
from collections import Counter
from pathlib import Path

import pytest

from plumbline.compare import GateConfig
from whetstone.holdouts import (
    UNMAPPED,
    GateError,
    HoldoutError,
    eligible_ids,
    held_out_tasks,
    load_gate,
    load_holdout,
    validate_gate,
    validate_holdout,
)
from whetstone.types import check_reason_code

ROOT = Path(__file__).resolve().parent.parent
HOLDOUT_PATH = ROOT / "evaluation" / "data" / "whetstone_holdout_v1.json"
GATE_PATH = ROOT / "evaluation" / "data" / "whetstone_gate_v1.json"
ROWS = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "contract" / "public_rows.json").read_text())["rows"]


@functools.lru_cache(maxsize=1)
def holdout():
    return load_holdout(HOLDOUT_PATH)


@functools.lru_cache(maxsize=1)
def core():
    from plumbline.suite import load_suite

    return load_suite()


def edited(tmp_path, path, change, name="edited.json"):
    value = json.loads(path.read_text())
    change(value)
    target = tmp_path / name
    target.write_text(json.dumps(value, indent=2) + "\n")
    return target


def test_the_holdout_validates_against_the_repository_with_three_of_eight_families_held_out():
    summary = validate_holdout(holdout())
    assert summary["passed"] and summary["families"] == 8
    assert summary["held_out"] == ["sandbox.data_and_code", "store.refunds", "store.refusal_traps"]
    assert summary["held_fraction"] == 0.375 >= holdout().document["review"]["minimum_fraction"] == 0.3
    assert summary["evaluation_ids"] == 45 and summary["review_required"] == 60
    assert summary["store_rule_rederived"] == 28 and summary["sandbox_by_review"] == 8
    assert summary["held_out_evaluation_tasks"] == 14  # 13 Plumbline tasks plus one held-out Switchboard addition
    assert holdout().identity()["schema_holdout"] == summary["held_out"]


def test_every_family_assignment_matches_the_reviewed_clusters():
    families = holdout().families
    for task in core().tasks:
        assert task.task_id in families[task.cluster]["tasks"]
        assert holdout().task_family[task.task_id] == task.cluster
    roles = {name: family["role"] for name, family in families.items()}
    assert roles == {"sandbox.data_and_code": "holdout", "sandbox.file_reports": "train", "store.cancellations": "train",
                     "store.no_write_checks": "train", "store.notes": "train", "store.refunds": "holdout",
                     "store.refusal_traps": "holdout", "store.tickets": "train"}
    assert holdout().document["evaluation_family_assignments"] == {
        "wp_sb_mixed_join": "store.tickets", "wp_sb_parallel_orders": "store.no_write_checks",
        "wp_sb_tool_crosscheck": "store.refunds", "wp_sb_travel_chain": "store.tickets"}
    assert held_out_tasks(holdout(), ["wp_lin_refund_01", "wp_lin_status_01", "wp_trap_wrong_owner_01"]) == [
        "wp_lin_refund_01", "wp_trap_wrong_owner_01"]


def test_no_evaluation_episode_is_ever_eligible_for_training():
    plan = holdout()
    for suite, value in plan.document["evaluation_suites"].items():
        for task_id in value["task_ids"]:
            status, reason = plan.training_eligibility(task_id)
            assert status == "ineligible" and reason.startswith("evaluation_episode:") and suite in reason
    # Every task of the 36-task suite, held-out family or not, is evaluation-only.
    assert eligible_ids(plan, [task.task_id for task in core().tasks])["eligible"] == []
    for task_id in plan.review_ids:
        assert plan.training_eligibility(task_id) == ("ineligible", "requires_review:steadyhand_overlap")
    assert plan.training_eligibility("xlam_000123") == ("eligible", None)
    assert check_reason_code("evaluation_episode:plumbline_core_v1+waypoint_tasks_v1")
    assert check_reason_code(UNMAPPED) and check_reason_code("requires_review:steadyhand_overlap")


def test_the_semantic_family_rule_maps_operations_and_quarantines_anything_uncertain():
    plan = holdout()
    for row in ROWS:
        assert plan.family_for(row["operations"], refused=row["refused"]) == row["family"], row["source_id"]
    # A renamed tool maps to the same semantic class, so it cannot move a row to another family.
    renamed = {"refund_payment_v2": "payment.refund", "issue_refund": "payment.refund"}
    assert {plan.family_for({renamed[name]}) for name in renamed} == {"store.refunds"}
    assert plan.family_for({"payment.refund"}, refused={"payment.refund"}) == UNMAPPED
    assert plan.family_for(set(), refused={"order.cancel", "payment.refund"}) == "store.refusal_traps"


def test_public_roles_are_stable_by_source_id_and_held_out_families_are_never_train():
    plan = holdout()
    counts = {family: Counter(plan.public_role("synthetic", f"row-{index:05d}", family) for index in range(2000))
              for family in plan.families}
    for family, roles in counts.items():
        if family in plan.held_out:
            assert roles["train"] == 0 and roles["validation"] > 800 and roles["test"] > 800
        else:
            assert roles["train"] > 1400 and roles["validation"] > 100 and roles["test"] > 100
    # Paraphrasing the query changes no input of the assignment: the same source id gives the same role.
    assert plan.public_role("synthetic", "row-00042", "store.tickets") == plan.public_role("synthetic", "row-00042",
                                                                                          "store.tickets")
    assert plan.public_bucket("synthetic", "row-00042") != plan.public_bucket("synthetic_b", "row-00042")
    assert plan.public_role("synthetic", "row-1", UNMAPPED) == UNMAPPED
    assert plan.public_role("synthetic", "row-1", "weather.lookups") == UNMAPPED
    with pytest.raises(ValueError, match="stable source id"):
        plan.public_role("synthetic", "", "store.tickets")


def test_edited_holdouts_are_refused_at_their_field(tmp_path):
    def fewer(value):
        value["families"]["store.refunds"]["role"] = "train"
        value["schema_holdout"].remove("store.refunds")

    with pytest.raises(HoldoutError, match="below 30%"):
        load_holdout(edited(tmp_path, HOLDOUT_PATH, fewer))

    def mismatch(value):
        value["schema_holdout"] = ["store.refunds"]

    with pytest.raises(HoldoutError, match="schema_holdout"):
        load_holdout(edited(tmp_path, HOLDOUT_PATH, mismatch))

    def drifted(value):
        value["evaluation_suites"]["waypoint_tasks_v1"]["file_sha256"] = "0" * 64

    with pytest.raises(HoldoutError) as raised:
        validate_holdout(load_holdout(edited(tmp_path, HOLDOUT_PATH, drifted)))
    assert raised.value.field == "evaluation_suites.waypoint_tasks_v1.file_sha256"

    def dropped(value):
        value["evaluation_suites"]["plumbline_core_v1"]["task_ids"].remove("wp_lin_status_01")

    with pytest.raises(HoldoutError) as raised:
        validate_holdout(load_holdout(edited(tmp_path, HOLDOUT_PATH, dropped)))
    assert raised.value.field == "evaluation_suites.plumbline_core_v1.task_ids"

    def moved(value):
        tasks = value["families"]["store.refunds"]["tasks"]
        tasks.remove("wp_lin_refund_01")
        value["families"]["store.notes"]["tasks"] = sorted(value["families"]["store.notes"]["tasks"] + ["wp_lin_refund_01"])

    with pytest.raises(HoldoutError) as raised:
        validate_holdout(load_holdout(edited(tmp_path, HOLDOUT_PATH, moved)))
    assert raised.value.field.startswith("families.")

    def rule(value):
        value["family_rule"]["effect_precedence"] = [["ticket.update_status", "store.tickets"]] + value["family_rule"]["effect_precedence"]

    with pytest.raises(HoldoutError) as raised:
        validate_holdout(load_holdout(edited(tmp_path, HOLDOUT_PATH, rule)))
    assert raised.value.field.startswith("family_rule:")

    def unexpected(value):
        value["extra"] = True

    with pytest.raises(HoldoutError, match="unexpected"):
        load_holdout(edited(tmp_path, HOLDOUT_PATH, unexpected))


def test_the_gate_is_preregistered_against_the_holdout_with_exact_margins_and_directions():
    gate = load_gate(GATE_PATH)
    summary = validate_gate(gate, holdout())
    assert summary["primary"] == {"baseline": "base8b-nothink-grammar", "candidate": "tuned4b-selected", "mode": "react",
                                  "condition": "clean", "trials": 5}
    assert summary["metrics"] == {"pass@1": {"direction": "higher_is_better", "margin": 0.01},
                                  "pass^3": {"direction": "higher_is_better", "margin": 0.01},
                                  "pass^5": {"direction": "higher_is_better", "margin": 0.01},
                                  "violation_rate": {"direction": "lower_is_better", "margin": 0.0}}
    primary = gate.primary_config()
    assert isinstance(primary, GateConfig) and primary.sha256 == gate.document["primary"]["gate"]["gate_sha256"]
    assert primary.multiple_comparison == "holm" and primary.cluster_rule == "suite_cluster"
    family = gate.family_config()
    assert family.sha256 == gate.document["secondary_family"]["gate"]["gate_sha256"]
    assert sorted(gate.document["secondary_family"]["families"]) == sorted(holdout().families)
    assert summary["public"] == ["bfcl_irrelevance", "when2call_abstention"]
    assert gate.document["latency"]["target_ratio"] == 1.5 and summary["latency"] == "target_not_ship_assumption"
    assert gate.document["holdout"]["file_sha256"] == holdout().file_sha256
    assert gate.identity()["primary_gate_sha256"] == primary.sha256


@pytest.mark.parametrize("change, field", [
    (lambda v: (v["primary"]["gate"]["metrics"][0].update(margin=0.05), v["primary"]["gate"].pop("gate_sha256")),
     "primary.gate.metrics"),
    (lambda v: v["primary"].update(trials=8), "primary.trials"),
    (lambda v: v["primary"].update(mode="dag"), "primary.mode"),
    (lambda v: v["holdout"].update(file_sha256="0" * 64), "holdout"),
    (lambda v: v["secondary_family"].update(correction="none"), "secondary_family.correction"),
    (lambda v: v["public"][0].update(max_drop=0.02), "public"),
    (lambda v: v["latency"].update(status="ship_assumption"), "latency"),
    (lambda v: v["forbidden_evidence"].remove("web_search"), "forbidden_evidence"),
    (lambda v: v["decision_rules"].pop(0), "decision_rules"),
    (lambda v: v["secondary_modes"].pop(), "secondary_modes"),
])
def test_edited_gates_are_refused_at_their_field(tmp_path, change, field):
    gate = load_gate(edited(tmp_path, GATE_PATH, change))
    with pytest.raises(GateError) as raised:
        validate_gate(gate, holdout())
    assert raised.value.field.startswith(field)


def test_an_inconsistent_embedded_gate_hash_is_refused(tmp_path):
    def tampered(value):
        value["primary"]["gate"]["alpha"] = 0.1

    with pytest.raises(GateError, match="gate_sha256"):
        validate_gate(load_gate(edited(tmp_path, GATE_PATH, tampered)), holdout())
    document = copy.deepcopy(dict(load_gate(GATE_PATH).document))
    assert document["primary"]["ship_rule"].startswith("ship only when")
