"""Part 3 sealed release declaration: exact fields, digest without approvals, approval reasons, scopes, the seeded
A/B order, the hypothetical power plan and the generated operations declarations."""

from __future__ import annotations

import copy
import json

import pytest
from telltale.slo import load_slo

from keystone.eval.part3 import control_declaration, control_slo, render_alerts, runbook_coverage
from keystone.release.declaration import (
    DECLARATION_PATH,
    DeclarationError,
    ReleaseDeclaration,
    approval_status,
    content_sha256,
)
from keystone.release.power import power_plan, render_power_plan
from keystone_support import ROOT, suite


def document():
    return json.loads(DECLARATION_PATH.read_text(encoding="utf-8"))


def test_the_committed_declaration_is_sealed_unapproved_and_matches_the_suite_exactly():
    declaration = ReleaseDeclaration.load()
    assert declaration.document["status"] == "pre_registered" and declaration.document["version"] == 1
    assert not declaration.approved and not declaration.candidate_declared
    assert declaration.check_suite(suite()) == {"suite_sha256": suite().sha256, "development": 56, "heldout": 24}
    ids = declaration.task_ids("quick")
    assert len(ids["development"]) == 20 and ids["heldout"] == [] and set(ids["development"]) <= set(
        declaration.task_ids()["development"])
    assert declaration.gate.alpha == 0.05 and {m.name: m.margin for m in declaration.gate.metrics} == {
        "pass@1": 0.02, "pass^3": 0.05, "violation_rate": 0.02}
    assert declaration.document["quality"]["interval_drop_check"]["max_drop"] == 0.05
    assert all(declaration.document["public"][name]["official"] is False for name in ("bfcl", "tau2", "agentdojo"))


def test_the_digest_excludes_only_the_approval_block_and_approval_never_comes_from_code():
    value = document()
    base = content_sha256(value)
    value["approval"]["approved_by"] = "someone"
    assert content_sha256(value) == base
    value["population"]["trials"] = 4
    assert content_sha256(value) != base
    before = DECLARATION_PATH.read_bytes()
    declaration = ReleaseDeclaration.load()
    reasons = approval_status(declaration, load_slo(), power_plan(declaration))["reasons"]
    assert reasons == ["not_run:candidate_identity_not_declared", "not_run:release_declaration_not_approved",
                       "not_run:power_plan_not_approved", "not_run:slo_not_approved"]
    assert DECLARATION_PATH.read_bytes() == before


def test_a_control_approved_copy_needs_every_digest_and_a_changed_field_invalidates_it():
    slo = control_slo(load_slo())
    approved, plan = control_declaration(ReleaseDeclaration.load(), slo)
    assert approval_status(approved, slo, plan) == {**approval_status(approved, slo, plan), "approved": True, "reasons": []}
    stale = copy.deepcopy(dict(approved.document))
    stale["order"]["seed"] += 1
    changed = ReleaseDeclaration(stale)
    reasons = approval_status(changed, slo, power_plan(changed))["reasons"]
    assert "not_run:release_declaration_not_approved" in reasons and "not_run:power_plan_not_approved" in reasons
    assert approval_status(approved, load_slo(), plan)["reasons"] == ["not_run:slo_not_approved"]


@pytest.mark.parametrize("edit, pointer", [
    (lambda d: d["quality"].__setitem__("observed", 0.9), "/quality/observed"),
    (lambda d: d["candidate"].__setitem__("bundle_sha256", "nope"), "/candidate/bundle_sha256"),
    (lambda d: d["population"].__setitem__("heldout", d["population"]["development"][:1]), "/population"),
    (lambda d: d["scopes"]["quick"].__setitem__("can_accept", True), "/scopes/quick"),
    (lambda d: d["scopes"]["quick"].__setitem__("tasks", d["scopes"]["quick"]["tasks"][:19]), "/scopes/quick"),
    (lambda d: d["arms"]["intended_differences"]["day9"].append("gpu"), "/arms/intended_differences/day9"),
    (lambda d: d["public"]["bfcl"].__setitem__("official", True), "/public/bfcl/official"),
    (lambda d: d["drills"].__setitem__("required", ["D1"]), "/drills/required"),
    (lambda d: d["performance"]["goodput"].__setitem__("comparator", "day1"), "/performance/goodput"),
    (lambda d: d.__setitem__("extra", 1), ""),
])
def test_every_broken_rule_is_refused_with_its_pointer(edit, pointer):
    value = document()
    edit(value)
    with pytest.raises(DeclarationError) as error:
        ReleaseDeclaration(value)
    assert error.value.pointer == pointer


def test_a_suite_mismatch_names_the_first_differing_field():
    value = document()
    value["population"]["development"] = list(reversed(value["population"]["development"]))
    with pytest.raises(DeclarationError) as error:
        ReleaseDeclaration(value).check_suite(suite())
    assert (error.value.code, error.value.pointer) == ("incompatible:population", "/population/development")


def test_the_seeded_ab_order_is_fixed_before_outcomes_and_reproducible():
    declaration = ReleaseDeclaration.load()
    rounds = declaration.rounds()
    assert rounds == declaration.rounds() and [item["trial"] for item in rounds] == [0, 1, 2]
    assert all(sorted(item["order"]) == ["baseline", "candidate"] for item in rounds)
    assert len({tuple(item["order"]) for item in rounds}) == 2  # the seed alternates the first arm


def test_the_power_plan_is_hypothetical_digest_bound_and_never_an_observation():
    declaration = ReleaseDeclaration.load()
    plan = power_plan(declaration)
    assert plan["hypothetical"] is True and plan["plan"]["hypothetical"] is True
    assert plan["declaration_sha256"] == declaration.sha256 and plan == power_plan(declaration)
    assert "Hypothetical only" in render_power_plan(plan)
    assert {row["tasks"] for row in plan["plan"]["grid"]} == {20, 40, 80}


def test_operations_alerts_are_generated_from_the_declaration_and_the_runbook_covers_every_failure():
    assert (ROOT / "ops" / "alerts.yml").read_text(encoding="utf-8") == render_alerts()
    assert "Targets only" in render_alerts() and "runbook: ops/RUNBOOK.md#d4-disk-full" in render_alerts()
    assert runbook_coverage() == {"ok": True, "missing": [], "symptom_check_action": True}
    declaration = json.loads((ROOT / "evaluation" / "data" / "keystone_slo_alerts_v1.json").read_text())
    assert declaration["status"] == "targets_only" and declaration["slo"]["requires_approval"] is True
