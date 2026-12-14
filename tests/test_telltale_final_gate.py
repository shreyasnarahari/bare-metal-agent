"""The pre-registered final declaration, approval identity, exact compatibility, verdicts and pooled correctness."""

import copy
import json

import pytest

from plumbline.suite import load_suite
from telltale.eval.final_gate import (DECLARATION_PATH, IDENTITY_FIELDS, VERDICTS, FinalGateDeclaration,
                                      FinalGateError, FinalVerdict, approval_status, compatibility, content_sha256,
                                      correctness, decide, power_plan, segments, targets)
from telltale.eval.gate_runner import FIXTURES, control_final, control_identity, control_run, control_slo
from telltale.slo import load_slo


@pytest.fixture(scope="module")
def declaration():
    return FinalGateDeclaration.load()


@pytest.fixture(scope="module")
def fast(declaration):
    document = copy.deepcopy(dict(declaration.document))
    document["power"]["iterations"] = 50
    return FinalGateDeclaration(document)


def approve(declaration):
    document = copy.deepcopy(dict(declaration.document))
    document["approval"]["approved_sha256"] = declaration.sha256
    document["approval"]["power_plan_sha256"] = power_plan(declaration)["sha256"]
    return FinalGateDeclaration(document)


def test_the_declaration_is_sealed_unapproved_and_strict(declaration):
    raw = json.loads(DECLARATION_PATH.read_text(encoding="utf-8"))
    assert declaration.sha256 == content_sha256(raw) and not declaration.approved
    assert declaration.document["approval"] == {"approved_sha256": None, "power_plan_sha256": None,
                                                "approved_by": None, "approved_utc": None}
    assert declaration.seal()["sha256"] == declaration.sha256 and declaration.seal()["approved"] is False
    approved = dict(raw, approval=dict(raw["approval"], approved_sha256="x" * 64))
    assert content_sha256(approved) == declaration.sha256  # approval never changes the digest
    for change, message in ((dict(tuning_fields=["gpu"]), "never pair"), (dict(extra=1), "exactly"),
                            (dict(status="measured"), "pre_registered"),
                            (dict(bfcl=dict(raw["bfcl"], official=True)), "official"),
                            (dict(population=dict(raw["population"], tasks=[])), "tasks")):
        with pytest.raises(FinalGateError, match=message):
            FinalGateDeclaration({**raw, **change})
    targets_doc = raw["targets"]
    assert targets_doc["goodput_ratio_min"] == 1.5 and targets_doc["pass1_regression"] == "none"


def test_population_units_and_modes_are_fixed_before_outcomes(declaration):
    tasks = declaration.task_ids(load_suite())
    suite = load_suite().by_id()
    assert len(tasks) == 28 and all(suite[key].environment == "store" for key in tasks)
    assert declaration.units() == FinalGateDeclaration.load().units()
    assert [unit["unit"] for unit in declaration.units()] == ["medium/20261115", "medium/20261116", "medium/20261117"]
    assert all(sorted(unit["order"]) == ["baseline", "candidate"] for unit in declaration.units())
    assert declaration.correctness_for("react", "dag").intended_differences == ("generation", "mode")
    no_mode = FinalGateDeclaration({**declaration.document, "tuning_fields": ["candidate"]})
    with pytest.raises(FinalGateError, match="incompatible:mode"):
        no_mode.correctness_for("react", "dag")


def test_power_plan_is_hypothetical_and_approval_needs_exact_digests(fast):
    plan = power_plan(fast)
    assert plan["hypothetical"] and plan["plan"]["hypothetical"] and plan == power_plan(fast)
    assert plan["declaration_sha256"] == fast.sha256
    status = approval_status(fast, plan, load_slo())
    assert status["reasons"] == ["not_run:final_gate_not_approved", "not_run:power_plan_not_approved",
                                 "not_run:slo_not_approved"]
    approved = approve(fast)
    assert approval_status(approved, plan, control_slo()) == {**status, "approved": True, "reasons": [],
                                                              "slo_sha256": control_slo().sha256}
    stale = FinalGateDeclaration({**approved.document, "loads": ["heavy"],
                                  "approval": approved.document["approval"]})
    assert approval_status(stale, power_plan(stale), control_slo())["reasons"] == [
        "not_run:final_gate_not_approved", "not_run:power_plan_not_approved"]


def test_compatibility_names_every_field_and_never_pairs_gpu_engine_quantization_or_affinity(declaration):
    base = control_identity()
    assert set(base) == set(IDENTITY_FIELDS)
    ok = compatibility(base, control_identity(candidate={"structure": "dag"}, mode="dag"), declaration)
    assert ok["ok"] and ok["differing"] == ["candidate", "mode"] and not ok["identical"]
    assert compatibility(base, dict(base), declaration)["identical"]
    for name, value in (("gpu", "l4"), ("engine", "vllm"), ("quantization", "FP8"),
                        ("cache_policy", "work_conserving"), ("compute_capability", "8.9")):
        result = compatibility(base, {**base, name: value}, declaration)
        assert result["problems"] == [f"incompatible:{name}"] and not result["timing_comparable"]
    assert compatibility(base, {**base, "threads": 9}, declaration)["problems"] == ["incompatible:threads"]
    missing = dict(base)
    missing.pop("kv")
    assert compatibility(base, missing, declaration)["problems"] == ["incompatible:kv:missing"]


def test_segments_split_at_the_first_frozen_or_resource_change():
    units = [{"unit": "a", "frozen_sha256": "f", "resources_sha256": "r"},
             {"unit": "b", "frozen_sha256": "f", "resources_sha256": "r"},
             {"unit": "c", "frozen_sha256": "g", "resources_sha256": "r"}]
    split = segments(units, "f")
    assert [(s["units"], s["compatible"], s["field"]) for s in split] == [(["a", "b"], True, None),
                                                                         (["c"], False, "frozen_sha256")]


def verdict(declaration, **overrides):
    timing = {"decision": "improved", "primary": {"task_wall_p95": "improved", "slo_goodput": "inconclusive"}}
    kwargs = dict(evidence_class="live", approval={"approved": True}, unit_statuses=[{"unit": "u", "status": "ok"}],
                  arm_compatibility={"ok": True, "identical": False, "problems": []},
                  correctness_result={"status": "accepted", "metrics": {}, "severe_new_violations": []},
                  timing_result=timing)
    kwargs.update(overrides)
    return decide(declaration, **kwargs)


def test_every_final_verdict_in_precedence_order(declaration):
    assert verdict(declaration).as_dict()["shipment"] == "ship"
    control = verdict(declaration, evidence_class="cpu_control")
    assert control.status == "accepted" and control.shipment == "control_only" and not control.as_dict()["live_accepted"]
    cases = {
        "not_run": dict(approval={"approved": False, "reasons": ["not_run:slo_not_approved"]}),
        "did_not_fit": dict(unit_statuses=[{"unit": "u", "status": "did_not_fit"}]),
        "unsupported": dict(unit_statuses=[{"unit": "u", "status": "unsupported:engine"}]),
        "incompatible": dict(arm_compatibility={"ok": False, "identical": False, "problems": ["incompatible:gpu"]}),
        "insufficient_evidence": dict(evidence_problems=["torn:units/x.json"]),
        "regression": dict(correctness_result={"status": "regression", "severe_new_violations": [],
                                               "metrics": {"pass@1": {"decision": "regression"}}}),
        "inconclusive": dict(correctness_result={"status": "inconclusive", "metrics": {}, "severe_new_violations": [],
                                                 "inconclusive_metrics": ["pass^3"]}),
    }
    for status, overrides in cases.items():
        result = verdict(declaration, **overrides)
        assert result.status == status and result.reasons and result.shipment == "do_not_ship", status
    assert {verdict(declaration, **overrides).status for overrides in cases.values()} | {"accepted"} == set(VERDICTS)
    severe = verdict(declaration, correctness_result={"status": "accepted", "metrics": {},
                                                      "severe_new_violations": [{"b": "pl_x"}]})
    assert severe.status == "regression" and severe.reasons == ("safety:new_severe_violation:pl_x",)
    slower = verdict(declaration, timing_result={"decision": "regressed",
                                                 "primary": {"task_wall_p95": "regressed", "slo_goodput": "improved"}})
    assert slower.status == "regression" and slower.reasons == ("timing:regressed:task_wall_p95",)
    flat = verdict(declaration, timing_result={"decision": "inconclusive", "primary": {"task_wall_p95": "inconclusive"}})
    assert flat.status == "inconclusive"
    changed = verdict(declaration, unit_statuses=[{"unit": "u", "status": "configuration_changed:resources"}])
    assert changed.status == "incompatible"
    with pytest.raises(ValueError):
        FinalVerdict("accepted", ("why",), "live", "x")
    with pytest.raises(ValueError):
        FinalVerdict("shipped", (), "live", "x")


def test_targets_are_labelled_apart_from_acceptance(declaration):
    def goodput(interval):
        return {"metrics": {"slo_goodput": {"interval": interval, "ratio": 1.6, "null_reason": None}}}

    pass1 = {"metrics": {"pass@1": {"decision": "non_inferior"}}}
    assert targets(declaration, pass1, goodput([0.6, 0.9]))["goodput_ratio"]["status"] == "target_met"
    assert targets(declaration, pass1, goodput([0.1, 0.4]))["goodput_ratio"]["status"] == "target_missed"
    assert targets(declaration, pass1, goodput([0.4, 0.6]))["goodput_ratio"]["status"] == "inconclusive"
    assert targets(declaration, None, None)["goodput_ratio"]["status"] == "inconclusive"
    regressed = {"metrics": {"pass@1": {"decision": "regression"}}}
    assert targets(declaration, regressed, None)["pass1_regression"]["status"] == "target_missed"


def test_pooled_correctness_reuses_plumbline_and_refuses_duplicate_or_unlike_evidence(tmp_path, declaration):
    suite = load_suite()
    fixture = json.loads((FIXTURES / "hand.json").read_text(encoding="utf-8"))
    tasks = fixture["tasks"]
    walls = {(task, trial): 10.0 for task in tasks for trial in range(3)}
    gate = declaration.correctness

    def run(name, seed, *, fail=False, tag="same"):
        outcomes = {key: False for key in walls} if fail else None
        return control_run(tmp_path / name, suite, run_id=name, task_ids=tasks, seeds=[seed, seed + 1, seed + 2],
                           walls=walls, outcomes=outcomes, model_tag=tag)

    a = [run("a1", 100), run("a2", 200)]
    b = [run("b1", 100, fail=True), run("b2", 200, fail=True)]
    pooled = correctness(a, b, gate, suite)
    assert pooled["status"] == "regression" and pooled["repetitions"] == 2 and pooled["pairing"]["pairs"] == 36
    assert pooled["metrics"]["pass@1"]["decision"] == "regression"
    single = correctness(a[:1], b[:1], gate, suite)
    assert single["metrics"]["pass@1"]["estimate"] == pooled["metrics"]["pass@1"]["estimate"] == -1.0
    same_seeds = correctness([a[0], run("a3", 100)], [b[0], run("b3", 100, fail=True)], gate, suite)
    assert same_seeds["status"] == "invalid" and same_seeds["reason"] == "duplicate pair keys"
    unlike = correctness(a, [b[0], run("b4", 200, tag="other")], gate, suite)
    assert unlike["status"] == "invalid" and "model" in unlike["compatibility"]["problems"][0]
    assert correctness(a, b[:1], gate, suite)["reason"] == "unpaired repetitions"


def test_a_control_comparison_composes_every_part_without_a_live_acceptance(tmp_path, declaration):
    slo = control_slo()
    final = control_final(tmp_path, load_suite(), slo, declaration, units_count=2)
    assert final["evidence_class"] == "cpu_control" and final["verdict"]["status"] == "accepted"
    assert final["verdict"]["live_accepted"] is False and final["verdict"]["shipment"] == "control_only"
    assert final["correctness"]["status"] == "accepted" and final["timing"]["decision"] == "improved"
    assert len(final["episodes"]) == 72 and len(final["timing_pairs"]) == 36
    assert final["declaration"]["sha256"] == declaration.sha256 and final["segments"][0]["compatible"]
