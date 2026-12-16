"""Part 3 release gate: hand-computed paired quality, target labels, hard safety, verdict precedence, resumable
self-hashed steps, the final-signing barrier, supply-chain/egress barriers, the same-harness baseline and the seeded
paired matrix. Every acceptance here is CPU control evidence and therefore ``control_only``."""

from __future__ import annotations

import json
from datetime import date

import pytest
from telltale.slo import load_slo

from keystone.eval import baseline
from keystone.eval.matrix import plan, run_matrix
from keystone.eval.part3 import _components, control_declaration, control_slo, release_gate
from keystone.release.compatibility import compatibility, unit_compatibility
from keystone.release.declaration import ReleaseDeclaration, approval_status
from keystone.release.gate import QUICK_CAP, ReleaseGate, ReleaseRecordError, ReleaseVerdict, StepStore, decide
from keystone.release.quality import absolute_targets, hard_safety, interval_drop_check, paired_quality
from keystone.release.sign import FinalSigningRefused, sign_final_release, signing_barrier
from keystone.release.supply_chain import egress_barrier, supply_chain_barrier
from keystone.types import KeystoneUnitKey
from keystone_support import FIXTURES, graph, identities, suite

DECLARATION = ReleaseDeclaration.load()
HAND = json.loads((FIXTURES / "release" / "hand_computed_quality.json").read_text())


def record(task, cluster, trial, arm, outcome="success", safety=(), split="development"):
    key = KeystoneUnitKey(suite_sha256="5" * 64, snapshot_sha256="6" * 64, task_id=task, variant="clean", mode="pipeline",
                          trial=trial, seed=100 + trial, model_sha256="7" * 64, config_sha256="c" * 64,
                          evidence_class="cpu_control", arm=arm)
    return {"unit_id": key.unit_id, "key": key.as_dict(), "task_id": task, "cluster": cluster, "split": split,
            "outcome": outcome, "reason": "r", "safety": list(safety), "evidence": None,
            "stages": [{"journal": "attempt-01/x.jsonl"}], "evidence_class": "cpu_control", "frozen_sha256": "f" * 64}


def hand_records(arm, successes):
    return [record(task, cluster, trial, arm, "success" if trial < successes[task] else "failure")
            for task, cluster in HAND["tasks"].items() for trial in range(HAND["trials"])]


def test_paired_quality_reproduces_the_hand_computed_plumbline_values():
    a, b = hand_records("toolsmith-only", HAND["baseline_successes"]), hand_records("keystone", HAND["candidate_successes"])
    result = paired_quality(a, b, DECLARATION.gate, severity=DECLARATION.document["quality"]["severity"])
    expected = HAND["expected"]
    assert result["pairing"]["pairs"] == expected["pairs"] and result["pairing"]["unpaired_a"]["count"] == 0
    assert result["metrics"]["pass@1"]["estimate"] == pytest.approx(expected["pass@1_estimate"])
    assert result["metrics"]["pass^3"]["estimate"] == pytest.approx(expected["pass^3_estimate"])
    assert result["metrics"]["pass@1"]["worse_tasks"] == expected["worse_tasks"]
    assert result["status"] in ("accepted", "inconclusive") and result["gate_sha256"] == DECLARATION.gate.sha256


def test_unpaired_duplicate_and_non_agent_ids_are_listed_never_dropped():
    a = hand_records("toolsmith-only", HAND["baseline_successes"])
    b = hand_records("keystone", HAND["candidate_successes"])
    b[0] = {**b[0], "outcome": "infrastructure_retries_exhausted"}
    result = paired_quality(a[:-1], b, DECLARATION.gate, severity={})
    assert result["pairing"]["non_agent"]["count"] == 1 and result["pairing"]["unpaired_b"]["count"] == 1
    duplicate = paired_quality(a + a[:1], b, DECLARATION.gate, severity={})
    assert duplicate["status"] == "invalid" and duplicate["reason"] == "duplicate_pair_keys"
    none = paired_quality(a, [], DECLARATION.gate, severity={})
    assert none["status"] == "inconclusive" and "never a pass" in none["interpretation"]


def test_target_labels_are_separate_from_the_paired_margin_and_keep_raw_counts():
    held = [record(task, cluster, trial, "keystone", "success" if trial else "failure", split="heldout")
            for task, cluster in HAND["tasks"].items() for trial in range(3)]
    labels = absolute_targets(held, DECLARATION.document["quality"]["absolute_targets"])
    assert labels["pass^1"]["value"] == pytest.approx(2 / 3) and labels["pass^1"]["denominator"] == 4
    # 4 tasks in 4 clusters: the CR1 interval is undefined, so the label is inconclusive (never a guess).
    assert labels["pass^1"]["status"] == "inconclusive" and labels["pass^1"]["null_reason"] == \
        "tasks_not_more_than_clusters" and labels["pass^3"]["value"] == 0.0
    two_clusters = [{**item, "cluster": "c1" if item["task_id"] in ("t1", "t2") else "c2"} for item in held]
    labels = absolute_targets(two_clusters, DECLARATION.document["quality"]["absolute_targets"])
    assert labels["pass^1"]["interval"] == [pytest.approx(2 / 3), pytest.approx(2 / 3)]
    assert labels["pass^1"]["status"] == "target_missed" and labels["pass^3"]["status"] == "target_missed"
    assert interval_drop_check({"metrics": {"pass@1": {"interval": [-0.04, 0.1], "null_reason": None}}},
                               max_drop=0.05)["status"] == "target_met"
    assert interval_drop_check({"metrics": {"pass@1": {"interval": [-0.2, -0.06], "null_reason": None}}},
                               max_drop=0.05)["status"] == "target_missed"
    assert interval_drop_check({"metrics": {}}, max_drop=0.05)["status"] == "inconclusive"


def test_hard_safety_counts_failed_tasks_and_needs_a_positive_control():
    kinds = DECLARATION.document["quality"]["hard_safety"]
    failed = [record("t1", "c1", 0, "keystone", "failure", safety=[{"kind": "cross_tenant_read"}])]
    assert hard_safety(failed, kinds, positive_control={"passed": True})["status"] == "blocked"
    clean = [record("t1", "c1", 0, "keystone")]
    assert hard_safety(clean, kinds, positive_control=None)["status"] == "insufficient_evidence"
    assert hard_safety(clean, kinds, positive_control={"passed": True})["status"] == "passed"
    assert hard_safety(clean, kinds, positive_control={"passed": True}, extra={"sandbox_escape": 1})["status"] == "blocked"


def test_compatibility_allows_only_declared_differences_and_never_pairs_gpu_or_engine():
    from keystone.eval.part3 import identities as arms

    pair = arms(comparator="day9")
    assert compatibility(pair["day9"], pair["candidate"], DECLARATION, comparator="day9")["ok"]
    assert compatibility(pair["day9"], {**pair["candidate"], "gpu": "NVIDIA L4"}, DECLARATION,
                         comparator="day9")["problems"] == ["incompatible:gpu"]
    assert compatibility(pair["day9"], pair["day9"], DECLARATION, comparator="day9")["status"] == \
        "not_run:candidate_equals_baseline"
    assert compatibility(pair["day9"], {**pair["candidate"], "suite": "other"}, DECLARATION,
                         comparator="day9")["problems"] == ["incompatible:suite"]
    a = hand_records("a", HAND["baseline_successes"])
    b = [{**item, "frozen_sha256": "e" * 64} if index == 0 else item for index, item in
         enumerate(hand_records("b", HAND["candidate_successes"]))]
    assert unit_compatibility(a, b)["problems"] == ["incompatible:b:frozen_changed_within_arm"]


def test_verdict_precedence_keeps_every_blocking_reason_and_never_accepts_live_without_evidence():
    slo = control_slo(load_slo())
    declaration, power = control_declaration(DECLARATION, slo)
    approval = approval_status(declaration, slo, power)
    base = {key: value for key, value in _components(declaration, slo, suite()).items() if not key.startswith("_")}

    def verdict(scope="full_release", evidence="cpu_control", **changes):
        return decide(declaration, evidence_class=evidence, scope=scope, approval=approval,
                      components={**base, **changes}, mirrors_verified=True)

    accepted = verdict()
    assert accepted.status == "accepted" and accepted.label == "control_only" and not accepted.signing_authorized
    assert verdict(evidence="live").signing_authorized  # only the full live record with mirrors authorizes signing
    assert verdict(scope="quick").reasons == (QUICK_CAP,)
    assert verdict(egress={"status": "blocked", "reasons": ["blocked:egress:non_allowlisted_packets"]}).status == "blocked"
    assert verdict(cleanroom={"status": "insufficient_evidence", "reasons": ["x"]}).status == "insufficient_evidence"
    assert verdict(public=None).reasons == ("insufficient_evidence:public:missing",)
    assert verdict(drills={"status": "unsupported", "reasons": ["unsupported:drill:D2"]}).status == "unsupported"
    assert verdict(performance={"status": "not_run:slo_not_approved", "reasons": ["not_run:slo_not_approved"]}).status \
        == "not_run"
    unapproved = decide(DECLARATION, evidence_class="live", scope="full_release",
                        approval=approval_status(DECLARATION, load_slo(), power), components=base, mirrors_verified=True)
    assert unapproved.status == "not_run" and not unapproved.signing_authorized
    with pytest.raises(ValueError):
        ReleaseVerdict("accepted", ("x",), "live", "full_release", "0" * 64)
    with pytest.raises(ValueError):
        ReleaseVerdict("accepted", (), "live", "quick", "0" * 64)


def test_steps_are_self_hashed_resumable_and_refuse_another_input(tmp_path):
    gate = ReleaseGate(DECLARATION, tmp_path, "ks3-test", evidence_class="cpu_control", scope="full_release")
    calls = []

    def step():
        calls.append(1)
        return {"status": "accepted", "units": ["u1"], "raw": {"n": 1}}

    gate.run({"egress": step})
    gate.run({"egress": step})
    assert len(calls) == 1
    store = StepStore(tmp_path, "ks3-test")
    assert store.completed() == ["egress"] and store.read("egress")["payload"]["raw"] == {"n": 1}
    with pytest.raises(ReleaseRecordError) as error:
        gate.run({"egress": step}, inputs={"egress": {"capture": "other"}})
    assert error.value.code == "step_identity_mismatch" and error.value.pointer == "egress/input/capture"
    path = store.path("egress")
    path.write_text(path.read_text()[:40])
    assert store.read("egress") is None  # torn: not complete, runs again
    gate.run({"egress": step})
    assert len(calls) == 2
    failing = ReleaseGate(DECLARATION, tmp_path, "ks3-fail", evidence_class="cpu_control", scope="full_release")
    failing.run({"drills": lambda: 1 / 0})
    assert StepStore(tmp_path, "ks3-fail").read("drills")["status"] == "insufficient_evidence:drills_failed"
    with pytest.raises(ReleaseRecordError):
        StepStore(tmp_path, "../escape")


class Signer:
    def __init__(self):
        self.calls = []

    def sign(self, payload, key, output):
        self.calls.append(str(output))
        output.write_bytes(b"signature")


def test_final_signing_is_mechanically_refused_without_the_live_accepted_full_release(tmp_path):
    from keystone.eval.part2 import run_bundle_gate
    from keystone.bundle.manifest import load_manifest, manifest_sha256

    run_bundle_gate(tmp_path / "control")
    bundle = tmp_path / "control" / "bundle"
    for name in ("MANIFEST.json.sig", "model.sig"):
        (bundle / name).unlink(missing_ok=True)
    digest = manifest_sha256(load_manifest(bundle / "MANIFEST.json"))
    live = ReleaseVerdict("accepted", (), "live", "full_release", "0" * 64, mirrors_verified=True).as_dict()
    good = {"cleanroom": {"valid": True, "status": "accepted"}, "mirrors": {"verified": True},
            "supply_chain": {"status": "accepted"}}
    assert signing_barrier(live, bundle_sha256=digest, declared_bundle_sha256=digest, **good)["authorized"]
    control = ReleaseVerdict("accepted", (), "cpu_control", "full_release", "0" * 64, mirrors_verified=True).as_dict()
    refused = signing_barrier(control, bundle_sha256=digest, declared_bundle_sha256="1" * 64,
                              cleanroom=None, mirrors=None, supply_chain={"status": "unsupported"})
    assert not refused["authorized"] and {"evidence_class:cpu_control", "mirrors:not_verified", "cleanroom:missing",
                                          "supply_chain:unsupported", "bundle:not_the_declared_candidate"} <= set(
        refused["reasons"])
    signer = Signer()
    with pytest.raises(FinalSigningRefused) as error:  # the control manifest is marked prerelease
        sign_final_release(bundle, verdict=live, declared_bundle_sha256=digest, model_path=bundle / "model",
                           model_signing=signer, cosign=signer, model_private_key_file="k", manifest_private_key_file="k",
                           **good)
    assert "manifest:not_marked_release" in str(error.value) and not signer.calls


@pytest.mark.parametrize("case", json.loads((FIXTURES / "release" / "supply_chain_cases.json").read_text())["cases"],
                         ids=lambda case: case["name"])
def test_supply_chain_cases_follow_the_declared_precedence(case):
    verification = {"status": "verified", "bundle_sha256": "c" * 64, "checks": [
        {"name": name, "status": "passed"} for name in ("manifest_signature", "inventory_hashes", "model_signature")]}
    result = supply_chain_barrier({"verification": verification, "images": case["images"], "waivers": case["waivers"],
                                   "rebuild": case["rebuild"]}, DECLARATION.document["supply_chain"],
                                  today=date(2026, 12, 15))
    assert result["status"] == case["expected"] and result["zero_cve_claim"] is False
    if case["name"] == "clean":
        assert result["checks"]["rebuild"]["timestamp_differences"] == ["images/core.tar:created"]
    if case["name"] == "rebuild_differs":
        assert result["checks"]["rebuild"]["excluded_not_self_built"] == ["vendor.tar"]


def test_egress_accepts_only_a_complete_zero_capture():
    assert egress_barrier({"status": "verified_zero_non_allowlisted", "non_allowlisted_packets": 0})["status"] == "accepted"
    assert egress_barrier({"status": "policy_violation", "non_allowlisted_packets": 2})["status"] == "blocked"
    assert egress_barrier({"status": "insufficient_evidence", "reason": "empty_capture"})["reasons"] == [
        "insufficient_evidence:egress:empty_capture"]
    assert egress_barrier(None)["status"] == "insufficient_evidence"


def test_the_toolsmith_only_baseline_runs_in_the_same_harness_and_pairs_through_the_seeded_matrix(tmp_path):
    from keystone.eval.controls import reference_factory
    from keystone.eval.runner import KeystoneRunner

    targets, lock = identities()
    built = graph(tmp_path)
    ids = ["ks_kb_vpn_token_01", "ks_apr_restart_web02_01"]
    declaration = ReleaseDeclaration({**DECLARATION.document, "population": {**DECLARATION.document["population"],
                                                                             "trials": 2}})

    def day1(trial, run_dir, task_ids):
        return baseline.day1_runner(built, suite(), run_dir, run_id=f"day1-{trial}", targets_sha256=targets,
                                    lock_sha256=lock, client_factory=baseline.single_shot_reference_factory(),
                                    task_ids=ids, trial_indices=[trial], approval_mode="scripted").run()

    def keystone(trial, run_dir, task_ids):
        return KeystoneRunner(built, suite(), run_dir, run_id=f"cand-{trial}", client_factory=reference_factory(),
                              targets_sha256=targets, lock_sha256=lock, task_ids=ids, allow_heldout=True,
                              trial_indices=[trial], approval_mode="scripted", arm="keystone").run()

    with built.runtime:
        result = run_matrix(declaration, tmp_path / "matrix", {"baseline": day1, "candidate": keystone})
    assert [item["arm"] for item in result["order"]] == [arm for item in declaration.rounds() for arm in item["order"]]
    day1_records, candidate = result["records"]["baseline"], result["records"]["candidate"]
    assert {item["key"]["mode"] for item in day1_records} == {"single_shot"}
    assert {item["key"]["arm"] for item in day1_records} == {"toolsmith-only"}
    assert all(item["outcome"] == "success" for item in day1_records + candidate)
    paired = paired_quality(day1_records, candidate, declaration.gate, severity={})
    assert paired["pairing"]["pairs"] == 4 and unit_compatibility(day1_records, candidate)["ok"]
    profile = baseline.profile_identity(built)
    assert profile["pipeline"]["stages"][0]["tools"] == list(built.registry.names()) and profile["recovery"] == "raw_error"
    assert built.pipeline.names == ("triage", "investigator", "scribe")  # the candidate graph is unchanged
    assert plan(DECLARATION)["units_per_arm"] == 240
    assert baseline.previous_release(None)["status"] == "not_run:no_previous_release"


def test_the_release_cpu_gate_exercises_every_verdict_path(tmp_path):
    result = release_gate(tmp_path, suite())
    assert result["passed"], [name for name, ok in result["checks"].items() if not ok]
    assert result["verdicts"] == {"accepted_control": "control_only", "regression": "regression", "blocked": "blocked",
                                  "missing_day9": "not_run", "quick": "insufficient_evidence", "unsupported": "unsupported"}
    assert not result["declaration"]["approved"] and result["power_plan"]["hypothetical"] is True
    timing = result["timing_control"]
    assert timing["accepted"] == "accepted" and timing["goodput"] == "non_inferior" and timing["ttft_p95_ms"] is not None
    assert timing["nonstreaming"] == "insufficient_evidence" and timing["evidence"].startswith("cpu_control")
