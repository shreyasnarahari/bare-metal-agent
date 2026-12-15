"""Part 3 clean-room records: fresh network-disabled roots, separate step timestamps, the weight-copy-only exclusion,
invalidating conditions, a failed step and the shell-free recorder that stops at the first failure."""

from __future__ import annotations

import subprocess

import pytest

from keystone.release.cleanroom import STEPS, CleanroomError, CleanroomRecord, evaluate, run_cleanroom
from keystone.release.declaration import ReleaseDeclaration

DECLARED = ReleaseDeclaration.load().document["cleanroom"]


def record(**changes):
    times = ["10:00", "10:01", "10:09", "10:13", "10:16", "10:30"]
    steps = {name: {"started_utc": f"2026-12-15T{times[index]}:00+00:00",
                    "ended_utc": f"2026-12-15T{times[index + 1]}:00+00:00", "exit_code": 0}
             for index, name in enumerate(STEPS)}
    value = {"root_kind": "vm", "root_identity": "fresh-vm-image", "fresh": True,
             "network_disabled_method": "vm_no_nic", "network_probe": {"attempted": True, "external_connection": False},
             "caches_reused": False, "bundle_sha256": "a" * 64, "copied_bundle_sha256": "a" * 64,
             "public_key_id": "sha256:" + "b" * 64, "commands": {name: ["keystone", name] for name in STEPS},
             "steps": steps, "weight_copy": None, "evidence_class": "live"}
    value.update(changes)
    return CleanroomRecord.from_dict(value)


def test_install_to_first_pass_spans_verify_to_first_smoke_and_excludes_only_the_weight_copy():
    plain = evaluate(record(), DECLARED)
    assert plain["status"] == "accepted" and plain["install_to_first_pass_s"] == 16 * 60 and plain["target"] == "target_missed"
    copied = evaluate(record(weight_copy={"started_utc": "2026-12-15T10:02:00+00:00",
                                          "ended_utc": "2026-12-15T10:05:00+00:00"}), DECLARED)
    assert copied["install_to_first_pass_s"] == 13 * 60 and copied["target"] == "target_met"
    clipped = evaluate(record(weight_copy={"started_utc": "2026-12-15T09:00:00+00:00",
                                           "ended_utc": "2026-12-15T10:02:00+00:00"}), DECLARED)
    assert clipped["excluded_weight_copy_s"] == 120  # only the part inside the measured span
    outside = evaluate(record(weight_copy={"started_utc": "2026-12-15T11:00:00+00:00",
                                           "ended_utc": "2026-12-15T11:30:00+00:00"}), DECLARED)
    assert outside["excluded_weight_copy_s"] == 0 and outside["steps"]["install"]["seconds"] == 480


@pytest.mark.parametrize("changes, reason", [
    ({"fresh": False}, "insufficient_evidence:cleanroom:root_not_fresh"),
    ({"network_disabled_method": None}, "insufficient_evidence:cleanroom:network_not_disabled"),
    ({"network_probe": {"attempted": True, "external_connection": True}},
     "insufficient_evidence:cleanroom:network_probe_missing_or_succeeded"),
    ({"caches_reused": True}, "insufficient_evidence:cleanroom:caches_reused"),
    ({"copied_bundle_sha256": "c" * 64}, "insufficient_evidence:cleanroom:copied_bundle_differs"),
])
def test_each_invalidating_condition_removes_the_evidence(changes, reason):
    result = evaluate(record(**changes), DECLARED)
    assert not result["valid"] and reason in result["reasons"] and result["target"] == "inconclusive"
    assert result["status"] == "insufficient_evidence"


def test_a_failed_or_missing_step_and_control_evidence_never_pass():
    steps = record().steps
    failed = evaluate(record(steps={**steps, "up": {**steps["up"], "exit_code": 1}}), DECLARED)
    assert failed["status"] == "blocked" and "blocked:cleanroom:up:exit_1" in failed["reasons"]
    missing = evaluate(record(steps={name: value for name, value in steps.items() if name != "quick_gate"}), DECLARED)
    assert "insufficient_evidence:cleanroom:missing_step:quick_gate" in missing["reasons"]
    control = evaluate(record(evidence_class="cpu_control"), DECLARED)
    assert control["status"] == "insufficient_evidence" and not control["valid"]
    with pytest.raises(CleanroomError):
        record(root_kind="colab")
    with pytest.raises(CleanroomError):
        record(steps={**steps, "deploy": steps["up"]})


def test_the_recorder_runs_declared_argv_without_a_shell_and_stops_at_the_first_failure():
    calls = []
    clock = iter(f"2026-12-15T10:{minute:02d}:00+00:00" for minute in range(30))

    def runner(argv, **options):
        calls.append((argv, options["shell"]))
        return subprocess.CompletedProcess(argv, 2 if argv[1] == "up" else 0)

    steps = run_cleanroom({name: ["keystone", name] for name in STEPS}, runner=runner, clock=lambda: next(clock))
    assert list(steps) == ["verify", "install", "up"] and steps["up"]["exit_code"] == 2
    assert all(shell is False for _, shell in calls)
    with pytest.raises(CleanroomError):
        run_cleanroom({"verify": ["keystone", "verify"]}, runner=runner)
