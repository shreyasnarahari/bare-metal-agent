"""Part 5 live orchestration: phase coverage, the final evidence barrier, the public-environment probe, heterogeneous fits."""

import json
from pathlib import Path

import pytest

from switchboard.eval.live import SWITCHBOARD_PHASES, final_live_evidence, phase_coverage, public_environment


def write(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def live_dir(root: Path, *, total=32768, matrix=None, parity=True) -> Path:
    write(root / "capacity" / "wide-abc.json", {"serving": {"per_slot_context": 16384, "total_slots": 2,
                                                           "total_context": total}})
    write(root / "parity" / "sb1.json", {"passed": parity, "pins": {"gguf_sha256": {"matches": True},
                                                                   "size": {"matches": True}}})
    if matrix is not None:
        write(root / "matrix" / "sb5-matrix-t4-wide" / "summary.json", matrix)
    return root


def test_every_live_cell_has_a_phase_and_unrun_phases_are_not_run(tmp_path):
    cells = {phase.cell for phase in SWITCHBOARD_PHASES}
    assert {"switchboard-matrix", "switchboard-ledger-matrix", "switchboard-budget-curve", "switchboard-mast",
            "switchboard-marble", "switchboard-router", "switchboard-public-environment", "switchboard-report",
            "switchboard-heterogeneous-probe"} <= cells
    coverage = phase_coverage(tmp_path / "missing")
    assert all(item["status"] == "not_run" for item in coverage.values())
    assert coverage["heterogeneous"]["optional"] is True and coverage["report"]["core"] is False
    write(tmp_path / "capacity" / "wide-did-not-fit.json", {"gate": {"reason": "did_not_fit"}})
    write(tmp_path / "mast" / "sb5-mast-t4" / "summary.json", {"status": "not_run", "reason": "awaiting_30_user_hand_labels"})
    write(tmp_path / "marble" / "x-research" / "summary.json", {"status": "unsupported", "reason": "unsupported:sandbox:x"})
    write(tmp_path / "matrix" / "m" / "summary.json", {"status": "partial"})
    write(tmp_path / "eval-gate.json", {"passed": True})
    coverage = phase_coverage(tmp_path)
    assert coverage["capacity"]["status"] == "did_not_fit"
    assert coverage["mast"] == {**coverage["mast"], "status": "not_run", "reason": "awaiting_30_user_hand_labels"}
    assert coverage["marble"]["status"] == "unsupported" and coverage["matrix"]["status"] == "partial"
    assert coverage["eval_gate"]["status"] == "complete" and coverage["eval_gate"]["evidence"] == "cpu_control"


def test_the_barrier_needs_capacity_arithmetic_parity_pins_and_a_complete_scored_live_matrix(tmp_path):
    good = {"evidence_class": "live", "scored": True, "passed": True, "status": "complete"}
    assert final_live_evidence(live_dir(tmp_path / "a", matrix=good))["live"] is True
    assert final_live_evidence(live_dir(tmp_path / "b"))["live"] is False
    assert final_live_evidence(live_dir(tmp_path / "c", matrix={**good, "evidence_class": "cpu_control"}))["live"] is False
    assert final_live_evidence(live_dir(tmp_path / "d", matrix={**good, "scored": False}))["live"] is False
    assert final_live_evidence(live_dir(tmp_path / "e", matrix={**good, "passed": False, "status": "partial"}))["live"] is False
    bad = final_live_evidence(live_dir(tmp_path / "f", matrix=good, total=16384))
    assert bad["live"] is False and bad["capacity"] is False
    assert final_live_evidence(live_dir(tmp_path / "g", matrix=good, parity=False))["parity"] is False


def test_the_public_environment_records_unsupported_reasons_and_never_runs_on_a_missing_cache(tmp_path):
    from switchboard.eval.marble import load_lock

    calls = []
    record = public_environment(cache_dir=tmp_path / "cache", lock=load_lock(), python=tmp_path / "missing" / "python",
                                probe_report=None, bwrap=None, work_dir=tmp_path / "work",
                                run=lambda *args, **kwargs: calls.append(args))
    assert calls == [] and record["scored"] is False and record["sandbox"] is None
    assert record["scenarios"]["database"] == {"status": "unsupported", "reason": "unsupported:docker_sudo_required"}
    assert record["scenarios"]["coding"] == {"status": "unsupported", "reason": "unsupported:marble_cache_not_ready"}
    assert record["mast"]["status"] == "unsupported" and record["cache"]["marble"]["problem_count"] > 0


def test_a_ready_cache_still_needs_a_proven_sandbox_and_egress_for_research(tmp_path, monkeypatch):
    import switchboard.eval.marble as marble
    from switchboard.eval.marble import load_lock

    monkeypatch.setattr(marble, "marble_cache_status", lambda cache, lock: {
        name: {"ready": True, "problems": [], "problem_count": 0} for name in ("marble", "mast", "mast_data")})
    monkeypatch.setattr(marble, "probe_marble_environment", lambda *a, **k: {"supported": True, "reason": None,
                                                                             "prefix": None, "base_prefix": None})
    record = public_environment(cache_dir=tmp_path, lock=load_lock(), python="/x", probe_report=None, bwrap=None,
                                work_dir=tmp_path / "work")
    assert record["sandbox_reason"] == "unsupported:sandbox:no_probe_report"
    assert record["scenarios"]["coding"]["reason"] == "unsupported:sandbox:no_probe_report"
    assert record["mast"]["status"] == "supported"


def test_the_heterogeneous_profile_uses_the_4b_pins_fits_both_servers_or_did_not_fit():
    from tidemark.runtime import HardwareEnvelope
    from toolsmith.hardware import Hardware

    from switchboard.eval.heterogeneous import (COHORT, ORIENTATIONS, QWEN3_4B, QWEN3_4B_PINS, admission_keys,
                                                fit_two_servers, heterogeneous_record)

    assert QWEN3_4B.weights_mib == -(-2497280256 // (1024 * 1024)) and QWEN3_4B.n_layer == 36 and QWEN3_4B.head_dim == 128
    assert QWEN3_4B_PINS["gguf"]["sha256"] == "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"
    l4 = HardwareEnvelope.from_hardware(Hardware("NVIDIA L4", "89", 23034, 8, 54000, 200000), vram_free=22500, ram_free=50000)
    fits = [fit_two_servers(l4, orientation=orientation, per_slot_context=16384) for orientation in ORIENTATIONS]
    assert all(fit["status"] == "fits" and fit["primary"] is False and fit["cohort"] == COHORT for fit in fits)
    assert all(fit["vram_estimate_mib"] <= fit["usable_vram_mib"] for fit in fits)
    assert all(plan.per_slot_context == 16384 for fit in fits for plan in fit["plans"].values())
    # Each server fits alone at one slot, but not both together: slots are shed first, then did_not_fit.
    small = HardwareEnvelope.from_hardware(Hardware("Tesla T4", "75", 15360, 2, 12982, 80000), vram_free=10000, ram_free=11500)
    tight = fit_two_servers(small, orientation=ORIENTATIONS[0], per_slot_context=16384, worker_slots=2)
    assert tight["status"] == "did_not_fit" and "VRAM" in tight["reason"] and tight["shed"] == ["workers->1"]
    alone = fit_two_servers(small, orientation=ORIENTATIONS[0], per_slot_context=65536)
    assert alone["status"] == "did_not_fit" and "positions" in alone["reason"]
    assert fit_two_servers(l4, orientation=ORIENTATIONS[0], per_slot_context=65536)["status"] == "did_not_fit"
    keys = admission_keys({"qwen3-8b": 2, "qwen3-4b": 2})
    assert keys == [("qwen3-4b", 0), ("qwen3-4b", 1), ("qwen3-8b", 0), ("qwen3-8b", 1)]
    with pytest.raises(ValueError):
        admission_keys({"qwen3-8b": 0})
    record = heterogeneous_record(fits, status="fit_only")
    assert record["primary"] is False and record["evidence_class"] == "not_run" and all("plans" not in fit for fit in record["fits"])
