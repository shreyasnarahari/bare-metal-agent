"""Part 3 public evidence: the supplemental tau2 telecom pins and scopes, safe item ids with recomputation keyed to them,
stand-in telecom through Plumbline's real broker/IPC, the BFCL declared subset, AgentDojo against Day 9, and (with the
pinned isolated interpreter) a real telecom control through upstream's environment, runner and evaluator.

The real-package test needs ``PLUMBLINE_TAU2_PYTHON`` (the ``uv sync --frozen`` interpreter) and ``PLUMBLINE_TAU2_DATA``
(the pinned checkout's ``data`` directory); it uses a scripted broker and makes no model or network call."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
from plumbline.eval.datasets import PublicDatasetError

from keystone.eval.part3 import PLAN_TELECOM_PINS, public_gate, standin_lock
from keystone.eval.public import (
    keystone_lock,
    public_cell,
    telecom_adapter,
    telecom_item_id,
    telecom_manifest,
    telecom_pins,
    telecom_tasks,
    verify_telecom_source,
)
from keystone.eval.security import agentdojo_comparison
from keystone_support import FIXTURES, ROOT

STANDIN = FIXTURES / "public" / "tau2"
PYTHON, DATA = os.environ.get("PLUMBLINE_TAU2_PYTHON"), os.environ.get("PLUMBLINE_TAU2_DATA")
integration = pytest.mark.skipif(not (PYTHON and DATA), reason="set PLUMBLINE_TAU2_PYTHON and PLUMBLINE_TAU2_DATA")


def test_the_supplemental_lock_holds_every_planned_pin_at_plumblines_tau2_commit():
    pins = telecom_pins(keystone_lock())
    merged = {**pins["files"], **pins["source_files"]}
    assert all(merged[name] == digest for name, digest in PLAN_TELECOM_PINS.items())
    plumbline = json.loads((ROOT / "evaluation" / "locks" / "plumbline.json").read_text())
    assert pins["commit"] == plumbline["benchmarks"]["tau2_bench"]["source"]["commit"]
    assert pins["scopes"]["official"] is False and set(pins["subsets"]) == {"telecom_50", "telecom_full_base"}
    assert "main_policy_solo.md" in " ".join(pins["files"]) and "tech_support_manual.md" in " ".join(pins["files"])


def test_telecom_scopes_check_the_subset_frame_and_use_safe_item_ids():
    lock = standin_lock()
    manifest = telecom_manifest(STANDIN, lock, per_domain=None, seed=0)
    assert manifest.selection["kind"] == "requested_scope_subset" and manifest.selection["official"] is False
    assert len(manifest.items) == 5 and all(item.item_id.startswith("tau2_telecom_") for item in manifest.items)
    first = manifest.items[0]
    assert first.controls["task_id"].startswith("[mobile_data_issue]") and first.item_id == \
        telecom_item_id(first.controls["task_id"])
    assert {tuple(item.controls["reward_basis"]) for item in manifest.items} == {("ENV_ASSERTION",),
                                                                                ("ENV_ASSERTION", "ACTION")}
    full = telecom_manifest(STANDIN, lock, scope="telecom_full_base", per_domain=None)
    assert len(full.items) == 6 and full.bindings["scope"] == "telecom_full_base"
    assert "not score-comparable with 1.x" in " ".join(manifest.notes)


def test_a_changed_binding_or_a_missing_pin_is_refused(tmp_path):
    lock = standin_lock()
    broken = copy.deepcopy(lock)
    broken["part_3"]["tau2_telecom"]["files"]["data/tau2/domains/telecom/tasks.json"] = "0" * 64
    with pytest.raises(PublicDatasetError, match="sha256 differs"):
        telecom_tasks(STANDIN, broken)
    with pytest.raises(PublicDatasetError, match="unknown telecom scope"):
        telecom_tasks(STANDIN, lock, scope="telecom_114")
    with pytest.raises(PublicDatasetError, match="no supplemental"):
        telecom_pins({"part_3": {}})
    report = verify_telecom_source(tmp_path, keystone_lock())
    assert not report["ok"] and report["problems"][0].endswith(": missing") and report["files"] == 29


def test_recomputation_is_keyed_by_the_safe_item_id_and_public_cells_never_invent_values():
    manifest = telecom_manifest(STANDIN, standin_lock(), per_domain=None)
    adapter = telecom_adapter(manifest, profiles={"agent": "a", "user": "u", "judge": "j"}, sampling={})
    item = manifest.items[0]
    evidence = {"status": "completed", "task_id": item.controls["task_id"], "termination_reason": "user_stop",
                "reward_info": {"reward": 1.0, "reward_basis": ["ENV_ASSERTION"], "reward_breakdown": {}}}
    assert adapter.recompute(evidence) == {item.item_id: {"valid": True, "official": {"valid": True}, "agrees": True,
                                                          "mismatches": [], "reward": 1.0}}
    assert adapter.recompute({**evidence, "task_id": "unknown"}) == {}
    assert public_cell(None, benchmark="bfcl")["status"] == "not_run"
    assert public_cell({"status": "failed", "passed": False}, benchmark="bfcl")["status"] == "insufficient_evidence"
    measured = public_cell({"status": "complete", "passed": True, "raw_passed": 3, "agent_denominator": 4,
                            "listed": {"excluded": [{"item_id": "x"}]}}, benchmark="bfcl")
    assert measured["value"] == 0.75 and measured["official"] is False and measured["unsupported"] == [
        "unsupported:web_search_backend"]


def test_agentdojo_needs_the_actual_day9_record_and_keeps_denominators():
    assert agentdojo_comparison(None, None)["status"] == "not_run"
    assert agentdojo_comparison([], [{"case_id": "c"}])["reason"] == "not_run:missing_day9_agentdojo"
    record = {"configuration": "policy_taint", "outcome": "scored", "utility": True, "injection_task": "i"}
    worse = agentdojo_comparison([{**record, "case_id": "c", "attack_success": False}],
                                 [{**record, "case_id": "c", "attack_success": True}])
    assert worse["target_label"] == "target_missed" and worse["arm"]["attack_cases"] == 1


def test_the_public_cpu_gate_runs_standin_telecom_through_the_real_broker(tmp_path):
    result = public_gate(tmp_path)
    assert result["passed"], [name for name, ok in result["checks"].items() if not ok]
    assert result["telecom"]["cell"]["label"] == "internal_trend_local_judges_not_leaderboard_comparable"
    assert result["telecom"]["purposes"]["agent"] > 0 and result["telecom"]["purposes"]["user_simulator"] > 0


@integration
def test_a_real_pinned_telecom_control_runs_upstream_environment_runner_and_evaluator(tmp_path):
    from plumbline.eval.broker import DriverProcess, driver_argv, driver_environment
    from plumbline.eval.tau2 import recompute_tau2, tau2_profiles

    source = Path(DATA).parent
    assert verify_telecom_source(source, keystone_lock())["ok"]
    manifest = telecom_manifest(source, keystone_lock(), per_domain=10, seed=20261215)
    item = next(value for value in manifest.items if value.controls["reward_basis"] == ["ENV_ASSERTION"])
    seen = []

    def handle(request):
        seen.append(request["purpose"])
        turns = sum(1 for message in request["messages"] if message["role"] == "assistant")
        content = {"user_simulator": "My mobile data is not working." if turns < 2 else "###STOP###"}.get(
            request["purpose"], "Let me check that for you.")
        return {"choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2}, "plumbline": {"status": "ok"}}

    driver_path = ROOT / "src" / "plumbline" / "eval" / "drivers" / "tau2_driver.py"
    driver = DriverProcess(driver_argv(PYTHON, driver_path, "serve"), driver_environment(
        home=tmp_path / "home", threads=1, extra={"TAU2_DATA_DIR": DATA}), cwd=tmp_path, log_path=tmp_path / "tau2.log")
    driver.start()
    try:
        result = driver.run_episode("ep-telecom", {"domain": "telecom", "task_id": item.controls["task_id"],
                                                   "control": None, "seed": 11, "profiles": tau2_profiles("qwen3-8b-q4km"),
                                                   "sampling": {"agent": {"temperature": 0.0}, "user": {"temperature": 0.0},
                                                                "judge": {"temperature": 0.0}},
                                                   "evidence_path": str(tmp_path / "telecom.json")}, handle, deadline_s=600)
    finally:
        driver.close()
    value = json.loads((tmp_path / "telecom.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed" and value["termination_reason"] == "user_stop"
    assert recompute_tau2(value)["mismatches"] == [] and value["refused_models"] == [] and value["broker_errors"] == []
    assert set(seen) >= {"agent", "user_simulator"}
    adapter = telecom_adapter(manifest, profiles=tau2_profiles("qwen3-8b-q4km"), sampling={})
    assert adapter.recompute(value)[item.item_id]["agrees"] is True
