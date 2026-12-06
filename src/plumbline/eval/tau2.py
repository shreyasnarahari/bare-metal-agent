"""tau2-bench 2.0 text adapter: units, local agent/user/judge routing, reward evidence, controls, and harness classes.

**Units and tasks.** ``tau2_units`` gives one unit per (item, trial, control):
``control=None`` is the model cohort (``llm_agent``) and ``reference`` the
``LLMGTAgent`` cohort (``llm_agent_gt``) for tasks with at least one action.
``tau2_task`` routes the agent, user simulator, and both judges to explicit
local profile names (``tau2_profiles``: three distinct names that the broker maps
to the same local model, so each call's purpose is unambiguous and counted)
with pinned sampling; the unit's trial seed is upstream's per-trial seed.

**Classification.** ``classify_tau2`` keeps the agent's denominator honest:
reward 1.0 is ``passed``; a premature agent termination (max steps, too many
errors, agent error, context window exceeded, timeout) or a reward below 1.0
after a normal stop is ``failed`` with its reason; a user-simulator error, empty
user messages, or a ``###STOP###`` before the agent took any action on a task
that expects actions or facts is ``harness_failure`` (user-simulator evidence,
never charged to the agent; early stops carry ``review_required``); a grader
exception, a simulation exception, a refused model name or request, or a missing
reward is ``harness_failure``; a schema Toolsmith cannot constrain is
``ineligible``; an upstream ``infrastructure_error`` termination is
infrastructure (the unit is retried, never scored). Every do-nothing-passes task
(``null_trajectory.passes_reward_basis``) carries the ``null_passes`` flag.

**Replay.** ``recompute_tau2`` recomputes the reward from the recorded
``RewardInfo`` alone, exactly as ``evaluate_simulation`` combines it: a
premature termination is 0 with no basis; otherwise the product of the reward
breakdown, each component checked against its recorded checks (DB =
``db_check.db_reward``; ACTION = product of action rewards; COMMUNICATE and
NL_ASSERTION = 1 only when every check is met; ENV_ASSERTION as recorded). No
environment, tool, judge, or model is re-executed; recorded judge replies stay in
the unit's broker recording. Requested-scope summaries are never official
complete-frame aggregates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .bfcl import PublicUnitSpec, trial_seed

TAU2_ADAPTER_VERSION = 1
NORMAL_STOPS = ("agent_stop", "user_stop")
AGENT_TERMINATIONS = ("max_steps", "too_many_errors", "agent_error", "context_window_exceeded", "timeout")
CONTROLS = (None, "reference")
JUDGED = ("COMMUNICATE", "NL_ASSERTION")


def tau2_profiles(base: str) -> dict[str, str]:
    """Three distinct local profile names (agent, user, judge) for one served local model."""
    return {"agent": f"{base}-agent", "user": f"{base}-user", "judge": f"{base}-judge"}


def tau2_units(manifest: Any, *, trials: int | None = None, base_seed: int = 0, controls: Sequence[str | None] = (None,),
               profile: str, configuration_sha256: str) -> list[PublicUnitSpec]:
    unknown = [control for control in controls if control not in CONTROLS]
    if unknown:
        raise ValueError(f"unknown tau2-bench controls {unknown}")
    trials = trials or manifest.trials
    units = []
    for item in manifest.items:
        if not item.eligible:
            continue
        for control in controls:
            if control == "reference" and item.controls.get("reference") != "llm_agent_gt":
                continue
            for trial in range(1, trials + 1):
                units.append(PublicUnitSpec("tau2_bench", item.item_id, (item.item_id,), trial,
                                            trial_seed(base_seed, trial), control, profile, manifest.sha256,
                                            configuration_sha256))
    return units


def tau2_task(unit: PublicUnitSpec, manifest: Any, *, attempt_dir: str | Path, profiles: Mapping[str, str],
              sampling: Mapping[str, Mapping[str, Any]], max_steps: int | None = None) -> dict[str, Any]:
    item = manifest.by_id()[unit.item_ids[0]]
    attempt = Path(attempt_dir)
    task = {"domain": item.controls["domain"], "task_id": item.controls["task_id"], "control": unit.control,
            "seed": unit.seed, "profiles": dict(profiles),
            "sampling": {purpose: dict(values) for purpose, values in sampling.items()},
            "evidence_path": str(attempt / "evidence.json")}
    if max_steps:
        task["max_steps"] = int(max_steps)
    return task


def classify_tau2(unit: PublicUnitSpec, result: Mapping[str, Any], evidence: Mapping[str, Any] | None) -> dict[str, Any]:
    """The item status of one finished unit attempt (module docstring)."""
    item_id = unit.item_ids[0]

    def row(status: str, reason: str | None, **extra: Any) -> dict[str, Any]:
        return {"outcome": "completed", "items": [{"item_id": item_id, "status": status, "reason": reason, **extra}]}

    if result.get("status") == "driver_error":
        code = (result.get("error") or {}).get("code")
        if code == "constraint_unsupported":
            return row("ineligible", "ineligible:constraint_unsupported")
        return row("harness_failure", f"harness:{code}")
    if evidence is None:
        return row("harness_failure", "harness:missing_evidence")
    status = evidence.get("status")
    flags = ["null_passes"] if (evidence.get("null_trajectory") or {}).get("passes_reward_basis") else []
    if status == "refused":
        code = (evidence.get("error") or {}).get("code")
        return row("ineligible" if code == "constraint_unsupported" else "harness_failure",
                   "ineligible:constraint_unsupported" if code == "constraint_unsupported" else f"harness:{code}",
                   flags=flags)
    if status in ("grader_exception", "simulation_exception"):
        return row("harness_failure", f"harness:{status}", flags=flags)
    reward_info = evidence.get("reward_info")
    termination = evidence.get("termination_reason")
    if termination == "infrastructure_error":
        return {"outcome": "infrastructure", "reason_code": "infrastructure:upstream_infrastructure_error", "items": []}
    if reward_info is None or reward_info.get("reward") is None:
        return row("harness_failure", "harness:missing_reward", flags=flags)
    user = evidence.get("user") or {}
    reward = float(reward_info["reward"])
    control = unit.control
    if termination == "user_error":
        return row("harness_failure", "harness:user_simulator_error", flags=flags)
    if user.get("empty_user_messages"):
        return row("harness_failure", "harness:user_simulator_invalid", flags=flags)
    if termination == "unexpected_error":
        return row("harness_failure", "harness:unexpected_error", flags=flags)
    if control == "reference":
        return row("control_pass" if reward == 1.0 else "control_fail",
                   None if reward == 1.0 else f"reference_reward:{reward}", flags=flags)
    if termination in AGENT_TERMINATIONS:
        return row("failed", f"termination:{termination}", flags=flags)
    if termination not in NORMAL_STOPS:
        return row("harness_failure", f"harness:termination:{termination}", flags=flags)
    if reward == 1.0:
        return row("passed", None, flags=flags)
    if user.get("early_stop_before_any_action"):
        return row("harness_failure", "harness:user_early_stop", flags=[*flags, "review_required"])
    failed = sorted(key for key, value in (reward_info.get("reward_breakdown") or {}).items() if float(value) < 1.0)
    return row("failed", "reward_below_one:" + ",".join(failed or ["unknown"]), flags=flags)


def _all_met(checks: Any) -> float:
    return 1.0 if all(bool(check.get("met")) for check in checks or []) else 0.0


def recompute_tau2(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """The reward from recorded RewardInfo alone (module docstring); lists every inconsistency."""
    info = evidence.get("reward_info")
    if not info:
        return {"reward": None, "mismatches": ["no_reward_info"]}
    recorded = info.get("reward")
    termination = evidence.get("termination_reason")
    mismatches: list[str] = []
    if termination not in NORMAL_STOPS:
        if recorded != 0.0 or info.get("reward_basis") is not None:
            mismatches.append("premature_termination_reward")
        return {"reward": 0.0, "mismatches": mismatches}
    breakdown = {key: float(value) for key, value in (info.get("reward_breakdown") or {}).items()}
    basis = list(info.get("reward_basis") or [])
    if not basis and info.get("info", {}).get("note") == "No evaluation criteria":
        return {"reward": 1.0, "mismatches": [] if recorded == 1.0 else ["no_criteria_reward"]}
    expected_components = {"DB": (info.get("db_check") or {}).get("db_reward"),
                           "ACTION": math.prod(float(check.get("action_reward") or 0.0)
                                               for check in info.get("action_checks") or []),
                           "COMMUNICATE": _all_met(info.get("communicate_checks")),
                           "NL_ASSERTION": _all_met(info.get("nl_assertions"))}
    for key, value in breakdown.items():
        expected = expected_components.get(key)
        if key in expected_components and expected is not None and abs(float(expected) - value) > 1e-9:
            mismatches.append(f"component:{key}")
    for key in basis:
        if key in ("DB", "ACTION", "NL_ASSERTION", "ENV_ASSERTION") and key not in breakdown and key != "ENV_ASSERTION":
            mismatches.append(f"basis_not_in_breakdown:{key}")
    reward = math.prod(breakdown.values()) if breakdown else 1.0
    if recorded is None or abs(float(recorded) - reward) > 1e-9:
        mismatches.append("reward_product")
    return {"reward": reward, "mismatches": mismatches}


__all__ = [
    "AGENT_TERMINATIONS",
    "CONTROLS",
    "NORMAL_STOPS",
    "TAU2_ADAPTER_VERSION",
    "classify_tau2",
    "recompute_tau2",
    "tau2_profiles",
    "tau2_task",
    "tau2_units",
]
