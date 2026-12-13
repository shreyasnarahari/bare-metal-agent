"""Add telecom locally without changing Plumbline's domain defaults."""
from plumbline.eval.tau2 import classify_tau2, recompute_tau2, tau2_task, tau2_units
from ..training.config import require

DOMAINS = ("airline", "retail", "telecom")
EXCLUDED = ("voice", "banking", "multilingual")


def profiles(candidate):
    return {"agent": candidate, "user": "base8b-user", "judge": "base8b-judge"}


def rescore(unit, domain, evidence):
    require(domain in DOMAINS, "unsupported")
    require(evidence["profiles"] == profiles(unit.profile), "harness_failure")
    if domain == "telecom":
        require(evidence.get("user_tool_sync") is True and evidence.get("dual_tools") is True, "harness_failure")
    result = classify_tau2(unit, {}, evidence)
    if result["outcome"] == "completed" and result["items"][0]["status"] in ("passed", "failed"):
        checks = recompute_tau2(evidence)
        require(not checks["mismatches"], "reward_mismatch")
    return dict(result, official=False, cohort="local_user_and_judges")


__all__ = ["DOMAINS", "EXCLUDED", "tau2_task", "tau2_units", "profiles", "rescore"]


def telecom_manifest(root):
    from plumbline.eval.datasets import PublicItem, PublicManifest, tau2_task_reason
    from toolsmith.evaluation.models import canonical_hash
    from ..profiles import load_lock
    from ..training.config import digest, read

    pins = load_lock().document["evaluation"]["tau2"]
    for name, expected in pins["files"].items():
        require(digest(root / name) == expected, "telecom_identity_mismatch")
    subset = read(root / "data/tau2/task_subsets/telecom_50.json")
    tasks = read(root / "data/tau2/domains/telecom/tasks_small.json")
    ids = set(map(str, subset["task_ids"]))
    require(len(ids) == 50, "telecom_subset")
    items = []
    for i, task in enumerate(tasks):
        key = str(task["id"])
        if key not in ids:
            continue
        reason = tau2_task_reason(task, ids)
        items.append(PublicItem("tau2_telecom_"+key, i, "telecom", canonical_hash(task), reason is None, reason,
                     controls=dict(domain="telecom", task_id=key, dual_tools=True, user_tool_sync=True,
                                   reward_basis=task["evaluation_criteria"]["reward_basis"])))
    require(len(items) == len(ids), "telecom_subset")
    return PublicManifest("tau2_bench", pins, "base", dict(kind="requested_scope_subset", official=False),
                          tuple(items), trials=5, notes=("Text-only local simulator and judges",))
