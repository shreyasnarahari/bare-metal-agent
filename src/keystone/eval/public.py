"""Public evidence wrappers: the existing BFCL adapter and a supplemental tau2 telecom scope through Plumbline's driver.

**BFCL.** ``bfcl_scope`` calls Plumbline's ``bfcl_manifest`` with the declared categories, counts and seed; the pinned
multi-turn/memory units, the official scorer boundary and model-free recomputation stay Plumbline's. ``web_search`` is
listed ``unsupported:web_search_backend``; the scope is always ``requested_scope_subset`` with ``official=false``.

**tau2 telecom.** Plumbline's tau2 lock covers airline/retail only. ``telecom_tasks`` checks Keystone's supplemental pins
(``evaluation/locks/keystone.json`` ``/part_3/tau2_telecom``) at the same commit: the text manifest's telecom subset entry,
the ``telecom_50`` subset file and its frame digest against the base split, and every pinned telecom data file.
``verify_telecom_source`` checks every pinned loaded source file of a real checkout before a real-driver control.
``telecom_manifest`` builds a ``PublicManifest`` with Plumbline's own item shape and selection rules, so
``tau2_units``/``tau2_task``/``classify_tau2``/``recompute_tau2``, the broker and the isolated driver are reused unchanged.
Telecom tasks reward ``ENV_ASSERTION`` (and ``ACTION``); no new reward logic is added. ``telecom_50`` and the full base
split are different declared scopes. Scores are an internal trend with local agent/user/judge profiles: never
leaderboard-comparable and never comparable with tau2 1.x.

**Cells.** ``public_cell`` turns a Plumbline public summary into a scorecard input with its raw numerator, denominator,
exclusions and label; a missing or failed run is ``not_run``/``insufficient_evidence``, never zero.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from plumbline.eval.datasets import (
    DUMMY_USER_NOT_APPLICABLE,
    ISOLATION,
    WEB_SEARCH,
    PublicDatasetError,
    PublicItem,
    PublicManifest,
    _checked,
    _excluded,
    _selection,
    bfcl_manifest,
    screen_public,
    select_items,
    tau2_task_reason,
)
from toolsmith.evaluation.models import canonical_hash

from ..config import PROJECT_ROOT

PUBLIC_VERSION = 1
TELECOM_POINTER = "/part_3/tau2_telecom"
LABEL = "internal_trend_local_judges_not_leaderboard_comparable"


def keystone_lock(path: str | Path = PROJECT_ROOT / "evaluation" / "locks" / "keystone.json") -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def telecom_pins(lock: Mapping[str, Any]) -> Mapping[str, Any]:
    pins = (lock.get("part_3") or {}).get("tau2_telecom")
    if not pins or pins.get("domain") != "telecom":
        raise PublicDatasetError(["the Keystone lock has no supplemental tau2 telecom section"])
    return pins


def verify_telecom_source(source_root: str | Path, lock: Mapping[str, Any]) -> dict[str, Any]:
    """Every pinned telecom data and loaded source file of a real checkout (``ok`` only with no problem)."""
    pins = telecom_pins(lock)
    root = Path(source_root)
    problems = []
    for relative, digest in {**pins["files"], **pins["source_files"]}.items():
        path = root / relative
        if not path.is_file():
            problems.append(f"{relative}: missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{relative}: sha256 differs from the supplemental lock")
    return {"ok": not problems, "problems": problems, "files": len(pins["files"]) + len(pins["source_files"]),
            "commit": pins["commit"]}


def telecom_tasks(data_root: str | Path, lock: Mapping[str, Any], *, scope: str = "telecom_50") -> dict[str, Any]:
    """The telecom tasks, base split and declared subset with the subset frame digest checked (module docstring)."""
    pins = telecom_pins(lock)
    if scope not in pins["subsets"]:
        raise PublicDatasetError([f"unknown telecom scope {scope!r}"])
    root = Path(data_root)
    files = pins["files"]
    text = json.loads(_checked(root, "data/tau2/benchmarks/text.json", files["data/tau2/benchmarks/text.json"])
                      .read_text(encoding="utf-8"))
    tasks_rel, split_rel = "data/tau2/domains/telecom/tasks.json", "data/tau2/domains/telecom/split_tasks.json"
    tasks = json.loads(_checked(root, tasks_rel, files[tasks_rel]).read_text(encoding="utf-8"))
    splits = json.loads(_checked(root, split_rel, files[split_rel]).read_text(encoding="utf-8"))
    ids = [str(task.get("id")) for task in tasks]
    problems = []
    if len(set(ids)) != len(ids):
        problems.append(f"{tasks_rel}: duplicate task ids")
    members = {str(item) for item in splits.get("base") or []}
    base = [task_id for task_id in ids if task_id in members]
    if scope == "telecom_50":
        subset_pin = pins["subsets"]["telecom_50"]
        entry = (text.get("task_subsets") or {}).get("telecom")
        if entry != {"name": "telecom_50", "sha256": subset_pin["sha256"]}:
            problems.append("text.json's telecom subset differs from the supplemental lock")
        subset = json.loads(_checked(root, subset_pin["path"], subset_pin["sha256"]).read_text(encoding="utf-8"))
        if hashlib.sha256("\n".join(base).encode()).hexdigest() != subset["frame"]["digest"] or \
                len(base) != subset["frame"]["size"]:
            problems.append(f"{subset_pin['path']}: frame digest differs from the base split (changed binding)")
        selected = [str(item) for item in subset["task_ids"]]
    else:
        subset = {"name": "telecom_full_base", "task_ids": base}
        selected = base
    missing = sorted(set(selected) - set(ids))
    if missing:
        problems.append(f"subset ids not in tasks.json {missing[:5]}")
    if problems:
        raise PublicDatasetError(problems)
    return {"tasks": tasks, "subset": subset, "base": base, "selected": selected, "scope": scope}


def telecom_item_id(task_id: str) -> str:
    """A safe public item id: upstream telecom ids contain brackets, bars and spaces; the real id stays in controls."""
    return "tau2_telecom_" + hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:24]


def telecom_adapter(manifest: PublicManifest, *, profiles: Mapping[str, str], sampling: Mapping[str, Mapping[str, Any]],
                    max_steps: int | None = None) -> Any:
    """Plumbline's tau2 adapter pieces unchanged (``tau2_task``, ``classify_tau2``, ``recompute_tau2``); only the
    recomputation is keyed by the telecom manifest's safe item id so replay checks every telecom verdict."""
    from plumbline.eval.runner import PublicAdapter
    from plumbline.eval.tau2 import classify_tau2, recompute_tau2, tau2_task

    by_task = {item.controls["task_id"]: item.item_id for item in manifest.items}

    def recompute(evidence: Mapping[str, Any]) -> dict[str, Any]:
        if evidence.get("status") != "completed" or evidence.get("reward_info") is None:
            return {}
        item_id = by_task.get(str(evidence.get("task_id")))
        if item_id is None:
            return {}
        value = recompute_tau2(evidence)
        return {item_id: {"valid": value["reward"] == 1.0 if value["reward"] is not None else None,
                          "official": {"valid": (evidence["reward_info"] or {}).get("reward") == 1.0},
                          "agrees": not value["mismatches"], "mismatches": value["mismatches"], "reward": value["reward"]}}

    return PublicAdapter("tau2_bench", task=lambda unit, attempt: tau2_task(unit, manifest, attempt_dir=attempt,
                                                                             profiles=profiles, sampling=sampling,
                                                                             max_steps=max_steps),
                         classify=classify_tau2, recompute=recompute)


def telecom_items(loaded: Mapping[str, Any]) -> list[PublicItem]:
    selected = set(loaded["selected"])
    items = []
    for position, task in enumerate(loaded["tasks"]):
        if str(task.get("id")) not in selected:
            continue
        reason = tau2_task_reason(task, selected)
        actions = (task.get("evaluation_criteria") or {}).get("actions") or []
        items.append(PublicItem(
            telecom_item_id(str(task["id"])), position, "telecom", canonical_hash(task), reason is None, reason,
            controls={"reference": "llm_agent_gt" if actions else "not_applicable:llm_agent_gt_needs_an_action",
                      "null": DUMMY_USER_NOT_APPLICABLE, "isolation": ISOLATION["tau2_bench"],
                      "reward_basis": list(((task.get("evaluation_criteria") or {}).get("reward_basis")) or []),
                      "task_id": str(task["id"]), "domain": "telecom",
                      "flags": screen_public(task, where=str(task.get("id")))[1]}))
    return items


def telecom_manifest(data_root: str | Path, lock: Mapping[str, Any], *, scope: str = "telecom_50",
                     per_domain: int | None = 10, seed: int = 0, trials: int = 1) -> PublicManifest:
    loaded = telecom_tasks(data_root, lock, scope=scope)
    population = telecom_items(loaded)
    chosen = select_items(population, per_stratum=per_domain, seed=seed)
    pins = telecom_pins(lock)
    return PublicManifest(
        "tau2_bench", {"source_commit": pins["commit"], "supplemental_lock": TELECOM_POINTER, "scope": scope,
                       "data": dict(sorted(pins["files"].items())), "lock_sha256": canonical_hash(dict(pins)),
                       "language": "en", "mode": "text", "domain": "telecom", "label": LABEL},
        "base", _selection(population, chosen, per_stratum=per_domain, seed=seed, domains=["telecom"], scope=scope,
                           benchmark_semantics="none (custom programmatic selection; no official aggregate)"),
        tuple(chosen), tuple(_excluded(population)), ("clean",), trials,
        ("English text telecom requested scope only; not an official score",
         "tau2-bench 2.0 is not score-comparable with 1.x; agent, user simulator and both judges are local profiles",
         "the shared local model plays agent and user simulator: a known shared-model/user-simulator bias"))


def bfcl_scope(source_root: str | Path, lock: Mapping[str, Any], declaration: Mapping[str, Any], *,
               lock_digest: str | None = None) -> PublicManifest:
    """The declared BFCL subset through Plumbline's own manifest builder (``web_search`` stays unsupported)."""
    return bfcl_manifest(source_root, lock, categories=tuple(declaration["categories"]),
                         per_category=declaration["per_category"],
                         per_memory_scenario=declaration.get("per_memory_scenario", 1), seed=declaration["seed"],
                         trials=declaration["trials"], lock_digest=lock_digest)


def public_cell(summary: Mapping[str, Any] | None, *, benchmark: str, links: Sequence[str] = ()) -> dict[str, Any]:
    """A scorecard input from a Plumbline public summary: the agent pass rate over its own denominator."""
    if not summary:
        return {"status": "not_run", "reason": f"not_run:{benchmark}_not_run", "benchmark": benchmark}
    if summary.get("status") != "complete" or summary.get("passed") is not True:
        # Plumbline's ``passed`` is run completeness (every unit finished, replay and mirror verified), not a score.
        return {"status": "insufficient_evidence", "reason": f"insufficient_evidence:{benchmark}:run_incomplete",
                "benchmark": benchmark}
    passed = int(summary.get("raw_passed") or 0)
    denominator = int(summary.get("agent_denominator") or 0)
    if denominator <= 0:
        return {"status": "insufficient_evidence", "reason": f"insufficient_evidence:{benchmark}:no_agent_items",
                "benchmark": benchmark}
    return {"status": "measured", "value": passed / denominator, "numerator": passed, "denominator": denominator,
            "excluded": (summary.get("listed") or {}).get("excluded", []), "official": False, "benchmark": benchmark,
            "label": LABEL if benchmark == "tau2_telecom" else "requested_scope_subset_not_official",
            "unsupported": [WEB_SEARCH] if benchmark == "bfcl" else [], "links": list(links)}


__all__ = [
    "LABEL",
    "PUBLIC_VERSION",
    "TELECOM_POINTER",
    "bfcl_scope",
    "keystone_lock",
    "public_cell",
    "telecom_adapter",
    "telecom_item_id",
    "telecom_items",
    "telecom_manifest",
    "telecom_pins",
    "telecom_tasks",
    "verify_telecom_source",
]
