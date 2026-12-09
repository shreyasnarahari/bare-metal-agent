"""The optional heterogeneous two-server profile (Qwen3-8B with Qwen3-4B); never primary evidence.

Qwen3-8B Q4_K_M remains the only primary comparison. This separate option has
its own profile, fit, tokenizer/template/protocol identity, and two-server
scheduler identity, built from the inspected pins: ``Qwen/Qwen3-4B`` revision
``1cfa9a72...`` (36 layers, 8 KV heads, head dimension 128, 40,960 positions) and
``Qwen/Qwen3-4B-GGUF`` revision ``bc640142...`` ``Qwen3-4B-Q4_K_M.gguf`` (2,497,280,256
bytes). Its ``ModelSpec`` uses that GGUF size; it never borrows the 8B weights
and is never called Qwen3.5.

``fit_two_servers`` fits both orientations (8B lead/verifier with 4B workers, and
4B lead/verifier with 8B workers) on one envelope: each server keeps the required
per-slot context, the combined VRAM and host RAM must fit the shared budget, slots
are shed (workers first) before anything else, and a pair that cannot coexist is
``did_not_fit``. A heterogeneous team is never simulated by running the servers
one after the other. ``admission_keys`` gives every slot the global key
``(server_id, slot_id)``, so two servers' numeric slot ids never collide.
``heterogeneous_record`` labels everything ``heterogeneous_optional``; these
records never join the homogeneous matrix.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from tidemark.eval.serving import QWEN3_8B, ModelSpec, plan_capacity

HETEROGENEOUS_VERSION = 1
COHORT = "heterogeneous_optional"
QWEN3_4B_PINS = {
    "config": {"repo": "Qwen/Qwen3-4B", "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
               "sha256": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a", "num_hidden_layers": 36,
               "num_key_value_heads": 8, "head_dim": 128, "max_position_embeddings": 40960},
    "gguf": {"repo": "Qwen/Qwen3-4B-GGUF", "revision": "bc640142c66e1fdd12af0bd68f40445458f3869b",
             "file": "Qwen3-4B-Q4_K_M.gguf", "bytes": 2497280256,
             "sha256": "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"},
}
MAX_POSITIONS = {"qwen3-8b": 40960, "qwen3-4b": QWEN3_4B_PINS["config"]["max_position_embeddings"]}
QWEN3_4B = ModelSpec("Qwen3-4B-Q4_K_M", "qwen3", n_layer=36, n_kv_head=8, head_dim=128,
                     weights_mib=-(-QWEN3_4B_PINS["gguf"]["bytes"] // (1024 * 1024)))
MODELS = {"qwen3-8b": QWEN3_8B, "qwen3-4b": QWEN3_4B}
ORIENTATIONS = (
    {"name": "8b_lead_4b_workers", "lead": "qwen3-8b", "verifier": "qwen3-8b", "workers": "qwen3-4b"},
    {"name": "4b_lead_8b_workers", "lead": "qwen3-4b", "verifier": "qwen3-4b", "workers": "qwen3-8b"},
)


def fit_two_servers(envelope: Any, *, orientation: Mapping[str, str], per_slot_context: int, lead_slots: int = 1,
                    worker_slots: int = 2, kv_cache: str = "q8_0") -> dict[str, Any]:
    """Both servers on one envelope at the required per-slot context (module docstring)."""
    from tidemark.runtime import ResourceBudget

    budget = ResourceBudget.from_envelope(envelope)
    base = {"version": HETEROGENEOUS_VERSION, "cohort": COHORT, "primary": False, "orientation": dict(orientation),
            "per_slot_context": per_slot_context}
    for role in ("lead", "workers"):
        model = orientation[role]
        if per_slot_context > MAX_POSITIONS[model]:
            return {**base, "status": "did_not_fit", "reason": f"{model} has {MAX_POSITIONS[model]} positions"}
    plans = {}
    for server, model, slots in (("lead", orientation["lead"], lead_slots), ("workers", orientation["workers"], worker_slots)):
        decision = plan_capacity(envelope, MODELS[model], per_slot_context=per_slot_context, agent_slots=slots,
                                 kv_cache=kv_cache, budget=budget)
        if decision.plan is None:
            return {**base, "status": "did_not_fit", "reason": f"{server} server alone: {'; '.join(decision.reasons)}"}
        plans[server] = decision.plan
    shed = []

    def combined() -> tuple[int, int]:
        return (sum(plan.vram_estimate_mib for plan in plans.values()),
                plans["lead"].ram_estimate_mib + plans["workers"].host_ram_mib)

    while combined()[0] > budget.usable_vram_mib:
        server = "workers" if plans["workers"].agent_slots > 1 else "lead" if plans["lead"].agent_slots > 1 else None
        if server is None:
            return {**base, "status": "did_not_fit", "shed": shed, "reason": (
                f"both servers need about {combined()[0]} MiB of VRAM at one slot each; {budget.usable_vram_mib} MiB "
                "is usable")}
        plans[server] = plans[server].shrink()
        shed.append(f"{server}->{plans[server].agent_slots}")
    vram, ram = combined()
    if ram > budget.ram_budget_mib:
        return {**base, "status": "did_not_fit", "shed": shed,
                "reason": f"both servers need about {ram} MiB of host RAM; the budget is {budget.ram_budget_mib} MiB"}
    plans = {server: replace(plan, episode_workers=plan.agent_slots) for server, plan in plans.items()}
    return {**base, "status": "fits", "shed": shed, "vram_estimate_mib": vram, "ram_estimate_mib": ram,
            "usable_vram_mib": budget.usable_vram_mib, "plans": plans,
            "servers": {server: {"model": orientation[server if server == "lead" else "workers"],
                                 "slots": plan.agent_slots, "total_context": plan.total_context}
                        for server, plan in plans.items()}}


def admission_keys(servers: Mapping[str, int]) -> list[tuple[str, int]]:
    """Global ``(server_id, slot_id)`` admission keys; numeric slot ids may repeat across servers, keys never do."""
    keys = [(server, slot) for server, slots in sorted(servers.items()) for slot in range(int(slots))]
    if len(set(keys)) != len(keys) or any(int(slots) < 1 for slots in servers.values()):
        raise ValueError("every server needs at least one slot and every admission key must be unique")
    return keys


def heterogeneous_record(fits: Sequence[Mapping[str, Any]], *, status: str, reason: str | None = None,
                         measurements: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The probe cell's record (never merged into the primary matrix)."""
    clean = [{key: value for key, value in fit.items() if key != "plans"} for fit in fits]
    return {"version": HETEROGENEOUS_VERSION, "cohort": COHORT, "primary": False, "status": status, "reason": reason,
            "evidence_class": "live_optional" if measurements else "not_run", "pins": QWEN3_4B_PINS, "fits": clean,
            "measurements": dict(measurements) if measurements else None,
            "note": "a separate optional profile; never joins the homogeneous Qwen3-8B Q4_K_M matrix"}


__all__ = ["COHORT", "HETEROGENEOUS_VERSION", "MODELS", "ORIENTATIONS", "QWEN3_4B", "QWEN3_4B_PINS", "admission_keys",
           "fit_two_servers", "heterogeneous_record"]
