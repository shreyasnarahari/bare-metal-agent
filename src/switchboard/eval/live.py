"""Switchboard's live phase map, record-only coverage, the final evidence barrier, and the public-environment probe.

**Phases.** ``SWITCHBOARD_PHASES`` maps each live notebook cell to the records it
writes under ``MyDrive/toolsmith/records/<gpu>/switchboard/``; ``phase_coverage``
derives each phase's status (``complete``, ``partial``, ``not_run``,
``did_not_fit``, ``unsupported``, ``failed``) from those records alone. Unrun
phases are ``not_run``, never zero. The CPU gate records are listed separately
with ``evidence: cpu_control``.

**Barrier.** ``final_live_evidence`` is true only with a fitted capacity record
(``total_context = per_slot_context * total_slots``), a passed tokenizer-parity
record whose GGUF size and SHA-256 match the pins, and a complete scored main
matrix whose own summary says ``evidence_class: live``, ``scored: true``, and
``passed: true``. CPU control records never qualify, wherever they are copied.

**Public environment.** ``public_environment`` hash-checks the pinned MAST and
MARBLE inputs in the evaluation cache, probes the isolated Python 3.11 MARBLE
interpreter against the lock, and checks the Bulkhead probe report for the
sandbox a driver needs. Each failed check is an ``unsupported`` reason recorded
per scenario, never a score, an upgrade, a hosted fallback, or host execution.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tidemark.eval.live import PHASE_STATUSES, Phase, phase_records

LIVE_VERSION = 1
SWITCHBOARD_PHASES: tuple[Phase, ...] = (
    Phase("capacity", "switchboard-capacity-probe", 1, ("capacity/*.json",)),
    Phase("parity", "switchboard-tokenizer-probe", 1, ("parity/*.json",)),
    Phase("kernel_smoke", "switchboard-kernel-smoke", 1, ("kernel-smoke/*.json",)),
    Phase("supervision_smoke", "switchboard-supervision-smoke", 2, ("supervision-smoke/*.json",)),
    Phase("orchestrator_smoke", "switchboard-orchestrator-smoke", 3, ("orchestrator-smoke/*.json",)),
    Phase("ledger_smoke", "switchboard-ledger-smoke", 3, ("ledger-smoke/*.json",)),
    Phase("topology_smoke", "switchboard-topology-smoke", 4, ("topology-smoke/*/control-summary.json",)),
    Phase("public_environment", "switchboard-public-environment", 5, ("public-environment/*.json",)),
    Phase("autotune", "switchboard-autotune", 1, ("autotune/*-autotune.json",)),
    Phase("matrix", "switchboard-matrix", 5, ("matrix/*/summary.json",)),
    Phase("ledger_matrix", "switchboard-ledger-matrix", 5, ("ledger-matrix/*/summary.json",)),
    Phase("budget_curve", "switchboard-budget-curve", 5, ("budget-curve/*/summary.json",)),
    Phase("mast", "switchboard-mast", 5, ("mast/*/summary.json",)),
    Phase("marble", "switchboard-marble", 5, ("marble/*/summary.json",)),
    Phase("router", "switchboard-router", 5, ("router/*/summary.json",)),
    Phase("heterogeneous", "switchboard-heterogeneous-probe", 5, ("heterogeneous/*.json",), optional=True),
    Phase("report", "switchboard-report", 5, ("final-report/*/RESULTS.md",), core=False),
)
CPU_GATES = {"cpu_gate": "cpu-gate.json", "kernel_gate": "kernel-gate.json", "supervision_gate": "supervision-gate.json",
             "brief_gate": "brief-gate.json", "replay_gate": "replay-gate.json",
             "orchestrator_gate": "orchestrator-gate.json", "ledger_gate": "ledger-gate.json",
             "topology_gate": "topology-gate.json", "suite_gate": "suite-gate.json", "eval_gate": "eval-gate.json",
             "public_gate": "public-gate.json", "router_gate": "router-gate.json", "power_plan": "power-plan.json"}
STATUSES = (*PHASE_STATUSES, "partial")


def _status(phase: Phase, records: Sequence[Path]) -> tuple[str, str | None]:
    if phase.name == "capacity":
        fitted = [path for path in records if not path.name.endswith("-did-not-fit.json")]
        if not fitted:
            return ("did_not_fit", "only did-not-fit capacity records") if records else ("not_run", None)
        return "complete", None
    if not records:
        return "not_run", None
    if records[-1].suffix != ".json":
        return "complete", None
    try:
        value = json.loads(records[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "failed", f"unreadable record {records[-1].name}"
    if isinstance(value, dict):
        if value.get("status") in STATUSES:
            return value["status"], value.get("reason")
        if value.get("passed") is False:
            return "failed", "not passed"
    return "complete", None


def phase_coverage(gpu_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Every phase's status on one GPU from its records (paths relative to the GPU's Switchboard folder)."""
    root = Path(gpu_dir)
    out = {}
    for phase in SWITCHBOARD_PHASES:
        records = phase_records(root, phase) if root.exists() else []
        status, reason = _status(phase, records)
        out[phase.name] = {"status": status, "reason": reason, "cell": phase.cell, "part": phase.part,
                           "core": phase.core, "optional": phase.optional,
                           "records": [str(path.relative_to(root)) for path in records]}
    for name, file_name in CPU_GATES.items():
        path = root / file_name
        out[name] = {"status": "complete" if path.is_file() else "not_run", "reason": None,
                     "cell": f"switchboard-{name.replace('_', '-')}", "part": None,
                     "records": [file_name] if path.is_file() else [], "evidence": "cpu_control"}
    return out


def _json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def capacity_ok(root: Path, records: Sequence[str]) -> bool:
    for name in records:
        value = _json(root / name)
        serving = (value or {}).get("serving") or {}
        if serving and serving.get("total_context") == serving.get("per_slot_context", 0) * serving.get("total_slots", 0):
            return True
    return False


def parity_ok(root: Path, records: Sequence[str]) -> bool:
    for name in records:
        value = _json(root / name) or {}
        pins = value.get("pins") or {}
        if value.get("passed") is True and pins and all((item or {}).get("matches") for item in pins.values()):
            return True
    return False


def final_live_evidence(gpu_dir: str | Path) -> dict[str, Any]:
    """The report barrier (module docstring); lists the qualifying scored matrix records."""
    root = Path(gpu_dir)
    coverage = phase_coverage(root)
    capacity = coverage["capacity"]["status"] == "complete" and capacity_ok(root, coverage["capacity"]["records"])
    parity = coverage["parity"]["status"] == "complete" and parity_ok(root, coverage["parity"]["records"])
    qualified = []
    if capacity and parity:
        for name in coverage["matrix"]["records"]:
            value = _json(root / name)
            if (isinstance(value, dict) and value.get("evidence_class") == "live" and value.get("scored") is True
                    and value.get("passed") is True):
                qualified.append(name)
    return {"live": bool(qualified), "matrix_records": qualified, "capacity": capacity, "parity": parity,
            "coverage": {name: item["status"] for name, item in coverage.items()}}


def public_environment(*, cache_dir: str | Path, lock: Mapping[str, Any], python: str | Path | None,
                       probe_report: Any, bwrap: str | None, work_dir: str | Path,
                       run: Callable[..., Any] | None = None, egress: Sequence[str] = ()) -> dict[str, Any]:
    """Provisioned-input hashes, the isolated-interpreter probe, and the sandbox check (module docstring)."""
    from .marble import DATABASE_REASON, marble_cache_layout, marble_cache_status, probe_marble_environment
    from .public_broker import SandboxUnsupported, sandbox_spec

    paths = marble_cache_layout(cache_dir, lock)
    cache = marble_cache_status(cache_dir, lock)
    probe = (probe_marble_environment(python, lock, marble_root=paths["checkout"], work_dir=work_dir, run=run)
             if cache["marble"]["ready"] else {"supported": False, "reason": "unsupported:marble_cache_not_ready"})
    sandbox, sandbox_reason = None, None
    if probe.get("supported"):
        try:
            binds = [paths["checkout"], *(item for item in (probe.get("prefix"), probe.get("base_prefix")) if item)]
            from .marble import DRIVERS_DIR

            sandbox = sandbox_spec(probe_report, bwrap=bwrap or "", read_only=[*binds, DRIVERS_DIR],
                                   workspace=Path(work_dir) / "marble-workspace").as_dict()
        except SandboxUnsupported as exc:
            sandbox_reason = exc.reason
    else:
        sandbox_reason = probe.get("reason")
    marble_ready = probe.get("supported") is True and sandbox is not None
    scenarios = {
        "research": {"status": "supported" if marble_ready and egress else "unsupported",
                     "reason": None if marble_ready and egress else
                     (sandbox_reason or ("unsupported:network_or_cache_unavailable" if marble_ready else probe.get("reason")))},
        "coding": {"status": "supported" if marble_ready else "unsupported",
                   "reason": None if marble_ready else sandbox_reason or probe.get("reason")},
        "database": {"status": "unsupported", "reason": DATABASE_REASON},
    }
    mast_ready = cache["mast"]["ready"] and cache["mast_data"]["ready"]
    return {"version": LIVE_VERSION, "status": "complete", "evidence_class": "live_probe", "scored": False,
            "cache": cache, "probe": probe, "sandbox": sandbox, "sandbox_reason": sandbox_reason,
            "egress": sorted(egress), "scenarios": scenarios,
            "mast": {"status": "supported" if mast_ready else "unsupported",
                     "reason": None if mast_ready else "unsupported:mast_cache_not_ready"},
            "note": "a failed probe is unsupported, never a score, an upgrade, a hosted judge, or host execution"}


__all__ = [
    "CPU_GATES",
    "LIVE_VERSION",
    "SWITCHBOARD_PHASES",
    "capacity_ok",
    "final_live_evidence",
    "parity_ok",
    "phase_coverage",
    "public_environment",
]
