"""Part 2 live orchestration helpers: the phase map, capacity and parity evidence, and verified Drive restore.

**Phases.** ``PLUMBLINE_PHASES`` maps every live notebook cell to the records it
writes under ``MyDrive/toolsmith/records/<gpu>/plumbline/``; ``phase_coverage``
derives each phase's status (``complete``, ``not_run``, ``did_not_fit``,
``unsupported``, ``failed``) from those records alone. ``live_evidence`` is true
only with a fitted capacity record, a parity record, and a complete clean
baseline whose own summary says ``evidence_class: live``; CPU control records
never count, wherever they are copied.

**Capacity and parity evidence.** ``capacity_evidence`` reads the fitted
capacity record of a shape and refuses one whose ``total_context`` is not
``per_slot_context * total_slots``; ``parity_evidence`` requires a passing
tokenizer-parity record whose GGUF size and SHA-256 match the inspected pins.

**Restore.** ``restore_checkpoint`` copies a durable Drive checkpoint into a
fresh local directory (never over active state): the manifest is read first,
the queue backup must match its SHA-256 and pass ``integrity_check``, every
listed artifact must match its byte count and SHA-256, and anything else is
refused (``RestoreRefused``), never repaired. The restored queue keeps every
committed episode; any attempt that was running when the backup was taken is
marked abandoned (no live claim ownership is ever restored), and committed
records are republished to ``records/``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tidemark.eval.live import PHASE_STATUSES, Phase, phase_records
from toolsmith.json_utils import StrictJSONError, strict_json_loads

LIVE_VERSION = 1
PLUMBLINE_PHASES: tuple[Phase, ...] = (
    Phase("capacity", "plumbline-capacity-probe", 1, ("capacity/*.json",)),
    Phase("parity", "plumbline-tokenizer-probe", 1, ("parity/*.json",)),
    Phase("agent_smoke", "plumbline-agent-smoke", 1, ("agent-smoke/*.json",)),
    Phase("autotune", "plumbline-autotune", 2, ("autotune/*-autotune.json",)),
    Phase("clean_baseline", "plumbline-clean-baseline", 2, ("clean-baseline/*-summary.json",)),
)
CPU_GATES = {"cpu_gate": "cpu-gate.json", "suite_gate": "suite-gate.json", "runner_gate": "runner-gate.json"}
SCORED_PHASES = ("clean_baseline",)


class RestoreRefused(RuntimeError):
    """A Drive checkpoint cannot be restored exactly (missing, torn, or changed file); nothing was repaired."""


def _status(phase: Phase, records: Sequence[Path]) -> tuple[str, str | None]:
    if phase.name == "capacity":
        fitted = [path for path in records if not path.name.endswith("-did-not-fit.json")]
        if not fitted:
            return ("did_not_fit", "only did-not-fit capacity records") if records else ("not_run", None)
        return "complete", None
    if not records:
        return "not_run", None
    try:
        value = json.loads(records[-1].read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "failed", f"unreadable record {records[-1].name}"
    if isinstance(value, dict):
        if value.get("status") in PHASE_STATUSES:
            return value["status"], value.get("reason")
        if value.get("passed") is False:
            return "failed", "not passed"
    return "complete", None


def phase_coverage(gpu_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Every live phase's status on one GPU from its records (paths relative to the GPU's Plumbline folder)."""
    root = Path(gpu_dir)
    out = {}
    for phase in PLUMBLINE_PHASES:
        records = phase_records(root, phase) if root.exists() else []
        status, reason = _status(phase, records)
        out[phase.name] = {"status": status, "reason": reason, "cell": phase.cell, "part": phase.part,
                           "records": [str(path.relative_to(root)) for path in records]}
    for name, file_name in CPU_GATES.items():
        path = root / file_name
        out[name] = {"status": "complete" if path.is_file() else "not_run", "reason": None, "cell": f"plumbline-{name.replace('_', '-')}",
                     "part": 2 if name == "runner_gate" else 1, "records": [file_name] if path.is_file() else [],
                     "evidence": "cpu_control"}
    return out


def live_evidence(gpu_dir: str | Path) -> bool:
    """A fitted capacity record, a parity record, and a complete clean baseline that says ``evidence_class: live``."""
    root = Path(gpu_dir)
    coverage = phase_coverage(root)
    if coverage["capacity"]["status"] != "complete" or coverage["parity"]["status"] != "complete":
        return False
    for name in SCORED_PHASES:
        if coverage[name]["status"] != "complete":
            continue
        for record in coverage[name]["records"]:
            try:
                value = json.loads((root / record).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(value, dict) and value.get("evidence_class") == "live" and value.get("passed") is True:
                return True
    return False


def capacity_evidence(gpu_dir: str | Path, shape: str, *, plan_sha256: str | None = None) -> dict[str, Any]:
    """The fitted capacity record for ``shape`` (the one for ``plan_sha256`` when given); refuses bad arithmetic."""
    root = Path(gpu_dir) / "capacity"
    candidates = sorted(path for path in root.glob(f"{shape}-*.json") if not path.name.endswith("-did-not-fit.json"))
    if plan_sha256 is not None:
        candidates = [path for path in candidates if path.stem.endswith(plan_sha256[:12])]
    if not candidates:
        raise FileNotFoundError(f"no fitted {shape} capacity record; run plumbline-capacity-probe first")
    record = json.loads(candidates[-1].read_text(encoding="utf-8"))
    serving = record.get("serving") or {}
    if serving.get("total_context") != serving.get("per_slot_context", 0) * serving.get("total_slots", 0):
        raise ValueError("the capacity record's total_context is not per_slot_context * total_slots")
    return {"record": candidates[-1].name, "serving": serving, "plan_sha256": record.get("plan_sha256"),
            "fit_attempts": record.get("fit_attempts"), "capabilities": record.get("capabilities")}


def parity_evidence(gpu_dir: str | Path, run_id: str) -> dict[str, Any]:
    """The tokenizer-parity record for ``run_id``: parity passed and the GGUF size and SHA-256 match the pins."""
    path = Path(gpu_dir) / "parity" / f"{run_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    pins = record.get("pins") or {}
    matched = all((pins.get(name) or {}).get("matches") for name in ("gguf_sha256", "size"))
    return {"record": path.name, "passed": bool(record.get("passed")), "pins_match": matched,
            "model": record.get("model")}


def restore_checkpoint(drive_dir: str | Path, local_dir: str | Path) -> dict[str, Any]:
    """Restore a durable Drive checkpoint into a fresh local directory (module docstring)."""
    from ..queue import BackupRefused, SQLiteQueue, sha256_file, verify_backup
    from ..runner import QUEUE_PATH, copy_verified

    drive, local = Path(drive_dir), Path(local_dir)
    if (local / QUEUE_PATH).exists() or (local / "experiment.json").exists():
        raise RestoreRefused(f"{local} already holds an experiment; restore only into a fresh directory")
    try:
        manifest = strict_json_loads((drive / "checkpoints" / "checkpoint.json").read_text(encoding="utf-8"))
    except (OSError, StrictJSONError) as exc:
        raise RestoreRefused(f"no readable Drive checkpoint manifest ({type(exc).__name__})") from None
    if not isinstance(manifest, Mapping) or manifest.get("version") != 1:
        raise RestoreRefused("the Drive checkpoint manifest is not version 1")
    entries = [*manifest["files"], *({"relative_path": item["relative_path"], "sha256": item["sha256"], "bytes": item["bytes"]}
                                     for item in manifest["artifacts"])]
    backup = manifest["queue_backup"]
    for entry in [*entries, backup]:
        source = drive / entry["relative_path"]
        if not source.is_file() or source.stat().st_size != entry["bytes"] or sha256_file(source) != entry["sha256"]:
            raise RestoreRefused(f"{entry['relative_path']} is missing on Drive or differs from the checkpoint manifest")
    try:
        verify_backup(drive / backup["relative_path"], experiment_sha256=manifest["experiment_sha256"],
                      sha256=backup["sha256"])
    except BackupRefused as exc:
        raise RestoreRefused(str(exc)) from None
    for entry in entries:
        copy_verified(drive / entry["relative_path"], local / entry["relative_path"])
    copy_verified(drive / backup["relative_path"], local / QUEUE_PATH)
    copy_verified(drive / backup["relative_path"], local / backup["relative_path"])
    copy_verified(drive / "checkpoints" / "checkpoint.json", local / "checkpoints" / "checkpoint.json")
    from ..manifest import load_experiment_manifest

    experiment = load_experiment_manifest(local / "experiment.json")
    if experiment.sha256 != manifest["experiment_sha256"]:
        raise RestoreRefused("the restored experiment manifest does not hash to the checkpoint's experiment")
    queue = SQLiteQueue(local / QUEUE_PATH, experiment_sha256=manifest["experiment_sha256"],
                        grid_sha256=manifest["grid_sha256"])
    try:
        queue.lock()
        released = queue.release_restored_claims()
        republished = []
        for row in queue.committed():
            record = next((item for item in row["artifacts"] if item["logical_name"] == "record"), None)
            if record is not None:
                copy_verified(local / record["relative_path"], local / "records" / f"{row['episode_id']}.json")
                republished.append(row["episode_id"])
        counts = queue.counts()
    finally:
        queue.close()
    return {"revision": manifest["revision"], "committed": manifest["committed"], "files": len(entries) + 1,
            "released_claims": released, "republished": len(republished), "episodes": counts["episodes"],
            "experiment_sha256": manifest["experiment_sha256"], "queue_backup_sha256": backup["sha256"]}


__all__ = [
    "CPU_GATES",
    "LIVE_VERSION",
    "PLUMBLINE_PHASES",
    "RestoreRefused",
    "SCORED_PHASES",
    "capacity_evidence",
    "live_evidence",
    "parity_evidence",
    "phase_coverage",
    "restore_checkpoint",
]
