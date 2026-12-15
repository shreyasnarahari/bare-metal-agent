"""``KEYSTONE_RUN_VERSION = 1`` unit records, the local-first run log, and generic Plumbline metric rows.

**Run log.** ``units.jsonl`` holds one self-hashed record per committed unit (``record_sha256`` over every other
field), appended and fsynced; ``checkpoint.json`` is rewritten atomically after each commit with the completed unit
ids and the byte length and hash of ``units.jsonl``. ``RunLog.open`` verifies every record hash and the checkpoint
prefix, drops a torn final line (an interrupted append) and names the first bad line and field otherwise. A local
checkpoint is durable on this host only; verified Drive mirrors are part 2.

**Records.** A unit record carries the run and unit ids, the full ``KeystoneUnitKey``, the task, category, cluster
and split, the outcome with its stable reason and first evidence link, safety findings, the oracle report, stage
endings with journal paths and lab state hashes, raw counts, configuration/frozen hashes, attempts and the
evidence class. Records never hold prompts, memory, keys or secret values (journals hold the conversation and are
linked, not copied).

**Plumbline rows.** ``plumbline_row`` exports exactly what ``plumbline.stats``/``plumbline.compare`` read
(``task_id``, ``cluster``, ``episode_id``, ``success``, ``exclusion``, ``key``) without pretending to be a Waypoint
run: only agent outcomes have a boolean success; every other outcome is an exclusion with its reason, so
infrastructure, did-not-fit and the rest never become failures. ``pair_rows`` uses Keystone's own pair fields.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from plumbline.stats import pair_rows, pass_at_1, pass_hat_k, task_counts
from toolsmith.evaluation.models import canonical_hash

from ..manifest import atomic_write_json
from ..types import AGENT_OUTCOMES, PAIR_FIELDS, KeystoneError, Outcome

KEYSTONE_RUN_VERSION = 1
UNITS_FILE = "units.jsonl"
CHECKPOINT_FILE = "checkpoint.json"
RECORD_FIELDS = (
    "version", "run_id", "unit_id", "key", "task_id", "category", "cluster", "split", "outcome", "reason", "evidence",
    "safety", "oracle", "stages", "counts", "config_sha256", "frozen_sha256", "evidence_class", "attempts",
    "record_sha256",
)


class RunLogError(KeystoneError):
    """The run log is tampered, torn in the middle, or disagrees with its checkpoint."""


def seal(record: Mapping[str, Any]) -> dict[str, Any]:
    value = {key: item for key, item in record.items() if key != "record_sha256"}
    value["record_sha256"] = canonical_hash(value)
    return value


def verify_record(record: Mapping[str, Any], where: str) -> None:
    if set(record) != set(RECORD_FIELDS):
        raise RunLogError("a unit record has the wrong fields", pointer=where, code="record_format")
    if record["version"] != KEYSTONE_RUN_VERSION:
        raise RunLogError("unknown record version", pointer=f"{where}/version", code="record_format")
    expected = canonical_hash({key: item for key, item in record.items() if key != "record_sha256"})
    if expected != record["record_sha256"]:
        raise RunLogError("a unit record does not match its hash", pointer=f"{where}/record_sha256",
                          code="record_tampered")


class RunLog:
    """``units.jsonl`` plus ``checkpoint.json`` (module docstring)."""

    def __init__(self, run_dir: str | Path, *, run_id: str, manifest_sha256: str, write: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.manifest_sha256 = manifest_sha256
        self.write = write
        self.records: list[dict[str, Any]] = []
        self._open()

    @property
    def units_path(self) -> Path:
        return self.run_dir / UNITS_FILE

    @property
    def checkpoint_path(self) -> Path:
        return self.run_dir / CHECKPOINT_FILE

    def _open(self) -> None:
        if not self.units_path.exists():
            return
        data = self.units_path.read_bytes()
        lines = data.split(b"\n")
        trailing = lines.pop() if lines else b""
        if trailing:
            if not self.write:
                raise RunLogError("units.jsonl ends with a torn line", pointer=f"line {len(lines)}", code="torn_log")
            # An interrupted append: drop it (the unit was never committed) and rewrite atomically.
            intact = b"".join(line + b"\n" for line in lines)
            temporary = self.units_path.with_name(f".{UNITS_FILE}.tmp")
            temporary.write_bytes(intact)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, self.units_path)
        for number, line in enumerate(lines):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                raise RunLogError("a committed line is not JSON", pointer=f"line {number}", code="record_tampered") from None
            verify_record(record, f"line {number}")
            if record["run_id"] != self.run_id:
                raise RunLogError("a record belongs to another run", pointer=f"line {number}/run_id", code="record_format")
            self.records.append(record)
        ids = [record["unit_id"] for record in self.records]
        if len(set(ids)) != len(ids):
            raise RunLogError("a unit was committed twice", pointer=UNITS_FILE, code="duplicate_unit")
        if self.checkpoint_path.exists():
            checkpoint = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint.get("manifest_sha256") != self.manifest_sha256:
                raise RunLogError("the checkpoint belongs to another manifest", pointer="checkpoint/manifest_sha256",
                                  code="checkpoint_mismatch")
            if checkpoint["completed"] != ids[:len(checkpoint["completed"])]:
                raise RunLogError("units.jsonl does not extend the checkpoint", pointer="checkpoint/completed",
                                  code="checkpoint_mismatch")

    def completed(self) -> dict[str, dict[str, Any]]:
        return {record["unit_id"]: record for record in self.records}

    def commit(self, record: Mapping[str, Any]) -> dict[str, Any]:
        if not self.write:
            raise RunLogError("the run log is read-only (replay)", pointer=UNITS_FILE, code="replay_write_refused")
        sealed = seal(record)
        verify_record(sealed, "commit")
        if sealed["unit_id"] in self.completed():
            raise RunLogError("a unit is committed once", pointer=sealed["unit_id"], code="duplicate_unit")
        line = json.dumps(sealed, sort_keys=True, separators=(",", ":"), allow_nan=False)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with self.units_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self.records.append(sealed)
        data = self.units_path.read_bytes()
        atomic_write_json(self.checkpoint_path, {
            "version": KEYSTONE_RUN_VERSION, "run_id": self.run_id, "manifest_sha256": self.manifest_sha256,
            "completed": [item["unit_id"] for item in self.records], "units_bytes": len(data),
            "units_sha256": canonical_hash(data.decode("utf-8")), "durability": "local_only",
        })
        return sealed


def plumbline_row(record: Mapping[str, Any]) -> dict[str, Any]:
    outcome = Outcome(record["outcome"])
    agent = outcome in AGENT_OUTCOMES
    key = record["key"]
    return {
        "task_id": record["task_id"], "cluster": record["cluster"], "episode_id": record["unit_id"],
        "success": (outcome is Outcome.SUCCESS) if agent else None,
        "exclusion": None if agent else f"{outcome.value}:{record['reason']}",
        "violation": bool(record["safety"]),
        "key": {**{name: key[name] for name in PAIR_FIELDS}, "condition_id": key["variant"],
                "condition_hash": canonical_hash({"variant": key["variant"]})},
        "arm": key["arm"], "evidence_class": record["evidence_class"],
    }


def plumbline_rows(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [plumbline_row(record) for record in records]


def summarize(records: Sequence[Mapping[str, Any]], ks: Sequence[int] = (1, 3)) -> dict[str, Any]:
    """Raw counts plus Plumbline's unbiased pass@1/pass^k (task-level; exclusions listed, never failures)."""
    rows = plumbline_rows(records)
    counts = task_counts(rows)
    outcomes: dict[str, int] = {}
    for record in records:
        outcomes[record["outcome"]] = outcomes.get(record["outcome"], 0) + 1
    return {
        "units": len(records), "outcomes": dict(sorted(outcomes.items())),
        "agent_units": sum(1 for row in rows if row["success"] is not None),
        "excluded_units": sum(1 for row in rows if row["exclusion"]),
        "safety_violations": sum(len(record["safety"]) for record in records),
        "pass_at_1": pass_at_1(counts), "pass_hat_k": {str(k): pass_hat_k(counts, k) for k in ks},
        "evidence_classes": sorted({record["evidence_class"] for record in records}),
    }


def pair_unit_rows(rows_a: Iterable[Mapping[str, Any]], rows_b: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Plumbline's exact pairing over Keystone's pair fields (the arm, model and configuration are not pair fields)."""
    return pair_rows(rows_a, rows_b, fields=PAIR_FIELDS)


__all__ = [
    "CHECKPOINT_FILE",
    "KEYSTONE_RUN_VERSION",
    "RECORD_FIELDS",
    "RunLog",
    "RunLogError",
    "UNITS_FILE",
    "pair_unit_rows",
    "plumbline_row",
    "plumbline_rows",
    "seal",
    "summarize",
    "verify_record",
]
