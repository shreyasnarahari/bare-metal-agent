"""The six-mode paired matrix and the public-benchmark unit runner: identity, balanced order, claims, resume, mirrors.

**Matrix units.** A ``MatrixKey`` is ``(benchmark, revision, task_id, variant,
mode, repeat, dataset_hash, model_hash, context_hash, frozen_config_hash)``; its
``pair_key`` drops ``mode``, so two modes' units pair exactly when everything
else is identical. ``frozen_config_hash`` is the shared frozen serving/scheduler
shape; each mode's intended differences live in its own mode run manifest.

**Order.** ``balanced_blocks`` sorts the cells (task, variant, repeat), shuffles
them with the declared seed, cuts blocks of ``block_size`` (the frozen episode
workers, so every mode keeps its concurrency), and gives block ``i`` row
``i mod rows`` of a Williams square over the six modes (each mode runs first
equally often and follows every other mode equally often). The exact order is
in the matrix manifest.

**Execution.** ``run_matrix`` runs blocks in order; within a block each mode's
eligible units run through that mode's own resumable runner with ``only=``
(``run_react_baseline`` or ``run_plan_mode``: their claims, self-hashed results,
journals, bounded infrastructure retries, and replay verification). After each
block and mode the run directory is mirrored and hash-verified; a unit is
``durable`` only then. A (task, variant, mode) the mode cannot run is recorded
``unsupported`` with its reason at the matrix level, never dropped. An
interrupted mode run (``RunInterrupted``) calls ``restart`` up to
``max_restarts`` times, then stops with ``MatrixInterrupted`` and its records
kept; exhausted unit retries are the runners' ``infrastructure_retries_exhausted``.

**Resume.** ``open_matrix_manifest`` refuses a different manifest
(``MatrixManifestMismatch``): a changed task list, spec, model, or
configuration needs a new run id. Completed units are verified and kept by the
mode runners; ``matrix_units.jsonl`` is append-only, each record self-hashed,
and a torn last line is reported, not trusted.

**Pairing.** ``pair_records`` joins two modes on ``pair_key`` with agent
outcomes on both sides and lists every unpaired id with its reason.
``timing_comparable`` additionally requires identical initial cache state, GPU,
shape, concurrency, affinity, generation path, and phase segment.

**Public units.** ``PublicRun`` gives each public-benchmark unit an exclusive
claim file, a self-hashed record in ``units.jsonl``, bounded infrastructure
retries (``InfrastructureError``; exhaustion is
``infrastructure_retries_exhausted``, never a task result), and exact resume.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json

from ..types import CLEAN, INFRASTRUCTURE_ONLY, Mode, Outcome

MATRIX_VERSION = 1
MATRIX_MODES = ("react", "plan_solve", "rewoo", "dag", "adapt", "waypoint")
TIMING_FIELDS = ("initial_cache_state", "gpu", "shape", "concurrency", "affinity", "generation_path", "phase_segment")


class MatrixManifestMismatch(RuntimeError):
    """The run directory holds a different matrix manifest: start a new run id."""


class MatrixInterrupted(RuntimeError):
    """A mode run was interrupted more often than ``max_restarts`` allows; completed units are kept."""


class InfrastructureError(RuntimeError):
    """A public unit could not run for infrastructure reasons (server, driver, transport): retried, never scored."""


@dataclass(frozen=True)
class MatrixKey:
    benchmark: str
    revision: str
    task_id: str
    variant: str
    mode: str
    repeat: int
    dataset_hash: str
    model_hash: str
    context_hash: str
    frozen_config_hash: str

    def __post_init__(self) -> None:
        if self.mode not in MATRIX_MODES:
            raise ValueError(f"mode must be one of {MATRIX_MODES}")
        if not isinstance(self.repeat, int) or isinstance(self.repeat, bool) or self.repeat < 0:
            raise ValueError("repeat must be a non-negative integer")

    @property
    def unit_key(self) -> str:
        return "mu_" + canonical_hash(asdict(self))[:24]

    @property
    def pair_key(self) -> str:
        value = asdict(self)
        value.pop("mode")
        return "pk_" + canonical_hash(value)[:24]

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "unit_key": self.unit_key, "pair_key": self.pair_key}


def williams_rows(count: int) -> list[list[int]]:
    """A Williams Latin square: every treatment once per row and column; first-order carryover balanced."""
    if count < 1:
        raise ValueError("count must be positive")
    first, low, high = [0], 1, count - 1
    while len(first) < count:
        first.append(low)
        low += 1
        if len(first) < count:
            first.append(high)
            high -= 1
    rows = [[(value + shift) % count for value in first] for shift in range(count)]
    if count % 2:
        rows += [list(reversed(row)) for row in rows]
    return rows


@dataclass(frozen=True)
class Block:
    index: int
    cells: tuple[tuple[str, str, int], ...]  # (task_id, variant, repeat)
    modes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"index": self.index, "cells": [list(cell) for cell in self.cells], "modes": list(self.modes)}


def balanced_blocks(cells: Sequence[tuple[str, str, int]], modes: Sequence[str] = MATRIX_MODES, *, block_size: int,
                    seed: int = 0) -> list[Block]:
    """Seeded shuffled blocks of ``block_size`` cells, each with a Williams-square mode order (module docstring)."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if len(set(cells)) != len(cells):
        raise ValueError("duplicate matrix cells")
    ordered = sorted(cells)
    random.Random(seed).shuffle(ordered)
    rows = williams_rows(len(modes))
    return [Block(index, tuple(ordered[start:start + block_size]), tuple(modes[i] for i in rows[index % len(rows)]))
            for index, start in enumerate(range(0, len(ordered), block_size))]


@dataclass(frozen=True)
class MatrixManifest:
    run_id: str
    benchmark: str
    revision: str
    dataset_sha256: str
    model_hash: str
    context_hash: str
    frozen_config_hash: str
    modes: tuple[str, ...]
    blocks: tuple[Block, ...]
    mode_runs: Mapping[str, Mapping[str, Any]]  # mode -> {run_id, configuration_sha256, manifest_sha256}
    unsupported: Mapping[str, str]  # matrix unit key -> reason
    timing: Mapping[str, Any]  # the TIMING_FIELDS identity of this run
    policy: str  # pinned | work_conserving
    seed: int = 0
    version: int = MATRIX_VERSION

    def __post_init__(self) -> None:
        if tuple(sorted(self.modes)) != tuple(sorted(MATRIX_MODES)):
            raise ValueError("the matrix runs all six modes")
        if set(self.mode_runs) != set(self.modes):
            raise ValueError("every mode names its run")
        if self.policy not in ("pinned", "work_conserving"):
            raise ValueError("policy is pinned or work_conserving (never both in one matrix)")
        if set(self.timing) != set(TIMING_FIELDS):
            raise ValueError(f"timing identity has exactly {TIMING_FIELDS}")

    def key(self, task_id: str, variant: str, mode: str, repeat: int) -> MatrixKey:
        return MatrixKey(self.benchmark, self.revision, task_id, variant, mode, repeat, self.dataset_sha256,
                         self.model_hash, self.context_hash, self.frozen_config_hash)

    @property
    def order(self) -> list[dict[str, Any]]:
        """The exact execution order: one entry per (block, mode) with its matrix unit keys."""
        out = []
        for block in self.blocks:
            for mode in block.modes:
                out.append({"block": block.index, "mode": mode,
                            "units": [self.key(t, v, mode, r).unit_key for t, v, r in block.cells]})
        return out

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "run_id": self.run_id, "benchmark": self.benchmark, "revision": self.revision,
                "dataset_sha256": self.dataset_sha256, "model_hash": self.model_hash, "context_hash": self.context_hash,
                "frozen_config_hash": self.frozen_config_hash, "modes": list(self.modes),
                "blocks": [block.as_dict() for block in self.blocks],
                "mode_runs": {mode: dict(value) for mode, value in sorted(self.mode_runs.items())},
                "unsupported": dict(sorted(self.unsupported.items())), "timing": dict(sorted(self.timing.items())),
                "policy": self.policy, "seed": self.seed, "order": self.order}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def open_matrix_manifest(path: str | Path, manifest: MatrixManifest) -> MatrixManifest:
    """Write the manifest before any work, or verify an existing one is identical (exact resume only)."""
    path = Path(path)
    value = {**manifest.as_dict(), "sha256": manifest.sha256}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != value:
            changed = sorted(key for key in set(existing) | set(value) if existing.get(key) != value.get(key))
            raise MatrixManifestMismatch(f"{path} holds another matrix (fields {changed[:6]}); use a new run id")
        return manifest
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, value)
    return manifest


def build_matrix_manifest(run_id: str, *, suite: Any, dataset: Any, mode_manifests: Mapping[str, Any],
                          frozen_config_hash: str, context: Mapping[str, Any], timing: Mapping[str, Any], policy: str,
                          block_size: int, seed: int = 0, sandbox_backend: bool = False) -> MatrixManifest:
    """The own-suite matrix: every declared (task, variant, repeat) cell. A cell a mode's run does not declare (a
    fault variant in a plan mode) is listed ``unsupported`` with its reason; a cell the mode run declares but cannot
    run (a sandbox task in a plan mode, or without a proven sandbox) runs through that runner, which records its own
    ``unsupported`` result."""
    from dataclasses import replace

    from .datasets import own_mode_eligibility

    if set(mode_manifests) != set(MATRIX_MODES):
        raise ValueError(f"the matrix needs one run manifest per mode {MATRIX_MODES}")
    models = {canonical_hash(dict(m.model)) for m in mode_manifests.values()}
    if len(models) != 1:
        raise ValueError("every mode must run the same model")
    repeats = {m.repeats for m in mode_manifests.values()}
    if len(repeats) != 1:
        raise ValueError("every mode must declare the same repeats")
    repeat_count = repeats.pop()
    task_ids = set(mode_manifests["react"].task_ids)
    if any(set(m.task_ids) != task_ids for m in mode_manifests.values()):
        raise ValueError("every mode must declare the same task ids")
    by_id = suite.by_id()
    cells = []
    for item in dataset.items:
        task_id, variant = item.item_id.split("|", 1)
        if item.eligible and task_id in task_ids:
            cells.extend((task_id, variant, repeat) for repeat in range(repeat_count))
    blocks = balanced_blocks(cells, MATRIX_MODES, block_size=block_size, seed=seed)
    manifest = MatrixManifest(run_id, dataset.benchmark, canonical_hash(dataset.revision), dataset.sha256, models.pop(),
                              canonical_hash(dict(context)), frozen_config_hash, MATRIX_MODES, tuple(blocks),
                              {mode: {"run_id": m.run_id, "configuration_sha256": m.configuration_sha256,
                                      "manifest_sha256": m.sha256} for mode, m in mode_manifests.items()},
                              {}, dict(timing), policy, seed)
    declared = {mode: mode_unit_ids(mode, suite, mode_manifests[mode]) for mode in MATRIX_MODES}
    unsupported = {}
    for task_id, variant, repeat in cells:
        for mode in MATRIX_MODES:
            if (task_id, variant, repeat) not in declared[mode]:
                reason = own_mode_eligibility(by_id[task_id], variant, mode, sandbox_backend=sandbox_backend)
                unsupported[manifest.key(task_id, variant, mode, repeat).unit_key] = reason or "unsupported:not_declared"
    return replace(manifest, unsupported=unsupported)


class MatrixLog:
    """``matrix_units.jsonl``: append-only, every record self-hashed; a torn last line is reported, not trusted."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, event: str, **fields: Any) -> dict[str, Any]:
        record = {"event": event, **fields}
        record["record_sha256"] = canonical_hash(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return record

    def read(self) -> tuple[list[dict[str, Any]], list[str]]:
        if not self.path.exists():
            return [], []
        records, problems = [], []
        lines = self.path.read_text(encoding="utf-8").split("\n")
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                problems.append(f"line {number}: torn or invalid JSON")
                continue
            digest = record.pop("record_sha256", None)
            if digest != canonical_hash(record):
                problems.append(f"line {number}: record hash mismatch")
                continue
            records.append({**record, "record_sha256": digest})
        return records, problems


def mode_unit_ids(mode: str, suite: Any, manifest: Any) -> dict[tuple[str, str, int], str]:
    """``(task_id, variant, repeat) -> unit id`` for one mode's run manifest (its own runner's unit identity)."""
    if Mode(mode) is Mode.REACT:
        from .react import plan_units
    else:
        from ..modes import plan_units
    return {(unit.task.task_id, unit.variant, unit.repeat): unit.unit_id for unit in plan_units(suite, manifest)}


@dataclass
class MatrixResult:
    run_dir: Path
    manifest: MatrixManifest
    records: list[dict[str, Any]]
    restarts: int
    problems: list[str] = field(default_factory=list)


def run_matrix(manifest: MatrixManifest, *, run_dir: str | Path, suite: Any, mode_manifests: Mapping[str, Any],
               run_mode: Callable[[str, list[str]], Any], mirror: Callable[[str], Mapping[str, Any]] | None = None,
               restart: Callable[[], None] | None = None, max_restarts: int = 2) -> MatrixResult:
    """Run the matrix in its declared order (module docstring). ``run_mode(mode, unit_ids)`` runs those units of
    that mode's run (``only=``) and returns its run object; ``mirror(mode)`` copies that mode's run directory to
    durable storage and returns ``verify_mirror``'s result."""
    from .react import RunInterrupted

    run_dir = Path(run_dir)
    manifest = open_matrix_manifest(run_dir / "matrix.json", manifest)
    log = MatrixLog(run_dir / "matrix_units.jsonl")
    previous, problems = log.read()
    recorded = {r["unit_key"] for r in previous if r["event"] in ("unit_recorded", "unit_unsupported")}
    durable = {r["unit_key"] for r in previous if r["event"] == "unit_durable"}
    ids = {mode: mode_unit_ids(mode, suite, mode_manifests[mode]) for mode in manifest.modes}
    restarts = 0
    for block in manifest.blocks:
        for mode in block.modes:
            keys = {cell: manifest.key(cell[0], cell[1], mode, cell[2]) for cell in block.cells}
            for cell, key in keys.items():
                if key.unit_key in manifest.unsupported and key.unit_key not in recorded:
                    log.append("unit_unsupported", unit_key=key.unit_key, pair_key=key.pair_key, mode=mode, block=block.index,
                               task_id=cell[0], variant=cell[1], repeat=cell[2], outcome=Outcome.UNSUPPORTED.value,
                               task_success=None, reason_code=manifest.unsupported[key.unit_key])
                    recorded.add(key.unit_key)
            runnable = {cell: key for cell, key in keys.items() if key.unit_key not in manifest.unsupported}
            missing = [cell for cell in runnable if cell not in ids[mode]]
            if missing:
                raise ValueError(f"{mode}: the mode run does not declare cells {missing[:3]}")
            if all(key.unit_key in durable for key in runnable.values()):
                continue
            unit_ids = [ids[mode][cell] for cell in runnable]
            while True:
                try:
                    result = run_mode(mode, unit_ids)
                    break
                except RunInterrupted:
                    if restart is None or restarts >= max_restarts:
                        raise MatrixInterrupted(f"{mode} block {block.index}: interrupted after {restarts} restart(s); "
                                                "completed units are kept") from None
                    restarts += 1
                    restart()
            latest = {r.unit_id: r for r in result.results}
            for cell, key in runnable.items():
                unit = latest.get(ids[mode][cell])
                if unit is None:
                    raise RuntimeError(f"{mode}: unit {ids[mode][cell]} produced no result")
                if key.unit_key not in recorded:
                    log.append("unit_recorded", unit_key=key.unit_key, pair_key=key.pair_key, mode=mode, block=block.index,
                               task_id=cell[0], variant=cell[1], repeat=cell[2], mode_run_id=manifest.mode_runs[mode]["run_id"],
                               mode_unit_id=unit.unit_id, outcome=unit.outcome, task_success=unit.task_success,
                               reason_code=unit.reason_code, result_sha256=unit.result_sha256, model_calls=unit.model_calls,
                               attempt=unit.attempt)
                    recorded.add(key.unit_key)
            if mirror is not None:
                verified = dict(mirror(mode))
                if not verified.get("durable"):
                    raise RuntimeError(f"{mode} block {block.index}: the mirror did not verify ({verified.get('missing_count')} "
                                       f"missing, {verified.get('mismatched_count')} mismatched)")
                for key in runnable.values():
                    if key.unit_key not in durable:
                        log.append("unit_durable", unit_key=key.unit_key, mode=mode, block=block.index,
                                   files=verified.get("files"))
                        durable.add(key.unit_key)
    records, more = log.read()
    return MatrixResult(run_dir, manifest, records, restarts, problems + more)


def latest_matrix_units(records: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The recorded outcome per matrix unit key (recorded or unsupported), with ``durable`` set from the log."""
    out: dict[str, dict[str, Any]] = {}
    for record in records:
        if record["event"] in ("unit_recorded", "unit_unsupported"):
            out[record["unit_key"]] = {**record, "durable": False}
    for record in records:
        if record["event"] == "unit_durable" and record["unit_key"] in out:
            out[record["unit_key"]]["durable"] = True
    return out


def pair_records(units: Mapping[str, Mapping[str, Any]], left: str, right: str) -> dict[str, Any]:
    """``right`` minus ``left`` success on matching pair keys with agent outcomes on both; every other id listed."""
    sides: dict[str, dict[str, Mapping[str, Any]]] = {left: {}, right: {}}
    for record in units.values():
        if record["mode"] in sides:
            sides[record["mode"]][record["pair_key"]] = record
    pairs, unpaired = [], []
    for pair_key in sorted(set(sides[left]) | set(sides[right])):
        a, b = sides[left].get(pair_key), sides[right].get(pair_key)
        ident = a or b
        base = {"pair_key": pair_key, "task_id": ident["task_id"], "variant": ident["variant"], "repeat": ident["repeat"]}
        if a is None or b is None:
            unpaired.append({**base, "reason": f"missing_{left if a is None else right}"})
        elif a["task_success"] is None or b["task_success"] is None:
            unpaired.append({**base, "reason": "not_agent_outcome", left: a["outcome"], right: b["outcome"],
                             "reasons": {left: a.get("reason_code"), right: b.get("reason_code")}})
        else:
            pairs.append({**base, left: a["outcome"], right: b["outcome"],
                          "difference": int(b["task_success"]) - int(a["task_success"])})
    from toolsmith.evaluation.metrics import paired_bootstrap

    differences = [float(p["difference"]) for p in pairs]
    return {"left": left, "right": right, "pairs": len(pairs), "rows": pairs, "unpaired": unpaired,
            "mean_difference": sum(differences) / len(differences) if differences else None,
            "bootstrap_95": paired_bootstrap(differences, seed=0) if differences else None}


def timing_comparable(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    """The timing-identity fields that differ (empty: the two runs' timings may be compared)."""
    return [name for name in TIMING_FIELDS if left.get(name) != right.get(name)]


# Public-benchmark units


@dataclass(frozen=True)
class PublicUnit:
    benchmark: str
    item_id: str
    strategy: str  # mode/strategy label (e.g. adapt@d2, direct, plan_solve, dag)
    repeat: int
    dataset_sha256: str
    configuration_sha256: str

    @property
    def unit_id(self) -> str:
        return "pu_" + canonical_hash(asdict(self))[:24]


class PublicManifestMismatch(RuntimeError):
    """The run directory holds a different public-benchmark manifest: use a new run id."""


class PublicRun:
    """Claims, self-hashed records, bounded infrastructure retries, and exact resume for public-benchmark units."""

    def __init__(self, run_dir: str | Path, manifest: Mapping[str, Any]) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.run_dir / "manifest.json"
        value = {**dict(manifest), "sha256": canonical_hash(dict(manifest))}
        if path.exists():
            existing = json.loads(path.read_text(encoding="utf-8"))
            if existing != value:
                raise PublicManifestMismatch(f"{path} holds another manifest; use a new run id")
        else:
            atomic_write_json(path, value)
        self.manifest = value
        self.log = MatrixLog(self.run_dir / "units.jsonl")

    def completed(self) -> dict[str, dict[str, Any]]:
        records, _ = self.log.read()
        done: dict[str, dict[str, Any]] = {}
        for record in records:
            if record["event"] == "unit_finished" and record["outcome"] != Outcome.INFRASTRUCTURE.value:
                evidence = record.get("evidence")
                if evidence and (not (self.run_dir / evidence).exists()
                                 or canonical_file_sha256(self.run_dir / evidence) != record.get("evidence_sha256")):
                    continue  # a lost or edited evidence file is not a completed unit
                done[record["unit_id"]] = record
        return done

    def attempts(self, unit_id: str) -> int:
        records, _ = self.log.read()
        return sum(1 for r in records if r["event"] == "unit_finished" and r["unit_id"] == unit_id)

    def run(self, units: Sequence[PublicUnit], work: Callable[[PublicUnit, int], Mapping[str, Any]], *,
            retries: int = 2, sleep: Callable[[float], None] = time.sleep) -> list[dict[str, Any]]:
        """Run every unit not completed; ``work(unit, attempt)`` returns the result fields (``outcome``,
        ``task_success``, ``reason_code``, optional ``evidence`` relative path, counts)."""
        done = self.completed()
        for unit in units:
            if unit.unit_id in done:
                continue
            claim = self.run_dir / "claims" / f"{unit.unit_id}.claim"
            claim.parent.mkdir(parents=True, exist_ok=True)
            try:
                handle = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(handle)
            except FileExistsError:
                raise RuntimeError(f"{unit.unit_id} is claimed by another worker (remove a stale claim by hand)") from None
            try:
                attempt = self.attempts(unit.unit_id) + 1
                while True:
                    started = time.perf_counter()
                    try:
                        fields = dict(work(unit, attempt))
                        outcome = Outcome(fields.pop("outcome"))
                    except InfrastructureError as exc:
                        exhausted = attempt > retries
                        outcome = Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED if exhausted else Outcome.INFRASTRUCTURE
                        fields = {"task_success": None, "reason_code": f"infrastructure:{str(exc)[:120]}"}
                    if outcome in INFRASTRUCTURE_ONLY:
                        fields["task_success"] = None
                    evidence = fields.get("evidence")
                    if evidence:
                        fields["evidence_sha256"] = canonical_file_sha256(self.run_dir / evidence)
                    self.log.append("unit_finished", unit_id=unit.unit_id, unit=asdict(unit), attempt=attempt,
                                    outcome=outcome.value, wall_s=round(time.perf_counter() - started, 4), **fields)
                    if outcome is not Outcome.INFRASTRUCTURE:
                        break
                    attempt += 1
                    sleep(min(30.0, 2.0 ** attempt))
            finally:
                claim.unlink(missing_ok=True)
        done = self.completed()
        return [done[unit.unit_id] for unit in units if unit.unit_id in done]


def canonical_file_sha256(path: str | Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def outcome_counts(records: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(r["outcome"] for r in records).items()))


__all__ = [
    "Block",
    "InfrastructureError",
    "MATRIX_MODES",
    "MatrixInterrupted",
    "MatrixKey",
    "MatrixLog",
    "MatrixManifest",
    "MatrixManifestMismatch",
    "MatrixResult",
    "PublicManifestMismatch",
    "PublicRun",
    "PublicUnit",
    "TIMING_FIELDS",
    "balanced_blocks",
    "build_matrix_manifest",
    "latest_matrix_units",
    "mode_unit_ids",
    "open_matrix_manifest",
    "outcome_counts",
    "pair_records",
    "run_matrix",
    "timing_comparable",
    "williams_rows",
]
