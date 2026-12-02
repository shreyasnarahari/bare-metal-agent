"""Strict dataset manifests: the own suite and the three pinned public benchmarks, ids, selection, and eligibility.

A ``DatasetManifest`` names one benchmark, its pinned revision (from
``evaluation/locks/waypoint.json``), the split, how ids were selected, and every
item in a declared order: ``item_id``, original ``position``, a ``stratum``
(own: shape; TravelPlanner: ``level/days``; WorfBench: ``source``; TextCraft:
``seed``), the payload hash, and eligibility with its reason. Ineligible items
stay listed; nothing is deleted to improve a denominator. The manifest's
``sha256`` is the ``dataset_hash`` of every matrix unit.

Selection is deterministic: ``select`` sorts by id, shuffles with the declared
seed (``toolsmith.evaluation.metrics.deterministic_subset``), and returns the
chosen items in original position order; with ``per_stratum`` it does that per
stratum. A subset is labeled (``validation_subset`` for TravelPlanner,
``subset`` otherwise) and never ``full``.

``require`` refuses unknown, duplicate, or misaligned ids before any scoring.
``screen_payload`` refuses secret-like or non-finite payloads.

Mode eligibility for the own suite (``own_mode_eligibility``): plan modes run
the ``clean`` variant only and no sandbox task (both stay listed as
``unsupported`` with their reasons); ``react`` needs a proven sandbox for
sandbox tasks.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.metrics import deterministic_subset
from toolsmith.evaluation.models import canonical_hash

from ..tasks import ROOT, find_secrets
from ..types import CLEAN, Environment, Mode

LOCK_PATH = ROOT / "evaluation" / "locks" / "waypoint.json"
DATASET_VERSION = 1
BENCHMARKS = ("waypoint_own", "textcraft", "travelplanner", "worfbench")
SELECTIONS = ("full", "subset", "validation_subset", "seeds")
_ITEM_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:|-]{0,127}")
_HASH = re.compile(r"[0-9a-f]{64}")
PLAN_MODE_SANDBOX = "unsupported:plan_mode_sandbox_workspace_pending"
PLAN_MODE_FAULT_VARIANT = "unsupported:plan_mode_fault_variant_pending"
NO_PROVEN_SANDBOX = "unsupported:no_proven_sandbox"


class DatasetError(ValueError):
    """A manifest, lock, id list, or payload breaks a rule; every problem found is listed."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems) if problems else "invalid dataset")
        self.problems = tuple(problems)


def load_lock(path: str | Path = LOCK_PATH) -> dict[str, Any]:
    """The pinned identities; every file hash must be a sha256 hex digest."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if value.get("version") != 1:
        problems.append("lock version must be 1")
    benchmarks = value.get("benchmarks") or {}
    for name in ("textcraft", "travelplanner", "worfbench"):
        if name not in benchmarks:
            problems.append(f"lock lacks {name}")
            continue
        for section in ("source", "dataset", "database", "embedding_model"):
            files = (benchmarks[name].get(section) or {}).get("files") or {}
            problems += [f"{name}.{section}.{key}: not a sha256" for key, digest in files.items()
                         if not isinstance(digest, str) or not _HASH.fullmatch(digest)]
        commit = (benchmarks[name].get("source") or {}).get("commit")
        if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
            problems.append(f"{name}: source commit must be a full git sha")
    if problems:
        raise DatasetError(problems)
    return value


def lock_sha256(path: str | Path = LOCK_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def screen_payload(value: Any, *, where: str = "payload") -> list[str]:
    """Problems with a public input: secret-like text or non-finite numbers (pattern names only, never the match)."""
    problems = []

    def walk(item: Any) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            problems.append(f"{where}: non-finite number")
        elif isinstance(item, Mapping):
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    text = json.dumps(value, sort_keys=True, default=str)
    problems += [f"{where}: secret-like text ({pattern})" for pattern in find_secrets(text)]
    return problems


@dataclass(frozen=True)
class DatasetItem:
    item_id: str
    position: int | None
    stratum: str
    payload_sha256: str
    eligible: bool = True
    reason: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item_id, str) or not _ITEM_ID.fullmatch(self.item_id):
            raise DatasetError([f"item id {self.item_id!r} is not a safe id"])
        if self.position is not None and (not isinstance(self.position, int) or isinstance(self.position, bool)
                                          or self.position < 0):
            raise DatasetError([f"{self.item_id}: position must be a non-negative integer"])
        if not _HASH.fullmatch(self.payload_sha256):
            raise DatasetError([f"{self.item_id}: payload_sha256 must be a sha256 hex digest"])
        if self.eligible == (self.reason is not None):
            raise DatasetError([f"{self.item_id}: an ineligible item (only) carries a reason"])

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetManifest:
    benchmark: str
    revision: Mapping[str, Any]
    split: str
    selection: Mapping[str, Any]
    items: tuple[DatasetItem, ...]
    version: int = DATASET_VERSION
    notes: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        problems = []
        if self.benchmark not in BENCHMARKS:
            problems.append(f"benchmark must be one of {BENCHMARKS}")
        if self.selection.get("kind") not in SELECTIONS:
            problems.append(f"selection kind must be one of {SELECTIONS}")
        if self.benchmark == "travelplanner" and self.selection.get("kind") == "subset":
            problems.append("a TravelPlanner subset is labeled validation_subset")
        if self.selection.get("kind") == "full" and self.selection.get("population") not in (None, len(self.items)):
            problems.append("a full selection holds every item of the population")
        ids = [item.item_id for item in self.items]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            problems.append(f"duplicate item ids {duplicates[:5]}")
        positions = [item.position for item in self.items if item.position is not None]
        if len(set(positions)) != len(positions):
            problems.append("duplicate original positions")
        if problems:
            raise DatasetError(problems)
        object.__setattr__(self, "items", tuple(self.items))
        object.__setattr__(self, "notes", tuple(self.notes))
        object.__setattr__(self, "revision", dict(self.revision))
        object.__setattr__(self, "selection", dict(self.selection))

    @property
    def ids(self) -> list[str]:
        return [item.item_id for item in self.items]

    @property
    def eligible_ids(self) -> list[str]:
        return [item.item_id for item in self.items if item.eligible]

    @property
    def ineligible(self) -> dict[str, str]:
        return {item.item_id: item.reason for item in self.items if not item.eligible}

    def by_id(self) -> dict[str, DatasetItem]:
        return {item.item_id: item for item in self.items}

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "benchmark": self.benchmark, "revision": dict(self.revision), "split": self.split,
                "selection": dict(self.selection), "items": [item.as_dict() for item in self.items],
                "notes": list(self.notes)}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DatasetManifest:
        expected = {"version", "benchmark", "revision", "split", "selection", "items", "notes"}
        unknown = set(value) - expected - {"sha256"}
        if unknown or set(value) < expected:
            raise DatasetError([f"manifest fields differ: unknown {sorted(unknown)}, missing {sorted(expected - set(value))}"])
        if value["version"] != DATASET_VERSION:
            raise DatasetError([f"manifest version {value['version']!r} is not {DATASET_VERSION}"])
        manifest = cls(value["benchmark"], value["revision"], value["split"], value["selection"],
                       tuple(DatasetItem(**item) for item in value["items"]), value["version"], tuple(value["notes"]))
        if "sha256" in value and value["sha256"] != manifest.sha256:
            raise DatasetError(["the manifest does not rebuild its own sha256"])
        return manifest

    def require(self, ids: Iterable[str], *, eligible: bool = True) -> list[str]:
        """``ids`` exactly as declared (known, unique, and in manifest order); refuse anything else before scoring."""
        ids = list(ids)
        known = self.by_id()
        problems = [f"unknown id {item!r}" for item in ids if item not in known]
        if len(set(ids)) != len(ids):
            problems.append("duplicate ids")
        if eligible:
            problems += [f"ineligible id {item!r} ({known[item].reason})" for item in ids if item in known
                         and not known[item].eligible]
        order = {item: index for index, item in enumerate(self.ids)}
        if not problems and [order[item] for item in ids] != sorted(order[item] for item in ids):
            problems.append("ids are not in manifest order (misaligned)")
        if problems:
            raise DatasetError(problems)
        return ids


def select(items: Sequence[DatasetItem], *, count: int | None = None, per_stratum: int | None = None,
           seed: int = 0) -> list[DatasetItem]:
    """Deterministic selection (module docstring); ``None`` for both keeps every item."""
    if count is not None and per_stratum is not None:
        raise ValueError("select by count or per_stratum, not both")
    if count is None and per_stratum is None:
        chosen = list(items)
    elif count is not None:
        chosen = deterministic_subset(list(items), min(count, len(items)), seed=seed, id_key="item_id")
    else:
        groups: dict[str, list[DatasetItem]] = defaultdict(list)
        for item in items:
            groups[item.stratum].append(item)
        chosen = [picked for stratum in sorted(groups)
                  for picked in deterministic_subset(groups[stratum], min(per_stratum, len(groups[stratum])), seed=seed,
                                                     id_key="item_id")]
    order = {item.item_id: index for index, item in enumerate(items)}
    if all(item.position is not None for item in items):  # original positions decide the order
        return sorted(chosen, key=lambda item: item.position)
    return sorted(chosen, key=lambda item: order[item.item_id])


def _selection(kind: str, population: Sequence[DatasetItem], chosen: Sequence[DatasetItem], *, count: int | None,
               per_stratum: int | None, seed: int) -> dict[str, Any]:
    return {"kind": kind, "count": count, "per_stratum": per_stratum, "seed": seed, "population": len(population),
            "population_sha256": canonical_hash([item.as_dict() for item in population]), "selected": len(chosen),
            "rule": "toolsmith deterministic_subset: sort by id, seeded shuffle, first count, original order"}


# The own suite


def own_items(suite: Any, *, task_ids: Sequence[str] | None = None, variants: str = "all") -> list[DatasetItem]:
    """One item per (task, variant): id ``<task_id>|<variant>``, stratum = shape."""
    if variants not in ("all", "clean"):
        raise ValueError("variants is 'all' or 'clean'")
    tasks = suite.select(task_ids) if task_ids is not None else list(suite.tasks)
    items = []
    for position, task in enumerate(tasks):
        for variant in task.variants():
            if variants == "clean" and variant != CLEAN:
                continue
            problems = screen_payload(task.as_dict(), where=task.task_id)
            items.append(DatasetItem(f"{task.task_id}|{variant}", None, task.shape.value,
                                     canonical_hash({"task": task.as_dict(), "variant": variant}),
                                     not problems, "unsafe_payload" if problems else None))
    return items


def own_manifest(suite: Any, *, task_ids: Sequence[str] | None = None, variants: str = "all") -> DatasetManifest:
    items = own_items(suite, task_ids=task_ids, variants=variants)
    kind = "full" if task_ids is None else "subset"
    return DatasetManifest("waypoint_own", {"suite": suite.identity()["version"], "suite_sha256": suite.sha256,
                                            "fixtures_sha256": suite.fixtures.sha256}, "own",
                           {**_selection(kind, items, items, count=None, per_stratum=None, seed=0),
                            "task_ids": list(task_ids) if task_ids is not None else None, "variants": variants},
                           tuple(items))


def own_mode_eligibility(task: Any, variant: str, mode: Mode | str, *, sandbox_backend: bool) -> str | None:
    """``None`` when ``mode`` runs this (task, variant); otherwise the listed ``unsupported:*`` reason."""
    mode = Mode(mode)
    sandbox = task.environment is Environment.SANDBOX
    if mode is Mode.REACT:
        return NO_PROVEN_SANDBOX if sandbox and not sandbox_backend else None
    if variant != CLEAN:
        return PLAN_MODE_FAULT_VARIANT
    if sandbox:
        return PLAN_MODE_SANDBOX
    return None


# TravelPlanner


def travelplanner_manifest(rows: Sequence[Mapping[str, Any]], *, lock: Mapping[str, Any], count: int | None = None,
                           seed: int = 0) -> DatasetManifest:
    """Validation rows (original positions kept) and a deterministic stratified-by-nothing subset of ``count``."""
    from .travelplanner import item_id, row_problems, row_sha256

    items = []
    for row in rows:
        problems = row_problems(row)
        items.append(DatasetItem(item_id(row["idx"]), row["idx"], f"{row.get('level')}/{row.get('days')}", row_sha256(row),
                                 not problems, f"ineligible:{problems[0]}" if problems else None))
    chosen = select(items, count=count, seed=seed)
    kind = "full" if count is None or count >= len(items) else "validation_subset"
    pins = lock["benchmarks"]["travelplanner"]
    return DatasetManifest("travelplanner", {"source_commit": pins["source"]["commit"],
                                             "dataset_revision": pins["dataset"]["revision"],
                                             "validation_sha256": pins["dataset"]["files"]["validation.csv"],
                                             "database_zip_sha256": pins["database"]["zip_sha256"]},
                           "validation", _selection(kind, items, chosen, count=count, per_stratum=None, seed=seed),
                           tuple(chosen), notes=("sole-planning mode; validation only; test queries are never loaded",))


# WorfBench


def worfbench_rows(gold_dir: str | Path, *, lock: Mapping[str, Any], sources: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Pinned gold rows per source (hash-checked), with the core port's parse and its eligibility."""
    from .worfbench import gold_problems, parse_workflow

    pins = lock["benchmarks"]["worfbench"]["dataset"]
    names = list(sources) if sources is not None else sorted(pins["rows"])
    rows = []
    for source in names:
        relative = f"gold_traj/{source}/graph_eval.json"
        path = Path(gold_dir) / relative
        if relative not in pins["files"]:
            raise DatasetError([f"unknown WorfBench source {source!r}"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pins["files"][relative]:
            raise DatasetError([f"{relative} is missing or is not the pinned file"])
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data) != pins["rows"][source]:
            raise DatasetError([f"{relative}: expected {pins['rows'][source]} rows, found {len(data)}"])
        for position, row in enumerate(data):
            gold = row["conversations"][-1]["content"]
            graph = parse_workflow(gold)
            problems = gold_problems(graph) + screen_payload(row["conversations"], where=str(row.get("id")))
            rows.append({"item_id": row["id"], "source": source, "position": position, "category": row.get("category"),
                         "row": row, "gold": gold, "graph": graph, "problems": problems})
    return rows


def worfbench_manifest(rows: Sequence[Mapping[str, Any]], *, lock: Mapping[str, Any], per_source: int | None = None,
                       seed: int = 0) -> DatasetManifest:
    from .worfbench import conversation_sha256

    items = []
    for global_position, row in enumerate(rows):
        problems = row["problems"]
        items.append(DatasetItem(row["item_id"], global_position, row["source"], conversation_sha256(row["row"]),
                                 not problems, f"ineligible:{problems[0]}" if problems else None))
    chosen = select(items, per_stratum=per_source, seed=seed)
    pins = lock["benchmarks"]["worfbench"]
    kind = "full" if per_source is None else "subset"
    return DatasetManifest("worfbench", {"source_commit": pins["source"]["commit"],
                                         "dataset_revision": pins["dataset"]["revision"],
                                         "embedding_model": pins["embedding_model"]["repo"],
                                         "embedding_revision": pins["embedding_model"]["revision"],
                                         "match_threshold": pins["match_threshold"]},
                           "test", _selection(kind, items, chosen, count=None, per_stratum=per_source, seed=seed),
                           tuple(chosen), notes=("graph quality only; never execution success",))


# TextCraft


def textcraft_manifest(seeds: Sequence[int], *, lock: Mapping[str, Any]) -> DatasetManifest:
    """Declared seed ids (upstream's driver uses seeds 0..199); the goal of a seed is the environment's, not ours."""
    if any(not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 for seed in seeds):
        raise DatasetError(["seeds are non-negative integers"])
    pins = lock["benchmarks"]["textcraft"]
    items = tuple(DatasetItem(f"tc_seed_{seed:04d}", seed, "seed", canonical_hash({"seed": seed})) for seed in seeds)
    return DatasetManifest("textcraft", {"source_commit": pins["source"]["commit"], "recipes_commit": pins["recipes"]["commit"],
                                         "recipes_tree_sha256": pins["recipes"]["tree_sha256"],
                                         "hash_seed": pins["shim"]["hash_seed"], "sorted_recipe_listing": True},
                           "seeds", {"kind": "seeds", "count": len(items), "per_stratum": None, "seed": None,
                                     "population": pins.get("upstream_games"), "selected": len(items),
                                     "rule": "declared seed ids"},
                           items, notes=("goals follow Waypoint's sorted recipe listing; upstream's per-seed goals are "
                                         "filesystem-dependent and not comparable",))


__all__ = [
    "BENCHMARKS",
    "DatasetError",
    "DatasetItem",
    "DatasetManifest",
    "LOCK_PATH",
    "NO_PROVEN_SANDBOX",
    "PLAN_MODE_FAULT_VARIANT",
    "PLAN_MODE_SANDBOX",
    "load_lock",
    "lock_sha256",
    "own_items",
    "own_manifest",
    "own_mode_eligibility",
    "screen_payload",
    "select",
    "textcraft_manifest",
    "travelplanner_manifest",
    "worfbench_manifest",
    "worfbench_rows",
]
