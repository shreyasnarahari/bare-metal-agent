"""Deterministic, no-upsampling source mixes, the declared training arms, and the versioned data manifest.

**Config.** ``MixConfig`` is one declared arm of ``evaluation/data/whetstone_mix_v1.json``: a source arm (``mix``,
``own_only``, ``public_only``), an abstention arm (``a0``/``a10``), a target size (1k, 4k, 16k, or the main ~15k for
two epochs), the selection seed, per-source priorities and caps, and the rules. The default proportions (about 60%
verified own/teacher, 25% public function calling, 10% abstention, 5% general replay) are a declared starting
hypothesis to ablate, not a promise. An abstention arm sets the abstention share and scales the other categories of
the source arm proportionally; ``own_only`` allows no abstention.

**Selection.** Largest-remainder allocation over the category shares (ties by declared category order), then, per
category, the eligible train-split rows (decontamination ``accepted``, rendered within the length limit, in the
category's provenances/sources/labels) ordered by (source priority, SHA-256 of seed and sample id), each source first
capped by its declared maximum, taken as a prefix without replacement. Rows are never duplicated, weakened, relaxed or
replaced with evaluation data. A short category leaves the arm ``insufficient_data`` with actual counts and
deviations, requiring review. Because every arm takes prefixes of one stable order, a smaller arm's rows are a subset
of a larger arm's whenever its per-category counts are no larger.

**Manifest.** ``WHETSTONE_DATA_VERSION = 1``: ``data_manifest`` pins every source, license, split and file hash, the
teacher config and candidate hashes, the canonical/training templates, the holdout, decontamination, mix and packing
configs, the actual proportions, the reject/over-context/collision ledgers, the raw and packed shard hashes, and the
evidence class. It is written last (object first, manifest last) and hashes itself.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .types import WhetstoneError, check_run_id

MIX_VERSION = 1
WHETSTONE_DATA_VERSION = 1
CATEGORY_ORDER = ("verified_own", "public_function_calling", "abstention", "general_replay")
OWN_PROVENANCE = ("journal", "rejection_sampled")


class MixError(WhetstoneError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


@dataclass(frozen=True)
class MixConfig:
    """One declared arm (module docstring)."""

    document: Mapping[str, Any]
    file_sha256: str
    arm: str
    abstention: str
    size: int
    epochs: int = 1
    subset: str | None = None

    def __post_init__(self) -> None:
        arms, abstentions = self.document["source_arms"], self.document["abstention_arms"]
        if self.arm not in arms:
            raise MixError("arm", f"is one of {sorted(arms)}")
        if self.abstention not in abstentions:
            raise MixError("abstention", f"is one of {sorted(abstentions)}")
        if "abstention" not in arms[self.arm] and abstentions[self.abstention] != 0:
            raise MixError("abstention", f"{self.arm} allows no abstention; only a0")
        main = self.document["main"]
        declared = set(self.document["data_sizes"]) | {main["size"]}
        if self.size not in declared and self.subset is None:
            raise MixError("size", f"is a declared size {sorted(declared)} or a named declared subset")
        if self.size <= 0 or self.epochs < 1:
            raise MixError("size", "is positive and epochs at least 1")

    @classmethod
    def main(cls, declaration: Any) -> MixConfig:
        mix = declaration.section("mix")
        main = mix["main"]
        return cls(mix, declaration.file_sha256, main["arm"], main["abstention"], main["size"], main["epochs"])

    @property
    def seed(self) -> str:
        return str(self.document["seed"])

    def shares(self) -> dict[str, Fraction]:
        """Category shares after the abstention rule (exact fractions; zero shares dropped)."""
        base = {name: Fraction(str(value)) for name, value in self.document["source_arms"][self.arm].items()}
        target = Fraction(str(self.document["abstention_arms"][self.abstention]))
        if "abstention" in base:
            rest = {name: value for name, value in base.items() if name != "abstention"}
            total = sum(rest.values())
            shares = {name: value / total * (1 - target) for name, value in rest.items()}
            shares["abstention"] = target
        else:
            shares = base
        if sum(shares.values()) != 1:
            raise MixError("source_arms", "shares sum to one")
        return {name: shares[name] for name in CATEGORY_ORDER if shares.get(name, 0) > 0}

    @property
    def label(self) -> str:
        return run_label(self.arm, self.size, self.abstention, subset=self.subset)

    def as_dict(self) -> dict[str, Any]:
        return {"version": MIX_VERSION, "mix_file_sha256": self.file_sha256, "arm": self.arm, "abstention": self.abstention,
                "size": self.size, "epochs": self.epochs, "subset": self.subset, "seed": self.seed,
                "shares": {name: str(value) for name, value in self.shares().items()},
                "priority": dict(self.document["source_priority"]), "caps": dict(self.document["source_caps"])}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def run_label(arm: str, size: int, abstention: str, *, subset: str | None = None) -> str:
    """``ws3-corpus-<mix>-<size>-a<abstention>``: e.g. ``ws3-corpus-mix-15k-a10``; a subset adds ``-<name>``."""
    size_label = f"{size // 1000}k" if size % 1000 == 0 else str(size)
    label = f"ws3-corpus-{arm.replace('_', '')}-{size_label}-{abstention}"
    return check_run_id(label + (f"-{subset}" if subset else ""))


def declared_arms(declaration: Any) -> list[MixConfig]:
    """Every pre-registered training arm: each source arm at each allowed abstention and data size, plus the main run."""
    mix = declaration.section("mix")
    out = []
    for arm, shares in mix["source_arms"].items():
        for abstention, value in mix["abstention_arms"].items():
            if "abstention" not in shares and value != 0:
                continue
            for size in mix["data_sizes"]:
                out.append(MixConfig(mix, declaration.file_sha256, arm, abstention, size))
    out.append(MixConfig.main(declaration))
    return out


def largest_remainder(total: int, shares: Mapping[str, Fraction]) -> dict[str, int]:
    """Integer counts summing to ``total``: floors, then the largest remainders (ties by declared order)."""
    exact = {name: share * total for name, share in shares.items()}
    counts = {name: int(value) for name, value in exact.items()}
    order = sorted(shares, key=lambda name: (-(exact[name] - counts[name]), CATEGORY_ORDER.index(name)))
    for name in order[:total - sum(counts.values())]:
        counts[name] += 1
    return counts


def category_of(record: Mapping[str, Any]) -> str | None:
    if record.get("provenance") in OWN_PROVENANCE:
        return "verified_own"
    category = record.get("category")
    return category if category in CATEGORY_ORDER else None


def eligible(record: Mapping[str, Any], document: Mapping[str, Any]) -> bool:
    """A rendered, decontaminated train-split row of a declared category, source and label."""
    category = category_of(record)
    if category is None or record.get("reject_code"):
        return False
    spec = document["categories"][category]
    if category == "verified_own":  # part 2 samples carry no split: verification already made them training rows
        return record.get("split") in (None, "train") and record.get("provenance") in spec["provenance"]
    if record.get("split") != "train":
        return False
    return record.get("source") in spec["sources"] and record.get("label") in spec["labels"]


def sample_key(record: Mapping[str, Any]) -> str:
    return str(record.get("sample_id") or record.get("row_sha256"))


def order_key(record: Mapping[str, Any], seed: str, priority: Mapping[str, int]) -> tuple[int, str]:
    source = record.get("source") or record.get("provenance")
    digest = hashlib.sha256(f"{seed}\0{sample_key(record)}".encode()).hexdigest()
    return int(priority.get(str(source), 9)), digest


def select(records: Iterable[Mapping[str, Any]], config: MixConfig) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """The arm's rows and its manifest (module docstring)."""
    document = config.document
    pools: dict[str, list[Mapping[str, Any]]] = {name: [] for name in CATEGORY_ORDER}
    seen: set[str] = set()
    duplicates = 0
    for record in records:
        if not eligible(record, document):
            continue
        key = sample_key(record)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        pools[category_of(record)].append(record)
    capped: dict[str, list[Mapping[str, Any]]] = {}
    caps = document["source_caps"]
    for name, rows in pools.items():
        by_source: dict[str, list[Mapping[str, Any]]] = {}
        for row in rows:
            by_source.setdefault(str(row.get("source")), []).append(row)
        kept = []
        for source, items in by_source.items():
            items.sort(key=lambda row: order_key(row, config.seed, {}))
            kept.extend(items[:caps[source]] if source in caps else items)
        kept.sort(key=lambda row: order_key(row, config.seed, document["source_priority"]))
        capped[name] = kept
    targets = largest_remainder(config.size, config.shares())
    selected, actual, by_source, shortfalls = [], {}, Counter(), {}
    for name, target in targets.items():
        rows = capped[name][:target]
        selected.extend(rows)
        actual[name] = len(rows)
        by_source.update(str(row.get("source")) for row in rows)
        if len(rows) < target:
            shortfalls[name] = target - len(rows)
    total = len(selected)
    manifest = {"version": MIX_VERSION, "label": config.label, "config": config.as_dict(), "config_sha256": config.sha256,
                "targets": targets, "actual": actual, "sources": dict(sorted(by_source.items())),
                "available": {name: len(rows) for name, rows in capped.items()},
                "actual_shares": {name: round(count / total, 6) if total else 0.0 for name, count in actual.items()},
                "deviations": {name: actual[name] - targets[name] for name in targets},
                "shortfalls": shortfalls, "duplicates_refused": duplicates, "rows": total,
                "status": "insufficient_data" if shortfalls else "complete",
                "reason": "insufficient_data:" + "+".join(sorted(shortfalls)) if shortfalls else None,
                "no_upsampling": True, "sample_ids_sha256": canonical_hash(sorted(sample_key(row) for row in selected))}
    return selected, manifest


def data_manifest(*, public: Mapping[str, Any] | None, teacher: Mapping[str, Any] | None, templates: Mapping[str, Any],
                  holdout: Mapping[str, Any], decontamination: Mapping[str, Any], mixes: Sequence[Mapping[str, Any]],
                  packing: Mapping[str, Any] | None, ledgers: Mapping[str, Mapping[str, Any]],
                  shards: Mapping[str, Mapping[str, Any]], evidence_class: str) -> dict[str, Any]:
    """The complete versioned data manifest (module docstring)."""
    if evidence_class not in ("cpu_control", "live"):
        raise MixError("evidence_class", "is cpu_control or live")
    if decontamination.get("verdict") not in ("zero", "nonzero", "insufficient_evidence"):
        raise MixError("decontamination", "needs a contamination report with a verdict")
    value = {"version": WHETSTONE_DATA_VERSION, "public": public, "teacher": teacher, "templates": dict(templates),
             "holdout": dict(holdout),
             "decontamination": {"sha256": decontamination.get("sha256"), "verdict": decontamination["verdict"],
                                 "config": decontamination.get("config"), "index": decontamination.get("index")},
             "mixes": [{key: item[key] for key in ("label", "config_sha256", "targets", "actual", "actual_shares",
                                                   "deviations", "status", "rows", "sample_ids_sha256")} for item in mixes],
             "packing": packing, "ledgers": {name: dict(item) for name, item in sorted(ledgers.items())},
             "shards": {name: dict(item) for name, item in sorted(shards.items())}, "evidence_class": evidence_class,
             "trainable_arms": sorted(item["label"] for item in mixes if item["status"] == "complete")
             if decontamination["verdict"] == "zero" else [],
             "blocking": sorted({*(["decontamination:" + decontamination["verdict"]] if decontamination["verdict"] != "zero" else []),
                                 *(item["reason"] for item in mixes if item["status"] != "complete")})}
    value["sha256"] = canonical_hash(value)
    return value


__all__ = [
    "CATEGORY_ORDER",
    "MIX_VERSION",
    "MixConfig",
    "MixError",
    "WHETSTONE_DATA_VERSION",
    "category_of",
    "data_manifest",
    "declared_arms",
    "eligible",
    "largest_remainder",
    "order_key",
    "run_label",
    "select",
]
