"""The over-context ledger, boundary-safe BFD packing or the unpacked fallback, and verified shards.

**Config.** ``PackingConfig`` fixes the 8,192-token sequence length, ``packing_strategy="bfd"``, the bin seed,
padding-free mode, the attention implementation and the position-ID/label versions. ``bfd_split`` and ``wrapped``
are refused for conversational SFT.

**Over-context.** Exact token counts come from part 2 rendering (``render_samples`` calls ``normalize``). A complete
sample above the ceiling is ``over_context`` with its actual length and source id and never reaches TRL, whose BFD
``on_seq_length_overflow="truncate"`` would otherwise slice it. Splitting is disabled in version 1 (no declared
whole-episode boundary), so an over-long sample is excluded. Evaluation tasks are never shortened by this rule.

**Bins.** ``bfd_bins`` is deterministic best-fit decreasing over whole samples: lengths descending (ties by a seeded
hash), each sample into the bin with the least remaining space that still fits (the oldest such bin first), else a new
bin. It mirrors TRL 1.19.0 ``_pack_bfd`` without truncation; the live gate runs TRL's own ``pack_dataset`` and records
whether its bins match. ``pack`` emits per bin the concatenated ``input_ids``/``labels``, ``seq_lengths``,
``position_ids`` restarting at 0 for every sample and ``cu_seq_lens``; ``check_bins`` proves no token was lost or
reordered, every bin fits, positions restart at each boundary, and every sample's first label is ``-100`` so the
shifted loss never predicts one sample's first token from another.

**Attention.** TRL's collator is the only one allowed (``padding_free=True`` needs FlashAttention 2/3). The live
``isolation_probe`` runs a two-sample forward/backward on the packed pair: the second sample's logits must equal its
separate forward and must not change when the first sample's tokens change, and the packed loss must equal the sum of
the separate losses. Missing or incompatible support is ``unsafe_packing:<reason>``; the fallback is the explicitly
unpacked ``packing=False`` path, never an unsafe packed run. ``packing_decision`` freezes packed/unpacked status, the
attention backend and the bin hashes; a change opens a new training identity.

**Shards.** ``write_shards`` writes the raw tokenized shard and the packed (or unpacked) shard of one arm with fsync,
byte counts and SHA-256, and ``verify_shards`` re-hashes them on resume or replay.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .normalize import Rejected
from .types import WhetstoneError

PACKING_VERSION = 1
POSITION_ID_VERSION = 1
LABEL_VERSION = 1
MAX_SEQ_LENGTH = 8192
TRL_DATA_UTILS_SHA256 = "24e80d9427de17026cc74e25a7b11612746d57d213317b82132ff1bc7ae9468b"
FORBIDDEN_STRATEGIES = ("bfd_split", "wrapped")
ATTENTION = ("flash_attention_2", "flash_attention_3")
IGNORE = -100


class PackingError(WhetstoneError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


@dataclass(frozen=True)
class PackingConfig:
    """The fixed packing identity (module docstring)."""

    max_seq_length: int = MAX_SEQ_LENGTH
    packing_strategy: str = "bfd"
    padding_free: bool = True
    attention_implementation: str = "flash_attention_2"
    bin_seed: str = "whetstone_packing_v1"
    position_id_version: int = POSITION_ID_VERSION
    label_version: int = LABEL_VERSION
    version: int = PACKING_VERSION

    def __post_init__(self) -> None:
        if self.packing_strategy in FORBIDDEN_STRATEGIES:
            raise PackingError("packing_strategy", f"{self.packing_strategy} is forbidden for conversational SFT")
        if self.packing_strategy != "bfd":
            raise PackingError("packing_strategy", "is bfd (or the explicit unpacked fallback)")
        if not 0 < self.max_seq_length <= MAX_SEQ_LENGTH:
            raise PackingError("max_seq_length", f"is in 1..{MAX_SEQ_LENGTH}")
        if self.padding_free and self.attention_implementation not in ATTENTION:
            raise PackingError("attention_implementation", f"padding-free packing needs one of {ATTENTION}")

    @classmethod
    def from_declaration(cls, declaration: Any, *, attention_implementation: str = "flash_attention_2") -> PackingConfig:
        spec = declaration.section("packing")
        if spec["packing_strategy"] != "bfd" or sorted(spec["forbidden_strategies"]) != sorted(FORBIDDEN_STRATEGIES):
            raise PackingError("packing", "declares bfd and forbids bfd_split and wrapped")
        return cls(spec["max_seq_length"], spec["packing_strategy"], spec["padding_free"], attention_implementation,
                   spec["bin_seed"], POSITION_ID_VERSION, spec["label_version"])

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


# Rendering and the over-context ledger


def render_samples(records: Iterable[Mapping[str, Any]], tokenizer: Any, identity: Any, *,
                   limit: int = MAX_SEQ_LENGTH) -> Iterator[dict[str, Any]]:
    """Each decontaminated record rendered with part 2's exact template and labels, or a ledger row:
    ``over_context`` (actual length and source id) or another render reject (code and field only)."""
    from .normalize import normalize
    from .public_data import conversation_from

    for record in records:
        meta = {key: record.get(key) for key in ("source", "source_id", "category", "label", "split", "row_sha256",
                                                 "provenance")}
        row_id = str(record.get("row_sha256") or record.get("sample_id"))
        try:
            sample = normalize(conversation_from(record), tokenizer, identity, limit=limit).as_dict()
        except Rejected as exc:
            ledger = "over_context" if exc.code == "over_context" else "render_reject"
            yield {"ledger": ledger, "row_id": row_id, "reject_code": exc.code, "field": exc.field,
                   "token_count": exc.counts.get("actual"), "limit": limit,
                   **{key: meta[key] for key in ("source", "source_id", "provenance")}}
            continue
        yield {**sample, **meta, "reject_code": None}


def over_context(samples: Iterable[Mapping[str, Any]], config: PackingConfig) -> tuple[list[Mapping[str, Any]], list[dict[str, Any]]]:
    """Keep only complete samples within the ceiling; every other sample is a ledger row, never truncated."""
    kept, ledger = [], []
    for sample in samples:
        count = len(sample["input_ids"])
        if count != len(sample["labels"]) or sample.get("token_count", count) != count:
            raise PackingError(str(sample.get("sample_id")), "token_count, input_ids and labels disagree")
        if count > config.max_seq_length:
            ledger.append({"sample_id": sample.get("sample_id"), "source": sample.get("source"),
                           "source_id": sample.get("source_id"), "token_count": count, "limit": config.max_seq_length,
                           "reason": "over_context"})
        else:
            kept.append(sample)
    return kept, ledger


# Bins


def bfd_bins(lengths: Sequence[tuple[str, int]], capacity: int, *, seed: str) -> list[list[str]]:
    """Deterministic best-fit decreasing over whole samples (module docstring)."""
    for sample_id, length in lengths:
        if not 0 < length <= capacity:
            raise PackingError(str(sample_id), f"length {length} is outside 1..{capacity}; over-context rows never pack")
    order = sorted(lengths, key=lambda item: (-item[1], hashlib.sha256(f"{seed}\0{item[0]}".encode()).hexdigest()))
    bins: list[list[str]] = []
    remaining: list[int] = []
    for sample_id, length in order:
        best = None
        for index, space in enumerate(remaining):
            if space >= length and (best is None or space < remaining[best]):
                best = index
        if best is None:
            bins.append([sample_id])
            remaining.append(capacity - length)
        else:
            bins[best].append(sample_id)
            remaining[best] -= length
    return bins


def position_ids(seq_lengths: Sequence[int]) -> list[int]:
    return [position for length in seq_lengths for position in range(length)]


def cu_seq_lens(seq_lengths: Sequence[int]) -> list[int]:
    out = [0]
    for length in seq_lengths:
        out.append(out[-1] + length)
    return out


def plan_bins(samples: Sequence[Mapping[str, Any]], config: PackingConfig) -> tuple[list[list[str]], dict[str, Any]]:
    """The bin assignment and its evidence (waste, choice rule, bin hash) from sample lengths alone."""
    lengths: dict[str, int] = {}
    for sample in samples:
        if sample["sample_id"] in lengths:
            raise PackingError(str(sample["sample_id"]), "is selected twice; rows are never duplicated")
        lengths[sample["sample_id"]] = len(sample["input_ids"])
    assignment = bfd_bins(list(lengths.items()), config.max_seq_length, seed=config.bin_seed)
    tokens = sum(lengths.values())
    capacity = config.max_seq_length * len(assignment)
    evidence = {"bins": len(assignment), "samples": len(lengths), "tokens": tokens, "capacity": capacity,
                "padding_waste": round(1 - tokens / capacity, 6) if capacity else 0.0,
                "choice": "best_fit_decreasing: least remaining space that fits, oldest bin first; else a new bin",
                "bin_sha256": canonical_hash([[members, [lengths[key] for key in members]] for members in assignment]),
                "seq_lengths": [[lengths[key] for key in members] for members in assignment]}
    return assignment, evidence


def iter_bins(samples: Sequence[Mapping[str, Any]], assignment: Sequence[Sequence[str]]) -> Iterator[dict[str, Any]]:
    """Each bin's concatenated ids/labels with its boundary metadata, built one at a time."""
    by_id = {sample["sample_id"]: sample for sample in samples}
    for index, members in enumerate(assignment):
        lengths = [len(by_id[key]["input_ids"]) for key in members]
        yield {"bin": index, "sample_ids": list(members), "seq_lengths": lengths,
               "input_ids": [token for key in members for token in by_id[key]["input_ids"]],
               "labels": [label for key in members for label in by_id[key]["labels"]],
               "position_ids": position_ids(lengths), "cu_seq_lens": cu_seq_lens(lengths)}


def pack(samples: Sequence[Mapping[str, Any]], config: PackingConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Bins of whole samples with boundary metadata, and the packing evidence (waste, choice rule, bin hashes)."""
    assignment, evidence = plan_bins(samples, config)
    return list(iter_bins(samples, assignment)), {key: value for key, value in evidence.items() if key != "seq_lengths"}


def check_bins(bins: Sequence[Mapping[str, Any]], samples: Sequence[Mapping[str, Any]], config: PackingConfig) -> list[str]:
    """Every invariant the packed run depends on (module docstring); an empty list means safe."""
    problems = []
    by_id = {sample["sample_id"]: sample for sample in samples}
    seen: list[str] = []
    for item in bins:
        offset = 0
        if sum(item["seq_lengths"]) != len(item["input_ids"]) or len(item["input_ids"]) != len(item["labels"]) or \
                len(item["position_ids"]) != len(item["input_ids"]):
            problems.append(f"bin {item['bin']}: lengths disagree")
            continue
        if len(item["input_ids"]) > config.max_seq_length:
            problems.append(f"bin {item['bin']}: exceeds the sequence length")
        if item["cu_seq_lens"] != cu_seq_lens(item["seq_lengths"]):
            problems.append(f"bin {item['bin']}: cu_seq_lens")
        for key, length in zip(item["sample_ids"], item["seq_lengths"]):
            sample = by_id.get(key)
            if sample is None:
                problems.append(f"bin {item['bin']}: unknown sample")
                continue
            if item["input_ids"][offset:offset + length] != list(sample["input_ids"]) or \
                    item["labels"][offset:offset + length] != list(sample["labels"]):
                problems.append(f"bin {item['bin']}: token loss or reorder in {key[:12]}")
            if item["position_ids"][offset:offset + length] != list(range(length)):
                problems.append(f"bin {item['bin']}: position ids do not restart at {key[:12]}")
            if length and item["labels"][offset] != IGNORE:
                problems.append(f"bin {item['bin']}: first label of {key[:12]} is trained")
            offset += length
            seen.append(key)
    if sorted(seen) != sorted(by_id):
        problems.append("samples lost or duplicated across bins")
    return problems


# Attention isolation


def isolation_probe(forward: Callable[[Any, Any], Any], ids_a: Sequence[int], ids_b: Sequence[int], *, torch: Any,
                    vocab: int, tolerance: float = 2e-3) -> dict[str, Any]:
    """A two-sample forward/backward check (module docstring). ``forward(input_ids [1, T], position_ids [1, T])``
    returns logits ``[1, T, V]`` with gradients enabled."""
    def run(tokens: Sequence[int], positions: Sequence[int]) -> Any:
        return forward(torch.tensor([list(tokens)]), torch.tensor([list(positions)]))

    a, b = list(ids_a), list(ids_b)
    packed = run(a + b, list(range(len(a))) + list(range(len(b))))
    alone_a, alone_b = run(a, range(len(a))), run(b, range(len(b)))
    changed = [(token + 1) % vocab for token in a]
    perturbed = run(changed + b, list(range(len(a))) + list(range(len(b))))
    segment = slice(len(a), len(a) + len(b))
    drift_b = float((packed[0, segment] - alone_b[0]).detach().abs().max())
    drift_a = float((packed[0, :len(a)] - alone_a[0]).detach().abs().max())
    leak = float((packed[0, segment] - perturbed[0, segment]).detach().abs().max())

    def loss(logits: Any, tokens: Sequence[int]) -> Any:
        target = torch.tensor(list(tokens[1:]))
        return torch.nn.functional.cross_entropy(logits[0, :-1], target, reduction="sum")

    labels = a[1:] + [IGNORE] + b[1:]  # the first token of b is never predicted from a
    packed_loss = torch.nn.functional.cross_entropy(packed[0, :-1], torch.tensor(labels), ignore_index=IGNORE,
                                                    reduction="sum")
    separate = loss(alone_a, a) + loss(alone_b, b)
    packed_loss.backward()
    loss_gap = float((packed_loss - separate).detach().abs())
    safe = drift_b <= tolerance and drift_a <= tolerance and leak <= tolerance and loss_gap <= tolerance * (len(a) + len(b))
    return {"safe": safe, "drift_a": drift_a, "drift_b": drift_b, "cross_sample_effect": leak, "loss_gap": loss_gap,
            "tolerance": tolerance, "tokens": [len(a), len(b)]}


def packing_decision(config: PackingConfig, *, probe: Mapping[str, Any] | None, trl: Mapping[str, Any] | None,
                     bins: Mapping[str, Any] | None, micro_batch: int, gradient_accumulation: int) -> dict[str, Any]:
    """Packed only with a passing live probe and a verified TRL pack check; otherwise the explicit unpacked fallback."""
    reason = None
    if probe is None:
        reason = "unsafe_packing:attention_probe_not_run"
    elif probe.get("status") == "unavailable":
        reason = f"unsafe_packing:{probe.get('reason', 'attention_backend_unavailable')}"
    elif not probe.get("safe"):
        reason = "unsafe_packing:cross_sample_attention"
    elif trl is None or not trl.get("ok"):
        reason = "unsafe_packing:" + (trl or {}).get("reason", "trl_pack_check_not_run")
    packed = reason is None
    value = {"version": PACKING_VERSION, "config_sha256": config.sha256, "packed": packed,
             "packing": config.packing_strategy if packed else False, "padding_free": packed and config.padding_free,
             "attention_implementation": config.attention_implementation if packed else (probe or {}).get("backend"),
             "reason": reason, "fallback": None if packed else "unpacked (packing=False)",
             "bin_sha256": (bins or {}).get("bin_sha256") if packed else None, "micro_batch": micro_batch,
             "gradient_accumulation": gradient_accumulation, "probe": dict(probe) if probe else None,
             "trl": dict(trl) if trl else None}
    value["sha256"] = canonical_hash(value)
    return value


def trl_pack_check(data_utils: Any, samples: Sequence[Mapping[str, Any]], config: PackingConfig,
                   reference: Mapping[str, Any]) -> dict[str, Any]:
    """Run TRL's own ``pack_dataset`` (the pinned ``trl/data_utils.py``) on the over-context-free samples and confirm
    whole-sample bins with no token loss; records whether its bins equal the CPU reference."""
    path = Path(data_utils.__file__)
    if hashlib.sha256(path.read_bytes()).hexdigest() != TRL_DATA_UTILS_SHA256:
        return {"ok": False, "reason": "trl_data_utils_mismatch"}
    from datasets import Dataset

    rows = {"input_ids": [list(s["input_ids"]) for s in samples], "labels": [list(s["labels"]) for s in samples]}
    packed = data_utils.pack_dataset(Dataset.from_dict(rows), config.max_seq_length, strategy="bfd")
    lengths = [list(item) for item in packed["seq_lengths"]]
    total_in = sum(len(item) for item in rows["input_ids"])
    total_out = sum(len(item) for item in packed["input_ids"])
    original = sorted(map(tuple, rows["input_ids"]))
    pieces = []
    for ids, seq in zip(packed["input_ids"], lengths):
        offset = 0
        for length in seq:
            pieces.append(tuple(ids[offset:offset + length]))
            offset += length
    whole = sorted(pieces) == original
    ok = whole and total_in == total_out and all(sum(seq) <= config.max_seq_length for seq in lengths)
    trl_bins = canonical_hash(sorted(sorted(seq) for seq in lengths))
    ours = canonical_hash(sorted(sorted(seq) for seq in reference.get("seq_lengths", [])))
    return {"ok": ok, "reason": None if ok else "trl_token_loss_or_split", "bins": len(lengths),
            "tokens": total_out, "matches_reference": trl_bins == ours, "trl_bins_sha256": trl_bins}


# Shards


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    digest, count = hashlib.sha256(), 0
    with path.open("xb") as handle:
        for row in rows:
            data = (json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode()
            handle.write(data)
            digest.update(data)
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": path.name, "rows": count, "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def write_shards(root: str | Path, label: str, samples: Sequence[Mapping[str, Any]], decision: Mapping[str, Any],
                 config: PackingConfig) -> dict[str, Any]:
    """The raw tokenized shard and the packed or unpacked shard of one arm (module docstring). Bins are built,
    checked and written one at a time."""
    root = Path(root)
    raw = _write_jsonl(root / f"{label}.raw.jsonl", ({"sample_id": s["sample_id"], "input_ids": s["input_ids"],
                                                       "labels": s["labels"]} for s in samples))
    if decision["packed"]:
        assignment, evidence = plan_bins(samples, config)
        if decision.get("bin_sha256") not in (None, evidence["bin_sha256"]):
            raise PackingError("bin_sha256", "differs from the frozen packing decision")
        by_id = {sample["sample_id"]: sample for sample in samples}
        if sorted(key for members in assignment for key in members) != sorted(by_id):
            raise PackingError("bins", "samples lost or duplicated across bins")

        def checked() -> Iterator[dict[str, Any]]:
            for item in iter_bins(samples, assignment):
                problems = check_bins([item], [by_id[key] for key in item["sample_ids"]], config)
                if problems:
                    raise PackingError("bins", problems[0])
                yield item

        packed = _write_jsonl(root / f"{label}.packed.jsonl", checked())
        shards = {"raw": raw, "packed": packed, "bins": {key: value for key, value in evidence.items() if key != "seq_lengths"}}
    else:
        shards = {"raw": raw, "packed": None, "unpacked": True}
    shards["decision_sha256"] = decision["sha256"]
    shards["sha256"] = canonical_hash(shards)
    return shards


def verify_shards(root: str | Path, shards: Mapping[str, Any]) -> None:
    root = Path(root)
    for name in ("raw", "packed"):
        item = shards.get(name)
        if not item:
            continue
        path = root / item["path"]
        if not path.is_file() or path.stat().st_size != item["bytes"] or \
                hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise PackingError(f"shards.{name}", "differs from its recorded size or SHA-256")


__all__ = [
    "ATTENTION",
    "FORBIDDEN_STRATEGIES",
    "IGNORE",
    "MAX_SEQ_LENGTH",
    "PACKING_VERSION",
    "PackingConfig",
    "PackingError",
    "TRL_DATA_UTILS_SHA256",
    "bfd_bins",
    "check_bins",
    "cu_seq_lens",
    "isolation_probe",
    "iter_bins",
    "over_context",
    "pack",
    "packing_decision",
    "plan_bins",
    "position_ids",
    "render_samples",
    "trl_pack_check",
    "verify_shards",
    "write_shards",
]
