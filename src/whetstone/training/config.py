"""Immutable one-factor arms and training identities."""

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

WHETSTONE_TRAINING_VERSION = 1
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ARMS = {"main": {}, "rank8": {"rank": 8}, "rank128": {"rank": 128},
        "lora-bf16": {"method": "lora", "dtype": "bf16"}, "lora-fp16": {"method": "lora", "dtype": "fp16"},
        "upper8b": {"profile": "base8b"}, "own": {"source": "own_only", "abstention": "a0", "size": 4000},
        "public": {"source": "public_only", "size": 4000}, "a0": {"abstention": "a0", "size": 4000},
        **{f"size{size}": {"size": size} for size in (1000, 4000, 16000)}}
PINS = {"torch": "2.14.0", "transformers": "5.18.0", "trl": "1.19.0", "peft": "0.22.0",
        "accelerate": "1.16.0", "datasets": "4.7.0", "bitsandbytes": "0.51.0"}


def require(ok, reason="data_identity_mismatch"):
    if not ok:
        raise ValueError(reason)


def read(path):
    return strict_json_loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked(doc, reason="data_identity_mismatch"):
    require(doc.get("sha256") == canonical_hash({k: v for k, v in doc.items() if k != "sha256"}), reason)
    return doc


@dataclass(frozen=True)
class TrainingConfig:
    phase: str
    gpu: str
    dtype: str
    arm: str = "main"
    batch: int = 1
    workers: int = 1
    packed: bool = False
    affinity: str = "pinned"
    seed: int = 42

    def __post_init__(self):
        require(self.phase in ("smoke", "tune", "main") and self.arm in ARMS, "invalid_arm")
        require(self.phase == "main" or self.arm == "main", "invalid_arm")
        require(self.gpu in ("t4", "l4", "cpu") and self.affinity in ("pinned", "work_conserving"), "invalid_shape")
        require(self.dtype in ("bf16", "fp16") and self.dtype == ARMS[self.arm].get("dtype", self.dtype), "unsupported:bf16")
        require(type(self.batch) is int and self.batch in (1, 2, 4) and type(self.workers) is int
                and self.workers in (0, 1, 2, 4) and type(self.packed) is bool and type(self.seed) is int, "invalid_shape")
        require(not self.packed or self.phase != "smoke", "unsafe_packing")

    def record(self):
        options = dict(rank=32, method="qlora", profile="base4b", source="mix", abstention="a10", size=15000)
        options.update(ARMS[self.arm])
        if self.phase == "smoke":
            options.update(source="public_only", size=500)
        quantized = options["method"] == "qlora"
        return dict(asdict(self), **options, version=1, alpha=32, dropout=0.0, use_rslora=False, modules_to_save=[],
                    target_modules="all-linear", lr=1e-4, schedule="cosine", warmup_ratio=0.03, weight_decay=0.01,
                    max_grad_norm=1.0, epochs=2, max_length=8192, gradient_checkpointing=True,
                    optimizer="paged_adamw_8bit" if quantized else "adamw_torch",
                    quantization="nf4_double" if quantized else "full", effective_batch=16, accumulation=16//self.batch,
                    prefetch=2 if self.workers else None, attention="flash_attention_2" if self.packed else "sdpa",
                    strategy="bfd" if self.packed else "unpacked", validation="final",
                    save_steps={"smoke": 25, "main": 100, "tune": 3}[self.phase],
                    max_steps={"smoke": 50, "main": -1, "tune": 3}[self.phase])

    @property
    def run_id(self):
        suffix = {"main": f"main-{self.record()['method']}-r32" if self.arm == "main" else self.arm,
                  "smoke": "smoke-qlora", "tune": f"tune-b{self.batch}-w{self.workers}"}[self.phase]
        return f"ws4-{suffix}-{self.gpu}" + ("-wc" if self.affinity != "pinned" else "")


def targets(names, layers):
    actual = sorted(n for n in names if n.split(".")[-1] in TARGETS)
    expected = {f"{i}.{part}" for i in range(layers) for part in TARGETS}
    found = {f"{m[1]}.{m[2]}" for n in actual
             if (m := re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)$", n))}
    require(found == expected and len(actual) == len(expected), "target_modules")
    return actual
