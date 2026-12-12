"""Whetstone part 5 artifact identity: ``ArtifactManifest`` version 1, adapter tensor checks and verified inventories.

**Rows.** Every served artifact is one declared row: ``lora-q4km`` (the unmerged f16 GGUF adapter over the pinned
Q4_K_M base), ``merged-q4km`` and ``merged-q8_0`` (the adapter merged into the full-precision bf16 source, converted to
bf16 GGUF and quantized again), and ``vllm-peft`` (the exact PEFT directory as a startup vLLM LoRA module). ``peft`` is
the exact ``save_pretrained`` copy every row is derived from; it is exported, never served by itself. ``lora-q8_0`` is
an optional extra arm. A row never stands in for another.

**Adapter checks.** ``inspect_adapter`` reads ``adapter_config.json`` and the safetensors header without importing a
learning library: LoRA only, the declared rank and alpha, every one of the seven linear projections in every layer,
no ``modules_to_save``, DoRA, rsLoRA, bias, embedding or head tensor, exact ``lora_A``/``lora_B`` shapes and finite
values. ``training_source`` re-derives the part 4 training report from retained records and returns the sealed
checkpoint's adapter hashes; a blocked or edited run is refused.

**Manifest.** ``seal_manifest`` binds the semantic identity (source training/checkpoint/data/template hashes and the
adapter tensor inventory; exact base HF/GGUF pins; conversion scripts, argv and dtype/quantization; serving engine,
alias, adapter scale, target modules and maximum rank) to the output file inventory, the evidence class and the
retained failures. ``artifact_id`` derives from the semantic identity only, so an alias is never the identity;
``verify_artifact`` refuses a missing (``artifact_missing``) or changed (``artifact_hash_mismatch``) file.
"""

from __future__ import annotations

import json
import re
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError

from .training.config import TARGETS, digest, read

WHETSTONE_ARTIFACT_VERSION = 1
MANIFEST = "manifest.json"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
EVIDENCE_CLASSES = ("cpu_control", "live_unscored", "live")
LLAMA_CPP_PIN = {
    "ref": "b5401", "commit": "bc098c3cf0aac93e57e9bda9d95e2456acf88894",
    "convert_lora_to_gguf.py": "18fda45ef8797da12114c6824f3094d80a74ced6ad962073e3c1bb41bf3eb21f",
    "convert_hf_to_gguf.py": "3ffd496fd27688ee10c29e566b4eba86fbdaaf9890cdf2bf14fea8328469f234",
    "tools/server/README.md": "111df91e859ec61efb75da85a8272a42e878bdcfa8b016cf63cc769da6ba6e53",
}
VLLM_PIN = {
    "package": "vllm", "version": "0.34.0", "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
    "docs/features/lora.md": "990b564b6b7d19d81d056f1b97d0df7716c373e754ec7391735c45a5bd8a5441",
    "vllm/model_executor/models/qwen3.py": "cd70c0de4ae6364ea3ebc560c023d340adff93639967b4952ff9fced91021261",
    "vllm/config/lora.py": "db9b7b86db17664a06bd67bdf125dc7217c5ac62d85ed6489591c7b75741f79b",
    "vllm/lora/request.py": "1e5eb1b371f4850da6c31c526d980511283ad801927695a187b268b7a5513faa",
}
LM_EVAL_PIN = {"commit": "ddd67220430a2470529f25fd5c05a576ca1057a0",
               "lm_eval/models/vllm_causallms.py": "a8552f4e522175f422ad2229813a8a725c0504ad7b8e758c504e3e09911e5c89"}
MAX_LORA_RANK = 128
ROWS = {
    "peft": {"family": "peft", "engine": None},
    "lora-q4km": {"family": "gguf_lora", "engine": "llama.cpp", "base_quantization": "Q4_K_M", "outtype": "f16"},
    "lora-q8_0": {"family": "gguf_lora", "engine": "llama.cpp", "base_quantization": "Q8_0", "outtype": "f16"},
    "merged-q4km": {"family": "merged_gguf", "engine": "llama.cpp", "merge_dtype": "bf16", "quantization": "Q4_K_M"},
    "merged-q8_0": {"family": "merged_gguf", "engine": "llama.cpp", "merge_dtype": "bf16", "quantization": "Q8_0"},
    "vllm-peft": {"family": "vllm", "engine": "vllm", "max_lora_rank": MAX_LORA_RANK, "max_loras": 1},
}
DECLARED_ROWS = ("lora-q4km", "merged-q4km", "merged-q8_0", "vllm-peft")
SERVED_ROWS = tuple(row for row in ROWS if ROWS[row]["engine"])
FAILURES = ("unsupported:llama_lora", "unsupported:vllm_lora", "unsupported:tensor", "adapter_identity_mismatch",
            "merge_into_quantized_refused", "template_mismatch", "did_not_fit", "infrastructure",
            "infrastructure_retries_exhausted", "artifact_missing", "artifact_hash_mismatch", "training_blocked",
            "unsupported:converter", "conversion_failed")
GGUF_FILE_TYPES = {"F16": 1, "Q8_0": 7, "Q4_K_M": 15, "BF16": 32}
TENSOR_BYTES = {"F32": 4, "F16": 2, "BF16": 2}
_NONFINITE = {"F32": (0x7F800000, "<u4", "I"), "F16": (0x7C00, "<u2", "H"), "BF16": (0x7F80, "<u2", "H")}
_LORA_KEY = re.compile(r"base_model\.model\.model\.layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.lora_([AB])\.weight")
_GROUP = {"q_proj": "self_attn", "k_proj": "self_attn", "v_proj": "self_attn", "o_proj": "self_attn",
          "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "mlp"}


class ArtifactError(ValueError):
    """``str(error)`` is the failure code; ``detail`` names the first file, tensor or probe that failed."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code, self.detail = code, str(detail)[:300]


def fail_unless(ok: Any, code: str, detail: str = "") -> None:
    if not ok:
        raise ArtifactError(code, detail)


# Adapter tensors


def safetensors_header(path: str | Path) -> tuple[dict[str, Any], dict[str, Any], int]:
    """The tensor table, metadata and data offset of a safetensors file, bounds-checked against its size."""
    path = Path(path)
    try:
        with path.open("rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            fail_unless(0 < size <= 64 << 20, "unsupported:tensor", f"{path.name}: header size {size}")
            header = json.loads(handle.read(size))
    except (OSError, struct.error, ValueError, UnicodeDecodeError) as exc:
        if isinstance(exc, ArtifactError):
            raise
        raise ArtifactError("unsupported:tensor", f"{path.name}: unreadable safetensors header") from None
    fail_unless(isinstance(header, dict), "unsupported:tensor", path.name)
    metadata = header.pop("__metadata__", None) or {}
    data = path.stat().st_size - 8 - size
    spans = []
    for name, tensor in header.items():
        fail_unless(isinstance(tensor, dict) and tensor.get("dtype") in TENSOR_BYTES, "unsupported:tensor", name)
        shape, offsets = tensor.get("shape"), tensor.get("data_offsets")
        fail_unless(isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape), "unsupported:tensor", name)
        fail_unless(isinstance(offsets, list) and len(offsets) == 2 and all(type(n) is int for n in offsets),
                    "unsupported:tensor", name)
        count = 1
        for n in shape:
            count *= n
        fail_unless(0 <= offsets[0] <= offsets[1] <= data and offsets[1] - offsets[0] == count * TENSOR_BYTES[
            tensor["dtype"]], "unsupported:tensor", f"{name}: data offsets")
        spans.append(tuple(offsets))
    spans.sort()
    fail_unless(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "unsupported:tensor", "overlapping tensors")
    return header, metadata, 8 + size


def _nonfinite(raw: bytes, dtype: str) -> bool:
    mask, numpy_kind, view_kind = _NONFINITE[dtype]
    try:
        import numpy
    except ImportError:  # pure-Python fallback (little-endian hosts only, like safetensors itself)
        fail_unless(sys.byteorder == "little", "unsupported:tensor", "big-endian host")
        return any((value & mask) == mask for value in memoryview(raw).cast(view_kind))
    bits = numpy.frombuffer(raw, dtype=numpy_kind)
    return bool(((bits & mask) == mask).any())


def module_shapes(config: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    """``(in_features, out_features)`` of each target projection from the exact HF ``config.json``."""
    hidden, head = config["hidden_size"], config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    query, kv, inner = config["num_attention_heads"] * head, config["num_key_value_heads"] * head, config["intermediate_size"]
    return {"q_proj": (hidden, query), "k_proj": (hidden, kv), "v_proj": (hidden, kv), "o_proj": (query, hidden),
            "gate_proj": (hidden, inner), "up_proj": (hidden, inner), "down_proj": (inner, hidden)}


def inspect_adapter(directory: str | Path, config: Mapping[str, Any], *, rank: int, alpha: int) -> dict[str, Any]:
    """Validate an exact PEFT directory against the base config before any conversion (module docstring)."""
    directory = Path(directory)
    try:
        options = read(directory / "adapter_config.json")
    except (OSError, StrictJSONError, ValueError) as exc:
        raise ArtifactError("artifact_missing", "adapter_config.json") from exc
    fail_unless(options.get("peft_type") == "LORA" and options.get("r") == rank and options.get("lora_alpha") == alpha,
                "adapter_identity_mismatch", "peft_type, r or lora_alpha")
    targets = options.get("target_modules")
    fail_unless(isinstance(targets, list) and sorted(set(targets)) == sorted(TARGETS) and len(targets) == len(TARGETS),
                "unsupported:tensor", f"target_modules {targets!r}")
    for key in ("modules_to_save", "layers_to_transform", "rank_pattern", "alpha_pattern", "trainable_token_indices"):
        fail_unless(not options.get(key), "unsupported:tensor", key)
    fail_unless(not options.get("use_dora") and not options.get("use_rslora") and options.get("bias", "none") == "none",
                "unsupported:tensor", "use_dora, use_rslora or bias")
    layers, shapes = config["num_hidden_layers"], module_shapes(config)
    path = directory / "adapter_model.safetensors"
    fail_unless(path.is_file(), "artifact_missing", path.name)
    header, metadata, offset = safetensors_header(path)
    expected = {f"base_model.model.model.layers.{i}.{_GROUP[t]}.{t}.lora_{ab}.weight"
                for i in range(layers) for t in TARGETS for ab in "AB"}
    extra, missing = sorted(set(header) - expected), sorted(expected - set(header))
    fail_unless(not extra, "unsupported:tensor", f"unexpected tensor {extra[0] if extra else ''}")
    fail_unless(not missing, "unsupported:tensor", f"missing target tensor {missing[0] if missing else ''}")
    inventory, dtypes = [], set()
    with path.open("rb") as handle:
        for name in sorted(header):
            tensor = header[name]
            match = _LORA_KEY.fullmatch(name)
            fan_in, fan_out = shapes[match[3]]
            want = [rank, fan_in] if match[4] == "A" else [fan_out, rank]
            fail_unless(tensor["shape"] == want, "unsupported:tensor", f"{name}: shape {tensor['shape']} != {want}")
            start, end = tensor["data_offsets"]
            handle.seek(offset + start)
            fail_unless(not _nonfinite(handle.read(end - start), tensor["dtype"]), "unsupported:tensor",
                        f"{name}: non-finite value")
            dtypes.add(tensor["dtype"])
            inventory.append([name, tensor["shape"], tensor["dtype"]])
    return {"rank": rank, "alpha": alpha, "layers": layers, "targets": sorted(TARGETS), "tensors": len(inventory),
            "dtypes": sorted(dtypes), "inventory_sha256": canonical_hash(inventory), "metadata": dict(metadata),
            "config_sha256": digest(directory / "adapter_config.json"), "safetensors_sha256": digest(path)}


# Training source


def adapter_label(run_id: str, gpu: str) -> str:
    """``ws4-main-qlora-r32-t4`` -> ``main-qlora-r32``; a work-conserving run keeps its ``-wc`` suffix."""
    wc = run_id.endswith("-wc")
    stem = run_id.removesuffix("-wc")
    fail_unless(run_id.startswith("ws4-") and stem.endswith(f"-{gpu}"), "adapter_identity_mismatch", run_id)
    return stem[4:-len(gpu) - 1] + ("-wc" if wc else "")


def training_source(run_root: str | Path) -> dict[str, Any]:
    """The part 4 run re-derived from retained records, with its sealed adapter hashes (module docstring)."""
    from .training.checkpoints import latest
    from .training.replay import replay

    run_root = Path(run_root)
    try:
        report = replay(run_root)
        identity = read(run_root / "identity.json")
        checkpoint = latest(run_root, identity)
        seal = read(checkpoint / "seal.json")
    except (OSError, ValueError, KeyError, TypeError, StrictJSONError) as exc:
        raise ArtifactError("adapter_identity_mismatch", f"{run_root.name}: the training record does not replay") from exc
    fail_unless(not report["blocking"], "training_blocked", f"{run_root.name}: {report['blocking']}")
    files = {name: seal["files"].get(name) for name in ADAPTER_FILES}
    fail_unless(all(files.values()), "artifact_missing", f"{run_root.name}: sealed adapter files")
    fail_unless(files["adapter_model.safetensors"][1] == report["adapter_sha256"], "adapter_identity_mismatch",
                "sealed adapter differs from the report")
    config = identity["config"]
    return {"run_id": run_root.name, "checkpoint": str(checkpoint), "step": seal["step"], "seal_sha256": seal["sha256"],
            "report_sha256": report["sha256"], "identity_sha256": canonical_hash(identity),
            "evidence_class": identity.get("evidence_class", "live"), "method": config["method"],
            "rank": config["rank"], "alpha": config["alpha"], "dtype": config["dtype"], "profile": config["profile"],
            "phase": config["phase"], "arm": config["arm"], "template": identity.get("template"),
            "data_manifest": identity.get("manifest"), "files": files}


def source_identity(source: Mapping[str, Any], inventory: Mapping[str, Any]) -> dict[str, Any]:
    """The source fields an artifact is bound to (no local paths)."""
    keep = ("run_id", "step", "seal_sha256", "report_sha256", "identity_sha256", "method", "rank", "alpha", "dtype",
            "profile", "phase", "arm", "template", "data_manifest", "files")
    return {**{key: source[key] for key in keep},
            "adapter": {key: inventory[key] for key in ("tensors", "dtypes", "inventory_sha256", "config_sha256",
                                                        "safetensors_sha256", "targets", "layers")}}


# Manifests


def file_inventory(root: str | Path, names: Any) -> dict[str, list[Any]]:
    root = Path(root)
    result = {}
    for name in sorted(names):
        path = root / name
        fail_unless(path.is_file() and not path.is_symlink(), "artifact_missing", name)
        result[name] = [path.stat().st_size, digest(path)]
    return result


def artifact_id(semantic: Mapping[str, Any]) -> str:
    return "wa-" + canonical_hash(dict(semantic))[:20]


def alias_for(label: str, row: str) -> str:
    return f"whetstone-{label}-{row}"


def export_name(label: str, row: str, gpu: str) -> str:
    return f"ws5-export-{label}-{row}-{gpu}"


def seal_manifest(*, row: str, label: str, gpu: str, source: Mapping[str, Any], base: Mapping[str, Any],
                  conversion: Mapping[str, Any], files: Mapping[str, list[Any]], evidence_class: str,
                  commands: list[list[str]] = (), intermediate: Mapping[str, Any] | None = None,
                  derived_from: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One content-identified ``ArtifactManifest`` (module docstring); ``sha256`` covers every field."""
    fail_unless(row in ROWS and evidence_class in EVIDENCE_CLASSES, "adapter_identity_mismatch", f"{row}/{evidence_class}")
    semantic = {"version": WHETSTONE_ARTIFACT_VERSION, "row": row, **ROWS[row], "source": dict(source),
                "base": dict(base), "conversion": dict(conversion)}
    serving = None
    if ROWS[row]["engine"]:
        serving = {"engine": ROWS[row]["engine"], "alias": alias_for(label, row), "scale": 1.0,
                   "target_modules": sorted(TARGETS), "max_lora_rank": MAX_LORA_RANK,
                   "adapter": ROWS[row]["family"] in ("gguf_lora", "vllm")}
    body = {"version": WHETSTONE_ARTIFACT_VERSION, "artifact_id": artifact_id(semantic), "label": label, "gpu": gpu,
            "semantic": semantic, "serving": serving, "files": dict(files), "commands": [list(c) for c in commands],
            "intermediate": dict(intermediate) if intermediate else None,
            "derived_from": dict(derived_from) if derived_from else None, "evidence_class": evidence_class,
            "status": "exported", "failures": []}
    return dict(body, sha256=canonical_hash(body))


def verify_artifact(root: str | Path) -> dict[str, Any]:
    """The verified manifest of a complete artifact directory, or ``artifact_missing``/``artifact_hash_mismatch``."""
    root = Path(root)
    try:
        manifest = read(root / MANIFEST)
    except (OSError, StrictJSONError, ValueError) as exc:
        raise ArtifactError("artifact_missing", f"{root.name}/{MANIFEST}") from exc
    body = {key: value for key, value in manifest.items() if key != "sha256"}
    fail_unless(manifest.get("version") == WHETSTONE_ARTIFACT_VERSION and manifest.get("sha256") == canonical_hash(body),
                "artifact_hash_mismatch", f"{root.name}/{MANIFEST}")
    fail_unless(manifest["artifact_id"] == artifact_id(manifest["semantic"]), "artifact_hash_mismatch", "artifact_id")
    for name, (size, sha) in manifest["files"].items():
        path = root / name
        fail_unless(path.is_file() and not path.is_symlink(), "artifact_missing", f"{root.name}/{name}")
        fail_unless(path.stat().st_size == size and digest(path) == sha, "artifact_hash_mismatch", f"{root.name}/{name}")
    return manifest


__all__ = [
    "ADAPTER_FILES", "ArtifactError", "DECLARED_ROWS", "EVIDENCE_CLASSES", "FAILURES", "GGUF_FILE_TYPES",
    "LLAMA_CPP_PIN", "LM_EVAL_PIN", "MANIFEST", "MAX_LORA_RANK", "ROWS", "SERVED_ROWS", "VLLM_PIN",
    "WHETSTONE_ARTIFACT_VERSION", "adapter_label", "alias_for", "artifact_id", "export_name", "fail_unless",
    "file_inventory", "inspect_adapter", "module_shapes", "safetensors_header", "seal_manifest", "source_identity",
    "training_source", "verify_artifact",
]
