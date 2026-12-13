"""Explicit Telltale model profiles: one identity per (model, quantization, engine), never an alias.

- ``qwen3-8b-q4km`` is the existing primary compatibility/reference profile: Qwen3-8B Q4_K_M GGUF on llama.cpp b5401,
  the exact pins Whetstone's lock holds (``teacher_gguf``), named through Telltale's lock references.
- ``qwen3-8b-fp8``, ``qwen3-8b-awq``, and ``qwen3-4b-instruct-2507-fp8`` are the brief's vLLM arms, each a separate
  identity (FP8 W8A8, AWQ W4A16, FP8) fitted separately in part 2. AWQ is never described as Q4_K_M.
- ``qwen3-4b-fp8-whetstone-lora`` is a Whetstone adapter on the 4B FP8 base: it exists only with an actual retained,
  verified artifact manifest (``eval.baseline``); without one it is ``not_run:missing_whetstone_artifact``.

Different engines or quantizations are never an apples-to-apples timing pair (``timing_comparable``). Aliases such as
``qwen``, ``base``, ``small``, or ``latest`` and every model without a profile here (Qwen3.5-9B included) are refused
with ``unsupported:separate_profile_required``: another model needs its own explicit profile and fit, tokenizer, and
protocol probes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .locks import TelltaleLock
from .types import TelltaleError

ALIASES = frozenset({"qwen", "qwen3", "base", "small", "big", "large", "default", "latest", "main", "student",
                     "teacher", "primary", "qwen35", "qwen3.5", "qwen3.5-9b"})
SEPARATE_PROFILE = "unsupported:separate_profile_required"


@dataclass(frozen=True)
class TelltaleProfile:
    key: str
    role: str
    engine: str
    engine_version: str
    quantization: str
    lock_reference: str
    model_lock_key: str | None
    status: str
    note: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


PROFILES: dict[str, TelltaleProfile] = {
    "qwen3-8b-q4km": TelltaleProfile(
        "qwen3-8b-q4km", "primary_reference", "llama.cpp", "b5401", "Q4_K_M", "whetstone_lock", None,
        "reference", "the existing Qwen3-8B Q4_K_M GGUF on the shared llama.cpp b5401 build (Whetstone teacher_gguf)"),
    "qwen3-8b-fp8": TelltaleProfile(
        "qwen3-8b-fp8", "brief_vllm_arm", "vllm", "vllm==0.34.0", "fp8_dynamic_w8a8", "telltale_lock",
        "qwen3-8b-fp8", "declared_part_2_fit", "separately fitted vLLM profile; Turing support is decided by its log"),
    "qwen3-8b-awq": TelltaleProfile(
        "qwen3-8b-awq", "brief_vllm_arm", "vllm", "vllm==0.34.0", "awq_w4a16", "plumbline_lock", None,
        "declared_part_2_fit", "Plumbline's pinned AWQ model; W4A16/fp16, never described as Q4_K_M"),
    "qwen3-4b-instruct-2507-fp8": TelltaleProfile(
        "qwen3-4b-instruct-2507-fp8", "brief_vllm_arm", "vllm", "vllm==0.34.0", "fp8", "telltale_lock",
        "qwen3-4b-instruct-2507-fp8", "declared_part_2_fit", "the brief's 4B FP8 base"),
    "qwen3-4b-fp8-whetstone-lora": TelltaleProfile(
        "qwen3-4b-fp8-whetstone-lora", "whetstone_artifact_arm", "vllm", "vllm==0.34.0", "fp8+lora", "artifact",
        "qwen3-4b-instruct-2507-fp8", "requires_retained_artifact",
        "exists only with an actual verified Whetstone artifact manifest; otherwise not_run:missing_whetstone_artifact"),
}
PRIMARY = "qwen3-8b-q4km"


def profile(key: str) -> TelltaleProfile:
    """The explicit profile for ``key``; aliases and unknown models are refused (module docstring)."""
    normalized = str(key).strip().lower()
    if normalized in ALIASES or key not in PROFILES:
        raise TelltaleError(f"{key!r} is not an explicit Telltale profile; another model needs its own profile and "
                            "fit/tokenizer/protocol probes", field="profile", reason_code=SEPARATE_PROFILE)
    return PROFILES[key]


def timing_comparable(left: str, right: str) -> tuple[bool, str | None]:
    """Whether two profiles may be a paired timing comparison (same engine and quantization only)."""
    a, b = profile(left), profile(right)
    if a.engine != b.engine:
        return False, "cross_engine"
    if a.quantization != b.quantization:
        return False, "cross_quantization"
    return True, None


def profile_identity(key: str, lock: TelltaleLock) -> dict[str, Any]:
    """The pinned identity of one profile, resolved from the lock (and its references) without network access."""
    item = profile(key)
    identity: dict[str, Any] = {"profile": item.key, "role": item.role, "engine": item.engine,
                                "engine_version": item.engine_version, "quantization": item.quantization,
                                "status": item.status}
    if item.lock_reference == "whetstone_lock":
        pins = lock.document["references"]["whetstone_lock"]["pins"]
        file = pins["/models/teacher_gguf/serving_file"]
        identity.update(repo=pins["/models/teacher_gguf/repo"], revision=pins["/models/teacher_gguf/revision"],
                        file=file, bytes=pins[f"/models/teacher_gguf/files/{file}/bytes"],
                        sha256=pins[f"/models/teacher_gguf/files/{file}/sha256"],
                        tokenizer_repo=pins["/models/teacher_hf/repo"],
                        tokenizer_revision=pins["/models/teacher_hf/revision"],
                        llama_cpp=pins["/llama_cpp/ref"])
    elif item.lock_reference == "plumbline_lock":
        pins = lock.document["references"]["plumbline_lock"]["pins"]
        identity.update(repo=pins["/vllm/model/repo"], revision=pins["/vllm/model/revision"],
                        vllm_commit=pins["/vllm/commit"])
    else:
        model: Mapping[str, Any] = lock.model(item.model_lock_key or item.key)
        identity.update(repo=model["repo"], revision=model["revision"], config_sha256=model["config_sha256"],
                        weights_sha256=list(model["weights_sha256"]))
        if item.lock_reference == "artifact":
            identity["artifact"] = None
    return identity


__all__ = ["ALIASES", "PRIMARY", "PROFILES", "SEPARATE_PROFILE", "TelltaleProfile", "profile", "profile_identity",
           "timing_comparable"]
