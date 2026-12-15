from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Mapping

from ..types import KeystoneError, SHA256, stable_identity

PROVENANCE_VERSION = 1
ARTIFACT_KINDS = frozenset({"gguf", "merged_lora", "gguf_lora", "peft_runtime_lora", "hf_model"})
class ProvenanceError(KeystoneError):
    pass


def _digest(value: Any, pointer: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise ProvenanceError("expected a lowercase SHA-256 digest", pointer=pointer)
    return value


def _argv(value: Any, pointer: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value or len(value) > 128:
        raise ProvenanceError("argv must be a bounded non-empty string array", pointer=pointer)
    result: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or len(item) > 4096 or "\x00" in item:
            raise ProvenanceError("argv entries must be bounded NUL-free strings", pointer=f"{pointer}/{index}")
        if re.search(r"(?i)(?:--?(?:api[_-]?key|token|password|secret|private[_-]?key)(?:=|$)|(?:token|password|secret)=)", item):
            raise ProvenanceError("secret-bearing arguments are forbidden in provenance", pointer=f"{pointer}/{index}")
        result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class Provenance:
    artifact_kind: str
    source_model_sha256: str
    adapter_sha256: str | None
    output_sha256: str
    compiler: Mapping[str, Any]
    converter_argv: tuple[str, ...] = ()
    quantizer_argv: tuple[str, ...] = ()
    imatrix_sha256: str | None = None
    build_flags: Mapping[str, Any] = field(default_factory=dict)
    reproducibility: Mapping[str, Any] = field(default_factory=lambda: {"status": "not_run", "compared": False})

    def __post_init__(self) -> None:
        if self.artifact_kind not in ARTIFACT_KINDS:
            raise ProvenanceError("unknown artifact kind", pointer="/artifact_kind")
        _digest(self.source_model_sha256, "/source_model_sha256")
        _digest(self.output_sha256, "/output_sha256")
        if self.adapter_sha256 is not None:
            _digest(self.adapter_sha256, "/adapter_sha256")
        if self.imatrix_sha256 is not None:
            _digest(self.imatrix_sha256, "/imatrix_sha256")
        if not isinstance(self.compiler, Mapping) or set(self.compiler) != {"name", "version", "commit", "binary_sha256"}:
            raise ProvenanceError("compiler has exactly name, version, commit and binary_sha256", pointer="/compiler")
        for name in ("name", "version", "commit"):
            if not isinstance(self.compiler[name], str) or not re.fullmatch(r"[A-Za-z0-9_.+:-]{1,128}", self.compiler[name]):
                raise ProvenanceError("compiler identity must be bounded and non-secret", pointer=f"/compiler/{name}")
        _digest(self.compiler["binary_sha256"], "/compiler/binary_sha256")
        _argv(list(self.converter_argv), "/converter_argv") if self.converter_argv else None
        _argv(list(self.quantizer_argv), "/quantizer_argv") if self.quantizer_argv else None
        if not isinstance(self.build_flags, Mapping) or len(self.build_flags) > 128:
            raise ProvenanceError("build_flags must be a bounded mapping", pointer="/build_flags")
        if (
            set(self.reproducibility) != {"status", "compared"}
            or self.reproducibility["status"] not in ("not_run", "matched", "mismatched")
            or type(self.reproducibility["compared"]) is not bool
            or self.reproducibility["compared"] != (self.reproducibility["status"] != "not_run")
        ):
            raise ProvenanceError("reproducibility must be an explicit non-claim or comparison", pointer="/reproducibility")
        if self.artifact_kind != "gguf" and not self.adapter_sha256:
            raise ProvenanceError("LoRA artifacts require their exact adapter digest", pointer="/adapter_sha256")

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": PROVENANCE_VERSION,
            "artifact_kind": self.artifact_kind,
            "source_model_sha256": self.source_model_sha256,
            "adapter_sha256": self.adapter_sha256,
            "output_sha256": self.output_sha256,
            "compiler": dict(self.compiler),
            "converter_argv": list(self.converter_argv),
            "quantizer_argv": list(self.quantizer_argv),
            "imatrix_sha256": self.imatrix_sha256,
            "build_flags": dict(self.build_flags),
            "reproducibility": dict(self.reproducibility),
        }

    @property
    def identity_sha256(self) -> str:
        return stable_identity(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Provenance:
        expected = {
            "version",
            "artifact_kind",
            "source_model_sha256",
            "adapter_sha256",
            "output_sha256",
            "compiler",
            "converter_argv",
            "quantizer_argv",
            "imatrix_sha256",
            "build_flags",
            "reproducibility",
        }
        if not isinstance(value, Mapping) or set(value) != expected or value.get("version") != PROVENANCE_VERSION:
            raise ProvenanceError("unknown or missing provenance field", pointer="/provenance")
        options = dict(value)
        options.pop("version")
        options["converter_argv"] = tuple(options["converter_argv"])
        options["quantizer_argv"] = tuple(options["quantizer_argv"])
        return cls(**options)


__all__ = ["ARTIFACT_KINDS", "PROVENANCE_VERSION", "Provenance", "ProvenanceError"]
