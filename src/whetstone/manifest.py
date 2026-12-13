"""The immutable Whetstone run manifest (``WHETSTONE_MANIFEST_VERSION = 1``) and its mismatch diagnostics.

``whetstone.json`` is written atomically, exactly once, before any work. It pins the run id and phase; the cohort;
the code identity and harness commit; the lock (file and semantic hashes); the suite, holdout, and gate identities;
the model identity (repository, revision, config/tokenizer/template hashes, protocol, serving GGUF and its hash),
the artifact identity (a base GGUF in part 1; adapters later), the tokenizer and renderer policy, the training and
serving quantizations (different arithmetic paths, never one identity), adapter ids (none in part 1), the llama.cpp
capability record, the decoding and repair policy, the registry/policy/security hashes, the serving shape
(per-slot and total context with ``total_context = per_slot_context * total_slots``, KV/flash/batch), the complete
frozen runtime record, the linked Plumbline experiment identity, the evidence class, and the local/Drive slugs.

Reopening compares every identity field and raises ``WhetstoneManifestMismatch`` naming the first differing field as
a dotted path (for example ``model.gguf_sha256`` or ``serving.total_slots``): a changed identity refuses resume and
needs a new run id. ``created_at`` and the local root slug are recorded but are not identity, and no timing or
resource sample is ever part of the manifest.

The manifest links Plumbline's experiment by its manifest hash and model/configuration hashes: M0 builds its
experiments with ``plumbline.grid.build_experiment`` and never duplicates Plumbline's queue, grid, or estimators.
Grade and record hashes are outputs, linked by ``whetstone.replay`` evidence records, never manifest identity.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import (
    WHETSTONE_MANIFEST_VERSION,
    ArtifactIdentity,
    EvidenceClass,
    IdentityMismatch,
    ModelIdentity,
    check_hash,
    check_run_id,
)

NON_IDENTITY_FIELDS = ("created_at", "local_root_slug")
PHASES = ("m8", "m0", "autotune", "contract_gate")
_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_./-]{0,159}")


class WhetstoneManifestMismatch(IdentityMismatch):
    """A run directory belongs to another Whetstone run identity: resume is refused (use a new run id)."""

    def __init__(self, field: str, recorded: Any, current: Any) -> None:
        super().__init__(field, recorded, current)
        self.args = (f"Whetstone manifest field {field!r} differs ({self.args[0]}). Use a new run id instead of "
                     "resuming.",)


def first_difference(left: Any, right: Any, prefix: str = "") -> str | None:
    """The dotted path of the first difference between two JSON values (sorted keys, list indices), or ``None``."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right), key=str):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left or key not in right:
                return path
            found = first_difference(left[key], right[key], path)
            if found is not None:
                return found
        return None
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        for index, (a, b) in enumerate(zip(left, right)):
            found = first_difference(a, b, f"{prefix}[{index}]")
            if found is not None:
                return found
        return None if len(left) == len(right) else f"{prefix}[{min(len(left), len(right))}]"
    return None if left == right and type(left) is type(right) else (prefix or "<root>")


def _value_at(value: Any, path: str) -> Any:
    current = value
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        try:
            current = current[int(part[1:-1])] if part.startswith("[") else current[part]
        except (KeyError, IndexError, TypeError):
            return None
    return current


def _slug(value: str | None, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _SLUG.fullmatch(value) or ".." in value.split("/") or value.startswith("/"):
        raise ValueError(f"{name} is a short relative slug, never an absolute or host path")
    return value


@dataclass(frozen=True)
class WhetstoneManifest:
    """One Whetstone run's identity (module docstring)."""

    run_id: str
    phase: str
    cohort: Mapping[str, Any]
    code: Mapping[str, Any]
    lock: Mapping[str, Any]
    suite: Mapping[str, Any]
    holdout: Mapping[str, Any]
    gate: Mapping[str, Any]
    model: Mapping[str, Any]
    artifact: Mapping[str, Any]
    tokenizer: Mapping[str, Any]
    protocol: str
    quantization: Mapping[str, Any]
    adapters: tuple[Mapping[str, Any], ...]
    llama_cpp: Mapping[str, Any] | None
    generation: Mapping[str, Any]
    security: Mapping[str, Any]
    serving: Mapping[str, Any]
    runtime: Mapping[str, Any]
    plumbline: Mapping[str, Any]
    evidence_class: str
    local_root_slug: str | None
    drive_record_slug: str | None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    version: int = WHETSTONE_MANIFEST_VERSION

    def __post_init__(self) -> None:
        check_run_id(self.run_id)
        EvidenceClass(self.evidence_class)
        if self.phase not in PHASES:
            raise ValueError(f"phase is one of {PHASES}")
        object.__setattr__(self, "adapters", tuple(dict(item) for item in self.adapters))
        model = ModelIdentity.from_dict(self.model)
        artifact = ArtifactIdentity(**dict(self.artifact))
        if artifact.model_sha256 != model.sha256:
            raise ValueError("artifact.model_sha256 must be the model identity's hash")
        if artifact.kind == "base_gguf" and self.adapters:
            raise ValueError("a base GGUF artifact runs with no adapter")
        if dict(self.quantization) != {"training": model.training_quantization, "serving": model.serving_quantization}:
            raise ValueError("quantization pins the model's training and serving quantizations exactly")
        if self.protocol != model.protocol:
            raise ValueError("protocol is the model's wire protocol")
        if self.cohort.get("model_profile") != model.profile:
            raise ValueError("the cohort's profile is the model's profile")
        if self.tokenizer.get("template_sha256") != model.template_sha256 or \
                self.tokenizer.get("revision") != model.tokenizer_revision:
            raise ValueError("the tokenizer pins the model's tokenizer revision and canonical template")
        agent = (self.generation.get("agent") or {}) if isinstance(self.generation, Mapping) else {}
        if agent.get("enable_thinking") != self.cohort.get("thinking") or \
                agent.get("use_grammars") != self.cohort.get("grammar"):
            raise ValueError("generation's thinking and grammar settings are the cohort's")
        serving = self.serving
        if serving.get("per_slot_context") is not None and serving.get("total_slots") is not None:
            if serving.get("total_context") != serving["per_slot_context"] * serving["total_slots"]:
                raise ValueError("serving.total_context must equal per_slot_context * total_slots")
        for name in ("file_sha256", "sha256"):
            check_hash(self.lock.get(name), f"lock.{name}")
            check_hash(self.holdout.get(name), f"holdout.{name}")
            check_hash(self.gate.get(name), f"gate.{name}")
        for name in ("experiment_sha256", "model_sha256", "experiment_config_sha256"):
            if self.plumbline:
                check_hash(self.plumbline.get(name), f"plumbline.{name}")
        _slug(self.local_root_slug, "local_root_slug")
        _slug(self.drive_record_slug, "drive_record_slug")
        canonical_hash(self.as_dict())  # every field is canonical JSON

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["adapters"] = [dict(item) for item in self.adapters]
        return json.loads(json.dumps(value, allow_nan=False))

    def identity(self) -> dict[str, Any]:
        value = self.as_dict()
        for name in NON_IDENTITY_FIELDS:
            value.pop(name)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.identity())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WhetstoneManifest:
        names = set(cls.__dataclass_fields__)
        if not isinstance(value, Mapping) or set(value) != names:
            missing = sorted(names - set(value)) if isinstance(value, Mapping) else sorted(names)
            unexpected = sorted(set(value) - names) if isinstance(value, Mapping) else []
            raise ValueError(f"Whetstone manifest fields missing {missing} unexpected {unexpected}")
        if value["version"] != WHETSTONE_MANIFEST_VERSION:
            raise ValueError(f"Whetstone manifest version {value['version']!r} is not {WHETSTONE_MANIFEST_VERSION}")
        data = dict(value)
        data["adapters"] = tuple(data["adapters"])
        return cls(**data)


def _write_atomic(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def load_manifest(path: str | Path) -> WhetstoneManifest:
    try:
        return WhetstoneManifest.from_dict(strict_json_loads(Path(path).read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise WhetstoneManifestMismatch(Path(path).name, "a readable Whetstone manifest", type(exc).__name__) from None


def open_manifest(path: str | Path, manifest: WhetstoneManifest) -> WhetstoneManifest:
    """Write ``manifest`` if the run is new; otherwise require identical identity and return the recorded one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        _write_atomic(path, manifest.as_dict())
        return manifest
    recorded = load_manifest(path)
    left, right = recorded.identity(), manifest.identity()
    difference = first_difference(left, right)
    if difference is not None:
        raise WhetstoneManifestMismatch(difference, _value_at(left, difference), _value_at(right, difference))
    return recorded


def code_identity(commit: str | None = None) -> dict[str, Any]:
    """Plumbline's code identity plus Whetstone's version and schema versions."""
    import whetstone
    from plumbline.manifest import code_identity as plumbline_code_identity

    from .types import GATE_VERSION, HOLDOUT_VERSION, LOCK_VERSION

    return {**plumbline_code_identity(commit), "whetstone": whetstone.__version__,
            "whetstone_manifest": WHETSTONE_MANIFEST_VERSION, "whetstone_holdout": HOLDOUT_VERSION,
            "whetstone_gate": GATE_VERSION, "whetstone_lock": LOCK_VERSION}


def tokenizer_identity(model: ModelIdentity, *, renderer: str) -> dict[str, Any]:
    if renderer not in ("non_thinking_guard", "canonical"):
        raise ValueError("renderer is non_thinking_guard (the student) or canonical")
    return {"repo": model.tokenizer_repo, "revision": model.tokenizer_revision, "sha256": model.tokenizer_sha256,
            "template_sha256": model.template_sha256, "renderer": renderer,
            "template_source": "canonical Hugging Face chat template (never the GGUF's embedded template)"}


def base_artifact(model: ModelIdentity) -> ArtifactIdentity:
    """The base GGUF artifact of a model identity (no adapter)."""
    quantization = (model.serving_quantization or "none").lower()
    return ArtifactIdentity(f"base:{model.profile}:{quantization}", "base_gguf", model.sha256,
                            model.serving_quantization or "none")


def manifest_differences(left: Mapping[str, Any], right: Mapping[str, Any], *,
                         ignore: Sequence[str] = NON_IDENTITY_FIELDS) -> str | None:
    a = {key: value for key, value in left.items() if key not in ignore}
    b = {key: value for key, value in right.items() if key not in ignore}
    return first_difference(a, b)


__all__ = [
    "NON_IDENTITY_FIELDS",
    "PHASES",
    "WhetstoneManifest",
    "WhetstoneManifestMismatch",
    "base_artifact",
    "code_identity",
    "first_difference",
    "load_manifest",
    "manifest_differences",
    "open_manifest",
    "tokenizer_identity",
]
