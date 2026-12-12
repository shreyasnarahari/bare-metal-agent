"""Explicit student, teacher, and alternate model profiles, their inspected pins, ``ModelSpec`` values, and M0 cohorts.

**Profiles.** ``STUDENT_PROFILE`` is new and local to Whetstone: ``Qwen/Qwen3-4B-Instruct-2507`` on the existing Qwen3
wire protocol, non-thinking by default. The teacher (and primary comparison) is the existing ``QWEN3_PROFILE``
(Qwen3-8B). The hybrid ``Qwen/Qwen3-4B`` is ``HYBRID_4B_PROFILE``, a separate alternate with Switchboard's pins; it is
never the Instruct-2507 student. Nothing is guessed from a model name, and Qwen3.5 behavior is untouched.

**Lock.** ``evaluation/locks/whetstone.json`` pins every model repository at a full commit with its complete file
inventory (bytes and SHA-256 of every file), the config numbers, the canonical chat templates (characters, SHA-256,
whether an ``enable_thinking`` switch or ``{% generation %}`` markers exist), the serving GGUF and its embedded
metadata, the shared llama.cpp tag, the data/source files, and the plan's isolated-environment package pins (declared,
not installed here). ``load_lock`` checks the structure; ``verify_lock_sources`` re-hashes the data and source files;
any mismatch is ``unsupported:identity_mismatch`` (``IdentityMismatch`` naming the field), never permission to use
``main`` or another repository.

**ModelSpec.** ``model_spec(profile)`` derives the KV-sizing spec from the pinned config (layers, KV heads, head
dimension) and ``weights_mib = ceil(actual_GGUF_bytes / MiB)``; ``QWEN3_4B_INSTRUCT`` is the student's
(36 layers, 8 KV heads, head dimension 128, 2,497,281,120 bytes). A GGUF of any other size is refused.

**Thinking.** The student's canonical template has no ``enable_thinking`` switch, so asking it to think is a
configuration error (``ThinkingUnsupported``), never a silent no-op. ``NonThinkingRenderer`` wraps the student's
renderer: it never forwards ``enable_thinking`` to the template (so the rendered text is exactly the canonical
template's) and refuses ``enable_thinking=True``. Fixed tool grammars require non-thinking, so a grammar-on thinking
cohort is refused. Base-8B thinking and no-think are distinct generation identities.

**Cohorts.** M0 declares five cohorts: ``base4b-grammar``, ``base4b-nogrammar``, ``base8b-nothink-grammar``,
``base8b-nothink-nogrammar``, and ``base8b-think-nogrammar`` (grammar-off only; never paired with a grammar-on row).
``Cohort.generation`` is the decoding identity a Plumbline experiment pins; grammar-matched cohorts of the two
profiles have identical decoding settings, so only the model (and its own frozen shape) differs.

**GGUF metadata.** ``read_gguf_metadata`` is a bounded little-endian GGUF v2/v3 header reader (scalars and strings;
arrays are summarized by element type and count without being held). ``check_gguf_metadata`` compares the embedded
architecture, block count, KV heads, and context length with the pinned config; the embedded chat template is
recorded as metadata only, and rendering always uses the canonical Hugging Face template.
"""

from __future__ import annotations

import hashlib
import io
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, BinaryIO

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.protocols import QWEN3_PROFILE, ModelProfile, ToolProtocol

from .types import (
    LOCK_VERSION,
    ConfigurationError,
    IdentityMismatch,
    ModelIdentity,
    TemplateMismatch,
    check_hash,
    check_name,
)

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "evaluation" / "locks" / "whetstone.json"
MIB = 1024 * 1024
SEED_RULE = "plumbline_trial_seed (react and subtask clients); planner/solver seeds come from each mode configuration"
LOCK_MODELS = ("student_hf", "student_gguf", "student_prequantized", "teacher_hf", "teacher_gguf", "alternate_hybrid_4b")
REPO_FIELDS = ("repo", "revision", "license", "gated", "files")
_REVISION = re.compile(r"[0-9a-f]{40}")

STUDENT_PROFILE = ModelProfile(
    name="qwen3-4b-instruct-2507",
    model="Qwen/Qwen3-4B-Instruct-2507",
    tokenizer="Qwen/Qwen3-4B-Instruct-2507",
    protocol=ToolProtocol.QWEN3,
    thinking_by_default=False,
)
TEACHER_PROFILE = QWEN3_PROFILE
HYBRID_4B_PROFILE = ModelProfile(
    name="qwen3-4b-hybrid",
    model="Qwen/Qwen3-4B",
    tokenizer="Qwen/Qwen3-4B",
    protocol=ToolProtocol.QWEN3,
    thinking_by_default=True,
)


class ThinkingUnsupported(ConfigurationError):
    """Thinking was requested from a profile whose canonical template has no thinking switch."""


class LockError(IdentityMismatch):
    """The lock file is malformed at ``field``."""


# Profiles and cohorts


@dataclass(frozen=True)
class WhetstoneProfile:
    """One explicit model profile: its role, Toolsmith ``ModelProfile``, lock entries, and thinking support."""

    key: str
    role: str
    model_profile: ModelProfile
    source_lock: str
    gguf_lock: str
    thinking: str  # "unsupported" (no template switch) or "switch"

    def __post_init__(self) -> None:
        check_name(self.key, "profile key")
        if self.role not in ("student", "teacher", "alternate"):
            raise ValueError("role is student, teacher, or alternate")
        if self.thinking not in ("unsupported", "switch"):
            raise ValueError("thinking is unsupported or switch")
        if self.thinking == "unsupported" and self.model_profile.thinking_by_default:
            raise ValueError("a profile without a thinking switch cannot think by default")

    @property
    def name(self) -> str:
        return self.model_profile.name


PROFILES: dict[str, WhetstoneProfile] = {
    "base4b": WhetstoneProfile("base4b", "student", STUDENT_PROFILE, "student_hf", "student_gguf", "unsupported"),
    "base8b": WhetstoneProfile("base8b", "teacher", TEACHER_PROFILE, "teacher_hf", "teacher_gguf", "switch"),
}
M0_PROFILE_ORDER = ("base4b", "base8b")


def profile(key: str) -> WhetstoneProfile:
    try:
        return PROFILES[key]
    except KeyError:
        raise ConfigurationError(f"profile {key!r} needs its own explicit profile, ModelSpec, and fit/tokenizer "
                                 f"probes; declared profiles are {sorted(PROFILES)}") from None


@dataclass(frozen=True)
class Cohort:
    """One M0 generation cohort: a profile with a grammar policy and a thinking mode."""

    cohort_id: str
    profile_key: str
    grammar: bool
    thinking: bool

    def __post_init__(self) -> None:
        check_name(self.cohort_id, "cohort_id")
        declared = profile(self.profile_key)
        if self.grammar and self.thinking:
            raise ConfigurationError("fixed tool grammars require non-thinking; a thinking cohort is grammar-off only")
        if self.thinking and declared.thinking == "unsupported":
            raise ThinkingUnsupported(f"{declared.name} has no enable_thinking switch; requesting thinking is a "
                                      "configuration error, not a silent no-op")

    @property
    def profile(self) -> WhetstoneProfile:
        return profile(self.profile_key)

    @property
    def pairing_group(self) -> str:
        """Cohorts pair only within one grammar policy and never across thinking modes."""
        return f"{'think' if self.thinking else 'nothink'}/{'grammar' if self.grammar else 'nogrammar'}"

    def agent_settings(self, *, max_tokens: int, temperature: float = 0.0) -> dict[str, Any]:
        """The agent/subtask client settings (Steadyhand's journaled keys) this cohort runs with."""
        if not isinstance(max_tokens, int) or max_tokens < 1 or temperature < 0:
            raise ValueError("max_tokens is a positive integer and temperature non-negative")
        return {"temperature": float(temperature), "max_tokens": max_tokens, "enable_thinking": self.thinking,
                "use_grammars": self.grammar, "protocol": self.profile.model_profile.protocol.value}

    def generation(self, *, max_tokens: int, temperature: float = 0.0) -> dict[str, Any]:
        """The decoding identity a Plumbline experiment pins (identical for grammar-matched cohorts of both profiles)."""
        return {"agent": {**self.agent_settings(max_tokens=max_tokens, temperature=temperature), "seed": "per_trial"},
                "seed_rule": SEED_RULE, "repair": {"max_repairs": 1},
                "thinking_scope": "agent and subtask clients; planner/solver/judge/repair requests keep Waypoint's own "
                                  "per-request enable_thinking"}

    def as_dict(self) -> dict[str, Any]:
        return {"cohort_id": self.cohort_id, "profile": self.profile_key, "model_profile": self.profile.name,
                "grammar": self.grammar, "thinking": self.thinking, "pairing_group": self.pairing_group}


M0_COHORTS = (
    Cohort("base4b-grammar", "base4b", grammar=True, thinking=False),
    Cohort("base4b-nogrammar", "base4b", grammar=False, thinking=False),
    Cohort("base8b-nothink-grammar", "base8b", grammar=True, thinking=False),
    Cohort("base8b-nothink-nogrammar", "base8b", grammar=False, thinking=False),
    Cohort("base8b-think-nogrammar", "base8b", grammar=False, thinking=True),
)
COHORTS: dict[str, Cohort] = {cohort.cohort_id: cohort for cohort in M0_COHORTS}


def cohort(cohort_id: str) -> Cohort:
    try:
        return COHORTS[cohort_id]
    except KeyError:
        raise ConfigurationError(f"cohort {cohort_id!r} is not declared; M0 cohorts are {list(COHORTS)}") from None


def cohorts_for(profile_key: str, selected: Sequence[str] | None = None) -> list[Cohort]:
    chosen = [cohort(item) for item in (selected or COHORTS)]
    return [item for item in chosen if item.profile_key == profile_key]


class NonThinkingRenderer:
    """The student's renderer guard (module docstring): ``enable_thinking`` never reaches the template."""

    thinking = "unsupported"

    def __init__(self, inner: Any) -> None:
        if isinstance(inner, NonThinkingRenderer):
            inner = inner.inner
        self.inner = inner

    @property
    def tokenizer(self) -> Any:
        return getattr(self.inner, "tokenizer", None)

    def render(self, messages: Any, tools: Sequence[Any] = (), *, enable_thinking: bool | None = None,
               add_generation_prompt: bool = True) -> str:
        if enable_thinking:
            raise ThinkingUnsupported(f"{STUDENT_PROFILE.name} has no enable_thinking switch; thinking was requested")
        if add_generation_prompt:
            return self.inner.render(messages, tools)
        return self.inner.render(messages, tools, add_generation_prompt=False)


def renderer_for(profile_key: str, renderer: Any) -> Any:
    """The renderer a profile's services use: the student's is always wrapped in ``NonThinkingRenderer``."""
    return NonThinkingRenderer(renderer) if profile(profile_key).thinking == "unsupported" else renderer


# Templates


def template_identity(text: str) -> dict[str, Any]:
    if not isinstance(text, str):
        raise TemplateMismatch("template", "a chat template string", type(text).__name__)
    return {"chars": len(text), "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "enable_thinking_switch": "enable_thinking" in text, "generation_markers": "{% generation" in text}


# The lock


@dataclass(frozen=True)
class Lock:
    """The loaded Whetstone lock (module docstring)."""

    document: Mapping[str, Any]
    file_sha256: str

    @property
    def sha256(self) -> str:
        return canonical_hash(dict(self.document))

    def entry(self, name: str) -> Mapping[str, Any]:
        return self.document["models"][name]

    def source(self, profile_key: str) -> Mapping[str, Any]:
        return self.entry(profile(profile_key).source_lock)

    def gguf(self, profile_key: str) -> Mapping[str, Any]:
        return self.entry(profile(profile_key).gguf_lock)

    def gguf_pin(self, profile_key: str) -> dict[str, Any]:
        entry = self.gguf(profile_key)
        name = entry["serving_file"]
        return {"repo": entry["repo"], "revision": entry["revision"], "file": name,
                "bytes": entry["files"][name]["bytes"], "sha256": entry["files"][name]["sha256"],
                "quantization": entry["quantization"], "llama_cpp": entry["llama_cpp"]}

    def source_pin(self, profile_key: str) -> dict[str, Any]:
        entry = self.source(profile_key)
        return {"repo": entry["repo"], "revision": entry["revision"],
                "config_sha256": entry["files"][entry["config_file"]]["sha256"],
                "tokenizer_sha256": entry["files"][entry["tokenizer_file"]]["sha256"],
                "tokenizer_config_sha256": entry["files"][entry["tokenizer_config_file"]]["sha256"],
                "template": dict(entry["template"]), "config": dict(entry["config"])}

    def gguf_file(self, profile_key: str) -> Any:
        """The exact pinned GGUF for ``toolsmith.provision.ensure_gguf`` (never the repository's current revision)."""
        from toolsmith.provision import GgufFile

        pin = self.gguf_pin(profile_key)
        return GgufFile(repo=pin["repo"], filename=pin["file"], revision=pin["revision"], size=pin["bytes"])

    def drive_name(self, profile_key: str) -> str:
        """The shared Drive model-cache name (the existing 8B file keeps its legacy name)."""
        pin = self.gguf_pin(profile_key)
        return pin["file"] if profile_key == "base8b" else f"{pin['revision'][:12]}-{pin['file']}"

    def model_spec(self, profile_key: str, *, gguf_bytes: int | None = None) -> Any:
        """The KV-sizing ``ModelSpec`` from the pinned config and the actual GGUF bytes (any other size is refused)."""
        from tidemark.eval.serving import ModelSpec

        config, pin = self.source_pin(profile_key)["config"], self.gguf_pin(profile_key)
        actual = pin["bytes"] if gguf_bytes is None else gguf_bytes
        if actual != pin["bytes"]:
            raise IdentityMismatch(f"{profile(profile_key).gguf_lock}.bytes", pin["bytes"], actual)
        name = pin["file"].removesuffix(".gguf")
        return ModelSpec(name, profile(profile_key).name, n_layer=config["num_hidden_layers"],
                         n_kv_head=config["num_key_value_heads"], head_dim=config["head_dim"],
                         weights_mib=-(-actual // MIB))

    def model_identity(self, profile_key: str, *, training_quantization: str | None = None) -> ModelIdentity:
        declared = profile(profile_key)
        hf, pin = self.source_pin(profile_key), self.gguf_pin(profile_key)
        return ModelIdentity(
            role=declared.role, profile=declared.name, model=declared.model_profile.model, hf_repo=hf["repo"],
            hf_revision=hf["revision"], config_sha256=hf["config_sha256"], tokenizer_repo=hf["repo"],
            tokenizer_revision=hf["revision"], tokenizer_sha256=hf["tokenizer_sha256"],
            template_sha256=hf["template"]["sha256"], protocol=declared.model_profile.protocol.value,
            gguf_repo=pin["repo"], gguf_revision=pin["revision"], gguf_file=pin["file"], gguf_bytes=pin["bytes"],
            gguf_sha256=pin["sha256"], serving_quantization=pin["quantization"],
            training_quantization=training_quantization)

    def max_positions(self, profile_key: str) -> int:
        return int(self.source_pin(profile_key)["config"]["max_position_embeddings"])


def _lock_error(field: str, message: str) -> LockError:
    return LockError(field, "a well-formed lock entry", message, reason_code="unsupported:identity_mismatch")


def load_lock(path: str | Path = LOCK_PATH) -> Lock:
    """Read and structurally check the lock (module docstring)."""
    path = Path(path)
    try:
        data = path.read_bytes()
        document = strict_json_loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise _lock_error(path.name, f"unreadable ({type(exc).__name__})") from None
    if not isinstance(document, dict) or document.get("version") != LOCK_VERSION:
        raise _lock_error("version", f"is {LOCK_VERSION}")
    for name in ("models", "llama_cpp", "packages", "data", "sources", "inspected_utc", "note"):
        if name not in document:
            raise _lock_error(name, "is missing")
    if set(document["models"]) != set(LOCK_MODELS):
        raise _lock_error("models", f"has exactly {list(LOCK_MODELS)}")
    for name, entry in document["models"].items():
        if name == "alternate_hybrid_4b":
            for part in ("hf", "gguf"):
                if not _REVISION.fullmatch(str(entry[part].get("revision", ""))):
                    raise _lock_error(f"models.{name}.{part}.revision", "is a full commit")
            check_hash(entry["gguf"]["sha256"], f"models.{name}.gguf.sha256")
            continue
        for key in REPO_FIELDS:
            if key not in entry:
                raise _lock_error(f"models.{name}.{key}", "is missing")
        if not _REVISION.fullmatch(str(entry["revision"])):
            raise _lock_error(f"models.{name}.revision", "is a full 40-character commit, never a branch")
        if not entry["files"]:
            raise _lock_error(f"models.{name}.files", "is the complete, non-empty inventory")
        for file_name, item in entry["files"].items():
            if set(item) != {"bytes", "sha256"} or not isinstance(item["bytes"], int) or item["bytes"] < 0:
                raise _lock_error(f"models.{name}.files.{file_name}", "has exactly bytes and sha256")
            check_hash(item["sha256"], f"models.{name}.files.{file_name}.sha256")
        for key in ("serving_file", "config_file", "tokenizer_file", "tokenizer_config_file"):
            if key in entry and entry[key] not in entry["files"]:
                raise _lock_error(f"models.{name}.{key}", "names a file outside the inventory")
        if "template" in entry:
            template = entry["template"]
            if set(template) != {"source", "chars", "sha256", "enable_thinking_switch", "generation_markers"}:
                raise _lock_error(f"models.{name}.template", "pins source, chars, sha256, and the two flags")
            check_hash(template["sha256"], f"models.{name}.template.sha256")
    student = document["models"]["student_hf"]["template"]
    if student["enable_thinking_switch"] or student["generation_markers"]:
        raise _lock_error("models.student_hf.template", "the canonical student template has no thinking switch or "
                                                        "generation markers")
    if document["models"]["student_prequantized"].get("default") is not False:
        raise _lock_error("models.student_prequantized.default", "is false (its template differs; parity required)")
    return Lock(document, hashlib.sha256(data).hexdigest())


def verify_lock_sources(lock: Lock, *, root: str | Path = ROOT) -> dict[str, Any]:
    """Re-hash every pinned data and source file; raises ``IdentityMismatch`` at the first differing field."""
    root = Path(root)
    checked = {}
    for section in ("data", "sources"):
        for name, entry in lock.document[section].items():
            if not isinstance(entry, Mapping) or "path" not in entry:
                continue
            path = root / entry["path"]
            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                actual = None
            if actual != entry["file_sha256"]:
                raise IdentityMismatch(f"{section}.{name}.file_sha256", entry["file_sha256"], actual)
            checked[f"{section}.{name}"] = actual
    if lock.document["data"]["plumbline_core_v1"].get("suite_sha256"):
        from plumbline.suite import load_suite

        suite = load_suite(root / lock.document["data"]["plumbline_core_v1"]["path"])
        if suite.sha256 != lock.document["data"]["plumbline_core_v1"]["suite_sha256"]:
            raise IdentityMismatch("data.plumbline_core_v1.suite_sha256",
                                   lock.document["data"]["plumbline_core_v1"]["suite_sha256"], suite.sha256)
    return {"lock_sha256": lock.file_sha256, "files": checked, "passed": True}


def check_identity(expected: Mapping[str, Any], actual: Mapping[str, Any], *, prefix: str) -> None:
    """Raise ``IdentityMismatch`` at the first expected field whose actual value differs (or is missing)."""
    for name, value in expected.items():
        if actual.get(name) != value:
            raise IdentityMismatch(f"{prefix}.{name}", value, actual.get(name))


def verify_template(profile_key: str, text: str, lock: Lock) -> dict[str, Any]:
    """The loaded canonical template must equal its pin exactly (``TemplateMismatch`` at the first differing field)."""
    pinned = lock.source_pin(profile_key)["template"]
    actual = template_identity(text)
    for name in ("sha256", "chars", "enable_thinking_switch", "generation_markers"):
        if actual[name] != pinned[name]:
            raise TemplateMismatch(f"{profile(profile_key).source_lock}.template.{name}", pinned[name], actual[name])
    return {**actual, "matches": True, "source": pinned["source"]}


# GGUF metadata

_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_GGUF_STRING, _GGUF_ARRAY = 8, 9
GGUF_TYPE_NAMES = {0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32", 6: "float32", 7: "bool",
                   8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64"}


class GgufFormatError(ValueError):
    """The bytes are not a well-formed GGUF header within the reader's bounds."""


def read_gguf_metadata(source: str | Path | bytes | BinaryIO, *, max_kv: int = 4096, max_string: int = 1 << 20,
                       max_array: int = 1 << 22) -> dict[str, Any]:
    """The GGUF header's key/value metadata (module docstring); arrays become ``{"array": type, "count": n}``."""
    if isinstance(source, (bytes, bytearray)):
        return _read_gguf(io.BytesIO(source), max_kv, max_string, max_array)
    if isinstance(source, (str, Path)):
        with open(source, "rb") as handle:
            return _read_gguf(handle, max_kv, max_string, max_array)
    return _read_gguf(source, max_kv, max_string, max_array)


def _exact(handle: BinaryIO, size: int) -> bytes:
    data = handle.read(size)
    if len(data) != size:
        raise GgufFormatError("truncated GGUF header")
    return data


def _gguf_string(handle: BinaryIO, max_string: int) -> str:
    (length,) = struct.unpack("<Q", _exact(handle, 8))
    if length > max_string:
        raise GgufFormatError(f"a GGUF string of {length} bytes exceeds the {max_string}-byte bound")
    try:
        return _exact(handle, length).decode("utf-8")
    except UnicodeDecodeError:
        raise GgufFormatError("a GGUF string is not UTF-8") from None


def _gguf_value(handle: BinaryIO, kind: int, max_string: int, max_array: int) -> Any:
    if kind in _GGUF_SCALARS:
        fmt = _GGUF_SCALARS[kind]
        return struct.unpack(fmt, _exact(handle, struct.calcsize(fmt)))[0]
    if kind == _GGUF_STRING:
        return _gguf_string(handle, max_string)
    if kind == _GGUF_ARRAY:
        element, count = struct.unpack("<IQ", _exact(handle, 12))
        if count > max_array:
            raise GgufFormatError(f"a GGUF array of {count} elements exceeds the {max_array}-element bound")
        if element in _GGUF_SCALARS:
            size = struct.calcsize(_GGUF_SCALARS[element]) * count
            _exact(handle, size)
        elif element == _GGUF_STRING:
            for _ in range(count):
                _gguf_string(handle, max_string)
        else:
            raise GgufFormatError(f"unsupported GGUF array element type {element}")
        return {"array": GGUF_TYPE_NAMES[element], "count": count}
    raise GgufFormatError(f"unknown GGUF value type {kind}")


def _read_gguf(handle: BinaryIO, max_kv: int, max_string: int, max_array: int) -> dict[str, Any]:
    if _exact(handle, 4) != b"GGUF":
        raise GgufFormatError("missing GGUF magic")
    (version,) = struct.unpack("<I", _exact(handle, 4))
    if version not in (2, 3):
        raise GgufFormatError(f"unsupported GGUF version {version}")
    tensors, count = struct.unpack("<QQ", _exact(handle, 16))
    if count > max_kv:
        raise GgufFormatError(f"{count} metadata keys exceed the {max_kv}-key bound")
    metadata: dict[str, Any] = {"gguf.version": version, "gguf.tensor_count": tensors}
    for _ in range(count):
        key = _gguf_string(handle, 1024)
        (kind,) = struct.unpack("<I", _exact(handle, 4))
        if key in metadata:
            raise GgufFormatError(f"duplicate GGUF key {key!r}")
        metadata[key] = _gguf_value(handle, kind, max_string, max_array)
    return metadata


def gguf_summary(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The embedded facts Whetstone pins: architecture numbers and the embedded template's identity."""
    architecture = metadata.get("general.architecture")
    prefix = f"{architecture}." if isinstance(architecture, str) else ""
    template = metadata.get("tokenizer.chat_template")
    return {"architecture": architecture, "block_count": metadata.get(prefix + "block_count"),
            "head_count_kv": metadata.get(prefix + "attention.head_count_kv"),
            "key_length": metadata.get(prefix + "attention.key_length"),
            "context_length": metadata.get(prefix + "context_length"),
            "embedding_length": metadata.get(prefix + "embedding_length"),
            "file_type": metadata.get("general.file_type"),
            "embedded_template_sha256": hashlib.sha256(template.encode("utf-8")).hexdigest()
            if isinstance(template, str) else None,
            "vocab": (metadata.get("tokenizer.ggml.tokens") or {}).get("count")
            if isinstance(metadata.get("tokenizer.ggml.tokens"), Mapping) else None}


def check_gguf_metadata(profile_key: str, metadata: Mapping[str, Any], lock: Lock) -> dict[str, Any]:
    """The embedded architecture numbers must equal the pinned config and the lock's recorded GGUF facts."""
    config = lock.source_pin(profile_key)["config"]
    summary = gguf_summary(metadata)
    expected = {"architecture": "qwen3", "block_count": config["num_hidden_layers"],
                "head_count_kv": config["num_key_value_heads"], "key_length": config["head_dim"],
                "embedding_length": config["hidden_size"]}
    recorded = lock.gguf(profile_key).get("embedded")
    if recorded:
        expected.update({name: recorded[name] for name in ("context_length", "embedded_template_sha256", "vocab")
                         if name in recorded})
    for name, value in expected.items():
        if summary.get(name) != value:
            raise IdentityMismatch(f"{profile(profile_key).gguf_lock}.embedded.{name}", value, summary.get(name))
    return {**summary, "matches": True, "template_policy": "canonical Hugging Face template; embedded one is metadata"}


@dataclass(frozen=True)
class ProfileCatalog:
    """The declared profiles and cohorts with their lock-derived identities (one place later parts read)."""

    lock: Lock

    @cached_property
    def identities(self) -> dict[str, ModelIdentity]:
        return {key: self.lock.model_identity(key) for key in PROFILES}

    def describe(self) -> dict[str, Any]:
        out = {}
        for key, declared in PROFILES.items():
            spec = self.lock.model_spec(key)
            out[key] = {"role": declared.role, "profile": declared.name, "model": declared.model_profile.model,
                        "thinking": declared.thinking, "identity_sha256": self.identities[key].sha256,
                        "model_spec": {"name": spec.name, "n_layer": spec.n_layer, "n_kv_head": spec.n_kv_head,
                                       "head_dim": spec.head_dim, "weights_mib": spec.weights_mib},
                        "max_positions": self.lock.max_positions(key),
                        "cohorts": [item.cohort_id for item in cohorts_for(key)]}
        return out


__all__ = [
    "COHORTS",
    "Cohort",
    "GgufFormatError",
    "HYBRID_4B_PROFILE",
    "LOCK_PATH",
    "Lock",
    "LockError",
    "M0_COHORTS",
    "M0_PROFILE_ORDER",
    "NonThinkingRenderer",
    "PROFILES",
    "ProfileCatalog",
    "SEED_RULE",
    "STUDENT_PROFILE",
    "TEACHER_PROFILE",
    "ThinkingUnsupported",
    "WhetstoneProfile",
    "check_gguf_metadata",
    "check_identity",
    "cohort",
    "cohorts_for",
    "gguf_summary",
    "load_lock",
    "profile",
    "read_gguf_metadata",
    "renderer_for",
    "template_identity",
    "verify_lock_sources",
    "verify_template",
]
