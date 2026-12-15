"""Strict versioned configuration: one base document, one explicit profile overlay, a closed schema and ``config_hash``.

**Documents.** ``configs/keystone/keystone.yaml``, the profile overlays under ``configs/keystone/profiles/`` and the
closed Draft 2020-12 schema use the repository's JSON-subset YAML convention: every document is read with
``toolsmith.json_utils.strict_json_loads``. A byte-order mark, anchors, tags, block YAML, duplicate keys and
non-finite numbers are refused before anything else runs. No YAML package is imported.

**Overlays.** A profile is ``{"schema_version", "profile", "status", "purpose", "set"}`` where ``set`` maps JSON
Pointers to values. Only pointers the base declares in ``overlay_paths`` may be set; anything else fails with that
pointer. Call-site ``overrides`` (the notebook's shape and affinity) go through the same check. ``runpod`` is an
explicitly unsupported profile (stretch work that was not requested); an unknown name is refused.

**Checks.** After merging: the closed schema (unknown fields are errors, reported by JSON Pointer without echoing
values), the secret rules (a secret-like key must be a ``*_file`` reference with a logical alias; inline tokens,
keys, passwords, secret-looking values and environment references are refused), the layer rules (a disabled layer
with a configured section, or an enabled layer whose section or input file is missing, fails at that pointer) and
the existence of every declared relative input.

**Identity.** ``config_hash`` is the canonical JSON hash of the semantic configuration: relative paths stay relative
to the declared project root, while machine-specific absolute storage roots, secret file locations and free-resource
samples are excluded. Secret contents are never read here. ``KeystoneConfig.redacted()`` is what ``keystone config
lint`` prints. ``SecretResolver`` reads ``*_file`` references server-side on demand and refuses to serialize.
"""

from __future__ import annotations

import copy
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from jsonschema import Draft202012Validator

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import ConfigError

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs" / "keystone"
BASE_CONFIG = CONFIG_DIR / "keystone.yaml"
SCHEMA_PATH = CONFIG_DIR / "schema.json"
PROFILES_DIR = CONFIG_DIR / "profiles"
CONFIG_SCHEMA_VERSION = 1
SUPPORTED_PROFILES = ("laptop-cpu", "colab-dev", "onprem-gpu")
UNSUPPORTED_PROFILES = {"runpod": "explicitly unsupported stretch work (not requested for part 1)"}
PROFILE_FIELDS = ("schema_version", "profile", "status", "purpose", "set")
# Machine-specific paths excluded from config_hash (their values never change task semantics).
MACHINE_POINTERS = ("/storage/local_root", "/storage/drive_root")
EXCLUDED = "excluded:machine_specific"
# Relative inputs that must exist before composition (pointer -> "file" or "dir").
INPUT_POINTERS = {
    "/lab/snapshots": "dir", "/lab/runbooks": "dir", "/evaluation/suite": "file", "/evaluation/targets": "file",
    "/evaluation/lock": "file",
}
LAYER_SECTIONS = {"waypoint": "/waypoint"}
MAX_DOCUMENT_BYTES = 1024 * 1024

# A key that names a credential (``hf_token``, ``api_key``, ``client_secret``...), not ``secrets`` or ``max_tokens``.
_SECRET_KEY = re.compile(
    r"(?i)(^|[_-])(token|passw(or)?d|secret|api[_-]?key|apikey|private[_-]?key|credentials?|bearer|cookie|auth)$"
)
# Credential shapes, anchored so that ordinary words ("disk-capacity") never match.
_SECRET_VALUES = (
    re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])sk-(proj-)?[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}"),
    re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}"),
)
_ENV_REFERENCE = re.compile(r"(\$\{[^}]*\}|^\$[A-Za-z_]|^env:)", re.IGNORECASE)


# Documents


def read_document(path: str | Path, *, where: str = "") -> Any:
    """Read one JSON-subset YAML document strictly (no BOM, no duplicates, no non-finite numbers)."""
    path = Path(path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read {path.name} ({type(exc).__name__})", pointer=where or "", code="unreadable") from None
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ConfigError(f"{path.name} is larger than {MAX_DOCUMENT_BYTES} bytes", pointer=where or "", code="too_large")
    if data.startswith(b"\xef\xbb\xbf"):
        raise ConfigError(f"{path.name} starts with a byte-order mark", pointer=where or "", code="byte_order_mark")
    try:
        return strict_json_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, StrictJSONError) as exc:
        detail = "duplicate key" if "Duplicate" in str(exc) else "not strict JSON-subset YAML"
        raise ConfigError(f"{path.name} is {detail}", pointer=where or "", code="not_strict_json_subset_yaml") from None


def escape(part: Any) -> str:
    return str(part).replace("~", "~0").replace("/", "~1")


def pointer_of(parts: Sequence[Any]) -> str:
    return "".join("/" + escape(part) for part in parts)


def split_pointer(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise ConfigError("a JSON Pointer starts with /", pointer=pointer, code="bad_pointer")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def get_pointer(document: Any, pointer: str) -> Any:
    value = document
    for part in split_pointer(pointer):
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        elif isinstance(value, (list, tuple)) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise KeyError(pointer)
    return value


def set_pointer(document: dict[str, Any], pointer: str, value: Any) -> None:
    parts = split_pointer(pointer)
    if not parts:
        raise ConfigError("the root cannot be overlaid", pointer=pointer, code="bad_pointer")
    parent: Any = document
    for part in parts[:-1]:
        if not isinstance(parent, dict) or part not in parent:
            raise ConfigError("an overlay can only replace an existing field", pointer=pointer, code="missing_overlay_target")
        parent = parent[part]
    if not isinstance(parent, dict) or parts[-1] not in parent:
        raise ConfigError("an overlay can only replace an existing field", pointer=pointer, code="missing_overlay_target")
    parent[parts[-1]] = copy.deepcopy(value)


# Schema and rules


def load_schema(path: str | Path = SCHEMA_PATH) -> dict[str, Any]:
    schema = read_document(path)
    Draft202012Validator.check_schema(schema)
    return schema


def validate_schema(document: Any, schema: Mapping[str, Any] | None = None) -> None:
    """Raise ``ConfigError`` at the first schema problem's JSON Pointer (value-free message)."""
    validator = Draft202012Validator(dict(schema or load_schema()))
    errors = sorted(validator.iter_errors(document), key=lambda error: (list(map(str, error.absolute_path)), error.validator))
    if not errors:
        return
    error = errors[0]
    parts = list(error.absolute_path)
    if error.validator == "additionalProperties" and isinstance(error.instance, Mapping):
        allowed = set(error.schema.get("properties", {})) if isinstance(error.schema, Mapping) else set()
        unknown = sorted(key for key in error.instance if key not in allowed)
        if unknown:
            raise ConfigError("unknown field", pointer=pointer_of([*parts, unknown[0]]), code="unknown_field")
    if error.validator == "required" and isinstance(error.instance, Mapping):
        required = error.schema.get("required", []) if isinstance(error.schema, Mapping) else []
        missing = [name for name in required if name not in error.instance]
        if missing:
            raise ConfigError("required field is missing", pointer=pointer_of([*parts, missing[0]]), code="missing_field")
    raise ConfigError(f"fails the schema rule {error.validator!r}", pointer=pointer_of(parts), code="schema")


def scan_secrets(value: Any, parts: Sequence[Any] = ()) -> None:
    """Refuse inline secrets, secret-looking values and environment references anywhere in a document."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            here = [*parts, key]
            if _SECRET_KEY.search(str(key)) and not str(key).endswith("_file"):
                raise ConfigError("a secret must be a *_file reference with a logical alias, never inline",
                                  pointer=pointer_of(here), code="inline_secret")
            scan_secrets(item, here)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            scan_secrets(item, [*parts, index])
    elif isinstance(value, str):
        if any(pattern.search(value) for pattern in _SECRET_VALUES):
            raise ConfigError("a value looks like a credential; reference a *_file instead",
                              pointer=pointer_of(parts), code="secret_like_value")
        if _ENV_REFERENCE.search(value):
            raise ConfigError("environment references are refused in configuration", pointer=pointer_of(parts),
                              code="environment_reference")


def check_layers(document: Mapping[str, Any]) -> None:
    """A disabled layer with a configured section, or an enabled layer without its inputs, fails at its pointer."""
    layers = document["layers"]
    for layer, pointer in LAYER_SECTIONS.items():
        present = pointer[1:] in document
        if layers[layer] and not present:
            raise ConfigError(f"the {layer} layer is enabled but has no section", pointer=pointer, code="missing_input")
        if not layers[layer] and present:
            raise ConfigError(f"the {layer} layer is disabled but configured", pointer=pointer, code="disabled_but_configured")
    if not layers["telltale"]:
        for name in ("guards", "tracing"):
            if document[name]["enabled"]:
                raise ConfigError("guards and tracing need the telltale layer", pointer=f"/{name}/enabled",
                                  code="disabled_but_configured")
    if document["guards"]["enabled"]:
        raise ConfigError("guards are composed through Telltale's default-off gateway; part 1 has no guard profile",
                          pointer="/guards/enabled", code="unsupported")
    aliases = [item["alias"] for item in document["secrets"]]
    if len(set(aliases)) != len(aliases):
        raise ConfigError("a secret alias appears twice", pointer="/secrets", code="duplicate_alias")
    stages = document["pipeline"]["stages"]
    tools = set(document["registry"]["tools"])
    for index, stage in enumerate(stages):
        extra = sorted(set(stage["tools"]) - tools)
        if extra:
            raise ConfigError("a stage names a tool outside the registry", pointer=f"/pipeline/stages/{index}/tools",
                              code="unknown_tool")
    if document["context"]["shape"] == "wide" and document["context"]["per_slot_context"] != 16384:
        raise ConfigError("the wide shape is 16K per slot", pointer="/context/per_slot_context", code="shape_context")
    if document["context"]["shape"] == "tall" and document["context"]["per_slot_context"] != 32768:
        raise ConfigError("the tall shape is 32K per slot", pointer="/context/per_slot_context", code="shape_context")
    runtime = document["runtime"]
    if runtime["capacity"] == "declared" and (runtime["slots"] is None or runtime["episode_workers"] is None):
        raise ConfigError("declared capacity needs slots and episode workers", pointer="/runtime/slots",
                          code="missing_input")
    if runtime["capacity"] == "detect" and runtime["slots"] is not None:
        raise ConfigError("detected capacity derives slots from the probe", pointer="/runtime/slots",
                          code="disabled_but_configured")


def check_inputs(document: Mapping[str, Any], root: Path) -> None:
    for pointer, kind in INPUT_POINTERS.items():
        relative = get_pointer(document, pointer)
        path = root / relative
        exists = path.is_dir() if kind == "dir" else path.is_file()
        if not exists:
            raise ConfigError(f"the declared {kind} does not exist", pointer=pointer, code="missing_input")


def apply_overlay(document: dict[str, Any], assignments: Mapping[str, Any], declared: Sequence[str], *, where: str) -> None:
    for pointer, value in assignments.items():
        if pointer not in declared:
            raise ConfigError("this path is not a declared overlay path", pointer=pointer, code=f"undeclared_{where}_path")
        set_pointer(document, pointer, value)


def load_profile(name: str, profiles_dir: str | Path = PROFILES_DIR) -> dict[str, Any]:
    if name in UNSUPPORTED_PROFILES:
        raise ConfigError(UNSUPPORTED_PROFILES[name], pointer="/profile", code="unsupported_profile")
    if name not in SUPPORTED_PROFILES:
        raise ConfigError("unknown profile", pointer="/profile", code="unknown_profile")
    profile = read_document(Path(profiles_dir) / f"{name}.yaml", where="/profile")
    if not isinstance(profile, dict) or set(profile) != set(PROFILE_FIELDS):
        raise ConfigError("a profile has exactly schema_version, profile, status, purpose and set", pointer="",
                          code="bad_profile")
    if profile["schema_version"] != CONFIG_SCHEMA_VERSION or profile["profile"] != name or profile["status"] != "supported":
        raise ConfigError("the profile header does not match", pointer="/profile", code="bad_profile")
    if not isinstance(profile["set"], dict) or profile["set"].get("/profile") != name:
        raise ConfigError("a profile must set /profile to its own name", pointer="/profile", code="bad_profile")
    return profile


# The configuration


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


def semantic_document(document: Mapping[str, Any]) -> dict[str, Any]:
    """The hashed view: machine paths and secret file locations excluded; secret aliases kept."""
    value = _thaw(document) if not isinstance(document, dict) else copy.deepcopy(document)
    for pointer in MACHINE_POINTERS:
        set_pointer(value, pointer, EXCLUDED)
    value["secrets"] = [{"alias": item["alias"], "value_file": EXCLUDED} for item in value["secrets"]]
    return value


@dataclass(frozen=True)
class KeystoneConfig:
    """An immutable, validated configuration with its ``config_hash`` (module docstring)."""

    document: Mapping[str, Any]
    profile: str
    config_hash: str
    project_root: Path
    base_sha256: str
    profile_sha256: str
    overrides: Mapping[str, Any] = field(default_factory=dict)

    def get(self, pointer: str) -> Any:
        return _thaw(get_pointer(self.document, pointer))

    def data(self) -> dict[str, Any]:
        """A mutable deep copy of the merged document."""
        return _thaw(self.document)

    def path(self, pointer: str) -> Path:
        """A declared relative input resolved against the project root (never hashed in absolute form)."""
        relative = get_pointer(self.document, pointer)
        if not isinstance(relative, str):
            raise ConfigError("not a path field", pointer=pointer, code="bad_pointer")
        return (self.project_root / relative).resolve()

    def machine_path(self, pointer: str) -> Path | None:
        if pointer not in MACHINE_POINTERS:
            raise ConfigError("not a machine path field", pointer=pointer, code="bad_pointer")
        value = get_pointer(self.document, pointer)
        return None if value is None else Path(value)

    def semantic(self) -> dict[str, Any]:
        return semantic_document(self.document)

    def stage_tools(self) -> dict[str, tuple[str, ...]]:
        return {stage["name"]: tuple(stage["tools"]) for stage in self.document["pipeline"]["stages"]}

    def redacted(self) -> dict[str, Any]:
        """What ``keystone config lint`` prints: identity, never secret values or file locations."""
        document = self.document
        return {
            "status": "ok", "profile": self.profile, "config_sha256": self.config_hash,
            "schema_version": document["schema_version"], "use_case": document["use_case"],
            "layers": _thaw(document["layers"]),
            "pipeline": [{"name": stage["name"], "switchboard_role": stage["switchboard_role"]}
                         for stage in document["pipeline"]["stages"]],
            "model": {"alias": document["model"]["alias"], "gguf": document["model"]["gguf"]["file"],
                      "gguf_sha256": document["model"]["gguf"]["sha256"], "engine": document["model"]["engine"]["build"],
                      "adapter": document["model"]["adapter"]["status"]},
            "context": _thaw(document["context"]), "affinity": document["runtime"]["affinity"],
            "capacity": document["runtime"]["capacity"],
            "secrets": [{"alias": item["alias"], "value_file": "<redacted>"} for item in document["secrets"]],
            "machine_paths": "excluded_from_config_hash", "overrides": sorted(self.overrides),
        }


def load_config(base: str | Path = BASE_CONFIG, profile: str = "colab-dev", *, overrides: Mapping[str, Any] | None = None,
                project_root: str | Path | None = None, schema: Mapping[str, Any] | None = None,
                profiles_dir: str | Path | None = None, check_files: bool = True) -> KeystoneConfig:
    """Merge the base document with one explicit profile (and declared overrides), check it, and hash it."""
    base_path = Path(base)
    document = read_document(base_path)
    if not isinstance(document, dict):
        raise ConfigError("the base document is an object", pointer="", code="schema")
    declared = document.get("overlay_paths")
    if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
        raise ConfigError("the base must declare overlay_paths", pointer="/overlay_paths", code="schema")
    scan_secrets(document)
    profile_document = load_profile(profile, profiles_dir or base_path.parent / "profiles")
    scan_secrets({key: value for key, value in profile_document.items() if key != "set"})
    for pointer, value in profile_document["set"].items():
        scan_secrets(value, split_pointer(pointer))
    merged = copy.deepcopy(document)
    apply_overlay(merged, profile_document["set"], declared, where="overlay")
    extra = dict(overrides or {})
    for pointer, value in extra.items():
        scan_secrets(value, split_pointer(pointer))
    apply_overlay(merged, extra, declared, where="override")
    validate_schema(merged, schema)
    scan_secrets(merged)
    check_layers(merged)
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    root = (root / merged["project_root"]).resolve()
    if check_files:
        check_inputs(merged, root)
    digest = canonical_hash(semantic_document(merged))
    return KeystoneConfig(
        document=_freeze(merged), profile=profile, config_hash=digest, project_root=root,
        base_sha256=canonical_hash(document), profile_sha256=canonical_hash(profile_document),
        overrides=MappingProxyType(dict(extra)),
    )


def lint(base: str | Path = BASE_CONFIG, profile: str = "colab-dev", **options: Any) -> dict[str, Any]:
    """Load and check; return the redacted identity, or a structured, value-free refusal."""
    try:
        return load_config(base, profile, **options).redacted()
    except ConfigError as exc:
        return {"status": "invalid", "profile": profile, "code": exc.code, "pointer": exc.pointer, "message": exc.detail}


# Secrets


class SecretResolver:
    """Server-side resolution of ``*_file`` secret references by logical alias. Never serializes a value.

    A file must be a regular file that is not group- or world-readable. Values are read on each call and never
    cached on the object, never included in ``repr``, ``as_dict`` or pickles.
    """

    def __init__(self, references: Mapping[str, str | Path], *, require_private: bool = True) -> None:
        self._references = {alias: Path(path) for alias, path in references.items()}
        self._require_private = require_private

    @classmethod
    def from_config(cls, config: KeystoneConfig, *, require_private: bool = True) -> SecretResolver:
        return cls({item["alias"]: item["value_file"] for item in config.get("/secrets")}, require_private=require_private)

    @property
    def aliases(self) -> tuple[str, ...]:
        return tuple(sorted(self._references))

    def resolve(self, alias: str) -> str:
        if alias not in self._references:
            raise ConfigError("no secret is declared under this alias", pointer="/secrets", code="unknown_secret_alias")
        path = self._references[alias]
        try:
            info = path.stat()
        except OSError:
            raise ConfigError("the secret file is missing", pointer="/secrets", code="missing_secret_file") from None
        if not stat.S_ISREG(info.st_mode):
            raise ConfigError("the secret reference is not a regular file", pointer="/secrets", code="bad_secret_file")
        if self._require_private and os.name == "posix" and info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
            raise ConfigError("the secret file is readable by others", pointer="/secrets", code="secret_file_permissions")
        value = path.read_text(encoding="utf-8").strip()
        if not value:
            raise ConfigError("the secret file is empty", pointer="/secrets", code="empty_secret_file")
        return value

    def as_dict(self) -> dict[str, Any]:
        return {"aliases": list(self.aliases), "values": "never_serialized"}

    def __repr__(self) -> str:
        return f"SecretResolver(aliases={list(self.aliases)!r})"

    def __reduce__(self) -> Any:
        raise TypeError("a SecretResolver is never pickled or copied across processes")


def dumps_redacted(config: KeystoneConfig) -> str:
    return json.dumps(config.redacted(), indent=2, sort_keys=True)


__all__ = [
    "BASE_CONFIG",
    "CONFIG_DIR",
    "CONFIG_SCHEMA_VERSION",
    "EXCLUDED",
    "KeystoneConfig",
    "MACHINE_POINTERS",
    "PROFILES_DIR",
    "PROJECT_ROOT",
    "SCHEMA_PATH",
    "SUPPORTED_PROFILES",
    "SecretResolver",
    "UNSUPPORTED_PROFILES",
    "apply_overlay",
    "check_layers",
    "dumps_redacted",
    "get_pointer",
    "lint",
    "load_config",
    "load_profile",
    "load_schema",
    "pointer_of",
    "read_document",
    "scan_secrets",
    "semantic_document",
    "set_pointer",
    "validate_schema",
]


# Targets and the additive lock

TARGET_STATUSES = ("targets_only", "tuning_target_only", "not_run:slo_not_approved",
                   "not_run:missing_day9_frozen_configuration")
TARGET_FIELDS = ("schema_version", "targets_id", "status", "registered_utc", "source", "note", "suite", "targets",
                 "missing_inputs")
OUTCOME_WORDS = ("result", "observed", "measured", "achieved", "actual")


def load_targets(path: str | Path) -> tuple[dict[str, Any], str]:
    """The pre-registered targets document and its hash. Refuses anything that looks like an outcome field."""
    document = read_document(path)
    if not isinstance(document, dict) or set(document) != set(TARGET_FIELDS):
        raise ConfigError("the targets document has exactly the declared fields", pointer="", code="targets_format")
    if document["status"] != "targets_only":
        raise ConfigError("targets are pre-registered as targets_only", pointer="/status", code="targets_format")
    for name, target in document["targets"].items():
        if target.get("status") not in TARGET_STATUSES:
            raise ConfigError("every target has a targets-only status", pointer=f"/targets/{name}/status",
                              code="targets_format")
        for key in target:
            if any(word in key for word in OUTCOME_WORDS):
                raise ConfigError("a targets file never holds outcomes", pointer=f"/targets/{name}/{key}",
                                  code="outcome_in_targets")
    if any(not str(value).startswith("not_run") for value in document["missing_inputs"].values()):
        raise ConfigError("missing inputs stay not_run, never inferred", pointer="/missing_inputs", code="targets_format")
    return document, canonical_hash(document)


def verify_lock(path: str | Path, *, root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    """Check every referenced lock's file hash and every pinned JSON pointer (``unsupported:identity_mismatch``)."""
    import hashlib

    lock = read_document(path)
    if not isinstance(lock, dict) or lock.get("version") != 1 or "references" not in lock:
        raise ConfigError("the Keystone lock has version 1 and references", pointer="", code="lock_format")
    checked = {}
    for name, reference in lock["references"].items():
        data = (Path(root) / reference["path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != reference["file_sha256"]:
            raise ConfigError("a referenced lock changed", pointer=f"/references/{name}/file_sha256",
                              code="unsupported:identity_mismatch")
        document = strict_json_loads(data.decode("utf-8"))
        for pointer, value in reference["pins"].items():
            try:
                found = get_pointer(document, pointer)
            except KeyError:
                found = None
            if found != value:
                raise ConfigError("a referenced pin changed", pointer=f"/references/{name}/pins{pointer}",
                                  code="unsupported:identity_mismatch")
        checked[name] = {"file_sha256": reference["file_sha256"], "pins": len(reference["pins"])}
    return {"lock_sha256": canonical_hash(lock), "references": checked}
