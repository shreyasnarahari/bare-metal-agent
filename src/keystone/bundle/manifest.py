from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import unicodedata
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..types import KeystoneError, SHA256
from .copy import sha256_file

BUNDLE_MANIFEST_VERSION = 1
MANIFEST_NAME = "MANIFEST.json"
MANIFEST_SIGNATURE_NAME = "MANIFEST.json.sig"
MODEL_SIGNATURE_NAME = "model.sig"
ROLES = frozenset(
    {
        "model",
        "tokenizer",
        "template",
        "grammar",
        "schema",
        "prompt",
        "embedding",
        "index_input",
        "eval_suite",
        "oracle",
        "image",
        "sbom",
        "scan",
        "source",
        "wheel",
        "config",
        "provenance",
        "model_signature",
        "tool_lock",
        "waiver",
    }
)
SEMVER = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-[0-9A-Za-z.-]+)?")
TOP_LEVEL = frozenset(
    {"manifest_version", "release", "identities", "images", "artifacts", "provenance", "files"}
)


class ManifestError(KeystoneError):
    pass


def canonical_json(value: Mapping[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def safe_relative_path(value: Any, *, pointer: str = "path") -> str:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 1024:
        raise ManifestError("path must be a non-empty UTF-8 name of at most 1024 bytes", pointer=pointer)
    if "\x00" in value or "\\" in value or value.startswith(("/", "~")) or re.match(r"^[A-Za-z]:", value):
        raise ManifestError("path must be an unambiguous relative POSIX name", pointer=pointer)
    if value != unicodedata.normalize("NFC", value):
        raise ManifestError("path must be Unicode NFC normalized", pointer=pointer)
    path = PurePosixPath(value)
    if str(path) != value or any(part in ("", ".", "..") for part in path.parts):
        raise ManifestError("path contains traversal or non-canonical components", pointer=pointer)
    return value


@dataclass(frozen=True)
class FileRecord:
    path: str
    size: int
    sha256: str
    role: str

    def __post_init__(self) -> None:
        safe_relative_path(self.path, pointer="path")
        if type(self.size) is not int or self.size < 0:
            raise ManifestError("file size must be a non-negative integer", pointer=self.path)
        if not SHA256.fullmatch(str(self.sha256)):
            raise ManifestError("file sha256 must be lowercase SHA-256", pointer=self.path)
        if self.role not in ROLES:
            raise ManifestError("file has an unknown role", pointer=self.path)

    def as_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256, "role": self.role}

    @classmethod
    def from_dict(cls, value: Any) -> FileRecord:
        if not isinstance(value, Mapping) or set(value) != {"path", "size", "sha256", "role"}:
            raise ManifestError("a file row has exactly path, size, sha256 and role", pointer="files")
        return cls(**dict(value))


def _walk_regular_files(root: Path) -> list[tuple[str, Path, os.stat_result]]:
    found: list[tuple[str, Path, os.stat_result]] = []

    def visit(directory: Path, prefix: str = "") -> None:
        with os.scandir(directory) as entries:
            ordered = sorted(entries, key=lambda entry: entry.name.encode("utf-8"))
        for entry in ordered:
            relative = safe_relative_path(f"{prefix}{entry.name}")
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise ManifestError("symlinks are forbidden in a bundle", pointer=relative)
            if stat.S_ISDIR(info.st_mode):
                visit(Path(entry.path), f"{relative}/")
            elif stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    raise ManifestError("hardlinked payload files are forbidden", pointer=relative)
                found.append((relative, Path(entry.path), info))
            else:
                raise ManifestError("only regular files and directories are allowed", pointer=relative)

    root_info = root.stat(follow_symlinks=False) if root.exists() else None
    if root_info is None or not stat.S_ISDIR(root_info.st_mode):
        raise ManifestError("bundle root must be a real directory", pointer=str(root))
    visit(root)
    return found


def inventory(root: str | Path, roles: Mapping[str, str]) -> list[FileRecord]:
    root_path = Path(root)
    normalized_roles = {safe_relative_path(path): role for path, role in roles.items()}
    if MANIFEST_NAME in normalized_roles or MANIFEST_SIGNATURE_NAME in normalized_roles:
        raise ManifestError("the outer manifest and its signature are not payload", pointer="roles")
    records: list[FileRecord] = []
    seen: set[str] = set()
    for relative, path, info in _walk_regular_files(root_path):
        if relative in (MANIFEST_NAME, MANIFEST_SIGNATURE_NAME):
            continue
        folded = relative.casefold()
        if folded in seen:
            raise ManifestError("duplicate normalized payload name", pointer=relative)
        seen.add(folded)
        if relative not in normalized_roles:
            raise ManifestError("payload has no declared role", pointer=relative)
        records.append(FileRecord(relative, info.st_size, sha256_file(path), normalized_roles[relative]))
    missing = sorted(set(normalized_roles) - {record.path for record in records})
    if missing:
        raise ManifestError("a declared payload file is missing", pointer=missing[0])
    records.sort(key=lambda record: record.path.encode("utf-8"))
    return records


def create_manifest(
    root: str | Path,
    *,
    release: Mapping[str, Any],
    identities: Mapping[str, str],
    images: list[Mapping[str, Any]],
    artifacts: list[Mapping[str, Any]],
    provenance: list[Mapping[str, Any]],
    roles: Mapping[str, str],
) -> dict[str, Any]:
    document = {
        "manifest_version": BUNDLE_MANIFEST_VERSION,
        "release": dict(release),
        "identities": dict(identities),
        "images": [dict(image) for image in images],
        "artifacts": [dict(artifact) for artifact in artifacts],
        "provenance": [dict(item) for item in provenance],
        "files": [record.as_dict() for record in inventory(root, roles)],
    }
    validate_manifest(document)
    return document


def validate_manifest(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != TOP_LEVEL:
        raise ManifestError("manifest has an unknown or missing top-level field", pointer="")
    if value["manifest_version"] != BUNDLE_MANIFEST_VERSION:
        raise ManifestError("unsupported bundle manifest version", pointer="/manifest_version")
    release = value["release"]
    if not isinstance(release, dict) or set(release) != {"version", "status", "created_by"}:
        raise ManifestError("release has exactly version, status and created_by", pointer="/release")
    if not isinstance(release["version"], str) or not SEMVER.fullmatch(release["version"]):
        raise ManifestError("release version must be SemVer", pointer="/release/version")
    if release["status"] not in ("prerelease", "release"):
        raise ManifestError("release status must be prerelease or release", pointer="/release/status")
    if not isinstance(release["created_by"], str) or not re.fullmatch(r"[A-Za-z0-9_.@:-]{1,128}", release["created_by"]):
        raise ManifestError("created_by must be a bounded non-secret identity", pointer="/release/created_by")
    identities = value["identities"]
    if not isinstance(identities, dict) or set(identities) != {"code", "config", "target", "suite"}:
        raise ManifestError("identities must contain code, config, target and suite", pointer="/identities")
    for name, digest in identities.items():
        if not isinstance(digest, str) or not SHA256.fullmatch(digest):
            raise ManifestError("identity must be a SHA-256 digest", pointer=f"/identities/{name}")
    for field in ("images", "artifacts", "provenance", "files"):
        if not isinstance(value[field], list):
            raise ManifestError("manifest field must be an array", pointer=f"/{field}")
    records = [FileRecord.from_dict(row) for row in value["files"]]
    paths = [record.path for record in records]
    if paths != sorted(paths, key=lambda path: path.encode("utf-8")):
        raise ManifestError("files must be ordered by UTF-8 path", pointer="/files")
    if len({path.casefold() for path in paths}) != len(paths):
        raise ManifestError("duplicate normalized payload name", pointer="/files")
    if MANIFEST_NAME in paths or MANIFEST_SIGNATURE_NAME in paths:
        raise ManifestError("manifest self-reference is forbidden", pointer="/files")
    by_path = {record.path: record for record in records}
    for index, image in enumerate(value["images"]):
        pointer = f"/images/{index}"
        if not isinstance(image, dict) or set(image) != {"reference", "digest", "platform", "path", "sbom", "scan"}:
            raise ManifestError("an image has exactly reference, digest, platform, path, sbom and scan", pointer=pointer)
        if not isinstance(image["digest"], str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image["digest"]):
            raise ManifestError("image digest must be pinned", pointer=f"{pointer}/digest")
        if not isinstance(image["reference"], str) or "@sha256:" not in image["reference"] or not image["reference"].endswith(image["digest"]):
            raise ManifestError("image reference must include its exact digest", pointer=f"{pointer}/reference")
        if not isinstance(image["platform"], str) or not re.fullmatch(r"[a-z0-9]+/[a-z0-9]+", image["platform"]):
            raise ManifestError("image platform must be explicit", pointer=f"{pointer}/platform")
        path = safe_relative_path(image["path"], pointer=f"{pointer}/path")
        if path not in by_path or by_path[path].role != "image":
            raise ManifestError("image path must name an inventoried image", pointer=f"{pointer}/path")
        for evidence_field, role in (("sbom", "sbom"), ("scan", "scan")):
            evidence_path = safe_relative_path(image[evidence_field], pointer=f"{pointer}/{evidence_field}")
            if evidence_path not in by_path or by_path[evidence_path].role != role:
                raise ManifestError("image evidence must name an inventoried file of the required role", pointer=f"{pointer}/{evidence_field}")
    for index, artifact in enumerate(value["artifacts"]):
        pointer = f"/artifacts/{index}"
        if not isinstance(artifact, dict) or set(artifact) != {"kind", "path", "sha256", "identity"}:
            raise ManifestError("an artifact has exactly kind, path, sha256 and identity", pointer=pointer)
        path = safe_relative_path(artifact["path"], pointer=f"{pointer}/path")
        if path not in by_path or by_path[path].role not in ("model", "tokenizer", "template", "embedding", "wheel"):
            raise ManifestError("artifact path must name an inventoried served artifact", pointer=f"{pointer}/path")
        if artifact["sha256"] != by_path[path].sha256 or not isinstance(artifact["identity"], dict):
            raise ManifestError("artifact identity or digest is inconsistent", pointer=pointer)
    for index, item in enumerate(value["provenance"]):
        if not isinstance(item, dict) or item.get("version") != 1:
            raise ManifestError("provenance must be a version 1 record", pointer=f"/provenance/{index}")
        from .provenance import Provenance, ProvenanceError

        try:
            Provenance.from_dict(item)
        except ProvenanceError as exc:
            raise ManifestError("invalid artifact provenance", pointer=f"/provenance/{index}") from exc
    return value


def load_manifest(path: str | Path) -> dict[str, Any]:
    manifest_path = Path(path)
    info = manifest_path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > 16 * 1024 * 1024:
        raise ManifestError("MANIFEST.json must be one bounded regular file", pointer=MANIFEST_NAME)
    try:
        value = strict_json_loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJSONError) as exc:
        raise ManifestError("MANIFEST.json is not strict UTF-8 JSON", pointer=MANIFEST_NAME) from exc
    return validate_manifest(value)


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    validate_manifest(dict(manifest))
    return hashlib.sha256(canonical_json(manifest)).hexdigest()


def write_manifest(root: str | Path, manifest: Mapping[str, Any]) -> Path:
    validate_manifest(dict(manifest))
    path = Path(root) / MANIFEST_NAME
    temporary = path.with_name(f".{MANIFEST_NAME}.tmp")
    try:
        with temporary.open("xb") as output:
            output.write(canonical_json(manifest))
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


__all__ = [
    "BUNDLE_MANIFEST_VERSION",
    "FileRecord",
    "MANIFEST_NAME",
    "MANIFEST_SIGNATURE_NAME",
    "MODEL_SIGNATURE_NAME",
    "ManifestError",
    "ROLES",
    "canonical_json",
    "create_manifest",
    "inventory",
    "load_manifest",
    "manifest_sha256",
    "safe_relative_path",
    "validate_manifest",
    "write_manifest",
]
