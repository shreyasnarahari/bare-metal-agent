from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any, Callable, Protocol

from ..types import KeystoneError
from .copy import sha256_file
from .manifest import (
    MANIFEST_NAME,
    MANIFEST_SIGNATURE_NAME,
    MODEL_SIGNATURE_NAME,
    canonical_json,
    load_manifest,
    manifest_sha256,
    safe_relative_path,
)
from .signing import public_key_identity


class ModelVerifier(Protocol):
    def verify(self, model_path: str | Path, public_key_file: str | Path, signature: str | Path) -> None: ...


class ManifestVerifier(Protocol):
    def verify(self, payload: str | Path, public_key_file: str | Path, bundle: str | Path) -> None: ...


class VerificationError(KeystoneError):
    pass


def _regular_file(path: Path) -> None:
    info = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise VerificationError("signature must be a regular single-link file", pointer=path.name)


def _tree(root: Path) -> dict[str, os.stat_result]:
    found: dict[str, os.stat_result] = {}

    def visit(directory: Path, prefix: str = "") -> None:
        with os.scandir(directory) as entries:
            children = list(entries)
        for entry in children:
            relative = safe_relative_path(prefix + entry.name)
            info = entry.stat(follow_symlinks=False)
            if stat.S_ISLNK(info.st_mode):
                raise VerificationError("symlink in bundle", pointer=relative)
            if stat.S_ISDIR(info.st_mode):
                visit(Path(entry.path), relative + "/")
            elif stat.S_ISREG(info.st_mode):
                if info.st_nlink != 1:
                    raise VerificationError("hardlinked file in bundle", pointer=relative)
                found[relative] = info
            else:
                raise VerificationError("non-regular file in bundle", pointer=relative)

    visit(root)
    return found


class BundleVerifier:
    def __init__(
        self,
        root: str | Path,
        *,
        model_verifier: ModelVerifier,
        manifest_verifier: ManifestVerifier,
        model_public_key_file: str | Path,
        manifest_public_key_file: str | Path,
        expected_model_key_id: str,
        expected_manifest_key_id: str,
        model_path: str = "model",
        expected_bundle_sha256: str | None = None,
        image_digest_reader: Callable[[Path, str, str], str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.model_verifier = model_verifier
        self.manifest_verifier = manifest_verifier
        self.model_public_key_file = Path(model_public_key_file)
        self.manifest_public_key_file = Path(manifest_public_key_file)
        self.expected_model_key_id = expected_model_key_id
        self.expected_manifest_key_id = expected_manifest_key_id
        self.model_path = safe_relative_path(model_path)
        self.expected_bundle_sha256 = expected_bundle_sha256
        self.image_digest_reader = image_digest_reader

    def verify(self) -> dict[str, Any]:
        checks: list[dict[str, Any]] = []
        release: dict[str, Any] = {}
        bundle_sha256: str | None = None

        def fail(check: str, path: str, reason: str) -> dict[str, Any]:
            failure = {"check": check, "path": path, "reason": reason}
            checks.append({"name": check, "status": "failed", "path": path, "reason": reason})
            return {
                "status": "failed",
                "release": release,
                "bundle_sha256": bundle_sha256,
                "checks": checks,
                "first_failure": failure,
            }

        try:
            root_info = self.root.stat(follow_symlinks=False)
            if not stat.S_ISDIR(root_info.st_mode):
                raise VerificationError("bundle root is not a directory", pointer="")
            manifest = load_manifest(self.root / MANIFEST_NAME)
            if (self.root / MANIFEST_NAME).read_bytes() != canonical_json(manifest):
                raise VerificationError("MANIFEST.json is not canonical signed JSON", code="noncanonical_manifest")
            release = dict(manifest["release"])
            bundle_sha256 = manifest_sha256(manifest)
            checks.append({"name": "manifest", "status": "passed"})
        except (OSError, KeystoneError) as exc:
            return fail("manifest", MANIFEST_NAME, getattr(exc, "code", "invalid_manifest"))
        if self.expected_bundle_sha256 and bundle_sha256 != self.expected_bundle_sha256:
            return fail("manifest_identity", MANIFEST_NAME, "bundle_digest_mismatch")
        try:
            if public_key_identity(self.manifest_public_key_file) != self.expected_manifest_key_id:
                raise VerificationError("wrong manifest public key", code="public_key_mismatch")
            _regular_file(self.root / MANIFEST_SIGNATURE_NAME)
            self.manifest_verifier.verify(
                self.root / MANIFEST_NAME,
                self.manifest_public_key_file,
                self.root / MANIFEST_SIGNATURE_NAME,
            )
            checks.append({"name": "manifest_signature", "status": "passed"})
        except (OSError, KeystoneError, ValueError) as exc:
            return fail("manifest_signature", MANIFEST_SIGNATURE_NAME, getattr(exc, "code", "signature_invalid"))
        try:
            tree = _tree(self.root)
        except (OSError, KeystoneError) as exc:
            return fail("inventory_paths", getattr(exc, "pointer", "") or "", getattr(exc, "code", "unsafe_path"))
        expected = {row["path"]: row for row in manifest["files"]}
        allowed = set(expected) | {MANIFEST_NAME, MANIFEST_SIGNATURE_NAME}
        extras = sorted(set(tree) - allowed)
        missing = sorted(set(expected) - set(tree))
        if extras:
            return fail("inventory_extras", extras[0], "extra_file")
        if missing:
            return fail("inventory_missing", missing[0], "missing_file")
        failures: list[dict[str, Any]] = []
        for path, row in expected.items():
            info = tree[path]
            if info.st_size != row["size"]:
                failures.append({"path": path, "reason": "size_mismatch"})
                continue
            try:
                if sha256_file(path=self.root / path) != row["sha256"]:
                    failures.append({"path": path, "reason": "sha256_mismatch"})
            except OSError:
                failures.append({"path": path, "reason": "read_failed"})
        if failures:
            first = failures[0]
            checks.append({"name": "inventory_hashes", "status": "failed", "failures": failures})
            return {
                "status": "failed",
                "release": release,
                "bundle_sha256": bundle_sha256,
                "checks": checks,
                "first_failure": {"check": "inventory_hashes", **first},
            }
        checks.append({"name": "inventory_hashes", "status": "passed", "files": len(expected)})
        try:
            model_files = [path for path, row in expected.items() if row["role"] == "model"]
            if not model_files or any(not path.startswith(self.model_path + "/") for path in model_files):
                raise VerificationError("model payload is outside the declared signed directory", code="model_path_mismatch")
            if MODEL_SIGNATURE_NAME not in expected or expected[MODEL_SIGNATURE_NAME]["role"] != "model_signature":
                raise VerificationError("model.sig is missing from the signed inventory", code="model_signature_unsigned")
            if public_key_identity(self.model_public_key_file) != self.expected_model_key_id:
                raise VerificationError("wrong model public key", code="public_key_mismatch")
            _regular_file(self.root / MODEL_SIGNATURE_NAME)
            self.model_verifier.verify(
                self.root / self.model_path,
                self.model_public_key_file,
                self.root / MODEL_SIGNATURE_NAME,
            )
            checks.append({"name": "model_signature", "status": "passed"})
        except (OSError, KeystoneError, ValueError) as exc:
            return fail("model_signature", MODEL_SIGNATURE_NAME, getattr(exc, "code", "signature_invalid"))
        if manifest["images"]:
            if not any(row["role"] == "sbom" for row in expected.values()):
                return fail("sbom", "images", "unsigned_or_missing_sbom")
            if not any(row["role"] == "scan" for row in expected.values()):
                return fail("scan", "images", "unsigned_or_missing_scan")
        for image in manifest["images"]:
            if self.image_digest_reader is None:
                return fail("image_digest", image["path"], "unsupported:image_reader_not_declared")
            try:
                actual = self.image_digest_reader(self.root / image["path"], image["reference"], image["platform"])
            except (OSError, ValueError, KeystoneError):
                return fail("image_digest", image["path"], "image_read_failed")
            if actual != image["digest"]:
                return fail("image_digest", image["path"], "image_digest_mismatch")
        if manifest["images"]:
            checks.append({"name": "image_digests", "status": "passed", "images": len(manifest["images"])})
        return {
            "status": "verified",
            "release": release,
            "bundle_sha256": bundle_sha256,
            "checks": checks,
            "first_failure": None,
        }


def oci_archive_digest(path: Path, reference: str, platform: str) -> str:
    import hashlib
    import json
    import tarfile

    expected = reference.rsplit("@", 1)[-1]
    try:
        with tarfile.open(path, mode="r:*") as archive:
            members = {member.name.removeprefix("./"): member for member in archive.getmembers() if member.isfile()}
            index_member = members.get("index.json")
            if index_member is None or index_member.size > 1024 * 1024:
                raise ValueError("image archive has no bounded OCI index")
            index_bytes = archive.extractfile(index_member).read()
            index = json.loads(index_bytes)
            index_digest = "sha256:" + hashlib.sha256(index_bytes).hexdigest()
            if index_digest == expected:
                return index_digest
            manifests = index.get("manifests")
            if not isinstance(manifests, list):
                raise ValueError("OCI index has no manifests")
            for descriptor in manifests:
                descriptor_platform = descriptor.get("platform", {})
                architecture = descriptor_platform.get("architecture")
                operating_system = descriptor_platform.get("os")
                if descriptor.get("digest") != expected or f"{operating_system}/{architecture}" != platform:
                    continue
                blob = members.get(f"blobs/sha256/{expected.removeprefix('sha256:')}")
                if blob is None:
                    raise ValueError("OCI manifest bytes are missing")
                content = archive.extractfile(blob).read()
                if "sha256:" + hashlib.sha256(content).hexdigest() == expected:
                    return expected
                raise ValueError("OCI manifest digest mismatch")
    except (tarfile.TarError, OSError, json.JSONDecodeError, AttributeError) as exc:
        raise ValueError("unsupported or corrupt OCI image archive") from exc
    raise ValueError("image archive does not contain the declared digest and platform")


__all__ = ["BundleVerifier", "ManifestVerifier", "ModelVerifier", "VerificationError", "oci_archive_digest"]
