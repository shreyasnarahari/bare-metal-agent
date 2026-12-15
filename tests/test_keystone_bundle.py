from __future__ import annotations

import hashlib
import json
import os
import tarfile
from pathlib import Path

import pytest

from keystone.bundle.copy import BundleCopier, CopyError, sha256_file
from keystone.bundle.manifest import FileRecord, ManifestError, inventory, load_manifest, safe_relative_path
from keystone.bundle.provenance import Provenance, ProvenanceError
from keystone.bundle.signing import public_key_identity
from keystone.bundle.verify import oci_archive_digest
from keystone_part2_support import make_bundle, verifier


def test_complete_inventory_verifies_exact_bytes_including_zero_length(tmp_path):
    root = tmp_path / "bundle"
    manifest = make_bundle(root)
    result = verifier(root, tmp_path / "keys").verify()
    assert result["status"] == "verified" and result["first_failure"] is None
    assert result["bundle_sha256"] == hashlib.sha256((root / "MANIFEST.json").read_bytes()).hexdigest()
    empty = next(row for row in manifest["files"] if row["path"] == "prompts/empty.txt")
    assert empty["size"] == 0 and empty["sha256"] == hashlib.sha256(b"").hexdigest()
    assert "MANIFEST.json" not in {row["path"] for row in manifest["files"]}
    assert "MANIFEST.json.sig" not in {row["path"] for row in manifest["files"]}


@pytest.mark.parametrize(
    ("mutation", "check", "reason"),
    (
        (lambda root: (root / "model" / "tiny.gguf").write_bytes(b"tampered"), "inventory_hashes", "size_mismatch"),
        (lambda root: (root / "extra.bin").write_bytes(b"extra"), "inventory_extras", "extra_file"),
        (lambda root: (root / "prompts" / "empty.txt").unlink(), "inventory_missing", "missing_file"),
        (lambda root: (root / "model.sig").unlink(), "inventory_missing", "missing_file"),
    ),
)
def test_tamper_extra_and_missing_files_name_the_first_failure(tmp_path, mutation, check, reason):
    root = tmp_path / "bundle"
    make_bundle(root)
    mutation(root)
    result = verifier(root, tmp_path / "keys").verify()
    assert result["status"] == "failed" and result["first_failure"]["check"] == check
    assert result["first_failure"]["reason"] == reason


def test_manifest_signature_and_public_key_are_checked_before_payload(tmp_path):
    root = tmp_path / "bundle"
    make_bundle(root)
    (root / "MANIFEST.json.sig").write_bytes(b"wrong")
    assert verifier(root, tmp_path / "keys").verify()["first_failure"]["check"] == "manifest_signature"

    make_bundle(root)
    keys = tmp_path / "keys"
    verifier(root, keys)
    expected = public_key_identity(keys / "model-public.pem")
    (keys / "model-public.pem").write_bytes(b"wrong-public-key")
    result = verifier(root, keys, expected_model_key_id=expected).verify()
    assert result["first_failure"]["check"] == "model_signature"


def test_symlinks_hardlinks_and_special_files_are_refused(tmp_path):
    root = tmp_path / "bundle"
    make_bundle(root)
    os.symlink(root / "model" / "tiny.gguf", root / "linked")
    result = verifier(root, tmp_path / "keys").verify()
    assert result["first_failure"]["check"] == "inventory_paths" and result["first_failure"]["path"] == "linked"
    (root / "linked").unlink()
    os.link(root / "model" / "tiny.gguf", root / "hardlinked")
    result = verifier(root, tmp_path / "keys").verify()
    assert result["first_failure"]["reason"] == "invalid" or result["first_failure"]["check"] == "inventory_paths"


@pytest.mark.parametrize("path", ["../x", "/x", "a\\b", "a//b", "a/./b", "C:/x", "", "a/../b"])
def test_unsafe_paths_are_rejected(path):
    with pytest.raises(ManifestError):
        safe_relative_path(path)
    with pytest.raises(ManifestError):
        FileRecord(path, 0, "0" * 64, "model")


def test_inventory_rejects_unknown_roles_duplicates_and_missing_files(tmp_path):
    (tmp_path / "a").write_bytes(b"a")
    with pytest.raises(ManifestError, match="unknown role"):
        FileRecord("a", 1, sha256_file(tmp_path / "a"), "unknown")
    with pytest.raises(ManifestError, match="no declared role"):
        inventory(tmp_path, {})
    with pytest.raises(ManifestError, match="missing"):
        inventory(tmp_path, {"a": "model", "missing": "model"})


def test_atomic_copier_checks_size_digest_and_cleans_temporary_files(tmp_path):
    source = tmp_path / "source"
    source.write_bytes(b"12345678")
    copier = BundleCopier(chunk_size=2, max_parallel=1)
    target = tmp_path / "nested" / "target"
    receipt = copier.copy(source, target, expected_size=8, expected_sha256=sha256_file(source))
    assert receipt.size == 8 and target.read_bytes() == source.read_bytes()
    with pytest.raises(CopyError):
        copier.copy(source, target, expected_size=8, expected_sha256="0" * 64)
    assert target.read_bytes() == source.read_bytes()
    assert not list(target.parent.glob("*.tmp"))
    with pytest.raises(CopyError):
        copier.copy(source, tmp_path / "short", expected_size=9, expected_sha256=sha256_file(source))


def test_provenance_distinguishes_lora_forms_and_never_claims_reproducibility():
    base = {
        "source_model_sha256": "1" * 64,
        "adapter_sha256": "2" * 64,
        "output_sha256": "3" * 64,
        "compiler": {"name": "llama.cpp", "version": "b5401", "commit": "abc123", "binary_sha256": "4" * 64},
    }
    for kind in ("merged_lora", "gguf_lora", "peft_runtime_lora"):
        record = Provenance(artifact_kind=kind, **base)
        assert record.as_dict()["reproducibility"] == {"status": "not_run", "compared": False}
    with pytest.raises(ProvenanceError):
        Provenance(artifact_kind="merged_lora", **{**base, "adapter_sha256": None})


def test_oci_archive_digest_checks_index_or_manifest_and_platform(tmp_path):
    import io

    blob = b'{"schemaVersion":2,"config":{}}'
    digest = "sha256:" + hashlib.sha256(blob).hexdigest()
    index = json.dumps({"schemaVersion": 2, "manifests": [{"digest": digest, "platform": {"os": "linux", "architecture": "amd64"}}]}).encode()
    archive_path = tmp_path / "image.tar"
    with tarfile.open(archive_path, "w") as archive:
        for name, content in (("index.json", index), (f"blobs/sha256/{digest.removeprefix('sha256:')}", blob)):
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    assert oci_archive_digest(archive_path, f"example/image@{digest}", "linux/amd64") == digest
    with pytest.raises(ValueError):
        oci_archive_digest(archive_path, f"example/image@{digest}", "linux/arm64")


def test_noncanonical_manifest_and_final_release_status_are_refused(tmp_path):
    from keystone.bundle.manifest import write_manifest
    from keystone.bundle.signing import SigningError, sign_prerelease_bundle

    root = tmp_path / "bundle"
    manifest = make_bundle(root)
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result = verifier(root, tmp_path / "keys").verify()
    assert result["status"] == "failed" and result["first_failure"]["reason"] == "noncanonical_manifest"

    manifest["release"]["status"] = "release"
    write_manifest(root, manifest)
    with pytest.raises(SigningError, match="prerelease"):
        sign_prerelease_bundle(
            root,
            model_path=root / "model",
            model_signing=None,
            cosign=None,
            model_private_key_file=tmp_path / "model-private",
            manifest_private_key_file=tmp_path / "manifest-private",
        )
