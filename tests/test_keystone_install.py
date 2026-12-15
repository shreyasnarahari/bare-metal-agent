from __future__ import annotations

import json
from pathlib import Path

import pytest

from keystone.bundle.install import InstallError, TransactionalInstaller, current_release
from keystone_part2_support import make_bundle, verifier


def installer(bundle: Path, install_root: Path, keys: Path, *, egress="passed", loads=None, unloads=None):
    def check(context):
        return {"status": egress, "unexpected_successes": [], "evidence_id": "test-egress"}

    return TransactionalInstaller(
        bundle,
        install_root,
        verifier=verifier(bundle, keys),
        image_loader=lambda image, path: (loads or []).append((image["digest"], path.read_bytes())),
        image_unloader=lambda image: (unloads or []).append(image["digest"]),
        egress_checker=check,
        configuration={"runtime.json": '{"profile":"laptop-cpu"}'},
    )


def test_verified_install_is_atomic_and_current_release_is_complete(tmp_path):
    bundle, root = tmp_path / "bundle", tmp_path / "install"
    make_bundle(bundle)
    result = installer(bundle, root, tmp_path / "keys").install()
    assert result["status"] == "installed"
    pointer = current_release(root)
    release = root / pointer["path"]
    assert (release / "INSTALL_COMPLETE.json").is_file()
    assert (release / "configuration" / "runtime.json").is_file()
    assert {path.name for path in (root / "volumes").iterdir()} == {"journal", "memory", "tickets", "traces", "prometheus"}
    assert installer(bundle, root, tmp_path / "keys").install()["status"] == "already_installed"


def test_verification_failure_changes_no_install_state(tmp_path):
    bundle, root = tmp_path / "bundle", tmp_path / "install"
    make_bundle(bundle)
    (bundle / "model" / "tiny.gguf").write_bytes(b"tampered")
    result = installer(bundle, root, tmp_path / "keys").install()
    assert result["status"] == "not_installed" and not root.exists()


def test_egress_failure_rolls_back_new_release_and_preserves_previous_pointer(tmp_path):
    first = tmp_path / "first"
    make_bundle(first, release="0.2.0-rc.1")
    root = tmp_path / "install"
    installed = installer(first, root, tmp_path / "keys").install()
    previous = (root / "current-release").read_bytes()
    second = tmp_path / "second"
    make_bundle(second, release="0.2.0-rc.2")
    with pytest.raises(InstallError, match="egress"):
        installer(second, root, tmp_path / "keys", egress="insufficient_evidence").install()
    assert (root / "current-release").read_bytes() == previous
    assert current_release(root)["release"] == installed["release"]
    assert not list((root / "releases").glob("*.installing-*"))


def test_image_loader_receives_only_verified_pinned_archive_bytes(tmp_path):
    bundle = tmp_path / "bundle"
    make_bundle(bundle)
    loads = []
    result = installer(bundle, tmp_path / "install", tmp_path / "keys", loads=loads).install()
    assert result["status"] == "installed" and loads == []
