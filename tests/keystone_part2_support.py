from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from keystone.bundle.copy import sha256_file
from keystone.bundle.manifest import canonical_json, create_manifest, write_manifest
from keystone.bundle.signing import public_key_identity
from keystone.bundle.verify import BundleVerifier

MODEL_KEY = b"keystone-part2-model-public-test-key"
MANIFEST_KEY = b"keystone-part2-manifest-public-test-key"


def tree_bytes(root: Path) -> bytes:
    rows = []
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rows.append((path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()))
    return canonical_json({"files": rows})


class FakeSignatureDriver:
    def __init__(self, key: bytes) -> None:
        self.key = key

    def _signature(self, payload: bytes) -> bytes:
        return hashlib.sha256(self.key + b"\x00" + payload).hexdigest().encode("ascii")

    def sign(self, model_path: str | Path, private_key_file: str | Path, signature: str | Path) -> None:
        root = Path(model_path)
        payload = tree_bytes(root) if root.is_dir() else root.read_bytes()
        Path(signature).write_bytes(self._signature(payload))

    def verify(self, model_path: str | Path, public_key_file: str | Path, signature: str | Path) -> None:
        root = Path(model_path)
        payload = tree_bytes(root) if root.is_dir() else root.read_bytes()
        if Path(signature).read_bytes() != self._signature(payload):
            raise ValueError("test signature mismatch")

    def sign_manifest(self, payload: Path, signature: Path) -> None:
        signature.write_bytes(self._signature(payload.read_bytes()))

    def verify_manifest(self, payload: str | Path, public_key_file: str | Path, bundle: str | Path) -> None:
        if Path(bundle).read_bytes() != self._signature(Path(payload).read_bytes()):
            raise ValueError("test manifest signature mismatch")


class FakeManifestVerifier:
    def __init__(self, driver: FakeSignatureDriver) -> None:
        self.driver = driver

    def verify(self, payload: str | Path, public_key_file: str | Path, bundle: str | Path) -> None:
        self.driver.verify_manifest(Path(payload), public_key_file, bundle)


def make_bundle(root: Path, *, release: str = "0.2.0-rc.1") -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    model = root / "model" / "tiny.gguf"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"GGUF-tiny-keystone-control")
    (root / "prompts").mkdir(exist_ok=True)
    (root / "prompts" / "empty.txt").write_bytes(b"")
    (root / "config").mkdir(exist_ok=True)
    (root / "config" / "runtime.json").write_text('{"workers":1}\n', encoding="utf-8")
    driver = FakeSignatureDriver(MODEL_KEY)
    driver.sign(root / "model", root / "unused-private", root / "model.sig")
    roles = {
        "model/tiny.gguf": "model",
        "model.sig": "model_signature",
        "prompts/empty.txt": "prompt",
        "config/runtime.json": "config",
    }
    manifest = create_manifest(
        root,
        release={"version": release, "status": "prerelease", "created_by": "keystone-tests"},
        identities={"code": "1" * 64, "config": "2" * 64, "target": "3" * 64, "suite": "4" * 64},
        images=[],
        artifacts=[{"kind": "gguf", "path": "model/tiny.gguf", "sha256": sha256_file(model), "identity": {"profile": "tiny-control"}}],
        provenance=[],
        roles=roles,
    )
    write_manifest(root, manifest)
    manifest_driver = FakeSignatureDriver(MANIFEST_KEY)
    manifest_driver.sign_manifest(root / "MANIFEST.json", root / "MANIFEST.json.sig")
    return manifest


def verifier(root: Path, keys: Path, **options: Any) -> BundleVerifier:
    keys.mkdir(parents=True, exist_ok=True)
    model_public = keys / "model-public.pem"
    manifest_public = keys / "manifest-public.pem"
    if not model_public.exists():
        model_public.write_bytes(MODEL_KEY)
    if not manifest_public.exists():
        manifest_public.write_bytes(MANIFEST_KEY)
    arguments = {
        "model_verifier": FakeSignatureDriver(MODEL_KEY),
        "manifest_verifier": FakeManifestVerifier(FakeSignatureDriver(MANIFEST_KEY)),
        "model_public_key_file": model_public,
        "manifest_public_key_file": manifest_public,
        "expected_model_key_id": public_key_identity(model_public),
        "expected_manifest_key_id": public_key_identity(manifest_public),
    }
    arguments.update(options)
    return BundleVerifier(root, **arguments)


def tenant_policy(graph: Any) -> dict[str, Any]:
    return graph.policies.base.as_dict()


__all__ = ["FakeManifestVerifier", "FakeSignatureDriver", "MANIFEST_KEY", "MODEL_KEY", "make_bundle", "tenant_policy", "tree_bytes", "verifier"]
