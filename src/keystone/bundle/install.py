from __future__ import annotations

import json
import os
import re
import shutil
import stat
import uuid
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..types import KeystoneError
from .copy import BundleCopier, sha256_file
from .manifest import MANIFEST_NAME, MANIFEST_SIGNATURE_NAME, canonical_json, load_manifest, safe_relative_path
from .verify import BundleVerifier


class InstallError(KeystoneError):
    pass


class TransactionalInstaller:
    def __init__(
        self,
        bundle: str | Path,
        install_root: str | Path,
        *,
        verifier: BundleVerifier,
        image_loader: Callable[[Mapping[str, Any], Path], None],
        image_unloader: Callable[[Mapping[str, Any]], None] | None = None,
        egress_checker: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        volumes: Sequence[str] = ("journal", "memory", "tickets", "traces", "prometheus"),
        configuration: Mapping[str, bytes | str] | None = None,
        copier: BundleCopier | None = None,
    ) -> None:
        self.bundle = Path(bundle)
        self.install_root = Path(install_root)
        self.verifier = verifier
        self.image_loader = image_loader
        self.image_unloader = image_unloader
        self.egress_checker = egress_checker
        self.volumes = tuple(volumes)
        self.configuration = dict(configuration or {})
        self.copier = copier or BundleCopier()
        if len(set(self.volumes)) != len(self.volumes) or any(
            not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name) for name in self.volumes
        ):
            raise InstallError("volume names must be unique bounded identifiers", pointer="volumes")
        for name in self.configuration:
            safe_relative_path(name, pointer="configuration")

    def install(self) -> dict[str, Any]:
        verification = self.verifier.verify()
        if verification["status"] != "verified":
            return {"status": "not_installed", "reason": "verification_failed", "verification": verification}
        manifest = load_manifest(self.bundle / MANIFEST_NAME)
        release = manifest["release"]["version"]
        digest = verification["bundle_sha256"]
        final_name = f"{release}-{digest[:16]}"
        self.install_root.mkdir(parents=True, exist_ok=True)
        releases = self.install_root / "releases"
        releases.mkdir(exist_ok=True)
        final = releases / final_name
        if final.exists():
            return {"status": "already_installed", "release": release, "bundle_sha256": digest, "path": str(final)}
        staging = releases / f".{final_name}.installing-{uuid.uuid4().hex}"
        pointer = self.install_root / "current-release"
        previous_pointer = None
        if pointer.exists() or pointer.is_symlink():
            if not stat.S_ISREG(pointer.lstat().st_mode):
                raise InstallError("current-release pointer must be a regular file", code="unsafe_release_pointer")
            previous_pointer = pointer.read_bytes()
        loaded: list[Mapping[str, Any]] = []
        created_volumes: list[Path] = []
        pointer_replaced = False
        try:
            staging.mkdir(mode=0o750)
            jobs = [
                (
                    self.bundle / row["path"],
                    staging / row["path"],
                    row["size"],
                    row["sha256"],
                )
                for row in manifest["files"]
            ]
            for name in (MANIFEST_NAME, MANIFEST_SIGNATURE_NAME):
                source = self.bundle / name
                jobs.append((source, staging / name, source.stat().st_size, sha256_file(source)))
            self.copier.copy_many(jobs)
            for image in manifest["images"]:
                self.image_loader(image, staging / image["path"])
                loaded.append(image)
            volume_root = self.install_root / "volumes"
            volume_root.mkdir(exist_ok=True)
            for name in self.volumes:
                path = volume_root / name
                if not path.exists():
                    path.mkdir(mode=0o750)
                    created_volumes.append(path)
                elif not path.is_dir():
                    raise InstallError("declared volume path is not a directory", pointer=name)
            for relative, content in self.configuration.items():
                target = staging / "configuration" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                data = content.encode("utf-8") if isinstance(content, str) else content
                with target.open("xb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
            egress = self.egress_checker(
                {
                    "release": release,
                    "bundle_sha256": digest,
                    "volumes": list(self.volumes),
                    "services": ["edge", "core", "agent", "model", "guard", "toolhost", "collector"],
                }
            )
            if egress.get("status") != "passed" or egress.get("unexpected_successes") not in (None, []):
                raise InstallError("an external egress probe connected or evidence is incomplete", code="egress_not_proven")
            complete = {
                "status": "complete",
                "release": release,
                "bundle_sha256": digest,
                "images": [image["digest"] for image in manifest["images"]],
                "egress_evidence": egress.get("evidence_id"),
            }
            self._atomic_bytes(staging / "INSTALL_COMPLETE.json", canonical_json(complete))
            os.replace(staging, final)
            self._atomic_bytes(
                pointer,
                canonical_json({"release": release, "path": f"releases/{final_name}", "bundle_sha256": digest}),
            )
            pointer_replaced = True
            self.copier._fsync_directory(self.install_root)
        except BaseException as exc:
            if pointer_replaced:
                if previous_pointer is None:
                    pointer.unlink(missing_ok=True)
                else:
                    self._atomic_bytes(pointer, previous_pointer)
            shutil.rmtree(staging, ignore_errors=True)
            if final.exists():
                shutil.rmtree(final, ignore_errors=True)
            for path in reversed(created_volumes):
                try:
                    path.rmdir()
                except OSError:
                    pass
            if self.image_unloader is not None:
                for image in reversed(loaded):
                    try:
                        self.image_unloader(image)
                    except Exception:
                        pass
            if isinstance(exc, InstallError):
                raise
            raise InstallError("transactional install failed; previous release preserved", code="install_rolled_back") from exc
        return {
            "status": "installed",
            "release": release,
            "bundle_sha256": digest,
            "path": str(final),
            "volumes": list(self.volumes),
            "egress": "expected_external_connections_failed",
        }

    @staticmethod
    def _atomic_bytes(path: Path, data: bytes) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as output:
                output.write(data)
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def current_release(install_root: str | Path) -> dict[str, Any]:
    pointer = Path(install_root) / "current-release"
    try:
        value = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InstallError("current-release pointer is missing or invalid", code="no_current_release") from exc
    if set(value) != {"release", "path", "bundle_sha256"}:
        raise InstallError("current-release pointer has unknown fields", code="no_current_release")
    relative = safe_relative_path(value["path"])
    root = Path(install_root).resolve()
    target = (root / relative).resolve()
    if target.parent.parent != root or not target.is_dir() or not (target / "INSTALL_COMPLETE.json").is_file():
        raise InstallError("current-release pointer does not name a complete release", code="no_current_release")
    return value


__all__ = ["InstallError", "TransactionalInstaller", "current_release"]
