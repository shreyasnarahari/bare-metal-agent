from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from ..types import KeystoneError
from .copy import sha256_file
from .manifest import MANIFEST_NAME, MANIFEST_SIGNATURE_NAME, MODEL_SIGNATURE_NAME, load_manifest


class SigningError(KeystoneError):
    pass


def _bounded_text(value: bytes | str, redactions: Sequence[str] = ()) -> str:
    text = value.decode("utf-8", "replace") if isinstance(value, bytes) else value
    for secret in redactions:
        if secret:
            text = text.replace(secret, "<redacted-file>")
    text = re.sub(r"(?i)(api[_-]?key|token|password|private[_-]?key)=([^\s]+)", r"\1=<redacted>", text)
    return text[-4096:]


@dataclass(frozen=True)
class LockedBinary:
    path: Path
    sha256: str
    version: str
    version_argv: tuple[str, ...] = ("--version",)
    timeout_seconds: float = 60.0
    pythonpath: Path | None = None

    def __post_init__(self) -> None:
        path = Path(self.path)
        if not path.is_absolute() or not path.is_file():
            raise SigningError("locked tool path must be an absolute regular file", pointer="tool.path")
        if sha256_file(path) != self.sha256:
            raise SigningError("locked tool digest mismatch", pointer="tool.path")
        if not re.fullmatch(r"[A-Za-z0-9_.+:/-]{1,128}", self.version):
            raise SigningError("locked tool version is malformed", pointer="tool.version")
        if not 0 < self.timeout_seconds <= 300:
            raise SigningError("tool timeout must be in (0, 300]", pointer="tool.timeout_seconds")
        object.__setattr__(self, "path", path)
        result = self.run(self.version_argv, redactions=())
        if self.version not in result:
            raise SigningError("locked tool version mismatch", pointer="tool.version")

    @classmethod
    def from_lock(cls, value: Mapping[str, object]) -> LockedBinary:
        if not {"path", "sha256", "version", "version_argv", "timeout_seconds"} <= set(value) or not set(value) <= {
            "path", "sha256", "version", "version_argv", "timeout_seconds", "pythonpath"
        }:
            raise SigningError("locked binary has unknown or missing fields", pointer="tool")
        return cls(
            Path(str(value["path"])),
            str(value["sha256"]),
            str(value["version"]),
            tuple(str(item) for item in value["version_argv"]),
            float(value["timeout_seconds"]),
            Path(str(value["pythonpath"])) if "pythonpath" in value else None,
        )

    def run(
        self,
        argv: Sequence[str],
        *,
        redactions: Sequence[str] = (),
        input_bytes: bytes | None = None,
        extra_environment: Mapping[str, str] | None = None,
    ) -> str:
        command = [str(self.path), *argv]
        environment = {
            "PATH": "/usr/bin:/bin",
            "LC_ALL": "C",
            "HOME": str(self.path.parent),
            "DO_NOT_TRACK": "1",
        }
        if self.pythonpath is not None:
            environment["PYTHONPATH"] = str(self.pythonpath)
        if extra_environment is not None:
            environment.update(extra_environment)
        try:
            result = subprocess.run(
                command,
                input=input_bytes,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=self.timeout_seconds,
                check=False,
                shell=False,
                env=environment,
                cwd=self.path.parent,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SigningError("locked tool failed or exceeded its timeout", code="tool_failed") from exc
        output = _bounded_text(result.stdout, [str(self.path), *redactions])
        if result.returncode != 0:
            raise SigningError(f"locked tool exited {result.returncode}: {output}", code="tool_failed")
        return output


class ModelSigningDriver:
    def __init__(self, binary: LockedBinary) -> None:
        self.binary = binary

    def sign_command(self, model_path: Path, private_key_file: Path, signature: Path) -> list[str]:
        return [
            "sign",
            "key",
            str(model_path),
            "--private_key",
            str(private_key_file),
            "--signature",
            str(signature),
        ]

    def verify_command(self, model_path: Path, public_key_file: Path, signature: Path) -> list[str]:
        return [
            "verify",
            "key",
            str(model_path),
            "--public_key",
            str(public_key_file),
            "--signature",
            str(signature),
        ]

    def sign(self, model_path: str | Path, private_key_file: str | Path, signature: str | Path) -> None:
        private = Path(private_key_file)
        destination = Path(signature)
        destination.unlink(missing_ok=True)
        try:
            self.binary.run(self.sign_command(Path(model_path), private, destination), redactions=(str(private),))
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        if not destination.is_file() or destination.stat().st_size == 0:
            destination.unlink(missing_ok=True)
            raise SigningError("model-signing produced no signature", code="signature_missing")

    def verify(self, model_path: str | Path, public_key_file: str | Path, signature: str | Path) -> None:
        self.binary.run(self.verify_command(Path(model_path), Path(public_key_file), Path(signature)))


class CosignDriver:
    def __init__(self, binary: LockedBinary) -> None:
        self.binary = binary

    def sign_command(self, payload: Path, private_key_file: Path, bundle: Path) -> list[str]:
        return ["sign-blob", "--key", str(private_key_file), "--bundle", str(bundle), str(payload)]

    def verify_command(self, payload: Path, public_key_file: Path, bundle: Path) -> list[str]:
        return [
            "verify-blob",
            "--key",
            str(public_key_file),
            "--bundle",
            str(bundle),
            "--insecure-ignore-tlog",
            str(payload),
        ]

    def sign(self, payload: str | Path, private_key_file: str | Path, bundle: str | Path) -> None:
        private, destination = Path(private_key_file), Path(bundle)
        destination.unlink(missing_ok=True)
        try:
            self.binary.run(self.sign_command(Path(payload), private, destination), redactions=(str(private),))
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        if not destination.is_file() or destination.stat().st_size == 0:
            destination.unlink(missing_ok=True)
            raise SigningError("cosign produced no Sigstore bundle", code="signature_missing")

    def verify(self, payload: str | Path, public_key_file: str | Path, bundle: str | Path) -> None:
        self.binary.run(self.verify_command(Path(payload), Path(public_key_file), Path(bundle)))


def public_key_identity(public_key_file: str | Path) -> str:
    return "sha256:" + sha256_file(public_key_file)


def sign_prerelease_bundle(
    root: str | Path,
    *,
    model_path: str | Path,
    model_signing: ModelSigningDriver,
    cosign: CosignDriver,
    model_private_key_file: str | Path,
    manifest_private_key_file: str | Path,
    release_status: str = "prerelease",
) -> dict[str, str]:
    if release_status != "prerelease":
        raise SigningError("part 2 can sign only an explicitly prerelease bundle", code="release_barrier")
    root_path = Path(root)
    if load_manifest(root_path / MANIFEST_NAME)["release"]["status"] != "prerelease":
        raise SigningError("the manifest itself is not marked prerelease", code="release_barrier")
    model_signature = root_path / MODEL_SIGNATURE_NAME
    manifest_signature = root_path / MANIFEST_SIGNATURE_NAME
    complete = root_path / "COMPLETE.json"
    if model_signature.exists() or manifest_signature.exists() or complete.exists():
        raise SigningError("refusing to replace an existing signed or complete bundle", code="already_signed")
    try:
        model_signing.sign(model_path, model_private_key_file, model_signature)
        cosign.sign(root_path / MANIFEST_NAME, manifest_private_key_file, manifest_signature)
    except BaseException:
        model_signature.unlink(missing_ok=True)
        manifest_signature.unlink(missing_ok=True)
        complete.unlink(missing_ok=True)
        raise
    return {
        "status": "signed_prerelease",
        "model_signature": MODEL_SIGNATURE_NAME,
        "manifest_signature": MANIFEST_SIGNATURE_NAME,
        "public_verifiability": "offline_key_only_no_transparency_claim",
    }


__all__ = [
    "CosignDriver",
    "LockedBinary",
    "ModelSigningDriver",
    "SigningError",
    "public_key_identity",
    "sign_prerelease_bundle",
]
