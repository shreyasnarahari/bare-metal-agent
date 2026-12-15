from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping

from ..types import KeystoneError, SHA256
from .copy import sha256_file
from .signing import LockedBinary


class EvidenceError(KeystoneError):
    pass


@dataclass(frozen=True)
class Waiver:
    vulnerability_id: str
    package: str
    justification: str
    approver: str
    expires_on: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"(CVE|GHSA)-[A-Za-z0-9-]{3,64}", self.vulnerability_id):
            raise EvidenceError("waiver vulnerability id is malformed", pointer="vulnerability_id")
        for name in ("package", "justification", "approver"):
            value = getattr(self, name)
            if not isinstance(value, str) or not 1 <= len(value) <= 512:
                raise EvidenceError("waiver text must be bounded and non-empty", pointer=name)
        try:
            date.fromisoformat(self.expires_on)
        except ValueError as exc:
            raise EvidenceError("waiver expiry must be ISO YYYY-MM-DD", pointer="expires_on") from exc

    def active(self, on: date) -> bool:
        return date.fromisoformat(self.expires_on) >= on

    def as_dict(self) -> dict[str, str]:
        return {
            "vulnerability_id": self.vulnerability_id,
            "package": self.package,
            "justification": self.justification,
            "approver": self.approver,
            "expires_on": self.expires_on,
        }


class SyftDriver:
    def __init__(self, binary: LockedBinary) -> None:
        self.binary = binary

    def generate(self, image_reference: str, output: str | Path) -> dict[str, Any]:
        if "@sha256:" not in image_reference:
            raise EvidenceError("Syft requires a digest-pinned image", pointer="image")
        destination = Path(output)
        destination.unlink(missing_ok=True)
        try:
            self.binary.run([image_reference, "-o", f"spdx-json={destination}"])
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        try:
            document = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            destination.unlink(missing_ok=True)
            raise EvidenceError("Syft did not produce valid SPDX JSON", code="invalid_sbom") from exc
        if document.get("spdxVersion") != "SPDX-2.3":
            destination.unlink(missing_ok=True)
            raise EvidenceError("unsupported SPDX version", code="invalid_sbom")
        return {"status": "generated", "path": str(destination), "sha256": sha256_file(destination)}


class TrivyDriver:
    def __init__(self, binary: LockedBinary) -> None:
        self.binary = binary

    def scan(
        self,
        image_reference: str,
        output: str | Path,
        *,
        database: Mapping[str, Any],
        on: date,
        max_db_age_days: int = 7,
    ) -> dict[str, Any]:
        if set(database) != {"path", "sha256", "downloaded_on"}:
            return {"status": "unsupported", "reason": "scan_db_identity_not_declared"}
        try:
            downloaded = date.fromisoformat(str(database["downloaded_on"]))
            age = (on - downloaded).days
        except ValueError:
            return {"status": "unsupported", "reason": "scan_db_date_invalid"}
        db_path = Path(str(database["path"]))
        if age < 0 or age > max_db_age_days:
            return {"status": "unsupported", "reason": "scan_db_stale", "age_days": age}
        if not db_path.is_file() or not SHA256.fullmatch(str(database["sha256"])):
            return {"status": "unsupported", "reason": "scan_db_missing_or_unpinned"}
        actual = sha256_file(db_path)
        if actual != database["sha256"]:
            return {"status": "unsupported", "reason": "scan_db_digest_mismatch"}
        if "@sha256:" not in image_reference:
            raise EvidenceError("Trivy requires a digest-pinned image", pointer="image")
        destination = Path(output)
        destination.unlink(missing_ok=True)
        command = [
            "image",
            "--offline-scan",
            "--skip-version-check",
            "--disable-telemetry",
            "--cache-dir",
            str(db_path.parent),
            "--format",
            "json",
            "--output",
            str(destination),
            image_reference,
        ]
        try:
            self.binary.run(command)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
        try:
            report = json.loads(destination.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            destination.unlink(missing_ok=True)
            raise EvidenceError("Trivy did not produce valid JSON", code="invalid_scan") from exc
        findings = [
            {
                "vulnerability_id": item.get("VulnerabilityID"),
                "package": item.get("PkgName"),
                "severity": item.get("Severity"),
            }
            for result in report.get("Results", [])
            for item in result.get("Vulnerabilities", [])
        ]
        return {
            "status": "scanned_offline",
            "path": str(destination),
            "sha256": sha256_file(destination),
            "db_downloaded_on": downloaded.isoformat(),
            "findings": findings,
            "zero_cve_claim": False,
        }


__all__ = ["EvidenceError", "SyftDriver", "TrivyDriver", "Waiver"]
