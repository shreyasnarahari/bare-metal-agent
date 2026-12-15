"""Supply-chain and egress barriers over retained evidence: signatures, SBOMs, offline scans, waivers, rebuilds, packets.

Each check reads a record that part 2's drivers produced (``BundleVerifier.verify``, ``SyftDriver.generate``,
``TrivyDriver.scan``, ``egress.capture_summary``) plus a rebuild comparison; nothing is re-run here.

- **Bundle and signatures.** The verification record must be ``verified`` with passing manifest-signature, inventory and
  model-signature checks; any failure blocks and names its check and path.
- **SBOM per image.** Every declared image needs a generated SPDX record with a digest. An unsupported tool is
  ``unsupported:<reason>``; a release without any declared image is ``insufficient_evidence:no_images_declared`` (the
  appliance ships images), never a vacuous pass.
- **Offline scan.** Every image needs ``scanned_offline`` with a database no older than the declared age. Findings at a
  blocking severity need an unexpired, named-approver waiver for the exact vulnerability and package, else they block.
  A scan is never a zero-CVE claim.
- **Rebuild reproducibility.** Only declared self-built artifacts are compared; any digest difference blocks.
  Image-timestamp differences are listed, never hidden.
- **Egress.** Only ``verified_zero_non_allowlisted`` from a complete capture is accepted; ``policy_violation`` blocks;
  missing, empty, truncated or incomplete capture is ``insufficient_evidence``.

Status precedence: ``blocked`` > ``unsupported`` > ``insufficient_evidence`` > ``accepted``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from ..bundle.sbom import EvidenceError, Waiver

SUPPLY_CHAIN_VERSION = 1
PRECEDENCE = ("blocked", "unsupported", "insufficient_evidence")


def _status(findings: Sequence[str]) -> str:
    for status in PRECEDENCE:
        if any(item.split(":")[0] == status for item in findings):
            return status
    return "accepted"


def _waivers(values: Sequence[Mapping[str, Any]]) -> tuple[list[Waiver], list[str]]:
    waivers, problems = [], []
    for index, value in enumerate(values):
        try:
            waivers.append(Waiver(**dict(value)))
        except (EvidenceError, TypeError):
            problems.append(f"blocked:invalid_waiver:{index}")
    return waivers, problems


def supply_chain_barrier(evidence: Mapping[str, Any], declaration: Mapping[str, Any], *, today: date) -> dict[str, Any]:
    """``evidence``: ``verification``, ``images`` (each ``reference``, ``sbom``, ``scan``), ``waivers``, ``rebuild``."""
    reasons: list[str] = []
    checks: dict[str, Any] = {}
    verification = evidence.get("verification")
    if not verification:
        reasons.append("insufficient_evidence:bundle_verification_missing")
    elif verification.get("status") != "verified":
        failure = verification.get("first_failure") or {}
        reasons.append(f"blocked:bundle_verification:{failure.get('check')}:{failure.get('path')}")
    else:
        passed = {item["name"] for item in verification.get("checks", []) if item.get("status") == "passed"}
        for name in ("manifest_signature", "inventory_hashes", "model_signature"):
            if name not in passed:
                reasons.append(f"blocked:bundle_verification:{name}:not_passed")
    checks["bundle"] = {"status": verification.get("status") if verification else None,
                        "bundle_sha256": verification.get("bundle_sha256") if verification else None}
    waivers, waiver_problems = _waivers(evidence.get("waivers") or [])
    reasons += waiver_problems
    blocking = {str(item).upper() for item in declaration["blocking_severities"]}
    images = evidence.get("images") or []
    if not images:
        reasons.append("insufficient_evidence:no_images_declared")
    image_checks = []
    for image in images:
        reference = str(image.get("reference"))
        sbom, scan = image.get("sbom") or {}, image.get("scan") or {}
        row: dict[str, Any] = {"reference": reference, "sbom": sbom.get("status"), "scan": scan.get("status"),
                               "unwaived": [], "waived": []}
        if sbom.get("status") == "unsupported":
            reasons.append(f"unsupported:sbom:{sbom.get('reason', 'tool_unavailable')}")
        elif sbom.get("status") != "generated" or not sbom.get("sha256"):
            reasons.append(f"insufficient_evidence:sbom_missing:{reference}")
        if scan.get("status") == "unsupported":
            reasons.append(f"unsupported:scan:{scan.get('reason', 'tool_unavailable')}")
        elif scan.get("status") != "scanned_offline":
            reasons.append(f"insufficient_evidence:scan_missing:{reference}")
        else:
            try:
                age = (today - date.fromisoformat(str(scan["db_downloaded_on"]))).days
            except (KeyError, ValueError):
                age = None
            if age is None or age < 0 or age > int(declaration["max_scan_db_age_days"]):
                reasons.append(f"unsupported:scan_db_stale_or_undated:{reference}")
            for finding in scan.get("findings") or []:
                if str(finding.get("severity", "")).upper() not in blocking:
                    continue
                covered = any(waiver.vulnerability_id == finding.get("vulnerability_id")
                              and waiver.package == finding.get("package") and waiver.active(today) for waiver in waivers)
                (row["waived"] if covered else row["unwaived"]).append(finding.get("vulnerability_id"))
                if not covered:
                    reasons.append(f"blocked:cve:{finding.get('vulnerability_id')}:{finding.get('package')}")
        image_checks.append(row)
    checks["images"] = image_checks
    rebuild = evidence.get("rebuild")
    if not rebuild:
        reasons.append("insufficient_evidence:rebuild_missing")
        checks["rebuild"] = None
    else:
        compared = [item for item in rebuild.get("artifacts", []) if item.get("self_built")]
        differing = [item["path"] for item in compared if item.get("first_sha256") != item.get("second_sha256")]
        reasons += [f"blocked:rebuild:{path}" for path in differing]
        if not compared:
            reasons.append("insufficient_evidence:no_self_built_artifacts_compared")
        checks["rebuild"] = {"compared": len(compared), "differing": differing,
                             "excluded_not_self_built": [item["path"] for item in rebuild.get("artifacts", [])
                                                         if not item.get("self_built")],
                             "timestamp_differences": list(rebuild.get("timestamp_differences") or []),
                             "note": "image timestamp differences are listed, never hidden"}
    status = _status(reasons)
    return {"version": SUPPLY_CHAIN_VERSION, "status": status, "reasons": reasons, "checks": checks,
            "zero_cve_claim": False, "today": today.isoformat()}


def egress_barrier(capture: Mapping[str, Any] | None) -> dict[str, Any]:
    if not capture:
        return {"status": "insufficient_evidence", "reasons": ["insufficient_evidence:missing_capture"],
                "air_gap_certified": False}
    state = capture.get("status")
    if state == "verified_zero_non_allowlisted":
        status, reasons = "accepted", []
    elif state == "policy_violation":
        status, reasons = "blocked", ["blocked:egress:non_allowlisted_packets"]
    else:
        status, reasons = "insufficient_evidence", [f"insufficient_evidence:egress:{capture.get('reason') or state}"]
    return {"status": status, "reasons": reasons, "capture_status": state,
            "non_allowlisted_packets": capture.get("non_allowlisted_packets"), "air_gap_certified": False}


__all__ = ["SUPPLY_CHAIN_VERSION", "egress_barrier", "supply_chain_barrier"]
