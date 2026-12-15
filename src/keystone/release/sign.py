"""Final production signing, mechanically behind the accepted live full-release verdict and durable evidence.

``signing_barrier`` refuses unless: the verdict is ``accepted`` with ``live`` evidence and ``full_release`` scope; the
required Drive mirrors verified (every size/SHA-256 copy and receipt); the clean-room record is valid with every step
passed; the supply-chain barrier is ``accepted``; and the bundle being signed is the declared candidate (exact bundle
digest) whose manifest says ``release``. A CPU-control, quick, subset, inconclusive or missing-evidence verdict can never
pass. ``sign_final_release`` checks the barrier first, refuses to replace any existing signature, then signs with the
locked model-signing and cosign drivers exactly as part 2's prerelease path does (removing partial outputs on failure).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..bundle.manifest import MANIFEST_NAME, MANIFEST_SIGNATURE_NAME, MODEL_SIGNATURE_NAME, load_manifest, manifest_sha256
from ..types import KeystoneError

SIGNING_VERSION = 1


class FinalSigningRefused(KeystoneError):
    """The final-signing barrier refused (every reason is listed)."""


def signing_barrier(verdict: Mapping[str, Any], *, cleanroom: Mapping[str, Any] | None,
                    mirrors: Mapping[str, Any] | None, supply_chain: Mapping[str, Any] | None,
                    bundle_sha256: str | None, declared_bundle_sha256: str | None) -> dict[str, Any]:
    reasons = []
    if verdict.get("status") != "accepted":
        reasons.append(f"verdict:{verdict.get('status')}")
    if verdict.get("evidence_class") != "live":
        reasons.append(f"evidence_class:{verdict.get('evidence_class')}")
    if verdict.get("scope") != "full_release":
        reasons.append(f"scope:{verdict.get('scope')}")
    if not verdict.get("signing_authorized"):
        reasons.append("verdict:signing_not_authorized")
    if not mirrors or not mirrors.get("verified") or mirrors.get("missing"):
        reasons.append("mirrors:not_verified")
    if not cleanroom or not cleanroom.get("valid") or cleanroom.get("status") != "accepted":
        reasons.append(f"cleanroom:{(cleanroom or {}).get('status', 'missing')}")
    if not supply_chain or supply_chain.get("status") != "accepted":
        reasons.append(f"supply_chain:{(supply_chain or {}).get('status', 'missing')}")
    if not bundle_sha256 or bundle_sha256 != declared_bundle_sha256:
        reasons.append("bundle:not_the_declared_candidate")
    return {"version": SIGNING_VERSION, "authorized": not reasons, "reasons": reasons}


def sign_final_release(root: str | Path, *, verdict: Mapping[str, Any], cleanroom: Mapping[str, Any] | None,
                       mirrors: Mapping[str, Any] | None, supply_chain: Mapping[str, Any] | None,
                       declared_bundle_sha256: str | None, model_path: str | Path, model_signing: Any, cosign: Any,
                       model_private_key_file: str | Path, manifest_private_key_file: str | Path) -> dict[str, Any]:
    root_path = Path(root)
    manifest = load_manifest(root_path / MANIFEST_NAME)
    barrier = signing_barrier(verdict, cleanroom=cleanroom, mirrors=mirrors, supply_chain=supply_chain,
                              bundle_sha256=manifest_sha256(manifest), declared_bundle_sha256=declared_bundle_sha256)
    if manifest["release"]["status"] != "release":
        barrier["reasons"].append("manifest:not_marked_release")
        barrier["authorized"] = False
    if not barrier["authorized"]:
        raise FinalSigningRefused("final production signing is refused: " + ", ".join(barrier["reasons"]),
                                  pointer="verdict", code="release_barrier")
    model_signature, manifest_signature = root_path / MODEL_SIGNATURE_NAME, root_path / MANIFEST_SIGNATURE_NAME
    if model_signature.exists() or manifest_signature.exists():
        raise FinalSigningRefused("refusing to replace an existing signature", code="already_signed")
    try:
        model_signing.sign(model_path, model_private_key_file, model_signature)
        cosign.sign(root_path / MANIFEST_NAME, manifest_private_key_file, manifest_signature)
    except BaseException:
        model_signature.unlink(missing_ok=True)
        manifest_signature.unlink(missing_ok=True)
        raise
    return {"status": "signed_release", "bundle_sha256": manifest_sha256(manifest), "barrier": barrier,
            "public_verifiability": "offline_key_only_no_transparency_claim"}


__all__ = ["FinalSigningRefused", "SIGNING_VERSION", "sign_final_release", "signing_barrier"]
