from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from keystone.bundle.copy import sha256_file
from keystone.bundle.sbom import TrivyDriver, Waiver
from keystone.bundle.signing import CosignDriver, LockedBinary, ModelSigningDriver, SigningError


def fake_tool(tmp_path: Path, *, fail: bool = False) -> LockedBinary:
    tmp_path.mkdir(parents=True, exist_ok=True)
    script = tmp_path / "locked-tool"
    log = tmp_path / "argv.json"
    script.write_text(
        "#!/usr/bin/python3\n"
        "import json, os, sys\n"
        f"log = {str(log)!r}\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('fake-tool version 1.2.3')\n"
        "else:\n"
        "    json.dump(sys.argv[1:], open(log, 'w'))\n"
        f"    sys.exit({1 if fail else 0})\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return LockedBinary(script, sha256_file(script), "1.2.3")


def test_locked_binary_checks_digest_version_and_bounded_execution(tmp_path):
    binary = fake_tool(tmp_path)
    assert binary.run(["probe"]) == ""
    assert json.loads((tmp_path / "argv.json").read_text()) == ["probe"]
    (tmp_path / "locked-tool").write_text("#!/bin/sh\necho wrong\n")
    with pytest.raises(SigningError, match="digest"):
        LockedBinary(tmp_path / "locked-tool", binary.sha256, "1.2.3")


def test_model_signing_and_cosign_use_the_inspected_literal_interfaces(tmp_path):
    driver = ModelSigningDriver(fake_tool(tmp_path))
    model, private, signature = tmp_path / "model", tmp_path / "private", tmp_path / "model.sig"
    assert driver.sign_command(model, private, signature) == [
        "sign", "key", str(model), "--private_key", str(private), "--signature", str(signature)
    ]
    assert driver.verify_command(model, tmp_path / "public", signature) == [
        "verify", "key", str(model), "--public_key", str(tmp_path / "public"), "--signature", str(signature)
    ]
    assert "digest" not in driver.verify_command(model, tmp_path / "public", signature)
    cosign = CosignDriver(fake_tool(tmp_path / "cosign-dir"))
    payload, bundle = tmp_path / "MANIFEST.json", tmp_path / "MANIFEST.json.sig"
    command = cosign.verify_command(payload, tmp_path / "public", bundle)
    assert command[:3] == ["verify-blob", "--key", str(tmp_path / "public")]
    assert "--bundle" in command and "--insecure-ignore-tlog" in command


def test_failed_signing_leaves_no_signature(tmp_path):
    signature = tmp_path / "model.sig"
    signature.write_bytes(b"old")
    driver = ModelSigningDriver(fake_tool(tmp_path, fail=True))
    with pytest.raises(SigningError):
        driver.sign(tmp_path / "model", tmp_path / "private", signature)
    assert not signature.exists()


def test_offline_scan_never_treats_missing_or_stale_db_as_zero_cves(tmp_path):
    driver = TrivyDriver(fake_tool(tmp_path))
    from datetime import date

    assert driver.scan("image@sha256:" + "0" * 64, tmp_path / "scan.json", database={}, on=date(2026, 12, 15))["status"] == "unsupported"
    database = {"path": str(tmp_path / "missing"), "sha256": "0" * 64, "downloaded_on": "2026-12-01"}
    result = driver.scan("image@sha256:" + "0" * 64, tmp_path / "scan.json", database=database, on=date(2026, 12, 15))
    assert result["status"] == "unsupported" and result["reason"] == "scan_db_stale"
    assert Waiver("CVE-2026-1234", "package", "no exploit path", "reviewer", "2026-12-31").active(date(2026, 12, 15))


@pytest.mark.skipif(
    not os.environ.get("KEYSTONE_MODEL_SIGNING") or not shutil.which("openssl"),
    reason="isolated model-signing target and openssl are opt-in",
)
def test_real_model_signing_clean_verify_and_tamper(tmp_path):
    binary_path = Path(os.environ["KEYSTONE_MODEL_SIGNING"])
    pythonpath = os.environ.get("KEYSTONE_MODEL_SIGNING_PYTHONPATH")
    binary = LockedBinary(binary_path, sha256_file(binary_path), "1.1.1", pythonpath=Path(pythonpath) if pythonpath else None)
    private, public = tmp_path / "private.pem", tmp_path / "public.pem"
    subprocess.run(["openssl", "genpkey", "-algorithm", "EC", "-out", str(private), "-pkeyopt", "ec_paramgen_curve:P-256"], check=True, capture_output=True)
    subprocess.run(["openssl", "ec", "-in", str(private), "-pubout", "-out", str(public)], check=True, capture_output=True)
    model = tmp_path / "model"
    model.mkdir()
    payload = model / "tiny.bin"
    payload.write_bytes(b"tiny signed model\x00\xff")
    signature = tmp_path / "model.sig"
    driver = ModelSigningDriver(binary)
    driver.sign(model, private, signature)
    driver.verify(model, public, signature)
    payload.write_bytes(b"tampered")
    with pytest.raises(SigningError):
        driver.verify(model, public, signature)
