"""Audit retained evidence without importing the training stack."""
from toolsmith.evaluation.models import canonical_hash
from .checkpoints import latest
from .config import checked, read, require
from .validation import diagnostics, paired


def summarize(identity, seal, evidence):
    log = [r for r in seal["log"] if "loss" in r]
    require([row["step"] for row in log] == list(range(1, seal["step"] + 1)), "checkpoint_invalid")
    config = identity["config"]
    require(seal["step"] == identity["steps"], "checkpoint_invalid")
    if config["phase"] == "smoke":
        require(seal["step"] == 50 and 25 in evidence["resumed"] and identity["samples"] == 500, "checkpoint_invalid")
    blocking = diagnostics([row["loss"] for row in log])
    validation = None
    if config["phase"] == "main":
        require(canonical_hash([r["id"] for r in evidence["validation"]]) == identity["validation"], "validation_leakage")
        validation = paired(evidence["validation"], identity["held_out"])
        blocking += validation["blocking"]
    seconds = evidence["seconds"]
    require(seconds > 0 and evidence["tokens"] > 0, "invalid_measurement")
    return dict(status="completed", identity=identity, steps=seal["step"], seconds=seconds, blocking=blocking,
                checkpoint=seal["sha256"], adapter_sha256=seal["files"]["adapter_model.safetensors"][1],
                validation=validation, evidence_sha256=canonical_hash(evidence), peak_bytes=evidence["peak_bytes"],
                tokens_per_second=evidence["tokens"]/seconds, examples_per_second=evidence["examples"]/seconds,
                **evidence.get("tasks", {}))


def replay(root, expected=None):
    report = checked(read(root / "report.json"), "report_invalid")
    identity = read(root / "identity.json")
    require(expected is None or identity == expected)
    checkpoint = latest(root, identity)
    require(checkpoint is not None, "checkpoint_invalid")
    derived = summarize(identity, read(checkpoint / "seal.json"), read(root / "evidence.json"))
    require(report == dict(derived, sha256=canonical_hash(derived)), "report_invalid")
    return report
