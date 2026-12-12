"""The immutable Whetstone manifest and stable outcomes: write-once identity, first-field mismatch diagnostics, volatile
fields, internal consistency, every outcome label and reason code, redacted outcome records, and artifact identities."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from whetstone.manifest import (
    NON_IDENTITY_FIELDS,
    WhetstoneManifest,
    WhetstoneManifestMismatch,
    base_artifact,
    first_difference,
    load_manifest,
    open_manifest,
)
from whetstone.types import (
    AGENT_OUTCOMES,
    EXCLUDED_OUTCOMES,
    ArtifactIdentity,
    IdentityMismatch,
    Outcome,
    OutcomeRecord,
    agent_denominator,
    check_reason_code,
    m0_run_id,
    redact,
)

ROOT = Path(__file__).resolve().parent.parent
REFUSALS = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "contract" / "refusals.json").read_text())


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    from plumbline.suite import load_suite
    from whetstone.eval.baselines import M0Declaration, build_cohort_run
    from whetstone.holdouts import load_gate, load_holdout
    from whetstone.profiles import load_lock

    suite, lock, holdout, gate = load_suite(), load_lock(), load_holdout(), load_gate()
    declaration = M0Declaration("t4", "wide", "pinned", ("wp_lin_status_01",), trials=2)
    root = tmp_path_factory.mktemp("manifest")
    serving = {"per_slot_context": 16384, "total_slots": 2, "total_context": 32768, "kv_cache": "q8_0"}
    runs = {cohort_id: build_cohort_run(declaration, cohort_id, suite=suite, lock=lock, holdout=holdout, gate=gate,
                                        root=root / cohort_id, block_size=2, serving=serving,
                                        scheduler={"episode_workers": 2}, evidence_class="cpu_control",
                                        code={"identity": "manifest-tests"})
            for cohort_id in ("base4b-grammar", "base8b-nothink-grammar", "base8b-think-nogrammar")}
    return root, runs, lock


def test_the_manifest_pins_every_identity_and_links_the_plumbline_experiment(built):
    root, runs, lock = built
    run = runs["base4b-grammar"]
    manifest = run.manifest
    assert manifest.version == 1 and manifest.phase == "m0" and manifest.evidence_class == "cpu_control"
    assert manifest.model == lock.model_identity("base4b").as_dict()
    assert manifest.artifact == base_artifact(lock.model_identity("base4b")).as_dict()
    assert manifest.artifact["kind"] == "base_gguf" and manifest.adapters == ()
    assert manifest.quantization == {"training": None, "serving": "Q4_K_M"}
    assert manifest.tokenizer["renderer"] == "non_thinking_guard" and manifest.protocol == "qwen3"
    assert manifest.lock == {"file_sha256": lock.file_sha256, "sha256": lock.sha256}
    assert manifest.holdout["schema_holdout"] == ["sandbox.data_and_code", "store.refunds", "store.refusal_traps"]
    assert manifest.gate["gate_id"] == "whetstone_gate_v1"
    assert manifest.plumbline["experiment_sha256"] == run.experiment.sha256
    assert manifest.plumbline["model_sha256"] == run.experiment.model_sha256
    assert manifest.serving["total_context"] == manifest.serving["per_slot_context"] * manifest.serving["total_slots"]
    teacher = runs["base8b-nothink-grammar"].manifest
    assert teacher.tokenizer["renderer"] == "canonical" and teacher.generation == manifest.generation
    assert runs["base8b-think-nogrammar"].manifest.generation["agent"]["enable_thinking"] is True
    assert NON_IDENTITY_FIELDS == ("created_at", "local_root_slug")


def test_write_once_reopen_identically_and_ignore_volatile_fields(built, tmp_path):
    root, runs, lock = built
    manifest = runs["base4b-grammar"].manifest
    path = tmp_path / "whetstone.json"
    assert open_manifest(path, manifest) is manifest
    written = path.read_text()
    later = replace(manifest, created_at="2031-02-03T04:05:06+00:00", local_root_slug="elsewhere/run")
    assert open_manifest(path, later).sha256 == manifest.sha256 and path.read_text() == written
    assert load_manifest(path).sha256 == manifest.sha256


@pytest.mark.parametrize("edit", REFUSALS["manifest_edits"], ids=lambda edit: edit["field"])
def test_reopening_with_a_changed_identity_names_the_first_differing_field(built, tmp_path, edit):
    root, runs, lock = built
    manifest = runs["base4b-grammar"].manifest
    path = tmp_path / "whetstone.json"
    open_manifest(path, manifest)
    value = json.loads(json.dumps(manifest.as_dict()))
    target = value
    for part in edit["path"][:-1]:
        target = target[part]
    target[edit["path"][-1]] = edit["value"]
    with pytest.raises(WhetstoneManifestMismatch) as raised:
        open_manifest(path, WhetstoneManifest.from_dict(value))
    assert raised.value.field == edit["field"] and raised.value.reason_code == "unsupported:identity_mismatch"
    assert "new run id" in str(raised.value)


def test_a_different_model_or_cohort_is_a_different_run(built, tmp_path):
    root, runs, lock = built
    path = tmp_path / "whetstone.json"
    open_manifest(path, runs["base4b-grammar"].manifest)
    with pytest.raises(WhetstoneManifestMismatch) as raised:
        open_manifest(path, runs["base8b-nothink-grammar"].manifest)
    assert raised.value.field.startswith("artifact.")  # the first differing field in sorted order


def test_manifests_refuse_internal_inconsistency(built):
    root, runs, lock = built
    value = json.loads(json.dumps(runs["base4b-grammar"].manifest.as_dict()))

    def broken(**changes):
        data = json.loads(json.dumps(value))
        for path, item in changes.items():
            target = data
            parts = path.split("__")
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = item
        return data

    cases = {
        "total_context": broken(serving__total_context=1),
        "artifact.model_sha256": broken(artifact__model_sha256="0" * 64),
        "quantization": broken(quantization__training="Q4_K_M"),
        "thinking and grammar": broken(generation__agent__enable_thinking=True),
        "cohort's profile": broken(cohort__model_profile="qwen3"),
        "template": broken(tokenizer__template_sha256="1" * 64),
        "no adapter": broken(adapters=[{"adapter_id": "x"}]),
        "relative slug": broken(drive_record_slug="/content/drive"),
        "phase": broken(phase="training"),
    }
    for message, data in cases.items():
        with pytest.raises(ValueError, match=message):
            WhetstoneManifest.from_dict(data)
    with pytest.raises(ValueError, match="unexpected"):
        WhetstoneManifest.from_dict({**value, "resource_samples": []})
    with pytest.raises(ValueError, match="version"):
        WhetstoneManifest.from_dict({**value, "version": 2})


def test_first_difference_walks_sorted_keys_and_list_indices():
    assert first_difference({"a": 1, "b": {"c": [1, 2]}}, {"a": 1, "b": {"c": [1, 3]}}) == "b.c[1]"
    assert first_difference({"a": 1}, {"a": 1, "z": 2}) == "z"
    assert first_difference([1, 2], [1, 2, 3]) == "[2]"
    assert first_difference({"a": 1}, {"a": 1.0}) == "a"  # type changes are identity changes
    assert first_difference({"x": {"y": None}}, {"x": {"y": None}}) is None


def test_every_outcome_label_and_the_agent_denominator():
    assert {item.value for item in Outcome} == {
        "passed", "failed", "setup_failure", "unsupported", "ineligible", "did_not_fit", "not_run", "insufficient_data",
        "insufficient_evidence", "template_mismatch", "contaminated", "over_context", "mask_mapping_unavailable",
        "masked_empty", "unsafe_packing", "infrastructure", "infrastructure_retries_exhausted", "unknown_effects"}
    assert AGENT_OUTCOMES == {"passed", "failed", "setup_failure"} and not AGENT_OUTCOMES & EXCLUDED_OUTCOMES
    counts = agent_denominator(["passed", "failed", "infrastructure_retries_exhausted", "unknown_effects", "unsupported",
                                "setup_failure", "did_not_fit"])
    assert counts["passed"] == 1 and counts["agent_denominator"] == 3
    assert counts["excluded"] == {"did_not_fit": 1, "infrastructure_retries_exhausted": 1, "unknown_effects": 1,
                                  "unsupported": 1}
    with pytest.raises(ValueError):
        agent_denominator(["weird"])
    for code in ("unsupported:identity_mismatch", "did_not_fit:vram", "template_mismatch", "quarantined:unmapped_family"):
        assert check_reason_code(code) == code
    for code in ("Unsupported", "bogus:thing", "unsupported:" + "x" * 130, "unsupported: spaces"):
        with pytest.raises(ValueError):
            check_reason_code(code)


def test_outcome_records_are_bounded_redacted_and_secret_free():
    secret = "hf_" + "A" * 30
    record = OutcomeRecord.build("ws1-m0-x", "pl_0123", "infrastructure_retries_exhausted",
                                 "infrastructure_retries_exhausted:connection", secrets=(secret,),
                                 detail=f"connection refused for token {secret}", field="unit.outcome",
                                 source_hashes={"record": "a" * 64})
    assert secret not in json.dumps(record.as_dict()) and "[redacted]" in record.detail
    assert len(record.record_sha256) == 64 and record.source_hashes == {"record": "a" * 64}
    assert OutcomeRecord("ws1-m0-x", "u1", "passed", None).reason_code is None
    with pytest.raises(ValueError, match="stable reason code"):
        OutcomeRecord("ws1-m0-x", "u1", "unsupported", None)
    with pytest.raises(ValueError, match="starts with its own status"):
        OutcomeRecord("ws1-m0-x", "u1", "unsupported", "did_not_fit:vram")
    for leak in ("Authorization: Bearer abc", "token=abcdefgh1234", f"value {secret}", "HOME=/root\nPATH=/usr/bin",
                 "-----BEGIN RSA PRIVATE KEY-----"):
        with pytest.raises(ValueError, match="secret"):
            OutcomeRecord("ws1-m0-x", "u1", "failed", None, detail=leak)
    with pytest.raises(ValueError, match="SHA-256"):
        OutcomeRecord("ws1-m0-x", "u1", "failed", None, source_hashes={"record": "nothex"})
    assert redact("x" * 500) == "x" * 240


def test_artifact_identities_and_run_ids():
    model_sha = "c" * 64
    base = ArtifactIdentity("base:qwen3-4b-instruct-2507:q4_k_m", "base_gguf", model_sha, "Q4_K_M")
    assert base.adapter_id is None and len(base.sha256) == 64
    with pytest.raises(ValueError, match="no adapter"):
        ArtifactIdentity("base:x", "base_gguf", model_sha, "Q4_K_M", adapter_id="a", adapter_sha256="d" * 64)
    with pytest.raises(ValueError, match="adapter id"):
        ArtifactIdentity("lora:x", "peft_adapter", model_sha, "bf16")
    adapter = ArtifactIdentity("lora:x", "peft_adapter", model_sha, "bf16", adapter_id="ws4-main-r16",
                               adapter_sha256="d" * 64)
    assert adapter.sha256 != base.sha256
    assert m0_run_id("base4b-grammar", "t4", "wide", "pinned") == "ws1-m0-base4b-grammar-t4-wide"
    assert m0_run_id("base8b-think-nogrammar", "l4", "tall", "work_conserving") == "ws1-m0-base8b-think-nogrammar-l4-tall-wc"
    with pytest.raises(ValueError, match="never mixed"):
        m0_run_id("base4b-grammar", "t4", "wide", "both")
    with pytest.raises(ValueError, match="alias"):
        m0_run_id("small", "t4", "wide", "pinned")
    assert issubclass(WhetstoneManifestMismatch, IdentityMismatch)
