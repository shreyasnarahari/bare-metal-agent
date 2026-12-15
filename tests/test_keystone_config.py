"""Keystone part 1 configuration: strict JSON-subset YAML, declared overlays, closed schema by JSON Pointer, secret
rules, layer rules, config_hash, redacted lint, SecretResolver, targets and the additive lock."""

import json
import os
import pickle
import shutil
from pathlib import Path

import pytest

from keystone.cli import main as cli_main
from keystone.config import (
    BASE_CONFIG,
    PROFILES_DIR,
    SUPPORTED_PROFILES,
    SecretResolver,
    lint,
    load_config,
    load_targets,
    verify_lock,
)
from keystone.types import ConfigError

ROOT = Path(__file__).resolve().parents[1]
FAKE_TOKEN = "hf_" + "Q" * 34


def copy_config(tmp_path, edit=None, profile_edit=None):
    base = json.loads(BASE_CONFIG.read_text())
    if edit:
        edit(base)
    (tmp_path / "profiles").mkdir(exist_ok=True)
    for name in SUPPORTED_PROFILES:
        document = json.loads((PROFILES_DIR / f"{name}.yaml").read_text())
        if profile_edit:
            profile_edit(name, document)
        (tmp_path / "profiles" / f"{name}.yaml").write_text(json.dumps(document))
    path = tmp_path / "keystone.yaml"
    path.write_text(json.dumps(base))
    return path


def refusal(**options):
    with pytest.raises(ConfigError) as error:
        load_config(project_root=ROOT, **options)
    return error.value


def test_every_supported_profile_lints_with_a_stable_distinct_redacted_identity():
    hashes = {}
    for name in SUPPORTED_PROFILES:
        first, second = load_config(profile=name), load_config(profile=name)
        assert first.config_hash == second.config_hash and len(first.config_hash) == 64
        report = first.redacted()
        assert report["status"] == "ok" and report["profile"] == name and report["machine_paths"] == "excluded_from_config_hash"
        assert [stage["switchboard_role"] for stage in report["pipeline"]] == ["lead", "worker", "verifier"]
        hashes[name] = first.config_hash
    assert len(set(hashes.values())) == 3


def test_machine_paths_and_secret_locations_are_excluded_from_the_hash_but_semantics_are_not():
    base = load_config(profile="laptop-cpu")
    moved = load_config(profile="laptop-cpu", overrides={"/storage/local_root": "/somewhere/else"})
    assert moved.config_hash == base.config_hash and moved.get("/storage/local_root") == "/somewhere/else"
    tall = load_config(profile="laptop-cpu", overrides={"/context/shape": "tall", "/context/per_slot_context": 32768})
    assert tall.config_hash != base.config_hash
    secret_a = load_config(profile="laptop-cpu", overrides={"/secrets": [{"alias": "tenant_keys", "value_file": "/a/keys"}]})
    secret_b = load_config(profile="laptop-cpu", overrides={"/secrets": [{"alias": "tenant_keys", "value_file": "/b/keys"}]})
    assert secret_a.config_hash == secret_b.config_hash != base.config_hash
    assert "/a/keys" not in json.dumps(secret_a.redacted())


@pytest.mark.parametrize("text, code", [
    ('﻿{"schema_version": 1}', "byte_order_mark"),
    ('{"schema_version": 1, "schema_version": 1}', "not_strict_json_subset_yaml"),
    ('{"schema_version": NaN}', "not_strict_json_subset_yaml"),
    ("schema_version: 1\nprofile: &a base\n", "not_strict_json_subset_yaml"),
])
def test_non_strict_documents_are_refused_before_anything_else(tmp_path, text, code):
    path = copy_config(tmp_path)
    path.write_bytes(text.encode("utf-8"))
    assert refusal(base=path, profile="laptop-cpu").code == code


def test_unknown_and_missing_fields_fail_at_their_json_pointer_without_echoing_values(tmp_path):
    def unknown(document):
        document["runtime"]["surprise"] = "s3cret-value"
    error = refusal(base=copy_config(tmp_path, unknown), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("unknown_field", "/runtime/surprise") and "s3cret" not in str(error)

    def missing(document):
        del document["sampling"]["top_p"]
    (tmp_path / "m").mkdir()
    error = refusal(base=copy_config(tmp_path / "m", missing), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("missing_field", "/sampling/top_p")


def test_profiles_apply_only_declared_overlay_paths_and_unknown_or_unsupported_profiles_are_refused(tmp_path):
    assert refusal(profile="runpod").code == "unsupported_profile"
    assert refusal(profile="cloud-x").code == "unknown_profile"
    error = refusal(profile="laptop-cpu", overrides={"/model/alias": "other"})
    assert (error.code, error.pointer) == ("undeclared_override_path", "/model/alias")

    def sneaky(name, document):
        document["set"]["/registry/tools"] = ["kb_search"]
    error = refusal(base=copy_config(tmp_path, profile_edit=sneaky), profile="colab-dev")
    assert (error.code, error.pointer) == ("undeclared_overlay_path", "/registry/tools")
    assert lint(profile="runpod") == {"status": "invalid", "profile": "runpod", "code": "unsupported_profile",
                                      "pointer": "/profile", "message": "explicitly unsupported stretch work (not requested for part 1)"}


def test_inline_secrets_secret_looking_values_and_environment_references_are_refused(tmp_path):
    def inline(document):
        document["model"]["api_key"] = "x"
    error = refusal(base=copy_config(tmp_path, inline), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("inline_secret", "/model/api_key")
    error = refusal(profile="laptop-cpu", overrides={"/storage/local_root": f"/data/{FAKE_TOKEN}"})
    assert (error.code, error.pointer) == ("secret_like_value", "/storage/local_root") and FAKE_TOKEN not in str(error)
    for value in ("${HOME}/keystone", "$HOME/keystone", "env:KEYSTONE_ROOT"):
        assert refusal(profile="laptop-cpu", overrides={"/storage/local_root": value}).code == "environment_reference"
    # Ordinary words that merely contain credential prefixes are not secrets.
    assert load_config(profile="laptop-cpu", overrides={"/storage/local_root": "/data/disk-capacity-escalation"})


def test_layer_rules_name_the_disabled_or_missing_component(tmp_path):
    def configured(document):
        document["waypoint"] = {"planner": "planir", "repair": True}
    error = refusal(base=copy_config(tmp_path, configured), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("disabled_but_configured", "/waypoint")

    def enabled(document):
        document["layers"]["waypoint"] = True
    (tmp_path / "e").mkdir()
    error = refusal(base=copy_config(tmp_path / "e", enabled), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("missing_input", "/waypoint")

    def tracing(document):
        document["layers"]["telltale"] = False
        document["tracing"]["enabled"] = True
    (tmp_path / "t").mkdir()
    error = refusal(base=copy_config(tmp_path / "t", tracing), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("disabled_but_configured", "/tracing/enabled")
    error = refusal(profile="laptop-cpu", overrides={"/context/shape": "tall"})
    assert (error.code, error.pointer) == ("shape_context", "/context/per_slot_context")


def test_missing_declared_inputs_fail_at_lint_time(tmp_path):
    def moved(document):
        document["evaluation"]["suite"] = "evaluation/data/keystone_missing_v1/index.yaml"
    error = refusal(base=copy_config(tmp_path, moved), profile="laptop-cpu")
    assert (error.code, error.pointer) == ("missing_input", "/evaluation/suite")


def test_the_config_is_immutable_and_paths_resolve_against_the_project_root():
    config = load_config(profile="laptop-cpu")
    with pytest.raises(TypeError):
        config.document["runtime"]["slots"] = 9  # type: ignore[index]
    copy = config.data()
    copy["runtime"]["slots"] = 9
    assert config.get("/runtime/slots") == 1
    assert config.path("/lab/snapshots") == (ROOT / "evaluation" / "data" / "keystone_itops_v1" / "snapshots").resolve()


def test_the_secret_resolver_reads_private_files_server_side_and_never_serializes(tmp_path):
    secret = tmp_path / "tenant_keys"
    secret.write_text(FAKE_TOKEN + "\n")
    secret.chmod(0o600)
    resolver = SecretResolver({"tenant_keys": secret})
    assert resolver.resolve("tenant_keys") == FAKE_TOKEN
    assert FAKE_TOKEN not in repr(resolver) and FAKE_TOKEN not in json.dumps(resolver.as_dict())
    with pytest.raises(TypeError):
        pickle.dumps(resolver)
    with pytest.raises(ConfigError) as error:
        resolver.resolve("other")
    assert error.value.code == "unknown_secret_alias"
    if os.name == "posix":
        secret.chmod(0o644)
        with pytest.raises(ConfigError) as error:
            resolver.resolve("tenant_keys")
        assert error.value.code == "secret_file_permissions"
    config = load_config(profile="laptop-cpu", overrides={"/secrets": [{"alias": "tenant_keys", "value_file": str(secret)}]})
    assert SecretResolver.from_config(config).aliases == ("tenant_keys",)
    assert str(secret) not in json.dumps(config.redacted()) and str(secret) not in json.dumps(config.semantic())


def test_the_lint_command_prints_the_redacted_identity_and_exits_nonzero_on_refusal(capsys):
    assert cli_main(["config", "lint", "--profile", "laptop-cpu"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ok" and report["profile"] == "laptop-cpu" and len(report["config_sha256"]) == 64
    assert cli_main(["config", "lint", "--profile", "runpod"]) == 2
    assert json.loads(capsys.readouterr().out)["code"] == "unsupported_profile"
    assert cli_main(["config", "lint", "--profile", "laptop-cpu", "--set", '/runtime/affinity="work_conserving"']) == 0
    assert json.loads(capsys.readouterr().out)["affinity"] == "work_conserving"


def test_targets_are_pre_registered_targets_only_and_refuse_outcome_fields(tmp_path):
    document, digest = load_targets(ROOT / "evaluation" / "data" / "keystone_targets_v1.yaml")
    assert document["status"] == "targets_only" and len(digest) == 64
    assert document["targets"]["itops_pass_at_1"]["value"] == 0.85 and document["targets"]["itops_pass_hat_3"]["value"] == 0.70
    assert document["targets"]["slo"]["status"] == "not_run:slo_not_approved"
    assert set(document["missing_inputs"]) == {"day9_frozen_configuration", "telltale_slo_approval", "whetstone_artifact",
                                               "day1_live_baseline"}
    bad = json.loads((ROOT / "evaluation" / "data" / "keystone_targets_v1.yaml").read_text())
    bad["targets"]["itops_pass_at_1"]["observed"] = 0.9
    path = tmp_path / "targets.yaml"
    path.write_text(json.dumps(bad))
    with pytest.raises(ConfigError) as error:
        load_targets(path)
    assert (error.value.code, error.value.pointer) == ("outcome_in_targets", "/targets/itops_pass_at_1/observed")


def test_the_additive_lock_verifies_referenced_pins_and_refuses_drift(tmp_path):
    report = verify_lock(ROOT / "evaluation" / "locks" / "keystone.json")
    assert set(report["references"]) == {"whetstone_lock", "telltale_lock", "telltale_slo", "plumbline_lock"}
    for relative in ("evaluation/locks/keystone.json", "evaluation/locks/whetstone.json", "evaluation/locks/telltale.json",
                     "evaluation/data/telltale_slo_v1.yaml"):
        (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / relative, tmp_path / relative)
    lock = json.loads((tmp_path / "evaluation/locks/keystone.json").read_text())
    lock["references"]["whetstone_lock"]["pins"]["/models/teacher_gguf/llama_cpp"] = "b9999"
    (tmp_path / "evaluation/locks/keystone.json").write_text(json.dumps(lock))
    with pytest.raises(ConfigError) as error:
        verify_lock(tmp_path / "evaluation/locks/keystone.json", root=tmp_path)
    assert error.value.code == "unsupported:identity_mismatch"
    assert error.value.pointer == "/references/whetstone_lock/pins/models/teacher_gguf/llama_cpp"
