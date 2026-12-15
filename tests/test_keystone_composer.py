"""Keystone part 1 composition: one explicit graph from one config and profile, identical component types and task
semantics across laptop-cpu and colab-dev, embedding identity rules, secrets never serialized, manifest identity with
first-difference diagnostics, and legacy behavior unchanged."""

import json
from pathlib import Path

import pytest

from keystone.composer import KeystoneResources, compose
from keystone.config import SecretResolver, load_config
from keystone.eval.gate import cpu_graph, fake_envelope
from keystone.manifest import ManifestMismatch, build_manifest, first_difference, open_manifest
from keystone.runtime import KeystoneRuntime
from keystone.types import ConfigError, EvidenceClass
from steadyhand.tools import build_registry as steadyhand_registry
from tidemark.embeddings import BGE_SMALL_EN_V15, FakeEmbeddingProvider, HashEmbedder

from keystone_support import suite

LEGACY_SCHEMA_SHA256 = steadyhand_registry().schemas_sha256()


def test_one_config_and_profile_build_the_whole_graph_with_exactly_twelve_tools(tmp_path):
    config = load_config(profile="laptop-cpu")
    graph = cpu_graph(config, tmp_path)
    assert len(graph.registry) == 12 and graph.registry.frozen
    assert graph.registry.names() == tuple(config.get("/registry/tools"))
    assert graph.pipeline.names == ("triage", "investigator", "scribe")
    assert graph.switchboard["stage_roles"] == {"triage": "lead", "investigator": "worker", "scribe": "verifier"}
    assert graph.whetstone["enabled"] and graph.whetstone["gguf_pin"]["file"] == "Qwen3-8B-Q4_K_M.gguf"
    assert graph.whetstone["adapter"] == "not_run:missing_whetstone_artifact"
    assert graph.telltale == {"enabled": True, "tracing": False, "guards": False, "slo": "not_run:slo_not_approved",
                              "day9_frozen_configuration": "not_run:missing_input"}
    assert graph.waypoint["enabled"] is False and graph.tidemark["memory"] == "disabled"
    assert graph.tidemark["embedding_status"] == "cpu_control_nonsemantic_substitute"


def test_laptop_and_colab_profiles_produce_the_same_component_types_and_task_semantics(tmp_path):
    laptop = cpu_graph(load_config(profile="laptop-cpu"), tmp_path / "laptop")
    colab = cpu_graph(load_config(profile="colab-dev"), tmp_path / "colab", envelope=fake_envelope("NVIDIA L4"))
    assert laptop.component_types() == colab.component_types()
    assert laptop.semantics() == colab.semantics()
    assert laptop.config.config_hash != colab.config.config_hash
    assert laptop.runtime.identity()["capacity"]["status"] == "declared"
    assert colab.runtime.identity()["capacity"]["status"] == "fits"


def test_the_embedding_provider_must_match_the_pinned_identity_outside_cpu_controls(tmp_path):
    config = load_config(profile="laptop-cpu")
    runtime = KeystoneRuntime.from_config(config)
    live = KeystoneResources(runtime=runtime, embedding=HashEmbedder(64), cache_root=tmp_path, evidence_class=EvidenceClass.LIVE)
    with pytest.raises(ConfigError) as error:
        compose(config, live, SecretResolver({}))
    assert (error.value.code, error.value.pointer) == ("embedding_identity_mismatch", "/embedding")
    semantic_fake = FakeEmbeddingProvider({"x": [1.0, 0.0]})
    assert semantic_fake.identity.semantic is False  # fakes are non-semantic; accepted only in cpu_control
    graph = compose(config, KeystoneResources(runtime=runtime, embedding=semantic_fake, cache_root=tmp_path),
                    SecretResolver({}))
    assert graph.tidemark["embedding"] == BGE_SMALL_EN_V15.sha256()


def test_compose_takes_every_dependency_as_a_parameter_and_refuses_missing_inputs(tmp_path):
    config = load_config(profile="laptop-cpu", overrides={"/secrets": [{"alias": "tenant_keys", "value_file": "/x"}]})
    resources = KeystoneResources(runtime=KeystoneRuntime.from_config(config), embedding=HashEmbedder(64), cache_root=tmp_path)
    with pytest.raises(ConfigError) as error:
        compose(config, resources, SecretResolver({}))
    assert (error.value.code, error.value.pointer) == ("missing_input", "/secrets")
    with pytest.raises(ConfigError):
        compose(config, KeystoneResources(runtime=object(), embedding=HashEmbedder(64), cache_root=tmp_path),  # type: ignore[arg-type]
                SecretResolver({"tenant_keys": "/x"}))
    graph = compose(config, resources, SecretResolver({"tenant_keys": tmp_path / "keys"}))
    identity = json.dumps(graph.identity())
    assert "tenant_keys" not in identity or "value_file" not in identity
    assert str(tmp_path) not in identity


def test_detected_profiles_need_a_fitted_capacity_plan(tmp_path):
    config = load_config(profile="colab-dev")
    with pytest.raises(Exception) as error:
        KeystoneRuntime.from_config(config)
    assert getattr(error.value, "code", None) == "did_not_fit"


def test_the_manifest_pins_identities_and_names_the_first_differing_field(tmp_path):
    graph = cpu_graph(load_config(profile="laptop-cpu"), tmp_path)
    manifest = build_manifest(graph, run_id="r", suite=suite(), unit_ids=["ksu_" + "0" * 24], targets_sha256="a" * 64,
                              lock_sha256="b" * 64, evidence_class="cpu_control", approval_mode="scripted", split="development")
    assert manifest["version"] == 1 and manifest["config_sha256"] == graph.config.config_hash
    assert manifest["registry"]["tools"] == list(graph.registry.names()) and manifest["suite"]["heldout"] == 24
    stored, created = open_manifest(tmp_path / "run", manifest)
    assert created and open_manifest(tmp_path / "run", manifest) == (stored, False)
    changed = {**manifest, "model": {**manifest["model"], "alias": "other"}}
    with pytest.raises(ManifestMismatch) as error:
        open_manifest(tmp_path / "run", changed)
    assert error.value.pointer == "/model/alias"
    assert first_difference({"units": ["a", "b"]}, {"units": ["a"]}) == "/units/1"


def test_composition_leaves_legacy_registries_and_payloads_unchanged(tmp_path):
    cpu_graph(load_config(profile="laptop-cpu"), tmp_path)
    assert steadyhand_registry().schemas_sha256() == LEGACY_SCHEMA_SHA256
    from steadyhand.security import STORE_TOOLS, store_task_policy

    assert len(STORE_TOOLS) == 10 and store_task_policy().tools == tuple(sorted(STORE_TOOLS))
    from waypoint.types import Mode, Purpose

    assert "keystone" not in {mode.value for mode in Mode} and "keystone" not in {purpose.value for purpose in Purpose}


def test_importing_keystone_has_no_side_effects():
    import importlib
    import sys

    before = set(sys.modules)
    module = importlib.reload(importlib.import_module("keystone"))
    assert module.__version__ and module.PHASE == "part_2_offline_tenant_lifecycle"
    assert not {name for name in set(sys.modules) - before if name.startswith(("keystone.", "torch", "transformers"))}
