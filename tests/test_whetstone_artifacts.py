"""Artifact identity: adapter tensor/target/rank/dtype/finite checks, safetensors bounds, manifest sealing and
verification, content-derived ids, and refusal of blocked or edited training sources."""

import json
import struct
from pathlib import Path

import pytest

from whetstone.artifacts import (ArtifactError, adapter_label, artifact_id, inspect_adapter, safetensors_header,
                                 seal_manifest, source_identity, training_source, verify_artifact)
from whetstone.eval.export_gate import CONFIG, adapter_tensors, training_run, write_adapter, write_safetensors

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "artifacts" / "cases.json").read_text())


def test_the_fixture_config_is_the_gate_config():
    assert CASES["config"] == CONFIG


def test_an_exact_adapter_is_inventoried_without_a_learning_library(tmp_path):
    record = inspect_adapter(write_adapter(tmp_path / "a"), CONFIG, rank=32, alpha=32)
    assert record["tensors"] == 2 * 2 * 7 and record["dtypes"] == ["F32"] and record["layers"] == 2
    assert record["targets"] == sorted(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    again = inspect_adapter(write_adapter(tmp_path / "b"), CONFIG, rank=32, alpha=32)
    assert again["inventory_sha256"] == record["inventory_sha256"]


def _tensors(**changes):
    tensors = adapter_tensors()
    for name, value in changes.items():
        tensors[name] = value
    return tensors


NAME = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"


@pytest.mark.parametrize(("options", "tensors", "code"), [
    ({"modules_to_save": ["lm_head"]}, None, "unsupported:tensor"),
    ({"use_dora": True}, None, "unsupported:tensor"),
    ({"use_rslora": True}, None, "unsupported:tensor"),
    ({"bias": "all"}, None, "unsupported:tensor"),
    ({"target_modules": ["q_proj", "v_proj"]}, None, "unsupported:tensor"),
    ({"target_modules": "all-linear"}, None, "unsupported:tensor"),
    ({"layers_to_transform": [0]}, None, "unsupported:tensor"),
    ({"r": 8}, None, "adapter_identity_mismatch"),
    ({"lora_alpha": 16}, None, "adapter_identity_mismatch"),
    ({"peft_type": "IA3"}, None, "adapter_identity_mismatch"),
    ({}, "embedding", "unsupported:tensor"),
    ({}, "missing", "unsupported:tensor"),
    ({}, "nan", "unsupported:tensor"),
    ({}, "inf", "unsupported:tensor"),
    ({}, "shape", "unsupported:tensor"),
])
def test_forbidden_adapters_are_refused_before_conversion(tmp_path, options, tensors, code):
    good = adapter_tensors()
    shape, raw = good[NAME]
    variants = {
        None: None,
        "embedding": _tensors(**{"base_model.model.lm_head.lora_A.weight": ([32, 8], b"\0" * 1024)}),
        "missing": {k: v for k, v in good.items() if ".layers.1.mlp.down_proj.lora_B" not in k},
        "nan": _tensors(**{NAME: (shape, struct.pack("<f", float("nan")) + raw[4:])}),
        "inf": _tensors(**{NAME: (shape, raw[:-4] + struct.pack("<f", float("inf")))}),
        "shape": _tensors(**{NAME: ([16, shape[1]], raw[: 16 * shape[1] * 4])}),
    }
    directory = write_adapter(tmp_path / "bad", options=options, tensors=variants[tensors])
    with pytest.raises(ArtifactError, match=code) as caught:
        inspect_adapter(directory, CONFIG, rank=32, alpha=32)
    assert caught.value.detail


def test_bf16_and_f16_non_finite_values_are_found(tmp_path):
    for dtype, bits in (("BF16", 0x7FC0), ("F16", 0x7E00)):
        tensors = {name: (shape, struct.pack("<H", 0) * (len(raw) // 4)) for name, (shape, raw) in adapter_tensors().items()}
        shape, raw = tensors[NAME]
        tensors[NAME] = (shape, struct.pack("<H", bits) + raw[2:])
        directory = tmp_path / dtype
        write_adapter(directory)
        write_safetensors(directory / "adapter_model.safetensors", tensors, dtype=dtype)
        with pytest.raises(ArtifactError, match="unsupported:tensor"):
            inspect_adapter(directory, CONFIG, rank=32, alpha=32)


def test_safetensors_headers_are_bounds_checked(tmp_path):
    path = tmp_path / "x.safetensors"
    write_safetensors(path, {"a": ([2], b"\0" * 8), "b": ([2], b"\0" * 8)})
    header, _, offset = safetensors_header(path)
    assert set(header) == {"a", "b"} and offset > 8
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ArtifactError, match="unsupported:tensor"):
        safetensors_header(path)
    text = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                       "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"\0" * 12)
    with pytest.raises(ArtifactError, match="unsupported:tensor"):
        safetensors_header(path)
    path.write_bytes(struct.pack("<Q", 1 << 40))
    with pytest.raises(ArtifactError, match="unsupported:tensor"):
        safetensors_header(path)


def _manifest(root, label="smoke-qlora", source=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "adapter.f16.gguf").write_bytes(b"GGUF fixture")
    from whetstone.artifacts import file_inventory

    return seal_manifest(row="lora-q4km", label=label, gpu="t4", source=source or {"run_id": "ws4-x", "adapter": {}},
                         base={"gguf": {"sha256": "a" * 64}}, conversion={"outtype": "f16"},
                         files=file_inventory(root, ["adapter.f16.gguf"]), evidence_class="cpu_control")


def test_manifests_seal_every_field_and_verify_every_file(tmp_path):
    root = tmp_path / "artifact"
    manifest = _manifest(root)
    (root / "manifest.json").write_text(json.dumps(manifest))
    assert verify_artifact(root) == manifest
    assert manifest["serving"]["alias"] == "whetstone-smoke-qlora-lora-q4km" and manifest["serving"]["scale"] == 1.0
    assert manifest["serving"]["max_lora_rank"] == 128 and manifest["status"] == "exported"
    (root / "adapter.f16.gguf").write_bytes(b"GGUF fixturf")
    with pytest.raises(ArtifactError, match="artifact_hash_mismatch"):
        verify_artifact(root)
    (root / "adapter.f16.gguf").unlink()
    with pytest.raises(ArtifactError, match="artifact_missing"):
        verify_artifact(root)
    (root / "adapter.f16.gguf").write_bytes(b"GGUF fixture")
    edited = dict(manifest, evidence_class="live")
    (root / "manifest.json").write_text(json.dumps(edited))
    with pytest.raises(ArtifactError, match="artifact_hash_mismatch"):
        verify_artifact(root)
    with pytest.raises(ArtifactError, match="artifact_missing"):
        verify_artifact(tmp_path / "absent")


def test_artifact_ids_come_from_semantic_content_never_the_alias(tmp_path):
    first = _manifest(tmp_path / "a", label="smoke-qlora")
    renamed = _manifest(tmp_path / "b", label="renamed")
    changed = _manifest(tmp_path / "c", source={"run_id": "ws4-y", "adapter": {}})
    assert first["artifact_id"] == renamed["artifact_id"] == artifact_id(first["semantic"])
    assert first["serving"]["alias"] != renamed["serving"]["alias"]
    assert changed["artifact_id"] != first["artifact_id"]
    with pytest.raises(ArtifactError):
        seal_manifest(row="lora-q4km", label="x", gpu="t4", source={}, base={}, conversion={}, files={},
                      evidence_class="estimated")


def test_training_sources_replay_and_refuse_blocked_or_edited_runs(tmp_path):
    run = training_run(tmp_path / "local", write_adapter(tmp_path / "adapter"), gpu="t4")
    source = training_source(run)
    assert source["run_id"] == "ws4-smoke-qlora-t4" and source["rank"] == 32 and source["method"] == "qlora"
    assert set(source["files"]) == {"adapter_config.json", "adapter_model.safetensors"}
    identity = source_identity(source, inspect_adapter(Path(source["checkpoint"]), CONFIG, rank=32, alpha=32))
    assert "checkpoint" not in identity and identity["adapter"]["tensors"] == 28
    report = json.loads((run / "report.json").read_text())
    (run / "report.json").write_text(json.dumps(dict(report, steps=49)))
    with pytest.raises(ArtifactError, match="adapter_identity_mismatch"):
        training_source(run)


def test_a_blocked_training_run_cannot_ship(tmp_path, monkeypatch):
    import whetstone.training.replay as replay

    run = training_run(tmp_path / "local", write_adapter(tmp_path / "adapter"), gpu="t4")
    original = replay.replay
    monkeypatch.setattr(replay, "replay", lambda root, expected=None: dict(original(root), blocking=["loss_spike"]))
    with pytest.raises(ArtifactError, match="training_blocked"):
        training_source(run)


def test_adapter_labels_follow_the_part_4_run_ids():
    assert adapter_label("ws4-main-qlora-r32-t4", "t4") == "main-qlora-r32"
    assert adapter_label("ws4-rank8-l4-wc", "l4") == "rank8-wc"
    with pytest.raises(ArtifactError):
        adapter_label("ws4-main-qlora-r32-l4", "t4")
