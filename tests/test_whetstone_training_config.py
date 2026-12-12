import pytest

from whetstone.training.config import ARMS, TARGETS, TrainingConfig, targets
from whetstone.training.data import check_row
from whetstone.eval.renderer_gate import cpu_pair
from whetstone.masks import build_labels
from whetstone.visualize import public_cases


@pytest.mark.parametrize("arm", ARMS)
def test_arms_are_declared_without_changing_schedule(arm):
    cfg = TrainingConfig("main", "l4", ARMS[arm].get("dtype", "bf16"), arm=arm).record()
    assert cfg["alpha"] == 32 and cfg["rank"] in (8, 32, 128)
    assert cfg["epochs"] == 2 and cfg["lr"] == 1e-4 and cfg["schedule"] == "cosine"
    assert cfg["modules_to_save"] == [] and cfg["max_length"] == 8192 and cfg["target_modules"] == "all-linear"
    assert cfg["batch"] * cfg["accumulation"] == 16


def test_smoke_identity_and_module_coverage():
    cfg = TrainingConfig("smoke", "t4", "fp16").record()
    assert (cfg["max_steps"], cfg["size"], cfg["source"], cfg["save_steps"]) == (50, 500, "public_only", 25)
    names = [f"model.layers.0.self_attn.{key}" for key in TARGETS]
    assert targets(names+["lm_head", "embed_tokens"], 1) == sorted(names)
    with pytest.raises(ValueError):
        targets(names[1:], 1)
    with pytest.raises(ValueError):
        TrainingConfig("main", "t4", "fp16", arm="lora-bf16")


def test_changed_labels_rejected():
    t, identity = cpu_pair()
    case = public_cases()[0]
    labels = build_labels(t, identity, **case)
    row = dict(case, input_ids=labels.input_ids, labels=labels.labels)
    check_row(row, t, identity)
    row["labels"][1] = 0
    with pytest.raises(ValueError, match="data_identity"):
        check_row(row, t, identity)
    with pytest.raises(ValueError, match="masked_empty"):
        check_row(dict(row, labels=[-100]*len(labels.input_ids)), t, identity)


def test_part_three_manifest_preserves_real_unpacked_shard_receipt(tmp_path):
    from whetstone.mix import data_manifest
    from whetstone.packing import PackingConfig, write_shards
    from whetstone.decontaminate import load_mix
    from whetstone.training.config import checked

    config = PackingConfig.from_declaration(load_mix())
    decision = {"packed": False, "sha256": "0"*64}
    shards = write_shards(tmp_path, "control", [dict(sample_id="a", input_ids=[1,2], labels=[-100,2])],
                          decision, config)
    receipt = {k: shards[k] for k in ("raw", "packed", "sha256")}
    manifest = data_manifest(public=None, teacher=None, templates={}, holdout={}, decontamination={"verdict":"zero"},
                             mixes=[], packing=decision, ledgers={}, shards=receipt, evidence_class="cpu_control")
    assert checked(manifest)["shards"] == receipt and receipt["packed"] is None
