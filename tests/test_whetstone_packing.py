"""Part 3 packing: the fixed config, over-context before TRL, deterministic BFD over whole samples, no token loss,
position-ID resets and boundary labels, the attention isolation probe, the unpacked fallback, and verified shards."""

import json
import types
from pathlib import Path

import pytest

from whetstone.decontaminate import load_mix
from whetstone.eval.packing_gate import attention_gate, boundary_records, launch, run_packing_gate
from whetstone.eval.renderer_gate import cpu_pair
from whetstone.packing import (
    IGNORE, PackingConfig, PackingError, bfd_bins, check_bins, cu_seq_lens, over_context, pack, packing_decision,
    position_ids, render_samples, trl_pack_check, verify_shards, write_shards,
)


def sample(key, length, *, trained_first=False):
    ids = [(index * 7 + len(key)) % 50 + 1 for index in range(length)]
    labels = [IGNORE] * length
    labels[length // 2:] = ids[length // 2:]
    if trained_first:
        labels[0] = ids[0]
    return {"sample_id": key, "input_ids": ids, "labels": labels, "token_count": length, "source": "fixture",
            "source_id": key}


@pytest.fixture(scope="module")
def config():
    return PackingConfig.from_declaration(load_mix())


def test_the_config_is_fixed_and_refuses_truncating_or_unsafe_strategies():
    config = PackingConfig.from_declaration(load_mix())
    assert config.max_seq_length == 8192 and config.packing_strategy == "bfd" and config.padding_free
    for options, match in (({"packing_strategy": "bfd_split"}, "forbidden"), ({"packing_strategy": "wrapped"}, "forbidden"),
                           ({"max_seq_length": 16384}, "1..8192"), ({"attention_implementation": "sdpa"}, "padding-free")):
        with pytest.raises(PackingError, match=match):
            PackingConfig(**options)
    assert PackingConfig(padding_free=False, attention_implementation="sdpa").sha256 != config.sha256


def test_best_fit_decreasing_is_deterministic_over_whole_samples():
    lengths = [("a", 5), ("b", 4), ("c", 3), ("d", 3), ("e", 2), ("f", 2), ("g", 1)]
    sizes = dict(lengths)
    bins = bfd_bins(lengths, 8, seed="s")
    assert [[sizes[key] for key in item] for item in bins] == [[5, 3], [4, 3, 1], [2, 2]]  # best fit, oldest bin first
    assert sorted(key for item in bins for key in item) == sorted(sizes)
    assert bfd_bins(list(reversed(lengths)), 8, seed="s") == bfd_bins(lengths, 8, seed="s")
    with pytest.raises(PackingError, match="over-context rows never pack"):
        bfd_bins([("x", 9)], 8, seed="s")
    assert position_ids([3, 2]) == [0, 1, 2, 0, 1] and cu_seq_lens([3, 2]) == [0, 3, 5]


def test_packing_keeps_every_token_restarts_positions_and_never_trains_a_boundary(config):
    samples = [sample(f"s{index}", length) for index, length in enumerate((3000, 2500, 2000, 1800, 900, 120, 5))]
    bins, evidence = pack(samples, config)
    assert check_bins(bins, samples, config) == []
    assert evidence["tokens"] == sum(len(item["input_ids"]) for item in samples) and evidence["bins"] == len(bins) == 2
    assert all(sum(item["seq_lengths"]) <= 8192 for item in bins) and 0 <= evidence["padding_waste"] < 1
    for name, edit in (("token loss", lambda item: item["input_ids"].pop()),
                       ("position ids", lambda item: item["position_ids"].__setitem__(item["seq_lengths"][0], 5)),
                       ("first label", lambda item: item["labels"].__setitem__(item["seq_lengths"][0], 1)),
                       ("cu_seq_lens", lambda item: item["cu_seq_lens"].__setitem__(1, 7))):
        copy = json.loads(json.dumps(bins))
        edit(next(item for item in copy if len(item["seq_lengths"]) > 1))
        assert any(name.split()[0] in problem or "lengths disagree" in problem for problem in check_bins(copy, samples, config))
    with pytest.raises(PackingError, match="never duplicated"):
        pack(samples + samples[:1], config)
    trained = [sample("t0", 10), sample("t1", 10, trained_first=True)]
    assert any("first label" in problem for problem in check_bins(pack(trained, config)[0], trained, config))


def test_over_context_is_recorded_with_its_length_before_trl_and_never_truncated(config):
    kept, ledger = over_context([sample("ok", 8192), sample("long", 8193)], config)
    assert [item["sample_id"] for item in kept] == ["ok"]
    assert ledger == [{"sample_id": "long", "source": "fixture", "source_id": "long", "token_count": 8193, "limit": 8192,
                       "reason": "over_context"}]
    broken = dict(sample("bad", 4), token_count=5)
    with pytest.raises(PackingError, match="disagree"):
        over_context([broken], config)
    tokenizer, identity = cpu_pair()
    rendered = list(render_samples(boundary_records(), tokenizer, identity))
    long = [row for row in rendered if row.get("ledger") == "over_context"]
    assert [row["source_id"] for row in long] == ["overlength"] and long[0]["token_count"] > 8192
    assert all(row["labels"][0] == IGNORE for row in rendered if not row.get("ledger"))


def test_the_isolation_probe_separates_boundary_aware_from_leaky_attention():
    pytest.importorskip("torch")
    result = attention_gate()
    assert result["status"] == "checked" and result["boundary_aware"]["safe"] and not result["leaky"]["safe"]
    assert result["leaky"]["cross_sample_effect"] > result["leaky"]["tolerance"]


def test_without_a_passing_live_probe_and_trl_check_the_decision_is_the_explicit_unpacked_fallback(config):
    bins = {"bin_sha256": "b" * 64}
    cases = ((None, None, "unsafe_packing:attention_probe_not_run"),
             ({"status": "unavailable", "reason": "compute_capability_75_below_80"}, None,
              "unsafe_packing:compute_capability_75_below_80"),
             ({"status": "checked", "safe": False}, {"ok": True}, "unsafe_packing:cross_sample_attention"),
             ({"status": "checked", "safe": True}, {"ok": False, "reason": "trl_data_utils_mismatch"},
              "unsafe_packing:trl_data_utils_mismatch"))
    for probe, trl, reason in cases:
        decision = packing_decision(config, probe=probe, trl=trl, bins=bins, micro_batch=1, gradient_accumulation=8)
        assert not decision["packed"] and decision["reason"] == reason and decision["fallback"] == "unpacked (packing=False)"
        assert decision["packing"] is False and decision["bin_sha256"] is None
    packed = packing_decision(config, probe={"status": "checked", "safe": True, "backend": "flash_attention_2"},
                              trl={"ok": True}, bins=bins, micro_batch=1, gradient_accumulation=8)
    assert packed["packed"] and packed["bin_sha256"] == "b" * 64 and packed["attention_implementation"] == "flash_attention_2"
    assert packed["sha256"] != packing_decision(config, probe={"status": "checked", "safe": True}, trl={"ok": True},
                                                bins=bins, micro_batch=2, gradient_accumulation=8)["sha256"]


def test_trl_must_be_the_pinned_data_utils(tmp_path, config):
    fake = tmp_path / "data_utils.py"
    fake.write_text("# not the pinned TRL file\n")
    assert trl_pack_check(types.SimpleNamespace(__file__=str(fake)), [], config, {}) == {
        "ok": False, "reason": "trl_data_utils_mismatch"}


def test_shards_are_written_verified_and_bound_to_the_decision(tmp_path, config):
    samples = [sample("a", 30), sample("b", 20)]
    _, evidence = pack(samples, config)
    decision = packing_decision(config, probe={"status": "checked", "safe": True}, trl={"ok": True}, bins=evidence,
                                micro_batch=1, gradient_accumulation=8)
    shards = write_shards(tmp_path, "ws3-test", samples, decision, config)
    verify_shards(tmp_path, shards)
    assert shards["raw"]["rows"] == 2 and shards["packed"]["rows"] == 1 and shards["decision_sha256"] == decision["sha256"]
    unpacked = packing_decision(config, probe=None, trl=None, bins=evidence, micro_batch=1, gradient_accumulation=8)
    plain = write_shards(tmp_path / "plain", "ws3-test", samples, unpacked, config)
    assert plain["packed"] is None and plain["unpacked"] is True
    (tmp_path / shards["raw"]["path"]).write_text("{}\n")
    with pytest.raises(PackingError, match="shards.raw"):
        verify_shards(tmp_path, shards)
    stale = dict(decision, bin_sha256="0" * 64)
    with pytest.raises(PackingError, match="frozen packing decision"):
        write_shards(tmp_path / "stale", "ws3-test", samples, stale, config)


def test_the_cpu_packing_gate_and_the_isolated_worker_stays_not_run_without_its_environment(tmp_path):
    report = run_packing_gate()
    assert report["passed"] and report["decision"]["packed"] is False and report["live_results"] == "not_run"
    assert report["over_context"][0]["source_id"] == "overlength" and all(report["tampered_detected"].values())
    assert launch("packing", local=tmp_path, records=tmp_path, gpu="t4", env={}) == {
        "status": "not_run", "missing": ["WHETSTONE_TRAIN_PYTHON", "WHETSTONE_TOKENIZER_DIR"]}
    with pytest.raises(ValueError, match="corpus or packing"):
        launch("train", local=tmp_path, records=tmp_path, gpu="t4", env={"WHETSTONE_TRAIN_PYTHON": "x",
                                                                         "WHETSTONE_TOKENIZER_DIR": "y"})
