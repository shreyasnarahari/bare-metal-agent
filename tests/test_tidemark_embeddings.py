"""Embedding identities, vector encoding, the fake and hash providers, pinned-model checks, and the HF provider path.

No test downloads a model or needs a GPU: the HF provider is exercised with a tiny local stand-in model (when torch
is installed) and the real pinned model is verified only by the notebook's memory smoke.
"""

import hashlib
import json
import math
import sys
import types

import pytest

from tidemark.embeddings import (
    BGE_SMALL_EN_V15,
    EmbeddingConfigError,
    EmbeddingError,
    EmbeddingIdentity,
    EmbeddingProvider,
    FakeEmbeddingProvider,
    HashEmbedder,
    HFEmbeddingProvider,
    as_float32,
    check_model_files,
    check_provider,
    cosine,
    decode_vector,
    encode_vector,
)


def test_the_pinned_identity_matches_the_checked_repository_files():
    identity = BGE_SMALL_EN_V15
    assert (identity.model, identity.revision) == ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a")
    assert (identity.dimension, identity.pooling, identity.normalize, identity.max_seq_length) == (384, "cls", True, 512)
    assert identity.query_instruction == "Represent this sentence for searching relevant passages: "
    assert identity.document_instruction == "" and identity.device == "cpu" and identity.semantic is True
    assert dict(identity.files)["model.safetensors"] == "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"


def test_identity_hashes_change_with_every_setting_and_round_trip():
    base = BGE_SMALL_EN_V15
    assert EmbeddingIdentity.from_dict(json.loads(json.dumps(base.as_dict()))) == base
    assert base.sha256() == EmbeddingIdentity.from_dict(base.as_dict()).sha256()
    variants = [base.with_device("cuda")]
    for name, value in (("revision", "0" * 40), ("pooling", "mean"), ("normalize", False), ("query_instruction", ""),
                        ("max_seq_length", 256), ("padding", "max_length"), ("dimension", 768)):
        variants.append(EmbeddingIdentity(**{**base.as_dict(), "files": base.files, name: value}))
    assert len({variant.sha256() for variant in variants} | {base.sha256()}) == len(variants) + 1
    for bad in (dict(provider="hosted"), dict(pooling="max"), dict(dimension=0), dict(dimension=True), dict(revision=""),
                dict(device="tpu"), dict(dtype="float16")):
        with pytest.raises(EmbeddingConfigError):
            EmbeddingIdentity(**{**base.as_dict(), "files": base.files, **bad})


def test_vectors_are_little_endian_float32_with_dimension_checks():
    vector = [0.1, -2.5, 3.0]
    blob = encode_vector(vector, 3)
    assert len(blob) == 12 and blob[:4] == bytes.fromhex("cdcccc3d")
    assert decode_vector(blob, 3) == as_float32(vector) and as_float32(vector)[1] == -2.5
    for bad in ([1.0, 2.0], [1.0, float("nan"), 2.0], [math.inf, 0.0, 0.0]):
        with pytest.raises(EmbeddingError):
            encode_vector(bad, 3)
    with pytest.raises(EmbeddingConfigError):
        decode_vector(blob, 4)
    assert cosine([0.0, 0.0], [1.0, 0.0]) == 0.0 and cosine([1.0, 0.0], [2.0, 0.0]) == 1.0
    assert cosine([1.0, 0.0], [0.0, 3.0]) == 0.0 and cosine([3.0, 4.0], [3.0, 4.0], right_norm=5.0) == pytest.approx(1.0)


def test_the_fake_provider_serves_declared_vectors_only():
    provider = FakeEmbeddingProvider({"doc": [3.0, 4.0]}, queries={"q": [0.0, 2.0]})
    assert isinstance(provider, EmbeddingProvider)
    assert provider.embed_documents(["doc"]) == [as_float32([0.6, 0.8])] and provider.embed_query("q") == (0.0, 1.0)
    assert provider.embed_query("doc") == as_float32([0.6, 0.8])  # a query may reuse a document's vector
    with pytest.raises(EmbeddingError):
        provider.embed_documents(["unknown"])
    assert provider.identity.semantic is False and provider.identity.provider == "fake"
    other = FakeEmbeddingProvider({"doc": [4.0, 3.0]}, queries={"q": [0.0, 2.0]})
    assert other.identity.sha256() != provider.identity.sha256()
    with pytest.raises(EmbeddingConfigError):
        FakeEmbeddingProvider({"a": [1.0, 0.0], "b": [1.0]})
    with pytest.raises(EmbeddingConfigError):
        FakeEmbeddingProvider({})
    assert FakeEmbeddingProvider({}, dimension=3, queries={"q": [1, 0, 0]}).identity.dimension == 3


def test_the_hash_embedder_is_deterministic_and_labeled_non_semantic():
    first, second = HashEmbedder(64), HashEmbedder(64)
    texts = ["Ada bought a red bike", "Rui plays chess", ""]
    assert first.embed_documents(texts) == second.embed_documents(texts)
    assert first.identity.semantic is False and first.identity.provider == "hash-nonsemantic"
    bike, chess, empty = first.embed_documents(texts)
    assert cosine(first.embed_query("red bike"), bike) > cosine(first.embed_query("red bike"), chess)
    assert empty == tuple([0.0] * 64) and sum(value * value for value in bike) == pytest.approx(1.0, abs=1e-6)
    assert check_provider(first)["passed"] and check_provider(first)["semantic"] is False


def _snapshot(directory, *, pooling=None, modules=None, max_seq_length=512, hidden=384, weights=b"weights"):
    (directory / "1_Pooling").mkdir(parents=True)
    pooling = pooling or {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}
    (directory / "1_Pooling" / "config.json").write_text(json.dumps({"word_embedding_dimension": hidden, **pooling}))
    modules = modules if modules is not None else [{"type": "sentence_transformers.models.Transformer"},
                                                   {"type": "sentence_transformers.models.Pooling"},
                                                   {"type": "sentence_transformers.models.Normalize"}]
    (directory / "modules.json").write_text(json.dumps(modules))
    (directory / "sentence_bert_config.json").write_text(json.dumps({"max_seq_length": max_seq_length}))
    (directory / "config.json").write_text(json.dumps({"hidden_size": hidden}))
    (directory / "model.safetensors").write_bytes(weights)
    return EmbeddingIdentity(**{**BGE_SMALL_EN_V15.as_dict(),
                                "files": (("model.safetensors", hashlib.sha256(b"weights").hexdigest()),)})


def test_model_files_decide_pooling_normalization_and_length(tmp_path):
    identity = _snapshot(tmp_path / "ok")
    evidence = check_model_files(identity, tmp_path / "ok")
    assert evidence["pooling"] == "cls" and evidence["normalize"] is True and evidence["files"]["model.safetensors"]["verified"]
    cases = {
        "mean": dict(pooling={"pooling_mode_mean_tokens": True}),
        "two_modes": dict(pooling={"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}),
        "no_normalize": dict(modules=[{"type": "sentence_transformers.models.Pooling"}]),
        "length": dict(max_seq_length=256),
        "width": dict(hidden=768),
        "weights": dict(weights=b"tampered"),
    }
    for name, override in cases.items():
        _snapshot(tmp_path / name, **override)
        with pytest.raises(EmbeddingConfigError):
            check_model_files(identity, tmp_path / name)
    (tmp_path / "ok" / "modules.json").unlink()
    with pytest.raises(EmbeddingConfigError):
        check_model_files(identity, tmp_path / "ok")
    # The repository name never decides anything: a "bge"-named identity with mean pooling fails on CLS files.
    mean = EmbeddingIdentity(**{**identity.as_dict(), "files": identity.files, "pooling": "mean"})
    _snapshot(tmp_path / "cls")
    with pytest.raises(EmbeddingConfigError):
        check_model_files(mean, tmp_path / "cls")


def test_the_hf_provider_needs_an_hf_identity():
    with pytest.raises(EmbeddingConfigError):
        HFEmbeddingProvider(HashEmbedder(8).identity)


def test_the_hf_provider_pools_normalizes_prompts_and_batches_in_order(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    calls = {"tokenizer": [], "threads": []}

    class Tokenizer:
        def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
            calls["tokenizer"].append({"texts": list(texts), "padding": padding, "max_length": max_length})
            width = max(len(text.split()) for text in texts)
            ids = torch.zeros((len(texts), width), dtype=torch.long)
            mask = torch.zeros((len(texts), width), dtype=torch.long)
            for row, text in enumerate(texts):
                for column, word in enumerate(text.split()):
                    ids[row, column] = len(word)
                    mask[row, column] = 1

            class Batch(dict):
                def to(self, device):
                    return self

            return Batch(input_ids=ids, attention_mask=mask)

    class Model(torch.nn.Module):
        config = types.SimpleNamespace(hidden_size=4)

        def forward(self, input_ids, attention_mask):
            hidden = torch.stack([input_ids.float(), input_ids.float() * 2, torch.ones_like(input_ids.float()),
                                  attention_mask.float()], dim=-1)
            return types.SimpleNamespace(last_hidden_state=hidden)

    fake = types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda path: Tokenizer()),
                                 AutoModel=types.SimpleNamespace(from_pretrained=lambda path, **kw: Model()))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(torch, "set_num_threads", lambda count: calls["threads"].append(count))
    directory = tmp_path / "snap"
    identity = _snapshot(directory, hidden=4)
    identity = EmbeddingIdentity(**{**identity.as_dict(), "files": identity.files, "dimension": 4, "max_seq_length": 512,
                                    "query_instruction": "Q: ", "document_instruction": "D: "})
    provider = HFEmbeddingProvider(identity, local_dir=directory, threads=2, batch_size=2)
    assert calls["threads"] == [2] and provider.evidence["pooling"] == "cls"
    vectors = provider.embed_documents(["aa", "bbbb c", "ddd"])
    assert [call["texts"] for call in calls["tokenizer"]] == [["D: aa", "D: bbbb c"], ["D: ddd"]]
    assert all(call["padding"] == "longest" and call["max_length"] == 512 for call in calls["tokenizer"])
    expected = [2.0, 4.0, 1.0, 1.0]  # CLS token of "D:" (length 2), then normalized
    length = math.sqrt(sum(value * value for value in expected))
    assert vectors[0] == as_float32([value / length for value in expected]) and len(vectors) == 3
    assert provider.embed_query("x")[0] == pytest.approx(as_float32([value / length for value in expected])[0])
    assert calls["tokenizer"][-1]["texts"] == ["Q: x"] and provider.stats["texts"] == 4
    mean = EmbeddingIdentity(**{**identity.as_dict(), "files": identity.files, "pooling": "mean"})
    _snapshot(tmp_path / "mean", hidden=4, pooling={"pooling_mode_mean_tokens": True})
    pooled = HFEmbeddingProvider(mean, local_dir=tmp_path / "mean", batch_size=8).embed_documents(["aa bbbb"])[0]
    assert pooled != vectors[0] and check_provider(provider)["dimension"] == 4
