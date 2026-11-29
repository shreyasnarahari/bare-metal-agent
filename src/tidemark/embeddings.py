"""Embedding identities, the provider protocol, and the providers long-term memory may use.

A vector is only comparable with vectors made by the same model, revision,
pooling, prompts, normalization, dtype, length limit, padding, and device.
``EmbeddingIdentity`` names all of them and its ``sha256`` labels every stored
vector; the memory store refuses a query or a write whose identity differs
from the one its configuration pins.

Providers:

- ``HFEmbeddingProvider``: the real local model through the existing Colab
  stack (``AutoTokenizer``/``AutoModel``, no ``sentence-transformers``). It
  downloads one pinned revision, checks the downloaded weights against pinned
  SHA-256 digests, and checks the repository's own pooling, normalization,
  and length files against the identity before it embeds anything; nothing is
  inferred from the model name. It runs on CPU by default, so the agent GGUF
  stays the only large model on the GPU.
- ``FakeEmbeddingProvider``: declared vectors for exact texts. Unit tests use
  it to check arithmetic; its scores are never a retrieval-quality claim.
- ``HashEmbedder``: deterministic token-hash vectors for smoke fixtures. It is
  labeled non-semantic (``identity.semantic`` is false) and excluded from
  recall claims.

Vectors are tuples of Python floats that are exactly representable as
float32, stored as little-endian float32 blobs (``encode_vector``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

Vector = tuple[float, ...]
VECTOR_DTYPE = "float32le"
POOLINGS = ("cls", "mean", "declared", "hash")
PROVIDERS = ("hf-local", "fake", "hash-nonsemantic")
DEVICES = ("cpu", "cuda")


class EmbeddingError(Exception):
    """An embedding could not be produced."""


class EmbeddingConfigError(EmbeddingError):
    """The model files, dimension, or settings disagree with the pinned identity."""


@dataclass(frozen=True)
class EmbeddingIdentity:
    """Everything that can change an embedding's numbers. Hashed into every stored vector and run manifest."""

    provider: str
    model: str
    revision: str
    dimension: int
    pooling: str
    normalize: bool
    query_instruction: str
    document_instruction: str
    max_seq_length: int
    dtype: str = "float32"
    device: str = "cpu"
    padding: str = "longest"
    semantic: bool = True
    files: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.provider not in PROVIDERS:
            raise EmbeddingConfigError(f"unknown embedding provider {self.provider!r}")
        if self.pooling not in POOLINGS or self.device not in DEVICES or self.dtype != "float32":
            raise EmbeddingConfigError("pooling, device, or dtype is not supported")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or not 1 <= self.dimension <= 8192:
            raise EmbeddingConfigError("dimension must be an integer between 1 and 8192")
        if not self.model or not self.revision:
            raise EmbeddingConfigError("an embedding identity needs a model and a revision")
        object.__setattr__(self, "files", tuple((str(name), str(digest)) for name, digest in self.files))

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["files"] = [list(item) for item in self.files]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EmbeddingIdentity:
        data = dict(value)
        data["files"] = tuple(tuple(item) for item in data.get("files", ()))
        return cls(**data)

    def sha256(self) -> str:
        return hashlib.sha256(_canonical(self.as_dict()).encode("utf-8")).hexdigest()

    def with_device(self, device: str) -> EmbeddingIdentity:
        """The same model on another device: a different identity (and a separate manifest)."""
        return EmbeddingIdentity(**{**self.as_dict(), "files": self.files, "device": device})


# BAAI/bge-small-en-v1.5, checked against the repository at this revision (MIT license):
# 1_Pooling/config.json sets pooling_mode_cls_token (CLS pooling, dimension 384); modules.json ends in a Normalize
# module; sentence_bert_config.json sets max_seq_length 512; the model card gives the retrieval query instruction
# below and says passages take no instruction.
BGE_SMALL_EN_V15 = EmbeddingIdentity(
    provider="hf-local",
    model="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    dimension=384,
    pooling="cls",
    normalize=True,
    query_instruction="Represent this sentence for searching relevant passages: ",
    document_instruction="",
    max_seq_length=512,
    files=(("model.safetensors", "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"),),
)
# The files a snapshot download needs (no pytorch_model.bin, no ONNX).
HF_ALLOW_PATTERNS = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
    "modules.json", "sentence_bert_config.json", "1_Pooling/config.json", "model.safetensors",
)


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def identity(self) -> EmbeddingIdentity: ...

    def embed_documents(self, texts: Sequence[str]) -> Sequence[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


# Vector encoding and exact similarity


def encode_vector(vector: Sequence[float], dimension: int) -> bytes:
    """Little-endian float32 bytes. The length and every value are checked."""
    if len(vector) != dimension:
        raise EmbeddingConfigError(f"vector has {len(vector)} values, expected {dimension}")
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values):
        raise EmbeddingError("vector values must be finite")
    return struct.pack(f"<{dimension}f", *values)


def decode_vector(blob: bytes, dimension: int) -> Vector:
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) != 4 * dimension:
        raise EmbeddingConfigError(f"vector blob is not {dimension} float32 values")
    return struct.unpack(f"<{dimension}f", bytes(blob))


def as_float32(vector: Sequence[float]) -> Vector:
    """The vector exactly as storage keeps it (each value rounded to float32)."""
    return decode_vector(encode_vector(vector, len(vector)), len(vector))


def norm(vector: Sequence[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def cosine(left: Sequence[float], right: Sequence[float], *, right_norm: float | None = None) -> float:
    """Exact cosine similarity in fixed element order; 0.0 when either vector is all zeros."""
    left_norm = norm(left)
    right_norm = norm(right) if right_norm is None else right_norm
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(left, right, strict=True)) / (left_norm * right_norm)


def _l2_normalized(values: Sequence[float]) -> list[float]:
    length = norm(values)
    return [value / length for value in values] if length else [0.0 for _ in values]


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


# Test and smoke providers


class FakeEmbeddingProvider:
    """Declared vectors for exact texts (documents, and optionally separate queries). Arithmetic only.

    The identity's revision is a hash of the declared table, so two fakes with
    different vectors are never mixed in one store.
    """

    def __init__(self, documents: Mapping[str, Sequence[float]], *, queries: Mapping[str, Sequence[float]] | None = None,
                 dimension: int | None = None, name: str = "fake-declared", normalize: bool = True) -> None:
        tables = {"documents": dict(documents), "queries": dict(queries or {})}
        first = next(iter(tables["documents"].values()), None) or next(iter(tables["queries"].values()), None)
        dimension = dimension or (len(first) if first is not None else 0)
        if not dimension:
            raise EmbeddingConfigError("a fake provider needs at least one declared vector or a dimension")
        self._tables = {
            kind: {text: as_float32(_l2_normalized(vector) if normalize else vector) for text, vector in table.items()}
            for kind, table in tables.items()
        }
        for table in self._tables.values():
            for vector in table.values():
                if len(vector) != dimension:
                    raise EmbeddingConfigError("every declared vector must have the same dimension")
        digest = hashlib.sha256(_canonical({kind: {text: list(vector) for text, vector in sorted(table.items())}
                                            for kind, table in self._tables.items()}).encode()).hexdigest()
        self._identity = EmbeddingIdentity(
            provider="fake", model=name, revision=digest, dimension=dimension, pooling="declared", normalize=normalize,
            query_instruction="", document_instruction="", max_seq_length=0, semantic=False,
        )
        self.calls = {"documents": 0, "queries": 0}

    @property
    def identity(self) -> EmbeddingIdentity:
        return self._identity

    def _lookup(self, kind: str, text: str) -> Vector:
        vector = self._tables[kind].get(text)
        if vector is None and kind == "queries":
            vector = self._tables["documents"].get(text)
        if vector is None:
            raise EmbeddingError(f"no declared {'document' if kind == 'documents' else 'query'} vector for {text[:80]!r}")
        return vector

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        self.calls["documents"] += 1
        return [self._lookup("documents", text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        self.calls["queries"] += 1
        return self._lookup("queries", text)


_TOKEN = re.compile(r"[^\W_]+")


class HashEmbedder:
    """Signed token-hash bag of words, L2-normalized. Deterministic and NON-SEMANTIC: plumbing only.

    Shared words make texts similar; synonyms and paraphrases do not. Never
    report its recall as a retrieval result.
    """

    def __init__(self, dimension: int = 64) -> None:
        self._identity = EmbeddingIdentity(
            provider="hash-nonsemantic", model="tidemark-token-hash", revision="v1", dimension=dimension, pooling="hash",
            normalize=True, query_instruction="", document_instruction="", max_seq_length=0, semantic=False,
        )

    @property
    def identity(self) -> EmbeddingIdentity:
        return self._identity

    def _vector(self, text: str) -> Vector:
        values = [0.0] * self._identity.dimension
        for token in _TOKEN.findall(text.casefold()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self._identity.dimension
            values[index] += 1.0 if digest[4] & 1 else -1.0
        return as_float32(_l2_normalized(values))

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> Vector:
        return self._vector(text)


# The real local model


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_model_files(identity: EmbeddingIdentity, directory: str | Path, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Compare a downloaded snapshot's own configuration files (and pinned digests) with ``identity``.

    Pooling comes from ``1_Pooling/config.json``, normalization from
    ``modules.json``, the length limit from ``sentence_bert_config.json``, and
    the width from ``config.json``. Any disagreement raises
    ``EmbeddingConfigError``; nothing is inferred from the repository name.
    """
    directory = Path(directory)

    def read(name: str) -> Any:
        path = directory / name
        if not path.is_file():
            raise EmbeddingConfigError(f"{identity.model}@{identity.revision} has no {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    pooling_file = read("1_Pooling/config.json")
    modes = {mode: bool(pooling_file.get(f"pooling_mode_{mode}")) for mode in
             ("cls_token", "mean_tokens", "max_tokens", "mean_sqrt_len_tokens")}
    declared = [mode for mode, enabled in modes.items() if enabled]
    pooling = {"cls_token": "cls", "mean_tokens": "mean"}.get(declared[0]) if len(declared) == 1 else None
    modules = read("modules.json")
    normalize = any(str(module.get("type", "")).endswith(".Normalize") for module in modules)
    max_seq_length = read("sentence_bert_config.json").get("max_seq_length")
    hidden_size = read("config.json").get("hidden_size")
    evidence = {
        "pooling": pooling, "pooling_modes": modes, "normalize": normalize, "max_seq_length": max_seq_length,
        "hidden_size": hidden_size, "word_embedding_dimension": pooling_file.get("word_embedding_dimension"),
        "files": {},
    }
    problems = []
    if pooling != identity.pooling:
        problems.append(f"pooling {pooling!r} != {identity.pooling!r}")
    if normalize != identity.normalize:
        problems.append(f"normalize {normalize} != {identity.normalize}")
    if max_seq_length != identity.max_seq_length:
        problems.append(f"max_seq_length {max_seq_length} != {identity.max_seq_length}")
    if hidden_size != identity.dimension or evidence["word_embedding_dimension"] != identity.dimension:
        problems.append(f"dimension {hidden_size}/{evidence['word_embedding_dimension']} != {identity.dimension}")
    for name, expected in identity.files:
        path = directory / name
        if not path.is_file():
            problems.append(f"missing {name}")
            continue
        actual = _sha256_file(path) if verify_hashes else None
        evidence["files"][name] = {"bytes": path.stat().st_size, "sha256": actual, "verified": verify_hashes}
        if verify_hashes and actual != expected:
            problems.append(f"{name} sha256 {actual} != pinned {expected}")
    if problems:
        raise EmbeddingConfigError(f"{identity.model}@{identity.revision}: " + "; ".join(problems))
    return evidence


class HFEmbeddingProvider:
    """The pinned local model on CPU (or a separately probed GPU identity).

    Texts are embedded in fixed chunks of ``batch_size`` in the given order,
    with padding to the longest text of the chunk, truncation at the pinned
    length, the documented query/document prompts, the pooling the repository
    declares, and L2 normalization. One forward pass runs at a time.
    ``batch_size`` and ``threads`` are runtime settings (recorded in the
    embedding profile, admitted only after the serial differential check);
    they are not part of the identity.
    """

    def __init__(self, identity: EmbeddingIdentity = BGE_SMALL_EN_V15, *, cache_dir: str | Path | None = None,
                 token: str | None = None, local_dir: str | Path | None = None, threads: int | None = None,
                 batch_size: int = 16, verify_hashes: bool = True) -> None:
        if identity.provider != "hf-local":
            raise EmbeddingConfigError("HFEmbeddingProvider needs an hf-local identity")
        import torch
        from transformers import AutoModel, AutoTokenizer

        started = time.perf_counter()
        if local_dir is None:
            from huggingface_hub import snapshot_download

            local_dir = snapshot_download(identity.model, revision=identity.revision, cache_dir=cache_dir, token=token,
                                          allow_patterns=list(HF_ALLOW_PATTERNS))
        self.directory = Path(local_dir)
        self.evidence = check_model_files(identity, self.directory, verify_hashes=verify_hashes)
        if identity.device == "cuda" and not torch.cuda.is_available():
            raise EmbeddingConfigError("a cuda embedding identity needs a visible GPU")
        self._torch = torch
        self._identity = identity
        self.batch_size = int(batch_size)
        self.set_threads(threads)
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.directory))
        self._model = AutoModel.from_pretrained(str(self.directory), dtype=torch.float32, use_safetensors=True)
        self._model.eval().to(identity.device)
        if int(self._model.config.hidden_size) != identity.dimension:
            raise EmbeddingConfigError(f"loaded hidden size {self._model.config.hidden_size} != {identity.dimension}")
        self._lock = threading.Lock()
        self.load_s = time.perf_counter() - started
        self.stats = {"texts": 0, "batches": 0, "embed_s": 0.0}

    @property
    def identity(self) -> EmbeddingIdentity:
        return self._identity

    def set_threads(self, threads: int | None) -> None:
        """Torch intra-op threads for this process (llama-server runs in its own process with its own threads)."""
        self.threads = threads
        if threads:
            self._torch.set_num_threads(int(threads))

    def _embed(self, texts: Sequence[str]) -> list[Vector]:
        torch, identity = self._torch, self._identity
        vectors: list[Vector] = []
        with self._lock:
            started = time.perf_counter()
            for start in range(0, len(texts), max(1, self.batch_size)):
                chunk = list(texts[start:start + max(1, self.batch_size)])
                encoded = self._tokenizer(chunk, padding="longest", truncation=True, max_length=identity.max_seq_length,
                                          return_tensors="pt").to(identity.device)
                with torch.inference_mode():
                    hidden = self._model(**encoded).last_hidden_state
                    if identity.pooling == "cls":
                        pooled = hidden[:, 0]
                    else:
                        mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    if identity.normalize:
                        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.extend(as_float32(row) for row in pooled.float().cpu().tolist())
                self.stats["batches"] += 1
            self.stats["texts"] += len(texts)
            self.stats["embed_s"] += time.perf_counter() - started
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._embed([self._identity.document_instruction + text for text in texts])

    def embed_query(self, text: str) -> Vector:
        return self._embed([self._identity.query_instruction + text])[0]


def check_provider(provider: EmbeddingProvider, *, probe: str = "Tidemark embedding probe.") -> dict[str, Any]:
    """Embed one probe and check its dimension and norm against the identity (the smoke's first check)."""
    identity = provider.identity
    started = time.perf_counter()
    document = provider.embed_documents([probe])[0]
    query = provider.embed_query(probe)
    elapsed = time.perf_counter() - started
    lengths = [norm(document), norm(query)]
    passed = len(document) == len(query) == identity.dimension and (
        not identity.normalize or all(abs(length - 1.0) < 1e-3 for length in lengths))
    return {"identity_sha256": identity.sha256(), "dimension": len(document), "norms": [round(x, 6) for x in lengths],
            "query_document_cosine": round(cosine(document, query), 6), "elapsed_s": round(elapsed, 6),
            "semantic": identity.semantic, "passed": passed}


__all__ = [
    "BGE_SMALL_EN_V15",
    "EmbeddingConfigError",
    "EmbeddingError",
    "EmbeddingIdentity",
    "EmbeddingProvider",
    "FakeEmbeddingProvider",
    "HF_ALLOW_PATTERNS",
    "HFEmbeddingProvider",
    "HashEmbedder",
    "VECTOR_DTYPE",
    "Vector",
    "as_float32",
    "check_model_files",
    "check_provider",
    "cosine",
    "decode_vector",
    "encode_vector",
    "norm",
]
