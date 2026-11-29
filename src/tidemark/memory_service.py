"""Shared embedding and indexing service, bounded writer queue, CPU autotune, and the GPU-embedding gate.

Memory work overlaps agent generation without changing results or operation
order:

- ``EmbeddingService``: one worker thread owns the one loaded model and takes
  requests from a bounded queue (a full queue blocks the submitter:
  backpressure, not unbounded RAM). Each request's texts are embedded in
  fixed chunks of the provider's batch size in the order given, so a vector
  depends only on its request's texts and the frozen batch size, never on
  timing. It satisfies ``EmbeddingProvider``, so stores and retrievers can
  use it directly.
- ``MemoryWriter``: one writer thread commits prepared writes and forgets in
  submission order, each in its own short transaction. Embeddings are
  computed before a write is queued, never inside a transaction.
- ``index_writes``: prepares a batch (chains allowed), embeds chunk ``i + 1``
  while chunk ``i`` commits, and returns receipts in input order.
- ``autotune_embedding``: measures Torch threads x batch size on a fixed
  workload. A candidate is admissible only if its vectors match the serial
  (batch size 1) vectors within tolerance and every probe query's exact
  top-k is identical; the fastest admissible candidate is frozen.
- ``gpu_embedding_decision``: an optional shared-GPU embedding is probed only
  with measured spare VRAM above the model, the margin, and reserved KV, and
  adopted only if measured throughput beats CPU by a declared factor.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .embeddings import EmbeddingIdentity, EmbeddingProvider, Vector, as_float32, cosine
from .memory_store import MemoryStore
from .memory_types import MemoryReceipt, MemoryStoreError, MemoryWrite, PreparedWrite

DEFAULT_BATCH_CANDIDATES = (1, 8, 16, 32)
DEFAULT_TOLERANCE = 1e-4


def rss_mib(status: str | Path = "/proc/self/status") -> float | None:
    """This process's resident set size, or None where /proc is unavailable."""
    try:
        for line in Path(status).read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None
    return None


class _Worker:
    """A single daemon thread draining a bounded FIFO queue of (future, function) items."""

    def __init__(self, name: str, max_pending: int) -> None:
        self.max_pending = max(1, max_pending)
        self._queue: queue.Queue[tuple[Future[Any], Callable[[], Any], float] | None] = queue.Queue(self.max_pending)
        self._lock = threading.Lock()
        self.stats = {"submitted": 0, "completed": 0, "failed": 0, "queue_wait_s": 0.0, "busy_s": 0.0,
                      "max_queue_wait_s": 0.0, "max_depth": 0}
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()
        self._closed = False

    def submit(self, function: Callable[[], Any]) -> Future[Any]:
        if self._closed:
            raise RuntimeError("worker is closed")
        future: Future[Any] = Future()
        self._queue.put((future, function, time.perf_counter()))  # blocks when full: backpressure
        with self._lock:
            self.stats["submitted"] += 1
            self.stats["max_depth"] = max(self.stats["max_depth"], self._queue.qsize())
        return future

    def _loop(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            future, function, enqueued = item
            started = time.perf_counter()
            if not future.set_running_or_notify_cancel():
                continue
            try:
                future.set_result(function())
                outcome = "completed"
            except BaseException as exc:  # handed to the waiting caller
                future.set_exception(exc)
                outcome = "failed"
            finished = time.perf_counter()
            with self._lock:
                self.stats[outcome] += 1
                wait = started - enqueued
                self.stats["queue_wait_s"] += wait
                self.stats["max_queue_wait_s"] = max(self.stats["max_queue_wait_s"], wait)
                self.stats["busy_s"] += finished - started

    def counts(self) -> dict[str, Any]:
        with self._lock:
            stats = dict(self.stats)
        stats["depth"] = self._queue.qsize()
        stats["max_pending"] = self.max_pending
        return {key: round(value, 6) if isinstance(value, float) else value for key, value in stats.items()}

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
            self._thread.join()


class EmbeddingService:
    """The process's one embedding worker (see the module docstring)."""

    def __init__(self, provider: EmbeddingProvider, *, max_pending: int = 8, name: str = "tidemark-embed") -> None:
        self.provider = provider
        self._worker = _Worker(name, max_pending)
        self._lock = threading.Lock()
        self.texts = 0

    @property
    def identity(self) -> EmbeddingIdentity:
        return self.provider.identity

    def submit_documents(self, texts: Sequence[str]) -> Future[list[Vector]]:
        texts = list(texts)

        def run() -> list[Vector]:
            vectors = [as_float32(vector) for vector in self.provider.embed_documents(texts)]
            with self._lock:
                self.texts += len(texts)
            return vectors

        return self._worker.submit(run)

    def submit_query(self, text: str) -> Future[Vector]:
        def run() -> Vector:
            vector = as_float32(self.provider.embed_query(text))
            with self._lock:
                self.texts += 1
            return vector

        return self._worker.submit(run)

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        return self.submit_documents(texts).result()

    def embed_query(self, text: str) -> Vector:
        return self.submit_query(text).result()

    def counts(self) -> dict[str, Any]:
        """For ``ResourceSampler.add_counts``: queue depth, waits, busy time, texts embedded."""
        counts = self._worker.counts()
        counts["texts"] = self.texts
        counts["batch_size"] = getattr(self.provider, "batch_size", None)
        counts["threads"] = getattr(self.provider, "threads", None)
        return counts

    def close(self) -> None:
        self._worker.close()


class MemoryWriter:
    """Commits memory mutations in submission order on one thread, each in its own short transaction."""

    def __init__(self, store: MemoryStore, *, max_pending: int = 64) -> None:
        self.store = store
        self._worker = _Worker("tidemark-memory-writer", max_pending)

    def submit(self, prepared: PreparedWrite) -> Future[MemoryReceipt]:
        return self._worker.submit(lambda: self.store.commit(prepared))

    def submit_forget(self, memory_id: str, reason_code: str, source_refs: Sequence[str] = (),
                      **options: Any) -> Future[MemoryReceipt]:
        return self._worker.submit(lambda: self.store.forget(memory_id, reason_code, source_refs, **options))

    def counts(self) -> dict[str, Any]:
        return self._worker.counts()

    def close(self) -> None:
        self._worker.close()


def _embed_async(embedder: EmbeddingProvider, texts: list[str]) -> Future[list[Vector]]:
    if isinstance(embedder, EmbeddingService):
        return embedder.submit_documents(texts)
    future: Future[list[Vector]] = Future()
    try:
        future.set_result([as_float32(vector) for vector in embedder.embed_documents(texts)])
    except BaseException as exc:
        future.set_exception(exc)
    return future


def index_writes(store: MemoryStore, writes: Sequence[MemoryWrite], *, embedder: EmbeddingProvider | None = None,
                 writer: MemoryWriter | None = None, chunk_size: int = 32,
                 strict: bool = True) -> list[MemoryReceipt | MemoryStoreError]:
    """Prepare, embed (chunked, overlapping the previous chunk's commits), and commit in input order.

    With ``strict`` the first failure is raised after earlier commits finish;
    otherwise each position holds its receipt or its ``MemoryStoreError``.
    """
    embedder = embedder if embedder is not None else store.embedder
    needs_vectors = store.config.embedding is not None
    if needs_vectors and embedder is None:
        raise MemoryStoreError("indexing needs an embedding provider for this store", code="memory_vector_missing")
    families: dict[str, str] = {}
    prepared: list[PreparedWrite | MemoryStoreError] = []
    for write in writes:
        try:
            item = store.prepare(write, families=families, embed=False)
            families[item.memory_id] = item.family_id
            prepared.append(item)
        except MemoryStoreError as exc:
            if strict:
                raise
            prepared.append(exc)
    chunks = [prepared[start:start + max(1, chunk_size)] for start in range(0, len(prepared), max(1, chunk_size))]

    def embed(chunk: list[PreparedWrite | MemoryStoreError]) -> Future[list[Vector]] | None:
        texts = [store.document_text(item) for item in chunk if isinstance(item, PreparedWrite)]
        return _embed_async(embedder, texts) if needs_vectors and texts else None

    results: list[MemoryReceipt | MemoryStoreError] = []
    pending = embed(chunks[0]) if chunks else None
    for index, chunk in enumerate(chunks):
        vectors = pending.result() if pending is not None else None
        pending = embed(chunks[index + 1]) if index + 1 < len(chunks) else None
        iterator = iter(vectors or ())
        futures: list[Future[MemoryReceipt] | MemoryStoreError] = []
        for item in chunk:
            if isinstance(item, MemoryStoreError):
                futures.append(item)
                continue
            ready = item.with_vector(next(iterator)) if needs_vectors else item
            if writer is not None:
                futures.append(writer.submit(ready))
                continue
            done: Future[MemoryReceipt] = Future()
            try:
                done.set_result(store.commit(ready))
            except MemoryStoreError as exc:
                if strict:
                    raise
                done.set_exception(exc)
            futures.append(done)
        for future in futures:
            if isinstance(future, MemoryStoreError):
                results.append(future)
                continue
            try:
                results.append(future.result())
            except MemoryStoreError as exc:
                if strict:
                    raise
                results.append(exc)
    return results


# Autotune and the GPU gate


@dataclass(frozen=True)
class EmbeddingProfile:
    threads: int
    batch_size: int
    texts: int
    seconds: float
    texts_per_s: float
    max_abs_diff: float
    rankings_match: bool
    admissible: bool
    rss_mib: float | None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def embedding_candidates(cpu_count: int, *, llama_threads: int = 1, orchestration_cpus: int = 1,
                         batch_sizes: Sequence[int] = DEFAULT_BATCH_CANDIDATES) -> dict[str, list[int]]:
    """Torch thread counts from the vCPUs left after llama.cpp and orchestration (at least 1, and 2 when the
    machine has 2 so a T4 measures the contention), and the declared batch sizes."""
    upper = max(1, cpu_count - llama_threads - orchestration_cpus, min(2, cpu_count))
    return {"threads": [value for value in (1, 2, 4, 8) if value <= upper], "batch_sizes": list(batch_sizes)}


def _configure(provider: Any, threads: int, batch_size: int) -> None:
    if hasattr(provider, "set_threads"):
        provider.set_threads(threads)
    provider.batch_size = batch_size


def top_k(vectors: Sequence[Vector], query: Vector, k: int) -> list[int]:
    scored = sorted(((-cosine(vector, query), index) for index, vector in enumerate(vectors)))
    return [index for _, index in scored[:k]]


def differential_check(reference: Sequence[Vector], candidate: Sequence[Vector], queries: Sequence[Vector], *,
                       tolerance: float = DEFAULT_TOLERANCE, k: int = 5) -> dict[str, Any]:
    """Candidate vectors versus serial vectors: largest element difference and identical exact top-k per query."""
    if len(reference) != len(candidate):
        return {"max_abs_diff": float("inf"), "rankings_match": False, "passed": False}
    diff = max((abs(a - b) for left, right in zip(reference, candidate, strict=True)
                for a, b in zip(left, right, strict=True)), default=0.0)
    match = all(top_k(reference, query, k) == top_k(candidate, query, k) for query in queries)
    return {"max_abs_diff": diff, "rankings_match": match, "passed": diff <= tolerance and match}


def autotune_embedding(provider: EmbeddingProvider, texts: Sequence[str], queries: Sequence[str], *,
                       threads: Sequence[int] = (1,), batch_sizes: Sequence[int] = DEFAULT_BATCH_CANDIDATES,
                       tolerance: float = DEFAULT_TOLERANCE, k: int = 5,
                       configure: Callable[[Any, int, int], None] = _configure,
                       clock: Callable[[], float] = time.perf_counter) -> dict[str, Any]:
    """Measure every (threads, batch size); freeze the fastest admissible one (ties: fewer threads, smaller batch)."""
    texts, threads, batch_sizes = list(texts), sorted(set(threads)), sorted(set(batch_sizes))
    configure(provider, threads[0], 1)
    reference = [as_float32(vector) for vector in provider.embed_documents(texts)]
    query_vectors = [as_float32(provider.embed_query(query)) for query in queries]
    measurements = []
    for thread_count in threads:
        for batch_size in batch_sizes:
            configure(provider, thread_count, batch_size)
            started = clock()
            vectors = [as_float32(vector) for vector in provider.embed_documents(texts)]
            seconds = max(clock() - started, 1e-9)
            check = differential_check(reference, vectors, query_vectors, tolerance=tolerance, k=k)
            measurements.append(EmbeddingProfile(
                threads=thread_count, batch_size=batch_size, texts=len(texts), seconds=round(seconds, 6),
                texts_per_s=round(len(texts) / seconds, 3), max_abs_diff=check["max_abs_diff"],
                rankings_match=check["rankings_match"], admissible=check["passed"], rss_mib=rss_mib()))
    admissible = [item for item in measurements if item.admissible]
    selected = min(admissible, key=lambda item: (-item.texts_per_s, item.threads, item.batch_size), default=None)
    if selected is not None:
        configure(provider, selected.threads, selected.batch_size)
    return {"selected": selected.as_dict() if selected else None,
            "measurements": [item.as_dict() for item in measurements], "tolerance": tolerance, "k": k,
            "identity_sha256": provider.identity.sha256(), "reference": "batch_size 1 at the fewest threads"}


def gpu_embedding_decision(*, vram_free_mib: int | None, model_vram_mib: int, margin_mib: int = 1024,
                           kv_reserved_mib: int = 0, cpu_texts_per_s: float | None = None,
                           gpu_texts_per_s: float | None = None, min_gain: float = 1.25) -> dict[str, Any]:
    """Whether a shared-GPU embedding may be probed, and whether a measured probe may be adopted.

    Never without a measured free-VRAM reading; never if the model plus the
    margin plus reserved KV capacity does not fit; adopted only with a measured
    end-to-end gain of at least ``min_gain``. A GPU identity is a separate
    manifest (``EmbeddingIdentity.with_device("cuda")``).
    """
    base = {"vram_free_mib": vram_free_mib, "needed_mib": model_vram_mib + margin_mib + kv_reserved_mib,
            "cpu_texts_per_s": cpu_texts_per_s, "gpu_texts_per_s": gpu_texts_per_s, "min_gain": min_gain}
    if vram_free_mib is None:
        return {**base, "probe_allowed": False, "adopt": False, "reason": "no_measured_free_vram"}
    if vram_free_mib < base["needed_mib"]:
        return {**base, "probe_allowed": False, "adopt": False, "reason": "insufficient_spare_vram"}
    if gpu_texts_per_s is None or cpu_texts_per_s is None:
        return {**base, "probe_allowed": True, "adopt": False, "reason": "probe_not_measured"}
    if gpu_texts_per_s < cpu_texts_per_s * min_gain:
        return {**base, "probe_allowed": True, "adopt": False, "reason": "no_end_to_end_gain"}
    return {**base, "probe_allowed": True, "adopt": True, "reason": "measured_gain"}


def pipeline_settings(budget: Any | None) -> dict[str, int]:
    """Queue bounds and reader counts from a ``ResourceBudget`` (small on T4's RAM, larger only with headroom)."""
    ram = getattr(budget, "ram_budget_mib", 4096) if budget is not None else 4096
    return {
        "embedding_threads": getattr(budget, "embedding_threads", 1) if budget is not None else 1,
        "readers": max(1, min(4, getattr(budget, "io_threads", 2) if budget is not None else 2)),
        "embed_queue": 4 if ram < 16384 else 16,
        "writer_queue": 64 if ram < 16384 else 256,
        "chunk_size": 32,
    }


def summarize_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("submitted", "completed", "failed", "max_depth", "max_pending", "queue_wait_s", "max_queue_wait_s",
            "busy_s", "texts")
    return {key: counts[key] for key in keys if key in counts}


__all__ = [
    "DEFAULT_BATCH_CANDIDATES",
    "EmbeddingProfile",
    "EmbeddingService",
    "MemoryWriter",
    "autotune_embedding",
    "differential_check",
    "embedding_candidates",
    "gpu_embedding_decision",
    "index_writes",
    "pipeline_settings",
    "rss_mib",
    "summarize_counts",
    "top_k",
]
