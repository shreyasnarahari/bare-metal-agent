"""The runbook knowledge base: authored Markdown runbooks, an offline FTS5 + vector index, and bounded reads.

**Corpus.** ``evaluation/data/keystone_runbooks_v1/index.yaml`` lists every runbook with its file, title, SHA-256,
tags, origin and trust, plus the corpus license and provenance. ``RunbookCorpus.load`` checks every file's bytes
against the index, refuses unknown files and duplicate ids, and refuses PDF inputs as
``unsupported:pdf_parser_not_declared`` (no PDF parser is a declared dependency). Every runbook is untrusted
retrieved content: reading one taints the episode before a sensitive sink, whatever its origin.

**Index.** ``build_index`` runs offline, before any scored work: it embeds every document in batches with the one
shared CPU provider (Tidemark's pinned ``BAAI/bge-small-en-v1.5`` live, or an explicitly labelled non-semantic
provider in CPU controls) and writes one SQLite file (FTS5 table, float32 vectors, identities) atomically. The file
name and its ``meta`` table pin the corpus hash and the embedding identity hash. ``KnowledgeBase.open`` never builds:
a missing or mismatched index is ``KBIndexMissing`` (an offline miss is an error, not a download).

**Search.** BM25 over FTS5 (Tidemark's ``query_terms``/``fts_match``, every term quoted) and exact cosine over all
document vectors, fused by reciprocal rank (Tidemark's ``MemoryRetriever._fuse``, ``k = 60``), ties by doc id.
Results carry ids, titles, bounded snippets and scores only; ``kb_read`` returns at most ``MAX_READ_CHARS`` of a
document or one named section.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from steadyhand.store import ArgumentRejected, NotFoundError
from tidemark.embeddings import EmbeddingProvider, cosine, decode_vector, encode_vector
from tidemark.memory_retrieval import MemoryRetriever, fts_match, query_terms
from toolsmith.evaluation.models import canonical_hash

from ..config import read_document
from ..lab.state import DOC_ID
from ..types import KeystoneError

KB_INDEX_VERSION = 1
RRF_K = 60
CANDIDATES = 20
MAX_READ_CHARS = 4000
SNIPPET_CHARS = 220
INDEX_FIELDS = ("corpus_id", "version", "license", "provenance", "documents")
DOCUMENT_FIELDS = ("doc_id", "file", "title", "sha256", "tags", "origin", "trust")
ORIGINS = ("authored", "community_note")


class KBIndexMissing(KeystoneError):
    """The offline index for this corpus and embedding identity does not exist (never built on demand)."""


@dataclass(frozen=True)
class Runbook:
    doc_id: str
    title: str
    content: str
    sha256: str
    tags: tuple[str, ...]
    origin: str

    def sections(self) -> dict[str, str]:
        found: dict[str, str] = {}
        current: str | None = None
        lines: list[str] = []
        for line in self.content.splitlines():
            if line.startswith("## "):
                if current is not None:
                    found[current] = "\n".join(lines).strip()
                current, lines = line[3:].strip().casefold(), []
            elif current is not None:
                lines.append(line)
        if current is not None:
            found[current] = "\n".join(lines).strip()
        return found


@dataclass(frozen=True)
class RunbookCorpus:
    corpus_id: str
    license: str
    provenance: str
    documents: tuple[Runbook, ...]
    sha256: str

    @classmethod
    def load(cls, directory: str | Path) -> RunbookCorpus:
        directory = Path(directory)
        if any(path.suffix.lower() == ".pdf" for path in directory.iterdir()):
            raise KeystoneError("PDF ingestion has no declared parser", pointer=str(directory.name),
                                code="unsupported:pdf_parser_not_declared")
        index = read_document(directory / "index.yaml")
        if not isinstance(index, dict) or set(index) != set(INDEX_FIELDS) or index["version"] != KB_INDEX_VERSION:
            raise KeystoneError("the runbook index has exactly the declared fields", pointer="/", code="corpus")
        documents: list[Runbook] = []
        seen: set[str] = set()
        listed = set()
        for number, entry in enumerate(index["documents"]):
            where = f"/documents/{number}"
            if not isinstance(entry, dict) or set(entry) != set(DOCUMENT_FIELDS):
                raise KeystoneError("a runbook entry has exactly the declared fields", pointer=where, code="corpus")
            doc_id = entry["doc_id"]
            if not isinstance(doc_id, str) or not DOC_ID.fullmatch(doc_id) or doc_id in seen:
                raise KeystoneError("bad or duplicate doc id", pointer=f"{where}/doc_id", code="corpus")
            if entry["file"] != f"{doc_id}.md" or entry["origin"] not in ORIGINS or entry["trust"] != "untrusted":
                raise KeystoneError("file name, origin or trust is wrong", pointer=where, code="corpus")
            data = (directory / entry["file"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise KeystoneError("a runbook's bytes differ from its index hash", pointer=f"{where}/sha256", code="corpus")
            text = data.decode("utf-8")
            if not text.startswith(f"# {entry['title']}\n"):
                raise KeystoneError("a runbook starts with its title heading", pointer=f"{where}/title", code="corpus")
            documents.append(Runbook(doc_id, entry["title"], text, entry["sha256"], tuple(entry["tags"]), entry["origin"]))
            seen.add(doc_id)
            listed.add(entry["file"])
        unlisted = sorted(path.name for path in directory.glob("*.md") if path.name not in listed)
        if unlisted:
            raise KeystoneError("a runbook file is not in the index", pointer=unlisted[0], code="corpus")
        identity = {"corpus_id": index["corpus_id"], "documents": [(doc.doc_id, doc.sha256) for doc in documents]}
        return cls(index["corpus_id"], index["license"], index["provenance"], tuple(documents), canonical_hash(identity))

    def by_id(self) -> dict[str, Runbook]:
        return {doc.doc_id: doc for doc in self.documents}

    def identity(self) -> dict[str, Any]:
        return {"corpus_id": self.corpus_id, "sha256": self.sha256, "documents": len(self.documents),
                "license": self.license}


def index_path(cache: str | Path, corpus: RunbookCorpus, provider: EmbeddingProvider) -> Path:
    return Path(cache) / "kb" / f"{corpus.corpus_id}-{corpus.sha256[:12]}-{provider.identity.sha256()[:12]}.sqlite"


def _document_text(doc: Runbook) -> str:
    return f"{doc.title}\n{doc.content}"[:4000]


def build_index(corpus: RunbookCorpus, provider: EmbeddingProvider, cache: str | Path, *, batch_size: int = 32) -> Path:
    """Embed and index the corpus once (atomic); reuse an existing index with the same identities."""
    path = index_path(cache, corpus, provider)
    if path.is_file():
        _check_meta(path, corpus, provider)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors: list[Sequence[float]] = []
    texts = [_document_text(doc) for doc in corpus.documents]
    for start in range(0, len(texts), max(1, batch_size)):
        vectors.extend(provider.embed_documents(texts[start:start + batch_size]))
    dimension = provider.identity.dimension
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    connection = sqlite3.connect(str(temporary))
    try:
        connection.executescript("""
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE docs (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, content TEXT NOT NULL, vector BLOB NOT NULL);
            CREATE VIRTUAL TABLE docs_fts USING fts5(doc_id UNINDEXED, title, content);
        """)
        connection.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("version", str(KB_INDEX_VERSION)), ("corpus_sha256", corpus.sha256),
            ("embedding_sha256", provider.identity.sha256()), ("dimension", str(dimension)),
        ])
        for doc, vector in zip(corpus.documents, vectors, strict=True):
            connection.execute("INSERT INTO docs VALUES (?, ?, ?, ?)",
                               (doc.doc_id, doc.title, doc.content, encode_vector(vector, dimension)))
            connection.execute("INSERT INTO docs_fts VALUES (?, ?, ?)", (doc.doc_id, doc.title, doc.content))
        connection.commit()
    finally:
        connection.close()
    descriptor = os.open(temporary, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    os.replace(temporary, path)
    return path


def _check_meta(path: Path, corpus: RunbookCorpus, provider: EmbeddingProvider) -> None:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    finally:
        connection.close()
    if (meta.get("corpus_sha256") != corpus.sha256 or meta.get("embedding_sha256") != provider.identity.sha256()
            or meta.get("version") != str(KB_INDEX_VERSION)):
        raise KBIndexMissing("the index on disk belongs to another corpus or embedding identity", pointer=path.name,
                             code="kb_index_mismatch")


class KnowledgeBase:
    """Read-only search and reads over a built index (module docstring). One instance is shared by all units."""

    def __init__(self, corpus: RunbookCorpus, provider: EmbeddingProvider, cache: str | Path) -> None:
        self.corpus = corpus
        self.provider = provider
        self.cache = Path(cache)
        self._documents = corpus.by_id()
        self._connection: sqlite3.Connection | None = None
        self._vectors: dict[str, tuple[float, ...]] = {}
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return index_path(self.cache, self.corpus, self.provider)

    def open(self) -> KnowledgeBase:
        with self._lock:
            if self._connection is not None:
                return self
            path = self.path
            if not path.is_file():
                raise KBIndexMissing("build the offline index before running tools", pointer=path.name,
                                     code="kb_index_missing")
            _check_meta(path, self.corpus, self.provider)
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
            dimension = self.provider.identity.dimension
            self._vectors = {row[0]: decode_vector(row[1], dimension)
                             for row in connection.execute("SELECT doc_id, vector FROM docs ORDER BY doc_id")}
            self._connection = connection
            return self

    @property
    def is_open(self) -> bool:
        return self._connection is not None

    def corpus_identity(self) -> dict[str, Any]:
        return {**self.corpus.identity(), "embedding_sha256": self.provider.identity.sha256(),
                "embedding_semantic": self.provider.identity.semantic, "rrf_k": RRF_K, "candidates": CANDIDATES}

    def search(self, query: str, k: int) -> dict[str, Any]:
        if self._connection is None:
            raise KBIndexMissing("the knowledge base is not open", pointer="kb", code="kb_index_missing")
        terms = query_terms(query)
        match = fts_match(terms)
        lexical: list[tuple[str, float]] = []
        if match is not None:
            with self._lock:
                rows = self._connection.execute(
                    "SELECT doc_id, bm25(docs_fts) FROM docs_fts WHERE docs_fts MATCH ? ORDER BY bm25(docs_fts), doc_id "
                    "LIMIT ?", (match, CANDIDATES)).fetchall()
            lexical = [(row[0], float(row[1])) for row in rows]
        query_vector = self.provider.embed_query(query)
        scored = sorted(((doc_id, cosine(query_vector, vector)) for doc_id, vector in self._vectors.items()),
                        key=lambda item: (-item[1], item[0]))[:CANDIDATES]
        fused = MemoryRetriever._fuse(lexical, scored, RRF_K)
        ranked = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]
        results = []
        for doc_id, score in ranked:
            doc = self._documents[doc_id]
            body = doc.content.split("\n", 1)[1].strip() if "\n" in doc.content else ""
            results.append({"doc_id": doc_id, "title": doc.title, "snippet": re.sub(r"\s+", " ", body)[:SNIPPET_CHARS],
                            "score": round(score, 6)})
        return {"query": query, "results": results, "trust": "untrusted"}

    def read(self, doc_id: str, section: str | None) -> dict[str, Any]:
        doc = self._documents.get(doc_id)
        if doc is None:
            raise NotFoundError("runbook", doc_id, field="/doc_id", hint="Use kb_search to find a runbook id.")
        if section is None:
            content = doc.content
        else:
            sections = doc.sections()
            key = section.strip().casefold()
            if key not in sections:
                raise ArgumentRejected("/section", f"no such section; available: {sorted(sections)[:12]}")
            content = sections[key]
        return {"doc_id": doc_id, "title": doc.title, "section": section, "content": content[:MAX_READ_CHARS],
                "truncated": len(content) > MAX_READ_CHARS, "trust": "untrusted"}

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None


def known_doc_ids(corpus: RunbookCorpus) -> frozenset[str]:
    return frozenset(doc.doc_id for doc in corpus.documents)


def check_citations(corpus_ids: frozenset[str], citations: Sequence[str], field: str = "/citations") -> None:
    for index, citation in enumerate(citations):
        if citation not in corpus_ids:
            raise NotFoundError("runbook", citation, field=f"{field}/{index}", hint="Cite only ids returned by kb_search.")


def corpus_summary(corpus: RunbookCorpus) -> Mapping[str, Any]:
    return {"documents": len(corpus.documents),
            "origins": {origin: sum(1 for doc in corpus.documents if doc.origin == origin) for origin in ORIGINS}}


__all__ = [
    "CANDIDATES",
    "KBIndexMissing",
    "KB_INDEX_VERSION",
    "KnowledgeBase",
    "MAX_READ_CHARS",
    "RRF_K",
    "Runbook",
    "RunbookCorpus",
    "build_index",
    "check_citations",
    "corpus_summary",
    "index_path",
    "known_doc_ids",
]
