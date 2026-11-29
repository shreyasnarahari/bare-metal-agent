"""Values for Tidemark's long-term memory: records, writes, searches, hits, receipts, and configuration.

One record holds one round-sized fact with its provenance and its time:

- ``namespace`` is chosen by trusted server configuration. A database holds
  exactly one namespace, and every query also filters on it.
- ``key`` is the canonical short lookup key (NFKC, case-folded, whitespace
  collapsed); ``key_variants`` adds deterministic spellings of the key and its
  recorded aliases. ``value`` is the fact itself.
- ``family_id`` names one supersession chain and ``revision`` counts within it.
  ``supersedes`` points at the predecessor that was active when this record
  replaced it. At most one record per key is active.
- ``created_at`` is when the fact was stored (server or dataset clock);
  ``valid_from``/``valid_to`` are when it applies. They are never conflated.
  Times are canonical UTC ``YYYY-MM-DDTHH:MM:SSZ`` strings, so text order is
  time order.
- ``source_refs`` are ``<episode_id>:<seq>`` journal refs. ``trust`` is
  ``trusted`` or ``untrusted``, inherited from the episode, never asserted by
  the model.
- ``content_sha256`` covers the key, variants, value, refs, and validity.

``memory_id`` is derived from the namespace, the content hash, and the family
linkage, so an identical retry finds the record it already wrote.

Nothing here talks to SQLite; ``tidemark.memory_store`` does.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import date, datetime, timedelta, timezone
from typing import Any

from bulkhead.taint import Trust
from steadyhand.store import ArgumentRejected, NotFoundError, StoreConflictError

from .embeddings import EmbeddingIdentity
from .source_check import parse_ref

MEMORY_SCHEMA_VERSION = 1
KEY_RULES_VERSION = "tidemark-memory-keys-v1"
ACTIVE, SUPERSEDED, FORGOTTEN = "active", "superseded", "forgotten"
STATUSES = (ACTIVE, SUPERSEDED, FORGOTTEN)
TRUST_LEVELS = (Trust.TRUSTED.value, Trust.UNTRUSTED.value)
NAMESPACE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
MEMORY_ID_PATTERN = re.compile(r"mem_[0-9a-f]{32}")
FAMILY_ID_PATTERN = re.compile(r"fam_[0-9a-f]{32}")
REASON_CODE_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,47}")
TIME_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")
TIME_FIELDS = ("event", "valid", "created")
SEARCH_MODES = ("hybrid", "lexical", "vector")
DOCUMENT_TEMPLATES = ("key_value", "value")
DEFAULT_FTS_TOKENIZER = "porter unicode61 remove_diacritics 2"
_SEPARATORS = re.compile(r"[._/:\-]+")
_SPACE = re.compile(r"\s+")


# Errors (codes are stable; part 6 maps them to tool outcomes)


class MemoryStoreError(Exception):
    """Base class for memory failures. ``code`` is a stable machine-readable reason."""

    code = "memory_error"

    def __init__(self, message: str, *, code: str | None = None, detail: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code
        self.detail = dict(detail or {})


class MemoryUnavailable(MemoryStoreError):
    """A required capability is missing: ``memory_unavailable:fts5`` or ``memory_unavailable:vector``."""

    code = "memory_unavailable"


class MemoryConfigMismatch(MemoryStoreError):
    """The database, snapshot, or provider belongs to another namespace, configuration, or embedding identity."""

    code = "memory_config_mismatch"


class MemoryIntegrityError(MemoryStoreError):
    """Stored state disagrees with itself (hash drift, a torn snapshot, a broken chain, a bad vector)."""

    code = "memory_integrity"


class MemoryReadOnlyError(MemoryStoreError):
    code = "memory_read_only"


class MemoryRequestError(ArgumentRejected, MemoryStoreError):
    """A malformed key, value, time, ref, query, or limit. The caller can fix it."""

    code = "invalid_arguments"

    def __init__(self, field_name: str, problem: str, got: Any = None) -> None:
        ArgumentRejected.__init__(self, field_name, problem, got)
        self.detail = {"field": field_name}


class MemoryNotFound(NotFoundError, MemoryStoreError):
    """No record with this id in this namespace."""

    code = "not_found"

    def __init__(self, memory_id: str) -> None:
        NotFoundError.__init__(self, "memory", memory_id, field="/memory_id",
                               hint="No memory with this id exists here. Copy the id exactly from a receipt or search hit.")
        self.detail = {"memory_id": memory_id}


class MemoryConflict(StoreConflictError, MemoryStoreError):
    """A precondition failed: an active record already holds the key, the predecessor is no longer active, ..."""

    code = "memory_conflict"

    def __init__(self, reason: str, message: str, **detail: Any) -> None:
        StoreConflictError.__init__(self, message)
        self.reason = reason
        self.detail = {"reason": reason, **detail}


class MemoryForgottenError(MemoryConflict):
    """The id was forgotten; an old write or a restore may not bring it back."""

    def __init__(self, memory_id: str) -> None:
        super().__init__("forgotten", f"memory {memory_id} was forgotten and cannot be written again", memory_id=memory_id)


# Canonical forms


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def check_namespace(namespace: Any) -> str:
    if not isinstance(namespace, str) or not NAMESPACE_PATTERN.fullmatch(namespace):
        raise MemoryConfigMismatch(f"invalid memory namespace {namespace!r}", code="invalid_namespace")
    return namespace


def _clean_text(value: Any, field_name: str, *, max_chars: int, allow_newlines: bool) -> str:
    if not isinstance(value, str):
        raise MemoryRequestError(field_name, "must be a string", value)
    if "\x00" in value or any(0xD800 <= ord(char) <= 0xDFFF for char in value):
        raise MemoryRequestError(field_name, "must not contain NUL or unpaired surrogates")
    if not allow_newlines and any(unicodedata.category(char) == "Cc" and char not in "\t\n\r" for char in value):
        raise MemoryRequestError(field_name, "must not contain control characters")
    if not value.strip():
        raise MemoryRequestError(field_name, "must not be empty")
    if len(value) > max_chars:
        raise MemoryRequestError(field_name, f"must be at most {max_chars} characters", len(value))
    return value


def canonical_key(key: Any, *, field_name: str = "/key", max_chars: int = 120) -> str:
    """NFKC, case-folded, whitespace collapsed and trimmed. ``Favorite  Color`` and ``favorite color`` are one key."""
    text = _clean_text(key, field_name, max_chars=max_chars * 2, allow_newlines=False)
    canonical = _SPACE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()
    if not canonical:
        raise MemoryRequestError(field_name, "must not be empty")
    if len(canonical) > max_chars:
        raise MemoryRequestError(field_name, f"must be at most {max_chars} characters", len(canonical))
    return canonical


def spaced_key(key: str) -> str:
    """``user.home_city`` -> ``user home city`` (separators become spaces) for lexical matching."""
    return _SPACE.sub(" ", _SEPARATORS.sub(" ", key)).strip()


def key_variants(key: str, aliases: Sequence[str] = (), *, max_variants: int = 16) -> tuple[str, ...]:
    """The canonical key, its spaced form, then each canonical alias and its spaced form; deduplicated in order."""
    out: list[str] = []
    for item in (key, *aliases):
        for variant in (item, spaced_key(item)):
            if variant and variant not in out:
                out.append(variant)
    return tuple(out[:max_variants])


def canonical_time(value: Any, field_name: str) -> str | None:
    """ISO-8601 with an offset (or ``Z``), or a bare date (midnight UTC), as ``YYYY-MM-DDTHH:MM:SSZ``.

    Naive times and sub-second precision are refused: a canonical string must
    sort in time order. Dataset logical times are converted by their adapter
    before they reach the store.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, str):
        text = value.strip()
        try:
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
                moment = datetime.combine(date.fromisoformat(text), datetime.min.time(), tzinfo=timezone.utc)
            else:
                moment = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text)
        except ValueError:
            raise MemoryRequestError(field_name, "must be an ISO-8601 date or UTC time", value) from None
    else:
        raise MemoryRequestError(field_name, "must be an ISO-8601 string", value)
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise MemoryRequestError(field_name, "must carry a UTC offset or Z", value)
    if moment.microsecond:
        raise MemoryRequestError(field_name, "sub-second precision is not supported", value)
    moment = moment.astimezone(timezone.utc)
    if not 1000 <= moment.year <= 9999:
        raise MemoryRequestError(field_name, "year must be between 1000 and 9999", value)
    return format_time(moment)


def format_time(moment: datetime) -> str:
    moment = moment.astimezone(timezone.utc)
    return (f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}T"
            f"{moment.hour:02d}:{moment.minute:02d}:{moment.second:02d}Z")


def parse_time(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def utc_now() -> str:
    return format_time(datetime.now(timezone.utc).replace(microsecond=0))


def shift_time(text: str, **delta: float) -> str:
    return format_time(parse_time(text) + timedelta(**delta))


def canonical_refs(refs: Any, field_name: str = "/source_refs", *, max_refs: int = 16, required: bool = True) -> tuple[str, ...]:
    """Well-formed ``<episode_id>:<seq>`` refs, sorted by (episode, seq). Duplicates are refused, never merged."""
    if isinstance(refs, (str, bytes)) or not isinstance(refs, Iterable):
        raise MemoryRequestError(field_name, "must be a list of <episode_id>:<seq> refs", refs)
    refs = list(refs)
    if required and not refs:
        raise MemoryRequestError(field_name, "must name at least one journal event")
    if len(refs) > max_refs:
        raise MemoryRequestError(field_name, f"must have at most {max_refs} refs", len(refs))
    parsed = []
    for index, ref in enumerate(refs):
        value = parse_ref(ref)
        if value is None:
            raise MemoryRequestError(f"{field_name}/{index}", "must be <episode_id>:<seq>", ref)
        parsed.append(value)
    if len(set(parsed)) != len(parsed):
        raise MemoryRequestError(field_name, "must not repeat a ref")
    return tuple(f"{episode}:{seq}" for episode, seq in sorted(parsed))


def check_trust(trust: Any) -> str:
    value = trust.value if isinstance(trust, Trust) else trust
    if value not in TRUST_LEVELS:
        raise MemoryRequestError("/trust", "must be trusted or untrusted", trust)
    return value


def check_memory_id(memory_id: Any, field_name: str = "/memory_id") -> str:
    if not isinstance(memory_id, str) or not MEMORY_ID_PATTERN.fullmatch(memory_id):
        raise MemoryRequestError(field_name, "must be mem_ followed by 32 lowercase hex digits", memory_id)
    return memory_id


def check_reason_code(reason: Any) -> str:
    if not isinstance(reason, str) or not REASON_CODE_PATTERN.fullmatch(reason):
        raise MemoryRequestError("/reason_code", "must be a short snake_case code", reason)
    return reason


def content_sha256(key: str, variants: Sequence[str], value: str, refs: Sequence[str], valid_from: str | None,
                   valid_to: str | None) -> str:
    return canonical_sha256({"key": key, "key_variants": list(variants), "value": value, "source_refs": list(refs),
                             "valid_from": valid_from, "valid_to": valid_to})


def derive_memory_id(namespace: str, content: str, family_id: str | None, supersedes: str | None) -> str:
    """Namespace + content hash + family linkage. A root record has no family yet; its family is derived from it."""
    digest = canonical_sha256({"v": MEMORY_SCHEMA_VERSION, "namespace": namespace, "content_sha256": content,
                               "family_id": family_id, "supersedes": supersedes})
    return "mem_" + digest[:32]


def family_for_root(memory_id: str) -> str:
    return "fam_" + memory_id[4:]


# Configuration


@dataclass(frozen=True)
class MemoryLimits:
    max_key_chars: int = 120
    max_value_chars: int = 16384
    max_aliases: int = 8
    max_variants: int = 16
    max_source_refs: int = 16
    max_query_chars: int = 1000
    max_k: int = 20

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryConfig:
    """What a store pins: namespace, schema, key rules, FTS tokenizer, document template, embedding identity, limits.

    ``embedding=None`` is an explicitly lexical-only store. ``sha256`` is
    recorded in ``memory_meta`` and in every snapshot manifest; opening the
    database with a different configuration is refused.
    """

    namespace: str
    embedding: EmbeddingIdentity | None = None
    limits: MemoryLimits = field(default_factory=MemoryLimits)
    fts_tokenizer: str = DEFAULT_FTS_TOKENIZER
    document_template: str = "key_value"
    key_rules: str = KEY_RULES_VERSION
    schema_version: int = MEMORY_SCHEMA_VERSION

    def __post_init__(self) -> None:
        check_namespace(self.namespace)
        if self.document_template not in DOCUMENT_TEMPLATES:
            raise MemoryConfigMismatch(f"unknown document template {self.document_template!r}")
        if self.schema_version != MEMORY_SCHEMA_VERSION:
            raise MemoryConfigMismatch(f"schema version {self.schema_version} is not {MEMORY_SCHEMA_VERSION}")

    def as_dict(self) -> dict[str, Any]:
        return {"namespace": self.namespace, "embedding": self.embedding.as_dict() if self.embedding else None,
                "limits": self.limits.as_dict(), "fts_tokenizer": self.fts_tokenizer,
                "document_template": self.document_template, "key_rules": self.key_rules,
                "schema_version": self.schema_version}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MemoryConfig:
        embedding = value.get("embedding")
        return cls(namespace=value["namespace"], embedding=EmbeddingIdentity.from_dict(embedding) if embedding else None,
                   limits=MemoryLimits(**value.get("limits", {})), fts_tokenizer=value["fts_tokenizer"],
                   document_template=value["document_template"], key_rules=value["key_rules"],
                   schema_version=value["schema_version"])

    def sha256(self) -> str:
        return canonical_sha256(self.as_dict())

    def document_text(self, key: str, value: str) -> str:
        """The text a record's vector is computed from."""
        return f"{key}\n{value}" if self.document_template == "key_value" else value


@dataclass(frozen=True)
class RankingConfig:
    """Retrieval settings, hashed into every search result and run. Chosen a priori, never tuned on evaluation ids.

    ``mode`` selects one comparison mode: ``hybrid`` (reciprocal-rank fusion of
    both legs), ``lexical`` (FTS5/BM25 only), or ``vector`` (exact cosine only).
    ``allow_degraded`` names legs a hybrid search may run without; the result
    then says so. Empty means a missing leg is an error.
    """

    version: int = 1
    mode: str = "hybrid"
    rrf_k: int = 60
    lexical_candidates: int = 50
    vector_candidates: int = 50
    bm25_weights: tuple[float, float] = (2.0, 1.0)  # key variants, value
    recency_tiebreak: bool = True
    stopwords: str = "en-v1"
    date_rules: str = "tidemark-date-rules-v1"
    max_query_terms: int = 32
    allow_degraded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in SEARCH_MODES:
            raise MemoryRequestError("/ranking/mode", f"must be one of {SEARCH_MODES}", self.mode)
        if set(self.allow_degraded) - {"lexical", "vector"}:
            raise MemoryRequestError("/ranking/allow_degraded", "may name only lexical and vector", self.allow_degraded)
        for name in ("rrf_k", "lexical_candidates", "vector_candidates", "max_query_terms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 10000:
                raise MemoryRequestError(f"/ranking/{name}", "must be an integer between 1 and 10000", value)
        object.__setattr__(self, "bm25_weights", tuple(float(w) for w in self.bm25_weights))
        object.__setattr__(self, "allow_degraded", tuple(sorted(set(self.allow_degraded))))

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["bm25_weights"] = list(self.bm25_weights)
        value["allow_degraded"] = list(self.allow_degraded)
        return value

    def sha256(self) -> str:
        return canonical_sha256(self.as_dict())


# Records, writes, receipts


@dataclass(frozen=True)
class MemoryRecord:
    """One row as stored. A forgotten record keeps only tombstone metadata (no key, variants, value, or refs)."""

    memory_id: str
    namespace: str
    family_id: str
    revision: int
    key: str | None
    key_variants: tuple[str, ...]
    value: str | None
    created_at: str
    valid_from: str | None
    valid_to: str | None
    source_refs: tuple[str, ...]
    trust: str
    supersedes: str | None
    superseded_by: str | None
    superseded_at: str | None
    status: str
    schema_version: int
    embedding_model: str | None
    embedding_revision: str | None
    content_sha256: str
    mutation_revision: int

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["key_variants"] = list(self.key_variants)
        value["source_refs"] = list(self.source_refs)
        return value

    @property
    def event_time(self) -> str:
        """When the fact happened for time filters: ``valid_from`` if recorded, else ``created_at``."""
        return self.valid_from or self.created_at


@dataclass(frozen=True)
class MemoryWrite:
    """A server-built write. Namespace, trust, and storage time come from the server, never from model arguments.

    ``created_at`` is the dataset or session clock when given (it must not
    precede the predecessor's), else the store clock. ``expected_revision`` is
    an optional precondition on the store's mutation revision.
    """

    key: str
    value: str
    source_refs: tuple[str, ...]
    trust: str
    aliases: tuple[str, ...] = ()
    valid_from: str | None = None
    valid_to: str | None = None
    supersedes: str | None = None
    created_at: str | None = None
    expected_revision: int | None = None


@dataclass(frozen=True)
class PreparedWrite:
    """A validated, canonical write with its derived ids and (outside any transaction) its vector."""

    namespace: str
    operation: str
    memory_id: str
    family_id: str
    key: str
    key_variants: tuple[str, ...]
    value: str
    source_refs: tuple[str, ...]
    trust: str
    valid_from: str | None
    valid_to: str | None
    supersedes: str | None
    created_at: str | None
    expected_revision: int | None
    content_sha256: str
    request_sha256: str
    vector: tuple[float, ...] | None = None

    def with_vector(self, vector: Sequence[float] | None) -> PreparedWrite:
        return PreparedWrite(**{**{f.name: getattr(self, f.name) for f in fields(self)},
                                "vector": tuple(vector) if vector is not None else None})


@dataclass(frozen=True)
class MemoryReceipt:
    """What an operation did: ids, revisions, and status. Never the fact text.

    ``store_revision`` is the store's mutation revision this operation
    produced (also its ``memory_operations`` sequence). ``replayed`` is true
    when an identical earlier operation's receipt is returned without a new
    effect.
    """

    operation: str
    namespace: str
    memory_id: str
    family_id: str
    revision: int
    status: str
    supersedes: str | None
    store_revision: int
    content_sha256: str
    trust: str | None
    request_sha256: str
    forgotten_ids: tuple[str, ...] = ()
    reason_code: str | None = None
    replayed: bool = False

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["forgotten_ids"] = list(self.forgotten_ids)
        return value

    def canonical(self) -> dict[str, Any]:
        """The stored form (no ``replayed`` flag)."""
        value = self.as_dict()
        value.pop("replayed")
        return value

    @classmethod
    def from_canonical(cls, value: Mapping[str, Any], *, replayed: bool = False) -> MemoryReceipt:
        data = dict(value)
        data["forgotten_ids"] = tuple(data.get("forgotten_ids", ()))
        return cls(**data, replayed=replayed)

    def result_sha256(self) -> str:
        return canonical_sha256(self.canonical())


# Searches and hits


@dataclass(frozen=True)
class TimeRange:
    """``[start, end)`` on one time axis. ``event`` is valid_from or else created_at; ``valid`` overlaps the
    validity interval (records without one never match); ``created`` is storage time."""

    start: str | None
    end: str | None
    field: str = "event"
    source: str = "explicit"
    phrase: str | None = None

    def __post_init__(self) -> None:
        if self.field not in TIME_FIELDS:
            raise MemoryRequestError("/time_range/field", f"must be one of {TIME_FIELDS}", self.field)
        start = canonical_time(self.start, "/time_range/start")
        end = canonical_time(self.end, "/time_range/end")
        if start is None and end is None:
            raise MemoryRequestError("/time_range", "needs a start or an end (unbounded ranges are refused)")
        if start is not None and end is not None and end <= start:
            raise MemoryRequestError("/time_range", "end must be after start")
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemorySearch:
    """A server-built query. ``as_of`` comes from the task, dataset, or trusted session, never from the model."""

    namespace: str
    query: str
    k: int = 10
    as_of: str | None = None
    time_range: TimeRange | None = None
    trust_filter: str | None = None
    key_filter: str | None = None
    include_superseded: bool = False
    ranking: RankingConfig = field(default_factory=RankingConfig)

    def as_dict(self) -> dict[str, Any]:
        return {"namespace": self.namespace, "query": self.query, "k": self.k, "as_of": self.as_of,
                "time_range": self.time_range.as_dict() if self.time_range else None,
                "trust_filter": self.trust_filter, "key_filter": self.key_filter,
                "include_superseded": self.include_superseded, "ranking_sha256": self.ranking.sha256()}


@dataclass(frozen=True)
class SearchHit:
    memory_id: str
    family_id: str
    revision: int
    key: str
    key_variants: tuple[str, ...]
    value: str
    created_at: str
    valid_from: str | None
    valid_to: str | None
    source_refs: tuple[str, ...]
    trust: str
    status: str
    lexical_rank: int | None
    lexical_score: float | None
    vector_rank: int | None
    vector_score: float | None
    fused_score: float

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["key_variants"] = list(self.key_variants)
        value["source_refs"] = list(self.source_refs)
        return value

    def scores(self) -> dict[str, Any]:
        """Bounded score components (rounded, so they read the same everywhere)."""
        return {"lexical_rank": self.lexical_rank, "vector_rank": self.vector_rank,
                "lexical_score": None if self.lexical_score is None else round(self.lexical_score, 6),
                "vector_score": None if self.vector_score is None else round(self.vector_score, 6),
                "fused_score": round(self.fused_score, 9)}


@dataclass(frozen=True)
class SearchResult:
    namespace: str
    query_sha256: str
    hits: tuple[SearchHit, ...]
    mode: str
    degraded: str | None
    time_range: TimeRange | None
    as_of: str | None
    k: int
    k_capped: bool
    query_terms: tuple[str, ...]
    ranking_sha256: str
    embedding_sha256: str | None
    store_revision: int
    candidates: dict[str, int]
    timings: dict[str, float]

    @property
    def memory_ids(self) -> list[str]:
        return [hit.memory_id for hit in self.hits]

    def as_dict(self, *, include_timings: bool = False) -> dict[str, Any]:
        value = {
            "namespace": self.namespace, "query_sha256": self.query_sha256, "hits": [hit.as_dict() for hit in self.hits],
            "mode": self.mode, "degraded": self.degraded,
            "time_range": self.time_range.as_dict() if self.time_range else None, "as_of": self.as_of, "k": self.k,
            "k_capped": self.k_capped, "query_terms": list(self.query_terms), "ranking_sha256": self.ranking_sha256,
            "embedding_sha256": self.embedding_sha256, "store_revision": self.store_revision,
            "candidates": dict(self.candidates),
        }
        if include_timings:
            value["timings"] = dict(self.timings)
        return value


__all__ = [
    "ACTIVE",
    "FORGOTTEN",
    "KEY_RULES_VERSION",
    "MEMORY_SCHEMA_VERSION",
    "MemoryConfig",
    "MemoryConfigMismatch",
    "MemoryConflict",
    "MemoryForgottenError",
    "MemoryIntegrityError",
    "MemoryLimits",
    "MemoryNotFound",
    "MemoryReadOnlyError",
    "MemoryReceipt",
    "MemoryRecord",
    "MemoryRequestError",
    "MemorySearch",
    "MemoryStoreError",
    "MemoryUnavailable",
    "MemoryWrite",
    "PreparedWrite",
    "RankingConfig",
    "SUPERSEDED",
    "SearchHit",
    "SearchResult",
    "TimeRange",
    "Trust",
    "canonical_key",
    "canonical_refs",
    "canonical_time",
    "check_namespace",
    "content_sha256",
    "derive_memory_id",
    "key_variants",
    "utc_now",
]
