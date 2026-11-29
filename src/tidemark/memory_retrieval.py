"""Time-aware hybrid retrieval over a memory store: date rules, filters, both legs, fusion, result blocks.

A search runs in a fixed order:

1. **Date rules.** Without an explicit ``time_range``, a few deterministic
   rules look for an obvious date phrase (an ISO date, "March 14, 2026",
   "April 2026", "in 2025"; relative to ``as_of``: "today", "yesterday",
   "N days/weeks/months ago", "last/this week/month/year", "last Tuesday",
   "in the past N days"). A relative phrase needs ``as_of``; an undated
   question gets no range. There is no model rewriter in this path.
2. **Eligibility in SQL, before scoring.** Namespace, status (active only by
   default; with ``as_of``, the records active at that time; audit callers ask
   for superseded history explicitly), forgotten rows never, ``created_at <=
   as_of``, validity at ``as_of`` when no range is given, the trust filter,
   the key filter, and the time range.
3. **Lexical leg.** FTS5/BM25 over the key variants and the value, limited to
   ``lexical_candidates``. The query is tokenized here and every term is
   quoted, so FTS syntax in user text (``AND``, ``NEAR``, ``*``, ``col:``,
   quotes, parentheses) is query data, never syntax.
4. **Vector leg.** The query is embedded once (before the read transaction
   opens) and compared by exact cosine with every eligible vector of the
   store's embedding identity, streamed in memory-id order with a bounded heap
   of ``vector_candidates``.
5. **Fusion.** Reciprocal-rank fusion, ``sum(1 / (rrf_k + rank))`` over the
   legs that ran. Ties: higher score, then newer event time (when
   ``recency_tiebreak``), then ascending memory id. Each leg orders its own
   ties the same way before ranks are assigned.

FTS-only (``lexical``), vector-only (``vector``), and fused (``hybrid``) are
separate comparison modes in ``RankingConfig``. A hybrid search whose vector
leg is missing (no provider, or the provider fails) is an error unless the
configuration allows that leg to be absent; the result then names the
degraded mode.
"""

from __future__ import annotations

import calendar
import hashlib
import heapq
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any

from .embeddings import EmbeddingError, EmbeddingProvider, as_float32, cosine, decode_vector, norm
from .memory_store import MemoryStore
from .memory_types import (
    MemoryConfigMismatch,
    MemoryRequestError,
    MemorySearch,
    MemoryUnavailable,
    SearchHit,
    SearchResult,
    TimeRange,
    _clean_text,
    canonical_json,
    canonical_key,
    canonical_time,
    format_time,
    parse_time,
)
from .memory_store import _json_list

DATE_RULES_VERSION = "tidemark-date-rules-v1"
RESULT_BLOCK_VERSION = 1
_TERM = re.compile(r"[^\W_]+")
STOPWORDS = {
    "none": frozenset(),
    "en-v1": frozenset("""
        a about above after again against all am an and any are as at be because been before being below between
        both but by can could did do does doing down during each few for from further had has have having he her
        here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
        now of off on once only or other our ours ourselves out over own same she should so some such than that the
        their theirs them themselves then there these they this those through to too under until up very was we
        were what when where which while who whom why will with would you your yours yourself yourselves tell know
        remember please s t don did""".split()),
}
_MONTHS = {name.lower(): index for index, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): index for index, name in enumerate(calendar.month_abbr) if name})
_MONTHS["sept"] = 9
_WEEKDAYS = {name.lower(): index for index, name in enumerate(calendar.day_name)}
_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
            "ten": 10, "a": 1, "an": 1}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_NUMBER = r"(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|a|an)"


def _number(text: str) -> int:
    return int(text) if text.isdigit() else _NUMBERS[text.lower()]


def _day(moment: date) -> datetime:
    return datetime(moment.year, moment.month, moment.day, tzinfo=timezone.utc)


def _month_start(year: int, month: int) -> datetime:
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _add_months(year: int, month: int, delta: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def _range(start: datetime, end: datetime, rule: str, phrase: str) -> TimeRange:
    return TimeRange(format_time(start), format_time(end), field="event", source=f"rule:{rule}", phrase=phrase)


@dataclass(frozen=True)
class _Rule:
    name: str
    pattern: re.Pattern[str]
    relative: bool


_RULES = (
    _Rule("iso_date", re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), False),
    _Rule("month_day_year", re.compile(rf"\b({_MONTH_NAMES})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I), False),
    _Rule("day_month_year", re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b", re.I), False),
    _Rule("month_year", re.compile(rf"\b({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b", re.I), False),
    _Rule("in_year", re.compile(r"\b(?:in|during)\s+(\d{4})\b", re.I), False),
    _Rule("today", re.compile(r"\btoday\b", re.I), True),
    _Rule("yesterday", re.compile(r"\byesterday\b", re.I), True),
    _Rule("past_days", re.compile(rf"\b(?:in\s+the\s+)?(?:past|last)\s+{_NUMBER}\s+days\b", re.I), True),
    _Rule("days_ago", re.compile(rf"\b{_NUMBER}\s+days?\s+ago\b", re.I), True),
    _Rule("weeks_ago", re.compile(rf"\b{_NUMBER}\s+weeks?\s+ago\b", re.I), True),
    _Rule("months_ago", re.compile(rf"\b{_NUMBER}\s+months?\s+ago\b", re.I), True),
    _Rule("last_weekday", re.compile(r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I), True),
    _Rule("last_week", re.compile(r"\blast\s+week\b", re.I), True),
    _Rule("this_week", re.compile(r"\bthis\s+week\b", re.I), True),
    _Rule("last_month", re.compile(r"\blast\s+month\b", re.I), True),
    _Rule("this_month", re.compile(r"\bthis\s+month\b", re.I), True),
    _Rule("last_year", re.compile(r"\blast\s+year\b", re.I), True),
    _Rule("this_year", re.compile(r"\bthis\s+year\b", re.I), True),
)


def parse_date_range(query: str, as_of: str | None) -> tuple[TimeRange | None, dict[str, Any]]:
    """The first matching date rule's ``[start, end)`` event range, or None. Never invents a range.

    Returns ``(range, note)``: the note records the rule, or why a relative
    phrase was skipped (``no_as_of``).
    """
    reference = parse_time(as_of) if as_of else None
    for rule in _RULES:
        match = rule.pattern.search(query)
        if match is None:
            continue
        phrase = match.group(0)
        if rule.relative and reference is None:
            return None, {"rule": rule.name, "skipped": "no_as_of", "phrase": phrase}
        try:
            result = _apply(rule.name, match, reference)
        except ValueError:  # an impossible calendar date such as 2026-02-30 is ignored, not guessed
            continue
        return result, {"rule": rule.name, "phrase": phrase}
    return None, {"rule": None}


def _apply(name: str, match: re.Match[str], reference: datetime | None) -> TimeRange:
    phrase, groups = match.group(0), match.groups()
    if name == "iso_date":
        start = _day(date(int(groups[0]), int(groups[1]), int(groups[2])))
        return _range(start, start + timedelta(days=1), name, phrase)
    if name in ("month_day_year", "day_month_year"):
        month_name, day_text = (groups[0], groups[1]) if name == "month_day_year" else (groups[1], groups[0])
        start = _day(date(int(groups[2]), _MONTHS[month_name.lower()], int(day_text)))
        return _range(start, start + timedelta(days=1), name, phrase)
    if name == "month_year":
        year, month = int(groups[1]), _MONTHS[groups[0].lower()]
        return _range(_month_start(year, month), _month_start(*_add_months(year, month, 1)), name, phrase)
    if name == "in_year":
        year = int(groups[0])
        return _range(_month_start(year, 1), _month_start(year + 1, 1), name, phrase)
    assert reference is not None
    today = _day(reference.date())
    week_start = today - timedelta(days=today.weekday())
    if name == "today":
        return _range(today, today + timedelta(days=1), name, phrase)
    if name == "yesterday":
        return _range(today - timedelta(days=1), today, name, phrase)
    if name == "past_days":
        return _range(today - timedelta(days=_number(groups[0])), today + timedelta(days=1), name, phrase)
    if name == "days_ago":
        start = today - timedelta(days=_number(groups[0]))
        return _range(start, start + timedelta(days=1), name, phrase)
    if name == "weeks_ago":
        start = week_start - timedelta(weeks=_number(groups[0]))
        return _range(start, start + timedelta(weeks=1), name, phrase)
    if name == "months_ago":
        year, month = _add_months(today.year, today.month, -_number(groups[0]))
        return _range(_month_start(year, month), _month_start(*_add_months(year, month, 1)), name, phrase)
    if name == "last_weekday":
        back = (today.weekday() - _WEEKDAYS[groups[0].lower()]) % 7 or 7
        start = today - timedelta(days=back)
        return _range(start, start + timedelta(days=1), name, phrase)
    if name == "last_week":
        return _range(week_start - timedelta(weeks=1), week_start, name, phrase)
    if name == "this_week":
        return _range(week_start, week_start + timedelta(weeks=1), name, phrase)
    if name in ("last_month", "this_month"):
        year, month = _add_months(today.year, today.month, -1 if name == "last_month" else 0)
        return _range(_month_start(year, month), _month_start(*_add_months(year, month, 1)), name, phrase)
    year = today.year - (1 if name == "last_year" else 0)
    return _range(_month_start(year, 1), _month_start(year + 1, 1), name, phrase)


def _descending(moment: str) -> tuple[int, ...]:
    """A sort key that orders canonical (fixed-width) time strings newest first."""
    return tuple(-ord(char) for char in moment)


def query_terms(text: str, *, stopwords: str = "en-v1", max_terms: int = 32) -> tuple[str, ...]:
    """Lower-cased word terms in first-occurrence order, without stopwords, deduplicated, bounded."""
    words = STOPWORDS[stopwords]
    out: list[str] = []
    for term in _TERM.findall(text.casefold()):
        if term not in words and term not in out:
            out.append(term)
        if len(out) >= max_terms:
            break
    return tuple(out)


def fts_match(terms: Sequence[str]) -> str | None:
    """An FTS5 MATCH string with every term quoted (``"term"``, inner quotes doubled), joined by OR."""
    if not terms:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _eligibility(search: MemorySearch, effective_range: TimeRange | None, key_filter: str | None) -> tuple[str, list[Any]]:
    clauses, params = ["m.namespace = ?", "m.status != 'forgotten'"], [search.namespace]
    if search.include_superseded:
        clauses.append("m.status IN ('active', 'superseded')")
    elif search.as_of is not None:
        clauses.append("(m.status = 'active' OR (m.status = 'superseded' AND m.superseded_at > ?))")
        params.append(search.as_of)
    else:
        clauses.append("m.status = 'active'")
    if search.as_of is not None:
        clauses.append("m.created_at <= ?")
        params.append(search.as_of)
        if effective_range is None:
            clauses.append("(m.valid_to IS NULL OR m.valid_to > ?)")
            params.append(search.as_of)
    if search.trust_filter is not None:
        clauses.append("m.trust = ?")
        params.append(search.trust_filter)
    if key_filter is not None:
        clauses.append("m.key = ?")
        params.append(key_filter)
    if effective_range is not None:
        start, end = effective_range.start, effective_range.end
        if effective_range.field == "event":
            column = "COALESCE(m.valid_from, m.created_at)"
            if start:
                clauses.append(f"{column} >= ?")
                params.append(start)
            if end:
                clauses.append(f"{column} < ?")
                params.append(end)
        elif effective_range.field == "created":
            if start:
                clauses.append("m.created_at >= ?")
                params.append(start)
            if end:
                clauses.append("m.created_at < ?")
                params.append(end)
        else:
            clauses.append("(m.valid_from IS NOT NULL OR m.valid_to IS NOT NULL)")
            if end:
                clauses.append("(m.valid_from IS NULL OR m.valid_from < ?)")
                params.append(end)
            if start:
                clauses.append("(m.valid_to IS NULL OR m.valid_to > ?)")
                params.append(start)
    return " AND ".join(clauses), params


class MemoryRetriever:
    """Runs ``MemorySearch`` values against one store. Holds no connection between searches."""

    def __init__(self, store: MemoryStore, embedder: EmbeddingProvider | None = None) -> None:
        self.store = store
        self.embedder = embedder
        if embedder is not None:
            store.check_embedder(embedder)

    def check(self, search: MemorySearch) -> tuple[str, int, bool, str | None, str | None]:
        if search.namespace != self.store.namespace:
            raise MemoryConfigMismatch(f"search for namespace {search.namespace!r} sent to {self.store.namespace!r}")
        limits = self.store.config.limits
        query = _clean_text(search.query, "/query", max_chars=limits.max_query_chars, allow_newlines=True)
        k = search.k
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise MemoryRequestError("/k", "must be a positive integer", k)
        as_of = canonical_time(search.as_of, "/as_of")
        if as_of != search.as_of:
            raise MemoryRequestError("/as_of", "must be a canonical UTC time (YYYY-MM-DDTHH:MM:SSZ)", search.as_of)
        if search.trust_filter not in (None, "trusted", "untrusted"):
            raise MemoryRequestError("/trust_filter", "must be trusted, untrusted, or null", search.trust_filter)
        key_filter = None if search.key_filter is None else canonical_key(search.key_filter, field_name="/key_filter")
        return query, min(k, limits.max_k), k > limits.max_k, as_of, key_filter

    def search(self, search: MemorySearch) -> SearchResult:
        started = time.perf_counter()
        query, k, capped, _, key_filter = self.check(search)
        ranking = search.ranking
        effective_range = search.time_range
        note: dict[str, Any] = {"rule": None}
        if effective_range is None and ranking.date_rules != "none":
            effective_range, note = parse_date_range(query, search.as_of)
        lexical_text = query.replace(effective_range.phrase, " ") if effective_range and effective_range.phrase else query
        terms = query_terms(lexical_text, stopwords=ranking.stopwords, max_terms=ranking.max_query_terms)
        want_lexical = ranking.mode in ("hybrid", "lexical")
        want_vector = ranking.mode in ("hybrid", "vector")
        degraded = None
        query_vector = None
        timings = {"embed_s": 0.0, "fts_s": 0.0, "vector_s": 0.0, "fetch_s": 0.0}
        if want_vector:
            identity = self.store.config.embedding
            problem = None
            if identity is None:
                problem = "store_has_no_embedding_identity"
            elif self.embedder is None:
                problem = "no_embedding_provider"
            else:
                embed_started = time.perf_counter()
                try:
                    query_vector = as_float32(self.embedder.embed_query(query))
                    if len(query_vector) != identity.dimension:
                        raise EmbeddingError(f"query vector has {len(query_vector)} values")
                except EmbeddingError as exc:
                    problem = f"embedding_failed: {exc}"
                timings["embed_s"] = time.perf_counter() - embed_started
            if problem is not None:
                if ranking.mode == "hybrid" and "vector" in ranking.allow_degraded:
                    degraded, want_vector = f"vector_unavailable:{problem.split(':')[0]}", False
                else:
                    raise MemoryUnavailable(f"the vector leg is unavailable ({problem})",
                                            code="memory_unavailable:vector", detail={"reason": problem})
        where, params = _eligibility(search, effective_range, key_filter)
        lexical: list[tuple[str, float]] = []
        vector: list[tuple[str, float]] = []
        with self.store.snapshot_read() as connection:
            revision = connection.execute("SELECT next_revision FROM memory_meta").fetchone()[0] - 1
            match = fts_match(terms)
            if want_lexical and match is not None:
                fts_started = time.perf_counter()
                recency = "COALESCE(m.valid_from, m.created_at) DESC, " if ranking.recency_tiebreak else ""
                rows = connection.execute(
                    f"""SELECT m.memory_id, bm25(memory_fts, ?, ?) AS score
                        FROM memory_fts JOIN memories m ON m.rowid = memory_fts.rowid
                        WHERE memory_fts MATCH ? AND {where}
                        ORDER BY score ASC, {recency}m.memory_id ASC LIMIT ?""",
                    [*ranking.bm25_weights, match, *params, ranking.lexical_candidates]).fetchall()
                lexical = [(row["memory_id"], -row["score"]) for row in rows]
                timings["fts_s"] = time.perf_counter() - fts_started
            if want_vector and query_vector is not None:
                vector_started = time.perf_counter()
                identity = self.store.config.embedding
                query_norm = norm(query_vector)
                cursor = connection.execute(
                    f"""SELECT v.memory_id, v.vector_blob, COALESCE(m.valid_from, m.created_at) AS event
                        FROM memory_vectors v JOIN memories m ON m.memory_id = v.memory_id
                        WHERE v.identity_sha256 = ? AND v.dimension = ? AND {where} ORDER BY v.memory_id""",
                    [identity.sha256(), identity.dimension, *params])
                scored = ((row["memory_id"], cosine(decode_vector(row["vector_blob"], identity.dimension), query_vector,
                                                    right_norm=query_norm), row["event"]) for row in cursor)
                newest_first = ranking.recency_tiebreak
                best = heapq.nsmallest(ranking.vector_candidates, scored, key=lambda item: (
                    -item[1], _descending(item[2]) if newest_first else (), item[0]))
                vector = [(memory_id, score) for memory_id, score, _ in best]
                timings["vector_s"] = time.perf_counter() - vector_started
            fused = self._fuse(lexical, vector, ranking.rrf_k)
            fetch_started = time.perf_counter()
            ids = list(fused)
            rows = {}
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                for row in connection.execute(
                        f"SELECT * FROM memories WHERE memory_id IN ({','.join('?' * len(chunk))})", chunk):
                    rows[row["memory_id"]] = row
            timings["fetch_s"] = time.perf_counter() - fetch_started
        lexical_rank = {memory_id: (rank, score) for rank, (memory_id, score) in enumerate(lexical, 1)}
        vector_rank = {memory_id: (rank, score) for rank, (memory_id, score) in enumerate(vector, 1)}

        def order(memory_id: str) -> tuple[Any, ...]:
            row = rows[memory_id]
            recency = _descending(row["valid_from"] or row["created_at"]) if ranking.recency_tiebreak else ()
            return (-fused[memory_id], recency, memory_id)

        ranked = sorted(fused, key=order)[:k]
        hits = []
        for memory_id in ranked:
            row = rows[memory_id]
            lex, vec = lexical_rank.get(memory_id), vector_rank.get(memory_id)
            hits.append(SearchHit(
                memory_id=memory_id, family_id=row["family_id"], revision=row["revision"], key=row["key"],
                key_variants=tuple(row["key_variants"].split("\n")), value=row["value"], created_at=row["created_at"],
                valid_from=row["valid_from"], valid_to=row["valid_to"], source_refs=_json_list(row["source_refs"]),
                trust=row["trust"], status=row["status"], lexical_rank=lex[0] if lex else None,
                lexical_score=lex[1] if lex else None, vector_rank=vec[0] if vec else None,
                vector_score=vec[1] if vec else None, fused_score=fused[memory_id],
            ))
        timings["total_s"] = time.perf_counter() - started
        mode = ranking.mode if degraded is None else "lexical"
        return SearchResult(
            namespace=self.store.namespace, query_sha256=hashlib.sha256(query.encode("utf-8")).hexdigest(),
            hits=tuple(hits), mode=mode, degraded=degraded, time_range=effective_range, as_of=search.as_of, k=k,
            k_capped=capped, query_terms=terms, ranking_sha256=ranking.sha256(),
            embedding_sha256=self.store.config.embedding.sha256() if self.store.config.embedding else None,
            store_revision=revision, candidates={"lexical": len(lexical), "vector": len(vector), "fused": len(fused),
                                                 "date_rule": note.get("rule"), "date_skipped": note.get("skipped")},
            timings={key: round(value, 6) for key, value in timings.items()},
        )

    @staticmethod
    def _fuse(lexical: Sequence[tuple[str, float]], vector: Sequence[tuple[str, float]], rrf_k: int) -> dict[str, float]:
        scores: dict[str, float] = {}
        for leg in (lexical, vector):
            for rank, (memory_id, _) in enumerate(leg, 1):
                scores[memory_id] = scores.get(memory_id, 0.0) + 1.0 / (rrf_k + rank)
        return scores


def result_block(result: SearchResult, *, max_items: int = 10, max_value_chars: int = 1200,
                 max_total_chars: int = 8000) -> dict[str, Any]:
    """The canonical, bounded block part 6 places in the pinned memory segment (or hands to the compactor).

    Items keep rank order and carry their trust label; scores are left out
    (they are run evidence, not content). A long value is clipped with a
    marker naming its memory id; items past the total budget are omitted and
    counted. An untrusted item makes the whole block ``untrusted``.
    """
    items, used, clipped, omitted = [], 0, 0, 0
    for hit in result.hits:
        if len(items) >= max_items:
            omitted += 1
            continue
        value = hit.value
        if len(value) > max_value_chars:
            value = value[:max_value_chars] + f" [tidemark: value clipped at {max_value_chars} of {len(hit.value)} characters]"
            clipped += 1
        item = {"memory_id": hit.memory_id, "key": hit.key, "value": value, "created_at": hit.created_at,
                "valid_from": hit.valid_from, "valid_to": hit.valid_to, "source_refs": list(hit.source_refs),
                "trust": hit.trust, "revision": hit.revision}
        size = len(canonical_json(item))
        if items and used + size > max_total_chars:
            omitted += 1
            continue
        items.append(item)
        used += size
    return {"version": RESULT_BLOCK_VERSION, "namespace": result.namespace, "items": items,
            "untrusted": any(item["trust"] == "untrusted" for item in items), "clipped_values": clipped,
            "omitted_items": omitted}


def result_block_sha256(block: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(block).encode("utf-8")).hexdigest()


__all__ = [
    "DATE_RULES_VERSION",
    "MemoryRetriever",
    "STOPWORDS",
    "fts_match",
    "parse_date_range",
    "query_terms",
    "result_block",
    "result_block_sha256",
]
