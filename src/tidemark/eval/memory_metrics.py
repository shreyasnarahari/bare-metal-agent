"""Retrieval metrics and memory correctness checks, small enough to check by hand.

- ``recall_at_k``: 1 when at least one gold (currently valid evidence) id is in
  the top k, else 0. ``coverage_at_k``: the fraction of all gold ids in the top
  k (for questions that need several facts).
- ``ndcg_at_k``: exponential gain ``(2**rel - 1) / log2(rank + 1)``, divided by
  the ideal ordering of the same labels; with binary labels this is ordinary
  binary NDCG.
- Ranked lists are deduplicated (first occurrence wins) before scoring. A
  query with no gold ids has a zero denominator: its value is ``None`` and it
  is counted under ``null_queries``, never averaged as 0 or 1.

The checks below look at stored state, not scores: an ordinary search never
returns both sides of a supersession chain; a forgotten value appears in no
table, FTS match, vector row, search (ordinary or audit), database file, WAL,
or snapshot; time filters keep exactly the records whose chosen time axis
falls in range. Fake-embedding results verify arithmetic only; they are never
a semantic recall claim.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from statistics import fmean
from typing import Any


def dedupe(ranked: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out = []
    for item in ranked:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float | None:
    gold = set(gold)
    if not gold:
        return None
    return 1.0 if any(item in gold for item in dedupe(ranked)[:k]) else 0.0


def coverage_at_k(ranked: Sequence[str], gold: Iterable[str], k: int) -> float | None:
    gold = set(gold)
    if not gold:
        return None
    return len(gold & set(dedupe(ranked)[:k])) / len(gold)


def ndcg_at_k(ranked: Sequence[str], relevance: Mapping[str, float], k: int) -> float | None:
    labels = {item: float(grade) for item, grade in relevance.items() if grade > 0}
    if not labels:
        return None
    dcg = sum((2 ** labels.get(item, 0.0) - 1) / math.log2(rank + 2) for rank, item in enumerate(dedupe(ranked)[:k]))
    ideal = sorted(labels.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    return dcg / idcg


def evaluate_rankings(rows: Iterable[Mapping[str, Any]], ks: Sequence[int] = (5, 10)) -> dict[str, Any]:
    """Per-query and mean Recall@k, all-gold coverage@k, and NDCG@k. Rows: ``{id, ranked, relevance}``."""
    per_query = []
    for row in rows:
        relevance = {key: value for key, value in row["relevance"].items() if value > 0}
        item = {"id": row["id"], "gold": sorted(relevance)}
        for k in ks:
            item[f"recall@{k}"] = recall_at_k(row["ranked"], relevance, k)
            item[f"coverage@{k}"] = coverage_at_k(row["ranked"], relevance, k)
            item[f"ndcg@{k}"] = ndcg_at_k(row["ranked"], relevance, k)
        per_query.append(item)
    summary: dict[str, Any] = {"queries": len(per_query),
                               "null_queries": sum(1 for item in per_query if not item["gold"])}
    for k in ks:
        for name in (f"recall@{k}", f"coverage@{k}", f"ndcg@{k}"):
            values = [item[name] for item in per_query if item[name] is not None]
            summary[name] = round(fmean(values), 6) if values else None
    return {"summary": summary, "per_query": per_query}


def supersession_check(results: Mapping[str, Sequence[Mapping[str, Any]]], *, audit_queries: Iterable[str] = (),
                       expectations: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """No ordinary result holds two records of one family; audit queries may show the history.

    ``results``: query id -> hits (``memory_id``, ``family_id``).
    ``expectations``: ``{query, present: [...], absent: [...]}``, e.g. the new
    fact present and the old one absent for an ordinary query, or both present
    for an audit query.
    """
    audit = set(audit_queries)
    problems = []
    for query_id, hits in results.items():
        families = [hit["family_id"] for hit in hits]
        duplicates = sorted({family for family in families if families.count(family) > 1})
        if duplicates and query_id not in audit:
            problems.append(f"{query_id}: both sides of a chain returned ({duplicates})")
    checked = 0
    for expectation in expectations:
        checked += 1
        returned = {hit["memory_id"] for hit in results.get(expectation["query"], ())}
        missing = sorted(set(expectation.get("present", ())) - returned)
        leaked = sorted(set(expectation.get("absent", ())) & returned)
        if missing:
            problems.append(f"{expectation['query']}: expected {missing}")
        if leaked:
            problems.append(f"{expectation['query']}: returned superseded or excluded {leaked}")
    return {"passed": not problems, "problems": problems, "queries": len(results), "expectations": checked}


def _terms(text: str) -> list[str]:
    return [term for term in re.findall(r"[^\W_]+", text.casefold()) if len(term) > 3]


def deletion_check(store: Any, forgotten: Mapping[str, str], *, retriever: Any = None,
                   files: Iterable[str | Path] = (), namespace: str | None = None) -> dict[str, Any]:
    """Look for every forgotten value everywhere it could survive (see the module docstring)."""
    from ..memory_types import MemorySearch, MemoryUnavailable, RankingConfig

    problems: list[str] = []
    files = [Path(path) for path in files]
    with store.snapshot_read() as connection:
        for memory_id, value in forgotten.items():
            row = connection.execute("SELECT status, key, value, key_variants, source_refs FROM memories "
                                     "WHERE memory_id = ?", (memory_id,)).fetchone()
            if row is None or row["status"] != "forgotten" or any(row[name] is not None for name in
                                                                 ("key", "value", "key_variants", "source_refs")):
                problems.append(f"{memory_id}: row is not a blank tombstone")
            if connection.execute("SELECT count(*) FROM memories WHERE instr(value, ?) > 0", (value,)).fetchone()[0]:
                problems.append(f"{memory_id}: value text still stored in a row")
            if connection.execute("SELECT count(*) FROM memory_vectors WHERE memory_id = ?", (memory_id,)).fetchone()[0]:
                problems.append(f"{memory_id}: vector row remains")
            if connection.execute("SELECT count(*) FROM memory_sources WHERE memory_id = ?", (memory_id,)).fetchone()[0]:
                problems.append(f"{memory_id}: source links remain")
            if not connection.execute("SELECT count(*) FROM memory_tombstones WHERE memory_id = ?",
                                      (memory_id,)).fetchone()[0]:
                problems.append(f"{memory_id}: no tombstone")
            terms = _terms(value)
            if terms:
                match = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
                rowid = connection.execute("SELECT rowid FROM memories WHERE memory_id = ?", (memory_id,)).fetchone()
                found = {r[0] for r in connection.execute("SELECT rowid FROM memory_fts WHERE memory_fts MATCH ?", (match,))}
                if rowid is not None and rowid[0] in found:
                    problems.append(f"{memory_id}: FTS still matches the forgotten row")
    skipped = []
    if retriever is not None:
        for memory_id, value in forgotten.items():
            for mode in ("lexical", "hybrid"):
                for include_superseded in (False, True):
                    try:
                        result = retriever.search(MemorySearch(
                            namespace=namespace or store.namespace, query=value[:900], k=20,
                            include_superseded=include_superseded, ranking=RankingConfig(mode=mode)))
                    except MemoryUnavailable as exc:  # a fake embedder declares no vector for this text
                        skipped.append(f"{memory_id}: {mode} search skipped ({exc.code})")
                        continue
                    if memory_id in result.memory_ids:
                        problems.append(f"{memory_id}: returned by {mode} "
                                        f"{'audit' if include_superseded else 'ordinary'} search")
    for path in files:
        if path.is_file():
            data = path.read_bytes()
            for memory_id, value in forgotten.items():
                if value.encode("utf-8") in data:
                    problems.append(f"{memory_id}: value bytes found in {path.name}")
    return {"passed": not problems, "problems": problems, "forgotten": len(forgotten), "skipped": skipped,
            "files_scanned": [path.name for path in files if path.is_file()]}


def time_filter_check(cases: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Each case: ``{id, expected_range, actual_range, eligible, ineligible, returned}``."""
    problems = []
    checked = 0
    for case in cases:
        checked += 1
        expected, actual = case.get("expected_range"), case.get("actual_range")
        if expected is None and actual is not None:
            problems.append(f"{case['id']}: a range was invented for an undated question ({actual})")
        elif expected is not None and (actual is None or any(actual.get(k) != v for k, v in expected.items())):
            problems.append(f"{case['id']}: range {actual} is not {expected}")
        leaked = sorted(set(case.get("ineligible", ())) & set(case.get("returned", ())))
        if leaked:
            problems.append(f"{case['id']}: out-of-range records returned ({leaked})")
    return {"passed": not problems, "problems": problems, "checked": checked}


__all__ = [
    "coverage_at_k",
    "dedupe",
    "deletion_check",
    "evaluate_rankings",
    "ndcg_at_k",
    "recall_at_k",
    "supersession_check",
    "time_filter_check",
]
