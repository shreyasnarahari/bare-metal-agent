"""The labeled cross-session memory fixture, the CPU memory gate, and the workloads behind the memory smoke.

``memory_gate`` (notebook ``tidemark-memory-gate``, CPU only) runs:

1. the FTS5 capability probe;
2. the hand-computed metric cases;
3. the fixture (``tests/fixtures/tidemark_memory/cross_session_v1.json``)
   through the real SQLite/FTS5 store with its declared fake vectors, in
   hybrid, lexical, and vector modes: write outcomes (idempotent retry,
   refused root write, refused stale supersession), gold ids, excluded ids,
   date ranges, trust labels, supersession, deletion, and verification;
4. the same fixture built twice in separate directories (identical receipts
   and rankings);
5. snapshot, mirror, prune, and restore, including an old snapshot restored
   with the tombstone ledger and torn, altered, wrong-model, wrong-revision,
   and existing-target refusals;
6. a fact written through one store and read back through fresh connections;
7. two concurrent supersessions of one record (exactly one wins);
8. the indexing/query workload under T4 and L4 budgets with fake model-ready
   episodes in parallel (serial-equivalent rankings, bounded queues, writer
   and episode progress).

The fake vectors check arithmetic and plumbing; no number from them is a
retrieval-quality claim. The live smoke repeats the fixture and the
cross-connection check with the real pinned embedding model.
"""

from __future__ import annotations

import json
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from ..embeddings import EmbeddingProvider, FakeEmbeddingProvider, HashEmbedder
from ..memory_backup import (
    MemorySnapshotter,
    latest_snapshot,
    list_snapshots,
    read_manifest,
    restore_snapshot,
    verify_snapshot,
)
from ..memory_retrieval import MemoryRetriever, result_block, result_block_sha256
from ..memory_service import EmbeddingService, MemoryWriter, index_writes, pipeline_settings, rss_mib
from ..memory_store import MemoryStore, probe_fts5
from ..memory_types import (
    MemoryConfig,
    MemoryConfigMismatch,
    MemoryConflict,
    MemoryIntegrityError,
    MemorySearch,
    MemoryWrite,
    RankingConfig,
    canonical_key,
)
from .memory_metrics import (
    coverage_at_k,
    deletion_check,
    evaluate_rankings,
    ndcg_at_k,
    recall_at_k,
    supersession_check,
    time_filter_check,
)

FIXTURE_VERSION = "tidemark_memory_cross_session_v1"
FIXTURE_PATH = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "tidemark_memory" / "cross_session_v1.json"
MODES = ("hybrid", "lexical", "vector")
FAKE_NOTE = "fake declared vectors: arithmetic and plumbing only, not a semantic retrieval result"


class FixtureError(ValueError):
    """The fixture file is malformed."""


# The fixture


def load_fixture(path: str | Path = FIXTURE_PATH) -> dict[str, Any]:
    fixture = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if fixture.get("version") != FIXTURE_VERSION:
        problems.append(f"version {fixture.get('version')!r}")
    sessions = {session["id"] for session in fixture["sessions"]}
    labels, stored = set(), set()
    width = len(fixture["axes"])
    for op in fixture["operations"]:
        if op["label"] in labels:
            problems.append(f"duplicate label {op['label']}")
        labels.add(op["label"])
        if op["session"] not in sessions:
            problems.append(f"{op['label']}: unknown session")
        if op["op"] == "write":
            if len(op["vector"]) != width:
                problems.append(f"{op['label']}: vector width")
            if op.get("expect", "stored") == "stored":
                stored.add(op["label"])
        elif op["op"] == "forget" and op["target"] not in stored:
            problems.append(f"{op['label']}: unknown target")
    ids = [query["id"] for query in fixture["queries"]]
    if len(ids) != len(set(ids)):
        problems.append("duplicate query ids")
    for query in fixture["queries"]:
        if len(query["vector"]) != width:
            problems.append(f"{query['id']}: vector width")
        unknown = (set(query["gold"]) | set(query["excluded"])) - stored
        if unknown:
            problems.append(f"{query['id']}: unknown labels {sorted(unknown)}")
    if problems:
        raise FixtureError("; ".join(problems))
    return fixture


def fixture_config(fixture: Mapping[str, Any], provider: EmbeddingProvider | None) -> MemoryConfig:
    return MemoryConfig(namespace=fixture["namespace"], embedding=provider.identity if provider else None)


def fixture_provider(fixture: Mapping[str, Any]) -> FakeEmbeddingProvider:
    """The fixture's declared vectors, keyed by the exact document text the store embeds and by query text."""
    template = MemoryConfig(namespace=fixture["namespace"])
    documents = {template.document_text(canonical_key(op["key"]), op["value"]): op["vector"]
                 for op in fixture["operations"] if op["op"] == "write"}
    queries = {query["query"]: query["vector"] for query in fixture["queries"]}
    return FakeEmbeddingProvider(documents, queries=queries, name="fixture-topic-axes")


def _ref(sessions: Mapping[str, Mapping[str, Any]], session: str, seq: int) -> str:
    return f"{sessions[session]['episode_id']}:{seq}"


def build_fixture_store(fixture: Mapping[str, Any], path: str | Path, *, provider: EmbeddingProvider,
                        stop_before: str | None = None) -> dict[str, Any]:
    """Apply the fixture's operations in order (optionally stopping before a label) and check each outcome."""
    sessions = {session["id"]: session for session in fixture["sessions"]}
    store = MemoryStore(path, fixture_config(fixture, provider), embedder=provider)
    labels: dict[str, str] = {}
    outcomes = []
    for op in fixture["operations"]:
        if op["label"] == stop_before:
            break
        session = sessions[op["session"]]
        refs = tuple(_ref(sessions, op["session"], seq) for seq in op["refs"])
        receipt, actual = None, None
        try:
            if op["op"] == "write":
                receipt = store.write(MemoryWrite(
                    key=op["key"], value=op["value"], source_refs=refs, trust=op["trust"],
                    aliases=tuple(op.get("aliases", ())), valid_from=op.get("valid_from"), valid_to=op.get("valid_to"),
                    supersedes=labels[op["supersedes"]] if op.get("supersedes") else None, created_at=session["at"]))
                actual = "replayed" if receipt.replayed else "stored"
                if actual == "stored":
                    labels[op["label"]] = receipt.memory_id
                elif op.get("same_as") and receipt.memory_id != labels.get(op["same_as"]):
                    actual = "replayed_wrong_id"
            else:
                receipt = store.forget(labels[op["target"]], op["reason"], refs, at=session["at"])
                actual = "forgotten"
        except MemoryConflict as exc:
            actual = f"error:{exc.reason}"
        expected = op.get("expect", "forgotten" if op["op"] == "forget" else "stored")
        outcomes.append({"label": op["label"], "expected": expected, "actual": actual, "passed": expected == actual,
                         "receipt": receipt.as_dict() if receipt else None})
    return {"store": store, "labels": labels, "outcomes": outcomes}


def run_fixture_queries(store: MemoryStore, fixture: Mapping[str, Any], labels: Mapping[str, str], *,
                        embedder: EmbeddingProvider | None, ranking: RankingConfig, k: int = 10) -> list[dict[str, Any]]:
    retriever = MemoryRetriever(store, embedder)
    label_of = {memory_id: label for label, memory_id in labels.items()}
    rows = []
    for query in fixture["queries"]:
        as_of = query["as_of"] if "as_of" in query else fixture["default_as_of"]
        result = retriever.search(MemorySearch(
            namespace=store.namespace, query=query["query"], k=k, as_of=as_of,
            include_superseded=bool(query.get("include_superseded")), ranking=ranking))
        block = result_block(result)
        rows.append({
            "id": query["id"], "ranked": [label_of.get(hit.memory_id, hit.memory_id) for hit in result.hits],
            "ranked_ids": result.memory_ids,
            "hits": [{"memory_id": hit.memory_id, "label": label_of.get(hit.memory_id), "family_id": hit.family_id,
                      "trust": hit.trust, "status": hit.status, **hit.scores()} for hit in result.hits],
            "time_range": result.time_range.as_dict() if result.time_range else None, "mode": result.mode,
            "degraded": result.degraded, "candidates": result.candidates, "query_terms": list(result.query_terms),
            "result_block_sha256": result_block_sha256(block), "untrusted_block": block["untrusted"],
        })
    return rows


def score_fixture(fixture: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], labels: Mapping[str, str]) -> dict[str, Any]:
    """Metrics plus per-query expectations. Structural expectations (excluded ids, date ranges, trust labels,
    chains) hold for any embedder; gold-in-top-5 is required only where the caller asks."""
    queries = {query["id"]: query for query in fixture["queries"]}
    metrics = evaluate_rankings([{"id": row["id"], "ranked": row["ranked"], "relevance": queries[row["id"]]["gold"]}
                                 for row in rows])
    expectations, time_cases, chain_expectations = [], [], []
    for row in rows:
        query = queries[row["id"]]
        top5 = row["ranked"][:5]
        leaked = sorted(set(query["excluded"]) & set(row["ranked"]))
        trust = query.get("expect_trust", {})
        wrong_trust = sorted(label for label, level in trust.items()
                             if any(hit["label"] == label and hit["trust"] != level for hit in row["hits"]))
        expected_range = query.get("expected_range")
        actual_range = row["time_range"]
        range_ok = (expected_range is None and actual_range is None) or (
            expected_range is not None and actual_range is not None
            and all(actual_range.get(key) == value for key, value in expected_range.items()))
        gold_ok = all(label in top5 for label in query["gold"])
        expectations.append({"id": row["id"], "gold_in_top5": gold_ok, "excluded_leaked": leaked,
                             "range_ok": range_ok, "wrong_trust": wrong_trust,
                             "untrusted_block": row["untrusted_block"],
                             "structural_ok": not leaked and range_ok and not wrong_trust})
        time_cases.append({"id": row["id"], "expected_range": expected_range, "actual_range": actual_range,
                           "ineligible": query["excluded"] if expected_range else (), "returned": row["ranked"]})
        chain_expectations.append({"query": row["id"], "present": [labels[label] for label in query["gold"]] if gold_ok
                                   else [], "absent": [labels[label] for label in query["excluded"] if label in labels]})
    chains = supersession_check({row["id"]: row["hits"] for row in rows},
                                audit_queries=[q["id"] for q in fixture["queries"] if q.get("audit")],
                                expectations=chain_expectations)
    return {"metrics": metrics, "expectations": expectations,
            "structural_passed": all(item["structural_ok"] for item in expectations) and chains["passed"],
            "gold_passed": all(item["gold_in_top5"] for item in expectations),
            "supersession": chains, "time_filters": time_filter_check(time_cases)}


def metric_case_check(fixture: Mapping[str, Any]) -> dict[str, Any]:
    """The hand-computed metric cases, compared exactly (to 1e-12)."""
    problems = []
    for case in fixture["metric_cases"]:
        actual = {"recall": recall_at_k(case["ranked"], case["relevance"], case["k"]),
                  "coverage": coverage_at_k(case["ranked"], case["relevance"], case["k"]),
                  "ndcg": ndcg_at_k(case["ranked"], case["relevance"], case["k"])}
        for name, value in actual.items():
            expected = case[name]
            if (expected is None) != (value is None) or (expected is not None and abs(expected - value) > 1e-12):
                problems.append(f"{case['id']}.{name}: {value} != {expected}")
    return {"passed": not problems, "problems": problems, "cases": len(fixture["metric_cases"])}


def fixture_report(fixture: Mapping[str, Any], work_dir: str | Path, *, provider: EmbeddingProvider | None = None,
                   modes: Sequence[str] = MODES, require_gold: bool = True) -> dict[str, Any]:
    """Build the fixture store once, query it in every mode, and run the deletion and verification checks."""
    work_dir = Path(work_dir)
    provider = provider or fixture_provider(fixture)
    built = build_fixture_store(fixture, work_dir / "fixture.sqlite3", provider=provider)
    store, labels = built["store"], built["labels"]
    try:
        by_mode = {}
        for mode in modes:
            rows = run_fixture_queries(store, fixture, labels, embedder=provider, ranking=RankingConfig(mode=mode))
            by_mode[mode] = {"rows": rows, **score_fixture(fixture, rows, labels)}
        forgotten = {labels[op["target"]]: next(w["value"] for w in fixture["operations"] if w["label"] == op["target"])
                     for op in fixture["operations"] if op["op"] == "forget"}
        deletion = deletion_check(store, forgotten, retriever=MemoryRetriever(store, provider),
                                  files=[store.path, Path(f"{store.path}-wal")])
        verify = store.verify()
        receipts = [item["receipt"] for item in built["outcomes"]]
    finally:
        store.close()
    gold_ok = all(by_mode[mode]["gold_passed"] for mode in modes if mode == "hybrid") if require_gold else True
    passed = (all(item["passed"] for item in built["outcomes"]) and verify["passed"] and deletion["passed"]
              and all(by_mode[mode]["structural_passed"] and by_mode[mode]["time_filters"]["passed"] for mode in modes)
              and gold_ok)
    return {
        "passed": passed, "embedding": {**provider.identity.as_dict(), "sha256": provider.identity.sha256()},
        "semantic": provider.identity.semantic, "note": None if provider.identity.semantic else FAKE_NOTE,
        "outcomes": [{key: item[key] for key in ("label", "expected", "actual", "passed")} for item in built["outcomes"]],
        "receipts": receipts, "labels": labels,
        "modes": {mode: {"metrics": value["metrics"]["summary"], "per_query": value["metrics"]["per_query"],
                         "gold_passed": value["gold_passed"], "structural_passed": value["structural_passed"],
                         "expectations": value["expectations"], "supersession": value["supersession"],
                         "time_filters": value["time_filters"],
                         "rankings": {row["id"]: row["ranked_ids"] for row in value["rows"]},
                         "result_blocks": {row["id"]: row["result_block_sha256"] for row in value["rows"]}}
                  for mode, value in by_mode.items()},
        "deletion": deletion, "verify": verify,
    }


# Backups, connections, concurrency


def backup_round_trip(fixture: Mapping[str, Any], work_dir: str | Path, *,
                      provider: EmbeddingProvider | None = None) -> dict[str, Any]:
    """Snapshot before and after the forget, prune, restore both (the old one with the ledger), and refuse
    torn, altered, wrong-model, wrong-revision, and existing-target restores."""
    work_dir = Path(work_dir)
    provider = provider or fixture_provider(fixture)
    config = fixture_config(fixture, provider)
    forget_op = next(op for op in fixture["operations"] if op["op"] == "forget")
    built = build_fixture_store(fixture, work_dir / "live" / "memory.sqlite3", provider=provider,
                                stop_before=forget_op["label"])
    store, labels = built["store"], built["labels"]
    checks: dict[str, Any] = {}
    snapshotter = MemorySnapshotter(store, work_dir / "snapshots", work_dir / "drive", min_interval_s=0, keep=2)
    try:
        old = snapshotter.force("before_forget")
        kept_old = work_dir / "old-copy"
        kept_old.mkdir(parents=True, exist_ok=True)
        for name in (Path(old["path"]).name, Path(old["manifest_path"]).name):
            shutil.copy2(Path(old["manifest_path"]).parent / name, kept_old / name)
        sessions = {session["id"]: session for session in fixture["sessions"]}
        target = labels[forget_op["target"]]
        value = next(op["value"] for op in fixture["operations"] if op["label"] == forget_op["target"])
        store.forget(target, forget_op["reason"], tuple(_ref(sessions, forget_op["session"], seq) for seq in forget_op["refs"]),
                     at=sessions[forget_op["session"]]["at"])
        new = snapshotter.force("after_forget")
        status = snapshotter.status()
        checks["pruned_old_snapshots"] = (status["stale_snapshots_with_forgotten_text"] == []
                                          and [rev for rev, _ in list_snapshots(work_dir / "drive")] == [new["store_revision"]])
        checks["durable"] = status["durability_lag"] == 0 and not status["failures"]
        live_rankings = run_fixture_queries(store, fixture, labels, embedder=provider, ranking=RankingConfig())
        ledger = snapshotter.ledger.entries(store.namespace)
        revision = store.revision
    finally:
        snapshotter.close()
        store.close()
    drive_manifest = latest_snapshot(work_dir / "drive", fixture["namespace"])
    checks["verify_drive_snapshot"] = verify_snapshot(drive_manifest, config=config, expected_revision=revision)["passed"]
    restored = restore_snapshot(drive_manifest, work_dir / "restored" / "new.sqlite3", config=config,
                                tombstones=ledger, expected_revision=revision)
    again = MemoryStore(work_dir / "restored" / "new.sqlite3", config, embedder=provider)
    try:
        restored_rankings = run_fixture_queries(again, fixture, labels, embedder=provider, ranking=RankingConfig())
        checks["restored_rankings_equal"] = ([row["ranked_ids"] for row in restored_rankings]
                                             == [row["ranked_ids"] for row in live_rankings])
    finally:
        again.close()
    old_manifest = kept_old / Path(old["manifest_path"]).name
    old_restore = restore_snapshot(old_manifest, work_dir / "restored" / "old.sqlite3", config=config, tombstones=ledger,
                                   expected_revision=revision)
    checks["old_snapshot_tombstones_reapplied"] = old_restore["tombstones_reapplied"] == [target]
    checks["old_snapshot_missing_operations"] = old_restore["missing_operations"] == 1
    old_store = MemoryStore(work_dir / "restored" / "old.sqlite3", config, embedder=provider)
    try:
        deletion = deletion_check(old_store, {target: value}, retriever=MemoryRetriever(old_store, provider),
                                  files=[old_store.path, drive_manifest.parent / read_manifest(drive_manifest)["database_file"]])
    finally:
        old_store.close()
    checks["no_forgotten_text_after_restore"] = deletion["passed"]
    refusals = {}
    database = drive_manifest.parent / read_manifest(drive_manifest)["database_file"]
    original = database.read_bytes()
    try:
        database.write_bytes(original[: len(original) // 2])
        refusals["torn"] = _refused(lambda: restore_snapshot(drive_manifest, work_dir / "r" / "torn.sqlite3", config=config))
        database.write_bytes(original[:100] + bytes([original[100] ^ 1]) + original[101:])
        refusals["altered"] = _refused(lambda: restore_snapshot(drive_manifest, work_dir / "r" / "alt.sqlite3", config=config))
    finally:
        database.write_bytes(original)
    other = MemoryConfig(namespace=fixture["namespace"], embedding=HashEmbedder(len(fixture["axes"])).identity)
    refusals["wrong_model"] = _refused(lambda: restore_snapshot(drive_manifest, work_dir / "r" / "model.sqlite3", config=other),
                                       MemoryConfigMismatch)
    refusals["wrong_revision"] = _refused(lambda: restore_snapshot(drive_manifest, work_dir / "r" / "rev.sqlite3",
                                                                   config=config, expected_revision=revision - 1))
    refusals["existing_target"] = _refused(lambda: restore_snapshot(drive_manifest, work_dir / "restored" / "new.sqlite3",
                                                                    config=config), FileExistsError)
    checks["refusals"] = all(refusals.values())
    return {"passed": all(checks.values()), "checks": checks, "refusals": refusals, "restore": restored,
            "old_restore": {key: old_restore[key] for key in ("tombstones_reapplied", "missing_operations", "store_revision")},
            "snapshot_revisions": {"before_forget": old["store_revision"], "after_forget": new["store_revision"]},
            "deletion": deletion}


def _refused(action: Callable[[], Any], error: type[BaseException] | tuple[type[BaseException], ...] =
             (MemoryIntegrityError, MemoryConfigMismatch)) -> bool:
    try:
        action()
    except error:
        return True
    return False


def cross_connection_smoke(directory: str | Path, provider: EmbeddingProvider, *,
                           namespace: str = "smoke.cross-connection") -> dict[str, Any]:
    """Write one fact, close every connection, then find it from a fresh store with all fields intact."""
    directory = Path(directory)
    path = directory / f"{namespace}.sqlite3"
    if path.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(f"{path}{suffix}").unlink(missing_ok=True)
    config = MemoryConfig(namespace=namespace, embedding=provider.identity)
    write = MemoryWrite(key="smoke.favorite_tool", value="The user's favorite debugging tool is strace.",
                        source_refs=("ep_memory_smoke_a:3", "ep_memory_smoke_a:5"), trust="untrusted",
                        aliases=("favourite tool",), valid_from="2026-03-01T00:00:00Z", created_at="2026-03-02T10:00:00Z")
    first = MemoryStore(path, config, embedder=provider)
    try:
        receipt = first.write(write)
    finally:
        first.close()
    second = MemoryStore(path, config, embedder=provider)
    try:
        result = MemoryRetriever(second, provider).search(MemorySearch(
            namespace=namespace, query="Which debugging tool does the user like best?", k=5,
            as_of="2026-03-10T00:00:00Z"))
        record = second.get(receipt.memory_id)
        verify = second.verify()
    finally:
        second.close()
    hit = result.hits[0] if result.hits else None
    checks = {
        "found_first": hit is not None and hit.memory_id == receipt.memory_id,
        "namespace": record.namespace == namespace,
        "source_refs": record.source_refs == ("ep_memory_smoke_a:3", "ep_memory_smoke_a:5"),
        "timestamps": (record.created_at, record.valid_from) == ("2026-03-02T10:00:00Z", "2026-03-01T00:00:00Z"),
        "trust": record.trust == "untrusted" and (hit is None or hit.trust == "untrusted"),
        "verify": verify["passed"],
    }
    return {"passed": all(checks.values()), "checks": checks, "memory_id": receipt.memory_id,
            "store_revision": receipt.store_revision, "mode": result.mode, "hits": len(result.hits),
            "embedding_sha256": provider.identity.sha256()}


def concurrent_supersession(directory: str | Path, provider: EmbeddingProvider | None = None) -> dict[str, Any]:
    """Two workers supersede the same record at once: one receipt, one ``predecessor_not_active``."""
    provider = provider or HashEmbedder(16)
    store = MemoryStore(Path(directory) / "concurrent.sqlite3",
                        MemoryConfig(namespace="gate.concurrency", embedding=provider.identity), embedder=provider)
    try:
        root = store.write(MemoryWrite(key="shared.fact", value="Version one.", source_refs=("ep_c:1",), trust="trusted"))
        barrier = threading.Barrier(2)
        prepared = [store.prepare(MemoryWrite(key="shared.fact", value=f"Version two from worker {index}.",
                                              source_refs=(f"ep_c:{index + 2}",), trust="trusted",
                                              supersedes=root.memory_id)) for index in range(2)]
        outcomes: list[str] = []

        def commit(item: Any) -> None:
            barrier.wait()
            try:
                outcomes.append("stored:" + store.commit(item).memory_id)
            except MemoryConflict as exc:
                outcomes.append(f"error:{exc.reason}")

        threads = [threading.Thread(target=commit, args=(item,)) for item in prepared]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        active = store.records(status="active")
        verify = store.verify()
    finally:
        store.close()
    stored = [item for item in outcomes if item.startswith("stored:")]
    passed = (len(stored) == 1 and outcomes.count("error:predecessor_not_active") == 1 and len(active) == 1
              and verify["passed"])
    return {"passed": passed, "outcomes": sorted(item if item.startswith("error:") else "stored" for item in outcomes),
            "active_records": len(active)}


# Workloads for the utilization smoke and the autotune


_TOPICS = ("billing", "search", "ingest", "alerts", "storage", "auth", "reports", "mobile", "exports", "backups",
           "pricing", "onboarding")
_STATUSES = ("on track", "blocked on review", "waiting for budget", "shipped", "paused", "at risk")
_OWNERS = ("Rui", "Ines", "Tomas", "Leonor", "Duarte", "Marta", "Joao", "Beatriz")


def synthetic_writes(count: int = 256, *, episode: str = "ep_memory_workload") -> tuple[list[MemoryWrite], list[dict[str, Any]]]:
    """A deterministic project-status corpus and queries with their gold keys (for throughput and determinism;
    its recall with a real model is reported as a smoke number, not a benchmark)."""
    writes, queries = [], []
    for index in range(count):
        topic = _TOPICS[index % len(_TOPICS)]
        project = f"{topic}-{index // len(_TOPICS):02d}"
        owner = _OWNERS[(index * 5) % len(_OWNERS)]
        status = _STATUSES[(index * 7) % len(_STATUSES)]
        writes.append(MemoryWrite(
            key=f"project.{project}.status", value=f"Project {project} is {status}; {owner} owns the {topic} work "
            f"and the next review is in week {index % 52 + 1}.", source_refs=(f"{episode}:{index}",), trust="trusted",
            created_at=f"2026-0{index % 9 + 1}-{index % 28 + 1:02d}T08:00:00Z"))
        if index % 8 == 0:
            queries.append({"id": f"q{index:04d}", "query": f"Who owns the {topic} work on project {project}?",
                            "gold_key": f"project.{project}.status"})
    return writes, queries


def _workload_store(path: Path, provider: EmbeddingProvider, namespace: str, **options: Any) -> MemoryStore:
    for suffix in ("", "-wal", "-shm"):
        Path(f"{path}{suffix}").unlink(missing_ok=True)
    return MemoryStore(path, MemoryConfig(namespace=namespace, embedding=provider.identity), **options)


def serial_rankings(directory: str | Path, provider: EmbeddingProvider, writes: Sequence[MemoryWrite],
                    queries: Sequence[Mapping[str, Any]], *, ranking: RankingConfig = RankingConfig(), k: int = 10,
                    namespace: str = "memory.workload") -> dict[str, list[str]]:
    """The reference: one write at a time, one query at a time, no service, no queues."""
    store = _workload_store(Path(directory) / f"{namespace}.sqlite3", provider, namespace, embedder=provider)
    try:
        for write in writes:
            store.write(write)
        retriever = MemoryRetriever(store, provider)
        return {query["id"]: retriever.search(MemorySearch(namespace=namespace, query=query["query"], k=k,
                                                           ranking=ranking)).memory_ids for query in queries}
    finally:
        store.close()


def run_memory_workload(directory: str | Path, provider: EmbeddingProvider, writes: Sequence[MemoryWrite],
                        queries: Sequence[Mapping[str, Any]], *, settings: Mapping[str, int],
                        ranking: RankingConfig = RankingConfig(), k: int = 10, namespace: str = "memory.workload",
                        service: EmbeddingService | None = None) -> dict[str, Any]:
    """Index through the shared embedding service and the writer queue while probe readers query, then run the
    queries on parallel readers. Rankings must equal ``serial_rankings`` for the same writes."""
    own_service = service is None
    service = service or EmbeddingService(provider, max_pending=settings["embed_queue"])
    store = _workload_store(Path(directory) / f"{namespace}.sqlite3", provider, namespace, embedder=service,
                            max_readers=settings["readers"] + 1)
    writer = MemoryWriter(store, max_pending=settings["writer_queue"])
    retriever = MemoryRetriever(store, service)
    stop = threading.Event()
    probe = {"reads": 0, "max_read_s": 0.0, "errors": 0}
    probe_lock = threading.Lock()

    def probe_reader(offset: int) -> None:
        index = offset
        while not stop.is_set():
            started = time.perf_counter()
            try:
                retriever.search(MemorySearch(namespace=namespace, query=queries[index % len(queries)]["query"], k=k,
                                              ranking=RankingConfig(mode="lexical")))
            except Exception:
                with probe_lock:
                    probe["errors"] += 1
            with probe_lock:
                probe["reads"] += 1
                probe["max_read_s"] = max(probe["max_read_s"], time.perf_counter() - started)
            index += 1
            time.sleep(0.001)

    readers = [threading.Thread(target=probe_reader, args=(offset,), daemon=True) for offset in range(settings["readers"])]
    rss_before = rss_mib()
    started = time.perf_counter()
    try:
        for thread in readers:
            thread.start()
        receipts = index_writes(store, writes, embedder=service, writer=writer, chunk_size=settings["chunk_size"])
        index_s = time.perf_counter() - started
        stop.set()
        for thread in readers:
            thread.join()
        query_started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=settings["readers"]) as pool:
            results = list(pool.map(lambda query: retriever.search(MemorySearch(
                namespace=namespace, query=query["query"], k=k, ranking=ranking)), queries))
        query_s = time.perf_counter() - query_started
        rankings = {query["id"]: result.memory_ids for query, result in zip(queries, results, strict=True)}
        keys = {receipt.memory_id: write.key for receipt, write in zip(receipts, writes, strict=True)}
        recall = [1.0 if any(keys.get(memory_id) == query["gold_key"] for memory_id in result.memory_ids[:5]) else 0.0
                  for query, result in zip(queries, results, strict=True) if query.get("gold_key")]
        writer_counts, embed_counts = writer.counts(), service.counts()
        verify = store.verify(check_hashes=False)
        revision = store.revision
    finally:
        stop.set()
        writer.close()
        if own_service:
            service.close()
        store.close()
    bounded = (writer_counts["max_depth"] <= writer_counts["max_pending"]
               and embed_counts["max_depth"] <= embed_counts["max_pending"])
    return {
        "indexed": len(receipts), "store_revision": revision, "index_s": round(index_s, 6),
        "texts_per_s": round(len(writes) / index_s, 3) if index_s else None, "query_s": round(query_s, 6),
        "queries": len(queries), "recall@5_gold_key": round(sum(recall) / len(recall), 6) if recall else None,
        "embedding": embed_counts, "writer": writer_counts, "probe_reads": probe,
        "bounded_queues": bounded, "writer_progress": writer_counts["completed"] == len(writes),
        "rss_mib": {"before": rss_before, "after": rss_mib()}, "verify": verify["passed"], "rankings": rankings,
        "settings": dict(settings),
    }


def fake_model_episodes(*, episodes: int = 4, steps: int = 6, slots: int = 2,
                        step_s: float = 0.02) -> Callable[[], dict[str, Any]]:
    """Stand-in model-ready episodes: each step holds one of ``slots`` leases for ``step_s`` (GIL released)."""
    def run() -> dict[str, Any]:
        lease = threading.BoundedSemaphore(slots)
        done = {"steps": 0}
        lock = threading.Lock()

        def episode(_: int) -> int:
            for _ in range(steps):
                with lease:
                    time.sleep(step_s)
                with lock:
                    done["steps"] += 1
            return 1

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=episodes) as pool:
            completed = sum(pool.map(episode, range(episodes)))
        return {"episodes": episodes, "episodes_completed": completed, "steps": done["steps"],
                "elapsed_s": round(time.perf_counter() - started, 6), "infrastructure": 0}
    return run


def overlap(memory_job: Callable[[], dict[str, Any]], model_job: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run the memory workload and the model work at the same time; report both and the overlapped wall time."""
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        memory_future, model_future = pool.submit(memory_job), pool.submit(model_job)
        memory, model = memory_future.result(), model_future.result()
    return {"memory": memory, "model": model, "wall_s": round(time.perf_counter() - started, 6)}


def utilization_smoke(work_dir: str | Path, provider: EmbeddingProvider, budgets: Mapping[str, Any], *,
                      writes: Sequence[MemoryWrite] | None = None, queries: Sequence[Mapping[str, Any]] | None = None,
                      model_jobs: Mapping[str, Callable[[], dict[str, Any]]] | None = None) -> dict[str, Any]:
    """The same index/query workload per budget, overlapped with model-ready work, against serial rankings."""
    work_dir = Path(work_dir)
    if writes is None or queries is None:
        writes, queries = synthetic_writes(160)
    reference = serial_rankings(work_dir / "serial", provider, writes, queries)
    report: dict[str, Any] = {}
    for name, budget in budgets.items():
        settings = pipeline_settings(budget)
        model_job = (model_jobs or {}).get(name) or fake_model_episodes(slots=getattr(budget, "agent_slots", 2))
        result = overlap(lambda: run_memory_workload(work_dir / name, provider, writes, queries, settings=settings),
                         model_job)
        memory, model = result["memory"], result["model"]
        checks = {
            "serial_equivalent_rankings": memory["rankings"] == reference,
            "bounded_queues": memory["bounded_queues"],
            "writer_progress": memory["writer_progress"] and memory["store_revision"] == len(writes),
            "readers_progressed_during_indexing": memory["probe_reads"]["reads"] > 0 and memory["probe_reads"]["errors"] == 0,
            "model_progress": model["episodes_completed"] == model["episodes"] and not model.get("infrastructure"),
            "verify": memory["verify"],
        }
        report[name] = {"passed": all(checks.values()), "checks": checks, "settings": settings,
                        "memory": {key: value for key, value in memory.items() if key != "rankings"},
                        "model": model, "wall_s": result["wall_s"]}
    return {"passed": all(item["passed"] for item in report.values()), "budgets": report,
            "embedding": provider.identity.as_dict(), "semantic": provider.identity.semantic}


def memory_gate(work_dir: str | Path) -> dict[str, Any]:
    """The CPU gate (see the module docstring). Every part must pass."""
    from types import SimpleNamespace

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    provider = fixture_provider(fixture)
    probe = probe_fts5()
    metrics = metric_case_check(fixture)
    first = fixture_report(fixture, work_dir / "run-a", provider=provider)
    second = fixture_report(fixture, work_dir / "run-b", provider=fixture_provider(fixture))
    deterministic = (first["receipts"] == second["receipts"]
                     and all(first["modes"][mode]["rankings"] == second["modes"][mode]["rankings"]
                             and first["modes"][mode]["result_blocks"] == second["modes"][mode]["result_blocks"]
                             for mode in MODES))
    backup = backup_round_trip(fixture, work_dir / "backup", provider=provider)
    cross = cross_connection_smoke(work_dir / "cross", HashEmbedder(64))
    concurrency = concurrent_supersession(work_dir / "concurrency")
    budgets = {"t4": SimpleNamespace(ram_budget_mib=10240, io_threads=2, embedding_threads=1, agent_slots=2),
               "l4": SimpleNamespace(ram_budget_mib=49152, io_threads=4, embedding_threads=2, agent_slots=4)}
    utilization = utilization_smoke(work_dir / "utilization", HashEmbedder(64), budgets)
    parts = {"probe": probe["fts5"], "metric_cases": metrics["passed"], "fixture": first["passed"],
             "deterministic": deterministic, "backup": backup["passed"], "cross_connection": cross["passed"],
             "concurrency": concurrency["passed"], "utilization": utilization["passed"]}
    hybrid = first["modes"]["hybrid"]
    return {
        "passed": all(parts.values()), "parts": parts, "note": FAKE_NOTE, "probe": probe, "metric_cases": metrics,
        "fixture": {"version": fixture["version"], "operations": len(fixture["operations"]),
                    "queries": len(fixture["queries"]), "outcomes": first["outcomes"],
                    "metrics": {mode: first["modes"][mode]["metrics"] for mode in MODES},
                    "gold_passed": {mode: first["modes"][mode]["gold_passed"] for mode in MODES},
                    "structural_passed": {mode: first["modes"][mode]["structural_passed"] for mode in MODES},
                    "supersession": hybrid["supersession"], "time_filters": hybrid["time_filters"],
                    "deletion": first["deletion"], "verify": first["verify"]},
        "backup": {key: backup[key] for key in ("checks", "refusals", "old_restore", "snapshot_revisions")},
        "cross_connection": cross, "concurrency": concurrency,
        "utilization": {name: {"checks": item["checks"], "settings": item["settings"]}
                        for name, item in utilization["budgets"].items()},
    }


__all__ = [
    "FIXTURE_PATH",
    "FIXTURE_VERSION",
    "FixtureError",
    "backup_round_trip",
    "build_fixture_store",
    "concurrent_supersession",
    "cross_connection_smoke",
    "fake_model_episodes",
    "fixture_config",
    "fixture_provider",
    "fixture_report",
    "load_fixture",
    "memory_gate",
    "metric_case_check",
    "overlap",
    "run_fixture_queries",
    "run_memory_workload",
    "score_fixture",
    "serial_rankings",
    "synthetic_writes",
    "utilization_smoke",
]
