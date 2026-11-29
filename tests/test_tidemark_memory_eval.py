"""Retrieval metrics, the labeled cross-session fixture, the CPU memory gate, and the embedding/indexing service."""

import copy
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tidemark.embeddings import FakeEmbeddingProvider, HashEmbedder, as_float32
from tidemark.eval.memory import (
    FixtureError,
    fake_model_episodes,
    fixture_provider,
    fixture_report,
    load_fixture,
    memory_gate,
    metric_case_check,
    synthetic_writes,
    utilization_smoke,
)
from tidemark.eval.memory_metrics import (
    coverage_at_k,
    deletion_check,
    evaluate_rankings,
    ndcg_at_k,
    recall_at_k,
    supersession_check,
    time_filter_check,
)
from tidemark.memory_retrieval import MemoryRetriever
from tidemark.memory_service import (
    EmbeddingService,
    MemoryWriter,
    autotune_embedding,
    differential_check,
    embedding_candidates,
    gpu_embedding_decision,
    index_writes,
    pipeline_settings,
)
from tidemark.memory_store import MemoryStore
from tidemark.memory_types import MemoryConfig, MemoryConflict, MemorySearch, MemoryWrite


def test_metrics_are_hand_checkable_and_zero_denominators_are_null():
    fixture = load_fixture()
    assert metric_case_check(fixture) == {"passed": True, "problems": [], "cases": 7}
    assert recall_at_k(["a", "b"], ["b"], 1) == 0.0 and recall_at_k(["a", "b"], ["b"], 2) == 1.0
    assert coverage_at_k(["a"], ["a", "b"], 5) == 0.5 and ndcg_at_k(["a"], {"a": 0}, 5) is None
    report = evaluate_rankings([
        {"id": "hit", "ranked": ["a", "b"], "relevance": {"a": 1}},
        {"id": "miss", "ranked": ["x"], "relevance": {"a": 1}},
        {"id": "none", "ranked": ["x"], "relevance": {}},
    ], ks=(5,))
    assert report["summary"] == {"queries": 3, "null_queries": 1, "recall@5": 0.5, "coverage@5": 0.5, "ndcg@5": 0.5}
    assert report["per_query"][2]["recall@5"] is None


def test_the_fixture_is_validated():
    fixture = load_fixture()
    assert fixture["namespace"] == "fixture.ada" and len(fixture["queries"]) == 13
    broken = copy.deepcopy(fixture)
    broken["queries"][0]["gold"] = {"no_such_label": 1}
    path = __import__("pathlib").Path(__file__).parent / "fixtures" / "tidemark_memory" / "cross_session_v1.json"
    assert json.loads(path.read_text())["version"] == fixture["version"]
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(broken, handle)
    with pytest.raises(FixtureError):
        load_fixture(handle.name)


def test_the_fixture_covers_update_contradiction_deletion_time_and_trust(tmp_path):
    fixture = load_fixture()
    report = fixture_report(fixture, tmp_path)
    assert report["passed"] and report["semantic"] is False and "not a semantic" in report["note"]
    outcomes = {item["label"]: item["actual"] for item in report["outcomes"]}
    assert outcomes["lang_retry"] == "replayed" and outcomes["faro_root"] == "error:active_key_exists"
    assert outcomes["braga_stale"] == "error:predecessor_not_active" and outcomes["forget_allergy"] == "forgotten"
    hybrid = report["modes"]["hybrid"]
    assert hybrid["metrics"]["recall@5"] == 1.0 and hybrid["metrics"]["null_queries"] == 1
    expectations = {item["id"]: item for item in hybrid["expectations"]}
    labels = report["labels"]
    assert expectations["q_web"]["untrusted_block"] is True
    for query_id, item in expectations.items():  # a block is untrusted exactly when it carries the untrusted note
        assert item["untrusted_block"] is (labels["web_note"] in hybrid["rankings"][query_id]), query_id
    assert all(item["structural_ok"] for item in expectations.values())
    assert hybrid["rankings"]["q_city_now"][0] == labels["city_porto"]
    assert labels["city_lisbon"] not in hybrid["rankings"]["q_city_now"]
    assert labels["city_lisbon"] in hybrid["rankings"]["q_city_before"][:1]
    assert labels["allergy"] not in sum(hybrid["rankings"].values(), [])
    assert set(hybrid["rankings"]["q_audit_history"][:2]) == {labels["city_porto"], labels["city_lisbon"]}
    assert report["deletion"]["passed"] and report["verify"]["passed"]
    for mode in ("lexical", "vector"):
        assert report["modes"][mode]["structural_passed"] and report["modes"][mode]["time_filters"]["passed"]


def test_the_cpu_memory_gate_passes(tmp_path):
    gate = memory_gate(tmp_path)
    assert gate["passed"], json.dumps(gate["parts"])
    assert set(gate["parts"]) == {"probe", "metric_cases", "fixture", "deterministic", "backup", "cross_connection",
                                  "concurrency", "utilization"}
    assert gate["backup"]["refusals"] == {"torn": True, "altered": True, "wrong_model": True, "wrong_revision": True,
                                          "existing_target": True}
    assert gate["concurrency"]["outcomes"] == ["error:predecessor_not_active", "stored"]
    assert set(gate["utilization"]) == {"t4", "l4"} and "not a semantic" in gate["note"]


def test_checks_catch_leaks_and_invented_ranges(tmp_path):
    chains = supersession_check({"q": [{"memory_id": "a", "family_id": "f"}, {"memory_id": "b", "family_id": "f"}]})
    assert not chains["passed"] and "both sides" in chains["problems"][0]
    assert supersession_check({"q": [{"memory_id": "a", "family_id": "f"}, {"memory_id": "b", "family_id": "f"}]},
                              audit_queries=["q"])["passed"]
    assert not supersession_check({"q": [{"memory_id": "old", "family_id": "f"}]},
                                  expectations=[{"query": "q", "present": ["new"], "absent": ["old"]}])["passed"]
    invented = time_filter_check([{"id": "q", "expected_range": None, "actual_range": {"start": "x"}}])
    assert not invented["passed"] and "invented" in invented["problems"][0]
    leaked = time_filter_check([{"id": "q", "expected_range": {"start": "s"}, "actual_range": {"start": "s"},
                                 "ineligible": ["a"], "returned": ["a"]}])
    assert not leaked["passed"]
    embedder = HashEmbedder(16)
    store = MemoryStore(tmp_path / "d.sqlite3", MemoryConfig(namespace="leak.test", embedding=embedder.identity),
                        embedder=embedder)
    secret = store.write(MemoryWrite(key="s", value="penicillin allergy", source_refs=("ep:1",), trust="trusted"))
    unforgotten = deletion_check(store, {secret.memory_id: "penicillin allergy"},
                                 retriever=MemoryRetriever(store, embedder))
    assert not unforgotten["passed"] and len(unforgotten["problems"]) >= 4
    store.forget(secret.memory_id, "user_request", ("ep:2",))
    (tmp_path / "copy.txt").write_text("an old export: penicillin allergy")
    found = deletion_check(store, {secret.memory_id: "penicillin allergy"}, files=[tmp_path / "copy.txt", store.path])
    assert found["problems"] == [f"{secret.memory_id}: value bytes found in copy.txt"]
    store.close()


class SlowProvider:
    """Blocks inside embed until released, so queue depth can be observed."""

    def __init__(self):
        self.inner = HashEmbedder(8)
        self.release = threading.Event()
        self.batch_size = 4
        self.order = []

    @property
    def identity(self):
        return self.inner.identity

    def embed_documents(self, texts):
        self.release.wait(5)
        self.order.append(list(texts))
        return self.inner.embed_documents(texts)

    def embed_query(self, text):
        return self.inner.embed_query(text)


def test_the_embedding_service_is_bounded_ordered_and_equal_to_direct_calls():
    provider = SlowProvider()
    service = EmbeddingService(provider, max_pending=2)
    futures = [service.submit_documents([f"text {index}"]) for index in range(3)]  # 1 running + 2 queued
    blocked = threading.Event()
    extra = []

    def submit_more():
        extra.append(service.submit_documents(["text 3"]))
        blocked.set()

    thread = threading.Thread(target=submit_more)
    thread.start()
    time.sleep(0.2)
    assert not blocked.is_set()  # backpressure: the fourth request waits for room
    provider.release.set()
    thread.join(5)
    results = [future.result(5) for future in [*futures, *extra]]
    assert provider.order == [["text 0"], ["text 1"], ["text 2"], ["text 3"]]
    assert results == [[as_float32(v) for v in HashEmbedder(8).embed_documents([f"text {i}"])] for i in range(4)]
    counts = service.counts()
    assert counts["max_depth"] <= counts["max_pending"] == 2 and counts["completed"] == 4 and counts["texts"] == 4
    assert service.embed_query("q") == as_float32(HashEmbedder(8).embed_query("q")) and service.identity == provider.identity
    service.close()


def test_the_writer_commits_in_submission_order_and_indexing_returns_input_order(tmp_path):
    embedder = HashEmbedder(16)
    service = EmbeddingService(embedder, max_pending=2)
    store = MemoryStore(tmp_path / "w.sqlite3", MemoryConfig(namespace="writer.test", embedding=embedder.identity),
                        embedder=service)
    writer = MemoryWriter(store, max_pending=3)
    writes = [MemoryWrite(key=f"k{i}", value=f"value {i}", source_refs=(f"ep:{i}",), trust="trusted") for i in range(20)]
    receipts = index_writes(store, writes, embedder=service, writer=writer, chunk_size=6)
    assert [r.store_revision for r in receipts] == list(range(1, 21))
    assert [store.get(r.memory_id).key for r in receipts] == [f"k{i}" for i in range(20)]
    root = receipts[0]
    chain = [MemoryWrite(key="k0", value="value 0 v2", source_refs=("ep:100",), trust="trusted", supersedes=root.memory_id)]
    chained = index_writes(store, chain, embedder=service, writer=writer)
    chain2 = MemoryWrite(key="k0", value="value 0 v3", source_refs=("ep:101",), trust="trusted",
                         supersedes=chained[0].memory_id)
    batch = index_writes(store, [MemoryWrite(key="new.root", value="n", source_refs=("ep:200",), trust="trusted"), chain2,
                                 MemoryWrite(key="k1", value="conflict", source_refs=("ep:300",), trust="trusted")],
                         embedder=service, writer=writer, strict=False)
    assert batch[1].revision == 3 and isinstance(batch[2], MemoryConflict) and batch[2].reason == "active_key_exists"
    with pytest.raises(MemoryConflict):
        index_writes(store, [MemoryWrite(key="k2", value="conflict", source_refs=("ep:301",), trust="trusted")],
                     embedder=service, writer=writer)
    assert writer.counts()["max_depth"] <= 3 and store.verify()["passed"]
    forget = writer.submit_forget(receipts[5].memory_id, "user_request", ("ep:400",)).result()
    assert forget.status == "forgotten"
    writer.close()
    service.close()
    store.close()


def test_autotune_admits_only_serial_equivalent_candidates_and_breaks_ties_simply():
    class Configurable:
        """Batch 8 adds error past the tolerance; more threads is faster."""

        def __init__(self):
            self.inner = HashEmbedder(16)
            self.threads, self.batch_size = 1, 1

        @property
        def identity(self):
            return self.inner.identity

        def set_threads(self, threads):
            self.threads = threads

        def embed_documents(self, texts):
            time.sleep(0.004 * len(texts) / self.threads / (2 if self.batch_size > 1 else 1))
            vectors = self.inner.embed_documents(texts)
            return [tuple(v + (1e-3 if self.batch_size == 8 else 0.0) for v in vector) for vector in vectors]

        def embed_query(self, text):
            return self.inner.embed_query(text)

    provider = Configurable()
    texts = [f"project {i} status update" for i in range(12)]
    result = autotune_embedding(provider, texts, ["project 3 status"], threads=[1, 2], batch_sizes=[1, 4, 8])
    by_key = {(m["threads"], m["batch_size"]): m for m in result["measurements"]}
    assert not by_key[(1, 8)]["admissible"] and by_key[(2, 4)]["admissible"]
    assert (result["selected"]["threads"], result["selected"]["batch_size"]) == (2, 4)
    assert (provider.threads, provider.batch_size) == (2, 4)
    check = differential_check([(1.0, 0.0), (0.0, 1.0)], [(0.0, 1.0), (1.0, 0.0)], [(1.0, 0.0)])
    assert check["passed"] is False and check["rankings_match"] is False


def test_candidates_settings_and_the_gpu_gate():
    assert embedding_candidates(2) == {"threads": [1, 2], "batch_sizes": [1, 8, 16, 32]}
    assert embedding_candidates(12, llama_threads=3)["threads"] == [1, 2, 4, 8]
    t4 = pipeline_settings(SimpleNamespace(ram_budget_mib=10240, io_threads=2, embedding_threads=1))
    l4 = pipeline_settings(SimpleNamespace(ram_budget_mib=49152, io_threads=4, embedding_threads=2))
    assert t4["embed_queue"] < l4["embed_queue"] and t4["readers"] == 2 and l4["readers"] == 4
    assert gpu_embedding_decision(vram_free_mib=None, model_vram_mib=300)["reason"] == "no_measured_free_vram"
    assert gpu_embedding_decision(vram_free_mib=1000, model_vram_mib=300, kv_reserved_mib=200)["reason"] == "insufficient_spare_vram"
    probe = gpu_embedding_decision(vram_free_mib=4000, model_vram_mib=300)
    assert probe["probe_allowed"] and not probe["adopt"] and probe["reason"] == "probe_not_measured"
    assert gpu_embedding_decision(vram_free_mib=4000, model_vram_mib=300, cpu_texts_per_s=100,
                                  gpu_texts_per_s=110)["reason"] == "no_end_to_end_gain"
    assert gpu_embedding_decision(vram_free_mib=4000, model_vram_mib=300, cpu_texts_per_s=100,
                                  gpu_texts_per_s=400)["adopt"] is True


def test_the_utilization_smoke_checks_rankings_queues_writer_and_episode_progress(tmp_path):
    writes, queries = synthetic_writes(64)
    budgets = {"t4": SimpleNamespace(ram_budget_mib=10240, io_threads=2, embedding_threads=1, agent_slots=2),
               "l4": SimpleNamespace(ram_budget_mib=49152, io_threads=4, embedding_threads=2, agent_slots=4)}
    report = utilization_smoke(tmp_path / "ok", HashEmbedder(32), budgets, writes=writes, queries=queries)
    assert report["passed"] and report["semantic"] is False
    assert all(item["memory"]["indexed"] == 64 and item["model"]["episodes_completed"] == 4 for item in report["budgets"].values())

    def stalled():
        return {**fake_model_episodes(episodes=2, steps=1, step_s=0.001)(), "episodes_completed": 1}

    failed = utilization_smoke(tmp_path / "stall", HashEmbedder(32), {"t4": budgets["t4"]}, writes=writes,
                               queries=queries, model_jobs={"t4": stalled})
    assert not failed["passed"] and failed["budgets"]["t4"]["checks"]["model_progress"] is False


def test_synthetic_workload_is_deterministic():
    first, second = synthetic_writes(40), synthetic_writes(40)
    assert first == second and len(first[1]) == 5 and all(q["gold_key"].startswith("project.") for q in first[1])


def test_a_fixture_provider_maps_exact_document_text():
    fixture = load_fixture()
    provider = fixture_provider(fixture)
    assert isinstance(provider, FakeEmbeddingProvider) and provider.identity.semantic is False
    assert provider.embed_query("Where does Ada live now?") == as_float32(
        [value / (1.0 + 0.01) ** 0.5 for value in [1.0, 0, 0, 0.1, 0, 0, 0, 0]])
    search = MemorySearch(namespace="fixture.ada", query="x")
    assert search.as_dict()["ranking_sha256"] == search.ranking.sha256()
