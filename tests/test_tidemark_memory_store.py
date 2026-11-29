"""The SQLite memory store: schema, FTS5 probe, writes, supersession, forget, verification, retention, maintenance."""

import json
import sqlite3
import threading

import pytest

import tidemark.memory_store as memory_store
from tidemark.embeddings import FakeEmbeddingProvider, HashEmbedder
from tidemark.memory_store import MemoryStore, RetentionPolicy, main, probe_fts5
from tidemark.memory_types import (
    MemoryConfig,
    MemoryConfigMismatch,
    MemoryConflict,
    MemoryForgottenError,
    MemoryIntegrityError,
    MemoryNotFound,
    MemoryReadOnlyError,
    MemoryRequestError,
    MemoryStoreError,
    MemoryUnavailable,
    MemoryWrite,
    canonical_key,
    canonical_time,
    derive_memory_id,
    key_variants,
)

NS = "test.memory"


def make_store(tmp_path, *, embedder=None, namespace=NS, name="memory.sqlite3", **options):
    embedder = embedder if embedder is not None else HashEmbedder(16)
    config = MemoryConfig(namespace=namespace, embedding=embedder.identity if embedder else None)
    return MemoryStore(tmp_path / name, config, embedder=embedder or None, **options)


def fact(key="user.home_city", value="Ada lives in Lisbon.", refs=("ep_a:3",), trust="trusted", **extra):
    return MemoryWrite(key=key, value=value, source_refs=refs, trust=trust, **extra)


def test_the_fts5_probe_runs_a_real_canary_and_reports_versions():
    probe = probe_fts5()
    assert probe["fts5"] is True and probe["bm25"] is True and probe["sqlite_version"] == sqlite3.sqlite_version
    assert probe["tokenizers"]["unicode61"] is True and probe["tokenizer"].startswith("porter")


def test_a_missing_fts5_module_is_memory_unavailable_never_a_table_scan(tmp_path, monkeypatch):
    real_connect = sqlite3.connect

    class NoFts:
        def __init__(self, inner):
            self.inner = inner

        def execute(self, sql, *args):
            if "fts5" in sql.lower():
                raise sqlite3.OperationalError("no such module: fts5")
            return self.inner.execute(sql, *args)

        def close(self):
            self.inner.close()

    monkeypatch.setattr(memory_store.sqlite3, "connect", lambda *a, **k: NoFts(real_connect(*a, **k)))
    with pytest.raises(MemoryUnavailable) as caught:
        probe_fts5()
    assert caught.value.code == "memory_unavailable:fts5"
    with pytest.raises(MemoryUnavailable):
        make_store(tmp_path)
    assert not (tmp_path / "memory.sqlite3").exists()
    with pytest.raises(MemoryUnavailable):
        probe_fts5("unicode61'); DROP TABLE x; --")


def test_a_fact_survives_a_fresh_connection_with_provenance_time_trust_and_namespace(tmp_path):
    embedder = HashEmbedder(16)
    store = make_store(tmp_path, embedder=embedder)
    receipt = store.write(fact(refs=("ep_b:7", "ep_a:3"), trust="untrusted", valid_from="2026-03-01",
                               created_at="2026-03-02T10:00:00+02:00", aliases=("Home Town",)))
    store.close()
    again = MemoryStore(tmp_path / "memory.sqlite3", MemoryConfig(namespace=NS, embedding=embedder.identity))
    record = again.get(receipt.memory_id)
    assert record.namespace == NS and record.trust == "untrusted" and record.status == "active"
    assert record.source_refs == ("ep_a:3", "ep_b:7")  # canonical order
    assert (record.created_at, record.valid_from, record.valid_to) == ("2026-03-02T08:00:00Z", "2026-03-01T00:00:00Z", None)
    assert record.key == "user.home_city" and record.key_variants == ("user.home_city", "user home city", "home town")
    assert record.embedding_model == "tidemark-token-hash" and again.vector(receipt.memory_id) is not None
    assert again.verify()["passed"] and again.revision == 1
    again.close()


def test_identical_writes_are_idempotent_and_add_no_operation(tmp_path):
    store = make_store(tmp_path)
    first = store.write(fact())
    again = store.write(fact(key="  USER.Home_City ", created_at="2027-01-01"))  # same canonical key, later clock
    assert again.replayed is True and first.replayed is False
    assert again.memory_id == first.memory_id and again.store_revision == first.store_revision == 1
    assert store.revision == 1 and len(store.records()) == 1 and len(store.operations()) == 1
    assert again.canonical() == first.canonical()


def test_a_changed_value_makes_one_supersession_chain(tmp_path):
    store = make_store(tmp_path)
    old = store.write(fact(created_at="2026-03-02"))
    new = store.write(fact(value="Ada moved to Porto.", refs=("ep_b:2",), supersedes=old.memory_id, created_at="2026-03-09"))
    assert new.operation == "supersede" and new.revision == 2 and new.family_id == old.family_id
    assert new.memory_id != old.memory_id and new.supersedes == old.memory_id and new.store_revision == 2
    previous, current = store.history(old.memory_id)
    assert previous.status == "superseded" and previous.superseded_by == new.memory_id
    assert previous.superseded_at == "2026-03-09T00:00:00Z" and current.status == "active"
    assert [r.memory_id for r in store.records(status="active")] == [new.memory_id]
    assert store.get_memory(new.memory_id, include_history=True)["history"][0]["value"] == "Ada lives in Lisbon."
    assert store.verify()["passed"]


def test_updates_are_explicit_never_last_writer_wins(tmp_path):
    store = make_store(tmp_path)
    old = store.write(fact())
    with pytest.raises(MemoryConflict) as caught:
        store.write(fact(value="Ada lives in Faro.", refs=("ep_c:1",)))
    assert caught.value.reason == "active_key_exists" and caught.value.detail["memory_id"] == old.memory_id
    with pytest.raises(MemoryConflict) as caught:
        store.write(fact(key="user.diet", value="Ada eats fish.", supersedes=old.memory_id))
    assert caught.value.reason == "cross_family_supersede"
    with pytest.raises(MemoryNotFound) as missing:
        store.write(fact(value="x", supersedes="mem_" + "0" * 32))
    assert missing.value.field == "/supersedes"
    with pytest.raises(MemoryRequestError):
        store.write(fact(value="later", supersedes=old.memory_id, created_at="2000-01-01"))
    assert store.revision == 1 and store.verify()["passed"]


def test_concurrent_supersessions_of_one_record_cannot_both_win(tmp_path):
    store = make_store(tmp_path)
    root = store.write(fact())
    prepared = [store.prepare(fact(value=f"Version {i}.", refs=(f"ep_w:{i}",), supersedes=root.memory_id)) for i in range(4)]
    barrier, outcomes = threading.Barrier(4), []

    def run(item):
        barrier.wait()
        try:
            outcomes.append(store.commit(item).memory_id)
        except MemoryConflict as exc:
            outcomes.append(exc.reason)

    threads = [threading.Thread(target=run, args=(item,)) for item in prepared]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert sorted(outcomes).count("predecessor_not_active") == 3
    assert len(store.records(status="active")) == 1 and store.revision == 2 and store.verify()["passed"]


def test_a_predecessor_superseded_after_prepare_is_a_conflict_not_a_lost_update(tmp_path):
    store = make_store(tmp_path)
    root = store.write(fact())
    stale = store.prepare(fact(value="Stale update.", refs=("ep_x:1",), supersedes=root.memory_id))
    store.write(fact(value="Fresh update.", refs=("ep_x:2",), supersedes=root.memory_id))
    with pytest.raises(MemoryConflict) as caught:
        store.commit(stale)
    assert caught.value.reason == "predecessor_not_active"
    with pytest.raises(MemoryConflict) as revision:
        store.write(fact(key="other", value="v", expected_revision=0))
    assert revision.value.reason == "revision_mismatch"


def test_a_trusted_retry_never_launders_an_untrusted_fact(tmp_path):
    store = make_store(tmp_path)
    stored = store.write(fact(trust="untrusted"))
    with pytest.raises(MemoryConflict) as caught:
        store.write(fact(trust="trusted"))
    assert caught.value.reason == "trust_mismatch" and store.get(stored.memory_id).trust == "untrusted"


def test_ids_are_derived_from_namespace_content_and_family_linkage():
    content = "c" * 64
    assert derive_memory_id("a", content, None, None) == derive_memory_id("a", content, None, None)
    assert derive_memory_id("a", content, None, None) != derive_memory_id("b", content, None, None)
    assert derive_memory_id("a", content, None, None) != derive_memory_id("a", content, "fam_" + "1" * 32, "mem_" + "2" * 32)


def test_inputs_are_validated_and_canonicalized(tmp_path):
    store = make_store(tmp_path)
    assert canonical_key("  Favorite\tColor ") == "favorite color" and canonical_key("ＡＢＣ") == "abc"
    assert key_variants("user.home_city", ["home"]) == ("user.home_city", "user home city", "home")
    assert canonical_time("2026-03-02T10:00:00-05:00", "/t") == "2026-03-02T15:00:00Z"
    assert canonical_time("2026-03-02", "/t") == "2026-03-02T00:00:00Z"
    bad = [
        dict(key=""), dict(key="a\x07b"), dict(value="  "), dict(value="nul\x00"), dict(value="x" * 20000),
        dict(refs=()), dict(refs=("ep_a",)), dict(refs=("ep_a:1", "ep_a:1")), dict(refs="ep_a:1"),
        dict(refs=("ep:a:1",)), dict(trust="maybe"), dict(valid_from="2026-03-02T10:00:00"),
        dict(valid_from="2026-03-02T10:00:00.5Z"), dict(valid_from="2026-03-05", valid_to="2026-03-01"),
        dict(valid_from="yesterday"), dict(aliases="home"), dict(aliases=tuple(f"a{i}" for i in range(9))),
        dict(expected_revision=-1), dict(supersedes="not-an-id"),
    ]
    for override in bad:
        with pytest.raises(MemoryRequestError):
            store.write(fact(**override))
    assert store.revision == 0


def test_a_store_opens_only_with_its_namespace_and_configuration(tmp_path):
    store = make_store(tmp_path)
    store.write(fact())
    store.close()
    with pytest.raises(MemoryConfigMismatch):
        MemoryStore(tmp_path / "memory.sqlite3", MemoryConfig(namespace="other.ns", embedding=HashEmbedder(16).identity))
    with pytest.raises(MemoryConfigMismatch):
        MemoryStore(tmp_path / "memory.sqlite3", MemoryConfig(namespace=NS, embedding=HashEmbedder(32).identity))
    with pytest.raises(MemoryConfigMismatch):
        MemoryStore(tmp_path / "memory.sqlite3", embedder=HashEmbedder(32))
    reopened = MemoryStore(tmp_path / "memory.sqlite3")  # configuration read from memory_meta
    assert reopened.config.namespace == NS and reopened.revision == 1
    with pytest.raises(MemoryConfigMismatch):
        reopened.commit(store.prepare(fact(key="k2")).__class__(**{**store.prepare(fact(key="k2")).__dict__, "namespace": "x"}))
    with pytest.raises(MemoryConfigMismatch):
        MemoryConfig(namespace="../escape")
    reopened.close()


def test_a_newer_schema_is_refused(tmp_path):
    store = make_store(tmp_path)
    store.close()
    connection = sqlite3.connect(tmp_path / "memory.sqlite3")
    connection.execute("PRAGMA user_version = 99")
    connection.close()
    with pytest.raises(MemoryConfigMismatch):
        make_store(tmp_path)


def test_forget_removes_every_copy_and_keeps_a_textless_tombstone(tmp_path):
    store = make_store(tmp_path)
    secret = store.write(fact(key="health.allergy", value="Ada is allergic to penicillin.", refs=("ep_s:4", "ep_s:5")))
    neighbor = store.write(fact(key="health.diet", value="Ada avoids peanuts.", refs=("ep_s:4",)))  # shares ep_s:4
    receipt = store.forget(secret.memory_id, "user_request", ("ep_s:9",))
    assert receipt.status == "forgotten" and receipt.forgotten_ids == (secret.memory_id,) and receipt.store_revision == 3
    assert "penicillin" not in json.dumps(receipt.as_dict())
    record = store.get(secret.memory_id)
    assert record.status == "forgotten" and record.key is None and record.value is None and record.source_refs == ()
    assert store.vector(secret.memory_id) is None
    tomb = store.tombstones()[0]
    assert tomb["memory_id"] == secret.memory_id and tomb["content_sha256"] == secret.content_sha256
    assert tomb["source_refs"] == ["ep_s:9"] and "penicillin" not in json.dumps(tomb)
    with store.reader() as connection:
        assert connection.execute("SELECT count(*) FROM memory_fts WHERE memory_fts MATCH '\"penicillin\"'").fetchone()[0] == 0
        sources = connection.execute("SELECT memory_id, episode_id, seq FROM memory_sources").fetchall()
        assert [tuple(row) for row in sources] == [(neighbor.memory_id, "ep_s", 4)]
        operations = " ".join(json.dumps(dict(row)) for row in connection.execute("SELECT * FROM memory_operations"))
    assert "penicillin" not in operations and store.get(neighbor.memory_id).status == "active"
    assert store.last_forget["wal_purged"] is True
    store.close()
    for path in tmp_path.iterdir():
        assert b"penicillin" not in path.read_bytes(), path.name
    reopened = make_store(tmp_path)
    assert reopened.verify()["passed"]


def test_forgetting_is_idempotent_final_and_never_resurrects_history(tmp_path):
    store = make_store(tmp_path)
    old = store.write(fact())
    new = store.write(fact(value="Ada moved to Porto.", refs=("ep_b:2",), supersedes=old.memory_id))
    first = store.forget(new.memory_id, "user_request", ("ep_f:1",))
    again = store.forget(new.memory_id, "user_request", ("ep_f:1",))
    assert again.replayed is True and again.store_revision == first.store_revision and store.revision == 3
    with pytest.raises(MemoryConflict) as caught:
        store.forget(new.memory_id, "other_reason", ("ep_f:2",))
    assert caught.value.reason == "already_forgotten"
    assert store.get(old.memory_id).status == "superseded" and store.records(status="active") == []
    with pytest.raises(MemoryForgottenError):
        store.write(fact(value="Ada moved to Porto.", refs=("ep_b:2",), supersedes=old.memory_id))
    root_again = store.write(fact(value="Ada lives in Faro.", refs=("ep_g:1",)))  # the key is free again
    assert root_again.revision == 1 and root_again.family_id != old.family_id
    with pytest.raises(MemoryNotFound):
        store.forget("mem_" + "f" * 32, "user_request", ("ep_f:1",))
    with pytest.raises(MemoryRequestError):
        store.forget(old.memory_id, "Bad Reason", ("ep_f:1",))
    with pytest.raises(MemoryRequestError):
        store.forget(old.memory_id, "user_request", ())  # a model-facing forget needs authorizing refs


def test_family_scope_forgets_the_whole_chain_in_one_operation(tmp_path):
    store = make_store(tmp_path)
    old = store.write(fact())
    new = store.write(fact(value="Ada moved to Porto.", refs=("ep_b:2",), supersedes=old.memory_id))
    receipt = store.forget(new.memory_id, "user_request", ("ep_f:1",), scope="family")
    assert receipt.forgotten_ids == (old.memory_id, new.memory_id) and store.revision == 3
    assert {record.status for record in store.history(old.memory_id)} == {"forgotten"}
    assert len(store.tombstones()) == 2 and store.verify()["passed"]


@pytest.mark.parametrize("stage", ["after_insert", "before_commit"])
def test_a_failed_transaction_leaves_no_partial_record_or_claimed_revision(tmp_path, stage):
    store = make_store(tmp_path)
    store.write(fact())

    def fail(name):
        if name == stage:
            raise TimeoutError("writer timed out")

    store.fault_hook = fail
    with pytest.raises(TimeoutError):
        store.write(fact(key="user.diet", value="Ada is vegetarian.", refs=("ep_d:1",)))
    with pytest.raises(TimeoutError):
        store.forget(store.records()[0].memory_id, "user_request", ("ep_f:1",))
    assert store.revision == 1 and len(store.records()) == 1 and store.records()[0].status == "active"
    assert len(store.operations()) == 1 and store.tombstones() == [] and store.verify()["passed"]
    store.fault_hook = None
    assert store.write(fact(key="user.diet", value="Ada is vegetarian.", refs=("ep_d:1",))).store_revision == 2


def test_the_operation_log_is_gapless_and_holds_hashes_not_values(tmp_path):
    store = make_store(tmp_path)
    a = store.write(fact())
    store.write(fact(key="k.two", value="Second value text.", refs=("ep_k:2",)))
    store.forget(a.memory_id, "user_request", ("ep_f:1",))
    operations = store.operations()
    assert [op["sequence"] for op in operations] == [1, 2, 3]
    assert [op["operation"] for op in operations] == ["write", "write", "forget"]
    assert all(op["result_sha256"] and op["request_sha256"] for op in operations)
    assert "Second value text" not in json.dumps(operations) and store.operations(after=2)[0]["sequence"] == 3


def test_read_only_stores_refuse_writes_and_readers_never_share_the_writer(tmp_path):
    store = make_store(tmp_path)
    store.write(fact())
    with store.reader() as first, store.reader() as second:
        assert first is not second and first is not store._writer
    store.close()
    readonly = MemoryStore(tmp_path / "memory.sqlite3", read_only=True)
    with pytest.raises(MemoryReadOnlyError):
        readonly.write(fact(key="k.other"))
    report = readonly.verify()
    assert report["passed"] and report["fts_integrity"] == "skipped_read_only"
    readonly.close()
    with pytest.raises(FileNotFoundError):
        MemoryStore(tmp_path / "missing.sqlite3", read_only=True)


def test_verify_detects_drift_foreign_rows_and_wrong_vectors(tmp_path):
    store = make_store(tmp_path)
    store.write(fact())
    with sqlite3.connect(tmp_path / "memory.sqlite3") as raw:
        raw.execute("PRAGMA foreign_keys = OFF")
        raw.execute("UPDATE memories SET content_sha256 = ?", ("0" * 64,))
        raw.execute("UPDATE memory_vectors SET identity_sha256 = 'x'")
    problems = " ".join(store.verify()["problems"])
    assert "content_sha256 drift" in problems and "vector identity" in problems


def test_a_lexical_only_store_takes_no_vectors(tmp_path):
    store = MemoryStore(tmp_path / "lex.sqlite3", MemoryConfig(namespace=NS))
    receipt = store.write(fact())
    assert store.vector(receipt.memory_id) is None and store.verify()["passed"]
    with pytest.raises(MemoryConfigMismatch):
        store.commit(store.prepare(fact(key="k2")).with_vector([0.1] * 4))
    with pytest.raises(MemoryConfigMismatch):
        store.check_embedder(HashEmbedder(8))
    vectored = make_store(tmp_path, name="vec.sqlite3")
    with pytest.raises(MemoryStoreError) as caught:
        vectored.commit(vectored.prepare(fact(), embed=False))
    assert caught.value.code == "memory_vector_missing"


def test_a_busy_writer_times_out_without_writing(tmp_path):
    store = make_store(tmp_path, lock_timeout_s=0.05)
    held, release = threading.Event(), threading.Event()

    def hold():
        with store._write_lock:
            held.set()
            release.wait(5)

    thread = threading.Thread(target=hold)
    thread.start()
    held.wait(5)
    try:
        with pytest.raises(MemoryStoreError) as caught:
            store.write(fact())
        assert caught.value.code == "memory_busy"
    finally:
        release.set()
        thread.join()
    assert store.revision == 0


def test_retention_is_explicit_dry_run_by_default_and_respects_open_references(tmp_path):
    store = make_store(tmp_path)
    old = store.write(fact(created_at="2026-01-01"))
    store.write(fact(value="Ada moved to Porto.", refs=("ep_b:2",), supersedes=old.memory_id, created_at="2026-02-01"))
    expired = store.write(fact(key="trip", value="A trip in January.", refs=("ep_t:1",), valid_to="2026-01-31",
                               created_at="2026-01-02"))
    protected = store.write(fact(key="trip2", value="Another old trip.", refs=("ep_t:2",), valid_to="2026-01-15",
                                 created_at="2026-01-03"))
    policy = RetentionPolicy(superseded_older_than_days=30, expired_older_than_days=30)
    dry = store.apply_retention(policy, "2026-06-01", protected=[protected.memory_id])
    assert dry["applied"] is False and store.revision == 4
    assert dry["candidates"] == {old.memory_id: "superseded_retention", expired.memory_id: "validity_retention"}
    assert dry["protected_skipped"] == [protected.memory_id]
    applied = store.apply_retention(policy, "2026-06-01", protected=[protected.memory_id], apply=True)
    assert [r["operation"] for r in applied["receipts"]] == ["retention_forget", "retention_forget"]
    assert store.get(old.memory_id).status == "forgotten" and store.get(protected.memory_id).status == "active"
    assert store.verify()["passed"]


def test_a_namespace_purge_needs_explicit_approval(tmp_path):
    store = make_store(tmp_path)
    store.write(fact())
    store.write(fact(key="k.two", value="two", refs=("ep_k:2",)))
    with pytest.raises(MemoryRequestError):
        store.purge(approval="yes")
    report = store.purge(approval=NS)
    assert report["families"] == 2 and store.records(status="active") == [] and store.verify()["passed"]


def test_maintenance_entry_points(tmp_path, capsys):
    store = make_store(tmp_path)
    store.write(fact(created_at="2026-01-01", valid_to="2026-01-02"))
    store.close()
    db = str(tmp_path / "memory.sqlite3")
    assert main(["probe"]) == 0 and json.loads(capsys.readouterr().out)["fts5"] is True
    assert main(["verify", db]) == 0 and json.loads(capsys.readouterr().out)["passed"] is True
    assert main(["stats", db]) == 0 and json.loads(capsys.readouterr().out)["status_counts"] == {"active": 1}
    assert main(["retention", db, "--now", "2026-06-01", "--expired-older-than-days", "1"]) == 0
    assert len(json.loads(capsys.readouterr().out)["candidates"]) == 1
    assert main(["purge", db, "--approve", NS]) == 0
    assert json.loads(capsys.readouterr().out)["families"] == 1


def test_a_fake_provider_and_the_store_agree_on_document_text(tmp_path):
    config = MemoryConfig(namespace=NS)
    text = config.document_text("user.home_city", "Ada lives in Lisbon.")
    provider = FakeEmbeddingProvider({text: [1.0, 0.0]})
    store = MemoryStore(tmp_path / "f.sqlite3", MemoryConfig(namespace=NS, embedding=provider.identity), embedder=provider)
    receipt = store.write(fact())
    assert store.vector(receipt.memory_id) == (1.0, 0.0)
    assert MemoryConfig(namespace=NS, document_template="value").document_text("k", "v") == "v"
    with pytest.raises(MemoryIntegrityError):
        store._replayed_receipt(store._writer, store.prepare(fact()).__class__(
            **{**store.prepare(fact()).__dict__, "content_sha256": "0" * 64}), store._writer.execute(
            "SELECT * FROM memories").fetchone())
