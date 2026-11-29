"""Consistent snapshots, manifests, Drive mirroring, the tombstone ledger, pruning, and verified restore."""

import json
import sqlite3

import pytest

from tidemark.embeddings import HashEmbedder
from tidemark.memory_backup import (
    LEDGER_FILE,
    MemorySnapshotter,
    TombstoneLedger,
    create_snapshot,
    latest_snapshot,
    list_snapshots,
    main,
    mirror_snapshot,
    read_manifest,
    restore_snapshot,
    sha256_file,
    verify_snapshot,
)
from tidemark.memory_retrieval import MemoryRetriever
from tidemark.memory_store import MemoryStore
from tidemark.memory_types import MemoryConfig, MemoryConfigMismatch, MemoryIntegrityError, MemorySearch, MemoryWrite

NS = "test.backup"
EMBEDDER = HashEmbedder(16)
CONFIG = MemoryConfig(namespace=NS, embedding=EMBEDDER.identity)


def make_store(path):
    return MemoryStore(path, CONFIG, embedder=EMBEDDER)


def write(store, key, value, seq):
    return store.write(MemoryWrite(key=key, value=value, source_refs=(f"ep_b:{seq}",), trust="trusted"))


def search_ids(store, query):
    return MemoryRetriever(store, EMBEDDER).search(MemorySearch(namespace=NS, query=query, k=20)).memory_ids


def test_a_snapshot_is_one_consistent_integrity_checked_file_with_a_manifest(tmp_path):
    store = make_store(tmp_path / "live" / "m.sqlite3")
    for index in range(5):
        write(store, f"k{index}", f"value {index}", index)
    assert (tmp_path / "live" / "m.sqlite3-wal").stat().st_size > 0  # committed pages still in the WAL
    manifest = create_snapshot(store, tmp_path / "snaps", ranking_sha256="r" * 64, journal={"episode_id": "ep", "seq": 4})
    database = tmp_path / "snaps" / manifest["database_file"]
    assert manifest["store_revision"] == 5 and manifest["operations"] == 5 and manifest["status_counts"] == {"active": 5}
    assert manifest["journal_mode"] == "delete" and manifest["database_sha256"] == sha256_file(database)
    assert manifest["config_sha256"] == CONFIG.sha256() and manifest["embedding_sha256"] == EMBEDDER.identity.sha256()
    assert manifest["embedding"]["semantic"] is False and manifest["journal"] == {"episode_id": "ep", "seq": 4}
    stem = f"test.backup.r0000000005.{store.db_id[:12]}"
    assert sorted(path.name for path in (tmp_path / "snaps").iterdir()) == [f"{stem}.manifest.json", f"{stem}.sqlite3"]
    assert verify_snapshot(manifest["manifest_path"], config=CONFIG, expected_revision=5)["passed"]
    again = create_snapshot(store, tmp_path / "snaps")
    assert again["reused"] is True and again["database_sha256"] == manifest["database_sha256"]
    store.close()


def test_verification_detects_torn_altered_wrong_model_and_wrong_revision_files(tmp_path):
    store = make_store(tmp_path / "m.sqlite3")
    write(store, "k", "value", 1)
    manifest = create_snapshot(store, tmp_path / "snaps")
    store.close()
    database = tmp_path / "snaps" / manifest["database_file"]
    original = database.read_bytes()
    other = MemoryConfig(namespace=NS, embedding=HashEmbedder(32).identity)
    assert verify_snapshot(manifest["manifest_path"], config=other)["kind"] == "embedding"
    assert verify_snapshot(manifest["manifest_path"], config=MemoryConfig(namespace="x.y", embedding=EMBEDDER.identity))["kind"] == "config"
    assert verify_snapshot(manifest["manifest_path"], expected_revision=2)["kind"] == "revision"
    database.write_bytes(original[: len(original) // 2])
    assert verify_snapshot(manifest["manifest_path"])["kind"] == "hash"
    database.write_bytes(original[:200] + bytes([original[200] ^ 0xFF]) + original[201:])
    assert verify_snapshot(manifest["manifest_path"])["kind"] == "hash"
    database.unlink()
    assert verify_snapshot(manifest["manifest_path"])["kind"] == "missing"
    (tmp_path / "bad.manifest.json").write_text("{}")
    assert verify_snapshot(tmp_path / "bad.manifest.json")["passed"] is False


def test_restore_copies_to_a_new_path_verifies_and_compares_revisions(tmp_path):
    store = make_store(tmp_path / "live.sqlite3")
    ids = [write(store, f"k{index}", f"value about rivers {index}", index).memory_id for index in range(4)]
    manifest = create_snapshot(store, tmp_path / "snaps")
    expected = search_ids(store, "rivers")
    report = restore_snapshot(manifest["manifest_path"], tmp_path / "restored.sqlite3", config=CONFIG, expected_revision=6)
    assert report["passed"] and report["store_revision"] == 4 and report["missing_operations"] == 2
    assert report["canaries"] == {"fts": "ok", "vector": "ok"} and report["fts_integrity"] == "ok"
    restored = make_store(tmp_path / "restored.sqlite3")
    assert search_ids(restored, "rivers") == expected and {r.memory_id for r in restored.records()} == set(ids)
    restored.close()
    with pytest.raises(FileExistsError):
        restore_snapshot(manifest["manifest_path"], tmp_path / "restored.sqlite3", config=CONFIG)
    with pytest.raises(FileExistsError):
        restore_snapshot(manifest["manifest_path"], tmp_path / "live.sqlite3", config=CONFIG)  # never over a live DB
    (tmp_path / "orphan.sqlite3-wal").write_bytes(b"x")
    with pytest.raises(FileExistsError):
        restore_snapshot(manifest["manifest_path"], tmp_path / "orphan.sqlite3", config=CONFIG)
    with pytest.raises(MemoryIntegrityError):
        restore_snapshot(manifest["manifest_path"], tmp_path / "ahead.sqlite3", config=CONFIG, expected_revision=3)
    with pytest.raises(MemoryConfigMismatch):
        restore_snapshot(manifest["manifest_path"], tmp_path / "model.sqlite3",
                         config=MemoryConfig(namespace=NS, embedding=HashEmbedder(32).identity))
    assert not (tmp_path / "ahead.sqlite3").exists() and not (tmp_path / "model.sqlite3").exists()
    assert not [path for path in tmp_path.iterdir() if path.name.endswith(".restore")]
    store.close()


def test_a_torn_or_altered_restore_leaves_nothing_behind(tmp_path):
    store = make_store(tmp_path / "live.sqlite3")
    write(store, "k", "value", 1)
    manifest = create_snapshot(store, tmp_path / "snaps")
    store.close()
    database = tmp_path / "snaps" / manifest["database_file"]
    database.write_bytes(database.read_bytes()[:-512])
    with pytest.raises(MemoryIntegrityError):
        restore_snapshot(manifest["manifest_path"], tmp_path / "out" / "r.sqlite3", config=CONFIG)
    assert not (tmp_path / "out" / "r.sqlite3").exists()


def test_forget_survives_backup_and_an_old_snapshot_cannot_bring_text_back(tmp_path):
    store = make_store(tmp_path / "live.sqlite3")
    keep = write(store, "keep", "Ada likes rivers.", 1)
    secret = write(store, "secret", "Ada is allergic to penicillin.", 2)
    old = create_snapshot(store, tmp_path / "old")
    ledger = TombstoneLedger(tmp_path / LEDGER_FILE)
    store.on_commit.append(lambda receipt: ledger.append(
        entry for entry in store.tombstones() if entry["memory_id"] in receipt.forgotten_ids))
    store.forget(secret.memory_id, "user_request", ("ep_b:9",))
    new = create_snapshot(store, tmp_path / "new")
    assert b"penicillin" not in (tmp_path / "new" / new["database_file"]).read_bytes()
    assert b"penicillin" in (tmp_path / "old" / old["database_file"]).read_bytes()  # why the ledger exists
    restored_new = restore_snapshot(new["manifest_path"], tmp_path / "a.sqlite3", config=CONFIG)
    assert restored_new["tombstones"] == 1 and restored_new["tombstones_reapplied"] == []
    entries = ledger.entries(NS)
    assert [entry["memory_id"] for entry in entries] == [secret.memory_id] and "penicillin" not in json.dumps(entries)
    restored_old = restore_snapshot(old["manifest_path"], tmp_path / "b.sqlite3", config=CONFIG, tombstones=entries,
                                    expected_revision=store.revision)
    assert restored_old["tombstones_reapplied"] == [secret.memory_id] and restored_old["missing_operations"] == 1
    for path in (tmp_path / "a.sqlite3", tmp_path / "b.sqlite3"):
        again = make_store(path)
        assert search_ids(again, "penicillin allergic") == [] or secret.memory_id not in search_ids(again, "penicillin")
        assert again.get(secret.memory_id).status == "forgotten" and again.get(keep.memory_id).status == "active"
        again.close()
        assert b"penicillin" not in path.read_bytes()
    store.close()


def test_the_ledger_ignores_a_torn_tail_and_refuses_foreign_lines(tmp_path):
    ledger = TombstoneLedger(tmp_path / "t.jsonl")
    ledger.append([{"memory_id": "mem_a", "namespace": NS}])
    with ledger.path.open("ab") as handle:
        handle.write(b'{"kind": "tidemark-memory-tombstones", "memory_id": "mem_tor')
    assert [entry["memory_id"] for entry in ledger.entries()] == ["mem_a"]
    ledger.append([{"memory_id": "mem_b", "namespace": "other"}])
    assert [entry["memory_id"] for entry in ledger.entries()] == ["mem_a", "mem_b"]
    assert [entry["memory_id"] for entry in ledger.entries(NS)] == ["mem_a"] and ledger.append([]) == 0
    ledger.path.write_text('{"kind": "something-else"}\n')
    with pytest.raises(MemoryIntegrityError):
        ledger.entries()


def test_the_snapshotter_throttles_mirrors_prunes_and_purges_after_forget(tmp_path):
    store = make_store(tmp_path / "live.sqlite3")
    snapshotter = MemorySnapshotter(store, tmp_path / "local", tmp_path / "drive", min_interval_s=3600, keep=2)
    first = snapshotter.force("start")
    for index in range(3):
        write(store, f"k{index}", f"value {index}", index)
    assert list_snapshots(tmp_path / "drive") == [
        (0, tmp_path / "drive" / f"test.backup.r0000000000.{store.db_id[:12]}.manifest.json")]
    status = snapshotter.drain()  # the throttled snapshot runs now instead of an hour later
    assert status["snapshot_revision"] == 3 and status["durable_revision"] == 3 and status["durability_lag"] == 0
    secret = write(store, "secret", "Ada is allergic to penicillin.", 9)
    snapshotter.force("checkpoint")
    store.forget(secret.memory_id, "user_request", ("ep_b:10",))
    final = snapshotter.force("after_forget")
    status = snapshotter.close()
    assert first["store_revision"] == 0 and final["store_revision"] == 5
    assert [revision for revision, _ in list_snapshots(tmp_path / "drive")] == [5]
    assert [revision for revision, _ in list_snapshots(tmp_path / "local")] == [5]
    assert status["stale_snapshots_with_forgotten_text"] == [] and status["ledger_entries"] == 1
    assert (tmp_path / "drive" / LEDGER_FILE).exists() and not status["failures"]
    for directory in ("local", "drive"):
        for path in (tmp_path / directory).iterdir():
            assert b"penicillin" not in path.read_bytes(), path
    store.close()


def test_two_databases_of_one_namespace_never_share_or_prune_snapshots(tmp_path):
    first, second = make_store(tmp_path / "a.sqlite3"), make_store(tmp_path / "b.sqlite3")
    write(first, "k", "first value", 1)
    write(second, "k", "second value", 1)
    one = MemorySnapshotter(first, tmp_path / "snaps", min_interval_s=0, keep=1)
    two = MemorySnapshotter(second, tmp_path / "snaps", min_interval_s=0, keep=1)
    a, b = one.force(), two.force()
    assert a["database_file"] != b["database_file"] and a["store_revision"] == b["store_revision"] == 1
    write(first, "k2", "more", 2)
    one.force()
    assert len(list_snapshots(tmp_path / "snaps", NS, second.db_id)) == 1  # the other database's snapshot is kept
    assert latest_snapshot(tmp_path / "snaps", NS, first.db_id).name.startswith("test.backup.r0000000002.")
    one.close(), two.close(), first.close(), second.close()


def test_a_failed_mirror_is_durability_lag_never_a_claimed_checkpoint(tmp_path):
    store = make_store(tmp_path / "live.sqlite3")
    calls = []

    def broken_copy(source, destination):
        calls.append(destination.name)
        if destination.suffix == ".sqlite3":
            raise OSError("Drive is not mounted")

    snapshotter = MemorySnapshotter(store, tmp_path / "local", tmp_path / "drive", min_interval_s=0, copy=broken_copy)
    write(store, "k", "value", 1)
    secret = write(store, "secret", "penicillin", 2)
    store.forget(secret.memory_id, "user_request", ("ep_b:3",))
    status = snapshotter.drain()
    forced = snapshotter.force("checkpoint")
    status = snapshotter.status()
    assert forced["store_revision"] == 3 and status["snapshot_revision"] == 3
    assert status["durable_revision"] == 0 and status["durability_lag"] == 3 and status["failures"]
    assert latest_snapshot(tmp_path / "drive") is None  # no manifest names a missing database
    assert status["stale_snapshots_with_forgotten_text"]  # older local snapshots kept until a durable replacement
    assert store.write(MemoryWrite(key="after", value="still usable", source_refs=("ep_b:4",), trust="trusted")).store_revision == 4
    snapshotter.close()
    store.close()


def test_mirroring_copies_the_database_before_the_manifest(tmp_path):
    store = make_store(tmp_path / "live.sqlite3")
    write(store, "k", "value", 1)
    manifest = create_snapshot(store, tmp_path / "local")
    order = []

    def recording_copy(source, destination):
        order.append(destination.name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())

    mirrored = mirror_snapshot(manifest["manifest_path"], tmp_path / "drive", copy=recording_copy)
    assert order == [manifest["database_file"], mirrored.name] and verify_snapshot(mirrored)["passed"]
    assert read_manifest(mirrored)["database_sha256"] == manifest["database_sha256"]
    store.close()


def test_backup_entry_points(tmp_path, capsys):
    store = make_store(tmp_path / "live.sqlite3")
    write(store, "k", "value", 1)
    store.close()
    assert main(["snapshot", str(tmp_path / "live.sqlite3"), str(tmp_path / "snaps")]) == 0
    manifest = json.loads(capsys.readouterr().out)["manifest_path"]
    assert main(["verify", manifest, "--expected-revision", "1"]) == 0 and json.loads(capsys.readouterr().out)["passed"]
    ledger = TombstoneLedger(tmp_path / LEDGER_FILE)
    ledger.append([])
    assert main(["restore", manifest, str(tmp_path / "r.sqlite3")]) == 0
    assert json.loads(capsys.readouterr().out)["store_revision"] == 1
    with sqlite3.connect(tmp_path / "r.sqlite3") as connection:
        assert connection.execute("SELECT count(*) FROM memories").fetchone()[0] == 1
