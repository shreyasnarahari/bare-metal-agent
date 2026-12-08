from concurrent.futures import ThreadPoolExecutor

import pytest

from switchboard.artifacts import ArtifactError, ArtifactGrant, TeamArtifactStore
from switchboard.types import Trust
from tidemark.blobs import CATALOG_DIR, CATALOG_FILE, BlobStore
from toolsmith.evaluation.models import canonical_hash


def test_granted_canonical_artifacts_mirror_and_replay_without_writes(tmp_path):
    local, drive = tmp_path / "local", tmp_path / "drive"
    with ThreadPoolExecutor(2) as pool:
        store = TeamArtifactStore(local, "team", mirror=drive, submit_io=pool.submit)
        first = store.put({"b": 2, "a": "é"}, episode_id="ep_a", event_seq=4)
        again = store.put({"a": "é", "b": 2}, episode_id="ep_b", event_seq=5)
        assert first == again and first.catalog_revision == 1
        grant = ArtifactGrant(first.handle, "worker", ("verify", "worker"), Trust.UNTRUSTED, canonical_hash("brief"), ())
        store.grant(grant)
        snap = store.snapshot()
        assert store.view("verify").json(first.handle) == {"a": "é", "b": 2}
        with pytest.raises(ArtifactError, match="artifact_not_granted"):
            store.view("lead").read(first.handle)
        assert store.drain() == {"durable": True, "code": None}
    assert (drive / CATALOG_DIR / CATALOG_FILE).is_file()
    before = {path: path.stat().st_mtime_ns for path in drive.rglob("*") if path.is_file()}
    replay = TeamArtifactStore(drive, "team", read_only=True)
    replay.load_snapshot(snap)
    assert replay.put({"b": 2, "a": "é"}, episode_id="ep_unused", event_seq=10) == first
    assert {path: path.stat().st_mtime_ns for path in before} == before
    assert replay.view("worker").grants(first.handle)[0].trust is Trust.UNTRUSTED
    restored = TeamArtifactStore.restore(drive, tmp_path / "restored", "team", snap)
    assert restored.view("verify").json(first.handle) == {"a": "é", "b": 2}


def test_missing_corrupt_oversize_and_redacted_stay_distinct(tmp_path):
    store = TeamArtifactStore(tmp_path, "team", secrets=("private-value",))
    with pytest.raises(ArtifactError, match="artifact_too_large"):
        store.put({"x": "too long"}, episode_id="ep_x", event_seq=0, ceiling=3)
    with pytest.raises(ArtifactError, match="artifact_redacted"):
        store.put("private-value", episode_id="ep_x", event_seq=0)
    first = store.put({"x": 1}, episode_id="ep_a", event_seq=0)
    grant = ArtifactGrant(first.handle, "worker", ("verify",), Trust.UNTRUSTED, canonical_hash("brief"), ())
    store.grant(grant)
    path = BlobStore(tmp_path, read_only=True).object_path("team", first.sha256)
    raw = path.read_bytes()
    path.write_bytes(raw.replace(b"1", b"2"))
    with pytest.raises(ArtifactError, match="artifact_corrupt"):
        store.view("verify").read_bytes(first.handle)
    path.unlink()
    with pytest.raises(ArtifactError, match="artifact_missing"):
        store.view("verify").read_bytes(first.handle)
