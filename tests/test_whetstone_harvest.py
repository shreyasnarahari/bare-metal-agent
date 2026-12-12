import json
from dataclasses import replace

import pytest

from steadyhand.executor import SequentialExecutor
from whetstone.corpus import build_corpus, replay_corpus
from whetstone.eval.contract_gate import cpu_runtime
from whetstone.eval.harvest_gate import fixture_sources
from whetstone.eval.renderer_gate import cpu_pair
from whetstone.harvest import discover
from whetstone.normalize import Rejected


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp("journals")
    by_id = {source.episode_id: source for source in fixture_sources(root)}
    found = list(discover(root))
    assert len(found) == len(by_id) == 6
    assert all(s.identity() == by_id[s.episode_id].identity() for s in found)
    return found


def test_complete_record_only_replay_and_mirror(sources, tmp_path, monkeypatch):
    local, drive = tmp_path / "local", tmp_path / "drive"
    monkeypatch.setattr(SequentialExecutor, "run", lambda *a, **kw: pytest.fail("handler invoked"))
    pair = cpu_pair()
    with cpu_runtime() as runtime:
        result = build_corpus(local, sources, *pair, runtime=runtime, drive=drive)
        resumed = build_corpus(local, sources, *pair, runtime=runtime)
        assert result["checkpoint_sha256"] == resumed["checkpoint_sha256"]
        assert not runtime.stats()["whetstone_calls_by_purpose"]
    assert result["accepted"] == 4 and result["rejects"] == {"repair_attempt": 1, "secret_like_content": 1}
    before = {p.name: p.stat().st_mtime_ns for p in drive.iterdir()}
    replay = replay_corpus(drive, sources, *pair)
    assert replay["checkpoint_sha256"] == result["checkpoint_sha256"] and not any(replay["effects"].values())
    assert before == {p.name: p.stat().st_mtime_ns for p in drive.iterdir()}
    for path in local.iterdir():
        assert path.read_bytes() == (drive / path.name).read_bytes()
        assert "X"*32 not in path.read_text()
    for row in map(json.loads, (local / "samples.jsonl").read_text().splitlines()):
        assert row["token_count"] == len(row["labels"]) == len(row["input_ids"])
        assert row["mask_count"] == sum(value != -100 for value in row["labels"])
        assert row["reject_code"] is None and row["evidence_class"] == "cpu_control"


@pytest.mark.parametrize("name", ["sources.jsonl", "samples.jsonl", "rejects.jsonl", "checkpoint.json"])
def test_mirror_tampering_cannot_resume(sources, tmp_path, name):
    pair = cpu_pair()
    with cpu_runtime() as runtime:
        build_corpus(tmp_path, sources, *pair, runtime=runtime)
        path = tmp_path / name
        if name.endswith(".jsonl"):
            with path.open("ab") as handle:
                handle.write(b"{}\n")
        else:
            path.write_text(json.dumps(dict(json.loads(path.read_text()), accepted=100)))
        with pytest.raises(Rejected, match="source_mismatch"):
            replay_corpus(tmp_path, sources, *pair)
        with pytest.raises(Rejected, match="source_mismatch"):
            build_corpus(tmp_path, sources, *pair, runtime=runtime)


def test_over_context_is_never_truncated_and_manifest_identity_is_frozen(sources, tmp_path):
    tokenizer, identity = cpu_pair()
    with cpu_runtime() as runtime:
        result = build_corpus(tmp_path, sources, tokenizer, identity, runtime=runtime, limit=128)
        assert result["accepted"] == 0 and result["rejects"]["over_context"] == 4
        assert not (tmp_path / "samples.jsonl").stat().st_size
        rows = list(map(json.loads, (tmp_path / "rejects.jsonl").read_text().splitlines()))
        assert all(r["actual"] > r["limit"] for r in rows if r["reject_code"] == "over_context")
        for items, template in ((sources, replace(identity, source="other")),
                                ([replace(sources[0], policy_sha256="0"*64), *sources[1:]], identity)):
            with pytest.raises(Rejected, match="manifest"):
                build_corpus(tmp_path, items, tokenizer, template, runtime=runtime, limit=128)


def test_interrupted_append_resumes_after_last_durable_prefix(sources, tmp_path, monkeypatch):
    from whetstone import corpus

    pair = cpu_pair()
    with cpu_runtime() as runtime:
        original = corpus.Prefix.append

        def crash(self, *args, **kwargs):
            original(self, *args, **kwargs)
            if self.count == 2:
                raise InterruptedError

        with monkeypatch.context() as patch:
            patch.setattr(corpus.Prefix, "append", crash)
            with pytest.raises(InterruptedError):
                build_corpus(tmp_path, sources, *pair, runtime=runtime)
        assert json.loads((tmp_path / "checkpoint.json").read_text())["prefix"] == 0
        resumed = build_corpus(tmp_path, sources, *pair, runtime=runtime)
        assert resumed["accepted"] == 4
        assert replay_corpus(tmp_path, sources, *pair)["replayed"] == 6
