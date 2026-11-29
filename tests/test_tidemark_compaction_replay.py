"""Compaction replay and resume: recorded streams, read-only artifacts, exact reproduction, and journal checks."""

import json
import shutil
import socket
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from steadyhand import initial_messages, load_fixture
from steadyhand.journal import EpisodeJournal, JournalFormatError, ReplayMismatch, check_record, read_journal
from steadyhand.replay import ReplayClient, replay_episode, run_claimed_episode
from tidemark.blobs import BlobStore
from tidemark.compaction import CompactionEngine
from tidemark.eval.compaction import (
    CorpusAgent,
    ScriptedCompactor,
    SimulatedCrash,
    _Capture,
    _cut_after_kill,
    case_config,
    corpus_registry,
    corpus_session,
    load_compaction_corpus,
    recorded_session,
    run_case,
)
from tidemark.replay import recorded_attempts, replay_source_checks, verify_artifacts

CASES = {case.case_id: case for case in load_compaction_corpus()}
GOLDEN = Path(__file__).parent / "fixtures" / "tidemark_compaction" / "golden_supported_core"


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    """Two committed epochs with lineage (lexical) and one epoch with recorded judge answers (full)."""
    root = tmp_path_factory.mktemp("recorded")
    return {"two_epochs": run_case(CASES["carried_and_laundered"], root, mode="lexical"),
            "judged": run_case(CASES["supported_core"], root, mode="full")}


def _copy(run, destination):
    source = run.journal_path.parent.parent
    shutil.copytree(source, destination)
    return destination / "journals" / run.journal_path.name


def _replay(case, journal, *, mode="lexical", root=None):
    root = root or journal.parent.parent
    readonly = BlobStore(root / "blobs", read_only=True)
    return replay_episode(journal, registry=corpus_registry(case), context=corpus_session(case, readonly, mode))


class Explodes:
    def generate(self, request):
        raise AssertionError("replay called a compactor")

    def judge(self, request):
        raise AssertionError("replay called a judge")


def test_replay_needs_no_model_no_network_and_writes_nothing(recorded, tmp_path, monkeypatch):
    journal = _copy(recorded["judged"], tmp_path / "copy")
    before = {path: path.read_bytes() for path in (tmp_path / "copy").rglob("*") if path.is_file()}

    def no_network(*args, **kwargs):
        raise AssertionError("replay opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    readonly = BlobStore(tmp_path / "copy" / "blobs", read_only=True)
    session = corpus_session(CASES["supported_core"], readonly, "full")
    session.compaction.compactor, session.compaction.judge = Explodes(), Explodes()  # never reached: recorded rows serve
    replay_episode(journal, registry=corpus_registry(CASES["supported_core"]), context=session)
    after = {path: path.read_bytes() for path in (tmp_path / "copy").rglob("*") if path.is_file()}
    assert before == after


def test_replay_reproduces_hashes_verdicts_ranges_epochs_and_the_next_request(recorded):
    for name, mode in (("two_epochs", "lexical"), ("judged", "full")):
        run = recorded[name]
        assert run.replay["passed"] and run.replay["files_unchanged"], run.replay
        case = CASES["carried_and_laundered" if name == "two_epochs" else "supported_core"]
        assert _replay(case, run.journal_path, mode=mode).status.value == "done"


@pytest.mark.parametrize(("edit", "field"), [
    (lambda e: e["accepted_summary"]["state"][0].update(value="shipped"), "/accepted_summary/state/0/value"),
    (lambda e: e["entry_results"][1].update(verdict="unsupported"), "/entry_results/1/verdict"),
    (lambda e: e["entry_results"][2].update(missing_literals=["x"]), "/entry_results/2/missing_literals"),
    (lambda e: e.update(compacted_through_seq=e["compacted_through_seq"] - 1), "/compacted_through_seq"),
    (lambda e: e.update(epoch_id="epoch-" + "0" * 24), "/epoch_id"),
    (lambda e: e.update(unsupported_before=e["unsupported_before"] + 1), "/unsupported_before"),
], ids=["summary", "verdict", "literals", "range", "epoch_id", "counts"])
def test_editing_the_recorded_compaction_is_a_mismatch_at_its_event(recorded, tmp_path, edit, field):
    journal = _copy(recorded["two_epochs"], tmp_path / "copy")
    lines = journal.read_text().splitlines()
    seq = next(r["seq"] for r in read_journal(journal) if r["event"] == "compaction")
    record = json.loads(lines[seq])
    edit(record)
    lines[seq] = json.dumps(record, sort_keys=True)
    journal.write_text("\n".join(lines) + "\n")
    with pytest.raises(ReplayMismatch) as caught:
        _replay(CASES["carried_and_laundered"], journal)
    assert caught.value.seq == seq and caught.value.field == field


def test_timings_are_volatile(recorded, tmp_path):
    journal = _copy(recorded["two_epochs"], tmp_path / "copy")
    lines = journal.read_text().splitlines()
    for index, line in enumerate(lines):
        record = json.loads(line)
        if record["event"] == "compaction":
            record["timings"] = {key: value + 1000.0 for key, value in record["timings"].items()}
            lines[index] = json.dumps(record, sort_keys=True)
    journal.write_text("\n".join(lines) + "\n")
    assert _replay(CASES["carried_and_laundered"], journal).status.value == "done"


def test_a_missing_or_edited_artifact_stops_replay_before_anything_runs(recorded, tmp_path):
    for damage in ("delete", "edit"):
        journal = _copy(recorded["judged"], tmp_path / damage)
        event = next(r for r in read_journal(journal) if r["event"] == "compaction")
        digest = event["candidate_artifact_handle"].rsplit(":", 1)[1]
        path = tmp_path / damage / "blobs" / "corpus.supported_core" / digest[:2] / digest
        if damage == "delete":
            path.unlink()
        else:
            path.chmod(0o644)
            path.write_bytes(path.read_bytes().replace(b"delivered", b"delivereD"))
        with pytest.raises(ReplayMismatch) as caught:
            _replay(CASES["supported_core"], journal, mode="full")
        assert caught.value.field in ("candidate_artifact_handle", "candidate_sha256")


def test_the_recorded_streams_are_separate(recorded):
    records = recorded["two_epochs"].records
    turns = ReplayClient.from_records(records)._turns
    attempts = recorded_attempts(records, BlobStore(recorded["two_epochs"].journal_path.parent.parent / "blobs", read_only=True),
                                 "corpus.carried_and_laundered")
    assert {t.seq for t in turns} == {r["seq"] for r in records if r["event"] == "model_turn"}
    assert [a.seq for a in attempts] == [r["seq"] for r in records if r["event"] == "compaction"]
    assert verify_artifacts(records, BlobStore(recorded["two_epochs"].journal_path.parent.parent / "blobs", read_only=True),
                            "corpus.carried_and_laundered") == {"compactions": 2, "artifacts": 2}


def test_a_session_without_a_compactor_refuses_a_compaction_journal(recorded, tmp_path):
    case = CASES["carried_and_laundered"]
    from tidemark.assembler import PrefixStableSession

    full = corpus_session(case, BlobStore(tmp_path / "blobs"), "lexical")
    plain = PrefixStableSession(full.config.__class__(**{**full.config.__dict__, "overflow": "exhaust", "compaction": None}),
                                full.renderer, observations=full.observations)
    with pytest.raises(ReplayMismatch, match="no compaction engine"):
        plain.check_journal(recorded["two_epochs"].records)


def test_a_compaction_the_journal_does_not_have_is_refused(tmp_path):
    store = BlobStore(tmp_path)
    _, config, _ = case_config(CASES["supported_core"], store, "lexical")
    engine = CompactionEngine(config, compactor=ScriptedCompactor(CASES["supported_core"]), store=store)
    engine.load_recorded([], live_allowed=False)
    with pytest.raises(ReplayMismatch, match="does not have"):
        engine._clients()


@pytest.mark.parametrize("crash", ["before_commit", "after_commit"])
def test_a_crash_at_the_commit_point_resumes_to_exactly_one_epoch(tmp_path, crash):
    case = CASES[f"crash_{crash}"]
    store = BlobStore(tmp_path / "blobs")
    registry, messages = corpus_registry(case), initial_messages(case.charter)

    class Counting(ScriptedCompactor):
        def generate(self, request):
            return super().generate(request)

    def before():
        raise SimulatedCrash("killed before the commit")

    def run(context):
        return run_claimed_episode(tmp_path / "journals", CorpusAgent(case), registry, load_fixture().clone(), messages,
                                   context=context)

    first = corpus_session(case, store, "lexical", compactor=ScriptedCompactor(case),
                           hooks={"before_commit": before} if crash == "before_commit" else None)
    with pytest.raises(SimulatedCrash):
        run(_Capture(first, [], crash_after_commit=crash == "after_commit"))
    journal = next((tmp_path / "journals").glob("*.jsonl"))
    _cut_after_kill(journal)
    cut = read_journal(journal, allow_torn_tail=True)
    assert sum(r["event"] == "compaction" for r in cut) == (1 if crash == "after_commit" else 0)
    live = Counting(case)
    result = run(corpus_session(case, store, "lexical", compactor=live))
    records = read_journal(result.journal_path)
    events = [r for r in records if r["event"] == "compaction"]
    assert len(events) == 1 and events[0]["outcome"] == "committed"
    assert records[events[0]["seq"] + 1]["transition"] == "epoch"  # the transition follows its commit, once
    assert live.calls == (0 if crash == "after_commit" else 1)  # recorded compactions are served before any live call
    assert result.status.value == "done"
    assert _replay(case, result.journal_path, root=tmp_path).status.value == "done"


def test_source_check_replay_is_serial_concurrent_and_read_only(recorded):
    run = recorded["judged"]
    root = run.journal_path.parent.parent
    readonly = BlobStore(root / "blobs", read_only=True)
    _, config, _ = case_config(CASES["supported_core"], readonly, "full")
    serial = replay_source_checks(run.journal_path, config, readonly, serial=True)
    with ThreadPoolExecutor(3) as judges, ThreadPoolExecutor(2) as cpu:
        concurrent = replay_source_checks(run.journal_path, config, readonly, serial=False,
                                          judge_submit=lambda fn, request: judges.submit(fn, request),
                                          cpu_submit=lambda fn, *args: cpu.submit(fn, *args))
    assert serial == concurrent and serial["passed"] and serial["compactions_checked"] == 1


def test_the_golden_compaction_journal_replays_from_its_recorded_configuration(tmp_path):
    root = tmp_path / "golden"
    shutil.copytree(GOLDEN, root)
    journal = next((root / "journals").glob("*.jsonl"))
    manifest = json.loads(journal.with_name(journal.stem + ".manifest.json").read_text())
    session = recorded_session(manifest["context_config"], BlobStore(root / "blobs", read_only=True))
    result = replay_episode(journal, registry=corpus_registry(CASES["supported_core"]), context=session)
    assert result.status.value == "done"
    events = [r for r in read_journal(journal) if r["event"] == "compaction"]
    assert [r["judge"]["answer"] for r in events[0]["entry_results"] if r["judge"]] == ["yes", "yes"]


# The journal's value checks


@pytest.fixture(scope="module")
def valid(recorded):
    return next(r for r in recorded["judged"].records if r["event"] == "compaction")


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(outcome="partial"),
    lambda r: r.update(failure="candidate_invalid"),
    lambda r: r.update(epoch_after=r["epoch_before"]),
    lambda r: r.update(epoch_id="epoch-xyz"),
    lambda r: r.update(trigger="whenever"),
    lambda r: r.update(check_mode="vibes"),
    lambda r: r.update(accepted_summary={"state": []}),
    lambda r: r.update(accepted_sha256=None),
    lambda r: r.update(candidate_artifact_handle="blob://md5:1"),
    lambda r: r.update(candidate_bytes=None),
    lambda r: r["entry_results"][0].update(verdict="maybe"),
    lambda r: r["entry_results"][0].update(entry_path="/state/x"),
    lambda r: r["entry_results"][0].update(src=["x" * 300]),
    lambda r: r["entry_results"][0].update(judge={"answer": "yes", "status": "timeout", "prompt_tokens": 1, "completion_tokens": 1}),
    lambda r: r["entry_results"].extend([r["entry_results"][0]] * 64),
    lambda r: r["usage"].update(purpose="agent"),
    lambda r: r["timings"].update(total_ms=-1),
    lambda r: r.update(previous_epoch_id="epoch-" + "1" * 24),
    lambda r: r.update(source_start_seq=r["compacted_through_seq"] + 1),
])
def test_invalid_compaction_records_are_refused_on_read_and_write(valid, mutate, tmp_path):
    record = json.loads(json.dumps(valid))
    mutate(record)
    with pytest.raises(JournalFormatError):
        check_record(record, record["seq"])
    journal = EpisodeJournal(tmp_path / "ep_x.jsonl", episode_id="ep_x")
    fields = {k: v for k, v in record.items() if k not in ("event", "episode_id", "seq", "recorded_at", "step")}
    with pytest.raises(ValueError):
        journal.compaction(step=record["step"], **fields)
    assert not journal.path.exists()


def test_a_valid_compaction_record_reads_back(valid):
    check_record(valid, valid["seq"])
