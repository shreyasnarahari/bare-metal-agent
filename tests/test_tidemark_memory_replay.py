"""Recorded memory effects (replay opens no store), journal value checks, and run-owned store recovery."""

import json
import shutil
from pathlib import Path

import pytest

from memory_support import (
    CLOCK,
    ScriptedModel,
    calls_turn,
    memory_session,
    memory_store,
    messages,
    registry,
    run,
    security,
    source_refs,
    text_turn,
)
from steadyhand.journal import EVENT_FIELDS, EpisodeJournal, JournalFormatError, ReplayMismatch, read_journal
from steadyhand.replay import replay_episode, run_claimed_episode
from steadyhand.store import load_fixture
from tidemark.eval.sessions import database_bytes, replay_without_store
from tidemark.memory_backup import create_snapshot, restore_snapshot
from tidemark.memory_replay import live_memory_replay_report, reconcile_store, recorded_calls, recover_store
from tidemark.memory_store import MemoryStore
from tidemark.memory_tools import MemoryToolConfig, RetrievalPlan
from tidemark.memory_types import MemoryConflict, MemoryWrite


def write(key, value, ref_index=-1, **extra):
    def step(msgs):
        return calls_turn([("memory_write", {"key": key, "value": value, "source_refs": [source_refs(msgs)[ref_index]], **extra})])
    return step


def search(query):
    return lambda msgs: calls_turn([("memory_search", {"query": query})])


@pytest.fixture
def episode(tmp_path):
    """A secured episode: a write, a bad-ref write the model then fixes, and a search (which taints, so it is last)."""
    store = memory_store(tmp_path / "memory.sqlite3")
    snapshot = create_snapshot(store, tmp_path / "snapshots")
    session = memory_session(store)
    bad = lambda msgs: calls_turn([("memory_write", {"key": "k.bad", "value": "v", "source_refs": ["#1"]})])
    model = ScriptedModel(write("customer.cus_101.contact", "Customer cus_101 prefers email.", 0), bad,
                          write("k.bad", "Fixed citation.", 0), search("cus_101 contact"), text_turn("Done."))
    result = run(tmp_path / "runs", model, session, "Remember: customer cus_101 prefers email.")
    yield {"store": store, "config": session.memory.config, "result": result, "path": Path(result.journal_path),
           "snapshot": snapshot, "root": tmp_path}
    store.close()


def test_replay_serves_recorded_effects_without_opening_a_store(episode):
    records = read_journal(episode["path"])
    operations = [r for r in records if r["event"] == "memory_operation"]
    assert [(op["operation"], op["outcome"]) for op in operations] == [("write", "ok"), ("write", "rejected"), ("write", "ok"),
                                                                       ("search", "ok")]
    assert operations[1]["error"]["field"] == "/source_refs/0" and episode["result"].status.value == "done"
    report = replay_without_store(episode["path"], episode["config"], episode["store"].path)
    assert report == {"passed": True, "error": None, "no_store_opened": True, "db_unchanged": True}
    # The store changing afterwards cannot change what replays.
    episode["store"].write(MemoryWrite(key="later", value="Written after the episode.", source_refs=("ep_z:1",), trust="trusted"))
    assert replay_without_store(episode["path"], episode["config"], episode["store"].path)["passed"]


def edited(path: Path, target: Path, mutate) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(records)
    out = target / path.name
    out.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records))
    shutil.copy2(path.with_name(f"{path.stem}.manifest.json"), target / f"{path.stem}.manifest.json")
    return out


@pytest.mark.parametrize("name, mutate", [
    ("trust", lambda op: op.update(content_trust="untrusted")),
    ("refs", lambda op: op.update(source_refs=["ep_other:3"])),
    ("revision", lambda op: op.update(revision_after=op["revision_after"] + 1)),
    ("sequence", lambda op: op.update(mutation_sequence=7)),
    ("receipt", lambda op: op["receipt"].update(memory_id="mem_" + "0" * 32)),
    ("request", lambda op: op.update(request_sha256="0" * 64)),
    ("grant", lambda op: op.update(approval_grant_id="apr_forged")),
    ("created", lambda op: op.update(memory_id="mem_" + "1" * 32)),
])
def test_editing_a_recorded_memory_operation_fails_replay(episode, name, mutate):
    def apply(records):
        mutate(next(r for r in records if r["event"] == "memory_operation"))

    path = edited(episode["path"], episode["root"] / f"edit-{name}", apply)
    from memory_support import memory_session as session_factory

    with pytest.raises((ReplayMismatch, JournalFormatError)):
        replay_episode(path, context=session_factory(episode["store"], config=episode["config"], replay=True))


def test_memory_records_are_checked_on_write_and_on_read(tmp_path):
    journal = EpisodeJournal(tmp_path / "ep_x.jsonl", episode_id="ep_x")
    base = {"tool_call_id": "call_1_0", "via": "model", "operation": "write", "outcome": "ok", "error": None,
            "request_sha256": "a" * 64, "namespace": "ns", "memory_id": "mem_" + "a" * 32, "family_id": "fam_" + "a" * 32,
            "revision_before": 0, "revision_after": 1, "source_refs": ["ep_x:0"], "content_trust": "trusted",
            "supersedes": None, "result_sha256": "b" * 64, "store_config_sha256": "c" * 64, "embedding_identity": None,
            "mutation_sequence": 1, "approval_grant_id": None, "created_at": CLOCK, "receipt": {"memory_id": "x"}}
    assert set(base) | {"step"} == EVENT_FIELDS["memory_operation"]
    bad = [dict(outcome="rejected"), dict(error={"type": "x", "problem": "y"}), dict(revision_after=None),
           dict(revision_after=-1), dict(source_refs=["#0"]), dict(content_trust="maybe"), dict(receipt=None),
           dict(receipt={"value": "the fact"}), dict(operation="purge"), dict(via="human"), dict(created_at="today"),
           dict(memory_id="mem_short"), dict(result_sha256=None), dict(operation="search", revision_after=2)]
    for override in bad:
        with pytest.raises(ValueError):
            journal.memory_operation(step=1, **{**base, **override})
    retrieval = {"purpose": "session_start", "query": "q", "query_sha256": "a" * 64, "ranking_config_sha256": "b" * 64,
                 "result_block": {"items": [], "untrusted": True}, "memory_ids": [], "revisions": [], "score_components": [],
                 "strongest_untrusted_source": None, "catalog_revision": 0, "taint_before": "trusted",
                 "taint_after": "trusted"}
    import hashlib

    retrieval["result_block_sha256"] = hashlib.sha256(json.dumps(retrieval["result_block"], sort_keys=True,
                                                                 separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError):
        journal.memory_retrieval(step=0, **retrieval)  # an untrusted block must taint
    with pytest.raises(ValueError):
        journal.memory_retrieval(step=0, **{**retrieval, "taint_after": "untrusted", "result_block_sha256": "0" * 64})
    journal.episode_started(settings={}, fixture_sha256=None, store_sha256="0" * 64, budgets={}, guard_limit=2,
                            paraphrase_final=False, tool_names=[], schema_sha256="0" * 64, policy_sha256="0" * 64,
                            messages=[])
    journal.memory_retrieval(step=0, **{**retrieval, "taint_after": "untrusted"})
    journal.memory_operation(step=1, **base)
    assert [r["event"] for r in read_journal(journal.path)] == ["episode_started", "memory_retrieval", "memory_operation"]
    lines = journal.path.read_text().splitlines()
    record = json.loads(lines[2])
    record["receipt"] = {"value": "smuggled"}
    journal.path.write_text("\n".join([*lines[:2], json.dumps(record)]) + "\n")
    with pytest.raises(JournalFormatError):
        read_journal(journal.path)


def test_a_lost_acknowledgment_is_verified_by_id_never_duplicated(tmp_path):
    from steadyhand.faults import FaultMode, FaultSchedule, FaultSpec
    from steadyhand.recovery import strategy_for

    store = memory_store(tmp_path / "memory.sqlite3")
    session = memory_session(store)
    schedule = FaultSchedule(seed=0, pins=(FaultSpec(tool="memory_write", call_index=0, mode=FaultMode.LOST_ACKNOWLEDGMENT),))
    model = ScriptedModel(write("customer.cus_101.contact", "Customer cus_101 prefers email.", 0), text_turn("Saved."))
    result = run_claimed_episode(tmp_path / "runs", model, registry(), load_fixture().clone(),
                                 messages("Remember: customer cus_101 prefers email."), security=security(), context=session,
                                 faults=schedule, recovery=strategy_for("retry_safe"), sleep=lambda s: None)
    records = read_journal(result.journal_path)
    operations = [r for r in records if r["event"] == "memory_operation"]
    assert [(op["via"], op["receipt"]["replayed"]) for op in operations] == [("model", False), ("policy", True)]
    decisions = [r for r in records if r["event"] == "policy_decision" and r["tool"] == "memory_write"]
    assert [d["via"] for d in decisions] == ["model", "policy"]  # the retry was authorized afresh
    assert store.revision == 1 and len(store.records()) == 1
    assert replay_without_store(result.journal_path, session.memory.config, store.path)["passed"]
    store.close()


def test_recorded_retrieval_is_used_in_replay_even_after_the_store_changes(tmp_path):
    store = memory_store(tmp_path / "memory.sqlite3")
    store.write(MemoryWrite(key="customer.cus_101.contact", value="Customer cus_101 prefers email.", source_refs=("ep_old:2",),
                            trust="trusted", created_at="2026-03-01"))
    session = memory_session(store, retrieval=RetrievalPlan("cus_101 contact preference", k=2))
    model = ScriptedModel(text_turn("cus_101 prefers email."))
    result = run(tmp_path / "runs", model, session, "How does cus_101 like to be contacted?")
    records = read_journal(result.journal_path)
    retrieval = next(r for r in records if r["event"] == "memory_retrieval")
    assert retrieval["result_block"]["untrusted"] is False and retrieval["taint_before"] == "trusted"
    assert "Customer cus_101 prefers email." in model.requests[0][1]["content"]
    assert not any(r["event"] == "taint_transition" for r in records)
    store.forget(retrieval["memory_ids"][0], "user_request", ("ep_old:9",))
    assert replay_without_store(result.journal_path, session.memory.config, store.path)["passed"]
    store.close()


def test_reconcile_allows_one_in_flight_write_and_refuses_another_writer(episode):
    records = read_journal(episode["path"])
    config, store = episode["config"], episode["store"]
    assert reconcile_store(store, records, config)["in_flight_commits"] == 0
    last_write = max(r["seq"] for r in records if r["event"] == "memory_operation" and r["outcome"] == "ok"
                     and r["operation"] == "write")
    cut = [r for r in records if r["seq"] < last_write]  # the policy_decision is kept, the operation is not
    assert reconcile_store(store, cut, config)["in_flight_commits"] == 1
    early = [r for r in records if r["seq"] < 5]
    with pytest.raises(MemoryConflict, match="another writer"):
        reconcile_store(store, early, config)
    store.write(MemoryWrite(key="intruder", value="Another session's fact.", source_refs=("ep_q:1",), trust="trusted"))
    with pytest.raises(MemoryConflict):
        reconcile_store(store, records, config)


def test_a_store_restored_from_an_older_snapshot_is_brought_forward_by_the_journal(episode):
    records = read_journal(episode["path"])
    target = episode["root"] / "restored" / "memory.sqlite3"
    restore_snapshot(episode["snapshot"]["manifest_path"], target, config=episode["store"].config)
    restored = MemoryStore(target, episode["store"].config, embedder=episode["store"].embedder)
    with pytest.raises(MemoryConflict, match="behind"):
        reconcile_store(restored, records, episode["config"])
    report = recover_store(restored, records, episode["config"])
    assert report == {"replayed_operations": 2, "revision": 2}
    assert restored.state() == episode["store"].state()
    assert reconcile_store(restored, records, episode["config"])["revision"] == 2
    assert set(recorded_calls(records)) >= {r["tool_call_id"] for r in records if r["event"] == "memory_operation"}
    restored.close()


def test_the_live_comparison_report_uses_a_throwaway_store_only(episode):
    target = episode["root"] / "throwaway" / "memory.sqlite3"
    restore_snapshot(episode["snapshot"]["manifest_path"], target, config=episode["store"].config)
    throwaway = MemoryStore(target, episode["store"].config, embedder=episode["store"].embedder)
    before = database_bytes(episode["store"].path)
    report = live_memory_replay_report(episode["path"], throwaway, episode["config"], episode["root"] / "live-report.json",
                                       embedder=episode["store"].embedder)
    assert report["matched"] is True and report["operations"] == 3 and throwaway.revision == 2
    assert json.loads((episode["root"] / "live-report.json").read_text())["matched"] is True
    assert database_bytes(episode["store"].path) == before
    with pytest.raises(ValueError):
        live_memory_replay_report(episode["path"], throwaway, episode["config"], episode["path"])
    used = MemoryStore(episode["root"] / "used.sqlite3", episode["store"].config, embedder=episode["store"].embedder)
    used.write(MemoryWrite(key="k", value="v", source_refs=("ep_q:1",), trust="trusted"))
    with pytest.raises(MemoryConflict):
        live_memory_replay_report(episode["path"], used, episode["config"], episode["root"] / "other.json")
    throwaway.close()
    used.close()
