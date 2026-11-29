"""Epoch lineage, carried entries, compacted ranges, and the epoch transition inside an episode."""

import pytest

from steadyhand.journal import read_journal
from tidemark.eval.compaction import load_compaction_corpus, resolve, run_case
from tidemark.epochs import Lineage, derive_epoch_id, select_range, turn_groups
from tidemark.eval.prefix import base_state
from tidemark.segments import SUMMARY_HEADER

EP = "ep_epochs00000001"
CASES = {case.case_id: case for case in load_compaction_corpus()}


def summary(*state, goal_src=(f"{EP}:0",), open_items=()):
    return {"goal": {"text": "goal", "src": list(goal_src)}, "state": [
        {"key": key, "value": value, "src": list(src)} for key, value, src in state],
        "decisions": [], "failed_attempts": [], "open_items": list(open_items), "handles": []}


def compaction(seq, epoch_after, accepted, *, outcome="committed", previous=None, parent=None, start=0, through=10, results=()):
    return {"event": "compaction", "seq": seq, "outcome": outcome, "epoch_after": epoch_after,
            "epoch_id": f"epoch-{seq:024x}" if outcome == "committed" else None, "previous_epoch_id": previous,
            "parent_compaction_seq": parent, "source_start_seq": start, "compacted_through_seq": through,
            "accepted_summary": accepted if outcome == "committed" else None, "entry_results": list(results)}


def test_epoch_ids_are_derived_and_change_with_every_input():
    base = derive_epoch_id(None, summary(), 10, "a" * 64)
    assert base == derive_epoch_id(None, summary(), 10, "a" * 64) and base.startswith("epoch-") and len(base) == 30
    assert len({base, derive_epoch_id("epoch-" + "1" * 24, summary(), 10, "a" * 64), derive_epoch_id(None, summary(), 11, "a" * 64),
                derive_epoch_id(None, summary(("k", "v", [f"{EP}:1"])), 10, "a" * 64),
                derive_epoch_id(None, summary(), 10, "b" * 64)}) == 5


def test_lineage_comes_from_committed_compactions_and_remembers_every_rejection():
    first = summary(("ord_1001 status", "delivered", [f"{EP}:3"]),
                    open_items=[{"item": "refund ord_1001 later", "src": [f"{EP}:0"], "kind": "plan"}])
    second = summary(("tkt status", "open", [f"{EP}:12"]), ("carried", "x", [f"{EP}:20"]))
    records = [
        compaction(9, 0, None, outcome="failed", results=[{"verdict": "unsupported", "entry_key": "k-failed"}]),
        compaction(20, 1, first, through=15, results=[{"verdict": "uncited", "entry_key": "k-one"},
                                                     {"verdict": "supported", "entry_key": "k-kept"}]),
        compaction(40, 2, second, previous="epoch-" + "0" * 22 + "14", parent=20, start=16, through=35),
    ]
    lineage = Lineage.from_records(records, EP)
    assert [epoch.seq for epoch in lineage.epochs] == [20, 40] and lineage.current.epoch == 2
    assert lineage.next_source_start == 36 and lineage.compaction(9) is None
    assert lineage.rejected_keys == {"k-failed", "k-one"}
    # The current summary's refs and every lineage compaction are citable; a cited compaction expands to raw evidence.
    assert lineage.carried_refs() == {0, 12, 20, 40}
    assert lineage.expand(40) == {0, 12, 3}  # 20 is a compaction: expanded, never cited as its own text
    assert lineage.expand(20) == {0, 3}  # the plan's refs contribute nothing
    assert Lineage(EP).current.epoch == 0 and Lineage(EP).next_source_start == 0


def test_turn_groups_never_split_a_call_from_its_results():
    messages = [{"role": "user"}, {"role": "assistant"}, {"role": "tool"}, {"role": "tool"}, {"role": "user"},
                {"role": "assistant"}, {"role": "tool"}]
    assert turn_groups(messages) == [[0], [1, 2, 3], [4], [5, 6]]


def test_select_range_keeps_the_newest_turns_raw():
    recent = [{"role": "assistant"}, {"role": "tool"}, {"role": "assistant"}, {"role": "tool"}, {"role": "assistant"}, {"role": "tool"}]
    seqs = [4, 6, 10, 12, 16, 18]
    selected = select_range(recent, seqs, keep_recent_turns=1, source_start_seq=0, last_seq=20)
    assert (selected.keep_from, selected.compacted_seqs, selected.compacted_through_seq, selected.first_kept_seq) == (
        4, (4, 6, 10, 12), 15, 16)
    everything = select_range(recent, seqs, keep_recent_turns=0, source_start_seq=0, last_seq=20)
    assert everything.keep_from == 6 and everything.compacted_through_seq == 20
    assert select_range(recent, seqs, keep_recent_turns=3, source_start_seq=0, last_seq=20) is None
    assert select_range(recent, [4, 6, None, 12, 16, 18], keep_recent_turns=1, source_start_seq=0, last_seq=20) is None
    assert select_range(recent, seqs, keep_recent_turns=1, source_start_seq=17, last_seq=20) is None


def test_advance_epoch_replaces_segment_two_and_resets_segment_three():
    state = base_state().append([{"role": "user", "content": "later"}], [9])
    advanced = state.advance_epoch(summary(), keep_from=2)
    assert advanced.epoch == state.epoch + 1 and advanced.recent == state.recent[2:] and advanced.recent_seqs == (9,)
    messages, _ = advanced.layout()
    assert messages[2]["content"].startswith(SUMMARY_HEADER) and sum(SUMMARY_HEADER in str(m["content"]) for m in messages) == 1


# Inside an episode


@pytest.fixture(scope="module")
def two_epochs(tmp_path_factory):
    return run_case(CASES["carried_and_laundered"], tmp_path_factory.mktemp("epochs"), mode="lexical")


def test_each_epoch_is_one_committed_event_then_an_epoch_transition_then_an_expected_epoch_render(two_epochs):
    records = two_epochs.records
    events = [r for r in records if r["event"] == "compaction"]
    assert [e["outcome"] for e in events] == ["committed", "committed"] and [e["epoch_after"] for e in events] == [1, 2]
    for event in events:
        following = records[event["seq"] + 1]
        assert following["event"] == "context_transition" and following["transition"] == "epoch"
        assert following["epoch_before"] == event["epoch_before"] and following["epoch_after"] == event["epoch_after"]
        assert following["state_sha256"] == event["state_sha256"]
        render = next(r for r in records[event["seq"]:] if r["event"] == "context_render")
        assert render["epoch"] == event["epoch_after"] and render["epoch_start_seq"] == event["seq"]
        assert render["lint_status"] == "expected_epoch" and render["divergence_cause"] == "epoch_transition"
        assert render["first_changed_segment"] == "summary"
    # The second epoch reads raw events only after the first one's range, and links to it.
    assert events[1]["source_start_seq"] == events[0]["compacted_through_seq"] + 1
    assert events[1]["previous_epoch_id"] == events[0]["epoch_id"] and events[1]["parent_compaction_seq"] == events[0]["seq"]


def test_segment_three_resets_exactly_at_the_recorded_range(two_epochs):
    records = two_epochs.records
    first = next(r for r in records if r["event"] == "compaction")
    transition = records[first["seq"] + 1]
    model_and_results = [r["seq"] for r in records[:first["seq"]] if r["event"] in ("model_turn", "tool_result")]
    assert transition["dropped_seqs"] == model_and_results and max(transition["dropped_seqs"]) <= first["compacted_through_seq"]
    # The request after the epoch holds the summary and nothing compacted: no raw turn is paid for twice.
    after = next(i for i, messages in enumerate(two_epochs.rendered)
                 if any(SUMMARY_HEADER in str(m["content"]) for m in messages))
    messages = two_epochs.rendered[after]
    assert [m["role"] for m in messages] == ["system", "user", "user", "user"]  # frozen, pinned, summary, tail


def test_carried_entries_keep_their_original_refs_and_rejections_cannot_return(two_epochs):
    records = two_epochs.records
    first, second = [r for r in records if r["event"] == "compaction"]
    carried = next(entry for entry in second["accepted_summary"]["state"] if entry["key"] == "ord_1001 status")
    assert carried["src"] == [resolve("@t0.r0", records)] and int(carried["src"][0].split(":")[1]) < second["source_start_seq"]
    reasons = {r["entry_path"]: r["reason"] for r in second["entry_results"]}
    assert reasons["/state/2"] == "rejected_in_lineage" and reasons["/decisions/0"] == "plan_promoted_to_fact"
    assert reasons["/state/3"] == "lexical_match"  # cites the compaction, supported by the raw evidence behind it
    assert all("DTDC" not in str(entry) for entry in second["accepted_summary"]["state"])
    # Open items stay plans: the plan from epoch 1 never became a decision or a fact in epoch 2.
    assert second["accepted_summary"]["decisions"] == [] and first["accepted_summary"]["open_items"]


def test_a_journal_reread_rebuilds_the_same_lineage(two_epochs):
    lineage = Lineage.from_records(read_journal(two_epochs.journal_path), two_epochs.records[0]["episode_id"])
    assert [e.epoch_id for e in lineage.epochs] == [r["epoch_id"] for r in two_epochs.records if r["event"] == "compaction"]
