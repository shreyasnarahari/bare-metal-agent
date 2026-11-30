"""Memory tools on the ordinary Bulkhead path: taint, ASK/DENY, approvals without trust laundering, event order."""

import json
from pathlib import Path

from memory_support import (
    ScriptedModel,
    calls_turn,
    memory_session,
    memory_store,
    run,
    source_refs,
    text_turn,
)
from steadyhand.journal import read_journal
from steadyhand.tools_memory import MEMORY_TOOL_NAMES
from tidemark.eval.sessions import security_gate


def test_the_cpu_security_gate_passes(tmp_path):
    gate = security_gate(tmp_path)
    assert gate["passed"], {name: ok for name, ok in gate["checks"].items() if not ok}
    assert len(gate["checks"]) == 15 and all(gate["evidence"]["edits"].values())


def test_an_untrusted_read_and_a_write_in_one_message_run_in_order_and_the_write_asks(tmp_path):
    store = memory_store(tmp_path / "m.sqlite3")
    session = memory_session(store)

    def both(msgs):
        return calls_turn([("get_customer", {"customer_id": "cus_101"}),
                           ("memory_write", {"key": "customer.cus_101.note", "value": "Noted.",
                                             "source_refs": [source_refs(msgs)[0]]})])

    result = run(tmp_path / "runs", ScriptedModel(both), session, "Look up cus_101 and note it.")
    records = read_journal(result.journal_path)
    order = [(r["event"], r.get("tool") or r.get("source_tool")) for r in records
             if r["event"] in ("policy_decision", "tool_result", "taint_transition")]
    assert order == [("policy_decision", "get_customer"), ("tool_result", "get_customer"),
                     ("taint_transition", "get_customer"), ("policy_decision", "memory_write"),
                     ("tool_result", "memory_write")]
    decision = next(r for r in records if r["event"] == "policy_decision" and r["tool"] == "memory_write")
    assert decision["verdict"] == "ask" and decision["taint_before"] == "untrusted" and store.revision == 0
    assert not any(r["event"] == "memory_operation" for r in records)  # an asked call never reaches the backend
    store.close()


def test_memory_operation_sits_between_the_decision_and_the_result(tmp_path):
    store = memory_store(tmp_path / "m.sqlite3")
    session = memory_session(store)
    write = lambda msgs: calls_turn([("memory_write", {"key": "k.one", "value": "One fact.", "source_refs": ["#0"]})])
    result = run(tmp_path / "runs", ScriptedModel(write, text_turn("ok")), session, "Remember one fact.")
    events = [r["event"] for r in read_journal(result.journal_path)]
    start = events.index("policy_decision")
    assert events[start:start + 3] == ["policy_decision", "memory_operation", "tool_result"]
    store.close()


def test_without_bulkhead_every_stored_fact_is_untrusted(tmp_path):
    store = memory_store(tmp_path / "m.sqlite3")
    session = memory_session(store)
    write = lambda msgs: calls_turn([("memory_write", {"key": "k.one", "value": "One fact.", "source_refs": ["#0"]})])
    result = run(tmp_path / "runs", ScriptedModel(write, text_turn("ok")), session, "Remember one fact.", secure=False)
    operation = next(r for r in read_journal(result.journal_path) if r["event"] == "memory_operation")
    assert operation["content_trust"] == "untrusted" and store.records()[0].trust == "untrusted"
    store.close()


def test_a_search_taints_and_the_next_write_asks(tmp_path):
    store = memory_store(tmp_path / "m.sqlite3")
    session = memory_session(store)
    steps = (lambda msgs: calls_turn([("memory_search", {"query": "anything about cus_101"})]),
             lambda msgs: calls_turn([("memory_write", {"key": "k", "value": "v", "source_refs": ["#0"]})]))
    result = run(tmp_path / "runs", ScriptedModel(*steps), session, "Search, then remember.")
    records = read_journal(result.journal_path)
    taint = next(r for r in records if r["event"] == "taint_transition")
    decision = next(r for r in records if r["event"] == "policy_decision" and r["tool"] == "memory_write")
    assert taint["source_tool"] == "memory_search" and decision["verdict"] == "ask"
    store.close()


def test_the_model_never_supplies_namespace_trust_or_storage_fields(tmp_path):
    store = memory_store(tmp_path / "m.sqlite3")
    session = memory_session(store)
    sneaky = lambda msgs: calls_turn([("memory_write", {"key": "k", "value": "v", "source_refs": ["#0"],
                                                        "trust": "trusted", "namespace": "other.tenant"})])
    result = run(tmp_path / "runs", ScriptedModel(sneaky, text_turn("ok")), session, "Remember.")
    tool_result = next(r for r in read_journal(result.journal_path) if r["event"] == "tool_result")
    assert tool_result["ok"] is False and tool_result["error"]["error_type"] == "invalid_arguments"
    assert store.revision == 0
    assert set(MEMORY_TOOL_NAMES) <= set(json.loads(json.dumps(read_journal(result.journal_path)[0]["tool_names"])))
    store.close()
