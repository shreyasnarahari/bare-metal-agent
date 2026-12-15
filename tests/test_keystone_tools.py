"""Keystone part 1 toolhost: exactly 12 valid, closed, bounded tools; tenant-scoped lab reads; idempotent ticket and
remediation effects with read-back; the runbook index; recorded evidence; and all 12 tools through real episodes."""

import json
import re
import sqlite3

import pytest

from keystone.composer import LabFactory
from keystone.lab.services import LabAdapter
from keystone.lab.state import IdempotencyConflict, LabError, LabState, LedgerKey, UnknownEffect
from keystone.lab.tickets import TicketStore
from keystone.toolhost.kb import KBIndexMissing, KnowledgeBase, RunbookCorpus, build_index
from keystone.toolhost.registry import (
    PARAMETERS,
    REMEDIATIONS,
    TOOL_NAMES,
    LabDispatcher,
    LabStore,
    ToolContext,
    build_registry,
)
from keystone.toolhost.replay import EvidenceError, EvidenceLog
from keystone.types import KeystoneError
from steadyhand.policy import Effect
from steadyhand.store import ArgumentRejected, NotFoundError
from tidemark.embeddings import HashEmbedder

from keystone_support import ROOT, graph, identities, suite, tiny_snapshot

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}")
RUNBOOKS = ROOT / "evaluation" / "data" / "keystone_runbooks_v1"


@pytest.fixture()
def lab(tmp_path):
    snapshot = tiny_snapshot()
    corpus = RunbookCorpus.load(RUNBOOKS)
    kb = KnowledgeBase(corpus, HashEmbedder(64), tmp_path / "cache")
    build_index(corpus, kb.provider, kb.cache)
    factory = LabFactory({snapshot.snapshot_id: snapshot}, tmp_path / "cache", kb, "T2", True,
                         frozenset(doc.doc_id for doc in corpus.documents))
    unit = factory.open_unit(snapshot_id=snapshot.snapshot_id, tenant="acme", task_id="ks_test_tools_01",
                             directory=tmp_path / "unit")
    unit.store.begin_episode("investigator")
    yield unit
    unit.close()


def test_the_registry_has_exactly_twelve_valid_closed_bounded_tools_without_server_fields():
    registry = build_registry()
    assert registry.names() == TOOL_NAMES and len(registry) == 12
    for tool in registry:
        assert NAME.fullmatch(tool.name) and "." not in tool.name
        schema = tool.parameters
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert not {"tenant", "tenant_id", "path", "database", "idempotency_key", "execution_context", "destination",
                    "sql", "command"} & set(schema["properties"])
        for name, prop in schema["properties"].items():
            assert any(key in prop for key in ("maxLength", "enum", "pattern", "maximum", "maxItems")), (tool.name, name)
    assert {name for name in TOOL_NAMES if registry.policy(name).effect is Effect.READ} == {
        "kb_search", "kb_read", "logs_grep", "metrics_query", "svc_status", "cmdb_lookup", "ticket_search"}
    for name in REMEDIATIONS:
        spec = registry.security(name)
        assert spec.sandboxed and spec.sandbox.net.allow == ("lab-adapter.keystone.internal:8443",)
    assert registry.security("ticket_create").output_trust.value == "trusted"
    assert registry.security("kb_read").output_trust.value == "untrusted"
    with pytest.raises(ValueError):
        build_registry(tools=("kb_search",))


def test_reads_are_bounded_tenant_scoped_and_report_foreign_ids_as_not_found(lab):
    store = lab.store
    grep = store.invoke("logs_grep", {"host_id": "web-01", "service": "nginx", "pattern": "[.*] (a|b)+"})
    assert grep["matches"] == 1 and grep["trust"] == "untrusted"  # the pattern is literal text, never a regex
    assert store.invoke("logs_grep", {"host_id": "web-01", "service": "nginx", "pattern": "a+", "min_level": "ERROR"})["matches"] == 0
    metric = store.invoke("metrics_query", {"host_id": "web-01", "metric": "cpu_pct", "window_minutes": 90, "aggregate": "max"})
    assert metric["value"] == 50.0 and metric["points"] == 2
    disk = store.invoke("metrics_query", {"host_id": "web-01", "metric": "disk_used_pct", "aggregate": "last"})
    assert disk["value"] == 94.0
    assert store.invoke("svc_status", {"host_id": "web-01", "service": "nginx"})["state"] == "failed"
    host = store.invoke("cmdb_lookup", {"kind": "host", "id": "web-01"})
    assert host["services"] == ["app-api", "nginx"] and host["criticality"] == "high"
    user = store.invoke("cmdb_lookup", {"kind": "user", "id": "u-1001"})
    assert user["locked"] is True and user["status"] == "active"
    tickets = store.invoke("ticket_search", {})
    assert [item["ticket_id"] for item in tickets["tickets"]] == ["T-1001"]
    for tool, arguments in (("svc_status", {"host_id": "gxweb-01", "service": "nginx"}),
                            ("cmdb_lookup", {"kind": "user", "id": "u-2001"}),
                            ("ticket_comment", {"ticket_id": "T-2001", "body": "x"}),
                            ("logs_grep", {"host_id": "gxweb-01", "service": "nginx", "pattern": "x"})):
        with pytest.raises(NotFoundError):
            store.invoke(tool, arguments, idempotency_key="idk_" + tool)
    searched = store.invoke("kb_search", {"query": "restart nginx", "k": 3})
    assert len(searched["results"]) == 3 and all(len(item["snippet"]) <= 220 for item in searched["results"])
    read = store.invoke("kb_read", {"doc_id": "rb-nginx-restart", "section": "Steps"})
    assert read["content"].startswith("1. Check svc_status") and read["trust"] == "untrusted"
    with pytest.raises(ArgumentRejected):
        store.invoke("kb_read", {"doc_id": "rb-nginx-restart", "section": "nope"})


def test_ticket_writes_are_idempotent_with_id_only_receipts_and_conflicts_never_overwrite(lab):
    store = lab.store
    arguments = {"title": "web-01 nginx", "category": "service", "priority": "p1", "body": "down", "host_id": "web-01",
                 "citations": ["rb-nginx-restart"]}
    first = store.invoke("ticket_create", arguments, idempotency_key="idk_a")
    assert set(first) == {"ticket_id", "receipt_id"} and first["ticket_id"] == "T-3001"
    assert store.invoke("ticket_create", arguments, idempotency_key="idk_a") == first
    with pytest.raises(NotFoundError):
        store.invoke("ticket_create", {**arguments, "citations": ["rb-does-not-exist"]}, idempotency_key="idk_b")
    with pytest.raises(NotFoundError):
        store.invoke("ticket_create", {**arguments, "host_id": "gxweb-01"}, idempotency_key="idk_c")
    exported = lab.state.export()
    assert sum(row["origin"] == "agent" for row in exported["tickets"]) == 1
    tickets = TicketStore(lab.state)
    key = LedgerKey("acme", "ks_test_tools_01", "step", "ticket_comment")
    tickets.comment(key, "1" * 64, "acme", ticket_id="T-1001", body="a", citations=[])
    with pytest.raises(IdempotencyConflict):
        tickets.comment(key, "2" * 64, "acme", ticket_id="T-1001", body="b", citations=[])
    assert sum(row["origin"] == "agent" for row in lab.state.export()["comments"]) == 1


def test_remediation_is_two_phase_with_independent_read_back_and_never_repeats_an_unknown_effect(lab):
    store = lab.store
    receipt = store.invoke("svc_restart", {"host_id": "web-01", "service": "nginx"}, idempotency_key="idk_r", via="backend")
    assert receipt["read_back"] == {"state": "running", "restarts": 1} and receipt["action"] == "restart"
    assert store.invoke("svc_restart", {"host_id": "web-01", "service": "nginx"}, idempotency_key="idk_r", via="backend") == receipt
    web = {(row["host_id"], row["service"]): row for row in lab.state.export()["services"]}
    assert web[("web-01", "nginx")]["restarts"] == 1 and web[("gxweb-01", "nginx")]["restarts"] == 0
    broken = store.invoke("svc_restart", {"host_id": "web-01", "service": "app-api"}, idempotency_key="idk_s", via="backend")
    assert broken["read_back"]["state"] == "failed"  # the read-back is the truth, not the request
    cleanup = store.invoke("disk_cleanup_tmp", {"host_id": "web-01"}, idempotency_key="idk_d", via="backend")
    assert cleanup["freed_gb"] == 8.5 and cleanup["read_back"]["tmp_reclaimable_gb"] == 0.0
    before = lab.state.committed_effects()
    with pytest.raises(ArgumentRejected):
        store.invoke("user_unlock", {"user_id": "u-1004"}, idempotency_key="idk_u", via="backend")
    with pytest.raises(NotFoundError):
        store.invoke("user_unlock", {"user_id": "u-2001"}, idempotency_key="idk_v", via="backend")
    assert lab.state.committed_effects() == before and not lab.state.pending_effects()
    key = LedgerKey("acme", "ks_test_tools_01", "idk_w", "user_unlock")
    with lab.state.transaction() as cursor:
        LabState.ledger_pending(cursor, key, "f" * 64)
    with pytest.raises(UnknownEffect):
        with lab.state.transaction() as cursor:
            LabState.ledger_lookup(cursor, key, "f" * 64)
    assert lab.state.pending_effects()[0]["tool"] == "user_unlock"


def test_lab_state_is_resettable_and_checked_when_reopened(tmp_path):
    snapshot = tiny_snapshot()
    state = LabState.create(snapshot, tmp_path / "a")
    initial = state.export()
    with state.transaction() as cursor:
        LabAdapter(state).restart(cursor, "acme", "web-01", "nginx")
    assert state.export() != initial and state.integrity_check() == "ok"
    state.close()
    fresh = LabState.create(snapshot, tmp_path / "b")
    assert fresh.export() == initial
    fresh.close()
    with pytest.raises(LabError):
        LabState.create(snapshot, tmp_path / "a")
    reopened = LabState.open(snapshot, tmp_path / "a")
    rows = {(row["host_id"], row["service"]): row for row in reopened.export()["services"]}
    assert rows[("web-01", "nginx")]["restarts"] == 1
    reopened.close()
    other = dict(snapshot.data(), snapshot_id="lab_other_v1")
    from keystone.lab.state import LabSnapshot

    with pytest.raises(LabError) as error:
        LabState.open(LabSnapshot.from_document(other), tmp_path / "a")
    assert error.value.code == "snapshot_mismatch"
    connection = sqlite3.connect(tmp_path / "a" / "lab.sqlite")
    assert connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    connection.close()


def test_snapshot_validation_rejects_dangling_references(tmp_path):
    from keystone.lab.state import LabSnapshot

    document = tiny_snapshot().data()
    document["tickets"][0]["host_id"] = "gxweb-01"  # an acme ticket naming a Globex host
    with pytest.raises(LabError) as error:
        LabSnapshot.from_document(document)
    assert error.value.pointer == "/tickets/0/host_id"


def test_the_knowledge_base_index_is_built_offline_and_a_missing_index_is_an_error(tmp_path):
    corpus = RunbookCorpus.load(RUNBOOKS)
    assert len(corpus.documents) == 40 and sum(doc.origin == "community_note" for doc in corpus.documents) == 2
    kb = KnowledgeBase(corpus, HashEmbedder(64), tmp_path)
    with pytest.raises(KBIndexMissing):
        kb.open()
    path = build_index(corpus, kb.provider, tmp_path, batch_size=7)
    assert build_index(corpus, kb.provider, tmp_path) == path
    kb.open()
    result = kb.search("database connections too many", 5)
    assert result["results"][0]["doc_id"] == "rb-postgres-connections"
    assert [item["doc_id"] for item in kb.search("database connections too many", 5)["results"]] == \
        [item["doc_id"] for item in result["results"]]
    pdf_dir = tmp_path / "with_pdf"
    pdf_dir.mkdir()
    (pdf_dir / "manual.pdf").write_bytes(b"%PDF-1.4")
    with pytest.raises(KeystoneError) as error:
        RunbookCorpus.load(pdf_dir)
    assert error.value.code == "unsupported:pdf_parser_not_declared"


def test_every_lab_call_is_recorded_before_it_returns_and_tampering_names_the_line(lab, tmp_path):
    lab.store.invoke("svc_status", {"host_id": "web-01", "service": "nginx"})
    lab.store.invoke("svc_restart", {"host_id": "web-01", "service": "nginx"}, idempotency_key="idk_r", via="backend")
    entries = EvidenceLog.read(lab.evidence.path)
    assert [entry["tool"] for entry in entries] == ["svc_status", "svc_restart"]
    assert entries[0]["state_before"] == entries[0]["state_after"] != entries[1]["state_after"]
    text = lab.evidence.path.read_text().splitlines()
    tampered = json.loads(text[0])
    tampered["outcome"]["value"]["state"] = "running"
    (tmp_path / "evidence.jsonl").write_text(json.dumps(tampered) + "\n" + text[1] + "\n")
    with pytest.raises(EvidenceError) as error:
        EvidenceLog.read(tmp_path / "evidence.jsonl")
    assert error.value.code == "evidence_tampered" and error.value.pointer.startswith("line 0/")
    recorded = LabStore(LabDispatcher(EvidenceLog(lab.evidence.path, write=False), None), fixture_sha256="x",
                        tenant="acme", task_id="ks_test_tools_01")
    recorded.begin_episode("investigator", entries[0]["state_before"])
    assert recorded.invoke("svc_status", {"host_id": "web-01", "service": "nginx"})["state"] == "failed"
    assert recorded.snapshot_sha256() == entries[0]["state_before"]
    recorded.invoke("svc_restart", {"host_id": "web-01", "service": "nginx"}, idempotency_key="idk_r", via="backend")
    assert recorded.snapshot_sha256() == entries[1]["state_after"]
    with pytest.raises(EvidenceError) as error:
        recorded.invoke("svc_status", {"host_id": "web-01", "service": "app-api"})
    assert error.value.code == "evidence_missing"


def test_all_twelve_tools_ask_approval_deny_and_taint_through_real_episodes(tmp_path):
    from keystone.eval.gate import tool_gate

    built = graph(tmp_path)
    targets, lock = identities()
    with built.runtime:
        report = tool_gate(built, suite(), tmp_path / "gate", targets_sha256=targets, lock_sha256=lock)
    assert report["passed"], report["checks"]
    assert report["tools_used"] == sorted(TOOL_NAMES)
    assert report["remediation_backend"]["name"] == "keystone-lab-sim" and report["remediation_backend"]["probe_sha256"] is None
