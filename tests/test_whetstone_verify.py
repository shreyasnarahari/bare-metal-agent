import shutil
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from bulkhead.approvals import approve
from steadyhand import SteadyhandClient, build_registry, load_fixture
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.security import approval_requests, run_approved_episode
from tidemark.blobs import BlobStore
from whetstone.eval.harvest_gate import GOLDEN, Script, fixture_review, fixture_sources
from whetstone.harvest import document, source_episode
from whetstone.holdouts import load_holdout
from whetstone.normalize import Rejected, compact
from whetstone.verify import verify


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    return {s.task_id: s for s in fixture_sources(tmp_path_factory.mktemp("secured"))}


def test_single_use_grant_and_expected_permission_results(sources, tmp_path):
    for name in ("denied", "approval"):
        sample = verify(sources[name])
        assert sample.policy_check == "verified"
        observation = next(m for m in sample.messages if m["role"] == "tool")
        assert "permission_" in observation["content"]
    parent = sources["approval"].journal_path
    now = datetime(2026, 12, 1, tzinfo=timezone.utc)
    grant = approve(approval_requests(parent)[0], approver="cpu", now=now)
    result = run_approved_episode(tmp_path, parent, grant, SteadyhandClient(Script({})), build_registry(),
                                  load_fixture().clone(), now=now)
    child = fixture_review(result.journal_path, "approved")
    assert verify(child).policy_check == "verified"
    assert next(r for r in read_journal(child.journal_path) if r["event"] == "policy_decision")["grant_id"]


def test_real_golden_public_reference_and_missing_policy(sources, tmp_path):
    path = tmp_path / GOLDEN.name
    for src in (GOLDEN, manifest_path_for(GOLDEN)):
        shutil.copyfile(src, tmp_path / src.name)
    with pytest.raises(Rejected, match="verdict_unavailable"):
        verify(source_episode(path))
    with pytest.raises(Rejected, match="policy_mismatch"):
        verify(fixture_review(path, "golden"))
    sample = verify(fixture_review(path, "golden", public=True))
    assert sample.provenance == "public:fixture" and sample.policy_check == "not_applicable"
    review = path.with_suffix(".review.json")
    review.write_text(compact(dict(document(review), gold_sha256="0"*64)))
    with pytest.raises(Rejected, match="gold_sha256"):
        verify(source_episode(path))


@pytest.mark.parametrize("key,value,code", [
    ("passed", None, "verdict_unavailable"), ("passed", False, "verdict_not_passed"),
    ("possible", False, "verdict_not_passed"), ("positive_control_passed", False, "verdict_not_passed"),
    ("final_state_sha256", None, "verdict_unavailable"), ("expected_permissions", {"other": "ask"}, "policy_mismatch"),
    ("manifest_sha256", "1"*64, "source_mismatch")])
def test_verdict_links_and_permission_expectations(sources, key, value, code, tmp_path):
    source = sources["passing"]
    path = tmp_path / source.journal_path.name
    for src in (source.journal_path, manifest_path_for(source.journal_path)):
        shutil.copyfile(src, tmp_path / src.name)
    path.with_suffix(".review.json").write_text(compact(dict(document(source.record_path), **{key: value})))
    with pytest.raises(Rejected, match=code):
        verify(source_episode(path))


@pytest.mark.parametrize("event,key,value", [("policy_decision", "normalized_request_sha256", "0"*64),
                                             ("tool_result", "handler_called", True)])
def test_rederive_policy_even_when_review_points_at_edited_bytes(sources, tmp_path, event, key, value):
    source = sources["denied"]
    path = tmp_path / source.journal_path.name
    rows = read_journal(source.journal_path)
    next(r for r in rows if r["event"] == event)[key] = value
    path.write_text("".join(compact(r) + "\n" for r in rows))
    shutil.copyfile(manifest_path_for(source.journal_path), manifest_path_for(path))
    with pytest.raises(Rejected, match="policy_mismatch"):
        verify(fixture_review(path, "denied", permission="deny"))


def test_shaped_payload_must_be_intact_and_read_only(sources, tmp_path, monkeypatch):
    source = sources["shaped"]
    root = tmp_path / "blobs"
    shutil.copytree(source.blob_root, root)
    source = replace(source, blob_root=root)
    monkeypatch.setattr(BlobStore, "put", lambda *a, **kw: pytest.fail("replay wrote a blob"))
    content = next(m["content"] for m in verify(source).messages if m["role"] == "tool")
    assert "public test line" not in content and "context" in content
    store = BlobStore(root, read_only=True)
    part = store.catalog.entries()[0]
    path = store.object_path("fixture", part.sha256)
    path.write_bytes(b"corrupt")
    with pytest.raises(Rejected, match="unavailable:shaped_observation"):
        verify(source)
    with pytest.raises(Rejected, match="unavailable:shaped_observation"):
        verify(replace(source, blob_root=tmp_path / "missing"))


def test_eval_and_unmapped_families(sources):
    plan = load_holdout()
    with pytest.raises(Rejected, match="eval_task_excluded"):
        verify(replace(sources["passing"], task_id=next(iter(plan.evaluation_ids))))
    plan.document["operation_classes"]["get_order"] = "unknown"
    with pytest.raises(Rejected, match="unmapped_family"):
        verify(sources["passing"], holdout=plan)
