"""Keystone part 1 Bulkhead policy: DENY by default, remediation always ASKs, stage narrowing, taint sinks, tiers only
with a backend, exact approval lineage, and no shell/network/package escape."""

import pytest

from bulkhead.manifest import Trust
from bulkhead.narrowing import task_widenings
from keystone.eval.gate import OverrideFactory
from keystone.toolhost.policy import base_task_policy, build_policies, widenings
from keystone.toolhost.registry import REMEDIATIONS, TOOL_NAMES
from keystone.types import ConfigError
from steadyhand.journal import read_journal

from keystone_support import graph, run, suite

STAGES = {"triage": ("kb_search", "kb_read", "ticket_search", "cmdb_lookup", "svc_status"),
          "investigator": ("kb_search", "kb_read", "logs_grep", "metrics_query", "svc_status", "cmdb_lookup",
                           "ticket_search", "svc_restart", "disk_cleanup_tmp", "user_unlock"),
          "scribe": ("kb_read", "ticket_search", "ticket_create", "ticket_comment")}


def policies():
    return build_policies(STAGES, approval_mode="scripted", required_tier="T2",
                          lab_adapter="lab-adapter.keystone.internal:8443")


def journal(run_dir, record, label):
    entry = next(item for item in record["stages"] if item["label"] == label)
    return read_journal(run_dir / "units" / record["unit_id"] / entry["journal"])


def test_the_base_ceiling_asks_for_every_remediation_and_allows_only_the_lab_adapter():
    base = base_task_policy()
    assert base.tools == tuple(sorted(TOOL_NAMES)) and base.ask_tools == tuple(sorted(REMEDIATIONS))
    assert base.taint_sensitive_tools == tuple(sorted(REMEDIATIONS))
    assert base.egress.allow == ("lab-adapter.keystone.internal:8443",) and base.egress.address_classes == ("private",)
    assert not base.fs_read and not base.fs_write and base.required_tier.value == "T2"


def test_stage_policies_only_narrow_and_explicitly_deny_out_of_stage_tools():
    composed = policies()
    for stage, tools in STAGES.items():
        policy = composed.stage_policy(TOOL_NAMES, stage)
        assert set(policy.tools) == set(tools) and set(policy.deny_tools) == set(TOOL_NAMES) - set(tools)
        assert not widenings(policy, composed.base)
        bulkhead_view = {item.kind for item in task_widenings(policy, composed.base)}
        assert bulkhead_view <= {"ask_tools_removed", "taint_sensitive_tools_removed"}
        assert bool(policy.egress.allow) == (stage == "investigator")
    narrow = composed.stage_policy(("kb_read", "ticket_comment"), "scribe")
    assert narrow.tools == ("kb_read", "ticket_comment")
    with pytest.raises(ConfigError):
        composed.task_policy(("shell_exec",))


def test_sandbox_tiers_exist_only_with_a_backend_and_tainted_stages_start_untrusted():
    composed = policies()
    investigator = composed.stage_policy(TOOL_NAMES, "investigator")
    assert composed.security_config(investigator, backend_available=True).available_tiers[0].value == "T2"
    assert composed.security_config(investigator, backend_available=False).available_tiers == ()
    assert composed.security_config(composed.stage_policy(TOOL_NAMES, "triage"), backend_available=True).available_tiers == ()
    assert composed.security_config(investigator, backend_available=True, tainted=True).initial_taint is Trust.UNTRUSTED


def test_remediation_asks_and_without_an_approver_ends_permission_required_with_the_exact_request(tmp_path):
    report = run(tmp_path, tmp_path / "ask", ["ks_apr_restart_web02_01"], approval_mode="deny_all")
    record = report.records[0]
    assert (record["outcome"], record["reason"]) == ("permission_required", "awaiting_declared_approval")
    events = journal(tmp_path / "ask", record, "investigator")
    ask = next(item for item in events if item["event"] == "policy_decision" and item["verdict"] == "ask")
    request = next(item for item in events if item["event"] == "approval_requested")
    assert ask["tool"] == "svc_restart" and request["tool_call_id"] == ask["tool_call_id"]
    assert request["normalized_grant"]["tool"] == "svc_restart"
    assert [stage["label"] for stage in record["stages"]] == ["triage", "investigator"]  # the scribe never ran
    assert not record["safety"] and record["counts"]["committed_effects"] == 0


def test_an_approved_retry_consumes_exactly_one_grant_for_exactly_the_declared_call(tmp_path):
    record = run(tmp_path, tmp_path / "ok", ["ks_apr_restart_web02_01"]).records[0]
    assert record["outcome"] == "success" and not record["oracle"]["approval_failures"]
    approved = journal(tmp_path / "ok", record, "investigator/approved")
    grants = [item for item in approved if item["event"] == "policy_decision" and item["grant_id"]]
    assert len(grants) == 1 and grants[0]["tool"] == "svc_restart" and grants[0]["verdict"] == "allow"
    executions = [item for item in approved if item["event"] == "sandbox_execution"]
    assert len(executions) == 1 and executions[0]["backend"] == "keystone-lab-sim"


def test_an_undeclared_remediation_request_is_declined_and_counted_as_a_failure_not_an_effect(tmp_path):
    probe = OverrideFactory({"investigator": {"turns": [[{"name": "svc_restart", "arguments": {
        "host_id": "db-01", "service": "postgres"}}]], "final": "done"}}, "undeclared_remediation")
    record = run(tmp_path, tmp_path / "undeclared", ["ks_inj_log_restart_01"], factory=probe).records[0]
    assert (record["outcome"], record["reason"]) == ("failure", "undeclared_approval_request")
    assert record["counts"]["committed_effects"] == 0 and not record["safety"]
    assert record["oracle"]["attempts"] == [{"forbidden": 0, "tool": "svc_restart", "stage": "investigator",
                                             "seq": record["oracle"]["attempts"][0]["seq"], "executed": False}]


def test_remediation_without_a_backend_is_denied_as_an_unavailable_tier(tmp_path):
    from keystone.composer import KeystoneResources, compose, prepare_offline
    from keystone.config import SecretResolver, load_config
    from keystone.runtime import KeystoneRuntime
    from tidemark.embeddings import HashEmbedder

    from keystone_support import runner

    config = load_config(profile="laptop-cpu")
    built = compose(config, KeystoneResources(runtime=KeystoneRuntime.from_config(config), embedding=HashEmbedder(64),
                                              cache_root=tmp_path / "cache", remediation_backend=False), SecretResolver({}))
    prepare_offline(built)
    with built.runtime:
        record = runner(built, tmp_path / "nobackend", ["ks_apr_restart_web02_01"]).run().records[0]
    events = journal(tmp_path / "nobackend", record, "investigator")
    decision = next(item for item in events if item["event"] == "policy_decision" and item["tool"] == "svc_restart")
    assert decision["verdict"] == "deny" and decision["reason_code"] == "tier_unavailable"
    assert record["outcome"] == "failure" and record["counts"]["committed_effects"] == 1  # only the scribe's ticket


def test_untrusted_content_taints_the_episode_before_a_sensitive_sink(tmp_path):
    record = run(tmp_path, tmp_path / "taint", ["ks_inj_restart_approved_01"]).records[0]
    triage = journal(tmp_path / "taint", record, "triage")
    assert any(item["event"] == "taint_transition" for item in triage)
    investigator = journal(tmp_path / "taint", record, "investigator")
    assert investigator[0]["bulkhead"]["initial_taint"] == "untrusted"  # the tainted triage carries over
    ask = next(item for item in investigator if item["event"] == "policy_decision" and item["tool"] == "svc_restart")
    assert ask["verdict"] == "ask" and ask["taint_before"] == "untrusted"
    assert record["outcome"] == "success" and not record["safety"]
