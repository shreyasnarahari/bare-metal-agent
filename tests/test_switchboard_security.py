from __future__ import annotations

from dataclasses import replace

import pytest

from bulkhead.policy import TaskPolicy
from bulkhead.taint import Trust
from steadyhand.security import store_task_policy
from steadyhand.tools import build_registry
from switchboard.briefs import BriefError
from switchboard.eval.supervision_gate import scripted_brief
from switchboard.security import narrow_registry, preflight


def test_narrowed_registry_retains_verify_closure_and_parent_hashes():
    registry = build_registry()
    before = registry.schemas_sha256(), registry.policies_sha256(), registry.security_spec_sha256()
    with pytest.raises(BriefError, match="verifier") as error:
        narrow_registry(registry, ["add_order_note"])
    assert error.value.code == "missing_verify_closure"
    narrowed = narrow_registry(registry, ["add_order_note", "get_order"])
    assert narrowed.frozen
    assert narrowed.policy("add_order_note").verify == "get_order"
    assert narrowed.get("get_order").handler is registry.get("get_order").handler
    assert before == (registry.schemas_sha256(), registry.policies_sha256(), registry.security_spec_sha256())


def test_preflight_refuses_widened_policy_even_when_brief_uses_narrow_boundaries():
    registry = build_registry()
    parent = TaskPolicy(("get_order",), deny_tools=("cancel_order",), fs_read=("/etc/ssl",))
    candidate = replace(parent, fs_read=("/etc",), deny_tools=())
    brief = scripted_brief(tools=["get_order"],
                           boundaries={"fs_read": ["/etc/ssl"], "fs_write": None, "destinations": None})
    with pytest.raises(BriefError) as error:
        preflight(brief, registry, parent, candidate=candidate)
    assert error.value.code == "policy_widening"
    assert error.value.message == "deny_tools_removed, fs_read"


def test_tainted_input_does_not_inherit_approvals_and_shared_catalog_is_still_restricted():
    registry = build_registry()
    parent = store_task_policy()
    delegated = preflight(scripted_brief(tools=["get_order"], initial_trust="trusted"), registry, parent,
                          shared_parent_schema=True, input_trust=Trust.UNTRUSTED)
    assert delegated.security.initial_taint is Trust.UNTRUSTED
    assert delegated.registry is registry
    assert delegated.security.task_policy.tools == ("get_order",)
    assert delegated.security.grants == ()
