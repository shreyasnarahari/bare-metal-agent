from __future__ import annotations

import json

import pytest

from keystone.gateway.auth import KDF_ALGORITHM, TLSAccessPolicy, new_api_key, verify_api_key
from keystone.gateway.quotas import QuotaConfig, QuotaExceeded, QuotaManager
from keystone.gateway.tenants import TenantConfigError, parse_tenants
from keystone.toolhost.policy import base_task_policy
from test_keystone_gateway import directory


def test_api_key_records_use_salted_pbkdf2_and_constant_time_verification():
    key, record = new_api_key(iterations=100_000)
    assert record.algorithm == KDF_ALGORITHM and record.iterations == 100_000
    assert key not in json.dumps(record.as_dict()) and verify_api_key(key, record)
    assert not verify_api_key(key[:-1] + ("A" if key[-1] != "A" else "B"), record)
    other, _ = new_api_key(iterations=100_000)
    assert not verify_api_key(other, record)


def test_tenant_directory_authenticates_and_derives_namespaces_without_raw_keys():
    tenants, keys = directory()
    tenant = tenants.authenticate(keys["acme"])
    assert tenant is not None and tenant.tenant_id == "acme"
    assert tenant.namespace("memory") == "memory/acme" and tenant.namespace("tickets") == "tickets/acme"
    assert tenants.authenticate("ks2_0000000000000000_" + "x" * 43) is None
    assert tenant.narrow_tools(["kb_search"]).tools == ("kb_search",)
    with pytest.raises(TenantConfigError):
        tenant.narrow_tools(["not_a_tool"])


def test_inline_keys_unknown_fields_and_policy_widening_are_rejected():
    document = {"schema_version": 1, "tenants": [{"tenant_id": "acme", "api_key": "raw-secret"}]}
    with pytest.raises(TenantConfigError, match="inline|unknown"):
        parse_tenants(json.dumps(document), ceiling=base_task_policy())
    tenants, keys = directory()
    rows = [{"tenant_id": "acme"}]
    with pytest.raises(TenantConfigError):
        parse_tenants(json.dumps({"schema_version": 1, "tenants": rows}), ceiling=base_task_policy())
    raw = json.loads(json.dumps({"schema_version": 1, "tenants": []}))
    assert raw["tenants"] == []
    with pytest.raises(TenantConfigError):
        parse_tenants(json.dumps(raw), ceiling=base_task_policy())


def test_policy_widening_fails_closed():
    tenants, _ = directory()
    tenant = tenants.require("acme")
    wider = tenant.policy.as_dict()
    wider["egress"]["max_bytes_out"] *= 2
    raw = {
        "schema_version": 1,
        "tenants": [{
            "tenant_id": "acme",
            "api_key_hash": tenant.key_record.as_dict(),
            "models": ["keystone-itops"],
            "adapters": [],
            "policy": wider,
            "ceilings": dict(tenant.ceilings),
            "quota": {"requests_per_second": 1, "burst": 1, "concurrency": 1, "max_queued_tasks": 1},
            "namespaces": dict(tenant.namespaces),
            "retention_class": "standard",
        }],
    }
    with pytest.raises(TenantConfigError, match="widen"):
        parse_tenants(json.dumps(raw), ceiling=base_task_policy())


def test_tls_and_loopback_rules():
    production = TLSAccessPolicy(production=True, management_hosts=("mgmt.example",))
    assert production.allows(scheme="https", server_host="mgmt.example", client_host="192.0.2.2")
    assert not production.allows(scheme="http", server_host="mgmt.example", client_host="192.0.2.2")
    assert production.allows(scheme="https", server_host="127.0.0.1", client_host="127.0.0.1", health=True)
    process = TLSAccessPolicy(production=False)
    assert process.allows(scheme="http", server_host="127.0.0.1", client_host="127.0.0.1")
    assert not process.allows(scheme="http", server_host="0.0.0.0", client_host="192.0.2.2")


def test_token_bucket_and_concurrency_return_retry_after():
    now = [0.0]
    manager = QuotaManager({"acme": QuotaConfig(1.0, 1, 1, 2)}, clock=lambda: now[0])
    lease = manager.acquire("acme")
    with pytest.raises(QuotaExceeded) as limited:
        manager.acquire("acme")
    assert limited.value.retry_after >= 1
    now[0] = 1.0
    with pytest.raises(QuotaExceeded):
        manager.acquire("acme")
    lease.release()
    now[0] = 2.0
    manager.acquire("acme").release()


def test_process_tenant_provisioning_uses_server_derived_namespace_templates(tmp_path):
    from keystone.service.process_mode import provision_tenants

    paths = provision_tenants(tmp_path / "tenant-config", base_task_policy().as_dict())
    directory = parse_tenants(paths["configuration"].read_text(), ceiling=base_task_policy())
    assert directory.require("acme").namespace("memory") == "memory/acme"
    assert directory.require("globex").namespace("traces") == "traces/globex"
    assert all(path.stat().st_mode & 0o777 == 0o600 for name, path in paths.items() if name != "configuration")


def test_shipped_tenant_example_loads_and_preserves_read_only_boundary():
    from keystone.gateway.tenants import load_tenants
    from pathlib import Path

    root = Path(__file__).parent.parent
    directory = load_tenants(root / "configs" / "keystone" / "tenants.yaml", ceiling=base_task_policy())
    readonly = directory.require("example-readonly")
    operator = directory.require("example-operator")
    assert "svc_restart" not in readonly.policy.tools
    assert "svc_restart" in operator.policy.ask_tools
    assert readonly.namespace("memory") == "memory/example-readonly"
