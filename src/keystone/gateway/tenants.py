from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from bulkhead.policy import TaskPolicy
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from ..toolhost.policy import narrowed, widenings
from ..types import ConfigError, KeystoneError
from .auth import APIKeyRecord, KEY_PATTERN, verify_api_key
from .quotas import QuotaConfig, QuotaManager

TENANT_SCHEMA_VERSION = 1
TENANT_ID = re.compile(r"[a-z][a-z0-9-]{1,62}")
NAMESPACES = frozenset({"memory", "kb", "tickets", "traces"})


class TenantConfigError(ConfigError):
    pass


@dataclass(frozen=True)
class Tenant:
    tenant_id: str
    key_record: APIKeyRecord
    models: tuple[str, ...]
    adapters: tuple[str, ...]
    policy: TaskPolicy
    ceilings: Mapping[str, int]
    quota: QuotaConfig
    namespaces: Mapping[str, str]
    retention_class: str

    def __post_init__(self) -> None:
        if not TENANT_ID.fullmatch(self.tenant_id):
            raise TenantConfigError("invalid tenant id", pointer="/tenant_id")
        if not self.models or "keystone-itops" not in self.models or len(set(self.models)) != len(self.models):
            raise TenantConfigError("tenant models must uniquely include keystone-itops", pointer="/models")
        if len(set(self.adapters)) != len(self.adapters) or any(
            not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", alias) for alias in self.adapters
        ):
            raise TenantConfigError("invalid adapter aliases", pointer="/adapters")
        if set(self.ceilings) != {"max_tokens", "max_steps", "max_tool_calls"} or any(
            type(value) is not int or not 1 <= value <= 1_000_000 for value in self.ceilings.values()
        ):
            raise TenantConfigError("invalid task ceilings", pointer="/ceilings")
        if set(self.namespaces) != NAMESPACES:
            raise TenantConfigError("tenant namespaces are incomplete", pointer="/namespaces")
        for name, template in self.namespaces.items():
            if not isinstance(template, str) or template.count("{tenant}") != 1:
                raise TenantConfigError("namespace must contain exactly one {tenant} placeholder", pointer=f"/namespaces/{name}")
            derived = self.namespace(name)
            if ".." in derived or "\\" in derived or not re.fullmatch(r"[a-z0-9][a-z0-9_:/.-]{0,240}", derived):
                raise TenantConfigError("namespace resolves to an unsafe name", pointer=f"/namespaces/{name}")
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", self.retention_class):
            raise TenantConfigError("invalid retention class", pointer="/retention_class")

    def namespace(self, kind: str) -> str:
        if kind not in NAMESPACES:
            raise TenantConfigError("unknown namespace kind", pointer="/namespaces")
        return self.namespaces[kind].format(tenant=self.tenant_id)

    def narrow_tools(self, requested: list[str] | tuple[str, ...] | None) -> TaskPolicy:
        if requested is None:
            return self.policy
        if not isinstance(requested, (list, tuple)) or any(not isinstance(item, str) for item in requested):
            raise TenantConfigError("allowed_tools must be a string array", pointer="/allowed_tools")
        unknown = sorted(set(requested) - set(self.policy.tools))
        if unknown:
            raise TenantConfigError("requested tool is outside the tenant policy", pointer="/allowed_tools", code="unknown_tool")
        return narrowed(self.policy, requested)

    def identity(self) -> dict[str, Any]:
        return {
            "tenant_id": self.tenant_id,
            "key_id": self.key_record.key_id,
            "models": list(self.models),
            "adapters": list(self.adapters),
            "policy_sha256": self.policy.sha256(),
            "ceilings": dict(self.ceilings),
            "namespaces": dict(self.namespaces),
            "retention_class": self.retention_class,
        }


class TenantDirectory:
    def __init__(self, tenants: list[Tenant]) -> None:
        if not tenants or len(tenants) > 4096 or len({tenant.tenant_id for tenant in tenants}) != len(tenants):
            raise TenantConfigError("tenant directory must be bounded with unique ids", pointer="/tenants")
        self.tenants = {tenant.tenant_id: tenant for tenant in tenants}
        self.by_key_id = {tenant.key_record.key_id: tenant for tenant in tenants}
        if len(self.by_key_id) != len(tenants):
            raise TenantConfigError("API key ids must be unique", pointer="/tenants")
        self.quotas = QuotaManager({tenant.tenant_id: tenant.quota for tenant in tenants})

    def authenticate(self, raw_key: str) -> Tenant | None:
        match = KEY_PATTERN.fullmatch(raw_key) if isinstance(raw_key, str) else None
        if match is None:
            return None
        tenant = self.by_key_id.get(match.group(1))
        if tenant is None:
            tenant = next(iter(self.tenants.values()))
            verify_api_key(raw_key, tenant.key_record)
            return None
        return tenant if verify_api_key(raw_key, tenant.key_record) else None

    def require(self, tenant_id: str) -> Tenant:
        return self.tenants[tenant_id]


def _reject_inline_secrets(value: Any, pointer: str = "") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            location = f"{pointer}/{key}"
            if key in {"api_key", "raw_key", "token", "password", "secret", "secret_env"}:
                raise TenantConfigError("inline API keys and environment secrets are forbidden", pointer=location)
            _reject_inline_secrets(child, location)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_inline_secrets(child, f"{pointer}/{index}")


def _key_record(value: Mapping[str, Any], index: int, base: Path) -> APIKeyRecord:
    pointer = f"/tenants/{index}"
    inline, reference = "api_key_hash" in value, "api_key_hash_file" in value
    if inline == reference:
        raise TenantConfigError("exactly one salted hash record or hash file is required", pointer=pointer)
    if inline:
        return APIKeyRecord.from_dict(value["api_key_hash"])
    reference_path = Path(value["api_key_hash_file"])
    if not reference_path.is_absolute():
        reference_path = base / reference_path
    try:
        document = strict_json_loads(reference_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, StrictJSONError) as exc:
        raise TenantConfigError("API key hash file cannot be loaded", pointer=f"{pointer}/api_key_hash_file") from exc
    return APIKeyRecord.from_dict(document)


def parse_tenants(text: str, *, ceiling: TaskPolicy, base: str | Path = ".") -> TenantDirectory:
    _reject_inline_secrets_name(text)
    try:
        document = strict_json_loads(text)
    except StrictJSONError as exc:
        raise TenantConfigError("tenants must be strict JSON-subset YAML", pointer="") from exc
    if not isinstance(document, dict) or set(document) != {"schema_version", "tenants"}:
        raise TenantConfigError("tenant document has unknown or missing top-level fields", pointer="")
    if document["schema_version"] != TENANT_SCHEMA_VERSION or not isinstance(document["tenants"], list):
        raise TenantConfigError("unsupported tenant schema", pointer="/schema_version")
    _reject_inline_secrets(document)
    tenants: list[Tenant] = []
    for index, value in enumerate(document["tenants"]):
        pointer = f"/tenants/{index}"
        fields = {
            "tenant_id",
            "models",
            "adapters",
            "policy",
            "ceilings",
            "quota",
            "namespaces",
            "retention_class",
        }
        if not isinstance(value, dict) or not set(value) <= fields | {"api_key_hash", "api_key_hash_file"}:
            raise TenantConfigError("tenant record has unknown fields", pointer=pointer)
        required = fields | ({"api_key_hash"} if "api_key_hash" in value else {"api_key_hash_file"})
        if set(value) != required:
            raise TenantConfigError("tenant record is missing required fields", pointer=pointer)
        try:
            policy = TaskPolicy.from_dict(value["policy"])
            policy_widenings = widenings(policy, ceiling)
            if policy_widenings:
                raise TenantConfigError("tenant policy widens the task ceiling", pointer=f"{pointer}/policy", code="policy_widening")
            quota_value = value["quota"]
            if not isinstance(quota_value, dict) or set(quota_value) != {
                "requests_per_second",
                "burst",
                "concurrency",
                "max_queued_tasks",
            }:
                raise TenantConfigError("invalid quota fields", pointer=f"{pointer}/quota")
            tenant = Tenant(
                tenant_id=value["tenant_id"],
                key_record=_key_record(value, index, Path(base)),
                models=tuple(value["models"]),
                adapters=tuple(value["adapters"]),
                policy=policy,
                ceilings=value["ceilings"],
                quota=QuotaConfig(**quota_value),
                namespaces=value["namespaces"],
                retention_class=value["retention_class"],
            )
        except (TypeError, ValueError) as exc:
            if isinstance(exc, KeystoneError):
                raise
            raise TenantConfigError("tenant record is invalid", pointer=pointer) from exc
        tenants.append(tenant)
    return TenantDirectory(tenants)


def _reject_inline_secrets_name(text: str) -> None:
    if len(text.encode("utf-8")) > 4 * 1024 * 1024:
        raise TenantConfigError("tenant configuration exceeds its byte bound", pointer="")


def load_tenants(path: str | Path, *, ceiling: TaskPolicy) -> TenantDirectory:
    source = Path(path)
    try:
        text = source.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise TenantConfigError("tenant configuration cannot be read", pointer="") from exc
    return parse_tenants(text, ceiling=ceiling, base=source.parent)


__all__ = ["NAMESPACES", "TENANT_SCHEMA_VERSION", "Tenant", "TenantConfigError", "TenantDirectory", "load_tenants", "parse_tenants"]
