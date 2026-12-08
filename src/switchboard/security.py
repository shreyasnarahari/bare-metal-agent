"""Host-owned delegation preflight and fresh least-privilege Steadyhand registries."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass, replace

from bulkhead.backends.base import BackendIdentity
from bulkhead.narrowing import task_widenings
from bulkhead.policy import PolicyConfigError, TaskPolicy
from bulkhead.replay import requires_backend
from bulkhead.taint import Trust
from steadyhand.policy import Effect
from steadyhand.registry import SteadyhandRegistry
from steadyhand.security import SecurityConfig

from .briefs import Brief, BriefError


@dataclass(frozen=True)
class Delegation:
    registry: SteadyhandRegistry
    security: SecurityConfig
    allowed: tuple[str, ...]
    parent_policy_sha256: str
    catalog: str

    def identity(self) -> dict[str, object]:
        return {
            "catalog": self.catalog,
            "allowed": list(self.allowed),
            "parent_policy_sha256": self.parent_policy_sha256,
            "task_policy_sha256": self.security.task_policy.sha256(),
            "registry_schema_sha256": self.registry.schemas_sha256(),
            "registry_policy_sha256": self.registry.policies_sha256(),
            "registry_security_sha256": self.registry.security_spec_sha256(),
            "security_sha256": self.security.sha256(),
        }


def narrow_registry(parent: SteadyhandRegistry, allowed: Sequence[str]) -> SteadyhandRegistry:
    selected = frozenset(allowed)
    if not parent.frozen:
        raise ValueError("the parent registry must be frozen")
    if len(selected) != len(allowed) or selected.difference(parent.names()):
        raise BriefError("unknown_tool", "/tools", "expected unique tools from the parent registry")
    alternatives = set()
    for name in selected:
        policy = parent.policy(name)
        if policy.verify is not None and policy.verify not in selected:
            raise BriefError("missing_verify_closure", "/tools", "selected tool requires an excluded verifier")
        alternatives.update(policy.alternatives)
    # Preserve policy identity. A reserved alternative has no handler in this registry.
    subset = SteadyhandRegistry(reserved_names=alternatives - selected)
    for name in parent.names():
        if name in selected:
            tool = parent.get(name)
            subset.register(tool.handler, parent.policy(name), parent.semantic(name),
                            deepcopy(parent.result_schema(name)), parent.security(name), parent.program(name),
                            parameters=deepcopy(tool.parameters), description=tool.description)
    return subset.freeze()


def preflight(
    brief: Brief,
    registry: SteadyhandRegistry,
    parent: TaskPolicy,
    *,
    candidate: TaskPolicy | None = None,
    backend: BackendIdentity | None = None,
    input_trust: Trust = Trust.UNTRUSTED,
    shared_parent_schema: bool = False,
) -> Delegation:
    data = brief.as_dict()
    allowed = tuple(data["tools"])
    if set(allowed).difference(parent.tools) or set(allowed).difference(registry.names()):
        raise BriefError("unknown_tool", "/tools", "tool is outside the parent's authorized catalog")
    if candidate is not None and set(candidate.tools) != set(allowed):
        raise BriefError("policy_widening", "/tools", "tools")
    base = candidate or parent
    boundaries = data["boundaries"]
    policy_fields = {
        name: tuple(boundaries[name]) if boundaries[name] is not None else getattr(base, name)
        for name in ("fs_read", "fs_write")
    }
    try:
        egress = (replace(base.egress, allow=tuple(boundaries["destinations"]))
                  if boundaries["destinations"] is not None else base.egress)
        policy = replace(base, tools=allowed, egress=egress,
                         ask_tools=tuple(name for name in base.ask_tools if name in allowed),
                         rules=tuple(rule for rule in base.rules if rule.tool in allowed), **policy_fields)
    except (ValueError, PolicyConfigError):
        raise BriefError("unsafe_boundary", "/boundaries", "invalid path or destination ceiling") from None
    # Check the caller's reviewed policy too, so model-supplied bounds can never hide a widening.
    for comparison in ((candidate, parent), (policy, base), (policy, parent)):
        current, ceiling = comparison
        if current is not None and (widenings := task_widenings(current, ceiling)):
            kinds = ", ".join(dict.fromkeys(widening.kind for widening in widenings))
            raise BriefError("policy_widening", "/boundaries", kinds)
    narrowed = narrow_registry(registry, allowed)
    needs_backend = False
    for name in allowed:
        spec = registry.security(name)
        if spec is None:
            raise BriefError("missing_security_spec", "/tools", "selected tool has no reviewed security spec")
        if requires_backend(spec, exec_effect=registry.policy(name).effect is Effect.EXEC):
            if not spec.sandboxed:
                raise BriefError("sandbox_unavailable", "/tools", "selected tool has no reviewed sandbox spec")
            needs_backend = True
    if needs_backend and (backend is None or backend.probe_sha256 is None or backend.tier.rank < policy.required_tier.rank):
        raise BriefError("sandbox_unavailable", "/tools", "selected tools require a proven backend at the policy tier")
    if needs_backend and backend is not None:
        policy = replace(policy, required_tier=backend.tier)
    taint = Trust.UNTRUSTED if (Trust(input_trust) is Trust.UNTRUSTED or data["initial_trust"] == "untrusted") else Trust.TRUSTED
    security = SecurityConfig(policy, available_tiers=(backend.tier,) if backend is not None else (), initial_taint=taint)
    return Delegation(registry if shared_parent_schema else narrowed, security, allowed, parent.sha256(),
                      "shared_parent_schema" if shared_parent_schema else "narrowed_registry")
