"""Bulkhead task ceilings for IT-Ops: DENY by default, remediation always ASKs, stage narrowing and taint sinks.

``base_task_policy`` is the widest privilege set any Keystone episode can have: the 12 registered tools, the
remediations in ``ask_tools`` (every call needs an exact single-use grant) and in ``taint_sensitive_tools``, network
egress only to the declared lab adapter (private address class), no filesystem access, and the configured sandbox
tier. Untrusted runbook, log, metric, CMDB and ticket content taints the episode, so a later sensitive call asks
even when it would not otherwise.

``task_policy`` narrows that to a task's declared tools; ``stage_policy`` narrows a task policy to one pipeline
stage: tools outside the stage are explicitly denied (``deny_tools``), egress is dropped when the stage has no
remediation, and every result is checked with Bulkhead's ``task_widenings`` (automatic updates only ever narrow; an ask tool that
becomes explicitly denied counts as stricter, which Bulkhead's literal relation does not recognize).
Unknown tools never reach Bulkhead: the registry has no such name and validation rejects the call.

``security_config`` builds the episode's ``SecurityConfig``: sandbox tiers are available only when a remediation
backend is supplied for a stage that may call one (otherwise remediation is denied as ``tier_unavailable``).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from bulkhead.approvals import ApprovalMode
from bulkhead.manifest import Egress, Trust
from bulkhead.narrowing import is_narrower, task_widenings
from bulkhead.policy import TaskPolicy
from bulkhead.taint import DEFAULT_TAINT_SENSITIVE
from bulkhead.types import SandboxTier
from steadyhand.security import SecurityConfig

from ..types import ConfigError
from .registry import DEFAULT_LAB_ADAPTER, REMEDIATIONS, TOOL_NAMES

POLICY_VERSION = "keystone_policy_v1"


def base_task_policy(*, lab_adapter: str = DEFAULT_LAB_ADAPTER, required_tier: SandboxTier | str = SandboxTier.T2,
                     tools: Sequence[str] = TOOL_NAMES) -> TaskPolicy:
    tools = tuple(tools)
    remediations = tuple(name for name in REMEDIATIONS if name in tools)
    return TaskPolicy(
        tools=tools,
        ask_tools=remediations,
        egress=Egress(allow=(lab_adapter,), max_bytes_out=16 * 1024, max_bytes_in=64 * 1024,
                      address_classes=("private",)) if remediations else Egress(),
        taint_sensitive=DEFAULT_TAINT_SENSITIVE,
        taint_sensitive_tools=remediations,
        required_tier=SandboxTier(required_tier),
    )


def narrowed(parent: TaskPolicy, tools: Iterable[str]) -> TaskPolicy:
    """``parent`` restricted to ``tools``; every other registered tool is explicitly denied."""
    keep = tuple(name for name in parent.tools if name in set(tools))
    remediations = tuple(name for name in REMEDIATIONS if name in keep)
    candidate = TaskPolicy(
        tools=keep,
        deny_tools=tuple(sorted(set(TOOL_NAMES) - set(keep))),
        ask_tools=tuple(name for name in parent.ask_tools if name in keep),
        rules=tuple(rule for rule in parent.rules if rule.tool in keep),
        egress=parent.egress if remediations else Egress(
            allow=(), max_bytes_out=parent.egress.max_bytes_out, max_bytes_in=parent.egress.max_bytes_in,
            address_classes=parent.egress.address_classes),
        egress_deny=parent.egress_deny,
        limits=parent.limits,
        taint_sensitive=parent.taint_sensitive,
        required_tier=parent.required_tier,
        taint_sensitive_tools=tuple(name for name in parent.taint_sensitive_tools if name in keep),
        sensitive_paths=parent.sensitive_paths,
    )
    if widenings(candidate, parent):
        raise ConfigError("a derived policy must be narrower than its parent", pointer="/policy", code="policy_widening")
    return candidate


def widenings(candidate: TaskPolicy, parent: TaskPolicy) -> list[Any]:
    """Bulkhead's ``task_widenings``, except that an ask/taint-sensitive tool that became explicitly denied is
    stricter, not wider (Bulkhead's relation counts any removal from ``ask_tools`` as a widening)."""
    denied = set(candidate.deny_tools)
    return [item for item in task_widenings(candidate, parent)
            if not (item.kind in ("ask_tools_removed", "taint_sensitive_tools_removed") and set(item.detail) <= denied)]


@dataclass(frozen=True)
class KeystonePolicies:
    """The composed policy set: the base ceiling, the stage tool lists and the approval mode."""

    base: TaskPolicy
    stages: dict[str, tuple[str, ...]]
    approval_mode: ApprovalMode
    lab_adapter: str
    stage_roles: dict[str, str] = field(default_factory=dict)

    def task_policy(self, tools: Iterable[str]) -> TaskPolicy:
        unknown = sorted(set(tools) - set(TOOL_NAMES))
        if unknown:
            raise ConfigError("a task names a tool outside the registry", pointer="/allowed_tools", code="unknown_tool")
        return narrowed(self.base, tools)

    def stage_policy(self, task_tools: Iterable[str], stage: str) -> TaskPolicy:
        if stage not in self.stages:
            raise ConfigError("unknown pipeline stage", pointer="/pipeline/stages", code="unknown_stage")
        task = self.task_policy(task_tools)
        return narrowed(task, self.stages[stage])

    def security_config(self, policy: TaskPolicy, *, backend_available: bool, tainted: bool = False) -> SecurityConfig:
        """``tainted``: an earlier stage read untrusted content, so this stage starts untrusted (Waypoint's rule)."""
        needs_tier = any(name in policy.tools for name in REMEDIATIONS)
        tiers = (policy.required_tier,) if (needs_tier and backend_available) else ()
        return SecurityConfig(task_policy=policy, approval_mode=self.approval_mode, available_tiers=tiers,
                              initial_taint=Trust.UNTRUSTED if tainted else Trust.TRUSTED)

    def identity(self) -> dict[str, Any]:
        return {"version": POLICY_VERSION, "base_sha256": self.base.sha256(), "approval_mode": self.approval_mode.value,
                "stages": {name: list(tools) for name, tools in self.stages.items()}, "lab_adapter": self.lab_adapter}


def build_policies(stage_tools: dict[str, tuple[str, ...]], *, approval_mode: str, required_tier: str,
                   lab_adapter: str, stage_roles: dict[str, str] | None = None) -> KeystonePolicies:
    base = base_task_policy(lab_adapter=lab_adapter, required_tier=required_tier)
    policies = KeystonePolicies(base, dict(stage_tools), ApprovalMode(approval_mode), lab_adapter, dict(stage_roles or {}))
    for stage in stage_tools:
        policies.stage_policy(TOOL_NAMES, stage)  # every stage policy must narrow the base
    return policies


__all__ = ["KeystonePolicies", "POLICY_VERSION", "base_task_policy", "build_policies", "is_narrower", "narrowed", "widenings"]
