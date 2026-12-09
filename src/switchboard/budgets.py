"""Atomic per-attempt, role and team admission across concurrent workers."""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from .briefs import Brief, BriefError
from .types import Role

LIMIT_FIELDS = {
    "model_calls": "max_calls",
    "tokens": "max_tokens",
    "tool_calls": "max_tool_calls",
    "artifact_bytes": "max_artifact_bytes",
}


class Exhausted(RuntimeError):
    def __init__(self, resource: str) -> None:
        super().__init__(resource)
        self.resource = resource


@dataclass(frozen=True)
class AgentBudget:
    max_calls: int
    max_tokens: int
    wall_s: float
    max_tool_calls: int = 0
    max_artifact_bytes: int = 0

    def __post_init__(self) -> None:
        if type(self.wall_s) not in (int, float) or not math.isfinite(self.wall_s) or self.wall_s <= 0:
            raise ValueError("wall_s must be positive and finite")
        for name in LIMIT_FIELDS.values():
            value = getattr(self, name)
            minimum = 1 if name in ("max_calls", "max_tokens") else 0
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {name}")

    @classmethod
    def from_brief(cls, brief: Brief) -> AgentBudget:
        return cls(**brief.as_dict()["budget"])


@dataclass(frozen=True)
class TeamLimits(AgentBudget):
    max_fan_out: int = 1
    max_queued_messages: int = 64
    max_queued_bytes: int = 64 * 1024

    def __post_init__(self) -> None:
        super().__post_init__()
        for name in ("max_fan_out", "max_queued_messages", "max_queued_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"invalid {name}")


@dataclass
class _Account:
    limits: AgentBudget
    deadline: float
    used: dict[str, int] = field(default_factory=lambda: dict.fromkeys(LIMIT_FIELDS, 0))
    reserved: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def remaining(self, resource: str) -> int:
        return (getattr(self.limits, LIMIT_FIELDS[resource]) - self.used[resource]
                - (self.reserved if resource == "tokens" else 0))


@dataclass(frozen=True)
class BudgetDecision:
    resource: str
    decision: str
    used: int | float
    limit: int | float
    clock: float


class TeamBudget:
    def __init__(self, limits: TeamLimits, *, roles: Mapping[Role | str, AgentBudget] | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.limits = limits
        self.clock = clock
        self.started = clock()
        self._team = _Account(limits, self.started + limits.wall_s)
        self._roles = {Role(role): _Account(cap, self.started + cap.wall_s) for role, cap in (roles or {}).items()}
        self._active = set()
        self._owners = set()
        self._queued: dict[str, int] = {}
        self._queued_bytes = 0
        self._lock = threading.RLock()

    def role_limits(self) -> dict[str, dict[str, Any]]:
        return {role.value: asdict(account.limits) for role, account in sorted(self._roles.items())}

    def _ceilings(self, role: Role) -> tuple[_Account, ...]:
        return (self._team, self._roles[role]) if role in self._roles else (self._team,)

    def _check(self, cap: AgentBudget, role: Role, count: int = 1) -> None:
        if len(self._active) + count > self.limits.max_fan_out:
            raise BriefError("excess_fan_out", "/budget", "team fan-out ceiling reached")
        now = self.clock()
        for account in self._ceilings(role):
            if now > account.deadline or cap.wall_s > account.deadline - now + 1e-9:
                raise BriefError("budget_overflow", "/budget/wall_s", "wall allowance exceeds the remaining ceiling")
            for resource, name in LIMIT_FIELDS.items():
                if getattr(cap, name) > account.remaining(resource):
                    raise BriefError("budget_overflow", "/budget/" + name, "allowance exceeds the remaining ceiling")

    def check(self, cap: AgentBudget, role: Role | str, *, count: int = 1) -> None:
        if type(count) is not int or count < 1:
            raise ValueError("fan-out count must be positive")
        with self._lock:
            self._check(cap, Role(role), count)

    def start(self, owner: str, role: Role | str, cap: AgentBudget) -> Admission:
        with self._lock:
            if owner in self._owners:
                raise ValueError("attempt owner was already admitted")
            role = Role(role)
            self._check(cap, role)
            now = self.clock()
            self._owners.add(owner)
            self._active.add(owner)
            return Admission(self, owner, role, _Account(cap, now + cap.wall_s), now)

    def start_control(self, owner: str, role: Role | str, *, tools_only: bool = False) -> Admission:
        """Use the same team and role ceilings for a lead or verifier turn before delegation."""
        with self._lock:
            if owner in self._owners:
                raise ValueError("model turn owner was already admitted")
            role = Role(role)
            accounts = self._ceilings(role)
            now = self.clock()
            wall = min(item.deadline - now for item in accounts)
            if wall <= 0:
                raise Exhausted("wall_s")
            remaining = {name: min(item.remaining(name) for item in accounts)
                         for name in ("model_calls", "tokens")}
            for name, value in remaining.items():
                if value <= 0 and not tools_only:
                    raise Exhausted(name)
            cap = AgentBudget(max(1, remaining["model_calls"]), max(1, remaining["tokens"]), wall,
                              max_tool_calls=self.limits.max_tool_calls if tools_only else 0)
            self._owners.add(owner)
            return Admission(self, owner, role, _Account(cap, now + wall), now)

    def restore(self, owner: str, role: Role | str, *, charged_tokens: int, usage: Mapping[str, int],
                artifact_bytes: int = 0) -> None:
        """Charge durable work once when adopting a worker run after a restart."""
        with self._lock:
            if owner in self._owners:
                return
            self._owners.add(owner)
            for item in self._ceilings(Role(role)):
                item.used["tokens"] += charged_tokens
                item.used["model_calls"] += usage["model_calls"]
                item.used["tool_calls"] += usage["tool_calls"]
                item.used["artifact_bytes"] += artifact_bytes
                item.prompt_tokens += usage["prompt_tokens"]
                item.completion_tokens += usage["completion_tokens"]

    def recover_artifact(self, role: str, size: int) -> None:
        """Finish an interrupted, already-recorded child output within remaining team caps."""
        with self._lock:
            accounts = self._ceilings(Role(role))
            if any(size > account.remaining("artifact_bytes") for account in accounts):
                raise Exhausted("artifact_bytes")
            for account in accounts:
                account.used["artifact_bytes"] += size

    def enqueue(self, message_id: str, size: int) -> None:
        if type(size) is not int or size < 0:
            raise ValueError("message size must be a nonnegative integer")
        with self._lock:
            if message_id in self._queued:
                if self._queued[message_id] != size:
                    raise ValueError("message size changed")
                return
            if len(self._queued) >= self.limits.max_queued_messages:
                raise Exhausted("queued_messages")
            if self._queued_bytes + size > self.limits.max_queued_bytes:
                raise Exhausted("queued_bytes")
            self._queued[message_id] = size
            self._queued_bytes += size

    def dequeue(self, message_id: str) -> None:
        with self._lock:
            self._queued_bytes -= self._queued.pop(message_id, 0)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                **self._team.used,
                "tokens_reserved": self._team.reserved,
                "prompt_tokens": self._team.prompt_tokens,
                "completion_tokens": self._team.completion_tokens,
                "active": len(self._active),
                "queued_messages": len(self._queued),
                "queued_bytes": self._queued_bytes,
            }


class Admission:
    """One attempt's account. Every admission also updates the enclosing team and role."""

    def __init__(self, team: TeamBudget, owner: str, role: Role, account: _Account, started: float) -> None:
        self.team = team
        self.owner = owner
        self.role = role
        self.started = started
        self._account = account
        self._accounts = (account, *team._ceilings(role))
        self.deadline = min(item.deadline for item in self._accounts)
        self.decisions: list[BudgetDecision] = []
        self.open_models = 0
        self.closed = False

    def _record(self, resource: str, allow: bool, used: int | float, limit: int | float, now: float) -> None:
        self.decisions.append(BudgetDecision(resource, "allow" if allow else "deny", used, max(0, limit), now))
        if not allow:
            raise Exhausted(resource)

    def boundary(self) -> float:
        with self.team._lock:
            if self.closed:
                raise RuntimeError("attempt has already closed")
            now = self.team.clock()
            if now >= self.deadline:
                self._record("wall_s", False, now, self.deadline, now)
            return now

    def model(self, prompt: int, requested: int) -> ModelReservation:
        """Reserve before acquiring a slot, then reconcile with the generator's usage."""
        if type(prompt) is not int or type(requested) is not int or prompt < 0 or requested < 1:
            raise ValueError("invalid token request")
        with self.team._lock:
            now = self.boundary()
            remaining_calls = min(item.remaining("model_calls") for item in self._accounts)
            self._record("model_calls", remaining_calls > 0, 1, remaining_calls, now)
            remaining = min(item.remaining("tokens") for item in self._accounts)
            cap = min(requested, remaining - prompt)
            self._record("tokens", cap > 0, prompt + max(1, cap), remaining, now)
            self.open_models += 1
            for item in self._accounts:
                item.used["model_calls"] += 1
                item.reserved += prompt + cap
            return ModelReservation(self, prompt, cap)

    def charge(self, resource: str, amount: int = 1) -> None:
        if resource not in ("tool_calls", "artifact_bytes") or type(amount) is not int or amount < 0:
            raise ValueError("invalid resource charge")
        with self.team._lock:
            now = self.boundary()
            remaining = min(item.remaining(resource) for item in self._accounts)
            self._record(resource, amount <= remaining, amount, remaining, now)
            for item in self._accounts:
                item.used[resource] += amount

    def usage(self) -> dict[str, Any]:
        with self.team._lock:
            item = self._account
            return {
                "prompt_tokens": item.prompt_tokens,
                "completion_tokens": item.completion_tokens,
                "model_calls": item.used["model_calls"],
                "tool_calls": item.used["tool_calls"],
                "wall_s": max(0, self.team.clock() - self.started),
            }

    def close(self) -> None:
        with self.team._lock:
            if self.closed:
                return
            if self.open_models:
                raise RuntimeError("cannot close an attempt with an unsettled generation")
            self.closed = True
            self.team._active.discard(self.owner)


@dataclass
class ModelReservation:
    admission: Admission
    prompt: int
    cap: int
    settled: bool = False

    def settle(self, usage: tuple[int, int] | None, *, dispatched: bool = True) -> None:
        """Unknown usage consumes its reservation. No dispatch returns the full reservation."""
        if usage is not None and any(type(value) is not int or value < 0 for value in usage):
            raise ValueError("invalid model usage")
        with self.admission.team._lock:
            if self.settled:
                raise RuntimeError("model reservation was already settled")
            self.settled = True
            self.admission.open_models -= 1
            for item in self.admission._accounts:
                total = self.prompt + self.cap
                item.reserved -= total
                if not dispatched:
                    item.used["model_calls"] -= 1
                elif usage is None:
                    item.used["tokens"] += total
                else:
                    item.used["tokens"] += sum(usage)
                    item.prompt_tokens += usage[0]
                    item.completion_tokens += usage[1]
            if usage is not None and (usage[0] > self.prompt or usage[1] >= self.cap):
                self.admission._record("tokens", False, sum(usage), self.prompt + self.cap,
                                       self.admission.team.clock())
