"""Parent-owned retry decisions and cancellation shared with Steadyhand safe boundaries."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .briefs import Brief, Result, ResultStatus
from .recovery import Effects
from .types import CODE, check_agent_id


class Action(str, Enum):
    RETRY = "retry"
    REASSIGN = "reassign"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class SupervisionPolicy:
    transient_codes: tuple[str, ...] = ()
    max_retries: int = 1
    max_infrastructure_retries: int = 1
    cancel_grace_s: float = 2.0

    def __post_init__(self) -> None:
        codes = tuple(sorted(set(self.transient_codes)))
        if any(not CODE.fullmatch(code) for code in codes):
            raise ValueError("invalid transient error code")
        object.__setattr__(self, "transient_codes", codes)
        for limit in (self.max_retries, self.max_infrastructure_retries):
            if type(limit) is not int or not 0 <= limit <= 16:
                raise ValueError("retry limits must be small nonnegative integers")
        if not math.isfinite(self.cancel_grace_s) or not 0 < self.cancel_grace_s <= 60:
            raise ValueError("cancel_grace_s must be in (0, 60]")

    @property
    def sha256(self) -> str:
        return canonical_hash(asdict(self))

    def decide(
        self,
        result: Result,
        *,
        effects: Effects,
        idempotent: bool = False,
        retries: int = 0,
        infrastructure_retries: int = 0,
        reassign: bool = False,
    ) -> RetryDecision:
        if min(retries, infrastructure_retries) < 0:
            raise ValueError("retry counters must be nonnegative")
        data = result.as_dict()
        status = ResultStatus(data["status"])
        code = data["error_code"]
        safe = Effects(effects) is Effects.NONE
        if code in _NEVER_RETRY:
            return RetryDecision(Action.ESCALATE, code)
        if status is ResultStatus.INFRASTRUCTURE and safe:
            if infrastructure_retries >= self.max_infrastructure_retries:
                return RetryDecision(Action.ESCALATE, "infrastructure_retries_exhausted")
            return RetryDecision(Action.REASSIGN if reassign else Action.RETRY, "infrastructure")
        if (status is ResultStatus.FAILED and safe and idempotent and code in self.transient_codes
                and retries < self.max_retries):
            return RetryDecision(Action.REASSIGN if reassign else Action.RETRY, "declared_transient")
        return RetryDecision(Action.ESCALATE, status.value)


_NEVER_RETRY = frozenset({
    "permission_required", "permission_denied", "unknown_effects", "sandbox_violation",
    "invalid_output", "invalid_envelope", "static_verification_failed", "timeout", "cancelled",
    "budget_exhausted", "context_budget_exhausted",
})


@dataclass(frozen=True)
class RetryDecision:
    action: Action
    reason: str


def check_refinement(prior: Brief, refined: Brief, *, same_privilege: bool) -> None:
    old, new = prior.as_dict(), refined.as_dict()
    if not same_privilege or any(old[key] != new[key] for key in
                                 ("brief_id", "parent", "role", "tools", "boundaries", "initial_trust")):
        raise ValueError("refinement must preserve the original Brief's privilege")
    if old["required_context_tokens"] > new["required_context_tokens"]:
        raise ValueError("refinement cannot lower the task's required context")
    if prior.sha256 == refined.sha256:
        raise ValueError("transient retry requires a refined Brief")


class AttemptCancelled(RuntimeError):
    pass


class CancellationTree:
    """Cancellation is sticky for a subtree, including children registered after the signal."""

    def __init__(self) -> None:
        self._parents: dict[str, str | None] = {}
        self._events: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def register(self, agent: str, parent: str | None = None) -> threading.Event:
        check_agent_id(agent)
        with self._lock:
            if agent in self._events or (parent is not None and parent not in self._events):
                raise ValueError("register each agent once, after its parent")
            event = threading.Event()
            if parent is not None and self._events[parent].is_set():
                event.set()
            self._parents[agent] = parent
            self._events[agent] = event
            return event

    def cancel(self, agent: str) -> tuple[str, ...]:
        with self._lock:
            self._events[agent].set()
            cancelled = {agent}
            for child, parent in self._parents.items():
                if parent in cancelled:
                    cancelled.add(child)
                    self._events[child].set()
            return tuple(sorted(cancelled))


def boundary(cancel: threading.Event, clock_check: Callable[[], float]) -> float:
    if cancel.is_set():
        raise AttemptCancelled
    return clock_check()
