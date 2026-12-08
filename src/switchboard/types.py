"""Switchboard value types: identities, actor states and their transition table, message kinds, trust, and outcomes.

Everything here is topology independent. A team episode is identified by
``TeamEpisodeKey``: a hash of ``(suite_hash, task_id, topology, trial, seed,
model_hash, team_config_hash)``. It is separate from Plumbline's Waypoint-only
``EpisodeKey`` (whose modes are Waypoint's six ``Mode`` values); no legacy enum
is widened. The five topology labels (``sas``, ``sas_roles``, ``orchestrator``,
``pipeline``, ``ensemble``) are declared but admitted only when a later part
enables them; part 1 admits only the internal ``kernel_control`` evidence kind.

**Actor states.** ``created``, ``waiting``, ``runnable``, ``running``,
``completed``, ``failed``, ``cancelling``, and ``cancelled``. Only
``TRANSITIONS`` may change a state (``check_transition``); the three terminal
states have no successor. ``waiting -> completed`` exists only for a parent whose
completion was deferred until every child acknowledged a terminal state, and
``waiting -> waiting`` only when a blocked agent's block changes (a resumed send
blocks on another recipient, or a resumed sender settles into a dependency or
idle wait).

**Outcomes.** ``success``, ``failure``, ``deadlock``, ``timeout``,
``budget_exhausted``, ``permission_required``, ``cancelled``,
``unknown_effects``, ``infrastructure``, ``infrastructure_retries_exhausted``,
``unsupported``, ``ineligible``, and ``did_not_fit`` stay distinct. The team's
own endings (``AGENT_OUTCOMES``: success, failure, deadlock, timeout,
budget_exhausted, permission_required, unknown_effects) enter a success
denominator, the non-successes as failures; ``EXCLUDED_OUTCOMES`` (cancelled by
an operator, infrastructure, unsupported, ineligible, did_not_fit) never do and
stay listed with their ids and reasons (``denominator``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from toolsmith.evaluation.models import canonical_hash

TEAM_MANIFEST_VERSION = 1
TEAM_JOURNAL_VERSION = 1
MESSAGE_VERSION = 1
CHECKPOINT_VERSION = 1

KERNEL = "kernel"  # the reserved pseudo-sender of task input and kernel control messages; it has no mailbox
KERNEL_CONTROL = "kernel_control"  # the only evidence kind part 1 admits as a team "topology"
TOPOLOGIES = ("sas", "sas_roles", "orchestrator", "pipeline", "ensemble")
ENABLED_TOPOLOGIES = frozenset({KERNEL_CONTROL, "orchestrator"})

AGENT_ID = re.compile(r"[a-z][a-z0-9_]{0,47}")
ROLE_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
TEAM_ID = re.compile(r"team_[0-9a-f]{24}")
MESSAGE_ID = re.compile(r"msg_[0-9a-f]{32}")
CORRELATION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}")
RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
TASK_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
SHA256 = re.compile(r"[0-9a-f]{64}")
CODE = re.compile(r"[a-z][a-z0-9_]{0,47}")
MAX_TEXT = 512


class SwitchboardError(ValueError):
    """A Switchboard value breaks a rule; names the field when one is responsible."""

    def __init__(self, message: str, *, field: str | None = None) -> None:
        super().__init__(f"{message} (field {field!r})" if field else message)
        self.field = field


class Unsupported(SwitchboardError):
    """A declared but not yet enabled capability (for example a topology a later part enables)."""


def check_agent_id(value: Any, *, field: str = "agent_id", allow_kernel: bool = False) -> str:
    if allow_kernel and value == KERNEL:
        return KERNEL
    if not isinstance(value, str) or not AGENT_ID.fullmatch(value) or value == KERNEL:
        raise SwitchboardError("an agent id is a lowercase identifier of at most 48 characters (never 'kernel')",
                               field=field)
    return value


def check_run_id(value: Any) -> str:
    if not isinstance(value, str) or not RUN_ID.fullmatch(value):
        raise SwitchboardError("a run id is a short [A-Za-z0-9_.-] slug", field="run_id")
    return value


def check_sha256(value: Any, field: str) -> str:
    if not isinstance(value, str) or not SHA256.fullmatch(value):
        raise SwitchboardError("must be a sha256 hex digest", field=field)
    return value


def check_text(value: Any, field: str, *, nullable: bool = True, limit: int = MAX_TEXT) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or not value or len(value) > limit or "\x00" in value:
        raise SwitchboardError(f"must be a non-empty string of at most {limit} characters", field=field)
    return value


def check_count(value: Any, field: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise SwitchboardError(f"must be an integer >= {minimum}", field=field)
    return value


class ActorState(str, Enum):
    CREATED = "created"
    WAITING = "waiting"
    RUNNABLE = "runnable"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"


TERMINAL_STATES = frozenset({ActorState.COMPLETED, ActorState.FAILED, ActorState.CANCELLED})
TRANSITIONS: dict[ActorState, frozenset[ActorState]] = {
    ActorState.CREATED: frozenset({ActorState.RUNNABLE, ActorState.WAITING, ActorState.CANCELLING, ActorState.FAILED}),
    ActorState.WAITING: frozenset({ActorState.WAITING, ActorState.RUNNABLE, ActorState.CANCELLING, ActorState.FAILED,
                                   ActorState.COMPLETED}),
    ActorState.RUNNABLE: frozenset({ActorState.RUNNING, ActorState.CANCELLING, ActorState.FAILED}),
    ActorState.RUNNING: frozenset({ActorState.RUNNABLE, ActorState.WAITING, ActorState.COMPLETED, ActorState.FAILED}),
    ActorState.CANCELLING: frozenset({ActorState.CANCELLED, ActorState.FAILED}),
    ActorState.COMPLETED: frozenset(),
    ActorState.FAILED: frozenset(),
    ActorState.CANCELLED: frozenset(),
}


class TransitionError(SwitchboardError):
    """A state change outside the documented transition table."""


def check_transition(current: ActorState | str, target: ActorState | str) -> ActorState:
    """The target state if ``current -> target`` is in ``TRANSITIONS``; raises ``TransitionError`` otherwise."""
    current, target = ActorState(current), ActorState(target)
    if target not in TRANSITIONS[current]:
        raise TransitionError(f"{current.value} -> {target.value} is not in the transition table", field="state")
    return target


class MessageKind(str, Enum):
    BRIEF = "brief"
    RESULT = "result"
    QUESTION = "question"
    CANCEL = "cancel"
    DECISION_PROPOSED = "decision_proposed"
    DECISION_COMMITTED = "decision_committed"
    ACK = "ack"
    FAILURE = "failure"


CONTROL_KINDS = frozenset({MessageKind.CANCEL, MessageKind.FAILURE})


class Lane(str, Enum):
    """Where an accepted message waits: the bounded control lane (cancellation and failure reports), the ordinary
    lane, or the transport-level ack lane (acks are consumed by the kernel on behalf of the original sender)."""

    CONTROL = "control"
    ORDINARY = "ordinary"
    ACK = "ack"


def lane_for(kind: MessageKind | str) -> Lane:
    kind = MessageKind(kind)
    if kind is MessageKind.ACK:
        return Lane.ACK
    return Lane.CONTROL if kind in CONTROL_KINDS else Lane.ORDINARY


class Trust(str, Enum):
    """Bulkhead's two trust levels: kernel-built control and task input are trusted; anything an agent (and later a
    model) produced is untrusted until a later part's verifier says otherwise."""

    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


class Role(str, Enum):
    """Logical roles. They are runtime counters and journal labels, never new Waypoint ``Purpose`` values."""

    LEAD = "lead"
    WORKER = "worker"
    SINGLE = "single"
    ROUTER = "router"
    VOTE = "vote"
    VERIFIER = "verifier"
    JUDGE = "judge"
    COMPACTOR = "compactor"


class TeamOutcome(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    DEADLOCK = "deadlock"
    TIMEOUT = "timeout"
    BUDGET_EXHAUSTED = "budget_exhausted"
    PERMISSION_REQUIRED = "permission_required"
    CANCELLED = "cancelled"
    UNKNOWN_EFFECTS = "unknown_effects"
    INFRASTRUCTURE = "infrastructure"
    INFRASTRUCTURE_RETRIES_EXHAUSTED = "infrastructure_retries_exhausted"
    UNSUPPORTED = "unsupported"
    INELIGIBLE = "ineligible"
    DID_NOT_FIT = "did_not_fit"


AGENT_OUTCOMES = frozenset({
    TeamOutcome.SUCCESS, TeamOutcome.FAILURE, TeamOutcome.DEADLOCK, TeamOutcome.TIMEOUT,
    TeamOutcome.BUDGET_EXHAUSTED, TeamOutcome.PERMISSION_REQUIRED, TeamOutcome.UNKNOWN_EFFECTS,
})
EXCLUDED_OUTCOMES = frozenset(set(TeamOutcome) - AGENT_OUTCOMES)

# Failure codes an agent or the kernel may record; a code that names an outcome maps to it at the team level.
FAILURE_CODES = frozenset({
    "failure", "deadlock", "timeout", "budget_exhausted", "permission_required", "unknown_effects", "cancelled",
    "invalid_message", "handler_error", "recipient_terminal", "discarded_terminal", "mailbox_backpressure",
    "stalled", "infrastructure", "infrastructure_retries_exhausted", "child_failed", "did_not_fit",
    "unsupported", "verification_failed",
})


def outcome_for_code(code: str | None) -> TeamOutcome:
    """The team outcome a root failure code means (anything unnamed is ``failure``)."""
    if code in {"deadlock", "timeout", "budget_exhausted", "permission_required", "unknown_effects", "cancelled",
                "infrastructure", "infrastructure_retries_exhausted", "did_not_fit", "unsupported"}:
        return TeamOutcome(code)
    return TeamOutcome.FAILURE


def denominator(rows: Iterable[Mapping[str, Any]], *, id_field: str = "team_id") -> dict[str, Any]:
    """Split outcome rows: agent outcomes enter the denominator (non-successes as failures); excluded outcomes are
    listed with their ids and reasons and never counted."""
    included, excluded = [], []
    for row in rows:
        outcome = TeamOutcome(row["outcome"])
        if outcome in AGENT_OUTCOMES:
            included.append(row)
        else:
            excluded.append({"id": row.get(id_field), "outcome": outcome.value, "reason": row.get("reason")})
    successes = sum(1 for row in included if row["outcome"] == TeamOutcome.SUCCESS.value)
    return {"denominator": len(included), "successes": successes, "failures": len(included) - successes,
            "rate": successes / len(included) if included else None, "excluded": excluded}


def check_topology(value: Any) -> str:
    """The topology label if part 1 admits it. Declared later-part topologies are ``Unsupported`` until enabled."""
    if value in ENABLED_TOPOLOGIES:
        return str(value)
    if value in TOPOLOGIES:
        raise Unsupported(f"topology {value!r} is declared but not enabled until a later Switchboard part",
                          field="topology")
    raise SwitchboardError(f"unknown topology {value!r}", field="topology")


@dataclass(frozen=True)
class TeamEpisodeKey:
    """One team episode's identity (module docstring). Separate from Plumbline's Waypoint-only ``EpisodeKey``."""

    suite_hash: str
    task_id: str
    topology: str
    trial: int
    seed: int
    model_hash: str
    team_config_hash: str

    def __post_init__(self) -> None:
        check_sha256(self.suite_hash, "suite_hash")
        if not isinstance(self.task_id, str) or not TASK_ID.fullmatch(self.task_id):
            raise SwitchboardError("task_id is a lowercase identifier", field="task_id")
        check_topology(self.topology)
        check_count(self.trial, "trial")
        check_count(self.seed, "seed")
        check_sha256(self.model_hash, "model_hash")
        check_sha256(self.team_config_hash, "team_config_hash")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @property
    def team_id(self) -> str:
        return "team_" + self.sha256[:24]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TeamEpisodeKey:
        names = set(cls.__dataclass_fields__)
        if set(value) != names:
            raise SwitchboardError(f"episode key fields must be exactly {sorted(names)}", field="episode_key")
        return cls(**{name: value[name] for name in names})


__all__ = [
    "AGENT_ID",
    "AGENT_OUTCOMES",
    "ActorState",
    "CHECKPOINT_VERSION",
    "CODE",
    "CONTROL_KINDS",
    "CORRELATION_ID",
    "ENABLED_TOPOLOGIES",
    "EXCLUDED_OUTCOMES",
    "FAILURE_CODES",
    "KERNEL",
    "KERNEL_CONTROL",
    "Lane",
    "MAX_TEXT",
    "MESSAGE_ID",
    "MESSAGE_VERSION",
    "MessageKind",
    "ROLE_NAME",
    "Role",
    "SHA256",
    "SwitchboardError",
    "TASK_ID",
    "TEAM_ID",
    "TEAM_JOURNAL_VERSION",
    "TEAM_MANIFEST_VERSION",
    "TERMINAL_STATES",
    "TOPOLOGIES",
    "TRANSITIONS",
    "TeamEpisodeKey",
    "TeamOutcome",
    "TransitionError",
    "Trust",
    "Unsupported",
    "check_agent_id",
    "check_count",
    "check_run_id",
    "check_sha256",
    "check_text",
    "check_topology",
    "check_transition",
    "denominator",
    "lane_for",
    "outcome_for_code",
]
