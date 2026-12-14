"""The server side of the memory tools: configuration, provenance and trust, operations, and boundary retrieval.

``steadyhand.tools_memory`` defines the model-facing tools; their handlers
call the per-call resource built here (``MemoryCall``), which the context
session hands over through the hidden ``execution_context`` parameter only
after Bulkhead allowed the call.

**What the server decides, not the model.** The namespace, store, ranking,
and embedding identity come from ``MemoryToolConfig`` (part of the context
configuration, so part of the manifest identity). A write's trust is the
episode's taint before the call (``untrusted`` without Bulkhead, which tracks
no taint), its storage time is the session clock, and its refs must name
evidence in this episode's journal (the task request, a tool result, or a
shaped observation, before the call) or an episode the configuration lists
as authorized lineage. An untrusted write may not replace a trusted memory
unless the configuration allows it. A search's ``as_of`` defaults to the
session's time and may only look back.

**Order of a write.** Validate refs and trust, prepare the write (canonical
form, derived ids, and the embedding, with no store lock or transaction held),
then commit it in one short transaction that checks the predecessor and the
derived id first. A write whose deadline passed while it was embedding is
abandoned before the commit, so a timed-out call never commits later.

**Recording.** Every attempt that reaches the backend records one
``memory_operation`` event (outcome ``ok``, ``rejected``, or ``error``) that
the loop journals right after the attempt. Replay serves the recorded outcome
(``tidemark.memory_replay.RecordedMemoryBackend``) after checking the
tool-level request hash, and never opens a writable store.

**Redaction (Telltale part 3, default off).** A session built with a
``redactor`` (the guard gateway's PII ``MemoryRedactor``) redacts a write's
value before the store prepares it; ``MemoryToolConfig.redactor`` then holds
the redactor's identity (serialized only when set, so every existing
configuration hash is unchanged) and the two must agree. The decision is a
``guard_decision`` event queued before the write's ``memory_operation``. The
journaled tool call keeps the raw arguments (the replay source) and the tool
request hash is computed from them; only the stored value is redacted. A
redaction that cannot complete fails the write closed (nothing is stored).
Replay re-derives the decision from recorded verdicts and serves the recorded
write as before.

**Boundary retrieval.** With a ``RetrievalPlan``, the session retrieves once,
at session start, and pins the canonical result block in segment 1. The
render carries a ``memory_retrieval`` event, journaled before its
``context_render``; an untrusted block taints the episode before any tool is
authorized. Replay uses the recorded block, never a new query. Retrieval at a
compaction epoch is not done: PrefixLint's epoch floor is the end of the
pinned segment, so the pinned block may change only at session start.

**Refs the model can cite.** With memory tools, every tool observation
carries ``source_ref`` (``#<seq>``, the journal seq of its raw result in this
episode) and the pinned block names the task request's ref (``#0``). The model
copies them; the server expands each to ``<episode_id>:<seq>`` before checking
and storing it. Because the model-facing form names no episode, an approved
retry that repeats the parent's call repeats its exact arguments, so the
parent's single-use grant matches. Another episode's events can be cited only
in full form and only when the configuration lists that episode.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, Any

from steadyhand.context import CallEnvironment, ObservationSource, ShapedObservation
from steadyhand.journal import ReplayMismatch
from steadyhand.store import ArgumentRejected

from .memory_retrieval import MemoryRetriever, result_block, result_block_sha256
from .memory_store import MemoryStore
from .memory_types import (
    MemoryConflict,
    MemoryConfigMismatch,
    MemoryForgottenError,
    MemoryNotFound,
    MemoryRequestError,
    MemorySearch,
    MemoryStoreError,
    MemoryWrite,
    RankingConfig,
    TimeRange,
    canonical_sha256,
    canonical_time,
    utc_now,
)
from .source_check import event_ref, parse_ref

LOCAL_REF_PREFIX = "#"


def local_ref(seq: int) -> str:
    """The model-facing ref of this episode's journal record ``seq``."""
    return f"{LOCAL_REF_PREFIX}{seq}"


def expand_ref(ref: Any, episode_id: str) -> tuple[str, int] | None:
    """``#<seq>`` (this episode) or ``<episode_id>:<seq>`` as ``(episode_id, seq)``; None when malformed."""
    if isinstance(ref, str) and ref.startswith(LOCAL_REF_PREFIX):
        digits = ref[len(LOCAL_REF_PREFIX):]
        if digits.isdigit() and (digits == "0" or not digits.startswith("0")) and len(digits) <= 10:
            return episode_id, int(digits)
        return None
    return parse_ref(ref)


def expand_refs(refs: Sequence[Any], episode_id: str) -> list[str]:
    """Expanded refs for the journal (malformed ones are dropped: the call is rejected for them anyway)."""
    out = []
    for ref in refs:
        parsed = expand_ref(ref, episode_id)
        if parsed is not None:
            out.append(event_ref(*parsed))
    return out

if TYPE_CHECKING:
    from .memory_replay import RecordedMemoryBackend

MEMORY_TOOLS_VERSION = 1
# Journal events a memory may cite: the task request, a tool result, or the shaped form of one.
MEMORY_EVIDENCE_EVENTS = frozenset({"episode_started", "tool_result", "observation_shaped"})
OPERATIONS = {"memory_write": ("write", "supersede"), "memory_search": ("search",), "memory_forget": ("forget",)}
MAX_GOT_CHARS = 120
PINNED_ITEM_CHARS = 900


class MemoryOperationFailed(RuntimeError):
    """The memory backend failed for a reason the model cannot fix (unavailable, busy, integrity)."""


@dataclass(frozen=True)
class RetrievalPlan:
    """A trusted, task-supplied retrieval made once at session start; never chosen by the model."""

    query: str
    k: int = 5
    as_of: str | None = None
    max_value_chars: int = 600
    max_total_chars: int = 3000

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not self.query.strip() or len(self.query) > 1000:
            raise ValueError("a retrieval query must be a non-empty string of at most 1000 characters")
        if isinstance(self.k, bool) or not isinstance(self.k, int) or not 1 <= self.k <= 20:
            raise ValueError("retrieval k must be an integer from 1 to 20")
        if self.as_of is not None and canonical_time(self.as_of, "/as_of") != self.as_of:
            raise ValueError("retrieval as_of must be a canonical UTC time")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MemoryToolConfig:
    """What a memory-enabled session pins (``ContextConfig.memory``): an identity field of the manifest.

    ``initial_revision``/``initial_state_sha256`` are the store's state when the episode starts (a
    fresh run refuses a store in any other state; an approved retry needs a copy at the parent's
    starting state). ``authorized_episodes`` are other episodes whose refs may be cited (trusted
    lineage, for example earlier sessions of the same user).
    """

    namespace: str
    store_config_sha256: str
    embedding_sha256: str | None
    initial_revision: int
    initial_state_sha256: str
    ranking: Mapping[str, Any] = field(default_factory=lambda: RankingConfig().as_dict())
    default_k: int = 5
    max_k: int = 10
    authorized_episodes: tuple[str, ...] = ()
    allow_trust_downgrade: bool = False
    as_of: str | None = None
    expose_refs: bool = True
    retrieval: Mapping[str, Any] | None = None
    version: int = MEMORY_TOOLS_VERSION
    redactor: Mapping[str, Any] | None = None  # Telltale part 3: the pre-commit redactor's identity (absent: none)

    def __post_init__(self) -> None:
        if not 1 <= self.default_k <= self.max_k <= 20:
            raise ValueError("memory tools need 1 <= default_k <= max_k <= 20")
        object.__setattr__(self, "authorized_episodes", tuple(sorted(set(self.authorized_episodes))))
        object.__setattr__(self, "ranking", RankingConfig(**_ranking_kwargs(self.ranking)).as_dict())
        if self.as_of is not None and canonical_time(self.as_of, "/as_of") != self.as_of:
            raise ValueError("as_of must be a canonical UTC time")
        if self.retrieval is not None:
            object.__setattr__(self, "retrieval", RetrievalPlan(**dict(self.retrieval)).as_dict())
        if self.redactor is not None:
            object.__setattr__(self, "redactor", dict(self.redactor))

    @classmethod
    def for_store(cls, store: MemoryStore, *, ranking: RankingConfig | None = None, retrieval: RetrievalPlan | None = None,
                  **options: Any) -> MemoryToolConfig:
        """A configuration bound to ``store`` as it is now (its namespace, configuration, and state)."""
        state = store.state()
        return cls(
            namespace=store.namespace, store_config_sha256=store.config.sha256(),
            embedding_sha256=store.config.embedding.sha256() if store.config.embedding else None,
            initial_revision=state["revision"], initial_state_sha256=state["state_sha256"],
            ranking=(ranking or RankingConfig()).as_dict(), retrieval=retrieval.as_dict() if retrieval else None,
            **options,
        )

    @property
    def ranking_config(self) -> RankingConfig:
        return RankingConfig(**_ranking_kwargs(self.ranking))

    @property
    def retrieval_plan(self) -> RetrievalPlan | None:
        return RetrievalPlan(**dict(self.retrieval)) if self.retrieval is not None else None

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["authorized_episodes"] = list(self.authorized_episodes)
        value["ranking"] = dict(self.ranking)
        value["retrieval"] = dict(self.retrieval) if self.retrieval is not None else None
        if self.redactor is None:  # absent by default, so legacy configuration hashes never change
            value.pop("redactor")
        else:
            value["redactor"] = dict(self.redactor)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MemoryToolConfig:
        data = dict(value)
        data["authorized_episodes"] = tuple(data.get("authorized_episodes", ()))
        return cls(**data)

    def sha256(self) -> str:
        return canonical_sha256(self.as_dict())


def _ranking_kwargs(value: Mapping[str, Any]) -> dict[str, Any]:
    data = dict(value)
    data["bm25_weights"] = tuple(data.get("bm25_weights", (2.0, 1.0)))
    data["allow_degraded"] = tuple(data.get("allow_degraded", ()))
    return data


# Views of results: exactly what the model sees (receipts carry ids and revisions, never text).


def write_view(receipt: Mapping[str, Any], replayed: bool) -> dict[str, Any]:
    return {"memory_id": receipt["memory_id"], "family_id": receipt["family_id"], "revision": receipt["revision"],
            "status": receipt["status"], "supersedes": receipt["supersedes"], "store_revision": receipt["store_revision"],
            "trust": receipt["trust"], "replayed": bool(replayed)}


def forget_view(receipt: Mapping[str, Any], replayed: bool) -> dict[str, Any]:
    return {"memory_id": receipt["memory_id"], "status": receipt["status"], "forgotten_ids": list(receipt["forgotten_ids"]),
            "reason_code": receipt["reason_code"], "store_revision": receipt["store_revision"], "replayed": bool(replayed)}


def hit_view(hit: Any) -> dict[str, Any]:
    return {"memory_id": hit.memory_id, "key": hit.key, "key_variants": list(hit.key_variants), "value": hit.value,
            "created_at": hit.created_at, "valid_from": hit.valid_from, "valid_to": hit.valid_to,
            "source_refs": list(hit.source_refs), "trust": hit.trust, "revision": hit.revision,
            "scores": {"lexical_rank": hit.lexical_rank, "vector_rank": hit.vector_rank,
                       "fused_score": round(hit.fused_score, 9)}}


def tool_request_sha256(tool: str, namespace: str, arguments: Mapping[str, Any], *, trust: str | None = None,
                        server_as_of: str | None = None) -> str:
    """The tool-level request: the call's arguments plus everything the server added to them."""
    return canonical_sha256({"v": MEMORY_TOOLS_VERSION, "tool": tool, "namespace": namespace,
                             "arguments": {key: arguments.get(key) for key in sorted(arguments)}, "trust": trust,
                             "server_as_of": server_as_of})


def _small(value: Any) -> Any:
    """A rejected value as the observation repeats it: short strings and numbers only."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_GOT_CHARS else value[:MAX_GOT_CHARS] + "..."
    return None


CONFLICT_FIELDS = {
    "active_key_exists": "/supersedes", "predecessor_not_active": "/supersedes", "cross_family_supersede": "/supersedes",
    "trust_mismatch": "/source_refs", "forgotten": "/key", "already_forgotten": "/memory_id",
}


def _conflict_problem(error: MemoryConflict) -> str:
    detail = error.detail
    if error.reason == "active_key_exists":
        return f"an active memory already holds this key ({detail.get('memory_id')}); pass it as supersedes to replace it"
    if error.reason == "predecessor_not_active":
        successor = detail.get("superseded_by")
        return f"that memory is no longer active{f'; its replacement is {successor}' if successor else ''}"
    if error.reason == "cross_family_supersede":
        return "a replacement must keep the key of the memory it replaces"
    if error.reason == "trust_mismatch":
        return "this fact was already stored from evidence with a different trust label"
    if error.reason == "forgotten":
        return "this exact fact was forgotten and cannot be stored again"
    return "that memory was already forgotten for another reason"


class Rejection(Exception):
    """A rejected or failed attempt: the error recorded in ``memory_operation`` and the exception the
    handler raises (the executor turns it into the observation the model sees)."""

    def __init__(self, error: dict[str, Any], exception: BaseException) -> None:
        super().__init__(error.get("problem"))
        self.error = error
        self.exception = exception


def rejection_from(exc: BaseException) -> Rejection:
    """Map a memory failure to a recordable error and a reproducible exception."""
    if isinstance(exc, Rejection):
        return exc
    if isinstance(exc, MemoryNotFound):
        error = {"type": "not_found", "field": exc.field, "entity_id": exc.entity_id,
                 "problem": f"memory {exc.entity_id} was not found in this namespace"}
        return Rejection(error, exception_from(error))
    if isinstance(exc, MemoryConflict) and exc.reason in CONFLICT_FIELDS:
        error = {"type": "invalid_arguments", "field": CONFLICT_FIELDS[exc.reason], "problem": _conflict_problem(exc),
                 "got": None, "reason": exc.reason}
        return Rejection(error, exception_from(error))
    if isinstance(exc, ArgumentRejected):
        error = {"type": "invalid_arguments", "field": exc.field, "problem": str(exc.problem)[:300], "got": _small(exc.got)}
        return Rejection(error, exception_from(error))
    problem = f"{getattr(exc, 'code', type(exc).__name__)}: {exc}"[:300]
    error = {"type": "error", "problem": problem}
    return Rejection(error, exception_from(error))


def exception_from(error: Mapping[str, Any]) -> BaseException:
    """The exception a recorded error reproduces (live and replay raise the same one)."""
    if error["type"] == "not_found":
        missing = MemoryNotFound(error["entity_id"])
        missing.field = error["field"]
        return missing
    if error["type"] == "invalid_arguments":
        return ArgumentRejected(error["field"], error["problem"], error.get("got"))
    return MemoryOperationFailed(error["problem"])


def reject(field_name: str, problem: str, got: Any = None) -> Rejection:
    error = {"type": "invalid_arguments", "field": field_name, "problem": problem[:300], "got": _small(got)}
    return Rejection(error, exception_from(error))


@dataclass
class _Attempt:
    """What one attempt knows: the call's environment, who made it, and where its events go."""

    env: CallEnvironment
    via: str
    events: list[tuple[str, dict[str, Any]]]


class MemoryCall:
    """One call's memory resource (built per call by the session; nothing in it comes from the model)."""

    def __init__(self, session: MemorySession, env: CallEnvironment, *, via: str = "model",
                 events: list[tuple[str, dict[str, Any]]] | None = None, deadline: float | None = None) -> None:
        self.session = session
        self.env = env
        self.via = via
        self.events = events if events is not None else []
        self.deadline = deadline
        self._lock = threading.Lock()

    def for_attempt(self, via: str) -> MemoryCall:
        """The same call as made by ``via`` (``model`` or a recovery ``policy`` attempt); events are shared."""
        return MemoryCall(self.session, self.env, via=via, events=self.events, deadline=self.deadline)

    def drain_events(self) -> list[tuple[str, dict[str, Any]]]:
        with self._lock:
            drained, self.events[:] = list(self.events), []
        return drained

    def _record(self, fields: dict[str, Any]) -> None:
        with self._lock:
            self.events.append(("memory_operation", fields))

    # The three operations: one backend (recorded or live) answers each attempt.

    def write(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        operation = "supersede" if arguments.get("supersedes") else "write"
        trust = self.session.trust(self.env)
        request = tool_request_sha256("memory_write", self.session.config.namespace, arguments, trust=trust)
        return self._perform("memory_write", operation, arguments, request, trust=trust)

    def forget(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        request = tool_request_sha256("memory_forget", self.session.config.namespace, arguments)
        return self._perform("memory_forget", "forget", arguments, request)

    def search(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        recorded = self.session.recorded_backend_for(self.env)
        server_as_of = recorded.server_as_of(self.env.tool_call_id) if recorded is not None else self.session.server_as_of()
        request = tool_request_sha256("memory_search", self.session.config.namespace, arguments, server_as_of=server_as_of)
        return self._perform("memory_search", "search", arguments, request, server_as_of=server_as_of)

    def _perform(self, tool: str, operation: str, arguments: Mapping[str, Any], request: str, *,
                 trust: str | None = None, server_as_of: str | None = None) -> dict[str, Any]:
        recorded = self.session.recorded_backend_for(self.env)
        base = self._base(operation, request, arguments, trust)
        refused = False
        if tool == "memory_write" and self.session.redactor is not None:
            # Redacted before prepare/commit; the decision is journaled before the write's memory_operation.
            value, event = self.session.redactor.redact(self.env, str(arguments.get("value", "")))
            with self._lock:
                self.events.append(("guard_decision", event))
            refused = value is None
            arguments = arguments if refused else {**arguments, "value": value}
        if recorded is not None:
            served = recorded.serve(self.env, base)
            if served is not None:
                fields, value, exception = served
                self._record(fields)
                if exception is not None:
                    raise exception
                return value
        store = self.session.live_store()
        try:
            if refused:
                raise MemoryOperationFailed("redaction_failed: the memory text could not be redacted; nothing was stored")
            if operation == "search":
                value, extra = self.session.live_search(self.env, arguments, server_as_of)
            elif operation == "forget":
                value, extra = self.session.live_forget(self.env, arguments, self.deadline)
            else:
                value, extra = self.session.live_write(self.env, arguments, trust, self.deadline)
        except Exception as exc:  # recorded, then raised as the observation the model should see
            rejection = rejection_from(exc)
            error = dict(rejection.error)
            if operation == "search":
                error["server_as_of"] = server_as_of  # so replay can rebuild the request hash
            revision = _safe_revision(store)
            self._record({**base, "outcome": "error" if error["type"] == "error" else "rejected",
                          "error": error, "revision_before": revision, "revision_after": revision})
            raise rejection.exception from None
        self._record({**base, **extra, "outcome": "ok", "error": None, "result_sha256": canonical_sha256(value)})
        return value

    def _base(self, operation: str, request: str, arguments: Mapping[str, Any], trust: str | None) -> dict[str, Any]:
        config = self.session.config
        refs = expand_refs(arguments.get("source_refs") or [], self.env.episode_id)
        return {
            "tool_call_id": self.env.tool_call_id, "via": self.via, "operation": operation, "outcome": "ok",
            "error": None, "request_sha256": request, "namespace": config.namespace, "memory_id": None,
            "family_id": None, "revision_before": None, "revision_after": None,
            "source_refs": refs[:16] if operation != "search" else [],
            "content_trust": trust, "supersedes": arguments.get("supersedes") if operation == "supersede" else None,
            "result_sha256": None, "store_config_sha256": config.store_config_sha256,
            "embedding_identity": config.embedding_sha256, "mutation_sequence": None,
            "approval_grant_id": self.env.grant_id, "created_at": None, "receipt": None,
        }


def _safe_revision(store: MemoryStore | None) -> int | None:
    try:
        return store.revision if store is not None else None
    except Exception:
        return None


class MemorySession:
    """One episode's memory backends: the live store (a fresh run, or a resume's continuation) and the
    recorded effects (replay, or a resume's recorded prefix). Never shared between episodes."""

    def __init__(self, config: MemoryToolConfig, store: MemoryStore | None = None, *, embedder: Any = None,
                 clock: Callable[[], str] = utc_now, monotonic: Callable[[], float] = time.monotonic,
                 timeout_s: float = 60.0, deadline_margin_s: float = 2.0, redactor: Any = None) -> None:
        if (redactor is None) != (config.redactor is None) or (
                redactor is not None and dict(redactor.identity()) != dict(config.redactor or {})):
            raise MemoryConfigMismatch("the memory redactor does not match MemoryToolConfig.redactor")
        self.redactor = redactor
        if store is not None:
            if store.namespace != config.namespace or store.config.sha256() != config.store_config_sha256:
                raise MemoryConfigMismatch("the memory store does not match the memory tool configuration")
        self.config = config
        self.store = store
        self.retriever = MemoryRetriever(store, embedder) if store is not None else None
        self.clock = clock
        self.monotonic = monotonic
        self.timeout_s = timeout_s
        self.deadline_margin_s = deadline_margin_s
        self.recorded: RecordedMemoryBackend | None = None
        self.replay_only = False
        self.started = False
        self.episode_id: str | None = None

    # Lifecycle

    def load_recorded(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Replay (a finished journal: recorded effects only) or resume (recorded prefix, then live)."""
        from .memory_replay import RecordedMemoryBackend, reconcile_store

        finished = bool(records) and records[-1].get("event") == "episode_finished"
        self.recorded = RecordedMemoryBackend(records, self.config)
        self.replay_only = finished
        if not finished and self.store is not None:
            reconcile_store(self.store, records, self.config)
        self.started = True  # the recorded prefix began from the recorded state

    def start(self) -> None:
        """A fresh run: the store must be in the state the configuration names (checked once)."""
        if self.started:
            return
        self.started = True
        if self.store is None:
            raise MemoryConfigMismatch("a memory-enabled episode needs its store (or a recorded journal to replay)")
        state = self.store.state()
        if (state["revision"], state["state_sha256"]) != (self.config.initial_revision, self.config.initial_state_sha256):
            raise MemoryConfigMismatch(
                f"the memory store is at revision {state['revision']}, not the configured starting state "
                f"{self.config.initial_revision}; restore the run-owned store first",
                detail={"revision": state["revision"], "state_sha256": state["state_sha256"]})

    def call(self, env: CallEnvironment) -> MemoryCall:
        self.start()
        return MemoryCall(self, env, deadline=self.monotonic() + self.timeout_s - self.deadline_margin_s)

    # Backend selection

    def recorded_backend_for(self, env: CallEnvironment) -> RecordedMemoryBackend | None:
        if self.recorded is not None and (self.recorded.pending(env.tool_call_id) or self.replay_only):
            return self.recorded
        return None

    def live_store(self) -> MemoryStore:
        if self.store is None:
            raise MemoryOperationFailed("memory_unavailable: this session has no live memory store")
        return self.store

    # Server-derived facts

    def trust(self, env: CallEnvironment) -> str:
        """The stored trust: the episode's taint before the call; untrusted when no taint is tracked."""
        return env.taint if env.taint in ("trusted", "untrusted") else "untrusted"

    def server_as_of(self) -> str:
        return self.config.as_of or self.clock()

    def check_refs(self, env: CallEnvironment, refs: Sequence[Any]) -> tuple[str, ...]:
        """Refs must name evidence before this call in this episode, or an authorized lineage episode.
        Returns them expanded to ``<episode_id>:<seq>``."""
        limit = env.authorization_seq if env.authorization_seq is not None else len(env.journal)
        expanded = []
        for index, ref in enumerate(refs):
            parsed = expand_ref(ref, env.episode_id)
            if parsed is None:
                raise reject(f"/source_refs/{index}", "must be a source_ref such as #12, copied exactly", ref)
            episode, seq = parsed
            if episode == env.episode_id:
                if seq >= limit:
                    raise reject(f"/source_refs/{index}", "names a journal event that is not before this call", ref)
                record = env.journal[seq]
                if record.get("event") not in MEMORY_EVIDENCE_EVENTS:
                    raise reject(f"/source_refs/{index}",
                                 "names a record that is not evidence; cite the task request or a tool result", ref)
            elif episode not in self.config.authorized_episodes:
                raise reject(f"/source_refs/{index}", "cites an episode this session may not use", ref)
            expanded.append(event_ref(episode, seq))
        if len(set(expanded)) != len(expanded):
            raise reject("/source_refs", "must not name the same event twice", None)
        return tuple(expanded)

    # Live operations (each returns the model-facing value and the event fields beyond the base)

    def live_write(self, env: CallEnvironment, arguments: Mapping[str, Any], trust: str | None,
                   deadline: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
        store = self.live_store()
        refs = self.check_refs(env, arguments.get("source_refs") or ())
        supersedes = arguments.get("supersedes")
        if supersedes is not None:
            try:
                predecessor = store.get(supersedes)
            except MemoryNotFound as exc:
                exc.field = "/supersedes"
                raise
            if predecessor.trust == "trusted" and trust == "untrusted" and not self.config.allow_trust_downgrade:
                raise reject("/supersedes", "an untrusted episode may not replace a trusted memory", supersedes)
        write = MemoryWrite(
            key=arguments["key"], value=arguments["value"], source_refs=refs, trust=trust or "untrusted",
            aliases=tuple(arguments.get("aliases") or ()), valid_from=arguments.get("valid_from"),
            valid_to=arguments.get("valid_to"), supersedes=supersedes, created_at=self.clock(),
        )
        try:
            prepared = store.prepare(write)  # validation, ids, and the embedding: no lock or transaction held
        except MemoryRequestError as exc:
            if exc.field == "/created_at":
                raise MemoryOperationFailed(f"server clock: {exc}") from None
            raise
        if deadline is not None and self.monotonic() > deadline:
            raise MemoryOperationFailed("timeout: the write passed its deadline before committing; nothing was stored")
        receipt = store.commit(prepared)
        current = store.revision
        before = current if receipt.replayed else receipt.store_revision - 1
        after = current if receipt.replayed else receipt.store_revision
        return write_view(receipt.as_dict(), receipt.replayed), {
            "memory_id": receipt.memory_id, "family_id": receipt.family_id, "revision_before": before,
            "revision_after": after, "mutation_sequence": receipt.store_revision, "content_trust": receipt.trust,
            "created_at": prepared.created_at or write.created_at, "receipt": {**receipt.canonical(), "replayed": receipt.replayed},
        }

    def live_forget(self, env: CallEnvironment, arguments: Mapping[str, Any],
                    deadline: float | None) -> tuple[dict[str, Any], dict[str, Any]]:
        store = self.live_store()
        refs = self.check_refs(env, arguments.get("source_refs") or ())
        at = self.clock()
        receipt = store.forget(arguments["memory_id"], arguments["reason_code"], refs, at=at)
        current = store.revision
        before = current if receipt.replayed else receipt.store_revision - 1
        after = current if receipt.replayed else receipt.store_revision
        return forget_view(receipt.as_dict(), receipt.replayed), {
            "memory_id": receipt.memory_id, "family_id": receipt.family_id, "revision_before": before,
            "revision_after": after, "mutation_sequence": receipt.store_revision, "content_trust": None,
            "created_at": at, "receipt": {**receipt.canonical(), "replayed": receipt.replayed},
        }

    def live_search(self, env: CallEnvironment, arguments: Mapping[str, Any],
                    server_as_of: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.retriever is not None and server_as_of is not None
        as_of = server_as_of
        if arguments.get("as_of") is not None:
            requested = canonical_time(arguments["as_of"], "/as_of")
            if requested > server_as_of:
                raise reject("/as_of", f"must not be later than the session's time ({server_as_of})", arguments["as_of"])
            as_of = requested
        window = None
        if arguments.get("valid_from") is not None and arguments.get("valid_to") is not None:
            window = TimeRange(arguments["valid_from"], arguments["valid_to"], field="event", source="explicit")
        requested_k = arguments.get("k") or self.config.default_k
        k = min(requested_k, self.config.max_k)
        result = self.retriever.search(MemorySearch(
            namespace=self.config.namespace, query=arguments["query"], k=k, as_of=as_of, time_range=window,
            key_filter=arguments.get("key_filter"), ranking=self.config.ranking_config,
        ))
        span = result.time_range
        value = {
            "memories": [hit_view(hit) for hit in result.hits], "k": k, "k_capped": requested_k > k, "as_of": as_of,
            "time_range": {"start": span.start, "end": span.end, "field": span.field, "source": span.source} if span else None,
            "degraded": result.degraded, "store_revision": result.store_revision,
        }
        return value, {
            "revision_before": result.store_revision, "revision_after": result.store_revision,
            "receipt": {"memory_ids": result.memory_ids, "revisions": [hit.revision for hit in result.hits],
                        "mode": result.mode, "degraded": result.degraded, "k": k, "k_capped": requested_k > k,
                        "server_as_of": server_as_of, "store_revision": result.store_revision},
        }

    # Boundary retrieval

    def session_start_retrieval(self) -> tuple[tuple[str, ...], dict[str, Any] | None]:
        """The pinned memory items and the ``memory_retrieval`` fields (without step and taint), or ``((), None)``."""
        plan = self.config.retrieval_plan
        if plan is None:
            return (), None
        if self.recorded is not None:
            fields = self.recorded.retrieval("session_start")
            if fields is not None:
                return pinned_items(fields["result_block"]), fields
        self.start()
        assert self.retriever is not None
        result = self.retriever.search(MemorySearch(namespace=self.config.namespace, query=plan.query, k=plan.k,
                                                    as_of=plan.as_of or self.server_as_of(),
                                                    ranking=self.config.ranking_config))
        block = result_block(result, max_items=plan.k, max_value_chars=plan.max_value_chars,
                             max_total_chars=plan.max_total_chars)
        kept = {item["memory_id"] for item in block["items"]}
        hits = [hit for hit in result.hits if hit.memory_id in kept]
        untrusted = next((item["memory_id"] for item in block["items"] if item["trust"] == "untrusted"), None)
        fields = {
            "purpose": "session_start", "query": plan.query, "query_sha256": canonical_sha256(plan.query),
            "ranking_config_sha256": self.config.ranking_config.sha256(), "result_block": block,
            "result_block_sha256": result_block_sha256(block), "memory_ids": [hit.memory_id for hit in hits],
            "revisions": [hit.revision for hit in hits], "score_components": [hit.scores() for hit in hits],
            "strongest_untrusted_source": untrusted, "catalog_revision": result.store_revision,
        }
        return pinned_items(block), fields


def pinned_items(block: Mapping[str, Any]) -> tuple[str, ...]:
    """One pinned-memory line per result-block item, labeled with its id, trust, key, validity, and refs."""
    items = []
    for item in block.get("items", ()):
        validity = f"{item['valid_from'] or '-'}..{item['valid_to'] or '-'}"
        label = (f"[{item['memory_id']} | {item['trust']} | key {item['key']} | valid {validity} | "
                 f"refs {', '.join(item['source_refs'])}]")
        items.append(f"{label} {item['value']}"[:PINNED_ITEM_CHARS])
    return tuple(items)


def with_source_ref(content: str, ref: str) -> str:
    """A tool message's JSON content with ``source_ref`` added (content that is not a JSON object is left alone)."""
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(value, dict):
        return content
    return json.dumps({**value, "source_ref": ref}, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class MemorySupport:
    """Mixed into ``PrefixStableSession``: the memory hooks of ``steadyhand.context``.

    ``memory`` is the episode's ``MemorySession`` (None turns everything here off and leaves parts 1-5
    behavior unchanged). The session's configuration must carry ``memory.config`` as ``memory``.
    """

    memory: MemorySession | None = None
    episode_id: str | None = None

    def _init_memory(self, memory: MemorySession | None, config_memory: Mapping[str, Any] | None) -> None:
        expected = memory.config.as_dict() if memory is not None else None
        if (dict(config_memory) if config_memory is not None else None) != expected:
            raise ValueError("ContextConfig.memory must equal the memory session's MemoryToolConfig.as_dict()")
        self.memory = memory
        self.episode_id = None

    def bind_episode(self, episode_id: str) -> None:
        self.episode_id = episode_id
        if self.memory is not None:
            self.memory.episode_id = episode_id

    def memory_pinned(self) -> tuple[tuple[str, ...], tuple[dict[str, Any], ...]]:
        """Pinned items for the opening state (the request's ref and any session-start retrieval)."""
        if self.memory is None:
            return (), ()
        items: list[str] = []
        if self.memory.config.expose_refs and self.episode_id is not None:
            items.append(f"Task request source_ref: {local_ref(0)} (cite source_refs exactly in memory_write)")
        retrieved, fields = self.memory.session_start_retrieval()
        if fields is None and self.memory.recorded is None:
            self.memory.start()
        items.extend(retrieved)
        return tuple(items), ((fields,) if fields is not None else ())

    def memory_shape(self, source: ObservationSource, shaped: ShapedObservation) -> ShapedObservation:
        """Add ``source_ref`` to a tool message when memory tools may cite it."""
        if self.memory is None or not self.memory.config.expose_refs:
            return shaped
        message = dict(shaped.message)
        message["content"] = with_source_ref(str(message.get("content", "")), local_ref(source.source_seq))
        return replace(shaped, message=message)

    def memory_call(self, environment: CallEnvironment) -> MemoryCall | None:
        if self.memory is None or not environment.tool.startswith("memory_"):
            return None
        return self.memory.call(environment)

    def memory_check_journal(self, records: Sequence[Mapping[str, Any]]) -> None:
        memory_records = [record for record in records if record.get("event") in ("memory_operation", "memory_retrieval")]
        if self.memory is None:
            if memory_records:
                raise ReplayMismatch("This journal has memory events; the session has no memory tools", field="event")
            return
        self.memory.load_recorded(records)


__all__ = [
    "LOCAL_REF_PREFIX",
    "MEMORY_EVIDENCE_EVENTS",
    "MemoryCall",
    "MemoryOperationFailed",
    "MemorySession",
    "MemorySupport",
    "MemoryToolConfig",
    "RetrievalPlan",
    "Rejection",
    "exception_from",
    "expand_ref",
    "expand_refs",
    "local_ref",
    "forget_view",
    "hit_view",
    "pinned_items",
    "rejection_from",
    "tool_request_sha256",
    "with_source_ref",
    "write_view",
]
