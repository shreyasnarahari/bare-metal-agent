"""The optional context seam between the episode loop and the model.

Every model-originated request in ``run_episode`` goes through ``ModelSeam``:
agent turns, parse-error follow-ups (the next agent turn after a parse-error
observation), and the optional final paraphrase. Compaction (Tidemark part 4)
uses its own structured-output client and never adds a hidden tool turn here.

With ``context=None`` (the default) the seam is the legacy path, unchanged:
the logical history is sent to ``client.complete`` exactly as before, its
``canonical_hash`` is the journal's ``messages_sha256``, the controller keeps
its own slot check, and no new event is written. Golden journals, manifests,
and episode ids therefore stay byte-identical. Installing Tidemark never turns
this on; a caller has to pass a session.

With a ``ContextSession`` (Tidemark) the session chooses the exact request
messages and measures the rendered prompt; Toolsmith still owns templating,
native tool-call parsing, grammars, validation, and repair. The logical
history stays intact for the journal and ``EpisodeResult.messages``; it is
not assumed to equal the prompt. The journal then records, in order:

    context_transition  (zero or more) what changed in the session's state: the
                        appended, dropped, or compacted history, by journal seq
    context_render      rendered-prompt hashes, token counts, budgets, dropped
                        ranges, PrefixLint evidence, the allowed tool subset
    model_turn          messages_sha256 hashes the rendered messages actually sent
    backend_timings     rendered/evaluated/reused tokens and the turn's timings

Each render receives the journal seq behind every history message (``None``
for one not journaled yet, such as the paraphrase request) and the
controller's budget numbers, so a session never reads the clock or the journal.

A render that cannot fit the required current turn records ``context_render``
with ``status="context_budget_exhausted"`` and the episode aborts with that
code. It never deletes the current request or lowers ``max_tokens``.

Observation shaping (Tidemark part 3) happens once, when a tool result
arrives, never at render time. With a session the loop journals the raw
``tool_result`` first (its seq is the shaping source), then asks the seam for
the message to append. A session that implements ``shape_result`` gets an
``ObservationSource`` (the raw observation, its seq, and whether the journal is
still verifying a recorded prefix) and returns a ``ShapedObservation``; when
the message differs from the raw one the seam journals ``observation_shaped``
immediately after the ``tool_result`` and before any taint transition. A
session without it keeps ``shape_observation`` (parts 1 and 2: unchanged).
Typed errors are never shaped. Taint and replay still use the raw result.

A session may also supply trusted execution resources for handlers that take
them (``execution_context``; the ``read_blob`` tool) and check a recorded
journal's references before replay or resume (``check_journal``). Both are
optional; the seam skips a session that does not define them.

Compaction (Tidemark part 4) happens only at a safe boundary: before an agent
turn's render (never the paraphrase), after every tool call of the previous
turn has been answered and journaled. A session that defines
``prepare_compaction(call: CompactionCall)`` decides whether a compaction is
due and runs it *without changing its state*, returning a
``PreparedCompaction`` (or None). The seam then journals, in order: the
``context_transition`` records for history the session had to append first,
the ``compaction`` event (the commit point, fsynced), then calls
``prepared.commit(seq)`` so the session applies the transition, then the
``context_transition`` records that follow from it (the epoch). Only after that
does it render. A failed attempt is journaled the same way and its commit keeps
the old summary and epoch. In replay and resume the journal compares the
``compaction`` event with the recording before the commit runs, so a session
never enters an epoch the journal does not contain. The compactor's own model
calls never pass through ``client.complete`` and never add a hidden tool turn.

Memory (Tidemark part 6) adds three optional hooks. ``bind_episode(episode_id)``
is called once when the seam is built, so a session can name refs to its own
journal. A render may return ``memory_retrievals`` (automatic retrieval at a
session or epoch boundary): the seam journals each as ``memory_retrieval``
before that render's ``context_render`` and, when its result block is
untrusted, calls ``on_untrusted(seq)`` so the episode's taint changes before
any later tool is authorized. A handler's execution context may expose
``drain_events()``: the loop journals what it returns (``memory_operation``)
right after the attempt that produced it, before the attempt's
``policy_attempt`` or the call's ``tool_result``. At the same safe boundary
as compaction, after any compaction, a session that defines
``safe_boundary(call: CompactionCall)`` may write a logical checkpoint (or,
while the journal is verifying a recorded prefix, check one); it journals
nothing.

A session is per episode and is not shared between concurrent episodes.

Telltale (opt-in) adds ``tracing=``: each request through the seam becomes one ``chat`` span, active while the client
is called (so a traced Toolsmith service nests its attempt spans under it) and while ``record`` journals the turn (so
``context_render``, ``model_turn``, and ``backend_timings`` carry its correlation). ``tracing=None`` changes nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Protocol

from toolsmith.evaluation.models import canonical_hash

from .types import ModelClient, ModelTurn

if TYPE_CHECKING:
    from .journal import EpisodeJournal

RENDER_OK = "ok"
CONTEXT_BUDGET_EXHAUSTED = "context_budget_exhausted"
RENDER_STATUSES = (RENDER_OK, CONTEXT_BUDGET_EXHAUSTED)
# PrefixLint fields a session may add to context_render (Tidemark part 2); absent means not linted.
PREFIX_FIELDS = (
    "stable_prefix_tokens", "expected_common_prefix_floor", "observed_common_prefix_tokens",
    "first_divergent_index", "first_changed_segment", "divergence_cause", "lint_status", "previous_prompt_sha256",
)
TRANSITION_FIELDS = (
    "transition", "epoch_before", "epoch_after", "history_start_seq", "history_end_seq",
    "appended_seqs", "dropped_seqs", "reason", "state_sha256",
)


def history_seqs(records: Sequence[Mapping[str, Any]]) -> list[int]:
    """The journal seq behind each message of the episode's logical history, in history order.

    The opening messages come from ``episode_started``; then every
    ``model_turn`` with an assistant message, every ``tool_result``, and every
    loop-authored ``observation`` adds one message, exactly as ``run_episode``
    appends them.
    """
    seqs: list[int] = []
    for record in records:
        event = record["event"]
        if event == "episode_started":
            seqs.extend([record["seq"]] * len(record["messages"]))
        elif event == "model_turn":
            if record["kind"] in ("tool_calls", "text") and record["assistant_message"] is not None:
                seqs.append(record["seq"])
        elif event in ("tool_result", "observation"):
            seqs.append(record["seq"])
    return seqs


class JournalView(Sequence[dict[str, Any]]):
    """A read-only view of an episode's journal records: every access returns a copy."""

    def __init__(self, records: Sequence[Mapping[str, Any]]) -> None:
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: Any) -> Any:  # type: ignore[override]
        if isinstance(index, slice):
            return [deepcopy(dict(record)) for record in self._records[index]]
        return deepcopy(dict(self._records[index]))

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for index in range(len(self._records)):
            yield self[index]


@dataclass(frozen=True)
class CallEnvironment:
    """What the loop knows about one call before it runs, for a session's ``execution_context``.

    Built by the server in call order; nothing here comes from the model.
    ``verifying`` is true while the journal is still checking a recorded
    prefix (replay, or the first part of a resume); ``grant_id`` is the
    approval grant Bulkhead consumed for this call and ``authorization_seq``
    the seq of its ``policy_decision`` (both None without Bulkhead).
    """

    episode_id: str
    step: int
    tool: str
    tool_call_id: str
    journal: JournalView
    taint: str | None = None
    verifying: bool = False
    grant_id: str | None = None
    authorization_seq: int | None = None


@dataclass(frozen=True)
class ObservationSource:
    """One raw tool result on its way into the history (the shaping input).

    ``observation`` and ``content`` are exactly what the unshaped tool message
    would hold. ``source_seq`` is the raw ``tool_result`` record. ``verifying``
    is true while the journal is replaying a recorded prefix (replay, or the
    first part of a resume): a session must then reproduce, never write.
    """

    episode_id: str
    step: int
    source_seq: int
    tool_call_id: str
    tool: str
    ok: bool
    handler_called: bool
    observation: dict[str, Any]
    content: str
    verifying: bool = False


@dataclass(frozen=True)
class ShapedObservation:
    """A session's answer for one tool result: the message to append and, when shaped, the event fields.

    ``event`` holds every ``observation_shaped`` field except ``step``; ``None``
    means the message is the raw one and nothing is journaled.
    """

    message: dict[str, Any]
    event: dict[str, Any] | None = None


def context_config_sha256(config: Mapping[str, Any]) -> str:
    """The hash a manifest stores for a canonical context configuration."""
    return canonical_hash(dict(config))


@dataclass(frozen=True)
class RenderedContext:
    """What a session decided to send for one model request, and the evidence behind it.

    ``messages`` and ``tools`` are exactly what goes to ``client.complete``.
    ``dropped_ranges`` are ``[start, end)`` indexes into the logical history.
    Counts are real tokenizer counts of the rendered prompt; ``None`` only when
    the session could not measure them (the journal keeps the null).
    """

    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    strategy: str
    status: str = RENDER_OK
    detail: str | None = None
    epoch: int = 0
    prompt_sha256: str | None = None
    prompt_token_ids_sha256: str | None = None
    rendered_prompt_tokens: int | None = None
    segment_budgets: dict[str, int | None] = field(default_factory=dict)
    segment_tokens: dict[str, int | None] = field(default_factory=dict)
    max_tokens: int | None = None
    slot_headroom: int | None = None
    recitation_sha256: str | None = None
    compaction_pending: bool = False
    dropped_ranges: tuple[tuple[int, int], ...] = ()
    lint: dict[str, Any] = field(default_factory=dict)
    # Part 2: PrefixLint evidence (PREFIX_FIELDS), state transitions since the last render
    # (TRANSITION_FIELDS each), and a request-local subset of callable tools (None means all).
    prefix: dict[str, Any] | None = None
    transitions: tuple[dict[str, Any], ...] = ()
    allowed_tool_names: tuple[str, ...] | None = None
    # Part 4: the seq of the compaction that started this epoch (0 in epoch 0), and the episode's abort code
    # when an exhausted render follows a failed compaction (None means context_budget_exhausted).
    epoch_start_seq: int = 0
    error_code: str | None = None
    # Part 6: automatic retrievals made for this render (each a memory_retrieval event without step and taint).
    memory_retrievals: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.status not in RENDER_STATUSES:
            raise ValueError(f"Unknown render status {self.status!r}")

    @property
    def exhausted(self) -> bool:
        """The required current turn cannot fit; nothing may be sent."""
        return self.status == CONTEXT_BUDGET_EXHAUSTED

    @property
    def dropped_messages(self) -> int:
        return sum(end - start for start, end in self.dropped_ranges)

    def message_list(self) -> list[dict[str, Any]]:
        return [dict(message) for message in self.messages]

    def tool_list(self) -> list[dict[str, Any]]:
        return [dict(tool) for tool in self.tools]


class ContextSession(Protocol):
    """What ``run_episode`` needs from a context implementation (Tidemark provides them)."""

    strategy: str
    version: str  # the implementation version, a manifest identity field

    def identity(self) -> dict[str, Any]:
        """The full canonical context configuration (hashed into the manifest identity)."""
        ...

    def render(
        self,
        history: Sequence[Mapping[str, Any]],
        *,
        step: int,
        tools: Sequence[Mapping[str, Any]],
        tool_choice: str | dict[str, Any],
        initial_count: int,
        seqs: Sequence[int | None] | None = None,
        budget_state: Mapping[str, Any] | None = None,
    ) -> RenderedContext:
        """Choose and measure the request for ``history``. ``initial_count`` is the task's opening messages.

        ``seqs`` gives the journal seq of each history message (None when not
        journaled yet); ``budget_state`` holds the controller's step and token counts.
        """
        ...

    def shape_observation(self, message: Mapping[str, Any], *, step: int) -> dict[str, Any]:
        """The tool message to append to the history (part 1's baseline returns it unchanged).

        A session may instead define ``shape_result(source: ObservationSource) -> ShapedObservation``
        (part 3), which the seam prefers; ``execution_context(env: CallEnvironment)`` and
        ``check_journal(records)`` are optional too.
        """
        ...

    def backend_timings(self, turn: ModelTurn, rendered: RenderedContext) -> dict[str, Any]:
        """The ``backend_timings`` fields (except ``step``) for one recorded turn."""
        ...


@dataclass(frozen=True)
class CompactionCall:
    """What a session's ``prepare_compaction`` sees at a safe boundary (the same inputs ``render`` gets, plus
    a read-only view of the journal and whether the journal is still verifying a recorded prefix)."""

    episode_id: str
    step: int
    history: Sequence[Mapping[str, Any]]
    tools: Sequence[Mapping[str, Any]]
    tool_choice: str | dict[str, Any]
    initial_count: int
    seqs: Sequence[int | None] | None
    budget_state: Mapping[str, Any] | None
    journal: JournalView
    verifying: bool = False


@dataclass(frozen=True)
class PreparedCompaction:
    """A checked compaction attempt that has not changed the session yet.

    ``event`` holds every ``compaction`` field except ``step``. ``commit(seq)`` applies the outcome once the
    event is journaled at ``seq``. ``transitions_before`` (history the session appended while deciding) are
    journaled before the event and ``transitions_after`` (the epoch) after the commit.
    """

    event: dict[str, Any]
    commit: Callable[[int], None]
    transitions_before: tuple[dict[str, Any], ...] = ()
    transitions_after: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class ModelCall:
    """One request through the seam: the turn (absent when the render was exhausted) and its evidence."""

    turn: ModelTurn | None
    messages_sha256: str | None
    rendered: RenderedContext | None = None
    trace: Any = None  # the chat span's context with Telltale tracing; None otherwise

    @property
    def exhausted(self) -> bool:
        return self.rendered is not None and self.rendered.exhausted


class ModelSeam:
    """The single place ``run_episode`` calls the model. Legacy behavior when ``context`` is None."""

    def __init__(
        self,
        client: ModelClient,
        journal: EpisodeJournal,
        *,
        context: ContextSession | None = None,
        initial_count: int = 0,
        budget_state: Callable[[], Mapping[str, Any]] | None = None,
        taint: Callable[[], str | None] | None = None,
        on_untrusted: Callable[[int], None] | None = None,
        tracing: Any = None,
    ) -> None:
        self.client = client
        self.journal = journal
        self.context = context
        self.initial_count = initial_count
        self.budget_state = budget_state
        self.taint = taint
        self.on_untrusted = on_untrusted
        self.tracing = tracing
        model = client.settings().get("model") if tracing is not None and hasattr(client, "settings") else None
        self._traced_model = model if isinstance(model, str) else None
        self._config_sha256 = context_config_sha256(context.identity()) if context is not None else None
        binder = getattr(context, "bind_episode", None) if context is not None else None
        if binder is not None:
            binder(journal.episode_id)

    @property
    def enabled(self) -> bool:
        return self.context is not None

    def summary(self) -> dict[str, Any] | None:
        """The optional ``episode_started.context`` block (None keeps legacy journals unchanged)."""
        if self.context is None:
            return None
        return {
            "strategy": self.context.strategy,
            "context_config_sha256": self._config_sha256,
            "version": self.context.version,
        }

    def call(
        self,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        step: int,
        tool_choice: str | dict[str, Any] = "auto",
        unjournaled: int = 0,
    ) -> ModelCall:
        """Render (with a session) and call the model once.

        ``unjournaled`` counts trailing messages not in the journal yet (the paraphrase request).
        """
        if self.tracing is not None:
            with self.tracing.model_turn(step=step, tool_choice=tool_choice, model=self._traced_model) as scope:
                call = self._call(history, tools, step=step, tool_choice=tool_choice, unjournaled=unjournaled)
                scope.observe(call.turn)
            return replace(call, trace=scope.context)
        return self._call(history, tools, step=step, tool_choice=tool_choice, unjournaled=unjournaled)

    def _call(
        self,
        history: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        *,
        step: int,
        tool_choice: str | dict[str, Any] = "auto",
        unjournaled: int = 0,
    ) -> ModelCall:
        if self.context is None:
            # The legacy path, call for call: hash the logical history, send it as is.
            messages_sha256 = canonical_hash(history)
            if tool_choice == "auto":
                turn = self.client.complete(history, tools)
            else:
                turn = self.client.complete(history, tools, tool_choice=tool_choice)
            return ModelCall(turn, messages_sha256)
        known = history_seqs(self.journal.records)
        journaled = len(history) - unjournaled
        seqs = [*known[:journaled], *([None] * unjournaled)] if len(known) >= journaled else None
        budget = dict(self.budget_state()) if self.budget_state is not None else None
        if not unjournaled and tool_choice != "none":
            # A safe boundary: every call of the previous turn is answered and journaled.
            self._compact(history, tools, step=step, tool_choice=tool_choice, seqs=seqs, budget_state=budget)
            self._safe_boundary(history, tools, step=step, tool_choice=tool_choice, seqs=seqs, budget_state=budget)
        rendered = self.context.render(
            history, step=step, tools=tools, tool_choice=tool_choice, initial_count=self.initial_count,
            seqs=seqs, budget_state=budget,
        )
        if rendered.exhausted:
            self._retrievals(step, rendered)
            self._transitions(step, rendered)
            self._context_render(step, rendered, None)
            return ModelCall(None, None, rendered)
        messages = rendered.message_list()
        messages_sha256 = canonical_hash(messages)
        options: dict[str, Any] = {"tool_choice": tool_choice}
        if rendered.allowed_tool_names is not None:
            options["allowed_tool_names"] = list(rendered.allowed_tool_names)
        turn = self.client.complete(messages, rendered.tool_list(), **options)
        return ModelCall(turn, messages_sha256, rendered)

    def record(
        self,
        call: ModelCall,
        turn: ModelTurn,
        *,
        step: int,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> None:
        """Journal the turn: ``context_render``, ``model_turn``, ``backend_timings`` (the first and last with a session)."""
        if self.tracing is not None and call.trace is not None:
            with self.tracing.use(call.trace):
                self._record(call, turn, step=step, tool_choice=tool_choice)
            return
        self._record(call, turn, step=step, tool_choice=tool_choice)

    def _record(
        self,
        call: ModelCall,
        turn: ModelTurn,
        *,
        step: int,
        tool_choice: str | dict[str, Any] = "auto",
    ) -> None:
        assert call.messages_sha256 is not None
        if call.rendered is not None:
            self._retrievals(step, call.rendered)
            self._transitions(step, call.rendered)
            self._context_render(step, call.rendered, call.messages_sha256)
        self.journal.model_turn(step=step, turn=turn, messages_sha256=call.messages_sha256, tool_choice=tool_choice)
        if call.rendered is not None:
            assert self.context is not None
            self.journal.backend_timings(step=step, **self.context.backend_timings(turn, call.rendered))

    def shape_observation(self, message: dict[str, Any], *, step: int) -> dict[str, Any]:
        """A tool message on its way into the history; unchanged without a session."""
        if self.context is None:
            return message
        return dict(self.context.shape_observation(message, step=step))

    def shape_result(
        self, call_id: str, tool: str, result_ok: bool, handler_called: bool, observation: Mapping[str, Any],
        message: dict[str, Any], *, step: int, source_seq: int,
    ) -> dict[str, Any]:
        """The message for one journaled tool result (``source_seq``); journals ``observation_shaped`` when shaped.

        Called after the raw ``tool_result`` is journaled and before taint is applied.
        """
        if self.context is None:
            return message
        shaper = getattr(self.context, "shape_result", None)
        if shaper is None:
            return dict(self.context.shape_observation(message, step=step))
        source = ObservationSource(
            episode_id=self.journal.episode_id, step=step, source_seq=source_seq, tool_call_id=call_id, tool=tool,
            ok=result_ok, handler_called=handler_called, observation=dict(observation),
            content=str(message["content"]), verifying=self.journal.verifying,
        )
        shaped = shaper(source)
        if shaped.event is not None:
            self.journal.observation_shaped(step=step, **shaped.event)
        return dict(shaped.message)

    def execution_context(self, environment: CallEnvironment) -> Any:
        """Trusted resources for one call's handler, or None (no session, or a session without resources)."""
        provider = getattr(self.context, "execution_context", None) if self.context is not None else None
        return provider(environment) if provider is not None else None

    def _compact(
        self,
        history: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        step: int,
        tool_choice: str | dict[str, Any],
        seqs: Sequence[int | None] | None,
        budget_state: Mapping[str, Any] | None,
    ) -> PreparedCompaction | None:
        """Ask the session for a compaction; journal it (the commit point) before the session applies it."""
        preparer = getattr(self.context, "prepare_compaction", None)
        if preparer is None:
            return None
        prepared = preparer(CompactionCall(
            episode_id=self.journal.episode_id, step=step, history=history, tools=tools, tool_choice=tool_choice,
            initial_count=self.initial_count, seqs=seqs, budget_state=budget_state,
            journal=JournalView(self.journal.records), verifying=self.journal.verifying,
        ))
        if prepared is None:
            return None
        self._journal_transitions(step, prepared.transitions_before)
        record = self.journal.compaction(step=step, **prepared.event)
        prepared.commit(int(record["seq"]))
        self._journal_transitions(step, prepared.transitions_after)
        return prepared

    def _retrievals(self, step: int, rendered: RenderedContext) -> None:
        """Journal each automatic retrieval before the render it affects; an untrusted block taints first."""
        for retrieval in rendered.memory_retrievals:
            before = self.taint() if self.taint is not None else None
            untrusted = bool(retrieval["result_block"].get("untrusted"))
            after = None if before is None else ("untrusted" if untrusted else before)
            record = self.journal.memory_retrieval(step=step, **retrieval, taint_before=before, taint_after=after)
            if self.tracing is not None:
                self.tracing.memory_retrieval(record)
            if untrusted and self.on_untrusted is not None:
                self.on_untrusted(int(record["seq"]))

    def _safe_boundary(
        self,
        history: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        step: int,
        tool_choice: str | dict[str, Any],
        seqs: Sequence[int | None] | None,
        budget_state: Mapping[str, Any] | None,
    ) -> None:
        """Let a session checkpoint (or, while verifying, check) its logical state; nothing is journaled."""
        hook = getattr(self.context, "safe_boundary", None)
        if hook is None:
            return
        hook(CompactionCall(
            episode_id=self.journal.episode_id, step=step, history=history, tools=tools, tool_choice=tool_choice,
            initial_count=self.initial_count, seqs=seqs, budget_state=budget_state,
            journal=JournalView(self.journal.records), verifying=self.journal.verifying,
        ))

    def _journal_transitions(self, step: int, transitions: Sequence[Mapping[str, Any]]) -> None:
        for transition in transitions:
            self.journal.context_transition(step=step, **{name: transition[name] for name in TRANSITION_FIELDS})

    def _transitions(self, step: int, rendered: RenderedContext) -> None:
        self._journal_transitions(step, rendered.transitions)

    def _context_render(self, step: int, rendered: RenderedContext, messages_sha256: str | None) -> None:
        last_seq = self.journal.records[-1]["seq"] if self.journal.records else 0
        self.journal.context_render(
            step=step,
            epoch=rendered.epoch,
            strategy=rendered.strategy,
            status=rendered.status,
            detail=rendered.detail,
            context_config_sha256=self._config_sha256,
            messages_sha256=messages_sha256,
            prompt_sha256=rendered.prompt_sha256,
            prompt_token_ids_sha256=rendered.prompt_token_ids_sha256,
            rendered_prompt_tokens=rendered.rendered_prompt_tokens,
            segment_budgets=dict(rendered.segment_budgets),
            segment_tokens=dict(rendered.segment_tokens),
            max_tokens=rendered.max_tokens,
            slot_headroom=rendered.slot_headroom,
            # Epoch 0 starts at the episode's first record; a later epoch at its compaction event.
            # history_end_seq is the newest journal record the history reflects.
            epoch_start_seq=rendered.epoch_start_seq,
            history_end_seq=last_seq,
            recitation_sha256=rendered.recitation_sha256,
            tool_schema_sha256=canonical_hash(rendered.tool_list()),
            compaction_pending=rendered.compaction_pending,
            dropped_ranges=[[start, end] for start, end in rendered.dropped_ranges],
            lint=dict(rendered.lint) or None,
            prefix=dict(rendered.prefix) if rendered.prefix is not None else None,
            allowed_tool_names=list(rendered.allowed_tool_names) if rendered.allowed_tool_names is not None else None,
        )


HANDLER_EVENTS = frozenset({"memory_operation", "guard_decision"})  # guard_decision: memory-write redaction (Telltale part 3)


def journal_handler_events(journal: EpisodeJournal, execution_context: Any, step: int) -> list[dict[str, Any]]:
    """Journal what a handler's execution context recorded during the attempt that just ran (part 6).

    A context without ``drain_events`` (every one before part 6) records nothing. Returns the records.
    """
    drain = getattr(execution_context, "drain_events", None) if execution_context is not None else None
    if drain is None:
        return []
    records = []
    for event, fields in drain():
        if event not in HANDLER_EVENTS:
            raise ValueError(f"a handler may not journal {event!r}")
        writer = journal.guard_decision if event == "guard_decision" else journal.memory_operation
        records.append(writer(step=step, **fields))
    return records


def check_recorded_journal(context: ContextSession | None, records: Sequence[Mapping[str, Any]]) -> None:
    """Let a session check a recorded journal (missing or corrupt blobs) before replay or resume runs anything."""
    checker = getattr(context, "check_journal", None) if context is not None else None
    if checker is not None:
        checker(records)


__all__ = [
    "CONTEXT_BUDGET_EXHAUSTED",
    "CallEnvironment",
    "CompactionCall",
    "PreparedCompaction",
    "ContextSession",
    "JournalView",
    "ModelCall",
    "ModelSeam",
    "ObservationSource",
    "ShapedObservation",
    "check_recorded_journal",
    "journal_handler_events",
    "PREFIX_FIELDS",
    "RENDER_OK",
    "RENDER_STATUSES",
    "RenderedContext",
    "TRANSITION_FIELDS",
    "context_config_sha256",
    "history_seqs",
]
