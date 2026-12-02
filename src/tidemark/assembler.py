"""Prefix-stable context assembly: an immutable state, a pure assembler, and the session that drives them.

``ContextState`` holds the five segments' inputs. Its transitions are explicit
and return new states: ``append`` adds complete history messages to the recent
segment, ``with_recitation`` replaces the tail, and ``advance_epoch`` (used by
part 4) replaces the summary and resets the recent segment. An old recent
message is never rewritten.

``ContextAssembler.render(state)`` is pure: no model call, file, clock,
random id, database, or environment read. The same state and span renderer
always give byte-identical prompt text, token ids, spans, and messages. It
maps the segments to legal OpenAI-shaped messages (see ``tidemark.segments``)
and renders them through ``SpanRenderer``, which uses Toolsmith's own template
path (``render_with_token_spans``). The prompt the linter measures is the
prompt the shim sends.

``PrefixStableSession`` is the ``steadyhand.context.ContextSession`` for the
``prefix_stable`` strategy. On each request it appends the history messages
that arrived since the last render, rebuilds and bounds the tail, renders,
applies the budget rules, lints against the previous render, and reports the
transitions. Over the hard limit it stops with ``context_budget_exhausted``:
part 2 has no compactor and never falls back to a different algorithm.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Protocol

from steadyhand.context import (
    CONTEXT_BUDGET_EXHAUSTED,
    CallEnvironment,
    CompactionCall,
    ObservationSource,
    PreparedCompaction,
    RenderedContext,
    ShapedObservation,
)
from steadyhand.journal import ReplayMismatch
from steadyhand.types import ModelTurn
from toolsmith.evaluation.models import canonical_hash
from toolsmith.prompting import SPANS_OK, TokenSpans, normalize_history, render_with_token_spans, request_tools

from . import __version__
from .budgets import EXHAUSTED, COMPACTION_PENDING, BudgetConfigError, check_static, evaluate
from .cache import ContentCache
from .compaction import CompactionEngine, CompactionInputs
from .epochs import Lineage, select_range
from .memory_tools import MemorySession, MemorySupport
from .observations import ObservationShaper, ShapingSupport
from .prefix_lint import Fingerprint, FingerprintStore, lint
from .recitation import PlanItem, RecitationState, bound
from .replay import recorded_attempts
from .resources import ToolExecutionContext
from .segments import (
    FROZEN,
    PINNED,
    RECENT,
    SEGMENTS,
    SUMMARY,
    TAIL,
    SegmentError,
    canonical,
    exact_sha256,
    freeze_tools,
    message_sha256,
    pinned_message,
    summary_message,
    system_message,
    tool_names,
    tools_sha256,
)
from .telemetry import backend_timing_fields
from .tokenizer import Tokenizer
from .types import ContextConfig


@dataclass(frozen=True)
class ContextState:
    """Everything the assembler needs for one render. Immutable; transitions return new states."""

    frozen_system: str
    frozen_tools: tuple[dict[str, Any], ...]
    task_charter: str
    pinned_memory: tuple[str, ...] = ()
    epoch: int = 0
    summary: Mapping[str, Any] | None = None
    recent: tuple[dict[str, Any], ...] = ()
    recent_seqs: tuple[int | None, ...] = ()
    recitation: RecitationState = field(default_factory=RecitationState)
    previous: Fingerprint | None = None

    def append(self, messages: Sequence[Mapping[str, Any]], seqs: Sequence[int | None] | None = None) -> ContextState:
        """Add complete history messages to the recent segment (canonical, so never re-serialized later)."""
        added = tuple(canonical(dict(message)) for message in messages)
        added_seqs = tuple(seqs) if seqs is not None else (None,) * len(added)
        if len(added_seqs) != len(added):
            raise ValueError("seqs must align with the appended messages")
        return replace(self, recent=self.recent + added, recent_seqs=self.recent_seqs + added_seqs)

    def with_recitation(self, recitation: RecitationState) -> ContextState:
        return replace(self, recitation=recitation)

    def with_previous(self, fingerprint: Fingerprint | None) -> ContextState:
        return replace(self, previous=fingerprint)

    def advance_epoch(self, summary: Mapping[str, Any], keep_from: int) -> ContextState:
        """Replace the summary, advance the epoch, and keep only recent messages from ``keep_from`` on."""
        return replace(self, epoch=self.epoch + 1, summary=canonical(dict(summary)),
                       recent=self.recent[keep_from:], recent_seqs=self.recent_seqs[keep_from:])

    def segment_hashes(self) -> dict[str, str | None]:
        return {
            FROZEN: exact_sha256({"system": self.frozen_system, "tools": list(self.frozen_tools)}),
            PINNED: exact_sha256({"charter": self.task_charter, "memory": list(self.pinned_memory)}),
            SUMMARY: exact_sha256({"epoch": self.epoch, "summary": self.summary}) if self.summary is not None else None,
            RECENT: exact_sha256(list(self.recent)),
            TAIL: self.recitation.sha256(),
        }

    def sha256(self) -> str:
        """The logical state (not the previous fingerprint's ids), for ``context_transition.state_sha256``."""
        return canonical_hash({"epoch": self.epoch, "segments": self.segment_hashes(), "recent_seqs": list(self.recent_seqs)})

    def layout(self) -> tuple[list[dict[str, Any]], tuple[tuple[str, int], ...]]:
        """The request messages in segment order and each segment's end index."""
        messages: list[dict[str, Any]] = [system_message(self.frozen_system)]
        boundaries = [(FROZEN, 1)]
        messages.append(pinned_message(self.task_charter, self.pinned_memory))
        boundaries.append((PINNED, len(messages)))
        summary = summary_message(self.epoch, self.summary)
        if summary is not None:
            messages.append(summary)
        boundaries.append((SUMMARY, len(messages)))
        messages.extend(dict(message) for message in self.recent)
        boundaries.append((RECENT, len(messages)))
        messages.append(self.recitation.message())
        boundaries.append((TAIL, len(messages)))
        return messages, tuple(boundaries)


class PromptTemplate(Protocol):
    """The ``ChatPromptRenderer`` interface: the model's own chat template."""

    def render(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]] = (), *,
               enable_thinking: bool | None = None, add_generation_prompt: bool = True) -> str: ...


class SpanRenderer:
    """Renders and tokenizes a request exactly as the shim does, with exact segment spans.

    Intermediate renders of a message prefix are cached by content (the
    prefix's canonical hash, tools, protocol, thinking flag, and template
    revision), so the unchanged segments are rendered and tokenized once.
    """

    def __init__(
        self,
        template: PromptTemplate,
        tokenizer: Tokenizer,
        *,
        protocol: Any,
        enable_thinking: bool | None = False,
        template_sha256: str | None = None,
        cache: ContentCache | None = None,
    ) -> None:
        self.template = template
        self.tokenizer = tokenizer
        self.protocol = protocol
        self.enable_thinking = enable_thinking
        self.template_sha256 = template_sha256
        self.cache = cache if cache is not None else ContentCache("rendered_prefixes", max_entries=512)
        self.render_ns = 0
        self.tokenize_ns = 0
        self.renders = 0

    def _encode(self, text: str) -> tuple[int, ...]:
        started = time.perf_counter_ns()
        try:
            return tuple(self.tokenizer.encode(text))
        finally:
            self.tokenize_ns += time.perf_counter_ns() - started

    def render(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]],
               boundaries: Sequence[tuple[str, int]]) -> TokenSpans:
        normalized = normalize_history(messages, self.protocol)
        prepared = request_tools(tools)
        # Exact, order-sensitive keys: a reordered schema is a different prompt and must miss the cache.
        tools_key = exact_sha256(prepared)

        def prefix(end: int) -> str:
            if end == 0:
                return ""
            key = exact_sha256({
                "messages": [dict(m) for m in messages[:end]], "tools": tools_key, "protocol": str(self.protocol),
                "thinking": self.enable_thinking, "template": self.template_sha256,
            })
            cached = self.cache.get(key)
            if cached is None:
                started = time.perf_counter_ns()
                cached = self.template.render(normalized[:end], prepared, enable_thinking=self.enable_thinking,
                                              add_generation_prompt=False)
                self.render_ns += time.perf_counter_ns() - started
                self.cache.put(key, cached)
            return cached

        started = time.perf_counter_ns()
        self.renders += 1
        spans = render_with_token_spans(
            self.template, messages, tools, boundaries=boundaries, encode=self._encode, protocol=self.protocol,
            enable_thinking=self.enable_thinking, render_prefix=prefix,
        )
        self.render_ns += time.perf_counter_ns() - started
        return spans

    def performance(self) -> dict[str, Any]:
        return {"renders": self.renders, "render_us": self.render_ns // 1000, "tokenize_us": self.tokenize_ns // 1000,
                "segment_cache": self.cache.stats()}


@dataclass(frozen=True)
class AssembledPrompt:
    """One render: the exact request messages, tools, token spans, and the fingerprint it leaves."""

    messages: tuple[dict[str, Any], ...]
    tools: tuple[dict[str, Any], ...]
    spans: TokenSpans
    segment_tokens: dict[str, int] | None
    fingerprint: Fingerprint

    @property
    def total(self) -> int:
        return len(self.spans.token_ids)


class ContextAssembler:
    """``render(state)`` is a pure function of the state and the span renderer."""

    def __init__(self, renderer: SpanRenderer) -> None:
        self.renderer = renderer

    def render(self, state: ContextState) -> AssembledPrompt:
        messages, boundaries = state.layout()
        spans = self.renderer.render(messages, state.frozen_tools, boundaries)
        segment_tokens = None
        if spans.status == SPANS_OK:
            segment_tokens = {name: end - start for name, start, end in spans.spans if name in SEGMENTS}
            segment_tokens["generation_prompt"] = next(end - start for name, start, end in spans.spans
                                                       if name == "generation_prompt")
        tail = spans.span(TAIL)
        pinned = spans.span(PINNED)
        fingerprint = Fingerprint(
            token_ids=spans.token_ids,
            prompt_sha256=spans.text_sha256,
            stable_prefix_tokens=tail[0] if tail is not None else None,
            pinned_end_tokens=pinned[1] if pinned is not None else None,
            segment_hashes=state.segment_hashes(),
            recent_hashes=tuple(message_sha256(m) for m in state.recent),
            epoch=state.epoch,
            spans=spans.spans,
        )
        return AssembledPrompt(tuple(messages), tuple(state.frozen_tools), spans, segment_tokens, fingerprint)


def initial_state(
    history: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    *,
    initial_count: int,
    pinned_memory: Sequence[str] = (),
    seqs: Sequence[int | None] | None = None,
) -> tuple[ContextState, int]:
    """The state for an episode's opening messages; returns it and how many history messages it consumed.

    The first message must be the system prompt; the task charter is the last
    user message of the opening input. Opening messages between them (an
    earlier exchange) start the recent segment, in order.
    """
    if not history or history[0].get("role") != "system":
        raise SegmentError("A prefix-stable session needs the system prompt as the first message")
    request = max((i for i in range(1, min(initial_count, len(history))) if history[i].get("role") == "user"),
                  default=None)
    if request is None:
        raise SegmentError("The opening messages have no user request to use as the task charter")
    earlier = [dict(m) for m in history[1:request]]
    earlier_seqs = list(seqs[1:request]) if seqs is not None else None
    state = ContextState(
        frozen_system=str(history[0].get("content") or ""),
        frozen_tools=freeze_tools(tools),
        task_charter=str(history[request].get("content") or ""),
        pinned_memory=tuple(pinned_memory),
    ).append(earlier, earlier_seqs)
    rest = history[request + 1: initial_count]
    if rest:
        state = state.append(rest, list(seqs[request + 1: initial_count]) if seqs is not None else None)
    return state, initial_count


class PrefixStableSession(MemorySupport, ShapingSupport):
    """The ``prefix_stable`` context strategy (see the module docstring). One instance per episode.

    ``observations`` (part 3) shapes each large tool result once, at arrival, so the recent segment
    holds the shaped message from the start and is never rewritten later; the recitation tail lists
    the newest open blob handles.

    ``recitation_hook`` (optional; Waypoint part 3) transforms the typed ``RecitationState`` at render
    time, before it is bounded: Waypoint supplies a node's immutable plan snapshot, next action, and
    unresolved approval. It must be a pure function of the state it receives (no clock, random value,
    or environment read) so replay re-renders the same tail. With no hook the tail, hashes, and
    PrefixLint results are exactly the earlier ones.
    """

    strategy = "prefix_stable"
    version = __version__

    def __init__(
        self,
        config: ContextConfig,
        renderer: SpanRenderer,
        *,
        plan: Sequence[PlanItem] = (),
        fingerprint_store: FingerprintStore | None = None,
        checkpoint_key: str | None = None,
        observations: ObservationShaper | None = None,
        compaction: CompactionEngine | None = None,
        memory: MemorySession | None = None,
        checkpointer: Any = None,
        recitation_hook: Callable[[RecitationState], RecitationState] | None = None,
    ) -> None:
        if config.strategy != self.strategy:
            raise ValueError(f"PrefixStableSession needs strategy {self.strategy!r}, not {config.strategy!r}")
        self._init_shaping(observations, config.observations)
        self._init_memory(memory, config.memory)
        # Part 6: a tidemark.session.SessionCheckpointer (runtime only, never identity): writes logical
        # checkpoints at safe boundaries and checks them while a resume replays its recorded prefix.
        self.checkpointer = checkpointer
        expected = compaction.config.as_dict() if compaction is not None else None
        if (dict(config.compaction) if config.compaction is not None else None) != expected:
            raise ValueError("ContextConfig.compaction must equal the compaction engine's CompactionConfig.as_dict()")
        self.compaction = compaction
        self.config = config
        self.assembler = ContextAssembler(renderer)
        self.renderer = renderer
        self.plan = tuple(plan)
        self.recitation_hook = recitation_hook
        self.store = fingerprint_store
        self.checkpoint_key = checkpoint_key
        self.state: ContextState | None = None
        self._consumed = 0
        self._tools_sha256: str | None = None
        self.last_table: dict[str, Any] | None = None
        # Part 4: where the current epoch began, the last attempt's step, and this step's failed hard attempt.
        self._epoch_start_seq = 0
        self._last_attempt_step: int | None = None
        self._failed_hard: tuple[int, str] | None = None
        self._assembled: tuple[tuple[Any, ...], tuple[ContextState, AssembledPrompt, Any, RecitationState]] | None = None

    def identity(self) -> dict[str, Any]:
        return self.config.as_dict()

    def safe_boundary(self, call: CompactionCall) -> None:
        """Part 6: a logical checkpoint at a safe boundary (after any compaction, before the render)."""
        if self.checkpointer is not None:
            self.checkpointer.boundary(self, call)

    def shape_result(self, source: ObservationSource) -> ShapedObservation:
        """Part 3's shaping, then (with memory tools) the observation's ``source_ref``."""
        return self.memory_shape(source, super().shape_result(source))

    def execution_context(self, environment: CallEnvironment) -> ToolExecutionContext | None:
        """The blob view (part 3) and, for a memory tool, the call's memory resource (part 6)."""
        memory = self.memory_call(environment)
        if memory is None:
            return super().execution_context(environment)
        blobs = self.observations.blobs() if self.observations is not None else None
        namespace = self.observations.namespace if self.observations is not None else None
        return ToolExecutionContext.for_call(environment, namespace=namespace, blobs=blobs, memory=memory)

    def shape_observation(self, message: Mapping[str, Any], *, step: int) -> dict[str, Any]:
        """Without a shaper, observations stay as they arrived (``shape_result`` shapes them once, at arrival)."""
        return dict(message)

    def backend_timings(self, turn: ModelTurn, rendered: RenderedContext) -> dict[str, Any]:
        return backend_timing_fields(turn.metrics, rendered.rendered_prompt_tokens, self.config.cache_semantics)

    def validate(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Check a configuration before an episode starts; raises ``BudgetConfigError`` or ``SegmentError``."""
        state, _ = initial_state(messages, tools, initial_count=len(messages), pinned_memory=self.config.pinned_memory)
        self._check_allowed(state.frozen_tools)
        assembled = self.assembler.render(state)
        tokens = assembled.segment_tokens or {}
        check_static(self.config, tokens.get(FROZEN), tokens.get(PINNED))
        return {"frozen_tokens": tokens.get(FROZEN), "pinned_tokens": tokens.get(PINNED), "total": assembled.total}

    def _check_allowed(self, tools: Sequence[Mapping[str, Any]]) -> None:
        allowed = self.config.allowed_tool_names
        if allowed is not None and set(allowed) - set(tool_names(tools)):
            raise SegmentError(f"allowed_tool_names names unknown tools: {sorted(set(allowed) - set(tool_names(tools)))}")

    def _recitation(self, step: int, budget_state: Mapping[str, Any] | None, base: ContextState | None = None) -> RecitationState:
        base = base if base is not None else self.state
        previous = base.previous if base is not None else None
        remaining = None
        if budget_state is not None and budget_state.get("max_steps") is not None:
            remaining = max(0, int(budget_state["max_steps"]) - int(budget_state.get("steps", step)))
        recitation = RecitationState(
            current_plan_items=self.plan,
            completed_step_count=int(budget_state.get("steps", step)) if budget_state else step,
            prompt_tokens_used=len(previous.token_ids) if previous is not None else None,
            remaining_step_budget=remaining,
            open_blob_handles=self.open_blob_handles,
        )
        if self.recitation_hook is None:
            return recitation
        transformed = self.recitation_hook(recitation)
        if not isinstance(transformed, RecitationState):
            raise TypeError("a recitation hook returns a RecitationState")
        return transformed

    def _exhausted(self, detail: str, transitions: tuple[dict[str, Any], ...] = ()) -> RenderedContext:
        return RenderedContext(messages=(), tools=(), strategy=self.strategy, status=CONTEXT_BUDGET_EXHAUSTED,
                               detail=detail, max_tokens=self.config.max_tokens, transitions=transitions)

    def render(
        self,
        history: Sequence[Mapping[str, Any]],
        *,
        step: int,
        tools: Sequence[Mapping[str, Any]],
        tool_choice: str | dict[str, Any] = "auto",
        initial_count: int = 0,
        seqs: Sequence[int | None] | None = None,
        budget_state: Mapping[str, Any] | None = None,
    ) -> RenderedContext:
        transitions: list[dict[str, Any]] = []
        retrievals: tuple[dict[str, Any], ...] = ()
        epoch_before = self.state.epoch if self.state is not None else 0
        try:
            if self.state is None:
                # Part 6: the task request's ref and the session-start retrieval join the pinned block once.
                memory_items, retrievals = self.memory_pinned()
                self.state, self._consumed = initial_state(
                    history, tools, initial_count=initial_count, pinned_memory=(*self.config.pinned_memory, *memory_items),
                    seqs=seqs,
                )
                self._tools_sha256 = tools_sha256(freeze_tools(tools))
                self._check_allowed(self.state.frozen_tools)
                transitions.append(self._transition("start", epoch_before, list(seqs or ()), "opening messages"))
            else:
                if tools_sha256(freeze_tools(tools)) != self._tools_sha256:
                    return self._exhausted("the tool list changed mid-session; the frozen list cannot change")
                new = history[self._consumed:]
                if new:
                    new_seqs = list(seqs[self._consumed:]) if seqs is not None else None
                    self.state = self.state.append(new, new_seqs)
                    self._consumed = len(history)
                    transitions.append(self._transition("append", epoch_before, new_seqs or [],
                                                        f"{len(new)} history message(s) appended"))
        except SegmentError as exc:
            return self._exhausted(f"configuration: {exc}")
        state, assembled, table, recitation = self._assemble(self.state, step, budget_state)
        if self.config.cap(FROZEN) is not None and table.segment(FROZEN).used is not None:
            try:
                check_static(self.config, table.segment(FROZEN).used)
            except BudgetConfigError as exc:
                return self._exhausted(f"configuration: {exc}", tuple(transitions))
        result = lint(state.previous, assembled.fingerprint)
        self.state = state.with_previous(assembled.fingerprint)
        self.last_table = table.as_dict()
        if self.store is not None and self.checkpoint_key is not None:
            self.store.save(self.checkpoint_key, assembled.fingerprint)
        detail = "; ".join(table.reasons) if table.decision == EXHAUSTED else None
        error_code = None
        if table.decision == EXHAUSTED and self._failed_hard is not None and self._failed_hard[0] == step:
            failure = self._failed_hard[1]
            error_code = "compaction_budget_exhausted" if failure == "compaction_budget_exhausted" else "compaction_failed"
            detail = f"compaction failed at the hard limit ({failure}); {detail}"
        rendered = RenderedContext(
            messages=assembled.messages,
            tools=assembled.tools,
            strategy=self.strategy,
            status=CONTEXT_BUDGET_EXHAUSTED if table.decision == EXHAUSTED else "ok",
            detail=detail,
            error_code=error_code,
            epoch_start_seq=self._epoch_start_seq,
            epoch=state.epoch,
            prompt_sha256=assembled.spans.text_sha256,
            prompt_token_ids_sha256=_ids_sha256(assembled.spans.token_ids),
            rendered_prompt_tokens=assembled.total,
            segment_budgets=table.budgets(self.config),
            segment_tokens=table.tokens(),
            max_tokens=self.config.max_tokens,
            slot_headroom=table.hard_headroom,
            recitation_sha256=recitation.sha256(),
            compaction_pending=table.decision == COMPACTION_PENDING,
            prefix=result.fields(),
            transitions=tuple(transitions),
            allowed_tool_names=self.config.allowed_tool_names,
            lint={"spans": assembled.spans.status} if assembled.spans.status != SPANS_OK else {},
            memory_retrievals=retrievals,
        )
        return rendered

    def _assemble(self, base: ContextState, step: int, budget_state: Mapping[str, Any] | None,
                  ) -> tuple[ContextState, AssembledPrompt, Any, RecitationState]:
        """Rebuild the tail for ``base``, bound it to its cap by exact token span, render, and evaluate budgets.

        Pure in its inputs (the state, its previous fingerprint, the step, and the budget numbers), so the
        result is reused when ``prepare_compaction`` already assembled the same state this step.
        """
        key = (base.sha256(), base.previous.prompt_sha256 if base.previous is not None else None, step,
               json.dumps(budget_state, sort_keys=True, default=str))
        if self._assembled is not None and self._assembled[0] == key:
            return self._assembled[1]
        recitation = self._recitation(step, budget_state, base)
        cap = self.config.cap(TAIL)
        cache: dict[str, Any] = {}

        def fits(candidate: RecitationState) -> bool:
            assembled = self.assembler.render(base.with_recitation(candidate))
            cache["last"] = assembled
            tail = (assembled.segment_tokens or {}).get(TAIL)
            return cap is None or tail is None or tail <= cap

        recitation, _evicted = bound(
            recitation, max_items=self.config.recitation_setting("max_items"),
            max_item_chars=self.config.recitation_setting("max_item_chars"),
            max_handles=self.config.recitation_setting("max_handles"), fits=fits,
        )
        state = base.with_recitation(recitation)
        assembled = cache.get("last")
        if assembled is None or assembled.fingerprint.segment_hashes != state.segment_hashes():
            assembled = self.assembler.render(state)
        table = evaluate(self.config, assembled.total, assembled.segment_tokens,
                         (assembled.segment_tokens or {}).get("generation_prompt"))
        self._assembled = (key, (state, assembled, table, recitation))
        return state, assembled, table, recitation

    # Part 4: compaction at a safe boundary

    def prepare_compaction(self, call: CompactionCall) -> PreparedCompaction | None:
        """Decide whether a compaction is due and run it without changing the session (see ``steadyhand.context``).

        Due when the exact next render passes the hard limit (``hard``) or the soft limit or the recent
        segment's cap (``soft``, at most once every ``min_steps_between_attempts`` steps), or at a step in
        ``force_at_steps`` (``scheduled``). Whole turns before the newest ``keep_recent_turns`` are compacted.
        """
        engine = self.compaction
        if engine is None or self.state is None or tools_sha256(freeze_tools(call.tools)) != self._tools_sha256:
            return None
        config = engine.config
        step = call.step
        new = list(call.history[self._consumed:])
        new_seqs = list(call.seqs[self._consumed:]) if call.seqs is not None else None
        tentative = self.state.append(new, new_seqs) if new else self.state
        _, _, table, recitation = self._assemble(tentative, step, call.budget_state)
        if table.total > table.hard_limit:
            trigger = "hard"
        elif table.decision == COMPACTION_PENDING:
            trigger = "soft"
        elif step in config.force_at_steps:
            trigger = "scheduled"
        else:
            return None
        if trigger == "soft" and step in config.force_at_steps:
            trigger = "scheduled"
        if trigger == "soft" and self._last_attempt_step is not None and (
                step - self._last_attempt_step < config.min_steps_between_attempts):
            return None
        records = {int(record["seq"]): record for record in call.journal}
        lineage = Lineage.from_records(list(records.values()), call.episode_id)
        selected = select_range(tentative.recent, tentative.recent_seqs, keep_recent_turns=config.keep_recent_turns,
                                source_start_seq=lineage.next_source_start, last_seq=max(records))
        if selected is None:
            return None
        epoch_before = tentative.epoch
        seen = {int(seq): str(message.get("content") or "") for message, seq in zip(tentative.recent, tentative.recent_seqs)
                if message.get("role") == "tool" and seq is not None}
        caps = [config.summary_token_cap] + ([self.config.cap(SUMMARY)] if self.config.cap(SUMMARY) is not None else [])

        def after(summary: Mapping[str, Any] | None) -> ContextState:
            """The state a commit would leave (the event's ``state_sha256`` describes exactly this state)."""
            return tentative.advance_epoch(summary, selected.keep_from) if summary is not None else tentative

        def fits(summary: Mapping[str, Any]) -> bool:
            """Segment 2 within its cap and the exact post-compaction prompt within the hard limit."""
            assembled = self.assembler.render(after(summary).with_recitation(recitation))
            tokens = (assembled.segment_tokens or {}).get(SUMMARY)
            if tokens is None:
                message = summary_message(epoch_before + 1, summary)
                tokens = len(self.renderer.tokenizer.encode(str(message["content"]))) if message is not None else 0
            return tokens <= min(caps) and assembled.total <= self.config.prompt_limit

        result = engine.compact(CompactionInputs(
            episode_id=call.episode_id, step=step, trigger=trigger, records=records, charter=tentative.task_charter,
            previous_summary=tentative.summary, epoch_before=epoch_before, compaction_range=selected, lineage=lineage,
            seen_contents=seen, context_config_sha256=self.config.sha256(), fits=fits,
            state_sha256=lambda summary: after(summary).sha256(), verifying=call.verifying, owner=call.episode_id,
            journal=list(records.values()),
        ))
        before: list[dict[str, Any]] = []
        if new:
            before.append(self._transition("append", epoch_before, new_seqs or [], f"{len(new)} history message(s) appended",
                                           state=tentative))
        consumed = len(call.history)
        if result.committed:
            assert result.accepted_summary is not None
            committed = after(result.accepted_summary)
            epoch = self._transition(
                "epoch", epoch_before, [], f"compaction {result.event['epoch_id']} replaced seqs "
                f"{selected.source_start_seq}-{selected.compacted_through_seq}", state=committed,
                dropped=selected.dropped_seqs,
            )

            def commit(seq: int) -> None:
                self.state, self._consumed, self._epoch_start_seq = committed, consumed, seq
                self._last_attempt_step, self._failed_hard = step, None

            return PreparedCompaction(result.event, commit, tuple(before), (epoch,))

        def keep(seq: int) -> None:
            self.state, self._consumed, self._last_attempt_step = tentative, consumed, step
            self._failed_hard = (step, str(result.failure)) if trigger == "hard" else None

        return PreparedCompaction(result.event, keep, tuple(before), ())

    def check_journal(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Verify referenced blobs, then load the recorded compactions (artifacts read-only, hash-verified).

        A finished journal is a replay: every compaction must come from the recording. An unfinished one is a
        resume: the recorded compactions are served first, then the live compactor takes over.
        """
        super().check_journal(records)
        self.memory_check_journal(records)
        recorded = [record for record in records if record.get("event") == "compaction"]
        if self.compaction is None:
            if recorded:
                raise ReplayMismatch("This journal has compactions; the session has no compaction engine", field="event")
            return
        engine = self.compaction
        attempts = recorded_attempts(records, engine.store, engine.config.artifact_namespace)
        finished = bool(records) and records[-1].get("event") == "episode_finished"
        engine.load_recorded(attempts, live_allowed=not finished)

    def _transition(self, kind: str, epoch_before: int, seqs: Sequence[int | None], reason: str, *,
                    state: ContextState | None = None, dropped: Sequence[int] = ()) -> dict[str, Any]:
        state = state if state is not None else self.state
        assert state is not None
        known = [seq for seq in state.recent_seqs if seq is not None]
        appended = sorted({seq for seq in seqs if seq is not None})
        return {
            "transition": kind, "epoch_before": epoch_before, "epoch_after": state.epoch,
            "history_start_seq": min(known) if known else (min(appended) if appended else None),
            "history_end_seq": max(known) if known else (max(appended) if appended else None),
            "appended_seqs": appended, "dropped_seqs": sorted(set(dropped)), "reason": reason,
            "state_sha256": state.sha256(),
        }

    def performance(self) -> dict[str, Any]:
        """Volatile overhead counters (never journaled, never KV-cache hits)."""
        performance = self.renderer.performance()
        if self.compaction is not None:
            performance["compaction"] = {"metrics": dict(self.compaction.metrics), "timings": list(self.compaction.timings)}
        return performance


def _ids_sha256(ids: Sequence[int]) -> str:
    return canonical_hash(list(ids))


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


__all__ = [
    "AssembledPrompt", "ContextAssembler", "ContextState", "PrefixStableSession", "PromptTemplate", "SpanRenderer",
    "initial_state", "prompt_sha256",
]
