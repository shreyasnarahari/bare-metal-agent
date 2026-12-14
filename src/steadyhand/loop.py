"""The episode loop: a control loop around the model.

The controller owns the ``while`` condition. Before each model call it checks
the budgets; after each call the loop classifies the turn and feeds the right
event to the state machine. Every returned call is validated, then shown to
the repeated-call guard, then executed only if both allow it. A blocked call
never touches the store. A turn that sends an already-blocked call again
escalates before any of its calls run.

After a call runs (or fails validation), the recovery strategy decides what the
model sees: the typed observation, a policy-layer retry, a verified write, an
alternative tool, or an escalation. A successful result that fails a sanity
check stops the rest of that turn's writes.

With Bulkhead (``security=``), a valid call that the guard lets through is then
authorized by ``SecurityGate`` before its fault slot is reserved or anything
runs: validate -> guard -> authorize -> injector -> handler. A denied call gets
a non-retryable ``permission_denied`` observation and the episode continues; a
call that needs approval gets ``permission_required`` and the episode
escalates at that call. The executor is wrapped in ``SecuredExecutor``, so
every recovery retry, verify probe, and switch is authorized on its own.

Taint is applied right after each result is journaled, in call order, before
the next call is decided; a message whose calls could reach a sensitive sink
runs sequentially, so an untrusted read cannot be outrun by a sensitive write
in the same message.

Several reads in one assistant message run together on a small per-episode
pool (at most 4 threads). Validation, the guard, policy decisions, and fault
indexes are settled in call order first, and results are journaled in call
order afterwards, so replay stays exact. A message that contains any write,
or (with Bulkhead) any call with a sink or egress, runs sequentially, so a
later call is always decided after the earlier results are in.

Every model request goes through ``steadyhand.context.ModelSeam``. Without
``context=`` that is exactly the old path. With a Tidemark ``ContextSession``,
the session renders the request messages (agent turns, parse-error follow-ups,
and the final paraphrase alike), owns the slot-headroom check on real
rendered tokens instead of the controller's "history only grows" estimate,
and sees each tool message before it joins the history.

With a session, each call's observation is finished in this order: journal
the raw ``tool_result`` (its seq is the source), let the session shape the
message once (persisting any blob and journaling ``observation_shaped``),
append the shaped message, then apply taint from the raw result and its seq.
The next call is decided only after that. Without a session the order and
bytes are the old ones. A session may also give handlers that ask for them
(``read_blob``) trusted execution resources, built here in call order.

Endings: ``done`` (visible text), ``budget_exhausted``, ``escalated``, or
``aborted`` (backend, request, truncation, ``context_budget_exhausted``, or cancellation). For the two
controller endings, ``final_content`` is rendered from the journal records,
so reading the journal back reproduces it.

Guards (Telltale part 3, opt-in, ``guards=``, only with a Bulkhead guard
policy) add advisory checks without a second loop: the user-input checks
start just before the first model request (overlapping its prefill) and are
settled right after that turn is recorded, before any of its calls is
authorized or its text released; an untrusted tool result is checked after
its raw ``tool_result`` is journaled and before it is shaped or taints the
episode (its ``guard_decision`` follows any ``observation_shaped``); the final
text is held until the output guards answer and is released redacted, or
withheld (the episode escalates; the raw model turn stays in the journal).
``guards=None`` is the legacy path, byte for byte.

Telltale (opt-in, ``tracing=``) opens an ``invoke_agent`` span for the episode,
a ``chat`` span per model request (through the seam), an ``execute_tool`` span
per call (from its plan to its journaled result, with Bulkhead's decision as a
``telltale.policy`` child), and one attempt span per executor run, so policy
retries are sibling spans. It binds the journal's correlation provider, so
every record names the span it was written in. Decision order, observations,
and journal bytes without tracing are unchanged; ``tracing=None`` is the
legacy path.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from .context import (
    CONTEXT_BUDGET_EXHAUSTED,
    CallEnvironment,
    ContextSession,
    JournalView,
    ModelSeam,
    journal_handler_events,
)
from .controller import (
    DEFAULT_GUARD_LIMIT,
    Budgets,
    EpisodeController,
    GuardDecision,
    has_visible_character,
    repeated_call_observation,
)
from .executor import SequentialExecutor
from .faults import FaultInjector, FaultSchedule
from .idempotency import idempotency_key
from .journal import EpisodeJournal, ReplayMismatch
from .messages import PARAPHRASE_REQUEST, render_final_message
from .policy import Effect
from .recovery import RecoveryBudget, RecoveryContext, RecoveryStrategy, TypedHint, apply_recovery
from .registry import SteadyhandRegistry
from .security import Authorization, BackendRunner, SecuredExecutor, SecurityConfig, SecurityGate
from .store import Store
from .types import (
    EpisodeResult,
    EpisodeStatus,
    ModelClient,
    ModelTurn,
    ToolCall,
    ToolResult,
    TurnKind,
    observation_content,
)
from .validate import Verdict, parse_error_observation, suspicious_result_observation, validate_call

if TYPE_CHECKING:
    from bulkhead.replay import ExecutionBackend

MAX_PARALLEL_READS = 4  # read-only calls in one message share at most this many threads
# What the model sees for a write that was skipped because an earlier result looked wrong.
SKIPPED_WRITE_HINT = (
    "Not run: an earlier result in this turn failed a consistency check. Re-check with the read tools before writing."
)


def observation_message(call: ToolCall, result: ToolResult) -> dict[str, Any]:
    """The ``tool`` message that answers ``call`` in the conversation history."""
    return {"role": "tool", "tool_call_id": call.id, "content": result.content()}


@dataclass
class _Episode:
    """The per-episode objects every call needs. Never shared between episodes."""

    registry: SteadyhandRegistry
    store: Store
    executor: SequentialExecutor
    controller: EpisodeController
    journal: EpisodeJournal
    injector: FaultInjector | None
    strategy: RecoveryStrategy
    budget: RecoveryBudget
    sleep: Callable[[float], None]
    history: list[dict[str, Any]]
    security: SecurityGate | None = None
    seam: ModelSeam | None = None
    tracing: Any = None
    guards: Any = None  # Telltale part 3: this episode's guard session (EpisodeGuards); None without guards


@dataclass
class _Plan:
    """What was decided about one call before it runs: validation, guard, policy, idempotency key, fault slot."""

    call: ToolCall
    verdict: Verdict
    decision: GuardDecision
    key: str | None = None
    call_index: int | None = None
    skipped: bool = False
    authorization: Authorization | None = None  # Bulkhead's decision; None when Bulkhead is off
    execution_context: Any = None  # trusted resources from the context session (read_blob); None otherwise
    trace: Any = None  # the call's execute_tool span (Telltale tracing only)
    result: ToolResult | None = None  # what the model was shown (set by _finish_call)

    @property
    def refused(self) -> bool:
        """Bulkhead denied the call or asked for approval."""
        return self.authorization is not None and not self.authorization.allowed

    @property
    def runnable(self) -> bool:
        return self.verdict.ok and not self.decision.blocked and not self.skipped and not self.refused


def run_episode(
    client: ModelClient,
    registry: SteadyhandRegistry,
    store: Store,
    messages: Sequence[Mapping[str, Any]],
    *,
    journal: EpisodeJournal,
    budgets: Budgets | None = None,
    executor: SequentialExecutor | None = None,
    guard_limit: int = DEFAULT_GUARD_LIMIT,
    clock: Callable[[], float] = time.monotonic,
    cancel: threading.Event | None = None,
    paraphrase_final: bool = False,
    faults: FaultSchedule | None = None,
    recovery: RecoveryStrategy | None = None,
    sleep: Callable[[float], None] = time.sleep,
    security: SecurityConfig | None = None,
    parent_episode_id: str | None = None,
    backend: ExecutionBackend | None = None,
    context: ContextSession | None = None,
    tracing: Any = None,
    guards: Any = None,
) -> EpisodeResult:
    """Run one episode against ``store``, which the episode owns and mutates.

    ``steps`` counts model turns that requested tools or failed to parse. A
    final text turn ends the episode without counting as a step, and its
    assistant message is appended to the returned ``messages``.

    ``paraphrase_final`` asks the model for one ``tool_choice="none"`` sentence
    after ``budget_exhausted`` or ``escalated``. It is off by default; the
    controller's template is then the final content and no extra call is made.

    ``faults`` injects that schedule's tool-side faults. Each episode gets its
    own injector, so per-tool call indexes always start at 0.

    ``recovery`` picks the strategy (default ``typed_hint``). ``sleep`` is how
    policy backoff waits; tests and replay pass one that does not sleep.

    ``security`` turns on Bulkhead's policy gate for every call;
    ``parent_episode_id`` marks an approved retry (its grants bind to that parent).
    ``backend`` runs the calls that must never run in-process (exec, sandboxed, network, or
    filesystem tools); its tier must be one of the configuration's available tiers.

    ``context`` (a Tidemark ``ContextSession``, one per episode) chooses the messages each model
    request sends and adds ``context_render``/``backend_timings`` events. ``None`` changes nothing.

    ``tracing`` (a Telltale ``SteadyhandTracing``) adds spans and the journal's correlation block (module
    docstring). ``None`` changes nothing.

    ``guards`` (a Telltale ``GuardGateway``) needs ``security`` with a ``guard_policy`` naming that gateway, and
    such a policy needs ``guards`` (module docstring). ``None`` changes nothing.
    """
    if (parent_episode_id is not None or backend is not None) and security is None:
        raise ValueError("Only a Bulkhead-secured episode can have a parent episode or a backend")
    if security is not None and backend is not None and backend.identity.tier not in security.available_tiers:
        raise ValueError("The backend's tier is not among the configuration's available tiers")
    if security is not None and security.available_tiers and backend is None:
        raise ValueError("Available sandbox tiers need a backend to run them")
    if (guards is not None) != (security is not None and security.guard_policy is not None):
        raise ValueError("A guard gateway needs Bulkhead with a guard policy, and a guard policy needs its gateway")
    budgets = budgets or Budgets()
    executor = executor or SequentialExecutor()
    strategy = recovery or TypedHint()
    settings = client.settings()
    controller = EpisodeController(
        budgets,
        guard_limit=guard_limit,
        clock=clock,
        # A context session checks slot headroom on the exact rendered prompt, which may shrink.
        slot_context=settings.get("slot_context") if context is None else None,
        max_tokens=settings.get("max_tokens"),
    )
    history = deepcopy([dict(message) for message in messages])
    gate = None
    if security is not None:
        gate = SecurityGate(
            security,
            registry,
            journal=journal,
            episode_id=journal.episode_id,
            parent_episode_id=parent_episode_id,
            step=lambda: controller.steps,
            backend_identity=backend.identity if backend is not None else None,
        )
        # Every call the episode makes, recovery's included, goes through the gate first.
        executor = SecuredExecutor(executor, gate, BackendRunner(backend, gate) if backend is not None else None)
    if tracing is not None:
        # Every record names the span it was written in; every executor run is an attempt span.
        tracing.bind(journal)
        executor = tracing.wrap_executor(executor)
        if gate is not None:
            gate.tracing = tracing
    session = None
    if guards is not None:
        session = guards.episode(journal, gate, step=lambda: controller.steps, tracing=tracing,
                                 secrets=getattr(journal, "secrets", ()))
    seam = ModelSeam(
        client, journal, context=context, initial_count=len(history),
        budget_state=lambda: {
            "steps": controller.steps, "max_steps": budgets.max_steps,
            "prompt_tokens": controller.prompt_tokens, "max_prompt_tokens": budgets.max_prompt_tokens,
            "completion_tokens": controller.completion_tokens, "max_completion_tokens": budgets.max_completion_tokens,
        },
        # Automatic memory retrieval (Tidemark part 6) taints the episode before the next authorization.
        taint=(lambda: gate.taint.value) if gate is not None else None,
        on_untrusted=(lambda seq: gate.observe_source(f"retrieval-{seq}", "memory_retrieval", seq)) if gate is not None else None,
        tracing=tracing,
    )
    episode = _Episode(
        registry=registry,
        store=store,
        executor=executor,
        controller=controller,
        journal=journal,
        injector=FaultInjector(faults) if faults is not None else None,
        strategy=strategy,
        budget=RecoveryBudget(),
        sleep=sleep,
        history=history,
        security=gate,
        seam=seam,
        tracing=tracing,
        guards=session,
    )
    tools = registry.schemas()
    final_content: str | None = None
    agent_scope = tracing.begin_agent(journal.episode_id, settings) if tracing is not None else None

    # The first journal record pins everything replay must match: settings, store, tools, policies.
    try:
        journal.episode_started(
            settings=settings,
            fixture_sha256=store.fixture_sha256,
            store_sha256=store.snapshot_sha256(),
            budgets=budgets.as_dict(),
            guard_limit=guard_limit,
            paraphrase_final=paraphrase_final,
            tool_names=registry.names(),
            schema_sha256=registry.schemas_sha256(),
            policy_sha256=registry.policies_sha256(),
            messages=history,
            recovery_policy=strategy.name,
            bulkhead=gate.summary() if gate is not None else None,
            context=seam.summary(),
        )
    except BaseException as exc:
        if agent_scope is not None:
            tracing.end_agent(agent_scope, exc=exc)
        raise
    try:
        while controller.running:
            # 1. Stop before calling the model if the run was cancelled or a budget is used up.
            if cancel is not None and cancel.is_set():
                controller.cancel()
                break
            check = controller.check_budgets()
            journal.budget_checked(step=controller.steps, check=check.as_dict())
            if check.exhausted is not None:
                controller.exhaust()
                break
            if check.slot_overflow is not None:
                controller.abort("completion_truncated", check.slot_overflow)
                break

            # 2. One model turn through the seam. Call ids are numbered by step, so replay sees the same ids.
            #    Guards: the user-input checks start now, overlapping the first request's prefill.
            if session is not None:
                session.start_input(history)
            call = seam.call(history, tools, step=controller.steps)
            if call.exhausted:
                assert call.rendered is not None
                # A failed compaction at the hard limit names itself (compaction_failed, compaction_budget_exhausted).
                controller.abort(call.rendered.error_code or CONTEXT_BUDGET_EXHAUSTED, call.rendered.detail)
                break
            assert call.turn is not None
            turn = _visible_or_parse_error(call.turn.with_call_ids(controller.steps))
            controller.record_usage(turn)
            seam.record(call, turn, step=controller.steps)
            if session is not None:
                session.settle_input()  # before anything this turn produced is authorized or released

            # 3. Classify the turn: text ends the episode; a fatal error aborts it; a parse error
            #    becomes an observation the model can fix on its next step.
            if turn.kind is TurnKind.TEXT:
                released, withheld = turn.content, None
                if session is not None:
                    released, withheld = session.final_output(_task_prompt(messages), turn.content or "",
                                                              _last_seq(journal, "model_turn"))
                history.append(turn.assistant_message or {"role": "assistant", "content": turn.content})
                if withheld is not None:
                    journal.escalated(step=controller.steps, reason=withheld)
                    controller.escalate(withheld)
                    break
                final_content = released
                controller.answer()
                break
            if turn.kind is TurnKind.FATAL_ERROR:
                controller.abort(turn.error_code or "fatal_error", turn.error_message)
                break
            if turn.kind is TurnKind.PARSE_ERROR:
                observation = parse_error_observation(turn).as_dict()
                message = {"role": "user", "content": observation_content(observation)}
                history.append(message)
                journal.observation(step=controller.steps, message=message, observation=observation)
                controller.finish_step()
                continue

            # 4. Tool calls: escalate a resend of a blocked call, otherwise run the turn's calls.
            history.append(turn.assistant_message)
            if _escalate_repeat(turn, controller, journal):
                break
            reason = _run_tool_turn(turn.tool_calls, episode)
            if reason is not None:
                journal.escalated(step=controller.steps, reason=reason)
                controller.escalate(reason)
                break
            controller.finish_step()

        # Controller endings get a final message rendered from the journal (optionally paraphrased).
        status = controller.state
        if status in (EpisodeStatus.BUDGET_EXHAUSTED, EpisodeStatus.ESCALATED):
            final_content = render_final_message(status, journal.records)
            if paraphrase_final and final_content is not None:
                final_content = _paraphrase(seam, history, tools, final_content, controller, journal, session)
    except BaseException as exc:
        # A replay mismatch is the result, not a crash to journal. Otherwise record
        # the crash, without letting a second failure hide the first.
        if not isinstance(exc, ReplayMismatch):
            try:
                journal.episode_finished(
                    status=EpisodeStatus.ABORTED,
                    steps=controller.steps,
                    final_content=None,
                    prompt_tokens=controller.prompt_tokens,
                    completion_tokens=controller.completion_tokens,
                    error_code="internal_error",
                    store_sha256=store.snapshot_sha256(),
                )
            except ReplayMismatch:
                pass
        if agent_scope is not None:
            tracing.end_agent(agent_scope, exc=exc)
        raise

    try:
        journal.episode_finished(
            status=status,
            steps=controller.steps,
            final_content=final_content,
            prompt_tokens=controller.prompt_tokens,
            completion_tokens=controller.completion_tokens,
            error_code=controller.error_code,
            error_message=controller.error_message,
            store_sha256=store.snapshot_sha256(),
        )
    except BaseException as exc:
        if agent_scope is not None:
            tracing.end_agent(agent_scope, exc=exc)
        raise
    if agent_scope is not None:
        tracing.end_agent(agent_scope, status=status, error_code=controller.error_code)
    return EpisodeResult(
        status=status,
        messages=history,
        steps=controller.steps,
        final_content=final_content,
        prompt_tokens=controller.prompt_tokens,
        completion_tokens=controller.completion_tokens,
        journal_path=journal.path,
        episode_id=journal.episode_id,
        error_code=controller.error_code,
    )


def _visible_or_parse_error(turn: ModelTurn) -> ModelTurn:
    """``done`` needs a visible character. Whitespace-only text is a parse error."""
    if turn.kind is TurnKind.TEXT and not has_visible_character(turn.content):
        return replace(
            turn,
            kind=TurnKind.PARSE_ERROR,
            assistant_message=None,
            error_code="empty_model_response",
            error_message="The assistant message has no visible character",
            raw_output=turn.content,
        )
    return turn


def _escalate_repeat(turn: ModelTurn, controller: EpisodeController, journal: EpisodeJournal) -> bool:
    """Escalate, before running anything, when the turn resends a call the guard already blocked."""
    guard = controller.guard
    repeated = next((call for call in turn.tool_calls if guard.is_blocked(call)), None)
    if repeated is None:
        return False
    decision = guard.observe(repeated)
    last_outcome = guard.last_outcome(decision.key)
    journal.guard_tripped(
        step=controller.steps,
        action="escalate",
        tool=repeated.name,
        tool_call_id=repeated.id,
        arguments=repeated.arguments,
        call_hash=decision.key,
        count=decision.count,
        limit=decision.limit,
        last_outcome=last_outcome,
    )
    controller.escalate_repeat(
        f"{repeated.name} was sent again with the same arguments after a repeated_call observation"
    )
    return True


def _run_tool_turn(calls: Sequence[ToolCall], episode: _Episode) -> str | None:
    """Run one assistant message's calls. Returns an escalation reason, or None to keep going."""
    registry, gate = episode.registry, episode.security
    # Only a message made entirely of reads runs in parallel; any write makes it sequential, and
    # so does (with Bulkhead) any call with a sink or egress, so later calls see earlier results.
    parallel = len(calls) > 1 and all(
        call.name in registry
        and registry.policy(call.name).effect is Effect.READ
        and (gate is None or gate.batchable(call, registry))
        for call in calls
    )
    if parallel:
        # Plan in call order first (validation, guard, policy decision, fault slots), run
        # concurrently, then finish (recover and journal) in call order again, so the journal does
        # not depend on timing. The episode escalates at an ASK, so nothing after it is planned.
        plans = []
        for call in calls:
            plans.append(_plan(call, episode, reserve_fault_index=True))
            if plans[-1].refused and plans[-1].authorization.asks:  # type: ignore[union-attr]
                break
        width = min(MAX_PARALLEL_READS, len(plans))
        with ThreadPoolExecutor(max_workers=width, thread_name_prefix="steadyhand-read") as pool:
            futures = [pool.submit(_first_attempt, plan, episode) if plan.runnable else None for plan in plans]
            firsts = [future.result() if future is not None else None for future in futures]
        for plan, first in zip(plans, firsts):
            reason, _ = _finish(plan, first, episode)
            if reason is not None:
                return reason
        return None

    # Sequential: once a result fails a sanity check, the turn's remaining writes are skipped.
    skip_writes = False
    for call in calls:
        plan = _plan(call, episode, reserve_fault_index=False, skip=skip_writes and _is_write(call, registry))
        first = _first_attempt(plan, episode) if plan.runnable else None
        reason, suspicious = _finish(plan, first, episode)
        if reason is not None:
            return reason
        skip_writes = skip_writes or suspicious
    return None


def _plan(call: ToolCall, episode: _Episode, *, reserve_fault_index: bool, skip: bool = False) -> _Plan:
    """Validate the call, show it to the guard, and (with Bulkhead) authorize it; for a runnable
    call, add its key and fault slot.

    ``skip`` marks a write skipped after a suspicious result; it is never authorized. Writes get
    an idempotency key when the strategy uses keyed writes. Parallel reads reserve their fault
    index now, in call order, because they may finish in any order. A refused call never
    reserves one, so the injector cannot see it.
    """
    verdict = validate_call(call, episode.registry, episode.store)
    decision = episode.controller.guard.observe(call)
    plan = _Plan(call=call, verdict=verdict, decision=decision)
    if episode.tracing is not None:
        plan.trace = episode.tracing.begin_tool_call(call, step=episode.controller.steps)
    if not plan.runnable:
        return plan
    if skip:
        plan.skipped = True
        return plan
    if episode.security is not None:
        if plan.trace is not None:
            with episode.tracing.use(plan.trace):
                plan.authorization = episode.security.authorize(call, episode.registry, via="model")
        else:
            plan.authorization = episode.security.authorize(call, episode.registry, via="model")
        if not plan.runnable:
            return plan
    if episode.strategy.keyed_writes and _is_write(call, episode.registry) and verdict.arguments is not None:
        plan.key = idempotency_key(episode.journal.episode_id, call.name, verdict.arguments)
    if reserve_fault_index and episode.injector is not None:
        plan.call_index = episode.injector.reserve(call.name)
    plan.execution_context = _execution_context(call, episode, plan.authorization)
    return plan


def _execution_context(call: ToolCall, episode: _Episode, authorization: Authorization | None = None) -> Any:
    """The session's trusted resources for one allowed call, built in call order (None without a session)."""
    if episode.seam is None or not episode.seam.enabled:
        return None
    records = episode.journal.records
    environment = CallEnvironment(
        episode_id=episode.journal.episode_id,
        step=episode.controller.steps,
        tool=call.name,
        tool_call_id=call.id,
        journal=JournalView(records),
        taint=episode.security.taint.value if episode.security is not None else None,
        verifying=episode.journal.verifying,
        grant_id=authorization.decision.grant_id if authorization is not None else None,
        # The call's policy_decision is the newest record when Bulkhead allowed it.
        authorization_seq=int(records[-1]["seq"]) if authorization is not None and records else None,
    )
    return episode.seam.execution_context(environment)


def _first_attempt(plan: _Plan, episode: _Episode) -> ToolResult:
    """Run the call once through the executor (faults injected there, if scheduled)."""
    options: dict[str, Any] = {}
    if episode.injector is not None:
        options["injector"] = episode.injector
    if plan.key is not None:
        options["idempotency_key"] = plan.key
    if plan.call_index is not None:
        options["call_index"] = plan.call_index
    if plan.authorization is not None:
        options["authorization"] = plan.authorization  # the executor is a SecuredExecutor
    if plan.execution_context is not None:
        options["execution_context"] = plan.execution_context
    return episode.executor.run(plan.call, episode.registry, episode.store, **options)


def _finish(plan: _Plan, first: ToolResult | None, episode: _Episode) -> tuple[str | None, bool]:
    """Recover, journal, and append one call's observation, in call order (inside its span when traced)."""
    if plan.trace is None:
        return _finish_call(plan, first, episode)
    try:
        with episode.tracing.use(plan.trace):
            return _finish_call(plan, first, episode)
    finally:
        episode.tracing.end_tool_call(plan.trace, plan.result)


def _finish_call(plan: _Plan, first: ToolResult | None, episode: _Episode) -> tuple[str | None, bool]:
    call, journal, controller = plan.call, episode.journal, episode.controller
    step = controller.steps
    escalate_reason: str | None = None
    suspicious = False
    # Three cases: the guard blocked the call, it was skipped after a suspicious result, or it
    # ran (or failed validation) and the recovery strategy decides what the model sees.
    if plan.decision.blocked:
        last_outcome = controller.guard.last_outcome(plan.decision.key)
        journal.guard_tripped(
            step=step,
            action="block",
            tool=call.name,
            tool_call_id=call.id,
            arguments=call.arguments,
            call_hash=plan.decision.key,
            count=plan.decision.count,
            limit=plan.decision.limit,
            last_outcome=last_outcome,
        )
        controller.trip_guard()
        result = ToolResult(
            call_id=call.id,
            tool=call.name,
            arguments=call.arguments,
            arguments_sha256=plan.verdict.arguments_sha256,
            ok=False,
            error=repeated_call_observation(call.name, last_outcome),
            handler_called=False,
        )
    elif plan.skipped:
        result = ToolResult(
            call_id=call.id,
            tool=call.name,
            arguments=call.arguments,
            arguments_sha256=plan.verdict.arguments_sha256,
            ok=False,
            error=suspicious_result_observation(
                call.name, SKIPPED_WRITE_HINT, "skipped after a suspicious result", retryable=True
            ),
            handler_called=False,
        )
    elif plan.refused:
        # Bulkhead said DENY or ASK: no injector, no handler, no recovery. ASK stops the episode.
        assert episode.security is not None and plan.authorization is not None
        result = episode.security.refusal(call, plan.authorization)
        if plan.authorization.asks:
            escalate_reason = episode.security.escalation_reason(call, plan.authorization)
    else:
        if first is None:
            first = plan.verdict.rejected(call)
        elif first.fault is not None:
            journal.injected_fault(step=step, fault=first.fault.as_dict())
        # What the handler recorded during that attempt (memory_operation), in call order.
        handler_records = journal_handler_events(journal, plan.execution_context, step)
        if episode.tracing is not None:
            episode.tracing.memory_operations(call.id, [r for r in handler_records if r["event"] == "memory_operation"])
        registry = episode.registry
        context = RecoveryContext(
            call=call,
            arguments=plan.verdict.arguments,
            policy=registry.policy(call.name) if call.name in registry else None,
            registry=registry,
            store=episode.store,
            executor=episode.executor,
            injector=episode.injector,
            journal=journal,
            step=step,
            episode_id=journal.episode_id,
            sleep=episode.sleep,
            budget=episode.budget,
            idempotency_key=plan.key,
            security=episode.security,
            execution_context=plan.execution_context,
        )
        outcome = apply_recovery(episode.strategy, context, first)
        result, escalate_reason, suspicious = outcome.result, outcome.escalate_reason, outcome.suspicious
        if outcome.acted:
            journal.recovery(
                step=step,
                tool_call_id=call.id,
                tool=call.name,
                strategy=episode.strategy.name,
                recovered_by=outcome.recovered_by,
                escalated=escalate_reason,
            )
    plan.result = result
    # The guard remembers each outcome, so a block can tell the model what happened last time.
    if not plan.decision.blocked:
        controller.guard.record_outcome(plan.decision.key, result)
    message = observation_message(call, result)
    seam = episode.seam
    guards, checked = episode.guards, ()
    if seam is not None and seam.enabled:
        # Raw result first (the source of truth for replay and taint), then guard it, shape once, then append.
        record = journal.tool_result(step=step, result=result)
        if guards is not None:
            checked = guards.check_tool_result(call, result)
        episode.history.append(seam.shape_result(
            call.id, call.name, result.ok, result.handler_called, result.observation(), message,
            step=step, source_seq=record["seq"],
        ))
    else:
        episode.history.append(message)
        record = journal.tool_result(step=step, result=result)
        if guards is not None:
            checked = guards.check_tool_result(call, result)
    if checked:
        guards.commit(checked, record["seq"])  # journaled after any observation_shaped, before taint
    if episode.security is not None:
        # Taint lands before the next call in this message (or the next turn) is decided.
        episode.security.observe(call_id=call.id, tool=call.name, result=result, source_seq=record["seq"])
    return escalate_reason, suspicious


def _task_prompt(messages: Sequence[Mapping[str, Any]]) -> str | None:
    """The task request (the last opening user message): the prompt a response check is judged against."""
    return next((m.get("content") for m in reversed(messages) if m.get("role") == "user"
                 and isinstance(m.get("content"), str)), None)


def _last_seq(journal: EpisodeJournal, event: str) -> int:
    return next(int(r["seq"]) for r in reversed(journal.records) if r["event"] == event)


def _is_write(call: ToolCall, registry: SteadyhandRegistry) -> bool:
    """Whether the call changes the store (any effect other than read)."""
    return call.name in registry and registry.policy(call.name).effect is not Effect.READ


def _answerable(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """History the shim accepts: drop a trailing tool-calling turn whose calls were not all answered."""
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if message.get("role") == "assistant" and message.get("tool_calls"):
            ids = {call["id"] for call in message["tool_calls"]}
            answered = {later.get("tool_call_id") for later in history[index + 1:] if later.get("role") == "tool"}
            return history if ids <= answered else history[:index]
    return history


def _paraphrase(
    seam: ModelSeam,
    history: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    template: str,
    controller: EpisodeController,
    journal: EpisodeJournal,
    guards: Any = None,
) -> str:
    """One tool-free sentence from the model, through the same seam. Falls back to the template on any failure.

    With a context session, a render that cannot fit records its ``context_render`` and keeps the template.
    With guards, the paraphrase is model output too: withheld, it falls back to the template.
    """
    request = {"role": "user", "content": PARAPHRASE_REQUEST + template}
    sent = [*_answerable(history), request]
    call = seam.call(sent, tools, step=controller.steps, tool_choice="none", unjournaled=1)
    if call.exhausted:
        return template
    assert call.turn is not None
    turn = call.turn
    controller.record_usage(turn)
    history.append(request)
    journal.observation(step=controller.steps, message=request, observation={"purpose": "final_paraphrase"})
    seam.record(call, turn, step=controller.steps, tool_choice="none")
    if turn.kind is TurnKind.TEXT and has_visible_character(turn.content) and turn.assistant_message:
        history.append(turn.assistant_message)
        if guards is not None:
            released, _ = guards.final_output(_task_prompt(history), turn.content or "", _last_seq(journal, "model_turn"))
            return released or template
        return turn.content or template
    return template


__all__ = ["MAX_PARALLEL_READS", "observation_message", "run_episode"]
