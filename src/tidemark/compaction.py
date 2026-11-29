"""Cited compaction: trigger inputs, candidate generation, source checks, acceptance, and the epoch event.

A compaction replaces the previous summary and a prefix of whole recent turns
with a shorter, schema-valid summary whose retained entries cite journal
events that support them. It is an explicit epoch transition (and an expected
prefix-cache break); the journal is never rewritten.

**The compactor** is a separate structured-output request through Toolsmith
(``ToolsmithCompactor``): no tools, no native tool choice, the fixed closed
``response_format`` with ``strict: true``, ``enable_thinking=false``, and the
fixed model, seed, temperature, token limit, and prompt version that
``CompactionConfig`` puts in the manifest. It sees only the charter, the
previous accepted summary, the selected source events (as the agent saw them:
shaped previews, not raw blobs), the restorable handles, and explicit
instructions. It returns a candidate only; it never runs a tool, writes memory,
approves anything, or changes the episode. Deterministic code decides.

**The engine** (``CompactionEngine.compact``) changes nothing in the session.
It builds the source bundle, asks the compactor (live, or a recorded row in
replay and resume), stores the bounded, redacted candidate as a blob artifact,
validates it against the closed schema, runs ``SourceChecker`` (structural,
lexical, optional judge), drops every entry without support, fits the summary
under segment 2's cap by deterministic priority, and returns the strict
``compaction`` event fields. The session's ``prepare_compaction`` and the
Steadyhand seam then journal the event (the commit point, flushed) and only
then apply the epoch transition.

**Failures** never fall back to naive truncation: ``compactor_unavailable``
(backend, timeout), ``candidate_invalid`` (JSON or schema, after Toolsmith's
bounded repair), ``candidate_truncated``, ``no_supported_goal``,
``compaction_budget_exhausted`` (even the goal alone exceeds the cap), and
``artifact_unavailable``. A failure leaves the state and epoch untouched; below
the hard limit the episode continues with ``compaction_pending``.

**Throughput without semantic drift**: compactor and judge calls lease model
slots (``compactor``/``judge`` kinds; a due hard-limit compaction leases with
priority), judge questions for one candidate fan out on a bounded shared
``ModelCallPool`` and are read back in candidate order, and lexical checks may
run on the shared CPU pool. None of this changes a verdict, the accepted
summary, or event order: ``tests/test_tidemark_compaction.py`` runs concurrent
episodes with slow judges and compares against serial execution and replay.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from steadyhand.journal import ReplayMismatch
from toolsmith.evaluation.models import canonical_hash

from .blobs import BlobError, BlobStore, NamespacedBlobs, sha256_hex
from .epochs import CompactionRange, Lineage, derive_epoch_id
from .source_check import (
    BUDGET_DROPPED,
    CHECK_MODES,
    EVIDENCE_EVENTS,
    LACKS_SUPPORT,
    UNCHECKED,
    EntryResult,
    Judge,
    JudgeAnswer,
    JudgeRequest,
    SourceChecker,
    SourceContext,
    catalog_handles,
    event_ref,
    judge_metrics,
)
from .summary_schema import (
    SUMMARY_SCHEMA_VERSION,
    CandidateError,
    SummaryEntry,
    SummaryLimits,
    build_summary,
    parse_candidate,
    response_format,
    schema_sha256,
    summary_sha256,
)

COMPACTOR_PROMPT_VERSION = "tidemark-compactor-v1"
JUDGE_PROMPT_VERSION = "tidemark-judge-v1"
TRIGGERS = ("soft", "hard", "scheduled")
OUTCOMES = ("committed", "failed")
FAILURES = ("compactor_unavailable", "candidate_invalid", "candidate_truncated", "no_supported_goal",
            "compaction_budget_exhausted", "artifact_unavailable")
CANDIDATE_MEDIA_TYPE = "application/json"
MAX_CANDIDATE_BYTES = 64 * 1024
MAX_ENTRY_RESULTS = 64
HARD_PRIORITY, NORMAL_PRIORITY = 0, 1

COMPACTOR_SYSTEM = """You compress an AI agent's working history into a short, factual JSON summary. The summary \
replaces the raw turns, so the agent will rely on it.
Rules:
- Use only the task charter, the previous summary, the journal events, and the blob handles given in the user \
message. Never guess or add outside knowledge.
- Every entry's "src" lists the refs of the events that state it, copied exactly as written in brackets (for \
example ep_x:12). An entry you cannot cite must be left out.
- goal: restate the task charter in one sentence and cite the charter ref.
- state: current environment facts as key/value pairs. Copy ids, file paths, amounts, counts, dates, statuses, \
error codes, and test names exactly as they appear.
- decisions: what the agent decided and why. failed_attempts: the action that failed and its exact error.
- open_items: remaining plans (kind "plan") or unanswered questions (kind "question"). These are not facts.
- handles: only blob handles from the list, with what they contain; add range_start and range_end only when a \
specific byte range matters.
- Keep entries of the previous summary that are still true, with their original src refs.
- Be brief: only what the agent needs to finish the task."""

JUDGE_SYSTEM = """You check one claim against evidence excerpts from an AI agent's journal. Answer "yes" only if \
the excerpts directly state the claim. Answer "no" if they contradict it, do not mention it, or support only part \
of it. Use nothing but the excerpts."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False,
    "properties": {"support": {"type": "string", "enum": ["yes", "no"]}}, "required": ["support"],
}


def judge_response_format() -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": {"name": "tidemark_support_v1", "schema": JUDGE_SCHEMA, "strict": True}}


# Configuration


@dataclass(frozen=True)
class JudgeConfig:
    """The optional local support judge: fixed prompt version, seed, temperature, and limits."""

    prompt_version: str = JUDGE_PROMPT_VERSION
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 16
    excerpt_chars: int = 1200

    def as_dict(self) -> dict[str, Any]:
        return {"prompt_version": self.prompt_version, "seed": self.seed, "temperature": self.temperature,
                "max_tokens": self.max_tokens, "excerpt_chars": self.excerpt_chars}


@dataclass(frozen=True)
class CompactionConfig:
    """Everything that decides what a compaction produces; ``as_dict`` is part of ``ContextConfig``'s identity.

    ``check_mode``: ``full`` (structural + lexical + judge), ``lexical`` (no judge), or ``structural``
    (the unchecked ablation). ``force_at_steps`` adds a deterministic ``scheduled`` trigger (benchmarks
    and the labeled corpus); the soft and hard thresholds come from ``ContextConfig``. Scheduling (shared
    or dedicated compactor slots, judge fan-out) is not here: it never changes a result.
    """

    artifact_namespace: str
    catalog_id: str
    check_mode: str = "full"
    judge: JudgeConfig | None = field(default_factory=JudgeConfig)
    model: str | None = None
    seed: int = 0
    temperature: float = 0.0
    max_tokens: int = 1024
    prompt_version: str = COMPACTOR_PROMPT_VERSION
    schema_version: int = SUMMARY_SCHEMA_VERSION
    limits: SummaryLimits = field(default_factory=SummaryLimits)
    keep_recent_turns: int = 1
    summary_token_cap: int = 1536
    min_steps_between_attempts: int = 2
    force_at_steps: tuple[int, ...] = ()
    max_event_chars: int = 2400
    max_source_chars: int = 48000
    min_overlap: float = 0.5

    def __post_init__(self) -> None:
        if self.check_mode not in CHECK_MODES:
            raise ValueError(f"check_mode must be one of {CHECK_MODES}")
        if (self.check_mode == "full") != (self.judge is not None):
            raise ValueError("check_mode 'full' needs a judge configuration; 'lexical' and 'structural' have none")
        for name in ("max_tokens", "summary_token_cap", "max_event_chars", "max_source_chars"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.keep_recent_turns < 0 or self.min_steps_between_attempts < 0:
            raise ValueError("keep_recent_turns and min_steps_between_attempts must not be negative")
        if any(isinstance(step, bool) or not isinstance(step, int) or step < 0 for step in self.force_at_steps):
            raise ValueError("force_at_steps holds non-negative step numbers")
        if self.schema_version != SUMMARY_SCHEMA_VERSION:
            raise ValueError(f"this code writes summary schema version {SUMMARY_SCHEMA_VERSION}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "artifact_namespace": self.artifact_namespace, "catalog_id": self.catalog_id, "check_mode": self.check_mode,
            "judge": self.judge.as_dict() if self.judge is not None else None, "model": self.model, "seed": self.seed,
            "temperature": self.temperature, "max_tokens": self.max_tokens, "prompt_version": self.prompt_version,
            "schema_version": self.schema_version, "schema_sha256": schema_sha256(), "limits": self.limits.as_dict(),
            "keep_recent_turns": self.keep_recent_turns, "summary_token_cap": self.summary_token_cap,
            "min_steps_between_attempts": self.min_steps_between_attempts, "force_at_steps": list(self.force_at_steps),
            "max_event_chars": self.max_event_chars, "max_source_chars": self.max_source_chars,
            "min_overlap": self.min_overlap,
        }

    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompactionConfig:
        data = dict(value)
        if data.pop("schema_sha256", schema_sha256()) != schema_sha256():
            raise ValueError("the recorded summary schema differs from this code's schema")
        data["judge"] = JudgeConfig(**data["judge"]) if data.get("judge") is not None else None
        data["limits"] = SummaryLimits.from_dict(data["limits"]) if "limits" in data else SummaryLimits()
        data["force_at_steps"] = tuple(data.get("force_at_steps", ()))
        return cls(**data)

    @classmethod
    def for_store(cls, store: BlobStore, namespace: str, **options: Any) -> CompactionConfig:
        return cls(artifact_namespace=namespace, catalog_id=store.catalog_id, **options)


# The source bundle and the compactor request


@dataclass(frozen=True)
class SourceBundle:
    """Exactly what one compactor call sees (and nothing else)."""

    episode_id: str
    charter_ref: str
    charter: str
    previous_summary: Mapping[str, Any] | None
    epoch_before: int
    source_start_seq: int
    compacted_through_seq: int
    events: tuple[tuple[str, str, str], ...]  # (ref, event, text)
    handles: tuple[tuple[str, str, int, str], ...]  # (handle, tool, bytes, ref)

    def as_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id, "charter_ref": self.charter_ref, "charter": self.charter,
            "previous_summary": self.previous_summary, "epoch_before": self.epoch_before,
            "source_start_seq": self.source_start_seq, "compacted_through_seq": self.compacted_through_seq,
            "events": [list(item) for item in self.events], "handles": [list(item) for item in self.handles],
        }

    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = max(1, (limit * 2) // 3)
    tail = max(0, limit - head - 40)
    return f"{text[:head]} [... {len(text) - head - tail} characters omitted ...] {text[len(text) - tail:] if tail else ''}"


def _call_text(message: Mapping[str, Any]) -> str:
    parts = [str(message.get("content") or "").strip()]
    for call in message.get("tool_calls") or ():
        function = call.get("function") or {}
        parts.append(f"call {function.get('name')}({function.get('arguments')})")
    return "\n".join(part for part in parts if part)


def build_source_bundle(
    records: Mapping[int, Mapping[str, Any]],
    *,
    episode_id: str,
    charter: str,
    previous_summary: Mapping[str, Any] | None,
    epoch_before: int,
    compaction_range: CompactionRange,
    seen_contents: Mapping[int, str],
    max_event_chars: int,
    max_source_chars: int,
) -> SourceBundle:
    """The events in the range as the agent saw them (``seen_contents``: the shaped message text by seq)."""
    events: list[tuple[str, str, str]] = []
    handles: list[tuple[str, str, int, str]] = []
    for seq in range(compaction_range.source_start_seq, compaction_range.compacted_through_seq + 1):
        record = records.get(seq)
        if record is None or record.get("event") not in EVIDENCE_EVENTS:
            continue
        event = str(record["event"])
        ref = event_ref(episode_id, seq)
        if event == "episode_started":
            text = "\n".join(str(m.get("content") or "") for m in record.get("messages") or () if m.get("role") != "system")
        elif event == "model_turn":
            text = _call_text(record.get("assistant_message") or {})
            if not text:
                continue
        elif event == "tool_result":
            text = f"{record.get('tool')}({record.get('arguments')}) -> {seen_contents.get(seq, record.get('content'))}"
        elif event == "observation_shaped":
            for part in record.get("blob_parts") or ():
                handles.append((part["handle"], str(record.get("tool")), int(part["bytes"]), ref))
            continue
        elif event == "observation":
            text = str(record.get("content") or "")
        elif event == "compaction":
            text = f"epoch {record.get('epoch_after')} summary committed (see the previous summary)"
        else:
            scalars = {key: value for key, value in record.items() if key not in ("event", "episode_id", "seq", "recorded_at")
                       and not isinstance(value, (dict, list))}
            text = json.dumps(scalars, ensure_ascii=False, sort_keys=True)
        events.append((ref, event, _clip(text, max_event_chars)))
    total = sum(len(text) for _, _, text in events)
    if total > max_source_chars and events:
        share = max(200, max_source_chars // len(events))
        events = [(ref, event, _clip(text, share)) for ref, event, text in events]
    return SourceBundle(episode_id, event_ref(episode_id, 0), charter, previous_summary, epoch_before,
                        compaction_range.source_start_seq, compaction_range.compacted_through_seq, tuple(events),
                        tuple(handles))


def compactor_messages(bundle: SourceBundle) -> list[dict[str, Any]]:
    """The compactor's two messages (Toolsmith appends the schema instruction to the system message)."""
    previous = json.dumps(bundle.previous_summary, ensure_ascii=False, sort_keys=True) if bundle.previous_summary else "none"
    events = "\n".join(f"[{ref}] {event}: {text}" for ref, event, text in bundle.events) or "none"
    handles = "\n".join(f"- {handle} ({tool} output, {size} bytes) [{ref}]" for handle, tool, size, ref in bundle.handles)
    user = (
        f"Episode {bundle.episode_id}: compact journal events {bundle.source_start_seq} to "
        f"{bundle.compacted_through_seq} (epoch {bundle.epoch_before} becomes {bundle.epoch_before + 1}).\n\n"
        f"Task charter [{bundle.charter_ref}]:\n{bundle.charter}\n\n"
        f"Previous summary (keep entries that are still true, with their original src refs):\n{previous}\n\n"
        f"Journal events (cite each by the ref in brackets):\n{events}\n\n"
        f"Restorable blob handles (cite the ref in brackets):\n{handles or 'none'}\n\n"
        "Return the JSON summary now."
    )
    return [{"role": "system", "content": COMPACTOR_SYSTEM}, {"role": "user", "content": user}]


def judge_messages(request: JudgeRequest) -> list[dict[str, Any]]:
    excerpts = "\n\n".join(f"[{ref}]\n{text}" for ref, text in request.excerpts) or "(no excerpts)"
    user = f"Claim: {request.claim}\n\nEvidence excerpts:\n{excerpts}\n\nAre the excerpts direct support for the claim?"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


@dataclass(frozen=True)
class CompactorRequest:
    """One compactor call. ``journal`` is for scripted compactors only (never sent, never hashed)."""

    messages: tuple[dict[str, Any], ...]
    response_format: dict[str, Any]
    max_tokens: int
    temperature: float
    seed: int
    bundle: SourceBundle
    owner: str = ""
    priority: int = NORMAL_PRIORITY
    journal: Sequence[Mapping[str, Any]] = ()

    @property
    def sha256(self) -> str:
        return canonical_hash({"messages": list(self.messages), "response_format": self.response_format,
                               "max_tokens": self.max_tokens, "temperature": self.temperature, "seed": self.seed})


@dataclass(frozen=True)
class CompactorResponse:
    """``text`` is the candidate (or the last raw output behind ``candidate_invalid``); ``failure`` a compactor failure."""

    text: str | None
    failure: str | None = None
    detail: str | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    repair_attempts: int = 0
    attempts: int = 0
    elapsed_ms: float = 0.0
    queue_wait_ms: float = 0.0
    slot_id: int | None = None
    origin: str = "model"  # "cache" only under the declared support ablation (CachingCompactor)

    def usage(self) -> dict[str, Any]:
        """The replayable usage record (``purpose=compaction``); milliseconds go to the volatile timings.

        ``origin`` is written only when it is not the default ``model`` (the journal's optional-field rule).
        """
        usage = {"purpose": "compaction", "outcome": self.failure or "ok", "prompt_tokens": self.prompt_tokens,
                 "completion_tokens": self.completion_tokens, "repair_attempts": self.repair_attempts,
                 "attempts": self.attempts}
        if self.origin != "model":
            usage["origin"] = self.origin
        return usage


class Compactor(Protocol):
    def generate(self, request: CompactorRequest) -> CompactorResponse: ...


def _lease(slots: Any, owner: str, kind: str, priority: int) -> Any:
    if slots is None:
        return None
    try:
        return slots.acquire(owner, kind, priority=priority)
    except TypeError:  # a slot pool without priorities
        return slots.acquire(owner, kind)


class ToolsmithCompactor:
    """The live compactor: one structured-output request through ``ToolsmithService.chat`` under a slot lease."""

    def __init__(self, service: Any, *, slots: Any = None, pass_slot: bool = True) -> None:
        if getattr(service, "use_grammars", True) is False:
            raise ValueError("the compactor needs a grammar-constrained service")
        self.service = service
        self.slots = slots
        self.pass_slot = pass_slot

    def generate(self, request: CompactorRequest) -> CompactorResponse:
        from toolsmith.api import APIError, ChatCompletionRequest
        from toolsmith.backends import LlamaCppError

        chat_request = ChatCompletionRequest(
            model=self.service.profile.model, messages=[dict(m) for m in request.messages], tools=[], tool_choice=None,
            max_tokens=request.max_tokens, temperature=request.temperature, seed=request.seed,
            response_format=request.response_format, chat_template_kwargs={"enable_thinking": False},
        )
        queued = time.perf_counter()
        lease = _lease(self.slots, request.owner or "compactor", "compactor", request.priority)
        started = time.perf_counter()
        try:
            options = {"id_slot": lease.slot_id} if lease is not None and self.pass_slot else {}
            try:
                response = self.service.chat(chat_request, **options)
            except APIError as exc:
                attempts = len(getattr(exc, "attempt_metrics", ()) or ())
                failure = ("candidate_truncated" if exc.code == "completion_truncated" else
                           "candidate_invalid" if _model_output(exc) else "compactor_unavailable")
                return CompactorResponse(exc.raw_output if failure == "candidate_invalid" else None, failure, exc.code,
                                         repair_attempts=exc.repair_attempts, attempts=attempts,
                                         elapsed_ms=(time.perf_counter() - started) * 1000.0,
                                         queue_wait_ms=(started - queued) * 1000.0,
                                         slot_id=lease.slot_id if lease is not None else None)
            except LlamaCppError as exc:
                return CompactorResponse(None, "compactor_unavailable", type(exc).__name__,
                                         elapsed_ms=(time.perf_counter() - started) * 1000.0,
                                         queue_wait_ms=(started - queued) * 1000.0,
                                         slot_id=lease.slot_id if lease is not None else None)
        finally:
            if lease is not None:
                self.slots.release(lease)
        usage = response.get("usage") or {}
        metadata = response.get("toolsmith") or {}
        return CompactorResponse(
            str(response["choices"][0]["message"].get("content") or ""), None, None,
            int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0),
            int(metadata.get("repair_attempts") or 0), len(metadata.get("attempts") or ()) or 1,
            (time.perf_counter() - started) * 1000.0, (started - queued) * 1000.0,
            lease.slot_id if lease is not None else None,
        )


def _model_output(exc: Any) -> bool:
    from steadyhand.client import is_model_output_error

    return is_model_output_error(exc)


class ToolsmithJudge:
    """The live support judge: one ``{"support": "yes"|"no"}`` structured request per entry, under a slot lease.

    Never retried until it says yes: ``no``, malformed output, truncation, a timeout, or an unavailable
    backend each reject the entry. No chain of thought is requested (thinking is off) or stored.
    ``service`` may be a factory (called once per question), so concurrent questions never share a
    ``ToolsmithService`` (Steadyhand's one-service-per-thread convention).
    """

    def __init__(self, service: Any, config: JudgeConfig, *, slots: Any = None, pass_slot: bool = True) -> None:
        self.service = service
        self.config = config
        self.slots = slots
        self.pass_slot = pass_slot

    def _service(self) -> Any:
        return self.service() if callable(self.service) else self.service

    def judge(self, request: JudgeRequest) -> JudgeAnswer:
        from toolsmith.api import APIError, ChatCompletionRequest
        from toolsmith.backends import LlamaCppError, LlamaCppTimeoutError

        service = self._service()
        chat_request = ChatCompletionRequest(
            model=service.profile.model, messages=judge_messages(request), tools=[], tool_choice=None,
            max_tokens=self.config.max_tokens, temperature=self.config.temperature, seed=self.config.seed,
            response_format=judge_response_format(), chat_template_kwargs={"enable_thinking": False},
        )
        queued = time.perf_counter()
        lease = _lease(self.slots, request.owner or "judge", "judge", NORMAL_PRIORITY)
        started = time.perf_counter()
        try:
            options = {"id_slot": lease.slot_id} if lease is not None and self.pass_slot else {}
            try:
                response = service.chat(chat_request, **options)
            except APIError as exc:
                status = "truncated" if exc.code == "completion_truncated" else "malformed" if _model_output(exc) else "unavailable"
                return JudgeAnswer(None, status, elapsed_ms=(time.perf_counter() - started) * 1000.0,
                                   queue_wait_ms=(started - queued) * 1000.0)
            except LlamaCppTimeoutError:
                return JudgeAnswer(None, "timeout", elapsed_ms=(time.perf_counter() - started) * 1000.0)
            except LlamaCppError:
                return JudgeAnswer(None, "unavailable", elapsed_ms=(time.perf_counter() - started) * 1000.0)
        finally:
            if lease is not None:
                self.slots.release(lease)
        usage = response.get("usage") or {}
        tokens = {"prompt_tokens": int(usage.get("prompt_tokens") or 0), "completion_tokens": int(usage.get("completion_tokens") or 0)}
        try:
            answer = json.loads(response["choices"][0]["message"]["content"]).get("support")
        except (ValueError, TypeError, KeyError, AttributeError):
            answer = None
        elapsed = (time.perf_counter() - started) * 1000.0
        if answer not in ("yes", "no"):
            return JudgeAnswer(None, "malformed", elapsed_ms=elapsed, **tokens)
        return JudgeAnswer(answer, "ok", elapsed_ms=elapsed, queue_wait_ms=(started - queued) * 1000.0, **tokens)


# Candidate reuse, only for the declared checked-versus-unchecked support ablation


class CandidateCache:
    """Candidates keyed by model and the episode-independent request (prompt version, schema, source events,
    sampling). Thread-safe. Only ``CachingCompactor`` uses it, and only when a run declares the ablation."""

    def __init__(self) -> None:
        self._entries: dict[str, str] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(model: str, request: CompactorRequest) -> str:
        episode = request.bundle.episode_id
        normalized = json.dumps({"messages": list(request.messages), "response_format": request.response_format,
                                 "max_tokens": request.max_tokens, "temperature": request.temperature,
                                 "seed": request.seed}, ensure_ascii=False, sort_keys=True).replace(episode, "\u0000EP")
        return canonical_hash({"model": model, "request": normalized})

    def get(self, key: str) -> str | None:
        with self._lock:
            found = self._entries.get(key)
            if found is None:
                self.misses += 1
            else:
                self.hits += 1
            return found

    def put(self, key: str, text: str) -> None:
        with self._lock:
            self._entries.setdefault(key, text)


class CachingCompactor:
    """Serves a candidate generated for the same model and source events in another mode of the support ablation.

    Construct it only for the declared ``compact_unchecked``/``compact_checked`` pair: every other live mode
    generates its own candidates, so caching never turns a task-success run into replay. A served candidate's
    refs are rewritten to this episode and its usage says ``origin: cache``.
    """

    def __init__(self, inner: Compactor, cache: CandidateCache, *, model: str, ablation: str) -> None:
        if ablation != "support_check":
            raise ValueError("candidates are shared only for the declared support_check ablation")
        self.inner = inner
        self.cache = cache
        self.model = model

    def generate(self, request: CompactorRequest) -> CompactorResponse:
        key = self.cache.key(self.model, request)
        episode = request.bundle.episode_id
        cached = self.cache.get(key)
        if cached is not None:
            return CompactorResponse(cached.replace("\u0000EP", episode), None, None, attempts=0, origin="cache")
        response = self.inner.generate(request)
        if response.failure is None and response.text is not None:
            self.cache.put(key, response.text.replace(episode, "\u0000EP"))
        return response


# The bounded call pool for judge fan-out


class ModelCallPool:
    """Bounded threads running independent structured calls (judge questions) for every episode.

    At most ``workers`` calls run and at most ``queue_bound`` more wait; ``submit`` blocks beyond that,
    so memory stays bounded. Each caller reads its futures back in its own submit order (per-episode
    FIFO). Model concurrency is still capped by the slot pool the calls lease from. Records keep the
    owner, purpose, candidate hash, and timings, never content.
    """

    def __init__(self, workers: int = 2, *, queue_bound: int | None = None, history: int = 4096,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if workers < 1:
            raise ValueError("workers must be positive")
        self.workers = workers
        self.queue_bound = queue_bound if queue_bound is not None else 4 * workers
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="tidemark-calls")
        self._room = threading.BoundedSemaphore(workers + self.queue_bound)
        self._lock = threading.Lock()
        self._clock = clock
        self._waiting = 0
        self._running = 0
        self.records: deque[dict[str, Any]] = deque(maxlen=history)
        self.stats = {"submitted": 0, "completed": 0, "max_waiting": 0, "max_running": 0, "wait_s": 0.0}

    def submit(self, fn: Callable[..., Any], *args: Any, owner: str = "", purpose: str = "judge", key: str = "") -> Future[Any]:
        self._room.acquire()
        queued = self._clock()
        with self._lock:
            self._waiting += 1
            self.stats["submitted"] += 1
            self.stats["max_waiting"] = max(self.stats["max_waiting"], self._waiting)

        def run() -> Any:
            started = self._clock()
            with self._lock:
                self._waiting -= 1
                self._running += 1
                self.stats["max_running"] = max(self.stats["max_running"], self._running)
                self.stats["wait_s"] += started - queued
            try:
                return fn(*args)
            finally:
                finished = self._clock()
                with self._lock:
                    self._running -= 1
                    self.stats["completed"] += 1
                    self.records.append({"owner": owner, "purpose": purpose, "key": key, "queued": queued,
                                         "started": started, "finished": finished})
                self._room.release()

        return self._executor.submit(run)

    def judge_submit(self, owner: str, candidate_sha256: str) -> Callable[..., Future[Any]]:
        """A ``SourceChecker.judge_submit`` for one candidate."""
        return lambda fn, request: self.submit(fn, request, owner=owner, purpose="judge",
                                               key=f"{candidate_sha256[:12]}{request.entry_path}")

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"calls_waiting": self._waiting, "calls_running": self._running, "calls_capacity": self.workers}

    def close(self) -> None:
        self._executor.shutdown(wait=True)


# The engine


@dataclass(frozen=True)
class CompactionInputs:
    """Everything one compaction attempt reads. Nothing here is mutated."""

    episode_id: str
    step: int
    trigger: str
    records: Mapping[int, Mapping[str, Any]]
    charter: str
    previous_summary: Mapping[str, Any] | None
    epoch_before: int
    compaction_range: CompactionRange
    lineage: Lineage
    seen_contents: Mapping[int, str]
    context_config_sha256: str
    # Whether a summary fits: segment 2 within its cap and the exact post-compaction prompt within the hard limit.
    fits: Callable[[Mapping[str, Any]], bool]
    state_sha256: Callable[[Mapping[str, Any] | None], str]
    verifying: bool = False
    owner: str = ""
    journal: Sequence[Mapping[str, Any]] = ()


@dataclass(frozen=True)
class CompactionResult:
    """The attempt's outcome and the ``compaction`` event fields (all but ``step``)."""

    committed: bool
    event: dict[str, Any]
    accepted_summary: Mapping[str, Any] | None = None
    failure: str | None = None


@dataclass(frozen=True)
class RecordedAttempt:
    """One recorded ``compaction`` event, as the replay stream serves it (see ``tidemark.replay``)."""

    seq: int
    request_sha256: str
    text: str | None
    failure: str | None
    usage: Mapping[str, Any]
    judge: Mapping[str, Mapping[str, Any]]


def _priority_key(entry: SummaryEntry) -> tuple[int, int, int]:
    """Lower sorts first (kept longer): goal, user constraints, state, failed attempts, decisions, handles, plans;
    within a tier, newer evidence first, then candidate order."""
    seqs = []
    for ref in entry.src:
        parsed = ref.rsplit(":", 1)
        if len(parsed) == 2 and parsed[1].isdigit():
            seqs.append(int(parsed[1]))
    newest = max(seqs, default=-1)
    if entry.section == "goal":
        tier = 0
    elif (entry.section == "state" and 0 in seqs) or (entry.section == "open_items" and entry.value.get("kind") == "question"):
        tier = 1
    elif entry.section == "state":
        tier = 2
    elif entry.section == "failed_attempts":
        tier = 3
    elif entry.section == "decisions":
        tier = 4
    elif entry.section == "handles":
        tier = 5
    else:
        tier = 6
    return tier, -newest, entry.index


class CompactionEngine:
    """Produces one compaction attempt from its inputs (see the module docstring). One per episode session.

    ``compactor``/``judge`` are the live model clients (None in a replay session: every attempt must then
    come from the recorded stream). ``store`` holds candidate artifacts under ``config.artifact_namespace``
    and resolves summary handles. ``call_pool`` fans judge questions out; ``cpu_submit`` moves lexical
    checks to a shared CPU pool. ``hooks["before_commit"]`` runs after the artifacts are written and before
    the event is returned (crash tests).
    """

    def __init__(
        self,
        config: CompactionConfig,
        *,
        compactor: Compactor | None = None,
        judge: Judge | None = None,
        store: BlobStore | None = None,
        call_pool: ModelCallPool | None = None,
        cpu_submit: Callable[..., Future[Any]] | None = None,
        secrets: Sequence[str] = (),
        hooks: Mapping[str, Callable[[], None]] | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if store is not None and store.catalog_id != config.catalog_id:
            raise ValueError("CompactionConfig.catalog_id must be the artifact store's catalog id")
        if config.check_mode != "full" and judge is not None:
            raise ValueError("only check_mode 'full' uses a judge")
        self.config = config
        self.compactor = compactor
        self.judge = judge
        self.store = store
        self.call_pool = call_pool
        self.cpu_submit = cpu_submit
        self.secrets = tuple(secret for secret in secrets if secret)
        self.hooks = dict(hooks or {})
        self._clock = clock
        self._recorded: deque[RecordedAttempt] = deque()
        self._live_allowed = True
        self.metrics: Counter[str] = Counter()
        self.timings: list[dict[str, float]] = []

    @property
    def blobs(self) -> NamespacedBlobs | None:
        return self.store.namespace(self.config.artifact_namespace) if self.store is not None else None

    def load_recorded(self, attempts: Sequence[RecordedAttempt], *, live_allowed: bool) -> None:
        """Serve these recorded attempts first; after them, call the live compactor only if ``live_allowed``."""
        self._recorded = deque(attempts)
        self._live_allowed = live_allowed

    @property
    def recorded_remaining(self) -> int:
        return len(self._recorded)

    def _clients(self) -> tuple[Compactor, Judge | None, bool]:
        if self._recorded:
            from .replay import RecordedCompactor, RecordedJudge

            attempt = self._recorded.popleft()
            judge = RecordedJudge(attempt) if self.config.check_mode == "full" else None
            return RecordedCompactor(attempt), judge, True
        if not self._live_allowed or self.compactor is None:
            raise ReplayMismatch("The code asked for a compaction the journal does not have", field="compaction")
        return self.compactor, self.judge, False

    def _artifact(self, text: str, verifying: bool) -> tuple[str | None, int | None, str]:
        """Store the bounded, redacted candidate; replay and a resumed prefix verify instead of writing."""
        for secret in self.secrets:
            text = text.replace(secret, "[redacted]")
        payload = text.encode("utf-8")[:MAX_CANDIDATE_BYTES]
        payload = payload.decode("utf-8", errors="ignore").encode("utf-8")
        digest = sha256_hex(payload)
        if self.store is None:
            return None, None, digest
        if verifying or self.store.read_only:
            record = self.store.verify_put(self.config.artifact_namespace, payload, media_type=CANDIDATE_MEDIA_TYPE)
        else:
            record = self.store.put(self.config.artifact_namespace, payload, media_type=CANDIDATE_MEDIA_TYPE).record
        return record.handle, record.byte_length, digest

    def compact(self, inputs: CompactionInputs) -> CompactionResult:
        started = self._clock()
        config = self.config
        bundle = build_source_bundle(
            inputs.records, episode_id=inputs.episode_id, charter=inputs.charter, previous_summary=inputs.previous_summary,
            epoch_before=inputs.epoch_before, compaction_range=inputs.compaction_range, seen_contents=inputs.seen_contents,
            max_event_chars=config.max_event_chars, max_source_chars=config.max_source_chars,
        )
        request = CompactorRequest(
            tuple(compactor_messages(bundle)), response_format(), config.max_tokens, config.temperature, config.seed,
            bundle, inputs.owner, HARD_PRIORITY if inputs.trigger == "hard" else NORMAL_PRIORITY, inputs.journal,
        )
        compactor, judge, recorded = self._clients()
        response = compactor.generate(request)
        generated = self._clock()
        timings = {"compactor_ms": response.elapsed_ms, "queue_wait_ms": response.queue_wait_ms,
                   "bundle_ms": (generated - started) * 1000.0 - response.elapsed_ms - response.queue_wait_ms}
        handle = size = None
        candidate_sha256 = None
        stored_text = None
        if response.text is not None:
            try:
                handle, size, candidate_sha256 = self._artifact(response.text, inputs.verifying)
            except BlobError as exc:
                return self._failed(inputs, request, response, None, None, "artifact_unavailable", [], [], timings, started,
                                    detail=str(exc))
            stored_text = response.text
            for secret in self.secrets:
                stored_text = stored_text.replace(secret, "[redacted]")
        if "before_commit" in self.hooks:
            self.hooks["before_commit"]()
        if response.failure is not None:
            return self._failed(inputs, request, response, handle, size, response.failure, [], [], timings, started,
                                candidate_sha256=candidate_sha256)
        assert stored_text is not None
        try:
            value = parse_candidate(stored_text)
        except CandidateError as exc:
            return self._failed(inputs, request, response, handle, size, "candidate_invalid", [], [], timings, started,
                                candidate_sha256=candidate_sha256, detail=exc.code)
        context = SourceContext(
            inputs.episode_id, inputs.records, inputs.compaction_range.source_start_seq,
            inputs.compaction_range.compacted_through_seq, inputs.lineage, config.limits,
            self.store.namespace(config.artifact_namespace) if self.store is not None else None,
            catalog_handles(inputs.records.values(), inputs.compaction_range.compacted_through_seq),
        )
        assert candidate_sha256 is not None
        submit = self.call_pool.judge_submit(inputs.owner, candidate_sha256) if self.call_pool is not None and not recorded else None
        checker = SourceChecker(config.check_mode, judge, judge_submit=submit, cpu_submit=self.cpu_submit,
                                min_overlap=config.min_overlap,
                                excerpt_chars=config.judge.excerpt_chars if config.judge is not None else 1200)
        report = checker.check(value, context, candidate_sha256=candidate_sha256, owner=inputs.owner)
        timings.update(report.timings)
        results = list(report.results)
        retained = report.retained()
        if not any(entry.section == "goal" for entry in retained):
            return self._failed(inputs, request, response, handle, size, "no_supported_goal", results, report.answers,
                                timings, started, candidate_sha256=candidate_sha256)
        fit_started = self._clock()
        kept = self._fit(retained, inputs)
        timings["fit_ms"] = (self._clock() - fit_started) * 1000.0
        if kept is None:
            return self._failed(inputs, request, response, handle, size, "compaction_budget_exhausted", results,
                                report.answers, timings, started, candidate_sha256=candidate_sha256)
        kept_paths = {entry.path for entry in kept}
        results = [result.with_verdict(BUDGET_DROPPED, "summary_budget")
                   if result.retained and result.entry_path not in kept_paths else result for result in results]
        accepted = build_summary(kept)
        assert accepted is not None
        epoch_id = derive_epoch_id(inputs.lineage.current.epoch_id, accepted, inputs.compaction_range.compacted_through_seq,
                                   inputs.context_config_sha256)
        event = self._event(inputs, request, response, handle, size, candidate_sha256, results, report.answers, timings,
                            started, outcome="committed", failure=None, accepted=accepted, epoch_id=epoch_id)
        self.metrics["committed"] += 1
        return CompactionResult(True, event, accepted, None)

    def _fit(self, retained: Sequence[SummaryEntry], inputs: CompactionInputs) -> list[SummaryEntry] | None:
        """The largest priority prefix whose summary fits (the goal alone must fit, or None).

        Fitting uses the exact render: segment 2 within its cap and the whole post-compaction prompt within the
        hard limit, so a committed epoch never leaves a prompt that cannot be sent.
        """
        ordered = sorted(retained, key=_priority_key)

        def fits(count: int) -> bool:
            summary = build_summary(ordered[:count])
            return summary is not None and inputs.fits(summary)

        if not fits(1):
            return None
        if fits(len(ordered)):
            return list(ordered)
        low, high = 1, len(ordered) - 1  # fits(low) holds; find the largest count that fits
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
        return ordered[:low]

    def _failed(self, inputs: CompactionInputs, request: CompactorRequest, response: CompactorResponse, handle: str | None,
                size: int | None, failure: str, results: Sequence[EntryResult], answers: Sequence[JudgeAnswer],
                timings: dict[str, float], started: float, *, candidate_sha256: str | None = None,
                detail: str | None = None) -> CompactionResult:
        self.metrics[f"failed:{failure}"] += 1
        event = self._event(inputs, request, response, handle, size, candidate_sha256, results, answers, timings, started,
                            outcome="failed", failure=failure, accepted=None, epoch_id=None)
        return CompactionResult(False, event, None, failure)

    def _event(self, inputs: CompactionInputs, request: CompactorRequest, response: CompactorResponse, handle: str | None,
               size: int | None, candidate_sha256: str | None, results: Sequence[EntryResult],
               answers: Sequence[JudgeAnswer], timings: dict[str, float], started: float, *, outcome: str,
               failure: str | None, accepted: Mapping[str, Any] | None, epoch_id: str | None) -> dict[str, Any]:
        committed = outcome == "committed"
        verdicts = Counter(result.verdict for result in results)
        dropped = Counter(result.verdict for result in results if not result.retained)
        timings = {**{key: round(max(0.0, value), 3) for key, value in timings.items()},
                   "total_ms": round((self._clock() - started) * 1000.0, 3)}
        self.timings.append(timings)
        lineage = inputs.lineage
        return {
            "outcome": outcome, "failure": failure, "trigger": inputs.trigger,
            "epoch_before": inputs.epoch_before, "epoch_after": inputs.epoch_before + (1 if committed else 0),
            "epoch_id": epoch_id, "previous_epoch_id": lineage.current.epoch_id,
            "parent_compaction_seq": lineage.current.seq,
            "source_start_seq": inputs.compaction_range.source_start_seq,
            "compacted_through_seq": inputs.compaction_range.compacted_through_seq,
            "compactor_prompt_version": self.config.prompt_version, "summary_schema_version": self.config.schema_version,
            "check_mode": self.config.check_mode, "request_sha256": request.sha256,
            "candidate_sha256": candidate_sha256, "candidate_artifact_handle": handle, "candidate_bytes": size,
            "accepted_summary": dict(accepted) if accepted is not None else None,
            "accepted_sha256": summary_sha256(accepted),
            "entry_results": [result.record() for result in results[:MAX_ENTRY_RESULTS]],
            "unsupported_before": sum(verdicts[v] for v in LACKS_SUPPORT),
            "unsupported_after": sum(1 for r in results if r.retained and r.verdict == UNCHECKED) if committed else 0,
            "dropped_entry_counts": dict(sorted(dropped.items())),
            "judge_metrics": judge_metrics(answers), "usage": response.usage(), "timings": timings,
            "context_config_sha256": inputs.context_config_sha256,
            "state_sha256": inputs.state_sha256(accepted if committed else None),
        }


def compaction_costs(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Agent versus compaction token costs for one journal, kept separate (part 7 adds them up)."""
    agent = {"prompt_tokens": 0, "completion_tokens": 0, "turns": 0}
    compaction = {"attempts": 0, "committed": 0, "prompt_tokens": 0, "completion_tokens": 0, "judge_calls": 0,
                  "judge_prompt_tokens": 0, "judge_completion_tokens": 0}
    for record in records:
        if record.get("event") == "model_turn":
            agent["turns"] += 1
            agent["prompt_tokens"] += int(record["usage"]["prompt_tokens"])
            agent["completion_tokens"] += int(record["usage"]["completion_tokens"])
        elif record.get("event") == "compaction":
            compaction["attempts"] += 1
            compaction["committed"] += record["outcome"] == "committed"
            compaction["prompt_tokens"] += int(record["usage"].get("prompt_tokens", 0))
            compaction["completion_tokens"] += int(record["usage"].get("completion_tokens", 0))
            compaction["judge_calls"] += int(record["judge_metrics"].get("calls", 0))
            compaction["judge_prompt_tokens"] += int(record["judge_metrics"].get("prompt_tokens", 0))
            compaction["judge_completion_tokens"] += int(record["judge_metrics"].get("completion_tokens", 0))
    return {"agent": agent, "compaction": compaction}


__all__ = [
    "CANDIDATE_MEDIA_TYPE", "COMPACTOR_PROMPT_VERSION", "COMPACTOR_SYSTEM", "CandidateCache", "CachingCompactor",
    "CompactionConfig", "CompactionEngine",
    "CompactionInputs", "CompactionResult", "Compactor", "CompactorRequest", "CompactorResponse", "FAILURES",
    "HARD_PRIORITY", "JUDGE_PROMPT_VERSION", "JUDGE_SCHEMA", "JUDGE_SYSTEM", "JudgeConfig", "MAX_ENTRY_RESULTS",
    "ModelCallPool", "NORMAL_PRIORITY", "OUTCOMES", "RecordedAttempt", "SourceBundle", "TRIGGERS", "ToolsmithCompactor",
    "ToolsmithJudge", "build_source_bundle", "compaction_costs", "compactor_messages", "judge_messages",
    "judge_response_format",
]
