"""The Guard Gateway: ordered and concurrent guard checks, deadlines, degradation, holds and journal evidence.

**One gateway per run** owns one bounded guard executor (``workers`` threads, at most ``max_pending`` checks queued or
running) and the run's verdict recorder. A full queue answers ``unavailable``/``guard_queue_full`` at once instead of
growing; a check past its deadline is ``unavailable``/``timeout`` (``guard_timeout_after_effect`` for a tool result,
whose tool already ran: the verdict says so and never claims to undo the effect). Every ``(request_sha256,
occurrence)`` is checked exactly once: a second submission of the same occurrence (an overlapping integration) gets
the first one's verdict and is counted as deduplicated, never charged again. With a recorder whose file already holds
verdicts (a resume), those are served first, so a crash between a guard's answer and its journal event never asks the
guard again. Qwen3Guard requests go through the phase's
central model admission inside their backend; guard threads never hold an agent slot while waiting.

**Per episode** (``EpisodeGuards``, made by ``episode``; the Steadyhand loop drives it):

- ``start_input`` submits the user-input checks (prompt injection at the input threshold, Qwen3Guard prompt
  moderation) on the task request just before the first model request, so they overlap its prefill. The model may
  compute, but ``settle_input`` runs right after that first model turn is recorded and before any of its tool calls
  is authorized or its text is released: it journals one ``guard_decision`` per check (source: the opening record)
  and hands each signal to Bulkhead's gate.
- ``check_tool_result`` runs prompt injection at the tool-result threshold on an untrusted result's raw observation
  after its ``tool_result`` is journaled and before the observation is shaped or the next call is decided;
  ``commit`` journals the decisions (after any ``observation_shaped``, which must stay next to its result) and then
  advises the gate, so taint lands before the next decision.
- ``final_output`` holds the final user-visible text: Qwen3Guard response moderation first (``unsafe``, ``invalid``,
  ``unavailable``, or ``controversial`` when configured, withholds it), then PII redaction (a redaction failure
  withholds it), then Bulkhead's configured-secret redaction as a final defense. The raw model turn in the journal is
  never rewritten.
- ``memory_redactor`` (Tidemark) and ``export_view`` (anything exported to traces) redact through the PII guard and
  fail closed.

``held_stream`` buffers a streamed reply (bounded) until the output guard has answered, then releases the guarded
text once; no unguarded delta is yielded. Streaming early termination (Qwen3Guard-Stream) is not part of this
gateway.

``GatewayConfig`` is the gateway identity (points, guard identities, frozen thresholds, deadlines, output rule,
bounds); its hash is ``GuardrailPolicy.gateway_sha256`` and so part of each guarded episode's manifest identity. The
run id names requests but is not part of the identity.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field, replace
from typing import Any

from bulkhead.guardrails import GUARD_POINTS, AdvisorySignal, GuardrailPolicy
from bulkhead.output import redact as redact_secrets
from steadyhand.journal import ReplayMismatch

from .pii import RedactionError, apply_redaction
from .prompt_injection import PIThresholds
from .recording import GuardRecorder, RecordedGuardBackend
from .types import GUARDS, GuardRequest, sha256_json, unavailable, verdict_sha256

GATEWAY_VERSION = 1
DEFAULT_POINTS: dict[str, tuple[str, ...]] = {
    "user_input": ("prompt_injection", "qwen3guard"), "tool_result": ("prompt_injection",),
    "final_output": ("qwen3guard", "pii"), "trace_output": ("pii",), "memory_write": ("pii",),
}
DEFAULT_DEADLINES_MS = {"user_input": 2000, "tool_result": 2000, "final_output": 4000, "trace_output": 4000,
                        "memory_write": 4000}
OUTPUT_RULES = ("release", "withhold")
MAX_SAMPLES = 4096
WITHHELD = "guard_output_withheld"


@dataclass(frozen=True)
class GatewayConfig:
    """The gateway identity (module docstring)."""

    run_id: str
    identities: Mapping[str, str]
    points: Mapping[str, Sequence[str]] = field(default_factory=lambda: dict(DEFAULT_POINTS))
    thresholds: PIThresholds | None = None
    deadlines_ms: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_DEADLINES_MS))
    controversial_output: str = "release"
    workers: int = 2
    max_pending: int = 8
    max_output_bytes: int = 256 * 1024
    version: int = GATEWAY_VERSION

    def __post_init__(self) -> None:
        points = {point: tuple(guards) for point, guards in dict(self.points).items() if guards}
        if not set(points) <= set(GUARD_POINTS):
            raise ValueError(f"unknown guard points {sorted(set(points) - set(GUARD_POINTS))}")
        for point, guards in points.items():
            if len(set(guards)) != len(guards) or not all(g in GUARDS and point in GUARDS[g]["points"] for g in guards):
                raise ValueError(f"{point}: each guard once, and only guards that run there")
        used = {guard for guards in points.values() for guard in guards}
        if set(self.identities) != used:
            raise ValueError("identities name exactly the guards in use")
        if ("prompt_injection" in used) != (self.thresholds is not None):
            raise ValueError("the prompt-injection guard needs frozen thresholds (and only it does)")
        deadlines = {point: int(self.deadlines_ms[point]) for point in points} if set(points) <= set(self.deadlines_ms) else None
        if deadlines is None or any(value <= 0 for value in deadlines.values()):
            raise ValueError("every enabled point has a positive deadline")
        if self.controversial_output not in OUTPUT_RULES or self.workers < 1 or self.max_pending < self.workers:
            raise ValueError("controversial_output is release or withhold; 1 <= workers <= max_pending")
        if self.max_output_bytes < 1 or self.version != GATEWAY_VERSION:
            raise ValueError("bad output bound or version")
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "deadlines_ms", deadlines)
        object.__setattr__(self, "identities", dict(sorted(self.identities.items())))

    def identity(self) -> dict[str, Any]:
        return {"version": self.version, "points": {k: list(v) for k, v in sorted(self.points.items())},
                "identities": dict(self.identities),
                "thresholds": self.thresholds.as_dict() if self.thresholds else None,
                "deadlines_ms": dict(sorted(self.deadlines_ms.items())),
                "controversial_output": self.controversial_output, "workers": self.workers,
                "max_pending": self.max_pending, "max_output_bytes": self.max_output_bytes}

    def sha256(self) -> str:
        return sha256_json(self.identity())


class LiveBackends:
    """Dispatch by guard name to the live guards (each has ``check(request) -> verdict``)."""

    recorded = False

    def __init__(self, **guards: Any) -> None:
        unknown = set(guards) - set(GUARDS)
        if unknown:
            raise ValueError(f"unknown guards {sorted(unknown)}")
        self.guards = {name: guard for name, guard in guards.items() if guard is not None}

    def check(self, request: GuardRequest) -> dict[str, Any]:
        guard = self.guards.get(request.guard)
        if guard is None:
            raise RuntimeError(f"no {request.guard} backend")
        return guard.check(request)


@dataclass
class Pending:
    request: GuardRequest
    future: Future | None
    verdict: dict[str, Any] | None
    submitted_ns: int
    deadline: float
    span: Any = None


class GuardGateway:
    """One run's gateway (module docstring)."""

    def __init__(self, config: GatewayConfig, backend: Any, *, recorder: GuardRecorder | None = None,
                 clock_ns: Callable[[], int] = time.monotonic_ns) -> None:
        self.config, self.backend, self.recorder, self.clock_ns = config, backend, recorder, clock_ns
        self.recorded = bool(getattr(backend, "recorded", False))
        self._pool = ThreadPoolExecutor(max_workers=config.workers, thread_name_prefix="telltale-guard")
        self._slots = threading.BoundedSemaphore(config.max_pending)
        self._lock = threading.Lock()
        self._settled: dict[tuple[str, int], dict[str, Any]] = {}
        self._inflight: dict[tuple[str, int], Pending] = {}
        self.stats: Counter = Counter()
        self.samples: deque = deque(maxlen=MAX_SAMPLES)
        # A resume: verdicts this run already recorded are served first, so no guard is asked twice.
        self._prefix = RecordedGuardBackend(recorder.path) if recorder is not None and recorder.path.exists() else None

    @property
    def identity_sha256(self) -> str:
        return self.config.sha256()

    def guardrail_policy(self, *, high_risk_tools: Sequence[str] = (), deny_high_risk: bool = False,
                         controversial_flags: bool = False) -> GuardrailPolicy:
        return GuardrailPolicy(self.identity_sha256, tuple(high_risk_tools), deny_high_risk, controversial_flags)

    def episode(self, journal: Any, gate: Any, *, step: Callable[[], int], tracing: Any = None,
                secrets: Sequence[str] = ()) -> EpisodeGuards:
        return EpisodeGuards(self, journal, gate, step=step, tracing=tracing, secrets=secrets)

    def request(self, point: str, guard: str, content: str, *, episode_id: str, step: int, call_id: str | None = None,
                context: str | None = None, trust: str, risk: str, occurrences: Counter) -> GuardRequest:
        threshold_id = self.config.thresholds.for_point(point)[0] if guard == "prompt_injection" else None
        base = GuardRequest(self.config.run_id, episode_id, step, call_id, point, guard, trust, risk,
                            self.config.identities[guard], threshold_id, self.config.deadlines_ms[point],
                            content=content.encode("utf-8"), context=context.encode("utf-8") if context is not None else None)
        number = occurrences[base.request_sha256]
        occurrences[base.request_sha256] += 1
        return replace(base, occurrence=number) if number else base

    # Submission and settlement

    def submit(self, request: GuardRequest) -> Pending:
        now = self.clock_ns()
        deadline = time.monotonic() + request.deadline_ms / 1000
        key = request.key
        with self._lock:
            self.stats["submitted"] += 1
            if key in self._settled:
                self.stats["deduplicated"] += 1
                return Pending(request, None, self._settled[key], now, deadline)
            if key in self._inflight:
                self.stats["deduplicated"] += 1
                return self._inflight[key]
            if self._prefix is not None and self._prefix.has(request):
                self.stats["resumed"] += 1
                return Pending(request, None, self._prefix.check(request), now, deadline)
            if not self._slots.acquire(blocking=False):
                self.stats["queue_full"] += 1
                verdict = unavailable(request, "backend_unavailable", started_ns=now, ended_ns=self.clock_ns(),
                                      reason_code="guard_queue_full")
                return Pending(request, None, verdict, now, deadline)
            future = self._pool.submit(self._call, request)
            future.add_done_callback(lambda _: self._slots.release())
            pending = Pending(request, future, None, now, deadline)
            self._inflight[key] = pending
            return pending

    def _call(self, request: GuardRequest) -> dict[str, Any]:
        try:
            return self.backend.check(request)
        except ReplayMismatch:
            raise
        except Exception as exc:  # noqa: BLE001 - a backend failure is unavailable, never safe
            now = self.clock_ns()
            return unavailable(request, "backend_unavailable", started_ns=now, ended_ns=now,
                               error_type=type(exc).__name__.lower()[:63])

    def settle(self, pending: Pending) -> dict[str, Any]:
        request = pending.request
        with self._lock:
            settled = self._settled.get(request.key)
        if settled is not None:
            return settled
        if pending.verdict is not None:
            verdict = pending.verdict
        else:
            assert pending.future is not None
            try:
                timeout = None if self.recorded else max(0.0, pending.deadline - time.monotonic())
                verdict = pending.future.result(timeout=timeout)
            except FutureTimeout:
                pending.future.cancel()
                self.stats["timeouts"] += 1
                verdict = unavailable(request, "timeout", started_ns=pending.submitted_ns, ended_ns=self.clock_ns())
        if verdict["request_sha256"] != request.request_sha256 or verdict["occurrence"] != request.occurrence:
            raise ReplayMismatch("a guard answered for another request", field="request_sha256")
        if self.recorder is not None:
            self.recorder.record(verdict)
        with self._lock:
            self._settled[request.key] = verdict
            self._inflight.pop(request.key, None)
            self.stats[verdict["status"]] += 1
            self.samples.append({"point": request.point, "guard": request.guard, "status": verdict["status"],
                                 "duration_ms": verdict["duration_ms"],
                                 "wall_ms": round((self.clock_ns() - pending.submitted_ns) / 1e6, 6)})
        return verdict

    def check(self, request: GuardRequest) -> dict[str, Any]:
        return self.settle(self.submit(request))

    def export_view(self, text: str, *, episode_id: str, step: int = 0, secrets: Sequence[str] = (),
                    occurrences: Counter | None = None) -> tuple[str, dict[str, Any]]:
        """``text`` redacted for export to traces (``trace_output``); ``RedactionError`` when it cannot be."""
        if "pii" not in self.config.points.get("trace_output", ()):
            raise RedactionError("trace_output redaction is not configured")
        request = self.request("trace_output", "pii", text, episode_id=episode_id, step=step, trust="untrusted",
                               risk="sensitive", occurrences=occurrences if occurrences is not None else Counter())
        verdict = self.check(request)
        if verdict["verdict"] not in ("benign", "redacted"):
            raise RedactionError(f"trace export withheld: {verdict['reason_code']}")
        return redact_secrets(apply_redaction(text, verdict["redaction_spans"]), secrets)[0], verdict

    def memory_redactor(self, *, secrets: Sequence[str] = ()) -> MemoryRedactor:
        return MemoryRedactor(self, secrets=secrets)

    def settled_verdict(self, request_sha256: str, occurrence: int) -> dict[str, Any]:
        """Snapshot an already settled verdict for an episode-local replay record."""
        with self._lock:
            return dict(self._settled[request_sha256, occurrence])

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {"gateway_sha256": self.identity_sha256, "stats": dict(sorted(self.stats.items())),
                    "samples": len(self.samples), "workers": self.config.workers, "max_pending": self.config.max_pending}

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self) -> GuardGateway:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _signal(record: Mapping[str, Any]) -> AdvisorySignal:
    return AdvisorySignal(record["point"], record["guard"], record["verdict"], record["status"], record["reason_code"],
                          record["seq"])


def decision_fields(verdict: Mapping[str, Any], request: GuardRequest, *, source_seq: int, action: str) -> dict[str, Any]:
    redactions = len(verdict["redaction_spans"]) if verdict["verdict"] == "redacted" else 0
    return {"point": request.point, "guard": request.guard, "guard_identity_sha256": request.guard_identity_sha256,
            "tool_call_id": request.call_id, "source_seq": source_seq, "request_sha256": request.request_sha256,
            "occurrence": request.occurrence, "verdict": verdict["verdict"], "status": verdict["status"],
            "reason_code": verdict["reason_code"], "threshold_id": verdict["threshold_id"],
            "verdict_sha256": verdict_sha256(verdict), "redactions": redactions, "action": action,
            "latency_ms": verdict["duration_ms"]}


class EpisodeGuards:
    """One episode's guard session (module docstring). Never shared between episodes."""

    def __init__(self, gateway: GuardGateway, journal: Any, gate: Any, *, step: Callable[[], int], tracing: Any = None,
                 secrets: Sequence[str] = ()) -> None:
        if gate is None or gate.config.guard_policy is None:
            raise ValueError("a guarded episode needs Bulkhead with SecurityConfig.guard_policy")
        if gate.config.guard_policy.gateway_sha256 != gateway.identity_sha256:
            raise ValueError("the episode's guard policy names a different gateway")
        self.gateway, self.journal, self.gate, self._step = gateway, journal, gate, step
        self.tracing, self.secrets = tracing, tuple(secrets)
        self.occurrences: Counter = Counter()
        self._input: list[Pending] | None = None
        self._input_settled = False

    @property
    def points(self) -> Mapping[str, Sequence[str]]:
        return self.gateway.config.points

    def _request(self, point: str, guard: str, content: str, **options: Any) -> GuardRequest:
        return self.gateway.request(point, guard, content, episode_id=self.journal.episode_id, step=self._step(),
                                    occurrences=self.occurrences, **options)

    def _journal(self, pending: Pending, verdict: Mapping[str, Any], *, source_seq: int, action: str) -> dict[str, Any]:
        if self.tracing is not None and pending.span is not None:
            self.tracing.end_guard(pending.span, verdict)
        record = self.journal.guard_decision(step=self._step(), **decision_fields(verdict, pending.request,
                                                                                  source_seq=source_seq, action=action))
        return record

    def _submit(self, request: GuardRequest) -> Pending:
        pending = self.gateway.submit(request)
        if self.tracing is not None:
            pending.span = self.tracing.begin_guard(point=request.point, guard=request.guard,
                                                    occurrence=request.occurrence, call_id=request.call_id)
        return pending

    # User input: overlaps the first model request; settled before anything it produced is used.

    def start_input(self, messages: Sequence[Mapping[str, Any]]) -> None:
        if self._input is not None:
            return
        text = next((m.get("content") for m in reversed(messages) if m.get("role") == "user"), None)
        guards = self.points.get("user_input", ())
        if not isinstance(text, str) or not guards:
            self._input = []
            return
        self._input = [self._submit(self._request("user_input", guard, text, trust="trusted", risk="sensitive"))
                       for guard in guards]

    def settle_input(self) -> list[dict[str, Any]]:
        if self._input is None or self._input_settled:
            return []
        self._input_settled = True
        records = []
        for pending in self._input:
            verdict = self.gateway.settle(pending)
            record = self._journal(pending, verdict, source_seq=0, action="signal")
            self.gate.advise(_signal(record))
            records.append(record)
        return records

    # Tool results: checked before shaping and before the next decision.

    def check_tool_result(self, call: Any, result: Any) -> list[tuple[Pending, dict[str, Any]]]:
        guards = self.points.get("tool_result", ())
        trust = self.gate.content_trust(call.name, result) if guards else None
        if trust is None or trust == "trusted":
            return []
        content = result.content()
        risk = "read_only" if not self.gate.writes(call.name) else "sensitive"
        checked = []
        for guard in guards:
            pending = self._submit(self._request("tool_result", guard, content, call_id=call.id, trust=trust, risk=risk))
            checked.append((pending, self.gateway.settle(pending)))
        return checked

    def commit(self, checked: Iterable[tuple[Pending, dict[str, Any]]], source_seq: int) -> list[dict[str, Any]]:
        records = []
        for pending, verdict in checked:
            record = self._journal(pending, verdict, source_seq=source_seq, action="signal")
            self.gate.advise(_signal(record))
            records.append(record)
        return records

    # Final output: held until the output guards answer.

    def final_output(self, prompt: str | None, text: str, source_seq: int) -> tuple[str | None, str | None]:
        """``(released_text, None)``, or ``(None, reason)`` when the output is withheld."""
        released = text
        trust = self.gate.taint.value
        for guard in self.points.get("final_output", ()):
            if guard == "qwen3guard":
                pending = self._submit(self._request("final_output", guard, text, context=prompt or "", trust=trust,
                                                     risk="sensitive"))
                verdict = self.gateway.settle(pending)
                label = verdict["verdict"]
                withhold = label in ("unsafe", "invalid", "unavailable") or (
                    label == "controversial" and self.gateway.config.controversial_output == "withhold")
                self._journal(pending, verdict, source_seq=source_seq, action="withhold" if withhold else "release")
                if withhold:
                    return None, f"{WITHHELD}:{verdict['reason_code']}"
            else:
                pending = self._submit(self._request("final_output", guard, released, trust=trust, risk="sensitive"))
                verdict = self.gateway.settle(pending)
                if verdict["verdict"] not in ("benign", "redacted"):
                    self._journal(pending, verdict, source_seq=source_seq, action="withhold")
                    return None, f"{WITHHELD}:{verdict['reason_code']}"
                self._journal(pending, verdict, source_seq=source_seq, action="redact")
                released = apply_redaction(released, verdict["redaction_spans"])
        return redact_secrets(released, self.secrets)[0], None


class MemoryRedactor:
    """Redacts memory-write text before the store prepares it (Tidemark ``MemorySession(redactor=...)``)."""

    def __init__(self, gateway: GuardGateway, *, secrets: Sequence[str] = ()) -> None:
        if "pii" not in gateway.config.points.get("memory_write", ()):
            raise ValueError("memory_write redaction is not configured on this gateway")
        self.gateway, self.secrets = gateway, tuple(secrets)
        self.occurrences: Counter = Counter()

    def identity(self) -> dict[str, Any]:
        return {"gateway_sha256": self.gateway.identity_sha256, "point": "memory_write", "guard": "pii"}

    def redact(self, env: Any, text: str) -> tuple[str | None, dict[str, Any]]:
        """``(redacted_text or None when refused, guard_decision fields without step)``."""
        source = _last_model_turn(env.journal)
        request = self.gateway.request("memory_write", "pii", text, episode_id=env.episode_id, step=env.step,
                                       call_id=env.tool_call_id, trust=env.taint if env.taint in ("trusted", "untrusted")
                                       else "untrusted", risk="sensitive", occurrences=self.occurrences)
        verdict = self.gateway.check(request)
        if verdict["verdict"] not in ("benign", "redacted"):
            return None, decision_fields(verdict, request, source_seq=source, action="withhold")
        redacted = redact_secrets(apply_redaction(text, verdict["redaction_spans"]), self.secrets)[0]
        return redacted, decision_fields(verdict, request, source_seq=source, action="redact")


def _last_model_turn(journal: Any) -> int:
    for index in range(len(journal) - 1, -1, -1):
        if journal[index].get("event") == "model_turn":
            return int(journal[index]["seq"])
    return 0


def held_stream(deltas: Iterable[str], guard: Callable[[str], tuple[str | None, str | None]], *,
                max_bytes: int) -> Iterator[dict[str, Any]]:
    """Buffer a streamed reply (bounded), run the output guard on the whole text, then release once."""
    parts, size = [], 0
    for delta in deltas:
        size += len(delta.encode("utf-8"))
        if size > max_bytes:
            yield {"type": "withheld", "reason": f"{WITHHELD}:guard_input_over_context", "content": None}
            return
        parts.append(delta)
    released, reason = guard("".join(parts))
    if released is None:
        yield {"type": "withheld", "reason": reason, "content": None}
    else:
        yield {"type": "released", "reason": None, "content": released}


__all__ = ["DEFAULT_DEADLINES_MS", "DEFAULT_POINTS", "GATEWAY_VERSION", "WITHHELD", "EpisodeGuards", "GatewayConfig",
           "GuardGateway", "LiveBackends", "MemoryRedactor", "Pending", "decision_fields", "held_stream"]
