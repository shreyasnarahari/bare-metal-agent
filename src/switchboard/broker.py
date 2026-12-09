"""Team-wide physical-generation and tool admission for topology experiments."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Mapping

from steadyhand.executor import SequentialExecutor
from steadyhand.types import ModelTurn, ToolCall, TurnKind
from toolsmith.recording import _redact
from toolsmith.api import APIError
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from waypoint.check import TaskBudget

from .budgets import Exhausted, TeamBudget, TeamLimits
from .types import Role
from .workers import AttemptTrace, BudgetedClient, WorkerRunner

BUDGET_VERSION = 1
TOKEN_LADDER = (8192, 16384, 32768, 65536)
ROLE_SLOT = {"planner": Role.LEAD, "solver": Role.SINGLE, "repair": Role.SINGLE, "node_agent": Role.WORKER}


@dataclass(frozen=True)
class EqualBudget:
    tokens: int
    calls: int
    tools: int
    wall_s: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 1 for v in (self.tokens, self.calls, self.wall_s)):
            raise ValueError("token, call and wall ceilings must be positive integers")
        if type(self.tools) is not int or self.tools < 0:
            raise ValueError("tool ceiling must be nonnegative")

    @classmethod
    def for_steps(cls, steps: int, *, tokens: int = TOKEN_LADDER[-1], wall_s: int = 240) -> EqualBudget:
        bound = TaskBudget.for_steps(steps)
        if tokens > TOKEN_LADDER[-1]:
            raise ValueError("token cap exceeds the declared safety ceiling")
        return cls(tokens, bound.max_llm_calls, bound.max_tool_calls, wall_s)

    def as_dict(self) -> dict[str, Any]:
        return {"version": BUDGET_VERSION, **asdict(self)}


class BudgetedModelBroker:
    def __init__(self, root: Path, runtime: Any, client: Any, tokenizer: Any, cap: EqualBudget, *,
                 seed: int, fan_out: int = 3, secrets: tuple[str, ...] = (), timeout: float = 30.0,
                 read_only: bool = False, prior_usage: Mapping[str, Any] | None = None) -> None:
        if client.slot_context is None or not client.service.use_grammars or client.service.recorder is not None:
            raise ValueError("a broker needs a bounded grammar-enabled client")
        self.root, self.runtime, self.tokenizer, self.cap = Path(root), runtime, tokenizer, cap
        self.client = copy(client)
        self.client.seed = seed
        self.secrets, self.timeout = tuple(secrets), timeout
        self.budget = TeamBudget(TeamLimits(cap.calls, cap.tokens, cap.wall_s, cap.tools,
                                           max_artifact_bytes=65536, max_fan_out=fan_out))
        if prior_usage is not None:
            self.budget.restore("earlier-attempts", Role.SINGLE, charged_tokens=prior_usage["charged_tokens"],
                                usage={"prompt_tokens": prior_usage["prompt_tokens"],
                                       "completion_tokens": prior_usage["completion_tokens"],
                                       "model_calls": sum(prior_usage["calls_by_role"].values()),
                                       "tool_calls": prior_usage["tool_calls"]})
        self.prior_usage = prior_usage
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._tool_count = 0
        self._denial: str | None = None
        self.read_only = read_only
        if read_only:
            self.trace = SimpleNamespace(records=AttemptTrace.read(self.root / "attempt.jsonl", complete=True))
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self.trace = AttemptTrace(self.root)
        self._calls = sum(row["event"] == "request_started" for row in self.trace.records)
        self._tool_count = sum(row["event"] == "tool_intent" for row in self.trace.records)
        self._restore()
        identity = {"cap": cap.as_dict(), "seed": seed, "model_sha256": canonical_hash(self.client.settings()),
                    "prior_usage_sha256": canonical_hash(prior_usage)}
        if not self.trace.records and not read_only:
            self.trace.emit("broker_started", **identity)
        elif self.trace.records and any(self.trace.records[0].get(key) != value for key, value in identity.items()):
            raise ValueError("broker resume settings differ")

    def _restore(self) -> None:
        traces = [self.root / "attempt.jsonl"]
        for trace in traces:
            rows = AttemptTrace.read(trace)
            self._denial = next((r["reason"] for r in rows if r["event"] == "denied"), None)
            starts = {r["seq"]: r for r in rows if r["event"] == "model_started"}
            finishes = {r["index"]: r for r in rows if r["event"] == "model_finished"}
            prompt = sum(r["prompt_tokens"] for r in finishes.values())
            completion = sum(r["completion_tokens"] for r in finishes.values())
            held = sum(r["prompt_tokens"] + r["completion_cap"] for i, r in starts.items() if i not in finishes)
            if rows:
                self.budget.restore("broker-prefix", Role.SINGLE, charged_tokens=prompt + completion + held,
                                    usage={"prompt_tokens": prompt, "completion_tokens": completion,
                                           "model_calls": len(starts), "tool_calls": self._tool_count})

    @property
    def denial(self) -> str | None:
        return self._denial

    def _deny(self, exc: Exhausted) -> None:
        reason = "did_not_fit" if exc.resource == "context" else "budget_exhausted"
        with self._lock:
            if self._denial is None:
                self._denial = reason
                self.trace.emit("denied", reason=reason, resource=exc.resource)

    @contextmanager
    def _scope(self, role: str, request_sha256: str, client: Any = None) -> Iterator[BudgetedClient]:
        with self._lock:
            occurrence = self._calls
            self._calls += 1
            self.trace.emit("request_started", occurrence=occurrence, role=role, request_sha256=request_sha256)
        owner = f"broker:{self.root.resolve()}:{occurrence}"
        slot_role = ROLE_SLOT.get(role)
        if slot_role is None:
            slot_role = Role(role)
        try:
            admission = self.budget.start_control(owner, slot_role)
        except Exhausted as exc:
            self._deny(exc)
            self.trace.emit("request_finished", occurrence=occurrence, status=exc.resource, response_sha256=None)
            raise
        wrapped = BudgetedClient(client or self.client, self.runtime, admission, self._cancel, self.trace,
                                 self.tokenizer, allowed=(), final_schema=None, identity={},
                                 request_timeout_s=self.timeout, owner=owner, logical_role=role, occurrence=occurrence)
        try:
            yield wrapped
        except Exhausted as exc:
            self._deny(exc)
            self.trace.emit("request_finished", occurrence=occurrence, status=exc.resource, response_sha256=None)
            raise
        except BaseException:
            self.trace.emit("request_finished", occurrence=occurrence, status="interrupted", response_sha256=None)
            raise
        finally:
            admission.close()

    def complete(self, role: str, messages: Any, tools: Any = (), *, allowed: tuple[str, ...] = (),
                 schema: Any = None, repair: bool = True, identity: str | None = None) -> ModelTurn:
        client = self.client
        if not repair:
            from dataclasses import replace
            client = copy(client)
            client.service = copy(client.service)
            client.service.repair_policy = replace(client.service.repair_policy, max_repairs=0)
        request = canonical_hash({"messages": list(messages), "tools": list(tools), "allowed": allowed, "schema": schema})
        if identity is not None:
            earlier = next((r for r in self.trace.records if r["event"] == "role_reply" and r["identity"] == identity), None)
            if earlier is not None:
                if earlier["request_sha256"] != request or earlier["role"] != role:
                    raise ValueError("recorded role request differs")
                row = earlier["reply"]
                return ModelTurn(TurnKind(row["kind"]), row["assistant_message"],
                                 tuple(ToolCall.from_openai(c) for c in row["tool_calls"]),
                                 row["content"], None, row["prompt_tokens"], row["completion_tokens"], row["error_code"])
        try:
            with self._scope(role, request, client) as wrapped:
                options = {"allowed_tool_names": allowed} if allowed or schema is not None else {}
                turn = client.complete(messages, tools, final_schema=schema, generate=wrapped.generate, **options)
                if identity is not None:
                    message = dict(turn.assistant_message or {})
                    message.pop("reasoning_content", None)
                    reply = _redact({"kind": turn.kind.value, "assistant_message": message or None,
                                     "tool_calls": [c.to_openai() for c in turn.tool_calls], "content": turn.content,
                                     "prompt_tokens": turn.prompt_tokens, "completion_tokens": turn.completion_tokens,
                                     "error_code": turn.error_code}, self.secrets)
                    self.trace.emit("role_reply", identity=identity, role=role, request_sha256=request,
                                    reply=reply, response_sha256=canonical_hash(reply))
                self.trace.emit("request_finished", occurrence=wrapped.occurrence, status=turn.kind.value,
                                response_sha256=canonical_hash([turn.content, turn.error_code]))
                return turn
        except Exhausted as exc:
            return ModelTurn.failure(TurnKind.FATAL_ERROR, self.denial or exc.resource, "team admission denied")

    def service(self, role: str) -> Any:
        """Expose the existing Toolsmith service to Waypoint, with admission at its physical generation seam."""
        source = self.client.service
        service = copy(source)
        def chat(request: Any, **options: Any) -> Any:
            request = request.model_copy(update={"seed": self.client.seed, "temperature": self.client.temperature,
                                                 "model": self.client.profile.model,
                                                 "max_tokens": min(request.max_tokens, self.client.max_tokens)})
            digest = canonical_hash(request.model_dump(mode="json"))
            try:
                with self._scope(role, digest) as wrapped:
                    options.pop("id_slot", None)  # the broker forwards the actual physical lease
                    response = source.chat(request, generate=wrapped.generate, **options)
                    self.trace.emit("request_finished", occurrence=wrapped.occurrence, status="ok",
                                    response_sha256=canonical_hash(response.get("choices")))
                    return response
            except Exhausted as exc:
                raise APIError("team admission denied", status_code=503, code=self.denial or exc.resource) from None
        service.chat = chat
        return service

    def subtask_client(self) -> Any:
        client = copy(self.client)
        finish = client.complete
        def complete(messages: Any, tools: Any, **options: Any) -> Any:
            digest = canonical_hash({"messages": list(messages), "tools": list(tools)})
            try:
                with self._scope("node_agent", digest) as wrapped:
                    options.pop("id_slot", None)
                    turn = finish(messages, tools, generate=wrapped.generate, **options)
                    self.trace.emit("request_finished", occurrence=wrapped.occurrence, status=turn.kind.value,
                                    response_sha256=canonical_hash([turn.content, turn.error_code]))
                    return turn
            except Exhausted:
                return ModelTurn.failure(TurnKind.FATAL_ERROR, self.denial or "budget_exhausted", "team admission denied")
        client.complete = complete
        return client

    def tool_intent(self, role: str, name: str, digest: str, *, possible_effect: bool) -> int:
        with self._lock:
            try:
                with self._tool_scope() as admission:
                    admission.charge("tool_calls")
            except Exhausted as exc:
                self._deny(exc)
                raise
            self._tool_count += 1
            return self.trace.emit("tool_intent", role=role, tool=name, arguments_sha256=digest,
                                   possible_effect=possible_effect)

    @contextmanager
    def _tool_scope(self) -> Iterator[Any]:
        admission = self.budget.start_control(f"tool:{self._tool_count}", Role.WORKER, tools_only=True)
        try:
            yield admission
        finally:
            admission.close()

    def worker_runner(self, directory: Path, registry: Any, policy: Any, store_factory: Any) -> WorkerRunner:
        return WorkerRunner(directory, self.runtime, self.budget, self.client, self.tokenizer, registry, policy,
                            store_factory=store_factory, secrets=self.secrets, request_timeout_s=self.timeout,
                            capture_final_state=True, brokered_run=True)


class BudgetedExecutor(SequentialExecutor):
    """Waypoint's normal executor with a host-owned admission check before a tool dispatch."""

    def __init__(self, broker: BudgetedModelBroker) -> None:
        self.broker = broker

    def run(self, call: Any, registry: Any, store: Any, **options: Any) -> Any:
        index = self.broker.tool_intent("worker", call.name, canonical_hash(call.arguments),
                                       possible_effect=registry.policy(call.name).effect.value != "read")
        result = super().run(call, registry, store, **options)
        with self.broker._lock:
            state = store.to_dict()
            state_file = f"tool-state-{index}.json"
            atomic_write_json(self.broker.root / state_file, state)
            self.broker.trace.emit("tool_returned", index=index, ok=result.ok,
                                   result_sha256=canonical_hash(result.content()), state_file=state_file,
                                   state_sha256=canonical_hash(state))
        return result
