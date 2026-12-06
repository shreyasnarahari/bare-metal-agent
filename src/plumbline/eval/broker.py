"""The central slot-leased recording model broker and the bounded IPC to isolated benchmark drivers.

**Request envelopes.** A driver never talks to a model. It sends a bounded,
validated ``BrokerRequest`` ``(request_id, episode_id, call_name, purpose,
model_profile, messages, tools, sampling, schema)`` over its IPC channel. The
envelope is refused (``invalid_request``) for an unknown purpose, a model profile
outside the declared local allowlist (no hosted default can be routed), an
unsupported role, unknown sampling keys, or a size above the byte, message, or
tool ceilings.

**Tool schemas.** Upstream tool schemas are normalized once, by reviewed rules
(``normalize_schema``: local references inlined, declared-property objects
closed, a free-form ``anyOf`` alternative dropped only beside a structured one,
non-validating numeric ``format`` annotations dropped),
and every change is counted in the call's record; anything else Toolsmith cannot
constrain is ``constraint_unsupported``.

**Broker.** ``PlumblineModelBroker`` lives in the parent process next to the
phase's ``PlumblineRuntime``. For each request it first serves an exact
recorded reply (``BrokerRecorder``: by request content hash and occurrence),
then, only if live calls are allowed, acquires the purpose's slot lease for the
whole call (agent calls ``Purpose.AGENT``, user-simulator calls the Plumbline
``user_simulator`` purpose on an agent slot, judges ``Purpose.JUDGE``), invokes
Toolsmith native chat (``ToolsmithService.chat`` with the lease's slot), records
the request/response hashes, usage, timings, and slot, and returns a bounded
OpenAI-compatible response record. ``allow_live=False`` refuses any unrecorded
request (``unrecorded_request``), so ordinary replay makes no model call.

Toolsmith outcomes are classified, never hidden: a parse/validation failure,
truncation, or empty output after Toolsmith's repairs is ``model_output_invalid``
(an agent outcome, returned to the driver as a reply with no content and no
calls); a schema Toolsmith cannot constrain is ``constraint_unsupported`` (the
item is ineligible for this profile); a malformed history is
``invalid_request`` (a harness defect); a backend or transport failure is
``infrastructure`` (retried by the unit runner, never scored).

**IPC.** ``DriverProcess`` starts one long-lived driver with fixed argv
(``python -s -P <driver>``), a minimal secret-free environment
(``driver_environment``), and line-delimited JSON on stdin/stdout. Every
message carries the IPC version; every request gets exactly one response;
lines are bounded; each episode has a deadline. A protocol violation, an
oversized line, an exited driver, or a missed deadline is an
``InfrastructureError`` and the driver is killed (no zombie keeps a lease). A
bounded fleet of such drivers (one per episode worker) is the only process
parallelism; there is no per-episode process pool.

The parent keeps ``LOCAL_KEY``/``HF_TOKEN``; no secret is ever sent through IPC,
written into a request, or placed in a driver's environment or ``llm_args``.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

BROKER_VERSION = 1
IPC_VERSION = 1
PURPOSES = ("agent", "user_simulator", "judge", "confidence")
ROLES = ("system", "user", "assistant", "tool")
SAMPLING_KEYS = ("temperature", "seed", "max_tokens", "tool_choice", "top_p")
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_MESSAGES = 1024
MAX_TOOLS = 256
MAX_LINE_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_TOKENS = 4096
MODEL_OUTPUT_CODES = ("completion_truncated", "empty_model_response", "unexpected_tool_call",
                      "invalid_structured_output_json")
CONSTRAINT_CODES = ("unsupported_schema", "grammar_compilation_failed", "thinking_with_grammar_unsupported")
INFRASTRUCTURE_CODES = ("backend_error", "invalid_backend_response")
SECRET_ENV = ("HF_TOKEN", "LOCAL_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "HUGGING_FACE_HUB_TOKEN", "AWS_ACCESS_KEY_ID",
              "AWS_SECRET_ACCESS_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY", "MISTRAL_API_KEY", "COHERE_API_KEY")


class BrokerError(RuntimeError):
    """A request the broker refused or could not serve; ``code`` says which (module docstring)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class InfrastructureError(RuntimeError):
    """A transport, driver-process, or backend failure: retried by the unit runner, never a task result."""


def lease_purpose(purpose: str) -> Any:
    """The runtime purpose a call leases under (Plumbline counters keep the exact purpose name)."""
    from waypoint.types import Purpose

    return {"agent": Purpose.AGENT, "judge": Purpose.JUDGE}.get(purpose, purpose)


@dataclass(frozen=True)
class BrokerRequest:
    request_id: str
    episode_id: str
    call_name: str
    purpose: str
    model_profile: str
    messages: tuple[Mapping[str, Any], ...]
    tools: tuple[Mapping[str, Any], ...] = ()
    sampling: Mapping[str, Any] = field(default_factory=dict)
    schema: Mapping[str, Any] | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], *, profiles: Sequence[str], max_tokens: int = DEFAULT_MAX_TOKENS
                  ) -> BrokerRequest:
        """A validated envelope, or ``BrokerError('invalid_request' | 'profile_not_allowed')`` with the first problem."""
        if not isinstance(value, Mapping):
            raise BrokerError("invalid_request", "the request is not an object")
        expected = {"request_id", "episode_id", "call_name", "purpose", "model_profile", "messages", "tools", "sampling",
                    "schema"}
        unknown = set(value) - expected
        if unknown:
            raise BrokerError("invalid_request", f"unknown fields {sorted(unknown)}")
        size = len(json.dumps(value, default=str))
        if size > MAX_REQUEST_BYTES:
            raise BrokerError("invalid_request", f"the request is {size} bytes (ceiling {MAX_REQUEST_BYTES})")
        for name in ("request_id", "episode_id", "call_name"):
            item = value.get(name)
            if not isinstance(item, str) or not item or len(item) > 200:
                raise BrokerError("invalid_request", f"{name} must be a non-empty string of at most 200 characters")
        if value.get("purpose") not in PURPOSES:
            raise BrokerError("invalid_request", f"purpose must be one of {PURPOSES}")
        if value.get("model_profile") not in profiles:
            raise BrokerError("profile_not_allowed", f"model profile {value.get('model_profile')!r} is not a declared local "
                                                     "profile (no hosted default is ever routed)")
        messages = value.get("messages")
        if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
            raise BrokerError("invalid_request", f"messages must be a non-empty list of at most {MAX_MESSAGES}")
        for index, message in enumerate(messages):
            if not isinstance(message, Mapping) or message.get("role") not in ROLES:
                raise BrokerError("invalid_request", f"message {index} has no supported role")
        tools = value.get("tools") or []
        if not isinstance(tools, list) or len(tools) > MAX_TOOLS:
            raise BrokerError("invalid_request", f"tools must be a list of at most {MAX_TOOLS}")
        sampling = dict(value.get("sampling") or {})
        if set(sampling) - set(SAMPLING_KEYS):
            raise BrokerError("invalid_request", f"unknown sampling keys {sorted(set(sampling) - set(SAMPLING_KEYS))}")
        temperature = sampling.get("temperature", 0.0)
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature < 0:
            raise BrokerError("invalid_request", "temperature must be a non-negative number")
        tokens = sampling.get("max_tokens", max_tokens)
        if not isinstance(tokens, int) or isinstance(tokens, bool) or not 0 < tokens <= max_tokens:
            raise BrokerError("invalid_request", f"max_tokens must be in [1, {max_tokens}]")
        seed = sampling.get("seed")
        if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
            raise BrokerError("invalid_request", "seed must be an integer or null")
        schema = value.get("schema")
        if schema is not None and not isinstance(schema, Mapping):
            raise BrokerError("invalid_request", "schema must be an object or null")
        return cls(value["request_id"], value["episode_id"], value["call_name"], value["purpose"], value["model_profile"],
                   tuple(dict(message) for message in messages), tuple(dict(tool) for tool in tools),
                   {**sampling, "max_tokens": tokens}, dict(schema) if schema is not None else None)

    def as_dict(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "episode_id": self.episode_id, "call_name": self.call_name,
                "purpose": self.purpose, "model_profile": self.model_profile, "messages": [dict(m) for m in self.messages],
                "tools": [dict(t) for t in self.tools], "sampling": dict(self.sampling),
                "schema": dict(self.schema) if self.schema is not None else None}

    @property
    def content_sha256(self) -> str:
        """The recording key: everything except the driver-assigned ``request_id``."""
        value = self.as_dict()
        value.pop("request_id")
        return canonical_hash(value)


class BrokerRecorder:
    """Append-only recorded replies (``broker.jsonl``) served by content hash and occurrence before any live call."""

    def __init__(self, path: str | Path, *, allow_live: bool = True) -> None:
        self.path, self.allow_live = Path(path), allow_live
        self.recorded: dict[str, list[dict[str, Any]]] = {}
        self.seen: Counter = Counter()
        self.served = 0
        self.live = 0
        self.torn = False
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    self.torn = True  # a torn last line is not trusted
                    break
                if record.get("record_sha256") != canonical_hash({k: v for k, v in record.items() if k != "record_sha256"}):
                    self.torn = True
                    break
                self.recorded.setdefault(record["request_sha256"], []).append(record)

    def serve(self, request: BrokerRequest) -> dict[str, Any] | None:
        with self._lock:
            index = self.seen[request.content_sha256]
            self.seen[request.content_sha256] += 1
            previous = self.recorded.get(request.content_sha256, [])
            if index < len(previous):
                self.served += 1
                return previous[index]
        return None

    def append(self, record: Mapping[str, Any]) -> dict[str, Any]:
        value = {**dict(record)}
        value["record_sha256"] = canonical_hash(value)
        with self._lock:
            self.live += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self.recorded.setdefault(value["request_sha256"], []).append(value)
        return value

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [record for items in self.recorded.values() for record in items]


def _response(profile: str, message: Mapping[str, Any], usage: Mapping[str, Any], *, finish: str, status: str,
              error: str | None, source: str) -> dict[str, Any]:
    calls = [{"id": call["id"], "type": "function",
              "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}}
             for call in message.get("tool_calls") or []]
    body: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
    if calls:
        body["tool_calls"] = calls
    return {"object": "chat.completion", "model": profile,
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else finish, "message": body}],
            "usage": {key: int(usage.get(key) or 0) for key in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "plumbline": {"status": status, "error_code": error, "source": source}}


class PlumblineModelBroker:
    """Slot-leased, recorded Toolsmith native-chat calls for isolated drivers (module docstring)."""

    def __init__(self, service_factory: Callable[[str], Any], runtime: Any, *, profiles: Mapping[str, Mapping[str, Any]],
                 recorder: BrokerRecorder | None = None, max_tokens: int = DEFAULT_MAX_TOKENS,
                 secrets: Sequence[str] = ()) -> None:
        if not profiles:
            raise ValueError("declare at least one local model profile")
        for name, profile in profiles.items():
            if not isinstance(profile.get("model"), str) or profile.get("local") is not True:
                raise ValueError(f"profile {name!r} must be a local profile with a model name")
        self.service_factory, self.runtime, self.profiles = service_factory, runtime, dict(profiles)
        self.recorder, self.max_tokens = recorder, max_tokens
        self.secrets = tuple(secret for secret in secrets if secret)
        self.counts: Counter = Counter()
        self._lock = threading.Lock()

    def with_recorder(self, recorder: BrokerRecorder) -> PlumblineModelBroker:
        """The same broker writing to another unit's recording (shares the service, runtime, and profiles)."""
        clone = PlumblineModelBroker(self.service_factory, self.runtime, profiles=self.profiles, recorder=recorder,
                                     max_tokens=self.max_tokens, secrets=self.secrets)
        clone.counts = self.counts
        clone._lock = self._lock
        return clone

    def _count(self, *keys: str) -> None:
        with self._lock:
            for key in keys:
                self.counts[key] += 1

    def _scrub(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "[REDACTED]")
        return text

    def handle(self, value: Mapping[str, Any]) -> dict[str, Any]:
        """Serve one driver request (module docstring); raises ``BrokerError`` or ``InfrastructureError``."""
        request = BrokerRequest.from_dict(value, profiles=tuple(self.profiles), max_tokens=self.max_tokens)
        blob = json.dumps(request.as_dict(), default=str)
        if any(secret in blob for secret in self.secrets):
            raise BrokerError("invalid_request", "a request carried a session secret")
        if self.recorder is not None:
            recorded = self.recorder.serve(request)
            if recorded is not None:
                self._count(f"recorded:{request.purpose}")
                response = dict(recorded["response"])
                response["plumbline"] = {**response.get("plumbline", {}), "source": "recorded"}
                return response
            if not self.recorder.allow_live:
                raise BrokerError("unrecorded_request", f"{request.call_name} ({request.content_sha256[:12]}) is not recorded")
        response, meta = self._live(request)
        self._count(f"live:{request.purpose}", f"call:{request.call_name}")
        if self.recorder is not None:
            self.recorder.append({"version": BROKER_VERSION, "request_sha256": request.content_sha256,
                                  "request_id": request.request_id, "episode_id": request.episode_id,
                                  "call_name": request.call_name, "purpose": request.purpose,
                                  "model_profile": request.model_profile, "response": response, **meta})
        return response

    def _live(self, request: BrokerRequest) -> tuple[dict[str, Any], dict[str, Any]]:
        from toolsmith.api import APIError, ChatCompletionRequest

        profile = self.profiles[request.model_profile]
        sampling = request.sampling
        options: dict[str, Any] = {}
        if request.schema is not None:
            options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": f"{request.call_name}_output"[:64], "strict": True, "schema": dict(request.schema)}}
        tools, normalized = normalize_tools(request.tools)
        chat = ChatCompletionRequest(
            model=profile["model"], messages=[dict(message) for message in request.messages], tools=tools,
            tool_choice=(sampling.get("tool_choice") or "auto") if tools else None, max_tokens=sampling["max_tokens"],
            temperature=float(sampling.get("temperature", profile.get("temperature", 0.0))), seed=sampling.get("seed"),
            chat_template_kwargs={"enable_thinking": bool(profile.get("enable_thinking", False))}, **options)
        started = time.perf_counter()
        slot = None
        status, error, message, usage, finish = "ok", None, {"content": None}, {}, "stop"
        try:
            if self.runtime is not None:
                with self.runtime.leased(request.episode_id, lease_purpose(request.purpose), cap=None) as lease:
                    slot = getattr(lease, "slot_id", None)
                    reply = self.service_factory(request.episode_id).chat(chat, id_slot=slot)
            else:
                reply = self.service_factory(request.episode_id).chat(chat, id_slot=None)
            choice = (reply.get("choices") or [{}])[0]
            message = dict(choice.get("message") or {})
            finish = choice.get("finish_reason") or "stop"
            usage = dict(reply.get("usage") or {})
        except APIError as exc:
            code = exc.code
            if code in INFRASTRUCTURE_CODES:
                raise InfrastructureError(self._scrub(f"backend:{code}")) from None
            if code in CONSTRAINT_CODES:
                raise BrokerError("constraint_unsupported", self._scrub(str(exc))[:300]) from None
            if exc.status_code == 500 or code in MODEL_OUTPUT_CODES:
                status, error, finish = "model_output_invalid", code, "error"
            else:
                raise BrokerError("invalid_request", self._scrub(f"{code}: {exc}")[:300]) from None
        except (BrokerError, InfrastructureError):
            raise
        except Exception as exc:  # noqa: BLE001 - every transport/backend failure is infrastructure, never a score
            raise InfrastructureError(self._scrub(f"{type(exc).__name__}: {exc}")[:300]) from None
        meta = {"slot_id": slot, "wall_s": round(time.perf_counter() - started, 6), "status": status,
                "error_code": error, "normalized_tools": normalized, "lease_purpose": getattr(lease_purpose(request.purpose), "value",
                                                               lease_purpose(request.purpose))}
        return _response(request.model_profile, message, usage, finish=finish, status=status, error=error,
                         source="live"), meta

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return dict(sorted(self.counts.items()))


class ScriptedChatService:
    """CPU stand-in for ``ToolsmithService.chat``: ``script(request) -> assistant message`` (plumbing evidence only)."""

    def __init__(self, script: Callable[[Any], Mapping[str, Any]]) -> None:
        self.script = script
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def chat(self, request: Any, *, id_slot: int | None = None, **options: Any) -> dict[str, Any]:
        with self._lock:
            self.calls.append({"id_slot": id_slot, "messages": len(request.messages), "tools": len(request.tools),
                               "temperature": request.temperature, "seed": request.seed})
        message = dict(self.script(request))
        message.setdefault("role", "assistant")
        message.setdefault("content", None)
        return {"choices": [{"index": 0, "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                             "message": message}],
                "usage": {"prompt_tokens": 32, "completion_tokens": 8, "total_tokens": 40}}


# Tool-schema normalization (reviewed; recorded per call)


def _free_form(node: Any) -> bool:
    return isinstance(node, Mapping) and node.get("type") == "object" and "properties" not in node and \
        node.get("additionalProperties", True) is not False


def normalize_schema(schema: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """A public tool's parameter schema in the form Toolsmith's grammar constrains, with every change listed.

    Upstream benchmark schemas (BFCL's ``convert_to_tool``, tau2-bench's pydantic ``openai_schema``) omit
    ``additionalProperties`` and may use local ``$defs``/``$ref``. The reviewed rules: inline local references
    (``ref_inlined``; recursion refused); close every object that declares ``properties`` (``object_closed``: the
    executors reject undeclared arguments anyway); and drop a free-form object alternative of an ``anyOf`` only when a
    structured alternative exists (``free_form_alternative_dropped``: upstream coerces such dicts into the structured
    type); and drop a ``format`` annotation on a number or integer (``numeric_format_dropped``: JSON Schema does not
    validate numeric formats, and BFCL's converter only writes ``float``). A free-form object with no structured alternative is left as is, so Toolsmith refuses it and the item is
    listed ``ineligible:constraint_unsupported``, never silently loosened or narrowed."""
    import copy

    root = copy.deepcopy(dict(schema))
    defs = {**dict(root.pop("$defs", {}) or {}), **dict(root.pop("definitions", {}) or {})}
    changes: list[str] = []

    def walk(node: Any, depth: int, active: tuple[str, ...]) -> Any:
        if depth > 64:
            raise BrokerError("constraint_unsupported", "schema nesting deeper than 64")
        if isinstance(node, list):
            return [walk(item, depth + 1, active) for item in node]
        if not isinstance(node, Mapping):
            return node
        node = dict(node)
        reference = node.pop("$ref", None)
        if isinstance(reference, str):
            name = reference.rsplit("/", 1)[-1]
            if not reference.startswith(("#/$defs/", "#/definitions/")) or name not in defs or name in active:
                raise BrokerError("constraint_unsupported", f"unresolvable or recursive reference {reference!r}")
            changes.append("ref_inlined")
            node = {**copy.deepcopy(dict(defs[name])), **node}
            active = (*active, name)
        out = {key: walk(value, depth + 1, active) for key, value in node.items()}
        if isinstance(out.get("anyOf"), list):
            structured = [item for item in out["anyOf"] if not _free_form(item)]
            if structured and len(structured) < len(out["anyOf"]):
                changes.append("free_form_alternative_dropped")
                out["anyOf"] = structured
            if len(out["anyOf"]) == 1:
                branch = out.pop("anyOf")[0]
                out = {**{k: v for k, v in out.items() if k not in branch}, **branch}
        if out.get("type") in ("number", "integer") and isinstance(out.get("format"), str):
            out.pop("format")  # a non-validating numeric annotation (BFCL's converter writes "float")
            changes.append("numeric_format_dropped")
        if "properties" in out and "additionalProperties" not in out:
            out["additionalProperties"] = False
            changes.append("object_closed")
        return out

    return walk(root, 0, ()), changes


def normalize_tools(tools: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Every tool with its parameters normalized (``normalize_schema``) and the counted changes."""
    import copy
    from collections import Counter as _Counter

    counted: _Counter = _Counter()
    out = []
    for tool in tools:
        tool = copy.deepcopy(dict(tool))
        function = dict(tool.get("function") or {})
        if isinstance(function.get("parameters"), Mapping):
            function["parameters"], changes = normalize_schema(function["parameters"])
            counted.update(changes)
        tool["function"] = function
        out.append(tool)
    return out, dict(sorted(counted.items()))


# Driver IPC


def driver_environment(*, home: str | Path, threads: int, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """A minimal, secret-free, offline driver environment (module docstring); never inherits the parent's."""
    threads = max(1, int(threads))
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
           "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
           "LITELLM_LOCAL_MODEL_COST_MAP": "True", "NO_PROXY": "*", "no_proxy": "*",
           "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads),
           "OPENBLAS_NUM_THREADS": str(threads), "NUMEXPR_NUM_THREADS": str(threads),
           "PLUMBLINE_DRIVER_THREADS": str(threads)}
    for name, value in (extra or {}).items():
        if name in SECRET_ENV or name.upper().endswith(("_TOKEN", "_API_KEY", "_SECRET")):
            raise ValueError(f"{name} looks like a secret; drivers never receive one")
        env[name] = str(value)
    return env


def driver_argv(python: str | Path, driver: str | Path, *args: str) -> list[str]:
    from .drivers import DRIVER_FLAGS

    return [str(python), *DRIVER_FLAGS, str(Path(driver).resolve()), *args]


class DriverProcess:
    """One long-lived isolated driver speaking line-delimited JSON (module docstring)."""

    def __init__(self, argv: Sequence[str], env: Mapping[str, str], *, cwd: str | Path, log_path: str | Path,
                 start_timeout_s: float = 300.0, max_line_bytes: int = MAX_LINE_BYTES) -> None:
        self.argv, self.env, self.cwd = list(argv), dict(env), Path(cwd)
        self.log_path, self.start_timeout_s, self.max_line_bytes = Path(log_path), start_timeout_s, max_line_bytes
        self.process: subprocess.Popen | None = None
        self.ready: dict[str, Any] | None = None
        self._lines: queue.Queue = queue.Queue()
        self._reader: threading.Thread | None = None
        self._log = None
        self.episodes = 0

    def start(self) -> dict[str, Any]:
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                        env=self.env, cwd=self.cwd, bufsize=0)
        self._reader = threading.Thread(target=self._read, name="plumbline-driver-reader", daemon=True)
        self._reader.start()
        message = self._next(time.monotonic() + self.start_timeout_s)
        if message.get("type") != "ready" or message.get("ipc_version") != IPC_VERSION:
            self.kill()
            raise InfrastructureError(f"driver did not report ready on IPC v{IPC_VERSION}: {str(message)[:200]}")
        self.ready = message
        return message

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        stream = self.process.stdout
        while True:
            line = stream.readline(self.max_line_bytes + 1)
            if not line:
                self._lines.put(("eof", None))
                return
            if len(line) > self.max_line_bytes or not line.endswith(b"\n"):
                self._lines.put(("oversized", len(line)))
                return
            try:
                self._lines.put(("message", json.loads(line)))
            except ValueError:
                self._lines.put(("garbled", line[:120]))
                return

    def _next(self, deadline: float) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            self.kill()
            raise InfrastructureError("driver deadline exceeded")
        try:
            kind, value = self._lines.get(timeout=remaining)
        except queue.Empty:
            self.kill()
            raise InfrastructureError("driver deadline exceeded") from None
        if kind != "message":
            code = self.process.poll() if self.process is not None else None
            self.kill()
            raise InfrastructureError(f"driver {kind} (exit {code}): {str(value)[:120]}")
        if not isinstance(value, dict) or value.get("ipc_version") != IPC_VERSION:
            self.kill()
            raise InfrastructureError("driver message without the IPC version")
        return value

    def _send(self, value: Mapping[str, Any]) -> None:
        if self.process is None or self.process.stdin is None or self.process.poll() is not None:
            raise InfrastructureError("driver is not running")
        data = (json.dumps({**dict(value), "ipc_version": IPC_VERSION}, ensure_ascii=False) + "\n").encode()
        if len(data) > self.max_line_bytes:
            raise InfrastructureError(f"an IPC message of {len(data)} bytes exceeds the ceiling")
        try:
            self.process.stdin.write(data)
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            self.kill()
            raise InfrastructureError(f"driver pipe closed: {type(exc).__name__}") from None

    def run_episode(self, episode_id: str, task: Mapping[str, Any], handle: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                    *, deadline_s: float) -> dict[str, Any]:
        """Send one episode, answer each model request through ``handle`` exactly once, and return its result."""
        if self.ready is None:
            self.start()
        deadline = time.monotonic() + deadline_s
        self._send({"type": "episode", "episode_id": episode_id, "task": dict(task)})
        answered: set[str] = set()
        while True:
            message = self._next(deadline)
            kind = message.get("type")
            if message.get("episode_id") != episode_id:
                self.kill()
                raise InfrastructureError("driver message for another episode")
            if kind == "model_request":
                request = message.get("request") or {}
                request_id = request.get("request_id")
                if not isinstance(request_id, str) or request_id in answered:
                    self.kill()
                    raise InfrastructureError("driver repeated or omitted a request id")
                answered.add(request_id)
                if request.get("episode_id") != episode_id:
                    self.kill()
                    raise InfrastructureError("a model request names another episode")
                try:
                    response = handle(request)
                    self._send({"type": "model_response", "episode_id": episode_id, "request_id": request_id,
                                "response": dict(response)})
                except BrokerError as exc:
                    self._send({"type": "model_error", "episode_id": episode_id, "request_id": request_id,
                                "error": {"code": exc.code, "message": str(exc)[:500]}})
                except InfrastructureError as exc:
                    self._send({"type": "model_error", "episode_id": episode_id, "request_id": request_id,
                                "error": {"code": "infrastructure", "message": str(exc)[:500]}})
            elif kind == "episode_result":
                self.episodes += 1
                return dict(message.get("result") or {})
            elif kind == "episode_error":
                self.episodes += 1
                error = message.get("error") or {}
                if error.get("code") == "infrastructure":
                    raise InfrastructureError(str(error.get("message"))[:300])
                return {"status": "driver_error", "error": {"code": str(error.get("code")),
                                                            "type": str(error.get("type")),
                                                            "message": str(error.get("message"))[:500]}}
            else:
                self.kill()
                raise InfrastructureError(f"unknown driver message type {kind!r}")

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if self._log is not None:
            self._log.close()
            self._log = None
        self.ready = None

    def close(self, timeout: float = 10.0) -> None:
        if self.process is not None and self.process.poll() is None:
            try:
                self._send({"type": "shutdown"})
                self.process.wait(timeout=timeout)
            except (InfrastructureError, subprocess.TimeoutExpired):
                pass
        self.kill()

    def __enter__(self) -> DriverProcess:
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class DriverFleet:
    """A bounded set of long-lived drivers (one per episode worker); never a process per episode."""

    def __init__(self, factory: Callable[[int], DriverProcess], size: int) -> None:
        if size < 1:
            raise ValueError("a driver fleet needs at least one driver")
        self.factory, self.size = factory, size
        self._free: queue.Queue = queue.Queue()
        self._all: list[DriverProcess] = []
        self._lock = threading.Lock()
        self.started = 0
        self.restarts = 0
        for index in range(size):
            self._free.put(index)
        self._drivers: dict[int, DriverProcess | None] = {index: None for index in range(size)}

    def acquire(self) -> tuple[int, DriverProcess]:
        index = self._free.get()
        with self._lock:
            driver = self._drivers[index]
            if driver is None or driver.ready is None:
                if driver is not None:
                    self.restarts += 1
                driver = self.factory(index)
                self._drivers[index] = driver
                self._all.append(driver)
                self.started += 1
        if driver.ready is None:
            try:
                driver.start()
            except InfrastructureError:
                self._free.put(index)
                raise
        return index, driver

    def release(self, index: int) -> None:
        self._free.put(index)

    def close(self) -> None:
        with self._lock:
            drivers = [driver for driver in self._drivers.values() if driver is not None]
        for driver in drivers:
            driver.close()

    def stats(self) -> dict[str, Any]:
        return {"size": self.size, "started": self.started, "restarts": self.restarts,
                "episodes": sum(driver.episodes for driver in self._all)}


__all__ = [
    "BROKER_VERSION",
    "BrokerError",
    "BrokerRecorder",
    "BrokerRequest",
    "DriverFleet",
    "DriverProcess",
    "IPC_VERSION",
    "InfrastructureError",
    "PURPOSES",
    "PlumblineModelBroker",
    "ScriptedChatService",
    "driver_argv",
    "driver_environment",
    "lease_purpose",
    "normalize_schema",
    "normalize_tools",
]
