"""Condition faults: the existing Steadyhand tool-fault schedule, and Plumbline's own raw-model fault schedule.

**Tool faults (existing Steadyhand path).** ``tool_schedule`` resolves a fault
profile for one episode with Steadyhand's own ``build_schedule(seed, pins,
overlay=RandomOverlay(...))`` from a local seeded generator, never global
randomness. The resolved pins (explicit pins and the overlay's pre-drawn pins,
tagged ``source="overlay"``) become a Waypoint fault variant of a per-episode
derived task, so the unchanged Waypoint ReAct runner hands the schedule to
Steadyhand's ``FaultInjector`` after policy authorization: validation, the
repeated-call guard, ``SecurityGate``, then the fault, then the handler. A
denied call never reaches the injector and consumes no fault index. Explicit
transient/permanent errors, implicit declared patches, and lost
acknowledgments behave exactly as Steadyhand defines them, and the child
manifest records the schedule and its hash. These faults are deliberate
condition outcomes (``PASS`` or ``AGENT_FAIL``), never infrastructure.

**Raw-model faults (new, Plumbline-owned).** ``ModelFaultSchedule`` declares,
per model call index of one episode, ``timeout``, ``rate_limit``,
``partial_response``, or ``schema_drift`` with bounded parameters. No
Steadyhand ``FaultMode`` is added and Steadyhand's tool injector is never asked
to do this:

- ``timeout`` and ``rate_limit`` are typed synthetic condition errors: the
  episode's ``ConditionClient`` returns a fatal model turn coded
  ``condition_model_timeout``/``condition_model_rate_limit`` without calling the
  server. Those codes are not in Waypoint's or Plumbline's infrastructure sets,
  so a synthetic fault is never retried or labeled ``INFRA_ERROR``, and a real
  transport failure (``backend_timeout``, ``backend_connection_error``, ...)
  keeps its own code and its infrastructure handling.
- ``partial_response`` and ``schema_drift`` are applied by ``ConditionBackend``,
  which wraps the raw llama.cpp client of one episode's ``ToolsmithService``
  before Toolsmith parsing: the upstream response is generated in full, then
  truncated at a declared character fraction (``keep_fraction``) or rewritten
  by a declared key rename inside native tool-call blocks. Toolsmith's real
  parser and repair see the conditioned text. The trace records the actual and
  delivered content hashes, character counts, upstream token counts (the real
  generated cost), and the exact operation; it never claims the server
  truncated anything. Only the first upstream response of a scheduled call is
  conditioned; a Toolsmith repair attempt sees the real response.
- A client without that raw seam (for example a scripted turn client) cannot
  apply ``partial_response``/``schema_drift``: that is
  ``HARNESS_FAIL:condition_setup``, never an agent parse failure.

Replay serves the recorded conditioned turns and re-derives every delivered
response from the recorded actual content; it never regenerates or re-truncates
a live answer.
"""

from __future__ import annotations

import json
import random
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from steadyhand.faults import FaultConfigError, FaultMode, FaultSchedule, FaultSpec, RandomOverlay, build_schedule
from toolsmith.evaluation.models import canonical_hash

FAULTS_VERSION = 1
MODEL_FAULT_KINDS = ("timeout", "rate_limit", "partial_response", "schema_drift")
TURN_LEVEL_KINDS = ("timeout", "rate_limit")
RAW_LEVEL_KINDS = ("partial_response", "schema_drift")
SYNTHETIC_CODES = {"timeout": "condition_model_timeout", "rate_limit": "condition_model_rate_limit"}
MAX_MODEL_CALL_INDEX = 63
MAX_TOOL_CALL_INDEX = 15
MAX_ACTUAL_CHARS = 16_384
TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


class FaultProfileError(ValueError):
    """A fault profile or rate that cannot produce the faults it declares (refused before any run)."""


class ConditionSetupError(RuntimeError):
    """The episode's model client cannot apply the resolved raw-model schedule (``HARNESS_FAIL:condition_setup``)."""


# Tool faults (existing Steadyhand schedule)


def _rate(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= float(value) <= 1.0:
        raise FaultProfileError(f"{name} must be a probability in [0, 1]")
    return float(value)


def tool_schedule(profile: Mapping[str, Any] | None, *, seed: int, lam: float, tools: Sequence[str],
                  reference_tools: Sequence[str] = ()) -> dict[str, Any] | None:
    """The resolved tool schedule for one episode: ``{"seed", "pins", "overlay", "schedule_sha256"}`` or ``None``.

    ``profile`` has optional ``pins`` (exact Steadyhand pins), ``pin_rule`` (``first_reference_call`` with a mode), and
    ``overlay`` (``modes``, ``max_call_index``, optional ``tools`` = ``all``/``writes``-filtered names supplied by the
    caller); the overlay rate is ``lam``."""
    if profile is None:
        return None
    try:
        return _tool_schedule(profile, seed=seed, lam=lam, tools=tools, reference_tools=reference_tools)
    except FaultConfigError as exc:  # Steadyhand's own refusal of a pin or overlay
        raise FaultProfileError(str(exc)) from None


def _tool_schedule(profile: Mapping[str, Any], *, seed: int, lam: float, tools: Sequence[str],
                   reference_tools: Sequence[str]) -> dict[str, Any]:
    lam = _rate(lam, "lambda")
    pins: list[FaultSpec] = []
    for item in profile.get("pins") or ():
        pins.append(FaultSpec.from_dict({**dict(item), "source": "pin"}))
    rule = profile.get("pin_rule")
    if rule is not None:
        if rule.get("rule") != "first_reference_call" or not reference_tools:
            raise FaultProfileError("pin_rule supports first_reference_call on a task with a reference call")
        pins.append(FaultSpec(tool=reference_tools[0], call_index=int(rule.get("call_index", 0)),
                              mode=FaultMode(rule["mode"]), source="pin"))
    overlay = None
    spec = profile.get("overlay")
    if spec is not None:
        max_index = int(spec.get("max_call_index", 3))
        if not 0 <= max_index <= MAX_TOOL_CALL_INDEX:
            raise FaultProfileError(f"overlay max_call_index must be in [0, {MAX_TOOL_CALL_INDEX}]")
        overlay = RandomOverlay(tools=tuple(sorted(tools)), max_call_index=max_index, rate=lam,
                                modes=tuple(FaultMode(mode) for mode in spec.get("modes", ("explicit_transient",))))
    elif lam:
        raise FaultProfileError("a non-zero lambda needs an overlay in the tool profile")
    if not pins and overlay is None:
        raise FaultProfileError("a tool profile declares pins, a pin rule, or an overlay")
    schedule = build_schedule(seed, pins, overlay=overlay)
    return {"seed": seed, "pins": [pin.as_dict() for pin in schedule.pins],
            "overlay": None if overlay is None else {"tools": list(overlay.tools), "max_call_index": overlay.max_call_index,
                                                     "rate": overlay.rate, "modes": [m.value for m in overlay.modes]},
            "schedule_sha256": schedule.sha256}


def verify_tool_schedule(resolved: Mapping[str, Any]) -> FaultSchedule:
    """Re-derive a resolved tool schedule from its seed, explicit pins, and overlay; raises on any difference."""
    pins = [FaultSpec.from_dict(item) for item in resolved["pins"] if item.get("source", "pin") == "pin"]
    overlay = None
    if resolved.get("overlay") is not None:
        spec = resolved["overlay"]
        overlay = RandomOverlay(tools=tuple(spec["tools"]), max_call_index=spec["max_call_index"], rate=spec["rate"],
                                modes=tuple(FaultMode(mode) for mode in spec["modes"]))
    schedule = build_schedule(resolved["seed"], pins, overlay=overlay)
    if [pin.as_dict() for pin in schedule.pins] != list(resolved["pins"]) or schedule.sha256 != resolved["schedule_sha256"]:
        raise FaultProfileError("the recorded tool schedule does not re-derive from its seed, pins, and overlay")
    return schedule


# Raw-model faults (Plumbline-owned)


@dataclass(frozen=True)
class ModelFaultPin:
    call_index: int
    kind: str
    params: Mapping[str, Any] = field(default_factory=dict)
    source: str = "pin"

    def __post_init__(self) -> None:
        if self.kind not in MODEL_FAULT_KINDS:
            raise FaultProfileError(f"a model fault kind is one of {MODEL_FAULT_KINDS}")
        if isinstance(self.call_index, bool) or not isinstance(self.call_index, int) \
                or not 0 <= self.call_index <= MAX_MODEL_CALL_INDEX:
            raise FaultProfileError(f"a model fault call_index is in [0, {MAX_MODEL_CALL_INDEX}]")
        if self.source not in ("pin", "overlay"):
            raise FaultProfileError("a model fault source is pin or overlay")
        object.__setattr__(self, "params", dict(self.params))
        if self.kind == "partial_response":
            keep = self.params.get("keep_fraction")
            if isinstance(keep, bool) or not isinstance(keep, (int, float)) or not 0.0 < float(keep) < 1.0:
                raise FaultProfileError("partial_response keeps a fraction in (0, 1) of the response")
        if self.kind == "schema_drift":
            renames = self.params.get("rename_keys")
            if not isinstance(renames, Mapping) or not renames or not all(
                    isinstance(k, str) and isinstance(v, str) and k and v and k != v for k, v in renames.items()):
                raise FaultProfileError("schema_drift declares a non-empty rename_keys mapping")

    def as_dict(self) -> dict[str, Any]:
        return {"call_index": self.call_index, "kind": self.kind, "params": dict(self.params), "source": self.source}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelFaultPin:
        return cls(int(value["call_index"]), value["kind"], dict(value.get("params") or {}), value.get("source", "pin"))


@dataclass(frozen=True)
class ModelFaultSchedule:
    """Every raw-model fault of one episode, at most one per model call index; hashed into the resolved condition."""

    seed: int
    pins: tuple[ModelFaultPin, ...]

    def __post_init__(self) -> None:
        indexes = [pin.call_index for pin in self.pins]
        if len(set(indexes)) != len(indexes):
            raise FaultProfileError("two model faults share a call index")

    def lookup(self, call_index: int) -> ModelFaultPin | None:
        return next((pin for pin in self.pins if pin.call_index == call_index), None)

    @property
    def needs_raw(self) -> bool:
        return any(pin.kind in RAW_LEVEL_KINDS for pin in self.pins)

    def as_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "pins": [pin.as_dict() for pin in self.pins]}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelFaultSchedule:
        return cls(int(value["seed"]), tuple(ModelFaultPin.from_dict(item) for item in value["pins"]))


def _kind_params(profile: Mapping[str, Any], kind: str) -> dict[str, Any]:
    return dict(profile.get(kind) or {}) if kind in RAW_LEVEL_KINDS else {}


def model_schedule(profile: Mapping[str, Any] | None, *, seed: int, lam: float) -> dict[str, Any] | None:
    """The resolved raw-model schedule for one episode (``{"seed", "pins", "overlay", "schedule_sha256"}``) or ``None``.

    Overlay draws use ``random.Random(seed)``: for every call index, the draw, then the kind, are drawn whether or not
    the slot faults, so one slot's outcome never shifts the sequence for later slots (as in Steadyhand)."""
    if profile is None:
        return None
    lam = _rate(lam, "lambda")
    pins: list[ModelFaultPin] = [ModelFaultPin(int(item["call_index"]), item["kind"],
                                               {**_kind_params(profile, item["kind"]), **dict(item.get("params") or {})})
                                 for item in profile.get("pins") or ()]
    overlay = profile.get("overlay")
    if overlay is not None:
        kinds = tuple(overlay.get("kinds") or MODEL_FAULT_KINDS)
        if not kinds or any(kind not in MODEL_FAULT_KINDS for kind in kinds):
            raise FaultProfileError(f"overlay kinds are among {MODEL_FAULT_KINDS}")
        max_index = int(overlay.get("max_call_index", 7))
        if not 0 <= max_index <= MAX_MODEL_CALL_INDEX:
            raise FaultProfileError(f"overlay max_call_index must be in [0, {MAX_MODEL_CALL_INDEX}]")
        taken = {pin.call_index for pin in pins}
        generator = random.Random(seed)
        for call_index in range(max_index + 1):
            draw = generator.random()
            kind = generator.choice(kinds)
            if call_index in taken or draw >= lam:
                continue
            pins.append(ModelFaultPin(call_index, kind, _kind_params(profile, kind), "overlay"))
    elif lam:
        raise FaultProfileError("a non-zero lambda needs an overlay in the model profile")
    if not pins and overlay is None:
        raise FaultProfileError("a model profile declares pins or an overlay")
    schedule = ModelFaultSchedule(seed, tuple(sorted(pins, key=lambda pin: pin.call_index)))
    return {**schedule.as_dict(), "overlay": dict(overlay) if overlay is not None else None,
            "schedule_sha256": schedule.sha256}


def verify_model_schedule(resolved: Mapping[str, Any], profile: Mapping[str, Any] | None, lam: float) -> ModelFaultSchedule:
    again = model_schedule(profile, seed=int(resolved["seed"]), lam=lam)
    if again != dict(resolved):
        raise FaultProfileError("the recorded model schedule does not re-derive from its seed and profile")
    return ModelFaultSchedule.from_dict(resolved)


# Raw content operations (pure; replay re-derives them)


def truncate(content: str, keep_fraction: float) -> str:
    """Keep the first ``floor(len * keep_fraction)`` characters (at least one when the content is non-empty)."""
    if not content:
        return content
    return content[:max(1, int(len(content) * float(keep_fraction)))]


def drift(content: str, rename_keys: Mapping[str, str]) -> tuple[str, bool]:
    """Rename top-level keys of every JSON object inside native ``<tool_call>`` blocks (Qwen3 protocol). Returns the
    content and whether any block changed; text without a parsable tool-call block is returned unchanged."""
    changed = False

    def rewrite(match: re.Match[str]) -> str:
        nonlocal changed
        try:
            value = json.loads(match.group(1))
        except ValueError:
            return match.group(0)
        if not isinstance(value, dict):
            return match.group(0)
        renamed = {rename_keys.get(key, key): item for key, item in value.items()}
        if list(renamed) == list(value):
            return match.group(0)
        changed = True
        return f"<tool_call>{json.dumps(renamed, ensure_ascii=False)}</tool_call>"

    return TOOL_CALL_BLOCK.sub(rewrite, content), changed


def condition_content(content: str, pin: ModelFaultPin) -> tuple[str, dict[str, Any]]:
    """The delivered content for one raw-level fault, and the exact operation applied."""
    if pin.kind == "partial_response":
        delivered = truncate(content, pin.params["keep_fraction"])
        return delivered, {"operation": "truncate", "keep_fraction": pin.params["keep_fraction"],
                           "applied": delivered != content}
    if pin.kind == "schema_drift":
        delivered, changed = drift(content, pin.params["rename_keys"])
        return delivered, {"operation": "rename_tool_call_keys", "rename_keys": dict(pin.params["rename_keys"]),
                           "applied": changed, "reason": None if changed else "no_tool_call_block"}
    raise FaultProfileError(f"{pin.kind} is not a raw-level fault")


def _usage(response: Mapping[str, Any]) -> dict[str, Any]:
    timings = response.get("timings") or {}
    return {"prompt_tokens": response.get("tokens_evaluated", timings.get("prompt_n")),
            "completion_tokens": response.get("tokens_predicted", timings.get("predicted_n"))}


class ConditionBackend:
    """Wraps one episode's raw llama.cpp client (``ToolsmithService.client``) before Toolsmith parsing.

    ``arm(pin)`` conditions the next upstream response; every upstream call is logged with actual and delivered content
    hashes so the episode's trace can record them. Thread-safe for the episode's own calls only (never shared)."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self._armed: ModelFaultPin | None = None
        self._log: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def arm(self, pin: ModelFaultPin | None) -> None:
        with self._lock:
            self._armed = pin

    def take(self) -> list[dict[str, Any]]:
        with self._lock:
            log, self._log, self._armed = self._log, [], None
        return log

    def _condition(self, response: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            pin, self._armed = self._armed, None
        content = response.get("content")
        actual = content if isinstance(content, str) else ""
        entry: dict[str, Any] = {"upstream_call": len(self._log), "actual_sha256": canonical_hash(actual),
                                 "actual_chars": len(actual), "usage": _usage(response), "fault": None}
        if pin is not None and isinstance(content, str):
            delivered, operation = condition_content(actual, pin)
            response = {**response, "content": delivered}
            entry.update({"fault": pin.as_dict(), "operation": operation, "actual_content": actual[:MAX_ACTUAL_CHARS],
                          "actual_truncated_in_trace": len(actual) > MAX_ACTUAL_CHARS})
        final = response.get("content") if isinstance(response.get("content"), str) else ""
        entry.update({"delivered_sha256": canonical_hash(final), "delivered_chars": len(final)})
        with self._lock:
            self._log.append(entry)
        return response

    def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
        return self._condition(dict(self.inner.complete(prompt, **settings)))

    def stream_complete(self, prompt: str, **settings: Any) -> Iterator[dict[str, Any]]:
        """Collect the upstream stream, condition the assembled text, and re-yield it as one content event."""
        parts: list[str] = []
        terminal: dict[str, Any] = {}
        for event in self.inner.stream_complete(prompt, **settings):
            if isinstance(event.get("content"), str):
                parts.append(event["content"])
            if event.get("stop") is True:
                terminal = dict(event)
        response = self._condition({**terminal, "content": "".join(parts)})
        yield {"content": response["content"], "stop": False}
        yield {**terminal, "content": "", "stop": True}


def raw_seam(client: Any) -> Any:
    """The object holding the raw llama.cpp client of a model client (``SteadyhandClient.service``), or ``None``."""
    service = getattr(client, "service", None)
    return service if service is not None and hasattr(service, "client") else None


def attach_backend(client: Any) -> ConditionBackend:
    """Insert a ``ConditionBackend`` under a fresh per-episode client's Toolsmith service (``ConditionSetupError``
    when the client has no raw seam)."""
    service = raw_seam(client)
    if service is None:
        raise ConditionSetupError("the episode's model client has no raw llama.cpp seam for raw-model faults")
    backend = service.client if isinstance(service.client, ConditionBackend) else ConditionBackend(service.client)
    service.client = backend
    return backend


__all__ = [
    "ConditionBackend",
    "ConditionSetupError",
    "FAULTS_VERSION",
    "FaultProfileError",
    "MODEL_FAULT_KINDS",
    "ModelFaultPin",
    "ModelFaultSchedule",
    "RAW_LEVEL_KINDS",
    "SYNTHETIC_CODES",
    "TURN_LEVEL_KINDS",
    "attach_backend",
    "condition_content",
    "drift",
    "model_schedule",
    "raw_seam",
    "tool_schedule",
    "truncate",
    "verify_model_schedule",
    "verify_tool_schedule",
]
