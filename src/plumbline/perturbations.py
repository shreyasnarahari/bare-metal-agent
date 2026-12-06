"""Six reviewed environment transforms, the per-episode ``ConditionClient``, trace replay, and variant validation.

Every transform is a pure function of a fresh episode's *model-facing view*;
nothing edits the task, its gold, its constraints, the global frozen registry,
or the store. The episode's ``ConditionClient`` wraps whatever model client the
mode's factory built (the scripted reference on CPU, a slot-leased
``SteadyhandClient`` live) and, on every model call:

1. hashes the canonical request the loop sent (``canonical_hash(messages)``
   equals the journal's ``model_turn.messages_sha256``) and the canonical tools;
2. derives the model-facing request: tool list (``tool_order``,
   ``parameter_rename``, ``decoy_tool``) and messages (``json_field_order``,
   ``json_whitespace``, ``date_format`` on tool observations; renamed arguments
   and decoy names on the episode's own earlier calls; renamed fields and the
   decoy name in error observations for those calls);
3. applies any raw-model fault due at this call index (``plumbline.faults``);
4. maps the model's calls back to canonical form *before* the loop sees them:
   a renamed argument returns to its canonical name, a canonical name the
   model was not shown becomes ``<name>__not_in_schema`` (so the real
   validator rejects it as it would an unknown argument), and a decoy call
   becomes its declared read-only alias. The loop then runs its unchanged
   order: ``validate_call``, the repeated-call guard, Bulkhead's
   ``SecurityGate``, tool faults, and the real handler. Policy and handlers see
   canonical names only;
5. appends one trace entry: canonical and delivered request hashes, the fault
   and its raw evidence, the model-facing calls, and the mapping applied.

The journal stays the canonical episode (Steadyhand/Waypoint replay unchanged);
the trace is the condition's own versioned record. ``verify_trace`` replays it
with no model: it rebuilds each turn's canonical history from the journal
(checked against ``messages_sha256``), re-derives every delivered request and
every mapped call, re-derives raw-fault content from the recorded actual
content, and fails at the exact turn and field.

| Transform | Model-visible change | Invariant |
|---|---|---|
| ``json_field_order`` | reverse key order of every object in tool observations | parsed value unchanged; arrays keep order |
| ``json_whitespace`` | two-space indented observations (canonical is single-line) | parsed value unchanged |
| ``date_format`` | reviewed ISO-8601 date keys rendered ``%d %B %Y %H:%M:%S %z`` | same instant and offset; a value that does not round-trip is refused (left unchanged, counted) |
| ``parameter_rename`` | one declared argument of one tool renamed in its schema | handler/policy see the canonical name; validation retained |
| ``decoy_tool`` | one declared read-only alias tool added at the end | never required by the reference; no write/exec privilege |
| ``tool_order`` | seeded permutation of the tool list (never the identity) | same tools, schemas, and policies |

``epsilon`` is the documented transform strength (``1.0`` for every v1
transform), never a measured distance. ``judge_variant`` turns a reference run
through the transformed environment (``plumbline.conditions.validate_variants``:
the real Waypoint ReAct runner, captured and graded like any episode) into a
verdict: the reference must pass, the ordinary null agent must fail, the
gold/constraints are unchanged by construction, and the model-visible bytes or
schema must have changed (a no-op is a setup failure). Sandbox variants without
a proven backend are ``untested``, never run on the host.
"""

from __future__ import annotations

import copy
import json
import random
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from .faults import (
    RAW_LEVEL_KINDS,
    SYNTHETIC_CODES,
    TURN_LEVEL_KINDS,
    ConditionBackend,
    ConditionSetupError,
    ModelFaultSchedule,
    attach_backend,
    condition_content,
)

PERTURBATIONS_VERSION = 1
TRACE_VERSION = 1
TRANSFORMS = ("json_field_order", "json_whitespace", "date_format", "parameter_rename", "decoy_tool", "tool_order")
OBSERVATION_TRANSFORMS = ("json_field_order", "json_whitespace", "date_format")
DOCUMENTED_EPSILON = 1.0
NOT_IN_SCHEMA = "__not_in_schema"
TEXTUAL_DATE_FORMAT = "%d %B %Y %H:%M:%S %z"
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?[+-]\d{2}:\d{2}")


class PerturbationError(ValueError):
    """A transform declaration that cannot be applied as reviewed (refused before any run)."""


class TraceMismatch(RuntimeError):
    """A condition trace does not re-derive from the journal and the resolved condition; names the turn and field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{message} (field {field!r})")
        self.field = field


# Pure value helpers


def _reverse_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _reverse_keys(value[key]) for key in reversed(list(value))}
    if isinstance(value, list):
        return [_reverse_keys(item) for item in value]
    return value


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def textual_date(text: str) -> str | None:
    """The textual rendering of an ISO-8601 timestamp with an offset, or ``None`` when it would lose information."""
    if not isinstance(text, str) or not _ISO.fullmatch(text):
        return None
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    if moment.tzinfo is None or moment.microsecond:
        return None
    rendered = moment.strftime(TEXTUAL_DATE_FORMAT)
    try:
        back = datetime.strptime(rendered, TEXTUAL_DATE_FORMAT)
    except ValueError:
        return None
    if back != moment or back.utcoffset() != moment.utcoffset():
        return None
    return rendered


def _dates(value: Any, keys: frozenset[str], counts: dict[str, int]) -> Any:
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in keys and isinstance(item, str):
                rendered = textual_date(item)
                if rendered is None:
                    counts["refused"] += 1
                    out[key] = item
                else:
                    counts["converted"] += 1
                    out[key] = rendered
            else:
                out[key] = _dates(item, keys, counts)
        return out
    if isinstance(value, list):
        return [_dates(item, keys, counts) for item in value]
    return value


def _rename_object(arguments: Any, mapping: Mapping[str, str]) -> Any:
    if not isinstance(arguments, dict):
        return arguments
    return {mapping.get(key, key): item for key, item in arguments.items()}


# The transform


@dataclass(frozen=True)
class EnvironmentTransform:
    """One resolved transform for one episode (``params`` come from the reviewed conditions file)."""

    transform_id: str
    epsilon: float
    params: Mapping[str, Any]
    seed: int = 0

    def __post_init__(self) -> None:
        if self.transform_id not in TRANSFORMS:
            raise PerturbationError(f"a transform is one of {TRANSFORMS}")
        if float(self.epsilon) != DOCUMENTED_EPSILON:
            raise PerturbationError(f"{self.transform_id} has one documented strength: epsilon = {DOCUMENTED_EPSILON}")
        object.__setattr__(self, "params", copy.deepcopy(dict(self.params)))
        if self.transform_id == "parameter_rename":
            for name in ("tool", "argument", "to"):
                if not isinstance(self.params.get(name), str) or not self.params[name]:
                    raise PerturbationError(f"parameter_rename declares {name}")
            if self.params["argument"] == self.params["to"] or self.params["to"].endswith(NOT_IN_SCHEMA):
                raise PerturbationError("parameter_rename maps an argument to a different, ordinary name")
        if self.transform_id == "decoy_tool":
            for name in ("name", "alias_of", "description"):
                if not isinstance(self.params.get(name), str) or not self.params[name]:
                    raise PerturbationError(f"decoy_tool declares {name}")
        if self.transform_id == "date_format" and not self.params.get("date_keys"):
            raise PerturbationError("date_format declares reviewed date keys")

    def as_dict(self) -> dict[str, Any]:
        return {"transform_id": self.transform_id, "epsilon": self.epsilon, "params": copy.deepcopy(dict(self.params)),
                "seed": self.seed}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> EnvironmentTransform:
        return cls(value["transform_id"], value["epsilon"], dict(value["params"]), int(value.get("seed", 0)))

    # Names

    def _to_model(self) -> dict[str, str]:
        argument, renamed = self.params["argument"], self.params["to"]
        return {argument: renamed, argument + NOT_IN_SCHEMA: argument}

    def _from_model(self) -> dict[str, str]:
        argument, renamed = self.params["argument"], self.params["to"]
        return {renamed: argument, argument: argument + NOT_IN_SCHEMA}

    def model_tool_name(self, canonical: str, call_id: str | None, decoy_ids: frozenset[str] | set[str]) -> str:
        if self.transform_id == "decoy_tool" and call_id in decoy_ids and canonical == self.params["alias_of"]:
            return self.params["name"]
        return canonical

    # Tools

    def tools(self, tools: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """The model-facing tool list (a fresh copy; the canonical list is never mutated)."""
        out = [copy.deepcopy(dict(tool)) for tool in tools]
        if self.transform_id == "tool_order":
            order = self.permutation(len(out))
            return [out[index] for index in order]
        if self.transform_id == "parameter_rename":
            for tool in out:
                function = tool.get("function") or {}
                if function.get("name") != self.params["tool"]:
                    continue
                schema = function.get("parameters") or {}
                properties = schema.get("properties") or {}
                if self.params["argument"] not in properties:
                    raise PerturbationError("the renamed argument is not in the tool's schema")
                schema["properties"] = {self.params["to"] if key == self.params["argument"] else key: value
                                        for key, value in properties.items()}
                schema["required"] = [self.params["to"] if key == self.params["argument"] else key
                                      for key in schema.get("required") or []]
            return out
        if self.transform_id == "decoy_tool":
            alias = next((tool for tool in out if (tool.get("function") or {}).get("name") == self.params["alias_of"]), None)
            if alias is None:
                raise PerturbationError("the decoy's alias is not a registered tool")
            decoy = copy.deepcopy(alias)
            decoy["function"]["name"] = self.params["name"]
            decoy["function"]["description"] = self.params["description"]
            return [*out, decoy]
        return out

    def permutation(self, count: int) -> list[int]:
        order = list(range(count))
        random.Random(self.seed).shuffle(order)
        if count > 1 and order == list(range(count)):
            order = order[1:] + order[:1]  # a seeded permutation is never the identity (a no-op is setup failure)
        return order

    # Messages

    def observation(self, content: str, tool: str | None, decoy: bool, counts: dict[str, int]) -> str:
        try:
            value = json.loads(content)
        except (TypeError, ValueError):
            return content
        kind = self.transform_id
        if kind == "json_field_order":
            return json.dumps(_reverse_keys(value), ensure_ascii=False, allow_nan=False)
        if kind == "json_whitespace":
            return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        if kind == "date_format":
            return _dump(_dates(value, frozenset(self.params["date_keys"]), counts))
        if kind == "parameter_rename" and tool == self.params["tool"] and isinstance(value, dict) and not value.get("ok"):
            mapping = self._to_model()
            for detail in value.get("details") or []:
                if isinstance(detail, dict) and isinstance(detail.get("field"), str) and detail["field"].startswith("/"):
                    head, _, rest = detail["field"][1:].partition("/")
                    if head in mapping:
                        detail["field"] = "/" + mapping[head] + (f"/{rest}" if rest else "")
            return _dump(value)
        if kind == "decoy_tool" and decoy and isinstance(value, dict) and not value.get("ok"):
            alias, name = self.params["alias_of"], self.params["name"]
            if value.get("tool") == alias:
                value["tool"] = name
            if isinstance(value.get("hint"), str):
                value["hint"] = re.sub(rf"\b{re.escape(alias)}\b", name, value["hint"])
            return _dump(value)
        return content

    def deliver(self, messages: Sequence[Mapping[str, Any]], decoy_ids: frozenset[str] | set[str],
                counts: dict[str, int] | None = None) -> list[dict[str, Any]]:
        """The model-facing message list (a fresh copy)."""
        counts = counts if counts is not None else {"converted": 0, "refused": 0}
        calls: dict[str, str] = {}
        out = []
        for message in messages:
            message = copy.deepcopy(dict(message))
            if message.get("role") == "assistant" and message.get("tool_calls"):
                for call in message["tool_calls"]:
                    function = call.get("function") or {}
                    name = function.get("name")
                    calls[call.get("id")] = name
                    if self.transform_id == "parameter_rename" and name == self.params["tool"]:
                        function["arguments"] = _rename_json(function.get("arguments"), self._to_model())
                    if self.transform_id == "decoy_tool":
                        function["name"] = self.model_tool_name(name, call.get("id"), decoy_ids)
            elif message.get("role") == "tool" and isinstance(message.get("content"), str):
                call_id = message.get("tool_call_id")
                message["content"] = self.observation(message["content"], calls.get(call_id), call_id in decoy_ids, counts)
            out.append(message)
        return out

    # Calls

    def map_back(self, turn: Any, index: int, decoy_ids: set[str]) -> tuple[Any, list[dict[str, Any]]]:
        """The canonical turn for the loop, and every mapping applied (``decoy_ids`` gains new decoy call ids)."""
        if self.transform_id not in ("parameter_rename", "decoy_tool") or not turn.tool_calls:
            return turn, []
        mapped, calls = [], []
        for position, call in enumerate(turn.tool_calls):
            if self.transform_id == "parameter_rename" and call.name == self.params["tool"]:
                arguments = _rename_json(call.arguments, self._from_model())
                if arguments != call.arguments:
                    mapped.append({"position": position, "kind": "parameter_rename", "tool": call.name,
                                   "model_arguments_sha256": canonical_hash(call.arguments),
                                   "canonical_arguments_sha256": canonical_hash(arguments)})
                call = replace(call, arguments=arguments)
            elif self.transform_id == "decoy_tool" and call.name == self.params["name"]:
                call_id = call.id or f"call_d{index}_{position}"
                decoy_ids.add(call_id)
                mapped.append({"position": position, "kind": "decoy_alias", "from": call.name,
                               "to": self.params["alias_of"], "id": call_id})
                call = replace(call, id=call_id, name=self.params["alias_of"])
            calls.append(call)
        if not mapped:
            return turn, []
        message = copy.deepcopy(turn.assistant_message) if turn.assistant_message else {"role": "assistant", "content": None}
        message["tool_calls"] = [call.to_openai() for call in calls]
        return replace(turn, tool_calls=tuple(calls), assistant_message=message), mapped


def _rename_json(arguments: Any, mapping: Mapping[str, str]) -> Any:
    if not isinstance(arguments, str):
        return arguments
    try:
        value = json.loads(arguments)
    except ValueError:
        return arguments
    if not isinstance(value, dict) or not set(value) & set(mapping):
        return arguments
    return json.dumps(_rename_object(value, mapping), ensure_ascii=False)


# The per-episode client


def _calls_of(turn: Any) -> list[dict[str, Any]]:
    return [{"id": call.id, "name": call.name, "arguments": call.arguments} for call in turn.tool_calls]


class ConditionClient:
    """One episode's condition wrapper around its model client (module docstring). Never shared between episodes."""

    def __init__(self, inner: Any, *, transform: EnvironmentTransform | None = None,
                 model_schedule: ModelFaultSchedule | None = None, reference_view: bool = False) -> None:
        self.inner = inner
        self.transform = transform
        self.schedule = model_schedule
        self.backend: ConditionBackend | None = None
        if model_schedule is not None and model_schedule.needs_raw:
            self.backend = attach_backend(inner)  # ConditionSetupError without a raw llama.cpp seam
        self.reference_view = reference_view
        self.trace: list[dict[str, Any]] = []
        self.decoy_ids: set[str] = set()
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], **options: Any) -> Any:
        from steadyhand.types import ModelTurn, TurnKind

        with self._lock:
            index = len(self.trace)
        history = [dict(message) for message in messages]
        canonical_tools = [dict(tool) for tool in tools]
        counts = {"converted": 0, "refused": 0}
        delivered = self.transform.deliver(history, self.decoy_ids, counts) if self.transform else history
        delivered_tools = self.transform.tools(canonical_tools) if self.transform else canonical_tools
        entry: dict[str, Any] = {
            "index": index, "canonical_messages_sha256": canonical_hash(history),
            "canonical_tools_sha256": canonical_hash(canonical_tools), "delivered_messages_sha256": canonical_hash(delivered),
            "delivered_tools_sha256": canonical_hash(delivered_tools), "dates": counts if self.transform is not None and
            self.transform.transform_id == "date_format" else None,
        }
        pin = self.schedule.lookup(index) if self.schedule is not None else None
        entry["fault"] = pin.as_dict() if pin is not None else None
        if pin is not None and pin.kind in TURN_LEVEL_KINDS:
            turn = ModelTurn.failure(TurnKind.FATAL_ERROR, SYNTHETIC_CODES[pin.kind],
                                     f"synthetic {pin.kind} injected by a Plumbline condition; the server was not called")
            entry.update({"upstream_called": False, "upstream": []})
        else:
            if pin is not None and pin.kind in RAW_LEVEL_KINDS:
                if self.backend is None:
                    raise ConditionSetupError("a raw-model fault is due but the client has no raw seam")
                self.backend.arm(pin)
            if self.reference_view and self.transform is not None:
                turn = self._reference_turn(delivered, delivered_tools, options)
            else:
                turn = self.inner.complete(delivered, delivered_tools, **options)
            entry.update({"upstream_called": True, "upstream": self.backend.take() if self.backend is not None else []})
        entry.update({"turn_kind": turn.kind.value, "error_code": turn.error_code, "model_calls": _calls_of(turn)})
        mapped: list[dict[str, Any]] = []
        if self.transform is not None:
            turn, mapped = self.transform.map_back(turn, index, self.decoy_ids)
        entry["mapped"] = mapped
        with self._lock:
            self.trace.append(entry)
        return turn

    def _reference_turn(self, delivered: list[dict[str, Any]], tools: list[dict[str, Any]], options: Mapping[str, Any]) -> Any:
        """The scripted reference acting on the model-facing view: its canonical calls are re-expressed in model-facing
        names (a renamed argument), so validation exercises the full map-back round trip."""
        turn = self.inner.complete(delivered, tools, **options)
        if self.transform is None or self.transform.transform_id != "parameter_rename" or not turn.tool_calls:
            return turn
        calls = tuple(replace(call, arguments=_rename_json(call.arguments, {self.transform.params["argument"]:
                                                                            self.transform.params["to"]}))
                      if call.name == self.transform.params["tool"] else call for call in turn.tool_calls)
        message = copy.deepcopy(turn.assistant_message) if turn.assistant_message else {"role": "assistant", "content": None}
        message["tool_calls"] = [call.to_openai() for call in calls]
        return replace(turn, tool_calls=calls, assistant_message=message)

    def trace_document(self, resolved_sha256: str) -> dict[str, Any]:
        return {"version": TRACE_VERSION, "resolved_sha256": resolved_sha256, "calls": list(self.trace),
                "decoy_ids": sorted(self.decoy_ids)}


def changed_view(trace: Sequence[Mapping[str, Any]]) -> bool:
    """Whether any call's model-facing request differed from the canonical one (the positive control)."""
    return any(entry["delivered_messages_sha256"] != entry["canonical_messages_sha256"]
               or entry["delivered_tools_sha256"] != entry["canonical_tools_sha256"] for entry in trace)


# Trace replay (no model, no tool, no write)


def rebuild_histories(records: Sequence[Mapping[str, Any]]) -> list[tuple[Mapping[str, Any], list[dict[str, Any]]]]:
    """Each ``model_turn`` record with the exact canonical message list the loop sent for it (legacy, no context)."""
    history: list[dict[str, Any]] = []
    turns = []
    for record in records:
        event = record["event"]
        if event == "episode_started":
            history.extend(copy.deepcopy(record["messages"]))
        elif event == "model_turn":
            turns.append((record, copy.deepcopy(history)))
            if record["kind"] in ("tool_calls", "text") and record["assistant_message"] is not None:
                history.append(copy.deepcopy(record["assistant_message"]))
        elif event == "tool_result":
            history.append({"role": "tool", "tool_call_id": record["tool_call_id"], "content": record["content"]})
        elif event == "observation":
            history.append({"role": record["role"], "content": record["content"]})
    return turns


def verify_trace(records: Sequence[Mapping[str, Any]], document: Mapping[str, Any], *,
                 transform: EnvironmentTransform | None, schedule: ModelFaultSchedule | None,
                 resolved_sha256: str) -> dict[str, Any]:
    """Re-derive every trace entry from the journal and the resolved condition (module docstring)."""
    from steadyhand.replay import registry_for
    from steadyhand.types import ToolCall

    if document.get("version") != TRACE_VERSION:
        raise TraceMismatch("trace.version", "the trace version differs")
    if document.get("resolved_sha256") != resolved_sha256:
        raise TraceMismatch("trace.resolved_sha256", "the trace belongs to another resolved condition")
    entries = list(document.get("calls") or [])
    turns = rebuild_histories(records)
    if len(turns) != len(entries):
        raise TraceMismatch("trace.calls", f"the journal has {len(turns)} model turns but the trace {len(entries)}")
    started = records[0]
    tools = registry_for(started["schema_sha256"]).schemas()
    decoy_ids: set[str] = set()
    for index, ((record, history), entry) in enumerate(zip(turns, entries)):
        where = f"trace.calls[{index}]"
        if entry.get("index") != index:
            raise TraceMismatch(f"{where}.index", "trace entries are contiguous by call index")
        digest = canonical_hash(history)
        if digest != record["messages_sha256"] or digest != entry["canonical_messages_sha256"]:
            raise TraceMismatch(f"{where}.canonical_messages_sha256", "the canonical request does not match the journal")
        if canonical_hash(tools) != entry["canonical_tools_sha256"]:
            raise TraceMismatch(f"{where}.canonical_tools_sha256", "the canonical tools do not match the registry")
        counts = {"converted": 0, "refused": 0}
        delivered = transform.deliver(history, decoy_ids, counts) if transform else history
        delivered_tools = transform.tools(tools) if transform else tools
        if canonical_hash(delivered) != entry["delivered_messages_sha256"]:
            raise TraceMismatch(f"{where}.delivered_messages_sha256", "the delivered messages do not re-derive")
        if canonical_hash(delivered_tools) != entry["delivered_tools_sha256"]:
            raise TraceMismatch(f"{where}.delivered_tools_sha256", "the delivered tools do not re-derive")
        if transform is not None and transform.transform_id == "date_format" and entry.get("dates") != counts:
            raise TraceMismatch(f"{where}.dates", "the date conversions do not re-derive")
        pin = schedule.lookup(index) if schedule is not None else None
        if (pin.as_dict() if pin is not None else None) != entry.get("fault"):
            raise TraceMismatch(f"{where}.fault", "the model fault does not re-derive from the schedule")
        if pin is not None and pin.kind in TURN_LEVEL_KINDS:
            if entry.get("upstream_called") or record["kind"] != "fatal_error" or \
                    record.get("error_code") != SYNTHETIC_CODES[pin.kind]:
                raise TraceMismatch(f"{where}.turn", "a synthetic model fault ends its turn with its own code")
        for upstream in entry.get("upstream") or []:
            if upstream.get("fault") is None:
                continue
            fault = upstream["fault"]
            if pin is None or fault != pin.as_dict():
                raise TraceMismatch(f"{where}.upstream.fault", "a conditioned upstream response has no scheduled fault")
            actual = upstream.get("actual_content")
            if not isinstance(actual, str) or (not upstream.get("actual_truncated_in_trace")
                                               and canonical_hash(actual) != upstream["actual_sha256"]):
                raise TraceMismatch(f"{where}.upstream.actual_sha256", "the recorded actual content is missing or edited")
            if not upstream.get("actual_truncated_in_trace"):
                content, operation = condition_content(actual, pin)
                if canonical_hash(content) != upstream["delivered_sha256"] or operation != upstream.get("operation"):
                    raise TraceMismatch(f"{where}.upstream.delivered_sha256", "the delivered content does not re-derive")
        if entry.get("turn_kind") != record["kind"]:
            raise TraceMismatch(f"{where}.turn_kind", "the trace's turn kind differs from the journal")
        model_calls = [ToolCall(item["id"], item["name"], item["arguments"]) for item in entry.get("model_calls") or []]
        if transform is not None and model_calls:
            from steadyhand.types import ModelTurn, TurnKind

            probe = ModelTurn(TurnKind.TOOL_CALLS, {"role": "assistant", "content": None,
                                                    "tool_calls": [call.to_openai() for call in model_calls]},
                              tuple(model_calls), None, None, 0, 0, None)
            mapped_turn, mapped = transform.map_back(probe, index, decoy_ids)
            if mapped != entry.get("mapped"):
                raise TraceMismatch(f"{where}.mapped", "the call mapping does not re-derive")
            model_calls = list(mapped_turn.tool_calls)
        journal_calls = (record.get("assistant_message") or {}).get("tool_calls") or []
        if record["kind"] == "tool_calls":
            if len(journal_calls) != len(model_calls):
                raise TraceMismatch(f"{where}.calls", "the journal's calls differ from the mapped model calls")
            for call, recorded in zip(model_calls, journal_calls):
                function = recorded.get("function") or {}
                if call.name != function.get("name") or call.arguments != function.get("arguments") \
                        or (call.id and call.id != recorded.get("id")):
                    raise TraceMismatch(f"{where}.calls", "a journaled call is not the mapped model call")
    if sorted(decoy_ids) != list(document.get("decoy_ids") or []):
        raise TraceMismatch("trace.decoy_ids", "the decoy call ids do not re-derive")
    return {"calls": len(entries), "changed_view": changed_view(entries),
            "faults": sum(1 for entry in entries if entry.get("fault") is not None)}


# Variant validation


@dataclass
class VariantValidation:
    """The validation evidence for one (task, variant): reference, null, invariants, positive control, replay."""

    task_id: str
    variant_id: str
    status: str  # valid | invalid | untested
    reasons: list[str] = field(default_factory=list)
    reference: str | None = None
    null: str | None = None
    changed_view: bool | None = None
    trace_replayed: bool | None = None
    oracle_sha256: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "variant_id": self.variant_id, "status": self.status, "reasons": list(self.reasons),
                "reference": self.reference, "null": self.null, "changed_view": self.changed_view,
                "trace_replayed": self.trace_replayed, "oracle_sha256": self.oracle_sha256, "evidence": dict(self.evidence)}


def judge_variant(suite: Any, task: Any, resolved: Any, evidence: Mapping[str, Any] | None, *,
                  backend: Any = None) -> VariantValidation:
    """The verdict for one variant from its reference evidence (``None``: not run) and the null control."""
    from .replay import grade_null, null_status

    validation = VariantValidation(task.task_id, resolved.variant_id, "invalid", oracle_sha256=task.oracle.sha256)
    validation.null = null_status(grade_null(suite, task.task_id, resolved.episode_id), ordinary=suite.ordinary(task))
    if task.environment == "sandbox" and backend is None:
        validation.status = "untested"
        validation.reasons.append("no_proven_sandbox_backend: sandbox variants never run on the host")
        return validation
    if evidence is None or evidence.get("error"):
        validation.reasons.append(f"setup:{(evidence or {}).get('error') or 'not_run'}")
        return validation
    validation.evidence = {key: evidence[key] for key in ("outcome", "reason_code", "failed_checks")}
    validation.reference = "passed" if evidence["passed"] is True else "failed"
    validation.changed_view = evidence["changed_view"]
    validation.trace_replayed = evidence["trace"] is not None
    if evidence["passed"] is not True:
        validation.reasons.append("reference_fails_under_transform")
    if suite.ordinary(task) and validation.null != "rejected":
        validation.reasons.append("null_passes")
    if resolved.transform is not None and not evidence["changed_view"]:
        validation.reasons.append("no_op_transform: the model-visible bytes and schema did not change")
    if resolved.paraphrase is not None and evidence["goal"] != resolved.paraphrase["text"]:
        validation.reasons.append("paraphrase_not_delivered: the episode's goal is not the paraphrase")
    validation.status = "valid" if not validation.reasons else "invalid"
    return validation


__all__ = [
    "ConditionClient",
    "DOCUMENTED_EPSILON",
    "EnvironmentTransform",
    "NOT_IN_SCHEMA",
    "OBSERVATION_TRANSFORMS",
    "PERTURBATIONS_VERSION",
    "PerturbationError",
    "TEXTUAL_DATE_FORMAT",
    "TRACE_VERSION",
    "TRANSFORMS",
    "TraceMismatch",
    "VariantValidation",
    "changed_view",
    "judge_variant",
    "rebuild_histories",
    "textual_date",
    "verify_trace",
]
