"""Closed, immutable Brief and Result wire values."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, ClassVar

from jsonschema import Draft202012Validator
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from .messages import canonical_bytes, check_payload
from .types import CODE, Role, SwitchboardError, Trust, check_agent_id, check_run_id, check_sha256

BRIEF_SCHEMA_VERSION = 1
RESULT_SCHEMA_VERSION = 1
MAX_JSON_BYTES = 8192
MAX_TEXT_BYTES = 2048
MAX_ITEMS = 32
MAX_DIAGNOSTICS = 32


class ResultStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    BUDGET_EXHAUSTED = "budget_exhausted"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    PERMISSION_REQUIRED = "permission_required"
    UNKNOWN_EFFECTS = "unknown_effects"
    INFRASTRUCTURE = "infrastructure"


class BriefError(SwitchboardError):
    def __init__(self, code: str, field: str, message: str) -> None:
        super().__init__(message, field=field)
        self.code = code
        self.message = message


@dataclass(frozen=True, order=True)
class Diagnostic:
    code: str
    brief_id: str | None
    field: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return dict(code=self.code, brief_id=self.brief_id, field=self.field, message=self.message)


def obj(**properties: Any) -> dict[str, Any]:
    return dict(type="object", properties=properties, required=list(properties), additionalProperties=False)


def array(items: dict[str, Any]) -> dict[str, Any]:
    return dict(type="array", items=items)


def nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return dict(anyOf=[schema, {"type": "null"}])


def enum(*values: str) -> dict[str, Any]:
    return dict(type="string", enum=list(values))


def brief_schema(tool_names: tuple[str, ...] | None = None) -> dict[str, Any]:
    string = {"type": "string"}
    integer = {"type": "integer"}
    paths = nullable(array(string))
    if tool_names == ():
        tools = dict(type="array", maxItems=0)
    else:
        tools = array(string if tool_names is None else enum(*tool_names))
    return obj(
        version={"type": "integer", "enum": [BRIEF_SCHEMA_VERSION]},
        brief_id=string, parent=string, role=enum(*(role.value for role in Role)), objective=string,
        schema_json=string, tools=tools, boundaries=obj(fs_read=paths, fs_write=paths, destinations=paths),
        respect_decisions=array(obj(decision_id=string, sha256=string)),
        postconditions=array(obj(
            kind=enum("exists", "non_empty", "equals", "not_equals", "judge"),
            pointer=string, value_json=nullable(string), description=string, predicate=nullable(string),
        )),
        done_when=obj(kind=enum("answer", "postconditions")),
        budget=obj(max_calls=integer, max_tokens=integer, wall_s={"type": "number"},
                   max_tool_calls=integer, max_artifact_bytes=integer),
        **{"return": enum("artifact_handle", "value_json")},
        required_context_tokens=integer, initial_trust=enum(*(trust.value for trust in Trust)),
    )


def result_schema(*, artifact_metadata: bool = False) -> dict[str, Any]:
    string = {"type": "string"}
    integer = {"type": "integer"}
    schema = obj(
        version={"type": "integer", "enum": [RESULT_SCHEMA_VERSION]},
        brief_id=string, agent_id=string, attempt=integer, status=enum(*(status.value for status in ResultStatus)),
        ledger_version=integer, trust=enum(*(trust.value for trust in Trust)), summary=string,
        value_json=nullable(string), artifact_handle=nullable(string), error_code=nullable(string),
        evidence_refs=array(obj(seq=nullable(integer), sha256=nullable(string), artifact_handle=nullable(string))),
        usage=obj(prompt_tokens=integer, completion_tokens=integer, model_calls=integer, tool_calls=integer,
                  wall_s={"type": "number"}),
    )
    if artifact_metadata:
        schema["properties"].update(artifact_bytes=integer, artifact_sha256=string)
    return schema


def _require(condition: bool, field: str, message: str, code: str = "invalid_envelope") -> None:
    if not condition:
        raise BriefError(code, field, message)


def _identifier(value: str, field: str) -> None:
    try:
        check_run_id(value)
    except SwitchboardError:
        raise BriefError("invalid_envelope", field, "expected a short identifier") from None


def _agent(value: str, field: str) -> None:
    try:
        check_agent_id(value, field=field)
    except SwitchboardError:
        raise BriefError("invalid_envelope", field, "expected an agent id") from None


def _hash(value: str, field: str) -> None:
    try:
        check_sha256(value, field)
    except SwitchboardError:
        raise BriefError("invalid_envelope", field, "expected a SHA-256 digest") from None


def _text(value: str, field: str, limit: int = MAX_TEXT_BYTES) -> None:
    _require(bool(value.strip()) and len(value.encode("utf-8")) <= limit and "\x00" not in value,
             field, "expected non-empty bounded text")


def _integer(value: int, field: str, minimum: int = 0) -> None:
    _require(type(value) is int and minimum <= value <= 2**53 - 1, field, "integer outside permitted bounds")


def decode_json(value: str, field: str) -> Any:
    _text(value, field, MAX_JSON_BYTES)
    try:
        parsed = strict_json_loads(value)
        check_payload({"value": parsed})
    except (ValueError, SwitchboardError, RecursionError, UnicodeError):
        raise BriefError("invalid_json", field, "expected bounded strict JSON") from None
    return parsed


_POINTER = re.compile(r"(?:/(?:[^~/\x00]|~[01])*)*")
_HANDLE = re.compile(r"(?:[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}|blob://sha256:[a-f0-9]{64})")


def check_artifact_handle(value: Any, field: str = "/artifact_handle") -> str:
    _require(isinstance(value, str) and bool(_HANDLE.fullmatch(value)), field, "invalid artifact handle")
    return value


class _Value:
    validator: ClassVar[Draft202012Validator]
    _bytes: bytes

    @classmethod
    def parse(cls, text: str):
        try:
            if len(text.encode("utf-8")) > 16 * 1024:
                raise ValueError
            value = strict_json_loads(text)
        except (ValueError, RecursionError, UnicodeError):
            raise BriefError("invalid_json", "/", "expected bounded strict JSON") from None
        return cls(value)

    def __init__(self, value: Mapping[str, Any]) -> None:
        # Round-trip first so validation and identity use exactly the same immutable value.
        try:
            check_payload(value)
            encoded = canonical_bytes(value)
            data = strict_json_loads(encoded.decode("utf-8"))
        except (ValueError, TypeError, SwitchboardError, RecursionError, UnicodeError):
            raise BriefError("invalid_envelope", "/", "expected a bounded JSON object") from None
        errors = sorted(self.validator.iter_errors(data), key=lambda item: tuple(map(str, item.absolute_path)))
        if errors:
            path = "/" + "/".join(map(str, errors[0].absolute_path))
            raise BriefError("invalid_envelope", path, "value does not match the closed schema")
        _integer(data["version"], "/version", 1)
        self._check(data)
        object.__setattr__(self, "_bytes", encoded)

    def as_dict(self) -> dict[str, Any]:
        return strict_json_loads(self._bytes.decode("utf-8"))

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


@dataclass(frozen=True, init=False)
class Brief(_Value):
    _bytes: bytes
    validator = Draft202012Validator(brief_schema())

    @staticmethod
    def _check(data: dict[str, Any]) -> None:
        _identifier(data["brief_id"], "/brief_id")
        _agent(data["parent"], "/parent")
        _text(data["objective"], "/objective")
        _require(0 < len(data["schema_json"].encode("utf-8")) <= MAX_JSON_BYTES,
                 "/schema_json", "output schema exceeds text bounds")
        _integer(data["required_context_tokens"], "/required_context_tokens", 1)
        for name in ("tools", "respect_decisions", "postconditions"):
            _require(len(data[name]) <= MAX_ITEMS, f"/{name}", "too many entries")
        _require(len(set(data["tools"])) == len(data["tools"]), "/tools", "tool names must be unique")
        for values in data["boundaries"].values():
            if values is not None:
                _require(len(values) <= MAX_ITEMS and len(set(values)) == len(values), "/boundaries",
                         "expected bounded unique entries")
                for item in values:
                    _text(item, "/boundaries", 512)
        decisions = set()
        for index, decision in enumerate(data["respect_decisions"]):
            field = f"/respect_decisions/{index}"
            _identifier(decision["decision_id"], field + "/decision_id")
            _hash(decision["sha256"], field + "/sha256")
            _require(decision["decision_id"] not in decisions, field, "decision ids must be unique")
            decisions.add(decision["decision_id"])
        for index, condition in enumerate(data["postconditions"]):
            kind = condition["kind"]
            field = f"/postconditions/{index}"
            pointer = condition["pointer"]
            _require(len(pointer) <= 512 and bool(_POINTER.fullmatch(pointer)), field + "/pointer",
                     "expected a JSON Pointer")
            _text(condition["description"], field + "/description", 512)
            _require((condition["value_json"] is not None) == (kind in ("equals", "not_equals")),
                     field + "/value_json", "comparison requires one JSON value")
            if condition["value_json"] is not None:
                decode_json(condition["value_json"], field + "/value_json")
            _require((condition["predicate"] is not None) == (kind == "judge"), field + "/predicate",
                     "judge requires one declared predicate")
            if kind == "judge":
                _identifier(condition["predicate"], field + "/predicate")
                _require(index == len(data["postconditions"]) - 1, field, "judge must be last")
        _require(bool(data["postconditions"]) == (data["done_when"]["kind"] == "postconditions"),
                 "/done_when", "completion rule must match declared checks", "invalid_done_rule")
        for name, value in data["budget"].items():
            if name == "wall_s":
                _require(0 < value <= 86400, "/budget/wall_s", "wall allowance outside permitted bounds")
            else:
                _integer(value, f"/budget/{name}", 1 if name in ("max_calls", "max_tokens") else 0)


@dataclass(frozen=True, init=False)
class Result(_Value):
    _bytes: bytes
    validator = Draft202012Validator(result_schema(artifact_metadata=True))

    @staticmethod
    def _check(data: dict[str, Any]) -> None:
        _identifier(data["brief_id"], "/brief_id")
        _agent(data["agent_id"], "/agent_id")
        _integer(data["attempt"], "/attempt", 1)
        _integer(data["ledger_version"], "/ledger_version")
        _text(data["summary"], "/summary")
        completed = data["status"] == ResultStatus.COMPLETED.value
        returns = sum(data[name] is not None for name in ("value_json", "artifact_handle"))
        _require(returns == int(completed), "/status", "only a completed result supplies exactly one return value")
        code = data["error_code"]
        _require((code is None) == completed and (code is None or bool(CODE.fullmatch(code))),
                 "/error_code", "failure requires a typed error code")
        if data["value_json"] is not None:
            decode_json(data["value_json"], "/value_json")
        if data["artifact_handle"] is not None:
            check_artifact_handle(data["artifact_handle"])
        if "artifact_bytes" in data or "artifact_sha256" in data:
            handle = data["artifact_handle"]
            _require(handle is not None and handle.startswith("blob://sha256:")
                     and data.get("artifact_sha256") == handle.removeprefix("blob://sha256:"),
                     "/artifact_sha256", "metadata must identify the returned blob")
            _integer(data.get("artifact_bytes"), "/artifact_bytes")
        _require(len(data["evidence_refs"]) <= MAX_ITEMS, "/evidence_refs", "too many evidence references")
        for index, ref in enumerate(data["evidence_refs"]):
            field = f"/evidence_refs/{index}"
            if ref["artifact_handle"] is not None:
                _require(ref["seq"] is None and ref["sha256"] is None
                         and bool(_HANDLE.fullmatch(ref["artifact_handle"])), field, "invalid artifact reference")
            else:
                _integer(ref["seq"], field + "/seq")
                _hash(ref["sha256"], field + "/sha256")
        for name, value in data["usage"].items():
            if name == "wall_s":
                _require(value >= 0, "/usage/wall_s", "wall usage cannot be negative")
            else:
                _integer(value, f"/usage/{name}")
