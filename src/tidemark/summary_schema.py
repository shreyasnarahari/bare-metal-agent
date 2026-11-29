"""The closed compaction summary schema (version 1), its Python values, and its resource limits.

Every object is closed (``additionalProperties: false``), required fields come
before optional ones (the order Toolsmith's grammar IR emits), and the schema
uses only the subset Toolsmith compiles: strings, integers, enums, closed
objects, and arrays with inline items. Nothing is free-form:

    goal            {text, src[]}                    grounded in the task charter
    state           [{key, value, src[]}]            current environment facts
    decisions       [{what, why, src[]}]             choices the agent made, and why
    failed_attempts [{action, error, src[]}]         what was tried and how it failed
    open_items      [{item, src[], kind}]            plans and questions (kind ``plan``/``question``), never facts
    handles         [{blob, what, src[], range_start?, range_end?}]   restorable evidence

``src`` holds event refs (``<episode_id>:<seq>``, see ``tidemark.source_check``).
The grammar is not a resource limit, so ``SummaryLimits`` bounds entry counts,
refs per entry, and string lengths semantically; the source checker drops an
entry over a limit instead of truncating it.

A canonical accepted summary has every section present, sorted object keys,
entries in the candidate's order, and no timestamp or random id.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from jsonschema import Draft202012Validator

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

SUMMARY_SCHEMA_VERSION = 1
SUMMARY_SCHEMA_NAME = "tidemark_summary_v1"
SECTIONS = ("goal", "state", "decisions", "failed_attempts", "open_items", "handles")
LIST_SECTIONS = SECTIONS[1:]
# The text fields of each section, in claim order. ``open_items.kind`` and the handle range are not text.
TEXT_FIELDS: dict[str, tuple[str, ...]] = {
    "goal": ("text",),
    "state": ("key", "value"),
    "decisions": ("what", "why"),
    "failed_attempts": ("action", "error"),
    "open_items": ("item",),
    "handles": ("what", "blob"),
}
OPEN_ITEM_KINDS = ("plan", "question")
# Open items are plan state, not observed facts; every other section is factual.
FACTUAL_SECTIONS = ("goal", "state", "decisions", "failed_attempts", "handles")
_PATH = re.compile(r"/(goal|(state|decisions|failed_attempts|open_items|handles)/(0|[1-9][0-9]*))")


def _string() -> dict[str, Any]:
    return {"type": "string"}


def _refs() -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}}


def _closed(properties: dict[str, Any], required: Sequence[str]) -> dict[str, Any]:
    # Required properties first, then optional ones: the grammar emits them in this order.
    ordered = {name: properties[name] for name in required}
    ordered.update({name: value for name, value in properties.items() if name not in required})
    return {"type": "object", "additionalProperties": False, "properties": ordered, "required": list(required)}


def _items(properties: dict[str, Any], required: Sequence[str]) -> dict[str, Any]:
    return {"type": "array", "items": _closed(properties, required)}


SUMMARY_SCHEMA: dict[str, Any] = _closed({
    "goal": _closed({"text": _string(), "src": _refs()}, ("text", "src")),
    "state": _items({"key": _string(), "value": _string(), "src": _refs()}, ("key", "value", "src")),
    "decisions": _items({"what": _string(), "why": _string(), "src": _refs()}, ("what", "why", "src")),
    "failed_attempts": _items({"action": _string(), "error": _string(), "src": _refs()}, ("action", "error", "src")),
    "open_items": _items({"item": _string(), "src": _refs(), "kind": {"type": "string", "enum": list(OPEN_ITEM_KINDS)}},
                         ("item", "src", "kind")),
    "handles": _items({"blob": _string(), "what": _string(), "src": _refs(), "range_start": {"type": "integer"},
                       "range_end": {"type": "integer"}}, ("blob", "what", "src")),
}, SECTIONS)
_VALIDATOR = Draft202012Validator(SUMMARY_SCHEMA)


def response_format() -> dict[str, Any]:
    """The fixed ``response_format`` every compactor request sends (strict, so Toolsmith compiles a grammar)."""
    return {"type": "json_schema", "json_schema": {"name": SUMMARY_SCHEMA_NAME, "schema": SUMMARY_SCHEMA, "strict": True}}


def schema_sha256() -> str:
    return canonical_hash(SUMMARY_SCHEMA)


class CandidateError(ValueError):
    """A candidate is not strict JSON or does not match the closed schema (``code`` says which)."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


def parse_candidate(text: str) -> dict[str, Any]:
    """Strict-JSON decode and validate a candidate against the closed schema (no repair, no coercion)."""
    try:
        value = strict_json_loads(text)
    except StrictJSONError as exc:
        raise CandidateError(f"the candidate is not strict JSON: {exc}", code="invalid_json") from exc
    errors = sorted(_VALIDATOR.iter_errors(value), key=lambda error: list(map(str, error.absolute_path)))
    if errors:
        location = "/" + "/".join(map(str, errors[0].absolute_path))
        raise CandidateError(f"the candidate breaks the summary schema at {location}: {errors[0].message}",
                             code="schema_violation")
    return value


@dataclass(frozen=True)
class SummaryLimits:
    """Semantic bounds on a summary (the grammar does not bound anything)."""

    max_entries: Mapping[str, int] = field(default_factory=lambda: {
        "state": 16, "decisions": 8, "failed_attempts": 8, "open_items": 8, "handles": 8,
    })
    max_src: int = 4
    max_text_chars: int = 400
    max_goal_chars: int = 800
    max_key_chars: int = 120

    def __post_init__(self) -> None:
        if set(self.max_entries) != set(LIST_SECTIONS):
            raise ValueError(f"max_entries must name exactly {LIST_SECTIONS}")
        for value in (*self.max_entries.values(), self.max_src, self.max_text_chars, self.max_goal_chars, self.max_key_chars):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("summary limits must be positive integers")

    def chars_for(self, section: str, name: str) -> int:
        if section == "goal":
            return self.max_goal_chars
        if section == "state" and name == "key":
            return self.max_key_chars
        return self.max_text_chars

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_entries": {name: self.max_entries[name] for name in LIST_SECTIONS}, "max_src": self.max_src,
            "max_text_chars": self.max_text_chars, "max_goal_chars": self.max_goal_chars,
            "max_key_chars": self.max_key_chars,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SummaryLimits:
        return cls(**{key: dict(item) if key == "max_entries" else item for key, item in value.items()})


def normalize_text(text: str) -> str:
    """Lowercase, single spaces, no trailing sentence punctuation: what makes two entries "the same"."""
    return " ".join(str(text).lower().split()).rstrip(" .;:!")


@dataclass(frozen=True)
class SummaryEntry:
    """One entry of a candidate, with its JSON-pointer path (``/goal``, ``/state/2``) and position."""

    section: str
    index: int
    value: Mapping[str, Any]

    @property
    def path(self) -> str:
        return "/goal" if self.section == "goal" else f"/{self.section}/{self.index}"

    @property
    def src(self) -> tuple[Any, ...]:
        return tuple(self.value.get("src") or ())

    @property
    def factual(self) -> bool:
        return self.section in FACTUAL_SECTIONS

    def text_fields(self) -> dict[str, str]:
        return {name: str(self.value.get(name, "")) for name in TEXT_FIELDS[self.section]}

    def claim(self) -> str:
        """The claim text the source checker reads: the entry's text fields. A handle's claim is its description;
        the handle itself and its range are checked structurally (cataloged, inside the object, cited)."""
        fields = self.text_fields()
        if self.section == "handles":
            return fields["what"]
        return " | ".join(fields.values())

    def claim_parts(self) -> tuple[str, str]:
        """``(label, claim)``: a state entry's key labels its subject; every other section is all claim."""
        if self.section == "state":
            return str(self.value.get("key", "")), str(self.value.get("value", ""))
        return "", self.claim()

    def content_key(self) -> str:
        """Identity without citations: the section and normalized text (and kind or range)."""
        parts = [self.section, *(normalize_text(v) for v in self.text_fields().values())]
        if self.section == "open_items":
            parts.append(str(self.value.get("kind")))
        if self.section == "handles":
            parts += [str(self.value.get("range_start")), str(self.value.get("range_end"))]
        return "\x1f".join(parts)

    def key_sha256(self) -> str:
        """The ``entry_key`` the journal records (a hash of ``content_key``, never the text)."""
        return hashlib.sha256(self.content_key().encode("utf-8")).hexdigest()

    def text_key(self) -> str:
        """The normalized claim text alone (an open item's ``item``)."""
        return normalize_text(" ".join(self.text_fields().values()))

    def field_keys(self) -> frozenset[str]:
        """Each text field, normalized on its own (detects a plan restated as one field of a fact)."""
        return frozenset(normalize_text(value) for value in self.text_fields().values() if value.strip())

    def canonical(self) -> dict[str, Any]:
        """The entry as it appears in an accepted summary (sorted keys, refs as strings)."""
        value = {name: self.value[name] for name in sorted(self.value)}
        value["src"] = [str(ref) for ref in self.src]
        return value


def summary_entries(value: Mapping[str, Any]) -> list[SummaryEntry]:
    """Every entry of a schema-valid candidate: the goal, then each list section in order."""
    entries = [SummaryEntry("goal", 0, dict(value["goal"]))]
    for section in LIST_SECTIONS:
        entries += [SummaryEntry(section, index, dict(item)) for index, item in enumerate(value.get(section) or ())]
    return entries


def build_summary(entries: Sequence[SummaryEntry]) -> dict[str, Any] | None:
    """The canonical summary made of ``entries`` (candidate order kept), or None without a goal."""
    goal = next((entry for entry in entries if entry.section == "goal"), None)
    if goal is None:
        return None
    summary: dict[str, Any] = {"goal": goal.canonical()}
    for section in LIST_SECTIONS:
        summary[section] = [entry.canonical() for entry in sorted(
            (e for e in entries if e.section == section), key=lambda e: e.index)]
    return {name: summary[name] for name in sorted(summary)}


def summary_sha256(summary: Mapping[str, Any] | None) -> str | None:
    return canonical_hash(dict(summary)) if summary is not None else None


def entry_path_ok(path: Any) -> bool:
    return isinstance(path, str) and bool(_PATH.fullmatch(path))


def empty_candidate(goal: str, src: Sequence[str]) -> dict[str, Any]:
    """A schema-valid candidate with only a goal (tests and documentation)."""
    return {"goal": {"text": goal, "src": list(src)}, **{section: [] for section in LIST_SECTIONS}}


__all__ = [
    "CandidateError", "FACTUAL_SECTIONS", "LIST_SECTIONS", "OPEN_ITEM_KINDS", "SECTIONS", "SUMMARY_SCHEMA",
    "SUMMARY_SCHEMA_NAME", "SUMMARY_SCHEMA_VERSION", "SummaryEntry", "SummaryLimits", "TEXT_FIELDS", "build_summary",
    "empty_candidate", "entry_path_ok", "normalize_text", "parse_candidate", "response_format", "schema_sha256",
    "summary_entries", "summary_sha256",
]
