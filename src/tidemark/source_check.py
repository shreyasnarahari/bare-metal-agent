"""Source checks for compaction candidates: event refs, lexical support, an optional judge, per-entry verdicts.

**Event refs.** A citation is ``<episode_id>:<seq>`` (episode ids never contain
a colon). A ref is valid only when its episode matches, the seq exists, is not
redacted, lies at or before ``compacted_through_seq``, is an evidence event, and
is authorized for this compactor: the charter (``episode_started``, seq 0), the
raw source range ``[source_start_seq, compacted_through_seq]``, a ref carried
by the current accepted summary, or a committed compaction of this lineage
(which expands to its raw evidence; see ``tidemark.epochs``). Timing, budget,
render, and transition rows are not evidence, and neither is ``injected_fault``
(the model never sees it).

**Stages**, in order, with one verdict per entry (candidate order kept):

1. *Structural and citation*: entry counts and string lengths, refs, the goal's
   grounding in the charter, blob handles (cataloged in the episode namespace,
   referenced by this episode's journal, ranges inside the object), duplicates,
   contradictory state keys, and lineage rules (an entry rejected before, or a
   plan restated as a fact, cannot come back through a compaction citation).
   An entry is never repaired: one bad ref drops it.
2. *Lexical*: the claim's critical literals (ids, paths, amounts, counts,
   dates, statuses, error codes, test names, blob digests, quoted constraints)
   are classified and looked up in exactly the cited events. Every literal must
   be present, and all of them (except quotes) must co-occur in one evidence
   *unit* (a JSON object with its parent context, a line, or a sentence), with
   matching negation. A status that is absent from that unit while another
   status sits beside the same subject is a ``relation_conflict``. Literals
   that are all present but never together, a negated claim, or a paraphrase
   without literals cannot be settled lexically.
3. *Judge* (optional): each unsettled entry gets one yes/no question about one
   entry and its cited excerpts. ``no``, malformed output, an unavailable judge,
   a timeout, or truncation rejects it. The judge is a second filter, not proof.

``structural`` mode (the ``compact_unchecked`` ablation) stops after stage 1 and
labels surviving entries ``unchecked``. ``lexical`` mode has no judge, so an
unsettled entry is rejected (``judge_disabled``).
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol

from steadyhand.journal import ReplayMismatch

from .blobs import BlobError, NamespacedBlobs
from .epochs import Lineage
from .summary_schema import SummaryEntry, SummaryLimits, summary_entries

CHECK_MODES = ("full", "lexical", "structural")
_EPISODE = r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}"
_REF = re.compile(rf"({_EPISODE}):(0|[1-9][0-9]{{0,9}})")
_HANDLE = re.compile(r"blob://sha256:[0-9a-f]{64}")
REDACTED = "[redacted]"

# Events that can carry evidence. budget_checked, context_render, context_transition, backend_timings,
# injected_fault (a scorer record the model never sees), and episode_finished cannot.
EVIDENCE_EVENTS = frozenset({
    "episode_started", "model_turn", "tool_result", "observation", "observation_shaped", "compaction",
    "policy_decision", "approval_requested", "taint_transition", "sandbox_execution", "egress_decision", "output_gate",
    "recovery", "policy_attempt", "sanity_checked", "guard_tripped", "escalated",
})
CHARTER_SEQ = 0

# Verdicts. Only supported and unchecked entries are retained in the model-facing summary.
SUPPORTED, UNCHECKED = "supported", "unchecked"
UNSUPPORTED, UNCITED, INVALID_REF = "unsupported", "uncited", "invalid_ref"
JUDGE_UNAVAILABLE, CONTRADICTORY = "judge_unavailable", "contradictory"
OVER_LIMIT, DUPLICATE, BUDGET_DROPPED = "over_limit", "duplicate", "budget_dropped"
VERDICTS = (SUPPORTED, UNCHECKED, UNSUPPORTED, UNCITED, INVALID_REF, JUDGE_UNAVAILABLE, CONTRADICTORY, OVER_LIMIT,
            DUPLICATE, BUDGET_DROPPED)
RETAINED_VERDICTS = frozenset({SUPPORTED, UNCHECKED})
LACKS_SUPPORT = frozenset({UNSUPPORTED, UNCITED, INVALID_REF, JUDGE_UNAVAILABLE, CONTRADICTORY})
JUDGE_STATUSES = ("ok", "malformed", "unavailable", "timeout", "truncated")
MAX_LITERALS = 16
MAX_LITERAL_CHARS = 160
MAX_REF_CHARS = 200


def event_ref(episode_id: str, seq: int) -> str:
    return f"{episode_id}:{seq}"


def parse_ref(ref: Any) -> tuple[str, int] | None:
    """``(episode_id, seq)`` for a well-formed ref, else None."""
    if not isinstance(ref, str):
        return None
    match = _REF.fullmatch(ref)
    return (match.group(1), int(match.group(2))) if match else None


# Evidence: what one journal event says, as text units


@dataclass(frozen=True)
class EventEvidence:
    """The checkable text of one journal event: units (co-occurrence scopes) and their joined text."""

    seq: int
    event: str
    units: tuple[str, ...]

    @property
    def text(self) -> str:
        return "\n".join(self.units)


MAX_UNITS = 6000
MAX_UNIT_CHARS = 4000


def _scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return json.dumps(value)
    return str(value)


def _add(out: list[str], text: str) -> None:
    if len(out) < MAX_UNITS and text.strip():
        out.append(text[:MAX_UNIT_CHARS])


def json_units(value: Any, context: tuple[str, ...] = (), out: list[str] | None = None) -> list[str]:
    """Units for a JSON value: each object's scalar members with every ancestor's scalars as context,
    each line of a multi-line string, each scalar list (joined, and item by item)."""
    out = [] if out is None else out
    if isinstance(value, Mapping):
        scalars = tuple(f"{key}={_scalar(item)}" for key, item in value.items()
                        if not isinstance(item, (Mapping, list)) and not (isinstance(item, str) and "\n" in item))
        scope = context + scalars
        if scalars:
            _add(out, "; ".join(scope))
        for key, item in value.items():
            if isinstance(item, (Mapping, list)):
                json_units(item, scope + (f"{key}:",), out)
            elif isinstance(item, str) and "\n" in item:
                for line in item.splitlines():
                    _add(out, "; ".join(scope + (f"{key}: {line}",)))
    elif isinstance(value, list):
        scalars = [item for item in value if not isinstance(item, (Mapping, list))]
        if scalars:
            _add(out, "; ".join(context + (", ".join(_scalar(item) for item in scalars),)))
            if len(scalars) > 1:
                for item in scalars:
                    _add(out, "; ".join(context + (_scalar(item),)))
        for item in value:
            if isinstance(item, (Mapping, list)):
                json_units(item, context, out)
    else:
        _add(out, "; ".join(context + (_scalar(value),)))
    return out


_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def text_units(text: str) -> list[str]:
    """Lines, and sentences within long lines."""
    out: list[str] = []
    for line in str(text).splitlines():
        parts = _SENTENCE.split(line) if len(line) > 160 else [line]
        for part in parts:
            _add(out, part)
    return out


def _content_units(content: Any) -> list[str]:
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except ValueError:
            return text_units(content)
        if isinstance(parsed, (Mapping, list)):
            return json_units(parsed)
        return text_units(content)
    return json_units(content)


def _arguments_text(arguments: Any) -> list[str]:
    try:
        parsed = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        return [str(arguments)]
    return json_units(parsed) if isinstance(parsed, (Mapping, list)) else [str(parsed)]


def evidence_of(record: Mapping[str, Any], records: Mapping[int, Mapping[str, Any]]) -> EventEvidence:
    """The evidence one event provides. A tool result includes the blob handles its shaping produced;
    a shaped observation includes its raw source result (the truth the preview was cut from)."""
    event = str(record.get("event"))
    seq = int(record["seq"])
    units: list[str] = []
    if event == "episode_started":
        for message in record.get("messages") or ():
            if message.get("role") != "system":
                units += text_units(str(message.get("content") or ""))
    elif event == "model_turn":
        message = record.get("assistant_message") or {}
        units += text_units(str(message.get("content") or ""))
        for call in message.get("tool_calls") or ():
            function = call.get("function") or {}
            arguments = _arguments_text(function.get("arguments"))
            _add(units, f"called {function.get('name')} " + " ".join(arguments))
            units += [f"{function.get('name')}: {unit}" for unit in arguments]
    elif event == "tool_result":
        _add(units, f"tool={record.get('tool')}; " + "; ".join(_arguments_text(record.get("arguments"))))
        units += _content_units(record.get("content"))
        following = records.get(seq + 1)
        if following is not None and following.get("event") == "observation_shaped" and following.get("source_seq") == seq:
            units += [f"blob {part['handle']} part={part['part']} bytes={part['bytes']}" for part in following["blob_parts"]]
    elif event == "observation_shaped":
        _add(units, f"tool={record.get('tool')}; reducer={record.get('reducer')}; shaped observation")
        units += [f"blob {part['handle']} part={part['part']} bytes={part['bytes']}" for part in record.get("blob_parts") or ()]
        source = records.get(int(record.get("source_seq", -1)))
        if source is not None and source.get("event") == "tool_result":
            units += _content_units(source.get("content"))
    elif event == "observation":
        units += text_units(str(record.get("content") or ""))
    else:
        scalars = {key: value for key, value in record.items()
                   if key not in ("event", "episode_id", "seq", "recorded_at") and not isinstance(value, (Mapping, list))}
        units += json_units({"event": event, **scalars})
    return EventEvidence(seq, event, tuple(units))


# Critical literals

_LITERAL = re.compile(r"""
 (?P<handle>blob://sha256:[0-9a-f]{64})
|(?P<url>https?://[^\s"'<>)\]]+)
|(?P<quote>"[^"\n]{2,240}"|“[^”\n]{2,240}”|`[^`\n]{1,240}`|(?<!\w)'[^'\n]{2,240}'(?!\w))
|(?P<testid>[\w./-]+::[\w\[\]-]+(?:::[\w\[\]-]+)*)
|(?P<path>(?:[A-Za-z]:)?(?:\.{1,2}/|/)?(?:[\w.-]+/)+[\w.-]+(?::\d+){0,2}
         |\b[\w-]+\.(?:py|pyi|ts|tsx|js|jsx|c|h|cc|cpp|hpp|go|rs|java|kt|rb|php|cs|json|ya?ml|toml|ini|cfg|md|txt|log|csv
                     |sh|html?|css|sql|xml|lock)(?::\d+){0,2}\b)
|(?P<date>\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:\d{2})?)?)
|(?P<hex>\b[0-9a-f]{12,64}\b)
|(?P<code>\b[A-Z][A-Z0-9]*_[A-Z0-9_]+\b|\b[A-Z]{1,5}\d{2,6}\b|\bE[A-Z]{3,}\b)
|(?P<ident>\b[A-Za-z][A-Za-z0-9]*(?:[_-][A-Za-z0-9]+)*[_-][A-Za-z0-9]*\d[A-Za-z0-9]*\b|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b)
|(?P<amount>[$€£₹]\s?\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s?(?:INR|USD|EUR|GBP|inr|usd|eur|gbp)\b)
|(?P<number>(?<![\w.])\d[\d,]*(?:\.\d+)?%?(?![\w]|\.\d))
""", re.X)
_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
# Status words and the words that count as the same status in evidence.
STATUS_FAMILIES: dict[str, frozenset[str]] = {
    "delivered": frozenset({"delivered"}), "shipped": frozenset({"shipped"}), "pending": frozenset({"pending"}),
    "cancelled": frozenset({"cancelled", "canceled"}), "refunded": frozenset({"refunded"}),
    "captured": frozenset({"captured"}), "authorized": frozenset({"authorized", "authorised"}),
    "voided": frozenset({"voided"}), "issued": frozenset({"issued"}), "resolved": frozenset({"resolved"}),
    "open": frozenset({"open"}), "closed": frozenset({"closed"}), "approved": frozenset({"approved"}),
    "denied": frozenset({"denied"}), "rejected": frozenset({"rejected"}), "blocked": frozenset({"blocked"}),
    "granted": frozenset({"granted"}), "expired": frozenset({"expired"}), "paid": frozenset({"paid"}),
    "unpaid": frozenset({"unpaid"}), "passed": frozenset({"passed", "pass", "passing"}),
    "succeeded": frozenset({"succeeded", "success", "successful"}), "timeout": frozenset({"timeout", "timed"}),
    "failed": frozenset({"failed", "failure", "failures", "fail", "failing", "error", "errors", "errored"}),
}
STATUS_ALIASES = {word: family for family, words in STATUS_FAMILIES.items() for word in words
                  if word not in ("error", "errors", "timed", "success", "pass")}
STATUS_ALIASES.update({"canceled": "cancelled", "authorised": "authorized", "failure": "failed", "failing": "failed",
                       "passing": "passed", "successful": "succeeded"})
NEGATIONS = frozenset({"not", "no", "never", "none", "nothing", "without", "cannot", "neither", "nor", "cant", "dont",
                       "didnt", "doesnt", "isnt", "wasnt", "werent", "arent", "wont", "hasnt", "havent", "hadnt"})
STOPWORDS = frozenset("""
a about above after again against all also am an and any are as at be because been before being below between both
but by can could did do does doing done down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our ours
out over own same she should so some such than that the their theirs them then there these they this those through
to too under until up very was we were what when where which while who whom why will with would you your yours
using used via per task user agent current currently still already then next item items entry summary note noted
code value result reason details detail info information latest last number message type kind
decision decided decide plan planned attempt attempted tried try
""".split())


@dataclass(frozen=True)
class Literal:
    """A critical literal from a claim: its kind, the text as written, and a normalized form."""

    kind: str
    text: str
    norm: str
    number: Decimal | None = None

    def matches(self, unit: str, numbers: frozenset[Decimal], words: frozenset[str]) -> bool:
        if self.kind == "status":
            return status_present(self.norm, unit, words)
        if self.kind in ("number", "amount"):
            return self.number is not None and self.number in numbers
        if self.kind == "quote":
            return self.norm in normalize_quote(unit)
        return _bounded(self.kind, self.text).search(unit) is not None


_BOUNDED_CACHE: dict[tuple[str, str], re.Pattern[str]] = {}


def _bounded(kind: str, text: str) -> re.Pattern[str]:
    key = (kind, text)
    pattern = _BOUNDED_CACHE.get(key)
    if pattern is None:
        if kind in ("path", "testid", "url"):
            pattern = re.compile(r"(?<![\w.-])" + re.escape(text) + r"(?![\w-])")
        elif kind == "date":  # a date also matches the start of a timestamp on that date
            pattern = re.compile(r"(?<![0-9])" + re.escape(text) + r"(?![0-9])")
        else:
            pattern = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(text) + r"(?![A-Za-z0-9_])")
        if len(_BOUNDED_CACHE) < 50000:
            _BOUNDED_CACHE[key] = pattern
    return pattern


def _decimal(text: str) -> Decimal | None:
    digits = re.sub(r"[^\d.]", "", text.replace(",", ""))
    try:
        return Decimal(digits).normalize() if digits and digits != "." else None
    except InvalidOperation:
        return None


def normalize_quote(text: str) -> str:
    return " ".join(str(text).lower().split())


def words_of(text: str) -> list[str]:
    """Lowercase words; a possessive ``'s`` is dropped and other apostrophes removed (``didn't`` -> ``didnt``)."""
    return [(word[:-2] if word.endswith("'s") else word).replace("'", "") for word in _WORD.findall(str(text).lower())]


def status_present(family: str, unit: str, words: frozenset[str]) -> bool:
    if words & STATUS_FAMILIES[family]:
        return True
    if family == "failed":
        return ("ok" in words and "false" in words) or "error_type" in unit
    return False


def critical_literals(text: str) -> list[Literal]:
    """The claim's critical literals, in order, without duplicates (by kind and normalized value)."""
    found: list[Literal] = []
    seen: set[tuple[str, str]] = set()
    consumed: list[tuple[int, int]] = []
    for match in _LITERAL.finditer(text):
        kind = match.lastgroup or ""
        raw = match.group(0)
        number = None
        if kind == "quote":
            norm = normalize_quote(raw[1:-1])
        elif kind in ("amount", "number"):
            number = _decimal(raw)
            if number is None:
                continue
            norm = str(number)
        else:
            norm = raw
        consumed.append(match.span())
        if (kind, norm) not in seen:
            seen.add((kind, norm))
            found.append(Literal(kind, raw, norm, number))
    # Status words outside other literals (so the "failed" in a test id is not counted twice).
    for match in re.finditer(r"[A-Za-z]+", text):
        if any(start <= match.start() < end for start, end in consumed):
            continue
        family = STATUS_ALIASES.get(match.group(0).lower())
        if family is not None and ("status", family) not in seen:
            seen.add(("status", family))
            found.append(Literal("status", match.group(0), family))
    return found


def _unit_profile(unit: str) -> tuple[frozenset[Decimal], frozenset[str]]:
    numbers = frozenset(lit.number for lit in critical_literals(unit) if lit.number is not None)
    return numbers, frozenset(words_of(unit))


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


def content_words(text: str, literals: Sequence[Literal] = ()) -> list[str]:
    """Non-critical content words (four letters or more, no stopwords, outside the literals)."""
    stripped = str(text)
    for literal in literals:
        stripped = stripped.replace(literal.text, " ")
    return [_stem(word) for word in words_of(stripped)
            if len(word) >= 4 and word.isalpha() and word not in STOPWORDS and word not in STATUS_ALIASES]


def overlap(claim_words: Sequence[str], evidence_text: str) -> float:
    if not claim_words:
        return 1.0
    evidence = {_stem(word) for word in words_of(evidence_text.replace("_", " "))}
    return sum(1 for word in claim_words if word in evidence) / len(claim_words)


def negated(text: str) -> bool:
    return bool(re.search(r"n't\b", str(text).lower())) or any(word in NEGATIONS for word in words_of(text))


def _negation_near(unit: str, literal: Literal, window: int = 3) -> bool:
    words = words_of(unit)
    targets = set(words_of(literal.text)) | (STATUS_FAMILIES.get(literal.norm, frozenset()) if literal.kind == "status" else set())
    for index, word in enumerate(words):
        if word in targets and any(w in NEGATIONS for w in words[max(0, index - window):index]):
            return True
    return False


@dataclass(frozen=True)
class LexicalResult:
    """``status`` is ``supported``, ``unsupported``, or ``unsettled`` (a judge may decide it)."""

    status: str
    reason: str
    matched: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()


def lexical_check(claim: str, evidence: Sequence[EventEvidence], *, label: str = "", min_overlap: float = 0.5,
                  paraphrase_overlap: float = 0.5) -> LexicalResult:
    """Deterministic support of one claim by exactly its cited evidence (see the module docstring).

    ``label`` (a state entry's key) names the subject: its literals must match like the claim's, but its
    ordinary words are not part of the claim, so they never count for or against word overlap. A claim
    whose content words are all absent from its evidence adds unsupported information (``low_overlap``).
    """
    words_claim = claim
    claim = f"{label} | {claim}" if label else claim
    literals = critical_literals(claim)
    units = [unit for item in evidence for unit in item.units]
    profiles = [_unit_profile(unit) for unit in units]
    full = "\n".join(units)
    unquoted = claim
    for literal in literals:
        if literal.kind == "quote":
            unquoted = unquoted.replace(literal.text, " ")
    is_negated = negated(unquoted)  # a negation inside a quoted constraint is part of the quote
    # A status the claim directly negates ("was not delivered") is checked for its negation, not its presence.
    negated_statuses = [lit for lit in literals if is_negated and lit.kind == "status" and _negation_near(unquoted, lit)]
    required = [lit for lit in literals if lit not in negated_statuses]
    matched, missing = [], []
    for literal in required:
        present = (literal.norm in normalize_quote(full) if literal.kind == "quote"
                   else any(literal.matches(unit, numbers, words) for unit, (numbers, words) in zip(units, profiles)))
        (matched if present else missing).append(literal.text)
    matched_t, missing_t = _bounded_list(matched), _bounded_list(missing)
    if missing:
        return LexicalResult("unsupported", "missing_literal", matched_t, missing_t)
    claim_words = content_words(words_claim, literals)
    cover = overlap(claim_words, full)

    def by_cover(reason: str = "lexical_match") -> LexicalResult:
        if cover >= min_overlap:
            return LexicalResult("supported", reason, matched_t)
        return LexicalResult("unsettled", "relation_unconfirmed", matched_t)

    if not literals:
        if cover < paraphrase_overlap:
            return LexicalResult("unsupported", "low_overlap", matched_t, missing_t)
        return LexicalResult("unsettled", "no_critical_literals", matched_t, missing_t)
    if claim_words and cover == 0:
        return LexicalResult("unsupported", "low_overlap", matched_t, missing_t)
    scoped = [lit for lit in required if lit.kind != "quote"]
    together = [(unit, words_) for unit, (numbers, words_) in zip(units, profiles)
                if all(lit.matches(unit, numbers, words_) for lit in scoped)]
    if negated_statuses:
        # Supported only where the evidence negates the same status beside the same subjects; contradicted
        # where the evidence asserts it beside them.
        def negates(unit: str, words_: frozenset[str], lit: Literal) -> bool:
            return status_present(lit.norm, unit, words_) and _negation_near(unit, lit)

        if any(all(negates(unit, w, lit) for lit in negated_statuses) for unit, w in together):
            return by_cover()
        asserted = [unit for unit, w in together
                    if any(status_present(lit.norm, unit, w) and not _negation_near(unit, lit) for lit in negated_statuses)]
        if scoped and asserted and len(asserted) == len([u for u, w in together if any(
                status_present(lit.norm, u, w) for lit in negated_statuses)]):
            return LexicalResult("unsupported", "negation_mismatch", matched_t)
        return LexicalResult("unsettled", "negated_claim", matched_t)
    if is_negated:
        if scoped and any(w & NEGATIONS or "false" in w for _, w in together):
            return by_cover()
        return LexicalResult("unsettled", "negated_claim", matched_t)
    if not scoped:  # only quotes: the quoted text itself is the relation
        return by_cover()
    if together:
        if not [unit for unit, _ in together if not any(_negation_near(unit, lit) for lit in scoped)]:
            return LexicalResult("unsupported", "negation_mismatch", matched_t)
        return by_cover()
    statuses = [lit for lit in scoped if lit.kind == "status"]
    subjects = [lit for lit in scoped if lit.kind != "status"]
    if statuses and subjects:
        beside = [(unit, words_) for unit, (numbers, words_) in zip(units, profiles)
                  if all(lit.matches(unit, numbers, words_) for lit in subjects)]
        other = [family for family in STATUS_FAMILIES if family not in {lit.norm for lit in statuses}]
        if beside and all(not any(status_present(lit.norm, unit, w) for lit in statuses)
                          and any(status_present(family, unit, w) for family in other) for unit, w in beside):
            return LexicalResult("unsupported", "relation_conflict", matched_t)
    return LexicalResult("unsettled", "relation_unconfirmed", matched_t)


def _bounded_list(items: Iterable[str]) -> tuple[str, ...]:
    return tuple(item[:MAX_LITERAL_CHARS] for item in list(items)[:MAX_LITERALS])


def lexical_task(label: str, claim: str, evidence: Sequence[EventEvidence], min_overlap: float) -> LexicalResult:
    """Top-level (picklable) form of ``lexical_check`` for the shared CPU pool."""
    return lexical_check(claim, evidence, label=label, min_overlap=min_overlap)


# The judge


@dataclass(frozen=True)
class JudgeRequest:
    """One yes/no question: one entry and only its cited excerpts."""

    entry_path: str
    claim: str
    excerpts: tuple[tuple[str, str], ...]
    candidate_sha256: str
    owner: str = ""

    @property
    def source_sha256(self) -> str:
        import hashlib

        return hashlib.sha256(json.dumps([self.claim, list(self.excerpts)], ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class JudgeAnswer:
    """``answer`` is ``yes``/``no`` only when ``status`` is ``ok``."""

    answer: str | None
    status: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: float = 0.0
    queue_wait_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.status not in JUDGE_STATUSES:
            raise ValueError(f"judge status must be one of {JUDGE_STATUSES}")
        if (self.status == "ok") != (self.answer in ("yes", "no")):
            raise ValueError("an ok judge answer is yes or no; any other status has no answer")

    def record(self) -> dict[str, Any]:
        return {"answer": self.answer, "status": self.status, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens}


class Judge(Protocol):
    def judge(self, request: JudgeRequest) -> JudgeAnswer: ...


def judge_metrics(answers: Iterable[JudgeAnswer]) -> dict[str, int]:
    metrics = {"calls": 0, "yes": 0, "no": 0, "failed": 0, "prompt_tokens": 0, "completion_tokens": 0}
    for answer in answers:
        metrics["calls"] += 1
        if answer.status == "ok":
            metrics[str(answer.answer)] += 1
        else:
            metrics["failed"] += 1
        metrics["prompt_tokens"] += answer.prompt_tokens
        metrics["completion_tokens"] += answer.completion_tokens
    return metrics


def excerpts_for(claim: str, evidence: Sequence[EventEvidence], episode_id: str, *, per_event: int = 1200,
                 total: int = 3600) -> tuple[tuple[str, str], ...]:
    """Bounded excerpts of the cited events: each event's units that share the most words with the claim,
    kept in their original order."""
    claim_words = set(words_of(claim))
    result: list[tuple[str, str]] = []
    budget = total
    for item in evidence:
        if budget <= 0:
            break
        ranked = sorted(range(len(item.units)), key=lambda i: (-len(claim_words & set(words_of(item.units[i]))), i))
        chosen, used = [], 0
        limit = min(per_event, budget)
        for index in ranked:
            unit = item.units[index][:limit]
            if used + len(unit) + 1 > limit:
                continue
            chosen.append(index)
            used += len(unit) + 1
        text = "\n".join(item.units[i][:limit] for i in sorted(chosen))
        result.append((event_ref(episode_id, item.seq), text))
        budget -= used
    return tuple(result)


# The checker


@dataclass(frozen=True)
class SourceContext:
    """What a candidate may cite and how to read it (built from the journal by the compaction engine)."""

    episode_id: str
    records: Mapping[int, Mapping[str, Any]]
    source_start_seq: int
    compacted_through_seq: int
    lineage: Lineage
    limits: SummaryLimits
    blobs: NamespacedBlobs | None = None
    catalog_handles: frozenset[str] = frozenset()


@dataclass(frozen=True)
class EntryResult:
    """One entry's verdict (the journal's ``entry_results`` item)."""

    entry_path: str
    entry_key: str
    verdict: str
    reason: str
    src: tuple[str, ...]
    matched_literals: tuple[str, ...] = ()
    missing_literals: tuple[str, ...] = ()
    judge: dict[str, Any] | None = None

    @property
    def retained(self) -> bool:
        return self.verdict in RETAINED_VERDICTS

    def record(self) -> dict[str, Any]:
        return {
            "entry_path": self.entry_path, "entry_key": self.entry_key, "verdict": self.verdict, "reason": self.reason,
            "src": list(self.src), "matched_literals": list(self.matched_literals),
            "missing_literals": list(self.missing_literals), "judge": self.judge,
        }

    def with_verdict(self, verdict: str, reason: str) -> EntryResult:
        return EntryResult(self.entry_path, self.entry_key, verdict, reason, self.src, self.matched_literals,
                           self.missing_literals, self.judge)


@dataclass
class CheckReport:
    entries: list[SummaryEntry]
    results: list[EntryResult]
    answers: list[JudgeAnswer] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)

    def retained(self) -> list[SummaryEntry]:
        return [entry for entry, result in zip(self.entries, self.results) if result.retained]


def _src_record(src: Sequence[Any]) -> tuple[str, ...]:
    return tuple((ref if isinstance(ref, str) else json.dumps(ref))[:MAX_REF_CHARS] for ref in list(src)[:16])


class SourceChecker:
    """Runs the stages for one candidate. ``judge_submit(fn, request) -> Future`` fans judge calls out
    (in candidate order); ``cpu_submit(fn, *args) -> Future`` moves lexical checks to a shared CPU pool."""

    def __init__(
        self,
        mode: str = "full",
        judge: Judge | None = None,
        *,
        judge_submit: Callable[..., Future[Any]] | None = None,
        cpu_submit: Callable[..., Future[Any]] | None = None,
        min_overlap: float = 0.5,
        excerpt_chars: int = 1200,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        if mode not in CHECK_MODES:
            raise ValueError(f"check mode must be one of {CHECK_MODES}")
        self.mode = mode
        self.judge = judge if mode == "full" else None
        self.judge_submit = judge_submit
        self.cpu_submit = cpu_submit
        self.min_overlap = min_overlap
        self.excerpt_chars = excerpt_chars
        self._clock = clock

    # Stage 1

    def _ref_problem(self, ref: Any, context: SourceContext, authorized: frozenset[int]) -> tuple[str, int | None]:
        parsed = parse_ref(ref)
        if parsed is None:
            return "malformed_ref", None
        episode, seq = parsed
        if episode != context.episode_id:
            return "wrong_episode", seq
        record = context.records.get(seq)
        if record is None:
            return "unknown_ref", seq
        if seq > context.compacted_through_seq:
            return "ref_outside_range", seq
        if record.get("event") not in EVIDENCE_EVENTS:
            return "non_evidence_ref", seq
        if record.get("event") == "compaction" and context.lineage.compaction(seq) is None:
            return "not_in_lineage", seq
        if REDACTED in json.dumps(record, ensure_ascii=False):
            return "redacted_ref", seq
        if seq != CHARTER_SEQ and not context.source_start_seq <= seq <= context.compacted_through_seq and seq not in authorized:
            return "ref_outside_range", seq
        return "", seq

    def _structural(self, entry: SummaryEntry, context: SourceContext, counts: Counter[str],
                    authorized: frozenset[int]) -> tuple[EntryResult | None, list[int]]:
        def result(verdict: str, reason: str) -> EntryResult:
            return EntryResult(entry.path, entry.key_sha256(), verdict, reason, _src_record(entry.src))

        limits = context.limits
        if entry.section != "goal":
            counts[entry.section] += 1
            if counts[entry.section] > limits.max_entries[entry.section]:
                return result(OVER_LIMIT, "too_many_entries"), []
        for name, text in entry.text_fields().items():
            if len(text) > limits.chars_for(entry.section, name):
                return result(OVER_LIMIT, "text_too_long"), []
        src = list(entry.src)
        if not src:
            return result(UNCITED, "uncited"), []
        if len(src) > limits.max_src:
            return result(OVER_LIMIT, "too_many_refs"), []
        if len(set(map(str, src))) != len(src):
            return result(INVALID_REF, "duplicate_ref"), []
        seqs = []
        for ref in src:
            problem, seq = self._ref_problem(ref, context, authorized)
            if problem:
                return result(INVALID_REF, problem), []
            assert seq is not None
            seqs.append(seq)
        if entry.section == "goal" and CHARTER_SEQ not in seqs:
            return result(UNSUPPORTED, "goal_not_in_charter"), []
        if entry.section == "handles":
            problem = self._handle_problem(entry, context)
            if problem:
                return result(INVALID_REF, problem), []
        cites_compaction = any(context.lineage.compaction(seq) is not None for seq in seqs)
        if cites_compaction and entry.key_sha256() in context.lineage.rejected_keys:
            return result(UNSUPPORTED, "rejected_in_lineage"), []
        if cites_compaction and entry.factual and entry.field_keys() & context.lineage.plan_text_keys():
            return result(UNSUPPORTED, "plan_promoted_to_fact"), []
        return None, seqs

    @staticmethod
    def _handle_problem(entry: SummaryEntry, context: SourceContext) -> str:
        handle = entry.value.get("blob")
        if not isinstance(handle, str) or not _HANDLE.fullmatch(handle):
            return "unknown_handle"
        if handle not in context.catalog_handles:
            return "handle_outside_catalog"
        if context.blobs is None:
            return "unknown_handle"
        try:
            record = context.blobs.verify(handle)
        except BlobError:
            return "unknown_handle"
        start, end = entry.value.get("range_start"), entry.value.get("range_end")
        if (start is None) != (end is None):
            return "invalid_range"
        if start is not None:
            if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
                return "invalid_range"
            if not 0 <= start < end:
                return "invalid_range"
            if end > record.byte_length:
                return "range_outside_object"
        return ""

    def _evidence(self, seqs: Sequence[int], context: SourceContext, cache: dict[int, EventEvidence]) -> list[EventEvidence]:
        raw: set[int] = set()
        for seq in seqs:
            if context.lineage.compaction(seq) is not None:
                raw |= context.lineage.expand(seq)
            else:
                raw.add(seq)
        found = []
        for seq in sorted(raw):
            record = context.records.get(seq)
            if record is None or record.get("event") not in EVIDENCE_EVENTS or record.get("event") == "compaction":
                continue
            if seq not in cache:
                cache[seq] = evidence_of(record, context.records)
            found.append(cache[seq])
        return found

    def check(self, value: Mapping[str, Any], context: SourceContext, *, candidate_sha256: str, owner: str = "") -> CheckReport:
        started = self._clock()
        entries = summary_entries(value)
        results: list[EntryResult | None] = [None] * len(entries)
        seqs_of: dict[int, list[int]] = {}
        counts: Counter[str] = Counter()
        authorized = context.lineage.carried_refs()
        for index, entry in enumerate(entries):
            rejected, seqs = self._structural(entry, context, counts, authorized)
            if rejected is not None:
                results[index] = rejected
            else:
                seqs_of[index] = seqs
        # Duplicates (the first copy stays) and state keys with more than one value (none stays).
        seen: set[str] = set()
        by_key: dict[str, list[int]] = {}
        for index in sorted(seqs_of):
            entry = entries[index]
            if entry.content_key() in seen:
                results[index] = EntryResult(entry.path, entry.key_sha256(), DUPLICATE, "duplicate_entry", _src_record(entry.src))
                del seqs_of[index]
                continue
            seen.add(entry.content_key())
            if entry.section == "state":
                by_key.setdefault(" ".join(str(entry.value.get("key", "")).lower().split()), []).append(index)
        for indexes in by_key.values():
            if len({" ".join(str(entries[i].value.get("value", "")).lower().split()) for i in indexes}) > 1:
                for index in indexes:
                    entry = entries[index]
                    results[index] = EntryResult(entry.path, entry.key_sha256(), CONTRADICTORY, "contradictory_key",
                                                 _src_record(entry.src))
                    seqs_of.pop(index, None)
        structural_done = self._clock()
        cache: dict[int, EventEvidence] = {}
        evidence = {index: self._evidence(seqs, context, cache) for index, seqs in seqs_of.items()}
        if self.mode == "structural":
            for index in seqs_of:
                entry = entries[index]
                results[index] = EntryResult(entry.path, entry.key_sha256(), UNCHECKED, "structural_only", _src_record(entry.src))
            return CheckReport(entries, [r for r in results if r is not None], [], {
                "structural_ms": (structural_done - started) * 1000.0, "lexical_ms": 0.0, "judge_ms": 0.0})
        # Stage 2: lexical, in candidate order (possibly on the shared CPU pool).
        order = sorted(seqs_of)
        parts = {i: entries[i].claim_parts() for i in order}
        if self.cpu_submit is not None:
            futures = [self.cpu_submit(lexical_task, *parts[i], evidence[i], self.min_overlap) for i in order]
            lexical = [future.result() for future in futures]
        else:
            lexical = [lexical_check(parts[i][1], evidence[i], label=parts[i][0], min_overlap=self.min_overlap)
                       for i in order]
        lexical_done = self._clock()
        unsettled: list[tuple[int, LexicalResult]] = []
        for index, outcome in zip(order, lexical):
            entry = entries[index]
            if not evidence[index]:
                outcome = LexicalResult("unsupported", "no_evidence")
            elif entry.section == "handles" and outcome.status != "unsupported":
                # The handle never shares a unit with its description: it must appear in a cited event on its own.
                handle = str(entry.value.get("blob"))
                if not any(handle in unit for item in evidence[index] for unit in item.units):
                    outcome = LexicalResult("unsupported", "missing_literal", outcome.matched, (handle[:MAX_LITERAL_CHARS],))
            base = EntryResult(entry.path, entry.key_sha256(), SUPPORTED, outcome.reason, _src_record(entry.src),
                               outcome.matched, outcome.missing)
            if outcome.status == "supported":
                results[index] = base
            elif outcome.status == "unsupported":
                results[index] = base.with_verdict(UNSUPPORTED, outcome.reason)
            else:
                results[index] = base
                unsettled.append((index, outcome))
        # Stage 3: one judge question per unsettled entry, fanned out, read back in candidate order.
        answers: list[JudgeAnswer] = []
        if unsettled and self.judge is None:
            for index, _ in unsettled:
                results[index] = results[index].with_verdict(UNSUPPORTED, "judge_disabled")  # type: ignore[union-attr]
        elif unsettled:
            requests = [JudgeRequest(entries[i].path, entries[i].claim(),
                                     excerpts_for(entries[i].claim(), evidence[i], context.episode_id,
                                                  per_event=self.excerpt_chars, total=3 * self.excerpt_chars),
                                     candidate_sha256, owner) for i, _ in unsettled]
            answers = self._ask(requests)
            for (index, _), answer in zip(unsettled, answers):
                current = results[index]
                assert current is not None
                judged = EntryResult(current.entry_path, current.entry_key, SUPPORTED, "judge_yes", current.src,
                                     current.matched_literals, current.missing_literals, answer.record())
                if answer.status == "ok" and answer.answer == "yes":
                    results[index] = judged
                elif answer.status == "ok":
                    results[index] = judged.with_verdict(UNSUPPORTED, "judge_no")
                elif answer.status == "unavailable":
                    results[index] = judged.with_verdict(JUDGE_UNAVAILABLE, "judge_unavailable")
                else:
                    results[index] = judged.with_verdict(UNSUPPORTED, f"judge_{answer.status}")
        finished = self._clock()
        return CheckReport(entries, [r for r in results if r is not None], answers, {
            "structural_ms": (structural_done - started) * 1000.0, "lexical_ms": (lexical_done - structural_done) * 1000.0,
            "judge_ms": (finished - lexical_done) * 1000.0,
        })

    def _ask(self, requests: Sequence[JudgeRequest]) -> list[JudgeAnswer]:
        assert self.judge is not None
        judge = self.judge

        def ask(request: JudgeRequest) -> JudgeAnswer:
            try:
                return judge.judge(request)
            except ReplayMismatch:  # a recorded judge that was asked something new: the replay fails
                raise
            except Exception:  # an unavailable judge rejects the entry; it never becomes a fact
                return JudgeAnswer(None, "unavailable")

        if self.judge_submit is None:
            return [ask(request) for request in requests]
        futures = [self.judge_submit(ask, request) for request in requests]
        return [future.result() for future in futures]


def catalog_handles(records: Iterable[Mapping[str, Any]], through: int) -> frozenset[str]:
    """Every blob handle this episode's journal produced at or before ``through``."""
    return frozenset(part["handle"] for record in records
                     if record.get("event") == "observation_shaped" and int(record["seq"]) <= through
                     for part in record.get("blob_parts") or ())


__all__ = [
    "BUDGET_DROPPED", "CHARTER_SEQ", "CHECK_MODES", "CONTRADICTORY", "CheckReport", "DUPLICATE", "EVIDENCE_EVENTS",
    "EntryResult", "EventEvidence", "INVALID_REF", "JUDGE_STATUSES", "JUDGE_UNAVAILABLE", "Judge", "JudgeAnswer",
    "JudgeRequest", "LACKS_SUPPORT", "LexicalResult", "Literal", "OVER_LIMIT", "RETAINED_VERDICTS", "SUPPORTED",
    "SourceChecker", "SourceContext", "UNCHECKED", "UNCITED", "UNSUPPORTED", "VERDICTS", "catalog_handles",
    "content_words", "critical_literals", "event_ref", "evidence_of", "excerpts_for", "json_units", "judge_metrics",
    "lexical_check", "lexical_task", "negated", "parse_ref", "text_units",
]
