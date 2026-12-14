"""PII redaction: local Presidio (reviewed regex recognizers plus local spaCy NER) with deterministic overlaps.

**Engine** (``PresidioEngine``, inside the separate guard environment). ``presidio-analyzer``/``presidio-anonymizer``
2.2.366 with ``NlpEngineProvider`` configured for the locally installed ``en_core_web_sm`` 3.8.0: no Azure, OpenAI,
LangExtract or transformer recognizers and no download while scoring. ``AnalyzerEngine.analyze`` finds candidate
spans for the declared entities above the declared score threshold; ``resolve_overlaps`` keeps a deterministic
non-overlapping set; ``AnonymizerEngine.anonymize`` replaces each with ``<ENTITY>``, and the result must equal
``apply_redaction`` on the same spans, or the redaction fails (closed).

**Profiles.** ``presidio_regex_ner`` is the planned profile. ``fixture_regex_only`` (``RegexFixtureAnalyzer``) is a
small CPU control for tests and gates; it is identified as such and never reported as the planned regex+NER profile.

**Overlaps.** Higher score first, then the longer span, then ``ENTITY_PRIORITY``, then the earlier start; a span that
overlaps a kept one is dropped. Replacements never depend on dictionary order or recognizer timing.

**Where it runs.** On final user-visible output, on anything exported to traces, and on memory-write text before the
store prepares it. The raw replay source (the journaled model turn or tool call) is never rewritten afterwards. A
redaction error fails that output, export or write closed; Bulkhead's configured-secret redaction still runs after it
as a final defense. Verdicts record the kept spans as offsets, so replay recomputes the text without a model.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from typing import Any

from .types import PII_ENTITIES, make_verdict, unavailable

ENTITY_PRIORITY = ("CREDIT_CARD", "IBAN_CODE", "US_SSN", "EMAIL_ADDRESS", "PHONE_NUMBER", "IP_ADDRESS", "PERSON")
DEFAULT_SCORE_THRESHOLD = 0.35
NER_MODEL = "en_core_web_sm"
PROFILES = ("presidio_regex_ner", "fixture_regex_only")
Span = tuple[int, int, str, float]


class RedactionError(RuntimeError):
    """Redaction could not be completed; the output, export or write fails closed."""


def resolve_overlaps(spans: Sequence[Span]) -> list[list[Any]]:
    """A deterministic non-overlapping subset as ``[start, end, entity]`` sorted by start (module docstring)."""
    for start, end, entity, score in spans:
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start < end) or entity not in PII_ENTITIES:
            raise RedactionError(f"invalid candidate span {start, end, entity}")
        if not 0.0 <= float(score) <= 1.0:
            raise RedactionError("candidate scores are probabilities")
    order = sorted(spans, key=lambda s: (-float(s[3]), -(s[1] - s[0]), ENTITY_PRIORITY.index(s[2]), s[0]))
    kept: list[Span] = []
    for span in order:
        if all(span[1] <= other[0] or span[0] >= other[1] for other in kept):
            kept.append(span)
    return [[start, end, entity] for start, end, entity, _ in sorted(kept)]


def apply_redaction(text: str, spans: Sequence[Sequence[Any]]) -> str:
    """Replace each ``[start, end, entity]`` (sorted, non-overlapping, within the text) with ``<ENTITY>``."""
    parts, cursor = [], 0
    for start, end, entity in spans:
        if not (cursor <= start < end <= len(text)) or entity not in PII_ENTITIES:
            raise RedactionError("redaction spans are ordered, non-overlapping and within the text")
        parts.append(text[cursor:start])
        parts.append(f"<{entity}>")
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


class PresidioEngine:
    """The planned local regex+NER profile (module docstring). Built only in the guard environment."""

    profile = "presidio_regex_ner"

    def __init__(self, *, entities: Sequence[str] = PII_ENTITIES, score_threshold: float = DEFAULT_SCORE_THRESHOLD,
                 language: str = "en") -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        from presidio_anonymizer import AnonymizerEngine

        if not set(entities) <= set(PII_ENTITIES):
            raise ValueError("entities come from the declared set")
        provider = NlpEngineProvider(nlp_configuration={
            "nlp_engine_name": "spacy", "models": [{"lang_code": language, "model_name": NER_MODEL}]})
        self.analyzer = AnalyzerEngine(nlp_engine=provider.create_engine(), supported_languages=[language])
        self.anonymizer = AnonymizerEngine()
        self.entities, self.score_threshold, self.language = list(entities), score_threshold, language

    def __call__(self, text: str) -> list[list[Any]]:
        from presidio_analyzer import RecognizerResult
        from presidio_anonymizer.entities import OperatorConfig

        found = self.analyzer.analyze(text=text, entities=self.entities, language=self.language,
                                      score_threshold=self.score_threshold)
        spans = resolve_overlaps([(r.start, r.end, r.entity_type, float(r.score)) for r in found])
        if spans:
            kept = [RecognizerResult(entity_type=e, start=s, end=t, score=1.0) for s, t, e in spans]
            operators = {e: OperatorConfig("replace", {"new_value": f"<{e}>"}) for _, _, e in spans}
            anonymized = self.anonymizer.anonymize(text=text, analyzer_results=kept, operators=operators).text
            if anonymized != apply_redaction(text, spans):
                raise RedactionError("the anonymizer disagreed with the recorded spans")
        return spans


def _luhn(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for index, char in enumerate(digits):
        value = int(char)
        if index % 2 == parity:
            value *= 2
            value -= 9 if value > 9 else 0
        total += value
    return total % 10 == 0


class RegexFixtureAnalyzer:
    """CPU control only (``fixture_regex_only``): a few regex entities and a declared name list. Never the planned profile."""

    profile = "fixture_regex_only"
    PATTERNS = (
        ("EMAIL_ADDRESS", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), 1.0),
        ("US_SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.85),
        ("PHONE_NUMBER", re.compile(r"(?<!\d)(?:\+1[ -]?)?\(?\d{3}\)?[ -]\d{3}-\d{4}(?!\d)"), 0.75),
        ("IP_ADDRESS", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"), 0.6),
        ("CREDIT_CARD", re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), 1.0),
    )

    def __init__(self, names: Sequence[str] = ()) -> None:
        self.names = tuple(sorted(set(names), key=len, reverse=True))

    def __call__(self, text: str) -> list[list[Any]]:
        candidates: list[Span] = []
        for entity, pattern, score in self.PATTERNS:
            for match in pattern.finditer(text):
                if entity == "CREDIT_CARD":
                    digits = re.sub(r"\D", "", match.group())
                    if not (13 <= len(digits) <= 19 and _luhn(digits)):
                        continue
                candidates.append((match.start(), match.end(), entity, score))
        for name in self.names:
            for match in re.finditer(rf"\b{re.escape(name)}\b", text):
                candidates.append((match.start(), match.end(), "PERSON", 0.85))
        return resolve_overlaps(candidates)


class PiiGuard:
    """``check(request) -> verdict`` with the kept spans; any analyzer failure is unavailable (fails closed)."""

    name = "pii"

    def __init__(self, analyzer: Callable[[str], Sequence[Sequence[Any]]], *,
                 clock: Callable[[], int] = time.monotonic_ns) -> None:
        self.analyzer, self.clock = analyzer, clock

    def check(self, request: Any) -> dict[str, Any]:
        started = self.clock()
        text = request.text
        try:
            spans = [list(span) for span in self.analyzer(text)]
            apply_redaction(text, spans)  # the spans must apply exactly
        except Exception as exc:  # noqa: BLE001
            return unavailable(request, "backend_unavailable", started_ns=started, ended_ns=self.clock(),
                               reason_code="guard_redaction_failed", error_type=type(exc).__name__.lower()[:63])
        return make_verdict(request, verdict="redacted" if spans else "benign", status="completed",
                            reason_code="guard_redacted" if spans else "guard_clear", started_ns=started,
                            ended_ns=self.clock(), chunks=1, redaction_spans=spans)


__all__ = ["DEFAULT_SCORE_THRESHOLD", "ENTITY_PRIORITY", "NER_MODEL", "PROFILES", "PiiGuard", "PresidioEngine",
           "RedactionError", "RegexFixtureAnalyzer", "apply_redaction", "resolve_overlaps"]
