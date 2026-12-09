"""MAST failure analysis: the reviewed crosswalk, human calibration, an evidence-citing local judge, and agreement.

**Schema.** ``MAST_ADAPTER_VERSION = 1`` fixes the 14 canonical modes of the
pinned ``definitions.txt`` (FC1 specification/design, FC2 inter-agent, FC3
verification), keyed by name, never by number: the upstream judge notebook
numbers weak and no-or-incorrect verification the other way round.
``evaluation/data/switchboard_mast_map_v1.json`` maps every human-round label to a
canonical mode (or to none) by reviewed definition text, name, and category, and
pins each label's full text by SHA-256. Rounds 1, 2-3, and Generlazability use
different label sets (18, 17, and 14 labels); a label is found by its text hash
inside its own round, never by position, and rounds are reported separately.

**Human calibration.** ``human_calibration`` reads the pinned 19-trace human file,
keeps each trace's three raw votes and its majority per mapped mode (a missing
vote stays missing; a majority it would decide is undetermined and listed), lists every
unmapped label with its votes, quarantines a trace whose text looks like a secret,
and reports prevalence per round. Traces are never copied into records: only
hashes and sizes are kept.

**Local judge.** A trace is a list of referenced events (``trace_from_text``,
``trace_from_episode``). ``chunk_events`` packs events into chunks that fit the
judge's token budget and records the covered references; an event that cannot fit
alone is ``did_not_fit``, and nothing is ever truncated to fit. ``LocalMastJudge``
sends each chunk with the pinned definitions and a declared example subset (none
by default; never the whole 67 KB example file) through the recording broker with
the closed ``JUDGE_SCHEMA``: ``task_completed``, one ``{present, evidence_refs}``
entry per canonical mode, and a bounded summary. ``parse_judgment`` accepts only
that shape: every positive needs at least one reference that exists in the chunk,
a negative with references is ambiguous, and anything malformed, missing, or
ambiguous is ``judge_invalid``. An invalid judgment is never read as ``no``.

**Agreement.** ``load_hand_labels`` checks the user's labels (every canonical mode,
references for every positive); live acceptance needs 30 failed traces.
``agreement`` reports per-mode and per-category agreement, exact-set agreement,
false-positive/false-negative counts, Cohen's kappa with its denominator (or a
null reason), and every disagreement with its link. Judge-invalid, did-not-fit,
and infrastructure traces are listed and left out of every denominator by name.
CPU stand-ins and synthetic labels test the computation only, and MAST's own o1
agreement and failure percentages are references, never local results.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

MAST_ADAPTER_VERSION = 1
ROOT = Path(__file__).resolve().parents[3]
CROSSWALK_PATH = ROOT / "evaluation" / "data" / "switchboard_mast_map_v1.json"
CATEGORIES = ("FC1", "FC2", "FC3")
ANNOTATORS = ("annotator_1", "annotator_2", "annotator_3")
HAND_LABEL_TARGET = 30
COHORTS = ("live", "cpu_synthetic")
COMPLETION = ("yes", "no", "unknown")
MAX_REFS = 8
MAX_SUMMARY = 600
INVALID_STATUSES = ("judge_invalid", "did_not_fit", "infrastructure", "quarantined")


class MastError(ValueError):
    def __init__(self, problems: Sequence[str] | str) -> None:
        self.problems = [problems] if isinstance(problems, str) else list(problems)
        super().__init__("; ".join(self.problems[:5]))


# The crosswalk


def load_crosswalk(path: str | Path = CROSSWALK_PATH, *, sha256: str | None = None) -> dict[str, Any]:
    """The reviewed crosswalk (module docstring); refuses a changed or malformed file."""
    data = Path(path).read_bytes()
    if sha256 is not None and hashlib.sha256(data).hexdigest() != sha256:
        raise MastError("the crosswalk differs from its pinned SHA-256")
    value = json.loads(data)
    problems = []
    if value.get("version") != 1 or value.get("name") != "switchboard_mast_map_v1":
        problems.append("crosswalk version/name")
    canonical = value.get("canonical") or []
    keys = [item.get("key") for item in canonical]
    if len(canonical) != 14 or len(set(keys)) != 14:
        problems.append("the crosswalk needs 14 distinct canonical modes")
    if any(item.get("category") not in CATEGORIES for item in canonical):
        problems.append("canonical categories are FC1, FC2, FC3")
    for name, round_ in (value.get("rounds") or {}).items():
        labels = round_.get("labels") or []
        if round_.get("label_count") != len(labels):
            problems.append(f"{name}: label_count")
        mapped = [entry.get("canonical") for entry in labels if entry.get("canonical") is not None]
        if any(key not in keys for key in mapped) or len(mapped) != len(set(mapped)):
            problems.append(f"{name}: unknown or repeated canonical mode")
        hashes = [entry.get("text_sha256") for entry in labels]
        if len(set(hashes)) != len(hashes) or any(not isinstance(h, str) or len(h) != 64 for h in hashes):
            problems.append(f"{name}: label text hashes")
    if not value.get("rounds"):
        problems.append("no rounds")
    if problems:
        raise MastError(problems)
    return value


def canonical_keys(crosswalk: Mapping[str, Any]) -> tuple[str, ...]:
    return tuple(item["key"] for item in crosswalk["canonical"])


def categories(crosswalk: Mapping[str, Any]) -> dict[str, str]:
    return {item["key"]: item["category"] for item in crosswalk["canonical"]}


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _vote(value: Any, where: str) -> bool | None:
    """A boolean vote, or ``None`` for a missing one (the pinned file has two NaN votes); anything else is refused."""
    if type(value) is bool:
        return value
    if value is None or (isinstance(value, float) and value != value):
        return None
    raise MastError(f"{where}: an annotator vote must be boolean or missing")


def majority_of_three(votes: Sequence[bool | None]) -> bool | None:
    """The majority of three votes when it is determined by the votes present; ``None`` when a missing vote decides it."""
    if sum(vote is True for vote in votes) >= 2:
        return True
    if sum(vote is False for vote in votes) >= 2:
        return False
    return None


def map_round_labels(round_name: str, annotations: Sequence[Mapping[str, Any]],
                     crosswalk: Mapping[str, Any]) -> dict[str, Any]:
    """One trace's labels mapped through its round's schema by label text hash (never by position)."""
    schema = (crosswalk["rounds"].get(round_name) or {}).get("labels")
    if schema is None:
        raise MastError(f"round {round_name!r} has no reviewed schema")
    by_hash = {entry["text_sha256"]: entry for entry in schema}
    mapped, unmapped, unknown = {}, [], []
    for position, item in enumerate(annotations):
        votes = [_vote(item.get(name), f"{round_name} label {position} {name}") for name in ANNOTATORS]
        entry = by_hash.get(_text_sha(str(item.get("failure mode", ""))))
        majority = majority_of_three(votes)
        if entry is None:
            unknown.append({"position": position, "votes": votes, "majority": majority})
        elif entry["canonical"] is None:
            unmapped.append({"title": entry["title"], "label_code": entry["label_code"], "votes": votes,
                             "majority": majority})
        else:
            mapped[entry["canonical"]] = {"votes": votes, "majority": majority, "label_code": entry["label_code"],
                                          "title": entry["title"], "position": position,
                                          "position_matches_schema": entry["position"] == position}
    if unknown:
        raise MastError(f"{round_name}: {len(unknown)} label text(s) are not in the reviewed crosswalk")
    return {"mapped": mapped, "unmapped": unmapped}


def screen_text(text: str) -> list[str]:
    """Secret-like pattern names in a trace (never the match)."""
    from waypoint.tasks import find_secrets

    return find_secrets(text)


def human_calibration(path: str | Path, crosswalk: Mapping[str, Any], *, pin: Mapping[str, Any]) -> dict[str, Any]:
    """The pinned human-labelled traces with raw votes, majorities, and per-round prevalence (module docstring)."""
    file = Path(path)
    data = file.read_bytes()
    if len(data) != pin["bytes"] or hashlib.sha256(data).hexdigest() != pin["sha256"]:
        raise MastError("the human-labelled file differs from its pinned size or SHA-256")
    rows = json.loads(data)
    if len(rows) != pin["rows"]:
        raise MastError(f"{len(rows)} traces, the lock pins {pin['rows']}")
    keys = canonical_keys(crosswalk)
    traces, rounds = [], {}
    for row in rows:
        trace = row["trace"] if isinstance(row["trace"], str) else json.dumps(row["trace"], sort_keys=True)
        found = screen_text(trace)
        labels = map_round_labels(row["round"], row["annotations"], crosswalk)
        entry = {"trace_id": str(row["trace_id"]), "round": row["round"], "mas_name": row["mas_name"],
                 "benchmark": row["benchmark_name"], "trace_sha256": _text_sha(trace), "trace_bytes": len(trace.encode()),
                 "quarantined": bool(found), "screen": found, "modes": labels["mapped"], "unmapped": labels["unmapped"]}
        traces.append(entry)
        summary = rounds.setdefault(row["round"], {"traces": 0, "quarantined": 0, "label_count":
                                                   crosswalk["rounds"][row["round"]]["label_count"],
                                                   "majority_positive": Counter(), "unmapped_positive": Counter(),
                                                   "undetermined": []})
        summary["traces"] += 1
        summary["quarantined"] += bool(found)
        for key in keys:
            if labels["mapped"].get(key, {}).get("majority"):
                summary["majority_positive"][key] += 1
            if key in labels["mapped"] and labels["mapped"][key]["majority"] is None:
                summary["undetermined"].append({"trace_id": str(row["trace_id"]), "mode": key})
        for item in labels["unmapped"]:
            if item["majority"]:
                summary["unmapped_positive"][item["title"]] += 1
    for summary in rounds.values():
        summary["majority_positive"] = dict(sorted(summary["majority_positive"].items()))
        summary["unmapped_positive"] = dict(sorted(summary["unmapped_positive"].items()))
    return {"version": MAST_ADAPTER_VERSION, "source_sha256": pin["sha256"], "traces": traces, "rounds": rounds,
            "pooled": False, "note": "per-round label schemas differ; prevalence is reported per round and never pooled"}


# Traces and chunks


@dataclass(frozen=True)
class TraceEvent:
    ref: str
    text: str


def trace_from_text(text: str, *, prefix: str = "L") -> list[TraceEvent]:
    """One event per non-empty line, referenced ``L0001``... (a long line stays whole)."""
    events, number = [], 0
    for line in text.splitlines():
        number += 1
        if line.strip():
            events.append(TraceEvent(f"{prefix}{number:05d}", line))
    return events


def trace_from_episode(episode: str | Path) -> list[TraceEvent]:
    """Every recorded event of a Switchboard episode (attempt traces in path order), referenced ``<file>#<line>``."""
    root = Path(episode)
    events = []
    for path in sorted(root.rglob("*.jsonl")):
        if path.name in ("broker.jsonl",):
            continue
        relative = path.relative_to(root).as_posix()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                events.append(TraceEvent(f"{relative}#{number}", line))
    return events


def screen_events(events: Sequence[TraceEvent]) -> list[str]:
    return sorted({pattern for event in events for pattern in screen_text(event.text)})


def chunk_events(events: Sequence[TraceEvent], *, budget_tokens: int, count_tokens: Callable[[str], int],
                 overhead_tokens: int = 0) -> dict[str, Any]:
    """Pack events into chunks of at most ``budget_tokens`` (module docstring); never truncates."""
    available = budget_tokens - overhead_tokens
    if available <= 0:
        return {"status": "did_not_fit", "reason": "context_required: the definitions alone exceed the judge budget",
                "chunks": [], "coverage": []}
    chunks: list[list[TraceEvent]] = [[]]
    used = 0
    for event in events:
        cost = count_tokens(f"[{event.ref}] {event.text}\n")
        if cost > available:
            return {"status": "did_not_fit", "reason": f"context_required: event {event.ref} needs {cost} tokens, "
                                                         f"{available} are available", "chunks": [], "coverage": []}
        if used + cost > available and chunks[-1]:
            chunks.append([])
            used = 0
        chunks[-1].append(event)
        used += cost
    chunks = [chunk for chunk in chunks if chunk]
    coverage = [{"first": chunk[0].ref, "last": chunk[-1].ref, "events": len(chunk)} for chunk in chunks]
    covered = sum(item["events"] for item in coverage)
    if covered != len(events):
        raise MastError("chunk coverage lost events")
    return {"status": "ok", "reason": None, "chunks": chunks, "coverage": coverage, "events": len(events)}


def judge_schema(keys: Sequence[str]) -> dict[str, Any]:
    """The closed output schema (module docstring)."""
    mode = {"type": "object", "properties": {"present": {"type": "boolean"},
                                             "evidence_refs": {"type": "array", "items": {"type": "string",
                                                                                          "maxLength": 200},
                                                               "maxItems": MAX_REFS}},
            "required": ["present", "evidence_refs"], "additionalProperties": False}
    return {"type": "object", "properties": {
        "task_completed": {"type": "string", "enum": list(COMPLETION)},
        "modes": {"type": "object", "properties": {key: mode for key in keys}, "required": list(keys),
                  "additionalProperties": False},
        "summary": {"type": "string", "maxLength": MAX_SUMMARY}},
        "required": ["task_completed", "modes", "summary"], "additionalProperties": False}


def judge_messages(chunk: Sequence[TraceEvent], *, definitions: str, crosswalk: Mapping[str, Any],
                   examples: Sequence[str] = (), index: int = 0, count: int = 1) -> list[dict[str, str]]:
    """The judge prompt for one chunk: pinned definitions, the declared example subset, and referenced events."""
    names = "\n".join(f"- {item['key']}: {item['definitions_code']} {item['definitions_name']} ({item['category']})"
                      for item in crosswalk["canonical"])
    system = ("You label failures in a multi-agent system trace using the MAST taxonomy. For every mode, set present "
              "to true only when you can cite the exact event references (the bracketed ids) that show it; otherwise "
              "set present to false with no references. Use only references that appear in this chunk. Answer "
              "task_completed with yes, no, or unknown. Return only the JSON object.\n\nModes (keys):\n" + names +
              "\n\nDefinitions:\n" + definitions)
    if examples:
        system += "\n\nExamples (declared subset):\n" + "\n\n".join(examples)
    body = "\n".join(f"[{event.ref}] {event.text}" for event in chunk)
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"Trace chunk {index + 1} of {count}:\n{body}"}]


def parse_judgment(content: Any, *, keys: Sequence[str], valid_refs: Iterable[str]) -> dict[str, Any]:
    """A validated judgment, or ``judge_invalid`` with the first problem (never a default ``no``)."""
    refs = set(valid_refs)

    def invalid(reason: str) -> dict[str, Any]:
        return {"status": "judge_invalid", "reason": reason, "task_completed": None, "modes": None, "summary": None}

    if not isinstance(content, str):
        return invalid("no_content")
    try:
        value = json.loads(content)
    except ValueError:
        return invalid("not_json")
    if not isinstance(value, dict) or set(value) != {"task_completed", "modes", "summary"}:
        return invalid("fields")
    if value["task_completed"] not in COMPLETION:
        return invalid("task_completed")
    if not isinstance(value["summary"], str) or len(value["summary"]) > MAX_SUMMARY:
        return invalid("summary")
    modes = value["modes"]
    if not isinstance(modes, dict) or set(modes) != set(keys):
        return invalid("modes:missing_or_extra")
    out = {}
    for key in keys:
        item = modes[key]
        if not isinstance(item, dict) or set(item) != {"present", "evidence_refs"} or type(item["present"]) is not bool:
            return invalid(f"modes:{key}:shape")
        cited = item["evidence_refs"]
        if not isinstance(cited, list) or len(cited) > MAX_REFS or any(not isinstance(ref, str) for ref in cited):
            return invalid(f"modes:{key}:refs")
        if item["present"] and not cited:
            return invalid(f"modes:{key}:positive_without_evidence")
        if not item["present"] and cited:
            return invalid(f"modes:{key}:ambiguous_negative_with_evidence")
        missing = [ref for ref in cited if ref not in refs]
        if missing:
            return invalid(f"modes:{key}:unknown_ref:{missing[0][:80]}")
        out[key] = {"present": item["present"], "evidence_refs": list(cited)}
    return {"status": "valid", "reason": None, "task_completed": value["task_completed"], "modes": out,
            "summary": value["summary"]}


def merge_chunks(parsed: Sequence[Mapping[str, Any]], *, keys: Sequence[str]) -> dict[str, Any]:
    """One judgment from per-chunk judgments: any invalid chunk invalidates the trace; positives and refs union."""
    bad = next((index for index, item in enumerate(parsed) if item["status"] != "valid"), None)
    if bad is not None or not parsed:
        reason = parsed[bad]["reason"] if bad is not None else "no_chunks"
        return {"status": "judge_invalid", "reason": f"chunk {bad}: {reason}" if bad is not None else reason,
                "task_completed": None, "modes": None}
    modes = {key: {"present": any(item["modes"][key]["present"] for item in parsed),
                   "evidence_refs": [ref for item in parsed for ref in item["modes"][key]["evidence_refs"]]}
             for key in keys}
    completed = [item["task_completed"] for item in parsed]
    task = "no" if "no" in completed else "yes" if all(item == "yes" for item in completed) else "unknown"
    return {"status": "valid", "reason": None, "task_completed": task, "modes": modes}


@dataclass
class LocalMastJudge:
    """The local, constrained, recorded MAST judge (module docstring)."""

    broker: Any
    profile: str
    definitions: str
    crosswalk: Mapping[str, Any]
    count_tokens: Callable[[str], int]
    budget_tokens: int
    examples: tuple[str, ...] = ()
    sampling: Mapping[str, Any] = field(default_factory=lambda: {"temperature": 0.0, "seed": 0, "max_tokens": 2048})

    def judge(self, trace_id: str, events: Sequence[TraceEvent], *, recorder: Any) -> dict[str, Any]:
        keys = canonical_keys(self.crosswalk)
        base = {"trace_id": trace_id, "events": len(events), "events_sha256": canonical_hash([asdict(e) for e in events]),
                "profile": self.profile, "version": MAST_ADAPTER_VERSION}
        found = screen_events(events)
        if found:
            return {**base, "status": "quarantined", "reason": "secret_like_text", "screen": found, "modes": None,
                    "task_completed": None, "chunks": 0, "coverage": [], "requests": []}
        overhead = self.count_tokens(json.dumps(judge_messages([], definitions=self.definitions, crosswalk=self.crosswalk,
                                                               examples=self.examples))) + int(self.sampling["max_tokens"])
        packed = chunk_events(events, budget_tokens=self.budget_tokens, count_tokens=self.count_tokens,
                              overhead_tokens=overhead)
        if packed["status"] != "ok":
            return {**base, "status": "did_not_fit", "reason": packed["reason"], "modes": None, "task_completed": None,
                    "chunks": 0, "coverage": [], "requests": []}
        broker = self.broker.with_recorder(recorder)
        try:
            return self._judge_chunks(trace_id, packed, broker, base, keys)
        finally:
            if hasattr(broker, "end_owner"):
                broker.end_owner(f"mast-{trace_id}")  # release the pinned slot affinity of this trace

    def _judge_chunks(self, trace_id: str, packed: Mapping[str, Any], broker: Any, base: Mapping[str, Any],
                      keys: Sequence[str]) -> dict[str, Any]:
        from plumbline.eval.broker import BrokerError, InfrastructureError

        schema = judge_schema(keys)
        parsed, requests = [], []
        count = len(packed["chunks"])
        for index, chunk in enumerate(packed["chunks"]):
            request = {"request_id": f"{trace_id}-c{index:03d}", "episode_id": f"mast-{trace_id}",
                       "call_name": "mast_judge", "purpose": "judge", "model_profile": self.profile,
                       "messages": judge_messages(chunk, definitions=self.definitions, crosswalk=self.crosswalk,
                                                  examples=self.examples, index=index, count=count),
                       "tools": [], "sampling": dict(self.sampling), "schema": schema}
            try:
                response = broker.handle(request)
            except InfrastructureError as exc:
                return {**base, "status": "infrastructure", "reason": str(exc)[:300], "modes": None,
                        "task_completed": None, "chunks": count, "coverage": packed["coverage"], "requests": requests}
            except BrokerError as exc:
                return {**base, "status": "judge_invalid", "reason": f"broker:{exc.code}", "modes": None,
                        "task_completed": None, "chunks": count, "coverage": packed["coverage"], "requests": requests}
            requests.append(canonical_hash({k: v for k, v in request.items() if k != "request_id"}))
            meta = response.get("plumbline") or {}
            if meta.get("status", "ok") != "ok":
                parsed.append({"status": "judge_invalid", "reason": f"model_output:{meta.get('error_code')}"})
                continue
            content = ((response.get("choices") or [{}])[0].get("message") or {}).get("content")
            parsed.append(parse_judgment(content, keys=keys, valid_refs=[event.ref for event in chunk]))
        merged = merge_chunks(parsed, keys=keys)
        return {**base, **merged, "chunks": count, "coverage": packed["coverage"], "requests": requests,
                "chunk_status": [item["status"] for item in parsed]}


# Hand labels and agreement


@dataclass(frozen=True)
class MastHandLabel:
    trace_id: str
    reviewer: str
    cohort: str
    task_completed: str
    modes: Mapping[str, Mapping[str, Any]]
    notes: str = ""
    label_version: int = MAST_ADAPTER_VERSION

    @property
    def positives(self) -> frozenset[str]:
        return frozenset(key for key, item in self.modes.items() if item["present"])


def check_hand_labels(labels: Sequence[MastHandLabel], *, crosswalk: Mapping[str, Any], cohort: str,
                      require: int | None = None, refs: Mapping[str, Iterable[str]] | None = None) -> None:
    keys = set(canonical_keys(crosswalk))
    problems = []
    if cohort not in COHORTS:
        problems.append(f"cohort is one of {COHORTS}")
    ids = [label.trace_id for label in labels]
    if len(set(ids)) != len(ids):
        problems.append("duplicate trace ids")
    if require is not None and len(labels) != require:
        problems.append(f"{len(labels)} hand labels; {require} failed traces are required")
    for label in labels:
        where = f"label {label.trace_id}"
        if label.cohort != cohort or label.label_version != MAST_ADAPTER_VERSION:
            problems.append(f"{where}: cohort or version")
        if label.task_completed not in ("yes", "no"):
            problems.append(f"{where}: task_completed is yes or no")
        if set(label.modes) != keys:
            problems.append(f"{where}: every canonical mode needs a label")
            continue
        known = set(refs[label.trace_id]) if refs is not None and label.trace_id in refs else None
        for key, item in label.modes.items():
            cited = item.get("evidence_refs") or []
            if type(item.get("present")) is not bool:
                problems.append(f"{where}/{key}: present is boolean")
            elif item["present"] and not cited:
                problems.append(f"{where}/{key}: a positive hand label needs an event reference")
            if known is not None and any(ref not in known for ref in cited):
                problems.append(f"{where}/{key}: cites a reference that is not in the trace")
        if not label.reviewer:
            problems.append(f"{where}: reviewer")
    if problems:
        raise MastError(problems)


def load_hand_labels(path: str | Path, *, crosswalk: Mapping[str, Any], cohort: str, require: int | None = None,
                     refs: Mapping[str, Iterable[str]] | None = None) -> list[MastHandLabel]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    fields = set(MastHandLabel.__dataclass_fields__)
    if any(set(row) - fields for row in rows):
        raise MastError("unknown hand-label fields")
    labels = [MastHandLabel(**row) for row in rows]
    check_hand_labels(labels, crosswalk=crosswalk, cohort=cohort, require=require, refs=refs)
    return labels


def cohen_kappa(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    """Cohen's kappa for two binary raters with its denominator; undefined cases carry a null reason."""
    n = len(pairs)
    if n == 0:
        return {"kappa": None, "n": 0, "observed": None, "expected": None, "null_reason": "no_valid_pairs"}
    observed = sum(a == b for a, b in pairs) / n
    p_a = sum(a for a, _ in pairs) / n
    p_b = sum(b for _, b in pairs) / n
    expected = p_a * p_b + (1 - p_a) * (1 - p_b)
    if expected >= 1.0:
        return {"kappa": None, "n": n, "observed": observed, "expected": expected,
                "null_reason": "undefined: both raters gave one constant label"}
    return {"kappa": (observed - expected) / (1 - expected), "n": n, "observed": observed, "expected": expected,
            "null_reason": None}


def _counts(pairs: Sequence[tuple[bool, bool]]) -> dict[str, Any]:
    tp = sum(a and b for a, b in pairs)
    fp = sum(b and not a for a, b in pairs)
    fn = sum(a and not b for a, b in pairs)
    tn = sum(not a and not b for a, b in pairs)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "agree": tp + tn, "n": len(pairs),
            "rate": (tp + tn) / len(pairs) if pairs else None, "kappa": cohen_kappa(pairs)}


def agreement(labels: Sequence[MastHandLabel], judgments: Mapping[str, Mapping[str, Any]], *,
              crosswalk: Mapping[str, Any], cohort: str, links: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Hand-versus-judge agreement on one cohort (module docstring)."""
    keys, kinds = canonical_keys(crosswalk), categories(crosswalk)
    chosen = [label for label in labels if label.cohort == cohort]
    valid, listed, unmatched = [], {status: [] for status in INVALID_STATUSES}, []
    for label in chosen:
        judged = judgments.get(label.trace_id)
        if judged is None:
            unmatched.append(label.trace_id)
        elif judged.get("status") != "valid":
            listed.setdefault(judged.get("status", "judge_invalid"), []).append(
                {"trace_id": label.trace_id, "reason": judged.get("reason")})
        else:
            valid.append((label, judged))
    per_mode = {}
    for key in keys:
        per_mode[key] = _counts([(bool(label.modes[key]["present"]), bool(judged["modes"][key]["present"]))
                                 for label, judged in valid])
    per_category = {}
    for category in CATEGORIES:
        members = [key for key in keys if kinds[key] == category]
        per_category[category] = _counts([(any(label.modes[key]["present"] for key in members),
                                           any(judged["modes"][key]["present"] for key in members))
                                          for label, judged in valid])
    exact = sum(label.positives == frozenset(k for k in keys if judged["modes"][k]["present"]) for label, judged in valid)
    completion = [(label.task_completed, judged.get("task_completed")) for label, judged in valid]
    disagreements = []
    for label, judged in valid:
        for key in keys:
            hand, model = bool(label.modes[key]["present"]), bool(judged["modes"][key]["present"])
            if hand != model:
                disagreements.append({"trace_id": label.trace_id, "mode": key, "category": kinds[key], "hand": hand,
                                      "judge": model, "hand_refs": list(label.modes[key].get("evidence_refs") or []),
                                      "judge_refs": list(judged["modes"][key]["evidence_refs"]),
                                      "link": (links or {}).get(label.trace_id)})
    return {"version": MAST_ADAPTER_VERSION, "cohort": cohort, "labels": len(chosen), "pairs": len(valid),
            "listed": {name: items for name, items in listed.items() if items}, "unmatched": unmatched,
            "per_mode": per_mode, "per_category": per_category,
            "exact_set": {"agree": exact, "n": len(valid), "rate": exact / len(valid) if valid else None},
            "false_positive": sum(item["fp"] for item in per_mode.values()),
            "false_negative": sum(item["fn"] for item in per_mode.values()),
            "task_completed": {"agree": sum(a == b for a, b in completion), "n": len(completion)},
            "disagreements": disagreements,
            "note": ("measured on this cohort only; judge-invalid, did-not-fit, infrastructure, and quarantined traces are "
                     "listed and excluded from every denominator, never counted as no; synthetic agreement is plumbing "
                     "evidence; MAST's published o1 agreement is a reference, never a local result")}


def calibration_agreement(calibration: Mapping[str, Any], judgments: Mapping[str, Mapping[str, Any]], *,
                          crosswalk: Mapping[str, Any]) -> dict[str, Any]:
    """Judge versus the human majority on the pinned human traces, per round (schemas are never pooled)."""
    keys = canonical_keys(crosswalk)
    rounds: dict[str, Any] = {}
    for trace in calibration["traces"]:
        bucket = rounds.setdefault(trace["round"], {"traces": 0, "valid": 0, "listed": {}, "pairs": {k: [] for k in keys}})
        bucket["traces"] += 1
        judged = judgments.get(trace["trace_id"])
        if trace["quarantined"]:
            bucket["listed"].setdefault("quarantined", []).append(trace["trace_id"])
            continue
        if judged is None or judged.get("status") != "valid":
            status = "not_judged" if judged is None else judged.get("status", "judge_invalid")
            bucket["listed"].setdefault(status, []).append(trace["trace_id"])
            continue
        bucket["valid"] += 1
        for key in keys:
            majority = (trace["modes"].get(key) or {}).get("majority")
            if majority is None:
                if key in trace["modes"]:
                    bucket["listed"].setdefault("undetermined_majority", []).append(f"{trace['trace_id']}:{key}")
                continue
            bucket["pairs"][key].append((bool(majority), bool(judged["modes"][key]["present"])))
    out = {}
    for name, bucket in rounds.items():
        out[name] = {"traces": bucket["traces"], "valid": bucket["valid"], "listed": bucket["listed"],
                     "label_count": crosswalk["rounds"][name]["label_count"],
                     "per_mode": {key: _counts(pairs) for key, pairs in bucket["pairs"].items()}}
    return {"version": MAST_ADAPTER_VERSION, "rounds": out, "pooled": False,
            "note": "majority of three human annotators per mapped label; a second small calibration set, never pooled "
                    "across rounds with different label schemas"}


def failure_mix(judgments: Sequence[Mapping[str, Any]], *, crosswalk: Mapping[str, Any],
                group: Callable[[Mapping[str, Any]], str] = lambda item: "all") -> dict[str, Any]:
    """Per group: positive counts per mode and category over valid judgments, with denominators and listed ids."""
    keys, kinds = canonical_keys(crosswalk), categories(crosswalk)
    out: dict[str, Any] = {}
    for item in judgments:
        name = group(item)
        bucket = out.setdefault(name, {"valid": 0, "listed": {}, "modes": Counter(), "categories": Counter()})
        if item.get("status") != "valid":
            bucket["listed"].setdefault(item.get("status", "judge_invalid"), []).append(item.get("trace_id"))
            continue
        bucket["valid"] += 1
        for key in keys:
            if item["modes"][key]["present"]:
                bucket["modes"][key] += 1
        for category in CATEGORIES:
            if any(item["modes"][key]["present"] for key in keys if kinds[key] == category):
                bucket["categories"][category] += 1
    for bucket in out.values():
        bucket["modes"] = {key: bucket["modes"].get(key, 0) for key in keys}
        bucket["categories"] = {category: bucket["categories"].get(category, 0) for category in CATEGORIES}
        bucket["denominator"] = bucket["valid"]
    return out


def select_failed(rows: Sequence[Mapping[str, Any]], *, count: int = HAND_LABEL_TARGET, seed: int = 0
                  ) -> list[dict[str, Any]]:
    """A deterministic sample of failed (agent ``failure``) episodes, in episode order; every id is listed."""
    from toolsmith.evaluation.metrics import deterministic_subset

    failed = [row for row in rows if row.get("outcome") == "failure" and row.get("success") is False]
    chosen = {item["unique_id"] for item in deterministic_subset([{"unique_id": row["episode_id"]} for row in failed],
                                                                min(count, len(failed)), seed=seed)}
    return [{"episode_id": row["episode_id"], "topology": row.get("topology"), "task_id": row.get("task_id"),
             "family": row.get("family")} for row in failed if row["episode_id"] in chosen]


__all__ = [
    "CATEGORIES",
    "CROSSWALK_PATH",
    "HAND_LABEL_TARGET",
    "LocalMastJudge",
    "MAST_ADAPTER_VERSION",
    "MastError",
    "MastHandLabel",
    "TraceEvent",
    "agreement",
    "calibration_agreement",
    "canonical_keys",
    "categories",
    "check_hand_labels",
    "chunk_events",
    "cohen_kappa",
    "failure_mix",
    "human_calibration",
    "judge_messages",
    "judge_schema",
    "load_crosswalk",
    "load_hand_labels",
    "majority_of_three",
    "map_round_labels",
    "merge_chunks",
    "parse_judgment",
    "screen_events",
    "select_failed",
    "trace_from_episode",
    "trace_from_text",
]
