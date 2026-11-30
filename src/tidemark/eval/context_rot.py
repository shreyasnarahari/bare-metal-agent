"""``tidemark_needle_v1``: an increasing-length needle probe built like context-rot's NIAH extension.

This is **not** Chroma's official harness and its numbers are not comparable
with the context-rot report. The reference design was inspected at
``chroma-core/context-rot`` commit ``af80a08018f2b7257c0336d04bcd02f936088106``
(MIT): ``experiments/niah_extension/run/create_haystacks.py`` builds haystacks
to target token lengths, inserts the needle at a token-depth fraction backed
off to a sentence boundary, records ``token_count``, ``approximate_input_length``,
``needle_depth``, ``question``, ``answer``, ``output``, and grades with an LLM
judge. The official run needs Paul Graham essays from Google Drive, tiktoken,
and GPT-4.1; none of that is used here. This harness keeps the design and
replaces the rest:

- the irrelevant text is generated deterministically from a fixed vocabulary
  (``filler_sentences``), identical for every question, length, and depth;
- the needles, questions, and answers are invented (``NEEDLES``), each answer a
  short exact phrase scored by normalized containment (no judge);
- lengths are measured with the served model's own tokenizer (parity-checked
  live), and every prompt's actual token count is recorded;
- depths are context-rot's grid (0, 10, ..., 100), repeated over declared seeds
  that change which filler sentences are used, so length and placement are
  separated.

**The knee rule is declared before any result** (``KneeRule``; its hash goes
in the run manifest): the reference accuracy is that of the **shortest declared
length** (never the best observed), and the knee is the first length, in
ascending order, whose 95% Wilson upper bound falls below ``fraction`` times the
reference. The proposed compaction soft limit is the largest declared length
below the knee times ``safety`` (no knee: no proposal; keep the default).
``split_ids`` splits the long-horizon task ids into tuning and held-out halves
deterministically; a proposal is validated only on held-out ids.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from toolsmith.evaluation.metrics import wilson_interval
from toolsmith.evaluation.models import canonical_hash

HARNESS = "tidemark_needle_v1"
REFERENCE = {"repository": "https://github.com/chroma-core/context-rot",
             "commit": "af80a08018f2b7257c0336d04bcd02f936088106", "license": "MIT",
             "design_source": "experiments/niah_extension/run/create_haystacks.py"}
NOTE = ("tidemark_needle_v1 is a local needle set built like context-rot's NIAH extension; it is not the official "
        "harness and its numbers are not comparable with the context-rot report")
DEPTHS = (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
NEEDLES: tuple[dict[str, str], ...] = (
    {"needle_id": "n1", "needle": "The courier depot on Marsh Lane only releases parcels after the night guard signs the amber ledger.",
     "question": "What must happen before the Marsh Lane depot releases a parcel?", "answer": "the night guard signs the amber ledger"},
    {"needle_id": "n2", "needle": "My grandmother insisted that the blue teapot be warmed with exactly three spoons of hot water first.",
     "question": "How many spoons of hot water warm the blue teapot first?", "answer": "three spoons"},
    {"needle_id": "n3", "needle": "The backup generator in hall seven is tested every second Thursday at dawn.",
     "question": "When is the hall seven backup generator tested?", "answer": "every second Thursday at dawn"},
    {"needle_id": "n4", "needle": "Our choir rehearses the closing hymn in the cellar because the attic echo is too sharp.",
     "question": "Where does the choir rehearse the closing hymn?", "answer": "in the cellar"},
    {"needle_id": "n5", "needle": "The orchard lease renews automatically unless the tenant posts a written notice by the ninth of March.",
     "question": "By what date must the orchard tenant post a written notice?", "answer": "the ninth of march"},
    {"needle_id": "n6", "needle": "The lighthouse keeper paints the railing green so that ships can spot it against the cliffs.",
     "question": "What color does the lighthouse keeper paint the railing?", "answer": "green"},
)
_VOCABULARY = ("river", "meadow", "lantern", "harvest", "copper", "window", "village", "season", "ladder", "garden",
               "market", "thread", "valley", "cotton", "bridge", "pebble", "morning", "ribbon", "mirror", "kettle",
               "basket", "orchid", "canvas", "pillow", "saddle", "candle", "anchor", "button", "violin", "marble")
PROMPT_TEMPLATE = (
    # The context-rot NIAH prompt (create_niah_prompt), kept so the task framing matches the reference design.
    "You are a helpful AI bot that answers questions for a user. Keep your response short and direct\n\n"
    "<document_content>\n{document}\n<document_content>\n\nHere is the user question:\n<question>\n{question}\n<question>\n\n"
    "Don't give information outside the document or repeat your findings.\n"
    "Assistant: Here is the most relevant information in the documents:\n"
)


def filler_sentences(seed: int, count: int) -> list[str]:
    """``count`` irrelevant sentences from a fixed vocabulary; the same seed always gives the same sentences."""
    rng = random.Random(int(hashlib.sha256(f"needle-filler:{seed}".encode()).hexdigest()[:16], 16))
    out = []
    for _ in range(count):
        words = [rng.choice(_VOCABULARY) for _ in range(rng.randrange(7, 15))]
        out.append(" ".join(words).capitalize() + ".")
    return out


@dataclass(frozen=True)
class NeedleCase:
    case_id: str
    needle_id: str
    question: str
    answer: str
    approximate_input_length: int
    needle_depth: int
    seed: int
    prompt: str
    token_count: int
    needle_token_offset: int

    def as_record(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("prompt")
        value["prompt_sha256"] = hashlib.sha256(self.prompt.encode("utf-8")).hexdigest()
        return value


def build_case(needle: Mapping[str, str], length: int, depth: int, seed: int, *, count: Callable[[str], int]) -> NeedleCase:
    """One prompt of about ``length`` tokens (counted with ``count``, the served tokenizer) with the needle at the
    sentence boundary nearest below ``depth`` percent of the filler's tokens (0: first; 100: last)."""
    if depth not in DEPTHS:
        raise ValueError(f"depth must be one of {DEPTHS}")
    overhead = count(PROMPT_TEMPLATE.format(document="", question=needle["question"])) + count(needle["needle"])
    budget = length - overhead
    if budget <= 50:
        raise ValueError(f"length {length} leaves no room for filler after the question and needle")
    sentences: list[str] = []
    totals: list[int] = []
    pool = filler_sentences(seed, max(64, length // 4))
    used = 0
    index = 0
    while True:
        if index >= len(pool):
            pool.extend(filler_sentences(seed + 10_007 * (len(pool) // 64 + 1), 64))
        sentence = pool[index]
        cost = count(sentence + " ")
        if used + cost > budget:
            break
        sentences.append(sentence)
        used += cost
        totals.append(used)
        index += 1
    target = used * depth / 100
    position = 0 if depth == 0 else len(sentences) if depth == 100 else max(
        (i + 1 for i, total in enumerate(totals) if total <= target), default=0)
    document_parts = [*sentences[:position], needle["needle"], *sentences[position:]]
    document = " ".join(document_parts)
    prompt = PROMPT_TEMPLATE.format(document=document, question=needle["question"])
    offset = count(PROMPT_TEMPLATE.split("{document}")[0] + " ".join(sentences[:position]))
    case_id = f"{needle['needle_id']}-L{length}-D{depth:03d}-s{seed}"
    return NeedleCase(case_id, needle["needle_id"], needle["question"], needle["answer"], length, depth, seed, prompt,
                      count(prompt), offset)


def build_grid(lengths: Sequence[int], *, count: Callable[[str], int], depths: Sequence[int] = DEPTHS,
               seeds: Sequence[int] = (0,), needles: Sequence[Mapping[str, str]] = NEEDLES) -> list[NeedleCase]:
    """Every (needle, length, depth, seed) case, in a deterministic order."""
    return [build_case(needle, length, depth, seed, count=count)
            for length in sorted(lengths) for depth in depths for seed in seeds for needle in needles]


def grid_identity(lengths: Sequence[int], depths: Sequence[int], seeds: Sequence[int], tokenizer: Mapping[str, Any]) -> dict[str, Any]:
    return {"harness": HARNESS, "reference": REFERENCE, "lengths": sorted(lengths), "depths": list(depths),
            "seeds": list(seeds), "needles_sha256": canonical_hash([dict(n) for n in NEEDLES]),
            "template_sha256": hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest(), "tokenizer": dict(tokenizer)}


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def score_answer(output: str, answer: str) -> bool:
    """Normalized containment of the exact answer phrase (no judge)."""
    return f" {_normalize(answer)} " in f" {_normalize(output)} "


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Accuracy per length, per depth, and per (length, depth) with Wilson intervals; token and timing means.
    Rows: a case record plus ``correct`` and optional ``prompt_evaluated_tokens``, ``prompt_ms``, ``ttft_ms``."""
    def group(key: Callable[[Mapping[str, Any]], Any]) -> dict[str, Any]:
        buckets: dict[Any, list[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            if row.get("correct") is not None:
                buckets[key(row)].append(row)
        out = {}
        for name, items in sorted(buckets.items()):
            correct = sum(1 for item in items if item["correct"])
            evaluated = [item["prompt_evaluated_tokens"] for item in items if item.get("prompt_evaluated_tokens") is not None]
            prefill = [item["prompt_ms"] for item in items if item.get("prompt_ms") is not None]
            ttft = [item["ttft_ms"] for item in items if item.get("ttft_ms") is not None]
            out[str(name)] = {"correct": correct, "n": len(items), "accuracy": correct / len(items),
                              "ci95": wilson_interval(correct, len(items)),
                              "token_count_mean": sum(item["token_count"] for item in items) / len(items),
                              "evaluated_tokens_mean": sum(evaluated) / len(evaluated) if evaluated else None,
                              "prefill_ms_mean": sum(prefill) / len(prefill) if prefill else None,
                              "ttft_ms_mean": sum(ttft) / len(ttft) if ttft else None}
        return out

    return {"harness": HARNESS, "note": NOTE, "cases": len(rows),
            "unanswered": sum(1 for row in rows if row.get("correct") is None),
            "by_length": group(lambda row: row["approximate_input_length"]),
            "by_depth": group(lambda row: row["needle_depth"]),
            "by_length_depth": group(lambda row: f"{row['approximate_input_length']}/{row['needle_depth']}")}


@dataclass(frozen=True)
class KneeRule:
    """The predeclared quality-knee rule (see the module docstring). Its hash is recorded before any result."""

    fraction: float = 0.9
    safety: float = 0.8
    interval: str = "wilson95_upper"
    reference: str = "shortest_declared_length"
    version: int = 1

    def __post_init__(self) -> None:
        if not 0 < self.fraction <= 1 or not 0 < self.safety <= 1:
            raise ValueError("fraction and safety must be in (0, 1]")
        if self.reference != "shortest_declared_length" or self.interval != "wilson95_upper":
            raise ValueError("only the declared reference (shortest length) and interval (Wilson upper) are supported")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


def find_knee(summary: Mapping[str, Any], lengths: Sequence[int], rule: KneeRule, *, declared_sha256: str | None = None) -> dict[str, Any]:
    """Apply the declared rule to the per-length accuracies. ``declared_sha256`` (the hash recorded before the run)
    must equal the rule's: a rule changed after seeing results is refused."""
    if declared_sha256 is not None and declared_sha256 != rule.sha256():
        raise ValueError("the knee rule differs from the one declared before the run")
    ordered = sorted(lengths)
    by_length = summary["by_length"]
    reference = by_length.get(str(ordered[0]))
    if reference is None or not reference["n"]:
        return {"knee_length": None, "reason": "the shortest declared length has no results", "rule": rule.as_dict()}
    threshold = rule.fraction * reference["accuracy"]
    evidence = []
    knee = None
    for length in ordered[1:]:
        row = by_length.get(str(length))
        if row is None or not row["n"]:
            evidence.append({"length": length, "status": "untested"})
            continue
        upper = row["ci95"][1]
        below = upper < threshold
        evidence.append({"length": length, "accuracy": row["accuracy"], "upper": upper, "below_threshold": below})
        if below and knee is None:
            knee = length
    proposal = None
    if knee is not None:
        below_knee = [length for length in ordered if length < knee]
        proposal = int(max(below_knee) * rule.safety) if below_knee else None
    return {"knee_length": knee, "reference_length": ordered[0], "reference_accuracy": reference["accuracy"],
            "threshold": threshold, "evidence": evidence, "proposed_soft_limit": proposal, "rule": rule.as_dict(),
            "rule_sha256": rule.sha256()}


def answer_rows(cases: Sequence[NeedleCase], complete: Callable[[NeedleCase], tuple[str, Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """Run every case through ``complete`` (text and server timings) and score it. A failed request is recorded with
    ``correct=None`` and its error (an infrastructure failure, never a wrong answer)."""
    rows = []
    for case in cases:
        try:
            text, timings = complete(case)
            rows.append({**case.as_record(), "correct": score_answer(text, case.answer), "output_chars": len(text),
                         **{key: timings.get(key) for key in ("prompt_evaluated_tokens", "prompt_ms", "ttft_ms")}})
        except Exception as exc:  # noqa: BLE001 - kept apart from wrong answers
            rows.append({**case.as_record(), "correct": None, "error": f"{type(exc).__name__}: {exc}"[:200]})
    return rows


def split_ids(task_ids: Sequence[str], *, seed: int = 0, held_out_fraction: float = 0.5) -> dict[str, list[str]]:
    """A deterministic split of task ids into ``tuning`` and ``held_out`` (by a seeded hash of each id)."""
    def score(task_id: str) -> str:
        return hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()

    ordered = sorted(task_ids, key=score)
    cut = int(round(len(ordered) * (1 - held_out_fraction)))
    return {"tuning": sorted(ordered[:cut]), "held_out": sorted(ordered[cut:]), "seed": seed}


__all__ = [
    "DEPTHS",
    "answer_rows",
    "HARNESS",
    "KneeRule",
    "NEEDLES",
    "NOTE",
    "NeedleCase",
    "PROMPT_TEMPLATE",
    "REFERENCE",
    "build_case",
    "build_grid",
    "filler_sentences",
    "find_knee",
    "grid_identity",
    "score_answer",
    "split_ids",
    "summarize",
]
