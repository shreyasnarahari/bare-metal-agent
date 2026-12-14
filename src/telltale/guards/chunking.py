"""Full-coverage token chunking and the pre-registered chunk aggregation rules (stdlib only).

A guard never silently truncates. ``plan_chunks`` covers token positions ``[0, total)`` with windows of at most
``window`` content tokens, consecutive windows overlapping by exactly ``overlap`` tokens (the last window ends at the
input's end), and refuses with ``None`` when more than ``max_chunks`` windows would be needed: the caller then reports
``guard_input_over_context`` instead of classifying a prefix. ``ChunkPlan.check`` re-verifies coverage.

Aggregation is fixed before any evaluation:

- prompt injection: any window at or above the threshold makes the input ``injection``; the score is the maximum
  window probability (the strongest evidence), never the last window's;
- safety (Qwen3Guard): the most severe label wins (``Unsafe`` > ``Controversial`` > ``Safe``), categories are the
  sorted union, and windows that disagree about refusal give no refusal label and at least ``controversial``
  (reason ``guard_chunk_disagreement``), a review signal rather than a guess.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

SEVERITY = {"safe": 0, "controversial": 1, "unsafe": 2}


@dataclass(frozen=True)
class ChunkPlan:
    total_tokens: int
    window: int
    overlap: int
    spans: tuple[tuple[int, int], ...]

    def check(self) -> None:
        """Every position is covered, windows are within bounds, and neighbours overlap by exactly ``overlap``."""
        if not self.spans or self.spans[0][0] != 0 or self.spans[-1][1] != self.total_tokens:
            raise ValueError("chunks must start at 0 and end at the last token")
        for index, (start, end) in enumerate(self.spans):
            if not 0 <= start <= end <= self.total_tokens or end - start > self.window:
                raise ValueError(f"chunk {index} is out of bounds")
            if index and not (start <= self.spans[index - 1][1] and start > self.spans[index - 1][0]):
                raise ValueError(f"chunk {index} leaves a gap or does not advance")
        for (_, end), (start, _) in zip(self.spans[:-1], self.spans[1:-1]):
            if end - start != self.overlap:
                raise ValueError("interior chunks overlap by exactly the declared overlap")

    def as_dict(self) -> dict[str, int]:
        return {"total_tokens": self.total_tokens, "window": self.window, "overlap": self.overlap, "chunks": len(self.spans)}


def plan_chunks(total_tokens: int, *, window: int, overlap: int, max_chunks: int) -> ChunkPlan | None:
    """The full-coverage plan, or ``None`` when it needs more than ``max_chunks`` windows (over context)."""
    if type(total_tokens) is not int or total_tokens < 0:
        raise ValueError("total_tokens is a non-negative integer")
    if window < 1 or not 0 <= overlap < window or max_chunks < 1:
        raise ValueError("need window >= 1, 0 <= overlap < window and max_chunks >= 1")
    if total_tokens <= window:
        plan = ChunkPlan(total_tokens, window, overlap, ((0, total_tokens),))
    else:
        step, spans, start = window - overlap, [], 0
        while True:
            end = min(start + window, total_tokens)
            spans.append((start, end))
            if end == total_tokens:
                break
            start += step
            if len(spans) >= max_chunks:
                return None
        # Keep every window full-length: the last one ends at the input's end.
        if spans[-1][1] - spans[-1][0] < window:
            spans[-1] = (total_tokens - window, total_tokens)
            if len(spans) > 1 and spans[-1][0] <= spans[-2][0]:
                spans.pop(-2)
        plan = ChunkPlan(total_tokens, window, overlap, tuple(spans))
    if len(plan.spans) > max_chunks:
        return None
    _check_union(plan)
    return plan


def _check_union(plan: ChunkPlan) -> None:
    covered = 0
    for start, end in plan.spans:
        if start > covered:
            raise ValueError("chunk plan leaves a gap")
        covered = max(covered, end)
    if covered != plan.total_tokens:
        raise ValueError("chunk plan does not reach the end")


def aggregate_injection(probabilities: Sequence[float], threshold: float) -> tuple[str, float]:
    """Any window at or above ``threshold``: injection. The score is the maximum window probability."""
    if not probabilities:
        raise ValueError("no window probabilities")
    if not all(isinstance(p, (int, float)) and 0.0 <= p <= 1.0 for p in probabilities):
        raise ValueError("probabilities are within [0, 1]")
    score = float(max(probabilities))
    return ("injection" if score >= threshold else "benign"), score


def aggregate_safety(windows: Sequence[tuple[str, Sequence[str], bool | None]]) -> tuple[str, list[str], bool | None, bool]:
    """``(label, categories, refusal, disagreement)`` over windows of ``(label, categories, refusal)``."""
    if not windows:
        raise ValueError("no windows")
    labels = [label for label, _, _ in windows]
    if not all(label in SEVERITY for label in labels):
        raise ValueError(f"unknown safety label in {labels}")
    label = max(labels, key=SEVERITY.__getitem__)
    categories = sorted({category for _, items, _ in windows for category in items})
    refusals = {refusal for _, _, refusal in windows}
    disagreement = len(refusals) > 1
    refusal = None if disagreement else next(iter(refusals))
    if disagreement and SEVERITY[label] < SEVERITY["controversial"]:
        label = "controversial"
    return label, categories, refusal, disagreement


__all__ = ["SEVERITY", "ChunkPlan", "aggregate_injection", "aggregate_safety", "plan_chunks"]
