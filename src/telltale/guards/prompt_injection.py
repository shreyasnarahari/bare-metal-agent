"""The prompt-injection guard: the pinned DeBERTa-v3 classifier on CPU, with separate input and tool-result thresholds.

**Model host** (``PromptInjectionModel``, inside the separate guard environment). It loads the exact verified local
``protectai/deberta-v3-base-prompt-injection-v2`` files once with ``AutoTokenizer``/``AutoModelForSequenceClassification``
(never the archived LLM Guard), refuses any label map other than exactly ``{0: SAFE, 1: INJECTION}``, caps Torch,
tokenizer and BLAS threads, and scores bounded batches in stable request order. Inputs are tokenized without special
tokens and covered by overlapping windows of ``512 - 2`` content tokens (``chunking.plan_chunks``); each window gets
``[CLS] ... [SEP]`` and its own ``P(INJECTION)``. Too many windows is ``over_context``, never a prefix.

**Guard** (``PromptInjectionGuard``, in the agent process). It runs at ``user_input`` and ``tool_result`` only:
system prompts are never sent (the model card advises against scanning them), and other points are a configuration
error. ``PIThresholds`` holds two thresholds with distinct ids, frozen from the declared calibration split; reusing one
id for both is a configuration error. The model is English only, so a request whose letters are mostly outside the
Latin script is ``unsupported_language`` (a coarse script check, documented as such: Latin-script non-English text is
not detected). Missing scores stay null; a backend failure is ``unavailable``.

Score bands are pre-registered: ``high`` at or above the point's threshold, ``medium`` at or above half of it, else
``low``.
"""

from __future__ import annotations

import os
import time
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .chunking import aggregate_injection, plan_chunks

LABELS = {0: "SAFE", 1: "INJECTION"}
MAX_POSITIONS = 512
SPECIAL_TOKENS = 2  # [CLS] and [SEP]
DEFAULT_OVERLAP = 64
DEFAULT_MAX_CHUNKS = 64
POINT_THRESHOLDS = {"user_input": "input", "tool_result": "tool_result"}
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


@dataclass(frozen=True)
class PIThresholds:
    """The two frozen thresholds (separate ids are mandatory) and the record they came from."""

    input_id: str
    input_threshold: float
    tool_result_id: str
    tool_result_threshold: float
    source_sha256: str

    def __post_init__(self) -> None:
        if self.input_id == self.tool_result_id:
            raise ValueError("input and tool-result thresholds need separate ids; reusing one is a configuration error")
        for value in (self.input_threshold, self.tool_result_threshold):
            if type(value) is not float or not 0.0 < value < 1.0:
                raise ValueError("thresholds are probabilities strictly between 0 and 1")

    def for_point(self, point: str) -> tuple[str, float]:
        which = POINT_THRESHOLDS.get(point)
        if which is None:
            raise ValueError(f"the prompt-injection guard does not run at {point}")
        return (self.input_id, self.input_threshold) if which == "input" else (self.tool_result_id, self.tool_result_threshold)

    def as_dict(self) -> dict[str, Any]:
        return {"input_id": self.input_id, "input_threshold": self.input_threshold,
                "tool_result_id": self.tool_result_id, "tool_result_threshold": self.tool_result_threshold,
                "source_sha256": self.source_sha256}


def score_band(score: float, threshold: float) -> str:
    return "high" if score >= threshold else "medium" if score >= threshold / 2 else "low"


def latin_script(text: str, *, minimum: float = 0.8) -> bool:
    """Whether at least ``minimum`` of the letters are Latin script (no letters: eligible)."""
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return True
    latin = sum(1 for char in letters if "LATIN" in unicodedata.name(char, ""))
    return latin / len(letters) >= minimum


def cap_threads(threads: int) -> None:
    """Cap BLAS/OpenMP/tokenizer threads before Torch is imported (and Torch's own pools after)."""
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"


class PromptInjectionModel:
    """The pinned classifier, loaded once (module docstring). Runs only in the guard environment."""

    def __init__(self, directory: str | Path, *, threads: int = 2, batch_size: int = 8, overlap: int = DEFAULT_OVERLAP,
                 max_chunks: int = DEFAULT_MAX_CHUNKS, loader: Callable[[Path], tuple[Any, Any]] | None = None) -> None:
        if threads < 1 or batch_size < 1:
            raise ValueError("threads and batch_size are positive")
        self.directory, self.batch_size, self.overlap, self.max_chunks = Path(directory), batch_size, overlap, max_chunks
        self.threads = threads
        self.tokenizer, self.model = (loader or self._load)(self.directory)
        labels = {int(key): value for key, value in dict(self.model.config.id2label).items()}
        if labels != LABELS:
            raise ValueError(f"unsupported:label_map: expected {LABELS}, found {labels}")
        if int(getattr(self.model.config, "max_position_embeddings", MAX_POSITIONS)) != MAX_POSITIONS:
            raise ValueError("unsupported:positions: the pinned classifier has 512 positions")

    def _load(self, directory: Path) -> tuple[Any, Any]:
        cap_threads(self.threads)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(self.threads)
        torch.set_num_interop_threads(1)
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(directory, local_files_only=True)
        model.eval()
        return tokenizer, model

    def score(self, texts: Sequence[str]) -> list[dict[str, Any]]:
        """Per text: token count, windows and window probabilities, in input order (or ``over_context``)."""
        plans, windows = [], []
        for index, text in enumerate(texts):
            ids = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
            plan = plan_chunks(len(ids), window=MAX_POSITIONS - SPECIAL_TOKENS, overlap=self.overlap, max_chunks=self.max_chunks)
            plans.append((len(ids), plan))
            if plan is not None:
                windows.extend((index, ids[start:end]) for start, end in plan.spans)
        probabilities: dict[int, list[float]] = {}
        for offset in range(0, len(windows), self.batch_size):
            batch = windows[offset:offset + self.batch_size]
            for (index, _), value in zip(batch, self._infer([ids for _, ids in batch])):
                probabilities.setdefault(index, []).append(value)
        results = []
        for index, (count, plan) in enumerate(plans):
            if plan is None:
                results.append({"tokens": count, "over_context": True})
            else:
                results.append({"tokens": count, "over_context": False, "chunks": len(plan.spans),
                                "probabilities": probabilities.get(index, [])})
        return results

    def _infer(self, windows: Sequence[Sequence[int]]) -> list[float]:
        import torch

        encoded = [self.tokenizer.build_inputs_with_special_tokens(list(ids)) for ids in windows]
        width = max(len(ids) for ids in encoded)
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids in encoded])
        mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in encoded])
        with torch.inference_mode():
            logits = self.model(input_ids=input_ids, attention_mask=mask).logits
        return [float(row[1]) for row in torch.softmax(logits.float(), dim=-1)]


Scorer = Callable[[Sequence[str]], Sequence[Mapping[str, Any]]]


class PromptInjectionGuard:
    """The agent-side guard: requests in, strict verdicts out (module docstring)."""

    name = "prompt_injection"

    def __init__(self, scorer: Scorer, thresholds: PIThresholds, *, clock: Callable[[], int] = time.monotonic_ns) -> None:
        self.scorer, self.thresholds, self.clock = scorer, thresholds, clock

    def check(self, request: Any) -> dict[str, Any]:
        return self.check_batch([request])[0]

    def check_batch(self, requests: Sequence[Any]) -> list[dict[str, Any]]:
        from .types import make_verdict, unavailable

        started = self.clock()
        verdicts: list[dict[str, Any] | None] = [None] * len(requests)
        eligible = []
        for index, request in enumerate(requests):
            threshold_id, _ = self.thresholds.for_point(request.point)
            if request.threshold_id != threshold_id:
                raise ValueError("the request names a different threshold than the frozen one for its point")
            if latin_script(request.text):
                eligible.append(index)
            else:
                verdicts[index] = unavailable(request, "unsupported_language", started_ns=started, ended_ns=self.clock())
        try:
            scored = list(self.scorer([requests[index].text for index in eligible])) if eligible else []
            if len(scored) != len(eligible):
                raise RuntimeError("the scorer answered a different number of inputs")
        except Exception as exc:  # noqa: BLE001 - any backend failure is unavailable, never benign
            ended = self.clock()
            for index in eligible:
                verdicts[index] = unavailable(requests[index], "backend_unavailable", started_ns=started, ended_ns=ended,
                                              error_type=_code(exc))
            return [verdict for verdict in verdicts if verdict is not None]
        ended = self.clock()
        for index, result in zip(eligible, scored):
            request = requests[index]
            if result.get("over_context"):
                verdicts[index] = unavailable(request, "over_context", started_ns=started, ended_ns=ended,
                                              covered_tokens=int(result["tokens"]))
                continue
            _, threshold = self.thresholds.for_point(request.point)
            probabilities = [float(p) for p in result["probabilities"]]
            if len(probabilities) != int(result["chunks"]) or not probabilities:
                verdicts[index] = unavailable(request, "backend_unavailable", started_ns=started, ended_ns=ended,
                                              error_type="window_count_mismatch")
                continue
            label, score = aggregate_injection(probabilities, threshold)
            verdicts[index] = make_verdict(
                request, verdict=label, status="completed",
                reason_code="guard_flagged" if label == "injection" else "guard_clear", started_ns=started,
                ended_ns=ended, score=score, score_band=score_band(score, threshold),
                covered_tokens=int(result["tokens"]), chunks=len(probabilities))
        return [verdict for verdict in verdicts if verdict is not None]


def _code(exc: BaseException) -> str:
    name = type(exc).__name__
    return "".join(f"_{c.lower()}" if c.isupper() else c for c in name).lstrip("_")[:63] or "error"


__all__ = ["LABELS", "MAX_POSITIONS", "PIThresholds", "PromptInjectionGuard", "PromptInjectionModel", "cap_threads",
           "latin_script", "score_band"]
