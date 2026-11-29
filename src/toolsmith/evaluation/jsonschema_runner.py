"""Run a JSONSchemaBench split through an engine and score it with JSONSchemaBench's evaluator.
"""

from __future__ import annotations

import json
import math
import numbers
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from .runner import EVAL_WORKERS


def json_compatible(value: Any) -> Any:
    """A JSON value: non-finite floats become null, NumPy scalars become Python numbers.

    JSONSchemaBench's ``bootstrap`` calls ``np.mean`` on an empty sample when a
    split has no compiled schema or no valid output. That mean is ``NaN``, and
    the report writer rejects it.
    """
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, bool) or value is None:
        return value
    # NumPy 2 scalars are not Python int or float, but they are numbers.Real.
    # np.mean([]) is np.float64(nan), which json.dumps rejects when allow_nan is false.
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


# Generate for every selected schema (``workers`` at a time, one per server slot), then
# score coverage, compliance, and performance with the pinned JSONSchemaBench evaluator.
def run_selected_generation(
    engine: Any,
    split: str,
    items: list[dict[str, Any]],
    messages_formatter: Any,
    *,
    workers: int = EVAL_WORKERS,
) -> dict[str, Any]:
    try:
        from core.evaluator import evaluate
    except ImportError as exc:
        raise ImportError("Install the pinned JSONSchemaBench core package") from exc
    if workers < 1:
        raise ValueError("workers must be positive")

    def generate_one(item: dict[str, Any]) -> Any:
        schema = item["json_schema"]
        if isinstance(schema, str):
            schema = json.loads(schema)
        messages = messages_formatter(split, schema)
        return engine.generate(split, messages, schema)

    if workers == 1 or len(items) <= 1:
        outputs = [generate_one(item) for item in items]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            outputs = list(pool.map(generate_one, items))
    declared, empirical, compliance, performance, output_tokens = evaluate(outputs)
    return json_compatible({
        "split": split,
        "outputs": [asdict(output) for output in outputs],
        "declared_coverage": asdict(declared),
        "empirical_coverage": asdict(empirical),
        "compliance": asdict(compliance),
        "performance": asdict(performance),
        "output_tokens": asdict(output_tokens),
    })


__all__ = ["json_compatible", "run_selected_generation"]
