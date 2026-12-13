"""Closed metrics registry. Histogram samples retain their engine scope."""

import json
import math
from dataclasses import dataclass

from .locks import ROOT

SCHEMA = ROOT / "evaluation/data/telltale_metrics_v1.json"


@dataclass(frozen=True)
class MetricSpec:
    name: str
    kind: str
    unit: str
    engine: str
    labels: tuple[str, ...]


METRICS = {
    k: MetricSpec(k, t, u, e, tuple(labels))
    for k, (t, u, e, labels) in json.loads(SCHEMA.read_text())["metrics"].items()
}


def number(value):
    if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) < 0:
        raise ValueError("invalid sample")
    return float(value)


def llama_timings(response):
    from toolsmith.timings import sanitize_backend_fields

    timings = sanitize_backend_fields(response)
    return {
        k: number(timings[k])
        for k in (
            "cache_n",
            "prompt_n",
            "predicted_n",
            "prompt_ms",
            "predicted_ms",
            "prompt_per_second",
            "predicted_per_second",
            "predicted_per_token_ms",
        )
        if timings.get(k) is not None
    }


def compare_ttft(client_ms, server_ms):
    if client_ms is None or server_ms is None:
        return {"client_ms": client_ms, "server_ms": server_ms, "difference_ms": None, "relative_error": None}
    diff = number(client_ms) - number(server_ms)
    return {
        "client_ms": client_ms,
        "server_ms": server_ms,
        "difference_ms": diff,
        "relative_error": abs(diff) / server_ms if server_ms else None,
    }
