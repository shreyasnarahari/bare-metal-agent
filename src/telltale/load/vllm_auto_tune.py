"""Optional upstream throughput pick, isolated from task selection."""

import re
from pathlib import Path

from .cli import invoke
from .spec import number


def parse(raw):
    rows = re.findall(
        r"^best_max_num_seqs: (\d+), best_num_batched_tokens: (\d+), best_throughput: ([\d.]+)(?:, profile saved in: .*)?$",
        raw,
        re.M,
    )
    if len(rows) != 1:
        raise ValueError("upstream_output_invalid")
    seq, batch, rate = rows[0]
    return dict(
        max_num_seqs=int(seq),
        max_num_batched_tokens=int(batch),
        throughput=number(float(rate)),
        status="selected" if int(seq) and int(batch) else "insufficient_evidence",
    )


def run(python, script, model, *, latency_ms, cache_pct, timeout):
    if not Path(model).is_dir() or number(cache_pct) > 100:
        raise ValueError("invalid_workload")
    settings = dict(
        NUM_SEQS_LIST="4 8 16 32",
        NUM_BATCHED_TOKENS_LIST="2048 4096 8192 16384",
        MAX_LATENCY_ALLOWED_MS=str(number(latency_ms, positive=True)),
        MIN_CACHE_HIT_PCT=str(cache_pct),
        MODEL=str(Path(model).resolve()),
    )
    return parse(
        invoke("vllm_auto_tune", python, [str(Path(script).resolve())], settings=settings, timeout=timeout)
    )
