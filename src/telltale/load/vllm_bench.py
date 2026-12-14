"""vLLM goodput limits are milliseconds, detailed latency arrays are seconds."""

from toolsmith.json_utils import strict_json_loads

from .cli import invoke
from .driver import timing
from .spec import local, number

METRICS = ("ttft", "tpot", "itl", "e2el", "client_queue_time", "e2el_including_client_queue")


def argv(endpoint, model, spec, limits_ms):
    if spec.process == "constant":
        raise ValueError("unsupported:constant")
    return [
        "bench",
        "serve",
        "--base-url",
        local(endpoint),
        "--model",
        str(model),
        "--dataset-name",
        "random",
        "--num-prompts",
        str(spec.count),
        "--request-rate",
        str(spec.rate),
        "--burstiness",
        str(spec.burstiness),
        "--max-concurrency",
        str(spec.max_outstanding),
        "--seed",
        str(spec.seed),
        "--goodput",
        *(f"{k}:{number(limits_ms[k], positive=True)}" for k in ("ttft", "tpot", "e2el")),
        "--percentile-metrics",
        ",".join(METRICS),
        "--save-result",
        "--save-detailed",
        "--result-filename",
        "result.json",
    ]


def parse(raw, version="0.34.0"):
    if version != "0.34.0":
        raise ValueError("unsupported:version")
    try:
        d = strict_json_loads(raw)
        out = {k: number(d[k]) for k in ["request_goodput", *("mean_" + m + "_ms" for m in METRICS)]}
        requests = []
        for start, q, ttft, itls in zip(
            d["start_times"], d["queue_times"], d["ttfts"], d["itls"], strict=True
        ):
            token = number(start) + number(ttft)
            requests.append(timing(start - number(q), start, token, token + sum(map(number, itls))))
        if not requests or len(requests) != d["completed"] or d.get("failed", 0):
            raise ValueError
        if "spec_decode_draft_tokens" in d:
            for k in ("spec_decode_draft_tokens", "spec_decode_accepted_tokens", "spec_decode_num_drafts"):
                out[k] = number(d[k])
            if out["spec_decode_accepted_tokens"] > out["spec_decode_draft_tokens"]:
                raise ValueError
        return dict(out, requests=requests)
    except (KeyError, TypeError, ValueError):
        raise ValueError("upstream_output_invalid") from None


def run(python, endpoint, model, spec, limits_ms, *, timeout, key=None):
    return parse(
        invoke("vllm_bench", python, argv(endpoint, model, spec, limits_ms), timeout=timeout, key=key)
    )
