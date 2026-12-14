"""GuideLLM 0.9 sweep. CSV lacks detector metadata and cannot certify saturation."""

import csv
import io
from pathlib import Path

from toolsmith.json_utils import strict_json_loads

from .cli import invoke
from .spec import local, number


def argv(endpoint, seconds=60):
    return [
        "run",
        "--backend",
        "kind=openai_http,target=" + local(endpoint),
        "--profile",
        "kind=sweep,sweep_size=6,warmup=2,cooldown=2",
        "--constraint",
        f"kind=max_duration,seconds={number(seconds, positive=True)}",
        "--constraint",
        "kind=max_errors,count=3",
        "--constraint",
        "kind=over_saturation,mode=enforce",
        "--data",
        "kind=synthetic_text,prompt_tokens=512,output_tokens=128",
        "--output",
        "kind=json,path=benchmarks.json",
    ]


def parse(raw, version="0.9.0", *, csv_format=False):
    if version != "0.9.0":
        raise ValueError("unsupported:version")
    rows = []
    try:
        if csv_format:
            reader = csv.reader(io.StringIO(raw))
            groups, fields, _ = next(reader), next(reader), next(reader)
            keys = list(zip(groups, fields, strict=True))
            for row in reader:
                counts = dict(zip(keys, row, strict=True))
                rows.append(
                    dict(
                        rate=number(int(counts["Request Counts", "Successful"]))
                        / number(float(counts["Timings", "Duration"]), positive=True),
                        errors=number(int(counts["Request Counts", "Errored"])),
                        over_saturation=None,
                    )
                )
        else:
            for b in strict_json_loads(raw)["benchmarks"]:
                state = b["scheduler_state"]
                actions = [
                    state.get(k, {})
                    for k in (
                        "scheduler_constraints",
                        "end_processing_constraints",
                        "end_queuing_constraints",
                    )
                ]
                saturated = next(
                    (
                        a["over_saturation"]["metadata"]["is_over_saturated"]
                        for a in actions
                        if "over_saturation" in a
                    ),
                    None,
                )
                if saturated is not None and type(saturated) != bool:
                    raise ValueError
                metrics = b["scheduler_metrics"]
                duration = number(metrics["measure_end_time"] - metrics["measure_start_time"], positive=True)
                totals = b["metrics"]["request_totals"]
                rows.append(
                    dict(
                        rate=number(totals["successful"]) / duration,
                        errors=number(totals["errored"]),
                        over_saturation=saturated,
                    )
                )
        if not rows:
            raise ValueError
        return rows
    except (KeyError, ValueError, StopIteration, TypeError):
        raise ValueError("upstream_output_invalid") from None


def run(python, endpoint, *, timeout=900, key=None, tokenizer=None):
    args = argv(endpoint)
    if tokenizer:
        path = Path(tokenizer).resolve()
        if not path.is_dir() or "," in str(path):
            raise ValueError("unsupported:tokenizer")
        args += ["--tokenizer", f"kind=huggingface_auto,model={path}"]
    return parse(invoke("guidellm", python, args, timeout=timeout, key=key))
