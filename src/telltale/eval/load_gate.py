"""Notebook controls never publish measurements."""

import json

from ..load import ArrivalSpec, guidellm, vllm_auto_tune, vllm_bench
from ..load.arrivals import schedule
from ..load.driver import timing
from ..locks import ROOT
from ..tuning import AXES, factorial, one_factor
from .overhead import compare
from .tuning import rank

FIXTURES = ROOT / "tests/fixtures/telltale"


def gate(name):
    if name == "load":
        spec = ArrivalSpec(2, 5, 1, process="gamma", burstiness=0.5)
        checks = dict(
            schedule=schedule(spec) == schedule(spec) and len(set(schedule(spec))) == 5,
            queue=timing(0, 1, 2, 3)["e2el_including_client_queue"] == 3,
            bench=vllm_bench.parse((FIXTURES / "load/bench.json").read_text())["request_goodput"] == 0.5,
            guide=guidellm.parse((FIXTURES / "load/guide.json").read_text())[0]["rate"] == 2,
            optional=vllm_auto_tune.parse(
                "best_max_num_seqs: 4, best_num_batched_tokens: 2048, best_throughput: 1"
            )["throughput"]
            == 1,
        )
    elif name == "tuning":
        default = {k: v[0] for k, v in AXES.items()}
        rows = [dict(eligible=True, config_sha256=k, rate=v, wall_s=60) for k, v in (("a", 1), ("b", 2))]
        checks = dict(
            unique=len({c.sha256 for c in one_factor(default)}) == len(one_factor(default)),
            bounded=len(factorial(default, {"max_num_seqs": 8, "structure": "dag"})) == 1,
            winner=rank(rows)[0]["config_sha256"] == "b",
        )
    elif name == "overhead":
        base = json.loads((FIXTURES / "tuning/paired.json").read_text())
        result = compare(
            base, dict(base, arm="head100", rows=[dict(base["rows"][0], wall_ms=102, steps_ms=[21, 81])])
        )
        checks = dict(
            median=result["task_ms"]["median"] == 2,
            tail=result["step_ms"]["p99"] == 1,
            pending=result["target_met"] is None,
        )
    else:
        raise ValueError(name)
    if not all(checks.values()):
        raise AssertionError(checks)
    return dict(version=1, passed=True, checks=checks, evidence="cpu_control", live_results="not_run")
