"""Prompt-only HTTP traffic with recorded inter-turn waits."""

import json
import time

import httpx

from .driver import OpenLoopScheduler, timing
from .spec import local


class TranscriptTrafficDriver:
    def __init__(self, endpoint, *, phase, model, key, transport=None):
        if phase != "transcript":
            raise ValueError("explicit transcript phase required")
        self.endpoint, self.model, self.key, self.transport = local(endpoint), model, key, transport

    def run(self, workloads, arrivals, *, limits_ms=None):
        if not workloads:
            raise ValueError("invalid_workload")
        with httpx.Client(
            base_url=self.endpoint,
            transport=self.transport,
            trust_env=False,
            timeout=900,
            headers={"Authorization": "Bearer " + self.key},
        ) as client:

            def issue(index, first):
                chain = workloads[index % len(workloads)]
                rows = []
                for i, prompt in enumerate(chain.prompts):
                    start = time.monotonic()
                    token = None
                    with client.stream(
                        "POST",
                        "/v1/completions",
                        json=dict(
                            model=self.model, prompt=prompt, stream=True, temperature=0, max_tokens=128
                        ),
                    ) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if line == "data: [DONE]":
                                break
                            if (
                                line.startswith("data: ")
                                and json.loads(line[6:])["choices"][0]["text"]
                                and token is None
                            ):
                                token = time.monotonic()
                                first()
                    if token is None:
                        raise ValueError("telemetry_incomplete")
                    rows.append(timing(start, start, token, time.monotonic()))
                    if i + 1 < len(chain.prompts):
                        time.sleep(sum(d for _, _, d in chain.delays[i]))
                return rows

            report = OpenLoopScheduler(arrivals).run(issue)
        good = 0
        for row in report["rows"]:
            for i, r in enumerate(row["result"] or ()):
                if i == 0:
                    r.update(
                        timing(row["scheduled_start"], r["actual_start"], r["first_content"], r["completion"])
                    )
                if limits_ms and not row["warmup"]:
                    good += (
                        1000 * (r["first_content"] - r["scheduled_start"]) <= limits_ms["ttft"]
                        and 1000 * r["e2el_including_client_queue"] <= limits_ms["e2el"]
                    )
        report["server_goodput"] = good / report["wall_s"] if limits_ms else None
        return report
