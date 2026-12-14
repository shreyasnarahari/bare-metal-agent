"""Precompute deadlines independently of service time."""

import random


def schedule(spec):
    rng = random.Random(spec.seed)
    elapsed = 0.0
    times = []
    for _ in range(spec.count):
        if spec.duration_s is not None and elapsed >= spec.duration_s:
            break
        times.append(elapsed)
        if spec.process == "constant":
            elapsed += 1 / spec.rate
        elif spec.process == "poisson":
            elapsed += rng.expovariate(spec.rate)
        else:
            elapsed += rng.gammavariate(spec.burstiness, 1 / (spec.rate * spec.burstiness))
    return tuple(times)


def levels(sweep, *, requests_per_task):
    from .spec import number

    number(requests_per_task, positive=True)
    stable = [
        number(r["rate"], positive=True) for r in sweep if r["over_saturation"] is False and not r["errors"]
    ]
    if len(stable) < 2 or not any(r["over_saturation"] for r in sweep):
        raise ValueError("insufficient_evidence:saturation")
    cap = max(stable) / requests_per_task
    return dict(low=min(min(stable) / requests_per_task, cap * 0.5), medium=cap * 0.7, high=cap * 0.95)
