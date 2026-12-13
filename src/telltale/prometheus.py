"""Local Prometheus text and matrix adapters. No quantile aggregation."""

import json
import math
import re

import httpx

from .metrics import METRICS, number
from .recording import check_loopback

_LINE = re.compile(r"([\w:]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\d+)?")
_LABEL = re.compile(r'(\w+)=("(?:[^"\\]|\\.)*")(?:,\s*|$)')


def spec_for(name):
    if name in METRICS:
        return METRICS[name]
    base, _, suffix = name.rpartition("_")
    if suffix in ("bucket", "sum", "count") and base in METRICS and METRICS[base].kind == "histogram":
        return METRICS[base]


def parse(text):
    seen = set()
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _LINE.fullmatch(line)
        if not match:
            raise ValueError("metric line")
        name, raw, value = match.groups()
        spec = spec_for(name)
        if not spec:
            continue
        labels = {}
        while raw:
            label = _LABEL.match(raw)
            if not label or label[1] in labels:
                raise ValueError("labels")
            labels[label[1]] = json.loads(label[2])
            raw = raw[label.end() :]
        validate_labels(name, labels)
        key = (name, tuple(sorted(labels.items())))
        if key in seen:
            raise ValueError("duplicate sample")
        seen.add(key)
        yield {"name": name, "labels": labels, "value": number(value)}


def validate_labels(name, labels):
    allowed = set(spec_for(name).labels)
    if name.endswith("_bucket"):
        allowed.add("le")
        if labels.get("le") != "+Inf":
            number(labels["le"])
    if labels.keys() - allowed or any(not isinstance(v, str) or len(v) > 128 for v in labels.values()):
        raise ValueError("labels")


def query_range(url, name, start, end, step=1, *, transport=None):
    if not spec_for(name) or not 0 <= start <= end or step <= 0 or (end - start) / step > 11000:
        raise ValueError("range")
    # Prometheus evaluates at millisecond resolution. Never include an earlier task's sample.
    start, end = math.ceil(start * 1000) / 1000, math.floor(end * 1000) / 1000
    if start > end:
        return []
    with httpx.Client(trust_env=False, transport=transport) as client:
        result = client.get(
            check_loopback(url) + "/api/v1/query_range", params=dict(query=name, start=start, end=end, step=step)
        )
        result.raise_for_status()
        payload = result.json()
    if payload["status"] != "success" or payload["data"]["resultType"] != "matrix" or payload.get("warnings"):
        raise ValueError("incomplete matrix")
    rows = []
    for series in payload["data"]["result"]:
        labels = dict(series["metric"])
        if labels.pop("__name__") != name:
            raise ValueError("metric name")
        job = labels.pop("job", None)
        instance = labels.pop("instance", None)
        if instance and not re.fullmatch(r"127\.0\.0\.1:\d+", instance):
            raise ValueError("instance")
        validate_labels(name, labels)
        last = -1
        for t, v in series["values"]:
            if not start <= t <= end or t <= last:
                raise ValueError("timestamp")
            rows.append(dict(name=name, job=job, instance=instance, labels=labels, time=t, value=number(v)))
            last = t
    return rows


def counter_segments(values):
    segments = []
    previous = None
    for value in values:
        current = number(value)
        if previous is None or current < previous:
            segments.append([])
        else:
            segments[-1].append(current - previous)
        previous = current
    return segments


def prefix_ratio(hits, queries):
    if len(hits) != len(queries):
        raise ValueError("unequal windows")
    h, q = counter_segments(hits), counter_segments(queries)
    if len(h) != 1 or len(q) != 1 or not sum(q[0]):
        return None
    if sum(h[0]) > sum(q[0]):
        raise ValueError("hits exceed queries")
    return sum(h[0]) / sum(q[0])


def quantile_bounds(buckets, quantile=0.95):
    """Cumulative bucket deltas from a single server segment."""
    if not 0 < quantile <= 1:
        raise ValueError("quantile")
    rows = sorted((float(bound), number(count)) for bound, count in buckets.items())
    if not rows or rows[-1][0] != math.inf or any(a >= b or x > y for (a, x), (b, y) in zip(rows, rows[1:])):
        raise ValueError("buckets")
    lower = 0
    for upper, count in rows:
        if not upper >= 0:
            raise ValueError("bucket bound")
        if rows[-1][1] and count >= rows[-1][1] * quantile:
            return (lower, upper if math.isfinite(upper) else None)
        lower = upper
