"""Jaeger v3 OTLP/JSON. Page by known trace ids, preserving the local chain."""

import time

import httpx

from .context import is_span_id, is_trace_id
from .recording import check_loopback


class Jaeger:
    def __init__(self, url, transport=None):
        self.url = check_loopback(url)
        self.transport = transport

    def fetch(self, trace_id):
        if not is_trace_id(trace_id):
            raise ValueError("trace_id")
        with httpx.Client(trust_env=False, transport=self.transport) as client:
            response = client.get(f"{self.url}/api/v3/traces/{trace_id}")
            if response.status_code == 404:
                return {}
            response.raise_for_status()
            payload = response.json()
        rows = {}
        for resource in payload.get("result", payload)["resourceSpans"]:
            for scope in resource["scopeSpans"]:
                for span in scope["spans"]:
                    sid = span["spanId"].zfill(16)
                    start, end = int(span["startTimeUnixNano"]), int(span["endTimeUnixNano"])
                    if (
                        span["traceId"].zfill(32) != trace_id
                        or not is_span_id(sid)
                        or sid in rows
                        or not 0 <= start <= end
                    ):
                        raise ValueError("invalid Jaeger span")
                    parent = span.get("parentSpanId")
                    rows[sid] = {
                        "parent_span_id": parent.zfill(16) if parent and int(parent, 16) else None,
                        "start_wall_ns": start,
                        "end_wall_ns": end,
                    }
        return rows

    def pages(self, trace_ids, page_size=32):
        if not 1 <= page_size <= 128:
            raise ValueError("page_size")
        for start in range(0, len(trace_ids), page_size):
            yield {key: self.fetch(key) for key in trace_ids[start : start + page_size]}

    def wait(self, records, timeout=15):
        trace_id = records[0]["trace_id"]
        deadline = time.monotonic() + timeout
        while True:
            rows = self.fetch(trace_id)
            if all(r["span_id"] in rows for r in records):
                for record in records:
                    for key, value in rows[record["span_id"]].items():
                        # Badger v2.23 reads an instantaneous span back with duration 1 ns.
                        # Keep its observed endpoint, but charge the original zero duration.
                        instant = (
                            key == "end_wall_ns"
                            and record["start_wall_ns"] == record[key]
                            and value == record[key] + 1
                        )
                        if (record[key] != value and not instant) or record["trace_id"] != trace_id:
                            raise ValueError(f"Jaeger/{record['span_id']}/{key}")
                return rows
            if time.monotonic() >= deadline:
                raise TimeoutError("missing or sampled-out Jaeger spans")
            time.sleep(0.25)
