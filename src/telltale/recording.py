"""Local span recording: an append-only, hash-chained ``spans.jsonl`` behind a bounded queue.

**Recording.** ``SpanRecorder.submit`` validates a finished span (``check_span_record``), checks it for secrets, and
puts it on a bounded queue without blocking the caller. One writer thread computes each line's ``recording_sha256``
(chained to the previous line), appends it, and flushes. ``synchronous=True`` writes inline instead (CPU gates and
tests that need a deterministic file at once).

**Bounds and evidence.** A full queue drops the span and counts it (``telemetry_dropped:queue_full``) with the
oldest queued span's wait as evidence. An exporter failure leaves the local file intact and marks the recorder
``telemetry_degraded:exporter_unavailable``; it never changes an agent verdict. A record that carries a known
secret value, a secret-like string, or a forbidden key is refused before anything is written or exported
(``telemetry_degraded:redaction_failed``): redaction failure fails the export closed. A local storage error
(``OSError`` writing ``spans.jsonl``) is ``infrastructure:span_storage`` and is raised by ``raise_for_storage``; it is
never folded into a timing result. ``health()`` reports all of it; missing spans make attribution ``incomplete``.

**Resume.** Opening an existing file reads it strictly first (``read_spans``): the chain continues from its last line
and spans already recorded are not written again (``already_recorded``), so a resumed episode's re-verified prefix
never duplicates a span. A torn last line is dropped only with ``resume=True``.

**Export.** ``OtlpJsonExporter`` posts OTLP/HTTP JSON to an explicit loopback endpoint only (``127.0.0.1``,
``localhost``, ``::1``); any other host is refused, so no trace leaves the machine. Part 2 adds the collector.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import ZERO_SHA256, canonical_json, chain_sha256, check_span_record

ENVIRONMENT_SECRETS = ("HF_TOKEN", "LOCAL_KEY")
DEFAULT_CAPACITY = 4096
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
FORBIDDEN_KEYS = frozenset({
    "authorization", "api_key", "hf_token", "local_key", "environ", "environment_variables", "env", "headers",
    "prompt", "raw_prompt", "messages", "reasoning_content", "password", "cookie",
})
_SENTINEL = object()


class SpanFormatError(ValueError):
    """``spans.jsonl`` is not a valid chained span file; ``line`` and ``field`` name the first problem."""

    def __init__(self, message: str, *, line: int | None = None, field: str | None = None) -> None:
        where = ", ".join(part for part in (f"line {line}" if line is not None else "", field or "") if part)
        super().__init__(f"{message} ({where})" if where else message)
        self.line = line
        self.field = field


class RedactionError(ValueError):
    """A span would carry a secret or a forbidden key; it is never written or exported."""


class SpanExporter(Protocol):
    def export(self, records: Sequence[Mapping[str, Any]]) -> None: ...


def _secret_patterns() -> Callable[[str], list[str]]:
    from waypoint.tasks import find_secrets

    return find_secrets


def check_redaction(record: Mapping[str, Any], secrets: Sequence[str]) -> None:
    """Refuse a record holding a known secret value, a secret-like string, or a forbidden key (``RedactionError``)."""
    text = canonical_json(dict(record))
    for value in secrets:
        if value and value in text:
            raise RedactionError("a span carries a known secret value")
    if _secret_patterns()(text):
        raise RedactionError("a span carries a secret-like string")

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if str(key).lower().replace("-", "_") in FORBIDDEN_KEYS:
                    raise RedactionError(f"a span carries the forbidden key {key!r}")
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(record)


def read_spans(path: str | Path, *, allow_torn_tail: bool = False) -> list[dict[str, Any]]:
    """Every record of a span file, checked: schema, chain, and one record per (trace, span)."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    tail = lines.pop()
    if tail and not allow_torn_tail:
        raise SpanFormatError("the span file ends with an unterminated line", line=len(lines) + 1, field="line")
    records: list[dict[str, Any]] = []
    previous = ZERO_SHA256
    seen: set[tuple[str, str]] = set()
    for index, line in enumerate(lines, start=1):
        try:
            record = strict_json_loads(line)
        except StrictJSONError as exc:
            raise SpanFormatError(f"not strict JSON: {exc}", line=index, field="line") from None
        problem = check_span_record(record)
        if problem is not None:
            raise SpanFormatError(problem[1], line=index, field=problem[0])
        if record["recording_sha256"] != chain_sha256(previous, record):
            raise SpanFormatError("the record or the chain before it changed", line=index, field="recording_sha256")
        identity = (record["trace_id"], record["span_id"])
        if identity in seen:
            raise SpanFormatError("a span is recorded twice", line=index, field="span_id")
        seen.add(identity)
        previous = record["recording_sha256"]
        records.append(record)
    return records


def trace_records(records: Iterable[Mapping[str, Any]], trace_id: str) -> list[dict[str, Any]]:
    return [dict(record) for record in records if record["trace_id"] == trace_id]


class SpanRecorder:
    """The bounded local recorder (module docstring)."""

    def __init__(self, path: str | Path, *, capacity: int = DEFAULT_CAPACITY, secrets: Sequence[str] = (),
                 exporter: SpanExporter | None = None, synchronous: bool = False, resume: bool = False,
                 clock: Callable[[], int] = time.monotonic_ns) -> None:
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.path = Path(path)
        self.capacity = capacity
        self.exporter = exporter
        self.synchronous = synchronous
        self._clock = clock
        environment = tuple(os.environ.get(name, "") for name in ENVIRONMENT_SECRETS)
        self._secrets = tuple(value for value in (*secrets, *environment) if value)
        if self.path.exists():
            if resume:
                data = self.path.read_bytes()
                if data and not data.endswith(b"\n"):
                    self.path.write_bytes(data[: data.rfind(b"\n") + 1])
            existing = read_spans(self.path)
        else:
            existing = []
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._previous = existing[-1]["recording_sha256"] if existing else ZERO_SHA256
        self._recorded = {(record["trace_id"], record["span_id"]) for record in existing}
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self.counts = {"submitted": 0, "written": 0, "dropped": 0, "already_recorded": 0, "redaction_failures": 0,
                       "exporter_failures": 0, "exported": 0}
        self.oldest_wait_ms: float | None = None
        self.storage_error: str | None = None
        self.closed = False
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=capacity)
        self._thread: threading.Thread | None = None
        if not synchronous:
            self._thread = threading.Thread(target=self._run, name="telltale-span-writer", daemon=True)
            self._thread.start()

    # Submission

    def submit(self, record: Mapping[str, Any]) -> bool:
        """Queue one finished span; ``False`` when it was dropped, refused, or already recorded."""
        if self.closed:
            raise RuntimeError("the span recorder is closed")
        record = dict(record)
        record.setdefault("recording_sha256", ZERO_SHA256)
        problem = check_span_record(record)
        if problem is not None:
            raise ValueError(f"invalid span record: {problem[0]}: {problem[1]}")
        with self._lock:
            self.counts["submitted"] += 1
            identity = (record["trace_id"], record["span_id"])
            if identity in self._recorded:
                self.counts["already_recorded"] += 1
                return False
            try:
                check_redaction(record, self._secrets)
            except RedactionError:
                self.counts["redaction_failures"] += 1
                return False
            self._recorded.add(identity)
        if self.synchronous:
            self._write(record)
            return self.storage_error is None
        try:
            self._queue.put_nowait((self._clock(), record))
        except queue.Full:
            with self._lock:
                self.counts["dropped"] += 1
                self._recorded.discard(identity)
                with self._queue.mutex:
                    head = self._queue.queue[0] if self._queue.queue else None
                if head is not None and head is not _SENTINEL:
                    wait = (self._clock() - head[0]) / 1e6
                    self.oldest_wait_ms = max(self.oldest_wait_ms or 0.0, round(wait, 3))
            return False
        return True

    # Writing

    def _write(self, record: dict[str, Any]) -> None:
        with self._write_lock:
            if self.storage_error is not None:
                return
            record["recording_sha256"] = chain_sha256(self._previous, record)
            line = canonical_json(record) + "\n"
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
            except OSError as exc:
                self.storage_error = f"{type(exc).__name__}: {exc}"
                return
            self._previous = record["recording_sha256"]
            with self._lock:
                self.counts["written"] += 1
        if self.exporter is not None:
            try:
                self.exporter.export([record])
            except Exception:
                with self._lock:
                    self.counts["exporter_failures"] += 1
            else:
                with self._lock:
                    self.counts["exported"] += 1

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is _SENTINEL:
                    return
                self._write(item[1])
            finally:
                self._queue.task_done()

    def flush(self, timeout: float = 30.0) -> bool:
        """Wait until every queued span is written; ``False`` on timeout."""
        if self.synchronous:
            return True
        deadline = time.monotonic() + timeout
        while self._queue.unfinished_tasks:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.005)
        return True

    def close(self, timeout: float = 30.0) -> None:
        if self.closed:
            return
        self.flush(timeout)
        self.closed = True
        if self._thread is not None:
            self._queue.put(_SENTINEL)
            self._thread.join(timeout)

    # Evidence

    def health(self) -> dict[str, Any]:
        with self._lock:
            counts = dict(self.counts)
        reasons = []
        if self.storage_error is not None:
            reasons.append("infrastructure:span_storage")
        if counts["dropped"]:
            reasons.append("telemetry_dropped:queue_full")
        if counts["exporter_failures"]:
            reasons.append("telemetry_degraded:exporter_unavailable")
        if counts["redaction_failures"]:
            reasons.append("telemetry_degraded:redaction_failed")
        status = "ok" if not reasons else reasons[0].split(":", 1)[0]
        return {"status": status, "reasons": reasons, "counts": counts, "capacity": self.capacity,
                "oldest_wait_ms": self.oldest_wait_ms, "storage_error": self.storage_error is not None,
                "path": self.path.name}

    def raise_for_storage(self) -> None:
        if self.storage_error is not None:
            from .types import TelltaleError

            raise TelltaleError("the local span file could not be written; this is infrastructure, not a timing "
                                "result", field="spans.jsonl", reason_code="infrastructure:span_storage")

    def __enter__(self) -> SpanRecorder:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


# Loopback OTLP/HTTP JSON


_KINDS = {"internal": 1, "server": 2, "client": 3, "producer": 4, "consumer": 5}
_STATUS = {"unset": 0, "ok": 1, "error": 2}


def _otlp_value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_otlp_value(item) for item in value]}}
    return {"stringValue": str(value)}


def _otlp_attributes(values: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [{"key": key, "value": _otlp_value(value)} for key, value in sorted(values.items())]


def otlp_json(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """OTLP/HTTP JSON ``ExportTraceServiceRequest`` for span records (one resource per distinct resource block)."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        groups.setdefault(canonical_json(record["resource"]), []).append(record)
    resource_spans = []
    for resource_key, items in groups.items():
        spans = []
        for record in items:
            span = {
                "traceId": record["trace_id"], "spanId": record["span_id"], "name": record["operation"],
                "kind": _KINDS[record["span_kind"]], "startTimeUnixNano": str(record["start_wall_ns"]),
                "endTimeUnixNano": str(record["end_wall_ns"]),
                "attributes": _otlp_attributes(record["attributes"]),
                "events": [{"timeUnixNano": str(event["time_ns"]), "name": event["name"],
                            "attributes": _otlp_attributes(event["attributes"])} for event in record["events"]],
                "links": [{"traceId": link["trace_id"], "spanId": link["span_id"],
                           "attributes": _otlp_attributes(link["attributes"])} for link in record["links"]],
                "status": {"code": _STATUS[record["status"]],
                           **({"message": record["error_type"]} if record["error_type"] else {})},
            }
            if record["parent_span_id"] is not None:
                span["parentSpanId"] = record["parent_span_id"]
            spans.append(span)
        resource_spans.append({"resource": {"attributes": _otlp_attributes(json.loads(resource_key))},
                               "scopeSpans": [{"scope": {"name": "telltale", "version": "1"}, "spans": spans}]})
    return {"resourceSpans": resource_spans}


def check_loopback(endpoint: str) -> str:
    parts = urlsplit(endpoint)
    if (parts.scheme != "http" or parts.hostname not in LOOPBACK_HOSTS or parts.username is not None
            or parts.password is not None or parts.query or parts.fragment):
        raise ValueError("OTLP export goes to an explicit http loopback endpoint only (127.0.0.1, localhost, ::1); "
                         "no SaaS or remote collector")
    return endpoint.rstrip("/")


class OtlpJsonExporter:
    """Posts OTLP/HTTP JSON to a loopback collector (module docstring). ``transport`` lets tests fake the collector."""

    def __init__(self, endpoint: str, *, timeout: float = 5.0, transport: Any = None) -> None:
        import httpx

        self.endpoint = check_loopback(endpoint)
        self._client = httpx.Client(timeout=timeout, transport=transport, trust_env=False)

    def export(self, records: Sequence[Mapping[str, Any]]) -> None:
        response = self._client.post(f"{self.endpoint}/v1/traces", json=otlp_json(records),
                                     headers={"Content-Type": "application/json"})
        if response.status_code >= 300:
            raise RuntimeError(f"collector answered HTTP {response.status_code}")
        if response.content and response.json().get("partialSuccess", {}).get("rejectedSpans", 0) not in (0, "0"):
            raise RuntimeError("telemetry_dropped: collector rejected spans")

    def close(self) -> None:
        self._client.close()


__all__ = [
    "DEFAULT_CAPACITY",
    "LOOPBACK_HOSTS",
    "OtlpJsonExporter",
    "RedactionError",
    "SpanExporter",
    "SpanFormatError",
    "SpanRecorder",
    "check_loopback",
    "check_redaction",
    "otlp_json",
    "read_spans",
    "trace_records",
]
