"""Telltale run manifests (``TELLTALE_MANIFEST_VERSION = 1``) and the closed trace schema, with first-difference
diagnostics.

A manifest pins everything a run's evidence depends on: the code commit, the SLO identity (digest and approval state),
the lock identity, the model profile identity, the trace schema and semantic-convention identities, the telemetry mode
(off, local, or loopback OTLP; sampling 100%; content ``NO_CONTENT``; queue capacity; journal correlation), the runtime
record, the shape and affinity policy, and the baseline declaration status. ``created_at`` is the only non-identity
field. ``open_manifest`` creates a manifest atomically or verifies an existing one; any difference is a
``ManifestMismatch`` naming the first differing JSON path, so a resumed or replayed run can never silently change an
identity. A changed identity needs a new run id.

``evaluation/data/telltale_trace_schema_v1.json`` is the closed span/category/status schema; ``trace_schema()``
regenerates it from the code and ``check_trace_schema`` requires the file to equal it exactly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolsmith.json_utils import strict_json_loads

from . import semconv
from .context import KNOWN_FLAGS, MAX_TRACESTATE_BYTES, MAX_TRACESTATE_MEMBERS, PROPAGATED_HEADERS
from .types import (
    CLOCK_QUALITIES,
    COMPONENTS,
    DROPPED_FIELDS,
    SOURCE_FIELDS,
    SPAN_FIELDS,
    SPAN_SCHEMA_VERSION,
    VOLATILE_SPAN_FIELDS,
    EvidenceClass,
    TelltaleError,
    canonical_json,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "evaluation" / "data" / "telltale_trace_schema_v1.json"
TELLTALE_MANIFEST_VERSION = 1
MANIFEST_FIELDS = ("version", "run_id", "phase", "evidence_class", "created_at", "code", "slo", "lock", "profile",
                   "trace_schema", "semconv", "telemetry", "runtime", "shape", "baseline")
NON_IDENTITY_FIELDS = ("created_at",)
PHASES = ("contract_gate", "trace_gate", "capacity_probe", "tokenizer_probe", "trace_smoke", "bringup", "m0", "analyzer_smoke")
TELEMETRY_MODES = ("off", "local", "loopback_otlp")
AFFINITIES = ("pinned", "work_conserving")
SHAPES = ("wide", "tall")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")


class ManifestMismatch(TelltaleError):
    def __init__(self, message: str, *, field: str) -> None:
        super().__init__(message, field=field, reason_code="unsupported:identity_mismatch")


def first_difference(left: Any, right: Any, path: str = "") -> str | None:
    """A JSON-pointer-like path to the first place two values differ (``None`` when equal)."""
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                return f"{path}/{key}"
            found = first_difference(left[key], right[key], f"{path}/{key}")
            if found is not None:
                return found
        return None
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return path or "/"
        for index, (a, b) in enumerate(zip(left, right)):
            found = first_difference(a, b, f"{path}/{index}")
            if found is not None:
                return found
        return None
    if type(left) is not type(right) or left != right:
        return path or "/"
    return None


# The closed trace schema


def trace_schema() -> dict[str, Any]:
    """The closed span/category/status schema the code enforces (written to ``SCHEMA_PATH``)."""
    return {
        "schema": "telltale_trace_schema", "version": SPAN_SCHEMA_VERSION,
        "span_fields": list(SPAN_FIELDS), "volatile_fields": sorted(VOLATILE_SPAN_FIELDS),
        "operations": dict(semconv.OPERATIONS), "server_kind_chat_category": "server",
        "categories": list(semconv.CATEGORIES), "span_kinds": list(semconv.SPAN_KINDS),
        "statuses": list(semconv.SPAN_STATUSES), "error_type": "required exactly when status is error; a stable code",
        "clock_qualities": list(CLOCK_QUALITIES), "source_fields": list(SOURCE_FIELDS), "components": list(COMPONENTS),
        "dropped_fields": list(DROPPED_FIELDS),
        "attributes": dict(sorted(semconv.ATTRIBUTES.items())), "volatile_attributes": sorted(semconv.VOLATILE_ATTRIBUTES),
        "refused_content_attributes": sorted(semconv.CONTENT_ATTRIBUTES),
        "resource_attributes": dict(semconv.RESOURCE_ATTRIBUTES),
        "events": {name: sorted(keys) for name, keys in sorted(semconv.EVENTS.items())},
        "bounds": {"max_string": semconv.MAX_STRING, "max_array": semconv.MAX_ARRAY,
                   "max_attributes": semconv.MAX_ATTRIBUTES, "max_events": semconv.MAX_EVENTS,
                   "max_links": semconv.MAX_LINKS},
        "correlation": {"field": "trace", "keys": ["trace_id", "span_id"], "trace_id": "32 lower hex, nonzero",
                        "span_id": "16 lower hex, nonzero", "journal_version": 1},
        "w3c": {"traceparent_version": "00", "known_flags": list(KNOWN_FLAGS),
                "propagated_headers": list(PROPAGATED_HEADERS), "tracestate_max_members": MAX_TRACESTATE_MEMBERS,
                "tracestate_max_bytes": MAX_TRACESTATE_BYTES},
        "span_ids": "sha256(trace_id, parent_span_id, structural key)[:16]; trace ids are random",
        "duration": "monotonic end minus monotonic start of one process; wall times are never subtracted across processes",
        "semconv": {"genai_commit": semconv.GENAI_SEMCONV_COMMIT, "stability": semconv.SEMCONV_STABILITY,
                    "content_default": semconv.CONTENT_CAPTURE_DEFAULT},
    }


def schema_text() -> str:
    return json.dumps(trace_schema(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def check_trace_schema(path: str | Path = SCHEMA_PATH) -> dict[str, Any]:
    """The schema file must equal the code's schema exactly; returns its identity."""
    path = Path(path)
    data = path.read_bytes()
    document = strict_json_loads(data.decode("utf-8"))
    difference = first_difference(document, trace_schema())
    if difference is not None:
        raise ManifestMismatch("the trace schema file differs from the code", field=f"trace_schema{difference}")
    return {"version": SPAN_SCHEMA_VERSION, "file_sha256": hashlib.sha256(data).hexdigest()}


# Manifests


def code_identity(commit: str | None = None) -> dict[str, Any]:
    """The repository commit (``git rev-parse HEAD`` when not given) and whether the tree was dirty is not hashed."""
    if commit is None:
        try:
            commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                    timeout=10).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            commit = None
    from . import __version__

    return {"commit": commit, "telltale_version": __version__}


def telemetry_identity(*, mode: str, content: Mapping[str, Any], queue_capacity: int | None,
                       journal_correlation: bool) -> dict[str, Any]:
    if mode not in TELEMETRY_MODES:
        raise ValueError(f"telemetry mode is one of {TELEMETRY_MODES}")
    if content.get("effective") != semconv.CONTENT_CAPTURE_DEFAULT:
        raise ValueError("spans never carry content")
    return {"mode": mode, "sampling": 1.0, "content": dict(content), "queue_capacity": queue_capacity,
            "journal_correlation": bool(journal_correlation), "propagated_headers": list(PROPAGATED_HEADERS)}


def build_manifest(*, run_id: str, phase: str, evidence_class: EvidenceClass | str, slo: Mapping[str, Any],
                   lock: Mapping[str, Any], profile: Mapping[str, Any], telemetry: Mapping[str, Any],
                   runtime: Mapping[str, Any] | None, shape: str, affinity: str, baseline: Mapping[str, Any],
                   code: Mapping[str, Any] | None = None, trace_schema_identity: Mapping[str, Any] | None = None,
                   serving_observability: Mapping[str, Any] | None = None, created_at: str | None = None) -> dict[str, Any]:
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id is a short filename-safe identifier")
    if phase not in PHASES:
        raise ValueError(f"phase is one of {PHASES}")
    if shape not in SHAPES or affinity not in AFFINITIES:
        raise ValueError(f"shape is one of {SHAPES} and affinity one of {AFFINITIES}; the policies are never mixed")
    semconv_identity = semconv.identity()
    return {
        "version": TELLTALE_MANIFEST_VERSION, "run_id": run_id, "phase": phase,
        "evidence_class": EvidenceClass(evidence_class).value,
        "created_at": created_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "code": dict(code) if code is not None else code_identity(),
        "slo": dict(slo), "lock": dict(lock), "profile": dict(profile),
        "trace_schema": dict(trace_schema_identity) if trace_schema_identity is not None else check_trace_schema(),
        "semconv": {"genai_commit": semconv_identity["genai_commit"],
                    "sha256": hashlib.sha256(canonical_json(semconv_identity).encode()).hexdigest()},
        "telemetry": dict(telemetry), "runtime": dict(runtime) if runtime is not None else None,
        **({"serving_observability": dict(serving_observability)} if serving_observability is not None else {}),
        "shape": {"shape": shape, "affinity": affinity}, "baseline": dict(baseline),
    }


def identity_view(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in manifest.items() if key not in NON_IDENTITY_FIELDS}


def manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(identity_view(manifest)).encode()).hexdigest()


def check_manifest(manifest: Any) -> None:
    if not isinstance(manifest, Mapping) or set(manifest) - {"serving_observability"} != set(MANIFEST_FIELDS):
        raise ManifestMismatch(f"a manifest has exactly {list(MANIFEST_FIELDS)}", field="manifest")
    if manifest["version"] != TELLTALE_MANIFEST_VERSION:
        raise ManifestMismatch(f"manifest version must be {TELLTALE_MANIFEST_VERSION}", field="version")


def require_match(recorded: Mapping[str, Any], current: Mapping[str, Any]) -> None:
    check_manifest(recorded)
    check_manifest(current)
    difference = first_difference(identity_view(recorded), identity_view(current))
    if difference is not None:
        raise ManifestMismatch("the run's identity changed; a changed identity needs a new run id", field=difference)


def open_manifest(path: str | Path, manifest: Mapping[str, Any]) -> dict[str, Any]:
    """Create ``path`` atomically, or verify the existing manifest; returns the stored manifest."""
    path = Path(path)
    check_manifest(manifest)
    if path.exists():
        recorded = strict_json_loads(path.read_text(encoding="utf-8"))
        require_match(recorded, manifest)
        return dict(recorded)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(dict(manifest), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)
    return dict(manifest)


__all__ = [
    "MANIFEST_FIELDS",
    "ManifestMismatch",
    "PHASES",
    "SCHEMA_PATH",
    "TELLTALE_MANIFEST_VERSION",
    "build_manifest",
    "check_manifest",
    "check_trace_schema",
    "code_identity",
    "first_difference",
    "identity_view",
    "manifest_sha256",
    "open_manifest",
    "require_match",
    "schema_text",
    "telemetry_identity",
    "trace_schema",
]
