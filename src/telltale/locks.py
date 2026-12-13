"""The strict additive upstream lock (``evaluation/locks/telltale.json``) and its verification against the repository.

Telltale never copies or changes an existing pin. Its lock names the Plumbline and Whetstone locks by path and exact
file SHA-256 and lists the values it relies on as JSON pointers into them (``references.*.pins``); ``verify_lock``
re-reads those files and compares every pointer exactly, so a changed upstream lock is
``unsupported:identity_mismatch`` naming the pointer, never a silent drift. The rest of the lock records the live-only
OpenTelemetry packages, the GenAI semantic-convention commit and file hashes, the W3C limits, vLLM's tracing source
hashes, the brief's FP8 model identities, and the brief's canvas revision. The lock is read with the strict JSON
loader; unknown or missing top-level keys are refused.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from toolsmith.json_utils import StrictJSONError, strict_json_loads

from . import semconv
from .context import MAX_TRACESTATE_BYTES, MAX_TRACESTATE_MEMBERS, PROPAGATED_HEADERS
from .types import TelltaleError

ROOT = Path(__file__).resolve().parents[2]
LOCK_PATH = ROOT / "evaluation" / "locks" / "telltale.json"
LOCK_VERSION = 1
TOP_FIELDS = ("version", "inspected_utc", "note", "references", "packages", "semconv", "w3c", "vllm_tracing",
              "models", "brief", "observability")
REFERENCES = ("plumbline_lock", "whetstone_lock")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")


class LockError(TelltaleError):
    def __init__(self, message: str, *, field: str, reason_code: str = "unsupported:identity_mismatch") -> None:
        super().__init__(message, field=field, reason_code=reason_code)


def resolve_pointer(document: Any, pointer: str) -> Any:
    """The value at a JSON pointer (``/a/b/c``; ``~1`` and ``~0`` escapes); ``KeyError`` when absent."""
    if not pointer.startswith("/"):
        raise KeyError(pointer)
    value = document
    for raw in pointer[1:].split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(value, Mapping) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            raise KeyError(pointer)
    return value


@dataclass(frozen=True)
class TelltaleLock:
    document: Mapping[str, Any]
    file_sha256: str

    def model(self, key: str) -> Mapping[str, Any]:
        try:
            return self.document["models"][key]
        except KeyError:
            raise LockError(f"no locked model {key!r}", field=f"models/{key}") from None

    def reference_pin(self, reference: str, pointer: str) -> Any:
        return self.document["references"][reference]["pins"][pointer]

    def identity(self) -> dict[str, Any]:
        return {"version": self.document["version"], "file_sha256": self.file_sha256,
                "genai_commit": self.document["semconv"]["genai_commit"],
                "otel": self.document["packages"]["opentelemetry"]["api"],
                "references": {name: self.document["references"][name]["file_sha256"] for name in REFERENCES}}


def check_lock(document: Any) -> None:
    """Structural rules; ``LockError`` names the first broken field."""
    if not isinstance(document, Mapping) or set(document) != set(TOP_FIELDS):
        raise LockError(f"the lock has exactly {list(TOP_FIELDS)}", field="lock")
    if document["version"] != LOCK_VERSION:
        raise LockError(f"version must be {LOCK_VERSION}", field="version")
    obs = document["observability"]
    if set(obs["assets"]) != {"jaeger", "otelcol-contrib", "prometheus"}:
        raise LockError("static binaries", field="observability/assets")
    for name, asset in obs["assets"].items():
        if (not asset["url"].startswith("https://github.com/") or asset["size"] <= 0
                or not _COMMIT.fullmatch(asset["commit"]) or not _SHA256.fullmatch(asset["sha256"])
                or not _SHA256.fullmatch(asset["executable_sha256"])):
            raise LockError("invalid release", field=f"observability/assets/{name}")
    for name in ("obs", "vllm"):
        for package, digest in obs["environments"][name].items():
            if not re.fullmatch(r"[a-z0-9.-]+==[a-z0-9.+]+", package) or not _SHA256.fullmatch(digest):
                raise LockError("invalid wheel", field=f"observability/environments/{name}/{package}")
    references = document["references"]
    if not isinstance(references, Mapping) or set(references) != set(REFERENCES):
        raise LockError(f"references are exactly {list(REFERENCES)}", field="references")
    for name in REFERENCES:
        item = references[name]
        if not isinstance(item, Mapping) or set(item) != {"path", "file_sha256", "pins"}:
            raise LockError("a reference has exactly path, file_sha256 and pins", field=f"references/{name}")
        if not isinstance(item["file_sha256"], str) or not _SHA256.fullmatch(item["file_sha256"]):
            raise LockError("file_sha256 is a sha256 digest", field=f"references/{name}/file_sha256")
        if not isinstance(item["pins"], Mapping) or not item["pins"] or not all(
                isinstance(pointer, str) and pointer.startswith("/") for pointer in item["pins"]):
            raise LockError("pins map JSON pointers to exact values", field=f"references/{name}/pins")
    otel = document["packages"].get("opentelemetry") if isinstance(document["packages"], Mapping) else None
    if not isinstance(otel, Mapping) or otel.get("status") != "live_environment_only_not_core":
        raise LockError("OpenTelemetry packages are live-environment only", field="packages/opentelemetry")
    if not _COMMIT.fullmatch(str(otel.get("source_commit", ""))):
        raise LockError("the OTel source commit is a full sha", field="packages/opentelemetry/source_commit")
    for name, digest in (otel.get("wheel_sha256") or {}).items():
        if not _SHA256.fullmatch(str(digest)):
            raise LockError("wheel hashes are sha256 digests", field=f"packages/opentelemetry/wheel_sha256/{name}")
    sem = document["semconv"]
    if sem.get("genai_commit") != semconv.GENAI_SEMCONV_COMMIT:
        raise LockError("the GenAI semconv commit differs from the code's pinned mapping", field="semconv/genai_commit")
    if sem.get("stability") != "development" or sem.get("content_default") != semconv.CONTENT_CAPTURE_DEFAULT:
        raise LockError("GenAI conventions are Development status with NO_CONTENT by default", field="semconv")
    if not all(_SHA256.fullmatch(str(digest)) for digest in (sem.get("files_sha256") or {}).values()):
        raise LockError("semconv file hashes are sha256 digests", field="semconv/files_sha256")
    w3c = document["w3c"]
    if (tuple(w3c.get("propagated_headers") or ()) != PROPAGATED_HEADERS
            or w3c.get("tracestate_max_members") != MAX_TRACESTATE_MEMBERS
            or w3c.get("tracestate_max_bytes") != MAX_TRACESTATE_BYTES or w3c.get("traceparent_version") != "00"):
        raise LockError("the W3C limits differ from the code's", field="w3c")
    tracing = document["vllm_tracing"]
    if tuple(tracing.get("allowlisted_headers") or ()) != PROPAGATED_HEADERS:
        raise LockError("vLLM's allowlisted trace headers are traceparent and tracestate", field="vllm_tracing")
    for key, model in document["models"].items():
        if not isinstance(model, Mapping) or not _COMMIT.fullmatch(str(model.get("revision", ""))):
            raise LockError("a locked model names a full revision", field=f"models/{key}/revision")
        if not _SHA256.fullmatch(str(model.get("config_sha256", ""))) or not model.get("weights_sha256"):
            raise LockError("a locked model names its config and weight hashes", field=f"models/{key}")


def load_lock(path: str | Path = LOCK_PATH) -> TelltaleLock:
    path = Path(path)
    data = path.read_bytes()
    try:
        document = strict_json_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, StrictJSONError) as exc:
        raise LockError(f"the lock is not strict JSON: {exc}", field="file") from None
    check_lock(document)
    return TelltaleLock(document, hashlib.sha256(data).hexdigest())


def verify_lock(lock: TelltaleLock, *, root: str | Path = ROOT) -> dict[str, Any]:
    """Re-read every referenced lock and compare its file hash and every pinned pointer exactly."""
    root = Path(root)
    checked: dict[str, Any] = {}
    for name in REFERENCES:
        item = lock.document["references"][name]
        path = root / item["path"]
        if not path.is_file():
            raise LockError(f"{item['path']} is missing", field=f"references/{name}/path")
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != item["file_sha256"]:
            raise LockError(f"{item['path']} changed since Telltale pinned it", field=f"references/{name}/file_sha256")
        document = strict_json_loads(data.decode("utf-8"))
        for pointer, expected in item["pins"].items():
            try:
                actual = resolve_pointer(document, pointer)
            except KeyError:
                raise LockError(f"{item['path']} has no {pointer}", field=f"references/{name}/pins{pointer}") from None
            if actual != expected or type(actual) is not type(expected):
                raise LockError(f"{item['path']}{pointer} is not the pinned value",
                                field=f"references/{name}/pins{pointer}")
        checked[name] = {"path": item["path"], "file_sha256": digest, "pins": len(item["pins"])}
    return {"lock_sha256": lock.file_sha256, "references": checked, "verified": True}


__all__ = ["LOCK_PATH", "LockError", "TelltaleLock", "check_lock", "load_lock", "resolve_pointer", "verify_lock"]
