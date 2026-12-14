"""The strict additive upstream lock (``evaluation/locks/telltale.json``) and its verification against the repository.

Telltale never copies or changes an existing pin. Its lock names the Plumbline and Whetstone locks by path and exact
file SHA-256 and lists the values it relies on as JSON pointers into them (``references.*.pins``); ``verify_lock``
re-reads those files and compares every pointer exactly, so a changed upstream lock is
``unsupported:identity_mismatch`` naming the pointer, never a silent drift. The rest of the lock records the live-only
OpenTelemetry packages, the GenAI semantic-convention commit and file hashes, the W3C limits, vLLM's tracing source
hashes, the brief's FP8 model identities, and the brief's canvas revision. Part 3 adds ``guards``: each guard model's
complete loading-file inventory (size and SHA-256 per file), the Presidio/spaCy wheels, the separate hash-pinned guard
environment, the PII profile, the guard datasets (revisions, files, licenses, gating) and the excluded options. The
lock is read with the strict JSON loader; unknown or missing top-level keys are refused.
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
              "models", "brief", "observability", "guards", "benchmarks", "native")
GUARD_MODELS = ("deberta-v3-base-prompt-injection-v2", "qwen3guard-gen-0.6b", "qwen3guard-gen-4b", "qwen3guard-stream-0.6b")
GUARD_DATASETS = ("deepset-prompt-injections", "jbb-behaviors", "wildguardmix", "xstest", "toxic-chat")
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
    for name in ("obs", "vllm", "guidellm"):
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
    check_guards(document["guards"])
    drivers = document["benchmarks"]
    if (drivers.get("vllm_commit") != references["plumbline_lock"]["pins"]["/vllm/commit"]
            or not _COMMIT.fullmatch(drivers.get("guidellm_commit", ""))
            or len(drivers.get("files", {})) != 4
            or not all(_SHA256.fullmatch(v) for v in drivers["files"].values())
            or obs["environments"]["guidellm"].get("guidellm==0.9.0") !=
            "a59bbfcfac3edf5f53f37654d12136a8468236c9cd16d9f2534d5363e85aa673"):
        raise LockError("invalid benchmark pin", field="benchmarks")
    check_native(document["native"])


def check_native(native: Any) -> None:
    """The optional M9 pins: upstream commits and inspected digests; never a core dependency."""
    if not isinstance(native, Mapping) or native.get("status") != "optional_m9_not_core":
        raise LockError("native work is optional and never core", field="native/status")
    otel, hdr = native.get("opentelemetry_cpp") or {}, native.get("hdrhistogram_c") or {}
    if (otel.get("version") != "1.30.0" or not _COMMIT.fullmatch(str(otel.get("commit", "")))
            or not _SHA256.fullmatch(str(otel.get("inspected_sha256", "")))
            or otel.get("use") != "reference_only_not_compiled"):
        raise LockError("the OTel C++ reference pin", field="native/opentelemetry_cpp")
    if (hdr.get("version") != "0.12.1" or not _COMMIT.fullmatch(str(hdr.get("commit", "")))
            or not all(_SHA256.fullmatch(str(hdr.get(key, ""))) for key in
                       ("header_sha256", "license_sha256", "copying_sha256"))
            or set(hdr.get("licenses") or ()) != {"CC0-1.0", "BSD-2-Clause"}):
        raise LockError("the HdrHistogram_c pin keeps its digests and declared licenses", field="native/hdrhistogram_c")
    if (native.get("final_gate") or {}).get("version") != 1:
        raise LockError("the final gate version", field="native/final_gate")


def _files(files: Any, field: str) -> None:
    if not isinstance(files, Mapping) or not files:
        raise LockError("a file inventory is a non-empty object", field=field)
    for name, pin in files.items():
        if (not isinstance(pin, Mapping) or set(pin) != {"size", "sha256"} or type(pin["size"]) is not int
                or pin["size"] <= 0 or not _SHA256.fullmatch(str(pin["sha256"]))):
            raise LockError("each file has exactly a positive size and a sha256", field=f"{field}/{name}")


def check_guards(guards: Any) -> None:
    """Structural rules for the part 3 ``guards`` section."""
    if not isinstance(guards, Mapping) or guards.get("status") != "live_environment_only_not_core":
        raise LockError("guard packages and models are live-environment only", field="guards/status")
    if set(guards.get("models") or ()) != set(GUARD_MODELS):
        raise LockError(f"guard models are exactly {list(GUARD_MODELS)}", field="guards/models")
    for key, model in guards["models"].items():
        if not _COMMIT.fullmatch(str(model.get("revision", ""))) or not isinstance(model.get("repo"), str):
            raise LockError("a guard model names its repository and full revision", field=f"guards/models/{key}")
        _files(model.get("files"), f"guards/models/{key}/files")
    if guards["models"]["deberta-v3-base-prompt-injection-v2"].get("labels") != {"0": "SAFE", "1": "INJECTION"}:
        raise LockError("the classifier's label map is exactly SAFE/INJECTION", field="guards/models/deberta-v3-base-prompt-injection-v2/labels")
    if set(guards.get("datasets") or ()) != set(GUARD_DATASETS):
        raise LockError(f"guard datasets are exactly {list(GUARD_DATASETS)}", field="guards/datasets")
    for key, item in guards["datasets"].items():
        if not _COMMIT.fullmatch(str(item.get("revision", ""))) or item.get("gated") not in (False, "auto", "manual"):
            raise LockError("a dataset names a full revision and its gating", field=f"guards/datasets/{key}")
        if not isinstance(item.get("license"), Mapping) or not item["license"] or not isinstance(item.get("use"), str):
            raise LockError("a dataset keeps its license metadata and declared use", field=f"guards/datasets/{key}")
        _files(item.get("files"), f"guards/datasets/{key}/files")
    environment = guards.get("environment") or {}
    if environment.get("python") != "3.12" or not environment.get("packages"):
        raise LockError("the guard environment is a pinned CPython 3.12 wheel set", field="guards/environment")
    for package, digest in environment["packages"].items():
        if not re.fullmatch(r"[a-z0-9.-]+==[a-z0-9.+]+", package) or not _SHA256.fullmatch(str(digest)):
            raise LockError("invalid wheel", field=f"guards/environment/packages/{package}")
    names = {package.split("==")[0]: package.split("==")[1] for package in environment["packages"]}
    if "vllm" in names or "llm-guard" in names or int(names.get("huggingface-hub", "9").split(".")[0]) >= 2:
        raise LockError("the guard environment holds no vLLM or LLM Guard and keeps huggingface-hub<2", field="guards/environment")
    for item in environment.get("url_wheels") or ():
        if not str(item.get("url", "")).startswith("https://github.com/") or not _SHA256.fullmatch(str(item.get("sha256", ""))):
            raise LockError("a URL wheel is a GitHub release with a sha256", field="guards/environment/url_wheels")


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


__all__ = ["GUARD_DATASETS", "GUARD_MODELS", "LOCK_PATH", "LockError", "TelltaleLock", "check_guards", "check_lock",
           "load_lock", "resolve_pointer", "verify_lock"]
