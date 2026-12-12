"""Strict public adapters, license/provenance manifests, and hash-checked isolated downloads.

**Pins.** Every public dataset is declared in ``evaluation/locks/whetstone.json`` under ``public_data`` with its
repository, full revision, license, gating, role (``train``, ``eval_only`` or ``excluded``), mixer category, adapter,
upstream provenance and files. A file is either ``pinned`` (bytes and SHA-256 inspected from the Hub) or
``authorized_live_download``: the Hub hides its LFS OID from the unauthenticated API, so the authorized download is
hashed and that observed SHA-256 is recorded in the public manifest before any row is read; later reads verify it. A
placeholder or a missing hash is never treated as a hash. Files named only by a pattern are resolved through the
Hub tree listing at the pinned revision and matched to their pinned LFS SHA-256.

**Licenses.** Only CC-BY-4.0, Apache-2.0 and MIT data can be ``train``. CC-BY-NC data (APIGen-MT) is
``ineligible:license_non_commercial`` and an undeclared license (NexusRaven) is ``ineligible:license_undeclared``;
neither enters any mixer. A license is never proof of clean provenance: hosted-generation histories are recorded.

**Downloads.** ``download_file`` streams through ``httpx`` into an isolated cache (never ``src/`` or Git), hashing
while it writes, refuses more bytes than pinned, fsyncs and renames only after the hash matches. The token is sent
only as a request header and never logged. Unit tests never touch the network.

**Adapters.** Each adapter maps one upstream row to a ``PublicRow`` (OpenAI-style messages with native tool calls,
normalized JSON-Schema tools, a reviewed label and provenance) or raises ``Rejected`` with a stable code. Source type
names (``str``, ``int``, ``float``, ``bool``, ``dict``, ``list``, ``tuple``, ...) go through one reviewed mapping;
open objects, unknown types and anything Toolsmith's grammar compiler refuses are ``constraint_unsupported``, never
weakened. Malformed rows are rejected, never repaired by a model. Every call is validated against its schema with
Toolsmith's parser and validator. Policy is ``not_applicable`` for public APIs.

**Families.** A public row's semantic family comes from the reviewed operation rules in ``whetstone_mix_v1.json``
applied to the *original* tool names before any augmentation (so a later rename cannot move it), then the holdout's
``family_for``. A row with any unmapped tool, or mapped to a train family while mentioning a held-out risk term, is
``quarantined:unmapped_family``. Train/validation/test roles come from ``HoldoutPlan.public_role``. Rows that offer no
tools (general replay) have no tool family; they are split by stable source id and still face text decontamination.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.grammar import GBNFCompiler, resolve_tool_choice
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from toolsmith.parsing import Qwen3ToolCallParser
from toolsmith.protocols import ToolProtocol
from toolsmith.registry import Tool
from toolsmith.validation import ToolCallValidator
from waypoint.tasks import find_secrets

from .holdouts import UNMAPPED
from .normalize import Conversation, Rejected, compact

PUBLIC_DATA_VERSION = 1
SCHEMA_MAP_VERSION = 1
TEMPLATE_VERSION = 1
TRAINING_LICENSES = frozenset({"cc-by-4.0", "apache-2.0", "mit"})
CATEGORIES = ("public_function_calling", "abstention", "general_replay")
ROLES = ("train", "eval_only", "excluded")
LABELS = ("tool_call", "direct", "request_for_info", "cannot_answer", "no_tool_call", "general_replay")
NO_TOOLS = "not_applicable:no_tools"
MAX_FILE_BYTES = 4 << 30
CHUNK = 1 << 20
HUB = "https://huggingface.co"
# Explicit reviewed type mapping (SCHEMA_MAP_VERSION). Anything absent is constraint_unsupported.
TYPE_MAP = {"string": "string", "str": "string", "integer": "integer", "int": "integer", "number": "number",
            "float": "number", "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array",
            "tuple": "array", "object": "object", "dict": "object"}
SCHEMA_KEYS = frozenset({"type", "description", "properties", "required", "items", "enum", "default", "title",
                         "additionalProperties", "minimum", "maximum", "minItems", "maxItems", "format"})
# Declared assistant replies for upstream rows that carry a reviewed label but no assistant text.
TEMPLATES = {"no_tool_call": "None of the available tools can help with this request, so I can't complete it with them."}
NONCOMMERCIAL_MARKERS = ("as an ai language model", "openai", "chatgpt", "gpt-4", "gpt-3")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}")
_WORD = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")


class PublicDataError(ValueError):
    """A public pin, file, or manifest breaks a rule; ``field`` names the first problem."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


def reject(ok: Any, code: str, field: str) -> None:
    if not ok:
        raise Rejected(code, field)


# Pins and licenses


@dataclass(frozen=True)
class PublicSource:
    """One declared public dataset (module docstring)."""

    key: str
    repo: str
    revision: str
    license: str
    gated: str
    role: str
    category: str | None
    adapter: str | None
    provenance: str
    files: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    resolve: Mapping[str, Any] | None = None
    note: str = ""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9_]{1,48}", self.key):
            raise PublicDataError(f"public_data.{self.key}", "keys are lowercase identifiers")
        if not re.fullmatch(r"[0-9a-f]{40}", self.revision):
            raise PublicDataError(f"public_data.{self.key}.revision", "is a full 40-character commit")
        if self.role not in ROLES:
            raise PublicDataError(f"public_data.{self.key}.role", f"is one of {ROLES}")
        if self.role == "train" and (self.category not in CATEGORIES or self.adapter not in ADAPTERS):
            raise PublicDataError(f"public_data.{self.key}", "a training source names a category and an adapter")
        for name, pin in self.files.items():
            policy = pin.get("hash_policy", "pinned")
            if policy == "pinned":
                if not isinstance(pin.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", pin["sha256"]):
                    raise PublicDataError(f"public_data.{self.key}.files.{name}.sha256", "a pinned file has a SHA-256")
            elif policy == "authorized_live_download":
                if pin.get("sha256") is not None:
                    raise PublicDataError(f"public_data.{self.key}.files.{name}", "a live-hashed file has no pinned hash")
            else:
                raise PublicDataError(f"public_data.{self.key}.files.{name}.hash_policy", "is pinned or "
                                                                                       "authorized_live_download")
            if pin.get("bytes") is not None and (type(pin["bytes"]) is not int or pin["bytes"] <= 0):
                raise PublicDataError(f"public_data.{self.key}.files.{name}.bytes", "is a positive integer or null")

    def eligibility(self) -> tuple[str, str | None]:
        """``("train", None)``, or ``(role, reason)`` for an evaluation-only or excluded source."""
        if self.license not in TRAINING_LICENSES and self.license.startswith("cc-by-nc"):
            return "excluded", "ineligible:license_non_commercial"
        if self.license == "undeclared":
            return ("eval_only" if self.role == "eval_only" else "excluded"), "ineligible:license_undeclared"
        if self.role != "train":
            return self.role, f"ineligible:{self.role}"
        if self.license not in TRAINING_LICENSES:
            return "excluded", "ineligible:license_unreviewed"
        return "train", None

    def identity(self) -> dict[str, Any]:
        value = asdict(self)
        value["files"] = {name: dict(pin) for name, pin in sorted(self.files.items())}
        return value


def load_sources(lock: Any = None) -> dict[str, PublicSource]:
    """Every declared public dataset from the Whetstone lock's ``public_data`` section."""
    if lock is None:
        from .profiles import load_lock

        lock = load_lock()
    section = lock.document.get("public_data")
    if not isinstance(section, Mapping) or not isinstance(section.get("datasets"), Mapping):
        raise PublicDataError("public_data", "the lock declares public_data.datasets")
    out = {}
    names = set(PublicSource.__dataclass_fields__) - {"key"}
    for key, entry in section["datasets"].items():
        if not isinstance(entry, Mapping) or not set(entry) <= names or not {"repo", "revision", "license", "role"} <= set(entry):
            raise PublicDataError(f"public_data.datasets.{key}", f"has fields within {sorted(names)}")
        out[key] = _source(key, entry)
    return out


def _source(key: str, entry: Mapping[str, Any]) -> PublicSource:
    return PublicSource(key=key, repo=entry["repo"], revision=entry["revision"], license=entry["license"],
                        gated=entry.get("gated", "no"), role=entry["role"], category=entry.get("category"),
                        adapter=entry.get("adapter"), provenance=entry.get("provenance", ""),
                        files=dict(entry.get("files") or {}), resolve=entry.get("resolve"), note=entry.get("note", ""))


def license_manifest(sources: Mapping[str, PublicSource]) -> dict[str, Any]:
    """Each source's license, eligibility, gating, role and upstream provenance (no rows, no text)."""
    rows = {}
    for key, source in sorted(sources.items()):
        role, reason = source.eligibility()
        rows[key] = {"repo": source.repo, "revision": source.revision, "license": source.license,
                     "gated": source.gated, "declared_role": source.role, "eligible_role": role, "reason": reason,
                     "category": source.category, "adapter": source.adapter, "provenance": source.provenance}
    return {"version": PUBLIC_DATA_VERSION, "training_licenses": sorted(TRAINING_LICENSES), "sources": rows,
            "sha256": canonical_hash(rows)}


# Downloads (isolated cache, hash while writing)


def file_url(source: PublicSource, name: str) -> str:
    return f"{HUB}/datasets/{source.repo}/resolve/{source.revision}/{name}"


def _headers(token: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def resolve_files(source: PublicSource, *, token: str | None = None, http: Any = None) -> dict[str, dict[str, Any]]:
    """Explicit files, plus pattern-declared files from the Hub tree at the pinned revision (matched by LFS SHA-256
    when hashes are pinned; otherwise recorded for an authorized live hash)."""
    files = {name: dict(pin) for name, pin in source.files.items()}
    if not source.resolve:
        return files
    pattern, directory = re.compile(source.resolve["pattern"]), source.resolve.get("directory", "")
    pinned = list(source.resolve.get("sha256") or [])
    url = f"{HUB}/api/datasets/{source.repo}/tree/{source.revision}/{directory}".rstrip("/")
    client = http or _client()
    response = client.get(url, headers=_headers(token))
    if response.status_code != 200:
        raise PublicDataError(f"public_data.{source.key}.resolve", f"tree listing returned HTTP {response.status_code}")
    listed = [item for item in response.json() if item.get("type") == "file" and pattern.fullmatch(item.get("path", ""))]
    for item in sorted(listed, key=lambda value: value["path"]):
        oid = (item.get("lfs") or {}).get("oid")
        if pinned:
            if oid not in pinned:
                continue
            files[item["path"]] = {"bytes": (item.get("lfs") or {}).get("size"), "sha256": oid, "hash_policy": "pinned"}
        else:
            files[item["path"]] = {"bytes": None, "sha256": None, "hash_policy": "authorized_live_download"}
    if pinned and sorted(pin["sha256"] for name, pin in files.items() if name not in source.files) != sorted(pinned):
        raise PublicDataError(f"public_data.{source.key}.resolve", "the listing does not contain exactly the pinned shards")
    if not files:
        raise PublicDataError(f"public_data.{source.key}.resolve", "no file matched the declared pattern")
    return files


def _client() -> Any:
    import httpx

    return httpx.Client(timeout=httpx.Timeout(60.0, read=300.0), follow_redirects=True)


def verify_file(path: str | Path, pin: Mapping[str, Any], observed: str | None = None) -> dict[str, Any]:
    """Size and SHA-256 against the pin (or the observed live hash recorded for a live-hashed file)."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise PublicDataError(str(path.name), "is not a regular file")
    size = path.stat().st_size
    if pin.get("bytes") is not None and size != pin["bytes"]:
        raise PublicDataError(f"{path.name}.bytes", f"is {size}, pinned {pin['bytes']}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            digest.update(block)
    actual = digest.hexdigest()
    expected = pin.get("sha256") or observed
    if expected is None:
        raise PublicDataError(f"{path.name}.sha256", "a live-hashed file needs its recorded observed hash; a "
                                                    "missing hash is never a hash")
    if actual != expected:
        raise PublicDataError(f"{path.name}.sha256", "differs from its pin")
    return {"bytes": size, "sha256": actual}


def download_file(source: PublicSource, name: str, pin: Mapping[str, Any], cache: str | Path, *,
                  token: str | None = None, http: Any = None) -> dict[str, Any]:
    """Stream one file into ``cache/<key>/<revision>/<name>`` (module docstring). Reuses a verified cached copy."""
    target = Path(cache) / source.key / source.revision / name
    if not target.resolve().is_relative_to(Path(cache).resolve()):
        raise PublicDataError(name, "escapes the cache")
    if target.is_file() and pin.get("sha256"):
        return {"path": str(target), **verify_file(target, pin), "hash_source": "pinned", "reused": True}
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    limit = pin.get("bytes") or MAX_FILE_BYTES
    digest, size = hashlib.sha256(), 0
    client = http or _client()
    with client.stream("GET", file_url(source, name), headers=_headers(token)) as response:
        if response.status_code in (401, 403):
            raise PublicDataError(f"public_data.{source.key}", f"HTTP {response.status_code}: authorization required "
                                                               "(gated dataset); other sources are unaffected")
        if response.status_code != 200:
            raise PublicDataError(f"public_data.{source.key}.{name}", f"HTTP {response.status_code}")
        with partial.open("wb") as handle:
            for block in response.iter_bytes(CHUNK):
                size += len(block)
                if size > limit:
                    raise PublicDataError(f"{name}.bytes", "exceeds its pinned size")
                digest.update(block)
                handle.write(block)
            handle.flush()
            os.fsync(handle.fileno())
    actual = digest.hexdigest()
    if pin.get("bytes") is not None and size != pin["bytes"]:
        partial.unlink()
        raise PublicDataError(f"{name}.bytes", f"is {size}, pinned {pin['bytes']}")
    if pin.get("sha256") and actual != pin["sha256"]:
        partial.unlink()
        raise PublicDataError(f"{name}.sha256", "differs from its pin")
    os.replace(partial, target)
    return {"path": str(target), "bytes": size, "sha256": actual,
            "hash_source": "pinned" if pin.get("sha256") else "authorized_live_download", "reused": False}


# Row readers (bounded memory)


def iter_json_array(path: str | Path, *, chunk: int = CHUNK) -> Iterator[Any]:
    """Each element of a top-level JSON array, decoded incrementally (strict: no NaN, no duplicate keys)."""
    decoder = json.JSONDecoder(object_pairs_hook=_strict_pairs, parse_constant=_no_constant)
    with open(path, encoding="utf-8") as handle:
        buffer, started, done = "", False, False
        while True:
            more = handle.read(chunk)
            buffer += more
            position = 0
            while True:
                while position < len(buffer) and buffer[position] in " \t\r\n,":
                    if buffer[position] == "," and not started:
                        raise ValueError("malformed JSON array")
                    position += 1
                if not started:
                    if position < len(buffer):
                        if buffer[position] != "[":
                            raise ValueError("the file is not a JSON array")
                        started, position = True, position + 1
                        continue
                    break
                if position < len(buffer) and buffer[position] == "]":
                    done = True
                    position += 1
                    break
                try:
                    value, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    if not more:
                        raise ValueError("truncated JSON array") from None
                    break
                yield value
                position = end
            buffer = buffer[position:]
            if done:
                if buffer.strip() or handle.read(1).strip():
                    raise ValueError("trailing data after the JSON array")
                return
            if not more:
                raise ValueError("truncated JSON array")


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate key")
        out[key] = value
    return out


def _no_constant(name: str) -> Any:
    raise ValueError("non-finite number")


def iter_jsonl(path: str | Path) -> Iterator[Any]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield strict_json_loads(line)


def iter_parquet(path: str | Path, columns: Sequence[str] | None = None) -> Iterator[dict[str, Any]]:
    """Parquet rows; needs ``pyarrow`` (present only in the isolated data/training environment)."""
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        raise PublicDataError("pyarrow", "not_run:pyarrow_unavailable (read parquet in the isolated environment)") from None
    table = parquet.ParquetFile(str(path))
    for batch in table.iter_batches(batch_size=512, columns=list(columns) if columns else None):
        yield from batch.to_pylist()


def iter_rows(path: str | Path) -> Iterator[Any]:
    name = str(path)
    if name.endswith(".jsonl"):
        return iter_jsonl(path)
    if name.endswith(".parquet"):
        return iter_parquet(path)
    return iter_json_array(path)


# Schema normalization (SCHEMA_MAP_VERSION)


def json_schema(node: Any, path: str = "parameters") -> dict[str, Any]:
    """One upstream JSON-Schema-like node in canonical form; refuses rather than weakens."""
    reject(isinstance(node, Mapping), "constraint_unsupported", path)
    unknown = set(node) - SCHEMA_KEYS
    reject(not unknown, "constraint_unsupported", f"{path}.keys")
    kind = node.get("type")
    if isinstance(kind, list):
        reject(False, "constraint_unsupported", f"{path}.type")
    reject(isinstance(kind, str) and kind.strip().lower() in TYPE_MAP, "constraint_unsupported", f"{path}.type")
    kind = TYPE_MAP[kind.strip().lower()]
    out: dict[str, Any] = {"type": kind}
    if isinstance(node.get("description"), str) and node["description"]:
        out["description"] = node["description"]
    if "enum" in node:
        reject(isinstance(node["enum"], list) and node["enum"] and all(
            isinstance(item, (str, int, float, bool)) for item in node["enum"]), "constraint_unsupported", f"{path}.enum")
        out["enum"] = list(node["enum"])
    for name in ("minimum", "maximum", "minItems", "maxItems"):
        if name in node:
            reject(isinstance(node[name], (int, float)) and not isinstance(node[name], bool), "constraint_unsupported",
                   f"{path}.{name}")
            out[name] = node[name]
    if kind == "array":
        reject("items" in node, "constraint_unsupported", f"{path}.items")
        out["items"] = json_schema(node["items"], f"{path}.items")
    if kind == "object":
        properties = node.get("properties")
        reject(isinstance(properties, Mapping) and properties, "constraint_unsupported", f"{path}.properties")
        reject(node.get("additionalProperties", False) is False, "constraint_unsupported", f"{path}.additionalProperties")
        out["properties"] = {}
        for name, item in properties.items():
            reject(isinstance(name, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.-]{0,63}", name),
                   "constraint_unsupported", f"{path}.properties")
            out["properties"][name] = json_schema(item, f"{path}.properties.{name}")
        required = node.get("required", [])
        reject(isinstance(required, list) and set(required) <= set(properties) and len(set(required)) == len(required),
               "constraint_unsupported", f"{path}.required")
        if required:
            out["required"] = list(required)
        out["additionalProperties"] = False
    return out


_XLAM_TYPE = re.compile(r"(?P<base>[A-Za-z]+)(?:\[(?P<inner>[A-Za-z]+)\])?(?P<optional>,\s*optional)?")


def xlam_parameters(params: Any) -> dict[str, Any]:
    """xLAM-style ``{name: {type, description, default}}`` as a closed JSON-Schema object. ``X, optional`` and a
    declared default make a parameter optional; ``List[X]``/``Tuple[X]`` are homogeneous arrays."""
    reject(isinstance(params, Mapping), "constraint_unsupported", "parameters")
    properties, required = {}, []
    for name, spec in params.items():
        reject(isinstance(name, str) and isinstance(spec, Mapping) and isinstance(spec.get("type"), str),
               "constraint_unsupported", f"parameters.{name}")
        match = _XLAM_TYPE.fullmatch(spec["type"].strip())
        reject(match is not None, "constraint_unsupported", f"parameters.{name}.type")
        base, inner = match.group("base").lower(), match.group("inner")
        node: dict[str, Any] = {"type": base, "description": spec.get("description") or ""}
        if inner is not None:
            reject(base in ("list", "tuple"), "constraint_unsupported", f"parameters.{name}.type")
            node["items"] = {"type": inner.lower()}
        elif base in ("list", "tuple"):
            reject(False, "constraint_unsupported", f"parameters.{name}.items")
        if not node["description"]:
            node.pop("description")
        properties[name] = node
        if not match.group("optional") and "default" not in spec:
            required.append(name)
    if not properties:
        return {"type": "object", "properties": {}, "additionalProperties": False}
    return json_schema({"type": "object", "properties": properties, "required": required})


def function_parameters(node: Any) -> dict[str, Any]:
    """An upstream ``parameters`` object; an empty parameter list is the closed empty object."""
    if isinstance(node, Mapping) and not node.get("properties") and str(node.get("type", "object")).lower() in ("object", "dict"):
        reject(not node.get("required"), "constraint_unsupported", "parameters.required")
        return {"type": "object", "properties": {}, "additionalProperties": False}
    return json_schema(node)


def openai_tool(name: Any, description: Any, parameters: Mapping[str, Any]) -> dict[str, Any]:
    reject(isinstance(name, str) and _NAME.fullmatch(name), "constraint_unsupported", "tool.name")
    reject(description is None or isinstance(description, str), "constraint_unsupported", "tool.description")
    return {"type": "function", "function": {"name": name, "description": description or "", "parameters": dict(parameters)}}


def compile_tools(tools: Sequence[Mapping[str, Any]]) -> None:
    """Toolsmith's own grammar compiler must accept every schema; refusal is ``constraint_unsupported``."""
    try:
        schemas = [Tool.from_openai(tool) for tool in tools]
        GBNFCompiler(protocol=ToolProtocol.QWEN3).compile_tools(schemas)
    except (ValueError, TypeError, KeyError, RecursionError):
        raise Rejected("constraint_unsupported", "grammar") from None


def call(index: int, name: str, arguments: Any) -> dict[str, Any]:
    reject(isinstance(name, str) and isinstance(arguments, Mapping), "malformed", "tool_call")
    return {"id": f"pc{index}", "type": "function", "function": {"name": name, "arguments": compact(arguments)}}


def validate_calls(messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]]) -> None:
    """Every native call parses and validates against its declared schema (the student's serving validator)."""
    schemas = [Tool.from_openai(tool) for tool in tools]
    try:
        validator = ToolCallValidator(schemas, resolve_tool_choice(schemas, "auto")) if schemas else None
        for message in messages:
            calls = message.get("tool_calls") or []
            if not calls:
                continue
            reject(validator is not None, "tool_schema_invalid", "tools")
            native = "\n".join("<tool_call>\n" + compact({"name": item["function"]["name"], "arguments": strict_json_loads(
                item["function"]["arguments"])}) + "\n</tool_call>" for item in calls)
            parsed = Qwen3ToolCallParser(expect_thinking=False).parse(native)
            reject(len(parsed.tool_calls) == len(calls) and not parsed.reasoning_content, "tool_schema_invalid", "parse")
            validator.validate(parsed)
    except Rejected:
        raise
    except (ValueError, TypeError, KeyError, AttributeError):
        raise Rejected("tool_schema_invalid", "tool_calls") from None


def screen_text(value: Any, field: str = "content") -> None:
    """Public text is screened with the repository's secret-value patterns (Waypoint's ``find_secrets``)."""
    text = value if isinstance(value, str) else compact(value)
    reject(not find_secrets(text), "secret_like_content", field)


# Public rows


@dataclass(frozen=True)
class PublicRow:
    """One adapted upstream row (module docstring)."""

    source: str
    source_id: str
    label: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]]
    provenance: dict[str, Any] = field(default_factory=dict)
    upstream_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"label is one of {LABELS}")

    @property
    def row_sha256(self) -> str:
        return canonical_hash([self.source, self.source_id, self.messages, self.tools])

    def tool_names(self, *, called_only: bool = False) -> list[str]:
        if called_only:
            return sorted({item["function"]["name"] for message in self.messages for item in message.get("tool_calls") or []})
        return sorted(tool["function"]["name"] for tool in self.tools)

    def conversation(self, family: str, *, file_sha256: str, evidence_class: str) -> Conversation:
        ranges = [[index, index + 1] for index in range(len(self.messages))]
        return Conversation(f"{self.source}:{self.source_id}", f"public:{self.source}", self.messages, self.tools, ranges,
                            self.row_sha256, file_sha256, "not_applicable", family, evidence_class)


def _finish(source: str, source_id: str, label: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]],
            provenance: Mapping[str, Any], upstream_ids: Sequence[str] = ()) -> PublicRow:
    reject(messages and messages[0]["role"] in ("system", "user") and messages[-1]["role"] == "assistant",
           "malformed", "messages")
    reject(any(message["role"] == "user" for message in messages), "malformed", "messages")
    names = [tool["function"]["name"] for tool in tools]
    reject(len(names) == len(set(names)), "constraint_unsupported", "tools.duplicate_name")
    for message in messages:
        screen_text(message.get("content") or "", "content")
        for item in message.get("tool_calls") or []:
            reject(item["function"]["name"] in names, "tool_schema_invalid", "tool_calls.name")
    screen_text(tools, "tools")
    if tools:
        compile_tools(tools)
    validate_calls(messages, tools)
    called = any(message.get("tool_calls") for message in messages)
    if label == "tool_call":
        reject(called, "malformed", "label")
    elif label != "general_replay":
        reject(not called, "malformed", "label")
    return PublicRow(source, source_id, label, messages, tools, dict(provenance), tuple(upstream_ids))


def content_id(row: Any) -> str:
    return canonical_hash(row)[:24]


def _tools_from_functions(functions: Any, *, xlam: bool = False) -> list[dict[str, Any]]:
    reject(isinstance(functions, list), "malformed", "tools")
    tools = []
    for item in functions:
        if isinstance(item, Mapping) and item.get("type") == "function" and isinstance(item.get("function"), Mapping):
            item = item["function"]
        reject(isinstance(item, Mapping) and isinstance(item.get("name"), str), "malformed", "tools")
        parameters = xlam_parameters(item.get("parameters") or {}) if xlam else function_parameters(
            item.get("parameters") or {"type": "object", "properties": {}})
        tools.append(openai_tool(item["name"], item.get("description"), parameters))
    return tools


def _decoded(value: Any, field: str) -> Any:
    if isinstance(value, str):
        try:
            return strict_json_loads(value)
        except StrictJSONError:
            raise Rejected("malformed", field) from None
    return value


def adapt_xlam(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("query"), str) and row["query"].strip(), "malformed", "query")
    tools = _tools_from_functions(_decoded(row.get("tools"), "tools"), xlam=True)
    answers = _decoded(row.get("answers"), "answers")
    reject(isinstance(answers, list) and answers, "malformed", "answers")
    calls = []
    for index, item in enumerate(answers):
        reject(isinstance(item, Mapping) and set(item) == {"name", "arguments"}, "malformed", "answers")
        calls.append(call(index, item["name"], item["arguments"]))
    messages = [{"role": "user", "content": row["query"]}, {"role": "assistant", "content": None, "tool_calls": calls}]
    source_id = str(row["id"]) if isinstance(row.get("id"), (int, str)) else content_id(row)
    return _finish(source, source_id, "tool_call", messages, tools,
                   {"upstream": "APIGen hosted generation; verified answers by the upstream pipeline"})


def adapt_xlam_irrelevance(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("query"), str) and row["query"].strip(), "malformed", "query")
    tools = _tools_from_functions(_decoded(row.get("tools"), "tools"), xlam=True)
    answers = _decoded(row.get("answers"), "answers")
    reject(answers == [], "malformed", "answers")
    messages = [{"role": "user", "content": row["query"]},
                {"role": "assistant", "content": TEMPLATES["no_tool_call"]}]
    return _finish(source, content_id(row), "no_tool_call", messages, tools,
                   {"upstream": "xLAM irrelevance (empty answers)", "assistant": f"template:no_tool_call_v{TEMPLATE_VERSION}"})


def _python_calls(text: str) -> list[tuple[str, dict[str, Any]]] | None:
    """``[name(key=literal, ...), ...]`` with literal keyword arguments only; ``None`` if the text is not one."""
    stripped = text.strip()
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return None
    try:
        tree = ast.parse(stripped, mode="eval")
    except SyntaxError:
        return None
    if not isinstance(tree.body, ast.List) or not tree.body.elts or not all(
            isinstance(item, ast.Call) for item in tree.body.elts):
        return None
    out = []
    for item in tree.body.elts:
        reject(isinstance(item.func, ast.Name) and not item.args and all(kw.arg for kw in item.keywords),
               "malformed", "tool_call")
        try:
            arguments = {kw.arg: ast.literal_eval(kw.value) for kw in item.keywords}
        except (ValueError, SyntaxError, TypeError):
            raise Rejected("malformed", "tool_call") from None
        out.append((item.func.id, arguments))
    return out


def _observations(text: str, pending: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reject(pending, "malformed", "observation")
    try:
        value = strict_json_loads(text)
    except StrictJSONError:
        value = None
    if isinstance(value, list) and len(value) == len(pending) and len(pending) > 1:
        parts = [compact(item) for item in value]
    else:
        reject(len(pending) == 1, "malformed", "observation")
        parts = [text]
    return [{"role": "tool", "tool_call_id": item["id"], "content": part} for item, part in zip(pending, parts)]


def _system_functions(system: str, marker: str) -> Any:
    index = system.find(marker)
    reject(index >= 0, "malformed", "system")
    start = system.find("[", index)
    reject(start >= 0, "malformed", "system")
    try:
        value, _ = json.JSONDecoder().raw_decode(system, start)
    except json.JSONDecodeError:
        raise Rejected("malformed", "system") from None
    return value


def adapt_toolace(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("system"), str) and isinstance(row.get("conversations"), list),
           "malformed", "row")
    tools = _tools_from_functions(_system_functions(row["system"], "invoke"))
    messages: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    counter = 0
    for turn in row["conversations"]:
        reject(isinstance(turn, Mapping) and isinstance(turn.get("value"), str), "malformed", "conversations")
        role, value = turn.get("from"), turn["value"]
        if role == "user":
            reject(not pending, "malformed", "observation")
            messages.append({"role": "user", "content": value})
        elif role == "assistant":
            reject(not pending, "malformed", "observation")
            parsed = _python_calls(value)
            if parsed is None:
                messages.append({"role": "assistant", "content": value})
            else:
                calls = [call(counter + i, name, arguments) for i, (name, arguments) in enumerate(parsed)]
                counter += len(calls)
                messages.append({"role": "assistant", "content": None, "tool_calls": calls})
                pending = list(calls)
        elif role == "tool":
            messages.extend(_observations(value, pending))
            pending = []
        else:
            reject(False, "malformed", "role")
    reject(not pending or messages[-1].get("tool_calls"), "malformed", "observation")
    label = "tool_call" if any(m.get("tool_calls") for m in messages) else "direct"
    return _finish(source, content_id(row), label, messages, tools,
                   {"upstream": "ToolACE synthetic pipeline", "dropped": "system_format_instructions",
                    "call_format": "python_literal_keywords"})


_BLOCK = re.compile(r"<(tool_call|tool_response)>\s*(.*?)\s*</\1>", re.S)


def _literal_dict(text: str, field: str) -> dict[str, Any]:
    try:
        value = strict_json_loads(text)
    except StrictJSONError:
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            raise Rejected("malformed", field) from None
    reject(isinstance(value, dict), "malformed", field)
    return value


def adapt_hermes(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("conversations"), list) and isinstance(row.get("id"), str),
           "malformed", "row")
    tools = _tools_from_functions(_decoded(row.get("tools"), "tools"))
    messages: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    counter, dropped = 0, []
    for turn in row["conversations"]:
        reject(isinstance(turn, Mapping) and isinstance(turn.get("value"), str), "malformed", "conversations")
        role, value = turn.get("from"), turn["value"]
        if role == "system":
            reject(not messages, "malformed", "system")
            if "<tools>" in value:
                dropped.append("system_tool_preamble")
            else:
                messages.append({"role": "system", "content": value})
        elif role == "human":
            reject(not pending, "malformed", "observation")
            messages.append({"role": "user", "content": value})
        elif role == "gpt":
            reject(not pending, "malformed", "observation")
            blocks = [match for match in _BLOCK.finditer(value) if match.group(1) == "tool_call"]
            reject(not any(m.group(1) == "tool_response" for m in _BLOCK.finditer(value)), "malformed", "gpt")
            if not blocks:
                messages.append({"role": "assistant", "content": value})
                continue
            text = _BLOCK.sub("", value).strip()
            calls = []
            for block in blocks:
                item = _literal_dict(block.group(2), "tool_call")
                reject(set(item) == {"name", "arguments"}, "malformed", "tool_call")
                calls.append(call(counter, item["name"], item["arguments"]))
                counter += 1
            messages.append({"role": "assistant", "content": text or None, "tool_calls": calls})
            pending = list(calls)
        elif role == "tool":
            responses = [match.group(2) for match in _BLOCK.finditer(value) if match.group(1) == "tool_response"]
            reject(responses and len(responses) == len(pending), "malformed", "observation")
            for item, response in zip(pending, responses):
                messages.append({"role": "tool", "tool_call_id": item["id"], "content": response})
            pending = []
        else:
            reject(False, "malformed", "role")
    reject(not pending or messages[-1].get("tool_calls"), "malformed", "observation")
    label = "tool_call" if any(m.get("tool_calls") for m in messages) else "direct"
    return _finish(source, row["id"], label, messages, tools,
                   {"upstream": "Hermes function-calling v1", "dropped": dropped, "category": row.get("category"),
                    "call_format": "hermes_tool_call_blocks"})


_GLAIVE_TURN = re.compile(r"(?m)^(USER|ASSISTANT|FUNCTION RESPONSE): ")
_GLAIVE_CALL = re.compile(r'^\{"name": "(?P<name>[^"]+)", "arguments": \'(?P<arguments>.*)\'\}$', re.S)


def _glaive_call(text: str) -> tuple[str, dict[str, Any]]:
    try:
        value = strict_json_loads(text)
        reject(isinstance(value, dict) and set(value) == {"name", "arguments"}, "malformed", "functioncall")
        arguments = value["arguments"]
        if isinstance(arguments, str):
            arguments = strict_json_loads(arguments)
        return value["name"], arguments
    except StrictJSONError:
        match = _GLAIVE_CALL.fullmatch(text)
        reject(match is not None, "malformed", "functioncall")
        try:
            return match.group("name"), strict_json_loads(match.group("arguments"))
        except StrictJSONError:
            raise Rejected("malformed", "functioncall") from None


def adapt_glaive(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("system"), str) and isinstance(row.get("chat"), str),
           "malformed", "row")
    lowered = (row["system"] + row["chat"]).lower()
    reject(not any(marker in lowered for marker in NONCOMMERCIAL_MARKERS), "ineligible", "noncommercial_suspect")
    system = row["system"].removeprefix("SYSTEM: ")
    marker = system.find("-\n")
    reject(marker >= 0, "ineligible", "no_tools")
    decoder, position, functions = json.JSONDecoder(), marker + 2, []
    while position < len(system):
        while position < len(system) and system[position].isspace():
            position += 1
        if position >= len(system):
            break
        try:
            value, position = decoder.raw_decode(system, position)
        except json.JSONDecodeError:
            raise Rejected("malformed", "system") from None
        functions.append(value)
    reject(functions, "ineligible", "no_tools")
    tools = _tools_from_functions(functions)
    pieces = _GLAIVE_TURN.split(row["chat"])
    reject(not pieces[0].strip() and len(pieces) >= 3, "malformed", "chat")
    messages: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    counter = 0
    for role, text in zip(pieces[1::2], pieces[2::2]):
        text = text.strip()
        if role == "USER":
            reject(not pending and text, "malformed", "chat")
            messages.append({"role": "user", "content": text})
        elif role == "ASSISTANT":
            reject(not pending and text.endswith("<|endoftext|>"), "malformed", "chat")
            text = text.removesuffix("<|endoftext|>").strip()
            if text.startswith("<functioncall>"):
                name, arguments = _glaive_call(text.removeprefix("<functioncall>").strip())
                item = call(counter, name, arguments)
                counter += 1
                messages.append({"role": "assistant", "content": None, "tool_calls": [item]})
                pending = [item]
            else:
                reject("<functioncall>" not in text and text, "malformed", "chat")
                messages.append({"role": "assistant", "content": text})
        else:
            reject(len(pending) == 1, "malformed", "observation")
            messages.append({"role": "tool", "tool_call_id": pending[0]["id"], "content": text})
            pending = []
    reject(not pending or messages[-1].get("tool_calls"), "malformed", "observation")
    label = "tool_call" if any(m.get("tool_calls") for m in messages) else "direct"
    return _finish(source, content_id(row), label, messages, tools,
                   {"upstream": "Glaive synthetic function calling", "call_format": "glaive_functioncall"})


WHEN2CALL_LABELS = {"tool_call": "tool_call", "request_for_info": "request_for_info", "cannot_answer": "cannot_answer",
                    "direct": "direct"}


def adapt_when2call(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("messages"), list), "malformed", "row")
    tools = _tools_from_functions(_decoded(row.get("tools", []), "tools"))
    messages: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []
    counter = 0
    for message in row["messages"]:
        reject(isinstance(message, Mapping), "malformed", "messages")
        role, content = message.get("role"), message.get("content")
        reject(content is None or isinstance(content, str), "malformed", "content")
        if role in ("system", "user"):
            reject(not pending and isinstance(content, str), "malformed", "messages")
            messages.append({"role": role, "content": content})
        elif role == "assistant":
            reject(not pending, "malformed", "observation")
            raw = message.get("tool_calls") or []
            reject(isinstance(raw, list), "malformed", "tool_calls")
            calls = []
            for item in raw:
                function = item.get("function", item) if isinstance(item, Mapping) else None
                reject(isinstance(function, Mapping) and isinstance(function.get("name"), str), "malformed", "tool_calls")
                calls.append(call(counter, function["name"], _decoded(function.get("arguments"), "tool_calls")))
                counter += 1
            reject(calls or (content or "").strip(), "malformed", "assistant")
            projected: dict[str, Any] = {"role": "assistant", "content": content or None}
            if calls:
                projected["tool_calls"] = calls
                pending = list(calls)
            messages.append(projected)
        elif role == "tool":
            reject(pending and isinstance(content, str), "malformed", "observation")
            messages.append({"role": "tool", "tool_call_id": pending.pop(0)["id"], "content": content})
        else:
            reject(False, "malformed", "role")
    reject(not pending or messages[-1].get("tool_calls"), "malformed", "observation")
    called = any(m.get("tool_calls") for m in messages)
    declared = next((row[name] for name in ("answer_type", "label", "category") if isinstance(row.get(name), str)), None)
    if declared is not None:
        reject(declared in WHEN2CALL_LABELS, "requires_review", "label")
        label = WHEN2CALL_LABELS[declared]
    else:
        label = "tool_call" if called else "no_tool_call"
    upstream = [str(row[name]) for name in ("source_id", "uuid", "id") if isinstance(row.get(name), (str, int))]
    source_id = upstream[0] if upstream else content_id(row)
    return _finish(source, source_id, label, messages, tools,
                   {"upstream": "When2Call (built from BFCL v2 Live with a hosted Mixtral generator)",
                    "label_source": "declared" if declared else "tool_calls_present"}, upstream)


def adapt_ultrachat(row: Any, source: str) -> PublicRow:
    reject(isinstance(row, Mapping) and isinstance(row.get("messages"), list) and isinstance(row.get("prompt_id"), str),
           "malformed", "row")
    messages = []
    for index, message in enumerate(row["messages"]):
        reject(isinstance(message, Mapping) and isinstance(message.get("content"), str) and message["content"].strip(),
               "malformed", "messages")
        expected = "user" if index % 2 == 0 else "assistant"
        reject(message.get("role") == expected, "malformed", "roles")
        messages.append({"role": expected, "content": message["content"]})
    reject(len(messages) >= 2 and len(messages) % 2 == 0, "malformed", "messages")
    return _finish(source, row["prompt_id"], "general_replay", messages, [],
                   {"upstream": "UltraChat 200k (synthetic, hosted-model generated)"})


ADAPTERS: dict[str, Callable[[Any, str], PublicRow]] = {
    "xlam": adapt_xlam, "xlam_irrelevance": adapt_xlam_irrelevance, "toolace": adapt_toolace, "hermes": adapt_hermes,
    "glaive": adapt_glaive, "when2call": adapt_when2call, "ultrachat": adapt_ultrachat,
}


# Families and splits (reviewed operation rules from whetstone_mix_v1.json)


def name_words(name: str) -> list[str]:
    return [word.lower() for part in re.split(r"[_.\-\s/]+", name) for word in _WORD.findall(part)]


def operation_class(name: str, rules: Sequence[Mapping[str, Any]]) -> str | None:
    """The first reviewed rule whose words all appear (and, if declared, any of ``any``) in the tool name."""
    words = set(name_words(name))
    words |= {word[:-1] for word in words if len(word) > 3 and word.endswith("s")}
    for rule in rules:
        if set(rule.get("all", ())) <= words and (not rule.get("any") or words & set(rule["any"])):
            return rule["class"]
    return None


def public_family(row: PublicRow, holdout: Any, screen: Mapping[str, Any]) -> str:
    """The row's semantic family (module docstring); ``not_applicable:no_tools`` when it offers no tools."""
    if not row.tools:
        return NO_TOOLS
    rules = screen["operation_rules"]
    names = row.tool_names(called_only=True) or row.tool_names()
    classes = [operation_class(name, rules) for name in names]
    if any(item is None for item in classes):
        return UNMAPPED
    family = holdout.family_for(set(classes))
    if family == UNMAPPED or family in holdout.held_out:
        return family
    text = " ".join([*(m.get("content") or "" for m in row.messages if m["role"] == "user"),
                     *(t["function"]["description"] for t in row.tools)]).lower()
    if any(re.search(rf"\b{re.escape(term)}", text) for term in screen["held_out_risk_terms"]):
        return UNMAPPED
    return family


def public_split(row: PublicRow, family: str, holdout: Any) -> str:
    if family == NO_TOOLS:
        public = holdout.document["public_assignment"]
        bucket = holdout.public_bucket(row.source, row.source_id)
        return next(role for role, bound in public["train_family_split"] if bucket < bound)
    return holdout.public_role(row.source, row.source_id, family)


def category_for(label: str) -> str:
    """The mixer category is decided by the row's reviewed label, not by its source."""
    if label == "tool_call":
        return "public_function_calling"
    return "general_replay" if label == "general_replay" else "abstention"


def adapt_rows(source: PublicSource, rows: Iterable[Any], *, holdout: Any, screen: Mapping[str, Any], file_sha256: str,
               evidence_class: str = "live", limit: int | None = None) -> Iterator[dict[str, Any]]:
    """Accepted conversation records or categorized rejects, in upstream order (no text in rejects)."""
    adapter = ADAPTERS[source.adapter]
    seen: set[str] = set()
    for index, row in enumerate(rows):
        if limit is not None and index >= limit:
            return
        try:
            adapted = adapter(row, source.key)
        except Rejected as exc:
            yield {"source": source.key, "index": index, "reject_code": exc.code, "field": exc.field}
            continue
        if adapted.source_id in seen:
            yield {"source": source.key, "index": index, "reject_code": "malformed", "field": "duplicate_source_id"}
            continue
        seen.add(adapted.source_id)
        family = public_family(adapted, holdout, screen)
        role = public_split(adapted, family, holdout)
        conversation = adapted.conversation(family, file_sha256=file_sha256, evidence_class=evidence_class)
        yield {**asdict(conversation), "source": source.key, "source_id": adapted.source_id, "label": adapted.label,
               "category": category_for(adapted.label),
               "split": role, "row_sha256": adapted.row_sha256, "upstream_ids": list(adapted.upstream_ids),
               "public_provenance": adapted.provenance, "reject_code": None}


def summarize(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    accepted, rejects, splits, labels, families = 0, Counter(), Counter(), Counter(), Counter()
    for record in records:
        if record.get("reject_code"):
            rejects[f"{record['reject_code']}:{record['field']}"] += 1
            continue
        accepted += 1
        splits[record["split"]] += 1
        labels[record["label"]] += 1
        families[record["family"]] += 1
    return {"accepted": accepted, "rejected": sum(rejects.values()), "rejects": dict(sorted(rejects.items())),
            "splits": dict(sorted(splits.items())), "labels": dict(sorted(labels.items())),
            "families": dict(sorted(families.items()))}


def write_records(path: str | Path, records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Fsynced JSONL; returns its bytes, SHA-256 and the record summary."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kept: list[Mapping[str, Any]] = []
    digest = hashlib.sha256()
    with path.open("xb") as handle:
        for record in records:
            data = (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode()
            handle.write(data)
            digest.update(data)
            kept.append({key: record.get(key) for key in ("reject_code", "field", "split", "label", "family")})
        handle.flush()
        os.fsync(handle.fileno())
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": digest.hexdigest(), **summarize(kept)}


def build_public(sources: Mapping[str, PublicSource], files: Mapping[str, Mapping[str, Mapping[str, Any]]], out: str | Path,
                 *, holdout: Any, screen: Mapping[str, Any], evidence_class: str = "live",
                 limits: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Adapt every downloaded training source into ``out/<key>.jsonl`` and return the public manifest.

    ``files[key][name]`` is a verified download record (path, bytes, sha256, hash_source). A source with no verified
    file is ``not_run`` with its reason and does not block the others."""
    out = Path(out)
    manifest: dict[str, Any] = {"version": PUBLIC_DATA_VERSION, "schema_map_version": SCHEMA_MAP_VERSION,
                                "template_version": TEMPLATE_VERSION, "licenses": license_manifest(sources),
                                "screen_sha256": canonical_hash(dict(screen)), "holdout_sha256": holdout.sha256,
                                "evidence_class": evidence_class, "sources": {}}
    for key, source in sorted(sources.items()):
        role, reason = source.eligibility()
        if role != "train":
            manifest["sources"][key] = {"status": "not_run", "reason": reason}
            continue
        downloads = files.get(key) or {}
        if not downloads:
            manifest["sources"][key] = {"status": "not_run", "reason": "not_run:file_unverified"}
            continue

        def rows(downloads: Mapping[str, Mapping[str, Any]] = downloads) -> Iterator[Any]:
            for name in sorted(downloads):
                yield from iter_rows(downloads[name]["path"])

        file_sha = canonical_hash({name: item["sha256"] for name, item in sorted(downloads.items())})
        try:
            summary = write_records(out / f"{key}.jsonl", adapt_rows(
                source, rows(), holdout=holdout, screen=screen, file_sha256=file_sha, evidence_class=evidence_class,
                limit=(limits or {}).get(key)))
        except (PublicDataError, ValueError, OSError) as exc:
            (out / f"{key}.jsonl").unlink(missing_ok=True)  # an unreadable file never leaves a partial ledger
            reason = exc.field if isinstance(exc, PublicDataError) else f"failed:{type(exc).__name__.lower()}"
            manifest["sources"][key] = {"status": "failed", "reason": reason}
            continue
        manifest["sources"][key] = {"status": "adapted", "files": {name: {k: item[k] for k in ("bytes", "sha256", "hash_source")}
                                                                   for name, item in sorted(downloads.items())},
                                    "records": summary}
    manifest["sha256"] = canonical_hash({key: value for key, value in manifest.items() if key != "sha256"})
    return manifest


def read_records(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def conversation_from(record: Mapping[str, Any]) -> Conversation:
    """The part 2 ``Conversation`` inside an accepted record (for decontamination and rendering)."""
    names = Conversation.__dataclass_fields__
    return Conversation(**{name: record[name] for name in names})


__all__ = [
    "ADAPTERS",
    "CATEGORIES",
    "LABELS",
    "NO_TOOLS",
    "PUBLIC_DATA_VERSION",
    "PublicDataError",
    "PublicRow",
    "PublicSource",
    "SCHEMA_MAP_VERSION",
    "TEMPLATES",
    "TRAINING_LICENSES",
    "TYPE_MAP",
    "adapt_rows",
    "build_public",
    "category_for",
    "compile_tools",
    "conversation_from",
    "download_file",
    "function_parameters",
    "iter_json_array",
    "iter_rows",
    "json_schema",
    "license_manifest",
    "load_sources",
    "operation_class",
    "public_family",
    "public_split",
    "read_records",
    "resolve_files",
    "summarize",
    "verify_file",
    "write_records",
    "xlam_parameters",
]
