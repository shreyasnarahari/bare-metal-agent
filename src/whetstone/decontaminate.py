"""Three-layer decontamination, the schema-family holdout, schema augmentation, and the contamination report.

**Config.** ``DecontaminationConfig`` is the ``decontamination`` section of ``evaluation/data/whetstone_mix_v1.json``
(pre-registered with the mix, pinned to the holdout file) plus the holdout's semantic hash. Its ``sha256`` is fixed
before any candidate is accepted; the index manifest adds the hash of every indexed evaluation file and row set.

**Views.** Every evaluation row and every training row becomes a ``RowView``: normalized user turns, the
rename-invariant tool-shape multiset, tool text (descriptions), gold/assistant calls, and upstream source ids.
Normalization is NFKC, casefold, ``\\w+`` tokens.

1. **Exact.** ``query_schema``: SHA-256 of the tool-shape multiset (names, parameter names and descriptions removed,
   so schema order, JSON whitespace and renames cannot bypass it) plus the normalized user turns. ``arguments``:
   SHA-256 of the sorted list of each call's sorted normalized argument values, only when informative (a string of
   at least four characters or two values). ``source_id``: SHA-256 of each normalized upstream id.
2. **13-gram.** Token 13-grams of each evaluation row's user and argument fields, hashed with blake2b-64
   into bounded SQLite shards that hold only hashes and evaluation ids. Any shared 13-gram is a candidate hit. A
   field with fewer than 13 tokens is matched by exact normalized text only (``short_exact``).
3. **Near duplicate.** Deterministic 128-permutation MinHash over word 3-shingles, 32 bands of 4 rows; every band
   collision is re-scored with exact shingle Jaccard (``>= 0.7``, or ``>= 0.5`` when the normalized arguments are
   equal). An optional single-instance CPU embedding screen can only add hits, never exonerate.

The report keeps evaluation/training ids and match hashes, never private text. Any hit removes the training row
(``contaminated:<layer>``) unless a versioned review ledger marks that exact (row, evaluation id, layer) a reviewed
false positive; reviewed residuals stay listed. Exact hits cannot be reviewed away. The evaluation row is never
touched. ``verdict`` is ``zero`` only when every required evaluation source is indexed with hashes and no unreviewed
residual remains after a full re-screen of the kept rows; otherwise ``nonzero`` or ``insufficient_evidence``, both of
which block training. CPU fixtures prove detection logic, never that a real corpus is clean.

**Family holdout.** Enforced independently of text: a verified own/teacher row in a held-out family is
``contaminated:held_out_family``; an unmapped family is ``quarantined:unmapped_family``; a public row whose stable
split is validation or test never trains (held-out families have no train split at all).

**Augmentation.** ``augment`` renames tools and parameters, shuffles tool order and adds reviewed distractors only
after ``mapping_preserved`` proves that undoing the renames returns the original gold calls exactly; the augmented row
is screened again, and an augmented evaluation row is still contamination because every exact key is rename- and
order-invariant.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .holdouts import ROOT, UNMAPPED, file_sha256
from .types import WhetstoneError

DECONTAMINATION_VERSION = 1
REPORT_VERSION = 1
MIX_PATH = ROOT / "evaluation" / "data" / "whetstone_mix_v1.json"
MIX_FIELDS = frozenset({"schema", "version", "mix_id", "declared_utc", "declared_before", "holdout", "mix",
                        "decontamination", "packing"})
EXACT_LAYERS = ("exact_query_schema", "exact_arguments", "exact_source_id")
NEAR_LAYERS = ("ngram13", "short_exact", "minhash", "embedding")
LAYERS = EXACT_LAYERS + NEAR_LAYERS
VERDICTS = ("zero", "nonzero", "insufficient_evidence")
_TOKEN = re.compile(r"\w+")
_M64 = (1 << 64) - 1


class DecontaminationError(WhetstoneError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


# The declaration


@dataclass(frozen=True)
class MixDeclaration:
    document: Mapping[str, Any]
    file_sha256: str

    @property
    def sha256(self) -> str:
        return canonical_hash(dict(self.document))

    def section(self, name: str) -> Mapping[str, Any]:
        return self.document[name]


def load_mix(path: str | Path = MIX_PATH, *, holdout: Any = None) -> MixDeclaration:
    """The pre-registered mix/decontamination/packing declaration, pinned to the holdout file."""
    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise DecontaminationError(Path(path).name, f"unreadable ({type(exc).__name__})") from None
    if not isinstance(value, dict) or set(value) != MIX_FIELDS:
        raise DecontaminationError("fields", f"has exactly {sorted(MIX_FIELDS)}")
    if value["schema"] != "whetstone_mix" or value["version"] != 1:
        raise DecontaminationError("version", "schema/version must be whetstone_mix/1")
    if holdout is not None and value["holdout"] != {"holdout_id": holdout.holdout_id, "file_sha256": holdout.file_sha256}:
        raise DecontaminationError("holdout", "the declaration is pinned to another holdout file")
    section = value["decontamination"]
    minhash = section["minhash"]
    if minhash["bands"] * minhash["rows"] != minhash["permutations"] or section["ngram"]["n"] != 13:
        raise DecontaminationError("decontamination", "bands x rows must equal the permutations and n is 13")
    return MixDeclaration(value, file_sha256(path))


@dataclass(frozen=True)
class DecontaminationConfig:
    """The hashed decontamination identity (module docstring)."""

    document: Mapping[str, Any]
    holdout_sha256: str
    mix_file_sha256: str

    @classmethod
    def from_declaration(cls, declaration: MixDeclaration, holdout: Any) -> DecontaminationConfig:
        return cls(declaration.section("decontamination"), holdout.sha256, declaration.file_sha256)

    @property
    def sha256(self) -> str:
        return canonical_hash({"version": DECONTAMINATION_VERSION, "document": dict(self.document),
                               "holdout_sha256": self.holdout_sha256, "mix_file_sha256": self.mix_file_sha256})

    @property
    def screen(self) -> Mapping[str, Any]:
        return self.document["public_screen"]

    @property
    def required_sources(self) -> tuple[str, ...]:
        return tuple(sorted(self.document["evaluation_sources"]))

    def identity(self) -> dict[str, Any]:
        minhash = self.document["minhash"]
        return {"sha256": self.sha256, "version": DECONTAMINATION_VERSION, "ngram": self.document["ngram"]["n"],
                "minhash": {key: minhash[key] for key in ("permutations", "bands", "rows", "shingle", "jaccard_threshold",
                                                          "argument_jaccard_threshold")},
                "embedding": self.document["embedding"]["enabled"], "required_sources": list(self.required_sources)}


# Normalization


def tokens(text: Any) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFKC", str(text)).casefold())


def normal(text: Any) -> str:
    return " ".join(tokens(text))


def shape(node: Any) -> Any:
    """A JSON-Schema node's structure with every name and description removed (rename-invariant)."""
    from .public_data import TYPE_MAP

    if not isinstance(node, Mapping):
        return "?"
    kind = node.get("type")
    out: dict[str, Any] = {"t": TYPE_MAP.get(kind.strip().lower(), kind) if isinstance(kind, str) else kind}
    if "enum" in node:
        out["e"] = sorted(normal(item) for item in node["enum"])
    if "items" in node:
        out["i"] = shape(node["items"])
    if isinstance(node.get("properties"), Mapping):
        required = set(node.get("required") or [])
        out["p"] = sorted(json.dumps([shape(value), name in required], sort_keys=True)
                          for name, value in node["properties"].items())
    return out


def tool_shapes(tools: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    shapes = []
    for tool in tools:
        function = tool.get("function", tool) if isinstance(tool, Mapping) else {}
        shapes.append(json.dumps(shape(function.get("parameters") or {}), sort_keys=True))
    return tuple(sorted(shapes))


def tool_text(tools: Sequence[Mapping[str, Any]]) -> str:
    parts = []

    def walk(node: Any) -> None:
        if isinstance(node, Mapping):
            if isinstance(node.get("description"), str):
                parts.append(node["description"])
            for value in node.values():
                if isinstance(value, (Mapping, list)):
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for tool in tools:
        walk(tool.get("function", tool) if isinstance(tool, Mapping) else {})
    return " ".join(parts)


def argument_values(value: Any) -> list[str]:
    """Every scalar inside an argument object, normalized; keys (parameter names) are ignored."""
    if isinstance(value, Mapping):
        return [item for key in value for item in argument_values(value[key])]
    if isinstance(value, (list, tuple)):
        return [item for element in value for item in argument_values(element)]
    if isinstance(value, bool) or value is None:
        return [json.dumps(value)]
    if isinstance(value, (int, float)):
        return [repr(float(value))]
    return [normal(value)]


@dataclass(frozen=True)
class RowView:
    """One row's decontamination view (module docstring)."""

    row_id: str
    source: str
    user: str
    shapes: tuple[str, ...]
    tool_text: str
    calls: tuple[tuple[str, ...], ...]
    source_ids: tuple[str, ...] = ()
    role: str = "training"

    @property
    def arguments(self) -> str:
        return " ".join(value for call in self.calls for value in call)

    def query_key(self) -> str:
        return canonical_hash({"shapes": list(self.shapes), "user": self.user})

    def argument_key(self, rule: Mapping[str, int]) -> str | None:
        values = [value for call in self.calls for value in call]
        informative = len(values) >= rule["min_values"] or any(len(value) >= rule["min_string_chars"] for value in values
                                                               if not value.startswith(("true", "false", "null")))
        if not values or not informative:
            return None
        return canonical_hash(sorted(sorted(call) for call in self.calls))

    def source_keys(self) -> list[str]:
        return sorted({canonical_hash(normal(item)) for item in self.source_ids if normal(item)})

    def fields(self, names: Sequence[str] = ("user", "arguments")) -> dict[str, str]:
        values = {"user": self.user, "arguments": self.arguments, "tool_text": normal(self.tool_text)}
        return {name: values[name] for name in names}


def view_from_messages(row_id: str, source: str, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]],
                       *, calls: Sequence[tuple[str, Any]] | None = None, source_ids: Sequence[str] = (),
                       role: str = "training") -> RowView:
    user = " ".join(normal(m.get("content") or "") for m in messages if m.get("role") in ("user", "human"))
    if calls is None:
        calls = []
        for message in messages:
            for item in message.get("tool_calls") or []:
                function = item.get("function", item)
                arguments = function.get("arguments")
                if isinstance(arguments, str):
                    try:
                        arguments = strict_json_loads(arguments)
                    except StrictJSONError:
                        arguments = {"raw": arguments}
                calls.append((function.get("name", ""), arguments))
    normalized = tuple(tuple(argument_values(arguments)) for _, arguments in calls)
    return RowView(row_id, source, user, tool_shapes(tools), tool_text(tools), normalized, tuple(map(str, source_ids)), role)


def view_from_record(record: Mapping[str, Any]) -> RowView:
    """A conversation record (public, teacher, or harvested sample)."""
    ids = [record.get("source_episode", "")] + list(record.get("upstream_ids") or [])
    if record.get("source_id"):
        ids.append(f"{record.get('source')}:{record['source_id']}")
        ids.append(str(record["source_id"]))
    return view_from_messages(row_key(record), str(record.get("source") or record.get("provenance")),
                              record["messages"], record["tools"], source_ids=[item for item in ids if item])


def row_key(record: Mapping[str, Any]) -> str:
    return str(record.get("sample_id") or record.get("row_sha256") or canonical_hash([record["messages"], record["tools"]]))


# Evaluation sources


def store_schemas(names: Sequence[str]) -> list[dict[str, Any]]:
    from steadyhand import build_registry

    schemas = {schema["function"]["name"]: schema for schema in build_registry().schemas()}
    return [schemas[name] for name in names if name in schemas]


def task_views(suite: str, rows: Iterable[tuple[str, str, Sequence[str], Sequence[Sequence[Mapping[str, Any]]]]]) -> list[RowView]:
    """Rows of (row id, goal, tool names, reference steps) as evaluation views."""
    out = []
    for row_id, goal, tools, steps in rows:
        calls = [(item["name"], item.get("arguments", {})) for step in steps or () for item in step]
        out.append(view_from_messages(f"{suite}:{row_id}", suite, [{"role": "user", "content": goal}], store_schemas(tools),
                                      calls=calls, source_ids=[row_id], role="evaluation"))
    return out


def repository_views(name: str, spec: Mapping[str, Any], *, root: Path = ROOT) -> tuple[list[RowView], dict[str, Any]]:
    """An in-repository evaluation source with its file hash."""
    path = root / spec["path"]
    loader = spec["loader"]
    if loader == "plumbline_core":
        from plumbline.suite import load_suite

        suite = load_suite(path)
        rows = [(task.task_id, task.goal, task.tools, suite.source_task(task.task_id).reference_steps) for task in suite.tasks]
        views = task_views(name, rows)
        views += [view_from_messages(f"{name}:{task.task_id}:{index}", name, [{"role": "user", "content": text}], [],
                                     role="evaluation") for task in suite.tasks
                  for index, text in enumerate(getattr(task, "paraphrases", ()) or ()) if isinstance(text, str)]
        evidence = {"suite_sha256": suite.sha256}
    elif loader == "switchboard_tasks":
        from switchboard.tasks import load_suite

        suite = load_suite(path)
        views = task_views(name, [(task.task_id, task.spec.goal, task.spec.tools, task.source.reference_steps)
                                  for task in suite.tasks])
        evidence = {"suite_sha256": suite.sha256}
    elif loader == "plumbline_paraphrases":
        views = [view_from_messages(f"{name}:{row['task_id']}:{row['paraphrase_id']}", name,
                                    [{"role": "user", "content": row["text"]}], [], role="evaluation")
                 for row in _jsonl(path)]
        evidence = {}
    elif loader == "jsonl_goals":
        rows = []
        for row in _jsonl(path):
            row_id = row.get("task_id") or row.get("id")
            goal = row.get("goal") or row.get("objective") or ""
            steps = row.get("reference_steps") or row.get("reference") or []
            tools = row.get("expected_tools") or sorted({item["name"] for step in steps for item in step})
            rows.append((row_id, goal, tools, steps))
        views = task_views(name, rows)
        evidence = {}
    else:
        raise DecontaminationError(f"evaluation_sources.{name}.loader", f"unknown loader {loader!r}")
    return views, {"files": {spec["path"]: file_sha256(path)}, "rows": len(views), **evidence}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [strict_json_loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


USER_KEYS = ("question", "query", "prompt", "instructions", "task_instructions", "reason_for_call", "known_info",
             "unknown_info", "content", "text", "value", "goal", "objective")


def generic_views(name: str, rows: Iterable[Mapping[str, Any]], *, prefix: str = "") -> list[RowView]:
    """Maximal evaluation views of upstream rows whose exact shape varies: every user-visible text, every tool
    definition, every answer-like structure and every id. Evaluation rows are over-indexed, never dropped."""
    views = []
    for index, row in enumerate(rows):
        texts, answers, ids, tools = [], [], [], []

        def walk(node: Any, key: str = "", role: str | None = None) -> None:
            if isinstance(node, Mapping):
                local = node.get("role") or node.get("from") or role
                for child_key, value in node.items():
                    lowered = str(child_key).lower()
                    if lowered in ("tools", "function", "functions", "orig_tools") and isinstance(value, (list, str)):
                        decoded = _maybe_json(value)
                        tools.extend(item for item in (decoded if isinstance(decoded, list) else []) if isinstance(item, Mapping))
                    elif lowered in ("answers", "answer", "ground_truth", "possible_answer", "correct_answer", "target_tool",
                                     "tool_calls", "calls", "evaluation_criteria", "actions"):
                        answers.append(_maybe_json(value))
                    elif lowered in ("id", "uuid", "source_id", "prompt_id", "task_id") and isinstance(value, (str, int)):
                        ids.append(str(value))
                    else:
                        walk(value, lowered, local)
            elif isinstance(node, list):
                for item in node:
                    walk(item, key, role)
            elif isinstance(node, str) and key not in ("role", "from", "type", "name"):
                if role in ("user", "human") or (role is None and key in USER_KEYS):
                    texts.append(node)

        walk(row)
        calls = [call for answer in answers for call in answer_calls(answer)]
        views.append(view_from_messages(f"{name}:{prefix}{ids[0] if ids else index}", name,
                                        [{"role": "user", "content": " ".join(texts)}], tools, calls=calls,
                                        source_ids=ids, role="evaluation"))
    return views


def answer_calls(node: Any) -> list[tuple[str, Any]]:
    """Calls inside an upstream answer structure: ``{name, arguments}`` objects, BFCL ``{function: {arg: [allowed,
    ...]}}`` ground truth (first allowed value), and Python call strings with literal keyword arguments."""
    import ast

    if isinstance(node, str):
        try:
            tree = ast.parse(node.strip(), mode="eval")
        except SyntaxError:
            return []
        body = tree.body.elts if isinstance(tree.body, ast.List) else [tree.body]
        out = []
        for item in body:
            if isinstance(item, ast.Call) and isinstance(item.func, (ast.Name, ast.Attribute)):
                try:
                    arguments = {kw.arg: ast.literal_eval(kw.value) for kw in item.keywords if kw.arg}
                except (ValueError, SyntaxError, TypeError):
                    continue
                out.append((ast.unparse(item.func), arguments))
        return out
    if isinstance(node, list):
        return [call for item in node for call in answer_calls(item)]
    if isinstance(node, Mapping):
        if isinstance(node.get("name"), str) and "arguments" in node:
            arguments = _maybe_json(node["arguments"])
            return [(node["name"], arguments if isinstance(arguments, Mapping) else {"value": arguments})]
        if len(node) == 1:
            (key, inner), = node.items()
            if isinstance(key, str) and isinstance(inner, Mapping) and all(isinstance(v, list) for v in inner.values()):
                return [(key, {arg: (values[0] if values else None) for arg, values in inner.items()})]
        return [call for value in node.values() for call in answer_calls(value)]
    return []


def _maybe_json(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return strict_json_loads(value)
        except StrictJSONError:
            return value
    return value


def bfcl_views(name: str, checkout: str | Path, plumbline_lock: Mapping[str, Any]) -> tuple[list[RowView], dict[str, Any]]:
    """Every ``data/BFCL_v4_*.json`` prompt file and its possible answers at the pinned BFCL commit; files the
    Plumbline lock pins are checked against their pins, every file is hashed into the evidence."""
    root = Path(checkout) / "bfcl_eval"
    pins = plumbline_lock["benchmarks"]["bfcl"]["data"]["files"]
    views, files = [], {}
    for path in sorted((root / "data").glob("BFCL_v4_*.json")):
        relative = f"data/{path.name}"
        digest = file_sha256(path)
        if relative in pins and pins[relative]["sha256"] != digest:
            raise DecontaminationError(f"bfcl.{relative}", "differs from the Plumbline lock")
        files[relative] = digest
        answers = {}
        answer_path = root / "data" / "possible_answer" / path.name
        if answer_path.is_file():
            files[f"data/possible_answer/{path.name}"] = file_sha256(answer_path)
            answers = {row.get("id"): row for row in _jsonl(answer_path)}
        rows = []
        for row in _jsonl(path):
            merged = dict(row)
            if row.get("id") in answers:
                merged["ground_truth"] = answers[row["id"]].get("ground_truth")
            rows.append(merged)
        views += generic_views(name, rows)
    if not files:
        raise DecontaminationError(name, "no BFCL_v4 data file under the checkout")
    return views, {"files": files, "rows": len(views),
                   "commit": plumbline_lock["benchmarks"]["bfcl"]["source"]["commit"]}


def tau2_views(name: str, checkout: str | Path, plumbline_lock: Mapping[str, Any]) -> tuple[list[RowView], dict[str, Any]]:
    from plumbline.eval.datasets import tau2_tasks

    domains = tau2_tasks(checkout, plumbline_lock)
    views = []
    for domain, value in sorted(domains.items()):
        views += generic_views(name, value["tasks"], prefix=f"{domain}:")
    files = dict(plumbline_lock["benchmarks"]["tau2_bench"]["data"]["files"])
    return views, {"files": files, "rows": len(views)}


# Hashing primitives


def gram_hash(items: Sequence[str]) -> int:
    return int.from_bytes(hashlib.blake2b("\0".join(items).encode("utf-8"), digest_size=8).digest(), "big") >> 1


def ngrams(text: str, n: int = 13) -> set[int]:
    words = text.split()
    return {gram_hash(words[index:index + n]) for index in range(len(words) - n + 1)}


def shingles(view: RowView, size: int) -> set[int]:
    words = (view.user + " " + view.arguments).split()
    if len(words) < size:
        return {gram_hash(words)} if words else set()
    return {gram_hash(words[index:index + size]) for index in range(len(words) - size + 1)}


def permutations(seed: str, count: int) -> list[tuple[int, int]]:
    out = []
    for index in range(count):
        digest = hashlib.sha256(f"{seed}\0{index}".encode()).digest()
        out.append((int.from_bytes(digest[:8], "big") | 1, int.from_bytes(digest[8:16], "big")))
    return out


def minhash(values: set[int], perms: Sequence[tuple[int, int]]) -> tuple[int, ...]:
    if not values:
        return tuple(_M64 for _ in perms)
    return tuple(min(((a * x + b) & _M64) >> 32 for x in values) for a, b in perms)


def bands(signature: Sequence[int], count: int, rows: int) -> list[str]:
    return [f"{band}:" + hashlib.blake2b(repr(tuple(signature[band * rows:(band + 1) * rows])).encode(),
                                         digest_size=8).hexdigest() for band in range(count)]


def jaccard(left: set[int], right: set[int]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / len(left | right)


# The index


@dataclass(frozen=True)
class Hit:
    layer: str
    evaluation_id: str
    evaluation_source: str
    match_sha256: str
    score: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {"layer": self.layer, "evaluation_id": self.evaluation_id, "evaluation_source": self.evaluation_source,
                "match_sha256": self.match_sha256, "score": self.score}


class ContaminationIndex:
    """Evaluation keys, 13-gram SQLite shards and MinHash buckets in one directory (module docstring)."""

    def __init__(self, root: Path, config: DecontaminationConfig, manifest: Mapping[str, Any]) -> None:
        self.root, self.config, self.manifest = root, config, dict(manifest)
        exact = json.loads((root / "exact.json").read_text(encoding="utf-8"))
        self.exact = {layer: {key: list(ids) for key, ids in exact[layer].items()} for layer in EXACT_LAYERS}
        self.short = {field: dict(values) for field, values in exact["short_exact"].items()}
        self.rows: dict[str, dict[str, Any]] = {}
        self.buckets: dict[str, list[str]] = defaultdict(list)
        with (root / "rows.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                row["shingles"] = set(row["shingles"])
                self.rows[row["id"]] = row
                for band in row["bands"]:
                    self.buckets[band].append(row["id"])
        minhash_spec = config.document["minhash"]
        self.perms = permutations(minhash_spec["seed"], minhash_spec["permutations"])
        self.shards = [sqlite3.connect(f"file:{root / 'ngram' / f'shard_{index:02d}.sqlite'}?mode=ro", uri=True,
                                       check_same_thread=False)
                       for index in range(config.document["ngram"]["shards"])]

    def close(self) -> None:
        for shard in self.shards:
            shard.close()

    def __enter__(self) -> ContaminationIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def source_of(self, evaluation_id: str) -> str:
        return evaluation_id.split(":", 1)[0]

    def screen(self, view: RowView, *, embedding: Callable[[RowView], Sequence[tuple[str, float]]] | None = None,
               stats: dict[str, int] | None = None) -> list[Hit]:
        rule = self.config.document["exact"]["informative_arguments"]
        hits: list[Hit] = []
        query = view.query_key()
        if view.user:
            hits += [Hit("exact_query_schema", item, self.source_of(item), query) for item in self.exact["exact_query_schema"].get(query, [])]
        argument = view.argument_key(rule)
        if argument:
            hits += [Hit("exact_arguments", item, self.source_of(item), argument) for item in self.exact["exact_arguments"].get(argument, [])]
        for key in view.source_keys():
            hits += [Hit("exact_source_id", item, self.source_of(item), key) for item in self.exact["exact_source_id"].get(key, [])]
        n = self.config.document["ngram"]["n"]
        for name, text in view.fields(self.config.document["ngram"]["fields"]).items():
            words = text.split()
            if 0 < len(words) < n:
                key = canonical_hash(text)
                hits += [Hit("short_exact", item, self.source_of(item), key) for item in self.short.get(name, {}).get(key, [])]
            grams = sorted(ngrams(text, n))
            if not grams:
                continue
            found: dict[str, int] = {}
            for shard_index, shard in enumerate(self.shards):
                mine = [gram for gram in grams if gram % len(self.shards) == shard_index]
                for offset in range(0, len(mine), 500):
                    batch = mine[offset:offset + 500]
                    marks = ",".join("?" * len(batch))
                    for gram, row in shard.execute(f"SELECT h, row FROM grams WHERE h IN ({marks})", batch):
                        found.setdefault(row, gram)
            hits += [Hit("ngram13", row, self.source_of(row), f"{gram:016x}") for row, gram in sorted(found.items())]
        spec = self.config.document["minhash"]
        mine = shingles(view, spec["shingle"])
        signature = minhash(mine, self.perms)
        candidates = {row for band in bands(signature, spec["bands"], spec["rows"]) for row in self.buckets.get(band, ())}
        if stats is not None:
            stats["candidates"] = len(candidates)
        for row_id in sorted(candidates):
            row = self.rows[row_id]
            score = jaccard(mine, row["shingles"])
            same_arguments = bool(argument) and argument == row["argument_key"]
            threshold = spec["argument_jaccard_threshold"] if same_arguments else spec["jaccard_threshold"]
            if score >= threshold:
                hits.append(Hit("minhash", row_id, self.source_of(row_id), canonical_hash(list(signature)), round(score, 6)))
        if embedding is not None:
            threshold = self.config.document["embedding"]["cosine_threshold"]
            hits += [Hit("embedding", row, self.source_of(row), canonical_hash([view.row_id, row]), round(score, 6))
                     for row, score in embedding(view) if score >= threshold]
        unique = {(hit.layer, hit.evaluation_id): hit for hit in hits}
        return [unique[key] for key in sorted(unique)]

    def candidates(self, view: RowView) -> int:
        """Band collisions before re-scoring (reported per layer)."""
        spec = self.config.document["minhash"]
        signature = minhash(shingles(view, spec["shingle"]), self.perms)
        return len({row for band in bands(signature, spec["bands"], spec["rows"]) for row in self.buckets.get(band, ())})


def build_index(root: str | Path, sources: Mapping[str, tuple[Sequence[RowView], Mapping[str, Any]]],
                config: DecontaminationConfig) -> dict[str, Any]:
    """Write the index for ``sources`` (name -> (views, evidence)) into an empty ``root``; returns the manifest.
    Required sources that are absent are listed as ``not_indexed`` (the verdict then cannot be zero)."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise DecontaminationError("index", "the index directory must be empty; a rebuilt index is a new identity")
    (root / "ngram").mkdir(parents=True)
    spec, n = config.document, config.document["ngram"]["n"]
    shard_count = spec["ngram"]["shards"]
    shards = [sqlite3.connect(root / "ngram" / f"shard_{index:02d}.sqlite") for index in range(shard_count)]
    for shard in shards:
        shard.execute("CREATE TABLE grams (h INTEGER NOT NULL, row TEXT NOT NULL)")
    exact: dict[str, dict[str, list[str]]] = {layer: defaultdict(list) for layer in EXACT_LAYERS}
    short: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    perms = permutations(spec["minhash"]["seed"], spec["minhash"]["permutations"])
    rule = spec["exact"]["informative_arguments"]
    evidence = {}
    with (root / "rows.jsonl").open("w", encoding="utf-8") as rows_out:
        for name in sorted(sources):
            views, source_evidence = sources[name]
            evidence[name] = dict(source_evidence)
            for view in views:
                if view.user:
                    exact["exact_query_schema"][view.query_key()].append(view.row_id)
                argument = view.argument_key(rule)
                if argument:
                    exact["exact_arguments"][argument].append(view.row_id)
                for key in view.source_keys():
                    exact["exact_source_id"][key].append(view.row_id)
                pending: dict[int, list[tuple[int, str]]] = defaultdict(list)
                for field_name, text in view.fields(spec["ngram"]["fields"]).items():
                    words = text.split()
                    if 0 < len(words) < n:
                        short[field_name][canonical_hash(text)].append(view.row_id)
                    for gram in ngrams(text, n):
                        pending[gram % shard_count].append((gram, view.row_id))
                for index, rows in pending.items():
                    shards[index].executemany("INSERT INTO grams VALUES (?, ?)", sorted(set(rows)))
                mine = shingles(view, spec["minhash"]["shingle"])
                signature = minhash(mine, perms)
                rows_out.write(json.dumps({"id": view.row_id, "shingles": sorted(mine), "argument_key": argument,
                                           "bands": bands(signature, spec["minhash"]["bands"], spec["minhash"]["rows"])},
                                          separators=(",", ":")) + "\n")
    for shard in shards:
        shard.execute("CREATE INDEX grams_h ON grams (h)")
        shard.commit()
        shard.close()
    data = {layer: {key: sorted(set(ids)) for key, ids in sorted(values.items())} for layer, values in exact.items()}
    data["short_exact"] = {name: {key: sorted(set(ids)) for key, ids in sorted(values.items())}
                           for name, values in sorted(short.items())}
    (root / "exact.json").write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    files = {str(path.relative_to(root)): file_sha256(path) for path in sorted(root.rglob("*")) if path.is_file()}
    manifest = {"version": DECONTAMINATION_VERSION, "config_sha256": config.sha256, "sources": evidence,
                "indexed": sorted(sources), "not_indexed": sorted(set(config.required_sources) - set(sources)),
                "rows": sum(len(views) for views, _ in sources.values()), "files": files}
    manifest["sha256"] = canonical_hash(manifest)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def open_index(root: str | Path, config: DecontaminationConfig) -> ContaminationIndex:
    """Open a built index after re-hashing every file against its manifest (a tampered index is refused)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    body = {key: value for key, value in manifest.items() if key != "sha256"}
    if canonical_hash(body) != manifest.get("sha256") or manifest.get("config_sha256") != config.sha256:
        raise DecontaminationError("index.manifest", "the manifest hash or the configuration differs")
    for relative, digest in manifest["files"].items():
        path = root / relative
        if not path.is_file() or file_sha256(path) != digest:
            raise DecontaminationError(f"index.{relative}", "differs from the index manifest")
    return ContaminationIndex(root, config, manifest)


# Family holdout and decisions


def holdout_decision(record: Mapping[str, Any], holdout: Any) -> tuple[str, str | None]:
    """``("accepted", None)`` or the holdout's refusal, independent of any text similarity."""
    provenance = str(record.get("provenance", ""))
    family = record.get("family")
    if provenance.startswith("public:"):
        if family == UNMAPPED or record.get("split") == UNMAPPED:
            return "quarantined", "quarantined:unmapped_family"
        if family in holdout.held_out:
            return "contaminated", "contaminated:held_out_family"
        if record.get("split") != "train":
            return "ineligible", f"ineligible:public_{record.get('split')}"
        return "accepted", None
    if provenance not in ("journal", "rejection_sampled"):
        return "quarantined", "quarantined:unknown_provenance"
    if family == UNMAPPED or family not in holdout.families:
        return "quarantined", "quarantined:unmapped_family"
    if family in holdout.held_out:
        return "contaminated", "contaminated:held_out_family"
    return "accepted", None


def load_reviews(path: str | Path | None) -> dict[tuple[str, str, str], dict[str, Any]]:
    """The versioned review ledger: ``{"version": 1, "reviews": [{row_id, evaluation_id, layer, verdict, reviewer,
    rationale}]}``. Only near-duplicate layers can be reviewed ``false_positive``."""
    if path is None:
        return {}
    value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    if value.get("version") != 1:
        raise DecontaminationError("reviews.version", "is 1")
    out = {}
    for item in value["reviews"]:
        if item["layer"] not in NEAR_LAYERS or item["verdict"] not in ("false_positive", "contaminated") or \
                not item.get("reviewer") or not item.get("rationale"):
            raise DecontaminationError("reviews", "a review names a near-duplicate layer, a verdict, a reviewer and a "
                                                  "rationale; exact hits cannot be reviewed away")
        out[(item["row_id"], item["evaluation_id"], item["layer"])] = dict(item)
    return out


def decide(record: Mapping[str, Any], index: ContaminationIndex, holdout: Any, *,
           reviews: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
           embedding: Callable[[RowView], Sequence[tuple[str, float]]] | None = None) -> dict[str, Any]:
    """One training row's decision with every hit (ids and hashes only)."""
    view = view_from_record(record)
    status, reason = holdout_decision(record, holdout)
    stats: dict[str, int] = {}
    hits = index.screen(view, embedding=embedding, stats=stats)
    reviewed, unreviewed = [], []
    for hit in hits:
        review = (reviews or {}).get((view.row_id, hit.evaluation_id, hit.layer))
        if review is not None and review["verdict"] == "false_positive" and hit.layer in NEAR_LAYERS:
            reviewed.append({**hit.as_dict(), "review": {key: review[key] for key in ("reviewer", "verdict")}})
        else:
            unreviewed.append(hit.as_dict())
    if status == "accepted" and unreviewed:
        status, reason = "contaminated", f"contaminated:{unreviewed[0]['layer']}"
    return {"row_id": view.row_id, "source": view.source, "provenance": record.get("provenance"),
            "category": record.get("category"), "decision": status, "reason": reason, "hits": unreviewed,
            "reviewed": reviewed, "candidates": stats["candidates"]}


def screen_records(records: Iterable[Mapping[str, Any]], index: ContaminationIndex, holdout: Any, *,
                   reviews: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None,
                   runtime: Any = None) -> Iterator[tuple[Mapping[str, Any], dict[str, Any]]]:
    """Decisions in input order. With a runtime, screening runs on its shared bounded I/O pool (SQLite reads),
    bounded by the prefetch depth; there is no per-shard or nested pool."""
    if runtime is None:
        for record in records:
            yield record, decide(record, index, holdout, reviews=reviews)
        return
    from collections import deque

    from tidemark.scheduler import PREFETCH, REQUIRED

    depth = max(1, runtime.prefetcher.depth + 1)
    pending: deque = deque()
    for record in records:
        pending.append((record, runtime.submit_io(_decide_call, record, index, holdout, reviews,
                                                  priority=PREFETCH if pending else REQUIRED)))
        if len(pending) >= depth:
            first, future = pending.popleft()
            yield first, future.result()
    for record, future in pending:
        yield record, future.result()


def _decide_call(record: Mapping[str, Any], index: ContaminationIndex, holdout: Any,
                 reviews: Mapping[tuple[str, str, str], Mapping[str, Any]] | None) -> dict[str, Any]:
    return decide(record, index, holdout, reviews=reviews)


# Augmentation


def _rename(name: str, seed: str, kind: str) -> str:
    digest = hashlib.sha256("\0".join((seed, kind, name)).encode()).hexdigest()
    return f"{kind}_{digest[:8]}"


def augment(record: Mapping[str, Any], *, seed: str, distractors: Sequence[Mapping[str, Any]] = ()) -> tuple[dict[str, Any], dict[str, Any]]:
    """A renamed, reordered, optionally distractor-extended copy and its name mapping (module docstring)."""
    tools, mapping = [], {"tools": {}, "parameters": {}}
    for tool in record["tools"]:
        function = tool["function"]
        new_name = _rename(function["name"], seed, "tool")
        mapping["tools"][function["name"]] = new_name
        parameters = json.loads(json.dumps(function.get("parameters") or {}))
        renamed = {}
        for key, value in (parameters.get("properties") or {}).items():
            renamed_key = _rename(f"{function['name']}.{key}", seed, "arg")
            mapping["parameters"][f"{function['name']}.{key}"] = renamed_key
            renamed[renamed_key] = value
        if "properties" in parameters:
            parameters["properties"] = renamed
            parameters["required"] = [mapping["parameters"][f"{function['name']}.{key}"]
                                      for key in parameters.get("required") or []]
            if not parameters["required"]:
                parameters.pop("required")
        tools.append({"type": "function", "function": {**function, "name": new_name, "parameters": parameters}})
    known = {tool["function"]["name"] for tool in tools}
    for extra in distractors:
        if extra["function"]["name"] in mapping["tools"] or extra["function"]["name"] in known:
            raise DecontaminationError("distractors", "a distractor shares a name with the row's tools")
        tools.append(json.loads(json.dumps(extra)))
    random.Random(canonical_hash([seed, record.get("row_sha256") or row_key(record)])).shuffle(tools)
    messages = []
    for message in record["messages"]:
        copy = json.loads(json.dumps(message))
        for item in copy.get("tool_calls") or []:
            original = item["function"]["name"]
            arguments = strict_json_loads(item["function"]["arguments"])
            item["function"]["name"] = mapping["tools"][original]
            item["function"]["arguments"] = json.dumps({mapping["parameters"][f"{original}.{key}"]: value
                                                        for key, value in arguments.items()},
                                                       ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        messages.append(copy)
    augmented = {**record, "tools": tools, "messages": messages, "augmentation": {"seed": seed,
                 "mapping_sha256": canonical_hash(mapping), "distractors": len(distractors)}}
    augmented["row_sha256"] = canonical_hash([record.get("row_sha256") or row_key(record), "augmented", seed])
    if not mapping_preserved(record, augmented, mapping):
        raise DecontaminationError("augmentation", "the augmented row does not preserve the original gold mapping")
    return augmented, mapping


def mapping_preserved(original: Mapping[str, Any], augmented: Mapping[str, Any], mapping: Mapping[str, Any]) -> bool:
    """Undoing the renames on the augmented calls returns the original calls exactly, and every call validates."""
    from .public_data import validate_calls

    inverse_tools = {new: old for old, new in mapping["tools"].items()}
    inverse_params = {new: old.split(".", 1)[1] for old, new in mapping["parameters"].items()}

    def calls(messages: Sequence[Mapping[str, Any]], undo: bool) -> list[Any]:
        out = []
        for message in messages:
            for item in message.get("tool_calls") or []:
                name = item["function"]["name"]
                arguments = strict_json_loads(item["function"]["arguments"])
                if undo:
                    name = inverse_tools.get(name, name)
                    arguments = {inverse_params.get(key, key): value for key, value in arguments.items()}
                out.append([name, arguments])
        return out

    try:
        validate_calls(augmented["messages"], augmented["tools"])
    except Exception:  # noqa: BLE001 - any validation failure means the mapping is not preserved
        return False
    return calls(original["messages"], False) == calls(augmented["messages"], True)


# The report


def contamination_report(decisions: Sequence[Mapping[str, Any]], index_manifest: Mapping[str, Any],
                         config: DecontaminationConfig, *, residual: Sequence[Mapping[str, Any]],
                         reviews_sha256: str | None = None, evidence_class: str = "live") -> dict[str, Any]:
    """Per-layer candidates and hits, decisions by reason, thresholds, index and review hashes, every residual hit,
    and the verdict (module docstring)."""
    counts = Counter(item["decision"] for item in decisions)
    reasons = Counter(item["reason"] for item in decisions if item["reason"])
    layers = Counter(hit["layer"] for item in decisions for hit in item["hits"])
    reviewed = [dict(hit, row_id=item["row_id"]) for item in decisions for hit in item["reviewed"]]
    by_category = defaultdict(Counter)
    for item in decisions:
        by_category[str(item.get("category"))][item["decision"]] += 1
    unreviewed_residual = [dict(item) for item in residual]
    if index_manifest.get("not_indexed"):
        verdict = "insufficient_evidence"
    elif unreviewed_residual:
        verdict = "nonzero"
    else:
        verdict = "zero"
    report = {"version": REPORT_VERSION, "config": config.identity(), "thresholds": {
                  "ngram": config.document["ngram"]["n"], "minhash": dict(config.document["minhash"]),
                  "informative_arguments": dict(config.document["exact"]["informative_arguments"]),
                  "embedding": dict(config.document["embedding"])},
              "index": {"sha256": index_manifest["sha256"], "indexed": index_manifest["indexed"],
                        "not_indexed": index_manifest["not_indexed"], "rows": index_manifest["rows"],
                        "sources": {name: {"rows": value.get("rows"), "files": value.get("files")}
                                    for name, value in index_manifest["sources"].items()}},
              "rows": len(decisions), "decisions": dict(sorted(counts.items())), "reasons": dict(sorted(reasons.items())),
              "by_category": {name: dict(sorted(value.items())) for name, value in sorted(by_category.items())},
              "layer_hits": {layer: layers.get(layer, 0) for layer in LAYERS},
              "minhash_candidates": sum(item["candidates"] for item in decisions),
              "reviewed_residual": reviewed, "residual_hits": unreviewed_residual,
              "review_ledger_sha256": reviews_sha256, "evidence_class": evidence_class, "verdict": verdict,
              "blocks_training": verdict != "zero"}
    report["sha256"] = canonical_hash(report)
    return report


def validate_report(report: Mapping[str, Any]) -> None:
    """A report claiming zero without counts, thresholds, candidate reviews and hash evidence is invalid."""
    required = ("rows", "decisions", "layer_hits", "thresholds", "index", "residual_hits", "reviewed_residual",
                "minhash_candidates", "verdict", "sha256")
    missing = [name for name in required if name not in report]
    if missing:
        raise DecontaminationError("report", f"is missing {missing}")
    body = {key: value for key, value in report.items() if key != "sha256"}
    if canonical_hash(body) != report["sha256"]:
        raise DecontaminationError("report.sha256", "does not match the report")
    if report["verdict"] == "zero":
        if report["residual_hits"] or report["index"]["not_indexed"] or not report["index"]["sha256"]:
            raise DecontaminationError("report.verdict", "zero needs indexed sources, hashes and no residual hit")
        if set(report["layer_hits"]) != set(LAYERS) or not report["thresholds"].get("minhash"):
            raise DecontaminationError("report.verdict", "zero needs per-layer counts and thresholds")


def residual_check(kept: Iterable[Mapping[str, Any]], index: ContaminationIndex,
                   reviews: Mapping[tuple[str, str, str], Mapping[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Re-screen every kept row: any unreviewed hit is a residual (it should be none after removal)."""
    residual = []
    for record in kept:
        view = view_from_record(record)
        for hit in index.screen(view):
            review = (reviews or {}).get((view.row_id, hit.evaluation_id, hit.layer))
            if review is None or review["verdict"] != "false_positive" or hit.layer not in NEAR_LAYERS:
                residual.append({**hit.as_dict(), "row_id": view.row_id})
    return residual


def run_decontamination(records: Iterable[Mapping[str, Any]], index: ContaminationIndex, holdout: Any, out: str | Path, *,
                        reviews_path: str | Path | None = None, runtime: Any = None,
                        evidence_class: str = "live") -> dict[str, Any]:
    """Screen ``records`` into ``out/{kept,removed}.jsonl`` and ``out/decisions.jsonl`` (fsynced), re-screen the kept
    rows, and write ``out/contamination.json``. Returns the report."""
    import os

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reviews = load_reviews(reviews_path)
    decisions = []
    with (out / "kept.jsonl").open("x", encoding="utf-8") as kept, (out / "decisions.jsonl").open("x", encoding="utf-8") as log:
        for record, decision in screen_records(records, index, holdout, reviews=reviews, runtime=runtime):
            decisions.append(decision)
            log.write(json.dumps(decision, sort_keys=True) + "\n")
            if decision["decision"] == "accepted":
                kept.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        for handle in (kept, log):
            handle.flush()
            os.fsync(handle.fileno())
    from .public_data import read_records

    residual = residual_check(read_records(out / "kept.jsonl"), index, reviews)
    report = contamination_report(decisions, index.manifest, index.config, residual=residual,
                                  reviews_sha256=file_sha256(reviews_path) if reviews_path else None,
                                  evidence_class=evidence_class)
    report["files"] = {name: file_sha256(out / name) for name in ("kept.jsonl", "decisions.jsonl")}
    report["sha256"] = canonical_hash({key: value for key, value in report.items() if key != "sha256"})
    (out / "contamination.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


def replay_decontamination(out: str | Path, records: Sequence[Mapping[str, Any]], index_root: str | Path,
                           config: DecontaminationConfig, holdout: Any, *, reviews_path: str | Path | None = None) -> dict[str, Any]:
    """Re-derive every decision and the kept set in memory on the audited replay thread and compare them with the
    retained ``decisions.jsonl``/``kept.jsonl``/``contamination.json``; no file, network, process or model effect."""
    from .replay import on_replay_thread

    out = Path(out)

    def work() -> dict[str, Any]:
        index = open_index(index_root, config)
        try:
            reviews = load_reviews(reviews_path)
            derived = [decide(record, index, holdout, reviews=reviews) for record in records]
            kept = [record for record, decision in zip(records, derived) if decision["decision"] == "accepted"]
            residual = residual_check(kept, index, reviews)
        finally:
            index.close()
        lines = (out / "decisions.jsonl").read_text(encoding="utf-8").splitlines()
        recorded = [json.loads(line) for line in lines if line.strip()]
        kept_text = "".join(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in kept)
        report = json.loads((out / "contamination.json").read_text(encoding="utf-8"))
        problems = []
        if recorded != json.loads(json.dumps(derived)):
            first = next((i for i, (a, b) in enumerate(zip(recorded, json.loads(json.dumps(derived)))) if a != b),
                         min(len(recorded), len(derived)))
            problems.append(f"decisions:{first}")
        if hashlib.sha256(kept_text.encode()).hexdigest() != report["files"]["kept.jsonl"]:
            problems.append("kept.jsonl")
        if json.loads(json.dumps(residual)) != report["residual_hits"]:
            problems.append("residual_hits")
        return {"problems": problems, "rows": len(derived)}

    value, effects = on_replay_thread(work, timeout=None)
    if value is None:
        return {"ok": False, "first_difference": "effect", "effects": effects}
    ok = not value["problems"] and not any(effects.values())
    return {"ok": ok, "first_difference": value["problems"][0] if value["problems"] else (None if ok else "effects"),
            "effects": effects, "rows": value["rows"]}


__all__ = [
    "ContaminationIndex",
    "DECONTAMINATION_VERSION",
    "DecontaminationConfig",
    "DecontaminationError",
    "EXACT_LAYERS",
    "Hit",
    "LAYERS",
    "MIX_PATH",
    "MixDeclaration",
    "NEAR_LAYERS",
    "RowView",
    "VERDICTS",
    "answer_calls",
    "augment",
    "bfcl_views",
    "build_index",
    "contamination_report",
    "decide",
    "generic_views",
    "holdout_decision",
    "load_mix",
    "load_reviews",
    "mapping_preserved",
    "minhash",
    "ngrams",
    "normal",
    "open_index",
    "replay_decontamination",
    "repository_views",
    "residual_check",
    "run_decontamination",
    "screen_records",
    "shape",
    "tau2_views",
    "task_views",
    "tool_shapes",
    "tokens",
    "validate_report",
    "view_from_messages",
    "view_from_record",
]
