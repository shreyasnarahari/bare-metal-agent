"""Strict public and own manifests: pinned locks, deterministic eligible subsets, and every excluded id with its reason.

**Lock.** ``load_lock`` reads ``evaluation/locks/plumbline.json`` (the exact BFCL,
tau2-bench, vLLM, model, and driver identities inspected for part 5) and refuses a
malformed lock: every file hash must be a SHA-256 hex digest and every commit a
full git SHA. ``driver_problems`` compares each isolated driver's bytes with the
hash the lock pins, so an edited driver is refused before any run.

**Manifests.** A ``PublicManifest`` pins one benchmark (``plumbline_core``,
``bfcl``, or ``tau2_bench``), its bindings (source commit, package version, the
data-file hashes it was built from, the lock and driver hashes), the split, the
deterministic selection rule and seed, the declared conditions and trials ``K``,
and every selected item in original order: ``item_id``, original ``position``
within its source file, a ``stratum`` (BFCL category or memory backend,
tau2-bench domain, or own ``mode/condition``), the payload hash, eligibility with
its reason, dependencies (BFCL memory prerequisites), and control applicability.
``excluded`` lists every ineligible id of the population with its reason;
nothing is deleted to improve a denominator. ``scope`` always says whether the
manifest is a subset: a public subset is ``requested_scope_subset`` and is never
an official full-frame score.

**Selection.** ``select_items`` sorts by id, shuffles with the declared seed
(``toolsmith.evaluation.metrics.deterministic_subset``) per stratum, and returns
the chosen eligible items in original order. No test split is tuned on.

**Strict screening.** Duplicate or misaligned ids (prompt and answer rows out of
step), unknown categories, unsafe identifiers (anything that would become a path
component must be a safe id or a declared name), secret-like text, non-finite
numbers, unreachable gold (BFCL: turn counts that differ from the ground truth,
unparseable or undeclared ground-truth calls, empty memory answers; tau2-bench:
no evaluation criteria or an unknown reward basis), and changed benchmark
bindings (file hashes, row counts, the tau2-bench subset frame digest) are all
refused or listed before any run.

**Eligibility.** BFCL cases that need a web-search backend are
``unsupported:web_search_backend`` (never no-call successes). BFCL memory items
depend on their scenario's prerequisite conversations and need the
``private_workspace`` isolation tier (they write memory snapshots); multi-turn
categories run in the ``isolated_driver`` profile (pure in-memory mock APIs).
tau2-bench runs English ``retail`` and ``airline`` text tasks from the pinned
``*_50`` subsets; ``LLMGTAgent`` reference controls apply to tasks with at least
one action, and ``DummyUser`` null controls only to solo-agent tasks (not these
domains), so they are listed ``not_applicable`` with that reason.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.metrics import deterministic_subset
from toolsmith.evaluation.models import canonical_hash

ROOT = Path(__file__).resolve().parents[3]
LOCK_PATH = ROOT / "evaluation" / "locks" / "plumbline.json"
DRIVERS_DIR = Path(__file__).resolve().parent / "drivers"
DRIVER_NAMES = ("bfcl_driver.py", "tau2_driver.py", "vllm_driver.py")
PUBLIC_DATASET_VERSION = 1
PUBLIC_BENCHMARKS = ("plumbline_core", "bfcl", "tau2_bench")
SELECTIONS = ("declared_scope", "requested_scope_subset", "full_population")
BFCL_CATEGORIES = ("multi_turn_base", "multi_turn_long_context", "multi_turn_miss_func", "multi_turn_miss_param", "memory")
MULTI_TURN = BFCL_CATEGORIES[:4]
MEMORY_BACKENDS = ("kv", "vector", "rec_sum")
MEMORY_SCENARIOS = ("customer", "healthcare", "finance", "student", "notetaker")
TAU2_DOMAINS = ("airline", "retail")
TAU2_REWARD_TYPES = ("DB", "ENV_ASSERTION", "ACTION", "COMMUNICATE", "NL_ASSERTION")
WEB_SEARCH = "unsupported:web_search_backend"
DUMMY_USER_NOT_APPLICABLE = "not_applicable:dummy_user_requires_a_solo_agent_task"
ISOLATION = {"multi_turn": "isolated_driver", "memory": "private_workspace", "tau2_bench": "isolated_driver"}
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:|-]{0,159}")
_HASH = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
MOCK_CREDENTIAL_FLAG = "mock_credential_assignment_in_pinned_public_data"
SUBSET_RULE = "toolsmith deterministic_subset per stratum: sort by id, seeded shuffle, first count, original order"


class PublicDatasetError(ValueError):
    """A lock, manifest, id list, or source row breaks a rule; every problem found is listed."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems) if problems else "invalid public dataset")
        self.problems = tuple(problems)


# The lock


def _hashes(where: str, files: Mapping[str, Any]) -> list[str]:
    problems = []
    for name, value in files.items():
        digest = value.get("sha256") if isinstance(value, Mapping) else value
        if not isinstance(digest, str) or not _HASH.fullmatch(digest):
            problems.append(f"{where}.{name}: not a sha256")
    return problems


def load_lock(path: str | Path = LOCK_PATH) -> dict[str, Any]:
    """The pinned identities (module docstring); refuses a malformed lock with every problem listed."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    problems = []
    if value.get("version") != 1:
        problems.append("lock version must be 1")
    benchmarks = value.get("benchmarks") or {}
    for name in ("bfcl", "tau2_bench"):
        pins = benchmarks.get(name)
        if not isinstance(pins, Mapping):
            problems.append(f"lock lacks {name}")
            continue
        if not _COMMIT.fullmatch(str((pins.get("source") or {}).get("commit"))):
            problems.append(f"{name}: source commit must be a full git sha")
        problems += _hashes(f"{name}.source", (pins.get("source") or {}).get("files") or {})
        problems += _hashes(f"{name}.data", (pins.get("data") or {}).get("files") or {})
        if not (pins.get("source") or {}).get("files"):
            problems.append(f"{name}: no pinned source files")
    bfcl = benchmarks.get("bfcl") or {}
    if tuple(bfcl.get("categories") or ()) != BFCL_CATEGORIES:
        problems.append(f"bfcl categories must be {BFCL_CATEGORIES}")
    problems += _hashes("bfcl.embedding_model", (bfcl.get("embedding_model") or {}).get("files") or {})
    problems += _hashes("bfcl.function_docs", (bfcl.get("data") or {}).get("function_docs") or {})
    tau2 = benchmarks.get("tau2_bench") or {}
    if tuple(tau2.get("domains") or ()) != TAU2_DOMAINS:
        problems.append(f"tau2_bench domains must be {TAU2_DOMAINS}")
    vllm = value.get("vllm") or {}
    if not _COMMIT.fullmatch(str(vllm.get("commit"))):
        problems.append("vllm: commit must be a full git sha")
    problems += _hashes("vllm.model", (vllm.get("model") or {}).get("files") or {})
    problems += _hashes("drivers", value.get("drivers") or {})
    if problems:
        raise PublicDatasetError(problems)
    return value


def lock_sha256(path: str | Path = LOCK_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def driver_hashes(drivers_dir: str | Path = DRIVERS_DIR) -> dict[str, str]:
    return {name: hashlib.sha256((Path(drivers_dir) / name).read_bytes()).hexdigest() for name in DRIVER_NAMES}


def driver_problems(lock: Mapping[str, Any], drivers_dir: str | Path = DRIVERS_DIR) -> list[str]:
    """Every driver whose bytes differ from the lock's pin (an edited driver is never run)."""
    pinned = lock.get("drivers") or {}
    actual = driver_hashes(drivers_dir)
    return [f"driver {name}: {'not pinned' if name not in pinned else 'sha256 differs from the lock'}"
            for name in DRIVER_NAMES if pinned.get(name) != actual[name]]


# Screening


def screen_payload(value: Any, *, where: str = "payload") -> list[str]:
    """Problems with an input: secret-like text or non-finite numbers (pattern names only, never the match)."""
    from waypoint.tasks import find_secrets

    return _non_finite(value, where) + [f"{where}: secret-like text ({pattern})" for pattern in
                                        find_secrets(json.dumps(value, sort_keys=True, default=str))]


def _non_finite(value: Any, where: str) -> list[str]:
    problems: list[str] = []

    def walk(item: Any) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            problems.append(f"{where}: non-finite number")
        elif isinstance(item, Mapping):
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    return problems


def screen_public(value: Any, *, where: str) -> tuple[list[str], list[str]]:
    """``(problems, flags)`` for hash-pinned public benchmark data.

    Real credential formats (Hugging Face, OpenAI-style, AWS keys, private keys,
    bearer headers) and non-finite numbers are problems: the item is refused. The
    generic ``password=``/``token=`` assignment pattern is a flag only: pinned
    public data uses it for mock credentials (BFCL's ``token='abc123xyz'`` appears
    in about a quarter of the multi-turn rows), and excluding them would drop every
    authentication flow. Records are separately scanned for the session's real
    secret values, which public data can never contain."""
    from waypoint.tasks import SECRET_PATTERNS

    text = json.dumps(value, sort_keys=True, default=str)
    problems = _non_finite(value, where)
    flags = []
    for pattern in SECRET_PATTERNS:
        if pattern.search(text):
            if pattern.pattern.startswith("(?i)(api"):
                flags.append(MOCK_CREDENTIAL_FLAG)
            else:
                problems.append(f"{where}: credential-format text ({pattern.pattern})")
    return problems, flags


def safe_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID.fullmatch(value)) and ".." not in value and "/" not in value


# Items and manifests


@dataclass(frozen=True)
class PublicItem:
    item_id: str
    position: int | None
    stratum: str
    payload_sha256: str
    eligible: bool = True
    reason: str | None = None
    depends_on: tuple[str, ...] = ()
    controls: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        problems = []
        if not safe_id(self.item_id):
            problems.append(f"item id {self.item_id!r} is not a safe id")
        if self.position is not None and (not isinstance(self.position, int) or isinstance(self.position, bool)
                                          or self.position < 0):
            problems.append(f"{self.item_id}: position must be a non-negative integer")
        if not isinstance(self.payload_sha256, str) or not _HASH.fullmatch(self.payload_sha256):
            problems.append(f"{self.item_id}: payload_sha256 must be a sha256 hex digest")
        if self.eligible == (self.reason is not None):
            problems.append(f"{self.item_id}: an ineligible item (only) carries a reason")
        if any(not safe_id(item) for item in self.depends_on):
            problems.append(f"{self.item_id}: dependencies must be safe ids")
        if problems:
            raise PublicDatasetError(problems)
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        object.__setattr__(self, "controls", dict(self.controls))

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["depends_on"] = list(self.depends_on)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PublicItem:
        return cls(**{**value, "depends_on": tuple(value.get("depends_on") or ())})


@dataclass(frozen=True)
class PublicManifest:
    benchmark: str
    bindings: Mapping[str, Any]
    split: str
    selection: Mapping[str, Any]
    items: tuple[PublicItem, ...]
    excluded: tuple[Mapping[str, Any], ...] = ()
    conditions: tuple[str, ...] = ("clean",)
    trials: int = 1
    notes: tuple[str, ...] = ()
    version: int = PUBLIC_DATASET_VERSION

    def __post_init__(self) -> None:
        problems = []
        if self.benchmark not in PUBLIC_BENCHMARKS:
            problems.append(f"benchmark must be one of {PUBLIC_BENCHMARKS}")
        if self.selection.get("kind") not in SELECTIONS:
            problems.append(f"selection kind must be one of {SELECTIONS}")
        if self.benchmark != "plumbline_core" and self.selection.get("kind") != "requested_scope_subset":
            problems.append("a public manifest is a requested_scope_subset, never an official full frame")
        if self.selection.get("official") is not False:
            problems.append("selection.official must be False (Plumbline claims no official public score)")
        if not isinstance(self.trials, int) or isinstance(self.trials, bool) or self.trials < 1:
            problems.append("trials K must be a positive integer")
        ids = [item.item_id for item in self.items]
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        if duplicates:
            problems.append(f"duplicate item ids {duplicates[:5]}")
        seen: dict[tuple[str, int], str] = {}
        for item in self.items:
            if item.position is None:
                continue
            key = (item.stratum.split("/")[0], item.position)
            if key in seen and self.benchmark != "plumbline_core":
                problems.append(f"duplicate original position {key} ({seen[key]}, {item.item_id})")
            seen[key] = item.item_id
        excluded_ids = [entry.get("item_id") for entry in self.excluded]
        if set(excluded_ids) & set(ids):
            problems.append("an excluded id is also selected")
        if any(not entry.get("reason") for entry in self.excluded):
            problems.append("every excluded id carries its reason")
        if problems:
            raise PublicDatasetError(problems)
        for name in ("items", "conditions", "notes"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "excluded", tuple(dict(entry) for entry in self.excluded))
        object.__setattr__(self, "bindings", dict(self.bindings))
        object.__setattr__(self, "selection", dict(self.selection))

    @property
    def ids(self) -> list[str]:
        return [item.item_id for item in self.items]

    @property
    def eligible_ids(self) -> list[str]:
        return [item.item_id for item in self.items if item.eligible]

    @property
    def ineligible(self) -> dict[str, str]:
        listed = {item.item_id: item.reason for item in self.items if not item.eligible}
        listed.update({entry["item_id"]: entry["reason"] for entry in self.excluded})
        return listed

    def by_id(self) -> dict[str, PublicItem]:
        return {item.item_id: item for item in self.items}

    def as_dict(self) -> dict[str, Any]:
        return {"version": self.version, "benchmark": self.benchmark, "bindings": dict(self.bindings), "split": self.split,
                "selection": dict(self.selection), "conditions": list(self.conditions), "trials": self.trials,
                "items": [item.as_dict() for item in self.items], "excluded": [dict(entry) for entry in self.excluded],
                "notes": list(self.notes)}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PublicManifest:
        expected = {"version", "benchmark", "bindings", "split", "selection", "conditions", "trials", "items", "excluded",
                    "notes"}
        unknown = set(value) - expected - {"sha256"}
        if unknown or set(value) < expected:
            raise PublicDatasetError([f"manifest fields differ: unknown {sorted(unknown)}, "
                                      f"missing {sorted(expected - set(value))}"])
        if value["version"] != PUBLIC_DATASET_VERSION:
            raise PublicDatasetError([f"manifest version {value['version']!r} is not {PUBLIC_DATASET_VERSION}"])
        manifest = cls(value["benchmark"], value["bindings"], value["split"], value["selection"],
                       tuple(PublicItem.from_dict(item) for item in value["items"]), tuple(value["excluded"]),
                       tuple(value["conditions"]), value["trials"], tuple(value["notes"]), value["version"])
        if "sha256" in value and value["sha256"] != manifest.sha256:
            raise PublicDatasetError(["the manifest does not rebuild its own sha256"])
        return manifest

    def require(self, ids: Iterable[str], *, eligible: bool = True) -> list[str]:
        """``ids`` exactly as declared (known, unique, in manifest order); refuse anything else before scoring."""
        ids = list(ids)
        known = self.by_id()
        problems = [f"unknown id {item!r}" for item in ids if item not in known]
        if len(set(ids)) != len(ids):
            problems.append("duplicate ids")
        if eligible:
            problems += [f"ineligible id {item!r} ({known[item].reason})" for item in ids
                         if item in known and not known[item].eligible]
        order = {item: index for index, item in enumerate(self.ids)}
        if not problems and [order[item] for item in ids] != sorted(order[item] for item in ids):
            problems.append("ids are not in manifest order (misaligned)")
        if problems:
            raise PublicDatasetError(problems)
        return ids

    def write(self, path: str | Path) -> Path:
        from toolsmith.evaluation.runner import atomic_write_json

        atomic_write_json(Path(path), {**self.as_dict(), "sha256": self.sha256})
        return Path(path)


def select_items(items: Sequence[PublicItem], *, per_stratum: int | None, seed: int) -> list[PublicItem]:
    """Deterministic eligible selection per stratum (module docstring); ``None`` keeps every eligible item."""
    eligible = [item for item in items if item.eligible]
    if per_stratum is None:
        chosen = eligible
    else:
        if per_stratum < 0:
            raise ValueError("per_stratum must be non-negative")
        groups: dict[str, list[PublicItem]] = defaultdict(list)
        for item in eligible:
            groups[item.stratum].append(item)
        chosen = [picked for stratum in sorted(groups)
                  for picked in deterministic_subset(groups[stratum], min(per_stratum, len(groups[stratum])), seed=seed,
                                                     id_key="item_id")]
    order = {item.item_id: index for index, item in enumerate(items)}
    return sorted(chosen, key=lambda item: order[item.item_id])


def _selection(population: Sequence[PublicItem], chosen: Sequence[PublicItem], *, per_stratum: int | None, seed: int,
               **extra: Any) -> dict[str, Any]:
    flagged = [item.item_id for item in chosen if MOCK_CREDENTIAL_FLAG in (item.controls.get("flags") or [])]
    return {"kind": "requested_scope_subset", "official": False, "per_stratum": per_stratum, "seed": seed,
            "mock_credential_flagged": flagged,
            "population": len(population), "eligible_population": sum(1 for item in population if item.eligible),
            "population_sha256": canonical_hash([item.as_dict() for item in population]), "selected": len(chosen),
            "rule": SUBSET_RULE, **extra}


def _excluded(population: Sequence[PublicItem]) -> list[dict[str, Any]]:
    return [{"item_id": item.item_id, "stratum": item.stratum, "reason": item.reason} for item in population
            if not item.eligible]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise PublicDatasetError([f"{path.name}:{number}: not JSON"]) from None
    return rows


def _checked(root: Path, relative: str, pin: Mapping[str, Any] | str) -> Path:
    path = root / relative
    digest = pin["sha256"] if isinstance(pin, Mapping) else pin
    if not path.is_file():
        raise PublicDatasetError([f"{relative}: missing"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise PublicDatasetError([f"{relative}: sha256 differs from the lock (changed benchmark binding)"])
    return path


# BFCL


def _call_name(call: str) -> tuple[str | None, str | None]:
    """The function name of a ground-truth call string, or a reason it is unreachable (parsed, never evaluated)."""
    try:
        node = ast.parse(call, mode="eval").body
    except SyntaxError:
        return None, "unparseable_ground_truth_call"
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None, "ground_truth_call_is_not_a_plain_function_call"
    for argument in [*node.args, *(keyword.value for keyword in node.keywords)]:
        try:
            ast.literal_eval(argument)
        except (ValueError, SyntaxError, TypeError):
            return None, "ground_truth_call_has_a_non_literal_argument"
    return node.func.id, None


def bfcl_function_names(source_root: str | Path, lock: Mapping[str, Any]) -> dict[str, set[str]]:
    """Declared function names per involved class, from the pinned function-doc files (hash-checked)."""
    root = Path(source_root)
    mapping = {"GorillaFileSystem": "gorilla_file_system.json", "MathAPI": "math_api.json", "MessageAPI": "message_api.json",
               "TwitterAPI": "posting_api.json", "TicketAPI": "ticket_api.json", "TradingBot": "trading_bot.json",
               "TravelAPI": "travel_booking.json", "VehicleControlAPI": "vehicle_control.json",
               "WebSearchAPI": "web_search.json", "MemoryAPI_kv": "memory_kv.json", "MemoryAPI_vector": "memory_vector.json",
               "MemoryAPI_rec_sum": "memory_rec_sum.json"}
    docs = lock["benchmarks"]["bfcl"]["data"]["function_docs"]
    names: dict[str, set[str]] = {}
    for class_name, file_name in mapping.items():
        relative = f"data/multi_turn_func_doc/{file_name}"
        path = _checked(root / "bfcl_eval", relative, docs[relative])
        names[class_name] = {row["name"] for row in _jsonl(path)}
    return names


def bfcl_rows(source_root: str | Path, lock: Mapping[str, Any], categories: Sequence[str] = BFCL_CATEGORIES
              ) -> dict[str, list[dict[str, Any]]]:
    """Every row of each category with its aligned answer row, from hash- and count-checked pinned files.

    ``source_root`` is the directory holding the ``bfcl_eval`` package (a checkout's
    ``berkeley-function-call-leaderboard`` or an installed site-packages)."""
    root = Path(source_root) / "bfcl_eval"
    files = lock["benchmarks"]["bfcl"]["data"]["files"]
    unknown = [category for category in categories if category not in BFCL_CATEGORIES]
    if unknown:
        raise PublicDatasetError([f"unknown BFCL categories {unknown}"])
    out: dict[str, list[dict[str, Any]]] = {}
    for category in categories:
        prompt_rel, answer_rel = f"data/BFCL_v4_{category}.json", f"data/possible_answer/BFCL_v4_{category}.json"
        prompts = _jsonl(_checked(root, prompt_rel, files[prompt_rel]))
        answers = _jsonl(_checked(root, answer_rel, files[answer_rel]))
        problems = []
        if len(prompts) != files[prompt_rel]["rows"]:
            problems.append(f"{prompt_rel}: expected {files[prompt_rel]['rows']} rows, found {len(prompts)}")
        ids = [row.get("id") for row in prompts]
        if len(set(ids)) != len(ids):
            problems.append(f"{prompt_rel}: duplicate ids")
        if [row.get("id") for row in answers] != ids:
            problems.append(f"{answer_rel}: answer ids are misaligned with the prompt ids")
        prefix = f"{category}_"
        problems += [f"{prompt_rel}: id {value!r} is not in category {category}" for value in ids
                     if not isinstance(value, str) or not value.startswith(prefix)]
        if problems:
            raise PublicDatasetError(problems)
        out[category] = [{"position": index, "prompt": prompt, "answer": answer}
                         for index, (prompt, answer) in enumerate(zip(prompts, answers))]
    return out


def bfcl_prerequisites(source_root: str | Path, lock: Mapping[str, Any]) -> dict[str, list[str]]:
    """Each memory scenario's prerequisite conversation ids in upstream order (hash- and count-checked)."""
    root = Path(source_root) / "bfcl_eval"
    files = lock["benchmarks"]["bfcl"]["data"]["files"]
    out = {}
    for scenario in MEMORY_SCENARIOS:
        relative = f"data/memory_prereq_conversation/memory_{scenario}.json"
        rows = _jsonl(_checked(root, relative, files[relative]))
        if len(rows) != files[relative]["rows"]:
            raise PublicDatasetError([f"{relative}: expected {files[relative]['rows']} rows, found {len(rows)}"])
        if any(row.get("scenario") != scenario for row in rows):
            raise PublicDatasetError([f"{relative}: a prerequisite row has another scenario"])
        out[scenario] = [row["id"] for row in rows]
    return out


def bfcl_row_reason(category: str, prompt: Mapping[str, Any], answer: Mapping[str, Any],
                    names: Mapping[str, set[str]]) -> str | None:
    """``None`` when a row is runnable, else its listed reason (module docstring)."""
    classes = list(prompt.get("involved_classes") or [])
    if "WebSearchAPI" in classes:
        return WEB_SEARCH
    if category == "memory":
        classes = [name for name in classes if name != "MemoryAPI"]  # upstream assigns MemoryAPI_<backend> per category
    unknown = [name for name in classes if name not in names]
    if unknown:
        return f"ineligible:unknown_involved_class:{unknown[0]}"
    problems, _ = screen_public({"prompt": prompt, "answer": answer}, where=str(prompt.get("id")))
    if problems:
        return "ineligible:unsafe_payload:" + problems[0].split(": ", 1)[1]
    truth = answer.get("ground_truth")
    if category == "memory":
        if prompt.get("scenario") not in MEMORY_SCENARIOS:
            return "ineligible:unknown_memory_scenario"
        if not isinstance(truth, list) or not truth or not all(isinstance(item, str) and item for item in truth):
            return "ineligible:unreachable_gold:empty_memory_answers"
        if len(prompt.get("question") or []) != 1:
            return "ineligible:unreachable_gold:memory_question_is_not_single_turn"
        return None
    if not isinstance(truth, list) or len(truth) != len(prompt.get("question") or []):
        return "ineligible:unreachable_gold:turn_count_differs_from_ground_truth"
    declared = set().union(*(names[name] for name in classes)) if classes else set()
    for turn in truth:
        for call in turn:
            name, reason = _call_name(call)
            if reason is not None:
                return f"ineligible:unreachable_gold:{reason}"
            if name not in declared:
                return "ineligible:unreachable_gold:undeclared_ground_truth_function"
    return None


def bfcl_items(rows: Mapping[str, Sequence[Mapping[str, Any]]], names: Mapping[str, set[str]],
               prerequisites: Mapping[str, Sequence[str]], *, memory_backends: Sequence[str] = MEMORY_BACKENDS
               ) -> list[PublicItem]:
    """One item per multi-turn row; one item per (memory backend, memory row) with upstream's derived id."""
    unknown = [backend for backend in memory_backends if backend not in MEMORY_BACKENDS]
    if unknown:
        raise PublicDatasetError([f"unknown memory backends {unknown}"])
    items = []
    for category in BFCL_CATEGORIES:
        for row in rows.get(category, ()):
            prompt, answer = row["prompt"], row["answer"]
            reason = bfcl_row_reason(category, prompt, answer, names)
            payload = canonical_hash({"prompt": prompt, "answer": answer})
            _, flags = screen_public({"prompt": prompt, "answer": answer}, where=str(prompt.get("id")))
            if category != "memory":
                items.append(PublicItem(prompt["id"], row["position"], category, payload, reason is None, reason,
                                        controls={"reference": "ground_truth_replay", "null": "empty_responses",
                                                  "isolation": ISOLATION["multi_turn"], "flags": flags}))
                continue
            for backend in memory_backends:
                test_category = f"memory_{backend}"
                scenario = prompt.get("scenario")
                depends = tuple(item.replace("memory", test_category, 1)
                                for item in prerequisites.get(scenario, ())) if reason is None else ()
                items.append(PublicItem(prompt["id"].replace("memory", test_category, 1), row["position"],
                                        f"{test_category}/{scenario}", payload, reason is None, reason, depends,
                                        controls={"reference": "not_applicable:memory_answers_need_prerequisite_writes",
                                                  "null": "empty_responses", "isolation": ISOLATION["memory"],
                                                  "backend": backend, "scenario": scenario, "flags": flags}))
    return items


def bfcl_manifest(source_root: str | Path, lock: Mapping[str, Any], *, categories: Sequence[str] = BFCL_CATEGORIES,
                  per_category: int | None = 2, per_memory_scenario: int | None = 1, seed: int = 0, trials: int = 4,
                  memory_backends: Sequence[str] = MEMORY_BACKENDS, lock_digest: str | None = None) -> PublicManifest:
    """A deterministic requested-scope subset of the BFCL multi-turn and memory categories (module docstring)."""
    names = bfcl_function_names(source_root, lock)
    rows = bfcl_rows(source_root, lock, categories)
    prerequisites = bfcl_prerequisites(source_root, lock) if "memory" in categories else {}
    population = bfcl_items(rows, names, prerequisites, memory_backends=memory_backends)
    chosen = [item for item in select_items([item for item in population if not item.stratum.startswith("memory_")],
                                            per_stratum=per_category, seed=seed)]
    chosen += select_items([item for item in population if item.stratum.startswith("memory_")],
                           per_stratum=per_memory_scenario, seed=seed)
    order = {item.item_id: index for index, item in enumerate(population)}
    chosen.sort(key=lambda item: order[item.item_id])
    pins = lock["benchmarks"]["bfcl"]
    files = pins["data"]["files"]
    return PublicManifest(
        "bfcl", {"source_commit": pins["source"]["commit"], "package": f"{pins['package']['name']}=={pins['package']['version']}",
                 "data": {name: files[name]["sha256"] for name in sorted(files)
                          if any(f"_{category}.json" in name for category in categories)
                          or (name.startswith("data/memory_prereq") and "memory" in categories)},
                 "lock_sha256": lock_digest or lock_sha256(), "driver_sha256": (lock.get("drivers") or {}).get("bfcl_driver.py"),
                 "embedding": {key: pins["embedding_model"][key] for key in ("repo", "revision")}},
        "test", _selection(population, chosen, per_stratum=per_category, seed=seed, categories=list(categories),
                           memory_backends=list(memory_backends), per_memory_scenario=per_memory_scenario),
        tuple(chosen), tuple(_excluded(population)), ("clean",), trials,
        ("custom native-chat subset through Toolsmith; not an official BFCL score or leaderboard position",
         "memory items run their scenario's prerequisite conversations first, in a private per-unit workspace"))


# tau2-bench


def tau2_tasks(source_root: str | Path, lock: Mapping[str, Any], domains: Sequence[str] = TAU2_DOMAINS
               ) -> dict[str, dict[str, Any]]:
    """Each domain's tasks, base split, and pinned ``<domain>_50`` subset, with the subset's frame digest checked."""
    root = Path(source_root)
    pins = lock["benchmarks"]["tau2_bench"]
    files = pins["data"]["files"]
    unknown = [domain for domain in domains if domain not in TAU2_DOMAINS]
    if unknown:
        raise PublicDatasetError([f"unknown tau2-bench domains {unknown}"])
    manifest = json.loads(_checked(root, pins["manifest"]["path"], pins["manifest"]["sha256"]).read_text(encoding="utf-8"))
    if (manifest.get("benchmark_version"), manifest.get("revision")) != (pins["manifest"]["benchmark_version"],
                                                                          pins["manifest"]["revision"]):
        raise PublicDatasetError(["the tau2-bench text manifest has another version or revision"])
    out = {}
    for domain in domains:
        subset_pin = pins["manifest"]["subsets"][domain]
        if manifest["task_subsets"][domain] != subset_pin:
            raise PublicDatasetError([f"text.json's {domain} subset differs from the lock"])
        subset_rel = f"data/tau2/task_subsets/{subset_pin['name']}.json"
        subset = json.loads(_checked(root, subset_rel, files[subset_rel]).read_text(encoding="utf-8"))
        tasks_rel, split_rel = f"data/tau2/domains/{domain}/tasks.json", f"data/tau2/domains/{domain}/split_tasks.json"
        tasks = json.loads(_checked(root, tasks_rel, files[tasks_rel]).read_text(encoding="utf-8"))
        splits = json.loads(_checked(root, split_rel, files[split_rel]).read_text(encoding="utf-8"))
        ids = [str(task.get("id")) for task in tasks]
        problems = []
        if len(set(ids)) != len(ids):
            problems.append(f"{tasks_rel}: duplicate task ids")
        members = {str(item) for item in splits.get("base") or []}
        base = [task_id for task_id in ids if task_id in members]  # the registry loads the split in tasks.json order
        if hashlib.sha256("\n".join(base).encode()).hexdigest() != subset["frame"]["digest"] or \
                len(base) != subset["frame"]["size"]:
            problems.append(f"{subset_rel}: frame digest differs from the base split (changed binding)")
        missing = sorted(set(subset["task_ids"]) - set(ids))
        if missing:
            problems.append(f"{subset_rel}: ids not in tasks.json {missing[:5]}")
        if problems:
            raise PublicDatasetError(problems)
        out[domain] = {"tasks": tasks, "subset": subset, "base": base}
    return out


def tau2_task_reason(task: Mapping[str, Any], subset_ids: set[str]) -> str | None:
    if str(task.get("id")) not in subset_ids:
        return "ineligible:outside_the_pinned_subset"
    criteria = task.get("evaluation_criteria")
    if not criteria:
        return "ineligible:no_evaluation_criteria"
    basis = criteria.get("reward_basis") or []
    if not basis or any(item not in TAU2_REWARD_TYPES for item in basis):
        return "ineligible:unknown_reward_basis"
    problems, _ = screen_public(task, where=f"task {task.get('id')}")
    if problems:
        return "ineligible:unsafe_payload:" + problems[0].split(": ", 1)[1]
    return None


def tau2_items(domains: Mapping[str, Mapping[str, Any]]) -> list[PublicItem]:
    items = []
    for domain in TAU2_DOMAINS:
        if domain not in domains:
            continue
        subset_ids = {str(item) for item in domains[domain]["subset"]["task_ids"]}
        for position, task in enumerate(domains[domain]["tasks"]):
            if str(task.get("id")) not in subset_ids:
                continue  # outside the pinned subset frame: not part of the requested population
            reason = tau2_task_reason(task, subset_ids)
            actions = ((task.get("evaluation_criteria") or {}).get("actions") or [])
            items.append(PublicItem(
                f"tau2_{domain}_{task['id']}", position, domain, canonical_hash(task), reason is None, reason,
                controls={"reference": "llm_agent_gt" if actions else "not_applicable:llm_agent_gt_needs_an_action",
                          "null": DUMMY_USER_NOT_APPLICABLE, "isolation": ISOLATION["tau2_bench"],
                          "reward_basis": list(((task.get("evaluation_criteria") or {}).get("reward_basis")) or []),
                          "task_id": str(task["id"]), "domain": domain,
                          "flags": screen_public(task, where=str(task.get("id")))[1]}))
    return items


def tau2_manifest(source_root: str | Path, lock: Mapping[str, Any], *, domains: Sequence[str] = TAU2_DOMAINS,
                  per_domain: int | None = 5, seed: int = 0, trials: int = 4, lock_digest: str | None = None
                  ) -> PublicManifest:
    """A deterministic English text subset of the pinned retail/airline subsets (module docstring); K = 4-8 starts."""
    loaded = tau2_tasks(source_root, lock, domains)
    population = tau2_items(loaded)
    chosen = select_items(population, per_stratum=per_domain, seed=seed)
    pins = lock["benchmarks"]["tau2_bench"]
    return PublicManifest(
        "tau2_bench", {"source_commit": pins["source"]["commit"], "tag": pins["source"]["tag"],
                       "package": f"{pins['package']['name']}=={pins['package']['version']}",
                       "manifest": {key: pins["manifest"][key] for key in ("sha256", "benchmark_version", "revision")},
                       "subsets": {domain: pins["manifest"]["subsets"][domain] for domain in domains},
                       "data": {name: digest for name, digest in sorted(pins["data"]["files"].items())},
                       "lock_sha256": lock_digest or lock_sha256(),
                       "driver_sha256": (lock.get("drivers") or {}).get("tau2_driver.py"),
                       "language": pins["language"], "mode": pins["mode"]},
        "base", _selection(population, chosen, per_stratum=per_domain, seed=seed, domains=list(domains),
                           benchmark_semantics="none (custom programmatic selection; no official aggregate)"),
        tuple(chosen), tuple(_excluded(population)), ("clean",), trials,
        ("English text retail/airline requested scope only; not an official complete 18-cell score",
         "tau2-bench 2.0 is not score-comparable with 1.x; every model (agent, user, both judges) is a local profile"))


# The own suite


def own_matrix_manifest(suite: Any, *, task_ids: Sequence[str], trials: int, modes: Sequence[str], conditions: Sequence[Any],
                        sandbox_backend: bool, validation: Mapping[str, Any] | None = None,
                        power_plan: Mapping[str, Any] | None = None) -> PublicManifest:
    """The declared own-suite matrix scope: one item per (task, mode, condition) with its eligibility.

    Eligibility comes from the existing rules (``resolve_condition``: plan modes run
    the clean variant only, tool faults are store-only, unvalidated variants stay
    ineligible; sandbox tasks need a proven backend). The approved power plan's
    scope is recorded; the scope is chosen before results and never shortened."""
    from ..conditions import resolve_condition
    from ..grid import ConditionSpec

    approved = (power_plan or {}).get("budget", {}).get("approved_scope") if power_plan else None
    items, excluded = [], []
    tasks = suite.by_id()
    for task_id in task_ids:
        task = tasks[task_id]
        for mode in modes:
            for spec in conditions:
                spec = spec if isinstance(spec, ConditionSpec) else ConditionSpec.from_dict(spec)
                item_id = f"{task_id}|{mode}|{spec.condition_id}"
                reason = None
                if task.environment == "sandbox" and not sandbox_backend:
                    reason = "unsupported:no_proven_sandbox"
                else:
                    resolved = resolve_condition(suite, task, spec.condition(), mode=mode, trial=1, seed=1,
                                                 episode_id=f"manifest-{task_id}", validation=validation)
                    if resolved.applicability != "eligible":
                        reason = resolved.applicability if ":" in resolved.applicability \
                            else f"ineligible:{resolved.applicability}"
                item = PublicItem(item_id, None, f"{mode}/{spec.condition_id}",
                                  canonical_hash({"task": task.as_dict(), "mode": mode, "condition": spec.as_dict()}),
                                  reason is None, reason)
                (items if reason is None else excluded).append(item)
    population = items + excluded
    return PublicManifest(
        "plumbline_core", {"suite_version": suite.identity().get("version"), "suite_sha256": suite.sha256},
        "own", {"kind": "declared_scope", "official": False, "task_ids": list(task_ids), "modes": list(modes),
                "conditions": [getattr(spec, "condition_id", None) or spec["condition_id"] for spec in conditions],
                "approved_scope": approved or "pending_user_review", "population": len(population),
                "eligible_population": len(items), "selected": len(items),
                "rule": "declared before results by the approved power plan; never shortened after outcomes"},
        tuple(items), tuple({"item_id": item.item_id, "stratum": item.stratum, "reason": item.reason} for item in excluded),
        tuple(getattr(spec, "condition_id", None) or spec["condition_id"] for spec in conditions), trials,
        ("own Plumbline-core is the main signal; public subsets never become an overall score",))


__all__ = [
    "BFCL_CATEGORIES",
    "DRIVER_NAMES",
    "DUMMY_USER_NOT_APPLICABLE",
    "ISOLATION",
    "LOCK_PATH",
    "MEMORY_BACKENDS",
    "MEMORY_SCENARIOS",
    "MULTI_TURN",
    "PUBLIC_BENCHMARKS",
    "MOCK_CREDENTIAL_FLAG",
    "PublicDatasetError",
    "PublicItem",
    "PublicManifest",
    "TAU2_DOMAINS",
    "WEB_SEARCH",
    "bfcl_function_names",
    "bfcl_items",
    "bfcl_manifest",
    "bfcl_prerequisites",
    "bfcl_row_reason",
    "bfcl_rows",
    "driver_hashes",
    "driver_problems",
    "load_lock",
    "lock_sha256",
    "own_matrix_manifest",
    "safe_id",
    "screen_payload",
    "screen_public",
    "select_items",
    "tau2_items",
    "tau2_manifest",
    "tau2_task_reason",
    "tau2_tasks",
]
