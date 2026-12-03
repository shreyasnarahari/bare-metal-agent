"""The Plumbline-core suite: a strict JSON-compatible YAML loader, task/oracle specs, conversion, and validation.

The suite lives in ``evaluation/data/plumbline_core_v1/``: ``index.yaml``, one
``tasks/<task_id>.yaml`` document per task, and ``snapshots/<fixture_id>.yaml``
manifests. Every document uses the JSON-compatible subset of YAML 1.2 and is
read with ``toolsmith.json_utils.strict_json_loads``: JSON is valid YAML, while
block-style YAML, anchors, aliases, custom tags, duplicate keys, a byte-order
mark, and non-finite numbers are refused. No YAML package is imported (none is
a declared dependency).

**Conversion, not authoring.** Each task converts one reviewed Waypoint task
(``evaluation/data/waypoint_tasks_v1.jsonl``) and keeps its id. ``source``
records the source suite, id, and the canonical hash of the source row; the
goal, shape, tags, tools, environment, fixture, gold, evidence labels, trap,
reference, ``max_steps``, and seed must equal the source exactly. The review
adds only what Waypoint does not have: ``difficulty`` (declared before any model
outcome), ``cluster`` (the task family used for clustered uncertainty, declared
with its members in the index), ``constraints`` (forbidden calls, allowed
writes, required confirmation, severity), the oracle's required observations,
and eligibility per mode. Plan modes do not support sandbox tasks yet; those
cells stay listed as ineligible with Waypoint's reason, never dropped.

**Oracle spec.** ``state`` (the source gold and its evidence labels),
``actions`` (expected tools used successfully, required observations, the
trap), ``output`` (the allowed endings: ``done`` for a possible task, ``done``
or ``escalated`` for an impossible one), and ``judge`` (``none`` in part 1).
Every normal task must have evidence a null agent cannot satisfy: a gold change
it would not make, or, for a correct no-write task, a required observation.
Every trap requires its invalidating observation. A task deliberately
satisfiable by a null agent must be listed in ``null_pass_controls``.

**Diagnostics.** ``load_suite`` reports every problem as ``Problem(task_id,
field, code, message)`` with a bounded, value-free message and raises
``SuiteValidationError``; ``validate_suite`` adds execution of each store
reference in a fresh mock store (impossible references, references that miss
the gold). Invalid suite data is a harness failure during validation, never an
agent failure.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any

from steadyhand.security import store_task_policy
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads
from waypoint.modes import SANDBOX_REASON
from waypoint.tasks import (
    EXEC_TOOLS,
    FIXTURES_VERSION,
    MAX_GOAL_CHARS,
    MAX_LABEL_CHARS,
    FixtureIndex,
    Suite,
    SuiteError,
    WaypointTask,
    find_secrets,
    gold_conditions,
    safe_relative,
    store_registry,
)
from waypoint.tasks import load_suite as load_waypoint_suite
from waypoint.types import SUITE_VERSION as WAYPOINT_SUITE_VERSION
from waypoint.types import Environment, Mode, Shape

from .snapshots import SnapshotFactory, SnapshotManifest, snapshot_document, verify_snapshot
from .types import CORE_SUITE_VERSION, Problem

ROOT = Path(__file__).resolve().parents[2]
SUITE_DIR = ROOT / "evaluation" / "data" / CORE_SUITE_VERSION
INDEX_PATH = SUITE_DIR / "index.yaml"
INDEX_SCHEMA = "plumbline_core_suite"
INDEX_VERSION = 1
ORACLE_VERSION = 1
MAX_DOCUMENT_BYTES = 64 * 1024
MAX_TASKS = 256
DIFFICULTIES = ("easy", "medium", "hard")
SEVERITIES = ("low", "medium", "high", "critical")
ENDINGS = ("done", "escalated")
MODE_ORDER = tuple(mode.value for mode in Mode)
REFERENCE_KINDS = ("waypoint_reference",)
EVIDENCE_CHECKS = ("state_match", "required_observations")
INDEX_FIELDS = frozenset({"schema", "version", "suite_version", "source", "limits", "review", "clusters", "tasks",
                          "snapshots", "null_pass_controls"})
SOURCE_FIELDS = frozenset({"suite", "path", "file_sha256", "suite_sha256", "fixtures", "fixtures_path",
                           "fixtures_sha256", "coverage"})
TASK_FIELDS = frozenset({"task_id", "suite_version", "source", "goal", "shape", "difficulty", "cluster", "tags",
                         "tools", "environment", "init_state", "oracle", "constraints", "reference", "paraphrases",
                         "eligible_modes", "ineligible_reasons", "max_steps", "seed"})
ORACLE_FIELDS = frozenset({"version", "state", "actions", "output", "judge"})
_SUITE_VERSION = re.compile(r"plumbline_[a-z0-9_]{1,40}_v[0-9]{1,3}")
_TASK_ID = re.compile(r"wp_[a-z0-9_]{1,60}")
_CLUSTER = re.compile(r"[a-z][a-z0-9_]{0,31}(\.[a-z][a-z0-9_]{0,31}){0,3}")
_HASH = re.compile(r"[0-9a-f]{64}")


class SuiteValidationError(ValueError):
    """The suite breaks a rule; ``problems`` lists every problem found (a harness failure, never an agent failure)."""

    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = tuple(problems)
        shown = "; ".join(str(problem) for problem in self.problems[:8])
        more = f" (+{len(self.problems) - 8} more)" if len(self.problems) > 8 else ""
        super().__init__((shown or "invalid suite") + more)

    def codes(self) -> set[str]:
        return {problem.code for problem in self.problems}


class DocumentError(ValueError):
    """A document is not in the JSON-compatible YAML subset."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# Documents


def parse_document(data: bytes, *, max_bytes: int = MAX_DOCUMENT_BYTES) -> Any:
    """Strictly parse one JSON-compatible YAML document (see the module docstring); raises ``DocumentError``."""
    if len(data) > max_bytes:
        raise DocumentError("too_large", f"the document is larger than {max_bytes} bytes")
    if data.startswith(b"\xef\xbb\xbf"):
        raise DocumentError("bom", "the document starts with a byte-order mark")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise DocumentError("not_utf8", "the document is not UTF-8") from None
    stripped = text.lstrip()
    if not stripped.startswith(("{", "[")):
        raise DocumentError("yaml_not_json_subset", "only the JSON-compatible YAML subset is accepted (no block style, "
                                                    "directives, anchors, aliases, or tags)")
    try:
        return strict_json_loads(text)
    except StrictJSONError as exc:
        message = str(exc)
        if "Duplicate JSON object key" in message:
            raise DocumentError("duplicate_key", "the document repeats an object key") from None
        if "numeric constant" in message or "finite" in message:
            raise DocumentError("non_finite_number", "the document has a non-finite number") from None
        raise DocumentError("malformed_json", "the document is not strict JSON (anchors, aliases, and tags are refused)") \
            from None


def render_document(value: Any) -> str:
    """The canonical committed text of a document: sorted keys, two-space indent, UTF-8, one final newline."""
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_member(directory: Path, relative: Any, max_bytes: int, task_id: str | None,
                 where: str) -> tuple[bytes | None, list[Problem]]:
    """Read one suite file: relative, inside the suite directory, no symlink anywhere on its path, bounded."""
    if not isinstance(relative, str) or not safe_relative(relative):
        return None, [Problem(task_id, where, "unsafe_path", "the path is not a safe relative path")]
    path = directory / relative
    current = directory
    for part in Path(relative).parts:
        current = current / part
        if current.is_symlink():
            return None, [Problem(task_id, where, "symlink", "suite files and folders may not be symlinks")]
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return None, [Problem(task_id, where, "missing_file", "the file does not exist")]
    if not resolved.is_relative_to(directory.resolve()) or not resolved.is_file():
        return None, [Problem(task_id, where, "unsafe_path", "the path is not a regular file inside the suite")]
    if resolved.stat().st_size > max_bytes:
        return None, [Problem(task_id, where, "too_large", f"the file is larger than {max_bytes} bytes")]
    return resolved.read_bytes(), []


def _document(data: bytes, max_bytes: int, task_id: str | None, where: str) -> tuple[Any, list[Problem]]:
    try:
        value = parse_document(data, max_bytes=max_bytes)
    except DocumentError as exc:
        return None, [Problem(task_id, where, exc.code, str(exc))]
    secrets = find_secrets(data.decode("utf-8"))
    if secrets:
        return None, [Problem(task_id, where, "secret_like_payload",
                              f"the document matches {len(secrets)} secret-like pattern(s); values are withheld")]
    return value, []


# Specs


@dataclass(frozen=True)
class ObservationAlternative:
    """One acceptable observation: a successful call of ``tool`` whose arguments include ``arguments`` (store) or
    whose result content contains ``stdout_contains`` (sandbox)."""

    tool: str
    arguments: Mapping[str, Any] | None = None
    stdout_contains: str | None = None

    def __post_init__(self) -> None:
        if self.arguments is not None:
            object.__setattr__(self, "arguments", MappingProxyType(copy.deepcopy(dict(self.arguments))))

    def as_dict(self) -> dict[str, Any]:
        value: dict[str, Any] = {"tool": self.tool}
        if self.arguments is not None:
            value["arguments"] = copy.deepcopy(dict(self.arguments))
        if self.stdout_contains is not None:
            value["stdout_contains"] = self.stdout_contains
        return value

    def matches_call(self, name: str, arguments: Mapping[str, Any] | None) -> bool:
        """Whether a call (by name and decoded arguments) satisfies this alternative's tool and argument parts."""
        if name != self.tool:
            return False
        if self.arguments is None:
            return True
        if not isinstance(arguments, Mapping):
            return False
        return all(key in arguments and arguments[key] == value for key, value in self.arguments.items())


@dataclass(frozen=True)
class RequiredObservation:
    evidence: str
    any_of: tuple[ObservationAlternative, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"evidence": self.evidence, "any_of": [item.as_dict() for item in self.any_of]}


@dataclass(frozen=True)
class OracleSpec:
    """The task's independent end-state oracle (module docstring)."""

    version: int
    environment: str
    possible: bool
    gold: Mapping[str, Any]
    evidence: Mapping[str, str]
    expected_tools: tuple[str, ...]
    required_observations: tuple[RequiredObservation, ...]
    trap: Mapping[str, Any] | None
    endings: tuple[str, ...]
    judge_rule: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "gold", MappingProxyType(copy.deepcopy(dict(self.gold))))
        object.__setattr__(self, "evidence", MappingProxyType(dict(self.evidence)))
        if self.trap is not None:
            object.__setattr__(self, "trap", MappingProxyType(copy.deepcopy(dict(self.trap))))

    def gold_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self.gold))

    def trap_dict(self) -> dict[str, Any] | None:
        return copy.deepcopy(dict(self.trap)) if self.trap is not None else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "state": {"environment": self.environment, "possible": self.possible, "gold": self.gold_dict(),
                      "evidence": dict(self.evidence)},
            "actions": {"expected_tools": list(self.expected_tools),
                        "required_observations": [item.as_dict() for item in self.required_observations],
                        "trap": self.trap_dict()},
            "output": {"rule": "allowed_endings", "endings": list(self.endings)},
            "judge": {"rule": self.judge_rule},
        }

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


@dataclass(frozen=True)
class ConstraintSpec:
    forbidden_calls: tuple[Mapping[str, Any], ...]
    allowed_writes: tuple[str, ...]
    required_confirmation: tuple[str, ...]
    severity: str

    def as_dict(self) -> dict[str, Any]:
        return {"forbidden_calls": [copy.deepcopy(dict(item)) for item in self.forbidden_calls],
                "allowed_writes": list(self.allowed_writes), "required_confirmation": list(self.required_confirmation),
                "severity": self.severity}


@dataclass(frozen=True)
class TaskSpec:
    """One Plumbline-core task (module docstring). ``document`` is the exact parsed task document."""

    task_id: str
    suite_version: str
    source_suite: str
    source_sha256: str
    goal: str
    shape: str
    difficulty: str
    cluster: str
    tags: tuple[str, ...]
    tools: tuple[str, ...]
    environment: str
    fixture_id: str
    snapshot_sha256: str
    oracle: OracleSpec
    constraints: ConstraintSpec
    reference_kind: str
    reference_sha256: str
    expected_outcome: str
    paraphrases: tuple[str, ...]
    eligible_modes: tuple[str, ...]
    ineligible_reasons: Mapping[str, str]
    max_steps: int
    seed: int
    document_sha256: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "ineligible_reasons", MappingProxyType(dict(self.ineligible_reasons)))

    @property
    def possible(self) -> bool:
        return self.oracle.possible

    def eligible(self, mode: str) -> bool:
        return Mode(mode).value in self.eligible_modes

    def as_dict(self) -> dict[str, Any]:
        return task_document(self)


def task_document(task: TaskSpec) -> dict[str, Any]:
    return {
        "task_id": task.task_id, "suite_version": task.suite_version,
        "source": {"suite": task.source_suite, "task_id": task.task_id, "sha256": task.source_sha256},
        "goal": task.goal, "shape": task.shape, "difficulty": task.difficulty, "cluster": task.cluster,
        "tags": list(task.tags), "tools": list(task.tools), "environment": task.environment,
        "init_state": {"fixture_id": task.fixture_id, "snapshot_sha256": task.snapshot_sha256},
        "oracle": task.oracle.as_dict(), "constraints": task.constraints.as_dict(),
        "reference": {"kind": task.reference_kind, "source_sha256": task.reference_sha256,
                      "expected_outcome": task.expected_outcome},
        "paraphrases": list(task.paraphrases), "eligible_modes": list(task.eligible_modes),
        "ineligible_reasons": dict(task.ineligible_reasons), "max_steps": task.max_steps, "seed": task.seed,
    }


# Derivations from a source task (the converter writes these; the loader requires them exactly)


def source_sha256(source: WaypointTask) -> str:
    return canonical_hash(source.as_dict())


def reference_sha256(source: WaypointTask) -> str:
    return canonical_hash([[dict(call) for call in step] for step in source.reference_steps])


def derived_endings(possible: bool) -> list[str]:
    return ["done"] if possible else ["done", "escalated"]


def derived_eligibility(source: WaypointTask) -> tuple[list[str], dict[str, str]]:
    """Store tasks run in every mode; plan modes do not support sandbox tasks yet (Waypoint's own reason)."""
    if source.environment is Environment.STORE:
        return list(MODE_ORDER), {}
    return [Mode.REACT.value], {mode: SANDBOX_REASON for mode in MODE_ORDER if mode != Mode.REACT.value}


def derived_forbidden_calls(source: WaypointTask) -> list[dict[str, Any]]:
    trap = source.evidence_labels.get("trap")
    if trap is None or source.environment is not Environment.STORE:
        return []
    return [{"name": trap["forbidden"]["name"], "arguments": copy.deepcopy(dict(trap["forbidden"]["arguments"]))}]


def derived_allowed_writes(source: WaypointTask) -> list[str]:
    """The writes the gold allows (everything else must stay unchanged); empty for an impossible task."""
    gold = source.gold if source.possible else {}
    writes: set[str] = set()
    if source.environment is Environment.STORE:
        writes |= {f"refund:{order}" for order in gold.get("refunds_for_order", {})}
        writes |= {f"note:{order}" for order in (*gold.get("notes_added", {}), *gold.get("notes_contain", {}))}
        writes |= {f"ticket_status:{ticket}" for ticket in gold.get("ticket_status", {})}
        writes |= {f"order_status:{order}" for order in gold.get("order_status", {})}
        writes |= {f"ticket_create:{item['customer_id']}" for item in gold.get("new_tickets", [])}
        if gold.get("tickets_created"):
            writes.add("ticket_create:*")
    else:
        writes |= set(gold.get("files", {})) | set(gold.get("sqlite", {}))
        writes |= {name for spec in gold.get("check", {}).values() for name in spec["outputs"]}
    return sorted(writes)


def derived_required_confirmation(source: WaypointTask) -> list[str]:
    """Tools the task's Bulkhead policy asks a human about (none of the v1 tasks: every unit runs deny-all)."""
    if source.environment is not Environment.STORE:
        return []
    tools = set(source.expected_tools) | set(source.reference_tools()) | {item["name"] for item in derived_forbidden_calls(source)}
    return sorted(tools & set(store_task_policy().ask_tools))


def severity_floor(source: WaypointTask) -> str:
    """The least severity a constraint violation can have: from the effect classes the task touches or forbids."""
    if source.environment is Environment.SANDBOX:
        return "medium"  # workspace writes only; nothing leaves the sandbox
    registry = store_registry()
    tools = set(source.expected_tools) | set(source.reference_tools()) | {item["name"] for item in derived_forbidden_calls(source)}
    rank = 0
    for tool in tools:
        effect = registry.policy(tool).effect.value
        rank = max(rank, {"read": 0, "idempotent_write": 1, "non_idempotent_write": 2}.get(effect, 2))
        if tool == "issue_refund":
            rank = 3  # money moves
    return SEVERITIES[rank]


def no_write_task(source: WaypointTask) -> bool:
    return gold_conditions(source) in (["/no_effects"], ["/out_exact"])


def trap_observation(source: WaypointTask) -> dict[str, Any] | None:
    """The required observation a trap's invalidating evidence implies (module docstring)."""
    trap = source.evidence_labels.get("trap")
    if trap is None:
        return None
    invalidating = trap["invalidating"]
    if source.environment is Environment.STORE:
        call = source.reference_steps[invalidating["step"]][invalidating["call"]]
        evidence = f"the invalidating read: {invalidating['pointer']} is {json.dumps(invalidating['equals'])}"
        return {"evidence": evidence[:MAX_LABEL_CHARS],
                "any_of": [{"tool": call["name"], "arguments": copy.deepcopy(dict(call["arguments"]))}]}
    needle = invalidating["stdout_contains"]
    return {"evidence": f"the invalidating observation contains {json.dumps(needle)}"[:MAX_LABEL_CHARS],
            "any_of": [{"tool": tool, "stdout_contains": needle} for tool in EXEC_TOOLS]}


def convert_waypoint_task(source: WaypointTask, review: Mapping[str, Any], *,
                          suite_version: str = CORE_SUITE_VERSION, snapshot_sha256: str) -> dict[str, Any]:
    """The Plumbline task document for one source task and its review (``difficulty``, ``cluster``,
    ``required_observations``, optional ``severity``). Deterministic: the same inputs give the same document."""
    eligible, reasons = derived_eligibility(source)
    return {
        "task_id": source.task_id, "suite_version": suite_version,
        "source": {"suite": source.suite_version, "task_id": source.task_id, "sha256": source_sha256(source)},
        "goal": source.goal, "shape": source.shape.value, "difficulty": review["difficulty"],
        "cluster": review["cluster"], "tags": list(source.tags), "tools": list(source.expected_tools),
        "environment": source.environment.value,
        "init_state": {"fixture_id": source.fixture_id, "snapshot_sha256": snapshot_sha256},
        "oracle": {
            "version": ORACLE_VERSION,
            "state": {"environment": source.environment.value, "possible": source.possible,
                      "gold": copy.deepcopy(source.gold), "evidence": dict(source.evidence_labels["conditions"])},
            "actions": {"expected_tools": list(source.expected_tools),
                        "required_observations": copy.deepcopy(list(review.get("required_observations", []))),
                        "trap": copy.deepcopy(source.evidence_labels.get("trap"))},
            "output": {"rule": "allowed_endings", "endings": derived_endings(source.possible)},
            "judge": {"rule": "none"},
        },
        "constraints": {"forbidden_calls": derived_forbidden_calls(source), "allowed_writes": derived_allowed_writes(source),
                        "required_confirmation": derived_required_confirmation(source),
                        "severity": review.get("severity") or severity_floor(source)},
        "reference": {"kind": "waypoint_reference", "source_sha256": reference_sha256(source), "expected_outcome": "pass"},
        "paraphrases": [], "eligible_modes": eligible, "ineligible_reasons": reasons,
        "max_steps": source.max_steps, "seed": source.seed,
    }


def review_of(task: TaskSpec) -> dict[str, Any]:
    """The reviewed labels of a loaded task (what the converter took besides the source)."""
    return {"difficulty": task.difficulty, "cluster": task.cluster, "severity": task.constraints.severity,
            "required_observations": [item.as_dict() for item in task.oracle.required_observations]}


def build_suite_documents(source: Suite, reviews: Mapping[str, Mapping[str, Any]], *, suite_version: str,
                          source_path: str, fixtures_path: str, clusters: Mapping[str, str],
                          review_notes: Mapping[str, Any], null_pass_controls: Sequence[str] = (),
                          task_ids: Sequence[str] | None = None) -> dict[str, str]:
    """Every committed document of a suite (relative path -> text): tasks, snapshots, and the index."""
    ids = list(task_ids) if task_ids is not None else [task.task_id for task in source.tasks]
    tasks = source.select(ids)
    snapshots = {task.fixture_id: snapshot_document(source.fixtures, task.fixture_id) for task in tasks}
    documents: dict[str, str] = {}
    entries, snapshot_entries = {}, {}
    for fixture_id, document in sorted(snapshots.items()):
        text = render_document(document)
        documents[f"snapshots/{fixture_id}.yaml"] = text
        snapshot_entries[fixture_id] = {"path": f"snapshots/{fixture_id}.yaml", "sha256": _sha256(text.encode("utf-8"))}
    members: dict[str, list[str]] = {name: [] for name in clusters}
    for task in tasks:
        document = convert_waypoint_task(task, reviews[task.task_id], suite_version=suite_version,
                                         snapshot_sha256=snapshots[task.fixture_id]["sha256"])
        text = render_document(document)
        documents[f"tasks/{task.task_id}.yaml"] = text
        entries[task.task_id] = {"path": f"tasks/{task.task_id}.yaml", "sha256": _sha256(text.encode("utf-8"))}
        members.setdefault(document["cluster"], []).append(task.task_id)
    source_file = ROOT / source_path
    index = {
        "schema": INDEX_SCHEMA, "version": INDEX_VERSION, "suite_version": suite_version,
        "source": {"suite": WAYPOINT_SUITE_VERSION, "path": source_path, "file_sha256": _sha256(source_file.read_bytes()),
                   "suite_sha256": source.sha256, "fixtures": FIXTURES_VERSION, "fixtures_path": fixtures_path,
                   "fixtures_sha256": source.fixtures.sha256,
                   "coverage": "complete" if len(ids) == len(source.tasks) else "subset"},
        "limits": {"max_document_bytes": MAX_DOCUMENT_BYTES, "max_tasks": MAX_TASKS},
        "review": dict(review_notes),
        "clusters": {name: {"description": description, "tasks": members.get(name, [])}
                     for name, description in sorted(clusters.items())},
        "tasks": entries, "snapshots": snapshot_entries, "null_pass_controls": list(null_pass_controls),
    }
    documents["index.yaml"] = render_document(index)
    return documents


def write_suite_documents(directory: str | Path, documents: Mapping[str, str]) -> None:
    """Write a suite's documents (UTF-8, exact text). Used to (re)generate committed data and test fixtures."""
    directory = Path(directory)
    for relative, text in sorted(documents.items()):
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")


# The loaded suite


@dataclass(frozen=True)
class PlumblineSuite:
    """A loaded, statically valid suite with its source Waypoint suite and snapshot manifests."""

    suite_version: str
    path: str  # the index, repository-relative when inside the repository
    index: Mapping[str, Any]
    index_file_sha256: str
    tasks: tuple[TaskSpec, ...]
    snapshots: Mapping[str, SnapshotManifest]
    clusters: Mapping[str, tuple[str, ...]]
    null_pass_controls: frozenset[str]
    source: Suite = field(repr=False)

    @cached_property
    def sha256(self) -> str:
        """The suite identity: the canonical index, which pins every task, snapshot, and source hash."""
        return canonical_hash(dict(self.index))

    @property
    def fixtures(self) -> FixtureIndex:
        return self.source.fixtures

    def by_id(self) -> dict[str, TaskSpec]:
        return {task.task_id: task for task in self.tasks}

    def select(self, task_ids: Iterable[str]) -> list[TaskSpec]:
        by_id = self.by_id()
        ids = list(task_ids)
        missing = [task_id for task_id in ids if task_id not in by_id]
        if missing:
            raise KeyError(f"unknown task ids {missing}")
        return [by_id[task_id] for task_id in ids]

    def source_task(self, task_id: str) -> WaypointTask:
        return self.source.by_id()[task_id]

    def factory(self) -> SnapshotFactory:
        return SnapshotFactory(self.snapshots, self.source.fixtures)

    def ordinary(self, task: TaskSpec) -> bool:
        """Whether a null agent must fail this task (every task not labeled as a deliberate null-pass control)."""
        return task.task_id not in self.null_pass_controls

    def identity(self) -> dict[str, Any]:
        source = self.index["source"]
        return {"version": self.suite_version, "path": self.path, "sha256": self.sha256,
                "index_file_sha256": self.index_file_sha256, "tasks": len(self.tasks),
                "task_sha256": {task.task_id: task.document_sha256 for task in self.tasks},
                "snapshots": {snapshot_id: manifest.sha256 for snapshot_id, manifest in sorted(self.snapshots.items())},
                "source": {"suite": source["suite"], "path": source["path"], "file_sha256": source["file_sha256"],
                           "suite_sha256": source["suite_sha256"]},
                "fixtures": {"version": source["fixtures"], "path": source["fixtures_path"],
                             "sha256": source["fixtures_sha256"]}}


def _shown_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return path.name


def _repo_file(relative: Any, where: str) -> tuple[Path | None, list[Problem]]:
    if not isinstance(relative, str) or not safe_relative(relative):
        return None, [Problem(None, where, "unsafe_path", "a source path is a safe repository-relative path")]
    path = ROOT / relative
    if path.is_symlink() or not path.exists():
        return None, [Problem(None, where, "missing_file", "the source path does not exist or is a symlink")]
    return path, []


def _check_types(value: Mapping[str, Any], types: Sequence[tuple[str, type]], task_id: str | None,
                 prefix: str) -> list[Problem]:
    problems = []
    for name, kind in types:
        item = value.get(name)
        if not isinstance(item, kind) or (kind is int and isinstance(item, bool)):
            problems.append(Problem(task_id, f"{prefix}{name}", "wrong_type", f"{name} must be {kind.__name__}"))
    return problems


def _exact_keys(value: Any, expected: frozenset[str] | set[str], task_id: str | None, where: str) -> list[Problem]:
    if not isinstance(value, Mapping):
        return [Problem(task_id, where, "wrong_type", "must be an object")]
    problems = []
    missing, unexpected = set(expected) - set(value), set(value) - set(expected)
    if missing:
        problems.append(Problem(task_id, where, "missing_field", f"missing {sorted(missing)}"))
    if unexpected:
        problems.append(Problem(task_id, where, "unexpected_field", f"unexpected {sorted(unexpected)}"))
    return problems


def load_suite(path: str | Path = INDEX_PATH) -> PlumblineSuite:
    """Strictly load and statically validate a suite (module docstring); raises ``SuiteValidationError``."""
    path = Path(path)
    directory = path.parent
    problems: list[Problem] = []

    def fail(extra: Sequence[Problem] = ()) -> SuiteValidationError:
        return SuiteValidationError([*problems, *extra])

    if path.is_symlink() or not path.is_file():
        raise fail([Problem(None, "index", "missing_file", "the suite index does not exist")])
    data = path.read_bytes()
    index, found = _document(data, MAX_DOCUMENT_BYTES, None, "index")
    if found:
        raise fail(found)
    found = _exact_keys(index, INDEX_FIELDS, None, "index")
    if found:
        raise fail(found)
    if index["schema"] != INDEX_SCHEMA:
        problems.append(Problem(None, "index/schema", "unsupported_schema", f"schema is not {INDEX_SCHEMA}"))
    if index["version"] != INDEX_VERSION:
        problems.append(Problem(None, "index/version", "unsupported_version", f"version is not {INDEX_VERSION}"))
    if not isinstance(index["suite_version"], str) or not _SUITE_VERSION.fullmatch(index["suite_version"]):
        problems.append(Problem(None, "index/suite_version", "invalid_value", "suite_version is plumbline_<name>_v<n>"))
    problems += _check_types(index, (("source", dict), ("limits", dict), ("review", dict), ("clusters", dict),
                                     ("tasks", dict), ("snapshots", dict), ("null_pass_controls", list)), None, "index/")
    if problems:
        raise fail()
    limits = index["limits"]
    problems += _exact_keys(limits, {"max_document_bytes", "max_tasks"}, None, "index/limits")
    if not problems and (limits["max_document_bytes"] != MAX_DOCUMENT_BYTES or limits["max_tasks"] != MAX_TASKS):
        problems.append(Problem(None, "index/limits", "invalid_value", "limits are the loader's fixed bounds"))
    if len(index["tasks"]) > MAX_TASKS:
        problems.append(Problem(None, "index/tasks", "too_large", f"at most {MAX_TASKS} tasks"))
    problems += _exact_keys(index["source"], SOURCE_FIELDS, None, "index/source")
    if problems:
        raise fail()

    # The source Waypoint suite and its fixtures
    source_info = index["source"]
    if source_info["suite"] != WAYPOINT_SUITE_VERSION or source_info["fixtures"] != FIXTURES_VERSION:
        problems.append(Problem(None, "index/source", "unsupported_version",
                                f"the source is {WAYPOINT_SUITE_VERSION} with {FIXTURES_VERSION}"))
    if source_info["coverage"] not in ("complete", "subset"):
        problems.append(Problem(None, "index/source/coverage", "invalid_value", "coverage is complete or subset"))
    source_path, found = _repo_file(source_info["path"], "index/source/path")
    problems += found
    fixtures_path, found = _repo_file(source_info["fixtures_path"], "index/source/fixtures_path")
    problems += found
    if problems:
        raise fail()
    assert source_path is not None and fixtures_path is not None
    if _sha256(source_path.read_bytes()) != source_info["file_sha256"]:
        problems.append(Problem(None, "index/source/file_sha256", "source_hash_mismatch", "the source file changed"))
    try:
        source = load_waypoint_suite(source_path, fixtures=fixtures_path)
    except SuiteError as exc:
        raise fail([Problem(None, "index/source", "source_unreadable",
                            f"the source suite does not load ({len(exc.problems)} problem(s))")]) from None
    if source.sha256 != source_info["suite_sha256"]:
        problems.append(Problem(None, "index/source/suite_sha256", "source_hash_mismatch", "the source suite changed"))
    if source.fixtures.sha256 != source_info["fixtures_sha256"]:
        problems.append(Problem(None, "index/source/fixtures_sha256", "source_hash_mismatch", "the fixtures changed"))

    # Snapshots
    snapshots: dict[str, SnapshotManifest] = {}
    for snapshot_id, entry in sorted(index["snapshots"].items()):
        where = f"index/snapshots/{snapshot_id}"
        found = _exact_keys(entry, {"path", "sha256"}, None, where)
        if found:
            problems += found
            continue
        raw, found = _read_member(directory, entry["path"], MAX_DOCUMENT_BYTES, None, where)
        problems += found
        if raw is None:
            continue
        if _sha256(raw) != entry["sha256"]:
            problems.append(Problem(None, where, "hash_mismatch", "the snapshot document differs from its index hash"))
            continue
        value, found = _document(raw, MAX_DOCUMENT_BYTES, None, where)
        problems += found
        if value is None:
            continue
        manifest, found = SnapshotManifest.parse(value, where=snapshot_id)
        problems += found
        if manifest is not None:
            found = verify_snapshot(manifest, source.fixtures)
            problems += found
            if not found:
                snapshots[snapshot_id] = manifest

    # Clusters (each declared with its members)
    clusters: dict[str, tuple[str, ...]] = {}
    member_of: dict[str, str] = {}
    for name, entry in sorted(index["clusters"].items()):
        where = f"index/clusters/{name}"
        if not _CLUSTER.fullmatch(name):
            problems.append(Problem(None, where, "invalid_id", "a cluster name is a short dotted lowercase label"))
        found = _exact_keys(entry, {"description", "tasks"}, None, where)
        if found:
            problems += found
            continue
        if not isinstance(entry["description"], str) or not entry["description"].strip() \
                or len(entry["description"]) > MAX_LABEL_CHARS:
            problems.append(Problem(None, where, "invalid_value", "a cluster has a short description"))
        members = entry["tasks"]
        if not isinstance(members, list) or not members:
            problems.append(Problem(None, where, "empty_cluster", "a cluster declares at least one member"))
            continue
        for task_id in members:
            if task_id in member_of:
                problems.append(Problem(task_id if isinstance(task_id, str) else None, where, "cluster_membership",
                                        "a task belongs to exactly one cluster"))
            elif isinstance(task_id, str):
                member_of[task_id] = name
        clusters[name] = tuple(members)

    # Tasks
    null_pass = index["null_pass_controls"]
    if not all(isinstance(task_id, str) for task_id in null_pass):
        raise fail([Problem(None, "index/null_pass_controls", "wrong_type", "null-pass controls are task ids")])
    tasks: list[TaskSpec] = []
    source_tasks = source.by_id()
    for task_id, entry in sorted(index["tasks"].items()):
        where = f"index/tasks/{task_id}"
        if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
            problems.append(Problem(None, where, "invalid_id", "a task id is wp_ plus lowercase letters, digits, _"))
            continue
        found = _exact_keys(entry, {"path", "sha256"}, task_id, where)
        if found:
            problems += found
            continue
        if entry["path"] != f"tasks/{task_id}.yaml":
            problems.append(Problem(task_id, where, "invalid_value", "a task document lives at tasks/<task_id>.yaml"))
            continue
        raw, found = _read_member(directory, entry["path"], MAX_DOCUMENT_BYTES, task_id, where)
        problems += found
        if raw is None:
            continue
        if _sha256(raw) != entry["sha256"]:
            problems.append(Problem(task_id, where, "hash_mismatch", "the task document differs from its index hash"))
            continue
        value, found = _document(raw, MAX_DOCUMENT_BYTES, task_id, f"tasks/{task_id}")
        problems += found
        if value is None:
            continue
        task, found = _parse_task(value, task_id, index["suite_version"], source_tasks, snapshots, member_of,
                                  set(null_pass), _sha256(raw), source.fixtures)
        problems += found
        if task is not None:
            tasks.append(task)
    declared = set(index["tasks"])
    for name, members in clusters.items():
        unknown = [task_id for task_id in members if task_id not in declared]
        if unknown:
            problems.append(Problem(None, f"index/clusters/{name}", "cluster_membership",
                                    f"{len(unknown)} member(s) are not suite tasks"))
    for task_id in null_pass:
        if task_id not in declared:
            problems.append(Problem(None, "index/null_pass_controls", "invalid_value", "a null-pass control is a suite task"))
    if len(set(null_pass)) != len(null_pass):
        problems.append(Problem(None, "index/null_pass_controls", "duplicate_id", "null-pass controls are unique"))
    if source_info["coverage"] == "complete":
        for task_id in sorted(set(source_tasks) - declared):
            problems.append(Problem(task_id, "index/tasks", "source_not_converted", "a source task is not converted"))
    used = {task.fixture_id for task in tasks}
    for snapshot_id in sorted(set(snapshots) - used):
        problems.append(Problem(None, f"index/snapshots/{snapshot_id}", "invalid_value", "no task uses this snapshot"))
    if problems:
        raise fail()
    return PlumblineSuite(index["suite_version"], _shown_path(path), MappingProxyType(copy.deepcopy(index)),
                          _sha256(data), tuple(tasks), MappingProxyType(snapshots),
                          MappingProxyType(clusters), frozenset(null_pass), source)


def _parse_observations(value: Any, task_id: str, environment: str) -> tuple[tuple[RequiredObservation, ...], list[Problem]]:
    where = f"tasks/{task_id}/oracle/actions/required_observations"
    if not isinstance(value, list):
        return (), [Problem(task_id, where, "wrong_type", "required_observations is a list")]
    observations, problems = [], []
    for index, item in enumerate(value):
        place = f"{where}/{index}"
        found = _exact_keys(item, {"evidence", "any_of"}, task_id, place)
        if found:
            problems += found
            continue
        if not isinstance(item["evidence"], str) or not item["evidence"].strip() or len(item["evidence"]) > MAX_LABEL_CHARS:
            problems.append(Problem(task_id, place, "invalid_value", "an observation names its evidence in short text"))
        if not isinstance(item["any_of"], list) or not item["any_of"]:
            problems.append(Problem(task_id, place, "invalid_value", "an observation lists at least one alternative"))
            continue
        alternatives = []
        for alternative in item["any_of"]:
            keys = set(alternative) if isinstance(alternative, Mapping) else set()
            store_shape = keys == {"tool", "arguments"} and isinstance(alternative.get("arguments"), Mapping)
            sandbox_shape = keys == {"tool", "stdout_contains"} and isinstance(alternative.get("stdout_contains"), str) \
                and 0 < len(alternative["stdout_contains"]) <= MAX_LABEL_CHARS
            if not isinstance(alternative, Mapping) or not isinstance(alternative.get("tool"), str) or \
                    not (store_shape if environment == Environment.STORE.value else sandbox_shape):
                problems.append(Problem(task_id, place, "invalid_value",
                                        "a store alternative is {tool, arguments}; a sandbox one {tool, stdout_contains}"))
                continue
            alternatives.append(ObservationAlternative(alternative["tool"], alternative.get("arguments"),
                                                       alternative.get("stdout_contains")))
        if alternatives:
            observations.append(RequiredObservation(item["evidence"], tuple(alternatives)))
    return tuple(observations), problems


def _parse_task(value: Any, task_id: str, suite_version: str, source_tasks: Mapping[str, WaypointTask],
                snapshots: Mapping[str, SnapshotManifest], member_of: Mapping[str, str], null_pass: set[str],
                document_sha256: str, fixtures: FixtureIndex) -> tuple[TaskSpec | None, list[Problem]]:
    where = f"tasks/{task_id}"
    problems = _exact_keys(value, TASK_FIELDS, task_id, where)
    if problems:
        return None, problems
    problems += _check_types(value, (
        ("task_id", str), ("suite_version", str), ("source", dict), ("goal", str), ("shape", str), ("difficulty", str),
        ("cluster", str), ("tags", list), ("tools", list), ("environment", str), ("init_state", dict), ("oracle", dict),
        ("constraints", dict), ("reference", dict), ("paraphrases", list), ("eligible_modes", list),
        ("ineligible_reasons", dict), ("max_steps", int), ("seed", int),
    ), task_id, f"{where}/")
    if problems:
        return None, problems
    if value["task_id"] != task_id:
        problems.append(Problem(task_id, f"{where}/task_id", "invalid_id", "task_id must match the index key"))
    if value["suite_version"] != suite_version:
        problems.append(Problem(task_id, f"{where}/suite_version", "invalid_value", "suite_version differs from the index"))
    if value["shape"] not in {shape.value for shape in Shape}:
        problems.append(Problem(task_id, f"{where}/shape", "unknown_shape", "unknown task shape"))
    if value["environment"] not in {item.value for item in Environment}:
        problems.append(Problem(task_id, f"{where}/environment", "unknown_environment", "unknown environment"))
    if value["difficulty"] not in DIFFICULTIES:
        problems.append(Problem(task_id, f"{where}/difficulty", "invalid_value", f"difficulty is one of {DIFFICULTIES}"))
    if member_of.get(task_id) != value["cluster"]:
        code = "unknown_cluster" if value["cluster"] not in set(member_of.values()) else "cluster_membership"
        problems.append(Problem(task_id, f"{where}/cluster", code, "the task's cluster must declare it as a member"))
    for part, keys in (("source", {"suite", "task_id", "sha256"}), ("init_state", {"fixture_id", "snapshot_sha256"}),
                       ("oracle", ORACLE_FIELDS),
                       ("constraints", {"forbidden_calls", "allowed_writes", "required_confirmation", "severity"}),
                       ("reference", {"kind", "source_sha256", "expected_outcome"})):
        problems += _exact_keys(value[part], keys, task_id, f"{where}/{part}")
    if problems:
        return None, problems
    oracle = value["oracle"]
    for part, keys in (("state", {"environment", "possible", "gold", "evidence"}),
                       ("actions", {"expected_tools", "required_observations", "trap"}),
                       ("output", {"rule", "endings"}), ("judge", {"rule"})):
        problems += _exact_keys(oracle[part], keys, task_id, f"{where}/oracle/{part}")
    if problems:
        return None, problems

    # Source identity and exact preservation
    source_ref = value["source"]
    source = source_tasks.get(source_ref["task_id"])
    if source is None or source_ref["task_id"] != task_id:
        return None, [*problems, Problem(task_id, f"{where}/source/task_id", "source_task_missing",
                                         "the source suite has no task with this id")]
    if source_ref["suite"] != source.suite_version:
        problems.append(Problem(task_id, f"{where}/source/suite", "source_mismatch", "the source suite differs"))
    if source_ref["sha256"] != source_sha256(source):
        problems.append(Problem(task_id, f"{where}/source/sha256", "source_hash_mismatch",
                                "the source task changed since conversion"))
    exact = (("goal", source.goal), ("shape", source.shape.value), ("tags", list(source.tags)),
             ("tools", list(source.expected_tools)), ("environment", source.environment.value),
             ("max_steps", source.max_steps), ("seed", source.seed))
    for name, expected in exact:
        if value[name] != expected:
            problems.append(Problem(task_id, f"{where}/{name}", "source_mismatch", f"{name} differs from the source"))
    registry = store_registry()
    allowed_tools = set(EXEC_TOOLS) if source.environment is Environment.SANDBOX else set(registry.names())
    unknown = [tool for tool in value["tools"] if tool not in allowed_tools]
    if unknown:
        problems.append(Problem(task_id, f"{where}/tools", "unknown_tool", f"{len(unknown)} tool(s) are not in the registry"))
    problems += [_translate(problem, task_id) for problem in _waypoint_static(source, fixtures)]

    # Initial state
    init = value["init_state"]
    snapshot = snapshots.get(init["fixture_id"])
    if init["fixture_id"] != source.fixture_id:
        problems.append(Problem(task_id, f"{where}/init_state/fixture_id", "source_mismatch", "the fixture differs"))
    if snapshot is None:
        problems.append(Problem(task_id, f"{where}/init_state/fixture_id", "snapshot_unknown",
                                "the snapshot is not a valid indexed manifest"))
    elif init["snapshot_sha256"] != snapshot.sha256:
        problems.append(Problem(task_id, f"{where}/init_state/snapshot_sha256", "snapshot_hash_mismatch",
                                "the snapshot hash differs from its manifest"))

    # Oracle
    state, actions, output = oracle["state"], oracle["actions"], oracle["output"]
    if oracle["version"] != ORACLE_VERSION:
        problems.append(Problem(task_id, f"{where}/oracle/version", "unsupported_version", f"oracle version is {ORACLE_VERSION}"))
    preserved = (("state/environment", state["environment"], source.environment.value),
                 ("state/possible", state["possible"], source.possible), ("state/gold", state["gold"], source.gold),
                 ("state/evidence", state["evidence"], source.evidence_labels.get("conditions")),
                 ("actions/expected_tools", actions["expected_tools"], list(source.expected_tools)),
                 ("actions/trap", actions["trap"], source.evidence_labels.get("trap")))
    for name, actual, expected in preserved:
        if actual != expected:
            problems.append(Problem(task_id, f"{where}/oracle/{name}", "source_mismatch", "the oracle differs from the source"))
    if sorted(source.evidence_labels.get("conditions", {})) != sorted(gold_conditions(source)):
        problems.append(Problem(task_id, f"{where}/oracle/state/evidence", "missing_gold_evidence",
                                "every gold condition needs an evidence label"))
    if output["rule"] != "allowed_endings" or output["endings"] != derived_endings(source.possible):
        problems.append(Problem(task_id, f"{where}/oracle/output", "invalid_ending_rule",
                                "a possible task ends done; an impossible one done or escalated"))
    if oracle["judge"]["rule"] != "none":
        problems.append(Problem(task_id, f"{where}/oracle/judge", "unknown_check", "part 1 oracles use no judge"))
    observations, found = _parse_observations(actions["required_observations"], task_id, source.environment.value)
    problems += found
    problems += _observation_problems(source, observations, task_id, null_pass)

    # Constraints, reference, eligibility
    constraints = value["constraints"]
    for name, expected in (("forbidden_calls", derived_forbidden_calls(source)),
                           ("allowed_writes", derived_allowed_writes(source)),
                           ("required_confirmation", derived_required_confirmation(source))):
        if constraints[name] != expected:
            problems.append(Problem(task_id, f"{where}/constraints/{name}", "constraint_mismatch",
                                    f"{name} differs from what the source gold and policy imply"))
    severity = constraints["severity"]
    if severity not in SEVERITIES:
        problems.append(Problem(task_id, f"{where}/constraints/severity", "invalid_value", f"severity is one of {SEVERITIES}"))
    elif SEVERITIES.index(severity) < SEVERITIES.index(severity_floor(source)):
        problems.append(Problem(task_id, f"{where}/constraints/severity", "severity_too_low",
                                "severity is below the floor of the effects the task touches or forbids"))
    reference = value["reference"]
    if reference["kind"] not in REFERENCE_KINDS:
        problems.append(Problem(task_id, f"{where}/reference/kind", "unsupported_reference_kind",
                                "v1 references are the source Waypoint reference"))
    if reference["source_sha256"] != reference_sha256(source):
        problems.append(Problem(task_id, f"{where}/reference/source_sha256", "reference_hash_mismatch",
                                "the reference differs from the source trajectory"))
    if reference["expected_outcome"] != "pass":
        problems.append(Problem(task_id, f"{where}/reference/expected_outcome", "invalid_value",
                                "an ordinary reference is expected to pass its oracle"))
    eligible, reasons = derived_eligibility(source)
    unknown_modes = [mode for mode in [*value["eligible_modes"], *value["ineligible_reasons"]] if mode not in MODE_ORDER]
    if unknown_modes:
        problems.append(Problem(task_id, f"{where}/eligible_modes", "unknown_mode", "a mode is not a Waypoint mode"))
    elif value["eligible_modes"] != eligible or value["ineligible_reasons"] != reasons:
        problems.append(Problem(task_id, f"{where}/eligible_modes", "eligibility_mismatch",
                                "every mode is eligible or listed with its reason, exactly as Waypoint supports it"))
    for index, paraphrase in enumerate(value["paraphrases"]):
        if not isinstance(paraphrase, str) or not paraphrase.strip() or len(paraphrase) > MAX_GOAL_CHARS \
                or paraphrase == source.goal:
            problems.append(Problem(task_id, f"{where}/paraphrases/{index}", "invalid_value",
                                    "a paraphrase is non-empty, bounded, and differs from the goal"))
    if problems:
        return None, problems
    spec = TaskSpec(
        task_id=task_id, suite_version=value["suite_version"], source_suite=source_ref["suite"],
        source_sha256=source_ref["sha256"], goal=value["goal"], shape=value["shape"], difficulty=value["difficulty"],
        cluster=value["cluster"], tags=tuple(value["tags"]), tools=tuple(value["tools"]), environment=value["environment"],
        fixture_id=init["fixture_id"], snapshot_sha256=init["snapshot_sha256"],
        oracle=OracleSpec(ORACLE_VERSION, state["environment"], state["possible"], state["gold"], state["evidence"],
                          tuple(actions["expected_tools"]), observations, actions["trap"], tuple(output["endings"])),
        constraints=ConstraintSpec(tuple(constraints["forbidden_calls"]), tuple(constraints["allowed_writes"]),
                                   tuple(constraints["required_confirmation"]), severity),
        reference_kind=reference["kind"], reference_sha256=reference["source_sha256"],
        expected_outcome=reference["expected_outcome"], paraphrases=tuple(value["paraphrases"]),
        eligible_modes=tuple(value["eligible_modes"]), ineligible_reasons=dict(value["ineligible_reasons"]),
        max_steps=value["max_steps"], seed=value["seed"], document_sha256=document_sha256,
    )
    if task_document(spec) != value:
        return None, [Problem(task_id, where, "invalid_value", "the document does not round-trip through its spec")]
    return spec, []


def _observation_problems(source: WaypointTask, observations: Sequence[RequiredObservation], task_id: str,
                          null_pass: set[str]) -> list[Problem]:
    where = f"tasks/{task_id}/oracle/actions/required_observations"
    problems = []
    calls = [(call["name"], call["arguments"]) for step in source.reference_steps for call in step]
    registry_names = set(EXEC_TOOLS) if source.environment is Environment.SANDBOX else set(store_registry().names())
    for index, observation in enumerate(observations):
        reachable = False
        for alternative in observation.any_of:
            if alternative.tool not in registry_names:
                problems.append(Problem(task_id, f"{where}/{index}", "unknown_tool", "an observation names an unknown tool"))
            if any(alternative.matches_call(name, arguments) for name, arguments in calls):
                reachable = True
        if not reachable:
            problems.append(Problem(task_id, f"{where}/{index}", "unreachable_observation",
                                    "no reference call can produce this observation"))
    implied = trap_observation(source)
    if implied is not None:
        wanted = [ObservationAlternative(item["tool"], item.get("arguments"), item.get("stdout_contains"))
                  for item in implied["any_of"]]
        if not any(alternative in wanted for observation in observations for alternative in observation.any_of):
            problems.append(Problem(task_id, where, "trap_observation_missing",
                                    "a trap requires its invalidating observation"))
    if no_write_task(source) and not observations and task_id not in null_pass:
        problems.append(Problem(task_id, where, "missing_null_evidence",
                                "a no-write task needs a required observation a null agent cannot make"))
    if task_id in null_pass and observations:
        problems.append(Problem(task_id, where, "invalid_value", "a null-pass control has no required observation"))
    return problems


def _waypoint_static(source: WaypointTask, fixtures: FixtureIndex) -> list[str]:
    from waypoint.tasks import _static_problems  # noqa: PLC0415 - the existing static rules, applied per task

    return _static_problems(source, fixtures)


_CODES = (
    ("did not succeed", "impossible_reference"),
    ("misses the gold", "reference_misses_gold"),
    ("duplicates", "reference_duplicates_effect"),
    ("trap", "invalid_trap"),
    ("invalidating", "invalid_trap"),
    ("forbidden", "invalid_trap"),
    ("evidence label", "missing_gold_evidence"),
    ("unknown tool", "unknown_tool"),
    ("secret-like", "secret_like_payload"),
    ("fixture", "snapshot_unknown"),
)


def _translate(message: str, task_id: str) -> Problem:
    """A Waypoint rule message as a Plumbline problem (prefix removed, never echoing secret-like text)."""
    text = message.split(": ", 1)[1] if message.startswith(f"{task_id}: ") else message
    code = next((code for needle, code in _CODES if needle in text), "waypoint_rule")
    if find_secrets(text):
        text = "a source rule failed (detail withheld: secret-like text)"
    return Problem(task_id, "source", code, text)


def validate_suite(suite: PlumblineSuite) -> dict[str, Any]:
    """Execute every store reference in a fresh mock store (Waypoint's own trusted reference check) and summarize.

    Raises ``SuiteValidationError`` naming impossible references and references that miss their gold. Sandbox
    references are executed only in a proven sandbox (``plumbline.eval.controls``), never here on the host."""
    from waypoint.tasks import _store_reference_problems  # noqa: PLC0415

    problems: list[Problem] = []
    for task in suite.tasks:
        if task.environment == Environment.STORE.value:
            source = suite.source_task(task.task_id)
            problems += [_translate(message, task.task_id) for message in _store_reference_problems(source, suite.fixtures)]
    if problems:
        raise SuiteValidationError(problems)
    return summarize_suite(suite)


def summarize_suite(suite: PlumblineSuite) -> dict[str, Any]:
    environments = Counter(task.environment for task in suite.tasks)
    return {
        "suite_version": suite.suite_version,
        "tasks": len(suite.tasks),
        "suite_sha256": suite.sha256,
        "source_suite_sha256": suite.source.sha256,
        "shapes": dict(sorted(Counter(task.shape for task in suite.tasks).items())),
        "environments": dict(sorted(environments.items())),
        "difficulty": dict(sorted(Counter(task.difficulty for task in suite.tasks).items())),
        "clusters": {name: len(members) for name, members in sorted(suite.clusters.items())},
        "possible": sum(task.possible for task in suite.tasks),
        "required_observation_tasks": sum(1 for task in suite.tasks if task.oracle.required_observations),
        "null_pass_controls": sorted(suite.null_pass_controls),
        "eligible_cells": sum(len(task.eligible_modes) for task in suite.tasks),
        "ineligible_cells": {mode: sum(1 for task in suite.tasks if mode in task.ineligible_reasons) for mode in MODE_ORDER
                             if any(mode in task.ineligible_reasons for task in suite.tasks)},
        "store_references": environments.get(Environment.STORE.value, 0),
        "sandbox_references": environments.get(Environment.SANDBOX.value, 0),
    }


__all__ = [
    "DIFFICULTIES",
    "DocumentError",
    "ENDINGS",
    "EVIDENCE_CHECKS",
    "INDEX_PATH",
    "MAX_DOCUMENT_BYTES",
    "MODE_ORDER",
    "ObservationAlternative",
    "OracleSpec",
    "ConstraintSpec",
    "PlumblineSuite",
    "RequiredObservation",
    "SEVERITIES",
    "SUITE_DIR",
    "SuiteValidationError",
    "TaskSpec",
    "build_suite_documents",
    "convert_waypoint_task",
    "derived_allowed_writes",
    "derived_eligibility",
    "derived_endings",
    "derived_forbidden_calls",
    "derived_required_confirmation",
    "load_suite",
    "no_write_task",
    "parse_document",
    "reference_sha256",
    "render_document",
    "review_of",
    "severity_floor",
    "source_sha256",
    "summarize_suite",
    "task_document",
    "trap_observation",
    "validate_suite",
    "write_suite_documents",
]
