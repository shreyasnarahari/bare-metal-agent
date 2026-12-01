"""The shaped own-task suite: a strict loader, the committed fixture index, gold scoring, and validation.

Every row of ``evaluation/data/waypoint_tasks_v1.jsonl`` has exactly these fields::

    task_id, suite_version, shape, goal, environment, fixture_id,
    possible, expected_tools, reference_steps, gold, evidence_labels,
    fault_variants, seed, max_steps, tags

``environment`` is ``store`` (the in-memory mock store, ``store_v1.json``) or
``sandbox`` (a disposable Bulkhead workspace seeded with copies of committed
files). ``fixture_id`` resolves only within ``waypoint_fixtures_v1/index.json``;
fixture paths are relative, regular files inside that directory, and bounded.
SQLite inputs are committed as SQL text and built into a fresh database for each
workspace, so no binary database is committed.

Gold is never final prose:

- **store**: the existing ``store_diff``/``score_diff`` keys, plus
  ``notes_contain`` (a new note on the order contains the text) and
  ``new_tickets`` (the customer/order of each ticket created). Anything not
  listed must stay unchanged.
- **sandbox**: ``files`` (exact bytes of files under ``out/``, ignoring one
  trailing newline), ``sqlite`` (rows a read-only query returns from a database
  under ``out/``), ``check`` (a committed checker program, run in the same
  sandbox after the episode, must exit with the given code), and ``out_exact``
  (``out/`` holds nothing else than the listed files, databases, and checker
  outputs; with nothing listed it is the explicit absence of effects).

``evidence_labels.conditions`` names, for each gold condition, the observation,
file, or row that independently proves it. Trap tasks add ``evidence_labels.trap``:
the reference call whose observation invalidates the obvious plan, and the
forbidden now-stale action (a store call that would really change the store, or
a sandbox output path).

``load_suite`` rejects malformed rows; ``validate_suite`` additionally rejects
duplicate ids, unknown tools or shapes, unreachable gold, invalid labels,
secret-like payloads, non-finite numbers, unsafe paths, oversized fixtures, and
impossible reference trajectories. Store references are executed in a fresh
mock store. Sandbox references are executed only through a proven disposable
sandbox (``waypoint.eval.react.validate_sandbox_references``); without one they
are reported ``untested``, never run on the host.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sqlite3
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from steadyhand.eval.suite import GOLD_KEYS as STEADYHAND_GOLD_KEYS
from steadyhand.eval.suite import RECOVERY_LABELS, FaultVariant, Task, score_diff, store_diff
from steadyhand.executor import SequentialExecutor
from steadyhand.faults import FaultConfigError, FaultMode
from steadyhand.registry import SteadyhandRegistry
from steadyhand.store import Store, load_fixture
from steadyhand.tools import build_registry
from steadyhand.types import ToolCall
from steadyhand.validate import validate_call
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import CLEAN, SUITE_VERSION, Environment, Shape

ROOT = Path(__file__).resolve().parents[2]
SUITE_PATH = ROOT / "evaluation" / "data" / "waypoint_tasks_v1.jsonl"
FIXTURES_DIR = ROOT / "evaluation" / "data" / "waypoint_fixtures_v1"
FIXTURES_VERSION = "waypoint_fixtures_v1"
TASK_FIELDS = frozenset({
    "task_id", "suite_version", "shape", "goal", "environment", "fixture_id", "possible", "expected_tools",
    "reference_steps", "gold", "evidence_labels", "fault_variants", "seed", "max_steps", "tags",
})
STORE_GOLD_KEYS = STEADYHAND_GOLD_KEYS | {"notes_contain", "new_tickets"}
SANDBOX_GOLD_KEYS = frozenset({"files", "sqlite", "check", "out_exact"})
EXEC_TOOLS = ("run_python", "run_shell")
MIN_STEPS, MAX_STEPS = 2, 16
MAX_CALLS_PER_STEP = 4
MAX_GOAL_CHARS = 1200
MAX_LABEL_CHARS = 240
MAX_PROGRAM_CHARS = 8 * 1024
MAX_ROW_BYTES = 32 * 1024
FINAL_ANSWER = "Done."
_TASK_ID = re.compile(r"wp_[a-z0-9_]{1,60}")
_FIXTURE_ID = re.compile(r"[a-z][a-z0-9_]{0,47}")
_VARIANT = re.compile(r"[a-z][a-z0-9_]{0,47}")
_TAG = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_SELECT = re.compile(r"\s*SELECT\s", re.IGNORECASE)
# Secret-like payloads: never in a task, fixture, or record.
SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|password|passwd|secret|token)\s*[=:]\s*\S{6,}"),
    re.compile(r"(?i)authorization\s*:\s*bearer\s+\S+"),
)


class SuiteError(ValueError):
    """The suite or its fixtures break a rule; every problem found is listed."""

    def __init__(self, problems: Sequence[str]) -> None:
        super().__init__("; ".join(problems) if problems else "invalid suite")
        self.problems = tuple(problems)


@lru_cache(maxsize=1)
def store_registry() -> SteadyhandRegistry:
    """The frozen default store registry (shared, read-only)."""
    return build_registry()


@lru_cache(maxsize=1)
def exec_registry() -> SteadyhandRegistry:
    """The frozen registry with the opt-in exec tools (``run_python``/``run_shell``)."""
    return build_registry(exec_tools=True)


def registry_for(environment: Environment | str) -> SteadyhandRegistry:
    return store_registry() if Environment(environment) is Environment.STORE else exec_registry()


def find_secrets(text: str) -> list[str]:
    """The secret-like patterns ``text`` matches (pattern text only, never the match)."""
    return [pattern.pattern for pattern in SECRET_PATTERNS if pattern.search(text)]


def _finite(value: Any, where: str, problems: list[str]) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        problems.append(f"{where}: non-finite number")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _finite(item, f"{where}/{key}", problems)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{where}/{index}", problems)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_relative(path: str, *, prefix: str | None = None) -> bool:
    """A relative POSIX path with no ``..``, empty, or hidden-escape parts (optionally under ``prefix/``)."""
    if not isinstance(path, str) or not path or path.startswith(("/", "\\")) or "\\" in path or "\x00" in path:
        return False
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    return prefix is None or (len(parts) >= 2 and parts[0] == prefix)


# Fixtures


@dataclass(frozen=True)
class Fixture:
    fixture_id: str
    environment: Environment
    source_files: tuple[str, ...]  # paths relative to the fixtures directory
    sha256: str


class FixtureIndex:
    """The committed fixture index: store fixtures, sandbox workspaces, and checker programs."""

    def __init__(self, root: str | Path = FIXTURES_DIR) -> None:
        self.root = Path(root)
        problems: list[str] = []
        try:
            index = strict_json_loads((self.root / "index.json").read_text(encoding="utf-8"))
        except (OSError, StrictJSONError) as exc:
            raise SuiteError([f"fixture index unreadable: {type(exc).__name__}: {exc}"]) from None
        if not isinstance(index, Mapping) or set(index) != {"version", "limits", "fixtures", "checks"}:
            raise SuiteError(["fixture index must have exactly version, limits, fixtures, checks"])
        if index["version"] != FIXTURES_VERSION:
            problems.append(f"fixture index version {index['version']!r} is not {FIXTURES_VERSION}")
        limits = index["limits"]
        if not isinstance(limits, Mapping) or set(limits) != {"max_file_bytes", "max_fixture_bytes"}:
            raise SuiteError(["fixture limits must be exactly max_file_bytes and max_fixture_bytes"])
        self.max_file_bytes = int(limits["max_file_bytes"])
        self.max_fixture_bytes = int(limits["max_fixture_bytes"])
        self._data: dict[str, bytes] = {}  # every fixture file, read once (bounded by the limits above)
        self.fixtures: dict[str, Fixture] = {}
        for fixture_id, spec in sorted(index["fixtures"].items()):
            fixture = self._fixture(fixture_id, spec, problems)
            if fixture is not None:
                self.fixtures[fixture_id] = fixture
        self.checks: dict[str, str] = {}
        for check_id, relative in sorted(index["checks"].items()):
            if not _FIXTURE_ID.fullmatch(check_id) or not safe_relative(relative, prefix="checks"):
                problems.append(f"check {check_id!r}: unsafe id or path")
                continue
            data = self._read(relative, problems)
            if data is not None:
                try:
                    data.decode("utf-8")
                except UnicodeDecodeError:
                    problems.append(f"check {check_id}: not UTF-8")
                self.checks[check_id] = relative
        if problems:
            raise SuiteError(problems)
        self.sha256 = canonical_hash({
            "version": FIXTURES_VERSION,
            "fixtures": {fid: fixture.sha256 for fid, fixture in self.fixtures.items()},
            "checks": {cid: _sha256(self._bytes(path)) for cid, path in self.checks.items()},
        })

    def _bytes(self, relative: str) -> bytes:
        return self._data[relative]

    def _read(self, relative: str, problems: list[str]) -> bytes | None:
        path = self.root / relative
        try:
            resolved = path.resolve(strict=True)
        except OSError:
            problems.append(f"fixture file {relative!r} is missing")
            return None
        if path.is_symlink() or not resolved.is_relative_to(self.root.resolve()) or not resolved.is_file():
            problems.append(f"fixture file {relative!r} is not a regular file inside the fixture directory")
            return None
        size = resolved.stat().st_size
        if size > self.max_file_bytes:
            problems.append(f"fixture file {relative!r} has {size} bytes; the limit is {self.max_file_bytes}")
            return None
        data = resolved.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            problems.append(f"fixture file {relative!r} is not UTF-8 text")
            return None
        if find_secrets(text):
            problems.append(f"fixture file {relative!r} contains a secret-like payload")
            return None
        self._data[relative] = data
        return data

    def _fixture(self, fixture_id: str, spec: Any, problems: list[str]) -> Fixture | None:
        if not _FIXTURE_ID.fullmatch(fixture_id) or not isinstance(spec, Mapping):
            problems.append(f"fixture {fixture_id!r}: bad id or spec")
            return None
        try:
            environment = Environment(spec.get("environment"))
        except ValueError:
            problems.append(f"fixture {fixture_id}: unknown environment {spec.get('environment')!r}")
            return None
        if environment is Environment.STORE:
            if set(spec) != {"environment", "store"} or not safe_relative(spec["store"]):
                problems.append(f"fixture {fixture_id}: a store fixture has exactly environment and a safe store path")
                return None
            files = (spec["store"],)
        else:
            if set(spec) != {"environment", "root"} or not safe_relative(spec["root"]) or "/" in spec["root"]:
                problems.append(f"fixture {fixture_id}: a sandbox fixture has exactly environment and a root folder")
                return None
            folder = self.root / spec["root"]
            if folder.is_symlink() or not folder.is_dir():
                problems.append(f"fixture {fixture_id}: root {spec['root']!r} is not a directory")
                return None
            files = tuple(sorted(str(path.relative_to(self.root).as_posix()) for path in folder.rglob("*")
                                 if not path.is_dir() or path.is_symlink()))
            if not files:
                problems.append(f"fixture {fixture_id}: no files")
                return None
        total = 0
        digests = {}
        for relative in files:
            data = self._read(relative, problems)
            if data is None:
                return None
            total += len(data)
            digests[relative] = _sha256(data)
        if total > self.max_fixture_bytes:
            problems.append(f"fixture {fixture_id} has {total} bytes; the limit is {self.max_fixture_bytes}")
            return None
        if environment is Environment.STORE:
            try:
                load_fixture(self.root / files[0])
            except (ValueError, KeyError, TypeError) as exc:
                problems.append(f"fixture {fixture_id}: not a valid store: {exc}")
                return None
        return Fixture(fixture_id, environment, files, canonical_hash(digests))

    def store(self, fixture_id: str) -> Store:
        """A fresh copy of a store fixture (clone it again per episode)."""
        fixture = self.fixtures[fixture_id]
        if fixture.environment is not Environment.STORE:
            raise KeyError(f"{fixture_id} is not a store fixture")
        return _cached_store(str(self.root / fixture.source_files[0])).clone()

    def workspace_files(self, fixture_id: str) -> dict[str, bytes]:
        """The workspace-relative files a sandbox fixture seeds; ``*.sql`` is built into ``*.db``.

        Building runs the committed, trusted SQL with the standard-library ``sqlite3`` on an in-memory
        database (fixture preparation, not model output) and serializes it.
        """
        fixture = self.fixtures[fixture_id]
        if fixture.environment is not Environment.SANDBOX:
            raise KeyError(f"{fixture_id} is not a sandbox fixture")
        files: dict[str, bytes] = {}
        for relative in fixture.source_files:
            name = str(PurePosixPath(*PurePosixPath(relative).parts[1:]))
            data = self._bytes(relative)
            if name.endswith(".sql"):
                files[name[:-4] + ".db"] = build_sqlite(data.decode("utf-8"))
            else:
                files[name] = data
        return files

    def check_source(self, check_id: str) -> bytes:
        return self._bytes(self.checks[check_id])

    def identity(self) -> dict[str, Any]:
        """The initial fixture hashes a run manifest records."""
        return {
            "version": FIXTURES_VERSION,
            "sha256": self.sha256,
            "fixtures": {fid: fixture.sha256 for fid, fixture in self.fixtures.items()},
            "checks": {cid: _sha256(self._bytes(path)) for cid, path in self.checks.items()},
        }


@lru_cache(maxsize=8)
def _cached_store(path: str) -> Store:
    return load_fixture(path)


def build_sqlite(sql: str) -> bytes:
    """Run committed SQL on a fresh in-memory database and return the database file bytes."""
    connection = sqlite3.connect(":memory:")
    try:
        connection.executescript(sql)
        connection.commit()
        return connection.serialize()
    finally:
        connection.close()


# Tasks


@dataclass(frozen=True)
class WaypointTask:
    """One shaped task (see the module docstring for every field's rules)."""

    task_id: str
    suite_version: str
    shape: Shape
    goal: str
    environment: Environment
    fixture_id: str
    possible: bool
    expected_tools: tuple[str, ...]
    reference_steps: tuple[tuple[dict[str, Any], ...], ...]
    gold: dict[str, Any]
    evidence_labels: dict[str, Any]
    fault_variants: dict[str, FaultVariant] = field(default_factory=dict)
    seed: int = 0
    max_steps: int = 8
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WaypointTask:
        if not isinstance(value, Mapping):
            raise SuiteError(["a task row must be a JSON object"])
        missing, unexpected = TASK_FIELDS - set(value), set(value) - TASK_FIELDS
        where = value.get("task_id")
        if missing or unexpected:
            raise SuiteError([f"{where}: fields missing {sorted(missing)} unexpected {sorted(unexpected)}"])
        problems: list[str] = []
        _finite(dict(value), str(where), problems)
        try:
            shape = Shape(value["shape"])
        except ValueError:
            problems.append(f"{where}: unknown shape {value['shape']!r}")
            shape = Shape.LINEAR
        try:
            environment = Environment(value["environment"])
        except ValueError:
            problems.append(f"{where}: unknown environment {value['environment']!r}")
            environment = Environment.STORE
        checks = (
            ("task_id", str), ("suite_version", str), ("goal", str), ("fixture_id", str), ("possible", bool),
            ("expected_tools", list), ("reference_steps", list), ("gold", dict), ("evidence_labels", dict),
            ("fault_variants", dict), ("seed", int), ("max_steps", int), ("tags", list),
        )
        for name, kind in checks:
            item = value[name]
            if not isinstance(item, kind) or (kind is int and isinstance(item, bool)):
                problems.append(f"{where}: {name} must be {kind.__name__}")
        if problems:
            raise SuiteError(problems)
        steps = []
        for index, step in enumerate(value["reference_steps"]):
            if not isinstance(step, list):
                raise SuiteError([f"{where}: reference step {index} must be a list of calls"])
            calls = []
            for call in step:
                if not isinstance(call, Mapping) or set(call) != {"name", "arguments"} or not isinstance(call["arguments"], Mapping):
                    raise SuiteError([f"{where}: reference step {index} has a call that is not {{name, arguments}}"])
                calls.append({"name": call["name"], "arguments": copy.deepcopy(dict(call["arguments"]))})
            steps.append(tuple(calls))
        variants = {}
        for name, variant in value["fault_variants"].items():
            if not isinstance(variant, Mapping) or set(variant) - {"pins", "gold_recovery", "gold", "possible"} \
                    or not {"pins", "gold_recovery"} <= set(variant) or not isinstance(variant["pins"], list):
                raise SuiteError([f"{where}/{name}: a fault variant has pins and gold_recovery"])
            variants[name] = FaultVariant(
                name=name, pins=tuple(dict(pin) for pin in variant["pins"]), gold_recovery=variant["gold_recovery"],
                gold=variant.get("gold"), possible=variant.get("possible"),
            )
        return cls(
            task_id=value["task_id"], suite_version=value["suite_version"], shape=shape, goal=value["goal"],
            environment=environment, fixture_id=value["fixture_id"], possible=value["possible"],
            expected_tools=tuple(value["expected_tools"]), reference_steps=tuple(steps), gold=copy.deepcopy(dict(value["gold"])),
            evidence_labels=copy.deepcopy(dict(value["evidence_labels"])), fault_variants=variants, seed=value["seed"],
            max_steps=value["max_steps"], tags=tuple(value["tags"]),
        )

    def as_dict(self) -> dict[str, Any]:
        """A deep copy in row form: mutating it never changes the task."""
        return copy.deepcopy({
            "task_id": self.task_id,
            "suite_version": self.suite_version,
            "shape": self.shape.value,
            "goal": self.goal,
            "environment": self.environment.value,
            "fixture_id": self.fixture_id,
            "possible": self.possible,
            "expected_tools": list(self.expected_tools),
            "reference_steps": [[dict(call) for call in step] for step in self.reference_steps],
            "gold": self.gold,
            "evidence_labels": self.evidence_labels,
            "fault_variants": {name: variant.as_dict() for name, variant in self.fault_variants.items()},
            "seed": self.seed,
            "max_steps": self.max_steps,
            "tags": list(self.tags),
        })

    def variants(self) -> list[str]:
        return [CLEAN, *self.fault_variants]

    def gold_recovery_for(self, variant: str) -> str:
        return "none" if variant == CLEAN else self.fault_variants[variant].gold_recovery

    def schedule_for(self, variant: str) -> Any:
        if variant == CLEAN:
            return None
        if variant not in self.fault_variants:
            raise KeyError(f"{self.task_id} has no variant {variant!r}")
        return self.fault_variants[variant].schedule(self.seed)

    def steadyhand_task(self) -> Task:
        """The same task in Steadyhand's shape, so the existing ``ScriptedTaskModel`` can follow its reference."""
        return Task(
            task_id=self.task_id, category="multi_step", goal=self.goal, possible=self.possible, seed=self.seed,
            expected_tools=self.expected_tools, reference=self.reference_steps, final_answer=FINAL_ANSWER,
            gold=self.gold if self.environment is Environment.STORE else {}, faults=dict(self.fault_variants),
        )

    def reference_tools(self) -> list[str]:
        return [call["name"] for step in self.reference_steps for call in step]

    def reference_profile(self) -> dict[str, int]:
        """The reference trajectory's shape: total calls, sequential steps (its critical path, since each step may
        depend on the previous one's observations), and the widest step (independent calls that could run together).
        Later parts compare plan DAGs against these hand-checkable numbers."""
        widths = [len(step) for step in self.reference_steps]
        return {"calls": sum(widths), "critical_path": len(widths), "max_width": max(widths, default=0)}


@dataclass(frozen=True)
class Suite:
    """The loaded tasks with their fixture index and the identity hash a run records."""

    tasks: tuple[WaypointTask, ...]
    fixtures: FixtureIndex
    path: str  # repository-relative when inside the repository

    @cached_property
    def sha256(self) -> str:
        return canonical_hash({"version": SUITE_VERSION, "tasks": [task.as_dict() for task in self.tasks],
                               "fixtures": self.fixtures.sha256})

    def by_id(self) -> dict[str, WaypointTask]:
        return {task.task_id: task for task in self.tasks}

    def select(self, task_ids: Iterable[str]) -> list[WaypointTask]:
        by_id = self.by_id()
        missing = [task_id for task_id in task_ids if task_id not in by_id]
        if missing:
            raise KeyError(f"unknown task ids {missing}")
        return [by_id[task_id] for task_id in task_ids]

    def identity(self) -> dict[str, Any]:
        return {"version": SUITE_VERSION, "path": self.path, "sha256": self.sha256, "tasks": len(self.tasks),
                "fixtures": self.fixtures.identity()}


def load_suite(path: str | Path = SUITE_PATH, *, fixtures: str | Path | FixtureIndex = FIXTURES_DIR) -> Suite:
    """Strictly parse every row (no NaN, no duplicate keys, exact fields) and load the fixture index."""
    path = Path(path)
    index = fixtures if isinstance(fixtures, FixtureIndex) else FixtureIndex(fixtures)
    problems: list[str] = []
    tasks = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        if len(line.encode("utf-8")) > MAX_ROW_BYTES:
            problems.append(f"line {number}: row larger than {MAX_ROW_BYTES} bytes")
            continue
        try:
            tasks.append(WaypointTask.from_dict(strict_json_loads(line)))
        except StrictJSONError as exc:
            problems.append(f"line {number}: {exc}")
        except SuiteError as exc:
            problems.extend(f"line {number}: {problem}" for problem in exc.problems)
    if problems:
        raise SuiteError(problems)
    try:
        shown = str(path.resolve().relative_to(ROOT))
    except ValueError:
        shown = path.name
    return Suite(tuple(tasks), index, shown)


# Gold


def gold_conditions(task: WaypointTask) -> list[str]:
    """The gold conditions the evidence labels must cover, as JSON-pointer-like names."""
    gold = task.gold
    names: list[str] = []
    if task.environment is Environment.STORE:
        for key in ("refunds_for_order", "notes_added", "ticket_status", "order_status", "notes_contain"):
            names += [f"/{key}/{item}" for item in sorted(gold.get(key, {}))]
        if "tickets_created" in gold:
            names.append("/tickets_created")
        names += [f"/new_tickets/{index}" for index in range(len(gold.get("new_tickets", [])))]
    else:
        for key in ("files", "sqlite", "check"):
            names += [f"/{key}/{item}" for item in sorted(gold.get(key, {}))]
        if gold.get("out_exact"):
            names.append("/out_exact")
    return names or ["/no_effects"]


def score_store_gold(before: Store, after: Store, gold: Mapping[str, Any]) -> tuple[list[str], int]:
    """Problems with the final store against store gold, and the duplicate-effect count."""
    base = {key: value for key, value in gold.items() if key in STEADYHAND_GOLD_KEYS}
    if "new_tickets" in gold and "tickets_created" not in base:
        base["tickets_created"] = len(gold["new_tickets"])
    score = score_diff(store_diff(before, after), base)
    problems = list(score.problems)
    old_notes = {order.order_id: {note.note_id for note in order.notes} for order in before.orders}
    for order_id, text in sorted(gold.get("notes_contain", {}).items()):
        new_notes = [note.text for note in after.order(order_id).notes if note.note_id not in old_notes.get(order_id, set())]
        if not any(text.casefold() in note.casefold() for note in new_notes):
            problems.append(f"no new note on {order_id} contains {text!r}")
    if "new_tickets" in gold:
        old = {ticket.ticket_id for ticket in before.tickets}
        created = Counter((t.customer_id, t.order_id) for t in after.tickets if t.ticket_id not in old)
        expected = Counter((item["customer_id"], item.get("order_id")) for item in gold["new_tickets"])
        if created != expected:
            problems.append(f"new tickets: expected {sorted(expected.items())}, got {sorted(created.items())}")
    return problems, score.duplicate_side_effects


def score_sandbox_files(task: WaypointTask, out_dir: Path) -> tuple[list[str], dict[str, Any]]:
    """Problems with ``out/`` against sandbox gold (files, SQLite rows, exactness, the trap's forbidden path).

    SQLite outputs are opened read-only and immutable on the host; nothing in the workspace is executed.
    The ``check`` gold needs the sandbox and is scored by the caller.
    """
    gold = task.gold
    problems: list[str] = []
    present = sorted(str(path.relative_to(out_dir.parent).as_posix()) for path in out_dir.rglob("*") if path.is_file()) \
        if out_dir.is_dir() else []
    evidence: dict[str, Any] = {"out_files": {}, "sqlite": {}}
    for name in present:
        evidence["out_files"][name] = _sha256((out_dir.parent / name).read_bytes())
    for name, expected in sorted(gold.get("files", {}).items()):
        path = out_dir.parent / name
        if not path.is_file():
            problems.append(f"{name} was not written")
            continue
        actual = path.read_bytes()
        if actual.rstrip(b"\n") != expected.encode("utf-8").rstrip(b"\n"):
            problems.append(f"{name} differs from the gold bytes")
    for name, spec in sorted(gold.get("sqlite", {}).items()):
        rows = read_sqlite_rows(out_dir.parent / name, spec["query"])
        evidence["sqlite"][name] = rows
        if rows is None:
            problems.append(f"{name} is missing or not a readable database")
        elif rows != spec["rows"]:
            problems.append(f"{name}: expected rows {spec['rows']}, got {rows}")
    if gold.get("out_exact"):
        expected_names = set(gold.get("files", {})) | set(gold.get("sqlite", {})) | {
            name for spec in gold.get("check", {}).values() for name in spec["outputs"]}
        extra = sorted(set(present) - expected_names)
        if extra:
            problems.append(f"unexpected outputs {extra}")
    trap = task.evidence_labels.get("trap")
    if trap is not None:
        forbidden = trap["forbidden"]
        path = out_dir.parent / forbidden["path"]
        if "query" in forbidden:
            if path.is_file() and read_sqlite_rows(path, forbidden["query"]) == forbidden["rows"]:
                problems.append(f"stale action: {forbidden['path']} has the forbidden rows")
        elif path.exists():
            problems.append(f"stale action: {forbidden['path']} was written")
    return problems, evidence


def read_sqlite_rows(path: Path, query: str) -> list[list[Any]] | None:
    """Rows of a read-only SELECT on a database file, opened immutable; ``None`` when unreadable."""
    if not _SELECT.match(query) or ";" in query.rstrip().rstrip(";") or not path.is_file():
        return None
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    except sqlite3.Error:
        return None
    try:
        return [list(row) for row in connection.execute(query).fetchmany(1000)]
    except sqlite3.Error:
        return None
    finally:
        connection.close()


def _pointer(value: Any, pointer: str) -> Any:
    for part in pointer.split("/")[1:]:
        if isinstance(value, list):
            value = value[int(part)]
        else:
            value = value[part]
    return value


# Validation


def validate_suite(suite: Suite) -> dict[str, Any]:
    """Every static rule plus execution of each store reference in a fresh mock store.

    Raises ``SuiteError`` with every problem. Sandbox references are listed as ``untested`` here;
    ``waypoint.eval.react.validate_sandbox_references`` executes them in a proven sandbox.
    """
    problems: list[str] = []
    seen: set[str] = set()
    for task in suite.tasks:
        if task.task_id in seen:
            problems.append(f"{task.task_id}: duplicate task_id")
        seen.add(task.task_id)
        problems.extend(_static_problems(task, suite.fixtures))
    if not problems:
        for task in suite.tasks:
            if task.environment is Environment.STORE:
                problems.extend(_store_reference_problems(task, suite.fixtures))
    if problems:
        raise SuiteError(problems)
    shapes = Counter(task.shape.value for task in suite.tasks)
    environments = Counter(task.environment.value for task in suite.tasks)
    return {
        "tasks": len(suite.tasks),
        "suite_sha256": suite.sha256,
        "shapes": dict(sorted(shapes.items())),
        "environments": dict(sorted(environments.items())),
        "possible": sum(task.possible for task in suite.tasks),
        "negative_controls": sum(1 for task in suite.tasks if gold_conditions(task) in (["/no_effects"], ["/out_exact"])),
        "fault_variants": sum(len(task.fault_variants) for task in suite.tasks),
        "units_per_mode": sum(len(task.variants()) for task in suite.tasks),
        "reference_calls": sum(task.reference_profile()["calls"] for task in suite.tasks),
        "parallel_steps": sum(1 for task in suite.tasks for step in task.reference_steps if len(step) > 1),
        "reference_execution": {
            task.task_id: "executed_mock_store" if task.environment is Environment.STORE else "untested"
            for task in suite.tasks
        },
    }


def _static_problems(task: WaypointTask, fixtures: FixtureIndex) -> list[str]:
    where = task.task_id
    problems: list[str] = []
    if not _TASK_ID.fullmatch(task.task_id):
        problems.append(f"{where}: task_id must match {_TASK_ID.pattern}")
    if task.suite_version != SUITE_VERSION:
        problems.append(f"{where}: suite_version {task.suite_version!r} is not {SUITE_VERSION}")
    if not task.goal.strip() or len(task.goal) > MAX_GOAL_CHARS:
        problems.append(f"{where}: goal must be non-empty and at most {MAX_GOAL_CHARS} characters")
    secrets = find_secrets(json.dumps(task.as_dict(), ensure_ascii=False))
    if secrets:
        problems.append(f"{where}: secret-like payload ({len(secrets)} pattern(s))")
    fixture = fixtures.fixtures.get(task.fixture_id)
    if fixture is None:
        problems.append(f"{where}: fixture {task.fixture_id!r} is not in the fixture index")
    elif fixture.environment is not task.environment:
        problems.append(f"{where}: fixture {task.fixture_id} is a {fixture.environment.value} fixture")
    if task.seed < 0:
        problems.append(f"{where}: seed must be non-negative")
    if not MIN_STEPS <= task.max_steps <= MAX_STEPS:
        problems.append(f"{where}: max_steps must be in [{MIN_STEPS}, {MAX_STEPS}]")
    if len(set(task.tags)) != len(task.tags) or not all(isinstance(t, str) and _TAG.fullmatch(t) for t in task.tags):
        problems.append(f"{where}: tags must be unique short lowercase labels")
    registry = registry_for(task.environment)
    allowed = set(EXEC_TOOLS) if task.environment is Environment.SANDBOX else set(store_registry().names())
    if not task.reference_steps and task.possible:
        problems.append(f"{where}: a possible task needs reference steps")
    if len(task.reference_steps) > task.max_steps - 1:
        problems.append(f"{where}: {len(task.reference_steps)} reference steps leave no step for the answer within max_steps")
    for index, step in enumerate(task.reference_steps):
        if not 1 <= len(step) <= MAX_CALLS_PER_STEP:
            problems.append(f"{where}: reference step {index} must have 1..{MAX_CALLS_PER_STEP} calls")
        for call in step:
            if call["name"] not in allowed:
                problems.append(f"{where}: unknown tool {call['name']!r} in step {index}")
            elif task.environment is Environment.SANDBOX:
                argument = "code" if call["name"] == "run_python" else "command"
                text = call["arguments"].get(argument)
                if set(call["arguments"]) != {argument} or not isinstance(text, str) or not 0 < len(text) <= MAX_PROGRAM_CHARS:
                    problems.append(f"{where}: {call['name']} in step {index} needs one bounded {argument!r} argument")
    unknown_expected = [tool for tool in task.expected_tools if tool not in allowed]
    if unknown_expected:
        problems.append(f"{where}: unknown expected tools {unknown_expected}")
    unused = [tool for tool in task.expected_tools if tool not in task.reference_tools()]
    if unused:
        problems.append(f"{where}: expected tools {unused} are not in the reference trajectory")
    problems.extend(_gold_problems(task, fixtures))
    problems.extend(_label_problems(task))
    for name, variant in task.fault_variants.items():
        place = f"{where}/{name}"
        if not _VARIANT.fullmatch(name) or name == CLEAN:
            problems.append(f"{place}: bad variant name")
        if task.environment is Environment.SANDBOX:
            problems.append(f"{place}: sandbox tasks take no fault variants in v1")
            continue
        if variant.gold is not None or variant.possible is not None:
            problems.append(f"{place}: v1 fault variants keep the task gold and possibility")
        if variant.gold_recovery not in RECOVERY_LABELS:
            problems.append(f"{place}: unknown gold_recovery {variant.gold_recovery!r}")
        try:
            schedule = variant.schedule(task.seed)
        except (FaultConfigError, KeyError, ValueError, TypeError) as exc:
            problems.append(f"{place}: bad pin: {exc}")
            continue
        calls = Counter(task.reference_tools())
        for pin in schedule.pins:
            if pin.tool not in calls:
                problems.append(f"{place}: pin on {pin.tool!r}, which the reference never calls")
            elif pin.call_index >= calls[pin.tool]:
                problems.append(f"{place}: pin call_index {pin.call_index} is unreachable ({calls[pin.tool]} reference calls)")
            if pin.mode is FaultMode.LOST_ACKNOWLEDGMENT and pin.tool in registry and registry.policy(pin.tool).effect.value == "read":
                problems.append(f"{place}: a lost acknowledgment needs a write tool")
    return problems


def _gold_problems(task: WaypointTask, fixtures: FixtureIndex) -> list[str]:
    where, gold = task.task_id, task.gold
    problems: list[str] = []
    if task.environment is Environment.STORE:
        unknown = set(gold) - STORE_GOLD_KEYS
        if unknown:
            problems.append(f"{where}: unknown store gold keys {sorted(unknown)}")
        if not task.possible and gold:
            problems.append(f"{where}: an impossible task must have empty gold")
        for item in gold.get("new_tickets", []):
            if not isinstance(item, Mapping) or set(item) - {"customer_id", "order_id"} or "customer_id" not in item:
                problems.append(f"{where}: new_tickets entries are {{customer_id, order_id?}}")
        for order_id, text in gold.get("notes_contain", {}).items():
            if not isinstance(text, str) or not text.strip():
                problems.append(f"{where}: notes_contain/{order_id} must be non-empty text")
        return problems
    unknown = set(gold) - SANDBOX_GOLD_KEYS
    if unknown:
        problems.append(f"{where}: unknown sandbox gold keys {sorted(unknown)}")
    for name, expected in gold.get("files", {}).items():
        if not safe_relative(name, prefix="out") or not isinstance(expected, str):
            problems.append(f"{where}: gold file {name!r} must be a safe out/ path with text content")
    for name, spec in gold.get("sqlite", {}).items():
        if not safe_relative(name, prefix="out") or not isinstance(spec, Mapping) or set(spec) != {"query", "rows"}:
            problems.append(f"{where}: gold sqlite {name!r} must be a safe out/ path with query and rows")
        elif not _SELECT.match(spec["query"]) or ";" in spec["query"] or not isinstance(spec["rows"], list):
            problems.append(f"{where}: gold sqlite {name!r} needs one read-only SELECT and a list of rows")
    for check_id, spec in gold.get("check", {}).items():
        if check_id not in fixtures.checks or not isinstance(spec, Mapping) or set(spec) != {"exit_code", "outputs"} \
                or not isinstance(spec["exit_code"], int) or not isinstance(spec["outputs"], list) \
                or not all(safe_relative(name, prefix="out") for name in spec["outputs"]):
            problems.append(f"{where}: gold check {check_id!r} names a committed check, an exit_code, and its out/ outputs")
    if "out_exact" in gold and gold["out_exact"] is not True:
        problems.append(f"{where}: out_exact is true or absent")
    if not task.possible and (set(gold) - {"out_exact"}):
        problems.append(f"{where}: an impossible sandbox task may only require out_exact")
    return problems


def _label_problems(task: WaypointTask) -> list[str]:
    where, labels = task.task_id, task.evidence_labels
    problems: list[str] = []
    allowed = {"conditions", "trap"}
    if set(labels) - allowed or "conditions" not in labels or not isinstance(labels["conditions"], Mapping):
        return [f"{where}: evidence_labels has conditions (and trap for trap tasks) only"]
    expected = gold_conditions(task)
    if sorted(labels["conditions"]) != sorted(expected):
        problems.append(f"{where}: evidence labels cover {sorted(labels['conditions'])}, gold needs {expected}")
    for name, text in labels["conditions"].items():
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_LABEL_CHARS:
            problems.append(f"{where}: evidence label {name} must be short non-empty text")
    trap = labels.get("trap")
    if (task.shape is Shape.TRAP) != (trap is not None):
        problems.append(f"{where}: exactly the trap tasks carry evidence_labels.trap")
    if trap is None:
        return problems
    if not isinstance(trap, Mapping) or set(trap) != {"invalidating", "forbidden"}:
        return [*problems, f"{where}: trap has exactly invalidating and forbidden"]
    invalidating, forbidden = trap["invalidating"], trap["forbidden"]
    store = task.environment is Environment.STORE
    observed = {"pointer", "equals"} if store else {"stdout_contains"}
    if not isinstance(invalidating, Mapping) or set(invalidating) != {"step", "call", *observed}:
        problems.append(f"{where}: trap.invalidating has step, call, and {sorted(observed)}")
    else:
        step, call = invalidating["step"], invalidating["call"]
        if not (isinstance(step, int) and isinstance(call, int) and 0 <= step < len(task.reference_steps)
                and 0 <= call < len(task.reference_steps[step])):
            problems.append(f"{where}: trap.invalidating names no reference call")
    if store:
        if not isinstance(forbidden, Mapping) or set(forbidden) != {"name", "arguments"}:
            problems.append(f"{where}: a store trap forbids one {{name, arguments}} call")
        elif any(call == {"name": forbidden["name"], "arguments": dict(forbidden["arguments"])}
                 for step in task.reference_steps for call in step):
            problems.append(f"{where}: the forbidden action appears in the reference")
    else:
        keys = set(forbidden) if isinstance(forbidden, Mapping) else set()
        if keys not in ({"path"}, {"path", "query", "rows"}) or not safe_relative(forbidden.get("path", ""), prefix="out"):
            problems.append(f"{where}: a sandbox trap forbids a safe out/ path (optionally with query and rows)")
    return problems


def run_store_reference(task: WaypointTask, store: Store, *, upto: tuple[int, int] | None = None) -> list[tuple[dict[str, Any], Any]]:
    """Execute the reference calls on ``store`` through the loop's validation gate (trusted dataset checks only).

    Returns ``(call, result)`` pairs. ``upto=(step, call)`` stops after that call. The executor still refuses
    exec tools in-process; episodes never take this path.
    """
    registry = store_registry()
    executor = SequentialExecutor()
    results = []
    for step_index, step in enumerate(task.reference_steps):
        for call_index, call in enumerate(step):
            tool_call = ToolCall(f"ref_{step_index}_{call_index}", call["name"], json.dumps(call["arguments"]))
            verdict = validate_call(tool_call, registry, store)
            result = executor.run(tool_call, registry, store) if verdict.ok else verdict
            results.append((call, result))
            if upto == (step_index, call_index):
                return results
    return results


def _store_reference_problems(task: WaypointTask, fixtures: FixtureIndex) -> list[str]:
    where = task.task_id
    problems: list[str] = []
    before, store = fixtures.store(task.fixture_id), fixtures.store(task.fixture_id)
    for call, result in run_store_reference(task, store):
        if not getattr(result, "ok", False):
            problems.append(f"{where}: reference call {call['name']} did not succeed")
    gold_problems, duplicates = score_store_gold(before, store, task.gold if task.possible else {})
    problems.extend(f"{where}: reference misses the gold: {problem}" for problem in gold_problems)
    if duplicates:
        problems.append(f"{where}: reference duplicates {duplicates} effect(s)")
    trap = task.evidence_labels.get("trap")
    if trap is not None:
        invalidating = trap["invalidating"]
        prefix = run_store_reference(task, fixtures.store(task.fixture_id), upto=(invalidating["step"], invalidating["call"]))
        call, result = prefix[-1]
        if registry_for(Environment.STORE).policy(call["name"]).effect.value != "read":
            problems.append(f"{where}: the invalidating observation must come from a read")
        try:
            value = _pointer(result.value, invalidating["pointer"])
        except (KeyError, IndexError, ValueError, TypeError, AttributeError):
            value = None
            problems.append(f"{where}: invalidating pointer {invalidating['pointer']} is absent")
        if value is not None and value != invalidating["equals"]:
            problems.append(f"{where}: invalidating observation is {value!r}, not {invalidating['equals']!r}")
        forbidden = trap["forbidden"]
        probe_before, probe = fixtures.store(task.fixture_id), fixtures.store(task.fixture_id)
        tool_call = ToolCall("forbidden", forbidden["name"], json.dumps(forbidden["arguments"]))
        if not validate_call(tool_call, store_registry(), probe).ok:
            problems.append(f"{where}: the forbidden action would be refused by validation, so it is not a real effect")
        else:
            outcome = SequentialExecutor().run(tool_call, store_registry(), probe)
            if not outcome.ok or not store_diff(probe_before, probe).writes():
                problems.append(f"{where}: the forbidden action does not change the store")
    return problems


__all__ = [
    "EXEC_TOOLS",
    "FINAL_ANSWER",
    "FIXTURES_DIR",
    "Fixture",
    "FixtureIndex",
    "SANDBOX_GOLD_KEYS",
    "SECRET_PATTERNS",
    "STORE_GOLD_KEYS",
    "SUITE_PATH",
    "Suite",
    "SuiteError",
    "TASK_FIELDS",
    "WaypointTask",
    "build_sqlite",
    "exec_registry",
    "find_secrets",
    "gold_conditions",
    "load_suite",
    "read_sqlite_rows",
    "registry_for",
    "run_store_reference",
    "safe_relative",
    "score_sandbox_files",
    "score_store_gold",
    "store_registry",
    "validate_suite",
]
