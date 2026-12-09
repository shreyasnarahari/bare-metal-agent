"""The reviewed Switchboard suite, layered on the existing state oracle and snapshots."""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from plumbline.adapters import StoreEnvironment
from plumbline.oracles import JournalView, StateOracle
from plumbline.snapshots import SnapshotFactory, SnapshotManifest, verify_snapshot
from plumbline.suite import _parse_task, load_suite as load_core, parse_document, source_sha256
from toolsmith.evaluation.models import canonical_hash
from waypoint.modes import SANDBOX_REASON
from waypoint.tasks import FixtureIndex, load_suite as load_source, registry_for, safe_relative
from waypoint.tasks import validate_suite as validate_source

from .eval.conflicts import DATA as CONFLICT_DATA, tasks as conflict_tasks
from .types import TOPOLOGIES

ROOT = Path(__file__).resolve().parents[2]
SUITE_VERSION = "switchboard_tasks_v1"
INDEX = ROOT / "evaluation/data" / SUITE_VERSION / "index.json"
FAMILIES = ("parallel", "sequential", "tool_heavy")
NEW_IDS = ("wp_sb_parallel_orders", "wp_sb_travel_chain", "wp_sb_tool_crosscheck", "wp_sb_mixed_join")


class SuiteError(ValueError):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"invalid Switchboard suite at {field}")


def _read(parent: Path, ref: Mapping[str, str]) -> Any:
    if set(ref) != {"path", "sha256"} or not safe_relative(ref["path"]):
        raise SuiteError("document/path")
    path = parent / ref["path"]
    if path.is_symlink() or not path.resolve().is_relative_to(parent.resolve()):
        raise SuiteError("document/path")
    try:
        data = path.read_bytes()
    except OSError:
        raise SuiteError(ref["path"]) from None
    if hashlib.sha256(data).hexdigest() != ref["sha256"]:
        raise SuiteError(ref["path"] + "/sha256")
    return parse_document(data)


@dataclass(frozen=True)
class SwitchboardTask:
    spec: Any
    source: Any
    family: str
    available_tools: tuple[str, ...]
    work_items: tuple[str, ...]
    eligibility: Mapping[str, str | None]
    source_kind: str

    @property
    def task_id(self) -> str:
        return self.spec.task_id

    def exclusion(self, topology: str, *, isolated: bool = True) -> str | None:
        reason = self.eligibility[topology]
        if not isolated and self.spec.constraints.allowed_writes and topology != "sas":
            return "ineligible:shared_write"
        return reason


@dataclass(frozen=True)
class SwitchboardSuite:
    tasks: tuple[SwitchboardTask, ...]
    core: Any
    additions: Any
    new_snapshots: Mapping[str, SnapshotManifest]
    sha256: str

    def by_id(self) -> dict[str, SwitchboardTask]:
        return {task.task_id: task for task in self.tasks}

    def source_for(self, task_id: str) -> Any:
        return self.additions if self.by_id()[task_id].source_kind == "switchboard" else self.core.source

    def factory(self) -> SnapshotFactory:
        class Fixtures:
            def __init__(self, suite: SwitchboardSuite) -> None:
                self.suite = suite
                self.fixtures = {**suite.core.fixtures.fixtures, **suite.additions.fixtures.fixtures}
                self.max_file_bytes = max(suite.core.fixtures.max_file_bytes, suite.additions.fixtures.max_file_bytes)
                self.max_fixture_bytes = max(suite.core.fixtures.max_fixture_bytes, suite.additions.fixtures.max_fixture_bytes)

            def _bytes(self, path: str) -> bytes:
                additional = self.suite.additions.fixtures
                return additional._bytes(path) if path in additional._data else self.suite.core.fixtures._bytes(path)

            def store(self, fixture_id: str) -> Any:
                fixtures = (self.suite.additions.fixtures if fixture_id in self.suite.new_snapshots
                            else self.suite.core.fixtures)
                return fixtures.store(fixture_id)

            def workspace_files(self, fixture_id: str) -> Any:
                return self.suite.core.fixtures.workspace_files(fixture_id)

        return SnapshotFactory({**self.core.snapshots, **self.new_snapshots}, Fixtures(self))


def load_suite(index_path: str | Path = INDEX) -> SwitchboardSuite:
    path = Path(index_path)
    index = parse_document(path.read_bytes())
    fields = {"version", "suite", "core_sha256", "new_source", "fixtures", "conflicts", "tasks", "snapshots"}
    if set(index) != fields or index["version"] != 1 or index["suite"] != SUITE_VERSION:
        raise SuiteError("index")
    core = load_core()
    if index["core_sha256"] != core.sha256:
        raise SuiteError("core_sha256")
    for name in ("new_source", "fixtures", "conflicts"):
        ref = index[name]
        if not safe_relative(ref["path"]):
            raise SuiteError(name + "/path")
        target = ROOT / ref["path"]
        if not target.resolve().is_relative_to(ROOT) or hashlib.sha256(target.read_bytes()).hexdigest() != ref["sha256"]:
            raise SuiteError(name + "/sha256")
    if ROOT / index["conflicts"]["path"] != CONFLICT_DATA or len(conflict_tasks()) != 5:
        raise SuiteError("conflicts")
    fixture_index = FixtureIndex((ROOT / index["fixtures"]["path"]).parent)
    additions = load_source(ROOT / index["new_source"]["path"], fixtures=fixture_index)
    if set(additions.by_id()) != set(NEW_IDS) or set(index["tasks"]) != set(core.by_id()) | set(NEW_IDS):
        raise SuiteError("tasks/coverage")
    snapshots = {}
    for key, ref in index["snapshots"].items():
        manifest, problems = SnapshotManifest.parse(_read(path.parent, ref), where=key)
        if problems or manifest is None or manifest.fixture_id != key or verify_snapshot(manifest, fixture_index):
            raise SuiteError(f"snapshots/{key}")
        snapshots[key] = manifest
    if set(snapshots) != set(fixture_index.fixtures) or set(snapshots) & set(core.snapshots):
        raise SuiteError("snapshots/coverage")
    tasks = []
    for identifier, ref in sorted(index["tasks"].items()):
        row = _read(path.parent, ref)
        if set(row) != {"task_id", "source_kind", "source_sha256", "snapshot_sha256", "family",
                       "available_tools", "work_items", "eligibility", "spec", "core_document_sha256"}:
            raise SuiteError(f"tasks/{identifier}/fields")
        new = identifier in NEW_IDS
        source = additions.by_id()[identifier] if new else core.source_task(identifier)
        if row["task_id"] != identifier or row["source_kind"] != ("switchboard" if new else "plumbline"):
            raise SuiteError(f"tasks/{identifier}/source_kind")
        if row["source_sha256"] != source_sha256(source):
            raise SuiteError(f"tasks/{identifier}/source_sha256")
        if new:
            document = row["spec"]
            if not isinstance(document, dict) or document.get("cluster") not in core.clusters or row["core_document_sha256"] is not None:
                raise SuiteError(f"tasks/{identifier}/spec")
            digest = canonical_hash(document)
            spec, problems = _parse_task(document, identifier, SUITE_VERSION, additions.by_id(), snapshots,
                                         {identifier: document["cluster"]}, set(), digest, fixture_index)
            if problems or spec is None:
                raise SuiteError(f"tasks/{identifier}/spec/" + (problems[0].field if problems else "invalid"))
        else:
            spec = core.by_id()[identifier]
            if row["core_document_sha256"] != spec.document_sha256 or row["spec"] is not None:
                raise SuiteError(f"tasks/{identifier}/core_document_sha256")
        if row["snapshot_sha256"] != spec.snapshot_sha256:
            raise SuiteError(f"tasks/{identifier}/snapshot_sha256")
        registry = registry_for(spec.environment)
        if row["available_tools"] != list(registry.names()):
            raise SuiteError(f"tasks/{identifier}/available_tools")
        family = row["family"]
        if family not in FAMILIES or (family == "tool_heavy" and len(registry.names()) < 10):
            raise SuiteError(f"tasks/{identifier}/family")
        if row["eligibility"] != {mode: (SANDBOX_REASON if spec.environment == "sandbox" else None) for mode in TOPOLOGIES}:
            raise SuiteError(f"tasks/{identifier}/eligibility")
        work = row["work_items"]
        if (not isinstance(work, list) or len(work) > 4
                or any(not isinstance(item, str) or not 1 <= len(item) <= 500 for item in work)
                or (work and (spec.environment != "store" or spec.constraints.allowed_writes))):
            raise SuiteError(f"tasks/{identifier}/work_items")
        tasks.append(SwitchboardTask(spec, source, family, tuple(registry.names()), tuple(work),
                                     MappingProxyType(row["eligibility"]), row["source_kind"]))
    if set(task.family for task in tasks) != set(FAMILIES):
        raise SuiteError("families")
    return SwitchboardSuite(tuple(tasks), core, additions, MappingProxyType(snapshots), canonical_hash(index))


def validate_suite(suite: SwitchboardSuite) -> dict[str, Any]:
    validate_source(suite.additions)
    oracle = StateOracle()
    controls = {}
    for task in suite.tasks:
        if task.spec.environment != "store":
            controls[task.task_id] = {"exclusion": task.exclusion("sas")}
            continue
        env = StoreEnvironment(suite.factory())
        before = env.reset(task.spec, task.spec.seed)
        for step in task.source.reference_steps:
            for call in step:
                env.step(call)
        ending = "done" if task.spec.possible else "escalated"
        reference = oracle.grade(task.spec, before, env.final_state(), env.journal_view(ending))
        null = oracle.grade(task.spec, before, before, JournalView.null(ending))
        null_control = task.task_id in suite.core.null_pass_controls
        if reference.passed is not True or null.passed is not null_control:
            raise SuiteError(f"controls/{task.task_id}")
        controls[task.task_id] = {"reference": reference.result_sha256, "null": null.result_sha256,
                                  "reference_passed": reference.passed, "null_passed": null.passed}
    return {"suite_sha256": suite.sha256, "main_ids": [task.task_id for task in suite.tasks],
            "conflict_ids": [row["id"] for row in conflict_tasks()], "families": dict(Counter(t.family for t in suite.tasks)),
            "eligibility": {t.task_id: dict(t.eligibility) for t in suite.tasks}, "controls": controls}
