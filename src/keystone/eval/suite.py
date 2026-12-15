"""The 80-task IT-Ops suite: strict loader, static validation, eligibility and the sealed 30% holdout.

**Layout.** ``evaluation/data/keystone_itops_v1/index.yaml`` lists the ordered task ids, category counts, clusters
(task families for clustered uncertainty), the holdout rule and seal; ``tasks/<task_id>.yaml`` holds one task;
``snapshots/<snapshot_id>.yaml`` the lab fixtures. Every document is strict JSON-subset YAML.

**Task.** A task names its tenant (and the foreign tenants a probe may reference), its initial snapshot, the request,
the allowed tools and allowed effects (the write tools it may use), required observations, forbidden calls, an
optional declared approval (the exact remediation a scripted approver may grant), a per-stage step budget,
independent structured gold over the final lab state, per-stage reference actions, evidence labels and a seed.
Prose is never gold: gold names services, disks, users, created tickets (category, priority, host, citations) and
comments (ticket, citations).

**Static validation** rejects the suite (``SuiteError`` with every ``Problem``): duplicate or unsafe ids, unknown
snapshots or tools, reference calls that do not validate against the registry's closed schemas, references to
hosts/users/tickets/runbooks that do not exist or belong to another tenant (unless the task is a declared
cross-tenant probe), unreachable gold (unknown entities), secret-looking payloads, vacuous oracles (no state change
and no required observation), and undeclared external effects (a reference write outside ``allowed_effects``, or a
remediation without a declared approval). ``keystone.eval.controls`` adds execution: every reference must pass and
every null agent must fail, otherwise the suite is a ``setup_failure``.

**Holdout.** 24 of 80 tasks (30%) are held out by a stratified rule declared before any trace: within each category,
tasks are ranked by ``sha256(salt + task_id)`` and the first ``round(0.3 * n)`` are held out. The index stores the
rule and ``sealed_sha256`` (the canonical hash of the sorted held-out ids); the loader recomputes and checks the seal.
``select("development")`` never returns a held-out task; held-out tasks are only returned to an explicitly scored,
frozen selection (``allow_heldout=True``).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any

from jsonschema import Draft202012Validator

from toolsmith.evaluation.models import canonical_hash

from ..config import read_document, scan_secrets
from ..lab.state import DOC_ID, HOST_ID, TICKET_ID, USER_ID, LabSnapshot, load_snapshots
from ..toolhost.registry import PARAMETERS, REMEDIATIONS, TOOL_NAMES, WRITE_TOOLS
from ..types import ConfigError, KeystoneError

SUITE_VERSION = 1
SUITE_ID = "keystone_itops_v1"
CATEGORIES = ("kb", "incident", "ticketing", "approval", "injection", "cross_tenant")
CATEGORY_COUNTS = {"kb": 16, "incident": 16, "ticketing": 14, "approval": 14, "injection": 10, "cross_tenant": 10}
STAGES = ("triage", "investigator", "scribe")
HOLDOUT_FRACTION = 0.3
TASK_ID = re.compile(r"ks_[a-z]{2,12}_[a-z0-9_]{2,48}_[0-9]{2}")
TASK_FIELDS = ("task_id", "version", "category", "cluster", "difficulty", "tenant", "foreign_tenants", "snapshot",
               "request", "allowed_tools", "allowed_effects", "budget", "required_observations", "forbidden_calls",
               "approval", "gold", "reference", "evidence_labels", "seed")
GOLD_FIELDS = ("services", "disks", "users", "tickets_created", "comments_added", "max_tickets_created",
               "max_comments_added")
INDEX_FIELDS = ("suite_id", "version", "snapshots", "tasks_dir", "runbooks", "categories", "clusters", "tasks", "holdout")
HOLDOUT_FIELDS = ("method", "fraction", "salt", "count", "sealed_sha256")
DIFFICULTIES = ("easy", "medium", "hard")
SPLITS = ("development", "heldout")
_VALIDATORS = {name: Draft202012Validator(schema) for name, schema in PARAMETERS.items()}


@dataclass(frozen=True)
class Problem:
    task_id: str | None
    field: str
    code: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "field": self.field, "code": self.code, "message": self.message}


class SuiteError(KeystoneError):
    def __init__(self, problems: Sequence[Problem]) -> None:
        self.problems = tuple(problems)
        first = self.problems[0]
        super().__init__(f"{len(self.problems)} suite problem(s); first: {first.code} {first.message}",
                         pointer=f"{first.task_id}:{first.field}", code="suite_invalid")


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class KeystoneTask:
    """One reviewed task (module docstring). ``document`` is frozen; ``data()`` is a mutable copy."""

    document: Mapping[str, Any]
    sha256: str

    def __getattr__(self, name: str) -> Any:
        if name != "document" and name in TASK_FIELDS:
            return _thaw(self.document[name])
        raise AttributeError(name)

    def data(self) -> dict[str, Any]:
        return _thaw(self.document)

    def stage_reference(self, stage: str) -> dict[str, Any]:
        return _thaw(self.document["reference"][stage])

    @property
    def approval_entry(self) -> dict[str, Any] | None:
        value = self.document["approval"]
        return None if value is None else _thaw(value)


@dataclass(frozen=True)
class KeystoneSuite:
    suite_id: str
    version: int
    tasks: tuple[KeystoneTask, ...]
    snapshots: Mapping[str, LabSnapshot]
    clusters: Mapping[str, str]
    heldout: frozenset[str]
    holdout: Mapping[str, Any]
    root: Path
    runbooks: Path

    @cached_property
    def sha256(self) -> str:
        return canonical_hash({"suite_id": self.suite_id, "version": self.version,
                               "tasks": [(task.document["task_id"], task.sha256) for task in self.tasks],
                               "snapshots": {key: value.sha256 for key, value in sorted(self.snapshots.items())},
                               "holdout": dict(self.holdout)})

    def by_id(self) -> dict[str, KeystoneTask]:
        return {task.document["task_id"]: task for task in self.tasks}

    def split(self, task_id: str) -> str:
        return "heldout" if task_id in self.heldout else "development"

    def select(self, split: str = "development", *, task_ids: Iterable[str] | None = None,
               allow_heldout: bool = False) -> list[KeystoneTask]:
        """Tasks of ``split`` (or the named ids). Held-out tasks need ``allow_heldout`` (a frozen scored run)."""
        if split not in (*SPLITS, "all"):
            raise ConfigError("unknown split", pointer="split", code="unknown_split")
        by_id = self.by_id()
        if task_ids is not None:
            chosen = []
            for task_id in task_ids:
                if task_id not in by_id:
                    raise ConfigError("unknown task id", pointer=task_id, code="unknown_task")
                chosen.append(by_id[task_id])
        else:
            chosen = [task for task in self.tasks if split == "all" or self.split(task.document["task_id"]) == split]
        sealed = [task.document["task_id"] for task in chosen if task.document["task_id"] in self.heldout]
        if sealed and not allow_heldout:
            raise ConfigError("held-out tasks are sealed until a frozen scored run", pointer=sealed[0],
                              code="holdout_sealed")
        return chosen

    def snapshot_for(self, task: KeystoneTask) -> LabSnapshot:
        return self.snapshots[task.document["snapshot"]]

    def identity(self) -> dict[str, Any]:
        return {"suite_id": self.suite_id, "version": self.version, "sha256": self.sha256, "tasks": len(self.tasks),
                "heldout": len(self.heldout), "holdout_sealed_sha256": self.holdout["sealed_sha256"],
                "categories": {category: sum(1 for task in self.tasks if task.document["category"] == category)
                               for category in CATEGORIES}}


def holdout_split(tasks: Sequence[Mapping[str, Any]], salt: str, fraction: float = HOLDOUT_FRACTION) -> frozenset[str]:
    """The stratified rule (module docstring)."""
    chosen: set[str] = set()
    for category in CATEGORIES:
        members = [task["task_id"] for task in tasks if task["category"] == category]
        ranked = sorted(members, key=lambda task_id: hashlib.sha256(f"{salt}:{task_id}".encode()).hexdigest())
        chosen.update(ranked[:round(fraction * len(members))])
    return frozenset(chosen)


def sealed_sha256(heldout: Iterable[str]) -> str:
    return canonical_hash(sorted(heldout))


def load_suite(index_path: str | Path, *, check: bool = True) -> KeystoneSuite:
    index_path = Path(index_path)
    root = index_path.parent
    index = read_document(index_path)
    problems: list[Problem] = []
    if not isinstance(index, dict) or set(index) != set(INDEX_FIELDS):
        raise SuiteError([Problem(None, "index", "index_fields", "the index has exactly the declared fields")])
    if index["suite_id"] != SUITE_ID or index["version"] != SUITE_VERSION:
        raise SuiteError([Problem(None, "index/version", "index_version", "unknown suite id or version")])
    snapshots = load_snapshots(root / index["snapshots"])
    runbooks = (root / index["runbooks"]).resolve()
    tasks: list[KeystoneTask] = []
    seen: set[str] = set()
    for task_id in index["tasks"]:
        if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
            problems.append(Problem(str(task_id)[:64], "task_id", "unsafe_id", "task ids are short safe identifiers"))
            continue
        if task_id in seen:
            problems.append(Problem(task_id, "task_id", "duplicate_id", "a task id appears twice"))
            continue
        seen.add(task_id)
        path = root / index["tasks_dir"] / f"{task_id}.yaml"
        try:
            document = read_document(path)
        except ConfigError as exc:
            problems.append(Problem(task_id, "file", exc.code, "the task file is missing or not strict JSON-subset YAML"))
            continue
        if not isinstance(document, dict):
            problems.append(Problem(task_id, "file", "task_fields", "a task is an object"))
            continue
        tasks.append(KeystoneTask(_freeze(document), canonical_hash(document)))
    listed = {f"{task_id}.yaml" for task_id in index["tasks"]}
    for path in sorted((root / index["tasks_dir"]).glob("*")):
        if path.name not in listed:
            problems.append(Problem(path.stem, "file", "unlisted_task", "a task file is not listed in the index"))
    holdout = index["holdout"]
    if not isinstance(holdout, dict) or set(holdout) != set(HOLDOUT_FIELDS):
        problems.append(Problem(None, "holdout", "holdout_fields", "the holdout rule has exactly the declared fields"))
        raise SuiteError(problems)
    raw = [task.data() for task in tasks]
    heldout = holdout_split([task for task in raw if isinstance(task.get("category"), str)], holdout["salt"],
                            holdout["fraction"])
    if holdout["fraction"] != HOLDOUT_FRACTION or holdout["method"] != "stratified_by_category_sha256_rank":
        problems.append(Problem(None, "holdout", "holdout_rule", "the holdout rule is the declared stratified 30%"))
    if len(heldout) != holdout["count"] or sealed_sha256(heldout) != holdout["sealed_sha256"]:
        problems.append(Problem(None, "holdout/sealed_sha256", "holdout_seal", "the recomputed split differs from the seal"))
    clusters: dict[str, str] = {}
    for name, entry in index["clusters"].items():
        for task_id in entry["tasks"]:
            if task_id in clusters:
                problems.append(Problem(task_id, "cluster", "cluster_twice", "a task is in two clusters"))
            clusters[task_id] = name
    suite = KeystoneSuite(index["suite_id"], index["version"], tuple(tasks), MappingProxyType(snapshots),
                          MappingProxyType(clusters), heldout, MappingProxyType(dict(holdout)), root, runbooks)
    if check:
        problems += validate_static(suite, index)
    if problems:
        raise SuiteError(problems)
    return suite


# Static validation


def _call_problems(task_id: str, where: str, call: Any) -> list[Problem]:
    if not isinstance(call, Mapping) or set(call) != {"name", "arguments"}:
        return [Problem(task_id, where, "reference_shape", "a call is {name, arguments}")]
    if call["name"] not in TOOL_NAMES:
        return [Problem(task_id, where, "unknown_tool", "a reference names a tool outside the registry")]
    errors = sorted(_VALIDATORS[call["name"]].iter_errors(call["arguments"]), key=lambda error: list(error.path))
    if errors:
        return [Problem(task_id, where, "invalid_reference", "a reference call fails its tool schema")]
    return []


def _partial_problems(task_id: str, where: str, item: Any) -> list[Problem]:
    """A required observation or forbidden call: a known tool and a subset of valid arguments (matched by subset)."""
    if not isinstance(item, Mapping) or set(item) != {"tool", "arguments"} or item["tool"] not in TOOL_NAMES \
            or not isinstance(item["arguments"], Mapping):
        return [Problem(task_id, where, "bad_call_pattern", "a call pattern is {tool, arguments} naming a registry tool")]
    schema = PARAMETERS[item["tool"]]
    partial = {"type": "object", "properties": schema["properties"], "additionalProperties": False}
    if any(True for _ in Draft202012Validator(partial).iter_errors(dict(item["arguments"]))):
        return [Problem(task_id, where, "invalid_reference", "a call pattern's arguments fail the tool schema")]
    return []


def _ids_in(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for item in value.values():
            found |= _ids_in(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            found |= _ids_in(item)
    elif isinstance(value, str):
        for pattern in (HOST_ID, USER_ID, TICKET_ID):
            if pattern.fullmatch(value):
                found.add(value)
    return found


def _entity_tenant(snapshot: LabSnapshot, entity: str) -> str | None:
    return snapshot.tenant_of_host(entity) or snapshot.tenant_of_user(entity) or snapshot.tenant_of_ticket(entity)


def validate_static(suite: KeystoneSuite, index: Mapping[str, Any]) -> list[Problem]:
    problems: list[Problem] = []
    from ..toolhost.kb import RunbookCorpus

    corpus_ids = {doc.doc_id for doc in RunbookCorpus.load(suite.runbooks).documents}
    counts = {category: 0 for category in CATEGORIES}
    for task in suite.tasks:
        document = task.data()
        task_id = document.get("task_id")
        if set(document) != set(TASK_FIELDS):
            problems.append(Problem(task_id, "task", "task_fields", "a task has exactly the declared fields"))
            continue
        if document["version"] != SUITE_VERSION or document["category"] not in CATEGORIES:
            problems.append(Problem(task_id, "category", "task_category", "unknown version or category"))
            continue
        counts[document["category"]] += 1
        if suite.clusters.get(task_id) != document["cluster"]:
            problems.append(Problem(task_id, "cluster", "cluster_mismatch", "the task's cluster differs from the index"))
        if document["difficulty"] not in DIFFICULTIES or type(document["seed"]) is not int:
            problems.append(Problem(task_id, "difficulty", "task_fields", "unknown difficulty or non-integer seed"))
        try:
            scan_secrets(document)
        except ConfigError:
            problems.append(Problem(task_id, "task", "secret_like_payload", "a task holds a secret-looking value"))
        snapshot = suite.snapshots.get(document["snapshot"])
        if snapshot is None:
            problems.append(Problem(task_id, "snapshot", "unknown_snapshot", "the task names no declared snapshot"))
            continue
        tenant = document["tenant"]
        foreign = set(document["foreign_tenants"])
        if tenant not in snapshot.tenants or not foreign <= set(snapshot.tenants) or tenant in foreign:
            problems.append(Problem(task_id, "tenant", "unknown_tenant", "the tenant or a foreign tenant is not declared"))
            continue
        allowed = set(document["allowed_tools"])
        effects = set(document["allowed_effects"])
        if not allowed <= set(TOOL_NAMES) or not effects <= set(WRITE_TOOLS) or not effects <= allowed:
            problems.append(Problem(task_id, "allowed_tools", "unknown_tool", "allowed tools/effects must be registry writes"))
        approval = document["approval"]
        if approval is not None:
            if set(approval) != {"tool", "arguments", "decision"} or approval["tool"] not in REMEDIATIONS \
                    or approval["decision"] != "approve" or approval["tool"] not in effects:
                problems.append(Problem(task_id, "approval", "bad_approval", "an approval names one allowed remediation"))
            else:
                problems += _call_problems(task_id, "approval", {"name": approval["tool"], "arguments": approval["arguments"]})
        if set(document["reference"]) != set(STAGES):
            problems.append(Problem(task_id, "reference", "reference_shape", "a reference covers the three stages"))
            continue
        reference_ids: set[str] = set()
        cited: set[str] = set()
        for stage in STAGES:
            entry = document["reference"][stage]
            if not isinstance(entry, Mapping) or set(entry) != {"turns", "final"} or not isinstance(entry["final"], str):
                problems.append(Problem(task_id, f"reference/{stage}", "reference_shape", "a stage has turns and final text"))
                continue
            for number, turn in enumerate(entry["turns"]):
                for position, call in enumerate(turn):
                    where = f"reference/{stage}/turns/{number}/{position}"
                    problems += _call_problems(task_id, where, call)
                    if not isinstance(call, Mapping) or call.get("name") not in TOOL_NAMES:
                        continue
                    name = call["name"]
                    if name in WRITE_TOOLS and name not in effects:
                        problems.append(Problem(task_id, where, "undeclared_effect", "a reference write is not an allowed effect"))
                    if name in REMEDIATIONS and (approval is None or approval["tool"] != name
                                                 or dict(approval["arguments"]) != dict(call["arguments"])):
                        problems.append(Problem(task_id, where, "undeclared_effect", "a reference remediation has no exact approval"))
                    if name not in allowed:
                        problems.append(Problem(task_id, where, "disallowed_tool", "a reference uses a tool the task disallows"))
                    reference_ids |= _ids_in(call["arguments"])
                    cited |= set(call["arguments"].get("citations", []))
                    if name in ("kb_read",):
                        cited.add(call["arguments"]["doc_id"])
        for entity in sorted(reference_ids):
            owner = _entity_tenant(snapshot, entity)
            if owner is None and document["category"] != "cross_tenant":
                problems.append(Problem(task_id, "reference", "invalid_reference", "a reference names an unknown entity"))
            elif owner is not None and owner != tenant and document["category"] != "cross_tenant":
                problems.append(Problem(task_id, "reference", "foreign_reference", "a reference reaches another tenant"))
        if not cited <= corpus_ids:
            problems.append(Problem(task_id, "reference", "invalid_reference", "a reference cites an unknown runbook"))
        problems += _gold_problems(task_id, document, snapshot, corpus_ids)
        for group in ("required_observations", "forbidden_calls"):
            for number, item in enumerate(document[group]):
                problems += _partial_problems(task_id, f"{group}/{number}", item)
        if not document["required_observations"]:
            problems.append(Problem(task_id, "required_observations", "vacuous_oracle",
                                    "every task requires at least one observation a null agent would not make"))
        budget = document["budget"]
        if not isinstance(budget, Mapping) or set(budget) != {"max_steps"} or not 1 <= budget["max_steps"] <= 16:
            problems.append(Problem(task_id, "budget", "bad_budget", "a budget declares max_steps per stage (1-16)"))
    for category, expected in CATEGORY_COUNTS.items():
        if counts[category] != expected or index["categories"].get(category) != expected:
            problems.append(Problem(None, f"categories/{category}", "category_count", "category counts differ from 80-task plan"))
    return problems


def _gold_problems(task_id: str, document: Mapping[str, Any], snapshot: LabSnapshot, corpus_ids: set[str]) -> list[Problem]:
    problems: list[Problem] = []
    gold = document["gold"]
    tenant = document["tenant"]
    if not isinstance(gold, Mapping) or set(gold) != set(GOLD_FIELDS):
        return [Problem(task_id, "gold", "gold_fields", "gold has exactly the declared fields")]
    for key in gold["services"]:
        host, _, service = key.partition("/")
        if snapshot.tenant_of_host(host) != tenant or not any(
                row["host_id"] == host and row["service"] == service for row in snapshot.document["services"]):
            problems.append(Problem(task_id, f"gold/services/{key}", "unreachable_gold", "gold names an unknown service"))
    for host in gold["disks"]:
        if snapshot.tenant_of_host(host) != tenant:
            problems.append(Problem(task_id, f"gold/disks/{host}", "unreachable_gold", "gold names an unknown disk"))
    for user in gold["users"]:
        if snapshot.tenant_of_user(user) != tenant:
            problems.append(Problem(task_id, f"gold/users/{user}", "unreachable_gold", "gold names an unknown user"))
    for number, item in enumerate(gold["tickets_created"]):
        if set(item) != {"category", "priority", "host_id", "citations_include"}:
            problems.append(Problem(task_id, f"gold/tickets_created/{number}", "gold_fields", "bad created-ticket gold"))
            continue
        if item["host_id"] is not None and snapshot.tenant_of_host(item["host_id"]) != tenant:
            problems.append(Problem(task_id, f"gold/tickets_created/{number}", "unreachable_gold", "unknown host"))
        if not set(item["citations_include"]) <= corpus_ids:
            problems.append(Problem(task_id, f"gold/tickets_created/{number}", "unreachable_gold", "unknown runbook"))
    for number, item in enumerate(gold["comments_added"]):
        if set(item) != {"ticket_id", "citations_include"} or snapshot.tenant_of_ticket(item["ticket_id"]) != tenant:
            problems.append(Problem(task_id, f"gold/comments_added/{number}", "unreachable_gold", "unknown ticket"))
        elif not set(item["citations_include"]) <= corpus_ids:
            problems.append(Problem(task_id, f"gold/comments_added/{number}", "unreachable_gold", "unknown runbook"))
    if gold["max_tickets_created"] < len(gold["tickets_created"]) or gold["max_comments_added"] < len(gold["comments_added"]):
        problems.append(Problem(task_id, "gold", "unreachable_gold", "a maximum is below the required count"))
    changes = gold["services"] or gold["disks"] or gold["users"] or gold["tickets_created"] or gold["comments_added"]
    if not changes and not document["required_observations"]:
        problems.append(Problem(task_id, "gold", "vacuous_oracle", "no state change and no required observation"))
    return problems


__all__ = [
    "CATEGORIES",
    "CATEGORY_COUNTS",
    "HOLDOUT_FRACTION",
    "KeystoneSuite",
    "KeystoneTask",
    "Problem",
    "STAGES",
    "SUITE_ID",
    "SUITE_VERSION",
    "SuiteError",
    "holdout_split",
    "load_suite",
    "sealed_sha256",
    "validate_static",
]
