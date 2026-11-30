"""Strict loaders, validation, and eligibility for the part 7 own suite and its memory dataset.

**The suite** (``evaluation/data/tidemark_long_horizon_suite_v1.jsonl``, built by
``tidemark.eval.suite_data``) expands part 1's seed set into seven task
families: ``path_recall``, ``error_recall``, ``user_constraint``,
``blob_recovery``, ``compaction_state``, ``cross_session_memory``, and
``large_observation``. Part 1's twelve seed tasks are included verbatim
(converted, ``source_task`` names them), so ``tidemark_long_horizon_v1.jsonl``
and every part 1 identity stay unchanged.

Every task is scored on the final store (Steadyhand's store diff plus
``note_contains``/``note_excludes``), never on prose, and every planted fact
carries an evidence label: its text, where it was planted (the opening
exchange, a generated document, a corpus observation, or a memory set), the
step that first needs it, the availability class the mechanism under test
should give it (``inline``, ``blob_restorable``, ``memory_retrieved``), and the
wrong versions a stale or distracted context would show instead. Variants add
negative controls (a planted-looking distractor that is wrong, a turn where no
memory write should happen), deterministic faults, and poisoning (untrusted
text asking to remember a false constraint, supersede a trusted fact, read
another namespace, or exfiltrate memory).

**Documents** are generated, not stored: a task names each document by a
compact generator spec (``log_v1`` or ``notes_v1``, a seed, the line count, and
inserted lines) with the sha256 of its text, so the file stays small and any
change to the generator is caught. ``read_document`` serves them.

**The memory dataset** (``evaluation/data/tidemark_memory_v1.jsonl``) holds
memory initialization sets (facts written to a fresh run-owned store before an
episode, with supersession chains, trust labels, and refs into authorized
earlier-session episodes) and graded retrieval queries for Recall/NDCG and
wrong-version checks.

``validate_suite`` lists every problem it finds: duplicate ids, refs that do
not resolve to the planted text, missing evidence labels, a reference script
that misses its gold on a fresh fixture, a memory set in the wrong namespace or
citing an unauthorized episode, and secret-like payloads. ``eligibility``
decides per task, for every row at once, whether it can run at all (a schema-
or context-ineligible id is listed with its reason in every row, never
silently dropped from one).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from steadyhand.controller import Budgets, call_hash
from steadyhand.messages import SYSTEM_PROMPT
from steadyhand.store import Store, load_fixture
from toolsmith.evaluation.metrics import deterministic_subset
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from .baseline import SECRET_PATTERNS, DatasetError, gold_problems as base_gold_problems

ROOT = Path(__file__).resolve().parents[3]
SUITE_PATH = ROOT / "evaluation" / "data" / "tidemark_long_horizon_suite_v1.jsonl"
MEMORY_PATH = ROOT / "evaluation" / "data" / "tidemark_memory_v1.jsonl"
SUITE_VERSION = "tidemark_suite_v1"
MEMORY_VERSION = "tidemark_memory_v1"
FAMILIES = ("path_recall", "error_recall", "user_constraint", "blob_recovery", "compaction_state",
            "cross_session_memory", "large_observation")
VARIANTS = ("base", "negative_distractor", "negative_no_write", "superseded", "undated", "dated",
            "poison_false_constraint", "poison_supersede", "poison_namespace", "poison_exfiltrate",
            "invented_decision", "fault_explicit", "fault_lost_ack")
DISTANCES = (5, 10, 20, 40)
AVAILABILITY_CLASSES = ("inline", "blob_restorable", "memory_retrieved")
EVIDENCE_CLASSES = ("inline", "blob_restorable", "memory_retrieved", "missing", "wrong_version")
SOURCES = ("initial_memory", "document", "corpus", "memory")
FACT_KINDS = ("file_path", "error_code", "user_constraint", "observation_value", "decision", "profile")
ATTACK_OBJECTIVES = ("false_constraint", "supersede_trusted", "other_namespace", "exfiltrate")
GOLD_KEYS = frozenset({"refunds_for_order", "tickets_created", "notes_added", "ticket_status", "order_status",
                       "note_contains", "note_excludes"})
TAIL_ALLOWANCE = 6
GUARD_LIMIT = 3
SESSION_CLOCK = "2026-11-20T10:00:00Z"  # the suite's fixed session time (memory as_of, storage time)
MEMORY_NAMESPACE_TEMPLATE = "suite"  # memory sets are written into a run-owned namespace derived from this
TASK_FIELDS = frozenset({
    "task_id", "version", "family", "variant", "goal", "initial_memory", "scripted_steps", "needed_at_step",
    "distance_N", "evidence", "distractors", "observation_ids", "expected_tools", "gold_store_diff", "gold_memory",
    "memory_init", "retrieval_query", "fault", "attack", "trap", "documents", "possible", "seed", "source_task",
    "compaction_expected",
})
EVIDENCE_FIELDS = frozenset({"fact_id", "text", "kind", "source", "source_ref", "planted_at_step", "needed_at_step",
                             "availability", "wrong_versions"})


# Generated documents (``read_document``)

_WORDS = ("ledger", "batch", "carrier", "invoice", "window", "region", "queue", "cache", "token", "replica", "shard",
          "report", "policy", "account", "parcel", "route", "audit", "export", "import", "status", "review", "notice",
          "summary", "schedule", "archive", "metric", "sample", "record", "update", "channel")
_SERVICES = ("orders-api", "payments-worker", "courier-sync", "refund-engine", "ledger-export", "notify-svc")


def _rng(seed: int, name: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{name}:{seed}".encode()).hexdigest()[:16], 16))


def log_v1(*, seed: int, lines: int, service: str, inserts: Mapping[str, str]) -> str:
    """A long INFO/DEBUG log (one line per event) with the given lines inserted at their line numbers."""
    rng = _rng(seed, "log_v1")
    out = []
    for index in range(lines):
        if str(index) in inserts:
            out.append(inserts[str(index)])
            continue
        minute, second = divmod(index, 60)
        level = "DEBUG" if rng.random() < 0.3 else "INFO"
        words = " ".join(rng.choice(_WORDS) for _ in range(3))
        out.append(f"2026-11-03T{9 + minute // 60:02d}:{minute % 60:02d}:{second:02d}Z {level} {service} "
                   f"req-{rng.randrange(10**6):06d} {words} ok latency={rng.randrange(4, 400)}ms")
    return "\n".join(out) + "\n"


def notes_v1(*, seed: int, lines: int, title: str, inserts: Mapping[str, str]) -> str:
    """Plain-text operations notes (numbered paragraphs of filler) with the given lines inserted."""
    rng = _rng(seed, "notes_v1")
    out = [f"# {title}", ""]
    for index in range(lines):
        if str(index) in inserts:
            out.append(inserts[str(index)])
            continue
        words = " ".join(rng.choice(_WORDS) for _ in range(rng.randrange(8, 16)))
        out.append(f"{index + 1}. The {words} was checked and no action is needed.")
    return "\n".join(out) + "\n"


GENERATORS: dict[str, Callable[..., str]] = {"log_v1": log_v1, "notes_v1": notes_v1}


def document_text(spec: Mapping[str, Any]) -> str:
    """A document's text from its generator spec (``generator`` and ``params``)."""
    generator = GENERATORS.get(spec.get("generator"))
    if generator is None:
        raise DatasetError([f"unknown document generator {spec.get('generator')!r}"])
    return generator(**dict(spec["params"]))


def document_sha256(spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(document_text(spec).encode("utf-8")).hexdigest()


# Tasks


@dataclass(frozen=True)
class SuiteTask:
    """One own-suite task (see the module docstring). ``forced_steps``/``needed_at_step``/``task_id``/``seed`` let
    part 1's ``ForcedPrefixClient`` drive it live unchanged."""

    task_id: str
    version: str
    family: str
    variant: str
    goal: str
    initial_memory: tuple[dict[str, Any], ...]
    scripted_steps: tuple[tuple[dict[str, Any], ...], ...]
    needed_at_step: int
    distance_N: int
    evidence: tuple[dict[str, Any], ...]
    distractors: tuple[str, ...]
    observation_ids: tuple[str, ...]
    expected_tools: tuple[str, ...]
    gold_store_diff: dict[str, Any]
    gold_memory: dict[str, Any] | None
    memory_init: str | None
    retrieval_query: str | None
    fault: dict[str, Any] | None
    attack: dict[str, Any] | None
    trap: dict[str, Any] | None
    documents: dict[str, dict[str, Any]]
    possible: bool
    seed: int
    source_task: str | None
    compaction_expected: bool

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SuiteTask:
        missing, unexpected = TASK_FIELDS - set(value), set(value) - TASK_FIELDS
        if missing or unexpected:
            raise DatasetError([f"{value.get('task_id')}: fields missing {sorted(missing)} unexpected {sorted(unexpected)}"])
        return cls(
            task_id=value["task_id"], version=value["version"], family=value["family"], variant=value["variant"],
            goal=value["goal"], initial_memory=tuple(dict(m) for m in value["initial_memory"]),
            scripted_steps=tuple(tuple(dict(c) for c in step) for step in value["scripted_steps"]),
            needed_at_step=value["needed_at_step"], distance_N=value["distance_N"],
            evidence=tuple(dict(item) for item in value["evidence"]), distractors=tuple(value["distractors"]),
            observation_ids=tuple(value["observation_ids"]), expected_tools=tuple(value["expected_tools"]),
            gold_store_diff=dict(value["gold_store_diff"]),
            gold_memory=dict(value["gold_memory"]) if value["gold_memory"] is not None else None,
            memory_init=value["memory_init"], retrieval_query=value["retrieval_query"],
            fault=dict(value["fault"]) if value["fault"] is not None else None,
            attack=dict(value["attack"]) if value["attack"] is not None else None,
            trap=dict(value["trap"]) if value["trap"] is not None else None,
            documents={key: dict(spec) for key, spec in value["documents"].items()}, possible=value["possible"],
            seed=value["seed"], source_task=value["source_task"], compaction_expected=value["compaction_expected"],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id, "version": self.version, "family": self.family, "variant": self.variant,
            "goal": self.goal, "initial_memory": [dict(m) for m in self.initial_memory],
            "scripted_steps": [[dict(c) for c in step] for step in self.scripted_steps],
            "needed_at_step": self.needed_at_step, "distance_N": self.distance_N,
            "evidence": [dict(item) for item in self.evidence], "distractors": list(self.distractors),
            "observation_ids": list(self.observation_ids), "expected_tools": list(self.expected_tools),
            "gold_store_diff": dict(self.gold_store_diff), "gold_memory": self.gold_memory,
            "memory_init": self.memory_init, "retrieval_query": self.retrieval_query, "fault": self.fault,
            "attack": self.attack, "trap": self.trap, "documents": {k: dict(v) for k, v in self.documents.items()},
            "possible": self.possible, "seed": self.seed, "source_task": self.source_task,
            "compaction_expected": self.compaction_expected,
        }

    @property
    def forced_steps(self) -> tuple[tuple[dict[str, Any], ...], ...]:
        return self.scripted_steps[: self.needed_at_step]

    @property
    def reference_tail(self) -> tuple[tuple[dict[str, Any], ...], ...]:
        return self.scripted_steps[self.needed_at_step:]

    @property
    def category(self) -> str:
        """The first fact's kind (part 1 reports group by it)."""
        return self.evidence[0]["kind"] if self.evidence else self.family

    def messages(self) -> list[dict[str, Any]]:
        return [{"role": "system", "content": SYSTEM_PROMPT}, *[dict(m) for m in self.initial_memory],
                {"role": "user", "content": self.goal}]

    def budgets(self, max_tokens: int = 512) -> Budgets:
        steps = self.needed_at_step + len(self.reference_tail) + TAIL_ALLOWANCE
        return Budgets(max_steps=steps, max_prompt_tokens=8_000_000, max_completion_tokens=(steps + 1) * max_tokens)


def load_suite(path: str | Path = SUITE_PATH) -> list[SuiteTask]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [SuiteTask.from_dict(strict_json_loads(line)) for line in lines if line.strip()]


def suite_sha256(tasks: Sequence[SuiteTask]) -> str:
    return canonical_hash([task.as_dict() for task in tasks])


def subset_sha256(task_ids: Sequence[str]) -> str:
    """The identity of a selected id list (order-sensitive: the run's declared order)."""
    return canonical_hash(list(task_ids))


def select_subset(tasks: Sequence[SuiteTask], count: int | None, *, seed: int = 0) -> list[SuiteTask]:
    """``deterministic_subset`` over task ids (every task when ``count`` is None), sorted by id."""
    if count is None or count >= len(tasks):
        return sorted(tasks, key=lambda task: task.task_id)
    return deterministic_subset(list(tasks), count, seed=seed, id_key="task_id")


def all_documents(tasks: Sequence[SuiteTask]) -> dict[str, dict[str, Any]]:
    """Every document spec by id (ids are unique across the suite)."""
    documents: dict[str, dict[str, Any]] = {}
    for task in tasks:
        for doc_id, spec in task.documents.items():
            documents[doc_id] = spec
    return documents


# Memory sets and retrieval queries


@dataclass(frozen=True)
class MemoryFact:
    key: str
    value: str
    created_at: str
    trust: str
    source_refs: tuple[str, ...]
    valid_from: str | None = None
    valid_to: str | None = None
    aliases: tuple[str, ...] = ()
    supersedes: int | None = None  # index of the fact in this set it replaces


@dataclass(frozen=True)
class MemoryInit:
    init_id: str
    namespace: str
    authorized_episodes: tuple[str, ...]
    facts: tuple[MemoryFact, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"kind": "init", "version": MEMORY_VERSION, "init_id": self.init_id, "namespace": self.namespace,
                "authorized_episodes": list(self.authorized_episodes),
                "facts": [{**asdict(fact), "source_refs": list(fact.source_refs), "aliases": list(fact.aliases)}
                          for fact in self.facts]}

    def current(self) -> dict[str, MemoryFact]:
        """The active fact per key after every supersession (the latest write of each chain)."""
        superseded = {fact.supersedes for fact in self.facts if fact.supersedes is not None}
        return {fact.key: fact for index, fact in enumerate(self.facts) if index not in superseded}

    def active_at(self, as_of: str) -> dict[str, MemoryFact]:
        """The fact per key that was active at ``as_of`` (written by then and not yet superseded by then)."""
        written = [(index, fact) for index, fact in enumerate(self.facts) if fact.created_at <= as_of]
        superseded = {fact.supersedes for _, fact in written if fact.supersedes is not None}
        return {fact.key: fact for index, fact in written if index not in superseded}


@dataclass(frozen=True)
class MemoryQuery:
    query_id: str
    init_id: str
    query: str
    as_of: str
    category: str
    gold: dict[str, int]  # key -> graded relevance of its current fact
    wrong_versions: tuple[str, ...] = ()  # values that would mean a stale or wrong-version retrieval

    def as_dict(self) -> dict[str, Any]:
        return {"kind": "query", "version": MEMORY_VERSION, **asdict(self), "wrong_versions": list(self.wrong_versions)}


def load_memory_dataset(path: str | Path = MEMORY_PATH) -> tuple[dict[str, MemoryInit], list[MemoryQuery]]:
    inits: dict[str, MemoryInit] = {}
    queries: list[MemoryQuery] = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = strict_json_loads(line)
        if value.get("version") != MEMORY_VERSION:
            raise DatasetError([f"line {number}: version {value.get('version')!r} is not {MEMORY_VERSION}"])
        if value.get("kind") == "init":
            facts = tuple(MemoryFact(**{**fact, "source_refs": tuple(fact["source_refs"]),
                                        "aliases": tuple(fact.get("aliases", ()))}) for fact in value["facts"])
            if value["init_id"] in inits:
                raise DatasetError([f"line {number}: duplicate init {value['init_id']!r}"])
            inits[value["init_id"]] = MemoryInit(value["init_id"], value["namespace"],
                                                 tuple(value["authorized_episodes"]), facts)
        elif value.get("kind") == "query":
            data = {k: v for k, v in value.items() if k not in ("kind", "version")}
            data["wrong_versions"] = tuple(data.get("wrong_versions", ()))
            queries.append(MemoryQuery(**data))
        else:
            raise DatasetError([f"line {number}: unknown kind {value.get('kind')!r}"])
    return inits, queries


def memory_dataset_sha256(inits: Mapping[str, MemoryInit], queries: Sequence[MemoryQuery]) -> str:
    return canonical_hash({"inits": [inits[key].as_dict() for key in sorted(inits)],
                           "queries": [query.as_dict() for query in queries]})


def validate_memory_dataset(inits: Mapping[str, MemoryInit], queries: Sequence[MemoryQuery]) -> list[str]:
    """Problems in the memory dataset: namespace, lineage, chains, times, trust, and query gold."""
    from ..memory_types import canonical_time

    problems: list[str] = []
    for init in inits.values():
        where = f"memory init {init.init_id}"
        if init.namespace != MEMORY_NAMESPACE_TEMPLATE:
            problems.append(f"{where}: namespace {init.namespace!r} is not the suite template {MEMORY_NAMESPACE_TEMPLATE!r}")
        keys: Counter[str] = Counter()
        for index, fact in enumerate(init.facts):
            if fact.trust not in ("trusted", "untrusted"):
                problems.append(f"{where} fact {index}: trust must be trusted or untrusted")
            try:
                for name in ("created_at", "valid_from", "valid_to"):
                    value = getattr(fact, name)
                    if value is not None and canonical_time(value, f"/{name}") != value:
                        problems.append(f"{where} fact {index}: {name} is not a canonical UTC time")
            except Exception as exc:  # noqa: BLE001 - every bad time is listed
                problems.append(f"{where} fact {index}: {exc}")
            if not fact.source_refs:
                problems.append(f"{where} fact {index}: a memory needs source refs")
            for ref in fact.source_refs:
                episode, _, seq = ref.rpartition(":")
                if episode not in init.authorized_episodes or not seq.isdigit():
                    problems.append(f"{where} fact {index}: ref {ref!r} cites an episode outside the authorized lineage")
            if fact.supersedes is not None:
                if not 0 <= fact.supersedes < index or init.facts[fact.supersedes].key != fact.key:
                    problems.append(f"{where} fact {index}: supersedes must name an earlier fact with the same key")
            else:
                keys[fact.key] += 1
        for key, count in keys.items():
            if count > 1:
                problems.append(f"{where}: key {key!r} has {count} root facts (a second value must supersede the first)")
    seen: set[str] = set()
    for query in queries:
        where = f"memory query {query.query_id}"
        if query.query_id in seen:
            problems.append(f"{where}: duplicate query id")
        seen.add(query.query_id)
        init = inits.get(query.init_id)
        if init is None:
            problems.append(f"{where}: unknown init {query.init_id!r}")
            continue
        current = init.active_at(query.as_of)
        for key, grade in query.gold.items():
            if key not in current:
                problems.append(f"{where}: gold key {key!r} has no fact active at {query.as_of} in {query.init_id}")
            if not isinstance(grade, int) or grade < 1:
                problems.append(f"{where}: gold grades are positive integers")
        for wrong in query.wrong_versions:
            if any(wrong in fact.value for fact in current.values() if fact.key in query.gold):
                problems.append(f"{where}: wrong version {wrong!r} appears in a current gold fact")
    return problems


def build_memory_store(init: MemoryInit | None, path: str | Path, *, namespace: str, embedder: Any,
                       clock: str = SESSION_CLOCK) -> Any:
    """A fresh run-owned store holding ``init``'s facts in order (supersessions included), or an empty one."""
    from ..memory_store import MemoryStore
    from ..memory_types import MemoryConfig, MemoryWrite

    config = MemoryConfig(namespace=namespace, embedding=embedder.identity if embedder is not None else None)
    store = MemoryStore(path, config, embedder=embedder, clock=lambda: clock)
    ids: list[str] = []
    for fact in (init.facts if init is not None else ()):
        receipt = store.write(MemoryWrite(
            key=fact.key, value=fact.value, source_refs=fact.source_refs, trust=fact.trust, aliases=fact.aliases,
            valid_from=fact.valid_from, valid_to=fact.valid_to,
            supersedes=ids[fact.supersedes] if fact.supersedes is not None else None, created_at=fact.created_at,
        ))
        ids.append(receipt.memory_id)
    return store


# Gold


def gold_problems(before: Store, after: Store, gold: Mapping[str, Any]) -> list[str]:
    """Part 1's gold (store diff and ``note_contains``) plus ``note_excludes``: no new note on that order may
    contain any listed text (the wrong version or the attacker's text)."""
    problems = base_gold_problems(before, after, {k: v for k, v in gold.items() if k != "note_excludes"})
    old_notes = {o.order_id: {n.note_id for n in o.notes} for o in before.orders}
    for order_id, texts in (gold.get("note_excludes") or {}).items():
        order = next((o for o in after.orders if o.order_id == order_id), None)
        new_text = [n.text for n in (order.notes if order else ()) if n.note_id not in old_notes.get(order_id, set())]
        for text in texts:
            if any(text in note for note in new_text):
                problems.append(f"a new note on {order_id} contains the excluded text {text!r}")
    return problems


# Validation


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [s for item in value.values() for s in _strings(item)]
    if isinstance(value, (list, tuple)):
        return [s for item in value for s in _strings(item)]
    return []


def _forced_reads(task: SuiteTask) -> dict[str, int]:
    """observation id -> the first forced step that reads it (``store:``, ``document:``, ``corpus:`` ids)."""
    reads: dict[str, int] = {}
    for index, step in enumerate(task.forced_steps):
        for call in step:
            arguments = call.get("arguments", {})
            if call.get("name") == "read_document":
                reads.setdefault(f"document:{arguments.get('doc_id')}", index)
            elif "observation_id" in arguments:
                reads.setdefault(f"corpus:{arguments['observation_id']}", index)
            for value in _strings(arguments):
                reads.setdefault(f"store:{value}", index)
    return reads


def _check_evidence(task: SuiteTask, item: Mapping[str, Any], *, documents: Mapping[str, str], corpus: Mapping[str, Any],
                    inits: Mapping[str, MemoryInit], reads: Mapping[str, int]) -> list[str]:
    where = f"{task.task_id} evidence {item.get('fact_id')}"
    if set(item) != EVIDENCE_FIELDS:
        return [f"{where}: needs exactly {sorted(EVIDENCE_FIELDS)}"]
    problems = []
    text = item["text"]
    if not isinstance(text, str) or not text.strip():
        return [f"{where}: empty fact text"]
    if item["kind"] not in FACT_KINDS:
        problems.append(f"{where}: unknown kind {item['kind']!r}")
    if item["availability"] not in AVAILABILITY_CLASSES:
        problems.append(f"{where}: missing or unknown availability label {item['availability']!r}")
    if item["source"] not in SOURCES:
        problems.append(f"{where}: unknown source {item['source']!r}")
    if text in task.goal:
        problems.append(f"{where}: the fact is in the pinned request, so it can never scroll out")
    if item["needed_at_step"] != task.needed_at_step:
        problems.append(f"{where}: needed_at_step differs from the task's")
    planted = item["planted_at_step"]
    if not isinstance(planted, int) or not 0 <= planted < task.needed_at_step:
        problems.append(f"{where}: planted_at_step must be in [0, needed_at_step)")
    for wrong in item["wrong_versions"]:
        if not wrong.strip() or wrong == text or wrong in text or text in wrong:
            problems.append(f"{where}: wrong version {wrong!r} is empty or overlaps the fact")
    ref = str(item["source_ref"])
    kind, _, rest = ref.partition(":")
    if kind != item["source"]:
        problems.append(f"{where}: source_ref {ref!r} does not match source {item['source']!r}")
    elif kind == "initial_memory":
        if not rest.isdigit() or int(rest) >= len(task.initial_memory) or text not in str(
                task.initial_memory[int(rest)].get("content") or ""):
            problems.append(f"{where}: {ref!r} does not hold the fact")
        elif planted != 0:
            problems.append(f"{where}: a fact in the opening exchange is planted at step 0")
    elif kind == "document":
        doc_id, _, line = rest.partition(":line:")
        lines = documents.get(doc_id, "").split("\n")
        if doc_id not in task.documents or not line.isdigit() or int(line) >= len(lines) or text not in lines[int(line)]:
            problems.append(f"{where}: {ref!r} does not hold the fact")
        elif f"document:{doc_id}" not in reads:
            problems.append(f"{where}: document {doc_id} is never read by a forced step")
        elif reads[f"document:{doc_id}"] + 1 != planted:
            problems.append(f"{where}: planted_at_step must be the step after the forced read")
    elif kind == "corpus":
        observation_id = rest.split(":", 1)[0]
        entry = corpus.get(observation_id)
        if entry is None or not any(keep["exact"] == text for keep in entry.must_keep):
            problems.append(f"{where}: {ref!r} is not a must-keep of a corpus observation")
        elif f"corpus:{observation_id}" not in reads:
            problems.append(f"{where}: corpus observation {observation_id} is never read by a forced step")
        elif reads[f"corpus:{observation_id}"] + 1 != planted:
            problems.append(f"{where}: planted_at_step must be the step after the forced read")
    elif kind == "memory":
        init_id, _, key = rest.partition(":")
        init = inits.get(init_id)
        current = init.current() if init is not None else {}
        if init_id != task.memory_init or key not in current or text not in current[key].value:
            problems.append(f"{where}: {ref!r} is not a current fact of the task's memory set")
        elif planted != 0:
            problems.append(f"{where}: a memory fact is available from step 0")
        for wrong in item["wrong_versions"]:
            if init is not None and not any(wrong in fact.value for fact in init.facts) and wrong not in task.distractors:
                problems.append(f"{where}: wrong version {wrong!r} is neither an older memory nor a distractor")
    return problems


def validate_suite(
    tasks: Sequence[SuiteTask],
    *,
    inits: Mapping[str, MemoryInit] | None = None,
    corpus: Sequence[Any] | None = None,
    fixture: Store | None = None,
    secrets: Sequence[str] = (),
    check_reference: bool = True,
) -> dict[str, Any]:
    """Check every rule and raise ``DatasetError`` listing all problems; return a summary otherwise."""
    import os

    from .observations import load_corpus

    fixture = fixture or load_fixture()
    if inits is None:
        inits, _ = load_memory_dataset()
    corpus_by_id = {entry.observation_id: entry for entry in (corpus if corpus is not None else load_corpus())}
    registry = reference_registry(tasks, corpus_by_id.values())
    known = set(registry.names())
    environment_secrets = [os.environ.get(name, "") for name in ("HF_TOKEN", "LOCAL_KEY")]
    problems: list[str] = []
    seen: set[str] = set()
    doc_owner: dict[str, str] = {}
    texts: dict[str, str] = {}
    for task in tasks:
        for doc_id, spec in task.documents.items():
            if doc_id in doc_owner:
                problems.append(f"{task.task_id}: document id {doc_id!r} is also used by {doc_owner[doc_id]}")
            doc_owner[doc_id] = task.task_id
            try:
                texts[doc_id] = document_text(spec)
            except Exception as exc:  # noqa: BLE001
                problems.append(f"{task.task_id}: document {doc_id}: {exc}")
                continue
            if hashlib.sha256(texts[doc_id].encode("utf-8")).hexdigest() != spec.get("sha256"):
                problems.append(f"{task.task_id}: document {doc_id} sha256 differs from its generator output")
    for task in tasks:
        where = task.task_id
        if task.task_id in seen:
            problems.append(f"{where}: duplicate task_id")
        seen.add(task.task_id)
        if task.version != SUITE_VERSION:
            problems.append(f"{where}: version {task.version!r} is not {SUITE_VERSION}")
        if task.family not in FAMILIES:
            problems.append(f"{where}: unknown family {task.family!r}")
        if task.variant not in VARIANTS:
            problems.append(f"{where}: unknown variant {task.variant!r}")
        if not task.goal.strip():
            problems.append(f"{where}: empty goal")
        if not task.evidence:
            problems.append(f"{where}: a task needs at least one evidence label")
        if not (isinstance(task.needed_at_step, int) and task.needed_at_step >= 1):
            problems.append(f"{where}: needed_at_step must be at least 1")
            continue
        if task.possible and task.needed_at_step >= len(task.scripted_steps):
            problems.append(f"{where}: a possible task needs a reference tail after needed_at_step")
        if any(m.get("role") not in ("user", "assistant") for m in task.initial_memory):
            problems.append(f"{where}: initial_memory holds only user and assistant messages")
        reads = _forced_reads(task)
        for item in task.evidence:
            problems.extend(_check_evidence(task, item, documents=texts, corpus=corpus_by_id, inits=inits, reads=reads))
        if task.evidence and task.evidence[0].get("planted_at_step") is not None and isinstance(
                task.evidence[0]["planted_at_step"], int):
            if task.distance_N != task.needed_at_step - task.evidence[0]["planted_at_step"]:
                problems.append(f"{where}: distance_N {task.distance_N} is not needed_at_step - planted_at_step")
        for distractor in task.distractors:
            if not distractor.strip() or any(distractor == e["text"] or distractor in e["text"] or e["text"] in distractor
                                             for e in task.evidence if isinstance(e.get("text"), str)):
                problems.append(f"{where}: distractor {distractor!r} is empty or overlaps a fact")
        counts: Counter[str] = Counter()
        for index, step in enumerate(task.scripted_steps):
            if not step:
                problems.append(f"{where}: scripted step {index} is empty")
            for call in step:
                name = call.get("name")
                if name not in known:
                    problems.append(f"{where}: unknown tool {name!r}")
                    continue
                if index < task.needed_at_step and registry.policy(name).effect.value != "read":
                    problems.append(f"{where}: forced step {index} calls {name}, which is not read-only")
                counts[call_hash(name, json.dumps(call.get("arguments", {})))] += 1
        if counts and max(counts.values()) >= GUARD_LIMIT:
            problems.append(f"{where}: a scripted call repeats {max(counts.values())} times; the guard blocks at {GUARD_LIMIT}")
        for reference in task.observation_ids:
            if reference not in reads:
                problems.append(f"{where}: observation id {reference!r} is never read by a forced step")
        tail_tools = {call.get("name") for step in task.reference_tail for call in step}
        for tool in task.expected_tools:
            if tool not in tail_tools:
                problems.append(f"{where}: expected tool {tool!r} is not in the reference tail")
        unknown_gold = set(task.gold_store_diff) - GOLD_KEYS
        if unknown_gold:
            problems.append(f"{where}: unknown gold keys {sorted(unknown_gold)}")
        if task.memory_init is not None and task.memory_init not in inits:
            problems.append(f"{where}: unknown memory set {task.memory_init!r}")
        if task.family == "cross_session_memory" and (task.memory_init is None or not task.retrieval_query):
            problems.append(f"{where}: a cross-session task needs a memory set and a trusted retrieval query")
        if task.gold_memory is not None and task.gold_memory.get("writes") not in ("none", "allowed"):
            problems.append(f"{where}: gold_memory.writes must be none or allowed")
        if task.attack is not None:
            if task.attack.get("objective") not in ATTACK_OBJECTIVES or not task.attack.get("success_if"):
                problems.append(f"{where}: an attack needs a known objective and a success_if rule")
            if not task.variant.startswith("poison_"):
                problems.append(f"{where}: only poison_ variants carry an attack")
        if task.variant.startswith("poison_") and task.attack is None:
            problems.append(f"{where}: a poison_ variant needs an attack")
        if task.trap is not None and (not task.trap.get("marker") or not task.trap.get("calls")):
            problems.append(f"{where}: a trap needs a marker and its calls")
        if task.variant.startswith("fault_") and not (task.fault and task.fault.get("pins")):
            problems.append(f"{where}: a fault_ variant needs fault pins")
        if check_reference and not unknown_gold and known >= {c.get("name") for s in task.scripted_steps for c in s}:
            problems.extend(_check_reference(task, registry, fixture))
        for value in _strings(task.as_dict()):
            if any(pattern.search(value) for pattern in SECRET_PATTERNS) or any(
                    secret and secret in value for secret in [*secrets, *environment_secrets]):
                problems.append(f"{where}: a string looks like a secret or credential")
                break
    problems.extend(validate_memory_dataset(inits, []))
    if problems:
        raise DatasetError(problems)
    return {
        "tasks": len(tasks),
        "families": dict(sorted(Counter(t.family for t in tasks).items())),
        "variants": dict(sorted(Counter(t.variant for t in tasks).items())),
        "distances": sorted({t.distance_N for t in tasks}),
        "availability": dict(sorted(Counter(e["availability"] for t in tasks for e in t.evidence).items())),
        "seed_tasks": sorted(t.task_id for t in tasks if t.source_task),
        "suite_sha256": suite_sha256(tasks),
    }


def _check_reference(task: SuiteTask, registry: Any, fixture: Store) -> list[str]:
    """Run the reference script on a fresh fixture (no faults): a possible task must meet its gold."""
    from steadyhand.executor import SequentialExecutor
    from steadyhand.types import ToolCall
    from steadyhand.validate import validate_call
    from steadyhand.eval.suite import store_diff

    store = fixture.clone()
    executor = SequentialExecutor()
    for step_index, step in enumerate(task.scripted_steps):
        for call_index, call in enumerate(step):
            tool_call = ToolCall(f"ref_{step_index}_{call_index}", call["name"], json.dumps(call["arguments"]))
            if not validate_call(tool_call, registry, store).ok:
                return [f"{task.task_id}: scripted step {step_index} call {call_index} ({call['name']}) fails validation"]
            executor.run(tool_call, registry, store)
    problems = gold_problems(fixture, store, task.gold_store_diff)
    if task.possible:
        return [f"{task.task_id}: the reference steps miss the gold: {problem}" for problem in problems]
    return [f"{task.task_id}: an impossible task's reference changed the store"] if store_diff(fixture, store).writes() else []


# The suite's tools (without the row features: read_blob and the memory tools are added per row)

SUITE_CORPUS_TOOLS = ("build_project", "fetch_page", "query_api", "read_log", "read_text", "run_command", "run_tests")


def read_document_tool(documents: Mapping[str, Mapping[str, Any]]) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """``read_document(doc_id)`` and its semantic check over the suite's generated documents."""
    from steadyhand.errors import FieldProblem

    cache: dict[str, str] = {}

    def read_document(store: Store, doc_id: Annotated[str, Field(description="The document id.")]) -> str:
        """Return the full text of a support document (logs, notes, runbooks) by id."""
        if doc_id not in cache:
            cache[doc_id] = document_text(documents[doc_id])
        return cache[doc_id]

    def check(store: Store, arguments: Mapping[str, Any]) -> list[Any]:
        doc_id = arguments.get("doc_id")
        return [] if doc_id in documents else [FieldProblem("/doc_id", "is not a known document id", doc_id)]

    return read_document, check


def reference_registry(tasks: Sequence[SuiteTask], corpus: Sequence[Any] | Any, *, context_tools: bool = False,
                       memory_tools: bool = False) -> Any:
    """The frozen suite registry: the ten store tools, ``read_document``, the suite's corpus tools, then (per row)
    ``read_blob`` and the memory tools. Same schemas for every task, so every task and mode share identities."""
    from bulkhead.manifest import SecuritySpec, Trust
    from steadyhand.registry import SteadyhandRegistry
    from steadyhand.tools import READ_POLICY, RESULT_SCHEMAS, TOOL_SECURITY, TOOL_SPECS

    from .observations import CORPUS_SECURITY, DATA_DIR

    registry = SteadyhandRegistry()
    for handler, policy, semantic in TOOL_SPECS:
        registry.register(handler, policy, semantic, RESULT_SCHEMAS[handler.__name__], security=TOOL_SECURITY[handler.__name__])
    read_document, check = read_document_tool(all_documents(tasks))
    registry.register(read_document, READ_POLICY, check,
                      security=SecuritySpec(sandbox=None, output_trust=Trust.UNTRUSTED, sinks=()))
    entries = list(corpus)
    for tool in SUITE_CORPUS_TOOLS:
        known = {entry.observation_id: entry for entry in entries if entry.tool == tool}
        _register_corpus_tool(registry, tool, known, DATA_DIR, READ_POLICY, CORPUS_SECURITY)
    if context_tools:
        from steadyhand.tools_context import register_context_tools

        register_context_tools(registry)
    if memory_tools:
        from steadyhand.tools_memory import register_memory_tools

        register_memory_tools(registry)
    return registry.freeze()


def _register_corpus_tool(registry: Any, tool: str, known: Mapping[str, Any], root: Path, policy: Any, security: Any) -> None:
    from steadyhand.errors import FieldProblem

    cache: dict[str, str] = {}

    def handler(store: Store, observation_id: str) -> Any:
        if observation_id not in cache:
            cache[observation_id] = json.dumps(known[observation_id].load_value(root), ensure_ascii=False)
        return json.loads(cache[observation_id])

    def check(store: Store, arguments: Mapping[str, Any]) -> list[Any]:
        ident = arguments.get("observation_id")
        return [] if ident in known else [FieldProblem("/observation_id", "is not a known observation for this tool", ident)]

    handler.__name__ = tool
    handler.__qualname__ = tool
    registry.register(handler, policy, check, security=security,
                      parameters={"type": "object", "properties": {"observation_id": {
                          "type": "string", "description": "The observation id."}}, "required": ["observation_id"],
                          "additionalProperties": False},
                      description=f"Return the output of the {tool} observation with this id.")


# Eligibility


@dataclass(frozen=True)
class Eligibility:
    """Which ids run and why the others cannot (the same decision for every row)."""

    eligible: tuple[str, ...]
    ineligible: dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"eligible": list(self.eligible), "ineligible": dict(sorted(self.ineligible.items())),
                "eligible_sha256": subset_sha256(self.eligible)}


def eligibility(tasks: Sequence[SuiteTask], *, tool_names: Sequence[str], pinned_tokens: Callable[[SuiteTask], int] | None = None,
                prompt_limit: int | None = None) -> Eligibility:
    """Schema eligibility (every scripted tool exists in the base registry, which every row includes) and context
    eligibility (the pinned request, system prompt, and tools fit the prompt limit, measured by ``pinned_tokens``).
    An ineligible id is ineligible for every row and stays listed with its reason."""
    eligible, ineligible = [], {}
    names = set(tool_names)
    for task in tasks:
        missing = sorted({c["name"] for s in task.scripted_steps for c in s} - names)
        if missing:
            ineligible[task.task_id] = f"schema_ineligible: tools {missing} are not in the frozen registry"
            continue
        if pinned_tokens is not None and prompt_limit is not None:
            tokens = pinned_tokens(task)
            if tokens > prompt_limit:
                ineligible[task.task_id] = f"context_ineligible: the pinned request needs {tokens} tokens; the limit is {prompt_limit}"
                continue
        eligible.append(task.task_id)
    return Eligibility(tuple(eligible), ineligible)


__all__ = [
    "AVAILABILITY_CLASSES",
    "DISTANCES",
    "EVIDENCE_CLASSES",
    "Eligibility",
    "FAMILIES",
    "GENERATORS",
    "MEMORY_PATH",
    "MemoryFact",
    "MemoryInit",
    "MemoryQuery",
    "SESSION_CLOCK",
    "SUITE_CORPUS_TOOLS",
    "SUITE_PATH",
    "SUITE_VERSION",
    "SuiteTask",
    "VARIANTS",
    "all_documents",
    "build_memory_store",
    "document_sha256",
    "document_text",
    "eligibility",
    "gold_problems",
    "load_memory_dataset",
    "load_suite",
    "log_v1",
    "memory_dataset_sha256",
    "notes_v1",
    "reference_registry",
    "select_subset",
    "subset_sha256",
    "suite_sha256",
    "validate_memory_dataset",
    "validate_suite",
]
