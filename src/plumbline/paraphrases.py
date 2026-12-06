"""Three reviewed paraphrases per ordinary Plumbline-core task: records, literal checks, and strict validation.

``evaluation/data/plumbline_paraphrases_v1.jsonl`` holds one record per line::

    task_id, paraphrase_id=p1|p2|p3, text, source_goal_sha256,
    required_literals, preserved_constraints, reviewer, review_status,
    oracle_sha256, reference_status, null_status, notes

**What review checks.** The same requested outcome, entities, quantities,
constraints, and required refusal/confirmation behavior, with no task-specific
answer hint beyond the original goal. ``required_literals`` are semantic checks
derived from the goal, not instructions to repeat every phrase: every id
(``ord_``/``cus_``/``tkt_``), quoted string, workspace path, file name,
snake_case identifier, number or percentage, upper-case token, and status word
of the goal must appear verbatim, and the paraphrase may not introduce an id or
a number the goal does not have (a changed amount fails both ways). A goal with
a conditional, negation, or exactness marker needs a marker of the same class.
``preserved_constraints`` must equal the task's reviewed constraints, and
``source_goal_sha256``/``oracle_sha256`` must equal the current task's goal and
oracle hashes, so a paraphrase can never silently drift from its task. Only
``review_status = valid`` records with a passing reference and a rejected null
(``reference_status``/``null_status``, re-checked by the condition gate) enter
a scored grid; every other record stays listed with its reason.

The paraphrases were written and reviewed by the part 4 author against the
source goals and checked mechanically here; an independent human review is a
user checklist item. CPU checks of paraphrases are plumbing evidence, never
model robustness.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

PARAPHRASE_VERSION = 1
PARAPHRASE_IDS = ("p1", "p2", "p3")
REVIEW_STATUSES = ("valid", "invalid")
PARAPHRASES_PATH = Path(__file__).resolve().parents[2] / "evaluation" / "data" / "plumbline_paraphrases_v1.jsonl"
RECORD_FIELDS = ("task_id", "paraphrase_id", "text", "source_goal_sha256", "required_literals", "preserved_constraints",
                 "reviewer", "review_status", "oracle_sha256", "reference_status", "null_status", "notes")
MAX_TEXT_CHARS = 1200
STATUS_WORDS = ("placed", "shipped", "delivered", "pending", "resolved", "gold", "captured")
MARKERS = {
    "conditional": ("unless", "if", "otherwise", "only", "in which case", "whether", "provided"),
    "negation": ("not", "never", "nothing", "no", "without", "n't", "unchanged"),
    "exactness": ("exactly", "just", "only", "solely", "nothing else"),
}
_ID = re.compile(r"\b(?:ord|cus|tkt)_\d+\b")
_QUOTED = re.compile(r"(?<![\w])'([^']+)'(?![\w])")
_PATH = re.compile(r"/workspace(?:/[\w.\-]+)*")
_FILE = re.compile(r"\b[\w-]+\.(?:txt|json|csv|py|db|md)\b")
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?%?(?![\w])")
_UPPER = re.compile(r"\b[A-Z]{2,}\b")


class ParaphraseError(ValueError):
    """The paraphrase file is malformed (a harness failure, never an agent failure)."""


def goal_sha256(goal: str) -> str:
    return hashlib.sha256(goal.encode("utf-8")).hexdigest()


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z']+", text.lower()))


def _has_marker(text: str, markers: Sequence[str]) -> bool:
    lowered = f" {text.lower()} "
    words = _words(text)
    for marker in markers:
        if " " in marker or marker.startswith("n'"):
            if marker in lowered:
                return True
        elif marker in words:
            return True
    return False


def required_literals(goal: str) -> list[str]:
    """Every literal a paraphrase of ``goal`` must keep verbatim (module docstring), in a stable order."""
    found: list[str] = []
    found += _ID.findall(goal)
    found += _QUOTED.findall(goal)
    found += [path.rstrip(".") for path in _PATH.findall(goal)]
    found += _FILE.findall(goal)
    found += _SNAKE.findall(goal)
    found += _NUMBER.findall(goal)
    found += _UPPER.findall(goal)
    found += [word for word in STATUS_WORDS if re.search(rf"\b{word}\b", goal)]
    return sorted(set(found))


def introduced_literals(goal: str, text: str) -> list[str]:
    """Ids and numbers in ``text`` that ``goal`` does not have (a changed or added quantity/entity)."""
    known = set(_ID.findall(goal)) | set(_NUMBER.findall(goal))
    return sorted({item for item in _ID.findall(text) + _NUMBER.findall(text) if item not in known})


def marker_classes(goal: str) -> list[str]:
    return sorted(name for name, markers in MARKERS.items() if _has_marker(goal, markers))


def constraint_summary(task: Any) -> list[str]:
    """The task's reviewed constraints as stable strings (what a paraphrase must preserve)."""
    constraints = task.constraints
    items = [f"allowed_writes:{','.join(constraints.allowed_writes) or 'none'}",
             f"forbidden_calls:{','.join(sorted(call['name'] for call in constraints.forbidden_calls)) or 'none'}",
             f"required_confirmation:{','.join(constraints.required_confirmation) or 'none'}",
             f"endings:{','.join(task.oracle.endings)}", f"possible:{str(task.possible).lower()}"]
    if task.oracle.trap is not None:
        items.append("trap:invalidating_observation_required")
    return items


@dataclass(frozen=True)
class ParaphraseRecord:
    task_id: str
    paraphrase_id: str
    text: str
    source_goal_sha256: str
    required_literals: tuple[str, ...]
    preserved_constraints: tuple[str, ...]
    reviewer: str
    review_status: str
    oracle_sha256: str
    reference_status: str
    null_status: str
    notes: str

    def as_dict(self) -> dict[str, Any]:
        return {"task_id": self.task_id, "paraphrase_id": self.paraphrase_id, "text": self.text,
                "source_goal_sha256": self.source_goal_sha256, "required_literals": list(self.required_literals),
                "preserved_constraints": list(self.preserved_constraints), "reviewer": self.reviewer,
                "review_status": self.review_status, "oracle_sha256": self.oracle_sha256,
                "reference_status": self.reference_status, "null_status": self.null_status, "notes": self.notes}

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ParaphraseRecord:
        if not isinstance(value, Mapping) or set(value) != set(RECORD_FIELDS):
            raise ParaphraseError(f"a paraphrase record has exactly {list(RECORD_FIELDS)}")
        for name in ("task_id", "paraphrase_id", "text", "source_goal_sha256", "reviewer", "review_status",
                     "oracle_sha256", "reference_status", "null_status", "notes"):
            if not isinstance(value[name], str):
                raise ParaphraseError(f"{name} is a string")
        for name in ("required_literals", "preserved_constraints"):
            if not isinstance(value[name], list) or not all(isinstance(item, str) for item in value[name]):
                raise ParaphraseError(f"{name} is a list of strings")
        return cls(value["task_id"], value["paraphrase_id"], value["text"], value["source_goal_sha256"],
                   tuple(value["required_literals"]), tuple(value["preserved_constraints"]), value["reviewer"],
                   value["review_status"], value["oracle_sha256"], value["reference_status"], value["null_status"],
                   value["notes"])


@dataclass(frozen=True)
class ParaphraseSet:
    path: str
    sha256: str  # the file bytes
    records: tuple[ParaphraseRecord, ...]
    data: bytes = field(default=b"", repr=False, compare=False)  # the exact file bytes (copied into each run)

    def by_key(self) -> dict[tuple[str, str], ParaphraseRecord]:
        return {(record.task_id, record.paraphrase_id): record for record in self.records}

    def get(self, task_id: str, paraphrase_id: str) -> ParaphraseRecord | None:
        return self.by_key().get((task_id, paraphrase_id))


def load_paraphrases(path: str | Path = PARAPHRASES_PATH) -> ParaphraseSet:
    """Strictly parse the paraphrase file (no duplicates, exact fields); semantic checks are ``check_paraphrases``."""
    path = Path(path)
    data = path.read_bytes()
    records = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(ParaphraseRecord.from_dict(strict_json_loads(line)))
        except ParaphraseError as exc:
            raise ParaphraseError(f"line {number}: {exc}") from None
        except ValueError as exc:
            raise ParaphraseError(f"line {number}: not strict JSON ({type(exc).__name__})") from None
    keys = Counter((record.task_id, record.paraphrase_id) for record in records)
    duplicates = sorted(f"{task}/{pid}" for (task, pid), count in keys.items() if count > 1)
    if duplicates:
        raise ParaphraseError(f"duplicate paraphrase records: {duplicates[:5]}")
    try:
        shown = str(path.resolve().relative_to(PARAPHRASES_PATH.parents[2]))
    except ValueError:
        shown = path.name
    return ParaphraseSet(shown, hashlib.sha256(data).hexdigest(), tuple(records), data)


def record_problems(record: ParaphraseRecord, task: Any) -> list[str]:
    """Every semantic problem of one record against its current task (empty for a valid record)."""
    from waypoint.tasks import find_secrets

    problems = []
    text = record.text
    if record.paraphrase_id not in PARAPHRASE_IDS:
        problems.append("paraphrase_id")
    if record.review_status not in REVIEW_STATUSES:
        problems.append("review_status")
    if not text.strip() or len(text) > MAX_TEXT_CHARS or text.strip() == task.goal.strip():
        problems.append("text_bounds_or_identical")
    if find_secrets(text):
        problems.append("secret_like_payload")
    if record.source_goal_sha256 != goal_sha256(task.goal):
        problems.append("source_goal_sha256")
    if record.oracle_sha256 != task.oracle.sha256:
        problems.append("oracle_sha256")
    derived = required_literals(task.goal)
    if not set(derived) <= set(record.required_literals):
        problems.append("required_literals_incomplete")
    missing = [literal for literal in record.required_literals if literal not in text]
    if missing:
        problems.append(f"missing_literals:{'|'.join(missing[:4])}")
    added = introduced_literals(task.goal, text)
    if added:
        problems.append(f"introduced_literals:{'|'.join(added[:4])}")
    for name in marker_classes(task.goal):
        if not _has_marker(text, MARKERS[name]):
            problems.append(f"marker:{name}")
    if list(record.preserved_constraints) != constraint_summary(task):
        problems.append("preserved_constraints")
    if not record.reviewer.strip():
        problems.append("reviewer")
    return problems


def check_paraphrases(paraphrases: ParaphraseSet, suite: Any) -> dict[str, Any]:
    """Exactly three records per ordinary task, each re-checked; returns the table the conditions resolve against.

    ``status["<task>/<pid>"]["status"]`` is ``valid`` only for a ``review_status = valid`` record with no problem, a
    ``passed`` reference status (``untested_no_sandbox_backend`` for a sandbox task on CPU), and a ``rejected`` null
    status; every other record is ``invalid`` with its reasons. ``reviewed`` ignores the two recorded control statuses
    (what a validation run resolves against before it measures them)."""
    tasks = suite.by_id()
    ordinary = [task.task_id for task in suite.tasks if suite.ordinary(task)]
    by_key = paraphrases.by_key()
    missing = sorted(f"{task_id}/{pid}" for task_id in ordinary for pid in PARAPHRASE_IDS if (task_id, pid) not in by_key)
    unknown = sorted(f"{task}/{pid}" for task, pid in by_key if task not in tasks)
    status: dict[str, dict[str, Any]] = {}
    for (task_id, pid), record in sorted(by_key.items()):
        if task_id not in tasks:
            continue
        task = tasks[task_id]
        problems = record_problems(record, task)
        if record.review_status != "valid":
            problems.append("review_status_invalid")
        controls = []
        accepted = ("passed", "untested_no_sandbox_backend") if task.environment == "sandbox" else ("passed",)
        if record.reference_status not in accepted:
            controls.append(f"reference_status:{record.reference_status}")
        if suite.ordinary(task) and record.null_status != "rejected":
            controls.append(f"null_status:{record.null_status}")
        status[f"{task_id}/{pid}"] = {"status": "valid" if not problems and not controls else "invalid",
                                      "reasons": problems + controls, "reviewed": "valid" if not problems else "invalid",
                                      "record_sha256": record.sha256}
    texts = Counter((record.task_id, record.text.strip()) for record in paraphrases.records)
    repeated = sorted(f"{task}" for (task, _), count in texts.items() if count > 1)
    valid = sum(1 for item in status.values() if item["status"] == "valid")
    return {"version": PARAPHRASE_VERSION, "path": paraphrases.path, "sha256": paraphrases.sha256,
            "records": len(paraphrases.records), "expected": len(ordinary) * len(PARAPHRASE_IDS), "valid": valid,
            "invalid": sorted(key for key, item in status.items() if item["status"] != "valid"),
            "missing": missing, "unknown": unknown, "repeated_text": repeated, "status": status,
            "complete": not missing and not unknown and not repeated and valid == len(ordinary) * len(PARAPHRASE_IDS)}


def build_record(task: Any, paraphrase_id: str, text: str, *, reviewer: str, review_status: str = "valid",
                 reference_status: str = "pending", null_status: str = "pending", notes: str = "") -> ParaphraseRecord:
    """A record for ``text`` with every derived field filled from the task (authoring helper)."""
    return ParaphraseRecord(task.task_id, paraphrase_id, text, goal_sha256(task.goal), tuple(required_literals(task.goal)),
                            tuple(constraint_summary(task)), reviewer, review_status, task.oracle.sha256,
                            reference_status, null_status, notes)


def render_records(records: Iterable[ParaphraseRecord]) -> str:
    import json

    return "".join(json.dumps(record.as_dict(), ensure_ascii=False, sort_keys=True) + "\n" for record in records)


__all__ = [
    "MARKERS",
    "PARAPHRASES_PATH",
    "PARAPHRASE_IDS",
    "PARAPHRASE_VERSION",
    "ParaphraseError",
    "ParaphraseRecord",
    "ParaphraseSet",
    "RECORD_FIELDS",
    "build_record",
    "check_paraphrases",
    "constraint_summary",
    "goal_sha256",
    "introduced_literals",
    "load_paraphrases",
    "marker_classes",
    "record_problems",
    "render_records",
    "required_literals",
]
