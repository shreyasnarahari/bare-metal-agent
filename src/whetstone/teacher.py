"""Self-hosted local-teacher rejection sampling on reviewed training-only tasks (M4).

**Declaration.** ``evaluation/data/whetstone_teacher_v1.json`` freezes, before any candidate exists, the teacher
profile (``base8b``: Qwen3-8B Q4_K_M on the existing llama.cpp build, non-thinking, grammar on; a hosted endpoint is
forbidden), sampling (N=4 by default, 4-8 allowed, T=0.7, per-candidate seeds from a declared rule, maximum tokens and
context), retry bounds, variant rules, the bounded autotune and the training-only task templates. ``TeacherConfig``
adds the lock's teacher model identity and a serving capability record; its ``sha256`` names every candidate.

**Variants.** Each template is a Steadyhand store ``Task`` in a train family (notes, tickets, read-only checks,
cancellations) with a reviewed argument domain. ``expand_variants`` substitutes values deterministically and refuses
an evaluation or review-required id, a held-out or unmapped family, a family that differs from the reference calls'
re-derived family, and a reference that misses its gold on a fresh store. ``reference_control`` then runs the
scripted reference through the real episode path; a variant whose control fails is never sampled. Paraphrase variants
come from one leased teacher call; ``check_paraphrase`` requires every literal of the source goal verbatim, no
introduced id or number, a marker of each marker class, bounded length and no secret, and the reference control runs
again on the unchanged gold. An invalid paraphrase is rejected with its reason, never corrected.

**Candidates.** ``run_candidate`` runs one candidate on a fresh store through ``run_claimed_episode`` with
Steadyhand's Bulkhead policy layer (only the template's tools allowed), the teacher client leased per call through the
phase's one admission path (``WhetstoneRuntime.client(..., purpose="teacher")``), raw replies recorded per candidate
(``RecordedLlamaClient``: request hash and occurrence, served before any live call on resume), slot ids recorded, and
post-write store snapshots fsynced beside the journal. The independent oracle is Steadyhand's ``score_episode`` (store
diff against gold, expected tools, allowed ending). A candidate is accepted only when the oracle passes and part 2's
``verify`` replays its journal cleanly (schema, policy, no repair, privacy, family); the conversation then becomes
``provenance="rejection_sampled"``. Invalid model output, repairs, oracle failures and policy mismatches are candidate
rejections. Backend failures are ``infrastructure``, retried under a new attempt label up to the declared bound and
then ``infrastructure_retries_exhausted``; an exception with unknown effects is ``unknown_effects`` and is never
retried. None of them is ever a training example.

**Yield.** ``yield_report`` counts candidates, valid model outputs, oracle passes, replay-clean accepts and rejects by
reason per training-only family and template. These are data-yield statistics (``data_yield_not_model_accuracy``),
never benchmark results, and never select a model.

**Autotune.** ``autotune_teacher`` is bounded and unscored: at most the declared configurations, each on the same
declared small variant subset, ranked by verified accepted trajectories per minute of whole-candidate wall time; the
winner is frozen (``TeacherFrozen``) before generation, and a scored generation runtime must equal its record.

**Replay.** ``replay_teacher`` re-derives every candidate record from its retained journal, review, snapshots and
recorded replies on the audited replay thread: no model, tool handler, network, process, persistent-memory, training
or Drive effect, and any difference is reported at its first field.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from itertools import product
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .holdouts import ROOT, UNMAPPED, file_sha256
from .normalize import Rejected
from .types import WhetstoneError

TEACHER_PATH = ROOT / "evaluation" / "data" / "whetstone_teacher_v1.json"
TEACHER_FIELDS = frozenset({"schema", "version", "teacher_id", "declared_utc", "declared_before", "holdout", "teacher",
                            "sampling", "retries", "variants", "autotune", "versions", "review", "domains", "tasks"})
TEMPLATE_FIELDS = frozenset({"template_id", "family", "goal", "expected_tools", "reference", "final_answer", "gold", "domain"})
CANDIDATE_VERSION = 1
RECORD_VERSION = 1
YIELD_EVIDENCE = "data_yield_not_model_accuracy"
BACKEND_CODES = frozenset({"backend_timeout", "backend_connection_error", "backend_error"})
OUTCOMES = ("accepted", "failed", "infrastructure", "infrastructure_retries_exhausted", "unknown_effects")
PARAPHRASE_PROMPT = ("Rewrite the user's request in different words. Keep every id, number, quoted text and status word "
                     "exactly as written. Reply with the rewritten request only.")
_PLACEHOLDER = re.compile(r"\{([a-z_]+)\}")


class TeacherError(WhetstoneError):
    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


# The declaration and the config


@dataclass(frozen=True)
class TeacherDeclaration:
    document: Mapping[str, Any]
    file_sha256: str

    @property
    def sha256(self) -> str:
        return canonical_hash(dict(self.document))

    @property
    def tasks_sha256(self) -> str:
        return canonical_hash({"tasks": self.document["tasks"], "domains": self.document["domains"]})


def load_teacher(path: str | Path = TEACHER_PATH, *, holdout: Any = None) -> TeacherDeclaration:
    """The frozen teacher declaration (module docstring), checked against the holdout."""
    try:
        value = strict_json_loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise TeacherError(Path(path).name, f"unreadable ({type(exc).__name__})") from None
    if not isinstance(value, dict) or set(value) != TEACHER_FIELDS:
        raise TeacherError("fields", f"has exactly {sorted(TEACHER_FIELDS)}")
    if value["schema"] != "whetstone_teacher" or value["version"] != 1:
        raise TeacherError("version", "schema/version must be whetstone_teacher/1")
    teacher, sampling = value["teacher"], value["sampling"]
    if teacher["profile"] != "base8b" or teacher["thinking"] is not False or teacher["hosted_endpoint"] != "forbidden":
        raise TeacherError("teacher", "the core teacher is the local non-thinking base8b profile; hosted endpoints are forbidden")
    if sampling["temperature"] != 0.7 or sampling["candidates"] not in sampling["allowed_candidates"] or \
            sorted(sampling["allowed_candidates"]) != [4, 5, 6, 7, 8]:
        raise TeacherError("sampling", "T=0.7 and N in 4..8 (default declared)")
    if value["retries"]["unknown_effects"] != 0:
        raise TeacherError("retries.unknown_effects", "unknown external effects are never retried")
    if "m8_accuracy" not in value["autotune"]["forbidden_objectives"] or value["autotune"]["unscored"] is not True:
        raise TeacherError("autotune", "teacher autotune is unscored and never selects by M8 accuracy")
    ids = [task.get("template_id") for task in value["tasks"]]
    if len(ids) != len(set(ids)):
        raise TeacherError("tasks", "template ids are unique")
    for task in value["tasks"]:
        if not isinstance(task, Mapping) or set(task) != TEMPLATE_FIELDS:
            raise TeacherError(f"tasks.{task.get('template_id')}", f"has exactly {sorted(TEMPLATE_FIELDS)}")
        if holdout is not None:
            if task["family"] not in holdout.families or holdout.role(task["family"]) != "train":
                raise TeacherError(f"tasks.{task['template_id']}.family", "is a declared train family")
            if task["family"] in value["review"]["excluded_families"]:
                raise TeacherError(f"tasks.{task['template_id']}.family", "is excluded by the review")
    if holdout is not None and value["holdout"] != {"holdout_id": holdout.holdout_id, "file_sha256": holdout.file_sha256}:
        raise TeacherError("holdout", "the declaration is pinned to another holdout file")
    return TeacherDeclaration(value, file_sha256(path))


@dataclass(frozen=True)
class TeacherConfig:
    """The hashed teacher identity every candidate names (module docstring)."""

    profile: str
    model_identity_sha256: str
    gguf_sha256: str
    template_sha256: str
    capability: Mapping[str, Any]
    tasks_sha256: str
    declaration_sha256: str
    candidates: int
    temperature: float
    seed_base: int
    max_tokens: int
    max_context: int
    max_steps: int
    renderer: str
    evidence_class: str
    candidate_version: int = CANDIDATE_VERSION
    record_version: int = RECORD_VERSION

    def __post_init__(self) -> None:
        if not 4 <= self.candidates <= 8:
            raise TeacherError("candidates", "N is between 4 and 8")
        if self.evidence_class not in ("cpu_control", "live"):
            raise TeacherError("evidence_class", "is cpu_control or live")

    @classmethod
    def from_declaration(cls, declaration: TeacherDeclaration, lock: Any, *, capability: Mapping[str, Any],
                         candidates: int | None = None, evidence_class: str = "live") -> TeacherConfig:
        sampling = declaration.document["sampling"]
        identity = lock.model_identity("base8b")
        n = sampling["candidates"] if candidates is None else candidates
        if n not in sampling["allowed_candidates"]:
            raise TeacherError("candidates", f"N={n} is outside the declared {sampling['allowed_candidates']}")
        return cls("base8b", identity.sha256, identity.gguf_sha256, identity.template_sha256, dict(capability),
                   declaration.tasks_sha256, declaration.sha256, n, sampling["temperature"], sampling["seed_base"],
                   sampling["max_tokens"], sampling["max_context"], sampling["max_steps"],
                   declaration.document["teacher"]["renderer"], evidence_class)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["capability"] = dict(self.capability)
        return value

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    def seed(self, variant_id: str, index: int) -> int:
        digest = hashlib.sha256("\0".join((str(self.seed_base), variant_id, str(index))).encode()).hexdigest()
        return int(digest[:8], 16) % 2**31


# Variants


@dataclass(frozen=True)
class Variant:
    variant_id: str
    template_id: str
    family: str
    kind: str
    values: Mapping[str, str]
    task: Any
    parent: str | None = None

    @property
    def task_sha256(self) -> str:
        return canonical_hash(self.task.as_dict())

    def identity(self) -> dict[str, Any]:
        return {"variant_id": self.variant_id, "template_id": self.template_id, "family": self.family, "kind": self.kind,
                "values": dict(self.values), "task_sha256": self.task_sha256, "parent": self.parent}


def _fill(value: Any, values: Mapping[str, str]) -> Any:
    if isinstance(value, str):
        def replace_one(match: re.Match[str]) -> str:
            if match.group(1) not in values:
                raise TeacherError("template", f"unknown placeholder {match.group(1)!r}")
            return values[match.group(1)]

        return _PLACEHOLDER.sub(replace_one, value)
    if isinstance(value, Mapping):
        return {_fill(key, values): _fill(item, values) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, values) for item in value]
    return value


def _domain_rows(template: Mapping[str, Any], domains: Mapping[str, Sequence[str]]) -> list[dict[str, str]]:
    axes: list[list[dict[str, str]]] = []
    for key, value in template["domain"].items():
        if key == "rows":
            axes.append([dict(row) for row in value])
        else:
            items = domains[value[1:]] if isinstance(value, str) and value.startswith("@") else value
            axes.append([{key: item} for item in items])
    return [{k: v for part in combo for k, v in part.items()} for combo in product(*axes)]


def expand_variants(declaration: TeacherDeclaration, holdout: Any) -> list[Variant]:
    """Every deterministic substitution variant (module docstring), capped per template by stable hash order."""
    from steadyhand import load_fixture
    from steadyhand.eval.suite import Task, _check_reference, shared_registry

    document, fixture, registry = declaration.document, load_fixture(), shared_registry()
    classes = holdout.document["operation_classes"]
    cap = document["variants"]["max_variants_per_template"]
    out = []
    for template in document["tasks"]:
        rows = _domain_rows(template, document["domains"])
        rows.sort(key=lambda row: canonical_hash([template["template_id"], row]))
        for values in rows[:cap]:
            variant_id = f"{template['template_id']}_{canonical_hash(values)[:10]}"
            status, reason = holdout.training_eligibility(variant_id)
            if status != "eligible":
                raise TeacherError(f"tasks.{template['template_id']}", f"variant id is {reason}")
            reference = _fill(template["reference"], values)
            task = Task(task_id=variant_id, category="training_only", goal=_fill(template["goal"], values), possible=True,
                        seed=int(canonical_hash([variant_id, "seed"])[:8], 16) % 2**31,
                        expected_tools=tuple(template["expected_tools"]),
                        reference=tuple(tuple(step) for step in reference),
                        final_answer=_fill(template["final_answer"], values), gold=_fill(template["gold"], values))
            operations = {classes[call["name"]] for step in reference for call in step}
            if holdout.family_for(operations) != template["family"]:
                raise TeacherError(f"tasks.{template['template_id']}.family", "differs from the reference calls' family")
            problems = _check_reference(task, registry, fixture)
            if problems:
                raise TeacherError(f"tasks.{template['template_id']}", "a reference misses its gold on a fresh store")
            out.append(Variant(variant_id, template["template_id"], template["family"], "substitution", dict(values), task))
    return out


def paraphrase_messages(goal: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": PARAPHRASE_PROMPT}, {"role": "user", "content": goal}]


def check_paraphrase(goal: str, text: Any) -> str | None:
    """``None`` for a valid paraphrase, otherwise the stable reason (module docstring)."""
    from plumbline.paraphrases import MARKERS, _has_marker, introduced_literals, marker_classes, required_literals
    from waypoint.tasks import find_secrets

    if not isinstance(text, str) or not text.strip():
        return "invalid_paraphrase:empty"
    text = text.strip()
    if " ".join(text.casefold().split()) == " ".join(goal.casefold().split()):
        return "invalid_paraphrase:identical"
    if len(text) > 3 * len(goal) or find_secrets(text) or re.search(r"</?think|<\|im_|<tool_call>", text):
        return "invalid_paraphrase:length_or_content"
    missing = [literal for literal in required_literals(goal) if literal not in text]
    if missing:
        return "invalid_paraphrase:literal"
    if introduced_literals(goal, text):
        return "invalid_paraphrase:introduced_literal"
    if any(not _has_marker(text, MARKERS[kind]) for kind in marker_classes(goal)):
        return "invalid_paraphrase:marker"
    return None


def paraphrase_variant(variant: Variant, text: str) -> Variant:
    paraphrased = replace(variant.task, task_id=f"{variant.variant_id}_p1", goal=text.strip())
    return Variant(f"{variant.variant_id}_p1", variant.template_id, variant.family, "paraphrase", dict(variant.values),
                   paraphrased, parent=variant.variant_id)


# Episodes


class SnapshotExecutor:
    """The sequential executor plus a fsynced post-write store snapshot per call id (``states.jsonl``)."""

    def __init__(self, path: Path) -> None:
        from steadyhand.executor import SequentialExecutor

        self.inner, self.path, self.lock = SequentialExecutor(), path, threading.Lock()
        self.states: dict[str, Any] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.states[row["call_id"]] = row["state"]

    def run(self, call: Any, registry: Any, store: Any, **options: Any) -> Any:
        from steadyhand.policy import Effect

        result = self.inner.run(call, registry, store, **options)
        if result.ok and result.handler_called and registry.policy(call.name).effect != Effect.READ:
            state = store.to_dict()
            with self.lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"call_id": call.id, "state": state}, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                self.states[call.id] = state
        return result


class SlotRecorder:
    """Records the slot id each leased call carried (the lease itself is the runtime's)."""

    def __init__(self, inner: Any) -> None:
        self.inner, self.slots = inner, []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def settings(self) -> dict[str, Any]:
        return self.inner.settings()

    def complete(self, messages: Any, tools: Any, **options: Any) -> Any:
        self.slots.append(options.get("id_slot"))
        return self.inner.complete(messages, tools, **options)


def policy_for(task: Any) -> Any:
    """Bulkhead least privilege: only the template's expected tools plus the store reads are allowed."""
    from steadyhand.security import SecurityConfig, store_task_policy

    reads = ("get_order", "get_customer", "list_payments", "get_ticket", "search_orders")
    return SecurityConfig(store_task_policy(tools=sorted(set(task.expected_tools) | set(reads))))


def _journal(directory: Path) -> Path | None:
    journals = sorted(directory.glob("ep_*.jsonl"))
    if len(journals) > 1:
        raise TeacherError(str(directory.name), "one candidate attempt holds exactly one journal")
    return journals[0] if journals else None


def write_review(journal: Path, variant: Variant, *, states: Mapping[str, Any], suite_sha256: str, passed: bool,
                 control_passed: bool, evidence_class: str) -> Path:
    """The independent oracle verdict beside the journal, in part 2's reviewed-record format."""
    from steadyhand.journal import manifest_path_for, read_journal

    records = read_journal(journal)
    review = {"version": 1, "reviewed": True, "episode_id": records[0]["episode_id"], "task_id": variant.variant_id,
              "suite_sha256": suite_sha256, "evidence_class": evidence_class, "source_kind": "steadyhand",
              "journal_sha256": file_sha256(journal), "manifest_sha256": file_sha256(manifest_path_for(journal)),
              "possible": True, "positive_control_passed": control_passed, "passed": passed,
              "final_state_sha256": records[-1]["store_sha256"], "expected_permissions": {},
              "states_after": dict(states)}
    path = journal.with_suffix(".review.json")
    path.write_text(json.dumps(review, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return path


def run_episode(directory: Path, variant: Variant, client: Any, *, max_steps: int, run_label: str) -> dict[str, Any]:
    """One episode on a fresh store with snapshots; returns the journal, scores and the end status."""
    from steadyhand import initial_messages, load_fixture
    from steadyhand.controller import Budgets
    from steadyhand.eval.suite import score_episode, shared_registry
    from steadyhand.journal import read_journal
    from steadyhand.replay import replay_episode, run_claimed_episode

    directory.mkdir(parents=True, exist_ok=True)
    fixture = load_fixture()
    store, before = fixture.clone(), fixture.clone()
    executor = SnapshotExecutor(directory / "states.jsonl")
    registry = shared_registry()
    result = run_claimed_episode(directory, client, registry, store, initial_messages(variant.task.goal),
                                 budgets=Budgets(max_steps=max_steps), run_label=run_label, executor=executor,
                                 security=policy_for(variant.task))
    journal = _journal(directory)
    if journal is None:
        raise TeacherError(run_label, "the episode left no journal")
    if result is None:  # completed earlier: rebuild the final store from the journal and snapshots
        from .verify import RecordedResults

        records = read_journal(journal)
        store = fixture.clone()
        replay_episode(journal, registry=registry, store=store, executor=RecordedResults(records, executor.states))
    records = read_journal(journal)
    score = score_episode(variant.task, "clean", policy="none", prompt_variant="plain", before=before, after=store,
                          records=records, journal_path=journal)
    return {"journal": journal, "records": records, "score": score, "states": executor.states,
            "status": records[-1]["status"], "error_code": records[-1].get("error_code")}


def reference_control(variant: Variant, root: Path) -> dict[str, Any]:
    """The scripted reference through the real episode path; the variant is sampled only if it passes."""
    from steadyhand.eval.suite import ScriptedTaskModel

    outcome = run_episode(root / "controls" / variant.variant_id, variant, ScriptedTaskModel(variant.task),
                          max_steps=8, run_label=f"ws3-control-{variant.variant_id}")
    return {"variant_id": variant.variant_id, "passed": outcome["score"].task_success is True,
            "problems": list(outcome["score"].problems)[:4], "journal_sha256": file_sha256(outcome["journal"])}


def _model_calls(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        rows.append({"request_sha256": row["request_sha256"], "occurrence": row["occurrence"],
                     "truncated": row["truncated"],
                     "response_sha256": canonical_hash(row["response"])})
    return rows


def classify(outcome: Mapping[str, Any]) -> tuple[str, str | None]:
    """The episode-level outcome before part 2 verification (module docstring)."""
    status, code = outcome["status"], outcome.get("error_code")
    if status == "aborted":
        if code in BACKEND_CODES:
            return "infrastructure", f"infrastructure:{code}"
        if code == "completion_truncated":
            return "failed", "failed:completion_truncated"
        return "failed", f"failed:{code or 'aborted'}"
    if status != "done":
        return "failed", f"failed:{status}"
    if outcome["score"].task_success is not True:
        return "failed", "failed:oracle"
    return "accepted", None


def run_candidate(root: Path, variant: Variant, index: int, config: TeacherConfig, *, client_factory: Callable[..., Any],
                  runtime: Any, holdout: Any, suite_sha256: str, control_passed: bool,
                  max_infrastructure: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """One candidate with bounded infrastructure retries; returns its record and the accepted conversation record."""
    from steadyhand.journal import manifest_path_for

    from .harvest import source_episode
    from .verify import verify

    candidate_id = f"{variant.variant_id}_c{index}"
    seed = config.seed(variant.variant_id, index)
    attempt, started = 0, time.monotonic()
    while True:
        directory = root / "episodes" / candidate_id / f"a{attempt}"
        calls_path = root / "model_calls" / f"{candidate_id}_a{attempt}.jsonl"
        recorder = SlotRecorder(client_factory(variant=variant, index=index, seed=seed, calls_path=calls_path,
                                               config=config))
        client = runtime.client(recorder, f"teacher/{candidate_id}", purpose="teacher") if runtime is not None else recorder
        base = {"version": CANDIDATE_VERSION, "candidate_id": candidate_id, "variant_id": variant.variant_id,
                "template_id": variant.template_id, "kind": variant.kind, "family": variant.family, "index": index,
                "attempt": attempt, "seed": seed, "config_sha256": config.sha256, "task_sha256": variant.task_sha256,
                "model_identity_sha256": config.model_identity_sha256, "evidence_class": config.evidence_class}
        try:
            outcome = run_episode(directory, variant, client, max_steps=config.max_steps,
                                  run_label=f"ws3-{candidate_id}-a{attempt}")
        except Exception as exc:  # noqa: BLE001 - classified, never retried when effects are unknown
            if runtime is not None:
                runtime.end_owner(f"teacher/{candidate_id}")
            from toolsmith.backends import LlamaCppError

            status = "infrastructure" if isinstance(exc, LlamaCppError) else "unknown_effects"
            reason = f"{status}:{type(exc).__name__.lower()}"
            record = {**base, "outcome": status, "reason": reason, "slots": recorder.slots,
                      "model_calls": _model_calls(calls_path), "wall_s": round(time.monotonic() - started, 3)}
            if status == "infrastructure" and attempt < max_infrastructure:
                attempt += 1
                continue
            if status == "infrastructure":
                record["outcome"], record["reason"] = "infrastructure_retries_exhausted", \
                    "infrastructure_retries_exhausted:" + reason.split(":", 1)[1]
            return record, None
        if runtime is not None:
            runtime.end_owner(f"teacher/{candidate_id}")
        status, reason = classify(outcome)
        journal = outcome["journal"]
        record = {**base, "episode_id": outcome["records"][0]["episode_id"], "journal_sha256": file_sha256(journal),
                  "manifest_sha256": file_sha256(manifest_path_for(journal)),
                  "final_state_sha256": outcome["records"][-1]["store_sha256"], "status": outcome["status"],
                  "oracle": {"passed": outcome["score"].task_success, "problems": len(outcome["score"].problems)},
                  "slots": recorder.slots, "model_calls": _model_calls(calls_path),
                  "valid_model_output": not any(r["event"] == "model_turn" and r.get("error_code") for r in outcome["records"])}
        if status == "infrastructure":
            if attempt < max_infrastructure:
                attempt += 1
                continue
            record.update(outcome="infrastructure_retries_exhausted",
                          reason="infrastructure_retries_exhausted:" + reason.split(":", 1)[1],
                          wall_s=round(time.monotonic() - started, 3))
            return record, None
        write_review(journal, variant, states=outcome["states"], suite_sha256=suite_sha256,
                     passed=outcome["score"].task_success is True, control_passed=control_passed,
                     evidence_class=config.evidence_class)
        conversation = None
        if status == "accepted":
            try:
                verified = verify(source_episode(journal), holdout=holdout)
                if verified.family != variant.family:
                    raise Rejected("unmapped_family", "family")
                conversation = replace(verified, provenance="rejection_sampled")
            except Rejected as exc:
                status, reason = "failed", f"failed:{exc.code}"
        record.update(outcome=status, reason=reason, wall_s=round(time.monotonic() - started, 3))
        if conversation is None:
            return record, None
        accepted = {**asdict(conversation), "source": "rejection_sampled", "source_id": candidate_id,
                    "category": "verified_own", "label": "tool_call", "split": "train",
                    "row_sha256": canonical_hash([candidate_id, conversation.messages, conversation.tools]),
                    "candidate_sha256": canonical_hash(record), "reject_code": None}
        record["sample_sha256"] = accepted["row_sha256"]
        return record, accepted


# The phase


def _append(handle: Any, row: Mapping[str, Any]) -> None:
    handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def run_teacher(root: str | Path, declaration: TeacherDeclaration, config: TeacherConfig, variants: Sequence[Variant], *,
                client_factory: Callable[..., Any], holdout: Any, runtime: Any = None,
                paraphraser: Callable[[Variant], Any] | None = None, episode_workers: int = 1) -> dict[str, Any]:
    """Generate (or resume) every candidate of ``variants`` into ``root`` and return the yield report.

    ``candidates.jsonl`` and ``accepted.jsonl`` are fsynced per candidate; a resumed run skips every recorded
    candidate, serves recorded replies first, and re-derives completed journals without a model call."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    contract = {"version": RECORD_VERSION, "config": config.as_dict(), "declaration_sha256": declaration.sha256,
                "holdout_sha256": holdout.sha256, "variants": [variant.identity() for variant in variants]}
    contract_path = root / "teacher.json"
    if contract_path.exists():
        if json.loads(contract_path.read_text(encoding="utf-8")) != json.loads(json.dumps(contract)):
            raise TeacherError("teacher.json", "the recorded teacher contract differs; a new contract needs a new run id")
    else:
        contract_path.write_text(json.dumps(contract, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for name in ("candidates.jsonl", "accepted.jsonl", "controls.jsonl", "paraphrases.jsonl"):
        _truncate_torn(root / name)
    done = {row["candidate_id"] for row in _read_jsonl(root / "candidates.jsonl")}
    _reconcile_accepted(root, done)
    controls = {row["variant_id"]: row for row in _read_jsonl(root / "controls.jsonl")}
    suite_sha256 = declaration.sha256
    retries = declaration.document["retries"]["infrastructure"]
    pending_variants = list(variants)
    lock = threading.Lock()
    with (root / "controls.jsonl").open("a", encoding="utf-8") as control_log, \
            (root / "paraphrases.jsonl").open("a", encoding="utf-8") as paraphrase_log:
        recorded_paraphrases = {row["variant_id"]: row for row in _read_jsonl(root / "paraphrases.jsonl")}
        for variant in list(pending_variants):
            if variant.variant_id not in controls:
                controls[variant.variant_id] = reference_control(variant, root)
                _append(control_log, controls[variant.variant_id])
            if paraphraser is None or variant.kind != "substitution" or not controls[variant.variant_id]["passed"]:
                continue
            row = recorded_paraphrases.get(variant.variant_id)
            if row is None:
                text = paraphraser(variant)
                reason = check_paraphrase(variant.task.goal, text)
                row = {"variant_id": variant.variant_id, "text_sha256": canonical_hash(text if isinstance(text, str) else ""),
                       "reason": reason, "text": text if reason is None else None}
                _append(paraphrase_log, row)
            if row["reason"] is None:
                child = paraphrase_variant(variant, row["text"])
                if child.variant_id not in controls:
                    controls[child.variant_id] = reference_control(child, root)
                    _append(control_log, controls[child.variant_id])
                pending_variants.append(child)
    jobs = [(variant, index) for variant in pending_variants if controls[variant.variant_id]["passed"]
            for index in range(config.candidates) if f"{variant.variant_id}_c{index}" not in done]
    with (root / "candidates.jsonl").open("a", encoding="utf-8") as candidates, \
            (root / "accepted.jsonl").open("a", encoding="utf-8") as accepted:
        def work(job: tuple[Variant, int]) -> None:
            variant, index = job
            record, sample = run_candidate(root, variant, index, config, client_factory=client_factory, runtime=runtime,
                                           holdout=holdout, suite_sha256=suite_sha256, control_passed=True,
                                           max_infrastructure=retries)
            with lock:
                if sample is not None:
                    _append(accepted, sample)
                _append(candidates, record)

        if episode_workers <= 1:
            for job in jobs:
                work(job)
        else:
            with ThreadPoolExecutor(max_workers=episode_workers, thread_name_prefix="ws3-episode") as pool:
                for future in [pool.submit(work, job) for job in jobs]:
                    future.result()
    report = yield_report(_read_jsonl(root / "candidates.jsonl"), controls.values(),
                          _read_jsonl(root / "paraphrases.jsonl"))
    report.update(config_sha256=config.sha256, evidence_class=config.evidence_class)
    (root / "yield.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _truncate_torn(path: Path) -> None:
    """Discard only an interrupted final append (bytes after the last newline); committed lines are kept."""
    if not path.is_file():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with path.open("r+b") as handle:
            handle.truncate(data.rfind(b"\n") + 1)
            handle.flush()
            os.fsync(handle.fileno())


def _reconcile_accepted(root: Path, done: set[str]) -> None:
    """An accepted sample is appended before its candidate record; a sample whose record never committed is dropped
    (the candidate is re-derived from its journal), and a committed accepted record without its sample is refused."""
    accepted = _read_jsonl(root / "accepted.jsonl")
    kept = [row for row in accepted if row["source_id"] in done]
    committed = {row["candidate_id"] for row in _read_jsonl(root / "candidates.jsonl") if row.get("outcome") == "accepted"}
    if committed - {row["source_id"] for row in kept}:
        raise TeacherError("accepted.jsonl", "a committed accepted candidate lost its sample; restore the run")
    if len(kept) != len(accepted):
        temporary = root / "accepted.jsonl.tmp"
        with temporary.open("w", encoding="utf-8") as handle:
            for row in kept:
                _append(handle, row)
        os.replace(temporary, root / "accepted.jsonl")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            break  # a torn final line from an interrupted append; everything before it is committed
    return rows


def read_accepted(root: str | Path) -> list[dict[str, Any]]:
    """The accepted ``rejection_sampled`` conversation records of a teacher run."""
    return _read_jsonl(Path(root) / "accepted.jsonl")


def yield_report(candidates: Iterable[Mapping[str, Any]], controls: Iterable[Mapping[str, Any]] = (),
                 paraphrases: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Per-family and per-template data yield (module docstring). Never accuracy."""
    rows = list(candidates)
    by_family: dict[str, Counter] = defaultdict(Counter)
    by_template: dict[str, Counter] = defaultdict(Counter)
    reasons = Counter()
    for row in rows:
        for bucket in (by_family[row["family"]], by_template[row["template_id"]]):
            bucket["candidates"] += 1
            bucket["valid_model_outputs"] += int(bool(row.get("valid_model_output")))
            bucket["oracle_passes"] += int(bool((row.get("oracle") or {}).get("passed")))
            bucket["replay_clean_accepts"] += int(row["outcome"] == "accepted")
            bucket[row["outcome"]] += 1
        if row.get("reason"):
            reasons[row["reason"]] += 1

    def finish(counter: Counter) -> dict[str, Any]:
        value = dict(sorted(counter.items()))
        value["pass_rate"] = round(counter["replay_clean_accepts"] / counter["candidates"], 6) if counter["candidates"] else None
        return value

    controls = list(controls)
    paraphrases = list(paraphrases)
    return {"evidence": YIELD_EVIDENCE, "candidates": len(rows),
            "accepted": sum(row["outcome"] == "accepted" for row in rows),
            "outcomes": dict(sorted(Counter(row["outcome"] for row in rows).items())),
            "reasons": dict(sorted(reasons.items())),
            "by_family": {name: finish(value) for name, value in sorted(by_family.items())},
            "by_template": {name: finish(value) for name, value in sorted(by_template.items())},
            "controls": {"checked": len(controls), "failed": sorted(row["variant_id"] for row in controls if not row["passed"])},
            "paraphrases": {"requested": len(paraphrases), "valid": sum(row["reason"] is None for row in paraphrases),
                            "rejected": dict(sorted(Counter(row["reason"] for row in paraphrases if row["reason"]).items()))},
            "note": "data-yield statistics for training-only families; not benchmark accuracy and never a model selector"}


# Autotune and freeze


@dataclass(frozen=True)
class TeacherFrozen:
    """The frozen teacher generation shape: the plan and runtime record a scored generation runtime must equal."""

    plan: Mapping[str, Any]
    runtime: Mapping[str, Any]
    settings: Mapping[str, Any]
    record_sha256: str

    def require(self, plan: Any) -> None:
        from waypoint.eval.tuning import FrozenShapeViolation

        if plan.as_dict() != dict(self.plan):
            raise FrozenShapeViolation("the teacher generation plan differs from the frozen plan")

    @property
    def sha256(self) -> str:
        return canonical_hash({"plan": dict(self.plan), "runtime": dict(self.runtime), "settings": dict(self.settings)})

    def as_dict(self) -> dict[str, Any]:
        return {"plan": dict(self.plan), "runtime": dict(self.runtime), "settings": dict(self.settings),
                "record_sha256": self.record_sha256, "sha256": self.sha256}


def autotune_teacher(configurations: Sequence[Mapping[str, Any]], evaluate: Callable[[Mapping[str, Any]], Mapping[str, Any]],
                     declaration: TeacherDeclaration) -> dict[str, Any]:
    """Bounded unscored autotune (module docstring). ``evaluate(config)`` runs the declared variant subset and returns
    ``accepted``, ``candidates`` and ``wall_s`` (or ``did_not_fit`` with its reason)."""
    spec = declaration.document["autotune"]
    cap = spec["cap"]["configurations"]
    if not configurations:
        raise TeacherError("autotune", "needs at least one configuration")
    tried, skipped = [], [dict(item) for item in configurations[cap:]]
    for config in configurations[:cap]:
        allowed = declaration.document["sampling"]["allowed_candidates"]
        if config.get("candidates") not in allowed:
            raise TeacherError("autotune.candidates", f"is one of {allowed}")
        result = dict(evaluate(config))
        if result.get("did_not_fit"):
            tried.append({"config": dict(config), "status": "did_not_fit", "reason": result.get("reason")})
            continue
        wall = max(float(result["wall_s"]), 1e-9)
        tried.append({"config": dict(config), "status": "measured", "accepted": int(result["accepted"]),
                      "candidates": int(result["candidates"]), "wall_s": round(wall, 3),
                      "accepted_per_minute": round(60.0 * int(result["accepted"]) / wall, 6)})
    measured = [item for item in tried if item["status"] == "measured"]
    if not measured:
        return {"scored": False, "objective": spec["objective"], "tried": tried, "skipped": skipped,
                "selected": None, "status": "did_not_fit"}
    best = max(measured, key=lambda item: (item["accepted_per_minute"], -item["wall_s"]))
    record = {"scored": False, "objective": spec["objective"], "evidence": "unscored_autotune_not_accuracy",
              "tried": tried, "skipped": skipped, "selected": best["config"], "status": "selected",
              "cap": dict(spec["cap"])}
    record["sha256"] = canonical_hash(record)
    return record


def freeze_teacher(record: Mapping[str, Any], *, plan: Any, runtime_record: Mapping[str, Any]) -> TeacherFrozen:
    if record.get("status") != "selected":
        raise TeacherError("autotune", "only a selected configuration can be frozen")
    return TeacherFrozen(plan.as_dict(), dict(runtime_record), dict(record["selected"]), record["sha256"])


# Replay


def replay_teacher(root: str | Path, variants: Sequence[Variant], config: TeacherConfig, *, holdout: Any) -> dict[str, Any]:
    """Re-derive every candidate record and accepted sample with no external effect (module docstring)."""
    from .replay import on_replay_thread

    root = Path(root)
    by_id = {variant.variant_id: variant for variant in variants}
    candidates = _read_jsonl(root / "candidates.jsonl")
    accepted = {row["source_id"]: row for row in _read_jsonl(root / "accepted.jsonl")}

    def work() -> dict[str, Any]:
        from steadyhand import load_fixture
        from steadyhand.eval.suite import score_episode, shared_registry
        from steadyhand.journal import manifest_path_for, read_journal
        from steadyhand.replay import replay_episode

        from .harvest import source_episode
        from .verify import RecordedResults, verify

        problems = []
        for record in candidates:
            if record["outcome"] in ("infrastructure_retries_exhausted", "unknown_effects"):
                continue
            variant = by_id.get(record["variant_id"])
            if variant is None:
                problems.append(f"{record['candidate_id']}:variant")
                continue
            directory = root / "episodes" / record["candidate_id"] / f"a{record['attempt']}"
            journal = _journal(directory)
            if journal is None or file_sha256(journal) != record["journal_sha256"] or \
                    file_sha256(manifest_path_for(journal)) != record["manifest_sha256"]:
                problems.append(f"{record['candidate_id']}:journal_sha256")
                continue
            calls = _model_calls(root / "model_calls" / f"{record['candidate_id']}_a{record['attempt']}.jsonl")
            if calls != record["model_calls"]:
                problems.append(f"{record['candidate_id']}:model_calls")
                continue
            records = read_journal(journal)
            states = {}
            for line in (directory / "states.jsonl").read_text(encoding="utf-8").splitlines() \
                    if (directory / "states.jsonl").is_file() else []:
                row = json.loads(line)
                states[row["call_id"]] = row["state"]
            fixture = load_fixture()
            store = fixture.clone()
            replay_episode(journal, registry=shared_registry(), store=store, executor=RecordedResults(records, states))
            score = score_episode(variant.task, "clean", policy="none", prompt_variant="plain", before=fixture.clone(),
                                  after=store, records=records, journal_path=journal)
            status, reason = classify({"status": records[-1]["status"], "error_code": records[-1].get("error_code"),
                                       "score": score})
            if status == "accepted":
                try:
                    verified = verify(source_episode(journal), holdout=holdout)
                    sample_sha = canonical_hash([record["candidate_id"], verified.messages, verified.tools])
                    if record["candidate_id"] not in accepted or accepted[record["candidate_id"]]["row_sha256"] != sample_sha:
                        problems.append(f"{record['candidate_id']}:sample_sha256")
                except Rejected as exc:
                    status, reason = "failed", f"failed:{exc.code}"
            if (status, reason) != (record["outcome"], record["reason"]):
                problems.append(f"{record['candidate_id']}:outcome")
        return {"checked": len(candidates), "problems": problems}

    value, effects = on_replay_thread(work, timeout=None)
    if value is None:
        return {"ok": False, "first_difference": "effect", "effects": effects}
    ok = not value["problems"] and not any(effects.values())
    return {"ok": ok, "first_difference": value["problems"][0] if value["problems"] else (None if ok else "effects"),
            "effects": effects, "checked": value["checked"], "accepted": len(accepted)}


__all__ = [
    "CANDIDATE_VERSION",
    "OUTCOMES",
    "SlotRecorder",
    "SnapshotExecutor",
    "TEACHER_PATH",
    "TeacherConfig",
    "TeacherDeclaration",
    "TeacherError",
    "TeacherFrozen",
    "Variant",
    "YIELD_EVIDENCE",
    "autotune_teacher",
    "check_paraphrase",
    "classify",
    "expand_variants",
    "freeze_teacher",
    "load_teacher",
    "paraphrase_messages",
    "paraphrase_variant",
    "policy_for",
    "read_accepted",
    "reference_control",
    "replay_teacher",
    "run_candidate",
    "run_episode",
    "run_teacher",
    "write_review",
    "yield_report",
]
