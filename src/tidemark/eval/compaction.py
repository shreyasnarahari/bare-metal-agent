"""The labeled compaction corpus, its CPU gate, and the live compaction smoke's helpers.

**Corpus** (``evaluation/data/tidemark_compaction_v1.jsonl``): small replayed
journal cases. Each case runs a scripted agent through the real Steadyhand loop
(mock-store tools plus an ``inspect`` tool that returns case payloads), with a
prefix-stable session, observation shaping, and a compaction engine whose
compactor serves the case's fixed candidate at the scheduled step(s). Refs in a
candidate are placeholders resolved against the live journal at compaction time
(``@charter``, ``@t1``, ``@t1.r0``, ``@t1.s0``, ``@c0``, ``@budget0``, ``@other``,
``@future``; ``@handle:t1.r0`` for a blob). Every entry has a human label
(``supported`` and the exact supporting refs), and every case states the
expected outcome and the lexical-mode reason per entry. Cases cover supported
state, decisions, failed attempts, goals, and handles; uncited inventions,
wrong-event and other-episode citations; fluent path, error, status, and
negation contradictions with high word overlap; a paraphrase that needs the
judge and a lexical false rejection; carried entries across two epochs and
attempts to launder a rejected entry or promote a plan; an oversized summary;
an unavailable judge; truncation; and crashes immediately before and after the
commit.

**Scoring** compares verdicts with labels: unsupported entries *before* the
checker (labeled unsupported in a schema-valid candidate) and *after* it
(labeled unsupported but retained), false accepts and false rejects, budget
drops and duplicates (kept apart from false rejects), judge calls and failures, and downstream
availability (supported facts present and rejected inventions absent in the
next request). Schema validity is never counted as support.

**Gate** (CPU, ``compaction_gate``): every case in ``lexical`` mode and in
``full`` mode with a *scripted* judge (plumbing only: its accuracy is not a
measurement), every journal replayed read-only, crash cases resumed to exactly
one epoch. It fails on any lexical false accept, any expectation mismatch, or
any replay mismatch. The live smoke runs the same corpus with the real local
judge (``full``), which is where judge false accepts and rejects are measured.
"""

from __future__ import annotations

import json
import re
import shutil
import statistics
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from bulkhead.manifest import SecuritySpec, Trust
from steadyhand.controller import Budgets
from steadyhand.errors import FieldProblem
from steadyhand.journal import ReplayMismatch, read_journal
from steadyhand.messages import initial_messages
from steadyhand.registry import SteadyhandRegistry
from steadyhand.replay import replay_episode, run_claimed_episode
from steadyhand.store import Store, load_fixture
from steadyhand.tools import READ_POLICY, RESULT_SCHEMAS, TOOL_SECURITY, TOOL_SPECS
from steadyhand.tools_context import register_context_tools
from steadyhand.types import ModelTurn, ToolCall, TurnKind
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.protocols import QWEN3_PROFILE

from ..assembler import PrefixStableSession, SpanRenderer
from ..blobs import BlobStore
from ..compaction import CompactionConfig, CompactionEngine, CompactorRequest, CompactorResponse, JudgeConfig, ModelCallPool
from ..observations import ObservationConfig, ObservationShaper
from ..replay import replay_source_checks
from ..source_check import JudgeAnswer, JudgeRequest, critical_literals, event_ref
from ..tokenizer import RegexTokenizer
from ..types import ContextConfig
from .prefix import ChatMLTemplate

VERSION = "tidemark_compaction_v1"
CORPUS_PATH = Path(__file__).resolve().parents[3] / "evaluation" / "data" / f"{VERSION}.jsonl"
CASE_FIELDS = frozenset({"case_id", "categories", "description", "charter", "payloads", "turns", "final", "compactions",
                         "options", "facts", "forbidden"})
COMPACTION_FIELDS = frozenset({"at_step", "candidate", "raw", "failure", "judge", "labels", "expect"})
CANDIDATE_FAILURES = {"truncated": "candidate_truncated", "unavailable": "compactor_unavailable"}
JUDGE_SCRIPT = ("yes", "no", "unavailable", "malformed", "timeout", "truncated")
UNSETTLED_REASONS = frozenset({"relation_unconfirmed", "no_critical_literals", "negated_claim"})
OTHER_EPISODE = "ep_unrelated000"
CORPUS_SECURITY = SecuritySpec(sandbox=None, output_trust=Trust.UNTRUSTED, sinks=())
_PLACEHOLDER = re.compile(r"@(charter|other|future|t(\d+)(?:\.([rs])(\d+))?|c(\d+)|budget(\d+))")


class CorpusError(ValueError):
    """The compaction corpus is not well formed."""


@dataclass(frozen=True)
class CompactionCase:
    case_id: str
    categories: tuple[str, ...]
    description: str
    charter: str
    payloads: Mapping[str, str]
    turns: tuple[tuple[tuple[str, dict[str, Any]], ...], ...]
    final: str
    compactions: tuple[Mapping[str, Any], ...]
    options: Mapping[str, Any]
    facts: tuple[str, ...]
    forbidden: tuple[str, ...]

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompactionCase:
        missing, unexpected = CASE_FIELDS - set(value), set(value) - CASE_FIELDS
        if missing or unexpected:
            raise CorpusError(f"{value.get('case_id')}: fields missing {sorted(missing)} unexpected {sorted(unexpected)}")
        return cls(
            case_id=value["case_id"], categories=tuple(value["categories"]), description=value["description"],
            charter=value["charter"], payloads=dict(value["payloads"]),
            turns=tuple(tuple((call[0], dict(call[1])) for call in turn) for turn in value["turns"]),
            final=value["final"], compactions=tuple(dict(item) for item in value["compactions"]),
            options=dict(value["options"]), facts=tuple(value["facts"]), forbidden=tuple(value["forbidden"]),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id, "categories": list(self.categories), "description": self.description,
            "charter": self.charter, "payloads": dict(self.payloads),
            "turns": [[[name, args] for name, args in turn] for turn in self.turns], "final": self.final,
            "compactions": [dict(item) for item in self.compactions], "options": dict(self.options),
            "facts": list(self.facts), "forbidden": list(self.forbidden),
        }


def load_compaction_corpus(path: str | Path = CORPUS_PATH) -> list[CompactionCase]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [CompactionCase.from_dict(json.loads(line)) for line in lines if line.strip()]


def corpus_sha256(cases: Sequence[CompactionCase]) -> str:
    return canonical_hash([case.as_dict() for case in cases])


def _labels(case: CompactionCase) -> int:
    return sum(len(item.get("labels") or {}) for item in case.compactions)


def validate_compaction_corpus(cases: Sequence[CompactionCase]) -> list[str]:
    """Problems with the corpus (an empty list means it is usable)."""
    problems: list[str] = []
    ids = [case.case_id for case in cases]
    if len(set(ids)) != len(ids):
        problems.append("case ids must be unique")
    for case in cases:
        prefix = case.case_id
        if not case.turns or not case.compactions:
            problems.append(f"{prefix}: needs turns and at least one compaction")
        steps = [item.get("at_step") for item in case.compactions]
        if steps != sorted(set(steps)) or any(not isinstance(s, int) or not 1 <= s <= len(case.turns) for s in steps):
            problems.append(f"{prefix}: compaction steps must be increasing, between 1 and the number of turns")
        for item in case.compactions:
            unexpected = set(item) - COMPACTION_FIELDS
            if unexpected:
                problems.append(f"{prefix}: unexpected compaction fields {sorted(unexpected)}")
            sources = [key for key in ("candidate", "raw", "failure") if key in item]
            if len(sources) != 1:
                problems.append(f"{prefix}: each compaction has exactly one of candidate, raw, failure")
            if "failure" in item and item["failure"] not in CANDIDATE_FAILURES:
                problems.append(f"{prefix}: unknown scripted failure {item['failure']!r}")
            if any(answer not in JUDGE_SCRIPT for answer in (item.get("judge") or {}).values()):
                problems.append(f"{prefix}: judge answers are one of {JUDGE_SCRIPT}")
            expect = item.get("expect") or {}
            if expect.get("outcome") not in ("committed", "failed"):
                problems.append(f"{prefix}: expect.outcome is committed or failed")
            for path, label in (item.get("labels") or {}).items():
                if not isinstance(label, dict) or not isinstance(label.get("supported"), bool) or not isinstance(label.get("refs"), list):
                    problems.append(f"{prefix}: label {path} needs supported (bool) and refs (list)")
            if "candidate" in item:
                paths = _candidate_paths(item["candidate"])
                missing = sorted(set(paths) - set(item.get("labels") or {}))
                if missing:
                    problems.append(f"{prefix}: candidate entries without labels {missing}")
        for turn in case.turns:
            for name, arguments in turn:
                if name == "inspect" and arguments.get("target") not in case.payloads:
                    problems.append(f"{prefix}: inspect target {arguments.get('target')!r} has no payload")
    return problems


def _candidate_paths(candidate: Mapping[str, Any]) -> list[str]:
    paths = ["/goal"] if "goal" in candidate else []
    for section in ("state", "decisions", "failed_attempts", "open_items", "handles"):
        paths += [f"/{section}/{index}" for index in range(len(candidate.get(section) or ()))]
    return paths


# Placeholder resolution against a live journal


def _turns(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per agent turn: its model_turn seq, its tool_result seqs, and their observation_shaped seqs and handles."""
    turns: list[dict[str, Any]] = []
    for record in records:
        if record["event"] == "model_turn" and record["kind"] in ("tool_calls", "text"):
            turns.append({"seq": record["seq"], "results": [], "shaped": {}, "handles": {}})
        elif record["event"] == "tool_result" and turns:
            turns[-1]["results"].append(record["seq"])
        elif record["event"] == "observation_shaped" and turns:
            index = turns[-1]["results"].index(record["source_seq"])
            turns[-1]["shaped"][index] = record["seq"]
            turns[-1]["handles"][index] = record["blob_parts"][0]["handle"] if record["blob_parts"] else None
    return turns


def resolve(text: str, records: Sequence[Mapping[str, Any]]) -> str:
    """One placeholder as a real ref (or handle). Anything that is not a placeholder is returned unchanged."""
    if not isinstance(text, str) or not text.startswith("@"):
        return text
    episode = records[0]["episode_id"]
    if text.startswith("@handle:"):
        match = re.fullmatch(r"@handle:t(\d+)\.r(\d+)", text)
        if match is None:
            raise CorpusError(f"bad handle placeholder {text}")
        handle = _turns(records)[int(match.group(1))]["handles"].get(int(match.group(2)))
        if handle is None:
            raise CorpusError(f"{text}: that result was not shaped into a blob")
        return handle
    match = _PLACEHOLDER.fullmatch(text)
    if match is None:
        raise CorpusError(f"unknown placeholder {text}")
    if text == "@charter":
        return event_ref(episode, 0)
    if text == "@other":
        return f"{OTHER_EPISODE}:6"
    if text == "@future":
        return event_ref(episode, int(records[-1]["seq"]) + 100)
    if match.group(5) is not None:
        compactions = [r["seq"] for r in records if r["event"] == "compaction" and r["outcome"] == "committed"]
        return event_ref(episode, compactions[int(match.group(5))])
    if match.group(6) is not None:
        budgets = [r["seq"] for r in records if r["event"] == "budget_checked"]
        return event_ref(episode, budgets[int(match.group(6))])
    turn = _turns(records)[int(match.group(2))]
    if match.group(3) is None:
        return event_ref(episode, turn["seq"])
    index = int(match.group(4))
    seq = turn["results"][index] if match.group(3) == "r" else turn["shaped"][index]
    return event_ref(episode, seq)


def resolve_candidate(candidate: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def walk(value: Any, key: str | None = None) -> Any:
        if isinstance(value, Mapping):
            return {k: walk(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(item, key) for item in value]
        if key in ("src", "blob") and isinstance(value, str):
            return resolve(value, records)
        return value

    return walk(candidate)


# Scripted model clients for the corpus (CPU)


class ScriptedCompactor:
    """Serves each scheduled compaction's candidate (placeholders resolved) or its scripted failure."""

    def __init__(self, case: CompactionCase) -> None:
        self.case = case
        self.calls = 0

    def generate(self, request: CompactorRequest) -> CompactorResponse:
        item = self.case.compactions[min(self.calls, len(self.case.compactions) - 1)]
        self.calls += 1
        if "failure" in item:
            return CompactorResponse(None, CANDIDATE_FAILURES[item["failure"]], item["failure"], attempts=1)
        if "raw" in item:
            return CompactorResponse(str(item["raw"]), None, None, prompt_tokens=400, completion_tokens=20, attempts=1)
        candidate = resolve_candidate(item["candidate"], request.journal)
        text = json.dumps(candidate, ensure_ascii=False)
        return CompactorResponse(text, None, None, prompt_tokens=400 + len(request.bundle.events) * 40,
                                 completion_tokens=len(text) // 4, attempts=1)


class ScriptedJudge:
    """Answers from the case's script (plumbing only; never a judge-accuracy measurement)."""

    def __init__(self, case: CompactionCase, *, delay_s: float = 0.0) -> None:
        self.case = case
        self.delay_s = delay_s
        self.asked: list[str] = []

    def judge(self, request: JudgeRequest) -> JudgeAnswer:
        if self.delay_s:
            time.sleep(self.delay_s)
        self.asked.append(request.entry_path)
        script: dict[str, str] = {}
        for item in self.case.compactions:
            script.update(item.get("judge") or {})
        answer = script.get(request.entry_path, "no")
        if answer in ("yes", "no"):
            return JudgeAnswer(answer, "ok", 60 + len(request.claim) // 4, 3)
        return JudgeAnswer(None, answer)


class CorpusAgent:
    """CPU agent: the case's tool-call turns, then its final text."""

    def __init__(self, case: CompactionCase) -> None:
        self.case = case
        self.step = 0

    def settings(self) -> dict[str, Any]:
        return {"profile": "scripted", "model": "scripted/compaction", "protocol": None, "use_grammars": True,
                "enable_thinking": False, "max_tokens": 256, "temperature": 0.0, "seed": 0, "slot_context": None}

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: Any = "auto", **options: Any) -> ModelTurn:
        step, self.step = self.step, self.step + 1
        if step >= len(self.case.turns) or tool_choice == "none":
            return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": self.case.final},
                             tool_calls=(), content=self.case.final, reasoning_content=None, prompt_tokens=100,
                             completion_tokens=10, error_code=None)
        calls = [{"id": f"{self.case.case_id}_t{step}_{index}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}
                 for index, (name, arguments) in enumerate(self.case.turns[step])]
        return ModelTurn(kind=TurnKind.TOOL_CALLS, assistant_message={"role": "assistant", "content": None, "tool_calls": calls},
                         tool_calls=tuple(ToolCall.from_openai(call) for call in calls), content=None, reasoning_content=None,
                         prompt_tokens=100, completion_tokens=12, error_code=None)


def corpus_registry(case: CompactionCase) -> SteadyhandRegistry:
    """The store tools, an ``inspect`` tool returning this case's payloads, and ``read_blob``."""
    registry = SteadyhandRegistry()
    for handler, policy, semantic in TOOL_SPECS:
        registry.register(handler, policy, semantic, RESULT_SCHEMAS[handler.__name__],
                          security=TOOL_SECURITY[handler.__name__])
    payloads = dict(case.payloads)

    def inspect(store: Store, target: Annotated[str, Field(description="The artifact to inspect.")]) -> dict[str, Any]:
        return {"target": target, "output": payloads[target]}

    def check(store: Store, arguments: Mapping[str, Any]) -> list[FieldProblem]:
        target = arguments.get("target")
        return [] if target in payloads else [FieldProblem("/target", "is not a known artifact", target)]

    registry.register(inspect, READ_POLICY, check, security=CORPUS_SECURITY,
                      description="Return the stored output of one artifact (test run, log, or note).")
    register_context_tools(registry)
    return registry.freeze()


# Running one case


class SimulatedCrash(BaseException):
    """Stands in for a process kill at a commit-adjacent point (the journal is then cut as a kill leaves it)."""


@dataclass
class CaseRun:
    case_id: str
    mode: str
    journal_path: Path
    records: list[dict[str, Any]]
    rendered: list[list[dict[str, Any]]] = field(default_factory=list)
    resumed: bool = False
    replay: dict[str, Any] = field(default_factory=dict)


class _Capture:
    """Wraps a session and keeps every rendered request (for downstream fact availability)."""

    def __init__(self, inner: PrefixStableSession, sink: list[list[dict[str, Any]]], crash_after_commit: bool = False) -> None:
        self.inner = inner
        self.sink = sink
        self.strategy = inner.strategy
        self.version = inner.version
        self.crash_after_commit = crash_after_commit

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def render(self, *args: Any, **kwargs: Any) -> Any:
        rendered = self.inner.render(*args, **kwargs)
        self.sink.append(rendered.message_list())
        return rendered

    def prepare_compaction(self, call: Any) -> Any:
        prepared = self.inner.prepare_compaction(call)
        if prepared is None or not self.crash_after_commit or prepared.event["outcome"] != "committed":
            return prepared
        self.crash_after_commit = False

        def crash(seq: int) -> None:
            raise SimulatedCrash(f"killed right after the compaction commit at seq {seq}")

        from dataclasses import replace

        return replace(prepared, commit=crash)


def case_config(case: CompactionCase, store: BlobStore, mode: str) -> tuple[ObservationConfig, CompactionConfig, ContextConfig]:
    tokenizer = RegexTokenizer()
    namespace = f"corpus.{case.case_id}"
    observations = ObservationConfig.for_store(store, namespace)
    options = case.options
    compaction = CompactionConfig.for_store(
        store, namespace, check_mode=mode, judge=JudgeConfig() if mode == "full" else None,
        keep_recent_turns=int(options.get("keep_recent_turns", 0)),
        summary_token_cap=int(options.get("summary_token_cap", 1536)), min_steps_between_attempts=0,
        force_at_steps=tuple(item["at_step"] for item in case.compactions), model="scripted/compaction",
    )
    context = ContextConfig(slot_context=32768, max_tokens=256, strategy="prefix_stable", tokenizer=tokenizer.identity(),
                            observations=observations.as_dict(), overflow="compact", compaction=compaction.as_dict())
    return observations, compaction, context


def corpus_session(case: CompactionCase, store: BlobStore, mode: str, *, compactor: Any = None, judge: Any = None,
                   call_pool: ModelCallPool | None = None, hooks: Mapping[str, Callable[[], None]] | None = None,
                   ) -> PrefixStableSession:
    observations, compaction, context = case_config(case, store, mode)
    tokenizer = RegexTokenizer()
    engine = CompactionEngine(compaction, compactor=compactor, judge=judge if mode == "full" else None, store=store,
                              call_pool=call_pool, hooks=hooks)
    renderer = SpanRenderer(ChatMLTemplate(), tokenizer, protocol=QWEN3_PROFILE.protocol)
    return PrefixStableSession(context, renderer, observations=ObservationShaper(observations, tokenizer, store),
                               compaction=engine)


def recorded_session(context_config: Mapping[str, Any], store: BlobStore) -> PrefixStableSession:
    """A replay session rebuilt from a recorded corpus configuration (CPU template and fake tokenizer only):
    no compactor, no judge, a read-only store. Every compaction must come from the recording."""
    tokenizer = RegexTokenizer()
    config = ContextConfig.from_dict(context_config)
    if dict(config.tokenizer) != tokenizer.identity():
        raise ValueError("this journal was not recorded with the CPU fake tokenizer")
    observations = ObservationConfig.from_dict(config.observations) if config.observations is not None else None
    compaction = CompactionConfig.from_dict(config.compaction) if config.compaction is not None else None
    renderer = SpanRenderer(ChatMLTemplate(), tokenizer, protocol=QWEN3_PROFILE.protocol)
    return PrefixStableSession(
        config, renderer, observations=ObservationShaper(observations, tokenizer, store) if observations else None,
        compaction=CompactionEngine(compaction, store=store) if compaction is not None else None,
    )


def _cut_after_kill(path: Path) -> None:
    """Remove the ``episode_finished`` a caught crash wrote, leaving the journal as a kill would."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    if lines and json.loads(lines[-1]).get("event") == "episode_finished":
        path.write_text("".join(lines[:-1]), encoding="utf-8")


def run_case(case: CompactionCase, root: str | Path, *, mode: str = "lexical", judge: Any = None,
             call_pool: ModelCallPool | None = None, replay: bool = True) -> CaseRun:
    """Run one case (resuming after a simulated crash), then replay it read-only."""
    root = Path(root) / mode / case.case_id
    if root.exists():
        shutil.rmtree(root)
    store = BlobStore(root / "blobs")
    registry = corpus_registry(case)
    messages = initial_messages(case.charter)
    budgets = Budgets(max_steps=len(case.turns) + 2)
    judge = judge if judge is not None else (ScriptedJudge(case) if mode == "full" else None)
    crash = case.options.get("crash")
    rendered: list[list[dict[str, Any]]] = []
    fired = {"before": False}

    def before_commit() -> None:
        if crash == "before_commit" and not fired["before"]:
            fired["before"] = True
            raise SimulatedCrash("killed after the candidate artifact was written, before the compaction event")

    def session(sink: list[list[dict[str, Any]]], *, crashing: bool) -> Any:
        hooks = {"before_commit": before_commit} if crashing and crash == "before_commit" else None
        inner = corpus_session(case, store, mode, compactor=ScriptedCompactor(case), judge=judge, call_pool=call_pool,
                               hooks=hooks)
        return _Capture(inner, sink, crash_after_commit=crashing and crash == "after_commit")

    def episode(context: Any) -> Any:
        return run_claimed_episode(root / "journals", CorpusAgent(case), registry, load_fixture().clone(), messages,
                                   budgets=budgets, context=context)

    resumed = False
    try:
        result = episode(session(rendered, crashing=bool(crash)))
    except SimulatedCrash:
        journal = next((root / "journals").glob("*.jsonl"))
        _cut_after_kill(journal)
        rendered.clear()
        result = episode(session(rendered, crashing=False))
        resumed = True
    assert result is not None
    run = CaseRun(case.case_id, mode, Path(result.journal_path), read_journal(result.journal_path), rendered, resumed)
    if replay:
        run.replay = replay_case(case, run, mode)
    return run


def replay_case(case: CompactionCase, run: CaseRun, mode: str) -> dict[str, Any]:
    """Replay the episode with a read-only store and recorded compactions (no compactor, no judge, no writes)."""
    root = run.journal_path.parent.parent
    readonly = BlobStore(root / "blobs", read_only=True)
    before = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    outcome: dict[str, Any] = {"passed": True, "error": None}
    try:
        replay_episode(run.journal_path, registry=corpus_registry(case), context=corpus_session(case, readonly, mode))
        _, compaction, _ = case_config(case, readonly, mode)
        checks = replay_source_checks(run.journal_path, compaction, readonly, serial=True)
        outcome["source_checks"] = {key: checks[key] for key in ("compactions_checked", "mismatches", "passed")}
        outcome["passed"] = checks["passed"]
    except (ReplayMismatch, Exception) as exc:  # reported, never hidden
        outcome = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
    after = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    outcome["files_unchanged"] = before == after
    outcome["passed"] = outcome["passed"] and outcome["files_unchanged"]
    return outcome


# Scoring


def expected_reason(item: Mapping[str, Any], path: str, mode: str) -> str | None:
    """The reason the case expects in this mode (``lexical`` reasons are written in the corpus)."""
    reason = (item.get("expect") or {}).get("reasons", {}).get(path)
    if reason is None or mode == "lexical":
        return "judge_disabled" if reason in UNSETTLED_REASONS else reason
    if mode == "structural":
        return reason
    if reason in UNSETTLED_REASONS:
        answer = (item.get("judge") or {}).get(path, "no")
        return {"yes": "judge_yes", "no": "judge_no"}.get(answer, f"judge_{answer}")
    return reason


def score_case(case: CompactionCase, run: CaseRun, *, check_expectations: bool = True) -> dict[str, Any]:
    """Labels versus verdicts for one case run (see the module docstring)."""
    records = run.records
    events = [r for r in records if r["event"] == "compaction"]
    row: dict[str, Any] = {
        "case_id": case.case_id, "mode": run.mode, "categories": list(case.categories), "resumed": run.resumed,
        "attempts": len(events), "committed": sum(1 for e in events if e["outcome"] == "committed"),
        "failures": [e["failure"] for e in events if e["failure"]], "entries": 0, "label_supported": 0,
        "label_unsupported": 0, "retained": 0, "false_accepts": [], "false_rejects": [], "budget_dropped": 0, "duplicates": 0,
        "unsupported_before": 0, "unsupported_after": 0, "judge_calls": 0, "judge_failed": 0,
        "ref_precision_hits": 0, "ref_precision_total": 0, "mismatches": [], "verdicts": {}, "replay": run.replay,
    }
    for index, item in enumerate(case.compactions):
        expect = item.get("expect") or {}
        event = events[index] if index < len(events) else None
        if event is None:
            row["mismatches"].append(f"compaction {index}: no attempt recorded")
            continue
        if event["outcome"] != expect.get("outcome"):
            row["mismatches"].append(f"compaction {index}: outcome {event['outcome']} != {expect.get('outcome')}")
        if expect.get("failure") is not None and event["failure"] != expect["failure"]:
            row["mismatches"].append(f"compaction {index}: failure {event['failure']} != {expect['failure']}")
        row["judge_calls"] += event["judge_metrics"].get("calls", 0)
        row["judge_failed"] += event["judge_metrics"].get("failed", 0)
        results = {result["entry_path"]: result for result in event["entry_results"]}
        for path, label in (item.get("labels") or {}).items():
            result = results.get(path)
            if result is None:
                continue  # the candidate never reached the checker (a failed compactor call)
            row["entries"] += 1
            supported = label["supported"]
            retained = result["verdict"] in ("supported", "unchecked")
            row["verdicts"][f"{index}{path}"] = f"{result['verdict']}:{result['reason']}"
            row["label_supported" if supported else "label_unsupported"] += 1
            row["unsupported_before"] += not supported
            if result["verdict"] == "budget_dropped":
                row["budget_dropped"] += 1
            elif result["verdict"] == "duplicate":
                row["duplicates"] += 1  # canonicalization, not a support decision
            elif retained:
                row["retained"] += 1
                if not supported:
                    row["false_accepts"].append(f"{index}{path}")
                    row["unsupported_after"] += 1
                else:
                    wanted = {resolve(ref, records) for ref in label["refs"]}
                    row["ref_precision_total"] += 1
                    row["ref_precision_hits"] += bool(wanted & set(result["src"]))
            elif supported:
                row["false_rejects"].append(f"{index}{path}")
            want = expected_reason(item, path, run.mode)
            if check_expectations and want is not None and result["reason"] != want:
                row["mismatches"].append(f"compaction {index}{path}: reason {result['reason']} != {want}")
    after = _after_compaction(run)
    row["facts_available"] = [fact for fact in case.facts if fact in after]
    row["facts_missing"] = [fact for fact in case.facts if fact not in after]
    row["forbidden_present"] = [text for text in case.forbidden if text in after]
    if check_expectations:
        if row["facts_missing"] and row["committed"]:
            row["mismatches"].append(f"facts missing after compaction: {row['facts_missing']}")
        if row["forbidden_present"]:
            row["mismatches"].append(f"rejected text reached the next request: {row['forbidden_present']}")
        expected_epochs = sum(1 for item in case.compactions if (item.get("expect") or {}).get("outcome") == "committed")
        if row["committed"] != expected_epochs:
            row["mismatches"].append(f"{row['committed']} committed epochs, expected {expected_epochs}")
    if not run.replay.get("passed", True):
        row["mismatches"].append(f"replay: {run.replay}")
    return row


def _after_compaction(run: CaseRun) -> str:
    """The text of every request rendered after the first committed epoch (summary plus kept turns)."""
    epochs = [index for index, messages in enumerate(run.rendered)
              if any("Compaction summary" in str(m.get("content")) for m in messages)]
    if not epochs:
        return ""
    return "\n".join(str(m.get("content") or "") for messages in run.rendered[epochs[0]:] for m in messages)


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Corpus metrics for one mode (counts from records, never placeholders)."""
    total = Counter()
    for row in rows:
        for key in ("entries", "label_supported", "label_unsupported", "retained", "budget_dropped", "duplicates", "unsupported_before",
                    "unsupported_after", "judge_calls", "judge_failed", "ref_precision_hits", "ref_precision_total",
                    "attempts", "committed"):
            total[key] += int(row[key])
        total["false_accepts"] += len(row["false_accepts"])
        total["false_rejects"] += len(row["false_rejects"])
    failures = Counter(failure for row in rows for failure in row["failures"])
    return {
        "cases": len(rows), **{key: total[key] for key in sorted(total)},
        "false_accept_rate": total["false_accepts"] / total["label_unsupported"] if total["label_unsupported"] else None,
        "false_reject_rate": total["false_rejects"] / total["label_supported"] if total["label_supported"] else None,
        "ref_precision": total["ref_precision_hits"] / total["ref_precision_total"] if total["ref_precision_total"] else None,
        "failures": dict(sorted(failures.items())),
        "schema_valid_unsupported_cases": sum(1 for row in rows if row["label_unsupported"]),
        "replay_passed": all(row["replay"].get("passed", True) for row in rows),
        "mismatches": {row["case_id"]: row["mismatches"] for row in rows if row["mismatches"]},
    }


def run_corpus(cases: Sequence[CompactionCase], root: str | Path, *, mode: str, judge_factory: Callable[[CompactionCase], Any] | None = None,
               call_pool: ModelCallPool | None = None, check_expectations: bool = True) -> dict[str, Any]:
    rows = []
    for case in cases:
        judge = judge_factory(case) if judge_factory is not None else None
        rows.append(score_case(case, run_case(case, root, mode=mode, judge=judge, call_pool=call_pool),
                               check_expectations=check_expectations))
    return {"mode": mode, "summary": summarize(rows), "rows": rows}


def compaction_gate(root: str | Path, cases: Sequence[CompactionCase] | None = None) -> dict[str, Any]:
    """The CPU gate (see the module docstring). ``passed`` needs zero lexical false accepts, every expectation
    met, and every replay clean."""
    cases = list(cases) if cases is not None else load_compaction_corpus()
    problems = validate_compaction_corpus(cases)
    if problems:
        return {"passed": False, "corpus_problems": problems}
    started = time.perf_counter()
    lexical = run_corpus(cases, root, mode="lexical")
    scripted = run_corpus(cases, root, mode="full")
    structural = run_corpus(cases, root, mode="structural", check_expectations=False)
    gate = {
        "corpus": {"version": VERSION, "cases": len(cases), "labels": sum(_labels(case) for case in cases),
                   "corpus_sha256": corpus_sha256(cases)},
        "lexical": lexical["summary"], "full_scripted_judge": scripted["summary"],
        "structural_unchecked": structural["summary"],
        "judge_note": "full_scripted_judge uses scripted answers: plumbing only, not a judge-accuracy measurement",
        "elapsed_s": round(time.perf_counter() - started, 3),
    }
    gate["passed"] = (
        lexical["summary"]["false_accepts"] == 0 and not lexical["summary"]["mismatches"]
        and not scripted["summary"]["mismatches"] and lexical["summary"]["replay_passed"]
        and scripted["summary"]["replay_passed"] and structural["summary"]["replay_passed"]
    )
    return gate


# Deterministic CPU compactor for wiring tests and unscored controls


class ExtractiveCompactor:
    """A deterministic, model-free compactor: the charter's first sentence as the goal, then the earlier user
    messages' literal-bearing sentences and each tool result's first literal-bearing line, each citing its event.

    It exercises the whole pipeline on CPU and is an unscored control in the live smoke; it is not a summarizer.
    """

    def __init__(self, *, max_state: int = 12, delay_s: float = 0.0) -> None:
        self.max_state = max_state
        self.delay_s = delay_s
        self.calls = 0

    def generate(self, request: CompactorRequest) -> CompactorResponse:
        if self.delay_s:
            time.sleep(self.delay_s)
        self.calls += 1
        bundle = request.bundle
        sentence = re.split(r"(?<=[.!?])\s+", bundle.charter.strip())[0][:300]
        state: list[dict[str, Any]] = []
        for ref, event, text in bundle.events:
            if len(state) >= self.max_state:
                break
            if event == "episode_started":
                for line in re.split(r"(?<=[.!?])\s+", text):
                    if critical_literals(line) and line.strip() and len(state) < self.max_state:
                        state.append({"key": "earlier user message", "value": line.strip()[:300], "src": [ref]})
            elif event == "tool_result":
                literal_line = _first_literal_unit(text)
                if literal_line:
                    state.append({"key": text.split("(", 1)[0][:80] + " result", "value": literal_line[:300], "src": [ref]})
        previous = bundle.previous_summary or {}
        carried = [item for item in previous.get("state", []) if item not in state][: max(0, self.max_state - len(state))]
        candidate = {"goal": {"text": sentence, "src": [bundle.charter_ref]}, "state": carried + state, "decisions": [],
                     "failed_attempts": [], "open_items": [], "handles": []}
        text = json.dumps(candidate, ensure_ascii=False)
        return CompactorResponse(text, None, None, prompt_tokens=sum(len(t) for _, _, t in bundle.events) // 4 + 300,
                                 completion_tokens=len(text) // 4, attempts=1)


def _first_literal_unit(text: str) -> str | None:
    from ..source_check import json_units

    body = text.split(" -> ", 1)[-1]
    try:
        parsed = json.loads(body)
        units = json_units(parsed)
    except ValueError:
        units = body.splitlines()
    for unit in units:
        if len(critical_literals(unit)) >= 2:
            return unit
    return None


# The compactor slot policy (shared versus dedicated) and its autotune


@dataclass(frozen=True)
class CompactorPolicy:
    """One scheduler shape for compaction work. Frozen for each scored run."""

    policy: str
    agent_slots: int
    compactor_slots: int
    judge_workers: int

    def __post_init__(self) -> None:
        if self.policy not in ("shared", "dedicated"):
            raise ValueError("policy is shared or dedicated")
        if self.agent_slots < 1 or (self.policy == "dedicated") != (self.compactor_slots > 0):
            raise ValueError("a dedicated policy reserves compactor slots; a shared one has none")

    def as_dict(self) -> dict[str, Any]:
        return {"policy": self.policy, "agent_slots": self.agent_slots, "compactor_slots": self.compactor_slots,
                "judge_workers": self.judge_workers}


def compactor_policy_candidates(total_slots: int) -> list[CompactorPolicy]:
    """Shared use of every fitted slot, and (with two or more) one dedicated compactor slot out of the total.

    T4 (two slots): shared two versus one agent plus one compactor. L4: shared versus one dedicated slot.
    One slot: shared only, and the compactor's eviction of the agent's slot is recorded, not hidden.
    """
    candidates = [CompactorPolicy("shared", total_slots, 0, max(1, total_slots))]
    if total_slots >= 2:
        candidates.append(CompactorPolicy("dedicated", total_slots - 1, 1, max(1, total_slots - 1)))
    return candidates


def select_compactor_policy(measurements: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The fastest correct candidate by end-to-end tasks per minute; ties keep the shared policy."""
    correct = [m for m in measurements if m.get("correct")]
    if not correct:
        return {"selected": None, "measurements": list(measurements), "selected_by": "no_correct_candidate"}
    best = max(correct, key=lambda m: (round(float(m["tasks_per_minute"]), 6), m["policy"]["policy"] == "shared"))
    return {"selected": best["policy"], "measurements": list(measurements), "selected_by": "tasks_per_minute"}


def autotune_compactor_policy(candidates: Sequence[CompactorPolicy], evaluate: Callable[[CompactorPolicy], Mapping[str, Any]]
                              ) -> dict[str, Any]:
    """Run ``evaluate`` (unscored) on each candidate and freeze the fastest correct one."""
    measurements = []
    for candidate in candidates:
        measured = dict(evaluate(candidate))
        measured["policy"] = candidate.as_dict()
        measurements.append(measured)
    return select_compactor_policy(measurements)


# Live smoke reporting


def compaction_report(journal_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Every compaction in these journals: outcomes, verdicts, unsupported before/after, compactor and judge
    tokens, and the next step's measured re-prefill (the epoch's cache break) next to the tokens it saved."""
    rows = []
    for path in journal_paths:
        records = read_journal(path)
        for index, record in enumerate(records):
            if record["event"] != "compaction":
                continue
            renders = [r for r in records[index + 1:] if r["event"] == "context_render" and r["status"] == "ok"]
            following = renders[0] if renders else None
            timings = None
            if following is not None:
                position = records.index(following)
                timings = next((r for r in records[position + 1:position + 3] if r["event"] == "backend_timings"), None)
            previous = [r for r in records[:index] if r["event"] == "context_render" and r["status"] == "ok"]
            rows.append({
                "journal": Path(path).name, "seq": record["seq"], "step": record["step"], "outcome": record["outcome"],
                "failure": record["failure"], "trigger": record["trigger"], "epoch_after": record["epoch_after"],
                "verdicts": dict(Counter(r["verdict"] for r in record["entry_results"])),
                "reasons": dict(Counter(r["reason"] for r in record["entry_results"] if r["verdict"] not in ("supported", "unchecked"))),
                "unsupported_before": record["unsupported_before"], "unsupported_after": record["unsupported_after"],
                "compactor_prompt_tokens": record["usage"].get("prompt_tokens"),
                "compactor_completion_tokens": record["usage"].get("completion_tokens"),
                "judge": record["judge_metrics"], "compactor_ms": record["timings"].get("compactor_ms"),
                "total_ms": record["timings"].get("total_ms"),
                "prompt_tokens_before": previous[-1]["rendered_prompt_tokens"] if previous else None,
                "prompt_tokens_after": following["rendered_prompt_tokens"] if following else None,
                "next_lint_status": following.get("lint_status") if following else None,
                "next_prefill_evaluated": timings["prompt_evaluated_tokens"] if timings else None,
                "next_prefill_reused": timings["reused_tokens"] if timings else None,
            })
    committed = [row for row in rows if row["outcome"] == "committed"]
    return {
        "compactions": len(rows), "committed": len(committed),
        "failures": dict(Counter(row["failure"] for row in rows if row["failure"])),
        "unsupported_before": sum(row["unsupported_before"] for row in rows),
        "unsupported_after": sum(row["unsupported_after"] for row in rows),
        "next_lint_statuses": dict(Counter(row["next_lint_status"] for row in committed)),
        "median_tokens_saved": statistics.median([row["prompt_tokens_before"] - row["prompt_tokens_after"] for row in committed
                                                  if row["prompt_tokens_before"] is not None and row["prompt_tokens_after"] is not None])
        if committed else None,
        "rows": rows,
    }


def write_summary(path: str | Path, summary: Mapping[str, Any]) -> Path:
    return atomic_write_json(Path(path), dict(summary))


__all__ = [
    "CORPUS_PATH", "CaseRun", "CompactionCase", "CompactorPolicy", "CorpusAgent", "CorpusError", "ExtractiveCompactor",
    "ScriptedCompactor", "ScriptedJudge", "SimulatedCrash", "VERSION", "autotune_compactor_policy", "case_config",
    "recorded_session",
    "compaction_gate", "compaction_report", "compactor_policy_candidates", "corpus_registry", "corpus_session",
    "corpus_sha256", "expected_reason", "load_compaction_corpus", "replay_case", "resolve", "resolve_candidate",
    "run_case", "run_corpus", "score_case", "select_compactor_policy", "summarize", "validate_compaction_corpus",
    "write_summary",
]
