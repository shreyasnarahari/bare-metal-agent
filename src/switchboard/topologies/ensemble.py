"""Isolated candidates, deterministic majority, and independent evidence for ties."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from plumbline.oracles import JournalView, StateOracle
from steadyhand.security import store_task_policy
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.json_utils import strict_json_loads
from waypoint.tasks import registry_for

from ..ledger import DecisionLedger
from ..verifier import VerificationEvidence, Verifier
from ..workers import AttemptTrace, _recorded_usage, attempt_directory, read_worker_report
from .base import TeamRequest, TeamResult
from .orchestrator import evidence_for, leaf_brief


@dataclass(frozen=True)
class Candidate:
    agent: str
    answer: Any
    state: Any
    view: JournalView
    decision: str
    report_sha256: str

    @property
    def key(self) -> str:
        return canonical_hash({"answer": self.answer, "state": self.state.sha256})


def select(candidates: list[Candidate], request: TeamRequest) -> tuple[Candidate | None, str]:
    verified = [c for c in candidates if c.decision == "accepted" and c.state is not None]
    counts = Counter(c.key for c in verified)
    majority = next((key for key, count in counts.items() if count * 2 > request.ensemble_size), None)
    if majority is not None:
        return next(c for c in verified if c.key == majority), "majority"
    oracle = StateOracle()
    matching = [c for c in verified if oracle.grade(request.task.spec, request.before, c.state, c.view).passed is True]
    if matching and len({c.key for c in matching}) == 1:
        return matching[0], "independent_evidence"
    return None, "no_unique_evidence"


class Ensemble:
    topology = "ensemble"

    def run(self, request: TeamRequest) -> TeamResult:
        root = request.root / "ensemble"
        choice = root / "selection.json"
        if not choice.is_file():
            task = request.task
            runner = request.broker.worker_runner(root, registry_for(task.spec.environment),
                                                  store_task_policy(tools=task.available_tools), request.before.store)
            pool = request.broker.runtime.episode_executor
            futures = []
            for i in range(request.ensemble_size):
                brief = leaf_brief(request, i, task.spec.goal, request.ensemble_size, artifact=False)
                futures.append(pool.submit(runner.run, brief, parent="lead", agent=f"candidate_{i}", attempt=1))
            for job in futures:
                job.result()
            _, selection = self._derive(request, root)
            atomic_write_json(choice, selection)
        return self.replay(request)

    def _derive(self, request: TeamRequest, root: Path) -> tuple[TeamResult, dict[str, Any]]:
        candidates, reads, statuses = [], [], []
        for i in range(request.ensemble_size):
            agent = f"candidate_{i}"
            brief = leaf_brief(request, i, request.task.spec.goal, request.ensemble_size, artifact=False)
            report = read_worker_report(root, brief, agent, 1)
            data = report.result.as_dict()
            statuses.append(data["status"])
            state, rows, actions = evidence_for(root / attempt_directory(agent, brief, 1), request, agent=agent)
            reads.extend(actions)
            trace = AttemptTrace.read(root / report.directory / "attempt.jsonl", complete=True)
            usage = _recorded_usage(trace)
            usage["wall_s"] = data["usage"]["wall_s"]
            evidence = VerificationEvidence(brief.sha256, report.result.sha256, agent, 1, 0, usage, {},
                                            tuple(canonical_hash(row) for row in rows[-8:]))
            verified = asyncio.run(Verifier(evidence=evidence).verify(report.result, brief, None, DecisionLedger("lead")))
            value = strict_json_loads(data["value_json"]) if data["value_json"] is not None else None
            candidates.append(Candidate(agent, value, state, JournalView.from_records(rows), verified.verdict, verified.sha256))
        winner, method = select(candidates, request)
        verdicts = tuple({"agent": c.agent, "verdict": c.decision, "sha256": c.report_sha256} for c in candidates)
        selection = {"method": method, "selected": winner.agent if winner else None,
                     "candidates": [{**v, "state_sha256": c.state.sha256 if c.state else None,
                                     "output_sha256": canonical_hash(c.answer)} for v, c in zip(verdicts, candidates)]}
        if "unknown_effects" in statuses:
            outcome = "unknown_effects"
        elif winner is not None:
            outcome = "success"
        elif "budget_exhausted" in statuses:
            outcome = "budget_exhausted"
        elif "infrastructure" in statuses:
            outcome = "infrastructure"
        else:
            outcome = "failure"
        chosen = winner if outcome == "success" else None
        return (TeamResult(outcome, None if chosen else method, chosen.state if chosen else request.before,
                           chosen.view if chosen else JournalView.null(outcome), tuple(reads), verdicts,
                           ({"stage": "candidates", "contexts": len(candidates)}, {"stage": "select", **selection}),
                           canonical_hash(chosen.answer) if chosen else None), selection)

    def replay(self, request: TeamRequest) -> TeamResult:
        root = request.root / "ensemble"
        result, selection = self._derive(request, root)
        if selection != strict_json_loads((root / "selection.json").read_text()):
            raise ValueError("ensemble/selection")
        return result
