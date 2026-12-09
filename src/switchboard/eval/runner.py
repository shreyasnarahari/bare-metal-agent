"""Run, seal, mirror, and replay topology units using their original evidence."""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from plumbline.oracles import JournalView, StateOracle
from toolsmith.artifacts import copy_file_atomic
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.json_utils import strict_json_loads
from waypoint.tasks import safe_relative

from ..briefs import BriefError
from ..broker import BudgetedModelBroker
from ..budgets import Exhausted
from ..replay import EffectAudit, REPLAY_THREAD
from ..topologies import ADAPTERS, TeamRequest, TeamResult
from ..types import AGENT_OUTCOMES, TeamOutcome
from ..workers import AttemptTrace
from .grid import Grid, GridUnit
from .queue import QueueError, TeamQueue, verify_backup
from .records import TeamEpisodeRecord


class ReplayError(RuntimeError):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"Switchboard replay differs at {field}")


def _read(path: Path) -> Any:
    return strict_json_loads(path.read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _links(root: Path) -> dict[str, str]:
    return {path.relative_to(root).as_posix(): _sha(path) for path in sorted(root.rglob("*"))
            if path.is_file() and not path.name.startswith(".")
            and not path.name.endswith((".claim", ".lock", ".tmp")) and path.name != "sealed.json"}


def _verify_links(root: Path, links: Mapping[str, str]) -> None:
    for name, expected in links.items():
        path = root / name
        if (not safe_relative(name) or not path.resolve().is_relative_to(root.resolve())
                or not path.is_file() or _sha(path) != expected):
            raise ReplayError(f"links/{name}/sha256")


def usage(root: Path, *, before_attempt: str | None = None) -> dict[str, Any]:
    roles: Counter[str] = Counter()
    prompt = completion = charged = tools = 0
    for path in sorted(root.rglob("attempt.jsonl")):
        if before_attempt is not None and path.relative_to(root).parts[0] >= before_attempt:
            continue
        rows = AttemptTrace.read(path, complete=True)
        if not rows:
            continue
        starts = {r["seq"]: r for r in rows if r["event"] == "model_started"}
        finishes = {r["index"]: r for r in rows if r["event"] == "model_finished"}
        if not finishes.keys() <= starts.keys():
            raise ReplayError(f"{path.relative_to(root)}/model_finished/index")
        for index, row in starts.items():
            roles[row.get("logical_role", rows[0].get("role", "single"))] += 1
            if end := finishes.get(index):
                prompt += end["prompt_tokens"]
                completion += end["completion_tokens"]
                charged += end["prompt_tokens"] + end["completion_tokens"]
            else:
                charged += row["prompt_tokens"] + row["completion_cap"]
        tools += sum(row["event"] in {"tool_started", "tool_intent"} for row in rows)
    return {"calls_by_role": dict(sorted(roles.items())), "prompt_tokens": prompt,
            "completion_tokens": completion, "charged_tokens": charged, "tool_calls": tools}


def unknown_effects(root: Path) -> bool:
    for path in root.rglob("attempt.jsonl"):
        rows = AttemptTrace.read(path)
        possible = {r["seq"] for r in rows if r["event"] in {"tool_started", "tool_intent"} and r["possible_effect"]}
        finished = {r["index"] for r in rows if r["event"] in {"tool_finished", "tool_returned"}
                    and r.get("effects") != "unknown"}
        if possible - finished:
            return True
    return False


class TopologyRunner:
    def __init__(self, root: Path, suite: Any, grid: Grid, runtime: Any, client: Any, tokenizer: Any, *,
                 retries: int = 1, secrets: tuple[str, ...] = (), adapters: Mapping[str, Any] = ADAPTERS) -> None:
        if type(retries) is not int or not 0 <= retries <= 3:
            raise ValueError("infrastructure retries must be an integer from 0 to 3")
        self.root, self.suite, self.grid, self.runtime = Path(root), suite, grid, runtime
        self.client, self.tokenizer, self.secrets, self.retries = client, tokenizer, tuple(secrets), retries
        self.adapters = dict(adapters)
        self.oracle = StateOracle()
        self.runtime_sha256 = canonical_hash(runtime.record())
        if grid.frozen_sha256 != self.runtime_sha256:
            raise ValueError("the grid belongs to another frozen runtime")

    def _request(self, unit: GridUnit, path: Path, *, replay: bool = False) -> TeamRequest:
        if canonical_hash(self.runtime.record()) != self.runtime_sha256:
            raise ValueError("runtime changed during the paired run")
        broker = BudgetedModelBroker(path / "broker", self.runtime, self.client, self.tokenizer, unit.cap,
                                     seed=unit.key.seed, fan_out=max(4, unit.ensemble_size), secrets=self.secrets,
                                     read_only=replay, prior_usage=usage(path.parent, before_attempt=path.name))
        return TeamRequest(unit.key, self.suite, path, broker, self.grid.model, unit.frozen_sha256,
                           unit.condition_id, unit.condition_hash, unit.ensemble_size, self.grid.evidence_class)

    def run(self, *, drive: Path | None = None) -> list[TeamEpisodeRecord]:
        with TeamQueue(self.root / "queue.db", self.grid) as queue:
            prior = {record.episode_id: record for record in queue.records()}
            for unit in self.grid.units:
                episode = self.root / unit.key.team_id
                if unit.key.team_id in prior:
                    self.replay_record(unit, prior[unit.key.team_id])
                    continue
                while claim := queue.claim(unit.key.team_id):
                    attempt, resumed = claim
                    path = episode / f"a{attempt:02d}"
                    sealed = path / "sealed.json"
                    if sealed.is_file():
                        record = TeamEpisodeRecord.from_dict(_read(sealed))
                        self.replay_record(unit, record)
                        queue.commit(record, attempt)
                        self._checkpoint(queue, drive)
                        break
                    status = self._execute(unit, path, resumed=resumed)
                    if status["outcome"] == "infrastructure" and attempt <= self.retries and not unknown_effects(episode):
                        queue.retry(unit.key.team_id, attempt, status["reason"] or "infrastructure")
                        continue
                    if status["outcome"] == "infrastructure" and attempt > self.retries and self.retries:
                        status["outcome"] = "infrastructure_retries_exhausted"
                        atomic_write_json(path / "execution.json", status)
                    record = self._derive(unit, episode, path)
                    atomic_write_json(sealed, record.as_dict())
                    self.replay_record(unit, record)
                    queue.commit(record, attempt)
                    self._checkpoint(queue, drive)
                    break
            records = list(queue.records())
            self._checkpoint(queue, drive, final=True)
        return records

    def _checkpoint(self, queue: TeamQueue, drive: Path | None, *, final: bool = False) -> None:
        if final or drive is not None:
            note = queue.backup(self.root / "queue.backup.db")
            atomic_write_json(self.root / "queue.backup.json", note)
            if drive is not None:
                self.runtime.submit_io(self.mirror, drive).result(timeout=90)

    def _execute(self, unit: GridUnit, path: Path, *, resumed: bool) -> dict[str, Any]:
        path.mkdir(parents=True, exist_ok=True)
        marker = path / "execution.json"
        if marker.is_file():
            return _read(marker)
        began = time.monotonic()
        if unit.exclusion is not None:
            outcome = "ineligible" if unit.exclusion.startswith("ineligible:") else "unsupported"
            mode, reason = "excluded", unit.exclusion
        elif resumed and unknown_effects(path):
            mode, outcome, reason = "interrupted", "unknown_effects", "unresolved_effect_intent"
        else:
            request = self._request(unit, path)
            try:
                result = self.adapters[unit.key.topology].run(request)
            except (Exhausted, BriefError) as exc:
                code = getattr(exc, "code", getattr(exc, "resource", "budget_exhausted"))
                outcome = "did_not_fit" if code in {"did_not_fit", "context"} else "budget_exhausted"
                mode, reason = "admission", code
            else:
                mode, outcome, reason = "adapter", result.outcome, result.reason
        if mode != "excluded" and unknown_effects(path):
            mode, outcome, reason = "interrupted", "unknown_effects", "unresolved_effect_intent"
        status = {"mode": mode, "outcome": outcome, "reason": reason, "wall_s": time.monotonic() - began}
        atomic_write_json(marker, status)
        return status

    def _derive(self, unit: GridUnit, episode: Path, path: Path) -> TeamEpisodeRecord:
        marker = _read(path / "execution.json")
        outcome, reason, before_sha = marker["outcome"], marker["reason"], unit.snapshot_sha256
        final_sha, oracle_sha, field = None, None, None
        observations, verifier, stages, wrong = (), (), (), ()
        if marker["mode"] != "excluded":
            request = self._request(unit, path, replay=True)
            before = request.before
            before_sha = before.sha256
            result = (self.adapters[unit.key.topology].replay(request) if marker["mode"] == "adapter"
                      else TeamResult(outcome, reason, None, JournalView.null(outcome)))
            if marker["mode"] == "adapter" and result.outcome != outcome and not (
                    result.outcome == "infrastructure" and outcome == "infrastructure_retries_exhausted"):
                raise ReplayError("execution/outcome")
            if outcome != "unknown_effects":
                after = result.after or before
                report = self.oracle.grade(request.task.spec, before, after, result.view)
                final_sha, oracle_sha = after.sha256, report.result_sha256
                field = next((f"/oracle/{c.code}" for c in report.checks if c.passed is False), None)
                if outcome == "success" and report.passed is not True:
                    outcome = "infrastructure" if report.passed is None else "failure"
                    reason = "state_oracle_failed" if report.passed is False else "state_oracle_unavailable"
                elif outcome == "permission_required" and report.passed is True:
                    outcome = "success"
            observations, verifier, stages = result.worker_reads, result.verification, result.stages
            wrong = tuple(v["agent"] for v in verifier if v["verdict"] == "rejected")
        measured = usage(episode)
        elapsed = sum(_read(file)["wall_s"] for file in episode.glob("a*/execution.json"))
        if marker["mode"] != "excluded" and outcome in {"success", "failure"} and (
                measured["charged_tokens"] > unit.cap.tokens
                or sum(measured["calls_by_role"].values()) > unit.cap.calls
                or measured["tool_calls"] > unit.cap.tools):
            raise ReplayError("usage/cap")
        return TeamEpisodeRecord(
            key=unit.key, pair=unit.pair, cluster=unit.cluster, family=unit.family,
            compatibility={"frozen_sha256": unit.frozen_sha256, "tools_sha256": unit.tools_sha256,
                           "snapshot_sha256": unit.snapshot_sha256, "cap": unit.cap.as_dict(),
                           "model_sha256": unit.key.model_hash, "initial_cache": unit.initial_cache,
                           "client_sha256": canonical_hash({**self.client.settings(), "seed": unit.key.seed})},
            outcome=outcome, exclusion=None if TeamOutcome(outcome) in AGENT_OUTCOMES else reason or outcome,
            success=outcome == "success" if TeamOutcome(outcome) in AGENT_OUTCOMES else None,
            before_sha256=before_sha, final_state_sha256=final_sha, oracle_sha256=oracle_sha, first_failing_field=field,
            wall_s=elapsed, observations=observations, verifier=verifier, stages=stages, substeps_wrong=wrong,
            links=_links(episode), replay_ok=True, evidence_class=self.grid.evidence_class, **measured,
        )

    def replay_record(self, unit: GridUnit, recorded: TeamEpisodeRecord) -> TeamEpisodeRecord:
        episode = self.root / unit.key.team_id
        if recorded.key != unit.key:
            raise ReplayError("key")
        _verify_links(episode, recorded.links)
        attempt = sorted(episode.glob("a*/execution.json"))[-1].parent
        errors: list[BaseException] = []
        result: list[TeamEpisodeRecord] = []
        def replay() -> None:
            try:
                result.append(self._derive(unit, episode, attempt))
            except BaseException as exc:
                errors.append(exc)
        EffectAudit.install()
        before = EffectAudit.snapshot()
        thread = threading.Thread(target=replay, name=REPLAY_THREAD)
        thread.start()
        thread.join()
        if EffectAudit.snapshot() != before:
            raise ReplayError("effects")
        if errors:
            raise ReplayError(getattr(errors[0], "field", "adapter")) from errors[0]
        derived = result[0]
        if derived.sha256 != recorded.sha256:
            left, right = derived.as_dict(), recorded.as_dict()
            raise ReplayError(next((field for field in left if canonical_hash(left[field]) != canonical_hash(right[field])),
                                   "record_sha256"))
        return derived

    def mirror(self, drive: Path) -> dict[str, Any]:
        note = _read(self.root / "queue.backup.json")
        verify_backup(self.root / "queue.backup.db", note)
        files = _links(self.root)
        # The WAL and its live connection state stay on local SSD.
        files = {name: digest for name, digest in files.items() if name not in {"queue.db", "queue.db-wal", "queue.db-shm",
                                                                              "mirror.json"}}
        for name in files:
            copy_file_atomic(self.root / name, drive / name)
        report = {"version": 1, "grid_sha256": self.grid.sha256, "files": files, "queue": note}
        atomic_write_json(drive / "mirror.json", report)
        _verify_links(drive, files)
        return report

    @staticmethod
    def restore(root: Path, drive: Path) -> None:
        if (root / "queue.db").exists():
            raise QueueError("restore/local_queue_exists")
        report = _read(drive / "mirror.json")
        _verify_links(drive, report["files"])
        verify_backup(drive / "queue.backup.db", report["queue"])
        for name in report["files"]:
            copy_file_atomic(drive / name, root / name)
        copy_file_atomic(root / "queue.backup.db", root / "queue.db")

    def replay(self) -> list[TeamEpisodeRecord]:
        import sqlite3

        path = self.root / "queue.backup.db"
        verify_backup(path, _read(self.root / "queue.backup.json"))
        units = {unit.key.team_id: unit for unit in self.grid.units}
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as conn:
            return [self.replay_record(units[identifier], TeamEpisodeRecord.from_dict(strict_json_loads(raw)))
                    for identifier, raw in conn.execute(
                        "SELECT id,record FROM units WHERE status='committed' ORDER BY ordinal")]
