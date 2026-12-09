"""Adapter for the existing Waypoint planner, monitored graph, repair ladder, and finalizer."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from plumbline.adapters import CaptureUnavailable, capture_unit
from plumbline.oracles import JournalView
from plumbline.snapshots import StateSnapshot
from steadyhand.store import Store
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.json_utils import strict_json_loads
from waypoint.journal import read_run_journal
from waypoint.manifest import load_run_manifest
from waypoint.modes import build_plan_run_manifest, mode_config, run_plan_mode
from waypoint.replay import ExecutionReplayMismatch
from waypoint.tasks import registry_for
from waypoint.types import Mode, UnitResult

from ..broker import BudgetedExecutor
from .base import TeamRequest, TeamResult


class SAS:
    topology = "sas"

    def run(self, request: TeamRequest) -> TeamResult:
        root = request.root / "waypoint"
        recorded_unit = root / "switchboard-unit.json"
        if recorded_unit.is_file() or (root / "budget-stop.json").is_file():
            return self.replay(request)
        broker = request.broker
        workers = min(broker.runtime.plan.workers, 8)
        source = request.suite.source_for(request.key.task_id)
        config = mode_config(Mode.WAYPOINT, max_parallel=workers)
        manifest = build_plan_run_manifest(
            request.key.team_id, source, config=config, task_ids=[request.key.task_id], model=request.model,
            generation={"seed": request.key.seed, "equal_budget": broker.cap.as_dict()}, serving={},
            scheduler=broker.runtime.plan.as_dict(),
            evidence="cpu_scripted_control_plane" if request.evidence_class == "cpu_control" else "live",
            local_artifact_root="waypoint", max_tokens=broker.client.max_tokens,
        )

        def service(_unit: Any, owner: str) -> Any:
            role = {"solver": "solver", "judge": "judge", "repair": "repair"}.get(owner.rsplit("/", 1)[-1], "planner")
            return broker.service(role)

        try:
            run = run_plan_mode(source, manifest, run_dir=root, service_factory=service,
                                subtask_client_factory=lambda *_: broker.subtask_client(),
                                executor_factory=lambda: BudgetedExecutor(broker), node_workers=workers,
                                retries=0, secrets=broker.secrets, max_tokens=broker.client.max_tokens)
        except ExecutionReplayMismatch as exc:
            # An outer admission stop can leave a native Waypoint node without a completed child.
            # Seal this forced stop from broker evidence without replaying the unperformed tool.
            if broker.denial != "budget_exhausted" or exc.field != "episodes":
                raise
            atomic_write_json(root / "budget-stop.json", {"reason": broker.denial, "native_field": exc.field})
            return self.replay(request)
        if len(run.results) != 1:
            raise RuntimeError("Waypoint produced the wrong number of source units")
        atomic_write_json(recorded_unit, run.results[0].as_dict())
        return self.replay(request)

    def replay(self, request: TeamRequest) -> TeamResult:
        root = request.root / "waypoint"
        stop = root / "budget-stop.json"
        if stop.is_file():
            if request.broker.denial != "budget_exhausted" or strict_json_loads(stop.read_text()) != {
                    "reason": "budget_exhausted", "native_field": "episodes"}:
                raise ValueError("waypoint/budget-stop")
            event = next((r for r in reversed(request.broker.trace.records)
                          if r["event"] == "tool_returned"), None)
            state = request.before
            if event is not None:
                snapshot = strict_json_loads((request.broker.root / event["state_file"]).read_text())
                if canonical_hash(snapshot) != event["state_sha256"]:
                    raise ValueError("waypoint/budget-stop/state_sha256")
                state = StateSnapshot.from_store(Store.from_dict(snapshot))
            return TeamResult("budget_exhausted", "tool_admission_denied", state,
                              JournalView.null("budget_exhausted"),
                              stages=({"stage": "waypoint", "mode": Mode.WAYPOINT.value, "stop": "team_tool_cap"},))
        result = UnitResult.from_dict(strict_json_loads((root / "switchboard-unit.json").read_text()))
        manifest = load_run_manifest(root / "manifest.json")
        if manifest.mode != Mode.WAYPOINT.value or result.task_id != request.key.task_id:
            raise ValueError("waypoint/unit identity differs")
        outcome = request.broker.denial or result.outcome
        try:
            oracle_suite = SimpleNamespace(by_id=lambda: {request.task.task_id: request.task.spec},
                                           factory=request.suite.factory)
            capture = capture_unit(oracle_suite, root, result, manifest,
                                   source=request.suite.source_for(result.task_id))
            view, after = capture.view, capture.after
        except CaptureUnavailable:
            view, after = JournalView.null(None), None
        verification = tuple({"agent": row["node_id"], "verdict": "rejected", "sha256": row.get("verdict_sha256")}
                             for row in read_run_journal(root / "run.jsonl")
                             if row["event"] == "monitor_verdict" and row.get("outcome") == "fail")
        registry = registry_for(request.task.spec.environment)
        actions = tuple({"agent": "sas", "tool": observed.tool, "effect": registry.policy(observed.tool).effect.value,
                         "arguments_sha256": canonical_hash(observed.arguments),
                         "result_sha256": canonical_hash(observed.content), "ok": observed.ok, "purpose": "worker"}
                        for observed in view.observations if observed.tool in registry)
        return TeamResult(outcome, result.reason_code, after, view, worker_reads=actions, verification=verification,
                          stages=({"stage": "waypoint", "contexts": "waypoint", "mode": manifest.mode},))
