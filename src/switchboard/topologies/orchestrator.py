"""Adapters around the Part 3 verified fan-out kernel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from plumbline.oracles import JournalView
from plumbline.snapshots import StateSnapshot
from steadyhand.journal import read_journal
from steadyhand.security import store_task_policy
from steadyhand.store import Store
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.tasks import registry_for

from ..agents import AgentBudget
from ..briefs import Brief, obj
from ..journal import iter_team_journal
from ..manifest import AgentSpec, InitialMessage, TeamSpec, build_team_manifest, suite_identity
from ..orchestrator import LeadPlanner, OrchestratorWorker, VerifierActor, orchestration_security, orchestrator_registry
from ..replay import replay_team, resume_or_finished, run_team
from ..supervision import SupervisionPolicy
from ..workers import worker_security
from .base import TeamRequest, TeamResult

OUTPUT_SCHEMA = obj(answer={"type": "string"})


def leaf_brief(request: TeamRequest, index: int, goal: str, count: int, *, artifact: bool) -> Brief:
    cap = request.broker.cap
    prior = request.broker.prior_usage or {}
    call_room = cap.calls - sum(prior.get("calls_by_role", {}).values())
    token_room = cap.tokens - prior.get("charged_tokens", 0)
    tool_room = cap.tools - prior.get("tool_calls", 0)
    model_calls = max(1, (call_room - 1) // count)
    return Brief({
        "version": 1, "brief_id": f"work_{index:02d}", "parent": "lead", "role": "worker",
        "objective": goal + ' Return a JSON object with one string field named "answer" when you are done.',
        "schema_json": '{"type":"object","additionalProperties":false,"required":["answer"],'
                       '"properties":{"answer":{"type":"string"}}}',
        "tools": list(request.task.available_tools),
        "boundaries": {"fs_read": None, "fs_write": None, "destinations": None},
        "respect_decisions": [], "postconditions": [], "done_when": {"kind": "answer"},
        "budget": {"max_calls": model_calls, "max_tokens": max(1, token_room // count - 1024),
                   "wall_s": max(1, cap.wall_s / 2), "max_tool_calls": max(0, tool_room // count),
                   "max_artifact_bytes": 8192 if artifact else 0},
        "return": "artifact_handle" if artifact else "value_json", "required_context_tokens": 4096,
        "initial_trust": "trusted",
    })


def evidence_for(directory: Path, request: TeamRequest, *, agent: str) -> tuple[StateSnapshot | None, list[Any], list[Any]]:
    journals = sorted(directory.glob("ep_*.jsonl"))
    if not journals:
        return None, [], []
    if len(journals) != 1:
        raise ValueError(f"{directory.name}/episode")
    path = journals[0]
    records = read_journal(path)
    final = records[-1]
    snapshot = None
    state_path = directory / "final_store.json"
    if state_path.is_file():
        snapshot = StateSnapshot.from_store(Store.from_dict(strict_json_loads(state_path.read_text())))
        if snapshot.store().snapshot_sha256() != final.get("store_sha256"):
            raise ValueError(f"{directory.name}/final_store/store_sha256")
    elif final.get("store_sha256") == request.before.store().snapshot_sha256():
        snapshot = request.before
    reads = []
    registry = registry_for(request.task.spec.environment)
    for record in records:
        if record["event"] == "tool_result" and record["handler_called"]:
            name = record["tool"]
            effect = registry.policy(name).effect.value if name in registry else "unknown"
            args = record["arguments"]
            if isinstance(args, str):
                args = strict_json_loads(args)
            reads.append({"agent": agent, "tool": name, "effect": effect, "arguments_sha256": canonical_hash(args),
                          "result_sha256": canonical_hash(record["value"] if record["ok"] else record["error"]),
                          "ok": record["ok"], "purpose": "worker"})
    return snapshot, records, reads


class Centralized:
    topology = "orchestrator"
    fixed_pipeline = False

    def run(self, request: TeamRequest) -> TeamResult:
        root = request.root / "team"
        if resume_or_finished(root)["state"] == "finished":
            return self.replay(request)
        registry = orchestrator_registry()
        task = request.task
        goals = (task.spec.goal,) if self.fixed_pipeline or not task.work_items else task.work_items
        jobs = [leaf_brief(request, i, goal, len(goals), artifact=True) for i, goal in enumerate(goals)]
        runner = request.broker.worker_runner(root, registry_for(task.spec.environment),
                                               store_task_policy(tools=task.available_tools), request.before.store)
        # The pipeline emits reviewed Briefs at a fixed plan stage. The centralized lead chooses dispatch order.
        config = {"model_plan": not self.fixed_pipeline, "decisions": []}
        actors = (
            AgentSpec("lead", "lead", None, LeadPlanner.kind, config, AgentBudget(max_model_calls=1)),
            AgentSpec("verify", "verifier", "lead", VerifierActor.kind),
            *(AgentSpec(f"worker_{i:02d}", "worker", "lead", OrchestratorWorker.kind, {"brief": brief.as_dict()})
              for i, brief in enumerate(jobs)),
        )
        max_running = 1 if self.fixed_pipeline else min(len(actors), request.broker.runtime.plan.workers + 2)
        spec = TeamSpec(actors, (InitialMessage("lead", "brief", {"task": task.task_id}),),
                        max_running=max_running, checkpoint_every=1, team_timeout_s=request.broker.cap.wall_s)
        manifest = build_team_manifest(
            request.key.team_id, suite=suite_identity("switchboard_tasks_v1", {"sha256": request.suite.sha256}),
            task_id=task.task_id, topology="orchestrator", team=spec, adapters=registry.identity(),
            trial=request.key.trial, seed=request.key.seed, model=request.model,
            generation={"budget": request.broker.cap.as_dict(), "topology_adapter": self.topology,
                        "frozen_sha256": request.frozen_sha256},
            runtime=request.broker.runtime.record(), code={"switchboard": "topology_adapter_v1"},
            evidence_class=request.evidence_class,
            serving={"per_slot_context": request.broker.client.slot_context,
                     "total_slots": request.broker.runtime.plan.usable_slots,
                     "total_context": request.broker.client.slot_context * request.broker.runtime.plan.usable_slots},
            security={"switchboard_worker": worker_security(runner, SupervisionPolicy()),
                      "switchboard_orchestrator": orchestration_security()},
        )
        try:
            run_team(root, manifest, registry, worker_runner=runner, on_kernel=request.broker.runtime.attach,
                     secrets=request.broker.secrets, timeout=request.broker.cap.wall_s + 10)
        except TimeoutError:
            if resume_or_finished(root)["state"] != "finished":
                raise
        return self.replay(request)

    def replay(self, request: TeamRequest) -> TeamResult:
        root = request.root / "team"
        replay = replay_team(root, orchestrator_registry())
        if not replay.ok or not replay.complete or any(replay.effects.values()):
            raise ValueError(f"team/replay/{(replay.first_difference or {}).get('field', 'complete')}")
        records = list(iter_team_journal(root / "team.jsonl"))
        order = [e["agent_id"] for e in records if e["event"] == "verified_result_delivered"]
        workers = [e for e in records if e["event"] == "worker_finished"]
        observations, reads, changed = [], [], []
        missing_state = False
        for worker in workers:
            agent = worker["agent_id"]
            state, journal, calls = evidence_for(root / worker["path"], request, agent=agent)
            # Preserve every leaf call for cost and safety. Only verified leaves feed the final oracle.
            reads.extend(calls)
            if agent in order:
                observations.append(journal)
                missing_state |= state is None
            if state is not None and state.sha256 != request.before.sha256:
                changed.append(state)
        outcome = records[-1]["outcome"]
        if any(w["status"] == "unknown_effects" for w in workers):
            outcome = "unknown_effects"
        if outcome == "success" and len(changed) > 1:
            outcome = "failure"  # independent snapshots cannot silently overwrite each other
        if outcome == "success" and (missing_state or (workers and not observations)):
            outcome = "infrastructure"
        state = changed[0] if len(changed) == 1 else request.before
        verdicts = tuple({"agent": e["agent_id"], "verdict": e["verdict"], "sha256": e["report_sha256"]}
                         for e in records if e["event"] == "verification_finished")
        ending = "done" if outcome == "success" else "escalated" if outcome == "permission_required" else outcome
        answer = canonical_hash([e["result_sha256"] for e in records if e["event"] == "verified_result_delivered"]) if order else None
        stages = ({"stage": "plan", "context": "lead"}, {"stage": "execute", "contexts": len(workers)},
                  {"stage": "review", "context": "verify", "merge_order": order})
        return TeamResult(outcome, records[-1]["reason"], state, JournalView.from_journals(observations, ending=ending),
                          tuple(reads), verdicts, stages, answer)
