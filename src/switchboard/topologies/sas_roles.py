"""Sequential roles with one evolving Tidemark session and one isolated store."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
from typing import Any

from plumbline.adapters import StoreEnvironment
from plumbline.oracles import JournalView, ToolObservation
from plumbline.snapshots import StateSnapshot
from steadyhand.store import Store
from steadyhand.types import TurnKind
from tidemark.assembler import SpanRenderer, initial_state
from tidemark.types import ContextConfig
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.json_utils import strict_json_loads
from waypoint.tasks import registry_for

from ..briefs import Result, obj
from ..budgets import Exhausted
from ..context import FROZEN_SYSTEM, RoleContext
from ..ledger import DecisionLedger
from ..verifier import VerificationEvidence, Verifier
from .base import TeamRequest, TeamResult
from .orchestrator import OUTPUT_SCHEMA, leaf_brief

PLAN_SCHEMA = obj(plan={"type": "string"})


class SASRoles:
    topology = "sas_roles"

    def run(self, request: TeamRequest) -> TeamResult:
        root = request.root / "roles"
        terminal = root / "finished.json"
        if terminal.is_file():
            return self.replay(request)
        broker = request.broker
        registry = registry_for(request.task.spec.environment)
        context_id = canonical_hash({"unit": request.key.sha256, "context": "sas_roles"})
        schemas = registry.schemas()
        renderer = SpanRenderer(broker.client.service.renderer, broker.tokenizer,
                                protocol=broker.client.profile.protocol)
        session = RoleContext(ContextConfig(broker.client.slot_context, broker.client.max_tokens,
                                            strategy="prefix_stable", tokenizer=broker.tokenizer.identity()),
                              renderer)
        opening = [{"role": "system", "content": FROZEN_SYSTEM},
                   {"role": "user", "content": request.task.spec.goal}]
        session.state, _ = initial_state(opening, schemas, initial_count=len(opening))
        transitions = []
        env = StoreEnvironment(request.suite.factory())
        env.reset(request.task.spec, request.key.seed)
        previous = {e["action"]: e for e in broker.trace.records if e["event"] == "role_tool_saved"}
        outcome, answer, verifier = "failure", None, None
        reads: list[dict[str, Any]] = []

        def transition(role: str, text: str) -> None:
            assert session.state is not None
            session.state = session.state.append([{"role": "user", "content": text}])
            entry = {"role": role, "context": context_id, "context_sha256": session.state.sha256()}
            recorded = next((e for e in broker.trace.records if e["event"] == "role_transition" and e["role"] == role), None)
            if recorded is None:
                broker.trace.emit("role_transition", **entry)
            elif any(recorded[key] != value for key, value in entry.items()):
                raise ValueError("role context diverged during resume")
            transitions.append(entry)

        def messages() -> Any:
            assert session.state is not None
            rendered = session.assembler.render(session.state)
            return rendered.messages

        transition("lead", "Lead role. Return a concise plan for the task as JSON with a single plan string.")
        plan = broker.complete("lead", messages(), schemas, allowed=(), schema=PLAN_SCHEMA, identity="lead")
        if plan.kind is TurnKind.TEXT:
            plan_message = {"role": "assistant", "content": plan.content}
            session.state = session.state.append([plan_message])
            transition("worker", 'Worker role. Carry out the plan and return an answer string in JSON.')
            for turn_index in range(request.task.spec.max_steps):
                turn = broker.complete("worker", messages(), schemas, allowed=tuple(request.task.available_tools),
                                       schema=OUTPUT_SCHEMA, identity=f"worker-{turn_index}")
                if turn.kind is TurnKind.TEXT:
                    answer = turn.content
                    break
                if turn.kind is not TurnKind.TOOL_CALLS:
                    outcome = "infrastructure" if turn.kind is TurnKind.FATAL_ERROR else "failure"
                    break
                session.state = session.state.append([{"role": "assistant", "content": None,
                                                       "tool_calls": [c.to_openai() for c in turn.tool_calls]}])
                for call_index, call in enumerate(turn.tool_calls):
                    args = strict_json_loads(call.arguments)
                    if not isinstance(args, dict):
                        continue
                    action = f"{turn_index}-{call_index}"
                    effect = registry.policy(call.name).effect.value
                    if action in previous:
                        saved = previous[action]
                        if saved["tool"] != call.name or saved["arguments_sha256"] != canonical_hash(args):
                            raise ValueError("recorded action differs")
                        snapshot = strict_json_loads((root / saved["state_file"]).read_text())
                        env._store = Store.from_dict(snapshot)  # resume the isolated in-memory store
                        obs = ToolObservation(call.name, args, saved["ok"], saved["content"])
                        env.observations.append(obs)
                    else:
                        try:
                            token = broker.tool_intent("worker", call.name, canonical_hash(args),
                                                      possible_effect=effect != "read")
                        except Exhausted:
                            break
                        obs = env.step({"name": call.name, "arguments": args})
                        state_file = f"state-{action}.json"
                        atomic_write_json(root / state_file, env.final_state().value())
                        broker.trace.emit("role_tool_saved", action=action, tool=call.name, ok=obs.ok,
                                          arguments_sha256=canonical_hash(args), content=obs.content,
                                          state_sha256=env.final_state().sha256, state_file=state_file)
                        broker.trace.emit("tool_returned", index=token, ok=obs.ok,
                                          result_sha256=canonical_hash(obs.content))
                    reads.append({"agent": "worker", "tool": call.name, "effect": effect,
                                  "arguments_sha256": canonical_hash(args), "result_sha256": canonical_hash(obs.content),
                                  "ok": obs.ok, "purpose": "worker"})
                    session.state = session.state.append([{"role": "tool", "name": call.name,
                                                           "tool_call_id": call.id, "content": obs.content}])
                if broker.denial:
                    break
        else:
            outcome = "infrastructure" if plan.kind is TurnKind.FATAL_ERROR else "failure"
        if answer is not None:
            session.state = session.state.append([{"role": "assistant", "content": answer}])
            transition("verifier", "Verifier role. Validate the worker result against its declared output schema.")
            brief = leaf_brief(request, 0, request.task.spec.goal, 1, artifact=False)
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "model_calls": 0, "tool_calls": 0, "wall_s": 0}
            result = Result(dict(version=1, brief_id="work_00", agent_id="worker", attempt=1, status="completed",
                                 ledger_version=0, trust="untrusted", summary="candidate", value_json=answer,
                                 artifact_handle=None, error_code=None, evidence_refs=[], usage=usage))
            evidence = VerificationEvidence(brief.sha256, result.sha256, "worker", 1, 0, usage, {}, ())
            report = asyncio.run(Verifier(evidence=evidence).verify(result, brief, None, DecisionLedger("lead")))
            verifier = {"agent": "worker", "verdict": report.verdict, "sha256": report.sha256}
            outcome = "success" if report.verdict == "accepted" else "failure"
        outcome = broker.denial or outcome
        if outcome == "failure" and plan.kind is TurnKind.TEXT and answer is None:
            outcome = "budget_exhausted"
        ending = "done" if outcome == "success" else outcome
        state = env.final_state()
        atomic_write_json(terminal, {"outcome": outcome, "ending": ending, "state": state.value(),
                                     "state_sha256": state.sha256, "stages": transitions, "reads": reads,
                                     "oracle_actions": [asdict(obs) for obs in env.observations],
                                     "verification": verifier, "answer_sha256": canonical_hash(answer) if answer else None})
        return self.replay(request)

    def replay(self, request: TeamRequest) -> TeamResult:
        row = strict_json_loads((request.root / "roles/finished.json").read_text())
        state = StateSnapshot.from_store(Store.from_dict(row["state"]))
        if state.sha256 != row["state_sha256"]:
            raise ValueError("roles/state_sha256")
        if len({e["context"] for e in row["stages"]}) != 1:
            raise ValueError("roles/context")
        view = JournalView(row["ending"], tuple(ToolObservation(**item) for item in row["oracle_actions"]))
        return TeamResult(row["outcome"], request.broker.denial, state, view, tuple(row["reads"]),
                          (row["verification"],) if row["verification"] is not None else (),
                          tuple(row["stages"]), row["answer_sha256"])
