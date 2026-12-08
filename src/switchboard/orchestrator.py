"""Centralized lead, supervised workers and a verified merge mailbox."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from .artifacts import ARTIFACT_VERSION, ArtifactError, ArtifactGrant, TeamArtifactStore
from .briefs import Brief, BriefError, Result, enum, obj
from .context import FROZEN_SYSTEM
from .kernel import Actor, ActorRegistry, KernelError, Step
from .ledger import LEDGER_VERSION, DecisionLedger
from .messages import canonical_bytes
from .types import Trust
from .verifier import JUDGE_SCHEMA, JUDGE_SYSTEM, Check, JudgeResponse, VerificationEvidence, Verifier, VerifyReport
from .workers import AttemptTrace, SteadyhandWorker, WorkerEvidenceError, _child_journal, _recorded_usage, read_worker_report

ORCHESTRATOR_VERSION = 1
LEAD_SCHEMA = obj(order=enum("forward", "reverse"))


@dataclass(frozen=True)
class VerifiedResult:
    agent_id: str
    brief_sha256: str
    result_sha256: str
    verification_sha256: str
    summary: str
    artifact_handle: str | None
    artifact_bytes: int | None
    artifact_sha256: str | None
    trust: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class WorkerPool:
    """An immutable assignment set. Physical execution stays in WorkerRunner's phase pool."""

    def __init__(self, jobs: Sequence[tuple[str, Brief]], max_fan_out: int) -> None:
        self.jobs = tuple(jobs)
        if not 1 <= len(self.jobs) <= max_fan_out:
            raise ValueError("decomposition exceeds frozen fan-out")
        if len({agent for agent, _ in jobs}) != len(jobs) or len({b.sha256 for _, b in jobs}) != len(jobs):
            raise ValueError("assignments and Briefs must be unique")
        if any(brief.as_dict()["role"] != "worker" for _, brief in jobs):
            raise ValueError("a leaf assignment requires a worker Brief")


class Orchestrator:
    """Host-owned state shared by the actors and bound into their team's checkpoint."""

    def __init__(self, run_dir: Path, manifest: Any, sink: Any, runner: Any = None) -> None:
        self.spec = manifest.team_spec
        self.lead = self.spec.root_id
        verifier_ids = [agent.agent_id for agent in self.spec.agents if agent.role == "verifier"]
        if len(verifier_ids) != 1 or self.spec.agent(self.lead).role != "lead":
            raise KernelError("orchestration needs one lead and one verifier", field="security")
        self.verifier = verifier_ids[0]
        self.run_dir = run_dir
        self.sink = sink
        self.max_fan_out = manifest.security["switchboard_worker"]["team_budget"]["max_fan_out"]
        self.ledger = DecisionLedger(self.lead, publish=self.emit)
        self.on_durable = runner.on_durable if runner is not None else None
        self.artifacts = TeamArtifactStore(run_dir / "team_artifacts", manifest.team_id, read_only=runner is None,
                                           secrets=runner.secrets if runner is not None else (),
                                           on_durable=self.on_durable)
        if runner is not None:
            runner.team_artifacts = self.artifacts
        self.briefs: dict[str, Brief] = {}
        self.verdicts: dict[str, dict[str, Any]] = {}
        self.accepted: dict[str, VerifiedResult] = {}
        self.merged: set[str] = set()

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        record = self.sink.emit(event, **fields)
        if event in {"decision_committed", "decision_superseded", "verification_finished", "merge_finished"}:
            self.sink.sync()
            if self.on_durable is not None:
                self.on_durable()
        return record

    def bindings(self, brief: Brief, version: int) -> list[dict[str, Any]]:
        self.ledger.check(brief, version)
        ids = {binding["decision_id"] for binding in brief.as_dict()["respect_decisions"]}
        return [{"decision_id": d.decision_id, "key": d.key, "value_json": d.value_json, "trust": d.trust.value}
                for d in self.ledger.snapshot(version).decisions if d.decision_id in ids]

    def delegate(self, ctx: Any, pool: WorkerPool) -> Step:
        if ctx.agent_id != self.lead or self.briefs:
            return Step.fail("invalid_message", "lead delegation already committed")
        snap = self.ledger.snapshot()
        for agent, brief in pool.jobs:
            self.bindings(brief, snap.version)
            self.briefs[agent] = brief
        self.emit("ledger_snapshot", version=snap.version, snapshot_sha256=snap.sha256,
                  pending=[d.decision_id for d in self.ledger.pending])
        return Step.wait([self.verifier], *(ctx.send(agent, "brief", brief.as_dict()) for agent, brief in pool.jobs))

    def authorize_result(self, sender: str, recipient: str, payload: Mapping[str, Any]) -> None:
        if sender == self.verifier and recipient == self.lead:
            accepted = self.accepted.get(payload.get("agent_id"))
            valid = accepted is not None and accepted.as_dict() == payload
        else:
            valid = sender in self.briefs and recipient == self.verifier and set(payload) == {"result_sha256"}
        if not valid:
            raise KernelError("the result is outside the verified delivery route", field="result")

    def worker_evidence(self, ctx: Any, sender: str, digest: str) -> tuple[Result, Brief, VerificationEvidence, ArtifactGrant | None]:
        brief = self.briefs[sender]
        attempt = max(1, ctx.kernel.table.get(sender).attempt)
        recorded = next((row for row in reversed(ctx.kernel.worker_reports)
                         if (row["agent_id"], row["brief_sha256"], row["attempt"]) == (sender, brief.sha256, attempt)), None)
        if recorded is None or recorded["result_sha256"] != digest:
            raise BriefError("result_mismatch", "/result_sha256", "worker notice differs from committed receipt")
        report = read_worker_report(self.run_dir, brief, sender, attempt, expected_sha256=recorded["receipt_sha256"])
        directory = self.run_dir / report.directory
        trace = AttemptTrace.read(directory / "attempt.jsonl", complete=True)
        _, records = _child_journal(directory)
        data = report.result.as_dict()
        usage = _recorded_usage(trace)
        usage["wall_s"] = next((r["usage"]["wall_s"] for r in trace if r["event"] == "worker_usage"), 0)
        hashes = tuple(canonical_hash(record) for record in records[-8:])
        handle = data["artifact_handle"]
        size = None
        sha = None
        failure = data["error_code"] if data["error_code"] in {
            "artifact_redacted", "artifact_missing", "artifact_corrupt", "artifact_too_large"} else None
        grant = None
        if handle is not None and not recorded["late"]:
            grant = ArtifactGrant(handle, sender, (sender, self.verifier), Trust(data["trust"]), brief.sha256, hashes)
            try:
                original = strict_json_loads(records[-1]["final_content"])
                entry = self.artifacts.verify_value(original, handle)
                self.artifacts.grant(grant)
                if not any(r["event"] == "artifact_return" and r["bytes"] == entry.byte_length for r in trace):
                    raise ArtifactError("artifact_corrupt")
                size, sha = entry.byte_length, entry.sha256
            except ArtifactError as exc:
                failure, grant = exc.code, None
                if not getattr(self.sink, "live", True):
                    raise WorkerEvidenceError(f"team_artifacts/{exc.code}") from None
        # The reviewed bindings are resolved from child tool evidence by the host.
        config = self.spec.agent(sender).config
        bindings = config.get("evidence", {})
        observations = {}
        for pointer, binding in bindings.items():
            candidate = next((r for r in reversed(records) if r["event"] == "tool_result"
                              and r["tool"] == binding["tool"] and r["ok"]), None)
            if candidate is not None:
                try:
                    value = candidate["value"]
                    for component in binding["path"]:
                        value = value[component]
                except (KeyError, IndexError, TypeError):
                    continue
                if "expected" in binding:
                    if value != binding["expected"]:
                        continue
                    value = binding["value"]
                observations[pointer] = value
        evidence = VerificationEvidence(
            brief.sha256, recorded["result_sha256"], sender, attempt, trace[0]["ledger_version"],
            usage, observations, hashes, late=recorded["late"],
            security_violation=any(r["event"] == "policy_decision" and r["verdict"] in {"ask", "deny"} for r in records),
            positive_controls_passed=len(observations) == len(bindings),
            artifact_bytes=size, artifact_sha256=sha, artifact_failure=failure,
        )
        return report.result, brief, evidence, grant

    def commit_verification(self, ctx: Any) -> Step:
        result, brief, report, grant = ctx.verification
        data = result.as_dict()
        agent = data["agent_id"]
        if agent in self.verdicts:
            raise KernelError("duplicate verification", field="result")
        if report.verdict == "accepted" and (stale := self.ledger.check(brief, data["ledger_version"])):
            check = Check("stale_ledger", False, "/ledger_version", self.ledger.snapshot().sha256)
            report = replace(report, verdict="stale_ledger", checks=(*report.checks, check),
                             stale=stale, first_failing_field=check.field)
        key = dict(agent_id=agent, result_sha256=result.sha256)
        if grant is not None:
            entry = self.artifacts.view(self.verifier).verify(grant.handle)
            self.emit("artifact_written", **key, handle=entry.handle, artifact_sha256=entry.sha256,
                      bytes=entry.byte_length, catalog_revision=entry.catalog_revision)
            self.emit("artifact_granted", **key, handle=entry.handle, grant_sha256=canonical_hash(grant.as_dict()),
                      readers=list(grant.authorized_readers), trust=grant.trust.value)
        self.emit("verification_started", **key, brief_sha256=brief.sha256)
        for index, check in enumerate(report.checks):
            self.emit("verifier_check", **key, index=index, **asdict(check))
        self.emit("verification_finished", **key, report_sha256=report.sha256, verdict=report.verdict,
                  first_failing_field=report.first_failing_field, stale=[asdict(item) for item in report.stale],
                  judge_request_sha256=report.judge_request_sha256, judge_response_sha256=report.judge_response_sha256)
        self.verdicts[agent] = report.as_dict()
        remaining = set(self.briefs) - self.verdicts.keys()
        sends = ()
        if report.verdict == "accepted":
            if grant is not None:
                lead_grant = ArtifactGrant(grant.handle, agent, (self.lead,), grant.trust, brief.sha256, grant.evidence_refs)
                self.artifacts.grant(lead_grant)
                self.emit("artifact_granted", **key, handle=grant.handle, grant_sha256=canonical_hash(lead_grant.as_dict()),
                          readers=[self.lead], trust=grant.trust.value)
            verified = VerifiedResult(agent, brief.sha256, result.sha256, report.sha256, "verified result",
                                      data["artifact_handle"], data.get("artifact_bytes"), data.get("artifact_sha256"),
                                      data["trust"])
            self.accepted[agent] = verified
            self.emit("verified_result_delivered", **key, report_sha256=report.sha256, recipient=self.lead)
            sends = (ctx.send(self.lead, "result", verified.as_dict()),)
        else:
            sends = (ctx.send(self.lead, "question", {"agent_id": agent, "verdict": report.verdict,
                                                      "report_sha256": report.sha256}),)
        return Step.wait(sorted(remaining), *sends) if remaining else Step.complete(*sends)

    def finish(self, outcome: str) -> None:
        self.emit("merge_finished", actor_id=self.lead, outcome=outcome,
                  merged=sorted(self.merged), pending=[decision.decision_id for decision in self.ledger.pending])

    def snapshot(self) -> dict[str, Any]:
        return {"briefs": {agent: brief.as_dict() for agent, brief in self.briefs.items()},
                "verdicts": self.verdicts, "accepted": {a: v.as_dict() for a, v in self.accepted.items()},
                "merged": sorted(self.merged)}

    def restore(self, snapshot: Mapping[str, Any]) -> None:
        try:
            self.ledger = DecisionLedger.restore(self.lead, snapshot["ledger"], publish=self.emit)
            self.artifacts.load_snapshot(snapshot["artifacts"])
            state = snapshot["orchestrator"]
            self.briefs = {agent: Brief(data) for agent, data in state["briefs"].items()}
            self.verdicts = dict(state["verdicts"])
            self.accepted = {a: VerifiedResult(**row) for a, row in state["accepted"].items()}
            self.merged = set(state["merged"])
            for agent, verified in self.accepted.items():
                report = self.verdicts[agent]
                if report["verdict"] != "accepted" or canonical_hash(report) != verified.verification_sha256:
                    raise ValueError
                if verified.artifact_handle is not None:
                    self.artifacts.view(self.lead).verify(verified.artifact_handle)
            if not self.merged <= self.accepted.keys():
                raise ValueError
        except (ValueError, KeyError, ArtifactError) as exc:
            raise KernelError("invalid orchestration checkpoint", field="orchestrator") from exc


class LeadPlanner(Actor):
    """Decompose reviewed independent inputs; optionally let the tool-free lead choose their order."""

    kind = "orchestrator_lead"

    def handle(self, ctx: Any, message: Any) -> Any:
        team = ctx.kernel.orchestrator
        if message.sender == "kernel" and message.kind == "brief":
            for rule in self.config.get("decisions", []):
                item = team.ledger.propose(ctx.agent_id, trust=Trust.TRUSTED, **rule)
                team.ledger.commit(ctx.agent_id, item.decision_id)
            jobs = []
            for agent in ctx.children:
                spec = team.spec.agent(agent)
                if spec.role == "worker":
                    data = spec.config["brief"]
                    brief = Brief({**data, "respect_decisions":
                                   team.ledger.snapshot().bindings(spec.config.get("decision_keys", []))})
                    jobs.append((agent, brief))
            if self.config.get("propose_briefs"):
                async def decompose() -> Step:
                    selected = []
                    for agent, template in jobs:
                        reviewed = template.as_dict()
                        prompt = {"role": "lead", "task": message.payload,
                                  "approved_brief": reviewed}
                        proposal = await ctx.propose_brief([
                            {"role": "system", "content": FROZEN_SYSTEM},
                            {"role": "user", "content": "Refine the assigned subtask within the approved Brief. "
                             + canonical_bytes(prompt).decode()},
                        ])
                        data = proposal.as_dict()
                        if not set(data["tools"]) <= set(reviewed["tools"]):
                            return Step.fail("invalid_message", "decomposition exceeded reviewed tools")
                        selected.append((agent, Brief({**reviewed, "objective": data["objective"],
                                                        "tools": data["tools"]})))
                    ctx.delegation = WorkerPool(selected, team.max_fan_out)
                    return Step()

                return decompose()
            pool = WorkerPool(jobs, team.max_fan_out)
            if not self.config.get("model_plan"):
                return team.delegate(ctx, pool)

            async def plan_order() -> Step:
                reply = await ctx.model([{"role": "system", "content": FROZEN_SYSTEM},
                                         {"role": "user", "content": "Lead role. Order these independent work items: "
                                          + ", ".join(brief.as_dict()["brief_id"] for _, brief in jobs)}],
                                        final_schema=LEAD_SCHEMA)
                if reply.kind != "text":
                    return Step.fail("infrastructure", "lead planner unavailable")
                plan = strict_json_loads(reply.content)
                ctx.delegation = WorkerPool(list(reversed(jobs)), team.max_fan_out) if plan["order"] == "reverse" else pool
                return Step()

            return plan_order()
        if message.kind == "decision_proposed" and message.sender in team.briefs:
            proposal = team.ledger.propose(message.sender, **message.payload)
            rule = self.config.get("proposal_reviews", {}).get(proposal.decision_id)
            if rule is not None and rule["proposal_sha256"] == proposal.sha256:
                team.ledger.commit(ctx.agent_id, proposal.decision_id, supersession=rule["supersession"])
        elif message.sender == team.verifier and message.kind == "result":
            team.authorize_result(team.verifier, team.lead, message.payload)
            team.merged.add(message.payload["agent_id"])
        elif message.sender == team.verifier and message.kind == "question":
            self.failures[message.payload["agent_id"]] = message.payload["verdict"]
        elif message.kind == "failure":
            code = message.payload["code"]
            if message.sender == team.verifier or not any(
                    r["agent_id"] == message.sender for r in ctx.kernel.worker_reports):
                if code not in {"did_not_fit", "unsupported", "invalid_message", "budget_exhausted", "timeout"}:
                    code = "infrastructure"
                return Step.fail(code)
        done = len(team.merged) + len(self.failures) == len(team.briefs) and bool(team.briefs)
        if done:
            return (Step.fail("infrastructure" if set(self.failures.values()) & {"setup_failure", "infrastructure"}
                              else "verification_failed", "one or more results require review")
                    if self.failures else Step.complete())
        return Step.wait([team.verifier])

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.failures: dict[str, str] = {}

    def snapshot(self) -> dict[str, Any]:
        return dict(self.failures)

    def restore(self, state: Mapping[str, Any]) -> None:
        self.failures = dict(state)


class OrchestratorWorker(SteadyhandWorker):
    kind = "orchestrator_worker"

    def handle(self, ctx: Any, message: Any) -> Any:
        pending = super().handle(ctx, message)
        if isinstance(pending, Step):
            return pending

        async def notify() -> Step:
            step = await pending
            notice = ctx.send(ctx.kernel.orchestrator.verifier, "result",
                              {"result_sha256": ctx.worker_report.result.sha256})
            return replace(step, sends=(notice,))

        return notify()


class VerifierActor(Actor):
    kind = "orchestrator_verifier"

    async def handle(self, ctx: Any, message: Any) -> Step:
        team = ctx.kernel.orchestrator
        if message.kind != "result" or message.sender not in team.briefs:
            return Step.wait(sorted(set(team.briefs) - team.verdicts.keys()) or [team.lead])
        if message.sender in team.verdicts:
            return Step.fail("invalid_message", "duplicate result notice")
        team.authorize_result(message.sender, ctx.agent_id, message.payload)
        result, brief, evidence, grant = team.worker_evidence(ctx, message.sender, message.payload["result_sha256"])

        async def judge(request: str) -> JudgeResponse:
            reply = await ctx.model([{"role": "system", "content": FROZEN_SYSTEM},
                                     {"role": "user", "content": JUDGE_SYSTEM + "\n" + request}],
                                    final_schema=JUDGE_SCHEMA)
            status = "ok" if reply.kind == "text" else "malformed"
            if reply.error_code in {"infrastructure", "backend_error", "backend_timeout", "backend_connection_error",
                                    "invalid_backend_response", "timeout"}:
                status = "unavailable"
            return JudgeResponse(reply.content, status)

        verifier = Verifier(evidence=evidence, judge=judge, require_trusted=self.config.get("require_trusted", False))
        report = await verifier.verify(result, brief, team.artifacts.view(ctx.agent_id), team.ledger)
        ctx.verification = (result, brief, report, grant)
        return Step()


def orchestrator_registry() -> ActorRegistry:
    return ActorRegistry({actor.kind: actor for actor in (LeadPlanner, OrchestratorWorker, VerifierActor)})


def orchestration_security() -> dict[str, Any]:
    return {"version": ORCHESTRATOR_VERSION, "artifact": ARTIFACT_VERSION, "ledger": LEDGER_VERSION,
            "judge_schema_sha256": canonical_hash(JUDGE_SCHEMA), "judge_max_repairs": 0,
            "frozen_system_sha256": canonical_hash(FROZEN_SYSTEM)}
