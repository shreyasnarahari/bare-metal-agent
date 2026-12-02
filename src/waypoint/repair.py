"""The repair ladder R0-R5, its controller, the repair model calls, and the segment loop of ``waypoint``/``adapt``.

A repair mode runs a unit as a loop of **segments**. Each segment is one
ordinary part 3 execution (``execution_started`` ... ``execution_finished``) of
the active plan version through the same scheduler, child episodes, Bulkhead
gates, and journals, with a ``Monitor`` deciding which nodes are DONE. DONE
results carry into the next segment by ``node_reused`` (never re-executed).
Between segments, at a safe boundary with no execution open, the
``RepairController`` picks the cheapest eligible rung for the first failed node
(plan order), records why (``repair_decision``: eligible rungs, excluded rungs
with reasons, the node's rung history, and counts), and acts:

====  =====================================================================
R0    retry the node in a new segment: a transient tool error, the Steadyhand
      policy allows a retry for that error, the tool is idempotent and not
      irreversible, and no effect is unknown
R1    rerun a subtask with a fresh context, same goal, inputs, policy, and
      budget: it failed without a relevant external effect (no successful
      write in its child journals)
R2    decompose a failed subtask into 2-5 children (``waypoint.decompose``),
      or graft the next OR branch (no model call); depth and expanded-node
      ceilings apply across all repairs
R3    patch: replace only the failed node and its descendants; DONE nodes are
      frozen; a new version with its structural diff (``waypoint only``)
R4    replan the whole graph from a bounded, cited failure record; retained
      DONE work only through explicit reuse bindings (``waypoint`` only)
R5    escalate: permission needed, unknown or observed effects, budget spent,
      oscillation, or no eligible rung left (``repair_exhausted`` with the
      rung history); never auto-approved, never a fake success
halt  infrastructure (backend, monitor unavailable): not a repair; the
      unit's bounded infrastructure retry handles it
====  =====================================================================

A rung is eligible only if the mode enables it, the node lists the matching
alternative (``retry rerun decompose patch replan``; ``adapt`` may always
decompose), its safety rule holds, and its counter has room. Observed or
unknown effects exclude R0-R4 (journaled), so a failed repair never silently
climbs past an excluded rung. A version whose hash repeats an earlier executed
plan stops with ``repair_oscillation``. Every repair model call (decompose,
patch, replan; ``Purpose.PLANNER``, slot-leased) is recorded in
``repair_calls.jsonl`` and journaled as ``repair_call``; every new plan goes
through full PlanCheck (remaining-work budget: DONE nodes are already spent)
and the Bulkhead preflight before it can execute, as a ``plan_version``. A
logical ``repair_checkpoint`` follows every segment, decision, and version.

The same loop re-derives a recorded unit in replay: a replay segment runner
serves recorded child episodes, and recorded judge and repair replies are
served by exact request hash, so repairs, versions, and diffs are re-derived,
not trusted.

**Failure record (R3/R4).** ``failure_bundle`` is deterministic: the failed
node id, reason, postcondition, the verdict hash, a bounded excerpt of the
observed output (with its artifact hash: the cited source), and the earlier
versions and decisions. Uncited model prose never becomes evidence.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from toolsmith.api import ChatCompletionRequest
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .check import PlanCheck, Spent
from .decompose import (
    DecompositionError,
    MIN_CHILDREN,
    decompose_prompt_sha256,
    decomposition_request,
    decomposition_schema_sha256,
    graft,
    parse_decomposition,
)
from .judge import bounded_excerpt
from .plan_schema import PLAN_RESPONSE_SCHEMA, _NODE, _closed
from .planir import Node, Plan, PlanIRError
from .tool_contracts import contract_for
from .types import Purpose
from .versions import (
    PlanVersion,
    ReuseBinding,
    descendants,
    patch_plan,
    patch_problems,
    reuse_problems,
    structural_diff,
)

REPAIR_CONFIG_VERSION = 1
RUNGS = ("R0", "R1", "R2", "R3", "R4", "R5")
RUNG_ALTERNATIVE = {"R0": "retry", "R1": "rerun", "R2": "decompose", "R3": "patch", "R4": "replan", "R5": "escalate"}
TRANSIENT_REASONS = frozenset({"tool_error:timeout", "tool_error:rate_limit", "tool_error:server_error"})
RERUN_PREFIXES = ("subtask_output_invalid", "budget_exhausted", "postcondition_failed", "model_call_cap")
PATCH_PREFIXES = ("postcondition_failed", "ref_resolution_failed", "tool_error", "check_not_done", "output_schema_mismatch")
TERMINAL_RUNGS = ("R5", "halt")
REPAIR_MODES = ("waypoint", "adapt")


@dataclass(frozen=True)
class RepairConfig:
    """The frozen repair controls of one repair mode (hashed into its manifest)."""

    rungs: tuple[str, ...] = RUNGS
    max_repairs_per_node: int = 3
    max_repairs_per_run: int = 8
    max_retries_per_node: int = 2
    max_reruns_per_node: int = 1
    max_depth: int = 3  # node depth: top-level nodes (and adapt's direct node) are depth 1
    max_expanded_nodes: int = 12
    max_patches: int = 2
    max_replans: int = 1
    require_listed: bool = True
    failure_summary: str = "deterministic"
    max_failure_excerpt_bytes: int = 2048

    def __post_init__(self) -> None:
        object.__setattr__(self, "rungs", tuple(self.rungs))
        if any(rung not in RUNGS for rung in self.rungs) or "R5" not in self.rungs:
            raise ValueError("rungs are a subset of R0-R5 and always include R5")
        for name in ("max_repairs_per_node", "max_repairs_per_run", "max_retries_per_node", "max_reruns_per_node",
                     "max_expanded_nodes", "max_patches", "max_replans"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 0:
                raise ValueError(f"{name} is a non-negative integer")
        if not 1 <= self.max_depth <= 6:
            raise ValueError("max_depth is in [1, 6]")
        if self.failure_summary != "deterministic":
            raise ValueError("only the deterministic failure record is implemented (the compactor is not wired)")

    def as_dict(self) -> dict[str, Any]:
        return {"version": REPAIR_CONFIG_VERSION, "rungs": list(self.rungs),
                "max_repairs_per_node": self.max_repairs_per_node, "max_repairs_per_run": self.max_repairs_per_run,
                "max_retries_per_node": self.max_retries_per_node, "max_reruns_per_node": self.max_reruns_per_node,
                "max_depth": self.max_depth, "max_expanded_nodes": self.max_expanded_nodes,
                "max_patches": self.max_patches, "max_replans": self.max_replans, "require_listed": self.require_listed,
                "failure_summary": self.failure_summary, "max_failure_excerpt_bytes": self.max_failure_excerpt_bytes}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RepairConfig:
        data = {key: item for key, item in value.items() if key != "version"}
        data["rungs"] = tuple(data["rungs"])
        config = cls(**data)
        if config.as_dict() != dict(value):
            raise ValueError("the recorded repair configuration differs from this code")
        return config

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())


# Failures


@dataclass(frozen=True)
class Failure:
    """The node a decision repairs and what its records prove about effects."""

    node_id: str
    kind: str
    tool: str | None
    effect: str
    state: str
    reason: str
    effects_observed: bool
    unknown_effect: bool

    @property
    def cause(self) -> str:
        return f"{self.state}:{self.reason}"[:120]


def _effects(journals: Sequence[Sequence[Mapping[str, Any]]], registry: Any) -> tuple[bool, bool]:
    """(a write succeeded, a write's handler ran but its result is unknown: a lost acknowledgment or timeout)."""
    wrote = unknown = False
    for records in journals:
        for record in records:
            if record["event"] != "tool_result" or not record.get("handler_called", True):
                continue
            tool = record["tool"]
            if tool not in registry or registry.policy(tool).effect.value == "read":
                continue
            if record["ok"]:
                wrote = True
            else:
                unknown = True
    return wrote, unknown


def content_sha256(plan: Plan) -> str:
    """A plan's content without its version number (oscillation compares content, not revisions)."""
    return canonical_hash({"goal": plan.goal, "nodes": [node.as_dict() for node in plan.nodes],
                           "budget": plan.budget.as_dict()})


def analyze_failure(plan: Plan, results: Mapping[str, Any], registry: Any, run_dir: Any) -> Failure | None:
    """The first node (plan order) that ended in anything but DONE or a dependency skip; ``None`` when all are DONE."""
    from steadyhand.journal import read_journal

    for node in plan.nodes:
        result = results.get(node.id)
        if result is None or result.done:
            continue
        reason = result.reason_code or result.outcome
        if result.outcome == "skipped" and reason == "dependency_not_done":
            continue
        journals = [read_journal(run_dir / episode.journal) for episode in result.episodes()]
        wrote, lost = _effects(journals, registry)
        return Failure(node.id, node.kind, node.tool, node.effect, result.outcome, reason, wrote,
                       reason.startswith("unknown_effect") or lost)
    return None


@dataclass(frozen=True)
class RepairDecision:
    rung: str
    node_id: str
    reason_code: str
    cause: str
    eligible: tuple[str, ...]
    excluded: Mapping[str, str]
    history: tuple[str, ...]
    counts: Mapping[str, int]

    @property
    def terminal(self) -> bool:
        return self.rung in TERMINAL_RUNGS

    def record(self, *, unit_id: str, planning_id: str, decision_index: int, execution_id: str, plan: Plan) -> dict[str, Any]:
        return {"unit_id": unit_id, "planning_id": planning_id, "decision_index": decision_index,
                "execution_id": execution_id, "node_id": self.node_id, "rung": self.rung, "reason_code": self.reason_code,
                "cause": self.cause, "eligible": list(self.eligible), "excluded": dict(sorted(self.excluded.items())),
                "history": list(self.history), "counts": dict(sorted(self.counts.items())), "plan_sha256": plan.sha256,
                "plan_version": plan.plan_version}


class RepairController:
    """Chooses rungs (module docstring) and keeps per-node and per-run counters; restorable from decision records."""

    def __init__(self, config: RepairConfig, mode: str) -> None:
        if mode not in REPAIR_MODES:
            raise ValueError(f"a repair mode is one of {REPAIR_MODES}")
        self.config = config
        self.mode = mode
        self.decisions: list[RepairDecision] = []

    def restore(self, records: Sequence[Mapping[str, Any]]) -> None:
        self.decisions = [decision_from_record(record) for record in records]

    def _count(self, rung: str, node_id: str | None = None) -> int:
        return sum(1 for d in self.decisions if d.rung == rung and (node_id is None or d.node_id == node_id))

    def _listed(self, rung: str, node: Node) -> bool:
        if self.mode == "adapt" and rung == "R2":
            return True
        return not self.config.require_listed or RUNG_ALTERNATIVE[rung] in node.alternatives

    def decide(self, failure: Failure, node: Node, *, group: Mapping[str, Any] | None, depth: int, expanded: int,
               plan_replans: int, room: bool, registry: Any) -> RepairDecision:
        history = tuple(d.rung for d in self.decisions if d.node_id == failure.node_id)
        counts = {"run": len(self.decisions), "node": len(history), "expanded": expanded, "depth": depth}
        excluded: dict[str, str] = {}

        def done(rung: str, reason: str, eligible: Sequence[str] = ()) -> RepairDecision:
            decision = RepairDecision(rung, failure.node_id, reason, failure.cause, tuple(eligible), excluded, history,
                                      counts)
            self.decisions.append(decision)
            return decision

        if failure.state == "infrastructure" and not failure.unknown_effect:
            return done("halt", "infrastructure")
        if failure.unknown_effect:
            excluded.update({rung: "unknown_effect" for rung in RUNGS[:5]})
            return done("R5", "unknown_effects")
        if failure.state == "escalated":
            return done("R5", "permission_required")
        if failure.reason.startswith("wall_budget_exhausted") or failure.reason == "budget_exhausted:max_tool_calls":
            return done("R5", "budget_exhausted")
        if failure.effects_observed:
            excluded.update({rung: "effects_observed" for rung in RUNGS[:5]})
            return done("R5", "unknown_effects" if group is not None else "effects_observed")
        if len(self.decisions) >= self.config.max_repairs_per_run or len(history) >= self.config.max_repairs_per_node:
            return done("R5", "repair_exhausted")
        eligible: list[str] = []
        typed: list[str] = []  # rungs whose failure type matched, whether or not a counter had room

        def consider(rung: str, applies: bool, limit_ok: bool, why: str) -> None:
            if rung not in self.config.rungs:
                excluded[rung] = "disabled"
            elif not applies:
                excluded[rung] = why
            elif not self._listed(rung, node) and not (rung == "R2" and _next_branch(group) is not None):
                excluded[rung] = "not_listed"  # an OR group's next branch was declared by its decomposed parent
            elif not limit_ok:
                typed.append(rung)
                excluded[rung] = "limit"
            elif rung in ("R2", "R3", "R4") and not room and not (rung == "R2" and _next_branch(group) is not None):
                typed.append(rung)
                excluded[rung] = "model_call_budget"
            else:
                typed.append(rung)
                eligible.append(rung)

        policy = registry.policy(failure.tool) if failure.kind == "tool" and failure.tool in registry else None
        contract = contract_for(failure.tool) if failure.kind == "tool" else None
        retry = policy is not None and policy.retry is not None and failure.reason.split(":", 1)[-1] in policy.retry.on
        safe_retry = (failure.kind == "tool" and policy is not None and policy.idempotent and retry
                      and not (contract is not None and contract.irreversible))
        if failure.reason in TRANSIENT_REASONS:
            # A transient failure is only ever retried (R0) or escalated: a patch or replan around it would repeat it.
            excluded.update({rung: "transient_failure" for rung in ("R1", "R2", "R3", "R4")})
            if not safe_retry:
                excluded["R0"] = "non_idempotent_or_irreversible"
                return done("R5", "unsafe_retry")
            if "R0" not in self.config.rungs or not self._listed("R0", node):
                excluded["R0"] = "disabled" if "R0" not in self.config.rungs else "not_listed"
                return done("R5", "no_eligible_rung")
            if self._count("R0", failure.node_id) >= self.config.max_retries_per_node:
                excluded["R0"] = "limit"
                return done("R5", "repair_exhausted")
            return done("R0", "transient_tool_error", ["R0"])
        consider("R0", False, True, "not_transient")
        consider("R1", failure.kind == "subtask" and failure.state == "failed" and failure.reason.startswith(RERUN_PREFIXES),
                 self._count("R1", failure.node_id) < self.config.max_reruns_per_node, "not_a_rerunnable_subtask")
        next_branch = _next_branch(group)
        decomposable = (failure.kind == "subtask" and failure.effect != "irreversible"
                        and failure.state in ("failed", "did_not_fit"))
        consider("R2", next_branch is not None or decomposable,
                 next_branch is not None or (depth < self.config.max_depth
                                             and expanded + MIN_CHILDREN <= self.config.max_expanded_nodes
                                             and self._count("R2", failure.node_id) == 0),
                 "not_a_decomposable_subtask")
        if excluded.get("R2") == "limit" and next_branch is None and decomposable and depth >= self.config.max_depth:
            excluded["R2"] = "depth_limit"
        waypoint = self.mode == "waypoint"
        consider("R3", waypoint and failure.state == "failed" and failure.reason.startswith(PATCH_PREFIXES),
                 self._count("R3") < self.config.max_patches, "adapt_mode" if not waypoint else "not_patchable")
        consider("R4", waypoint and failure.state in ("failed", "did_not_fit"),
                 self._count("R4") < min(self.config.max_replans, plan_replans), "adapt_mode" if not waypoint else "not_replannable")
        if eligible:
            rung = eligible[0]
            reason = "or_next_branch" if rung == "R2" and next_branch is not None else {
                "R0": "transient_tool_error", "R1": "subtask_failed_without_effect", "R2": "decompose_failed_subtask",
                "R3": "observation_invalidates_subgraph", "R4": "replan_from_failure"}[rung]
            return done(rung, reason, eligible)
        if excluded.get("R2") == "depth_limit" and not any(excluded.get(rung) == "limit" for rung in RUNGS[:5]):
            return done("R5", "depth_limit")  # the last monitored failure is the result at the depth ceiling
        return done("R5", "repair_exhausted" if typed else "no_eligible_rung")


def decision_from_record(record: Mapping[str, Any]) -> RepairDecision:
    return RepairDecision(record["rung"], record["node_id"], record["reason_code"], record["cause"], tuple(record["eligible"]),
                          dict(record["excluded"]), tuple(record["history"]), dict(record["counts"]))


def _next_branch(group: Mapping[str, Any] | None) -> int | None:
    if group is None or group.get("combinator") != "or":
        return None
    branch = int(group["branch"]) + 1
    return branch if branch < len(group["children"]) else None


# Repair model calls

PATCH_PROMPT_VERSION = "patch-v1.0"
PATCH_PROMPT = """A step of a running plan failed its check, so it and every step after it that depends on it must be replaced. You never run tools yourself.
Steps that already finished are frozen; do not repeat them. Answer one JSON object {"nodes": [<PlanIR nodes>]} with 1 to 8 replacement steps.
Replacement steps may depend on frozen steps and on each other (earlier first). Base them on the cited observation, which shows why the old steps were wrong. If the observation shows the task needs no change, replace the failed steps with the reads that confirm that."""
REPLAN_PROMPT_VERSION = "replan-v1.0"
REPLAN_PROMPT = """The plan for this task went wrong and needs a complete new PlanIR v1 plan. You never run tools yourself.
Answer one JSON object {"plan": <PlanIR plan>, "reuse": [{"node": <new id>, "reuse_of": <finished id>}]}. A finished step listed below may be reused only through "reuse", with the same tool, goal, arguments, outputs, and check; it is never run again. Base the plan on the cited failure."""
PATCH_SCHEMA_NAME, REPLAN_SCHEMA_NAME = "waypoint_patch_v1", "waypoint_replan_v1"
PATCH_SCHEMA = _closed({"nodes": {"type": "array", "items": _NODE}})
REPLAN_SCHEMA = _closed({"plan": PLAN_RESPONSE_SCHEMA,
                         "reuse": {"type": "array", "items": _closed({"node": {"type": "string"},
                                                                      "reuse_of": {"type": "string"}})}})
MAX_PATCH_NODES = 8
STAGE_IDENTITY = {
    "decompose": (decompose_prompt_sha256, decomposition_schema_sha256),
    "patch": (lambda: canonical_hash({"version": PATCH_PROMPT_VERSION, "system": PATCH_PROMPT}),
              lambda: canonical_hash({"name": PATCH_SCHEMA_NAME, "schema": PATCH_SCHEMA})),
    "replan": (lambda: canonical_hash({"version": REPLAN_PROMPT_VERSION, "system": REPLAN_PROMPT}),
               lambda: canonical_hash({"name": REPLAN_SCHEMA_NAME, "schema": REPLAN_SCHEMA})),
}


def repair_prompts_identity() -> dict[str, Any]:
    return {stage: {"prompt_sha256": prompt(), "schema_sha256": schema()} for stage, (prompt, schema) in STAGE_IDENTITY.items()}


def _request(model: str, max_tokens: int, temperature: float, seed: int, system: str, user: str, name: str,
             schema: Mapping[str, Any]) -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": user}], tools=[],
        tool_choice=None, max_tokens=max_tokens, temperature=temperature, seed=seed,
        response_format={"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": dict(schema)}},
        chat_template_kwargs={"enable_thinking": False},
    )


def patch_request(planner: Any, *, task_goal: str, plan: Plan, replaced: Sequence[str], frozen: Sequence[str],
                  failure: Mapping[str, Any], catalog: str) -> ChatCompletionRequest:
    user = "\n".join([f"Task: {task_goal}", "", "Current plan:", plan.canonical_json(), "",
                      f"Replace these steps: {list(replaced)}", f"Frozen finished steps: {list(frozen)}", "",
                      "Failure (cited):", json.dumps(dict(failure), ensure_ascii=False, sort_keys=True), "", "Tools:", catalog])
    return _request(planner.model, planner.max_plan_tokens, planner.temperature, planner.seed, PATCH_PROMPT, user,
                    PATCH_SCHEMA_NAME, PATCH_SCHEMA)


def replan_request(planner: Any, *, task_goal: str, plan: Plan, done: Mapping[str, Any], failure: Mapping[str, Any],
                   catalog: str) -> ChatCompletionRequest:
    user = "\n".join([f"Task: {task_goal}", "", "Previous plan:", plan.canonical_json(), "",
                      "Finished steps that may be reused (id: output):",
                      *[f"- {node_id}: {text}" for node_id, text in done.items()], "",
                      "Failure (cited):", json.dumps(dict(failure), ensure_ascii=False, sort_keys=True), "", "Tools:", catalog])
    return _request(planner.model, planner.max_plan_tokens, planner.temperature, planner.seed, REPLAN_PROMPT, user,
                    REPLAN_SCHEMA_NAME, REPLAN_SCHEMA)


class _StageProfile:
    def __init__(self, value: str) -> None:
        self.value = value


class RepairCaller:
    """One slot-leased, recorded, journaled repair model call (decompose, patch, or replan)."""

    def __init__(self, model: Any, *, model_sha256: str, leaser: Any = None, owner: str = "repair",
                 call_sink: Callable[[dict[str, Any]], Any] | None = None,
                 release: Callable[[str], Any] | None = None) -> None:
        from .planner import NullLeaser

        self.model = model
        self.model_sha256 = model_sha256
        self.leaser = leaser or NullLeaser()
        self.owner = owner
        self.call_sink = call_sink
        self.release = release  # ends the call's slot pin, so a later segment's node agents can lease that slot
        self.suppress: set[int] = set()  # resume: decisions whose call is already journaled (served from records)

    def call(self, *, stage: str, rung: str, unit_id: str, planning_id: str, decision_index: int,
             request: ChatCompletionRequest, emit: Callable[..., Any]) -> Any:
        from .planir import candidate_sha256
        from .planner import CallKey, ModelCallCapReached, ModelReply, ZERO_USAGE, request_sha256

        prompt, schema = (item() for item in STAGE_IDENTITY[stage])
        digest = request_sha256(stage, decision_index, _StageProfile(stage), request)
        key = CallKey(planning_id, stage, decision_index, stage, digest, prompt, schema)
        started = time.perf_counter()
        lease_info = None
        try:
            with self.leaser.leased(self.owner, Purpose.PLANNER) as lease:
                if lease is not None:
                    lease_info = {"slot_id": getattr(lease, "slot_id", None),
                                  "waited_s": round(float(getattr(lease, "waited_s", 0.0)), 4)}
                reply = self.model.call(request, key=key, id_slot=getattr(lease, "slot_id", None), stream=False)
        except ModelCallCapReached:
            reply = ModelReply("cap_reached", None, None, 0, dict(ZERO_USAGE), None, "model_call_cap")
        finally:
            if self.release is not None:
                self.release(self.owner)
        if decision_index in self.suppress:
            return reply
        if self.call_sink is not None:
            self.call_sink({"planning_id": planning_id, "decision_index": decision_index, **key.as_dict(),
                            "reply": reply.semantic()})
        emit("repair_call", unit_id=unit_id, planning_id=planning_id, decision_index=decision_index, rung=rung, stage=stage,
             request_sha256=digest, response_sha256=reply.sha256 if reply.status != "cap_reached" else None,
             candidate_sha256=candidate_sha256(reply.content) if reply.content is not None else None, status=reply.status,
             prompt_sha256=prompt, schema_sha256=schema, model_sha256=self.model_sha256,
             usage={"prompt_tokens": int(reply.usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(reply.usage.get("completion_tokens", 0))},
             diagnostic=(f"{reply.status}: {reply.error_code}"[:300] if reply.status != "ok" else None),
             timings={"elapsed_ms": round((time.perf_counter() - started) * 1000.0, 3)}, lease=lease_info)
        return reply


class RecordedRepairModel:
    """Serves recorded repair replies by exact request hash (replay; resume falls back to the live model)."""

    def __init__(self, recordings: Sequence[Mapping[str, Any]], *, fallback: Any = None) -> None:
        self.queues: dict[str, list[Mapping[str, Any]]] = {}
        for record in recordings:
            self.queues.setdefault(record["request_sha256"], []).append(record)
        self.fallback = fallback

    def call(self, request: Any, *, key: Any, id_slot: int | None, stream: bool) -> Any:
        from .planner import ModelReply
        from .replay import ReplayMismatch

        queue = self.queues.get(key.request_sha256)
        if not queue:
            if self.fallback is not None:
                return self.fallback.call(request, key=key, id_slot=id_slot, stream=stream)
            raise ReplayMismatch("the code asked for a repair reply the records do not have", field="repair_calls")
        record = queue.pop(0)
        for name in ("prompt_sha256", "schema_sha256", "stage"):
            if record.get(name) != getattr(key, name):
                raise ReplayMismatch(f"the recorded repair call has another {name}", field=name)
        return ModelReply.from_semantic(record["reply"])


def read_repair_calls(path: Any) -> list[dict[str, Any]]:
    from pathlib import Path

    path = Path(path)
    if not path.exists():
        return []
    return [strict_json_loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# Failure record


def failure_bundle(plan: Plan, failure: Failure, verdict: Mapping[str, Any] | None, artifacts: Any,
                   decisions: Sequence[Mapping[str, Any]], versions: Sequence[Mapping[str, Any]], *,
                   max_bytes: int) -> dict[str, Any]:
    """The deterministic, bounded, cited failure record a patch or replan sees (module docstring)."""
    node = next(node for node in plan.nodes if node.id == failure.node_id)
    observed, source = None, None
    if verdict is not None and verdict.get("output") is not None:
        from .artifacts import ArtifactHandle

        handle = ArtifactHandle.from_dict(verdict["output"])
        try:
            observed = bounded_excerpt(artifacts.get(handle, for_replay=True), max_bytes)
            source = {"artifact": handle.sha256, "verdict_sha256": verdict.get("verdict_sha256")}
        except Exception:  # noqa: BLE001 - an unreadable observation is simply not cited
            observed = None
    return {
        "node": failure.node_id, "goal": node.goal, "state": failure.state, "reason": failure.reason,
        "postcondition": node.post.as_dict() if node.post is not None else None,
        "monitor_reason": verdict.get("reason_code") if verdict is not None else None,
        "observed": observed, "source": source,
        "decisions": [{"node": d["node_id"], "rung": d["rung"], "reason": d["reason_code"]} for d in decisions][-8:],
        "versions": [{"plan_version": v["plan_version"], "cause": v["cause"], "accepted": v["accepted"]}
                     for v in versions][-8:],
    }


# The segment loop


@dataclass
class Segment:
    """One executed segment: its execution id, every node result, and the finalizer result when all were DONE."""

    execution_id: str
    results: dict[str, Any]
    wall_stopped: bool = False
    solver: Any = None
    verdicts: dict[str, Mapping[str, Any]] = field(default_factory=dict)
    judge_calls: int = 0
    judge_usage: dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})


class SegmentRunner(Protocol):
    def run(self, plan: Plan, *, index: int, resumed_from: str | None, reused: Mapping[str, tuple[Any, str | None]],
            preflight: Any, approval: Any, spent: Spent) -> Segment: ...


@dataclass
class LoopState:
    """Everything a repair loop carries between segments (rebuilt from records on resume)."""

    plan: Plan
    preflight: Any
    approval: Any = None
    carried: dict[str, tuple[Any, str | None]] = field(default_factory=dict)  # node -> (DONE result, reuse_of)
    last_execution: str | None = None
    segment: int = 0
    versions: list[dict[str, Any]] = field(default_factory=list)
    executed: list[str] = field(default_factory=list)  # plan hashes that ran, in order
    groups: dict[str, dict[str, Any]] = field(default_factory=dict)  # node id -> its decomposition group
    decompositions: dict[str, dict[str, Any]] = field(default_factory=dict)  # group id -> decomposition answer
    depth: dict[str, int] = field(default_factory=dict)
    expanded: int = 0
    decisions: list[dict[str, Any]] = field(default_factory=list)
    segments: list[Segment] = field(default_factory=list)
    repair_calls: int = 0
    repair_usage: dict[str, int] = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    skipped_groups: set[str] = field(default_factory=set)


@dataclass
class LoopOutcome:
    state: LoopState
    results: dict[str, Any]
    solver: Any
    label: str
    node_state: str | None = None
    node_reason: str | None = None
    wall_stopped: bool = False


class RepairLoop:
    """Drives segments and repairs for one unit attempt (module docstring); the same code live and in replay."""

    def __init__(self, *, mode: str, config: RepairConfig, unit_id: str, planning_id: str, task_goal: str, registry: Any,
                 context: Any, budget: Any, approver: Any, artifacts: Any, run_dir: Any, emit: Callable[..., Any],
                 segments: SegmentRunner, caller: RepairCaller, planner: Any, spent: Spent) -> None:
        self.mode, self.config, self.unit_id, self.planning_id = mode, config, unit_id, planning_id
        self.task_goal, self.registry, self.context, self.budget = task_goal, registry, context, budget
        self.approver, self.artifacts, self.run_dir, self.emit = approver, artifacts, run_dir, emit
        self.segments, self.caller, self.planner, self.base_spent = segments, caller, planner, spent
        self.controller = RepairController(config, mode)

    # Accounting

    def spent(self, state: LoopState) -> Spent:
        """Everything actually spent so far: planning, node agents (each result once), judges, and repair calls."""
        calls = self.base_spent.llm_calls + state.repair_calls
        prompt = self.base_spent.prompt_tokens + state.repair_usage["prompt_tokens"]
        completion = self.base_spent.completion_tokens + state.repair_usage["completion_tokens"]
        for segment in state.segments:
            for result in segment.results.values():
                if result.execution_id != segment.execution_id:
                    continue  # a reused result was counted in the segment that produced it
                calls += result.model_calls
                prompt += int(result.usage.get("prompt_tokens", 0))
                completion += int(result.usage.get("completion_tokens", 0))
            calls += segment.judge_calls
            prompt += segment.judge_usage["prompt_tokens"]
            completion += segment.judge_usage["completion_tokens"]
        return Spent(calls, prompt, completion)

    def room(self, state: LoopState) -> bool:
        return self.spent(state).llm_calls + 1 + self.budget.finalizer_calls <= self.budget.max_llm_calls

    def checkpoint(self, state: LoopState, kind: str, results: Mapping[str, Any]) -> None:
        self.emit("repair_checkpoint", unit_id=self.unit_id, planning_id=self.planning_id, kind=kind,
                  journal_prefix_sha256=None, plan_sha256=state.plan.sha256, plan_version=state.plan.plan_version,
                  node_states={node.id: (results[node.id].outcome if node.id in results else "pending")
                               for node in state.plan.nodes},
                  done_artifacts={node_id: result.output.sha256 for node_id, result in sorted(results.items())
                                  if result.done and result.output is not None},
                  versions=[version["plan_sha256"] for version in state.versions if version["accepted"]],
                  decisions=len(state.decisions))

    def carried_results(self, state: LoopState) -> dict[str, Any]:
        return {node_id: result for node_id, (result, _) in state.carried.items()}

    # The loop

    def run(self, state: LoopState, *, pending: str = "execute") -> LoopOutcome:
        """Run from ``pending``: ``execute`` (a segment), ``decide``, ``act:<index>`` (perform a recorded decision whose
        version was never recorded: resume), or ``ending`` (the recorded terminal decision ends the unit: resume)."""
        segment = state.segments[-1] if state.segments else None
        while True:
            if pending == "execute":
                segment = self.segments.run(state.plan, index=state.segment, resumed_from=state.last_execution,
                                            reused=dict(state.carried), preflight=state.preflight, approval=state.approval,
                                            spent=self.spent(state))
                state.segments.append(segment)
                state.last_execution = segment.execution_id
                state.executed.append(content_sha256(state.plan))
                state.carried = {node_id: (result, state.carried.get(node_id, (None, None))[1])
                                 for node_id, result in segment.results.items() if result.done}
                self._or_succeeded(state, segment)
                self.checkpoint(state, "segment", segment.results)
                pending = "decide"
            assert segment is not None
            failure = analyze_failure(state.plan, segment.results, self.registry, self.run_dir)
            if failure is None:
                solver = segment.solver
                return LoopOutcome(state, segment.results, solver, "completed" if solver is not None and solver.answered
                                   else f"solver:{solver.status if solver is not None else 'solver_evidence_missing'}")
            node = next(node for node in state.plan.nodes if node.id == failure.node_id)
            group = state.groups.get(node.id)
            if pending == "ending":
                return self._ending(state, segment, failure, decision_from_record(state.decisions[-1]))
            if pending.startswith("act:"):
                index = int(pending[len("act:"):])
                decision = decision_from_record(state.decisions[index])
            else:
                decision = self.controller.decide(failure, node, group=group, depth=state.depth.get(node.id, 1),
                                                  expanded=state.expanded, plan_replans=state.plan.budget.max_replans,
                                                  room=self.room(state), registry=self.registry)
                index = self._record(state, segment, decision)
                if decision.terminal:
                    if decision.reason_code == "unknown_effects" and group is not None:
                        self._skip_rest(state, group, "unknown_effects")
                    return self._ending(state, segment, failure, decision)
            pending = self.act(state, segment, failure, node, decision, index)
            if pending in ("permission", "oscillation"):
                reason = "permission_required" if pending == "permission" else "repair_oscillation"
                terminal = RepairDecision("R5", failure.node_id, reason, failure.cause, (), {},
                                          tuple(d["rung"] for d in state.decisions if d["node_id"] == failure.node_id),
                                          {"run": len(state.decisions)})
                self.controller.decisions.append(terminal)
                self._record(state, segment, terminal)
                return self._ending(state, segment, failure, terminal)
            if pending == "halt":  # the repair model is unavailable: infrastructure, never a semantic failure
                return LoopOutcome(state, segment.results, None, "node:infrastructure", "infrastructure",
                                   "repair_model_unavailable", segment.wall_stopped)

    def _record(self, state: LoopState, segment: Segment, decision: RepairDecision) -> int:
        index = len(state.decisions)
        record = decision.record(unit_id=self.unit_id, planning_id=self.planning_id, decision_index=index,
                                 execution_id=segment.execution_id, plan=state.plan)
        self.emit("repair_decision", **record)
        state.decisions.append(record)
        self.checkpoint(state, "decision", segment.results)
        return index

    def act(self, state: LoopState, segment: Segment, failure: Failure, node: Node, decision: RepairDecision,
            index: int) -> str:
        """Carry out a non-terminal decision: ``execute`` (a new segment), ``decide`` (the repair was rejected), or a
        terminal ``permission``/``oscillation``/``halt``."""
        if decision.rung in ("R0", "R1"):
            state.segment += 1
            return "execute"
        version = max([state.plan.plan_version] + [v["plan_version"] for v in state.versions]) + 1
        done = set(state.carried)
        verdict = segment.verdicts.get(failure.node_id)
        bundle = failure_bundle(state.plan, failure, verdict, self.artifacts, state.decisions, state.versions,
                                max_bytes=self.config.max_failure_excerpt_bytes)
        from .planner import tool_catalog

        catalog = tool_catalog(self.registry, [name for name in self.registry.names()
                                               if name in self.context.task_policy.tools])
        candidate: Plan | None = None
        problems: list[str] = []
        group_record: dict[str, Any] | None = None
        reuse: list[ReuseBinding] = []
        carried = dict(state.carried)
        try:
            if decision.rung == "R2":
                current = state.groups.get(node.id)
                branch = _next_branch(current)
                if branch is not None:
                    answer = state.decompositions[current["group_id"]]
                    parent = Node.from_dict(answer["parent"])
                    decomposition = parse_decomposition(json.dumps(answer["decomposition"]), parent)
                    candidate, group_record = graft(_ungraft(state.plan, current, parent), decomposition, version=version,
                                                    made_at=current["made_at"], branch=branch)
                    group_record["depth"] = current["depth"]
                else:
                    request = decomposition_request(self.planner.model, self.planner.max_plan_tokens,
                                                    self.planner.temperature, self.planner.seed, task_goal=self.task_goal,
                                                    parent=node, failure=bundle, catalog=catalog)
                    reply = self._call(state, "decompose", decision.rung, index, request)
                    if reply.status == "unavailable":
                        return "halt"
                    decomposition = parse_decomposition(reply.content if reply.status == "ok" else None, node)
                    candidate, group_record = graft(state.plan, decomposition, version=version, made_at=version)
                    group_record["depth"] = state.depth.get(node.id, 1) + 1
                    state.decompositions[group_record["group_id"]] = {"parent": node.as_dict(),
                                                                       "decomposition": decomposition.as_dict()}
            elif decision.rung == "R3":
                replaced = descendants(state.plan, {failure.node_id})
                request = patch_request(self.planner, task_goal=self.task_goal, plan=state.plan,
                                        replaced=[n.id for n in state.plan.nodes if n.id in replaced],
                                        frozen=[n.id for n in state.plan.nodes if n.id in done], failure=bundle,
                                        catalog=catalog)
                reply = self._call(state, "patch", decision.rung, index, request)
                if reply.status == "unavailable":
                    return "halt"
                candidate = patch_plan(state.plan, replaced, _parse_patch(reply.content if reply.status == "ok" else None),
                                       version)
                problems = patch_problems(state.plan, candidate, replaced, done)
                kept = {n.id for n in candidate.nodes}
                carried = {node_id: item for node_id, item in state.carried.items() if node_id in kept}
            elif decision.rung == "R4":
                results = self.carried_results(state)
                excerpts = {node_id: bounded_excerpt(self.artifacts.get(result.output, for_replay=True),
                                                     self.config.max_failure_excerpt_bytes)
                            for node_id, result in sorted(results.items()) if result.output is not None}
                request = replan_request(self.planner, task_goal=self.task_goal, plan=state.plan, done=excerpts,
                                         failure=bundle, catalog=catalog)
                reply = self._call(state, "replan", decision.rung, index, request)
                if reply.status == "unavailable":
                    return "halt"
                candidate, pairs = _parse_replan(reply.content if reply.status == "ok" else None, version)
                reuse = [ReuseBinding(new, old, results[old].result_sha256 if old in results else "0" * 64)
                         for new, old in pairs]
                problems = reuse_problems(state.plan, candidate, reuse, results, self.artifacts)
                carried = {b.node: (results[b.reuse_of], b.reuse_of) for b in reuse if b.reuse_of in results}
        except (DecompositionError, _ParseError, PlanIRError, ValueError) as exc:
            problems, candidate = [str(exc)[:200]], None
        if candidate is None or problems:
            self._version(state, index, decision, failure, candidate, problems, group_record, reuse, None, carried)
            return "decide"
        if content_sha256(candidate) in state.executed:
            self._version(state, index, decision, failure, candidate, ["repair_oscillation: the plan already ran"],
                          group_record, reuse, None, carried)
            return "oscillation"
        check = PlanCheck.check(candidate, self.registry, self.context, self.budget, spent=self.spent(state),
                                expected_version=version, done=set(carried))
        accepted, approval = check.accepted, None
        codes = set(check.codes())
        if not accepted and codes and codes <= {"policy_ask"} and check.preflight is not None:
            from .security import approve_plan

            approved, answers = approve_plan(check.preflight, self.approver)
            if not approved:
                self._version(state, index, decision, failure, candidate, [], group_record, reuse, check, carried)
                return "permission"
            accepted, approval = True, [answer.as_dict() for answer in answers]
        self._version(state, index, decision, failure, candidate, [], group_record, reuse, check, carried,
                      accepted=accepted, approval=approval)
        if not accepted:
            return "decide"
        state.plan, state.preflight, state.approval, state.carried = candidate, check.preflight, approval, carried
        state.segment += 1
        if group_record is not None:
            if group_record.get("branch") in (None, 0):
                state.expanded += len(group_record["children"])
            for child in group_record["children"]:
                state.depth[child] = group_record["depth"]
                state.groups[child] = group_record
        return "execute"

    def _call(self, state: LoopState, stage: str, rung: str, index: int, request: ChatCompletionRequest) -> Any:
        reply = self.caller.call(stage=stage, rung=rung, unit_id=self.unit_id, planning_id=self.planning_id,
                                 decision_index=index, request=request, emit=self.emit)
        if reply.status != "cap_reached" and index not in self.caller.suppress:  # a resumed call was counted already
            state.repair_calls += 1
            state.repair_usage["prompt_tokens"] += int(reply.usage.get("prompt_tokens", 0))
            state.repair_usage["completion_tokens"] += int(reply.usage.get("completion_tokens", 0))
        return reply

    def _version(self, state: LoopState, index: int, decision: RepairDecision, failure: Failure, candidate: Plan | None,
                 problems: Sequence[str], group: Mapping[str, Any] | None, reuse: Sequence[ReuseBinding], check: Any,
                 carried: Mapping[str, Any], *, accepted: bool = False, approval: Any = None) -> None:
        """Record a version: accepted, or rejected with its problems (a rejected candidate never executes)."""
        number = max([state.plan.plan_version] + [v["plan_version"] for v in state.versions]) + 1
        if candidate is None:  # nothing usable parsed: recorded as a rejected copy of the parent
            candidate = Plan(number, state.plan.goal, state.plan.nodes, state.plan.budget)
        diagnostics = [d.as_dict() for d in check.diagnostics] if check is not None else []
        diagnostics += [{"code": "repair_rejected", "message": problem[:240]} for problem in problems]
        parent = state.plan
        version = PlanVersion(self.planning_id, index, candidate, parent.plan_version, parent.sha256, decision.rung,
                              (failure.node_id,), structural_diff(parent, candidate), tuple(reuse),
                              dict(group) if group is not None else None, bool(accepted and not problems),
                              tuple(diagnostics[:64]), tuple(approval) if approval else None)
        record = version.record(self.unit_id)
        self.emit("plan_version", **record)
        state.versions.append(record)
        self.checkpoint(state, "version", {node_id: item[0] for node_id, item in carried.items()})

    def _or_succeeded(self, state: LoopState, segment: Segment) -> None:
        for node_id, result in segment.results.items():
            group = state.groups.get(node_id)
            if group is not None and group["combinator"] == "or" and result.done and group["stand_in"] == node_id:
                self._skip_rest(state, group, "or_branch_succeeded")

    def _skip_rest(self, state: LoopState, group: Mapping[str, Any], reason: str) -> None:
        if group["group_id"] in state.skipped_groups or group["combinator"] != "or":
            return
        state.skipped_groups.add(group["group_id"])
        for child in group["children"][int(group["branch"] or 0) + 1:]:
            self.emit("branch_skipped", unit_id=self.unit_id, planning_id=self.planning_id, group_id=group["group_id"],
                      node_id=child, reason=reason)

    def _ending(self, state: LoopState, segment: Segment, failure: Failure, decision: RepairDecision) -> LoopOutcome:
        if decision.rung == "halt":
            return LoopOutcome(state, segment.results, None, f"node:{failure.state}", failure.state, failure.reason,
                               segment.wall_stopped)
        reason = decision.reason_code
        if reason == "permission_required":
            return LoopOutcome(state, segment.results, None, "repair:escalated", "escalated", failure.reason)
        budget = reason == "budget_exhausted"
        return LoopOutcome(state, segment.results, None, f"repair:{reason}", failure.state,
                           "budget_exhausted" if budget else failure.reason, segment.wall_stopped or budget)


def _ungraft(plan: Plan, group: Mapping[str, Any], parent: Node) -> Plan:
    """The plan with an OR group's current branch replaced by its parent again (so the next branch can be grafted)."""
    from .versions import map_refs

    stand_in = group["stand_in"]
    nodes = []
    for node in plan.nodes:
        if node.id == stand_in:
            nodes.append(parent)
        else:
            nodes.append(map_refs(node, {stand_in: parent.id}))
    return Plan(plan.plan_version, plan.goal, tuple(nodes), plan.budget)


class _ParseError(ValueError):
    pass


def _parse_patch(text: str | None) -> list[Node]:
    if text is None:
        raise _ParseError("patch_missing: no answer")
    try:
        value = strict_json_loads(text)
    except StrictJSONError:
        raise _ParseError("patch_invalid: not strict JSON") from None
    if not isinstance(value, dict) or set(value) != {"nodes"} or not isinstance(value["nodes"], list) \
            or not 1 <= len(value["nodes"]) <= MAX_PATCH_NODES:
        raise _ParseError(f"patch_invalid: exactly {{nodes: [1..{MAX_PATCH_NODES} nodes]}}")
    return [Node.from_dict(item, f"/nodes/{index}") for index, item in enumerate(value["nodes"])]


def _parse_replan(text: str | None, version: int) -> tuple[Plan, list[tuple[str, str]]]:
    if text is None:
        raise _ParseError("replan_missing: no answer")
    try:
        value = strict_json_loads(text)
    except StrictJSONError:
        raise _ParseError("replan_invalid: not strict JSON") from None
    if not isinstance(value, dict) or set(value) != {"plan", "reuse"} or not isinstance(value["reuse"], list):
        raise _ParseError("replan_invalid: exactly {plan, reuse}")
    plan = Plan.from_dict(value["plan"])
    pairs = []
    for item in value["reuse"]:
        if not isinstance(item, dict) or set(item) != {"node", "reuse_of"}:
            raise _ParseError("replan_invalid: reuse items are {node, reuse_of}")
        pairs.append((str(item["node"]), str(item["reuse_of"])))
    return Plan(version, plan.goal, plan.nodes, plan.budget), pairs


# Metrics (from records)


def repair_metrics(records: Sequence[Mapping[str, Any]], unit_id: str, *, final_plan_sha256: str | None = None
                   ) -> dict[str, Any]:
    """Per-unit repair metrics derived from the journal alone (module docstring of the part 4 plan).

    ``repair_locality`` averages, over R2/R3/R4 versions, retained DONE nodes / DONE nodes before the version (null
    when no version had DONE work); ``wasted_tokens`` counts node-agent tokens of results that the final segment does
    not carry; ``irreversible_effect_violations`` counts irreversible tool calls that ran in a result the final
    segment does not carry (an effect later invalidated)."""
    executions = [r for r in records if r["event"] == "execution_started" and r["unit_id"] == unit_id]
    ids = {r["execution_id"] for r in executions}
    finished = [r for r in records if r["event"] == "node_finished" and r["execution_id"] in ids]
    reused = [r for r in records if r["event"] == "node_reused" and r["execution_id"] in ids]
    decisions = [r for r in records if r["event"] == "repair_decision" and r["unit_id"] == unit_id]
    versions = [r for r in records if r["event"] == "plan_version" and r["unit_id"] == unit_id]
    last = executions[-1]["execution_id"] if executions else None
    final = {r["result_sha256"] for r in finished if r["execution_id"] == last and r["outcome"] == "done"}
    final |= {r["result_sha256"] for r in reused if r["execution_id"] == last}
    wasted = sum(int(r["usage"].get("prompt_tokens", 0)) + int(r["usage"].get("completion_tokens", 0))
                 for r in finished if r["result_sha256"] not in final)
    violations = 0
    for record in finished:
        tool = record["result"].get("tool")
        contract = contract_for(tool)
        if contract is not None and contract.irreversible and record["tool_calls"] > 0 \
                and record["result_sha256"] not in final:
            violations += 1
    locality = []
    done_by_execution: dict[str, set[str]] = {}
    for record in finished + reused:
        if record["event"] == "node_reused" or record["outcome"] == "done":
            done_by_execution.setdefault(record["execution_id"], set()).add(record["node_id"])
    order = [r["execution_id"] for r in executions]
    for version in [v for v in versions if v["accepted"]]:
        before = [e for e in order if any(d["decision_index"] == version["decision_index"] and d["execution_id"] == e
                                          for d in decisions)]
        if not before:
            continue
        done_before = done_by_execution.get(before[0], set())
        position = order.index(before[0])
        after = order[position + 1] if position + 1 < len(order) else None
        reused_after = {r["node_id"]: r.get("reuse_of", r["node_id"]) for r in reused if r["execution_id"] == after}
        retained = set(reused_after.values()) & done_before  # DONE ids carried on (an R4 binding names its source id)
        if done_before:
            locality.append(len(retained) / len(done_before))
    rungs = [d["rung"] for d in decisions]
    return {
        "unit_id": unit_id, "segments": len(executions), "decisions": len(decisions),
        "rungs": {rung: rungs.count(rung) for rung in sorted(set(rungs))},
        "replans": rungs.count("R3") + rungs.count("R4"), "versions": len(versions),
        "accepted_versions": sum(1 for v in versions if v["accepted"]),
        "repair_locality": (sum(locality) / len(locality)) if locality else None,
        "wasted_tokens": wasted, "irreversible_effect_violations": violations,
        "final_plan_sha256": final_plan_sha256,
    }


__all__ = [
    "Failure",
    "LoopOutcome",
    "LoopState",
    "PATCH_PROMPT",
    "PATCH_SCHEMA",
    "REPAIR_CONFIG_VERSION",
    "REPAIR_MODES",
    "REPLAN_PROMPT",
    "REPLAN_SCHEMA",
    "RUNGS",
    "RUNG_ALTERNATIVE",
    "RecordedRepairModel",
    "RepairCaller",
    "RepairConfig",
    "RepairController",
    "RepairDecision",
    "RepairLoop",
    "Segment",
    "SegmentRunner",
    "analyze_failure",
    "failure_bundle",
    "patch_request",
    "read_repair_calls",
    "repair_metrics",
    "repair_prompts_identity",
    "replan_request",
]
