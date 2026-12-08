"""The part 1 CPU gate: 50 scripted agents exchange exactly 10,000 messages, a planted wait cycle ends as
``deadlock``, an interrupted run resumes exactly, and every run replays with no external effect.

**Token flow (``flow_team``).** A lead, 7 group leads, and 42 workers (50
agents, a two-level tree). The lead seeds ``tokens`` tokens; every non-root
agent forwards a token it receives to a deterministic pseudo-random agent (a
third of hops go to one hot worker, so backpressure engages), and a token's last
message returns to the lead as a ``result``. When every token is back, the lead
completes and sends one shutdown brief per group lead, each group lead one per
worker; parents complete only after their children acknowledge terminal states.
Token message budgets are chosen so the team accepts exactly ``messages``
unique ordinary messages (the kernel's one task-input brief and the 49 shutdown
briefs included); every 97th token message is re-submitted once at the
transport edge and deduplicated.

The ordinary lane holds ``capacity`` messages. With ``tokens <= 2 * capacity +
1`` no backpressure cycle can form: a cycle of blocked senders needs at least
two full mailboxes plus one held send each, more tokens than exist. So the flow
must finish ``success``; a deadlock here would be a kernel bug.

**Planted cycle (``cycle_team``).** ``agent_a`` asks ``agent_b``, ``agent_b``
asks ``agent_c``, ``agent_c`` asks ``agent_a``, and each waits on the agent it
asked: the kernel must end the team as ``deadlock`` with the ordered witness
``agent_a -> agent_b -> agent_c`` within the gate's deadline, never hang.

**Evidence.** Counts are recomputed from the journal itself (accepted,
delivered, unique deliveries, deduplicated, acks), cross-checked with the
kernel's counters (handled, discarded), and the bounded-memory evidence is the
per-mailbox queue maxima against their bounds, the peak of accepted-but-
unacknowledged messages, the traced Python heap peak, and the process RSS.
None of this is a model result.
"""

from __future__ import annotations

import gc
import hashlib
import json
import resource
import shutil
import time
import tracemalloc
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..journal import iter_team_journal, line_bytes, semantic
from ..kernel import Actor, ActorContext, ActorRegistry, Step
from ..mailbox import MailboxBounds
from ..manifest import AgentSpec, InitialMessage, TeamManifest, TeamSpec, build_team_manifest, suite_identity
from ..messages import MessageEnvelope
from ..replay import JOURNAL_FILE, replay_team, run_team

GATE_SUITE = "switchboard_kernel_control_v1"
FLOW_TASK = "kernel_flow"
CYCLE_TASK = "kernel_cycle"
DEFAULT_MESSAGES = 10_000
DEFAULT_GROUPS = 7
DEFAULT_WORKERS_PER_GROUP = 6
DEFAULT_TOKENS = 9
DEFAULT_CAPACITY = 4
RETRY_EVERY = 97
HEAP_BOUND_MIB = 256
EVIDENCE = "cpu_scripted_control_plane"


def _pick(token: int, left: int, forwarders: list[str], hot: str, me: str) -> str:
    digest = hashlib.sha256(f"{token}:{left}".encode()).digest()
    choice = hot if digest[0] % 3 == 0 else forwarders[int.from_bytes(digest[1:4], "big") % len(forwarders)]
    if choice == me:
        choice = forwarders[(forwarders.index(me) + 1) % len(forwarders)]
    return choice


class TokenLead(Actor):
    """The root of the token flow: seeds the tokens, counts their returns, then completes and shuts the tree down."""

    kind = "token_lead"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.returned: list[int] = []

    def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        budgets = self.config["budgets"]
        forwarders, hot = self.config["forwarders"], self.config["hot"]
        if message.kind == "brief" and message.sender == "kernel":
            sends = []
            for token, budget in enumerate(budgets):
                target = forwarders[(token * 5) % len(forwarders)]
                sends.append(ctx.send(target, "brief", {"token": token, "left": budget - 1},
                                      correlation_id=f"token-{token}", retries=int((budget - 1) % RETRY_EVERY == 0)))
            return Step.wait(ctx.children, *sends)
        if message.kind == "result":
            self.returned.append(int(message.payload["token"]))
            if len(self.returned) == len(budgets):
                return Step(tuple(ctx.send(child, "brief", {"shutdown": True}) for child in ctx.children), "complete",
                            reason="every token returned")
            return Step.wait(ctx.children)
        return Step.fail("invalid_message", "unexpected message for the token lead")

    def snapshot(self) -> dict[str, Any]:
        return {"returned": list(self.returned)}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.returned = [int(token) for token in state.get("returned", [])]


class TokenRelay(Actor):
    """A group lead or worker: forwards tokens, returns a token's last message to the lead, and on shutdown
    relays it to its own children and completes."""

    kind = "token_relay"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.forwarded = 0
        self.done = False

    def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        payload = message.payload
        if payload.get("shutdown"):
            self.done = True
            return Step(tuple(ctx.send(child, "brief", {"shutdown": True}) for child in ctx.children), "complete",
                        reason="shutdown")
        if self.done:
            return Step.complete()
        token, left = int(payload["token"]), int(payload["left"])
        self.forwarded += 1
        retries = int((left - 1) % RETRY_EVERY == 0)
        if left == 1:
            return Step.proceed(ctx.send(self.config["lead"], "result", {"token": token},
                                         correlation_id=f"token-{token}", retries=retries))
        target = _pick(token, left, self.config["forwarders"], self.config["hot"], ctx.agent_id)
        return Step.proceed(ctx.send(target, "brief", {"token": token, "left": left - 1},
                                     correlation_id=f"token-{token}", retries=retries))

    def snapshot(self) -> dict[str, Any]:
        return {"forwarded": self.forwarded, "done": self.done}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.forwarded, self.done = int(state.get("forwarded", 0)), bool(state.get("done", False))


class CycleLead(Actor):
    """Hands the task to the first cycle member and waits on it."""

    kind = "cycle_lead"

    def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        first = self.config["first"]
        if message.sender == "kernel":
            return Step.wait([first], ctx.send(first, "brief", {"task": "ask around"}, correlation_id="cycle"))
        return Step.wait([first])


class CycleMember(Actor):
    """Asks the next member once and waits on it; any later message leaves it waiting on that member."""

    kind = "cycle_member"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.asked = False

    def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        nxt = self.config["next"]
        if not self.asked:
            self.asked = True
            return Step.wait([nxt], ctx.send(nxt, "question", {"from": ctx.agent_id}, correlation_id="cycle"))
        return Step.wait([nxt], reason="still waiting for an answer")

    def snapshot(self) -> dict[str, Any]:
        return {"asked": self.asked}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.asked = bool(state.get("asked", False))


KERNEL_GATE_ACTORS = {"token_lead": TokenLead, "token_relay": TokenRelay, "cycle_lead": CycleLead,
                      "cycle_member": CycleMember}


def gate_registry() -> ActorRegistry:
    return ActorRegistry(KERNEL_GATE_ACTORS)


def token_budgets(messages: int, tokens: int, reserved: int) -> list[int]:
    """Per-token message budgets (each at least 2) summing to ``messages - reserved`` (the task input and the
    shutdown briefs are the reserved messages)."""
    total = messages - reserved
    if tokens < 1 or total < 2 * tokens:
        raise ValueError("the flow needs at least two messages per token after the shutdown briefs")
    base, extra = divmod(total, tokens)
    return [base + (1 if index < extra else 0) for index in range(tokens)]


def flow_team(*, messages: int = DEFAULT_MESSAGES, groups: int = DEFAULT_GROUPS,
              workers_per_group: int = DEFAULT_WORKERS_PER_GROUP, tokens: int = DEFAULT_TOKENS,
              capacity: int = DEFAULT_CAPACITY, checkpoint_every: int = 2500) -> TeamSpec:
    """The token-flow team (module docstring). ``tokens <= 2 * capacity + 1`` keeps it free of backpressure cycles."""
    if tokens > 2 * capacity + 1:
        raise ValueError("tokens must be at most 2 * capacity + 1, or a backpressure cycle can form")
    group_ids = [f"group_{index}" for index in range(groups)]
    worker_ids = [f"worker_{index:02d}" for index in range(groups * workers_per_group)]
    forwarders = [*group_ids, *worker_ids]
    budgets = token_budgets(messages, tokens, len(forwarders) + 1)  # 49 shutdown briefs and the task input
    relay = {"lead": "lead", "forwarders": forwarders, "hot": worker_ids[0] if worker_ids else group_ids[0]}
    agents = [AgentSpec("lead", "lead", None, "token_lead", {"budgets": budgets, "forwarders": forwarders,
                                                            "hot": relay["hot"]})]
    agents += [AgentSpec(group, "worker", "lead", "token_relay", relay) for group in group_ids]
    agents += [AgentSpec(worker, "worker", group_ids[index // workers_per_group], "token_relay", relay)
               for index, worker in enumerate(worker_ids)]
    # Ordinary envelopes here are under 640 bytes, so the byte bound never binds before the count bound.
    bounds = MailboxBounds(max_messages=capacity, max_bytes=capacity * 640, control_messages=8, control_bytes=8 * 1024)
    return TeamSpec(tuple(agents), (InitialMessage("lead", "brief", {"task": "circulate tokens"}),), bounds,
                    checkpoint_every=checkpoint_every)


def cycle_team() -> TeamSpec:
    members = ["agent_a", "agent_b", "agent_c"]
    agents = [AgentSpec("lead", "lead", None, "cycle_lead", {"first": members[0]})]
    agents += [AgentSpec(member, "worker", "lead", "cycle_member", {"next": members[(index + 1) % len(members)]})
               for index, member in enumerate(members)]
    return TeamSpec(tuple(agents), (InitialMessage("lead", "brief", {"task": "planted wait cycle"}),))


def gate_suite() -> dict[str, Any]:
    scenarios = {"flow": flow_team().as_dict(), "cycle": cycle_team().as_dict(),
                 "actors": gate_registry().identity()}
    return suite_identity(GATE_SUITE, scenarios)


def gate_manifest(run_id: str, task_id: str, team: TeamSpec, *, local_root_slug: str | None = None,
                  drive_record_slug: str | None = None, code: Mapping[str, Any] | None = None) -> TeamManifest:
    registry = gate_registry()
    return build_team_manifest(run_id, suite=gate_suite(), task_id=task_id, team=team, adapters=registry.identity(),
                               code=code, local_root_slug=local_root_slug, drive_record_slug=drive_record_slug)


def journal_counts(path: str | Path) -> dict[str, Any]:
    """Message evidence recomputed from the journal alone (streaming)."""
    enqueued = {"ordinary": 0, "control": 0, "ack": 0}
    delivered = {"ordinary": 0, "control": 0, "ack": 0}
    delivered_ids: set[str] = set()
    duplicates = blocks = resumes = checkpoints = records = 0
    for record in iter_team_journal(path):
        records += 1
        event = record["event"]
        if event == "message_enqueued":
            enqueued[record["lane"]] += 1
        elif event == "message_delivered":
            delivered[record["lane"]] += 1
            if record["lane"] != "ack":
                delivered_ids.add(record["message_id"])
        elif event == "message_deduplicated":
            duplicates += 1
        elif event == "scheduler_decision":
            blocks += record["action"] == "block"
            resumes += record["action"] == "resume"
        elif event == "checkpoint":
            checkpoints += 1
    accepted = enqueued["ordinary"] + enqueued["control"]
    deliveries = delivered["ordinary"] + delivered["control"]
    return {"records": records, "accepted": accepted, "accepted_ordinary": enqueued["ordinary"],
            "accepted_control": enqueued["control"], "deliveries": deliveries, "unique_deliveries": len(delivered_ids),
            "duplicate_deliveries": deliveries - len(delivered_ids), "deduplicated": duplicates,
            "acks": enqueued["ack"], "acks_delivered": delivered["ack"], "block_events": blocks, "resumes": resumes,
            "checkpoints": checkpoints}


POSITION_FIELDS = ("seq", "journal_seq", "journal_prefix_sha256", "checkpoint_sha256")


def semantic_without_markers(path: str | Path) -> str:
    """A journal's semantic hash with ``run_resumed`` markers and journal-position fields removed, so a resumed run
    can be compared with an uninterrupted one: every message, transition, decision, and outcome must match."""
    digest = hashlib.sha256()
    for record in iter_team_journal(path):
        if record["event"] == "run_resumed":
            continue
        value = {key: item for key, item in semantic(record).items() if key not in POSITION_FIELDS}
        digest.update(line_bytes(value) + b"\n")
    return digest.hexdigest()


def _rss_mib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)


def run_flow(run_dir: str | Path, *, messages: int = DEFAULT_MESSAGES, trace_memory: bool = True,
             timeout: float = 900.0, run_id: str = "sb1-kernel-flow") -> dict[str, Any]:
    """Run the token flow live and gather its evidence (counts from the journal, bounds, heap, RSS)."""
    run_dir = Path(run_dir)
    team = flow_team(messages=messages)
    manifest = gate_manifest(run_id, FLOW_TASK, team)
    registry = gate_registry()
    gc.collect()
    rss_before = _rss_mib()
    if trace_memory:
        tracemalloc.start()
    started = time.perf_counter()
    try:
        result = run_team(run_dir, manifest, registry, timeout=timeout)
        heap_peak = tracemalloc.get_traced_memory()[1] if trace_memory else None
    finally:
        if trace_memory:
            tracemalloc.stop()
    wall = time.perf_counter() - started
    counts = journal_counts(run_dir / JOURNAL_FILE)
    messages_stats = result.messages
    bounds = team.mailbox
    checks = {
        "outcome_success": result.outcome == "success" and result.finished,
        "exactly_requested_messages": counts["accepted"] == messages and counts["accepted_ordinary"] == messages,
        "fifty_agents": len(team.agents) == 50,
        "every_accepted_delivered_once": counts["unique_deliveries"] == counts["accepted"] == counts["deliveries"],
        "zero_lost": messages_stats["handled"] + messages_stats["discarded"] == counts["accepted"]
        and messages_stats["discarded"] == 0,
        "zero_duplicate_deliveries": counts["duplicate_deliveries"] == 0,
        "transport_duplicates_deduplicated": counts["deduplicated"] == messages_stats["duplicates"] > 0,
        "one_ack_per_message": counts["acks"] == counts["acks_delivered"] == counts["accepted"],
        "backpressure_engaged": counts["block_events"] > 0 and counts["block_events"] == counts["resumes"],
        "queues_within_bounds": messages_stats["max_queue_messages"] <= bounds.max_messages
        and messages_stats["max_queue_bytes"] <= bounds.max_bytes
        and messages_stats["max_control_messages"] <= bounds.control_messages + 1,
        "nothing_pending_at_finish": messages_stats["pending"] == 0,
        "heap_bounded": heap_peak is None or heap_peak <= HEAP_BOUND_MIB * 1024 * 1024,
    }
    return {
        "run_id": run_id, "team_id": result.team_id, "outcome": result.outcome, "agents": len(team.agents),
        "states": result.states, "counts": counts, "kernel": messages_stats, "commits": result.commits,
        "decisions": result.steps, "semantic_sha256": result.semantic_chain, "raw_sha256": result.raw_chain,
        "bounds": bounds.as_dict(), "tokens": DEFAULT_TOKENS,
        "memory": {"tracemalloc_peak_mib": round(heap_peak / 2**20, 2) if heap_peak is not None else None,
                   "heap_bound_mib": HEAP_BOUND_MIB, "rss_max_mib_before": rss_before, "rss_max_mib_after": _rss_mib(),
                   "journal_bytes": (run_dir / JOURNAL_FILE).stat().st_size},
        "wall_s": round(wall, 3), "checks": checks, "passed": all(checks.values()), "evidence": EVIDENCE,
    }


def run_cycle(run_dir: str | Path, *, deadline_s: float = 60.0, run_id: str = "sb1-kernel-cycle") -> dict[str, Any]:
    """Run the planted wait cycle; it must end ``deadlock`` with the ordered witness before ``deadline_s``."""
    run_dir = Path(run_dir)
    manifest = gate_manifest(run_id, CYCLE_TASK, cycle_team())
    started = time.perf_counter()
    result = run_team(run_dir, manifest, gate_registry(), timeout=deadline_s)
    wall = time.perf_counter() - started
    witness = result.witness or {}
    checks = {
        "outcome_deadlock": result.outcome == "deadlock" and result.finished,
        "ordered_witness": witness.get("agents") == ["agent_a", "agent_b", "agent_c"]
        and [edge["target"] for edge in witness.get("edges", [])] == ["agent_b", "agent_c", "agent_a"],
        "within_deadline": wall < deadline_s,
        "every_agent_terminal": sum(result.states.values()) == result.states.get("cancelled", 0)
        + result.states.get("failed", 0) + result.states.get("completed", 0),
        "nothing_pending_at_finish": result.messages["pending"] == 0,
    }
    return {"run_id": run_id, "team_id": result.team_id, "outcome": result.outcome, "witness": witness,
            "states": result.states, "wall_s": round(wall, 3), "deadline_s": deadline_s,
            "semantic_sha256": result.semantic_chain, "checks": checks, "passed": all(checks.values()),
            "evidence": EVIDENCE}


def run_resume_check(root: str | Path, *, messages: int = 1_000, cut_fraction: float = 0.6) -> dict[str, Any]:
    """Interrupt a smaller token flow mid-run (truncate its journal after a checkpoint and tear the last line), resume
    it, and require the resumed journal to equal the uninterrupted one semantically (markers aside)."""
    root = Path(root)
    reference, crashed = root / "reference", root / "interrupted"
    team = flow_team(messages=messages, checkpoint_every=150)
    registry = gate_registry()
    manifest = gate_manifest("sb1-kernel-resume", FLOW_TASK, team)
    run_team(reference, manifest, registry, timeout=300)
    shutil.copytree(reference, crashed)
    journal = crashed / JOURNAL_FILE
    lines = journal.read_bytes().splitlines(keepends=True)
    cut = int(len(lines) * cut_fraction)
    journal.write_bytes(b"".join(lines[:cut]) + lines[cut][: len(lines[cut]) // 2])
    checkpoints = [json.loads(line)["checkpoint_index"] for line in lines[:cut] if b'"event":"checkpoint"' in line]
    for path in (crashed / "checkpoints").glob("*.json"):
        if int(path.stem.split("-")[1]) not in checkpoints:
            path.unlink()  # checkpoints written after the cut never existed in the interrupted run
    result = run_team(crashed, manifest, registry, timeout=300)
    replay = replay_team(crashed, registry)
    same = semantic_without_markers(reference / JOURNAL_FILE) == semantic_without_markers(journal)
    counts = journal_counts(journal)
    checks = {"resumed_success": result.outcome == "success" and result.finished,
              "semantically_identical": same, "accepted_once": counts["accepted"] == messages,
              "resumed_from_checkpoint": bool(checkpoints), "replays": replay.ok and replay.complete}
    return {"messages": messages, "cut_record": cut, "checkpoints_before_cut": len(checkpoints),
            "replay": {"ok": replay.ok, "checkpoints_verified": replay.checkpoints_verified,
                       "first_difference": replay.first_difference},
            "checks": checks, "passed": all(checks.values()), "evidence": EVIDENCE}


def run_kernel_gate(root: str | Path, *, messages: int = DEFAULT_MESSAGES, trace_memory: bool = True,
                    resume_check: bool = True) -> dict[str, Any]:
    """The whole part 1 CPU gate (module docstring); ``passed`` needs every check, never a return code alone."""
    root = Path(root)
    flow = run_flow(root / "flow", messages=messages, trace_memory=trace_memory)
    flow_replay = replay_team(root / "flow", gate_registry())
    cycle = run_cycle(root / "cycle")
    cycle_replay = replay_team(root / "cycle", gate_registry())
    resume = run_resume_check(root / "resume") if resume_check else None
    replays = {
        "flow": {key: flow_replay.as_dict()[key] for key in ("ok", "complete", "records", "semantic_sha256",
                                                             "recorded_semantic_sha256", "checkpoints_verified",
                                                             "effects", "first_difference")},
        "cycle": {key: cycle_replay.as_dict()[key] for key in ("ok", "complete", "records", "semantic_sha256",
                                                               "recorded_semantic_sha256", "effects",
                                                               "first_difference")},
    }
    checks = {
        "flow": flow["passed"],
        "flow_replay_identical": flow_replay.ok and flow_replay.complete
        and flow_replay.semantic_sha256 == flow["semantic_sha256"],
        "cycle": cycle["passed"],
        "cycle_replay_identical": cycle_replay.ok and cycle_replay.complete
        and cycle_replay.semantic_sha256 == cycle["semantic_sha256"],
        "replay_without_effects": not any(flow_replay.effects.values()) and not any(cycle_replay.effects.values()),
        "resume": resume is None or resume["passed"],
    }
    return {"passed": all(checks.values()), "checks": checks, "flow": flow, "cycle": cycle, "replay": replays,
            "resume": resume, "evidence": EVIDENCE, "model_results": None}


__all__ = [
    "CYCLE_TASK",
    "CycleLead",
    "CycleMember",
    "DEFAULT_MESSAGES",
    "EVIDENCE",
    "FLOW_TASK",
    "GATE_SUITE",
    "KERNEL_GATE_ACTORS",
    "TokenLead",
    "TokenRelay",
    "cycle_team",
    "flow_team",
    "gate_manifest",
    "gate_registry",
    "gate_suite",
    "journal_counts",
    "run_cycle",
    "run_flow",
    "run_kernel_gate",
    "run_resume_check",
    "semantic_without_markers",
    "token_budgets",
]


# The unscored kernel smoke: tiny teams whose lead, workers, and verifier each make one slot-leased model call.

SMOKE_TASK = "kernel_smoke"
SMOKE_PROMPT = "Reply with the single word: ready."
SMOKE_OK_KINDS = ("text", "tool_calls", "parse_error")


class SmokeLead(Actor):
    """Makes one lead call (agent slot, priority), briefs every worker, then asks the verifier, then completes."""

    kind = "smoke_lead"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        super().__init__(config)
        self.results: list[str] = []
        self.verified = False

    async def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        workers, verifier = self.config["workers"], self.config["verifier"]
        if message.sender == "kernel":
            reply = await ctx.model([{"role": "user", "content": SMOKE_PROMPT}])
            if reply.kind not in SMOKE_OK_KINDS:
                return Step.fail("failure", "the lead's model call failed")
            return Step.wait(workers, *[ctx.send(worker, "brief", {"index": index}, correlation_id=f"smoke-{index}")
                                        for index, worker in enumerate(workers)])
        if message.kind == "result" and message.sender in workers:
            self.results.append(message.sender)
            if sorted(self.results) == sorted(workers):
                return Step.wait([verifier], ctx.send(verifier, "question", {"results": len(self.results)},
                                                      correlation_id="smoke-verify"))
            return Step.wait(workers)
        if message.kind == "result" and message.sender == verifier:
            self.verified = bool(message.payload.get("verified"))
            return Step.complete(reason="verified") if self.verified else Step.fail("failure", "verifier refused")
        if message.kind == "failure":
            return Step.fail("child_failed", "a smoke child failed")
        return Step.wait(workers)

    def snapshot(self) -> dict[str, Any]:
        return {"results": list(self.results), "verified": self.verified}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.results, self.verified = list(state.get("results", [])), bool(state.get("verified", False))


class SmokeWorker(Actor):
    """One worker call (agent slot), then reports and completes."""

    kind = "smoke_worker"

    async def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        reply = await ctx.model([{"role": "user", "content": SMOKE_PROMPT}])
        if reply.kind not in SMOKE_OK_KINDS:
            return Step.fail("failure", "the worker's model call failed")
        return Step.complete(ctx.send(ctx.parent_id, "result", {"kind": reply.kind, "tokens": reply.completion_tokens},
                                      correlation_id=message.correlation_id))


class SmokeVerifier(Actor):
    """One verifier call (judge slot, priority), then confirms and completes. Plumbing only: nothing is graded."""

    kind = "smoke_verifier"

    async def handle(self, ctx: ActorContext, message: MessageEnvelope) -> Step:
        reply = await ctx.model([{"role": "user", "content": SMOKE_PROMPT}])
        verified = reply.kind in SMOKE_OK_KINDS
        return Step.complete(ctx.send(ctx.parent_id, "result", {"verified": verified, "kind": reply.kind},
                                      correlation_id=message.correlation_id))


SMOKE_ACTORS = {"smoke_lead": SmokeLead, "smoke_worker": SmokeWorker, "smoke_verifier": SmokeVerifier}


def smoke_registry() -> ActorRegistry:
    return ActorRegistry(SMOKE_ACTORS)


def smoke_team(*, workers: int = 2) -> TeamSpec:
    """A lead, ``workers`` workers, and a verifier, each allowed exactly one model call (the fixed public probe text
    lives in code, never in a manifest)."""
    from ..agents import AgentBudget

    worker_ids = [f"worker_{index}" for index in range(workers)]
    one_call = AgentBudget(max_steps=16, max_sends=16, max_model_calls=1)
    agents = [AgentSpec("lead", "lead", None, "smoke_lead",
                        {"workers": worker_ids, "verifier": "verifier"}, one_call)]
    agents += [AgentSpec(worker, "worker", "lead", "smoke_worker", {}, one_call) for worker in worker_ids]
    agents.append(AgentSpec("verifier", "verifier", "lead", "smoke_verifier", {}, one_call))
    return TeamSpec(tuple(agents), (InitialMessage("lead", "brief", {"task": "kernel smoke"}),), max_running=workers + 2)


class ScriptedSmokeClient:
    """A CPU stand-in implementing Steadyhand's ``ModelClient`` protocol (tests and CPU plumbing only)."""

    def __init__(self, content: str = "ready") -> None:
        self.content = content
        self.options: list[dict[str, Any]] = []
        self._lock = __import__("threading").Lock()

    def settings(self) -> dict[str, Any]:
        return {"model": "scripted/smoke", "temperature": 0.0}

    def complete(self, messages: Any, tools: Any = (), *, tool_choice: Any = "auto", **options: Any) -> Any:
        from steadyhand.types import ModelTurn, TurnKind

        with self._lock:
            self.options.append(dict(options))
        return ModelTurn(TurnKind.TEXT, {"role": "assistant", "content": self.content}, (), self.content, None,
                         sum(len(str(message.get("content", ""))) for message in messages) // 4 + 1, 1, None)


def run_smoke_teams(runtime: Any, root: str | Path, *, client_for: Any, teams: int = 2, workers: int = 2,
                    run_prefix: str = "sb1-smoke", evidence_class: str = "live_unscored",
                    manifest_fields: Mapping[str, Any] | None = None, secrets: Any = (),
                    timeout: float = 900.0, drive_root: str | Path | None = None) -> dict[str, Any]:
    """Run ``teams`` smoke teams on the runtime's bounded unit workers, replay each, and summarize (unscored).

    A rerun after a disconnect first restores a team from ``drive_root`` when the local SSD has none; a finished team
    is replayed, never run again; an unfinished one resumes exactly (recorded replies are served, not re-requested)."""
    from ..checkpoint import restore_team_run
    from ..replay import MODEL_CALLS_FILE, ModelCallLog, resume_or_finished
    from ..runtime import LiveModelPort

    root = Path(root)
    registry = smoke_registry()
    team = smoke_team(workers=workers)
    fields = dict(manifest_fields or {})

    def work(index: int, owner: str, prepared: Any) -> dict[str, Any]:
        directory = root / f"team-{index:02d}"
        manifest = build_team_manifest(f"{run_prefix}-t{index:02d}", suite=suite_identity(GATE_SUITE + "_smoke", {
            "team": team.as_dict(), "actors": registry.identity()}), task_id=SMOKE_TASK, team=team,
            adapters=registry.identity(), trial=index, evidence_class=evidence_class, **fields)
        restored = drive_root is not None and restore_team_run(directory, Path(drive_root) / directory.name)
        port = LiveModelPort(runtime, client_for, ModelCallLog(directory / MODEL_CALLS_FILE, secrets=secrets))
        state = resume_or_finished(directory)["state"]
        started = time.perf_counter()
        if state == "finished":
            from ..manifest import open_team_manifest

            open_team_manifest(directory / "team.json", manifest)  # the same identity, or resume is refused
            replay = replay_team(directory, registry)
            result_outcome, semantic = replay.outcome, replay.semantic_sha256
            team_id = manifest.team_id
        else:
            result = run_team(directory, manifest, registry, model_port=port, executor=runtime.episode_executor,
                              secrets=secrets, timeout=timeout, on_kernel=runtime.attach)
            replay = replay_team(directory, registry)
            result_outcome, semantic, team_id = result.outcome, result.semantic_chain, result.team_id
        wall = time.perf_counter() - started
        leases = []
        for record in iter_team_journal(directory / JOURNAL_FILE):
            if record["event"] == "slot_acquired":
                leases.append({"agent_id": record["agent_id"], "role": record["role"], "purpose": record["purpose"],
                               "slot_kind": record["slot_kind"], "slot_id": (record.get("timings") or {}).get("slot_id")})
            elif record["event"] == "slot_released" and record["status"] != "ok":
                leases.append({"agent_id": record["agent_id"], "status": record["status"]})
        statuses_ok = all("status" not in lease for lease in leases)
        return {"team_id": team_id, "run_id": manifest.run_id, "outcome": result_outcome,
                "replay_ok": replay.ok and replay.complete, "semantic_sha256": semantic,
                "replay_semantic_sha256": replay.semantic_sha256, "model_calls": port.calls,
                "served_from_record": port.served_from_record, "leases": leases, "statuses_ok": statuses_ok,
                "correct": result_outcome == "success" and replay.ok and replay.complete and statuses_ok,
                "previous_state": state, "restored_from_drive": bool(restored), "wall_s": round(wall, 3),
                "records": f"team-{index:02d}"}

    summaries = runtime.run_units(list(range(teams)), work, key=lambda index: f"{run_prefix}-t{index:02d}")
    roles: dict[str, int] = {}
    for summary in summaries:
        for lease in summary["leases"]:
            if "role" in lease:
                roles[lease["role"]] = roles.get(lease["role"], 0) + 1
    return {"teams": summaries, "roles_leased": dict(sorted(roles.items())),
            "correct": sum(1 for summary in summaries if summary["correct"]), "units": teams,
            "evidence": "unscored_live_plumbing" if evidence_class != "cpu_control" else EVIDENCE,
            "accuracy": None}


__all__ += [
    "SMOKE_ACTORS",
    "SMOKE_TASK",
    "ScriptedSmokeClient",
    "SmokeLead",
    "SmokeVerifier",
    "SmokeWorker",
    "run_smoke_teams",
    "smoke_registry",
    "smoke_team",
]
