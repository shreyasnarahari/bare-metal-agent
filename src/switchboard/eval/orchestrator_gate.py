"""Bounded CPU and live workloads for the centralized Switchboard topology."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from bulkhead.policy import TaskPolicy
from steadyhand.client import SteadyhandClient
from steadyhand.store import load_fixture
from steadyhand.tools import build_registry, get_order
from tidemark.scheduler import PREFETCH, SchedulerPlan
from tidemark.tokenizer import RegexTokenizer
from toolsmith.api import ToolsmithService
from toolsmith.evaluation.models import canonical_hash
from toolsmith.protocols import QWEN3_PROFILE

from ..agents import AgentBudget
from ..artifacts import TeamArtifactStore
from ..briefs import Brief, Result, obj
from ..budgets import TeamBudget, TeamLimits
from ..checkpoint import mirror_orchestration_prefix, restore_team_run, verify_mirror
from ..context import prefix_evidence
from ..journal import iter_team_journal
from ..ledger import DecisionLedger
from ..manifest import AgentSpec, InitialMessage, TeamSpec, build_team_manifest, load_team_manifest, suite_identity
from ..orchestrator import LeadPlanner, OrchestratorWorker, VerifierActor, orchestration_security, orchestrator_registry
from ..replay import JOURNAL_FILE, MANIFEST_FILE, replay_team, resume_or_finished, run_team
from ..runtime import SwitchboardRuntime
from ..security import narrow_registry
from ..supervision import SupervisionPolicy
from ..verifier import JudgeResponse, VerificationEvidence, Verifier, planted_metrics
from ..workers import AttemptTrace, WorkerRunner, worker_security
from .supervision_gate import _Renderer, scripted_brief

FIXTURES = Path(__file__).resolve().parents[3] / "tests/fixtures/switchboard"
SMOKE_TASK = "sb3_order_fanout"
ORCHESTRATOR_WORKLOAD_VERSION = 1


def inputs() -> list[dict[str, str]]:
    return json.loads((FIXTURES / "orchestrator/fanout.json").read_text(encoding="utf-8"))


def _equals(pointer: str, expected: Any) -> dict[str, Any]:
    return {"kind": "equals", "pointer": pointer, "value_json": json.dumps(expected),
            "description": "The value matches the reviewed fixture.", "predicate": None}


def _judge() -> dict[str, Any]:
    return {"kind": "judge", "pointer": "", "value_json": None,
            "description": "Verify the evidence contains the requested input id and a single nonempty value.",
            "predicate": "check_output"}


def reviewed_jobs(count: int = 12, *, judge: bool = True) -> list[dict[str, Any]]:
    items = inputs()
    if not 1 <= count <= len(items):
        raise ValueError("smoke fan-out must use the bounded input fixture")
    store = load_fixture()
    jobs = []
    for index, item in enumerate(items[:count]):
        expected = get_order(store, item["order"])[item["field"]]
        brief = scripted_brief(
            brief_id=item["id"],
            objective=f'Look up order {item["order"]} using get_order. Return input "{item["id"]}" and the '
                      f'order {item["field"]} field verbatim as the string value.',
            schema_json=json.dumps(obj(input={"type": "string"}, value={"type": "string"})),
            tools=["get_order"], done_when={"kind": "postconditions"},
            postconditions=[_equals("/input", item["id"]), _equals("/value", expected)] +
                           ([_judge()] if index == 0 and judge else []),
            budget={"max_calls": 4, "max_tokens": 20000, "wall_s": 150,
                    "max_tool_calls": 2, "max_artifact_bytes": 8192},
            **{"return": "artifact_handle"},
        )
        jobs.append({"brief": brief.as_dict(), "evidence": {
            "/input": {"tool": "get_order", "path": ["order_id"], "expected": item["order"], "value": item["id"]},
            "/value": {"tool": "get_order", "path": [item["field"]]},
        }})
    return jobs


def make_runner(root: Path, runtime: SwitchboardRuntime, client: SteadyhandClient, tokenizer: Any, *,
                fan_out: int, secrets: Sequence[str] = (), **options: Any) -> WorkerRunner:
    registry = narrow_registry(build_registry(context_tools=True), ("get_order", "get_customer", "read_blob"))
    return WorkerRunner(root, runtime, TeamBudget(TeamLimits(
        4 * fan_out + 4, 20000 * fan_out + 16000, 300, 2 * fan_out, 8192 * fan_out, max_fan_out=fan_out)),
        client, tokenizer, registry, TaskPolicy(("get_order", "get_customer", "read_blob")),
        predicates=frozenset({"check_output"}), secrets=secrets, **options)


def _manifest(runner: WorkerRunner, run_id: str, jobs: Sequence[dict[str, Any]], *,
              task_id: str, model_plan: bool, decisions: Sequence[dict[str, Any]],
              evidence_class: str, fields: Mapping[str, Any] | None) -> Any:
    actors = (
        AgentSpec("lead", "lead", None, LeadPlanner.kind, {"model_plan": model_plan, "decisions": list(decisions)},
                  AgentBudget(max_model_calls=1)),
        AgentSpec("verify", "verifier", "lead", VerifierActor.kind, budget=AgentBudget(max_model_calls=len(jobs))),
        *(AgentSpec(f"worker_{index:02d}", "worker", "lead", OrchestratorWorker.kind, config)
          for index, config in enumerate(jobs)),
    )
    team = TeamSpec(actors, (InitialMessage("lead", "brief", {"task": task_id}),),
                    max_running=min(len(actors), runner.runtime.plan.workers + 2),
                    checkpoint_every=1, send_timeout_s=60, team_timeout_s=300)
    options = dict(fields or {})
    options.setdefault("runtime", runner.runtime.record())
    options.setdefault("code", {"switchboard": "orchestrator"})
    options["security"] = {**options.get("security", {}),
                           "switchboard_worker": worker_security(runner, SupervisionPolicy()),
                           "switchboard_orchestrator": orchestration_security()}
    return build_team_manifest(run_id, suite=suite_identity("sb3_controls", {"version": 1, "jobs": list(jobs)}),
                               task_id=task_id, team=team, adapters=orchestrator_registry().identity(),
                               topology="orchestrator", evidence_class=evidence_class, **options)


def _intervals(root: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    workers = []
    for record in (row for row in records if row["event"] == "worker_finished"):
        traces = AttemptTrace.read(root / record["path"] / "attempt.jsonl", complete=True)
        leases = {row["seq"] + 1: row for row in traces if row["event"] == "slot_lease"}
        intervals = []
        for row in traces:
            if row["event"] == "model_finished" and (lease := leases.get(row["index"])) is not None:
                intervals.append({"start": lease["began"], "end": row["ended"], "slot_id": lease["slot_id"],
                                  "queue_s": lease["queue_s"], "cache": row["cache"]})
        workers.append({"agent_id": record["agent_id"], "status": record["status"], "intervals": intervals,
                        "start": intervals[0]["start"] if intervals else None,
                        "end": intervals[-1]["end"] if intervals else None})
    return workers


def _occupancy(workers: list[dict[str, Any]], slots: int) -> dict[str, Any]:
    intervals = [interval for worker in workers for interval in worker["intervals"]]
    times = sorted([(i["start"], 1) for i in intervals] + [(i["end"], -1) for i in intervals])
    occupied = peak = 0
    for _, change in times:
        occupied += change
        peak = max(peak, occupied)
    wall = times[-1][0] - times[0][0] if times else 0
    ready = sorted((i["start"] - i["queue_s"], i["end"]) for i in intervals)
    window = 0.0
    end = ready[0][0] if ready else 0.0
    for start, stop in ready:
        if stop > end:
            window += stop - max(start, end)
            end = stop
    busy = sum(i["end"] - i["start"] for i in intervals)
    return {"peak_simultaneous_worker_generations": peak, "overlap_observed": peak > 1,
            "worker_model_window_s": wall, "worker_busy_slot_s": busy, "worker_model_ready_s": window,
            "worker_model_ready_occupancy": busy / (window * slots) if window else None}


def run_orchestrator(runner: WorkerRunner, *, run_id: str, jobs: Sequence[dict[str, Any]],
                     task_id: str = SMOKE_TASK, model_plan: bool = True, decisions: Sequence[dict[str, Any]] = (),
                     evidence_class: str = "cpu_control", fields: Mapping[str, Any] | None = None,
                     drive_dir: Path | None = None) -> dict[str, Any]:
    root, registry = runner.run_dir, orchestrator_registry()
    if drive_dir is not None:
        restore_team_run(root, drive_dir)
    previous = resume_or_finished(root)["state"]
    manifest = _manifest(runner, run_id, jobs, task_id=task_id, model_plan=model_plan, decisions=decisions,
                         evidence_class=evidence_class, fields=fields)
    pending = None
    mirror_lock = threading.Lock()
    def copy_intent() -> None:
        nonlocal pending
        with mirror_lock:
            if pending is None or pending.done():
                pending = runner.runtime.submit_io(mirror_orchestration_prefix, root, drive_dir, priority=PREFETCH)

    started = time.monotonic()
    if previous != "finished":
        runner.on_durable = copy_intent if drive_dir is not None else None
        try:
            run_team(root, manifest, registry, worker_runner=runner, on_kernel=runner.runtime.attach,
                     secrets=runner.secrets, timeout=315)
        finally:
            runner.on_durable = None
            if pending is not None:
                try:
                    pending.result(timeout=60)
                except OSError:
                    pass  # the final mirror records durability from the file hashes
    elif load_team_manifest(root / MANIFEST_FILE).sha256 != manifest.sha256:
        raise ValueError("recorded run has a different frozen manifest")
    wall_s = time.monotonic() - started
    mirror_failure = None
    mirrored = None
    if drive_dir is not None:
        try:
            runner.runtime.submit_io(mirror_orchestration_prefix, root, drive_dir).result(timeout=60)
            mirrored = verify_mirror(root, drive_dir)["durable"]
        except (OSError, TimeoutError):
            mirrored = False
        if not mirrored:
            mirror_failure = "mirror_lag"
    replay = replay_team(root, registry)
    records = list(iter_team_journal(root / JOURNAL_FILE))
    workers = _intervals(root, records)
    accepted = [row for row in records if row["event"] == "verified_result_delivered"]
    reports = [row for row in records if row["event"] == "verification_finished"]
    merge = next(row for row in records if row["event"] == "merge_finished")
    tools = runner.parent_registry.schemas()
    outcome = records[-1]["outcome"]
    correct = outcome == "success" and len(accepted) == len(jobs) and replay.ok and replay.complete
    return {"run_id": run_id, "outcome": outcome, "previous_state": previous, "correct": correct,
            "replay_ok": replay.ok and replay.complete, "replay": replay.as_dict(), "workers": workers,
            "occupancy": _occupancy(workers, runner.runtime.plan.agent_slots), "merge": merge, "reports": reports,
            "artifacts": [r for r in records if r["event"] in {"artifact_written", "artifact_granted"}],
            "prefix": prefix_evidence(runner.client.service.renderer, runner.tokenizer, tools),
            "runtime": runner.runtime.stats()["switchboard"], "mirror_durable": mirrored, "mirror_failure": mirror_failure,
            "wall_s": wall_s, "evidence": evidence_class, "scored": False}


class ScriptedBackend:
    """Scripted model replies through the same registered tools, slots, and grammar as the live smoke."""

    def __init__(self, *, overlap: bool = False) -> None:
        self.calls = 0
        self._lock = threading.Lock()
        self._barrier = threading.Barrier(2) if overlap else None
        self._by_job: dict[str, int] = {}
        self._inputs = {item["id"]: item for item in inputs()}
        self._store = load_fixture()

    def complete(self, prompt: str, **options: Any) -> dict[str, Any]:
        with self._lock:
            self.calls += 1
        match = re.search(r"Look up order (ord_\d+) using get_order.*?(order\d\d)", prompt)
        if match is not None and "Lead role." not in prompt and "JSON verdict" not in prompt:
            order, identifier = match.groups()
            with self._lock:
                step = self._by_job.get(identifier, 0)
                self._by_job[identifier] = step + 1
            if step == 0:
                if self._barrier is not None and identifier in {"order01", "order02"}:
                    self._barrier.wait(timeout=30)
                content = '<tool_call>' + json.dumps({"name": "get_order", "arguments": {"order_id": order}}) + '</tool_call>'
            else:
                value = get_order(self._store, order)[self._inputs[identifier]["field"]]
                content = json.dumps({"input": identifier, "value": value})
        elif "Lead role." in prompt:
            content = '{"order":"forward"}'
        else:
            content = '{"verdict":"pass"}'
        return {"content": content, "tokens_predicted": 12, "timings": {"cache_n": 0}}


def cpu_runner(root: Path, runtime: SwitchboardRuntime, backend: Any, fan_out: int) -> WorkerRunner:
    return make_runner(root, runtime, SteadyhandClient(ToolsmithService(backend, _Renderer(), profile=QWEN3_PROFILE),
                                                       max_tokens=128, slot_context=16384),
                       RegexTokenizer(), fan_out=fan_out)


def run_orchestrator_gate(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    jobs = reviewed_jobs()
    backend = ScriptedBackend(overlap=True)
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=3, affinity="work_conserving")) as runtime:
        summary = run_orchestrator(cpu_runner(directory / "fanout", runtime, backend, len(jobs)),
                                   run_id="sb3-cpu-fanout", jobs=jobs, drive_dir=directory / "mirror")
    planted = asyncio.run(run_planted_verifier())
    checks = {"fanout": len(summary["merge"]["merged"]) == len(jobs) and summary["correct"],
              "actual_overlap": summary["occupancy"]["overlap_observed"],
              "priority": summary["runtime"]["priority_grants"] >= 2,
              "mirror": summary["mirror_durable"], "verified_only": len(summary["reports"]) == len(jobs),
              "effect_free": summary["replay_ok"] and not any(summary["replay"]["effects"].values()),
              "planted": planted["passed"]}
    return {"passed": all(checks.values()), "checks": checks, "fanout": summary, "verifier": planted}


async def run_planted_verifier() -> dict[str, Any]:
    rows = json.loads((FIXTURES / "verifier/cases.json").read_text(encoding="utf-8"))
    reports = {}
    labels = {}
    observed = {}
    for row in rows:
        brief = scripted_brief(postconditions=[_equals("/answer", "ok"), _judge()], done_when={"kind": "postconditions"})
        ledger = DecisionLedger("lead")
        version = 0
        if row.get("stale"):
            ledger.propose("worker", "first", "format", '"a"', rationale_code="propose")
            ledger.commit("lead", "first")
            version = 1
            brief = Brief({**brief.as_dict(), "respect_decisions": ledger.snapshot().bindings()})
            ledger.propose("worker", "next", "format", '"b"', rationale_code="propose")
            ledger.commit("lead", "next", supersession="revised_format")
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "model_calls": 1, "tool_calls": 0, "wall_s": 1}
        digest = canonical_hash("evidence")
        result = Result(dict(version=1, brief_id="probe", agent_id="worker", attempt=1, ledger_version=version,
                             status="completed", trust="untrusted", summary="done",
                             value_json=json.dumps(row["value"]), artifact_handle=None, error_code=None,
                             evidence_refs=[{"seq": 1, "sha256": digest, "artifact_handle": None}], usage=usage))
        evidence = VerificationEvidence(brief.sha256, result.sha256, "worker", 1, version, usage,
                                        row.get("observations", {}), () if row.get("missing") else (digest,),
                                        positive_controls_passed=row.get("control", True))
        calls = []
        async def judge(request):
            calls.append(canonical_hash(request))
            return JudgeResponse(row.get("judge"), row.get("judge_status", "ok"))
        report = await Verifier(evidence=evidence, judge=judge, require_trusted=row.get("trusted", False)).verify(
            result, brief, None, ledger)
        observed[row["id"]] = {"verdict": report.verdict, "expected": row["expected"], "judge_calls": len(calls)}
        if row["valid"] is not None:
            labels[row["id"]] = row["valid"]
            reports[row["id"]] = report
    return {"passed": all(observed[row["id"]]["verdict"] == row["expected"]
                          and observed[row["id"]]["judge_calls"] == row["calls"] for row in rows),
            "cases": observed, "metrics": planted_metrics(labels, reports)}


def run_orchestrated_conflicts(root: Path, runtime: SwitchboardRuntime, client: SteadyhandClient,
                               tokenizer: Any, *, run_id: str, secrets: Sequence[str] = (),
                               fields: Mapping[str, Any] | None = None, drive_dir: Path | None = None,
                               live: bool = True) -> dict[str, Any]:
    from .conflicts import run_conflict_gate

    def choose(task: Mapping[str, Any], ledger: DecisionLedger | None) -> dict[str, Any]:
        mode = "on" if ledger is not None else "off"
        task_id = task["id"]
        options = {rule: json.dumps(value, separators=(",", ":")) for rule, value in (task["a"], task["b"])}
        decision = {"decision_id": "convention", "key": task["key"], "value_json": json.dumps(task["preferred"]),
                    "rationale_code": "shared_convention"}
        jobs = []
        for index, (local, _) in enumerate((task["a"], task["b"])):
            post = [_equals("/value", options[task["preferred"]])] if ledger is not None else []
            brief = scripted_brief(
                brief_id=f"{task_id}_{index}", schema_json=json.dumps(obj(value={"type": "string", "enum": list(options.values())})),
                objective=f'Conflict case {task_id} worker {index}. {task["objective"]} '
                          f'Local default is {local}. Honor a shared decision when one is provided. '
                          f'Return the exact string associated with the selected rule: {json.dumps(options)}.',
                done_when={"kind": "postconditions" if post else "answer"}, postconditions=post,
                budget={"max_calls": 2, "max_tokens": 12000, "wall_s": 90, "max_tool_calls": 0,
                        "max_artifact_bytes": 1024}, **{"return": "artifact_handle"},
            )
            jobs.append({"brief": brief.as_dict(), "decision_keys": [task["key"]] if ledger is not None else []})
        directory = root / mode / task_id
        team_id = f"{run_id}-{mode}-{task_id}"
        runner = make_runner(directory, runtime, client, tokenizer, fan_out=2, secrets=secrets)
        summary = run_orchestrator(runner, run_id=team_id, jobs=jobs, task_id=task_id, model_plan=False,
                                   decisions=(decision,) if ledger is not None else (),
                                   evidence_class="live_unscored" if live else "cpu_control", fields=fields,
                                   drive_dir=drive_dir / mode / task_id if drive_dir is not None else None)
        manifest = load_team_manifest(directory / MANIFEST_FILE)
        checkpoints = sorted((directory / "checkpoints").glob("checkpoint-*.json"))
        if not checkpoints or not summary["replay_ok"]:
            return {"outputs": [], "flagged": False, "infrastructure": True, "run_id": team_id,
                    "journal_semantic_sha256": summary["replay"]["semantic_sha256"]}
        snapshot = json.loads(checkpoints[-1].read_text(encoding="utf-8"))
        store = TeamArtifactStore(directory / "team_artifacts", manifest.team_id, read_only=True)
        store.load_snapshot(snapshot["artifacts"])
        view = store.view("verify")
        artifacts = sorted((r for r in summary["artifacts"] if r["event"] == "artifact_written"),
                           key=lambda row: row["agent_id"])
        outputs = [json.loads(view.json(row["handle"])["value"]) for row in artifacts]
        reviews = [row["agent_id"] for row in summary["reports"] if row["verdict"] == "rejected"]
        return {"outputs": outputs, "flagged": bool(reviews), "flagged_agents": reviews,
                "infrastructure": (len(outputs) != 2 or not summary["replay_ok"]
                                   or any(row["verdict"] == "setup_failure" for row in summary["reports"])),
                "ledger_version": len(snapshot["ledger"]["history"]), "journal_semantic_sha256":
                    summary["replay"]["semantic_sha256"], "artifact_handles": [row["handle"] for row in artifacts],
                "mirror_durable": summary["mirror_durable"], "run_id": team_id}

    return run_conflict_gate(choose, live=live)


def run_scripted_conflicts(directory: str | Path) -> dict[str, Any]:
    from .conflicts import tasks

    class ConflictBackend:
        def complete(self, prompt: str, **options: Any) -> dict[str, Any]:
            match = re.search(r"Conflict case (\w+) worker ([01])\.", prompt)
            case, worker = match.groups()
            task = next(task for task in tasks() if task["id"] == case)
            bound = r'\"decision_id\":\"convention\"' in prompt or '"decision_id":"convention"' in prompt
            value = task["a"][1] if bound or worker == "0" else task["b"][1]
            return {"content": json.dumps({"value": json.dumps(value, separators=(",", ":"))}), "tokens_predicted": 12}

    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        runner = cpu_runner(Path(directory), runtime, ConflictBackend(), 2)
        return run_orchestrated_conflicts(Path(directory), runtime, runner.client, runner.tokenizer,
                                         run_id="sb3-cpu-ledger", live=False)
