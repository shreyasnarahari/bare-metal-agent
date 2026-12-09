"""Five-topology CPU controls and a tiny unscored live workload."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from steadyhand.client import SteadyhandClient
from tidemark.scheduler import SchedulerPlan
from tidemark.tokenizer import RegexTokenizer
from toolsmith.api import ToolsmithService
from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json
from toolsmith.protocols import QWEN3_PROFILE

from ..runtime import SwitchboardRuntime
from ..tasks import ROOT, load_suite, validate_suite
from ..types import TOPOLOGIES
from .grid import build_grid, williams_order
from .runner import TopologyRunner
from .supervision_gate import _Renderer

WORKLOAD = "wp_sb_parallel_orders"
CONTROL = ROOT / "tests/fixtures/switchboard/topologies/control.json"


class ScriptedTopologyBackend:
    """Reviewed fake replies routed through real Toolsmith and Steadyhand."""

    def __init__(self) -> None:
        self.fixture = json.loads(CONTROL.read_text())
        self.calls = []

    def complete(self, prompt: str, **options: Any) -> dict[str, Any]:
        self.calls.append({field: options.get(field) for field in ("id_slot", "n_predict", "seed")})
        answer = self.fixture["answer"]
        if "Turn the task into one PlanIR" in prompt:
            nodes = [
                {"id": f"n{i}", "goal": f"Read {order}", "kind": "tool", "tool": "get_order",
                 "args": [{"name": "order_id", "literal_json": json.dumps(order), "ref": None}],
                 "deps": [], "effect": "read", "resource": None, "checks": [], "outputs": [],
                 "post": {"check": "exists", "pointer": "/result/order_id", "value_json": None,
                          "description": "the order identifier is recorded"}, "alternatives": []}
                for i, order in enumerate(self.fixture["orders"], 1)]
            content = json.dumps({"plan_version": 1, "goal": "Check two order records", "nodes": nodes,
                                  "budget": {"max_llm_calls": 6, "max_tool_calls": 8,
                                             "max_wall_s": 180, "max_replans": 1}})
        elif "Evidence from completed plan steps" in prompt:
            content = json.dumps({"answer": answer, "citations": ["n1", "n2"]})
        elif "Lead role. Order these independent" in prompt:
            content = '{"order":"forward"}'
        elif "Lead role. Return a concise plan" in prompt and "Worker role." not in prompt:
            content = '{"plan":"Look up both orders, then report the observations."}'
        elif re.search(r'"role"\s*:\s*"tool"', prompt):
            content = json.dumps({"answer": answer})
        else:
            goal = re.findall(r"Look up order(?:s)? (ord_\d+)(?: and (ord_\d+))?", prompt, flags=re.IGNORECASE)
            orders = tuple(filter(None, goal[-1])) if goal else tuple(self.fixture["orders"])
            content = "".join('<tool_call>' + json.dumps({"name": "get_order", "arguments": {"order_id": order}})
                              + '</tool_call>' for order in orders)
        return {"content": content, "tokens_predicted": 16, "timings": {"cache_n": 0}, "id_slot": options.get("id_slot", 0)}


def make_control_runner(root: Path, runtime: SwitchboardRuntime, *, script: Any = None,
                        tokens: int = 65536) -> TopologyRunner:
    service = ToolsmithService(script or ScriptedTopologyBackend(), _Renderer(), profile=QWEN3_PROFILE)
    client = SteadyhandClient(service, max_tokens=512, slot_context=16384)
    suite = load_suite()
    model = {"profile": client.profile.name, "model": client.profile.model, "backend": "scripted_control"}
    grid = build_grid(suite, model=model, frozen_sha256=canonical_hash(runtime.record()),
                      task_ids=[WORKLOAD], tokens=tokens)
    return TopologyRunner(root, suite, grid, runtime, client, RegexTokenizer(), retries=0)


def run_topology_gate(root: str | Path) -> dict[str, Any]:
    path = Path(root)
    script = ScriptedTopologyBackend()
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=2, affinity="work_conserving")) as runtime:
        runner = make_control_runner(path / "run", runtime, script=script)
        records = runner.run()
        mirror = runner.mirror(path / "mirror")
        TopologyRunner.restore(path / "restore", path / "mirror")
        restored = make_control_runner(path / "restore", runtime, script=script)
        calls = len(script.calls)
        replay = restored.replay()
        reexecute = restored.run()
    by_mode = {row.key.topology: row for row in records}
    checks = {"all_topologies": set(by_mode) == set(TOPOLOGIES) and all(row.success is True for row in records),
              "equal_cap": len({canonical_hash(row.compatibility) for row in records}) == 1,
              "one_context": len({row["context"] for row in by_mode["sas_roles"].stages}) == 1,
              "fan_out": by_mode["orchestrator"].stages[1]["contexts"] == 2,
              "fixed_pipeline": by_mode["pipeline"].stages[1]["contexts"] == 1,
              "ensemble_isolated": by_mode["ensemble"].stages[0]["contexts"] == 3,
              "slots": bool(script.calls) and all(call["id_slot"] is not None for call in script.calls),
              "replay_resume": len(script.calls) == calls and [r.sha256 for r in replay] == [r.sha256 for r in records]
                               and [r.sha256 for r in reexecute] == [r.sha256 for r in records]}
    return {"passed": all(checks.values()), "checks": checks, "evidence": "cpu_control",
            "outcomes": {mode: row.outcome for mode, row in by_mode.items()},
            "calls_by_role": {mode: row.calls_by_role for mode, row in by_mode.items()},
            "mirror_sha256": canonical_hash(mirror), "grid_sha256": runner.grid.sha256}


def run_suite_gate() -> dict[str, Any]:
    suite = load_suite()
    summary = validate_suite(suite)
    from plumbline.stats import pass_k_curve, task_counts

    square = williams_order()
    values = (True, True, False, None)
    rows = [{"task_id": "planted", "cluster": "control", "episode_id": str(i), "success": success,
             "exclusion": "infrastructure" if success is None else None} for i, success in enumerate(values)]
    curve = pass_k_curve(task_counts(rows), (1, 2, 4))
    observed = {k: row["value"] for k, row in curve["pass^k"].items()}
    expected = {"1": 2 / 3, "2": 1 / 3, "4": None}
    return {**summary, "passed": len(summary["main_ids"]) == 40 and len(summary["conflict_ids"]) == 5
            and observed == expected, "plumbline_control": {"expected": expected, "observed": observed},
            "williams_order": square}


def run_live_control(root: Path, runtime: SwitchboardRuntime, client: SteadyhandClient, tokenizer: Any, *,
                     model: dict[str, Any], drive: Path | None = None, secrets: tuple[str, ...] = ()) -> dict[str, Any]:
    suite = load_suite()
    grid = build_grid(suite, model=model, frozen_sha256=canonical_hash(runtime.record()),
                      task_ids=[WORKLOAD], evidence_class="live_unscored", initial_cache="warm_declared")
    if drive is not None and (drive / "mirror.json").is_file() and not (root / "queue.db").exists():
        TopologyRunner.restore(root, drive)
    runner = TopologyRunner(root, suite, grid, runtime, client, tokenizer, retries=0, secrets=secrets)
    records = runner.run(drive=drive)
    mirror = json.loads((drive / "mirror.json").read_text()) if drive is not None else None
    summary = {"evidence": "live_unscored", "scored": False, "grid_sha256": grid.sha256, "task": WORKLOAD,
               "units": [{"topology": r.key.topology, "outcome": r.outcome, "exclusion": r.exclusion,
                          "replay_ok": r.replay_ok, "calls_by_role": r.calls_by_role, "stages": list(r.stages)}
                         for r in records],
               "mirror_sha256": canonical_hash(mirror) if mirror is not None else None,
               "replay_ok": all(r.replay_ok for r in records), "correct": all(r.success for r in records),
               "outcome": ("success" if all(r.success for r in records)
                           else "infrastructure" if any(r.exclusion for r in records) else "failure")}
    atomic_write_json(root / "control-summary.json", summary)
    return summary


def control_report(summary: dict[str, Any]) -> str:
    lines = ["# Switchboard topology control", "", "Unscored live control. Independent T4 and L4 acceptance is pending.",
             "", f"Task fixture `{summary['task']}`.", "", "| Topology | Outcome | Replay |", "| --- | --- | --- |"]
    for unit in summary["units"]:
        lines.append(f"| `{unit['topology']}` | `{unit['outcome']}` | {'verified' if unit['replay_ok'] else 'failed'} |")
    return "\n".join(lines) + "\n"
