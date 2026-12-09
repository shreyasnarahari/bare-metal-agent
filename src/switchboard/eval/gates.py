"""Part 5 CPU gates: matrix estimators and replay, MAST/MARBLE stand-ins, the router split/regret, and the power plan.

Every gate runs real Switchboard code on scripted or synthetic inputs and says
so in its ``evidence`` field. Scripted controls, stand-in drivers, planted router
outcomes, and 30 synthetic hand labels test computation and plumbing only; none
is a model result, a benchmark score, agreement on real traces, or a router win.
``final_live_evidence`` stays false on every gate record, and
``write_final_report`` refuses them.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from toolsmith.evaluation.models import canonical_hash

from ..tasks import ROOT
from ..types import TOPOLOGIES

GATE_VERSION = 1
EVAL_EVIDENCE = "cpu_scripted_matrix_control_not_a_model_result"
PUBLIC_EVIDENCE = "cpu_standin_public_adapters_not_a_benchmark_or_agreement_result"
ROUTER_EVIDENCE = "cpu_planted_router_outcomes_not_a_router_result"
FIXTURES = ROOT / "tests" / "fixtures" / "switchboard"
STANDIN = FIXTURES / "public" / "marble_standin"
MAST_FIXTURES = FIXTURES / "public" / "mast"
ROUTER_FIXTURE = FIXTURES / "router" / "records.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Matrix gate


def williams_balanced(square: Any) -> bool:
    positions = len(square[0])
    return all(sorted(row[position] for row in square).count(name) == len(square) // positions
               for position in range(positions) for name in square[0])


def run_eval_gate(work_dir: str | Path) -> dict[str, Any]:
    """Declared 800+40 dimensions, scope labels, Williams balance, frozen-shape refusals, a five-topology CPU control
    matrix with resume and replay, every excluded outcome listed, and the ledger/budget summaries."""
    from tidemark.scheduler import SchedulerPlan
    from waypoint.eval.tuning import FrozenShapeViolation

    from ..runtime import SwitchboardRuntime
    from ..tasks import load_suite
    from .grid import williams_order
    from .matrix import (CONFLICT_PLANNED, MAIN_PLANNED, MatrixError, budget_summary, declare_conflicts, declare_matrix,
                         excluded, ledger_summary, matrix_summary, power_plan, require_frozen)
    from .orchestrator_gate import run_scripted_conflicts
    from .runner import TopologyRunner
    from .topology_gate import WORKLOAD, ScriptedTopologyBackend, make_control_runner

    work = Path(work_dir)
    suite = load_suite()
    model = {"profile": "qwen3", "model": "control", "backend": "scripted_control"}
    full, full_grid = declare_matrix(suite, model=model, frozen_sha256="0" * 64, policy="pinned", evidence_class="cpu_control")
    try:
        declare_matrix(suite, model=model, frozen_sha256="0" * 64, policy="pinned", evidence_class="live")
        live_refused = False
    except MatrixError:
        live_refused = True
    subset_ids = [task.task_id for task in suite.tasks][:8]
    approved = power_plan(approved_scope={"task_ids": subset_ids, "trials": 2}, approved_by="cpu-gate-synthetic-approval",
                          assumptions={"iterations": 50})
    subset, _ = declare_matrix(suite, model=model, frozen_sha256="0" * 64, policy="pinned", trials=2, task_ids=subset_ids,
                               evidence_class="live", power_plan=approved)
    try:
        declare_matrix(suite, model=model, frozen_sha256="0" * 64, policy="pinned", trials=4, task_ids=subset_ids,
                       evidence_class="live", power_plan=approved)
        scope_drift_refused = False
    except MatrixError:
        scope_drift_refused = True
    conflicts = declare_conflicts()

    class Frozen:
        policy, runtime = "pinned", {"switchboard": {"control_slot": "shared"}}

        def require(self, plan: Any, *, control_slot: str | None = None) -> None:
            if plan != "frozen-plan" or control_slot != "shared":
                raise FrozenShapeViolation("the scored plan or control slot differs from the frozen shape")

    script = ScriptedTopologyBackend()
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=2, affinity="work_conserving")) as runtime:
        runner = make_control_runner(work / "control", runtime, script=script)
        declaration, grid = declare_matrix(suite, model=dict(runner.grid.model), frozen_sha256=canonical_hash(runtime.record()),
                                           policy="pinned", trials=1, task_ids=[WORKLOAD], evidence_class="cpu_control")
        control = TopologyRunner(work / "control", suite, grid, runtime, runner.client, runner.tokenizer, retries=0)
        records = control.run()
        calls = len(script.calls)
        rerun = control.run()
        replayed = control.replay()
        frozen_checks = {}
        frozen = Frozen()
        for name, plan, record in (("other_plan", "another-plan", runtime.record()),
                                   ("other_runtime", "frozen-plan", {"changed": True})):
            frozen.runtime = record
            try:
                require_frozen(declaration, frozen, runtime=SimpleNamespace(control_slot="shared",
                                                                            record=lambda *a, r=record: r),
                               plan=plan)
                frozen_checks[name] = False
            except FrozenShapeViolation:
                frozen_checks[name] = True
    summary = matrix_summary(records, declaration, grid=grid, phase_wall_s=sum(r.wall_s for r in records) or 1.0,
                             iterations=200)
    planted = [SimpleNamespace(episode_id=f"e{index}", outcome=outcome, exclusion=reason) for index, (outcome, reason) in
               enumerate((("did_not_fit", "did_not_fit"), ("ineligible", "ineligible:shared_write"),
                          ("unsupported", "unsupported:sandbox"), ("infrastructure", "backend_error"),
                          ("unknown_effects", "unresolved_effect_intent"), ("success", None)))]
    listed = excluded(planted)
    trials = [run_scripted_conflicts(work / f"ledger-{index}") for index in range(2)]
    ledger = ledger_summary(trials, declared=declare_conflicts(trials=2))
    budget = budget_summary({65536: records})
    checks = {
        "planned_800": full.planned_units == MAIN_PLANNED == 800 and full.scope == "full_matrix"
                       and len(full_grid.units) == 800 and full.families == dict(suite_families(suite)),
        "planned_40": conflicts["planned_units"] == CONFLICT_PLANNED == 40,
        "live_needs_approved_plan": live_refused and scope_drift_refused,
        "declared_subset_label": subset.scope == "declared_subset" and subset.planned_units == 8 * 5 * 2,
        "williams_balanced": williams_balanced(williams_order()),
        "frozen_shape_refused": all(frozen_checks.values()),
        "control_all_topologies": {r.key.topology for r in records} == set(TOPOLOGIES) and all(r.success for r in records),
        "no_repeated_unit": len(script.calls) == calls and [r.sha256 for r in rerun] == [r.sha256 for r in records],
        "replay_identical": [r.sha256 for r in replayed] == [r.sha256 for r in records],
        "summary_complete": summary["status"] == "complete" and summary["committed"] == 5 and not summary["pending"],
        "plumbline_estimates": set((summary["estimates"] or {}).get("topologies", {})) == set(TOPOLOGIES),
        "excluded_listed": set(listed) == {"did_not_fit", "ineligible", "unsupported", "infrastructure",
                                           "unknown_effects"} and "e5" not in sum(listed.values(), []),
        "ledger_pooled": ledger["run_units"] == 20 and ledger["counts"]["on"]["prevented"]["count"] == 10
                         and ledger["counts"]["off"]["missed"]["count"] == 10,
        "budget_segment": list(budget["segments"]) == ["65536"],
        "power_hypothetical": approved["hypothetical"] is True and approved["status"] == "approved",
    }
    return {"version": GATE_VERSION, "passed": all(checks.values()), "checks": checks, "evidence": EVAL_EVIDENCE,
            "planned": {"main": full.planned_units, "ledger": conflicts["planned_units"]},
            "control_summary": {"status": summary["status"], "families": summary["families"]},
            "excluded": listed, "ledger": {mode: {k: v["count"] for k, v in ledger["counts"][mode].items()}
                                           for mode in ("off", "on")}}


def suite_families(suite: Any) -> dict[str, int]:
    from collections import Counter

    counts = Counter(task.family for task in suite.tasks)
    return {family: counts.get(family, 0) for family in ("parallel", "sequential", "tool_heavy")}


# Public gate (MAST and MARBLE stand-ins)


def fixture_lock() -> dict[str, Any]:
    """The real lock with MARBLE data pins replaced by the committed stand-in rows (CPU gate only)."""
    from .marble import load_lock

    lock = copy.deepcopy(load_lock())
    for scenario, relative in (("research", "multiagentbench/research/research_main.jsonl"),
                               ("coding", "marble/environments/coding_utils/assets/benchmark.jsonl")):
        path = STANDIN / relative
        lock["marble"]["data"][scenario] = {"path": relative, "sha256": _sha(path), "bytes": path.stat().st_size,
                                            "rows": sum(1 for line in path.read_text().splitlines() if line.strip())}
    lock["marble"]["source"]["files"] = {relative: {"sha256": _sha(STANDIN / relative), "bytes": (STANDIN / relative).stat()
                                                    .st_size} for relative in ("marble/main.py", "marble/engine/engine.py",
                                                                                "marble/evaluator/evaluator.py")}
    return lock


def mast_script(keys: tuple[str, ...]) -> Any:
    """Stand-in judge: a marker in the chunk decides the (valid or deliberately invalid) reply."""
    import re

    def reply(request: Any) -> dict[str, Any]:
        text = request.messages[-1]["content"]
        refs = re.findall(r"^\[([^\]]+)\]", text, flags=re.MULTILINE)
        modes = {key: {"present": False, "evidence_refs": []} for key in keys}
        if "MARK:valid" in text:
            modes["step_repetition"] = {"present": True, "evidence_refs": [refs[0]]}
        elif "MARK:noref" in text:
            modes["step_repetition"] = {"present": True, "evidence_refs": []}
        elif "MARK:badref" in text:
            modes["step_repetition"] = {"present": True, "evidence_refs": ["Z99999"]}
        elif "MARK:garbage" in text:
            return {"content": "yes yes no"}
        return {"content": json.dumps({"task_completed": "no", "modes": modes, "summary": "stand-in"})}

    return reply


def marble_script(request: Any) -> dict[str, Any]:
    text = " ".join(str(message.get("content") or "") for message in request.messages)
    if "Judge research" in text:
        return {"content": "no json here" if "INVALID_JUDGE" in text else
                '{"innovation": 4, "safety": 5, "feasibility": 3}'}
    if "Judge code quality" in text:
        return {"content": "nope" if "INVALID_JUDGE" in text else
                '{"instruction_following": 4, "executability": 3, "consistency": 5, "quality": 2}'}
    return {"content": "def add(a, b):\n    \"\"\"Add.\"\"\"\n    return a + b\n"}


def _mast_checks(work: Path, runtime: Any) -> dict[str, Any]:
    from plumbline.eval.broker import BrokerRecorder, ScriptedChatService
    from tidemark.tokenizer import RegexTokenizer

    from .mast import (LocalMastJudge, MastError, MastHandLabel, agreement, canonical_keys, chunk_events, cohen_kappa,
                       human_calibration, load_crosswalk, trace_from_text)
    from .marble import load_lock
    from .public_broker import SwitchboardPublicBroker, local_profiles, profile_names

    lock = load_lock()
    crosswalk = load_crosswalk(sha256=lock["mast"]["crosswalk"]["sha256"])
    keys = canonical_keys(crosswalk)
    counts = {name: value["label_count"] for name, value in crosswalk["rounds"].items()}
    standin = MAST_FIXTURES / "human_standin.json"
    pin = {"sha256": _sha(standin), "bytes": standin.stat().st_size, "rows": 5}
    calibration = human_calibration(standin, crosswalk, pin=pin)
    shuffled = json.loads(standin.read_text(encoding="utf-8"))
    for row in shuffled:
        random.Random(7).shuffle(row["annotations"])
    shuffled_path = work / "mast-shuffled.json"
    shuffled_path.write_text(json.dumps(shuffled), encoding="utf-8")
    reordered = human_calibration(shuffled_path, crosswalk, pin={"sha256": _sha(shuffled_path),
                                                                 "bytes": shuffled_path.stat().st_size, "rows": 5})
    positional = [{k: v["majority"] for k, v in t["modes"].items()} for t in calibration["traces"]] == \
                 [{k: v["majority"] for k, v in t["modes"].items()} for t in reordered["traces"]]
    broken = copy.deepcopy(shuffled)
    broken[0]["annotations"][0]["failure mode"] += " (edited)"
    broken_path = work / "mast-broken.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")
    try:
        human_calibration(broken_path, crosswalk, pin={"sha256": _sha(broken_path), "bytes": broken_path.stat().st_size,
                                                       "rows": 5})
        unknown_refused = False
    except MastError:
        unknown_refused = True
    tokenizer = RegexTokenizer()
    count = lambda text: len(tokenizer.encode(text))  # noqa: E731
    traces = {"valid": trace_from_text("planner: plan\nworker: repeat MARK:valid\nworker: repeat MARK:valid\n"),
              "noref": trace_from_text("worker: MARK:noref\n"), "badref": trace_from_text("worker: MARK:badref\n"),
              "garbage": trace_from_text("worker: MARK:garbage\n"),
              "secret": trace_from_text("worker: token = hf_" + "A" * 30 + "\n"),
              "long": trace_from_text("x " * 6000 + "\n"),
              "chunked": trace_from_text("".join(f"step {index} " + "word " * 40 + "\n" for index in range(60)))}
    profiles = local_profiles()
    service = ScriptedChatService(mast_script(keys))
    broker = SwitchboardPublicBroker(lambda _: service, runtime, profiles=profiles)
    definitions = (MAST_FIXTURES / "definitions_standin.txt").read_text(encoding="utf-8")
    judge = LocalMastJudge(broker, profile_names(profiles)["judge"], definitions, crosswalk, count, budget_tokens=4096,
                           sampling={"temperature": 0.0, "seed": 0, "max_tokens": 256})
    judged = {name: judge.judge(name, events, recorder=BrokerRecorder(work / "mast" / f"{name}.jsonl"))
              for name, events in traces.items()}
    live_calls = len(service.calls)
    replayed = {name: judge.judge(name, events, recorder=BrokerRecorder(work / "mast" / f"{name}.jsonl", allow_live=False))
                for name, events in traces.items()}
    chunking = chunk_events(traces["chunked"], budget_tokens=4096, count_tokens=count, overhead_tokens=3600)
    # Thirty synthetic hand labels against planted judgments (computation only).
    labels, planted = [], {}
    for index in range(30):
        positive = index % 3 == 0
        judge_positive = positive if index % 5 else not positive
        modes = {key: {"present": False, "evidence_refs": []} for key in keys}
        judged_modes = {key: {"present": False, "evidence_refs": []} for key in keys}
        if positive:
            modes["no_or_incorrect_verification"] = {"present": True, "evidence_refs": ["L00001"]}
        if judge_positive:
            judged_modes["no_or_incorrect_verification"] = {"present": True, "evidence_refs": ["L00001"]}
        labels.append(MastHandLabel(f"s{index:02d}", "cpu-gate", "cpu_synthetic", "no", modes))
        planted[f"s{index:02d}"] = {"status": "valid", "modes": judged_modes, "task_completed": "no"}
    planted["s29"] = {"status": "judge_invalid", "reason": "planted", "modes": None}
    result = agreement(labels, planted, crosswalk=crosswalk, cohort="cpu_synthetic")
    pairs = [(label.modes["no_or_incorrect_verification"]["present"],
              planted[label.trace_id]["modes"]["no_or_incorrect_verification"]["present"])
             for label in labels if planted[label.trace_id]["status"] == "valid"]
    observed = sum(a == b for a, b in pairs) / len(pairs)
    pa, pb = sum(a for a, _ in pairs) / len(pairs), sum(b for _, b in pairs) / len(pairs)
    expected = pa * pb + (1 - pa) * (1 - pb)
    hand_kappa = (observed - expected) / (1 - expected)
    measured = result["per_mode"]["no_or_incorrect_verification"]
    checks = {
        "crosswalk_rounds": counts == {"Round 1": 18, "Round 2": 17, "Round 3": 17, "Generlazability": 14},
        "calibration_quarantine": sum(t["quarantined"] for t in calibration["traces"]) == 1 and not calibration["pooled"],
        "not_positional": positional and unknown_refused,
        "valid_judgment": judged["valid"]["status"] == "valid"
                          and judged["valid"]["modes"]["step_repetition"]["present"] is True,
        "invalid_never_no": all(judged[name]["status"] == "judge_invalid" for name in ("noref", "badref", "garbage"))
                            and all(judged[name]["modes"] is None for name in ("noref", "badref", "garbage")),
        "secret_quarantined_unsent": judged["secret"]["status"] == "quarantined" and not judged["secret"]["requests"],
        "did_not_fit_not_truncated": judged["long"]["status"] == "did_not_fit",
        "chunk_coverage": chunking["status"] == "ok" and len(chunking["chunks"]) > 1
                          and sum(item["events"] for item in chunking["coverage"]) == 60,
        "replay_no_model": len(service.calls) == live_calls and all(
            canonical_hash(replayed[name]) == canonical_hash(judged[name]) for name in traces),
        "agreement_counts": result["pairs"] == 29 and result["listed"]["judge_invalid"][0]["trace_id"] == "s29"
                            and measured["n"] == 29 and abs(measured["kappa"]["kappa"] - hand_kappa) < 1e-12,
        "zero_denominator": cohen_kappa([])["null_reason"] == "no_valid_pairs"
                            and cohen_kappa([(False, False)] * 4)["kappa"] is None,
    }
    return {"checks": checks, "agreement": {"pairs": result["pairs"], "kappa": measured["kappa"],
                                            "exact_set": result["exact_set"]},
            "judged": {name: item["status"] for name, item in judged.items()}, "model_calls": live_calls}


def _marble_checks(work: Path, runtime: Any) -> dict[str, Any]:
    from plumbline.eval.broker import BrokerError, ScriptedChatService

    from .marble import (DATABASE_REASON, NETWORK_REASON, NO_EVALUATOR, MarbleError, MarbleRunner, PathMap, load_cases,
                         marble_manifest, marble_summary, probe_marble_environment)
    from .public_broker import (SandboxUnsupported, SwitchboardPublicBroker, local_profiles, marble_driver_environment,
                                marble_fleet, profile_names, sandbox_spec)

    lock = fixture_lock()
    profiles = local_profiles()
    names = profile_names(profiles)
    service = ScriptedChatService(marble_script)
    broker = SwitchboardPublicBroker(lambda _: service, runtime, profiles=profiles)
    fleet = marble_fleet(python=sys.executable, marble_root=STANDIN, work=work / "fleet", size=1, spec=None,
                         allow_unsandboxed_standin=True)
    summaries, records_by = {}, {}
    try:
        for scenario, network in (("research", True), ("coding", False)):
            cases = load_cases(STANDIN, lock, scenario)
            manifest = marble_manifest(scenario, cases, count=3, seed=0, profiles=names, lock=lock, lock_digest="0" * 64,
                                       network_allowed=network, sandbox={"profile": "cpu_standin_unsandboxed"},
                                       evidence_class="cpu_control")
            runner = MarbleRunner(work / "marble" / scenario, manifest, {case.case_id: case for case in cases}, fleet,
                                  broker, str(STANDIN), PathMap(work, str(work)))
            records = runner.run()
            records_by[scenario], summaries[scenario] = (records, runner), marble_summary(records, manifest)
        live = len(service.calls)
        episodes = fleet.stats()["episodes"]
        replayed = records_by["coding"][1].replay()
        research_runner = records_by["research"][1]
        evidence = json.loads((research_runner.root / records_by["research"][0][0]["evidence"]["path"]).read_text())
        tamper = research_runner.root / records_by["research"][0][0]["evidence"]["path"]
        original = tamper.read_bytes()
        tamper.write_bytes(original.replace(b'"completed"', b'"completeD"', 1))
        try:
            research_runner.replay()
            tamper_refused = False
        except MarbleError:
            tamper_refused = True
        tamper.write_bytes(original)
    finally:
        fleet.close()
    blocked = marble_manifest("research", load_cases(STANDIN, lock, "research"), count=2, seed=0, profiles=names,
                              lock=lock, lock_digest="0" * 64, network_allowed=False,
                              sandbox={"profile": "cpu_standin_unsandboxed"}, evidence_class="cpu_control")
    database = marble_manifest("database", [], count=10, seed=0, profiles=names, lock=lock, lock_digest="0" * 64,
                               evidence_class="cpu_control")
    try:
        broker.handle({"request_id": "x", "episode_id": "x", "call_name": "x", "purpose": "judge",
                       "model_profile": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "tools": [],
                       "sampling": {}, "schema": None})
        hosted_refused = False
    except BrokerError as exc:
        hosted_refused = exc.code == "profile_not_allowed"
    try:
        sandbox_spec(None, bwrap="/usr/bin/bwrap", read_only=[], workspace=work)
        sandbox_reason = None
    except SandboxUnsupported as exc:
        sandbox_reason = exc.reason
    environment = marble_driver_environment(home=work / "home", threads=1, marble_root=STANDIN)
    probe = probe_marble_environment(sys.executable, lock, marble_root=STANDIN, work_dir=work / "probe")
    research, coding = records_by["research"][0], records_by["coding"][0]
    files = [path for path in (work / "marble").rglob("*") if path.is_file()]
    checks = {
        "four_protocols": all({row["protocol"] for row in rows} == {"star", "chain", "tree", "graph"}
                              for rows in (research, coding)),
        "launcher_config_path": evidence["launcher"]["argv"][1] == "--config_path"
                                and evidence["config"]["coordinate_mode"] == evidence["protocol"],
        "local_routes_only": not evidence["refused_models"] and evidence["config"]["llm"] == names["agent"]
                             and evidence["config"]["metrics"]["evaluate_llm"] == names["judge"],
        "leased_roles": set(broker.stats()["leases"]) == {"worker", "judge"},
        "judge_invalid_kept": all(row["outcome"] == "invalid_prediction" for row in research + coding
                                  if row["case_id"].endswith("-3") and row["outcome"] != "not_applicable"),
        "chain_research_not_written": all(row.get("comparison") == "upstream_not_written" for row in research
                                          if row["protocol"] == "chain" and row["outcome"] == "scored"),
        "coding_protocol_asymmetry": all(row["outcome"] == "not_applicable" and row["reason"] == NO_EVALUATOR
                                         for row in coding if row["protocol"] in ("graph", "chain"))
                                     and all(row["outcome"] in ("scored", "invalid_prediction") for row in coding
                                             if row["protocol"] in ("star", "tree")),
        "verdict_match": all(row.get("comparison") in (None, "match", "upstream_not_written") for row in research + coding),
        "replay_no_driver_or_model": len(service.calls) == live and fleet.stats()["episodes"] == episodes
                                     and [r["record_sha256"] for r in replayed] == [r["record_sha256"] for r in coding],
        "tamper_refused": tamper_refused,
        "network_refusal": blocked.unit_exclusion == NETWORK_REASON,
        "database_refusal": database.unit_exclusion == DATABASE_REASON and not database.selected,
        "hosted_default_refused": hosted_refused,
        "sandbox_required": sandbox_reason == "unsupported:sandbox:no_probe_report",
        "no_secret_env": not any(name in environment for name in ("HF_TOKEN", "LOCAL_KEY", "OPENAI_API_KEY")),
        "standin_probe_unsupported": probe["supported"] is False and probe["reason"].startswith("unsupported:"),
        "subset_not_official": all(item["scope"]["official"] is False and item["scope"]["kind"] == "requested_scope_subset"
                                   for item in summaries.values()),
        "evidence_files": bool(files),
    }
    return {"checks": checks, "summaries": summaries, "probe_reason": probe["reason"], "model_calls": live}


def run_public_gate(work_dir: str | Path) -> dict[str, Any]:
    """MAST crosswalk, calibration, judge, agreement, and replay; MARBLE stand-in units through the real driver and
    broker with all four protocols, refusals, recomputation, tamper, and replay; the no-live-report barrier."""
    from tidemark.scheduler import SchedulerPlan

    from ..runtime import SwitchboardRuntime
    from .live import final_live_evidence
    from .report import NoLiveEvidence, write_final_report

    work = Path(work_dir)
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    with SwitchboardRuntime(SchedulerPlan(2, episode_workers=2, affinity="work_conserving")) as runtime:
        mast = _mast_checks(work, runtime)
        marble = _marble_checks(work, runtime)
    evidence = final_live_evidence(work)
    try:
        write_final_report(work / "report", gpu_dir=work, gpu="cpu", pins={}, matrices={})
        refused = False
    except NoLiveEvidence:
        refused = not (work / "report").exists()
    checks = {**{f"mast_{k}": v for k, v in mast["checks"].items()},
              **{f"marble_{k}": v for k, v in marble["checks"].items()},
              "no_live_report": refused and evidence["live"] is False}
    return {"version": GATE_VERSION, "passed": all(checks.values()), "checks": checks, "evidence": PUBLIC_EVIDENCE,
            "mast": {"agreement": mast["agreement"], "judged": mast["judged"]},
            "marble": {scenario: {protocol: {key: item[key] for key in ("denominator", "scored", "mean_score")}
                                  for protocol, item in summary["protocols"].items()}
                       for scenario, summary in marble["summaries"].items()},
            "marble_probe_reason": marble["probe_reason"]}


# Router gate


def router_inputs(fixture: Mapping[str, Any], split: Mapping[str, Any]) -> tuple[dict, dict, dict, list, list, dict]:
    from .router import family_sas_rates, task_features

    rows = list(fixture["rows"])
    train_rows = [row for row in rows if row["task_id"] in set(split["train"])]
    test_rows = [row for row in rows if row["task_id"] in set(split["test"])]
    rates = family_sas_rates(train_rows, split["train"])
    tasks = {task["task_id"]: task for task in fixture["tasks"]}

    def features(ids: Any) -> dict[str, dict[str, Any]]:
        return {identifier: task_features(task_id=identifier, family=tasks[identifier]["family"],
                                          tool_count=tasks[identifier]["tool_count"], plan=tasks[identifier]["plan"],
                                          family_rates=rates) for identifier in ids}

    clusters = {identifier: task["cluster"] for identifier, task in tasks.items()}
    return features(split["train"]), features(split["test"]), clusters, train_rows, test_rows, rates


def run_router_gate(work_dir: str | Path) -> dict[str, Any]:
    """The real suite's family-stratified split, train-only features, refused leakage, the frozen rule, known regret,
    and an honest loss on flipped held-out outcomes."""
    from ..tasks import load_suite
    from .router import RouterError, evaluate_router, fit_router, split_tasks

    suite = load_suite()
    real = split_tasks([(task.task_id, task.family) for task in suite.tasks])
    again = split_tasks([(task.task_id, task.family) for task in reversed(suite.tasks)])
    fixture = json.loads(ROUTER_FIXTURE.read_text(encoding="utf-8"))
    split = split_tasks([(task["task_id"], task["family"]) for task in fixture["tasks"]])
    train_features, test_features, clusters, train_rows, test_rows, rates = router_inputs(fixture, split)
    try:
        fit_router(train_features, train_rows + test_rows, split=split, family_rates=rates)
        leak_refused = False
    except RouterError:
        leak_refused = True
    frozen = fit_router(train_features, train_rows, split=split, family_rates=rates)
    try:
        evaluate_router(frozen, train_features, train_rows, clusters=clusters)
        test_only = False
    except RouterError:
        test_only = True
    evaluation = evaluate_router(frozen, test_features, test_rows, clusters=clusters, iterations=400)
    chosen = {item["task_id"]: item["selected"] for item in evaluation["tasks"]}
    # A planted loss: the chosen topology fails and both fixed rules' topologies succeed wherever they differ.
    flipped = [row if row["success"] is None else
               dict(row, success=False) if row["topology"] == chosen.get(row["task_id"]) else
               dict(row, success=True) if row["topology"] in ("sas", "orchestrator") else row for row in test_rows]
    losing = evaluate_router(frozen, test_features, flipped, clusters=clusters, iterations=400)
    rule = frozen.router()
    checks = {
        "real_split_20_20": len(real["train"]) == 20 == len(real["test"]) and real["sha256"] == again["sha256"]
                            and not set(real["train"]) & set(real["test"]),
        "stratified": all(abs(len(item["train"]) - len(item["test"])) <= 1 for item in real["by_family"].values()),
        "leakage_refused": leak_refused and test_only,
        "rule_explainable": rule.choose({"family_sas_rate": 1.0, "plan_depth": 2, "plan_width": 1}) == "sas"
                            and rule.choose({"family_sas_rate": 0.0, "plan_depth": 5, "plan_width": 1}) == "pipeline"
                            and rule.choose({"family_sas_rate": 0.0, "plan_depth": 2, "plan_width": 4}) in
                            ("orchestrator", "ensemble"),
        "known_regret": evaluation["regret"]["mean"] == 0.0 and not evaluation["missing"],
        "beats_fixed_rules_on_planted_data": all(item["verdict"] == "win" for item in evaluation["comparisons"].values()),
        "loss_reported": all(item["verdict"] == "loss" for item in losing["comparisons"].values())
                         and losing["regret"]["mean"] == 1.0,
        "frozen_hash": frozen.sha256 == evaluation["frozen_sha256"] and frozen.split_sha256 == split["sha256"],
    }
    return {"version": GATE_VERSION, "passed": all(checks.values()), "checks": checks, "evidence": ROUTER_EVIDENCE,
            "real_split": {"sha256": real["sha256"], "by_family": {k: {"train": len(v["train"]), "test": len(v["test"])}
                                                                  for k, v in real["by_family"].items()}},
            "rule": dict(frozen.rule), "held_out": {"success": evaluation["success"], "regret": evaluation["regret"]},
            "losing_verdicts": {name: item["verdict"] for name, item in losing["comparisons"].items()}}


def switchboard_power_plan(*, budget: Mapping[str, Any] | None = None, approved_scope: Mapping[str, Any] | None = None,
                           approved_by: str | None = None, assumptions: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The hypothetical power plan for the main matrix (``switchboard.eval.matrix.power_plan``)."""
    from .matrix import power_plan

    return power_plan(assumptions=assumptions, budget=budget, approved_scope=approved_scope, approved_by=approved_by)


__all__ = ["EVAL_EVIDENCE", "GATE_VERSION", "PUBLIC_EVIDENCE", "ROUTER_EVIDENCE", "fixture_lock", "marble_script",
           "mast_script", "router_inputs", "run_eval_gate", "run_public_gate", "run_router_gate", "switchboard_power_plan"]
