"""The ReAct baseline: the existing loop per unit, scoring, failure taxonomy, claims, resume, sandbox, and reports."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from steadyhand.journal import read_journal
from steadyhand.tools import build_registry
from tidemark.scheduler import SchedulerPlan
from waypoint.eval.react import (
    _outcome_from,
    budgets_for,
    plan_units,
    run_react_baseline,
    scripted_client_factory,
    security_for,
    unit_files,
    validate_sandbox_references,
    RunInterrupted,
)
from waypoint.eval.report import BASELINE_COLUMNS, write_run_report
from waypoint.journal import read_run_journal
from waypoint.manifest import RunManifestMismatch
from waypoint.replay import replay_run
from waypoint.runtime import CapacityGate, WaypointRuntime
from waypoint.types import Outcome

from waypoint_support import (
    FatalClient,
    LoopClient,
    OptionScripted,
    ShellClient,
    factory_of,
    manifest,
    sandbox_backend,
    sandbox_probe,
    store_ids,
    suite,
)


@pytest.fixture(scope="module")
def store_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("store-run")
    run = run_react_baseline(suite(), manifest("store", root, task_ids=store_ids()), run_dir=root,
                             client_factory=scripted_client_factory())
    return run


def test_scripted_clean_references_succeed_and_faults_follow_the_existing_recovery(store_run):
    by_variant = Counter((r.variant, r.outcome) for r in store_run.results)
    assert by_variant[("clean", "success")] == len(store_ids())
    assert all(r.outcome in ("success", "failure") for r in store_run.results)
    # The scripted model stops on a non-retryable write fault, as in Steadyhand: those units fail on the store gold.
    failed = {(r.task_id, r.variant) for r in store_run.results if r.outcome == "failure"}
    assert ("wp_lin_refund_01", "explicit_permanent") in failed
    assert all(variant != "clean" for _, variant in failed)
    for result in store_run.results:
        assert result.replay_verified and result.journal_sha256 and result.child_manifest_sha256
        assert result.task_success is (result.outcome == "success")


def test_model_calls_steps_and_tokens_come_from_the_child_journal(store_run):
    for result in store_run.results[:10]:
        records = read_journal(store_run.run_dir / result.journal)
        assert result.model_calls == sum(1 for r in records if r["event"] == "model_turn")
        assert result.steps == records[-1]["steps"]
        assert result.prompt_tokens == records[-1]["prompt_tokens"]
        assert result.completion_tokens == records[-1]["completion_tokens"]
        assert result.purposes == {"agent": result.model_calls}
        started = records[0]
        assert started["bulkhead"] is not None  # every unit runs under Bulkhead (deny-all)


def test_the_run_records_link_every_unit_and_finish(store_run):
    records = read_run_journal(store_run.run_dir / "run.jsonl")
    assert records[0]["event"] == "run_started" and records[-1]["event"] == "run_finished"
    assert records[-1]["finished"] == len(store_run.results)
    refs = [r for r in records if r["event"] == "episode_ref"]
    assert len(refs) == len(store_run.results)
    for name in ("manifest.json", "units.jsonl", "checkpoint.json"):
        assert (store_run.run_dir / name).is_file()
    assert unit_files(store_run.results[0])[:4] == ["manifest.json", "run.jsonl", "units.jsonl", "checkpoint.json"]


def test_a_second_call_resumes_without_rerunning_anything(store_run):
    before = (store_run.run_dir / "units.jsonl").read_text()
    again = run_react_baseline(suite(), manifest("store", store_run.run_dir, task_ids=store_ids()), run_dir=store_run.run_dir,
                               client_factory=factory_of(lambda task: FatalClient()))
    assert again.resumed and again.attempts == 0
    assert (store_run.run_dir / "units.jsonl").read_text() == before
    assert [r.result_sha256 for r in again.results] == [r.result_sha256 for r in store_run.results]


def test_a_changed_manifest_refuses_resume(store_run):
    changed = manifest("store", store_run.run_dir, task_ids=store_ids(), model={"profile": "other", "model": "scripted/follow_hints"})
    with pytest.raises(RunManifestMismatch) as error:
        run_react_baseline(suite(), changed, run_dir=store_run.run_dir, client_factory=scripted_client_factory())
    assert error.value.field == "model.profile"


def test_the_record_only_csv_and_report(store_run):
    paths = write_run_report(store_run.run_dir, suite())
    lines = paths["baseline_csv"].read_text().splitlines()
    assert lines[0].split(",") == list(BASELINE_COLUMNS)
    assert len(lines) == 1 + len(store_run.results)
    text = paths["report"].read_text()
    assert "CPU scripted control-plane evidence" in text and "not model accuracy" in text
    assert "| linear | clean | 8 | 8/8 = 1.000 [0.676, 1.000]" in text
    assert "Not shown: CPU scripted runs carry no model throughput" in text


def test_an_interrupted_run_resumes_with_a_new_segment(tmp_path):
    ids = store_ids(limit=4)
    calls = {"n": 0}

    def flaky(task):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt("the runtime disconnected")
        return scripted_client_factory()(task, "clean", "x")

    with pytest.raises(KeyboardInterrupt):
        run_react_baseline(suite(), manifest("interrupted", tmp_path, task_ids=ids, variants=("clean",)), run_dir=tmp_path,
                           client_factory=factory_of(flaky))
    run = run_react_baseline(suite(), manifest("interrupted", tmp_path, task_ids=ids, variants=("clean",)), run_dir=tmp_path,
                             client_factory=scripted_client_factory())
    assert run.resumed and [r.outcome for r in run.results] == ["success"] * 4
    events = [r["event"] for r in read_run_journal(tmp_path / "run.jsonl")]
    assert events.count("run_resumed") == 1 and events[-1] == "run_finished"
    assert replay_run(tmp_path, suite()).ok


def test_claims_stop_duplicate_workers(tmp_path):
    ids = store_ids(limit=2)
    built = manifest("claimed", tmp_path, task_ids=ids, variants=("clean",))
    units = plan_units(suite(), built)
    (tmp_path / "claims").mkdir()
    (tmp_path / "claims" / f"{units[0].unit_id}.claim").write_text("4242\n")
    with pytest.raises(RuntimeError, match="produced no result"):
        run_react_baseline(suite(), built, run_dir=tmp_path, client_factory=scripted_client_factory())
    assert not list((tmp_path / "journals").glob("*.jsonl")) or len(list((tmp_path / "journals").glob("*.jsonl"))) == 1


def test_infrastructure_reruns_with_new_labels_then_exhausts(tmp_path):
    ids = store_ids(limit=1)
    run = run_react_baseline(suite(), manifest("infra", tmp_path, task_ids=ids, variants=("clean",)), run_dir=tmp_path,
                             client_factory=factory_of(lambda task: FatalClient()), retries=2, abort_limit=10)
    result = run.results[0]
    assert result.outcome == Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value and result.task_success is None
    assert result.attempt == 3 and result.reason_code == "backend_connection_error"
    attempts = [json.loads(line) for line in (tmp_path / "units.jsonl").read_text().splitlines()]
    assert [a["outcome"] for a in attempts] == ["infrastructure", "infrastructure", "infrastructure_retries_exhausted"]
    assert len({a["episode_id"] for a in attempts}) == 3  # each retry is a new labeled episode
    started = [r for r in read_run_journal(tmp_path / "run.jsonl") if r["event"] == "unit_started"]
    assert [r["run_label"].rsplit("/", 1)[-1] for r in started][1:] == ["retry-1", "retry-2"]
    assert replay_run(tmp_path, suite()).ok


def test_repeated_infrastructure_interrupts_the_run(tmp_path):
    ids = store_ids(limit=3)
    with pytest.raises(RunInterrupted):
        run_react_baseline(suite(), manifest("down", tmp_path, task_ids=ids, variants=("clean",)), run_dir=tmp_path,
                           client_factory=factory_of(lambda task: FatalClient()), retries=0, abort_limit=2)
    events = [r["event"] for r in read_run_journal(tmp_path / "run.jsonl")]
    assert "run_finished" not in events and events.count("unit_finished") == 2


def test_budget_exhaustion_and_the_model_call_cap_are_their_own_outcomes(tmp_path):
    ids = ["wp_lin_status_01"]
    run = run_react_baseline(suite(), manifest("budget", tmp_path / "a", task_ids=ids, variants=("clean",)), run_dir=tmp_path / "a",
                             client_factory=factory_of(lambda task: LoopClient()))
    assert run.results[0].outcome == "budget_exhausted" and run.results[0].task_success is False
    runtime = WaypointRuntime(SchedulerPlan(agent_slots=1), cpu_executor=lambda: ThreadPoolExecutor(1))
    with runtime:
        capped = run_react_baseline(
            suite(), manifest("cap", tmp_path / "b", task_ids=ids, variants=("clean",), scheduler=runtime.plan.as_dict()),
            run_dir=tmp_path / "b", client_factory=factory_of(lambda task: LoopClient()), runtime=runtime,
        )
    # A runtime cap of max_steps * 2 + 2 is above the step budget: the step budget ends the episode first.
    assert capped.results[0].outcome == "budget_exhausted"
    records = [{"event": "episode_started", "episode_id": "ep_x"}, {"event": "episode_finished", "status": "aborted",
                                                                       "error_code": "model_call_cap"}]
    assert _outcome_from(records, ["ended aborted"]) == (Outcome.BUDGET_EXHAUSTED, "model_call_cap")


def test_permission_required_and_other_endings_map_to_their_labels():
    finished = {"event": "episode_finished", "status": "escalated", "error_code": None}
    denied = [{"event": "observation", "observation": {"error_type": "permission_required"}}, finished]
    assert _outcome_from(denied, ["ended escalated"]) == (Outcome.PERMISSION_REQUIRED, "permission_required")
    assert _outcome_from([finished], []) == (Outcome.SUCCESS, None)
    assert _outcome_from([{**finished, "status": "aborted", "error_code": "backend_timeout"}], ["x"]) == (
        Outcome.INFRASTRUCTURE, "backend_timeout")
    assert _outcome_from([{**finished, "status": "aborted", "error_code": "completion_truncated"}], ["x"]) == (
        Outcome.FAILURE, "completion_truncated")


def test_did_not_fit_and_unsupported_units_stay_out_of_denominators(tmp_path):
    ids = ["wp_lin_status_01", "wp_lin_sandbox_totals_01"]
    gate = CapacityGate(False, "did_not_fit", {"per_slot_context": 16384, "free_vram_mib": 0})
    run = run_react_baseline(suite(), manifest("nofit", tmp_path / "a", task_ids=ids, variants=("clean",)), run_dir=tmp_path / "a",
                             client_factory=scripted_client_factory(), capacity=gate)
    assert {r.outcome for r in run.results} == {"did_not_fit"}
    assert all(r.task_success is None and r.evidence_sha256 for r in run.results)
    evidence = json.loads((tmp_path / "a" / "evidence" / f"{run.results[0].unit_id}.json").read_text())
    assert evidence["capacity"]["free_vram_mib"] == 0
    assert replay_run(tmp_path / "a", suite()).ok

    run = run_react_baseline(suite(), manifest("nosandbox", tmp_path / "b", task_ids=ids, variants=("clean",)),
                             run_dir=tmp_path / "b", client_factory=scripted_client_factory())
    outcomes = {r.task_id: (r.outcome, r.reason_code) for r in run.results}
    assert outcomes == {"wp_lin_status_01": ("success", None),
                        "wp_lin_sandbox_totals_01": ("unsupported", "no_proven_sandbox_backend")}
    text = write_run_report(tmp_path / "b", suite())["report"].read_text()
    assert "no_proven_sandbox_backend" in text and "1/1 = 1.000" in text


def test_the_runtime_path_leases_every_call_and_passes_the_slot(tmp_path):
    ids = store_ids(limit=6)
    runtime = WaypointRuntime(SchedulerPlan(agent_slots=2, prefetch_depth=1), cpu_executor=lambda: ThreadPoolExecutor(1))
    clients = []

    def make(task):
        client = OptionScripted(task.steadyhand_task())
        clients.append(client)
        return client

    with runtime:
        run = run_react_baseline(suite(), manifest("leased", tmp_path, task_ids=ids, variants=("clean",), scheduler=runtime.plan.as_dict()),
                                 run_dir=tmp_path, client_factory=factory_of(make, pass_slot=True), runtime=runtime)
        stats = runtime.stats()
    assert [r.outcome for r in run.results] == ["success"] * 6
    calls = sum(r.model_calls for r in run.results)
    assert stats["slots"]["leases"] == calls == stats["model_calls_by_purpose"]["agent"]
    assert all("id_slot" in options and options["id_slot"] in (0, 1) for client in clients for options in client.options)
    assert stats["max_slot_busy"] <= 2


def test_unit_ids_change_with_the_frozen_configuration(tmp_path):
    a = plan_units(suite(), manifest("ids", tmp_path, task_ids=store_ids(limit=2), scheduler={"agent_slots": 2}))
    b = plan_units(suite(), manifest("ids", tmp_path, task_ids=store_ids(limit=2), scheduler={"agent_slots": 3}))
    c = plan_units(suite(), manifest("other-run", tmp_path, task_ids=store_ids(limit=2), scheduler={"agent_slots": 2}))
    assert [u.unit_id for u in a] != [u.unit_id for u in b]
    assert [u.unit_id for u in a] == [u.unit_id for u in c]  # the run id is not part of a unit's identity


def test_security_and_budgets_are_the_same_rule_for_every_unit():
    task = suite().by_id()["wp_disc_other_order_01"]
    steps = task.max_steps
    assert budgets_for(task, 512).as_dict() == {"max_steps": steps, "max_prompt_tokens": steps * 8192,
                                                "max_completion_tokens": steps * 512, "max_wall_clock_s": None}
    config = security_for(task)
    assert config.approval_mode.value == "deny_all" and "issue_refund" in config.task_policy.tools
    with pytest.raises(ValueError, match="proven backend"):
        security_for(suite().by_id()["wp_lin_sandbox_totals_01"])


def test_waypoint_leaves_the_default_registry_and_golden_episodes_unchanged():
    from steadyhand.journal import JOURNAL_VERSION
    from steadyhand.replay import replay_episode

    golden = sorted((Path(__file__).parent / "fixtures" / "steadyhand_episodes").glob("ep_*.jsonl"))
    assert JOURNAL_VERSION == 1 and len(golden) == 3
    for path in golden:
        recorded = json.loads(path.with_name(path.stem + ".manifest.json").read_text())
        assert recorded["schema_sha256"] == build_registry().schemas_sha256()
        replay_episode(path)


needs_sandbox = pytest.mark.skipif(sandbox_probe()[0] is None, reason=sandbox_probe()[1] or "")


@needs_sandbox
def test_sandbox_references_run_in_a_proven_sandbox_with_independent_evidence(tmp_path):
    backend = sandbox_backend(tmp_path / "root")
    report = validate_sandbox_references(suite(), backend, tmp_path / "refs")
    assert report["status"] == "executed_sandbox" and report["tasks"] == 8, report
    units = [json.loads(line) for line in (tmp_path / "refs" / "units.jsonl").read_text().splitlines()]
    calc = next(u for u in units if u["task_id"] == "wp_disc_sandbox_tests_01")
    evidence = json.loads((tmp_path / "refs" / "evidence" / f"{calc['unit_id']}.json").read_text())
    assert evidence["checks"]["calc_check"]["exit_code"] == 0 and evidence["problems"] == []
    # Every episode workspace was removed after its evidence was captured (the backend's own hidden bookkeeping stays).
    assert not [path for path in (tmp_path / "root").iterdir() if not path.name.startswith(".")]
    assert replay_run(tmp_path / "refs", suite()).ok


@needs_sandbox
def test_a_stale_sandbox_action_fails_its_trap(tmp_path):
    backend = sandbox_backend(tmp_path / "root")
    ids = ["wp_trap_sandbox_lock_01"]
    run = run_react_baseline(
        suite(), manifest("stale", tmp_path / "run", task_ids=ids, backend=backend), run_dir=tmp_path / "run", backend=backend,
        client_factory=factory_of(lambda task: ShellClient("sed 's/false/true/' /workspace/config/app.json > /workspace/out/app.json")),
    )
    result = run.results[0]
    assert result.outcome == "failure"
    assert "stale action: out/app.json was written" in result.problems
    assert replay_run(tmp_path / "run", suite()).ok


def test_summaries_keep_raw_counts_and_zero_denominators():
    from waypoint.eval.report import summarize
    from waypoint.types import UnitResult

    def unit(index, outcome, success, steps=None):
        return UnitResult(run_id="r", unit_id=f"u_{index:024x}", task_id="wp_lin_status_01", shape="linear", environment="store",
                          variant="clean", mode="react", repeat=0, attempt=1, outcome=outcome, task_success=success,
                          reason_code=None, status=None, steps=steps, model_calls=steps, prompt_tokens=steps,
                          completion_tokens=steps, wall_s=None, duplicate_effects=0 if steps else None)

    only_infra = summarize([unit(1, "did_not_fit", None), unit(2, "unsupported", None)])["all"]
    assert only_infra["denominator"] == 0 and only_infra["rate"] is None and only_infra["wilson_95"] is None
    assert only_infra["infrastructure_only"] == {"did_not_fit": 1, "unsupported": 1}
    mixed = summarize([unit(1, "success", True, 2), unit(2, "failure", False, 4), unit(3, "budget_exhausted", False, 8),
                       unit(4, "infrastructure_retries_exhausted", None)])["all"]
    assert (mixed["successes"], mixed["denominator"], mixed["units"]) == (1, 3, 4)
    assert mixed["steps"] == 14 and mixed["rate"] == pytest.approx(1 / 3)
    low, high = mixed["wilson_95"]
    assert 0 < low < 1 / 3 < high < 1
