"""Runner integration: six modes through their existing runners, fresh state, every crash boundary, a real kill of a
parallel run, bounded infrastructure retries, distinct semantic failures, harness errors, did_not_fit, runtime-leased
execution with asynchronous verified checkpoints, and golden queue event records."""

from __future__ import annotations

import json
import os
import signal
import sqlite3
import subprocess
import sys
import textwrap
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from plumbline.adapters import ModelBroker
from plumbline.eval.runner import (
    _counting_react,
    _crash_at,
    _flaky_react,
    gate_experiment,
    gate_manifests,
    gate_run,
    runner_fixture,
    scripted_broker_factory,
)
from plumbline.grid import RunConfig, TrialSpec
from plumbline.replay import replay_queue
from plumbline.runner import (
    CRASH_POINTS,
    EXHAUSTED,
    Checkpointer,
    EpisodeRunner,
    HarnessError,
    RunnerInterrupted,
    SimulatedCrash,
    prepare_run,
)
from plumbline.runtime import PlumblineRuntime
from steadyhand.types import ModelTurn, TurnKind
from tidemark.scheduler import SchedulerPlan
from waypoint.runtime import CapacityGate

from plumbline_support import ROOT, core_suite

GOLDEN = ROOT / "tests" / "fixtures" / "plumbline" / "runner" / "golden_events.json"


def setup(root, *, tasks=("wp_lin_status_01",), modes=("react",), trials=1, block_size=1, run_id="pl2-runner"):
    config = RunConfig(run_id, tuple(tasks), TrialSpec(trials), block_size=block_size, modes=tuple(modes))
    suite = core_suite()
    return suite, config, gate_experiment(config, suite), gate_manifests(suite, root, config)


def scripted(calls=None, **options):
    react = _counting_react(calls if calls is not None else Counter())
    return scripted_broker_factory(ROOT, react_factory=react, **options)


def test_six_modes_run_through_their_existing_runners_in_parallel(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, modes=("react", "plan_solve", "rewoo", "dag", "adapt",
                                                                  "waypoint"), trials=2, block_size=3)
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted(), workers=3)
    assert run["report"].finished and len(run["committed"]) == 12
    assert {row["status"] for row in run["committed"]} == {"passed"}
    for row in run["committed"]:
        record = json.loads((tmp_path / "exp" / "records" / f"{row['episode_id']}.json").read_text())
        assert record["agent"]["runner"] == ("waypoint.eval.react.run_react_baseline" if row["mode"] == "react"
                                             else "waypoint.modes.run_plan_mode")
        assert record["agent"]["run_dir"] == f"episodes/{row['episode_id']}/a01/{row['mode']}"
        assert record["agent"]["unit"]["repeat"] == row["trial"]
    replay = replay_queue(tmp_path / "exp", suite)
    assert replay.ok and replay.replayed == 12


def test_fresh_snapshots_never_leak_between_trials(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, tasks=("wp_lin_refund_01",), trials=3)
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted())
    assert [row["status"] for row in run["committed"]] == ["passed"] * 3  # a refund in trial 0 never pre-applies trial 1
    ready = [event["payload"] for event in run["events"] if event["event"] == "environment_ready"]
    assert len({item["initial_state_sha256"] for item in ready}) == 1 and {item["effects"] for item in ready} == {"in_memory"}
    dirs = {row["episode_id"]: tmp_path / "exp" / "episodes" / row["episode_id"] / "a01" for row in run["committed"]}
    assert len(dirs) == 3 and all(path.is_dir() for path in dirs.values())


@pytest.mark.parametrize("expected", runner_fixture(ROOT, "crash_points.json")["points"], ids=lambda item: item["point"])
def test_every_crash_boundary_resumes_with_exactly_one_committed_result(tmp_path, expected):
    point = expected["point"]
    suite, config, experiment, manifests = setup(tmp_path, run_id=f"pl2-crash-{point.replace('_', '-')}")
    calls: Counter = Counter()
    broker = scripted(calls)
    with pytest.raises(SimulatedCrash):
        gate_run(tmp_path, suite, config, experiment, manifests, broker, crash=_crash_at(point))
    before = sum(calls.values())
    run = gate_run(tmp_path, suite, config, experiment, manifests, broker)
    assert [item["state"] for item in run["attempts"]] == expected["attempt_states"]
    assert sum(calls.values()) - before == expected["calls_after_resume"]
    assert len(run["report"].republished) == expected["republished"]
    assert len(run["committed"]) == 1 and run["committed"][0]["status"] == "passed"
    if expected["attempt_states"][0] == "abandoned":
        recovered = run["report"].recovered[0]
        assert recovered["resolution"] == "repeat_under_new_attempt" and recovered["effects"] == "in_memory"
        assert recovered["proof"]["runner_lock"] == "held_exclusively_by_this_runner"
    assert replay_queue(tmp_path / "exp", suite).ok
    assert [point["point"] for point in runner_fixture(ROOT, "crash_points.json")["points"]] == list(CRASH_POINTS)


def test_a_resume_of_a_finished_run_makes_no_call(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, trials=2)
    calls: Counter = Counter()
    gate_run(tmp_path, suite, config, experiment, manifests, scripted(calls))
    first = sum(calls.values())
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted(calls))
    assert sum(calls.values()) == first and run["report"].claims == 0 and len(run["committed"]) == 2


def test_infrastructure_retries_are_bounded_under_new_attempt_ids(tmp_path):
    faults = list(runner_fixture(ROOT, "fake_servers.json")["faults"].values())
    suite, config, experiment, manifests = setup(tmp_path, tasks=[item["task_id"] for item in faults])
    calls: Counter = Counter()
    flaky = _flaky_react(calls, raise_first={item["task_id"]: item["raise_first"] for item in faults},
                         fail_turns={item["task_id"]: item["fail_turns"] for item in faults}, secret="unused")
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted_broker_factory(ROOT, react_factory=flaky),
                   max_attempts=3, abort_limit=10)
    assert {row["task_id"]: row["status"] for row in run["committed"]} == {item["task_id"]: item["expected"]
                                                                           for item in faults}
    by_episode = {}
    for item in run["attempts"]:
        by_episode.setdefault(item["episode_id"], []).append((item["attempt_id"][-3:], item["state"], item["outcome"]))
    assert sorted(by_episode.values()) == sorted([
        [("a01", "failed", "infrastructure"), ("a02", "failed", "infrastructure"), ("a03", "committed", "success")],
        [("a01", "failed", "infrastructure"), ("a02", "failed", "infrastructure"),
         ("a03", "committed", "infrastructure_retries_exhausted")],
    ])
    exhausted = next(row for row in run["committed"] if row["status"] == EXHAUSTED)
    assert exhausted["reason_code"] == "backend_connection_error" and exhausted["evidence"]["oracle_passed"] is None
    assert replay_queue(tmp_path / "exp", suite).ok


def test_the_circuit_breaker_stops_claiming_and_keeps_committed_work(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, tasks=("wp_lin_status_01", "wp_lin_refund_01",
                                                                  "wp_lin_note_ticket_01"))
    calls: Counter = Counter()
    down = _flaky_react(calls, raise_first={}, fail_turns={task: 99 for task in config.task_ids}, secret="unused")
    with pytest.raises(RunnerInterrupted, match="in a row ended on infrastructure"):
        gate_run(tmp_path, suite, config, experiment, manifests, scripted_broker_factory(ROOT, react_factory=down),
                 max_attempts=3, abort_limit=4)
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted())
    statuses = Counter(row["status"] for row in run["committed"])
    assert sum(statuses.values()) == 3 and statuses["passed"] >= 1  # the server came back; nothing was lost


class GiveUpClient:
    """A model that ends the episode at once without acting: a semantic failure, never infrastructure."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def complete(self, messages, tools, **options):
        return ModelTurn(TurnKind.TEXT, {"role": "assistant", "content": "Done."}, (), "Done.", None, 10, 2, None)


def test_semantic_failures_stay_distinct_from_infrastructure_and_are_not_retried(tmp_path):
    from waypoint.eval.react import scripted_client_factory

    inner = scripted_client_factory()

    def factory(task, variant, owner):
        return GiveUpClient(inner(task, variant, owner))

    factory.pass_slot = False
    suite, config, experiment, manifests = setup(tmp_path, tasks=("wp_lin_refund_01",))
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted_broker_factory(ROOT, react_factory=factory))
    assert [row["status"] for row in run["committed"]] == ["failed"] and len(run["attempts"]) == 1
    assert run["committed"][0]["evidence"]["oracle_passed"] is False


def test_harness_errors_stop_the_runner_and_the_episode_reruns_after_the_fix(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path)
    with pytest.raises(HarnessError, match="client factory"):
        gate_run(tmp_path, suite, config, experiment, manifests, lambda spec: ModelBroker())
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted())
    assert [item["state"] for item in run["attempts"]] == ["failed", "committed"]
    assert run["attempts"][0]["outcome"] == "harness_error" and run["committed"][0]["status"] == "passed"


def test_did_not_fit_commits_without_a_model_call(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, trials=2)
    calls: Counter = Counter()
    gate = CapacityGate(False, "did_not_fit", {"required_per_slot_context": 16384, "vram_free_mib": 0})
    react = _counting_react(calls)
    run = gate_run(tmp_path, suite, config, experiment, manifests,
                   lambda spec: ModelBroker(react_client_factory=react, capacity=gate))
    assert [row["status"] for row in run["committed"]] == ["did_not_fit", "did_not_fit"] and not calls
    assert replay_queue(tmp_path / "exp", suite).ok


def test_only_restricts_claims_and_the_rest_stays_pending(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, trials=3)
    opened = prepare_run(tmp_path / "exp", config, experiment, suite)
    chosen = opened.grid.order[1]
    with EpisodeRunner(opened, suite, mode_manifests=manifests, broker_for=scripted()) as runner:
        report = runner.run(only={chosen})
        with pytest.raises(KeyError):
            runner.run(only={"pl_" + "0" * 24})
    assert [item["episode_id"] for item in report.committed] == [chosen] and not report.finished
    with sqlite3.connect(tmp_path / "exp" / "queue" / "queue.sqlite") as conn:
        assert dict(conn.execute("SELECT state, count(*) FROM episodes GROUP BY state").fetchall()) == {
            "committed": 1, "pending": 2}


def thread_runtime(slots=2, workers=3, **options):
    plan = SchedulerPlan(agent_slots=slots, cpu_workers=1, io_threads=2, episode_workers=workers, prefetch_depth=2)
    return PlumblineRuntime(plan, cpu_executor=lambda: ThreadPoolExecutor(2), **options)


def test_runtime_backed_runs_lease_every_call_and_mirror_off_the_critical_path(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, tasks=("wp_lin_status_01", "wp_lin_refund_01"),
                                                 modes=("react", "dag"), trials=2, block_size=3)
    runtime = thread_runtime(sampler_path=tmp_path / "samples.jsonl", sampler_interval=0.05)
    with runtime:
        runtime.set_phase("scored")
        opened = prepare_run(tmp_path / "exp", config, experiment, suite)
        checkpointer = Checkpointer(opened.root, opened.queue, drive_dir=tmp_path / "drive", submit=runtime.submit_io)
        with EpisodeRunner(opened, suite, mode_manifests=manifests, broker_for=scripted(runtime=runtime),
                           runtime=runtime, checkpointer=checkpointer) as runner:
            report = runner.run()
            drained = checkpointer.drain()
        stats = runtime.stats()
    assert report.finished and len(report.committed) == 8 and drained["durable"] and drained["lag_s"] == 0.0
    assert stats["admission"]["calls_by_purpose"].get("agent", 0) > 0  # react calls are leased agent calls
    assert stats["slots"]["leases"] == sum(stats["admission"]["calls_by_purpose"].values())
    assert stats["max_slot_busy"] <= 2 and stats["prefetch"]["prepared"] + stats["prefetch"]["misses"] >= 1
    samples = [json.loads(line) for line in (tmp_path / "samples.jsonl").read_text().splitlines()]
    assert any("queue_ready" in sample and "queue_running" in sample and "claims_active" in sample for sample in samples)
    assert replay_queue(tmp_path / "exp", suite).ok
    drive_manifest = json.loads((tmp_path / "drive" / "checkpoints" / "checkpoint.json").read_text())
    assert drive_manifest["committed"] == 8 and (tmp_path / "drive" / drive_manifest["queue_backup"]["relative_path"]).is_file()


def test_external_effects_after_a_kill_are_unknown_effects_never_repeated(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path)
    calls: Counter = Counter()
    external = lambda task: "external"  # noqa: E731
    with pytest.raises(SimulatedCrash):
        gate_run(tmp_path, suite, config, experiment, manifests, scripted(calls), effects=external,
                 crash=_crash_at("after_agent"))
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted(calls), effects=external)
    assert sum(calls.values()) == 1 and len(run["attempts"]) == 1
    assert run["committed"][0]["status"] == "unknown_effects" and run["report"].recovered[0]["resolution"] == "unknown_effects"
    record = json.loads((tmp_path / "exp" / "records" / f"{run['committed'][0]['episode_id']}.json").read_text())
    assert record["oracle"] is None and record["status"] == "unknown_effects" and record["links"]  # partial run kept
    assert replay_queue(tmp_path / "exp", suite).ok


def test_an_exception_with_external_effects_is_committed_unknown_effects(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path)
    flaky = _flaky_react(Counter(), raise_first={"wp_lin_status_01": 5}, fail_turns={}, secret="unused")
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted_broker_factory(ROOT, react_factory=flaky),
                   effects=lambda task: "external")
    assert [row["status"] for row in run["committed"]] == ["unknown_effects"] and len(run["attempts"]) == 1


KILL_SCRIPT = textwrap.dedent("""
    import sys, time
    from collections import Counter
    sys.path.insert(0, {tests!r})
    from pathlib import Path
    from plumbline.eval.runner import gate_experiment, gate_manifests, scripted_broker_factory
    from plumbline.grid import RunConfig, TrialSpec
    from plumbline.runner import EpisodeRunner, prepare_run
    from plumbline_support import core_suite
    from waypoint.eval.react import scripted_client_factory

    root = Path({root!r})
    inner = scripted_client_factory()

    class Slow:
        def __init__(self, client):
            self.client = client
        def __getattr__(self, name):
            return getattr(self.client, name)
        def complete(self, *args, **kwargs):
            time.sleep(0.15)
            return self.client.complete(*args, **kwargs)

    def factory(task, variant, owner):
        return Slow(inner(task, variant, owner))

    factory.pass_slot = False
    suite = core_suite()
    config = RunConfig("pl2-kill", {tasks!r}, TrialSpec(2), block_size=2, modes=("react",))
    opened = prepare_run(root / "exp", config, gate_experiment(config, suite), suite)
    with EpisodeRunner(opened, suite, mode_manifests=gate_manifests(suite, root, config), workers=2,
                       broker_for=scripted_broker_factory({project!r}, react_factory=factory)) as runner:
        print("running", flush=True)
        runner.run()
    print("finished", flush=True)
""")


def test_a_killed_parallel_run_resumes_without_duplicate_or_missing_commits(tmp_path):
    tasks = ("wp_lin_status_01", "wp_lin_refund_01", "wp_lin_note_ticket_01", "wp_lin_check_refund_01")
    script = tmp_path / "kill_run.py"
    script.write_text(KILL_SCRIPT.format(tests=str(ROOT / "tests"), root=str(tmp_path), tasks=tasks, project=str(ROOT)))
    process = subprocess.Popen([sys.executable, str(script)], cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    queue_path = tmp_path / "exp" / "queue" / "queue.sqlite"
    deadline = time.monotonic() + 120
    committed_before = 0
    while time.monotonic() < deadline and process.poll() is None:
        if queue_path.exists():
            try:
                with sqlite3.connect(f"file:{queue_path}?mode=ro", uri=True, timeout=1) as conn:
                    committed_before = conn.execute("SELECT count(*) FROM episodes WHERE state = 'committed'").fetchone()[0]
            except sqlite3.Error:
                committed_before = 0
            if committed_before >= 2:
                break
        time.sleep(0.05)
    assert process.poll() is None, process.communicate()
    os.kill(process.pid, signal.SIGKILL)
    process.wait(timeout=30)
    with sqlite3.connect(queue_path) as conn:
        before = {row[0]: row[1] for row in conn.execute(
            "SELECT episode_id, committed_attempt FROM episodes WHERE state = 'committed'")}
        running = conn.execute("SELECT count(*) FROM attempts WHERE state = 'running'").fetchone()[0]
    assert len(before) >= 2 and running >= 1  # killed with committed work and attempts in flight
    suite, config, experiment, manifests = setup(tmp_path, tasks=tasks, trials=2, block_size=2, run_id="pl2-kill")
    calls: Counter = Counter()
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted(calls), workers=2)
    committed = {row["episode_id"]: row["committed_attempt"] for row in run["committed"]}
    assert len(committed) == len(tasks) * 2 == len(set(committed))  # none missing, none duplicated
    assert all(committed[episode] == attempt for episode, attempt in before.items())  # committed work reused exactly
    assert sum(calls.values()) == len(tasks) * 2 - len(before)  # only uncommitted episodes ran again
    assert len(run["report"].recovered) == running
    assert all(item["resolution"] == "repeat_under_new_attempt" for item in run["report"].recovered)
    assert replay_queue(tmp_path / "exp", suite).ok


def semantic_events(events):
    """Events without hashes, paths, or timings: what a golden record pins."""
    keep = ("episode_id", "attempt", "state", "outcome", "reason_code", "retry", "status", "kind", "effects", "passed",
            "oracle", "replayed", "run_id", "segment", "pending", "claimed", "committed", "episodes", "statuses",
            "version")
    return [[event["event"], {key: event["payload"][key] for key in keep if key in event["payload"]}] for event in events]


def test_golden_queue_events_for_a_crash_and_resume(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path, tasks=("wp_lin_status_01", "wp_lin_sandbox_count_01"),
                                                 modes=("react", "dag"), run_id="pl2-golden")
    with pytest.raises(SimulatedCrash):
        gate_run(tmp_path, suite, config, experiment, manifests, scripted(), crash=_crash_at("after_oracle"))
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted())
    events = semantic_events([event for event in run["events"] if event["event"] != "mirror_verified"])
    if os.environ.get("PLUMBLINE_REGENERATE_GOLDEN") == "1":
        GOLDEN.write_text(json.dumps({"version": 1, "description": "Semantic queue events (hashes, paths, and timings "
                                      "removed) for a two-task react/dag grid killed after the first oracle and resumed.",
                                      "events": events}, indent=1) + "\n", encoding="utf-8")
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert events == golden["events"]


def test_harness_errors_never_consume_the_infrastructure_budget(tmp_path):
    suite, config, experiment, manifests = setup(tmp_path)
    for _ in range(3):  # three configuration bugs in a row
        with pytest.raises(HarnessError):
            gate_run(tmp_path, suite, config, experiment, manifests, lambda spec: ModelBroker(), max_attempts=2)
    run = gate_run(tmp_path, suite, config, experiment, manifests, scripted(), max_attempts=2)
    assert [item["outcome"] for item in run["attempts"]] == ["harness_error"] * 3 + ["success"]
    assert run["committed"][0]["status"] == "passed"  # never relabeled infrastructure_retries_exhausted
