"""Adapters: each of six modes reaches its existing Waypoint runner with the intended identity, no tool handler runs in
Toolsmith, unsupported sandbox cells stay listed, and Plumbline-off legacy behavior is unchanged."""

from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
import threading

import pytest

from plumbline.adapters import (
    AdapterError,
    AgentRunner,
    AgentRunRecord,
    EnvironmentAdapter,
    ModelBroker,
    OwnSuiteAdapter,
    SandboxEnvironment,
    StoreEnvironment,
    environment_for,
)
from plumbline.types import Condition, EpisodeKey
from waypoint.eval.react import build_run_manifest, run_react_baseline, scripted_client_factory
from waypoint.modes import SANDBOX_REASON
from waypoint.replay import replay_run

from plumbline_support import ROOT, core_suite, mode_brokers, six_mode_adapter

SIX_MODES = ("react", "plan_solve", "rewoo", "dag", "adapt", "waypoint")


@pytest.fixture(scope="module")
def six_modes(tmp_path_factory):
    root = tmp_path_factory.mktemp("six-modes")
    suite, manifests, adapter, experiment = six_mode_adapter(root)
    brokers = mode_brokers()
    task = suite.by_id()["wp_lin_status_01"]
    records = {}
    for mode in SIX_MODES:
        key = experiment.episode_key(task.task_id, mode, "clean", 0)
        records[mode] = adapter.run(key, environment_for(suite, task), brokers[mode])
    return root, suite, manifests, adapter, experiment, records


def test_each_of_six_modes_reaches_its_existing_runner_with_the_intended_identity(six_modes):
    root, suite, manifests, adapter, experiment, records = six_modes
    for mode, record in records.items():
        manifest = manifests[mode]
        assert record.mode == mode and record.task_id == "wp_lin_status_01" and record.trial == 0
        assert record.runner == ("waypoint.eval.react.run_react_baseline" if mode == "react"
                                 else "waypoint.modes.run_plan_mode")
        assert record.waypoint_manifest_sha256 == manifest.sha256
        assert record.configuration_sha256 == manifest.configuration_sha256
        assert record.unit_id == adapter.unit_for(experiment.episode_key("wp_lin_status_01", mode, "clean", 0)).unit_id
        assert record.outcome == "success" and record.eligible is True and record.declared_reason is None
        assert (root / mode / "manifest.json").is_file() and (root / mode / "units.jsonl").is_file()
        assert record.episode_id == experiment.episode_key("wp_lin_status_01", mode, "clean", 0).episode_id
    assert len({record.configuration_sha256 for record in records.values()}) == 6  # intended differences only
    assert len({record.episode_id for record in records.values()}) == 6


def test_every_mode_is_graded_by_the_state_oracle_from_its_records(six_modes):
    _, suite, _, adapter, _, records = six_modes
    for mode, record in records.items():
        result = adapter.grade(record)
        assert result is not None and result.passed is True, (mode, result)
        assert result.episode_id == record.episode_id
        capture = adapter.capture(record)
        assert capture.before.kind == "store" and capture.after.kind == "store"
        assert capture.view.ending == "done" and any(item.tool == "get_order" for item in capture.view.observations)
        assert capture.unit.result_sha256 == record.unit_result().result_sha256


def test_the_existing_replay_still_verifies_every_mode_run(six_modes):
    root, suite, *_ = six_modes
    for mode in SIX_MODES:
        assert replay_run(root / mode, suite.source).ok, mode


def test_unsupported_sandbox_cells_remain_listed_with_waypoints_reason(tmp_path):
    suite, manifests, adapter, experiment = six_mode_adapter(tmp_path, task_ids=("wp_lin_status_01",
                                                                                 "wp_lin_sandbox_count_01"))
    task = suite.by_id()["wp_lin_sandbox_count_01"]
    brokers = mode_brokers()
    plan = adapter.run(experiment.episode_key(task.task_id, "plan_solve", "clean", 0), environment_for(suite, task),
                       brokers["plan_solve"])
    assert plan.outcome == "unsupported" and plan.reason_code == SANDBOX_REASON
    assert plan.eligible is False and plan.declared_reason == SANDBOX_REASON and adapter.grade(plan) is None
    react = adapter.run(experiment.episode_key(task.task_id, "react", "clean", 0), environment_for(suite, task),
                        brokers["react"])
    assert react.outcome == "unsupported" and react.reason_code == "no_proven_sandbox_backend"
    assert react.eligible is True and adapter.grade(react) is None  # runtime-unsupported, never host-run
    units = [json.loads(line) for line in (tmp_path / "plan_solve" / "units.jsonl").read_text().splitlines()]
    assert [unit["outcome"] for unit in units] == ["unsupported"]


def test_episodes_that_do_not_map_to_one_declared_unit_are_refused(six_modes, tmp_path):
    _, suite, manifests, adapter, experiment, _ = six_modes
    task = suite.by_id()["wp_lin_status_01"]
    key = experiment.episode_key(task.task_id, "react", "clean", 0)
    fault = Condition("fault", "transient_timeout", {"rate": 0.1})
    bad_condition = EpisodeKey(key.suite_sha256, key.task_id, key.mode, fault.condition_id, fault.condition_hash,
                               0, 0, key.model_sha256, key.experiment_config_sha256)
    with pytest.raises(AdapterError, match="only the clean condition"):
        adapter.unit_for(bad_condition)
    with pytest.raises(AdapterError, match="repeats"):
        adapter.unit_for(EpisodeKey(**{**key.__dict__, "trial": 1}))
    with pytest.raises(AdapterError, match="different Plumbline suite"):
        adapter.unit_for(EpisodeKey(**{**key.__dict__, "suite_sha256": "0" * 64}))
    with pytest.raises(AdapterError, match="not selected"):
        adapter.unit_for(EpisodeKey(**{**key.__dict__, "task_id": "wp_lin_refund_01"}))
    only_react = OwnSuiteAdapter(suite, manifests={"react": manifests["react"]}, run_root=tmp_path)
    with pytest.raises(AdapterError, match="no Waypoint run manifest"):
        only_react.unit_for(EpisodeKey(**{**key.__dict__, "mode": "dag"}))
    with pytest.raises(AdapterError, match="runs mode"):
        OwnSuiteAdapter(suite, manifests={"dag": manifests["react"]}, run_root=tmp_path)
    with pytest.raises(AdapterError, match="client factory"):
        only_react.run(key, environment_for(suite, task), ModelBroker())


def test_trials_map_to_waypoint_repeats(tmp_path):
    suite, manifests, adapter, experiment = six_mode_adapter(tmp_path, repeats=2)
    task = suite.by_id()["wp_lin_status_01"]
    first, second = (adapter.run(experiment.episode_key(task.task_id, "react", "clean", trial),
                                 environment_for(suite, task), mode_brokers()["react"]) for trial in (0, 1))
    assert (first.trial, second.trial) == (0, 1) and first.unit_id != second.unit_id
    assert first.unit["repeat"] == 0 and second.unit["repeat"] == 1


def test_the_adapter_adds_nothing_to_a_direct_waypoint_run(six_modes, tmp_path):
    root, suite, manifests, *_ = six_modes
    direct = run_react_baseline(suite.source, manifests["react"], run_dir=tmp_path / "react",
                                client_factory=scripted_client_factory())
    through = [json.loads(line) for line in (root / "react" / "units.jsonl").read_text().splitlines()]
    assert len(through) == 1  # only= ran exactly the episode's unit; the manifest also declares fault variants
    same = [result for result in direct.results if result.unit_id == through[0]["unit_id"]]
    assert len(direct.results) == 3 and len(same) == 1 and same[0].variant == "clean"
    fields = ("outcome", "status", "steps", "model_calls", "prompt_tokens", "completion_tokens", "episode_id",
              "problems", "configuration_sha256")  # journal hashes differ only by recorded timestamps
    assert {name: same[0].as_dict()[name] for name in fields} == {name: through[0][name] for name in fields}


def test_no_tool_handler_runs_in_toolsmith(six_modes, monkeypatch):
    import steadyhand.executor

    frames = []
    original = steadyhand.executor.SequentialExecutor.run

    def spy(self, *args, **kwargs):
        frames.append([frame.filename for frame in inspect.stack()])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(steadyhand.executor.SequentialExecutor, "run", spy)
    _, suite, *_ = six_modes
    task = suite.by_id()["wp_lin_refund_01"]
    environment = StoreEnvironment(suite.factory())
    environment.reset(task, 0)
    environment.step(suite.source_task(task.task_id).reference_steps[0][0])
    assert frames and not any("/toolsmith/" in name for stack in frames for name in stack)
    for path in (ROOT / "src" / "toolsmith").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        modules |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert not {name for name in modules if name.split(".")[0] in ("steadyhand", "plumbline", "waypoint")}, path


def test_the_protocols_describe_both_seams():
    suite = core_suite()
    assert isinstance(StoreEnvironment(suite.factory()), EnvironmentAdapter)
    assert isinstance(SandboxEnvironment(suite), EnvironmentAdapter)
    assert isinstance(OwnSuiteAdapter(suite, manifests={}, run_root="/tmp/unused"), AgentRunner)
    record = AgentRunRecord("pl_" + "0" * 24, "wp_lin_status_01", "react", 0, "r", "react", "run", "a" * 64, "b" * 64,
                            "u_" + "0" * 24, {"outcome": "success"}, True)
    assert AgentRunRecord.from_dict(json.loads(json.dumps(record.as_dict()))) == record


def test_plumbline_off_leaves_legacy_registries_episodes_and_imports_unchanged(tmp_path):
    from steadyhand.journal import JOURNAL_VERSION
    from steadyhand.replay import replay_episode
    from steadyhand.tools import build_registry
    from waypoint.types import UnitKey

    golden = sorted((ROOT / "tests" / "fixtures" / "steadyhand_episodes").glob("ep_*.jsonl"))
    assert JOURNAL_VERSION == 1 and len(golden) == 3
    for path in golden:
        recorded = json.loads(path.with_name(path.stem + ".manifest.json").read_text())
        assert recorded["schema_sha256"] == build_registry().schemas_sha256()
        replay_episode(path)
    key = UnitKey("a" * 64, "wp_lin_status_01", "clean", "react", 0, "b" * 64, "c" * 64)
    assert key.unit_id == "u_" + __import__("toolsmith.evaluation.models", fromlist=["canonical_hash"]).canonical_hash(
        {"suite_sha256": "a" * 64, "task_id": "wp_lin_status_01", "variant": "clean", "mode": "react", "repeat": 0,
         "model_identity": "b" * 64, "run_configuration_sha256": "c" * 64})[:24]
    # No legacy package imports Plumbline, and importing Plumbline starts nothing.
    for package in ("toolsmith", "steadyhand", "bulkhead", "tidemark", "waypoint"):
        for path in (ROOT / "src" / package).rglob("*.py"):
            assert "plumbline" not in path.read_text(encoding="utf-8"), path
    script = ("import threading, plumbline, plumbline.types; "
              "assert threading.active_count() == 1; print('ok')")
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=tmp_path, check=False)
    assert completed.stdout.strip() == "ok", completed.stderr
    manifest = build_run_manifest("legacy", core_suite().source, task_ids=["wp_lin_status_01"], model={"profile": "x"},
                                  generation={}, serving={}, scheduler={}, evidence="cpu_scripted_control_plane",
                                  local_artifact_root=str(tmp_path))
    identity = {key: value for key, value in manifest.as_dict().items() if key != "local_artifact_root"}
    assert "plumbline" not in json.dumps(identity)
    assert threading.active_count() >= 1
