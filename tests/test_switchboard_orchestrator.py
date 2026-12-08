import shutil

import pytest

from tidemark.scheduler import SchedulerPlan

from switchboard.eval.kernel_gate import semantic_without_markers
from switchboard.eval.orchestrator_gate import ScriptedBackend, cpu_runner, reviewed_jobs, run_orchestrator
from switchboard.journal import iter_team_journal, line_bytes
from switchboard.manifest import load_team_manifest
from switchboard.orchestrator import orchestrator_registry
from switchboard.replay import replay_team, run_team
from switchboard.runtime import SwitchboardRuntime


def test_serial_orchestration_replays_and_repairs_only_torn_records(tmp_path):
    jobs = reviewed_jobs(2)
    root = tmp_path / "source"
    script = ScriptedBackend()
    with SwitchboardRuntime(SchedulerPlan(1, episode_workers=1)) as runtime:
        summary = run_orchestrator(cpu_runner(root, runtime, script, 2), run_id="sb3-serial", jobs=jobs)
        assert summary["correct"] and summary["replay"]["effects"] == {"writes": 0, "network": 0, "processes": 0}
        assert summary["occupancy"]["peak_simultaneous_worker_generations"] == 1
        assert summary["runtime"]["calls_by_role"] == {"lead": 1, "verifier": 1, "worker": 4}
        events = list(iter_team_journal(root / "team.jsonl"))
        manifest = load_team_manifest(root / "team.json")
        registry = orchestrator_registry()
        digest = semantic_without_markers(root / "team.jsonl")
        for kind in ("artifact_written", "artifact_granted", "verification_finished", "merge_finished"):
            cut = next(event["seq"] + 1 for event in events if event["event"] == kind)
            restored = tmp_path / kind
            shutil.copytree(root, restored)
            journal = restored / "team.jsonl"
            journal.write_bytes(b"".join(line_bytes(record) + b"\n" for record in events[:cut]) + b'{"torn":')
            unused = ScriptedBackend()
            run_team(restored, manifest, registry, worker_runner=cpu_runner(restored, runtime, unused, 2))
            assert unused.calls == 0 and semantic_without_markers(journal) == digest
            assert replay_team(restored, registry).ok


def test_missing_required_blob_is_reported_during_read_only_replay(tmp_path):
    jobs = reviewed_jobs(1, judge=False)
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        summary = run_orchestrator(cpu_runner(tmp_path, runtime, ScriptedBackend(), 1),
                                   run_id="sb3-missing", jobs=jobs)
    assert summary["correct"]
    manifest = load_team_manifest(tmp_path / "team.json")
    artifact = next(row for row in summary["artifacts"] if row["event"] == "artifact_written")
    digest = artifact["artifact_sha256"]
    (tmp_path / "team_artifacts" / manifest.team_id / digest[:2] / digest).unlink()
    replay = replay_team(tmp_path, orchestrator_registry())
    assert not replay.ok and "artifact_missing" in replay.first_difference["field"]
    assert not any(replay.effects.values())


@pytest.mark.parametrize("answer", ['{"verdict":"fail"}', '{"verdict":"maybe"}'])
def test_rejected_worker_result_never_reaches_lead_mailbox(tmp_path, answer):
    class RejectingBackend(ScriptedBackend):
        judge_calls = 0

        def complete(self, prompt, **options):
            response = super().complete(prompt, **options)
            if "JSON verdict" in prompt:
                self.judge_calls += 1
                if self.judge_calls == 1:
                    response["content"] = answer
            return response

    backend = RejectingBackend()
    with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
        report = run_orchestrator(cpu_runner(tmp_path, runtime, backend, 1),
                                  run_id="sb3-rejected", jobs=reviewed_jobs(1))
    assert backend.judge_calls == 1
    assert report["outcome"] == "failure" and report["replay_ok"]
    assert report["reports"][0]["verdict"] == "rejected" and report["merge"]["merged"] == []
    events = list(iter_team_journal(tmp_path / "team.jsonl"))
    assert not any(r["event"] == "message_enqueued" and r["kind"] == "result" and r["recipient"] == "lead"
                   for r in events)


def test_missing_sandbox_and_oversized_brief_are_classified_before_worker_dispatch(tmp_path):
    from bulkhead.policy import TaskPolicy
    from steadyhand.tools import build_registry
    from switchboard.workers import WorkerRunner

    for name in ("unsupported", "did_not_fit"):
        with SwitchboardRuntime(SchedulerPlan(1)) as runtime:
            root = tmp_path / name
            script = ScriptedBackend()
            template = cpu_runner(root, runtime, script, 1)
            if name == "unsupported":
                runner = WorkerRunner(root, runtime, template.budget, template.client, template.tokenizer,
                                      build_registry(exec_tools=True), TaskPolicy(("run_shell",)))
                changes = {"tools": ["run_shell"]}
            else:
                runner = template
                changes = {"required_context_tokens": runner.client.slot_context + 1}
            jobs = reviewed_jobs(1, judge=False)
            jobs[0]["brief"].update(changes)
            report = run_orchestrator(runner, run_id=f"sb3-{name}", jobs=jobs, model_plan=False)
            assert report["outcome"] == name and report["replay_ok"]
            assert script.calls == 0 and report["workers"] == []
