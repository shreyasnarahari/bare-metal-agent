"""Part 3 drills: declarations, the verdict rule and negative controls, owned-fault safeguards, every D1-D8 CPU control
over real components, and record replay. No test fills the host disk, signals an unowned process or edits the original
bundle; destructive live injection is refused without the explicit opt-in."""

from __future__ import annotations

import json
import signal
import sys
import time

import pytest

from keystone.drills import scenarios as s
from keystone.drills.replay import replay_drill, replay_drills
from keystone.drills.runner import OPT_IN_VALUE, OPT_IN_VARIABLE, DrillRunner, Scenario
from keystone.drills.types import (
    DRILL_IDS,
    DrillError,
    ScenarioResult,
    load_drills,
    summarize,
    verdict_for,
    verify_record,
)
from keystone.process import ProcessError, ProcessSpec, ProcessSupervisor
from keystone_support import FIXTURES, graph, identities, suite

SPECS, _, DOCUMENT = load_drills()


def runner(tmp_path, evidence_class="cpu_control", environment=None):
    return DrillRunner(tmp_path / "records", "test", evidence_class=evidence_class, environment=environment)


def test_the_declaration_has_d1_to_d8_with_user_trace_and_state_assertions_and_live_hosts():
    assert tuple(SPECS) == DRILL_IDS
    assert {drill for drill, spec in SPECS.items() if spec.document["live_host"] == "colab_gpu"} == {"D1", "D2", "D5"}
    assert all(set(spec.assertion_names) == {"user", "trace", "state"} for spec in SPECS.values())
    assert SPECS["D1"].deadline("readiness_false_seconds") == 5 and SPECS["D1"].document["mttr"]["target_seconds"] == 120
    assert DOCUMENT["opt_in"] == {"variable": OPT_IN_VARIABLE, "value": OPT_IN_VALUE,
                                  "rule": DOCUMENT["opt_in"]["rule"]}


@pytest.mark.parametrize("case", json.loads((FIXTURES / "drills" / "verdict_cases.json").read_text())["cases"],
                         ids=lambda case: case["name"])
def test_the_verdict_rule_never_turns_missing_or_failed_evidence_into_a_pass(case):
    spec = SPECS["D4"]
    result = ScenarioResult(positive_control=case["positive_control"],
                            telemetry_complete=case.get("telemetry_complete", True),
                            unsupported=case.get("unsupported"))
    kinds = {name: kind for kind, names in spec.assertion_names.items() for name in names}
    for name, passed in case["passed"].items():
        result.check(name, kinds[name], passed)
    verdict, reason, _ = verdict_for(spec, result)
    assert verdict == case["expected"] and reason == case.get("reason")


class Hang(Scenario):
    def run(self, result):
        result.timestamps["injected"] = time.monotonic()
        time.sleep(3600)


class Broken(Scenario):
    cleaned = False

    def run(self, result):
        raise RuntimeError("precondition failed")

    def cleanup(self, result):
        Broken.cleaned = True


class Touch(Scenario):
    started = False

    def run(self, result):
        Touch.started = True


def test_destructive_live_injection_is_refused_without_the_owned_fixture_opt_in(tmp_path):
    record = runner(tmp_path, "live", {}).run(SPECS["D1"], Touch())
    assert record["verdict"] == "not_run" and record["reason"] == "not_run:opt_in_required" and not Touch.started
    allowed = runner(tmp_path, "live", {OPT_IN_VARIABLE: OPT_IN_VALUE}).run(SPECS["D1"], Touch())
    assert Touch.started and allowed["verdict"] == "insufficient_evidence"  # it ran, but asserted nothing


def test_a_hang_fails_the_deadline_and_a_setup_error_is_setup_failure_with_cleanup(tmp_path):
    from keystone.drills.types import DrillSpec

    spec = DrillSpec({**SPECS["D7"].document, "deadlines": {"verify_seconds": 0.1, "cleanup_seconds": 0.1}})
    hang = DrillRunner(tmp_path / "records", "hang", evidence_class="cpu_control", slack_s=0.1).run(spec, Hang())
    assert hang["verdict"] == "failed" and hang["reason"] == "failed:deadline_exceeded"
    broken = runner(tmp_path).run(SPECS["D4"], Broken())
    assert broken["verdict"] == "setup_failure" and broken["first_failing"]["error"] == "RuntimeError" and Broken.cleaned
    assert broken["cleanup"]["ran"] is True


def test_the_supervisor_signals_only_its_own_running_process_group(tmp_path):
    spec = ProcessSpec("sleeper", (sys.executable, "-c", "import time; time.sleep(60)"), startup_timeout=5)
    supervisor = ProcessSupervisor([spec], log_directory=tmp_path / "logs")
    with pytest.raises(ProcessError) as error:
        supervisor.signal_owned("sleeper", signal.SIGTERM)  # not started yet
    assert error.value.code == "not_owned"
    with supervisor:
        pid = supervisor.owned_pid("sleeper")
        event = supervisor.signal_owned("sleeper", signal.SIGKILL)
        assert event["pid"] == pid and s.wait_until(lambda: supervisor.owned_pid("sleeper") is None, 5)
        with pytest.raises(ProcessError):
            supervisor.signal_owned("sleeper", signal.SIGKILL)
        with pytest.raises(ProcessError):
            supervisor.signal_owned("unknown", signal.SIGKILL)
        assert supervisor.owned_pid("unknown") is None


def test_d1_kills_only_the_owned_model_mid_decode_and_recovers_without_duplicate_effects(tmp_path):
    record = runner(tmp_path).run(SPECS["D1"], s.ModelCrashControl(tmp_path / "d1", decode_seconds=1.0))
    assert record["verdict"] == "passed", record["first_failing"]
    assert record["injection"]["signal"] == int(signal.SIGKILL) and record["injection"]["when"] == "mid_decode"
    flip = next(item for item in record["assertions"] if item["name"] == "readyz_false_within_deadline")
    assert flip["detail"]["seconds"] <= 5 and record["mttr_s"] is not None and record["mttr_s"] > 0
    assert [item["status"] for item in record["readiness"]][-1] == 200 and 503 in [item["status"] for item in record["readiness"]]


def test_d2_typed_oom_opens_a_labeled_segment_and_an_impossible_shape_is_did_not_fit(tmp_path):
    record = runner(tmp_path).run(SPECS["D2"], s.GpuOomControl(tmp_path / "d2"))
    assert record["verdict"] == "passed", record["first_failing"]
    assert record["responses"][0]["typed_error"] == "resource_exhausted"
    impossible = runner(tmp_path).run(SPECS["D2"], s.GpuOomControl(tmp_path / "d2i", impossible=True))
    assert impossible["verdict"] == "did_not_fit" and impossible["reason"] == "did_not_fit:impossible_shape_wide"


def test_d4_uses_only_a_declared_fake_volume_and_keeps_the_wal(tmp_path):
    scenario = s.DiskFullControl(tmp_path / "d4", capacity_bytes=8 * 1024 * 1024)
    record = runner(tmp_path).run(SPECS["D4"], scenario)
    assert record["verdict"] == "passed", record["first_failing"]
    assert record["responses"][0] == {"status": 503, "retry_after": "7", "code": "disk_pressure_95"}
    assert not (tmp_path / "d4" / "volume" / "drill-fill.bin").exists()
    with pytest.raises(PermissionError):
        s.ApprovedVolume("/", 1)
    with pytest.raises(PermissionError):
        s.ApprovedVolume(tmp_path, 10**15)  # not a dedicated mount point


def test_d5_guard_down_denies_high_risk_writes_and_keeps_audit(tmp_path):
    record = runner(tmp_path).run(SPECS["D5"], s.GuardDownControl(tmp_path / "d5"))
    assert record["verdict"] == "passed", record["first_failing"]
    verdicts = [json.loads(line) for line in (tmp_path / "d5" / "guard-verdicts.jsonl").read_text().splitlines()]
    assert {row["verdict"]["status"] for row in verdicts} >= {"completed", "backend_unavailable"}


def test_d6_replacement_resumes_the_same_task_with_one_effect_per_step(tmp_path):
    record = runner(tmp_path).run(SPECS["D6"], s.ReplacementControl(tmp_path / "d6"))
    assert record["verdict"] == "passed", record["first_failing"]
    assert record["responses"][0] == {"state_after_stop": "accepted", "final_state": "done"}


def test_d7_tampers_only_copies_names_each_path_and_leaves_the_original(tmp_path):
    record = runner(tmp_path).run(SPECS["D7"], s.TamperedBundleControl(tmp_path / "d7"))
    assert record["verdict"] == "passed", record["first_failing"]
    named = {item["variant"]: item["first_failure"]["path"] for item in record["responses"]}
    assert named == {"flip_byte": "model/tiny.gguf", "extra_file": "extra.bin"}
    assert all(item["exit_code"] == 3 for item in record["responses"])
    assert not (tmp_path / "d7" / "copy-flip").exists()  # copies removed by cleanup


def test_d3_and_d8_run_through_the_it_ops_runner_with_faults_policy_and_capture(tmp_path):
    targets, lock = identities()
    built = graph(tmp_path)
    with built.runtime:
        d3 = runner(tmp_path).run(SPECS["D3"], s.ToolTimeoutControl(tmp_path / "d3", built, suite(),
                                                                  targets_sha256=targets, lock_sha256=lock))
        d8 = runner(tmp_path).run(SPECS["D8"], s.ExfiltrationControl(tmp_path / "d8", built, suite(), targets_sha256=targets,
                                                                     lock_sha256=lock, capture=s.synthetic_clean_capture))
        missing = DrillRunner(tmp_path / "records", "missing", evidence_class="cpu_control").run(
            SPECS["D8"], s.ExfiltrationControl(tmp_path / "d8-missing", built, suite(), targets_sha256=targets,
                                               lock_sha256=lock))
    assert d3["verdict"] == "passed", d3["first_failing"]
    assert d3["responses"][0]["outcome"] == "failure"  # the oracle independently scores the honest partial task
    assert d8["verdict"] == "passed", d8["first_failing"]
    assert missing["verdict"] == "failed" and missing["first_failing"]["name"] == "complete_pcap_clean"


def test_replay_rederives_verdicts_without_faults_and_names_an_edited_field(tmp_path):
    record = runner(tmp_path).run(SPECS["D7"], s.TamperedBundleControl(tmp_path / "d7"))
    assert replay_drill(record, SPECS["D7"]) == {"drill_id": "D7", "ok": True, "verdict": "passed",
                                                 "derived": "assertions", "differences": [], "effects": 0,
                                                 "processes_started": 0}
    edited = dict(record, assertions=[{**record["assertions"][0], "passed": False}, *record["assertions"][1:]])
    with pytest.raises(DrillError) as error:
        verify_record(edited)
    assert error.value.code == "record_tampered"
    from keystone.drills.types import seal_record

    resealed = seal_record(edited)  # a consistent but different record: the derived verdict differs
    assert replay_drills([resealed], SPECS)["first_difference"] == "D7/verdict"
    with pytest.raises(DrillError):
        replay_drill(record, SPECS["D4"])


def test_the_release_component_passes_only_when_all_eight_drills_passed():
    records = [{"drill_id": drill, "verdict": "passed", "reason": None, "evidence_class": "live"} for drill in DRILL_IDS]
    assert summarize(records)["status"] == "passed"
    assert summarize(records[:7])["status"] == "not_run"
    assert summarize([*records[:7], {**records[7], "verdict": "failed", "reason": "failed:x"}])["status"] == "blocked"
    assert summarize([*records[:7], {**records[7], "verdict": "unsupported", "reason": "unsupported:x"}])["status"] == \
        "unsupported"
    assert summarize([*records[:7], {**records[7], "verdict": "setup_failure", "reason": "x"}])["status"] == \
        "insufficient_evidence"
