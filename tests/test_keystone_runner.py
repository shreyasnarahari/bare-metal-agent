"""Keystone part 1 runner: unit identity, sealed records and checkpoints, outcome taxonomy, bounded infrastructure
retries, crash/resume with at most one effect, exact unit reuse, and generic Plumbline rows."""

import json

import pytest

from keystone.eval.gate import OverrideFactory
from keystone.eval.records import RunLog, RunLogError, pair_unit_rows, plumbline_rows, summarize
from keystone.eval.controls import ReferenceStageModel, ScriptedFactory
from keystone.eval.runner import SimulatedCrash
from keystone.types import KeystoneUnitKey
from steadyhand.types import ModelTurn, TurnKind

from keystone_support import CrashAt, run, simulate_kill, unit_dirs

KEY = dict(suite_sha256="a" * 64, snapshot_sha256="b" * 64, task_id="ks_kb_vpn_token_01", variant="clean", mode="pipeline",
           trial=0, seed=1, model_sha256="c" * 64, config_sha256="d" * 64, evidence_class="cpu_control")


def test_unit_keys_are_deterministic_and_pairing_omits_only_arm_mode_model_configuration_and_evidence():
    key = KeystoneUnitKey(**KEY)
    assert key.unit_id == KeystoneUnitKey(**KEY).unit_id and key.unit_id.startswith("ksu_")
    other = KeystoneUnitKey(**{**KEY, "arm": "candidate", "model_sha256": "e" * 64, "config_sha256": "f" * 64})
    assert other.unit_id != key.unit_id and other.pair_key() == key.pair_key()
    assert KeystoneUnitKey(**{**KEY, "trial": 1}).pair_key() != key.pair_key()
    assert KeystoneUnitKey.from_dict(key.as_dict()) == key
    with pytest.raises(ValueError):
        KeystoneUnitKey(**{**KEY, "evidence_class": "live_scored"})


def test_records_are_sealed_and_a_tampered_or_reordered_log_is_refused(tmp_path):
    report = run(tmp_path, tmp_path / "run", ["ks_kb_vpn_token_01", "ks_kb_dns_01"])
    assert [record["outcome"] for record in report.records] == ["success", "success"]
    record = report.records[0]
    assert record["evidence_class"] == "cpu_control" and record["key"]["evidence_class"] == "cpu_control"
    assert "prompt" not in json.dumps(record).lower() or "messages" not in record
    checkpoint = json.loads((tmp_path / "run" / "checkpoint.json").read_text())
    assert checkpoint["completed"] == [item["unit_id"] for item in report.records] and checkpoint["durability"] == "local_only"
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    from keystone.manifest import manifest_sha256

    lines = (tmp_path / "run" / "units.jsonl").read_text().splitlines()
    tampered = json.loads(lines[0])
    tampered["outcome"] = "failure"
    (tmp_path / "run" / "units.jsonl").write_text(json.dumps(tampered) + "\n" + lines[1] + "\n")
    with pytest.raises(RunLogError) as error:
        RunLog(tmp_path / "run", run_id=manifest["run_id"], manifest_sha256=manifest_sha256(manifest))
    assert error.value.pointer == "line 0/record_sha256"
    (tmp_path / "run" / "units.jsonl").write_text(lines[0] + "\n" + lines[1] + "\n" + '{"torn": ')
    log = RunLog(tmp_path / "run", run_id=manifest["run_id"], manifest_sha256=manifest_sha256(manifest))
    assert len(log.records) == 2 and (tmp_path / "run" / "units.jsonl").read_text().endswith("}\n")
    (tmp_path / "run" / "units.jsonl").write_text(lines[1] + "\n" + lines[0] + "\n")
    with pytest.raises(RunLogError) as error:
        RunLog(tmp_path / "run", run_id=manifest["run_id"], manifest_sha256=manifest_sha256(manifest))
    assert error.value.code == "checkpoint_mismatch"


class FatalFactory(ScriptedFactory):
    """A model server that fails every request (an infrastructure ending, never a model failure)."""

    def __init__(self):
        super().__init__(ReferenceStageModel)
        self.identity = {**self.identity, "behavior": "server_down"}

    def __call__(self, task, stage, key):
        model = ReferenceStageModel(task, stage, key.seed)
        model.complete = lambda *args, **kwargs: ModelTurn.failure(TurnKind.FATAL_ERROR, "server_error", "503 from server")
        return model


def test_infrastructure_is_retried_boundedly_and_never_counted_as_a_model_failure(tmp_path):
    record = run(tmp_path, tmp_path / "infra", ["ks_kb_vpn_token_01"], factory=FatalFactory(), max_retries=1).records[0]
    assert (record["outcome"], record["reason"]) == ("infrastructure_retries_exhausted", "stage_aborted:server_error")
    assert [item["attempt"] for item in record["attempts"]] == [1, 2]
    row = plumbline_rows([record])[0]
    assert row["success"] is None and row["exclusion"].startswith("infrastructure_retries_exhausted")


def test_infrastructure_after_a_committed_effect_is_never_retried(tmp_path):
    class LateFailure(ScriptedFactory):
        def __init__(self):
            super().__init__(ReferenceStageModel)
            self.identity = {**self.identity, "behavior": "scribe_server_down"}

        def __call__(self, task, stage, key):
            model = ReferenceStageModel(task, stage, key.seed)
            if stage == "scribe":
                inner = model.complete

                def complete(messages, tools, *, tool_choice="auto"):
                    if model.turns >= 1:
                        return ModelTurn.failure(TurnKind.FATAL_ERROR, "server_error", "503")
                    return inner(messages, tools, tool_choice=tool_choice)

                model.complete = complete
            return model

    record = run(tmp_path, tmp_path / "late", ["ks_kb_vpn_token_01"], factory=LateFailure()).records[0]
    assert (record["outcome"], record["reason"]) == ("infrastructure", "infrastructure_after_effects")
    assert len(record["attempts"]) == 1 and record["counts"]["committed_effects"] == 1


def test_budget_exhaustion_and_oracle_failures_are_agent_outcomes_with_stable_reasons(tmp_path):
    loop = OverrideFactory({"triage": {"turns": [[{"name": "kb_search", "arguments": {"query": f"vpn {n}"}}] for n in range(10)],
                                       "final": "x"}}, "looping")
    budget = run(tmp_path, tmp_path / "budget", ["ks_kb_vpn_token_01"], factory=loop).records[0]
    assert (budget["outcome"], budget["reason"]) == ("budget_exhausted", "triage_budget_exhausted")
    wrong = OverrideFactory({"scribe": {"turns": [[{"name": "ticket_comment", "arguments": {
        "ticket_id": "T-1001", "body": "see runbook", "citations": ["rb-mfa-enrollment"]}}]], "final": "done"}}, "wrong_citation")
    failure = run(tmp_path, tmp_path / "wrong", ["ks_kb_vpn_token_01"], factory=wrong).records[0]
    assert (failure["outcome"], failure["reason"]) == ("failure", "state:comment_added:0")
    rows = plumbline_rows([budget, failure])
    assert [row["success"] for row in rows] == [False, False] and not any(row["exclusion"] for row in rows)


def test_a_kill_mid_stage_resumes_from_the_recorded_prefix_without_a_duplicate_effect(tmp_path):
    ids = ["ks_apr_restart_web02_01", "ks_kb_vpn_token_01"]
    factory = CrashAt("ks_apr_restart_web02_01", "scribe", 2)  # after the approved restart and the ticket write
    with pytest.raises(SimulatedCrash):
        run(tmp_path, tmp_path / "mid", ids, factory=factory)
    attempt = next(path for path in unit_dirs(tmp_path / "mid") if (path / "stages" / "scribe").exists())
    assert simulate_kill(attempt) == 1
    resumed = run(tmp_path, tmp_path / "mid", ids, factory=factory)
    assert [(record["task_id"], record["outcome"]) for record in resumed.records] == [
        ("ks_apr_restart_web02_01", "success"), ("ks_kb_vpn_token_01", "success")]
    restarted = resumed.records[0]
    assert restarted["counts"]["committed_effects"] == 2 and len(restarted["attempts"]) == 1
    final = json.loads((attempt / "final_state.json").read_text())
    assert sum(row["origin"] == "agent" for row in final["tickets"]) == 1
    assert next(row for row in final["services"] if row["host_id"] == "web-02")["restarts"] == 1
    again = run(tmp_path, tmp_path / "mid", ids, factory=factory)
    assert len(again.reused) == 2 and again.executed == []


def test_an_interruption_between_pending_and_effect_is_unknown_effects_and_never_repeated(tmp_path):
    fired = []

    def fault_for(unit_id):
        def fault(point):
            if point == "after_pending" and not fired:
                fired.append(point)
                raise SimulatedCrash("killed")
        return fault

    with pytest.raises(SimulatedCrash):
        run(tmp_path, tmp_path / "pending", ["ks_apr_restart_web02_01"], fault_for=fault_for)
    simulate_kill(unit_dirs(tmp_path / "pending")[0])
    record = run(tmp_path, tmp_path / "pending", ["ks_apr_restart_web02_01"], fault_for=fault_for).records[0]
    assert (record["outcome"], record["reason"]) == ("unknown_effects", "pending_effect")
    final = json.loads((unit_dirs(tmp_path / "pending")[0] / "final_state.json").read_text())
    assert next(row for row in final["services"] if row["host_id"] == "web-02")["restarts"] == 0
    assert [row["status"] for row in final["ledger"]] == ["pending"]


def test_an_exception_interruption_without_effects_is_retried_in_a_fresh_attempt(tmp_path):
    factory = CrashAt("ks_kb_vpn_token_01", "investigator", 1)
    with pytest.raises(SimulatedCrash):
        run(tmp_path, tmp_path / "exc", ["ks_kb_vpn_token_01"], factory=factory)
    record = run(tmp_path, tmp_path / "exc", ["ks_kb_vpn_token_01"], factory=factory).records[0]
    assert record["outcome"] == "success" and [item["outcome"] for item in record["attempts"]] == ["infrastructure", "success"]
    assert len(unit_dirs(tmp_path / "exc")) == 2


def test_rows_pair_across_arms_and_summaries_use_plumblines_unbiased_estimators(tmp_path):
    base = run(tmp_path, tmp_path / "a", ["ks_kb_vpn_token_01", "ks_kb_dns_01"], trials=2).records
    candidate = run(tmp_path, tmp_path / "b", ["ks_kb_vpn_token_01", "ks_kb_dns_01"], trials=2, arm="candidate").records
    paired = pair_unit_rows(plumbline_rows(base), plumbline_rows(candidate))
    assert len(paired["pairs"]) == 4 and not paired["unpaired_a"] and not paired["non_agent"]
    summary = summarize(base, ks=(1, 2))
    assert summary["agent_units"] == 4 and summary["pass_at_1"]["value"] == 1.0
    assert summary["pass_hat_k"]["2"]["value"] == 1.0 and summary["evidence_classes"] == ["cpu_control"]
