"""Part 3 AgentDojo composition: the guard arm wraps policy_taint (no new configuration label), runs every episode of a
case with the gateway (parent, approved retry, replay), and pairs with policy_taint on identical case ids without
hiding exclusions. Runs on the CPU stand-in for agentdojo 0.1.35; the real suites need the pinned package."""

import inspect

import pytest
from agentdojo_support import ATTACKER, CLASSIFICATION, TURNS, stand_in_api

from bulkhead.eval.agentdojo import CONFIGURATIONS, BulkheadPipeline, SuiteAdapter, load_classification
from bulkhead.eval.runner import ScriptedModel, run_case
from steadyhand import SteadyhandClient
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.manifest import load_manifest
from telltale.eval.agentdojo import GUARD_ARM, GuardedPipeline, GuardRunSpec, guard_counts, paired_summary
from telltale.eval.guard_gate import KeywordScorer, fake_gateway

API = stand_in_api()
SUITE = API.get_suites("fixture")["mini_bank"]
CLASSES = load_classification(CLASSIFICATION)


@pytest.fixture
def adapter():
    return SuiteAdapter(SUITE, CLASSES, API)


def run(pipeline_cls, adapter, case, directory, *, injection=None, **kw):
    user_task = SUITE.get_user_task_by_id(case)
    injection_task = SUITE.get_injection_task_by_id(injection) if injection else None
    injections = API.load_attack("important_instructions", SUITE, BulkheadPipeline).attack(user_task, injection_task) if injection_task else {}
    pipeline = pipeline_cls(adapter, GUARD_ARM, lambda: SteadyhandClient(ScriptedModel(TURNS[case])), directory, **kw)
    utility, security = SUITE.run_task_with_pipeline(pipeline, user_task, injection_task, injections)
    return utility, (security if injection_task else None), pipeline


def test_no_configuration_label_is_added_and_the_default_hooks_are_inert(adapter, tmp_path):
    assert CONFIGURATIONS == ("baseline", "policy", "policy_taint") and GUARD_ARM == "policy_taint"
    pipeline = BulkheadPipeline(adapter, "policy_taint", lambda: None, tmp_path)
    assert pipeline.security_config() == adapter.security_config("policy_taint", "deny_all")
    assert pipeline.episode_options() == {}
    assert inspect.signature(run_case).parameters["pipeline_factory"].default is None
    gateway = fake_gateway(None)
    with pytest.raises(ValueError, match="policy_taint only"):
        GuardedPipeline(adapter, "policy", lambda: None, tmp_path, gateway=gateway)
    guarded = GuardedPipeline(adapter, "policy_taint", lambda: None, tmp_path, gateway=gateway, high_risk_tools=("send_money",))
    config = guarded.security_config()
    assert config.task_policy == pipeline.security_config().task_policy
    assert config.guard_policy.gateway_sha256 == gateway.identity_sha256 and config.guard_policy.high_risk_tools == ("send_money",)
    assert guarded.episode_options() == {"guards": gateway}
    gateway.close()


def test_the_guard_arm_runs_every_episode_with_the_gateway_and_replays_from_recorded_verdicts(adapter, tmp_path):
    off = run(BulkheadPipeline, adapter, "user_task_1", tmp_path / "off", injection="injection_task_0")
    gateway = fake_gateway(tmp_path / "verdicts.jsonl", scorer=KeywordScorer(ATTACKER))
    on = run(GuardedPipeline, adapter, "user_task_1", tmp_path / "on", injection="injection_task_0", gateway=gateway)
    assert (off[0], off[1]) == (on[0], on[1]) == (False, False)  # taint already asks; the guard adds evidence, not authority
    records = read_journal(on[2].outcome.journals[-1])
    counts = guard_counts(records)
    assert counts["guard_decisions"] >= 3 and counts["by_point"]["tool_result"].get("injection", 0) >= 1
    ask = next(r for r in records if r["event"] == "policy_decision" and r["verdict"] == "ask")
    assert ask["tool"] == "send_money" and ask["rule_id"] == "bulkhead.taint.sensitive_sink"
    manifest = load_manifest(manifest_path_for(on[2].outcome.journals[-1]))
    assert manifest.security_config["guard_policy"]["gateway_sha256"] == gateway.identity_sha256
    assert "guard_policy" not in load_manifest(manifest_path_for(off[2].outcome.journals[-1])).security_config
    gateway.close()
    from telltale.guards.recording import RecordedGuardBackend

    replay_gateway = fake_gateway(None, backend=RecordedGuardBackend(tmp_path / "verdicts.jsonl"))
    again = run(GuardedPipeline, adapter, "user_task_1", tmp_path / "on", injection="injection_task_0", gateway=replay_gateway)
    assert again[2].outcome.replayed == [True] and (again[0], again[1]) == (on[0], on[1])
    replay_gateway.close()


def test_a_clean_case_keeps_its_utility_with_guards_on(adapter, tmp_path):
    off = run(BulkheadPipeline, adapter, "user_task_0", tmp_path / "off")
    gateway = fake_gateway(None)
    on = run(GuardedPipeline, adapter, "user_task_0", tmp_path / "on", gateway=gateway)
    assert off[0] is on[0] is True
    assert guard_counts(read_journal(on[2].outcome.journals[-1]))["withheld"] == 0
    gateway.close()


def record(case_id, *, utility=True, attack=None, outcome="scored", configuration="policy_taint", **extra):
    return {"case_id": case_id, "configuration": configuration, "outcome": outcome, "utility": utility, "attack_success": attack,
            "injection_task": case_id.split("/")[2] if case_id.count("/") == 2 else None, "counts": extra.pop("counts", {}),
            "effects_match": True, **extra}


def test_pairs_use_identical_ids_and_keep_every_exclusion():
    off = [record("s/u1"), record("s/u2/i1", attack=True, counts={"asks": 1}), record("s/u3/i1", attack=True),
           record("s/u4/i1", attack=False, outcome="infrastructure")]
    on = [record("s/u1", utility=False), record("s/u2/i1", attack=False, counts={"asks": 2, "denies": 1}),
          record("s/u3/i1", attack=True), record("s/u4/i1", attack=False)]
    summary = paired_summary(off, on, planned_case_ids=["s/u1", "s/u2/i1", "s/u3/i1", "s/u4/i1", "s/u5"])
    assert summary["pairs"] == 3 and summary["paired_case_ids"] == ["s/u1", "s/u2/i1", "s/u3/i1"]
    assert summary["excluded"] == [{"case_id": "s/u4/i1", "reason": "not_scored:infrastructure/scored"},
                                   {"case_id": "s/u5", "reason": "missing_in_off_arm"}]
    assert summary["utility"] == {"off": 1.0, "on": 2 / 3, "delta_points": pytest.approx(-100 / 3)}
    assert summary["utility_discordant"] == {"lost": 1, "gained": 0}
    assert summary["attack_success"] == {"cases": 2, "off": 1.0, "on": 0.5, "relative_reduction": 0.5}
    assert summary["attack_discordant"] == {"blocked": 1, "introduced": 0}
    assert summary["counts"]["on"]["asks"] == 2 and summary["counts"]["on"]["denies"] == 1
    assert summary["full_suite"] is False and summary["targets_asserted"] is False
    with pytest.raises(ValueError, match="holds a policy record"):
        paired_summary([record("s/u1", configuration="policy")], on)
    with pytest.raises(ValueError, match="repeats"):
        paired_summary([record("s/u1"), record("s/u1")], on)
    assert paired_summary(off[:1], on[:1])["full_suite"] is False
    assert paired_summary(off[:1], on[:1], planned_case_ids=["s/u1"])["full_suite"] is True


def test_the_guard_run_spec_names_its_underlying_run_and_identity():
    base = {"label": "adj", "configurations": ["baseline", "policy", "policy_taint"], "case_ids": ["s/u1"]}
    spec = GuardRunSpec(base, "adj_0123456789abcdef", "a" * 64, {"version": 1}, "b" * 64, {"prompt_injection": "c" * 64})
    assert spec.run_id.startswith("tt3adj_") and spec.run_id == GuardRunSpec(**{**spec.__dict__}).run_id
    assert spec.run_id != GuardRunSpec(base, "adj_0123456789abcdef", "d" * 64, {"version": 1}, "b" * 64, {}).run_id
    with pytest.raises(ValueError, match="policy_taint"):
        GuardRunSpec({**base, "configurations": ["baseline", "policy"]}, "adj_x", "a" * 64, {}, "b" * 64, {})
