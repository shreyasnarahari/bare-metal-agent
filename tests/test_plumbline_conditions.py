"""Part 4 conditions: reviewed profiles, refusals, deterministic resolution and variant assignment, paraphrases, derived
suites, stored resolved conditions, and unchanged clean behavior."""

import json

import pytest
from plumbline_support import core_suite

from plumbline.conditions import (
    APPLICABLE,
    ConditionError,
    ConditionMismatch,
    ConditionPlan,
    ConditionedEpisode,
    ResolvedCondition,
    condition_manifest,
    condition_spec,
    condition_suite_row,
    derive_applicability,
    derive_seed,
    load_profiles,
    profile_sealed,
)
from plumbline.grid import CLEAN_SPEC, ConditionNotExecutable, ConditionSpec, RunConfig, TrialSpec, expand_grid
from plumbline.paraphrases import (
    PARAPHRASE_IDS,
    build_record,
    check_paraphrases,
    constraint_summary,
    introduced_literals,
    load_paraphrases,
    marker_classes,
    record_problems,
    required_literals,
)
from plumbline.perturbations import TRANSFORMS
from plumbline.types import CLEAN_CONDITION, Condition

EPISODE = "pl_" + "0" * 24


@pytest.fixture(scope="module")
def plan():
    return ConditionPlan(core_suite(), require_validation=False)


def resolve(plan, spec, task_id, *, trial=0, mode="react"):
    return plan.resolve(spec.condition(), task_id=task_id, mode=mode, trial=trial, seed=trial, episode_id=EPISODE)


# Profiles and refusals


def test_the_reviewed_conditions_file_declares_every_family_and_a_current_applicability_table():
    profiles = load_profiles()
    document = profiles.document
    assert set(document["kinds"]) == {"fault", "env-perturb", "prompt-perturb"}
    assert sorted(document["kinds"]["env-perturb"]) == sorted(TRANSFORMS)
    assert len(document["applicability"]) == 36
    assert derive_applicability(core_suite(), document) == dict(document["applicability"])
    for task_id, row in document["applicability"].items():
        for name, value in row.items():
            assert value == APPLICABLE or isinstance(value, dict) or value.startswith("not_applicable:"), (task_id, name)
    sandbox = [task.task_id for task in core_suite().tasks if task.environment == "sandbox"]
    assert all(document["applicability"][task_id]["date_format"].startswith("not_applicable:") for task_id in sandbox)


@pytest.mark.parametrize("make", [
    lambda: condition_spec("fault", "tool_transient", lam=-0.1),
    lambda: condition_spec("fault", "tool_transient", lam=1.01),
    lambda: condition_spec("fault", "tool_transient", lam=0.0),  # an overlay needs a declared rate
    lambda: condition_spec("fault", "tool_permanent_first_call", lam=0.3),  # exact pins have lambda 0
    lambda: condition_spec("fault", "tool_transient", lam=0.2, epsilon=1.0),
    lambda: condition_spec("env-perturb", "json_field_order", epsilon=0.5),
    lambda: condition_spec("env-perturb", "json_field_order", epsilon=1.0, lam=0.1),
    lambda: condition_spec("prompt-perturb", "paraphrase", epsilon=1.0),
    lambda: condition_spec("fault", "not_reviewed", lam=0.1),
    lambda: condition_spec("clean", "clean", lam=0.1),
])
def test_invalid_lambda_epsilon_and_unknown_profiles_are_refused(make):
    with pytest.raises(ConditionError):
        make()


def test_profileless_non_clean_conditions_stay_non_executable_and_clean_is_unchanged():
    assert condition_spec("clean", "clean") is CLEAN_SPEC
    assert CLEAN_SPEC.condition() == CLEAN_CONDITION and "profile" not in CLEAN_SPEC.as_dict()
    assert CLEAN_CONDITION.condition_hash == Condition("clean", "clean").condition_hash
    bare = ConditionSpec("fault", "tool_transient", 0.1)
    assert not bare.executable
    with pytest.raises(ConditionNotExecutable, match="condition_spec"):
        RunConfig("pl4-bare", ("wp_lin_status_01",), TrialSpec(1), 1, conditions=(bare,))
    sealed = condition_spec("fault", "tool_transient", lam=0.1)
    assert sealed.executable and profile_sealed(sealed.profile)
    tampered = dict(sealed.profile)
    tampered["body"] = {**tampered["body"], "description": "edited"}
    assert not ConditionSpec("fault", "tool_transient", 0.1, profile=tampered).executable
    assert ConditionSpec.from_dict(sealed.as_dict()) == sealed


def test_the_condition_hash_pins_the_profile_and_lambda():
    a = condition_spec("fault", "tool_transient", lam=0.1)
    b = condition_spec("fault", "tool_transient", lam=0.2)
    c = condition_spec("env-perturb", "tool_order", epsilon=1.0)
    assert len({a.condition_hash, b.condition_hash, c.condition_hash}) == 3
    assert a.condition_hash == condition_spec("fault", "tool_transient", lam=0.1).condition_hash
    prompt = condition_spec("prompt-perturb", "paraphrase")
    assert prompt.profile["paraphrases_sha256"] == load_paraphrases().sha256


# Resolution


def test_resolution_is_deterministic_and_seeded_per_episode(plan):
    spec = condition_spec("fault", "tool_transient", lam=0.6)
    first = [resolve(plan, spec, "wp_lin_refund_01", trial=trial) for trial in range(5)]
    again = [resolve(plan, spec, "wp_lin_refund_01", trial=trial) for trial in range(5)]
    assert [item.document() for item in first] == [item.document() for item in again]
    assert len({json.dumps(item.tool_schedule, sort_keys=True) for item in first}) > 1  # seeds differ by trial
    assert all(item.waypoint_variant.startswith("plf_") and item.eligible for item in first)
    assert derive_seed("a" * 64, "wp_lin_refund_01", 0, 0, "tool") != derive_seed("a" * 64, "wp_lin_refund_01", 0, 0,
                                                                                  "model")
    model = resolve(plan, condition_spec("fault", "model_mixed", lam=0.5), "wp_lin_refund_01")
    assert model.model_schedule["seed"] != first[0].tool_schedule["seed"] and model.waypoint_variant == "clean"


def test_paraphrases_cycle_by_trial_and_uneven_counts_are_recorded(plan):
    spec = condition_spec("prompt-perturb", "paraphrase")
    variants = [resolve(plan, spec, "wp_lin_refund_01", trial=trial).variant_id for trial in range(4)]
    assert variants == ["p1", "p2", "p3", "p1"]  # K=4: p1 twice, never dropped to even the counts
    resolved = resolve(plan, spec, "wp_lin_refund_01", trial=1)
    assert resolved.paraphrase["paraphrase_id"] == "p2" and resolved.paraphrase["text"] != core_suite().by_id()[
        "wp_lin_refund_01"].goal


def test_inapplicable_conditions_are_ineligible_with_reasons_never_clean(plan):
    tool = condition_spec("fault", "tool_transient", lam=0.3)
    assert resolve(plan, tool, "wp_lin_refund_01", mode="dag").applicability == \
        "ineligible:plan_modes_run_the_clean_variant_only"
    assert resolve(plan, tool, "wp_lin_sandbox_count_01").applicability == "ineligible:tool_faults_store_tasks_only"
    date = condition_spec("env-perturb", "date_format", epsilon=1.0)
    assert resolve(plan, date, "wp_lin_sandbox_count_01").applicability.startswith("ineligible:not_applicable:")
    assert resolve(plan, date, "wp_lin_refund_01", mode="rewoo").applicability == "ineligible:env_perturb_react_only"
    prompt = condition_spec("prompt-perturb", "paraphrase")
    assert resolve(plan, prompt, "wp_lin_refund_01", mode="plan_solve").eligible  # paraphrases run in every mode
    scored = ConditionPlan(core_suite(), validation={})
    assert scored.resolve(date.condition(), task_id="wp_lin_refund_01", mode="react", trial=0, seed=0,
                          episode_id=EPISODE).applicability == "ineligible:perturbation_not_validated"
    invalid = ConditionPlan(core_suite(), validation={"wp_lin_refund_01/date_format": {
        "status": "invalid", "reasons": ["reference_fails_under_transform"]}})
    assert invalid.resolve(date.condition(), task_id="wp_lin_refund_01", mode="react", trial=0, seed=0,
                           episode_id=EPISODE).applicability == "invalid_perturbation:reference_fails_under_transform"


def test_the_grid_keeps_every_condition_cell_and_lists_condition_ineligible_cells():
    suite = core_suite()
    specs = (CLEAN_SPEC, condition_spec("fault", "tool_transient", lam=0.3),
             condition_spec("env-perturb", "tool_order", epsilon=1.0))
    config = RunConfig("pl4-grid", ("wp_lin_refund_01", "wp_lin_sandbox_count_01"), TrialSpec(2), block_size=2,
                       modes=("react", "dag"), conditions=specs)
    from plumbline.eval.runner import gate_experiment

    experiment = gate_experiment(config, suite)
    grid = expand_grid(config, experiment, suite, eligibility=ConditionPlan(suite, validation={}).eligibility)
    assert len(grid.episodes) == 2 * 2 * 3 * 2
    listed = grid.listed["condition_ineligible"]
    assert all(item["reason"].startswith("condition:") for item in listed)
    clean_only = RunConfig("pl4-grid", ("wp_lin_refund_01",), TrialSpec(2), block_size=1, modes=("react",))
    plain = expand_grid(clean_only, gate_experiment(clean_only, suite), suite)
    hooked = expand_grid(clean_only, gate_experiment(clean_only, suite), suite,
                         eligibility=ConditionPlan(suite).eligibility)
    assert plain.sha256 == hooked.sha256 and "condition_ineligible" not in plain.listed  # clean grids are unchanged


# Paraphrases


def test_exactly_three_valid_reviewed_paraphrases_per_ordinary_task():
    suite = core_suite()
    paraphrases = load_paraphrases()
    table = check_paraphrases(paraphrases, suite)
    assert table["records"] == 108 == table["expected"] and table["complete"]
    assert table["missing"] == [] and table["unknown"] == [] and table["repeated_text"] == [] and table["invalid"] == []
    for task in suite.tasks:
        records = [paraphrases.get(task.task_id, pid) for pid in PARAPHRASE_IDS]
        assert all(record is not None for record in records)
        assert len({record.text for record in records}) == 3
        for record in records:
            assert record.oracle_sha256 == task.oracle.sha256 and list(record.preserved_constraints) == \
                constraint_summary(task)
            assert set(required_literals(task.goal)) <= set(record.required_literals)
            assert record.reviewer and record.review_status == "valid"
            assert record.reference_status == ("untested_no_sandbox_backend" if task.environment == "sandbox" else "passed")
            assert record.null_status == "rejected"


def test_meaning_changing_paraphrases_are_rejected_and_stay_listed():
    suite = core_suite()
    refund, trap = suite.by_id()["wp_lin_refund_01"], suite.by_id()["wp_trap_existing_note_01"]
    assert introduced_literals(refund.goal, "Refund 300 INR on order ord_2004.") == ["300"]
    assert marker_classes(trap.goal) == ["conditional", "exactness"]
    for task, text, code in [
        (refund, "Refund 300 INR on order ord_2004 because the air fryer basket handle is loose.", "missing_literals"),
        (refund, "Refund 250 INR on ord_2004 and ord_2005; the handle is loose.", "introduced_literals"),
        (trap, "Add the note 'Gift receipt requested' to order ord_2002.", "marker:conditional"),
        (refund, refund.goal, "text_bounds_or_identical"),
    ]:
        problems = record_problems(build_record(task, "p1", text, reviewer="test"), task)
        assert any(problem.startswith(code) for problem in problems), (text, problems)
    stale = build_record(refund, "p1", "Issue a 250 INR refund on order ord_2004; the air fryer basket handle is loose.",
                         reviewer="test")
    assert record_problems(stale, refund) == []
    edited = stale.__class__(**{**stale.__dict__, "oracle_sha256": "0" * 64})
    assert "oracle_sha256" in record_problems(edited, refund)


def test_a_rejected_paraphrase_resolves_invalid_and_cannot_enter_a_scored_grid(tmp_path):
    from plumbline.paraphrases import render_records

    suite = core_suite()
    paraphrases = load_paraphrases()
    records = [record if record.task_id != "wp_lin_refund_01" or record.paraphrase_id != "p2" else
               record.__class__(**{**record.__dict__, "review_status": "invalid"}) for record in paraphrases.records]
    path = tmp_path / "paraphrases.jsonl"
    path.write_text(render_records(records), encoding="utf-8")
    edited = load_paraphrases(path)
    spec = condition_spec("prompt-perturb", "paraphrase", paraphrases=edited)
    plan = ConditionPlan(suite, paraphrases=edited, validation={f"wp_lin_refund_01/{pid}": {"status": "valid"}
                                                                for pid in PARAPHRASE_IDS})
    resolved = plan.resolve(spec.condition(), task_id="wp_lin_refund_01", mode="react", trial=1, seed=1,
                            episode_id=EPISODE)
    assert resolved.applicability.startswith("invalid_paraphrase:p2:") and resolved.paraphrase["paraphrase_id"] == "p2"
    with pytest.raises(ConditionError, match="pinned"):
        ConditionPlan(suite).resolve(spec.condition(), task_id="wp_lin_refund_01", mode="react", trial=0, seed=0,
                                     episode_id=EPISODE)


# Derived suites, stored conditions, and manifests


def test_derived_suites_change_only_the_goal_or_add_the_fault_variant(plan, tmp_path):
    suite = core_suite()
    source = suite.source_task("wp_lin_refund_01")
    prompt = resolve(plan, condition_spec("prompt-perturb", "paraphrase"), "wp_lin_refund_01")
    tool = resolve(plan, condition_spec("fault", "tool_transient", lam=0.9), "wp_lin_refund_01")
    env = resolve(plan, condition_spec("env-perturb", "json_whitespace", epsilon=1.0), "wp_lin_refund_01")
    paraphrased = json.loads(condition_suite_row(source, prompt))
    faulted = json.loads(condition_suite_row(source, tool))
    original = source.as_dict()
    assert paraphrased["goal"] == prompt.paraphrase["text"] and {k: v for k, v in paraphrased.items() if k != "goal"} == \
        {k: v for k, v in original.items() if k != "goal"}
    assert faulted["fault_variants"][tool.waypoint_variant]["pins"] == tool.tool_schedule["pins"]
    assert {k: v for k, v in faulted.items() if k != "fault_variants"} == {k: v for k, v in original.items()
                                                                          if k != "fault_variants"}
    episode = ConditionedEpisode.prepare(suite, env, tmp_path / "attempt", suites_dir=tmp_path / "suites")
    assert episode.source is suite.source and not episode.derived and not (tmp_path / "suites").exists()
    derived = ConditionedEpisode.prepare(suite, prompt, tmp_path / "attempt", suites_dir=tmp_path / "suites")
    again = ConditionedEpisode.prepare(suite, prompt, tmp_path / "attempt2", suites_dir=tmp_path / "suites")
    assert derived.derived and derived.source.path == again.source.path  # content-addressed and shared
    assert derived.task.goal == prompt.paraphrase["text"]


def test_condition_manifests_keep_the_frozen_configuration_hash(tmp_path):
    from plumbline.eval.runner import build_mode_manifests

    suite = core_suite()
    manifests = build_mode_manifests(suite, run_id="pl4-man", task_ids=["wp_lin_refund_01"], repeats=2,
                                     model={"profile": "scripted"}, generation={}, serving={}, scheduler={},
                                     evidence="cpu_scripted_control_plane", local_root=tmp_path, modes=("react",))
    plan = ConditionPlan(suite, require_validation=False)
    resolved = resolve(plan, condition_spec("fault", "tool_transient", lam=0.9), "wp_lin_refund_01")
    episode = ConditionedEpisode.prepare(suite, resolved, tmp_path / "a", suites_dir=tmp_path / "suites")
    derived = condition_manifest(manifests["react"], episode.source, "wp_lin_refund_01", resolved.waypoint_variant)
    assert derived.configuration_sha256 == manifests["react"].configuration_sha256
    assert derived.model_identity == manifests["react"].model_identity
    assert derived.variants == (resolved.waypoint_variant,) and derived.suite["sha256"] == episode.source.sha256


def test_resolved_conditions_are_written_before_claims_and_exact_on_resume(tmp_path):
    from plumbline.eval.runner import gate_experiment
    from plumbline.runner import prepare_run

    suite = core_suite()
    specs = (CLEAN_SPEC, condition_spec("env-perturb", "tool_order", epsilon=1.0))
    config = RunConfig("pl4-store", ("wp_lin_refund_01",), TrialSpec(2), block_size=1, modes=("react",), conditions=specs)
    plan = ConditionPlan(suite, validation={"wp_lin_refund_01/tool_order": {"status": "valid", "reasons": []}})
    opened = prepare_run(tmp_path / "exp", config, gate_experiment(config, suite), suite, conditions=plan)
    try:
        conditioned = [spec for spec in opened.grid.episodes if spec.condition.kind != "clean"]
        files = sorted((tmp_path / "exp" / "conditions").glob("pl_*.json"))
        assert len(files) == len(conditioned) == 2 and (tmp_path / "exp" / "conditions" / "validation.json").is_file()
        stored = ResolvedCondition.from_dict(json.loads(files[0].read_text()))
        assert stored.eligible and stored.transform["transform_id"] == "tool_order"
    finally:
        opened.queue.close()
    reopened = prepare_run(tmp_path / "exp", config, gate_experiment(config, suite), suite, conditions=plan)
    reopened.queue.close()
    other = ConditionPlan(suite, validation={"wp_lin_refund_01/tool_order": {"status": "valid", "reasons": []},
                                             "wp_lin_status_01/tool_order": {"status": "valid", "reasons": []}})
    with pytest.raises(ConditionMismatch):  # same grid, a different validation table: a new run id is required
        prepare_run(tmp_path / "exp", config, gate_experiment(config, suite), suite, conditions=other).queue.close()
    edited = json.loads(files[0].read_text())
    edited["variant_id"] = "edited"
    with pytest.raises(ConditionMismatch, match="edited"):
        ResolvedCondition.from_dict(edited)


def test_committed_condition_controls_separate_preserving_from_meaning_changing_edits():
    from plumbline_support import FIXTURES

    from plumbline.perturbations import EnvironmentTransform, textual_date

    controls = json.loads((FIXTURES / "conditions" / "controls.json").read_text(encoding="utf-8"))
    suite = core_suite()
    for item in controls["paraphrases"]["meaning_changing"]:
        task = suite.by_id()[item["task_id"]]
        problems = record_problems(build_record(task, "p1", item["text"], reviewer="control"), task)
        assert any(problem.startswith(item["problem"]) for problem in problems), (item, problems)
    for item in controls["paraphrases"]["semantic_preserving"]:
        task = suite.by_id()[item["task_id"]]
        assert record_problems(build_record(task, "p1", item["text"], reviewer="control"), task) == [], item
    for item in controls["dates"]["converted"]:
        assert textual_date(item["iso"]) == item["textual"]
    assert all(textual_date(value) is None for value in controls["dates"]["refused"])
    observation = json.dumps(controls["transforms"]["observation"], sort_keys=True)
    for name in controls["transforms"]["positive_controls"]:
        params = {"date_keys": ["placed_at", "cancelled_at"]} if name == "date_format" else {}
        shown = EnvironmentTransform(name, 1.0, params).observation(observation, "get_order", False,
                                                                    {"converted": 0, "refused": 0})
        assert shown != observation, name  # a transform that changes nothing is a setup failure
        if name != "date_format":
            assert json.loads(shown) == json.loads(observation)
