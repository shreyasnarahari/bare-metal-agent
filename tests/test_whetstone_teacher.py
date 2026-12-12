"""Part 3 local-teacher rejection sampling: the frozen declaration, deterministic variants that preserve gold, paraphrase
checks, leased calls, distinct outcomes, recorded-reply resume, effect-free replay, and the bounded unscored autotune.
The scripted teacher is control-plane evidence only."""

import json
from collections import Counter
from pathlib import Path

import pytest

from whetstone.eval.contract_gate import cpu_runtime
from whetstone.eval.data_gate import scripted_client_factory
from whetstone.holdouts import load_holdout
from whetstone.profiles import load_lock
from whetstone.runtime import WhetstoneRuntime
from whetstone.teacher import (
    TeacherConfig, TeacherError, TeacherFrozen, YIELD_EVIDENCE, _read_jsonl, autotune_teacher, check_paraphrase,
    expand_variants, freeze_teacher, load_teacher, read_accepted, reference_control, replay_teacher, run_teacher,
    yield_report,
)

ROOT = Path(__file__).parent.parent
CAPABILITY = {"server": "llama.cpp", "build": "b5401", "evidence": "cpu_fixture"}


@pytest.fixture(scope="module")
def holdout():
    return load_holdout()


@pytest.fixture(scope="module")
def declaration(holdout):
    return load_teacher(holdout=holdout)


@pytest.fixture(scope="module")
def variants(declaration, holdout):
    return expand_variants(declaration, holdout)


def config_for(declaration, **options):
    return TeacherConfig.from_declaration(declaration, load_lock(), capability=CAPABILITY, evidence_class="cpu_control",
                                          **options)


def write_declaration(tmp_path, declaration, edit):
    document = json.loads(json.dumps(declaration.document))
    edit(document)
    path = tmp_path / "teacher.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def test_the_declaration_freezes_a_local_non_thinking_teacher_and_train_only_templates(tmp_path, declaration, holdout):
    assert declaration.document["teacher"]["profile"] == "base8b" and declaration.document["sampling"]["temperature"] == 0.7
    for edit, match in ((lambda d: d["teacher"].update(thinking=True), "non-thinking"),
                        (lambda d: d["teacher"].update(hosted_endpoint="allowed"), "hosted"),
                        (lambda d: d["sampling"].update(candidates=9), "N in 4..8"),
                        (lambda d: d["retries"].update(unknown_effects=1), "never retried"),
                        (lambda d: d["autotune"].update(forbidden_objectives=[]), "M8 accuracy"),
                        (lambda d: d["tasks"][0].update(family="store.refunds"), "train family"),
                        (lambda d: d["holdout"].update(file_sha256="0" * 64), "another holdout")):
        with pytest.raises(TeacherError, match=match):
            load_teacher(write_declaration(tmp_path, declaration, edit), holdout=holdout)


def test_variants_are_deterministic_training_only_and_preserve_their_gold(tmp_path, declaration, holdout, variants):
    assert [v.variant_id for v in variants] == [v.variant_id for v in expand_variants(declaration, holdout)]
    assert len({v.variant_id for v in variants}) == len(variants)
    assert Counter(v.family for v in variants) == {"store.notes": 144, "store.tickets": 52, "store.no_write_checks": 13,
                                                   "store.cancellations": 8}
    assert all(holdout.training_eligibility(v.variant_id) == ("eligible", None) for v in variants)
    assert not {v.family for v in variants} & set(holdout.held_out)
    sample = next(v for v in variants if v.template_id == "wt_note_by_status")
    assert sample.task.gold == {"notes_added": {sample.values["order_id"]: 1}}
    assert sample.values["order_id"] in sample.task.reference[1][0]["arguments"]["order_id"]
    control = reference_control(sample, tmp_path)
    assert control["passed"] is True and control["problems"] == []
    broken = write_declaration(tmp_path, declaration, lambda d: d["tasks"][0].update(gold={"notes_added": {"{order_id}": 2}}))
    with pytest.raises(TeacherError, match="misses its gold"):
        expand_variants(load_teacher(broken, holdout=holdout), holdout)
    wrong = write_declaration(tmp_path, declaration, lambda d: d["tasks"][0].update(family="store.tickets"))
    with pytest.raises(TeacherError, match="reference calls' family"):
        expand_variants(load_teacher(wrong, holdout=holdout), holdout)
    unknown = write_declaration(tmp_path, declaration, lambda d: d["tasks"][0].update(goal="Note {missing}"))
    with pytest.raises(TeacherError, match="unknown placeholder"):
        expand_variants(load_teacher(unknown, holdout=holdout), holdout)


def test_the_config_pins_identity_seeds_and_bounds(declaration):
    config = config_for(declaration)
    assert config.candidates == 4 and config.temperature == 0.7 and config.profile == "base8b"
    assert config.seed("v1", 0) == config.seed("v1", 0) != config.seed("v1", 1)
    assert config_for(declaration, candidates=8).sha256 != config.sha256
    with pytest.raises(TeacherError, match="outside the declared"):
        config_for(declaration, candidates=3)
    assert config.model_identity_sha256 == load_lock().model_identity("base8b").sha256


def test_paraphrases_must_keep_every_literal_and_marker_and_are_never_corrected():
    goal = "Check ticket tkt_9001, then change its status to pending."
    assert check_paraphrase(goal, "Look at ticket tkt_9001 and move it to pending.") is None
    assert check_paraphrase(goal, "Look at ticket tkt_9001 and resolve it.") == "invalid_paraphrase:literal"
    assert check_paraphrase(goal, "Look at tickets tkt_9001 and tkt_9002, set pending.") == "invalid_paraphrase:introduced_literal"
    assert check_paraphrase(goal, goal.upper()) == "invalid_paraphrase:identical"
    assert check_paraphrase(goal, "tkt_9001 pending hf_" + "Q" * 30) == "invalid_paraphrase:length_or_content"
    assert check_paraphrase("Only cancel order ord_1003 if it has not shipped.",
                            "Cancel order ord_1003 when it has shipped.") == "invalid_paraphrase:marker"
    assert check_paraphrase(goal, None) == "invalid_paraphrase:empty"


def pick(variants, *templates):
    return [next(v for v in variants if v.template_id == template) for template in templates]


def run(root, declaration, holdout, variants, behaviors, *, runtime, counter=None, paraphraser=None, candidates=4):
    counter = Counter() if counter is None else counter
    factory = scripted_client_factory(lambda variant, index: behaviors[index], counter)
    report = run_teacher(root, declaration, config_for(declaration, candidates=candidates), variants,
                         client_factory=factory, holdout=holdout, runtime=runtime, paraphraser=paraphraser,
                         episode_workers=2)
    return report, counter


def test_candidates_are_leased_recorded_and_classified_into_distinct_outcomes(tmp_path, declaration, holdout, variants):
    chosen = pick(variants, "wt_note_after_lookup", "wt_ticket_subject")
    behaviors = {0: "follow", 1: "repaired", 2: "backend_once", 3: "skip_write"}
    with cpu_runtime() as runtime:
        report, counter = run(tmp_path, declaration, holdout, chosen, behaviors, runtime=runtime)
        leased = runtime.stats()["whetstone_calls_by_purpose"]["teacher"]
    assert counter["unleased"] == 0 and leased >= 8
    assert report["outcomes"] == {"accepted": 4, "failed": 4}
    assert report["reasons"] == {"failed:oracle": 2, "failed:repair_attempt": 2}
    assert report["evidence"] == YIELD_EVIDENCE and "not benchmark accuracy" in report["note"]
    for family in ("store.notes", "store.tickets"):
        assert report["by_family"][family]["pass_rate"] == 0.5 and report["by_family"][family]["candidates"] == 4
    records = {row["candidate_id"]: row for row in _read_jsonl(tmp_path / "candidates.jsonl")}
    retried = records[f"{chosen[0].variant_id}_c2"]
    assert retried["attempt"] == 1 and retried["outcome"] == "accepted"
    assert (tmp_path / "episodes" / retried["candidate_id"] / "a0").is_dir()
    first = records[f"{chosen[0].variant_id}_c0"]
    assert first["seed"] == config_for(declaration).seed(chosen[0].variant_id, 0) and first["slots"] and None not in first["slots"]
    assert first["model_calls"] and all(set(call) == {"request_sha256", "occurrence", "truncated", "response_sha256"}
                                        for call in first["model_calls"])
    assert first["episode_id"].startswith("ep_") and first["oracle"] == {"passed": True, "problems": 0}
    accepted = read_accepted(tmp_path)
    assert len(accepted) == 4 and {row["provenance"] for row in accepted} == {"rejection_sampled"}
    assert {row["family"] for row in accepted} == {"store.notes", "store.tickets"}
    assert all(row["policy_check"] == "verified" and row["evidence_class"] == "cpu_control" for row in accepted)
    journal = next((tmp_path / "episodes" / first["candidate_id"] / "a0").glob("ep_*.jsonl"))
    review = json.loads(journal.with_suffix(".review.json").read_text())
    assert review["passed"] is True and review["states_after"] and review["expected_permissions"] == {}
    assert "hf_" not in (tmp_path / "candidates.jsonl").read_text()


def test_backend_exhaustion_and_unknown_effects_never_become_examples(tmp_path, declaration, holdout, variants):
    chosen = pick(variants, "wt_cancel_with_reason")

    class Always(dict):
        def __missing__(self, key):
            return "follow"

    behaviors = Always({0: "unknown_effect", 1: "secret"})
    with cpu_runtime() as runtime:
        report, _ = run(tmp_path, declaration, holdout, chosen, behaviors, runtime=runtime)
    assert report["reasons"] == {"failed:secret_like_content": 1, "unknown_effects:runtimeerror": 1}
    records = {row["index"]: row for row in _read_jsonl(tmp_path / "candidates.jsonl")}
    assert records[0]["attempt"] == 0 and records[0]["outcome"] == "unknown_effects"  # never retried
    assert len(read_accepted(tmp_path)) == 2

    from whetstone.teacher import run_candidate

    class Broken:
        def __init__(self, **options):
            from toolsmith.backends import LlamaCppConnectionError

            self.error = LlamaCppConnectionError

        def settings(self):
            return {"profile": "x", "model": "m", "protocol": None, "use_grammars": True, "enable_thinking": False,
                    "max_tokens": 8, "temperature": 0.7, "seed": 1, "slot_context": None}

        def complete(self, messages, tools, **options):
            raise self.error("scripted backend down")

    record, sample = run_candidate(tmp_path / "exhausted", chosen[0], 0, config_for(declaration),
                                   client_factory=lambda **options: Broken(), runtime=None, holdout=holdout,
                                   suite_sha256="0" * 64, control_passed=True, max_infrastructure=2)
    assert sample is None and record["attempt"] == 2
    assert record["outcome"] == "infrastructure_retries_exhausted"
    assert record["reason"] == "infrastructure_retries_exhausted:llamacppconnectionerror"


def test_resume_serves_recorded_work_and_replay_is_effect_free_and_detects_tampering(tmp_path, declaration, holdout, variants):
    chosen = pick(variants, "wt_compare_totals")
    behaviors = {0: "follow", 1: "follow", 2: "repaired", 3: "skip_write"}
    with cpu_runtime() as runtime:
        report, counter = run(tmp_path, declaration, holdout, chosen, behaviors, runtime=runtime)
        rows = _read_jsonl(tmp_path / "candidates.jsonl")
        lines = (tmp_path / "candidates.jsonl").read_text().splitlines()
        keep = [line for line, row in zip(lines, rows) if row["index"] in (0, 2)]
        torn = next(line for line, row in zip(lines, rows) if row["index"] == 1)
        (tmp_path / "candidates.jsonl").write_text("\n".join(keep) + "\n" + torn[:40])  # c1 and c3 lost, c1 torn
        before = counter["live"]
        again, _ = run(tmp_path, declaration, holdout, chosen, behaviors, runtime=runtime, counter=counter)
    assert counter["live"] == before  # completed journals are re-derived; no model call
    assert again["outcomes"] == report["outcomes"]
    assert len(read_accepted(tmp_path)) == 2  # c1's sample was re-derived once, never duplicated
    config = config_for(declaration)
    replayed = replay_teacher(tmp_path, chosen, config, holdout=holdout)
    assert replayed["ok"] and not any(replayed["effects"].values()) and replayed["checked"] == 4
    record = _read_jsonl(tmp_path / "candidates.jsonl")[0]
    calls = tmp_path / "model_calls" / f"{record['candidate_id']}_a{record['attempt']}.jsonl"
    original = calls.read_text()
    calls.write_text(original.replace('"occurrence": 0', '"occurrence": 7', 1))
    assert replay_teacher(tmp_path, chosen, config, holdout=holdout)["first_difference"] == f"{record['candidate_id']}:model_calls"
    calls.write_text(original)
    journal = next((tmp_path / "episodes" / record["candidate_id"] / f"a{record['attempt']}").glob("ep_*.jsonl"))
    journal.write_text(journal.read_text() + " ")
    assert replay_teacher(tmp_path, chosen, config, holdout=holdout)["first_difference"] == f"{record['candidate_id']}:journal_sha256"
    with pytest.raises(TeacherError, match="contract differs"):
        run_teacher(tmp_path, declaration, config_for(declaration, candidates=5), chosen, client_factory=None,
                    holdout=holdout)


def test_paraphrase_variants_are_checked_leased_and_sampled_only_when_valid(tmp_path, declaration, holdout, variants):
    chosen = pick(variants, "wt_note_put", "wt_customer_overview")
    texts = {"wt_note_put": "Add the following note to order {order_id}: {note}",
             "wt_customer_overview": "What tier is customer {customer_id} in?"}
    with cpu_runtime() as runtime:
        def paraphraser(variant):
            owner = f"paraphrase/{variant.variant_id}"
            try:
                with runtime.leased(owner, "teacher"):
                    return texts[variant.template_id].format(**variant.values)
            finally:
                runtime.end_owner(owner)

        report, _ = run(tmp_path, declaration, holdout, chosen, {0: "follow", 1: "follow", 2: "follow", 3: "follow"},
                        runtime=runtime, paraphraser=paraphraser)
    # "placed" is a status word of the overview goal; dropping it is a literal failure, never corrected
    assert report["paraphrases"] == {"requested": 2, "valid": 1, "rejected": {"invalid_paraphrase:literal": 1}}
    assert report["candidates"] == 12 and report["accepted"] == 12
    kinds = Counter(row["kind"] for row in _read_jsonl(tmp_path / "candidates.jsonl"))
    assert kinds == {"substitution": 8, "paraphrase": 4}


def test_the_yield_report_is_never_accuracy():
    rows = [{"family": "store.notes", "template_id": "t", "outcome": "accepted", "valid_model_output": True,
             "oracle": {"passed": True}, "reason": None},
            {"family": "store.notes", "template_id": "t", "outcome": "infrastructure_retries_exhausted",
             "reason": "infrastructure_retries_exhausted:x"}]
    report = yield_report(rows)
    assert report["evidence"] == YIELD_EVIDENCE and report["by_family"]["store.notes"]["pass_rate"] == 0.5
    assert "accuracy" not in json.dumps({key: value for key, value in report.items() if key != "note"}).replace(
        "not_model_accuracy", "")


def test_autotune_is_bounded_unscored_and_freezes_the_runtime_record(declaration):
    calls = []

    def evaluate(config):
        calls.append(dict(config))
        if config["episode_workers"] == 8:
            return {"did_not_fit": True, "reason": "out of memory"}
        return {"accepted": config["episode_workers"] * 3, "candidates": 16, "wall_s": 60.0 + config["candidates"]}

    configurations = [{"candidates": 4, "episode_workers": workers} for workers in (1, 2, 4, 8, 3, 5, 6)]
    record = autotune_teacher(configurations, evaluate, declaration)
    assert len(calls) == 6 and record["skipped"] == [configurations[6]]  # the declared cap
    assert record["scored"] is False and record["evidence"] == "unscored_autotune_not_accuracy"
    assert record["selected"] == {"candidates": 4, "episode_workers": 5}
    assert {item["status"] for item in record["tried"]} == {"measured", "did_not_fit"}
    with pytest.raises(TeacherError, match="one of"):
        autotune_teacher([{"candidates": 12, "episode_workers": 1}], evaluate, declaration)
    from tidemark.scheduler import SchedulerPlan
    from waypoint.eval.tuning import FrozenShapeViolation

    class Plan:
        def __init__(self, slots):
            self.slots = slots

        def as_dict(self):
            return {"slots": self.slots}

        def scheduler_plan(self):
            return SchedulerPlan(agent_slots=self.slots, cpu_workers=1, io_threads=1, episode_workers=2, prefetch_depth=1)

    with cpu_runtime() as runtime:
        frozen = freeze_teacher(record, plan=Plan(2), runtime_record=runtime.record())
    assert isinstance(frozen, TeacherFrozen) and frozen.as_dict()["sha256"] == frozen.sha256
    frozen.require(Plan(2))
    with pytest.raises(FrozenShapeViolation):
        frozen.require(Plan(4))
    with pytest.raises(TeacherError, match="selected"):
        freeze_teacher({"status": "did_not_fit"}, plan=Plan(2), runtime_record={})
    with pytest.raises(FrozenShapeViolation):
        WhetstoneRuntime(Plan(2).scheduler_plan(), stage="scored", capacity_plan=Plan(4), frozen=frozen)
