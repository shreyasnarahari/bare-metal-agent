"""Experiment identity: episode keys, conditions, the immutable manifest, linked child records, and fake-envelope
capacity arithmetic (slots shrink before context; impossible shapes are did_not_fit). No GPU outcome is measured."""

from __future__ import annotations

import dataclasses
import json
from dataclasses import replace

import pytest

from plumbline.manifest import (
    ExperimentManifest,
    ExperimentManifestMismatch,
    LinkMismatch,
    build_experiment_manifest,
    link_file,
    link_waypoint_run,
    load_experiment_manifest,
    open_experiment_manifest,
    serving_identity,
    verify_links,
)
from plumbline.types import (
    CLEAN_CONDITION,
    Condition,
    ConditionKind,
    EpisodeKey,
    EpisodeRecord,
    LinkedRecord,
)

from plumbline_support import core_suite

MODEL = {"profile": "qwen3", "repo": "Qwen/Qwen3-8B-GGUF", "revision": "r" * 40, "gguf_sha256": "d" * 64,
         "quantization": "Q4_K_M", "tokenizer": "Qwen/Qwen3-8B", "template_sha256": "t" * 64, "protocol": "qwen3"}
GENERATION = {"agent": {"temperature": 0.0, "max_tokens": 512, "seed": 0}, "planner": {"temperature": 0.0}}


def manifest(**overrides):
    values = {"model": MODEL, "generation": GENERATION, "evidence_class": "cpu_control", "trials": 2, "seeds": [11, 12],
              "modes": ("react", "dag"), "task_ids": ["wp_lin_status_01", "wp_lin_refund_01"]}
    values.update(overrides)
    return build_experiment_manifest("pl1-test", core_suite(), **values)


# Episode keys and conditions


def key(**overrides):
    values = {"suite_sha256": "a" * 64, "task_id": "wp_lin_status_01", "mode": "react", "condition_id": "clean",
              "condition_hash": CLEAN_CONDITION.condition_hash, "trial": 0, "seed": 7, "model_sha256": "b" * 64,
              "experiment_config_sha256": "c" * 64}
    values.update(overrides)
    return EpisodeKey(**values)


def test_an_episode_id_hashes_all_nine_fields_and_changes_with_each():
    base = key()
    assert base.episode_id.startswith("pl_") and len(base.episode_id) == 27 and base.episode_id == key().episode_id
    changes = {"suite_sha256": "d" * 64, "task_id": "wp_lin_refund_01", "mode": "dag", "condition_id": "fault:x",
               "condition_hash": "e" * 64, "trial": 1, "seed": 8, "model_sha256": "f" * 64,
               "experiment_config_sha256": "0" * 64}
    ids = {key(**{name: value}).episode_id for name, value in changes.items()}
    assert len(ids) == 9 and base.episode_id not in ids
    assert EpisodeKey.from_dict(base.as_dict()) == base
    with pytest.raises(ValueError, match="episode_id"):
        EpisodeKey.from_dict({**base.as_dict(), "episode_id": "pl_" + "0" * 24})


@pytest.mark.parametrize(("name", "value"), [("suite_sha256", "xyz"), ("task_id", "task-1"), ("mode", "hierarchical"),
                                              ("trial", -1), ("trial", True), ("seed", 1.5), ("condition_id", "")])
def test_episode_keys_refuse_invalid_fields(name, value):
    with pytest.raises(ValueError):
        key(**{name: value})


def test_conditions_declare_four_kinds_but_only_clean_executes_in_part_1():
    assert [kind.value for kind in ConditionKind] == ["clean", "fault", "env-perturb", "prompt-perturb"]
    assert CLEAN_CONDITION.condition_id == "clean" and CLEAN_CONDITION.executable
    fault = Condition("fault", "transient_timeout", {"rate": 0.1})
    assert fault.condition_id == "fault:transient_timeout" and not fault.executable
    assert fault.condition_hash != Condition("fault", "transient_timeout", {"rate": 0.2}).condition_hash
    with pytest.raises(ValueError):
        Condition("noise", "x")
    with pytest.raises(ValueError):
        Condition("clean", "clean", {"rate": 1})
    with pytest.raises(ValueError, match="not executable"):
        manifest(conditions=(fault,))


# The experiment manifest


def test_the_manifest_pins_identity_and_derives_ordered_episode_keys():
    value = manifest()
    keys = value.episode_keys()
    assert len(keys) == 2 * 2 * 1 * 2 and len({item.episode_id for item in keys}) == 8
    assert [(item.task_id, item.mode, item.trial, item.seed) for item in keys[:4]] == [
        ("wp_lin_status_01", "react", 0, 11), ("wp_lin_status_01", "react", 1, 12),
        ("wp_lin_status_01", "dag", 0, 11), ("wp_lin_status_01", "dag", 1, 12)]
    assert all(item.suite_sha256 == core_suite().sha256 for item in keys)
    identity = value.identity()
    assert "created_at" not in identity and "local_root_slug" not in identity
    for name in ("suite", "code", "adapters", "model", "generation", "security", "context", "serving", "scheduler",
                 "sandbox", "evidence_class", "drive_record_slug"):
        assert name in identity
    assert identity["code"]["plumbline_manifest"] == 1 and identity["code"]["plumbline_episode"] == 1
    assert identity["adapters"]["own_suite"]["runners"]["plan"] == "waypoint.modes.run_plan_mode"
    assert identity["security"]["approval_mode"] == "deny_all"
    with pytest.raises(KeyError):
        value.episode_key("wp_lin_status_01", "rewoo", "clean", 0)
    with pytest.raises(KeyError):
        value.episode_key("wp_lin_status_01", "react", "clean", 2)


def test_model_and_configuration_hashes_are_separate_identity_parts():
    base = manifest()
    other_model = manifest(model={**MODEL, "revision": "s" * 40})
    other_config = manifest(generation={**GENERATION, "agent": {**GENERATION["agent"], "max_tokens": 256}})
    assert other_model.model_sha256 != base.model_sha256
    assert other_model.experiment_config_sha256 == base.experiment_config_sha256
    assert other_config.experiment_config_sha256 != base.experiment_config_sha256
    assert other_config.model_sha256 == base.model_sha256
    assert base.episode_keys()[0].episode_id not in {other_model.episode_keys()[0].episode_id,
                                                     other_config.episode_keys()[0].episode_id}


def test_reopening_refuses_any_semantic_change_and_ignores_paths_and_timestamps(tmp_path):
    path = tmp_path / "experiment.json"
    value = manifest(local_root_slug="runs/local")
    assert open_experiment_manifest(path, value) == value
    later = replace(value, created_at="2030-01-01T00:00:00+00:00", local_root_slug="elsewhere")
    assert open_experiment_manifest(path, later).sha256 == value.sha256
    for field, changed in (("model", {**MODEL, "gguf_sha256": "e" * 64}), ("trials", 1), ("seeds", (13, 14)),
                           ("evidence_class", "live"), ("drive_record_slug", "records/l4/plumbline")):
        overrides = {field: changed}
        if field == "trials":
            overrides["seeds"] = (11,)
        with pytest.raises(ExperimentManifestMismatch) as caught:
            open_experiment_manifest(path, replace(value, **overrides))
        assert caught.value.field == field
    with pytest.raises(ExperimentManifestMismatch) as caught:
        open_experiment_manifest(path, replace(value, serving={"per_slot_context": 16384, "total_slots": 2,
                                                               "total_context": 32768}))
    assert caught.value.field == "serving"
    assert load_experiment_manifest(path).as_dict() == value.as_dict()


@pytest.mark.parametrize("overrides", [
    {"serving": {"per_slot_context": 16384, "total_slots": 2, "total_context": 16384}},
    {"seeds": [1]},
    {"trials": 0, "seeds": []},
    {"evidence_class": "measured"},
    {"local_root_slug": "/content/plumbline"},
    {"drive_record_slug": "../records"},
    {"modes": ("react", "react")},
    {"task_ids": []},
])
def test_invalid_manifests_are_refused(overrides):
    with pytest.raises((ValueError, KeyError)):
        manifest(**overrides)


def test_the_harness_commit_is_read_from_git_files_without_a_process(tmp_path, monkeypatch):
    import subprocess

    from plumbline.manifest import code_identity, harness_commit

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(AssertionError("process started")))
    git = tmp_path / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text("a" * 40 + "\n")
    assert harness_commit(tmp_path) == "a" * 40
    (git / "refs" / "heads" / "main").unlink()
    (git / "packed-refs").write_text("# pack-refs\n" + "b" * 40 + " refs/heads/main\n")
    assert harness_commit(tmp_path) == "b" * 40
    (git / "HEAD").write_text("c" * 40 + "\n")
    assert harness_commit(tmp_path) == "c" * 40
    assert harness_commit(tmp_path / "missing") is None
    assert code_identity(commit="d" * 40)["commit"] == "d" * 40


def test_strict_manifest_parsing_and_schema_version(tmp_path):
    value = manifest()
    assert ExperimentManifest.from_dict(json.loads(json.dumps(value.as_dict()))) == value
    with pytest.raises(ValueError, match="unexpected"):
        ExperimentManifest.from_dict({**value.as_dict(), "extra": 1})
    with pytest.raises(ValueError, match="version"):
        ExperimentManifest.from_dict({**value.as_dict(), "version": 2})


def test_episode_records_validate_their_key_and_hash():
    value = manifest()
    episode = value.episode_keys()[0]
    record = EpisodeRecord(value.run_id, episode.episode_id, episode.as_dict(), "cpu_control", "null", "rejected", None,
                           {"endings": {}}, (), value.sha256)
    assert EpisodeRecord.from_dict({**record.as_dict(), "record_sha256": record.record_sha256}) == record
    with pytest.raises(ValueError, match="record_sha256"):
        EpisodeRecord.from_dict({**record.as_dict(), "status": "accepted_by_null", "record_sha256": record.record_sha256})
    with pytest.raises(ValueError, match="episode_id"):
        EpisodeRecord(value.run_id, "pl_" + "0" * 24, episode.as_dict(), "cpu_control", "null", "rejected", None, None, (),
                      value.sha256)
    with pytest.raises(ValueError):
        EpisodeRecord(value.run_id, episode.episode_id, episode.as_dict(), "measured", None, "x", None, None, (), value.sha256)


# Linked records


def test_links_cover_exact_files_and_append_only_prefixes_and_fail_at_the_path(tmp_path):
    run = tmp_path / "run"
    (run / "journals").mkdir(parents=True)
    (run / "claims").mkdir()
    (run / "manifest.json").write_text("{}\n")
    (run / "run.jsonl").write_text('{"seq": 0}\n')
    (run / "journals" / "ep_1.jsonl").write_text('{"event": "x"}\n')
    (run / "checkpoint.json").write_text('{"revision": 1}\n')
    (run / "claims" / "u.claim").write_text("held")
    (run / "x.tmp").write_text("partial")
    links = link_waypoint_run(tmp_path, run)
    assert [(link.kind, link.path) for link in links] == [
        ("file", "run/journals/ep_1.jsonl"), ("file", "run/manifest.json"), ("jsonl_prefix", "run/run.jsonl")]
    verify_links(tmp_path, links)
    with (run / "run.jsonl").open("a") as handle:
        handle.write('{"seq": 1}\n')  # another episode appended: the prefix still links
    (run / "checkpoint.json").write_text('{"revision": 2}\n')  # the rewritten index is not linked
    verify_links(tmp_path, links)
    (run / "run.jsonl").write_text('{"seq": 9}\n{"seq": 1}\n')
    with pytest.raises(LinkMismatch) as caught:
        verify_links(tmp_path, links)
    assert caught.value.field == "run/run.jsonl"
    (run / "run.jsonl").write_text('{"seq": 0}\n')
    (run / "journals" / "ep_1.jsonl").write_text('{"event": "y"}\n')
    with pytest.raises(LinkMismatch) as caught:
        verify_links(tmp_path, links)
    assert caught.value.field == "run/journals/ep_1.jsonl"
    (run / "manifest.json").unlink()
    with pytest.raises(LinkMismatch, match="missing"):
        verify_links(tmp_path, [link for link in links if link.path == "run/manifest.json"])
    with pytest.raises(ValueError):
        LinkedRecord("file", "../escape", "0" * 64, 1)
    with pytest.raises(ValueError):
        LinkedRecord("folder", "run", "0" * 64, 1)
    assert link_file(tmp_path, run / "run.jsonl", prefix=True).kind == "jsonl_prefix"


# Fake-envelope capacity arithmetic (control-plane only; no GPU result)


HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"


def envelope(name, cap, vram, cpus, ram, *, vram_free=None):
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    hardware = Hardware(name, cap, vram, cpus, ram, 200000)
    return HardwareEnvelope.from_hardware(hardware, vram_free=vram - 512 if vram_free is None else vram_free,
                                          ram_free=ram - 1024, llama=LlamaCapabilities.from_help(HELP, build="b5401"))


def plan_for(env, shape):
    from tidemark.eval.serving import QWEN3_8B, plan_capacity
    from tidemark.runtime import ResourceBudget

    return plan_capacity(env, QWEN3_8B, shape=shape, budget=ResourceBudget.from_envelope(env))


def test_fake_t4_l4_tall_and_impossible_envelopes_follow_the_capacity_contract():
    t4 = envelope("Tesla T4", "75", 15360, 2, 13000)
    l4 = envelope("NVIDIA L4", "89", 23034, 8, 54000)
    wide_t4, wide_l4 = plan_for(t4, "wide"), plan_for(l4, "wide")
    assert wide_t4.status == "fits" and (wide_t4.plan.per_slot_context, wide_t4.plan.agent_slots) == (16384, 2)
    assert wide_l4.status == "fits" and (wide_l4.plan.per_slot_context, wide_l4.plan.agent_slots) == (16384, 4)
    for decision in (wide_t4, wide_l4):
        plan = decision.plan
        assert plan.total_context == plan.per_slot_context * plan.total_slots
        record = serving_identity(plan)
        assert record["total_context"] == record["per_slot_context"] * record["total_slots"]
    tall = plan_for(l4, "tall")
    assert tall.status == "fits" and tall.plan.per_slot_context == 32768
    assert tall.plan.agent_slots <= wide_l4.plan.agent_slots  # fewer slots, never shorter context
    for plan in (wide_l4.plan, tall.plan):
        if plan.agent_slots > 1:  # shedding a slot keeps the per-slot context (16K wide, 32K tall)
            smaller = plan.shrink()
            assert smaller.per_slot_context == plan.per_slot_context
            assert smaller.total_context == smaller.per_slot_context * smaller.total_slots
        else:
            with pytest.raises(ValueError):
                plan.shrink()
    impossible = plan_for(envelope("Tesla T4", "75", 15360, 2, 13000, vram_free=0), "wide")
    assert impossible.status == "did_not_fit" and impossible.plan is None and impossible.reasons


def test_fitting_sheds_slots_at_constant_context_and_never_shortens_a_task():
    from waypoint.runtime import fit_waypoint_server

    plan = plan_for(envelope("NVIDIA L4", "89", 23034, 8, 54000), "wide").plan
    started = []

    class FakeServer:
        def stop(self, timeout=30):
            return None

    def start(preset, extra_args):
        started.append((preset.parallel, preset.context_size))
        if preset.parallel > 2:
            raise RuntimeError("CUDA error: out of memory")
        return FakeServer()

    fitted, fitted_plan, gate = fit_waypoint_server(plan, help_text=HELP, start=start,
                                                    query_gpu=lambda: {"memory_total_mib": 23034, "memory_used_mib": 9000},
                                                    probe=lambda server: 40.0, log=lambda message: None)
    assert gate.fits and fitted_plan.per_slot_context == plan.per_slot_context == 16384
    assert fitted_plan.total_slots < plan.total_slots
    assert all(context == parallel * 16384 for parallel, context in started)  # each attempt keeps 16K per slot
    assert serving_identity(fitted_plan)["total_context"] == fitted_plan.per_slot_context * fitted_plan.total_slots
    changed = dataclasses.replace(fitted.preset, context_size=fitted.preset.context_size // 2)
    with pytest.raises(ValueError, match="per-slot context"):
        plan.with_fit(dataclasses.replace(fitted, preset=changed))

    def never(preset, extra_args):
        raise RuntimeError("CUDA error: out of memory")

    _, nothing, refused = fit_waypoint_server(plan, help_text=HELP, start=never, query_gpu=lambda: {},
                                              probe=lambda server: None, log=lambda message: None)
    assert nothing is None and refused.fits is False and refused.reason == "did_not_fit"
