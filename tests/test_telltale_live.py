import json

import pytest

from telltale.eval.contract_gate import approved_copy
from telltale.eval.live import publish, require_live, restore
from telltale.eval.m0 import barrier, summarize
from telltale.processes import digest
from telltale.slo import SLOConfig, content_sha256, load_slo


def test_checkpoint_and_tamper(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "db").write_bytes(b"data")
    drive = tmp_path / "drive"
    receipt = publish(source, drive)
    restore(drive, tmp_path / "restored", receipt)
    assert (tmp_path / "restored/db").read_bytes() == b"data"
    next((drive / "objects").iterdir()).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checkpoint"):
        restore(drive, tmp_path / "second", receipt)
    assert not (tmp_path / "second").exists()


def test_no_cpu_or_missing_baseline_claim():
    with pytest.raises(ValueError, match="live"):
        require_live({"evidence_class": "cpu_control"}, {}, [])
    assert barrier(load_slo())["reason_code"] == "not_run:slo_not_approved"
    assert barrier(load_slo(), "day8_whetstone")["reason_code"] == "not_run:missing_whetstone_artifact"


def test_m0_exact_denominator(tmp_path):
    doc = load_slo().document
    approved = approved_copy(doc, {k: 30 for k in doc["thresholds"]})
    slo = SLOConfig(approved, content_sha256(approved), "0" * 64)
    committed = []
    attempts = []
    for i in range(5):
        name = str(i)
        path = tmp_path / name
        path.write_text(
            json.dumps(
                dict(
                    evidence_class="live",
                    episode_id=name,
                    status="ok",
                    steps=[dict(ttft_ms=10, tpot_ms=3 if i != 4 else None)],
                )
            )
        )
        evidence = dict(
            oracle_passed=i != 3, telltale=dict(path=name, bytes=path.stat().st_size, sha256=digest(path))
        )
        committed.append(
            dict(
                episode_id=name,
                task_id=name,
                mode="react",
                seed=1,
                trial=0,
                attempt_id=name,
                status="passed" if i != 3 else "failed",
                evidence=evidence,
            )
        )
        attempts.append(
            dict(attempt_id=name, started_at=f"2026-01-01T00:00:0{i}", finished_at=f"2026-01-01T00:00:0{i + 1}")
        )
    result = summarize(tmp_path, slo, list(reversed(committed)), attempts, list("01234"))["goodput"]
    assert result["whole_phase_wall_s"] == 5
    assert result["denominator"] == 2 and result["numerator"] == 1
    assert result["eligible_task_ids"] == ["2", "3"]
    with pytest.raises(ValueError, match="grid"):
        summarize(tmp_path, slo, committed[:-1], attempts, list("01234"))


def test_precommit_link_and_queue_replay(tmp_path):
    from plumbline.eval.runner import (
        GATE_TASK,
        gate_experiment,
        gate_manifests,
        scripted_broker_factory,
    )
    from plumbline.grid import RunConfig, TrialSpec
    from plumbline.manifest import link_file
    from plumbline.replay import replay_queue
    from plumbline.runner import (
        Checkpointer,
        EpisodeRunner,
        attempt_relative,
        prepare_run,
        write_json_durably,
    )
    from plumbline.suite import load_suite
    from telltale.locks import ROOT

    suite = load_suite()
    cfg = RunConfig("tt2-link", (GATE_TASK,), TrialSpec(1), block_size=1, modes=("react",))
    opened = prepare_run(tmp_path, cfg, gate_experiment(cfg, suite), suite)

    def hook(root, spec, attempt, agent):
        path = root / attempt_relative(spec.episode_id, attempt) / "telltale-summary.json"
        write_json_durably(path, dict(evidence_class="cpu_control"))
        return [link_file(root, path)]

    with EpisodeRunner(
        opened,
        suite,
        mode_manifests=gate_manifests(suite, tmp_path, cfg),
        broker_for=scripted_broker_factory(ROOT),
        evidence_hook=hook,
    ) as runner:
        runner.run()
        assert Checkpointer(tmp_path, opened.queue).drain()["durable"]
        row = opened.queue.committed()[0]
        link = row["evidence"]["telltale"]
        assert any(a["sha256"] == link["sha256"] and a["relative_path"] == link["path"] for a in row["artifacts"])
    assert replay_queue(tmp_path, suite).ok
