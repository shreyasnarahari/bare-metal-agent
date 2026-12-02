"""The six-mode matrix and the public-unit runner: identity, balanced order, claims, resume, retries, mirrors, pairing."""

import json
from collections import Counter
from itertools import pairwise

import pytest

from waypoint.eval import runner as rn
from waypoint.eval.datasets import PLAN_MODE_FAULT_VARIANT
from waypoint.eval.react import RunInterrupted
from waypoint_support import MATRIX_TASK, matrix_run_mode, six_mode_matrix, suite


def test_matrix_keys_pair_exactly_when_everything_but_the_mode_matches():
    fields = dict(benchmark="waypoint_own", revision="r", task_id="wp_x", variant="clean", repeat=0, dataset_hash="d" * 64,
                  model_hash="m" * 64, context_hash="c" * 64, frozen_config_hash="f" * 64)
    dag, waypoint = rn.MatrixKey(mode="dag", **fields), rn.MatrixKey(mode="waypoint", **fields)
    assert dag.unit_key != waypoint.unit_key and dag.pair_key == waypoint.pair_key
    assert rn.MatrixKey(mode="dag", **{**fields, "context_hash": "e" * 64}).pair_key != dag.pair_key
    with pytest.raises(ValueError):
        rn.MatrixKey(mode="chain_of_thought", **fields)


def test_williams_rows_are_latin_and_balance_first_order_carryover():
    rows = rn.williams_rows(6)
    assert len(rows) == 6 and all(sorted(row) == list(range(6)) for row in rows)
    assert all(sorted(column) == list(range(6)) for column in zip(*rows))  # each mode in each position once
    adjacent = Counter(pair for row in rows for pair in pairwise(row))
    assert len(adjacent) == 30 and set(adjacent.values()) == {1}  # every ordered pair follows exactly once
    assert len(rn.williams_rows(5)) == 10  # odd counts use the row and its reverse


def test_balanced_blocks_are_seeded_deterministic_and_keep_every_cell():
    cells = [(f"wp_t{i}", "clean", 0) for i in range(7)]
    blocks = rn.balanced_blocks(cells, block_size=3, seed=1)
    assert [len(b.cells) for b in blocks] == [3, 3, 1] and sorted(c for b in blocks for c in b.cells) == sorted(cells)
    assert blocks == rn.balanced_blocks(list(reversed(cells)), block_size=3, seed=1)
    assert [b.modes for b in blocks[:2]] == [tuple(rn.MATRIX_MODES[i] for i in row) for row in rn.williams_rows(6)[:2]]
    with pytest.raises(ValueError):
        rn.balanced_blocks(cells + cells[:1], block_size=3)


def test_the_six_mode_matrix_runs_real_runners_in_order_lists_unsupported_cells_and_resumes(tmp_path):
    manifests, dataset, matrix, mirror = six_mode_matrix(tmp_path)
    assert len(matrix.blocks) == 2 and sum(len(b.cells) for b in matrix.blocks) == 3  # clean + two fault variants
    assert set(matrix.unsupported.values()) == {PLAN_MODE_FAULT_VARIANT} and len(matrix.unsupported) == 10
    invocations = []
    result = rn.run_matrix(matrix, run_dir=tmp_path / "matrix", suite=suite(), mode_manifests=manifests,
                           run_mode=matrix_run_mode(tmp_path, manifests, invocations=invocations), mirror=mirror)
    assert result.problems == [] and result.restarts == 0
    assert [mode for mode, _ in invocations] == [entry["mode"] for entry in matrix.order
                                                 if any(u not in matrix.unsupported for u in entry["units"])]
    units = rn.latest_matrix_units(result.records)
    assert len(units) == 18 and sum(1 for u in units.values() if u["event"] == "unit_unsupported") == 10
    clean = {u["mode"]: u for u in units.values() if u["variant"] == "clean"}
    assert set(clean) == set(rn.MATRIX_MODES) and all(u["outcome"] == "success" for u in clean.values()), clean
    assert all(u["durable"] for u in units.values() if u["event"] == "unit_recorded")
    assert sum(1 for u in units.values() if u["mode"] == "react") == 3  # react runs the fault variants too
    saved = json.loads((tmp_path / "matrix" / "matrix.json").read_text())
    assert saved["sha256"] == matrix.sha256 and saved["order"] == matrix.order and saved["policy"] == "pinned"

    pair = rn.pair_records(units, "dag", "waypoint")
    assert pair["pairs"] == 1 and pair["rows"][0]["difference"] == 0 and pair["mean_difference"] == 0.0
    assert sorted(u["variant"] for u in pair["unpaired"]) == ["explicit_transient", "implicit_transient"]
    assert all(u["reason"] == "not_agent_outcome" for u in pair["unpaired"])

    again = []  # resume: every unit is durable, so no runner is called and nothing is appended
    rerun = rn.run_matrix(matrix, run_dir=tmp_path / "matrix", suite=suite(), mode_manifests=manifests,
                          run_mode=matrix_run_mode(tmp_path, manifests, invocations=again), mirror=mirror)
    assert again == [] and len(rerun.records) == len(result.records)

    _, _, other, _ = six_mode_matrix(tmp_path, policy="work_conserving")
    with pytest.raises(rn.MatrixManifestMismatch):
        rn.run_matrix(other, run_dir=tmp_path / "matrix", suite=suite(), mode_manifests=manifests,
                      run_mode=matrix_run_mode(tmp_path, manifests), mirror=mirror)


def test_an_interrupted_mode_restarts_within_its_bound_then_stops_with_records_kept(tmp_path):
    manifests, _, matrix, mirror = six_mode_matrix(tmp_path)
    real = matrix_run_mode(tmp_path, manifests)
    failures = {"left": 1}
    restarts = []

    def flaky(mode, unit_ids):
        if mode == "dag" and failures["left"]:
            failures["left"] -= 1
            raise RunInterrupted("server lost")
        return real(mode, unit_ids)

    result = rn.run_matrix(matrix, run_dir=tmp_path / "matrix", suite=suite(), mode_manifests=manifests, run_mode=flaky,
                           mirror=mirror, restart=lambda: restarts.append(1), max_restarts=1)
    assert result.restarts == 1 and restarts == [1]

    def always(mode, unit_ids):
        raise RunInterrupted("server lost")

    _, _, fresh, _ = six_mode_matrix(tmp_path / "second")
    with pytest.raises(rn.MatrixInterrupted):
        rn.run_matrix(fresh, run_dir=tmp_path / "second" / "matrix", suite=suite(), mode_manifests=manifests,
                      run_mode=always, restart=lambda: None, max_restarts=2)


def test_a_mirror_that_does_not_verify_blocks_durable_completion(tmp_path):
    manifests, _, matrix, _ = six_mode_matrix(tmp_path)
    with pytest.raises(RuntimeError, match="did not verify"):
        rn.run_matrix(matrix, run_dir=tmp_path / "matrix", suite=suite(), mode_manifests=manifests,
                      run_mode=matrix_run_mode(tmp_path, manifests),
                      mirror=lambda mode: {"durable": False, "missing_count": 1, "mismatched_count": 0})
    records, _ = rn.MatrixLog(tmp_path / "matrix" / "matrix_units.jsonl").read()
    assert not any(r["event"] == "unit_durable" for r in records)


def test_the_matrix_refuses_mixed_models_repeats_or_task_lists(tmp_path):
    import dataclasses

    from waypoint.eval.datasets import own_manifest

    manifests, dataset, _, _ = six_mode_matrix(tmp_path)
    for change, message in (({"model": {"profile": "other"}}, "same model"), ({"repeats": 2}, "same repeats"),
                            ({"task_ids": ("wp_lin_refund_01",)}, "same task ids")):
        broken = {**manifests, "dag": dataclasses.replace(manifests["dag"], **change)}
        with pytest.raises(ValueError, match=message):
            rn.build_matrix_manifest("x", suite=suite(), dataset=own_manifest(suite(), task_ids=[MATRIX_TASK]),
                                     mode_manifests=broken, frozen_config_hash="f" * 64, context={}, timing=dict(
                                         (name, None) for name in rn.TIMING_FIELDS), policy="pinned", block_size=2)


def test_timing_comparisons_need_an_identical_frozen_identity():
    base = {name: "x" for name in rn.TIMING_FIELDS}
    assert rn.timing_comparable(base, dict(base)) == []
    assert rn.timing_comparable(base, {**base, "concurrency": 2, "initial_cache_state": "warm"}) == [
        "initial_cache_state", "concurrency"]


def test_the_matrix_log_rejects_torn_and_edited_records(tmp_path):
    log = rn.MatrixLog(tmp_path / "log.jsonl")
    log.append("unit_recorded", unit_key="mu_1", mode="dag")
    log.append("unit_recorded", unit_key="mu_2", mode="dag")
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    edited = json.loads(lines[1])
    edited["mode"] = "waypoint"
    (tmp_path / "log.jsonl").write_text(lines[0] + "\n" + json.dumps(edited) + "\n" + '{"event": "unit_rec')
    records, problems = log.read()
    assert [r["unit_key"] for r in records] == ["mu_1"]
    assert problems == ["line 2: record hash mismatch", "line 3: torn or invalid JSON"]


def public_units(n=3):
    return [rn.PublicUnit("worfbench", f"os_{i}", "dag", 0, "d" * 64, "c" * 64) for i in range(n)]


def test_public_units_claim_record_retry_and_resume_exactly(tmp_path):
    run = rn.PublicRun(tmp_path / "run", {"benchmark": "worfbench", "strategy": "dag"})
    attempts = Counter()

    def work(unit, attempt):
        attempts[unit.item_id] += 1
        if unit.item_id == "os_1" and attempt == 1:
            raise rn.InfrastructureError("server lost")
        if unit.item_id == "os_2":
            raise rn.InfrastructureError("evaluator down")
        (tmp_path / "run" / "evidence").mkdir(exist_ok=True)
        (tmp_path / "run" / "evidence" / f"{unit.unit_id}.json").write_text("{}")
        return {"outcome": "success", "task_success": True, "reason_code": None, "evidence": f"evidence/{unit.unit_id}.json"}

    done = run.run(public_units(), work, retries=2, sleep=lambda s: None)
    assert [r["unit"]["item_id"] for r in done] == ["os_0", "os_1", "os_2"]
    by_item = {r["unit"]["item_id"]: r for r in done}
    assert by_item["os_1"]["attempt"] == 2 and by_item["os_1"]["outcome"] == "success"
    assert by_item["os_2"]["outcome"] == "infrastructure_retries_exhausted" and by_item["os_2"]["task_success"] is None
    assert attempts == {"os_0": 1, "os_1": 2, "os_2": 3}
    assert not list((tmp_path / "run" / "claims").iterdir())
    assert len(by_item["os_0"]["evidence_sha256"]) == 64

    attempts.clear()
    run.run(public_units(), work, retries=2, sleep=lambda s: None)
    assert attempts == {}  # exact resume: nothing reruns

    (tmp_path / "run" / "evidence" / f"{public_units()[0].unit_id}.json").write_text('{"edited": true}')
    assert public_units()[0].unit_id not in run.completed()  # tampered evidence is not a completed unit
    (tmp_path / "run" / "claims" / f"{public_units()[0].unit_id}.claim").write_text("")
    with pytest.raises(RuntimeError, match="claimed"):
        run.run(public_units()[:1], work)
    with pytest.raises(rn.PublicManifestMismatch):
        rn.PublicRun(tmp_path / "run", {"benchmark": "worfbench", "strategy": "direct"})


def test_only_runs_the_named_units_and_finishes_the_run_once_every_unit_is_done(tmp_path):
    from waypoint.eval.react import plan_units, run_react_baseline, scripted_client_factory
    from waypoint.journal import read_run_journal
    from waypoint_support import matrix_mode_manifests

    manifest = matrix_mode_manifests(tmp_path)["react"]
    units = plan_units(suite(), manifest)
    assert len(units) == 3

    def run(only):
        return run_react_baseline(suite(), manifest, run_dir=tmp_path / "react", client_factory=scripted_client_factory(),
                                  only=only)

    def events():
        return [r["event"] for r in read_run_journal(tmp_path / "react" / "run.jsonl")]

    first = run([units[0].unit_id])
    assert [r.unit_id for r in first.results] == [units[0].unit_id] and "run_finished" not in events()
    assert run([units[0].unit_id]).results == first.results and events().count("run_resumed") == 0  # nothing pending: no-op
    with pytest.raises(ValueError, match="does not declare"):
        run(["u_" + "0" * 24])
    rest = run([u.unit_id for u in units[1:]])
    assert len(rest.results) == 3 and events()[-1] == "run_finished" and events().count("run_finished") == 1
    assert run(None).resumed and len(run(None).results) == 3
