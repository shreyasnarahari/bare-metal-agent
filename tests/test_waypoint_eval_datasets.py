"""Dataset manifests: the lock, strict items and manifests, deterministic selection, eligibility, and id checks."""

import hashlib
import json

import pytest

from waypoint.eval import datasets as ds
from waypoint.tasks import load_suite
from waypoint.types import CLEAN, Mode


def item(item_id, position=None, stratum="s", eligible=True, reason=None):
    return ds.DatasetItem(item_id, position, stratum, "a" * 64, eligible, reason)


def test_the_lock_pins_every_benchmark_with_full_hashes():
    lock = ds.load_lock()
    pins = lock["benchmarks"]
    assert pins["textcraft"]["source"]["commit"] == "ecdc4ab0030b4be9be122622d8ea78f8c59c44c4"
    assert pins["textcraft"]["recipes"]["commit"] == "1b7a1d48b0343c0b8da80604598707df428dc32a"
    assert pins["travelplanner"]["source"]["commit"] == "98f73a461676cec96ee24eaf28476e6a0e5bf91e"
    assert pins["travelplanner"]["dataset"]["revision"] == "c0edcef5486863c597a7a070c0fa1860430c6343"
    assert pins["worfbench"]["source"]["commit"] == "38a6455557128dffceae9a08ffd745f04a4a9d03"
    assert pins["worfbench"]["dataset"]["revision"] == "d8fd8f9adb41d77ecb4f5a306b45daa1c759baa6"
    assert pins["worfbench"]["embedding_model"]["revision"] == "e8c3b32edf5434bc2275fc9bab85f82640a19130"
    assert pins["worfbench"]["match_threshold"] == 0.6 and pins["llmcompiler"]["stretch_only"] is True
    assert lock["packages"]["direct"] == {"gymnasium": "0.28.1", "numpy": "2.2.6", "networkx": "3.4.2",
                                          "sentence-transformers": "6.3.0", "datasets": "4.4.1", "pandas": "2.3.3"}
    assert sum(pins["worfbench"]["dataset"]["rows"].values()) == 2146
    assert len(ds.lock_sha256()) == 64


def test_a_lock_with_a_bad_hash_or_short_commit_is_refused(tmp_path):
    lock = ds.load_lock()
    lock["benchmarks"]["travelplanner"]["dataset"]["files"]["validation.csv"] = "not-a-hash"
    lock["benchmarks"]["worfbench"]["source"]["commit"] = "38a6455"
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(lock))
    with pytest.raises(ds.DatasetError) as caught:
        ds.load_lock(path)
    assert any("validation.csv" in p for p in caught.value.problems) and any("full git sha" in p for p in caught.value.problems)


def test_items_and_manifests_are_strict():
    with pytest.raises(ds.DatasetError, match="safe id"):
        item("../etc/passwd")
    with pytest.raises(ds.DatasetError, match="carries a reason"):
        item("a", eligible=False)
    with pytest.raises(ds.DatasetError, match="carries a reason"):
        item("a", reason="x")
    with pytest.raises(ds.DatasetError, match="duplicate item ids"):
        ds.DatasetManifest("worfbench", {}, "test", {"kind": "subset"}, (item("a"), item("a")))
    with pytest.raises(ds.DatasetError, match="duplicate original positions"):
        ds.DatasetManifest("worfbench", {}, "test", {"kind": "subset"}, (item("a", 1), item("b", 1)))
    with pytest.raises(ds.DatasetError, match="validation_subset"):
        ds.DatasetManifest("travelplanner", {}, "validation", {"kind": "subset"}, (item("a"),))
    with pytest.raises(ds.DatasetError, match="every item"):
        ds.DatasetManifest("worfbench", {}, "test", {"kind": "full", "population": 5}, (item("a"),))
    with pytest.raises(ds.DatasetError, match="benchmark"):
        ds.DatasetManifest("gsm8k", {}, "test", {"kind": "full"}, ())


def test_a_manifest_round_trips_and_detects_edits():
    manifest = ds.DatasetManifest("worfbench", {"rev": "x"}, "test", {"kind": "subset", "seed": 0},
                                  (item("a", 0), item("b", 1, eligible=False, reason="ineligible:gold_cycle")))
    value = {**manifest.as_dict(), "sha256": manifest.sha256}
    again = ds.DatasetManifest.from_dict(value)
    assert again.sha256 == manifest.sha256 and again.ineligible == {"b": "ineligible:gold_cycle"}
    assert again.eligible_ids == ["a"]
    with pytest.raises(ds.DatasetError, match="rebuild"):
        ds.DatasetManifest.from_dict({**value, "split": "train"})
    with pytest.raises(ds.DatasetError, match="fields differ"):
        ds.DatasetManifest.from_dict({**value, "extra": 1})


def test_require_refuses_unknown_duplicate_ineligible_and_misaligned_ids():
    manifest = ds.DatasetManifest("worfbench", {}, "test", {"kind": "subset"},
                                  (item("a", 0), item("b", 1), item("c", 2, eligible=False, reason="ineligible:x")))
    assert manifest.require(["a", "b"]) == ["a", "b"]
    for ids, message in ((["zz"], "unknown"), (["a", "a"], "duplicate"), (["c"], "ineligible"), (["b", "a"], "misaligned")):
        with pytest.raises(ds.DatasetError, match=message):
            manifest.require(ids)
    assert manifest.require(["c"], eligible=False) == ["c"]


def test_selection_is_deterministic_in_original_order_and_per_stratum():
    items = [item(f"id_{i:03d}", i, stratum=["x", "y", "z"][i % 3]) for i in range(30)]
    first = ds.select(items, count=7, seed=3)
    assert first == ds.select(list(reversed(items)), count=7, seed=3)  # independent of arrival order
    assert [x.position for x in first] == sorted(x.position for x in first)
    assert ds.select(items, count=7, seed=4) != first
    strata = ds.select(items, per_stratum=2, seed=0)
    assert sorted(x.stratum for x in strata) == ["x", "x", "y", "y", "z", "z"]
    assert ds.select(items) == items and len(ds.select(items, count=99, seed=0)) == 30
    with pytest.raises(ValueError):
        ds.select(items, count=2, per_stratum=1)


def test_payload_screening_finds_secret_like_text_and_non_finite_numbers():
    assert ds.screen_payload({"a": [1, 2.5, "ok"]}) == []
    problems = ds.screen_payload({"note": "token=abcdef12345", "x": float("nan")}, where="row")
    assert any("non-finite" in p for p in problems) and any("secret-like" in p for p in problems)
    assert all("abcdef12345" not in p for p in problems)  # pattern names only, never the matched value


def test_the_own_manifest_lists_every_task_variant_and_mode_eligibility():
    suite = load_suite()
    manifest = ds.own_manifest(suite)
    assert len(manifest.items) == 73 and manifest.selection["kind"] == "full" and manifest.benchmark == "waypoint_own"
    assert manifest.revision["suite_sha256"] == suite.sha256
    assert {x.stratum for x in manifest.items} == {"linear", "fan_out_fan_in", "needs_discovery", "trap"}
    clean = ds.own_manifest(suite, task_ids=["wp_lin_status_01"], variants="clean")
    assert clean.ids == ["wp_lin_status_01|clean"] and clean.selection["kind"] == "subset"
    by_id = suite.by_id()
    status = by_id["wp_lin_status_01"]
    sandbox = next(t for t in suite.tasks if t.environment.value == "sandbox")
    assert ds.own_mode_eligibility(status, CLEAN, Mode.WAYPOINT, sandbox_backend=False) is None
    assert ds.own_mode_eligibility(status, "explicit_transient", Mode.DAG, sandbox_backend=True) == ds.PLAN_MODE_FAULT_VARIANT
    assert ds.own_mode_eligibility(status, "explicit_transient", Mode.REACT, sandbox_backend=False) is None
    assert ds.own_mode_eligibility(sandbox, CLEAN, Mode.ADAPT, sandbox_backend=True) == ds.PLAN_MODE_SANDBOX
    assert ds.own_mode_eligibility(sandbox, CLEAN, Mode.REACT, sandbox_backend=False) == ds.NO_PROVEN_SANDBOX
    assert ds.own_mode_eligibility(sandbox, CLEAN, Mode.REACT, sandbox_backend=True) is None


def synthetic_worf(tmp_path, rows_by_source):
    lock = ds.load_lock()
    pins = lock["benchmarks"]["worfbench"]["dataset"]
    pins["files"], pins["rows"] = {}, {}
    for source, rows in rows_by_source.items():
        path = tmp_path / "gold_traj" / source / "graph_eval.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rows))
        pins["files"][f"gold_traj/{source}/graph_eval.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
        pins["rows"][source] = len(rows)
    return lock


def worf_row(row_id, gold):
    return {"id": row_id, "source": row_id.split("_")[0], "category": "eval",
            "conversations": [{"role": "system", "content": "plan"}, {"role": "user", "content": "task"},
                              {"role": "assistant", "content": gold}]}


def test_worfbench_rows_are_hash_checked_parsed_and_ineligible_gold_is_listed(tmp_path):
    good = "Node:\n1: a\n2: b\nEdge: (START,1) (1,2) (2,END)"
    lock = synthetic_worf(tmp_path, {"os": [worf_row("os_1", good), worf_row("os_2", "no graph here"),
                                            worf_row("os_3", "Node:\n1: a\nEdge: (START,1) (1,9)")],
                                     "wikihow": [worf_row("wikihow_1", good)]})
    rows = ds.worfbench_rows(tmp_path, lock=lock)
    assert [row["item_id"] for row in rows] == ["os_1", "os_2", "os_3", "wikihow_1"]
    manifest = ds.worfbench_manifest(rows, lock=lock, per_source=5, seed=0)
    assert manifest.ineligible == {"os_2": "ineligible:gold_unparseable", "os_3": "ineligible:gold_edge_out_of_range"}
    assert manifest.selection["kind"] == "subset" and manifest.revision["match_threshold"] == 0.6
    (tmp_path / "gold_traj" / "os" / "graph_eval.json").write_text("[]")
    with pytest.raises(ds.DatasetError, match="pinned file"):
        ds.worfbench_rows(tmp_path, lock=lock)
    with pytest.raises(ds.DatasetError, match="unknown WorfBench source"):
        ds.worfbench_rows(tmp_path, lock=lock, sources=["gsm8k"])


def test_textcraft_seeds_are_declared_ids():
    manifest = ds.textcraft_manifest([0, 7], lock=ds.load_lock())
    assert manifest.ids == ["tc_seed_0000", "tc_seed_0007"] and [x.position for x in manifest.items] == [0, 7]
    assert manifest.selection["kind"] == "seeds" and manifest.revision["hash_seed"] == 0
    with pytest.raises(ds.DatasetError):
        ds.textcraft_manifest([-1], lock=ds.load_lock())
