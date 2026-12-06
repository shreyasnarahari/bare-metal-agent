"""Part 5 manifests: the inspected lock, driver pins, strict screening, deterministic eligible subsets, every excluded id
with its reason, version labels, and the own-suite matrix scope (CPU stand-in data; never a benchmark result)."""

from __future__ import annotations

import copy
import json
import shutil

import pytest

from plumbline.eval.datasets import (
    BFCL_CATEGORIES,
    DRIVER_NAMES,
    MOCK_CREDENTIAL_FLAG,
    PublicDatasetError,
    PublicItem,
    PublicManifest,
    bfcl_manifest,
    driver_hashes,
    driver_problems,
    load_lock,
    own_matrix_manifest,
    select_items,
    tau2_manifest,
)
from plumbline_public_support import BFCL_ROOT, TAU2_ROOT, fixture_lock

PLAN_HASHES = {
    "multi_turn_base": ("1a21a995d06fd6f20ba55de7bced30ef953ec35e998f502ec2ecf4d66ef1c43a", 200),
    "multi_turn_long_context": ("78c3268c5cc8e97c0f4ec6c811b3b9a2bba14323b1830b7a874b06d822749324", 200),
    "multi_turn_miss_func": ("87d28ce10e37d864b72de85d5732eef2a867b241d6c1c99b4ae682c9e3ea921c", 200),
    "multi_turn_miss_param": ("f0c66dda3795f5f53e3e1c0cc8ba0246b6761c8f58bdba8317203bf451ab8838", 200),
    "memory": ("40fc21d4528af53c6b44204def89e81515d0101654229e2c2e82bbf5f047b14f", 155),
}


def bfcl(lock=None, **options):
    options = {"per_category": 2, "per_memory_scenario": 1, "trials": 4, "memory_backends": ("kv", "vector"),
               "lock_digest": "0" * 64, **options}
    return bfcl_manifest(BFCL_ROOT, lock or fixture_lock(), **options)


def test_the_lock_pins_the_inspected_identities_and_every_driver():
    lock = load_lock()
    bfcl_pins, tau2 = lock["benchmarks"]["bfcl"], lock["benchmarks"]["tau2_bench"]
    assert bfcl_pins["source"]["commit"] == "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
    assert bfcl_pins["package"]["version"] == "2026.3.23" and tuple(bfcl_pins["categories"]) == BFCL_CATEGORIES
    for category, (digest, count) in PLAN_HASHES.items():
        assert bfcl_pins["data"]["files"][f"data/BFCL_v4_{category}.json"] == {"sha256": digest, "rows": count}
    assert bfcl_pins["embedding_model"]["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert bfcl_pins["embedding_model"]["files"]["model.safetensors"] == \
        "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
    assert tau2["source"]["commit"] == "989d3285ae669e49503324bdb9981bf14fccedeb" and tau2["source"]["tag"] == "v2.0.0"
    assert tau2["package"]["uv_lock_sha256"] == "fd02822de6c65187053a1499e58b5bcbce7513d6f21cbb144750413f7b2d715a"
    assert tau2["package"]["litellm"] == "1.81.11" and tau2["package"]["resolution"]["litellm"] == "1.81.11"
    assert tau2["manifest"]["sha256"] == "ec60753bfc4d750b52196ce5f606284403cfde93bc567c0a0ecf542047562de5"
    assert tau2["manifest"]["subsets"]["airline"]["sha256"] == \
        "055b5d4f8a0a09d297226ee1fe6f2fb01115ac0953e705388fd3dc34b46998db"
    vllm = lock["vllm"]
    assert vllm["package"] == "vllm==0.34.0" and vllm["torch"] == "torch==2.14.0"
    assert vllm["documentation"]["minimum_compute_capability"] == "8.0" and vllm["source"]["minimum_compute_capability"] == "9.0"
    assert vllm["model"]["files"]["model-00001-of-00002.safetensors"] == \
        "6e112429856bc65e3837a9f38d6f6b71ffdda832cb46299a12f4fa8f6352516e"
    assert set(lock["drivers"]) == set(DRIVER_NAMES) and driver_problems(lock) == []
    assert all(len(digest) == 64 for digest in driver_hashes().values())


def test_a_malformed_lock_or_an_edited_driver_is_refused(tmp_path):
    lock = load_lock()
    broken = copy.deepcopy(lock)
    broken["benchmarks"]["bfcl"]["source"]["commit"] = "main"
    broken["benchmarks"]["tau2_bench"]["data"]["files"]["data/tau2/benchmarks/text.json"] = "not-a-hash"
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(PublicDatasetError) as error:
        load_lock(path)
    assert any("full git sha" in problem for problem in error.value.problems)
    assert any("not a sha256" in problem for problem in error.value.problems)
    drivers = tmp_path / "drivers"
    drivers.mkdir()
    for name in DRIVER_NAMES:
        shutil.copy(BFCL_ROOT.parent.parent.parent.parent.parent / "src" / "plumbline" / "eval" / "drivers" / name, drivers / name)
    (drivers / "tau2_driver.py").write_text("# edited\n", encoding="utf-8")
    assert driver_problems(lock, drivers) == ["driver tau2_driver.py: sha256 differs from the lock"]


def test_bfcl_manifests_list_every_exclusion_with_its_reason_and_flag_mock_credentials():
    manifest = bfcl()
    excluded = {entry["item_id"]: entry["reason"] for entry in manifest.excluded}
    assert excluded["multi_turn_base_2"] == "unsupported:web_search_backend"  # never a no-call success
    assert excluded["multi_turn_long_context_0"] == "ineligible:unreachable_gold:turn_count_differs_from_ground_truth"
    assert excluded["multi_turn_miss_param_1"].startswith("ineligible:unsafe_payload:credential-format text")
    assert "multi_turn_base_3" in manifest.ids and manifest.selection["mock_credential_flagged"] == ["multi_turn_base_3"]
    assert MOCK_CREDENTIAL_FLAG in manifest.by_id()["multi_turn_base_3"].controls["flags"]
    assert manifest.selection["kind"] == "requested_scope_subset" and manifest.selection["official"] is False
    assert manifest.selection["population"] == manifest.selection["eligible_population"] + len(manifest.excluded)
    assert all(item.eligible for item in manifest.items) and set(excluded).isdisjoint(manifest.ids)
    memory = [item for item in manifest.items if item.stratum.startswith("memory_")]
    assert {item.stratum for item in memory} == {"memory_kv/customer", "memory_kv/student", "memory_vector/customer",
                                                 "memory_vector/student"}
    first = next(item for item in memory if item.stratum == "memory_kv/customer")
    assert first.depends_on == ("memory_kv_prereq_0-customer-0", "memory_kv_prereq_1-customer-1")
    assert first.controls["isolation"] == "private_workspace" and first.controls["reference"].startswith("not_applicable")
    assert manifest.by_id()["multi_turn_base_0"].controls["isolation"] == "isolated_driver"
    assert any("not an official BFCL score" in note for note in manifest.notes)


def test_subsets_are_deterministic_in_original_order_and_only_change_with_the_seed():
    first, again, other = bfcl(seed=0), bfcl(seed=0), bfcl(seed=7, per_category=1)
    assert first.as_dict() == again.as_dict() and first.sha256 == again.sha256
    assert other.selection["population_sha256"] == first.selection["population_sha256"]
    for manifest in (first, other):
        positions = [(item.stratum.split("/")[0], item.position) for item in manifest.items if item.stratum == "multi_turn_base"]
        assert positions == sorted(positions)
    items = [PublicItem(f"t{index}", index, "s", "a" * 64) for index in range(10)]
    chosen = select_items(items, per_stratum=4, seed=3)
    assert [item.position for item in chosen] == sorted(item.position for item in chosen) and len(chosen) == 4
    assert select_items(items, per_stratum=4, seed=3) == chosen


def test_require_refuses_unknown_duplicate_misaligned_and_ineligible_ids_and_manifests_rebuild_their_hash():
    manifest = bfcl()
    ids = manifest.ids
    assert manifest.require(ids[:3]) == ids[:3]
    for bad, message in (([*ids[:1], "nope"], "unknown id"), ([ids[0], ids[0]], "duplicate ids"),
                         ([ids[1], ids[0]], "misaligned")):
        with pytest.raises(PublicDatasetError, match=message):
            manifest.require(bad)
    stored = {**manifest.as_dict(), "sha256": manifest.sha256}
    assert PublicManifest.from_dict(stored).sha256 == manifest.sha256
    tampered = copy.deepcopy(stored)
    tampered["items"][0]["payload_sha256"] = "b" * 64
    with pytest.raises(PublicDatasetError, match="rebuild its own sha256"):
        PublicManifest.from_dict(tampered)
    with pytest.raises(PublicDatasetError, match="official full frame"):
        PublicManifest("bfcl", {}, "test", {"kind": "full_population", "official": False}, ())
    with pytest.raises(PublicDatasetError, match="official must be False"):
        PublicManifest("bfcl", {}, "test", {"kind": "requested_scope_subset", "official": True}, ())
    with pytest.raises(PublicDatasetError, match="safe id"):
        PublicItem("../escape", 0, "s", "a" * 64)
    with pytest.raises(PublicDatasetError, match="carries a reason"):
        PublicItem("x", 0, "s", "a" * 64, eligible=False)


def test_changed_bindings_misaligned_answers_unknown_categories_and_duplicate_rows_are_refused(tmp_path):
    lock = fixture_lock()
    copy_root = tmp_path / "bfcl"
    shutil.copytree(BFCL_ROOT, copy_root)
    answer = copy_root / "bfcl_eval" / "data" / "possible_answer" / "BFCL_v4_multi_turn_base.json"
    lines = answer.read_text(encoding="utf-8").splitlines()
    answer.write_text("\n".join([lines[1], lines[0], *lines[2:]]) + "\n", encoding="utf-8")
    with pytest.raises(PublicDatasetError, match="changed benchmark binding"):
        bfcl_manifest(copy_root, lock, lock_digest="0" * 64)
    relaxed = copy.deepcopy(lock)
    relaxed["benchmarks"]["bfcl"]["data"]["files"]["data/possible_answer/BFCL_v4_multi_turn_base.json"]["sha256"] = \
        __import__("hashlib").sha256(answer.read_bytes()).hexdigest()
    with pytest.raises(PublicDatasetError, match="misaligned"):
        bfcl_manifest(copy_root, relaxed, lock_digest="0" * 64)
    with pytest.raises(PublicDatasetError, match="unknown BFCL categories"):
        bfcl_manifest(BFCL_ROOT, lock, categories=("live_simple",), lock_digest="0" * 64)
    with pytest.raises(PublicDatasetError, match="unknown memory backends"):
        bfcl_manifest(BFCL_ROOT, lock, memory_backends=("graph",), lock_digest="0" * 64)


def test_tau2_manifests_check_the_subset_frame_and_list_ineligible_tasks_and_control_applicability(tmp_path):
    lock = fixture_lock()
    manifest = tau2_manifest(TAU2_ROOT, lock, per_domain=3, trials=4, lock_digest="0" * 64)
    assert manifest.ids == ["tau2_airline_0", "tau2_airline_1", "tau2_airline_3", "tau2_retail_0", "tau2_retail_2",
                            "tau2_retail_3"]
    assert {entry["item_id"]: entry["reason"] for entry in manifest.excluded} == {
        "tau2_airline_2": "ineligible:no_evaluation_criteria", "tau2_retail_1": "ineligible:unknown_reward_basis"}
    assert "tau2_retail_4" not in manifest.ids + [entry["item_id"] for entry in manifest.excluded]  # outside the subset
    item = manifest.by_id()["tau2_airline_1"]
    assert item.controls["reference"] == "not_applicable:llm_agent_gt_needs_an_action"
    assert item.controls["null"] == "not_applicable:dummy_user_requires_a_solo_agent_task"
    assert manifest.by_id()["tau2_airline_0"].controls["reference"] == "llm_agent_gt"
    assert manifest.trials == 4 and manifest.bindings["language"] == "en" and manifest.bindings["mode"] == "text"
    assert any("not score-comparable with 1.x" in note for note in manifest.notes)
    assert manifest.selection["benchmark_semantics"].startswith("none")
    moved = tmp_path / "tau2"
    shutil.copytree(TAU2_ROOT, moved)
    split = moved / "data" / "tau2" / "domains" / "airline" / "split_tasks.json"
    split.write_text(json.dumps({"base": ["0", "1"], "train": [], "test": []}), encoding="utf-8")
    relaxed = copy.deepcopy(lock)
    relaxed["benchmarks"]["tau2_bench"]["data"]["files"]["data/tau2/domains/airline/split_tasks.json"] = \
        __import__("hashlib").sha256(split.read_bytes()).hexdigest()
    with pytest.raises(PublicDatasetError, match="frame digest"):
        tau2_manifest(moved, relaxed, lock_digest="0" * 64)


def test_the_own_matrix_manifest_lists_every_ineligible_cell_and_records_the_approved_scope():
    from plumbline.eval.runner import full_matrix_specs
    from plumbline_support import core_suite

    suite = core_suite()
    manifest = own_matrix_manifest(suite, task_ids=["wp_lin_status_01", "wp_lin_sandbox_count_01"], trials=8,
                                   modes=("react", "dag"), conditions=full_matrix_specs(), sandbox_backend=False,
                                   power_plan={"budget": {"approved_scope": "2x8"}})
    reasons = {entry["reason"] for entry in manifest.excluded}
    assert manifest.selection["approved_scope"] == "2x8" and manifest.trials == 8
    assert {"unsupported:no_proven_sandbox", "ineligible:plan_modes_run_the_clean_variant_only",
            "ineligible:env_perturb_react_only"} <= reasons
    assert manifest.selection["population"] == 2 * 2 * len(full_matrix_specs())
    assert len(manifest.items) + len(manifest.excluded) == manifest.selection["population"]
    assert "wp_lin_status_01|react|clean" in manifest.ids
