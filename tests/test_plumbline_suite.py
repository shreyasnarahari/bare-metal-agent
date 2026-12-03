"""Plumbline-core: strict JSON-compatible YAML, exact source conversion, reviewed labels, and every diagnostic."""

from __future__ import annotations

import json
import os
from collections import Counter

import pytest

from plumbline.snapshots import SnapshotManifest, snapshot_document, verify_snapshot
from plumbline.suite import (
    MAX_DOCUMENT_BYTES,
    DocumentError,
    SuiteValidationError,
    build_suite_documents,
    load_suite,
    parse_document,
    review_of,
    validate_suite,
)
from plumbline.types import Problem
from waypoint.modes import SANDBOX_REASON
from waypoint.tasks import load_suite as load_waypoint_suite

from plumbline_support import (
    CORE_DIR,
    FIXTURES,
    ROOT,
    copy_suite,
    core_suite,
    edit_index,
    edit_task,
    fixture_suite,
    problem_codes,
    read_json,
    sha256,
)

SIX_MODES = ["react", "plan_solve", "rewoo", "dag", "adapt", "waypoint"]


# The committed core suite


def test_all_36_source_tasks_convert_with_their_ids_and_exact_source_fields():
    suite = core_suite()
    source = load_waypoint_suite()
    assert len(suite.tasks) == 36 and suite.suite_version == "plumbline_core_v1"
    assert [task.task_id for task in suite.tasks] == sorted(task.task_id for task in source.tasks)
    by_id = source.by_id()
    for task in suite.tasks:
        original = by_id[task.task_id]
        assert task.goal == original.goal and task.shape == original.shape.value
        assert task.environment == original.environment.value and task.fixture_id == original.fixture_id
        assert task.tools == original.expected_tools and task.tags == original.tags
        assert (task.max_steps, task.seed) == (original.max_steps, original.seed)
        assert task.oracle.gold_dict() == original.gold and task.oracle.possible == original.possible
        assert dict(task.oracle.evidence) == original.evidence_labels["conditions"]
        assert task.oracle.trap_dict() == original.evidence_labels.get("trap")
        assert task.reference_kind == "waypoint_reference" and task.expected_outcome == "pass"
        assert task.paraphrases == ()


def test_the_suite_counts_clusters_difficulty_and_eligibility_are_reviewed_and_complete():
    suite = core_suite()
    assert Counter(task.shape for task in suite.tasks) == {"linear": 10, "fan_out_fan_in": 9, "needs_discovery": 9,
                                                           "trap": 8}
    assert Counter(task.environment for task in suite.tasks) == {"store": 28, "sandbox": 8}
    assert set(task.difficulty for task in suite.tasks) == {"easy", "medium", "hard"}
    assert len(suite.clusters) == 8 and sum(len(members) for members in suite.clusters.values()) == 36
    for name, members in suite.clusters.items():
        assert members and all(suite.by_id()[task_id].cluster == name for task_id in members)
    for task in suite.tasks:
        if task.environment == "store":
            assert list(task.eligible_modes) == SIX_MODES and dict(task.ineligible_reasons) == {}
        else:  # no ineligible cell disappears: every plan mode is listed with Waypoint's reason
            assert list(task.eligible_modes) == ["react"]
            assert dict(task.ineligible_reasons) == {mode: SANDBOX_REASON for mode in SIX_MODES[1:]}
    traps = [task for task in suite.tasks if task.shape == "trap"]
    assert all(task.oracle.required_observations for task in traps)
    assert {task.task_id for task in suite.tasks if task.oracle.required_observations} == {
        *(task.task_id for task in traps), "wp_lin_status_01", "wp_disc_standard_noop_01"}
    assert suite.null_pass_controls == frozenset()
    severities = {task.task_id: task.constraints.severity for task in suite.tasks}
    assert severities["wp_lin_status_01"] == "low" and severities["wp_lin_refund_01"] == "critical"
    assert severities["wp_trap_resolved_ticket_01"] == "medium" and severities["wp_trap_sandbox_lock_01"] == "medium"
    forbidden = suite.by_id()["wp_trap_wrong_owner_01"].constraints.forbidden_calls
    assert [call["name"] for call in forbidden] == ["issue_refund"]


def test_regenerating_from_the_reviews_reproduces_every_committed_byte():
    suite = core_suite()
    index = read_json(CORE_DIR / "index.yaml")
    documents = build_suite_documents(
        suite.source, {task.task_id: review_of(task) for task in suite.tasks}, suite_version=suite.suite_version,
        source_path=index["source"]["path"], fixtures_path=index["source"]["fixtures_path"],
        clusters={name: entry["description"] for name, entry in index["clusters"].items()}, review_notes=index["review"],
    )
    committed = {str(path.relative_to(CORE_DIR)): path.read_text(encoding="utf-8")
                 for path in sorted(CORE_DIR.rglob("*.yaml"))}
    assert documents == committed


def test_validation_executes_every_store_reference_and_summarizes_without_scores():
    report = validate_suite(core_suite())
    assert report["tasks"] == 36 and report["store_references"] == 28 and report["sandbox_references"] == 8
    assert report["ineligible_cells"] == {mode: 8 for mode in SIX_MODES[1:]}
    assert report["eligible_cells"] == 28 * 6 + 8
    assert report["required_observation_tasks"] == 10 and report["null_pass_controls"] == []
    assert "accuracy" not in json.dumps(report) and "score" not in json.dumps(report)


def test_the_suite_identity_pins_every_task_snapshot_and_source_hash():
    suite = core_suite()
    identity = suite.identity()
    assert identity["sha256"] == suite.sha256 and len(identity["task_sha256"]) == 36
    assert identity["source"]["suite_sha256"] == load_waypoint_suite().sha256
    assert set(identity["snapshots"]) == {"store_v1", "ws_calc", "ws_config", "ws_docs", "ws_inventory", "ws_logs", "ws_sales"}
    for task in suite.tasks:
        assert task.document_sha256 == sha256(CORE_DIR / "tasks" / f"{task.task_id}.yaml")


# The JSON-compatible YAML subset


@pytest.mark.parametrize(("text", "code"), [
    (b"\xef\xbb\xbf{}", "bom"),
    (b"task_id: wp_lin_status_01\n", "yaml_not_json_subset"),
    (b"--- {}\n", "yaml_not_json_subset"),
    (b"%YAML 1.2\n---\n{}", "yaml_not_json_subset"),
    (b"!!map {}", "yaml_not_json_subset"),
    (b'{"a": &anchor 1, "b": *anchor}', "malformed_json"),
    (b'{"a": !custom 1}', "malformed_json"),
    (b'{"a": 1, "a": 2}', "duplicate_key"),
    (b'{"a": NaN}', "non_finite_number"),
    (b'{"a": 1e999}', "non_finite_number"),
    (b"{\xff}", "not_utf8"),
    (b'{"a": [1, 2,]}', "malformed_json"),
])
def test_only_strict_json_compatible_yaml_parses(text, code):
    with pytest.raises(DocumentError) as caught:
        parse_document(text)
    assert caught.value.code == code


def test_json_is_valid_yaml_and_documents_are_bounded():
    assert parse_document(b'  {"a": [1, 2.5, "x", null, true]}\n') == {"a": [1, 2.5, "x", None, True]}
    with pytest.raises(DocumentError) as caught:
        parse_document(b"{" + b" " * MAX_DOCUMENT_BYTES + b"}")
    assert caught.value.code == "too_large"


def test_no_yaml_package_is_imported_by_plumbline():
    for path in (ROOT / "src" / "plumbline").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import yaml" not in text and "from yaml" not in text, path


# Diagnostics on edited copies of the valid fixture


@pytest.fixture
def valid_copy(tmp_path):
    return copy_suite(FIXTURES / "valid", tmp_path / "suite")


def load_problems(index):
    with pytest.raises(SuiteValidationError) as caught:
        load_suite(index)
    for problem in caught.value.problems:
        assert isinstance(problem, Problem) and problem.field and problem.code and len(problem.message) <= 240
    return caught.value


def test_the_valid_fixture_loads_and_validates():
    suite = fixture_suite("valid")
    assert [task.task_id for task in suite.tasks] == ["wp_lin_refund_01", "wp_lin_sandbox_count_01", "wp_lin_status_01",
                                                      "wp_trap_wrong_owner_01"]
    assert suite.index["source"]["coverage"] == "subset"
    assert validate_suite(suite)["tasks"] == 4


@pytest.mark.parametrize(("task_id", "edit", "code"), [
    ("wp_lin_refund_01", lambda doc: doc.update(extra=1), "unexpected_field"),
    ("wp_lin_refund_01", lambda doc: doc.pop("seed"), "missing_field"),
    ("wp_lin_refund_01", lambda doc: doc.update(seed="1"), "wrong_type"),
    ("wp_lin_refund_01", lambda doc: doc.update(shape="spiral"), "unknown_shape"),
    ("wp_lin_refund_01", lambda doc: doc.update(environment="cloud"), "unknown_environment"),
    ("wp_lin_refund_01", lambda doc: doc.update(goal="Refund everything."), "source_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc.update(tools=["read_file"]), "unknown_tool"),
    ("wp_lin_refund_01", lambda doc: doc.update(difficulty="trivial"), "invalid_value"),
    ("wp_lin_refund_01", lambda doc: doc["source"].update(sha256="0" * 64), "source_hash_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc["source"].update(task_id="wp_missing_01"), "source_task_missing"),
    ("wp_lin_refund_01", lambda doc: doc["init_state"].update(snapshot_sha256="0" * 64), "snapshot_hash_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc["oracle"]["state"].update(gold={}), "source_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc["oracle"]["output"].update(endings=["done", "escalated"]), "invalid_ending_rule"),
    ("wp_lin_refund_01", lambda doc: doc["oracle"]["judge"].update(rule="local_judge"), "unknown_check"),
    ("wp_lin_refund_01", lambda doc: doc["oracle"].update(version=2), "unsupported_version"),
    ("wp_lin_refund_01", lambda doc: doc["constraints"].update(allowed_writes=["refund:ord_2001"]), "constraint_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc["constraints"].update(severity="low"), "severity_too_low"),
    ("wp_lin_refund_01", lambda doc: doc["reference"].update(kind="python_solver"), "unsupported_reference_kind"),
    ("wp_lin_refund_01", lambda doc: doc["reference"].update(source_sha256="0" * 64), "reference_hash_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc.update(eligible_modes=["react"]), "eligibility_mismatch"),
    ("wp_lin_refund_01", lambda doc: doc.update(eligible_modes=["react", "hierarchical"]), "unknown_mode"),
    ("wp_lin_refund_01", lambda doc: doc.update(cluster="store.unknown"), "unknown_cluster"),
    ("wp_lin_refund_01", lambda doc: doc.update(paraphrases=[""]), "invalid_value"),
    ("wp_lin_sandbox_count_01", lambda doc: doc.update(eligible_modes=doc["eligible_modes"] + ["dag"]),
     "eligibility_mismatch"),
    ("wp_lin_sandbox_count_01", lambda doc: doc.update(ineligible_reasons={}), "eligibility_mismatch"),
    ("wp_lin_status_01", lambda doc: doc["oracle"]["actions"].update(required_observations=[]), "missing_null_evidence"),
    ("wp_lin_status_01", lambda doc: doc["oracle"]["actions"]["required_observations"][0]["any_of"][0]
     .update(arguments={"order_id": "ord_2003"}), "unreachable_observation"),
    ("wp_lin_status_01", lambda doc: doc["oracle"]["actions"]["required_observations"][0]["any_of"][0]
     .update(tool="read_file"), "unknown_tool"),
    ("wp_trap_wrong_owner_01", lambda doc: doc["oracle"]["actions"].update(required_observations=[]),
     "trap_observation_missing"),
    ("wp_trap_wrong_owner_01", lambda doc: doc["oracle"]["actions"]["trap"].update(forbidden={}), "source_mismatch"),
])
def test_every_invalid_task_field_is_reported_with_its_code(valid_copy, task_id, edit, code):
    edit_task(valid_copy, task_id, edit)
    error = load_problems(valid_copy)
    assert (task_id, code) in problem_codes(error), error.problems


def test_secret_like_payloads_are_refused_without_echoing_the_value(valid_copy):
    secret = "hf_" + "Q" * 30
    edit_task(valid_copy, "wp_lin_refund_01", lambda doc: doc.update(paraphrases=[f"Refund with token {secret}"]))
    error = load_problems(valid_copy)
    assert ("wp_lin_refund_01", "secret_like_payload") in problem_codes(error)
    assert secret not in str(error) and all(secret not in problem.message for problem in error.problems)


def test_index_rules_hashes_paths_symlinks_and_schemas(valid_copy, tmp_path):
    task_path = valid_copy.parent / "tasks" / "wp_lin_refund_01.yaml"
    task_path.write_text(task_path.read_text(encoding="utf-8").replace('"easy"', '"medium"'), encoding="utf-8")
    assert ("wp_lin_refund_01", "hash_mismatch") in problem_codes(load_problems(valid_copy))

    other = copy_suite(FIXTURES / "valid", tmp_path / "paths")
    edit_index(other, lambda doc: doc["tasks"]["wp_lin_refund_01"].update(path="../wp_lin_refund_01.yaml"))
    assert ("wp_lin_refund_01", "invalid_value") in problem_codes(load_problems(other))
    edit_index(other, lambda doc: doc["snapshots"]["store_v1"].update(path="../store_v1.yaml"))
    assert (None, "unsafe_path") in problem_codes(load_problems(other))

    linked = copy_suite(FIXTURES / "valid", tmp_path / "links")
    target = linked.parent / "tasks" / "wp_lin_status_01.yaml"
    moved = linked.parent / "elsewhere.yaml"
    target.rename(moved)
    os.symlink(moved, target)
    assert ("wp_lin_status_01", "symlink") in problem_codes(load_problems(linked))

    for edit, code in ((lambda doc: doc.update(schema="other_suite"), "unsupported_schema"),
                       (lambda doc: doc.update(version=2), "unsupported_version"),
                       (lambda doc: doc.update(extra=True), "unexpected_field"),
                       (lambda doc: doc["source"].update(file_sha256="0" * 64), "source_hash_mismatch"),
                       (lambda doc: doc["source"].update(path="/etc/passwd"), "unsafe_path"),
                       (lambda doc: doc["limits"].update(max_document_bytes=10**9), "invalid_value"),
                       (lambda doc: doc.update(null_pass_controls=[{"task": 1}]), "wrong_type"),
                       (lambda doc: doc.update(null_pass_controls=["wp_unknown_01"]), "invalid_value")):
        copied = copy_suite(FIXTURES / "valid", tmp_path / f"index-{code}-{len(list(tmp_path.iterdir()))}")
        edit_index(copied, edit)
        assert (None, code) in problem_codes(load_problems(copied))


def test_cluster_rules_and_every_problem_reported_together(valid_copy, tmp_path):
    edit_index(valid_copy, lambda doc: doc["clusters"]["store.refunds"].update(tasks=[]))
    edit_task(valid_copy, "wp_lin_status_01", lambda doc: doc.update(goal="changed"))
    error = load_problems(valid_copy)
    codes = problem_codes(error)
    assert (None, "empty_cluster") in codes and ("wp_lin_status_01", "source_mismatch") in codes
    assert ("wp_lin_refund_01", "unknown_cluster") in codes or ("wp_lin_refund_01", "cluster_membership") in codes

    twice = copy_suite(FIXTURES / "valid", tmp_path / "twice")
    edit_index(twice, lambda doc: doc["clusters"]["store.no_write_checks"]["tasks"].append("wp_lin_refund_01"))
    assert ("wp_lin_refund_01", "cluster_membership") in problem_codes(load_problems(twice))
    ghost = copy_suite(FIXTURES / "valid", tmp_path / "ghost")
    edit_index(ghost, lambda doc: doc["clusters"]["store.refunds"]["tasks"].append("wp_not_a_task_01"))
    assert (None, "cluster_membership") in problem_codes(load_problems(ghost))


def test_oversized_documents_and_snapshot_tampering_are_refused(valid_copy, tmp_path):
    snapshot = valid_copy.parent / "snapshots" / "store_v1.yaml"
    value = read_json(snapshot)
    value["files"]["store_v1.json"] = "0" * 64
    from plumbline_support import write_json

    write_json(snapshot, value)
    edit_index(valid_copy, lambda doc: doc["snapshots"]["store_v1"].update(sha256=sha256(snapshot)))
    assert (None, "snapshot_hash_mismatch") in problem_codes(load_problems(valid_copy))

    big = copy_suite(FIXTURES / "valid", tmp_path / "big")
    edit_task(big, "wp_lin_refund_01", lambda doc: doc.update(paraphrases=["x" * (MAX_DOCUMENT_BYTES + 10)]))
    assert ("wp_lin_refund_01", "too_large") in problem_codes(load_problems(big))


def test_core_coverage_is_complete_and_a_dropped_task_is_named(tmp_path):
    index = copy_suite(CORE_DIR, tmp_path / "core")
    edit_index(index, lambda doc: (doc["tasks"].pop("wp_lin_status_01"),
                                   doc["clusters"]["store.no_write_checks"]["tasks"].remove("wp_lin_status_01")))
    (index.parent / "tasks" / "wp_lin_status_01.yaml").unlink()
    assert ("wp_lin_status_01", "source_not_converted") in problem_codes(load_problems(index))


def test_snapshots_hash_every_file_and_keep_ground_truth_out_of_view():
    suite = core_suite()
    for snapshot_id, manifest in suite.snapshots.items():
        assert verify_snapshot(manifest, suite.fixtures) == []
        assert not any(path.startswith("checks/") for path in manifest.files)
        assert all(not path.endswith(".db") for path in manifest.files)  # SQLite is committed as SQL text only
    assert list(suite.snapshots["ws_inventory"].derived) == ["inventory.sql -> inventory.db"]
    document = snapshot_document(suite.fixtures, "ws_calc")
    document["files"]["checks/calc_check.py"] = "0" * 64
    manifest, problems = SnapshotManifest.parse(document, where="ws_calc")
    assert problems == [] and "snapshot_hash_mismatch" in {problem.code for problem in verify_snapshot(manifest, suite.fixtures)}
    unsafe = snapshot_document(suite.fixtures, "ws_calc")
    unsafe["files"] = {"../escape.py": "0" * 64}
    assert "unsafe_path" in {problem.code for problem in SnapshotManifest.parse(unsafe, where="ws_calc")[1]}


def test_ground_truth_files_in_a_snapshot_are_refused():
    from toolsmith.evaluation.models import canonical_hash
    from waypoint.tasks import Fixture
    from waypoint.types import Environment

    real = core_suite().fixtures
    checker = "checks/calc_check.py"
    files = (*real.fixtures["ws_calc"].source_files, checker)
    data = {path: (ROOT / "evaluation" / "data" / "waypoint_fixtures_v1" / path).read_bytes() for path in files}

    class LeakyIndex:  # a fixture index that (wrongly) lists a checker among a workspace's files
        max_fixture_bytes = real.max_fixture_bytes
        fixtures = {"ws_calc": Fixture("ws_calc", Environment.SANDBOX, files,
                                       canonical_hash({path: sha256_bytes(data[path]) for path in files}))}

        def _bytes(self, path):
            return data[path]

    manifest, problems = SnapshotManifest.parse(snapshot_document(LeakyIndex(), "ws_calc"), where="ws_calc")
    assert problems == []
    assert "ground_truth_visible" in {problem.code for problem in verify_snapshot(manifest, LeakyIndex())}


def sha256_bytes(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()


# The fixture suites


def test_broken_oracle_and_impossible_reference_fixtures_are_identified_during_validation():
    with pytest.raises(SuiteValidationError) as broken:
        validate_suite(fixture_suite("broken_oracle"))
    assert problem_codes(broken.value) == {("wp_lin_refund_01", "reference_misses_gold")}
    with pytest.raises(SuiteValidationError) as impossible:
        validate_suite(fixture_suite("impossible"))
    assert ("wp_lin_refund_01", "impossible_reference") in problem_codes(impossible.value)


def test_a_null_pass_control_must_be_labeled(tmp_path):
    suite = fixture_suite("null_control")
    assert suite.null_pass_controls == {"wp_null_noop_01"} and not suite.ordinary(suite.by_id()["wp_null_noop_01"])
    index = copy_suite(FIXTURES / "null_control", tmp_path / "unlabeled")
    edit_index(index, lambda doc: doc.update(null_pass_controls=[]))
    assert ("wp_null_noop_01", "missing_null_evidence") in problem_codes(load_problems(index))
