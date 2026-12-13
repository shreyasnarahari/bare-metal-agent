"""SLO: the strict pre-registered declaration, digest/approval rules, thresholds and directions, the per-task predicate,
goodput arithmetic with exact numerator/denominator/exclusions, and missing approval. Targets are never results."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from telltale.eval.contract_gate import approved_copy
from telltale.slo import (
    NOT_APPROVED,
    SLO_PATH,
    THRESHOLDS,
    SLOConfig,
    SLOError,
    TaskObservation,
    check_document,
    content_sha256,
    goodput,
    load_slo,
    meets_slo,
    p95,
)
from telltale.types import TelltaleError

VALUES = {"ttft_p95_ms": 500.0, "tpot_p95_ms": 50.0, "task_wall_p95_s": 30.0, "guard_added_p95_ms": 80.0}


def document():
    return json.loads(SLO_PATH.read_text(encoding="utf-8"))


def approved(values=VALUES):
    clone = approved_copy(document(), dict(values))
    return SLOConfig(clone, content_sha256(clone), "0" * 64)


def test_the_committed_slo_is_json_subset_yaml_pre_registered_and_unapproved():
    text = SLO_PATH.read_text(encoding="utf-8")
    assert json.loads(text) == document()
    slo = load_slo()
    assert slo.slo_id == "telltale_slo_v1" and slo.document["status"] == "pre_registered_targets_only"
    assert set(slo.thresholds) == set(THRESHOLDS) and all(value is None for value in slo.thresholds.values())
    assert not slo.complete and not slo.approved and slo.scoring_status() == NOT_APPROVED
    assert slo.identity()["sha256"] == content_sha256(slo.document) and len(slo.file_sha256) == 64
    targets = slo.document["targets"]
    assert (targets["attributed_wall_fraction_min"], targets["tracing_overhead_median_max"],
            targets["tracing_sampling"], targets["guard_p95_per_step_ms_max"], targets["goodput_ratio_min"]) == (
        0.95, 0.01, 1.0, 80, 1.5)
    assert "no paired pass^1 regression" in targets["pass1_regression"]
    placeholders = slo.document["external_placeholders"]
    assert placeholders["status"] == "brief_example_not_selected"
    assert (placeholders["server_ttft_ms"], placeholders["server_tpot_ms"]) == (800, 60)
    assert slo.document["goodput"]["formula"] == "60 * correct_tasks_meeting_every_applicable_SLO / whole_phase_minutes"
    assert slo.document["population"]["evidence"] == "live"


def test_missing_approval_refuses_scoring_and_a_null_threshold_never_passes():
    slo = load_slo()
    result = goodput([TaskObservation("t", "passed", True, (1.0,), (1.0,), 1.0)], slo, whole_phase_wall_s=60.0)
    assert result == {"status": NOT_APPROVED, "value": None, "slo": slo.identity()}
    with pytest.raises(TelltaleError) as error:
        meets_slo(TaskObservation("t", "passed", True, (1.0,), (1.0,), 1.0), slo)
    assert error.value.reason_code == NOT_APPROVED and "null thresholds" in str(error.value)
    # Approving a digest without filling every threshold is still unapproved.
    clone = document()
    clone["approval"]["approved_sha256"] = content_sha256(clone)
    assert not SLOConfig(clone, content_sha256(clone), "0" * 64).approved


def test_the_digest_excludes_only_the_approval_block_and_a_stale_approval_is_refused():
    slo = approved()
    assert slo.approved and slo.scoring_status() == "approved"
    renamed = copy.deepcopy(dict(slo.document))
    renamed["approval"]["approved_by"] = "someone else"
    assert content_sha256(renamed) == slo.sha256
    changed = copy.deepcopy(dict(slo.document))
    changed["thresholds"]["task_wall_p95_s"]["value"] = 31.0
    assert content_sha256(changed) != slo.sha256
    assert not SLOConfig(changed, content_sha256(changed), "0" * 64).approved


@pytest.mark.parametrize("mutate, field", [
    (lambda d: d.update(extra=1), "slo"),
    (lambda d: d.pop("loads"), "slo"),
    (lambda d: d.update(schema_version=2), "schema_version"),
    (lambda d: d.update(status="results"), "status"),
    (lambda d: d["thresholds"]["ttft_p95_ms"].update(unit="s"), "thresholds/ttft_p95_ms/unit"),
    (lambda d: d["thresholds"]["tpot_p95_ms"].update(scope="whole_task"), "thresholds/tpot_p95_ms/scope"),
    (lambda d: d["thresholds"]["task_wall_p95_s"].update(direction="at_least"), "thresholds/task_wall_p95_s/direction"),
    (lambda d: d["thresholds"]["guard_added_p95_ms"].update(applies_when="always"),
     "thresholds/guard_added_p95_ms/applies_when"),
    (lambda d: d["thresholds"]["ttft_p95_ms"].update(value=0), "thresholds/ttft_p95_ms/value"),
    (lambda d: d["thresholds"]["ttft_p95_ms"].update(value=-1), "thresholds/ttft_p95_ms/value"),
    (lambda d: d["thresholds"]["ttft_p95_ms"].update(value=math.inf), "thresholds/ttft_p95_ms/value"),
    (lambda d: d["thresholds"]["ttft_p95_ms"].update(value=True), "thresholds/ttft_p95_ms/value"),
    (lambda d: d["goodput"].update(formula="tasks per minute"), "goodput/formula"),
    (lambda d: d["goodput"].update(server_request_goodput="substitute"), "goodput/server_request_goodput"),
    (lambda d: d["targets"].update(tracing_sampling=0.1), "targets/tracing_sampling"),
    (lambda d: d["external_placeholders"].update(status="selected"), "external_placeholders"),
    (lambda d: d["approval"].update(approved_sha256="abc"), "approval/approved_sha256"),
    (lambda d: d["population"].update(evidence="cpu_control"), "population/evidence"),
    (lambda d: d["loads"].append(dict(d["loads"][0])), "loads"),
    (lambda d: d.update(seeds=[]), "seeds"),
    (lambda d: d["confidence"].update(level=1.5), "confidence/level"),
])
def test_every_malformed_document_is_refused_naming_the_field(mutate, field):
    value = document()
    mutate(value)
    with pytest.raises(SLOError) as error:
        check_document(value)
    assert error.value.field == field


def test_a_non_json_slo_file_is_refused(tmp_path):
    path = tmp_path / "slo.yaml"
    path.write_text("schema_version: 1\n", encoding="utf-8")
    with pytest.raises(SLOError, match="strict JSON-subset YAML"):
        load_slo(path)


def test_nearest_rank_p95():
    assert p95([]) is None
    assert p95([5.0]) == 5.0
    assert p95(list(range(1, 21))) == 19
    assert p95(list(range(1, 101))) == 95


def test_the_per_task_predicate_uses_each_applicable_threshold_and_never_passes_missing_samples():
    slo = approved()
    ok = TaskObservation("t", "passed", True, ttft_ms=(100.0, 500.0), tpot_ms=(50.0,), wall_s=30.0)
    assert meets_slo(ok, slo) == (True, None)
    assert meets_slo(TaskObservation("t", "passed", True, (501.0,), (1.0,), 1.0), slo) == (False, "failed:slo_ttft_p95_ms")
    assert meets_slo(TaskObservation("t", "passed", True, (1.0,), (50.5,), 1.0), slo) == (False, "failed:slo_tpot_p95_ms")
    assert meets_slo(TaskObservation("t", "passed", True, (1.0,), (1.0,), 30.5), slo) == (False,
                                                                                         "failed:slo_task_wall_p95_s")
    # The guard threshold applies only when guards ran.
    guarded = TaskObservation("t", "passed", True, (1.0,), (1.0,), 1.0, guard_added_ms=(90.0,), guards_enabled=True)
    assert meets_slo(guarded, slo) == (False, "failed:slo_guard_added_p95_ms")
    unguarded = TaskObservation("t", "passed", True, (1.0,), (1.0,), 1.0, guard_added_ms=(), guards_enabled=False)
    assert meets_slo(unguarded, slo) == (True, None)
    for missing in (TaskObservation("t", "passed", True, (), (1.0,), 1.0),
                    TaskObservation("t", "passed", True, (1.0,), (), 1.0),
                    TaskObservation("t", "passed", True, (1.0,), (1.0,), None),
                    TaskObservation("t", "passed", True, (1.0,), (1.0,), 1.0, guards_enabled=True)):
        assert meets_slo(missing, slo) == (None, "insufficient_evidence:missing_telemetry")


def test_goodput_arithmetic_keeps_numerator_denominator_exclusions_and_whole_phase_wall_time():
    slo = approved()
    tasks = [
        TaskObservation("pass_fast", "passed", True, (100.0,), (10.0,), 5.0),
        TaskObservation("pass_slow", "passed", True, (900.0,), (10.0,), 5.0),
        TaskObservation("wrong", "failed", False, (100.0,), (10.0,), 5.0),
        TaskObservation("setup", "setup_failure", False, (100.0,), (10.0,), 5.0),
        TaskObservation("no_ttft", "passed", True, (), (10.0,), 5.0),
        TaskObservation("infra", "infrastructure", None),
        TaskObservation("dropped", "telemetry_dropped", None),
        TaskObservation("unknown", "not_run", None),
        TaskObservation("warm", "passed", True, (1.0,), (1.0,), 1.0, warmup=True),
    ]
    result = goodput(tasks, slo, whole_phase_wall_s=240.0)
    assert result["status"] == "computed" and result["unit"] == "correct_tasks_per_hour"
    assert result["numerator"] == 1
    assert result["eligible_task_ids"] == ["pass_fast", "pass_slow", "wrong", "setup"]
    assert result["denominator"] == 4
    assert result["whole_phase_minutes"] == 4.0 and result["value"] == 15.0  # 60 * 1 / 4 minutes
    assert {item["task_id"]: item["reason"] for item in result["excluded"]} == {
        "no_ttft": "insufficient_evidence:missing_telemetry", "infra": "infrastructure",
        "dropped": "telemetry_dropped", "unknown": "not_run", "warm": "excluded:warmup"}
    assert result["server_request_goodput"] is None and result["slo"]["approved"] is True
    with pytest.raises(SLOError):
        goodput(tasks, slo, whole_phase_wall_s=0.0)


def test_the_slo_file_path_is_the_repository_data_file():
    assert SLO_PATH == Path(__file__).resolve().parents[1] / "evaluation" / "data" / "telltale_slo_v1.yaml"
