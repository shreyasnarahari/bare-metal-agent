"""Part 3 performance gate: Telltale raw-sample statistics, the approved-SLO predicate, task goodput (never server
request goodput) and Day 9 non-inferiority, with every missing, unapproved or incompatible input kept as not_run."""

from __future__ import annotations

import json

import pytest
from telltale.slo import load_slo

from keystone.eval.part3 import control_declaration, control_slo, identities, synthetic_records, timing_inputs
from keystone.release.declaration import ReleaseDeclaration
from keystone.release.performance import (
    MISSING_DAY9,
    _non_inferior,
    mark_goodput,
    performance_gate,
    phase_record,
    slo_checks,
    timing_record,
)
from keystone_support import suite

SLO = control_slo(load_slo())
DECLARATION, _ = control_declaration(ReleaseDeclaration.load(), SLO)
IDS = DECLARATION.task_ids()["development"][:12]


def arms(*, candidate_scale=1.0, day9_scale=1.1, candidate_failures=()):
    base = synthetic_records(suite(), IDS, arm="toolsmith-only", trials=[0, 1, 2])
    cand = synthetic_records(suite(), IDS, arm="keystone", trials=[0, 1, 2],
                             outcome={(task, trial): "failure" for task in candidate_failures for trial in range(3)})
    rows_c, phases_c = timing_inputs(cand, slo=SLO, wall=600.0, phase="light/repetition-0", scale=candidate_scale)
    rows_9, phases_9 = timing_inputs(base, slo=SLO, wall=600.0, phase="light/repetition-0", scale=day9_scale)
    return rows_c, phases_c, rows_9, phases_9


def gate(rows_c, phases_c, rows_9, phases_9, *, slo=SLO, ids=None):
    return performance_gate(rows_c, phases_c, day9_rows=rows_9, day9_phases=phases_9,
                            identities=ids or identities(comparator="day9"), declaration=DECLARATION, slo=slo)


def test_a_timing_row_keeps_raw_samples_and_never_counts_non_agent_outcomes():
    record = synthetic_records(suite(), IDS[:1], arm="keystone", trials=[0], outcome={(IDS[0], 0): "did_not_fit"})[0]
    row = timing_record(record, load="light", phase="p", task_wall_s=None, ttft_s=[0.1, 0.2])
    assert row["status"] == "did_not_fit" and row["success"] is None and row["exclusion"].startswith("did_not_fit:")
    assert row["samples"]["ttft_s"] == [0.1, 0.2] and row["key"]["condition_id"] == "clean"


def test_an_unapproved_slo_is_not_run_and_a_missing_day9_record_is_not_run():
    rows_c, phases_c, rows_9, phases_9 = arms()
    unapproved = gate(rows_c, phases_c, rows_9, phases_9, slo=load_slo())
    assert unapproved["status"] == "not_run:slo_not_approved" and unapproved["descriptive"]["label"] == \
        "descriptive_only_not_an_improvement"
    missing = performance_gate(rows_c, phases_c, day9_rows=None, day9_phases=None, identities=None,
                               declaration=DECLARATION, slo=SLO)
    assert missing["status"] == MISSING_DAY9 and missing["slo_checks"]["task_wall_p95_s"]["status"] == "target_met"
    assert "goodput" not in missing  # standalone latency is descriptive, never an improvement


def test_a_never_paired_or_undeclared_difference_is_incompatible():
    rows_c, phases_c, rows_9, phases_9 = arms()
    pair = identities(comparator="day9")
    gpu = gate(rows_c, phases_c, rows_9, phases_9, ids={**pair, "candidate": {**pair["candidate"], "engine": "vllm"}})
    assert gpu["status"] == "incompatible:engine"
    same = gate(rows_c, phases_c, rows_9, phases_9, ids={"day9": pair["day9"], "candidate": pair["day9"]})
    assert same["status"] == "not_run:candidate_equals_baseline"


def test_goodput_non_inferiority_and_slo_checks_drive_the_status():
    rows_c, phases_c, rows_9, phases_9 = arms()
    result = gate(rows_c, phases_c, rows_9, phases_9)
    assert result["status"] == "accepted" and result["goodput"]["decision"] == "non_inferior"
    assert result["server_request_goodput"] is None and result["goodput"]["unit"] == "correct_tasks_per_hour"
    worse = arms(candidate_failures=IDS[:6])
    regressed = gate(*worse)
    assert regressed["status"] == "regression" and "regression:goodput_below_day9_margin" in regressed["reasons"]
    slow = arms(candidate_scale=5.0)
    missed = gate(*slow)
    assert "regression:slo:task_wall_p95_s" in missed["reasons"] and missed["status"] == "regression"


def test_percentiles_pool_raw_samples_instead_of_averaging_window_percentiles():
    rows = [{"timing_exclusion": None, "exclusion": None, "task_wall_s": value, "samples": {"ttft_s": []}}
            for value in [1.0] * 19 + [100.0]]
    checks = slo_checks(rows, SLO)
    # nearest-rank p95 of 20 pooled samples is the 19th value (1.0); an average of two window p95s would not be
    assert checks["task_wall_p95_s"]["value"] == 1.0 and checks["ttft_p95_ms"]["status"] == "insufficient_evidence"


def test_a_zero_baseline_is_null_never_infinite_and_ties_are_inconclusive():
    assert _non_inferior({"null_reason": "zero_baseline", "interval": None}, 0.05) == "inconclusive"
    assert _non_inferior({"null_reason": None, "interval": [-0.03, 0.2]}, 0.05) == "non_inferior"
    assert _non_inferior({"null_reason": None, "interval": [-0.3, -0.1]}, 0.05) == "regression"
    assert _non_inferior({"null_reason": None, "interval": [-0.2, 0.1]}, 0.05) == "inconclusive"
    record = synthetic_records(suite(), IDS[:2], arm="keystone", trials=[0])
    rows = mark_goodput([timing_record(item, load="light", phase="p", task_wall_s=5.0, ttft_s=[0.1], tpot_s=[0.01])
                         for item in record], SLO)
    phase = phase_record(rows, phase="p", load="light", wall_s=None, slo=SLO)
    assert phase["status"] == "insufficient_evidence:whole_phase_wall_time" and phase["slo_good"] is None
    good = phase_record(rows, phase="p", load="light", wall_s=120.0, slo=SLO)
    assert good["raw"]["slo_passing"] == 2 and good["value"] == pytest.approx(60.0)  # 60 * 2 / 2 minutes


# TTFT/TPOT capture through the real Toolsmith streaming path


def keystone_tools(tmp_path):
    from keystone_support import graph

    return graph(tmp_path).registry


def test_the_grammar_view_compiles_under_toolsmith_while_steadyhand_still_enforces_the_full_schema(tmp_path):
    from toolsmith.grammar import GBNFCompiler, SchemaNotSupportedError
    from toolsmith.registry import Tool

    from keystone.runtime import GRAMMAR_VIEW_KEYWORDS, grammar_view

    registry = keystone_tools(tmp_path)
    schemas = registry.schemas()

    def tools(items):
        return [Tool(name=item["function"]["name"], description=item["function"].get("description", ""),
                     parameters=item["function"]["parameters"]) for item in items]

    with pytest.raises(SchemaNotSupportedError):
        GBNFCompiler().compile_tools(tools(schemas))  # the full registry schemas are outside Toolsmith's subset
    view = grammar_view(schemas)
    assert GBNFCompiler().compile_tools(tools(view)) is not None and grammar_view(schemas) == view
    query = view[[item["function"]["name"] for item in view].index("kb_search")]["function"]["parameters"]["properties"]
    assert query["query"] == {"type": "string", "description": "Constraints: minLength 2, maxLength 200"}
    def keywords(node):  # schema keywords only (``logs_grep`` has a property literally named ``pattern``)
        if isinstance(node, dict):
            found = set(node) - {"properties"}
            for name, item in node.items():
                found |= set().union(*(keywords(sub) for sub in item.values())) if name == "properties" else keywords(item)
            return found
        return set().union(*(keywords(item) for item in node)) if isinstance(node, list) else set()

    used = set().union(*(keywords(item["function"]["parameters"]) for item in view))
    assert not used & set(GRAMMAR_VIEW_KEYWORDS) and {"pattern", "minLength"} <= set().union(
        *(keywords(item["function"]["parameters"]) for item in schemas))
    assert set(GRAMMAR_VIEW_KEYWORDS) >= {"pattern", "minLength", "maxLength", "minimum", "maximum", "maxItems",
                                          "uniqueItems"}
    assert schemas[0]["function"]["parameters"] != view[0]["function"]["parameters"]  # the registry is unchanged
    assert list(registry.validator("kb_search").iter_errors({"query": "x"}))  # still refused by Steadyhand


def test_a_streaming_request_records_client_ttft_and_llama_tpot_per_attempt():
    from keystone.eval.part3 import StreamingReferenceFactory
    from keystone.eval.runner import TimedClient
    from keystone.runtime import TOOL_SCHEMA_VIEW
    from keystone_support import suite

    task = suite().by_id()["ks_kb_vpn_token_01"]

    class Key:
        seed = 7

    sink = []
    client = TimedClient(StreamingReferenceFactory()(task, "triage", Key()), sink, stage="triage", label="triage")
    turn = client.complete([{"role": "user", "content": "help"}], [])
    assert turn.kind.value in ("tool_calls", "text") and client.settings()["tool_schema_view"] == TOOL_SCHEMA_VIEW
    attempt = sink[0]["attempts"][0]
    assert sink[0]["generation_path"] == "buffered_stream" and attempt["measurement_path"] == "buffered_stream"
    assert attempt["ttft_ms"] is not None and attempt["tpot_ms"] == pytest.approx(0.75)  # fake: 18 ms / 24 tokens
    plain = []
    TimedClient(StreamingReferenceFactory(generation_path="non_streaming")(task, "triage", Key()), plain,
                stage="triage", label="triage").complete([{"role": "user", "content": "help"}], [])
    assert plain[0]["attempts"][0]["ttft_ms"] is None and plain[0]["attempts"][0]["measurement_path"] == "unavailable"


def test_unit_timing_needs_ttft_and_tpot_on_every_request(tmp_path):
    from keystone.eval.metrics import unit_timing

    record = {"unit_id": "ksu_000000000000000000000001", "stages": []}
    unit = tmp_path / "units" / record["unit_id"]
    unit.mkdir(parents=True)
    good = {"measurement_path": "buffered_stream", "ttft_ms": 120.0, "tpot_ms": 30.0}

    def sidecar(**value):
        (unit / "timing.json").write_text(json.dumps({"version": 2, "wall_s": 4.0, "resumed": False, **value}))
        return unit_timing(tmp_path, record)

    assert unit_timing(tmp_path, record)["timing_exclusion"] == "insufficient_evidence:missing_timing_sidecar"
    measured = sidecar(requests=[{"attempts": [good, good]}, {"attempts": [good]}])
    assert measured["ttft_s"] == [0.12] * 3 and measured["tpot_s"] == [0.03] * 3 and measured["timing_exclusion"] is None
    assert measured["ttft_status"] == "measured:buffered_stream" and measured["task_wall_s"] == 4.0
    partial = sidecar(requests=[{"attempts": [good]}, {"attempts": [{**good, "tpot_ms": None}]}])
    assert partial["timing_exclusion"] == "insufficient_evidence:missing_request_timing"
    assert partial["ttft_status"] == "incomplete:1_of_2_requests_without_ttft_or_tpot"
    failed = sidecar(requests=[{"attempts": []}])  # a request that never produced an attempt
    assert failed["timing_exclusion"] == "insufficient_evidence:missing_request_timing"
    assert sidecar()["ttft_status"] == "unavailable:sidecar_without_requests"  # a version 1 sidecar
    assert sidecar(requests=[{"attempts": [good]}], resumed=True)["timing_exclusion"] == "resumed_unit"


def test_missing_request_timing_is_insufficient_evidence_never_a_goodput_regression():
    rows_c, phases_c, rows_9, phases_9 = arms()
    stripped = [{**row, "timing_exclusion": "insufficient_evidence:missing_request_timing"} for row in rows_c]
    result = gate(stripped, phases_c, rows_9, phases_9)
    assert result["status"] == "insufficient_evidence" and "goodput" not in result
    assert result["reasons"] == [f"insufficient_evidence:missing_request_timing:candidate:{len(rows_c)}"]
    one_side = gate(rows_c, phases_c, [{**row, "timing_exclusion": "insufficient_evidence:missing_request_timing"}
                                       for row in rows_9[:1]] + rows_9[1:], phases_9)
    assert one_side["reasons"] == ["insufficient_evidence:missing_request_timing:day9:1"]
    pair = identities(comparator="day9")
    other_path = gate(rows_c, phases_c, rows_9, phases_9,
                      ids={**pair, "day9": {**pair["day9"], "generation_path": "non_streaming"}})
    assert other_path["status"] == "incompatible:generation_path"
