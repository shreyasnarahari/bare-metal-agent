"""BFCL V4 adapter: the driver's pure translation helpers, units and tasks, the official-verdict classes, model-free
recomputation, the stand-in end-to-end path, and (when the pinned environment is available) the real upstream flow.

CPU tests use author-written stand-in rows and a stand-in driver speaking the real IPC (plumbing evidence only). The
integration tests run ``bfcl_driver.py`` in an isolated ``bfcl-eval==2026.3.23`` interpreter named by
``PLUMBLINE_BFCL_PYTHON``; they make no model or network call (ground-truth replay, null, and a scripted broker)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from plumbline.eval.bfcl import (
    AGENT_ERROR_TYPES,
    PublicUnitSpec,
    bfcl_task,
    bfcl_units,
    call_strings,
    classify_bfcl,
    native_calls,
    recompute_agentic,
    recompute_bfcl,
    recompute_multi_turn,
    standardize,
)
from plumbline.eval.datasets import bfcl_manifest
from plumbline_public_support import BFCL_ROOT, PROFILE, ROOT, broker, fixture_lock, small_runtime, standin_fleet

DRIVER = ROOT / "src" / "plumbline" / "eval" / "drivers" / "bfcl_driver.py"


def driver_module():
    spec = importlib.util.spec_from_file_location("plumbline_bfcl_driver_under_test", DRIVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest(**options):
    return bfcl_manifest(BFCL_ROOT, fixture_lock(), **{"per_category": 2, "per_memory_scenario": 1, "trials": 2,
                                                       "memory_backends": ("kv", "vector"), "lock_digest": "0" * 64,
                                                       **options})


def test_the_driver_imports_no_upstream_or_core_code_at_module_level():
    source = DRIVER.read_text(encoding="utf-8")
    header = source.split("\nclass DriverInfrastructure", 1)[0]
    assert "import bfcl_eval" not in header and "plumbline" not in header.split('"""', 2)[2]
    assert "client.completions" not in source and "spin_up_local_server(" not in source.replace(
        "``spin_up_local_server`` is never called", "")
    assert "eval(" not in source.replace("literal_eval(", "").replace("_eval", "").replace("eval_checker", "")


def test_native_calls_translate_to_bfcl_call_strings_with_a_strict_declared_name_check():
    driver = driver_module()
    calls = [{"name": "add", "arguments": {"a": 1, "b": 2}}, {"name": "mean", "arguments": {"numbers": [1.0, 2.5]}}]
    declared = {"add", "mean"}
    expected = ["add(a=1,b=2)", "mean(numbers=[1.0, 2.5])"]
    assert driver.function_call_strings(calls, declared) == expected == call_strings(calls, declared)
    for bad in ([{"name": "os_system", "arguments": {}}], [{"name": "add", "arguments": {"a": float("nan")}}]):
        with pytest.raises(ValueError):
            driver.function_call_strings(bad, declared)
    for text in ("__import__('os')", "add(*x)", "add(a=open('f'))", "add(1, 2)", "x.add(a=1)"):
        with pytest.raises((ValueError, SyntaxError)):
            driver.strict_call(text, declared)
    text = driver.model_responses_text(calls, None)
    assert driver.native_calls(text) == calls == native_calls(text)
    assert driver.model_responses_text([], "The answer is Ada.") == "The answer is Ada."  # plain text, as upstream keeps it
    assert driver.native_calls("The answer is Ada.") == [] and driver.native_calls('{"answer": 1}') == []


def test_ground_truth_positional_arguments_bind_by_the_mock_methods_real_signature():
    driver = driver_module()

    class Files:
        def sort(self, file_name: str, reverse: bool = False):  # noqa: D401 - a stand-in mock method
            return file_name

    name, args, kwargs = driver.parse_ground_truth("sort('final_report.pdf')")
    assert (name, args, kwargs) == ("sort", ["final_report.pdf"], {})
    assert driver.bind_arguments(Files.sort, args, kwargs) == {"file_name": "final_report.pdf"}
    with pytest.raises(ValueError):
        driver.parse_ground_truth("files.sort('x')")


def test_canonical_state_is_deterministic_and_value_complete():
    driver = driver_module()

    class Node:
        def __init__(self):
            self.name, self.children, self._private = "root", {"b": 2, "a": (1, {3})}, "hidden"

    one, two = driver.instance_state(Node()), driver.instance_state(Node())
    assert one == two and "_private" not in json.dumps(one)
    assert list(one["children"]) == ["a", "b"] and one["children"]["a"] == {"__tuple__": [1, {"__set__": [3]}]}
    assert driver.canon(float("nan")) == {"__float__": "nan"}


def test_units_group_memory_items_by_scenario_and_tasks_carry_no_secret_or_endpoint(tmp_path):
    value = manifest()
    units = bfcl_units(value, profile=PROFILE, configuration_sha256="c" * 64, controls=(None, "reference", "null"))
    memory = [unit for unit in units if unit.unit_key.startswith("memory_")]
    assert {unit.unit_key for unit in memory} == {"memory_kv/customer", "memory_kv/student", "memory_vector/customer",
                                                  "memory_vector/student"}
    assert not any(unit.control == "reference" for unit in memory)  # needs the prerequisite writes: listed, not run
    assert [unit.trial for unit in units if unit.unit_key == "multi_turn_base_0" and unit.control is None] == [1, 2]
    assert len({unit.unit_id for unit in units}) == len(units) and {unit.seed for unit in units} == {1, 2}
    multi = next(unit for unit in units if unit.unit_key == "multi_turn_base_0" and unit.control is None)
    task = bfcl_task(multi, value, attempt_dir=tmp_path / "a01", model_profile=PROFILE,
                     sampling={"temperature": 0.0, "max_tokens": 512})
    assert task == {"control": None, "model_profile": PROFILE, "sampling": {"temperature": 0.0, "max_tokens": 512, "seed": 1},
                    "evidence_path": str(tmp_path / "a01" / "evidence.json"), "workspace": str(tmp_path / "a01" / "workspace"),
                    "kind": "multi_turn", "category": "multi_turn_base", "entry_id": "multi_turn_base_0"}
    chain = next(unit for unit in memory if unit.unit_key == "memory_vector/customer")
    task = bfcl_task(chain, value, attempt_dir=tmp_path / "a01", model_profile=PROFILE, sampling={},
                     embedding={"model_dir": "/cache/minilm", "threads": 2, "batch_size": 64})
    assert task["kind"] == "memory_chain" and task["backend"] == "vector" and task["embedding"]["threads"] == 2
    assert task["depends_on"] == ["memory_vector_prereq_0-customer-0", "memory_vector_prereq_1-customer-1"]
    assert "http" not in json.dumps(task) and "KEY" not in json.dumps(task)


def unit(control=None, items=("multi_turn_base_0",)):
    return PublicUnitSpec("bfcl", items[0], tuple(items), 1, 1, control, PROFILE, "m" * 64, "c" * 64)


def test_the_official_verdict_maps_to_agent_harness_ineligible_and_control_classes():
    ok = {"kind": "multi_turn", "official": {"valid": True, "error_type": None}, "invalid_outputs": 0}
    assert classify_bfcl(unit(), {"status": "completed"}, ok)["items"][0]["status"] == "passed"
    for error in AGENT_ERROR_TYPES[:4]:
        row = classify_bfcl(unit(), {}, {**ok, "official": {"valid": False, "error_type": error}})["items"][0]
        assert (row["status"], row["reason"]) == ("failed", error)
    assert classify_bfcl(unit(), {}, {**ok, "official": {"valid": False, "error_type": "multi_turn:inference_error"}}
                         )["items"][0]["status"] == "harness_failure"
    assert classify_bfcl(unit(), {"status": "driver_error", "error": {"code": "constraint_unsupported"}}, None
                         )["items"][0]["reason"] == "ineligible:constraint_unsupported"
    for code in ("profile_not_allowed", "unrecorded_request", "harness_exception"):
        assert classify_bfcl(unit(), {"status": "driver_error", "error": {"code": code}}, None)["items"][0]["status"] == \
            "harness_failure"
    assert classify_bfcl(unit("reference"), {}, {**ok, "official": {"valid": False, "error_type": "x"}}
                         )["items"][0]["reason"] == "reference_fails:x"
    assert classify_bfcl(unit("null"), {}, ok)["items"][0]["reason"] == "null_passes"
    chain = {"kind": "memory_chain", "items": [{"item_id": "memory_kv_0-customer-0", "official": {"valid": True}},
                                               {"item_id": "memory_kv_1-customer-1", "status": "harness_failure",
                                                "reason": "memory_answer_not_found"}]}
    rows = classify_bfcl(unit(items=("memory_kv_0-customer-0", "memory_kv_1-customer-1")), {}, chain)["items"]
    assert [row["status"] for row in rows] == ["passed", "harness_failure"]
    misaligned = classify_bfcl(unit(items=("memory_kv_0-customer-0",)), {},
                               {"kind": "memory_chain", "status": "harness_failure", "reason": "prerequisite_alignment"})
    assert misaligned["items"][0]["reason"] == "harness:prerequisite_alignment"


def test_recomputation_matches_upstream_semantics_and_detects_tampering():
    calls = [{"name": "add", "arguments": {"a": 1, "b": 2}}]
    text = json.dumps({"plumbline_native_calls": calls, "content": None})
    step = {"response": text, "decoded": {"calls": ["add(a=1,b=2)"], "error": None}}
    state = {"MathAPI": {"history": ["add(a=1,b=2)"]}}
    evidence = {"kind": "multi_turn", "entry_id": "e", "declared_functions": ["add"], "ground_truth": [["add(a=1, b=2)"]],
                "turns": [[step, {"response": "Done.", "decoded": {"calls": [], "error": None}}]],
                "taps": [{"kind": "state", "valid": True, "model": state, "ground_truth": state},
                         {"kind": "response", "valid": True, "model": ["3"], "ground_truth": ["3"]}],
                "official": {"valid": True, "error_type": None}}
    assert recompute_multi_turn(evidence) == {"valid": True, "error_type": None, "mismatches": []}
    assert recompute_bfcl(evidence)["e"]["agrees"] is True
    assert recompute_multi_turn({**evidence, "turns": []})["error_type"] == "multi_turn:force_terminated"
    empty = {**evidence, "turns": [[{"response": "", "decoded": {"calls": [], "error": None}}]]}
    assert recompute_multi_turn(empty)["error_type"] == "multi_turn:empty_turn_model_response"
    lying = json.loads(json.dumps(evidence))
    lying["taps"][0]["model"] = {"MathAPI": {"history": []}}
    assert "state_canonicalization:0" in recompute_multi_turn(lying)["mismatches"]
    wrong = json.loads(json.dumps(evidence))
    wrong["taps"][1]["model"] = ["4"]
    assert recompute_multi_turn(wrong)["mismatches"] == ["response_check:0"]
    decoded = json.loads(json.dumps(evidence))
    decoded["turns"][0][0]["decoded"]["calls"] = ["add(a=9,b=9)"]
    assert recompute_bfcl(decoded)["e"]["agrees"] is False
    item = {"turns": [[{"response": text}, {"response": "Your first name is ADA."}]], "possible_answers": ["Ada"]}
    assert recompute_agentic(item)["valid"] is True and standardize("A-d.a's") == 'ada"s'
    assert recompute_agentic({**item, "possible_answers": ["Bob"]})["error_type"] == "agentic:answer_not_found"
    assert recompute_agentic({**item, "turns": [[{"response": text}]]})["error_type"] == "agentic:no_last_message"


def test_the_stand_in_path_runs_controls_and_the_model_cohort_through_leased_broker_calls(tmp_path):
    from plumbline.eval.runner import PublicEpisodeRunner, bfcl_adapter, public_order, public_summary, replay_public_run

    value = manifest(memory_backends=("kv",))
    units = [item for item in bfcl_units(value, profile=PROFILE, configuration_sha256="c" * 64,
                                         controls=(None, "reference", "null"), trials=1)
             if not item.unit_key.startswith("memory_")]
    runtime = small_runtime().start()
    model = broker(runtime)
    fleet = standin_fleet(tmp_path, 2)
    try:
        adapter = bfcl_adapter(value, model_profile=PROFILE, sampling={"temperature": 0.0, "max_tokens": 256})
        with PublicEpisodeRunner(tmp_path / "run", {"run_id": "t"}, value, adapter=adapter, broker=model, fleet=fleet,
                                 runtime=runtime, workers=2) as runner:
            report = runner.run(public_order(units, seed=0))
            replay = replay_public_run(tmp_path / "run", adapter)
            summary = public_summary(runner, report, replay=replay, mirror=None, evidence_class="cpu_control")
    finally:
        fleet.close()
        runtime.close()
    assert summary["passed"] and replay["ok"] and replay["model_calls"] == 0
    assert summary["cohorts"]["bfcl/reference"] == {"control_pass": 6} and summary["cohorts"]["bfcl/null"] == {"control_pass": 6}
    assert sum(summary["cohorts"]["bfcl/model"].values()) == 6 and summary["agent_denominator"] == 6
    assert all(call["id_slot"] is not None for call in model.service.calls)
    assert runtime.stats()["model_calls_by_purpose"] == {"agent": len(model.service.calls)}
    assert summary["scope"]["kind"] == "requested_scope_subset" and "not an official" in summary["interpretation"]


PYTHON = os.environ.get("PLUMBLINE_BFCL_PYTHON")
integration = pytest.mark.skipif(not PYTHON, reason="set PLUMBLINE_BFCL_PYTHON to the pinned bfcl-eval interpreter")


def real_driver(tmp_path):
    from plumbline.eval.broker import DriverProcess, driver_argv, driver_environment

    return DriverProcess(driver_argv(PYTHON, DRIVER, "serve"), driver_environment(
        home=tmp_path / "home", threads=1, extra={"REMOTE_OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}),
        cwd=tmp_path, log_path=tmp_path / "bfcl.log")


@integration
def test_pinned_bfcl_reference_and_null_controls_and_recomputation(tmp_path):
    driver = real_driver(tmp_path)
    driver.start()
    try:
        results = {}
        for control, entry in (("reference", "multi_turn_base_0"), ("null", "multi_turn_base_0"),
                               ("reference", "multi_turn_miss_func_3"), ("reference", "multi_turn_long_context_1"),
                               ("reference", "multi_turn_miss_param_2")):
            path = tmp_path / f"{control}-{entry}.json"
            results[(control, entry)] = driver.run_episode(f"ep-{control}-{entry}", {
                "kind": "multi_turn", "category": entry.rsplit("_", 1)[0], "entry_id": entry, "control": control,
                "model_profile": PROFILE, "sampling": {"temperature": 0.0, "seed": 1}, "evidence_path": str(path)},
                lambda request: pytest.fail("controls make no model call"), deadline_s=600)
            evidence = json.loads(path.read_text(encoding="utf-8"))
            check = recompute_bfcl(evidence)[entry]
            assert check["agrees"], (entry, check)
            assert evidence["instances_removed"] > 0
    finally:
        driver.close()
    assert {key: value["valid"] for key, value in results.items()} == {
        ("reference", "multi_turn_base_0"): True, ("null", "multi_turn_base_0"): False,
        ("reference", "multi_turn_miss_func_3"): True, ("reference", "multi_turn_long_context_1"): True,
        ("reference", "multi_turn_miss_param_2"): True}


@integration
def test_pinned_bfcl_model_path_sends_native_chat_with_paired_tool_ids_through_the_broker(tmp_path):
    seen = []

    def handle(request):
        seen.append(request)
        names = [tool["function"]["name"] for tool in request["tools"]]
        if request["messages"][-1]["role"] == "user" and "cd" in names:
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolsmith-id", "type": "function", "function": {"name": "pwd", "arguments": "{}"}}]}}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 3}, "plumbline": {"status": "ok"}}
        return {"choices": [{"message": {"role": "assistant", "content": "Done."}}], "usage": {}, "plumbline": {"status": "ok"}}

    driver = real_driver(tmp_path)
    driver.start()
    try:
        result = driver.run_episode("ep-model", {"kind": "multi_turn", "category": "multi_turn_base",
                                                 "entry_id": "multi_turn_base_0", "control": None, "model_profile": PROFILE,
                                                 "sampling": {"temperature": 0.0, "seed": 3},
                                                 "evidence_path": str(tmp_path / "model.json")}, handle, deadline_s=600)
    finally:
        driver.close()
    assert result["status"] == "completed" and result["model_calls"] == len(seen) > 0
    first, second = seen[0], seen[1]
    assert first["purpose"] == "agent" and first["model_profile"] == PROFILE and first["sampling"]["seed"] == 3
    assert {tool["type"] for tool in first["tools"]} == {"function"}
    assistant = next(message for message in second["messages"] if message.get("tool_calls"))
    tool = next(message for message in second["messages"] if message["role"] == "tool")
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_0_0_0_0"  # deterministic, paired
    evidence = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert recompute_bfcl(evidence)["multi_turn_base_0"]["agrees"]


@integration
def test_pinned_bfcl_memory_chain_writes_only_its_private_workspace(tmp_path):
    driver = real_driver(tmp_path)
    driver.start()
    try:
        result = driver.run_episode("ep-memory", {
            "kind": "memory_chain", "backend": "kv", "scenario": "customer", "item_ids": ["memory_kv_11-customer-11"],
            "depends_on": [f"memory_kv_prereq_{index}-customer-{index}" for index in range(10)], "control": "null",
            "model_profile": PROFILE, "sampling": {"temperature": 0.0}, "workspace": str(tmp_path / "workspace"),
            "evidence_path": str(tmp_path / "memory.json")}, lambda request: pytest.fail("null control"), deadline_s=600)
    finally:
        driver.close()
    evidence = json.loads((tmp_path / "memory.json").read_text(encoding="utf-8"))
    assert result["status"] == "completed" and len(evidence["prerequisites"]) == 10
    assert all(item["snapshot_sha256"] for item in evidence["prerequisites"])
    assert evidence["workspace_files"] and all(name.startswith("agentic/memory/kv/") for name in evidence["workspace_files"])
    assert recompute_bfcl(evidence)["memory_kv_11-customer-11"]["agrees"]
    assert sys.executable != PYTHON
