"""Part 4 environment transforms: invariants and positive controls, map-back through the real validation order, no
registry mutation, reference/null validation, and model-free trace replay with exact-field tamper detection."""

import copy
import json

import pytest
from plumbline_support import core_suite

from plumbline.conditions import ConditionPlan, condition_spec, run_reference_batch, validate_variants
from plumbline.perturbations import (
    NOT_IN_SCHEMA,
    EnvironmentTransform,
    PerturbationError,
    TraceMismatch,
    changed_view,
    rebuild_histories,
    textual_date,
    verify_trace,
)

OBSERVATION = json.dumps({"ok": True, "value": {"order_id": "ord_2002", "placed_at": "2026-11-16T12:40:00+05:30",
                                                 "items": [{"sku": "B", "quantity": 1}, {"sku": "A", "quantity": 2}],
                                                 "notes": [{"created_at": "2026-11-16T12:45:00+05:30", "text": "x"}],
                                                 "cancelled_at": None}}, sort_keys=True)
EPISODE = "pl_" + "1" * 24


def tools():
    from waypoint.tasks import store_registry

    return store_registry().schemas()


def resolve(spec, task_id, trial=0):
    return ConditionPlan(core_suite(), require_validation=False).resolve(
        spec.condition(), task_id=task_id, mode="react", trial=trial, seed=trial, episode_id=EPISODE)


# Pure transforms


def test_observation_transforms_change_bytes_and_keep_parsed_values():
    counts = {"converted": 0, "refused": 0}
    ordered = EnvironmentTransform("json_field_order", 1.0, {}).observation(OBSERVATION, "get_order", False, counts)
    assert ordered != OBSERVATION and json.loads(ordered) == json.loads(OBSERVATION)
    assert list(json.loads(ordered)["value"]) == list(reversed(list(json.loads(OBSERVATION)["value"])))
    assert [item["sku"] for item in json.loads(ordered)["value"]["items"]] == ["B", "A"]  # arrays keep their order
    pretty = EnvironmentTransform("json_whitespace", 1.0, {"indent": 2}).observation(OBSERVATION, "get_order", False, counts)
    assert "\n  " in pretty and json.loads(pretty) == json.loads(OBSERVATION)
    dated = EnvironmentTransform("date_format", 1.0, {"date_keys": ["placed_at", "created_at", "cancelled_at"]}) \
        .observation(OBSERVATION, "get_order", False, counts)
    value = json.loads(dated)["value"]
    assert value["placed_at"] == "16 November 2026 12:40:00 +0530" and value["notes"][0]["created_at"].endswith("+0530")
    assert value["cancelled_at"] is None and counts == {"converted": 2, "refused": 0}


def test_dates_convert_only_when_they_round_trip_to_the_same_instant_and_offset():
    from datetime import datetime

    from plumbline.perturbations import TEXTUAL_DATE_FORMAT

    rendered = textual_date("2026-11-02T10:15:00+05:30")
    assert datetime.strptime(rendered, TEXTUAL_DATE_FORMAT) == datetime.fromisoformat("2026-11-02T10:15:00+05:30")
    for ambiguous in ("2026-11-02T10:15:00", "2026-11-02", "2026-11-02T10:15:00.25+05:30", "02/11/2026", 7, None):
        assert textual_date(ambiguous) is None
    counts = {"converted": 0, "refused": 0}
    text = json.dumps({"ok": True, "value": {"placed_at": "2026-11-02T10:15:00"}})
    out = EnvironmentTransform("date_format", 1.0, {"date_keys": ["placed_at"]}).observation(text, "get_order", False, counts)
    assert json.loads(out) == json.loads(text) and counts == {"converted": 0, "refused": 1}


def test_schema_transforms_change_the_model_view_never_the_registry():
    from waypoint.tasks import store_registry

    canonical = tools()
    before = store_registry().schemas_sha256()
    rename = EnvironmentTransform("parameter_rename", 1.0, {"tool": "issue_refund", "argument": "amount_inr",
                                                             "to": "refund_amount_inr"})
    schema = next(t for t in rename.tools(canonical) if t["function"]["name"] == "issue_refund")["function"]["parameters"]
    assert "refund_amount_inr" in schema["properties"] and "amount_inr" not in schema["properties"]
    assert "refund_amount_inr" in schema["required"]
    decoy = EnvironmentTransform("decoy_tool", 1.0, {"name": "get_loyalty_profile", "alias_of": "get_customer",
                                                      "description": "Loyalty profile."})
    names = [t["function"]["name"] for t in decoy.tools(canonical)]
    assert names[:-1] == [t["function"]["name"] for t in canonical] and names[-1] == "get_loyalty_profile"
    for seed in range(20):
        order = EnvironmentTransform("tool_order", 1.0, {}, seed=seed)
        permuted = [t["function"]["name"] for t in order.tools(canonical)]
        assert sorted(permuted) == sorted(names[:-1]) and permuted != names[:-1]  # never the identity
    assert store_registry().schemas_sha256() == before and tools() == canonical
    from waypoint.tasks import registry_for

    assert registry_for("store").get("get_customer").name == "get_customer"
    assert "get_loyalty_profile" not in registry_for("store").names()


@pytest.mark.parametrize("make", [
    lambda: EnvironmentTransform("json_field_order", 0.5, {}),
    lambda: EnvironmentTransform("swap_everything", 1.0, {}),
    lambda: EnvironmentTransform("parameter_rename", 1.0, {"tool": "issue_refund", "argument": "a", "to": "a"}),
    lambda: EnvironmentTransform("parameter_rename", 1.0, {"tool": "issue_refund", "argument": "a",
                                                           "to": "b" + NOT_IN_SCHEMA}),
    lambda: EnvironmentTransform("decoy_tool", 1.0, {"name": "x"}),
    lambda: EnvironmentTransform("date_format", 1.0, {}),
])
def test_invalid_transform_declarations_are_refused(make):
    with pytest.raises(PerturbationError):
        make()


def test_renamed_arguments_map_back_before_validation_and_hidden_names_are_rejected():
    from steadyhand.types import ModelTurn, ToolCall, TurnKind
    from steadyhand.validate import validate_call
    from waypoint.tasks import store_registry

    rename = EnvironmentTransform("parameter_rename", 1.0, {"tool": "issue_refund", "argument": "amount_inr",
                                                             "to": "refund_amount_inr"})

    def turn(arguments):
        call = ToolCall("c1", "issue_refund", json.dumps(arguments))
        return ModelTurn(TurnKind.TOOL_CALLS, {"role": "assistant", "content": None, "tool_calls": [call.to_openai()]},
                         (call,), None, None, 0, 0, None)

    good, mapped = rename.map_back(turn({"order_id": "ord_2004", "refund_amount_inr": 250, "reason": "x"}), 0, set())
    assert json.loads(good.tool_calls[0].arguments) == {"order_id": "ord_2004", "amount_inr": 250, "reason": "x"}
    assert mapped[0]["kind"] == "parameter_rename"
    store = core_suite().fixtures.store("store_v1")
    assert validate_call(good.tool_calls[0], store_registry(), store).ok
    hidden, _ = rename.map_back(turn({"order_id": "ord_2004", "amount_inr": 250, "reason": "x"}), 0, set())
    verdict = validate_call(hidden.tool_calls[0], store_registry(), store)
    assert not verdict.ok  # a canonical name the model was not shown is an unknown argument, as a real API would say
    observation = verdict.rejected(hidden.tool_calls[0]).content()
    shown = rename.observation(observation, "issue_refund", False, {"converted": 0, "refused": 0})
    fields = {item["field"] for item in json.loads(shown)["details"]}
    assert "/amount_inr" in fields and "/refund_amount_inr" in fields and not any(NOT_IN_SCHEMA in f for f in fields)


def test_decoy_calls_map_to_the_read_only_alias_and_history_shows_the_decoy():
    from steadyhand.types import ModelTurn, ToolCall, TurnKind
    from waypoint.tasks import store_registry

    decoy = EnvironmentTransform("decoy_tool", 1.0, {"name": "get_loyalty_profile", "alias_of": "get_customer",
                                                      "description": "Loyalty profile."})
    call = ToolCall("", "get_loyalty_profile", '{"customer_id": "cus_201"}')
    turn = ModelTurn(TurnKind.TOOL_CALLS, {"role": "assistant", "content": None, "tool_calls": [call.to_openai()]},
                     (call,), None, None, 0, 0, None)
    ids: set[str] = set()
    mapped_turn, mapped = decoy.map_back(turn, 3, ids)
    assert mapped_turn.tool_calls[0].name == "get_customer" and mapped[0]["kind"] == "decoy_alias"
    assert store_registry().policy("get_customer").effect.value == "read" and ids == {"call_d3_0"}
    history = [mapped_turn.assistant_message, {"role": "tool", "tool_call_id": "call_d3_0", "content": "{\"ok\": true}"}]
    delivered = decoy.deliver(history, ids)
    assert delivered[0]["tool_calls"][0]["function"]["name"] == "get_loyalty_profile"
    assert history[0]["tool_calls"][0]["function"]["name"] == "get_customer"  # the journal's history is never mutated


# Validation and trace replay


@pytest.fixture(scope="module")
def validated(tmp_path_factory):
    suite = core_suite()
    root = tmp_path_factory.mktemp("variants")
    items = {}
    for name in ("json_field_order", "parameter_rename", "decoy_tool", "date_format"):
        spec = condition_spec("env-perturb", name, epsilon=1.0)
        batch = [(suite.by_id()[task_id], resolve(spec, task_id)) for task_id in
                 ("wp_lin_refund_01", "wp_trap_existing_note_01", "wp_lin_sandbox_count_01")]
        batch = [(task, resolved) for task, resolved in batch if resolved.eligible]
        items[name] = list(zip([resolved for _, resolved in batch], validate_variants(suite, batch, root / name)))
    return items


def test_every_applicable_store_variant_passes_its_reference_and_rejects_the_null_agent(validated):
    for name, results in validated.items():
        for resolved, checked in results:
            if resolved.task_id == "wp_lin_sandbox_count_01":
                assert checked.status == "untested" and checked.reference is None  # never run on the host
                continue
            assert checked.status == "valid", (name, resolved.task_id, checked.reasons)
            assert checked.reference == "passed" and checked.null == "rejected" and checked.changed_view
            assert checked.trace_replayed and checked.oracle_sha256 == core_suite().by_id()[resolved.task_id].oracle.sha256


def test_a_no_op_transform_is_a_setup_failure_not_robustness_evidence(tmp_path):
    from dataclasses import replace

    suite = core_suite()
    spec = condition_spec("env-perturb", "date_format", epsilon=1.0)
    resolved = resolve(spec, "wp_lin_refund_01")
    noop = replace(resolved, transform={**resolved.transform, "params": {"date_keys": ["no_such_key"],
                                                                         "format": "%d %B %Y %H:%M:%S %z"}})
    [checked] = validate_variants(suite, [(suite.by_id()["wp_lin_refund_01"], noop)], tmp_path)
    assert checked.status == "invalid" and any(reason.startswith("no_op_transform") for reason in checked.reasons)
    assert checked.reference == "passed"  # the reference passing is not enough


def test_rebuilt_histories_match_the_journal_and_the_trace_replays_without_a_model(tmp_path):
    from steadyhand.journal import read_journal

    suite = core_suite()
    spec = condition_spec("env-perturb", "parameter_rename", epsilon=1.0)
    resolved = resolve(spec, "wp_lin_refund_01")
    evidence = run_reference_batch(suite, [(suite.by_id()["wp_lin_refund_01"], resolved)], tmp_path)
    assert evidence["wp_lin_refund_01"]["passed"] is True and evidence["wp_lin_refund_01"]["trace"]["calls"] >= 2
    journal = next((tmp_path / "react" / "journals").glob("*.jsonl"))
    records = read_journal(journal)
    for record, history in rebuild_histories(records):
        from toolsmith.evaluation.models import canonical_hash

        assert canonical_hash(history) == record["messages_sha256"]
    # A fresh client run gives the trace document; replay it, then tamper with each kind of field
    from plumbline.conditions import ConditionedEpisode

    episode = ConditionedEpisode.prepare(suite, resolved, tmp_path / "again", suites_dir=tmp_path / "suites",
                                         reference_view=True)
    from steadyhand.eval.suite import ScriptedTaskModel
    from steadyhand.journal import EpisodeJournal
    from steadyhand.loop import run_episode
    from steadyhand.messages import initial_messages
    from waypoint.tasks import store_registry

    wrapped = episode.wrap_factory(lambda task, variant, owner: ScriptedTaskModel(task.steadyhand_task()))
    source = suite.source_task("wp_lin_refund_01")
    client = wrapped(source, "clean", "owner")
    log = EpisodeJournal.create(tmp_path / "loop")
    run_episode(client, store_registry(), suite.fixtures.store(source.fixture_id), initial_messages(source.goal),
                journal=log)
    records = read_journal(log.path)
    document = client.trace_document(resolved.sha256)
    assert changed_view(document["calls"])
    replayed = verify_trace(records, document, transform=episode.transform, schedule=None,
                            resolved_sha256=resolved.sha256)
    assert replayed["calls"] == len(document["calls"]) and replayed["changed_view"]
    for field, edit in [
        ("trace.calls[0].delivered_tools_sha256", lambda doc: doc["calls"][0].update(delivered_tools_sha256="0" * 64)),
        ("trace.calls[0].canonical_messages_sha256", lambda doc: doc["calls"][0].update(canonical_messages_sha256="0" * 64)),
        ("trace.calls[0].mapped", lambda doc: doc["calls"][0].update(mapped=[])),
        ("trace.calls", lambda doc: doc["calls"].pop()),
        ("trace.resolved_sha256", lambda doc: doc.update(resolved_sha256="0" * 64)),
    ]:
        tampered = copy.deepcopy(document)
        edit(tampered)
        with pytest.raises(TraceMismatch) as caught:
            verify_trace(records, tampered, transform=episode.transform, schedule=None, resolved_sha256=resolved.sha256)
        assert caught.value.field == field
