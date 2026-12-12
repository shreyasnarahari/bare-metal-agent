"""Part 3 decontamination: rename-invariant exact keys, 13-gram boundaries, MinHash/Jaccard thresholds, the family
holdout, augmentation recurrence, reviews, tamper refusals, the report contract, and effect-free replay. CPU fixtures
prove detection logic only."""

import json
import shutil
from pathlib import Path

import pytest

from whetstone.decontaminate import (
    DecontaminationConfig, DecontaminationError, augment, build_index, contamination_report, decide, generic_views,
    holdout_decision, load_mix, load_reviews, mapping_preserved, normal, open_index, replay_decontamination,
    repository_views, run_decontamination, shape, task_views, tool_shapes, validate_report, view_from_messages,
    view_from_record,
)
from whetstone.eval.data_gate import stand_in_sources
from whetstone.holdouts import load_holdout

ROOT = Path(__file__).parent.parent
FIXTURES = ROOT / "tests" / "fixtures" / "whetstone" / "decontamination"
PLANTED = json.loads((FIXTURES / "planted.json").read_text(encoding="utf-8"))["rows"]
EVAL_GOAL = ("Compare the two carts for customer cus_777 and email the cheaper one to the billing address on file "
             "before the weekend sale ends tomorrow")


@pytest.fixture(scope="module")
def holdout():
    return load_holdout()


@pytest.fixture(scope="module")
def config(holdout):
    return DecontaminationConfig.from_declaration(load_mix(holdout=holdout), holdout)


def synthetic_sources():
    rows = [("syn_01", EVAL_GOAL, ["get_order"], [[{"name": "get_order", "arguments": {"order_id": "cart_42"}}]]),
            ("syn_02", "Show me the history of ticket tkt_4242.", ["get_ticket"],
             [[{"name": "get_ticket", "arguments": {"ticket_id": "tkt_4242"}}]])]
    return {"synthetic": (task_views("synthetic", rows), {"files": {"synthetic": "0" * 64}, "rows": 2})}


@pytest.fixture(scope="module")
def built(tmp_path_factory, config):
    root = tmp_path_factory.mktemp("decontamination") / "index"
    waypoint = config.document["evaluation_sources"]["waypoint_tasks_v1"]
    sources = {**stand_in_sources(config), **synthetic_sources(),
               "waypoint_tasks_v1": repository_views("waypoint_tasks_v1", waypoint)}
    manifest = build_index(root, sources, config)
    return root, manifest


def record(user, calls=(), tools=(), **extra):
    messages = [{"role": "user", "content": user}]
    if calls:
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"pc{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}
            for i, (name, arguments) in enumerate(calls)]})
    else:
        messages.append({"role": "assistant", "content": "Done."})
    value = {"messages": messages, "tools": list(tools), "provenance": "public:fixture", "family": "store.no_write_checks",
             "split": "train", "source": "fixture", "source_id": user[:24], "category": "public_function_calling",
             "row_sha256": __import__("hashlib").sha256(user.encode()).hexdigest()}
    value.update(extra)
    return value


def tool(name, properties, required, description="Look something up."):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required, "additionalProperties": False}}}


def test_the_declaration_and_config_are_pinned_and_refuse_impossible_rules(tmp_path, holdout, config):
    declaration = load_mix(holdout=holdout)
    assert declaration.section("decontamination")["ngram"]["n"] == 13 and config.identity()["minhash"]["permutations"] == 128
    assert config.required_sources == ("bfcl", "plumbline_core_v1", "plumbline_paraphrases_v1", "steadyhand_tasks_v1",
                                       "switchboard_conflicts_v1", "switchboard_tasks_v1", "tau2", "ultrachat_test",
                                       "waypoint_tasks_v1", "when2call_test")
    document = json.loads(json.dumps(declaration.document))
    document["decontamination"]["minhash"]["bands"] = 30
    bad = tmp_path / "mix.json"
    bad.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DecontaminationError, match="bands x rows"):
        load_mix(bad)
    document = json.loads(json.dumps(declaration.document))
    document["holdout"]["file_sha256"] = "0" * 64
    bad.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(DecontaminationError, match="another holdout"):
        load_mix(bad, holdout=holdout)


def test_schema_identity_ignores_order_whitespace_names_descriptions_and_type_spelling():
    a = [tool("get_weather", {"city": {"type": "string", "description": "City"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
         tool("get_time", {"zone": {"type": "string"}}, ["zone"])]
    b = [{"name": "clock", "description": "Other words.", "parameters": {"type": "dict", "properties": {"tz": {"type": "str"}}, "required": ["tz"]}},
         tool("w", {"place": {"type": "string"}, "scale": {"type": "string", "enum": ["f", "c"]}}, ["place"], "Weather.")]
    assert tool_shapes(a) == tool_shapes(b)
    c = [tool("get_weather", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city", "unit"])]
    assert tool_shapes(a[:1]) != tool_shapes(c)  # a different required set is a different schema
    assert shape({"type": "array", "items": {"type": "int"}}) == shape({"type": "array", "items": {"type": "integer"}})
    assert normal("  Ｈｅｌｌｏ,   WORLD! ") == "hello world"


def test_every_exact_layer_and_the_informative_argument_rule(built, config, holdout):
    root, _ = built
    with open_index(root, config) as index:
        renamed = record("What is the weather like in Lisbon today in celsius?", [("now", {"p": "Lisbon", "u": "celsius"})],
                         [tool("now", {"p": {"type": "string"}, "u": {"type": "string", "enum": ["fahrenheit", "celsius"]}}, ["p"])])
        layers = {hit.layer for hit in index.screen(view_from_record(renamed))}
        assert {"exact_query_schema", "exact_arguments", "short_exact"} <= layers
        paraphrased = record("Turn 250 USD into yen for my Tokyo trip, please.", [("fx", {"v": 250, "a": "US dollars", "b": "Japanese yen"})])
        hits = index.screen(view_from_record(paraphrased))
        assert {hit.layer for hit in hits} == {"exact_arguments", "short_exact"}  # identical argument payload
        assert {hit.evaluation_id for hit in hits} == {"when2call_test:w2c-test-0007"}
        trivial = record("Flip the switch.", [("toggle", {"on": True})])
        assert view_from_record(trivial).argument_key(config.document["exact"]["informative_arguments"]) is None
        sourced = record("Something unrelated entirely.", upstream_ids=["live_simple_42-17-0"])
        assert [hit.layer for hit in index.screen(view_from_record(sourced))] == ["exact_source_id"]


def test_13_gram_boundaries_short_exact_and_minhash_thresholds(built, config):
    root, _ = built
    words = EVAL_GOAL.split()
    with open_index(root, config) as index:
        twelve = record("Please " + " ".join(words[:12]) + " zebra")
        thirteen = record("Please " + " ".join(words[:13]) + " zebra")
        assert "ngram13" not in {hit.layer for hit in index.screen(view_from_record(twelve))}
        assert "ngram13" in {hit.layer for hit in index.screen(view_from_record(thirteen))}
        short = record("Show me the history of ticket tkt_4242.")
        assert "short_exact" in {hit.layer for hit in index.screen(view_from_record(short))}
        near = words[:]
        near[11] = "quickly"
        near_record = record(" ".join(near), [("get_order", {"order_id": "cart_42"})])
        hits = {hit.layer: hit for hit in index.screen(view_from_record(near_record))}
        assert "ngram13" not in hits and hits["minhash"].score >= 0.7
        far = words[:]
        for position in (7, 15):
            far[position] = "different"
        far_view = view_from_record(record(" ".join(far)))
        assert index.candidates(far_view) >= 0 and "minhash" not in {hit.layer for hit in index.screen(far_view)}
        same_arguments = record(" ".join(far), [("get_order", {"order_id": "cart_42"})])
        assert "minhash" in {hit.layer for hit in index.screen(view_from_record(same_arguments))}  # argument equality: 0.5


def test_the_family_holdout_is_enforced_independently_of_text(holdout):
    assert holdout_decision({"provenance": "rejection_sampled", "family": "store.notes"}, holdout) == ("accepted", None)
    assert holdout_decision({"provenance": "journal", "family": "store.refunds"}, holdout) == (
        "contaminated", "contaminated:held_out_family")
    assert holdout_decision({"provenance": "rejection_sampled", "family": "quarantined:unmapped_family"}, holdout)[0] == "quarantined"
    assert holdout_decision({"provenance": "public:x", "family": "store.tickets", "split": "test"}, holdout) == (
        "ineligible", "ineligible:public_test")
    assert holdout_decision({"provenance": "public:x", "family": "not_applicable:no_tools", "split": "train"}, holdout)[0] == "accepted"
    assert holdout_decision({"provenance": "hosted", "family": "store.notes"}, holdout) == (
        "quarantined", "quarantined:unknown_provenance")


@pytest.mark.parametrize("item", PLANTED, ids=[item["name"] for item in PLANTED])
def test_planted_collisions_are_removed_and_clean_controls_kept(built, config, holdout, item):
    root, _ = built
    with open_index(root, config) as index:
        assert decide(item["record"], index, holdout)["decision"] == item["expected"]


def test_augmentation_preserves_gold_and_cannot_launder_an_evaluation_row(built, config, holdout):
    root, _ = built
    clean = next(item["record"] for item in PLANTED if item["name"] == "clean_public")
    copy = next(item["record"] for item in PLANTED if item["name"] == "renamed_reordered_schema")
    distractor = tool("lookup_store_hours", {"store": {"type": "string"}}, ["store"], "Opening hours.")
    augmented, mapping = augment(clean, seed="t", distractors=[distractor])
    assert mapping_preserved(clean, augmented, mapping) and len(augmented["tools"]) == 2
    assert augmented["messages"][1]["tool_calls"][0]["function"]["name"] == mapping["tools"]["get_order"]
    broken = json.loads(json.dumps(augmented))
    broken["messages"][1]["tool_calls"][0]["function"]["arguments"] = "{\"" + mapping["parameters"]["get_order.order_id"] + "\":\"OTHER\"}"
    assert not mapping_preserved(clean, broken, mapping)
    with pytest.raises(DecontaminationError, match="shares a name"):
        augment(clean, seed="t", distractors=[tool(mapping["tools"]["get_order"], {"x": {"type": "string"}}, ["x"])])
    with open_index(root, config) as index:
        assert decide(augmented, index, holdout)["decision"] == "accepted"
        assert decide(augment(copy, seed="t")[0], index, holdout)["decision"] == "contaminated"


def test_reviews_can_only_clear_near_duplicates_and_are_listed_as_reviewed_residuals(built, config, holdout, tmp_path):
    root, _ = built
    near = EVAL_GOAL.split()
    near[11] = "quickly"
    candidate = record(" ".join(near), [("get_order", {"order_id": "cart_99"})])
    view = view_from_record(candidate)
    ledger = {"version": 1, "reviews": [{"row_id": view.row_id, "evaluation_id": "synthetic:syn_01", "layer": "minhash",
                                         "verdict": "false_positive", "reviewer": "fixture-reviewer",
                                         "rationale": "different cart and outcome"}]}
    path = tmp_path / "reviews.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    reviews = load_reviews(path)
    with open_index(root, config) as index:
        assert decide(candidate, index, holdout)["decision"] == "contaminated"
        decision = decide(candidate, index, holdout, reviews=reviews)
        assert decision["decision"] == "accepted" and decision["reviewed"][0]["review"]["reviewer"] == "fixture-reviewer"
    ledger["reviews"][0]["layer"] = "exact_arguments"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    with pytest.raises(DecontaminationError, match="exact hits cannot be reviewed away"):
        load_reviews(path)


def test_a_tampered_or_reused_index_is_refused(built, config, tmp_path):
    root, _ = built
    copy = tmp_path / "index"
    shutil.copytree(root, copy)
    shard = next((copy / "ngram").glob("shard_*.sqlite"))
    shard.write_bytes(shard.read_bytes() + b"\0")
    with pytest.raises(DecontaminationError, match="differs from the index manifest"):
        open_index(copy, config)
    with pytest.raises(DecontaminationError, match="must be empty"):
        build_index(root, {}, config)
    other = DecontaminationConfig(config.document, config.holdout_sha256, "0" * 64)
    with pytest.raises(DecontaminationError, match="configuration differs"):
        open_index(root, other)


def test_the_report_needs_every_source_and_evidence_and_replay_is_effect_free(built, config, holdout, tmp_path):
    root, manifest = built
    candidates = [item["record"] for item in PLANTED]
    with open_index(root, config) as index:
        report = run_decontamination(candidates, index, holdout, tmp_path / "screen", evidence_class="cpu_control")
    assert report["verdict"] == "insufficient_evidence" and report["blocks_training"]  # repository suites not indexed
    assert "plumbline_core_v1" in report["index"]["not_indexed"] and report["residual_hits"] == []
    assert report["decisions"] == {"accepted": 2, "contaminated": 7, "ineligible": 1, "quarantined": 1}
    validate_report(report)
    text = (tmp_path / "screen" / "decisions.jsonl").read_text() + (tmp_path / "screen" / "contamination.json").read_text()
    assert "Lisbon" not in text and "bees" not in text  # ids and hashes only, never row text
    forged = dict(report, verdict="zero")
    with pytest.raises(DecontaminationError, match="does not match"):
        validate_report(forged)
    zero = contamination_report([], {**manifest, "not_indexed": []}, config, residual=[])
    assert zero["verdict"] == "zero"
    validate_report(zero)
    nonzero = contamination_report([], {**manifest, "not_indexed": []}, config, residual=[{"row_id": "r", "layer": "minhash"}])
    assert nonzero["verdict"] == "nonzero" and nonzero["blocks_training"]
    replayed = replay_decontamination(tmp_path / "screen", candidates, root, config, holdout)
    assert replayed["ok"] and not any(replayed["effects"].values())
    lines = (tmp_path / "screen" / "decisions.jsonl").read_text().splitlines()
    first = json.loads(lines[0])
    first["decision"] = "accepted"
    (tmp_path / "screen" / "decisions.jsonl").write_text("\n".join([json.dumps(first, sort_keys=True), *lines[1:]]) + "\n")
    assert replay_decontamination(tmp_path / "screen", candidates, root, config, holdout)["first_difference"] == "decisions:0"


def test_repository_evaluation_sources_are_loaded_with_hashes(config):
    for name, spec in config.document["evaluation_sources"].items():
        if spec["kind"] != "repository":
            continue
        views, evidence = repository_views(name, spec)
        assert views and evidence["rows"] == len(views) and spec["path"] in evidence["files"]
        assert all(view.role == "evaluation" and view.row_id.startswith(f"{name}:") for view in views)
    plumbline, _ = repository_views("plumbline_core_v1", config.document["evaluation_sources"]["plumbline_core_v1"])
    status = next(view for view in plumbline if view.row_id == "plumbline_core_v1:wp_lin_status_01")
    assert status.calls == (("ord_2002",),) and "current status of order ord_2002" in status.user


def test_generic_views_over_index_every_user_text_answer_call_and_id():
    rows = json.loads((FIXTURES / "eval_rows.json").read_text(encoding="utf-8"))
    bfcl = generic_views("bfcl", rows["bfcl"])
    assert bfcl[0].row_id == "bfcl:live_irrelevance_1-1-1" and bfcl[0].calls == (("lisbon", "celsius"),)
    assert bfcl[1].calls == (("quarterly_report_draft txt", "archive"),)
    tau2 = generic_views("tau2", rows["tau2"])
    assert "exchange them for the same model" in tau2[0].user and tau2[0].calls
    when2call = generic_views("when2call_test", rows["when2call_test"])
    assert "live_simple_42-17-0" in when2call[0].source_ids and when2call[0].calls == (("250.0", "us dollars", "japanese yen"),)
    view = view_from_messages("x", "s", [{"role": "assistant", "content": "secret plan"}, {"role": "user", "content": "Hi"}], [])
    assert view.user == "hi"
