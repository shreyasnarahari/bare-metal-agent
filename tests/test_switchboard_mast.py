"""MAST pins, the per-round crosswalk, human calibration, the constrained local judge, hand labels, agreement, replay."""

import copy
import hashlib
import json
import os
import random
from pathlib import Path

import pytest

from switchboard.eval.mast import (
    CROSSWALK_PATH,
    LocalMastJudge,
    MastError,
    MastHandLabel,
    TraceEvent,
    agreement,
    calibration_agreement,
    canonical_keys,
    chunk_events,
    cohen_kappa,
    failure_mix,
    human_calibration,
    judge_schema,
    load_crosswalk,
    load_hand_labels,
    map_round_labels,
    merge_chunks,
    parse_judgment,
    select_failed,
    trace_from_episode,
    trace_from_text,
)

ROOT = Path(__file__).parent.parent
STANDIN = ROOT / "tests" / "fixtures" / "switchboard" / "public" / "mast" / "human_standin.json"
PLAN_PINS = {"taxonomy_definitions_examples/definitions.txt": "bfefa4f2c788fa1658f6879afa8a2b4577a027f224ce3e3b6ba0927dfd82f9ce",
             "taxonomy_definitions_examples/examples.txt": "3cf84f024eccecbb1f51deddae889bd8d14d55b539002665210555f00fe60964",
             "llm_judge_pipeline.ipynb": "0a40d8e29d766f27eb0d436ee9d4d41b0da0777a05f540991a56e5154ef2e850"}


@pytest.fixture(scope="module")
def crosswalk():
    return load_crosswalk()


@pytest.fixture(scope="module")
def keys(crosswalk):
    return canonical_keys(crosswalk)


def pin_of(path, rows):
    return {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size, "rows": rows}


def test_the_lock_carries_the_inspected_mast_pins_and_the_crosswalk_hash():
    from switchboard.eval.marble import load_lock

    lock = load_lock()
    mast = lock["mast"]
    assert mast["source"]["commit"] == "a70542e541b2104ef8fcd785778179e173fb8d70"
    assert {name: pin["sha256"] for name, pin in mast["source"]["files"].items()} == PLAN_PINS
    human = mast["human_data"]
    assert human["revision"] == "95118ac951421753cf1deb87ddea3b01e693c41b" and human["redirected_from"] == "mcemri/MAD"
    assert human["files"]["MAD_human_labelled_dataset.json"] == {
        "sha256": "30a0c4075078e9a1b8c39bc608d2b5156cc64c6bda1f6fd262786eb81ff4a286", "bytes": 2662908, "rows": 19}
    assert human["full_file"]["needed"] is False
    assert mast["crosswalk"]["sha256"] == hashlib.sha256(CROSSWALK_PATH.read_bytes()).hexdigest()
    load_crosswalk(sha256=mast["crosswalk"]["sha256"])
    with pytest.raises(MastError, match="pinned"):
        load_crosswalk(sha256="0" * 64)


def test_the_crosswalk_maps_every_round_by_reviewed_text_never_one_shared_schema(crosswalk, keys):
    assert len(keys) == 14 and keys[-2:] == ("weak_verification", "no_or_incorrect_verification")
    by_key = {item["key"]: item for item in crosswalk["canonical"]}
    assert by_key["weak_verification"]["definitions_code"] == "3.2" and by_key["weak_verification"]["notebook_code"] == "3.3"
    assert by_key["no_or_incorrect_verification"]["notebook_code"] == "3.2"
    rounds = crosswalk["rounds"]
    assert {name: value["label_count"] for name, value in rounds.items()} == {
        "Round 1": 18, "Round 2": 17, "Round 3": 17, "Generlazability": 14}

    def mapped(round_name, title):
        return next(entry["canonical"] for entry in rounds[round_name]["labels"] if entry["title"] == title)

    assert mapped("Round 1", "Lack of critical verification") == "weak_verification"
    assert mapped("Round 1", "Lack of result verification") == "no_or_incorrect_verification"
    assert mapped("Round 1", "Backtracking interruption") == "loss_of_conversation_history"
    assert mapped("Generlazability", "No or Incomplete Verification") == "weak_verification"
    assert mapped("Generlazability", "Incorrect Verification") == "no_or_incorrect_verification"
    assert rounds["Round 1"]["unmapped"] == ["Undetected conversation ambiguities and contradictions",
                                             "Unbatched repetitive execution", "Disagreement induced inaction",
                                             "Waiting for known information"]
    assert len(rounds["Round 2"]["unmapped"]) == 3 and rounds["Generlazability"]["unmapped"] == []
    assert all(value["canonical_absent"] == [] for value in rounds.values())
    # The same position means different labels in different rounds.
    assert rounds["Round 1"]["labels"][2]["title"] != rounds["Round 2"]["labels"][2]["title"]


def test_labels_map_by_text_hash_not_position_and_unknown_text_is_refused(crosswalk):
    rows = json.loads(STANDIN.read_text(encoding="utf-8"))
    original = map_round_labels(rows[0]["round"], rows[0]["annotations"], crosswalk)
    shuffled = copy.deepcopy(rows[0]["annotations"])
    random.Random(3).shuffle(shuffled)
    moved = map_round_labels(rows[0]["round"], shuffled, crosswalk)
    assert {k: v["majority"] for k, v in moved["mapped"].items()} == {k: v["majority"] for k, v in original["mapped"].items()}
    assert any(not item["position_matches_schema"] for item in moved["mapped"].values())
    edited = copy.deepcopy(rows[0]["annotations"])
    edited[0]["failure mode"] += "!"
    with pytest.raises(MastError, match="not in the reviewed crosswalk"):
        map_round_labels(rows[0]["round"], edited, crosswalk)
    with pytest.raises(MastError, match="no reviewed schema"):
        map_round_labels("Round 9", rows[0]["annotations"], crosswalk)
    broken = copy.deepcopy(rows[0]["annotations"])
    broken[0]["annotator_2"] = "yes"
    with pytest.raises(MastError, match="boolean or missing"):
        map_round_labels(rows[0]["round"], broken, crosswalk)
    missing = copy.deepcopy(rows[0]["annotations"])
    missing[4]["annotator_3"] = float("nan")  # the pinned file has two NaN votes
    missing[0]["annotator_3"] = None
    missing[0]["annotator_1"] = True
    missing[0]["annotator_2"] = False
    mapped = map_round_labels(rows[0]["round"], missing, crosswalk)["mapped"]
    assert mapped["unaware_of_termination_conditions"]["votes"] == [True, True, None]
    assert mapped["unaware_of_termination_conditions"]["majority"] is True
    assert mapped["disobey_task_specification"]["majority"] is None


def test_majority_of_three_is_decided_only_by_the_votes_present():
    from switchboard.eval.mast import majority_of_three

    assert majority_of_three([True, True, None]) is True and majority_of_three([False, False, None]) is False
    assert majority_of_three([True, False, None]) is None and majority_of_three([True, False, True]) is True


def test_human_calibration_keeps_votes_majorities_per_round_and_quarantines_secrets(crosswalk):
    result = human_calibration(STANDIN, crosswalk, pin=pin_of(STANDIN, 5))
    assert result["pooled"] is False and len(result["traces"]) == 5
    assert [trace["quarantined"] for trace in result["traces"]] == [False, False, False, False, True]
    first = result["traces"][0]
    assert first["modes"]["unaware_of_termination_conditions"] == {
        "votes": [True, True, True], "majority": True, "label_code": "1.5", "title": "Unaware of stopping conditions",
        "position": 4, "position_matches_schema": True}
    assert "trace" not in first and len(first["trace_sha256"]) == 64
    assert set(result["rounds"]) == {"Round 1", "Round 2", "Round 3", "Generlazability"}
    assert result["rounds"]["Round 2"]["traces"] == 2 and result["rounds"]["Round 2"]["quarantined"] == 1
    with pytest.raises(MastError, match="pinned"):
        human_calibration(STANDIN, crosswalk, pin={**pin_of(STANDIN, 5), "sha256": "0" * 64})
    with pytest.raises(MastError, match="traces"):
        human_calibration(STANDIN, crosswalk, pin=pin_of(STANDIN, 4))


@pytest.mark.skipif(not os.environ.get("SWITCHBOARD_EVAL_CACHE"), reason="needs SWITCHBOARD_EVAL_CACHE with the pinned MAST data")
def test_the_real_pinned_human_file_maps_all_19_traces(crosswalk):
    from switchboard.eval.marble import load_lock, marble_cache_layout

    lock = load_lock()
    path = marble_cache_layout(os.environ["SWITCHBOARD_EVAL_CACHE"], lock)["mast_data"] / "MAD_human_labelled_dataset.json"
    if not path.is_file():
        pytest.skip("the pinned human file is not in the cache")
    result = human_calibration(path, crosswalk, pin=lock["mast"]["human_data"]["files"]["MAD_human_labelled_dataset.json"])
    assert len(result["traces"]) == 19 and {k: v["traces"] for k, v in result["rounds"].items()} == {
        "Round 1": 5, "Round 2": 5, "Round 3": 5, "Generlazability": 4}
    # The three AppWorld traces match the generic credential-assignment pattern and are quarantined, never sent.
    quarantined = [(trace["trace_id"], trace["mas_name"]) for trace in result["traces"] if trace["quarantined"]]
    assert quarantined == [("0", "AppWorld"), ("5", "AppWorld"), ("11", "AppWorld")]
    # Trace 18's two NaN votes sit beside two agreeing votes, so no majority is undetermined.
    assert all(not value["undetermined"] for value in result["rounds"].values())
    votes = result["traces"][18]["modes"]["weak_verification"]["votes"]
    assert votes[2] is None and result["traces"][18]["modes"]["weak_verification"]["majority"] is not None


def judgment(keys, **positives):
    modes = {key: {"present": False, "evidence_refs": []} for key in keys}
    for key, refs in positives.items():
        modes[key] = {"present": True, "evidence_refs": refs}
    return json.dumps({"task_completed": "no", "modes": modes, "summary": "s"})


def test_judgments_are_strict_and_invalid_output_never_becomes_no(keys):
    refs = ["L00001", "L00002"]
    valid = parse_judgment(judgment(keys, step_repetition=["L00002"]), keys=keys, valid_refs=refs)
    assert valid["status"] == "valid" and valid["modes"]["step_repetition"]["present"] is True
    cases = {
        "not_json": "yes no yes",
        "fields": json.dumps({"task_completed": "no", "modes": {}}),
        "modes:missing_or_extra": json.dumps({"task_completed": "no", "summary": "", "modes": {keys[0]: {
            "present": False, "evidence_refs": []}}}),
        "positive_without_evidence": judgment(keys, step_repetition=[]),
        "unknown_ref": judgment(keys, step_repetition=["L00099"]),
        "task_completed": json.dumps({"task_completed": "maybe", "modes": {}, "summary": ""}),
    }
    for reason, content in cases.items():
        parsed = parse_judgment(content, keys=keys, valid_refs=refs)
        assert parsed["status"] == "judge_invalid" and reason in parsed["reason"] and parsed["modes"] is None, reason
    ambiguous = json.loads(judgment(keys))
    ambiguous["modes"]["step_repetition"]["evidence_refs"] = ["L00001"]
    assert "ambiguous" in parse_judgment(json.dumps(ambiguous), keys=keys, valid_refs=refs)["reason"]
    assert parse_judgment(None, keys=keys, valid_refs=refs)["status"] == "judge_invalid"
    schema = judge_schema(keys)
    assert schema["additionalProperties"] is False and schema["properties"]["modes"]["required"] == list(keys)


def test_chunks_cover_every_event_and_long_events_do_not_fit(keys):
    events = trace_from_text("".join(f"line {i} " + "w " * 20 + "\n" for i in range(30)))
    packed = chunk_events(events, budget_tokens=200, count_tokens=lambda text: len(text.split()))
    assert packed["status"] == "ok" and len(packed["chunks"]) > 1
    assert sum(item["events"] for item in packed["coverage"]) == 30 and packed["coverage"][0]["first"] == "L00001"
    long = chunk_events([TraceEvent("L00001", "x " * 500)], budget_tokens=200, count_tokens=lambda t: len(t.split()))
    assert long["status"] == "did_not_fit" and "L00001" in long["reason"] and long["chunks"] == []
    assert "context_required" in chunk_events(events, budget_tokens=10, count_tokens=len, overhead_tokens=10)["reason"]
    parsed = [{"status": "valid", "task_completed": "no", "modes": {k: {"present": k == "step_repetition",
                                                                        "evidence_refs": ["a"] if k == "step_repetition" else []}
                                                                    for k in keys}},
              {"status": "valid", "task_completed": "yes", "modes": {k: {"present": False, "evidence_refs": []} for k in keys}}]
    merged = merge_chunks(parsed, keys=keys)
    assert merged["status"] == "valid" and merged["task_completed"] == "no"
    assert merged["modes"]["step_repetition"] == {"present": True, "evidence_refs": ["a"]}
    assert merge_chunks([*parsed, {"status": "judge_invalid", "reason": "x"}], keys=keys)["status"] == "judge_invalid"


def test_cohen_kappa_matches_hand_values_and_names_undefined_cases():
    value = cohen_kappa([(True, True), (True, False), (False, False), (False, False)])
    assert value["observed"] == 0.75 and value["expected"] == 0.5 and value["kappa"] == 0.5 and value["n"] == 4
    assert cohen_kappa([])["null_reason"] == "no_valid_pairs"
    constant = cohen_kappa([(False, False)] * 3)
    assert constant["kappa"] is None and "constant" in constant["null_reason"] and constant["observed"] == 1.0
    assert cohen_kappa([(True, False), (False, True)])["kappa"] == -1.0


def label(trace_id, keys, *, positives=(), cohort="live", refs=("L00001",)):
    modes = {key: {"present": key in positives, "evidence_refs": list(refs) if key in positives else []} for key in keys}
    return MastHandLabel(trace_id, "reviewer", cohort, "no", modes)


def test_agreement_lists_invalid_judgments_and_reports_every_disagreement(crosswalk, keys):
    labels = [label("a", keys, positives=("step_repetition",)), label("b", keys), label("c", keys), label("d", keys)]
    judged = {"a": {"status": "valid", "task_completed": "no", "modes": json.loads(judgment(keys, step_repetition=["x"]))["modes"]},
              "b": {"status": "valid", "task_completed": "yes", "modes": json.loads(judgment(keys, task_derailment=["y"]))["modes"]},
              "c": {"status": "judge_invalid", "reason": "not_json", "modes": None}}
    result = agreement(labels, judged, crosswalk=crosswalk, cohort="live", links={"b": "run/b"})
    assert result["pairs"] == 2 and result["unmatched"] == ["d"]
    assert result["listed"] == {"judge_invalid": [{"trace_id": "c", "reason": "not_json"}]}
    assert result["per_mode"]["step_repetition"]["tp"] == 1 and result["per_mode"]["task_derailment"]["fp"] == 1
    assert result["false_positive"] == 1 and result["false_negative"] == 0
    assert result["exact_set"] == {"agree": 1, "n": 2, "rate": 0.5}
    assert result["per_category"]["FC2"]["fp"] == 1 and result["per_category"]["FC1"]["tp"] == 1
    assert result["disagreements"] == [{"trace_id": "b", "mode": "task_derailment", "category": "FC2", "hand": False,
                                        "judge": True, "hand_refs": [], "judge_refs": ["y"], "link": "run/b"}]
    assert result["task_completed"] == {"agree": 1, "n": 2}
    mix = failure_mix([{**judged["a"], "trace_id": "a", "topology": "sas"}, {**judged["c"], "trace_id": "c", "topology": "sas"}],
                      crosswalk=crosswalk, group=lambda item: item["topology"])
    assert mix["sas"]["valid"] == 1 and mix["sas"]["listed"] == {"judge_invalid": ["c"]}
    assert mix["sas"]["categories"] == {"FC1": 1, "FC2": 0, "FC3": 0} and mix["sas"]["denominator"] == 1


def test_hand_labels_need_thirty_failed_traces_and_evidence_for_positives(tmp_path, crosswalk, keys):
    path = tmp_path / "labels.jsonl"
    rows = [{"trace_id": f"t{i}", "reviewer": "r", "cohort": "live", "task_completed": "no",
             "modes": {key: {"present": key == "step_repetition" and i == 0, "evidence_refs": ["L00001"]
                             if key == "step_repetition" and i == 0 else []} for key in keys}} for i in range(30)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    labels = load_hand_labels(path, crosswalk=crosswalk, cohort="live", require=30,
                              refs={f"t{i}": ["L00001"] for i in range(30)})
    assert len(labels) == 30 and labels[0].positives == frozenset({"step_repetition"})
    with pytest.raises(MastError, match="31 failed traces are required"):
        load_hand_labels(path, crosswalk=crosswalk, cohort="live", require=31)
    with pytest.raises(MastError, match="not in the trace"):
        load_hand_labels(path, crosswalk=crosswalk, cohort="live", refs={"t0": ["L00002"]})
    rows[1]["modes"]["task_derailment"] = {"present": True, "evidence_refs": []}
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(MastError, match="needs an event reference"):
        load_hand_labels(path, crosswalk=crosswalk, cohort="live")


def test_the_local_judge_is_recorded_constrained_and_replays_without_a_model(tmp_path, crosswalk, keys):
    from plumbline.eval.broker import BrokerRecorder, ScriptedChatService
    from tidemark.scheduler import SchedulerPlan

    from switchboard.eval.gates import mast_script
    from switchboard.eval.public_broker import SwitchboardPublicBroker, local_profiles, profile_names
    from switchboard.runtime import SwitchboardRuntime

    service = ScriptedChatService(mast_script(keys))
    traces = {"ok": trace_from_text("plan\nrepeat MARK:valid\n"), "bad": trace_from_text("MARK:noref\n"),
              "secret": trace_from_text("token = hf_" + "Q" * 30 + "\n")}
    with SwitchboardRuntime(SchedulerPlan(2)) as runtime:
        profiles = local_profiles()
        broker = SwitchboardPublicBroker(lambda _: service, runtime, profiles=profiles)
        judge = LocalMastJudge(broker, profile_names(profiles)["judge"], "definitions", crosswalk,
                               lambda text: len(text.split()), budget_tokens=4000,
                               sampling={"temperature": 0.0, "seed": 0, "max_tokens": 128})
        first = {name: judge.judge(name, events, recorder=BrokerRecorder(tmp_path / f"{name}.jsonl"))
                 for name, events in traces.items()}
        calls = len(service.calls)
        replay = {name: judge.judge(name, events, recorder=BrokerRecorder(tmp_path / f"{name}.jsonl", allow_live=False))
                  for name, events in traces.items()}
        leases = broker.stats()["leases"]
    assert first["ok"]["status"] == "valid" and first["ok"]["modes"]["step_repetition"]["evidence_refs"] == ["L00001"]
    assert first["bad"]["status"] == "judge_invalid" and first["bad"]["modes"] is None
    assert first["secret"]["status"] == "quarantined" and first["secret"]["requests"] == []
    assert calls == 2 and len(service.calls) == calls and replay == first and leases == {"judge": 2}
    assert all(call["temperature"] == 0.0 for call in service.calls)


def test_failed_traces_are_selected_deterministically_and_read_from_episode_journals(tmp_path):
    rows = [{"episode_id": f"e{i:02d}", "outcome": "failure" if i % 2 else "success", "success": not i % 2,
             "topology": "sas", "task_id": f"t{i}", "family": "parallel"} for i in range(80)]
    chosen = select_failed(rows, count=30, seed=0)
    assert len(chosen) == 30
    assert {item["episode_id"] for item in chosen} == {item["episode_id"] for item in select_failed(list(reversed(rows)),
                                                                                                     count=30, seed=0)}
    assert all(int(item["episode_id"][1:]) % 2 for item in chosen)
    assert [item["episode_id"] for item in chosen] == sorted(item["episode_id"] for item in chosen)
    episode = tmp_path / "ep"
    (episode / "a01" / "broker").mkdir(parents=True)
    (episode / "a01" / "broker" / "attempt.jsonl").write_text('{"event":"x"}\n\n{"event":"y"}\n', encoding="utf-8")
    (episode / "a01" / "broker.jsonl").write_text('{"secret":"no"}\n', encoding="utf-8")
    events = trace_from_episode(episode)
    assert [event.ref for event in events] == ["a01/broker/attempt.jsonl#1", "a01/broker/attempt.jsonl#3"]


def test_calibration_agreement_is_per_round_against_majorities(crosswalk, keys):
    result = human_calibration(STANDIN, crosswalk, pin=pin_of(STANDIN, 5))
    judged = {trace["trace_id"]: {"status": "valid", "modes": {key: {"present": bool(trace["modes"][key]["majority"]),
                                                                     "evidence_refs": []} for key in keys}}
              for trace in result["traces"][:3]}
    judged[result["traces"][3]["trace_id"]] = {"status": "judge_invalid", "modes": None}
    calibration = calibration_agreement(result, judged, crosswalk=crosswalk)
    assert calibration["pooled"] is False
    assert calibration["rounds"]["Round 1"]["per_mode"]["step_repetition"]["rate"] == 1.0
    assert calibration["rounds"]["Generlazability"]["listed"] == {"judge_invalid": [result["traces"][3]["trace_id"]]}
    assert calibration["rounds"]["Round 2"]["listed"] == {"quarantined": [result["traces"][4]["trace_id"]]}
