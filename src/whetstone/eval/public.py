"""Local two-sided benchmark phases, closed-judge calls and record-only paired decisions."""
import json
import os
from contextlib import contextmanager
from pathlib import Path

from plumbline.eval.broker import BrokerError, BrokerRecorder, InfrastructureError, PlumblineModelBroker
from plumbline.runner import copy_verified
from toolsmith.api import ToolsmithService
from toolsmith.evaluation.bfcl_adapter import decoded_calls
from toolsmith.evaluation.models import canonical_hash
from toolsmith.repair import RepairPolicy

from ..profiles import STUDENT_PROFILE, TEACHER_PROFILE
from ..training.config import checked, digest, read, require
from . import bfcl, forgetting, when2call
from .drivers.when2call import prompt
from .environment import invoke, probe, roots
from .gates import paired_scores
from .matrix import BASE, REFERENCE, SELECTED

SIDES = (BASE, SELECTED)


@contextmanager
def session(evaluation, side, name, grammar=False):
    ctx = evaluation.ctx
    root = evaluation.root / "calls" / name / side
    root.mkdir(parents=True, exist_ok=True)
    path = root / "replies.jsonl"
    recorder = BrokerRecorder(path)
    require(not recorder.torn, "invalid_evidence")
    profile = TEACHER_PROFILE if side == REFERENCE else STUDENT_PROFILE
    with evaluation.server(side) as (client, renderer, shape):
        with ctx.runtime_factory(shape["agent_slots"], 1, root) as runtime:
            runtime.set_phase("scored")
            broker = PlumblineModelBroker(lambda owner: ToolsmithService(client, renderer, profile=profile,
                                            use_grammars=grammar, repair_policy=RepairPolicy(max_repairs=0)),
                                         runtime, profiles={side: dict(model=profile.model, local=True)},
                                         max_tokens=2048, secrets=ctx.secrets, recorder=recorder)
            yield broker
    for file in root.glob("*.jsonl"):
        copy_verified(file, evaluation.drive / file.relative_to(evaluation.root))


def request(broker, key, messages, tools=(), *, schema=None, cap=512):
    profile = next(iter(broker.profiles))
    record = dict(request_id=key, episode_id=key, call_name="judge" if schema else "agent",
                  purpose="judge" if schema else "agent", model_profile=profile, messages=messages,
                  tools=list(tools), sampling=dict(seed=42, temperature=0, max_tokens=cap), schema=schema)
    try:
        reply = broker.handle(record)
        choice = reply["choices"][0]
        status = reply["plumbline"]["status"]
        if choice["finish_reason"] == "length":
            status = "model_output_invalid"
        return status, choice["message"], [{c["name"]:c["arguments"]} for c in decoded_calls(reply)]
    except InfrastructureError:
        return "infrastructure", {}, []
    except BrokerError as exc:
        return ("ineligible:constraint_unsupported" if exc.code == "constraint_unsupported" else "harness_failure"), {}, []
    except (TypeError, KeyError, ValueError):
        return "model_output_invalid", {}, []


def judge_rows(evaluation, task, rows):
    chat = task == "chat"
    labels = ["pass","fail"] if chat else ["direct_answer","tool_call","request_for_info","cannot_answer"]
    schema = dict(type="object", properties={"classification":dict(type="string", enum=labels)},
                  required=["classification"], additionalProperties=False)
    results = []
    with session(evaluation, REFERENCE, task+"-judge", True) as broker:
        for row in rows:
            item, answer = row["item"], row["answer"]
            if chat:
                text = forgetting.declaration()["tasks"]["chat"]["rubric"] + "\n" + json.dumps([item["text"], answer])
            else:
                text = prompt(roots(os.environ)["when2call"] / "evaluation/llm_as_a_judge/run_openai_judge.py",
                              item, answer)
            judge_id = canonical_hash(row)
            status, message, _ = request(broker, judge_id, [{"role":"user","content":text}], schema=schema)
            raw = message.get("content") or ""
            if row["status"] != "ok":
                verdict = dict(status=row["status"], correct=False if row["status"]=="model_output_invalid" else None)
            elif chat:
                try:
                    value = json.loads(raw)["classification"] if status == "ok" else None
                except (KeyError, TypeError, ValueError):
                    value = None
                verdict = forgetting.score("chat", None, value)
            else:
                verdict = when2call.judge(raw, item["correct_answer"], truncated=status!="ok")
            results.append(dict(verdict, id=row["id"], side=row["side"], seed=42, category=task,
                                cohort="local_judge_noncomparable", response_sha256=canonical_hash(answer),
                                judgment_sha256=canonical_hash(raw), judge_id=judge_id, gold=item.get("correct_answer")))
    return results


def single(evaluation, category, grammar):
    cases = invoke("bfcl", "bfcl", category=category)
    rows = []
    for side in SIDES:
        with session(evaluation, side, category+str(grammar), grammar) as broker:
            pending = []
            for case in cases:
                status = bfcl.eligibility(category, case["tools"], grammar)
                calls = []
                if status == "eligible":
                    status, _, calls = request(broker, case["id"], case["messages"], case["tools"])
                pending.append(dict(case, category=category, calls=calls, status=status, registry_model="whetstone"))
            scored = invoke("bfcl", "ast", items=pending)
            for item, result in zip(pending, scored, strict=True):
                rows.append(dict(result, side=side, grammar=grammar, id=item["id"], seed=42, category=category,
                                 prediction_sha256=canonical_hash(item["calls"]), input_status=item["status"]))
    return rows


def response_text(message, calls, stops):
    if calls:
        name, arguments = next(iter(calls[0].items()))
        text = json.dumps({"name": name, "arguments": arguments})
    else:
        text = (message.get("content") or "").strip()
    for stop in stops:
        text = text.split(stop)[0]
    return text


def generations(evaluation, task):
    if task == "when2call_judge":
        docs = [json.loads(line) for line in (roots(os.environ)["when2call"]/"test/when2call_test_llm_judge.jsonl").read_text().splitlines()]
        cases = [dict(doc, id=doc["uuid"], text=doc["question"]) for doc in docs]
        spec = dict(max_tokens=512, stop=[])
    else:
        cases = invoke("lm_eval", "inputs", task=task)
        spec = forgetting.declaration()["tasks"][task]
    results, judgments = [], []
    for side in SIDES:
        with session(evaluation, side, task) as broker:
            predictions = []
            for case in cases:
                tools = []
                if task == "when2call_judge":
                    tools = when2call.convert_tools(case["tools"])
                status, message, calls = request(broker, case["id"], [dict(role="user", content=case["text"])],
                                                 tools, cap=spec["max_tokens"])
                text = response_text(message, calls, spec["stop"])
                predictions.append(dict(item=case, id=case["id"], answer=text, status=status, side=side))
        if task in ("chat","when2call_judge"):
            judgments.extend(predictions)
            continue
        official = invoke("lm_eval", "ifeval", items=[dict(doc=p["item"]["doc"], text=p["answer"])
                          for p in predictions]) if task == "ifeval" else [None]*len(predictions)
        for row, score in zip(predictions, official, strict=True):
            if row["status"] == "ok":
                result = forgetting.score(task, row["item"].get("answer"), row["answer"], official=score)
            elif row["status"] == "model_output_invalid":
                result = dict(status="scored", correct=False, failure=row["status"])
            else:
                result = dict(status=row["status"], correct=None)
            gold = str(row["item"].get("answer", "")).split("#### ")[-1].strip()
            results.append(dict(result, side=side, id=row["id"], seed=42, category=task, gold=gold,
                                response_sha256=canonical_hash(row["answer"])))
    return judge_rows(evaluation, task, judgments) if judgments else results


def mcq(evaluation):
    from .vllm_broker import VllmAdmission
    from ..artifacts import training_source

    ctx = evaluation.ctx
    spec = evaluation.frozen()["candidates"][SELECTED]
    model = os.environ.get("WHETSTONE_MODEL_DIR")
    if not model or spec["status"] != "ready":
        return [dict(category="when2call", status="unsupported:logprobs")]
    from ..profiles import load_lock
    student = load_lock().source("base4b")
    for file in (*student["weights"],"config.json","tokenizer.json","tokenizer_config.json","model.safetensors.index.json"):
        require(digest(Path(model) / file) == student["files"][file]["sha256"], "model_identity_mismatch")
    training = training_source(ctx.local / spec["source"]["run_id"])
    require(training["identity_sha256"] == spec["source"]["identity_sha256"])
    adapter = training["checkpoint"]
    data = roots(os.environ)["when2call"] / "test/when2call_test_mcq.jsonl"
    docs = [json.loads(line) for line in data.read_text().splitlines()]
    rows = []
    for side in SIDES:
        with VllmAdmission(side, 1).leased("mcq"):
            results = invoke("when2call", "mcq", model=model, adapter=adapter if side == SELECTED else None)
        for doc, result in zip(docs, results, strict=True):
            require(doc["uuid"] == result["id"])
            rows.append(dict(when2call.score(doc, result["likelihoods"]), **result, category="when2call",
                             order=list(doc["answers"]), gold=doc["correct_answer"], seed=42, side=side))
    return rows


def phase(evaluation, name, environments):
    freeze = evaluation.frozen()
    filename = name+".json"
    path = evaluation.root / filename
    if path.exists():
        data = checked(read(path))
        require(data["freeze"] == freeze["sha256"])
        return data
    require(probe() == environments, "environment_changed")
    rows = []
    if name == "public":
        jobs = [(cat,"bfcl") for cat in bfcl.SINGLE] + [("when2call","when2call"),("when2call_judge","when2call")]
        rows.append(dict(category="web_search",status="unsupported:web_search_backend"))
    else:
        jobs = [(task,"lm_eval") for task in forgetting.declaration()["tasks"]]
    for task, engine in jobs:
        status = environments[engine]["status"]
        if freeze["candidates"][SELECTED]["status"] != "ready":
            status = "unsupported:artifact_missing"
        if status != "ready":
            rows.append(dict(category=task,status=status))
            continue
        if task=="format_sensitivity":
            rows.append(dict(category=task,status="non_scoring",reason="unsupported:format_driver"))
            continue
        if engine=="bfcl":
            for grammar in (True, False):
                rows.extend(single(evaluation, task, grammar))
        elif task=="when2call":
            rows.extend(mcq(evaluation))
        else:
            rows.extend(generations(evaluation, task))
    if name == "public" and environments["bfcl"]["status"] == "ready":
        selected = read(roots(os.environ)["bfcl"]/"data/BFCL_v4_format_sensitivity.json")
        for item in list(rows):
            if item.get("id") in selected.get(item["category"], []):
                rows.append(dict(category="format_sensitivity", id=item["id"], underlying=item["category"],
                                 side=item["side"], grammar=item["grammar"], format="native", status="non_scoring",
                                 valid=item["status"]=="scored" and item.get("failure")!="model_output_invalid"))
    if name == "public":
        from .interactive import coverage
        rows.extend(coverage(evaluation, environments))
    links = {}
    for path in (evaluation.root / "calls").glob("*/*/replies.jsonl"):
        group = path.parent.parent.name
        if (group.startswith(("mmlu_pro", "gsm8k", "ifeval", "chat"))) == (name == "forgetting"):
            links[str(path.relative_to(evaluation.root))] = digest(path)
    return evaluation.retain(filename, dict(version=1, official=False, freeze=freeze["sha256"], rows=rows, links=links))


def decisions(public, memory):
    results = {}
    for category in ("irrelevance","live_irrelevance","when2call",*forgetting.declaration()["tasks"]):
        rows = [r for r in public + memory if r["category"] == category and r.get("grammar", True)]
        if category=="when2call":
            rows = [r for r in rows if r.get("target") != "tool_call"]
        left, right = ([r for r in rows if r.get("side")==side] for side in SIDES)
        expected = [(r["id"], r["seed"]) for r in left]
        margin = 0
        if category in forgetting.declaration()["tasks"]:
            expected = [(str(i),42) for i in forgetting.declaration()["tasks"][category]["ids"]]
            margin = forgetting.declaration()["margin"]
        results[category] = paired_scores(left, right, expected, margin)
        if category == "when2call":
            for label in ("direct","cannot_answer","request_for_info"):
                subset = [[r for r in side if r.get("target")==label] for side in (left,right)]
                result = paired_scores(*subset, [(r["id"],r["seed"]) for r in subset[0]])
                results[category][label] = result
                from .gates import verdict
                results[category]["status"] = verdict([results[category]["status"], result["status"]])
    return results


def verify_scores(root, record):
    """Recompute decisions from linked replies, likelihoods and isolated checker outputs."""
    replies = {}
    for filename in record["links"]:
        path = root / filename
        require(path.resolve().is_relative_to(root.resolve()) and digest(path) == record["links"][filename],
                "invalid_evidence")
        recorder = BrokerRecorder(path, allow_live=False)
        require(not recorder.torn, "invalid_evidence")
        for entry in recorder.records():
            key = (path.parent.parent.name, path.parent.name, entry["episode_id"])
            require(key not in replies and entry["model_profile"] == key[1], "invalid_evidence")
            replies[key] = entry["response"]
    tasks = forgetting.declaration()["tasks"]
    for row in record["rows"]:
        if row.get("status") != "scored":
            continue
        task, side, key = row["category"], row["side"], row["id"]
        if task == "when2call":
            doc = dict(answers=dict.fromkeys(row["order"]), correct_answer=row["gold"],
                       tools=[] if row["no_tools"] else [True])
            derived = when2call.score(doc, row["likelihoods"])
        else:
            group = task + str(row["grammar"]) if task in bfcl.SINGLE else task
            response = replies.get((group, side, key))
            require(response is not None, "missing_response")
            choice = response["choices"][0]
            status = response["plumbline"]["status"]
            if choice["finish_reason"] == "length":
                status = "model_output_invalid"
            calls = [{c["name"]: c["arguments"]} for c in decoded_calls(response)]
            if task in bfcl.SINGLE:
                require(canonical_hash(calls) == row["prediction_sha256"] and status == row["input_status"],
                        "prediction_mismatch")
                derived = bfcl.verdict(task, calls, status=status, ast_valid=row["ast_valid"])
            else:
                text = response_text(choice["message"], calls, tasks.get(task, {}).get("stop", []))
                require(canonical_hash(text) == row["response_sha256"], "prediction_mismatch")
                if status == "model_output_invalid":
                    derived = dict(status="scored", correct=False)
                elif task in ("chat", "when2call_judge"):
                    judge = replies.get((task+"-judge", REFERENCE, row["judge_id"]))
                    require(judge and judge["plumbline"]["status"] == "ok" and
                            judge["choices"][0]["finish_reason"] != "length", "judge_invalid")
                    raw = judge["choices"][0]["message"]["content"]
                    require(canonical_hash(raw) == row["judgment_sha256"], "judgment_mismatch")
                    derived = (when2call.judge(raw, row["gold"]) if task == "when2call_judge" else
                               forgetting.score("chat", None, json.loads(raw)["classification"]))
                else:
                    flags = {k:v for k,v in row.items() if k.endswith("_acc")}
                    derived = forgetting.score(task, row["gold"], text, official=flags)
        require(all(row.get(k) == v for k,v in derived.items()), "verdict_mismatch")
