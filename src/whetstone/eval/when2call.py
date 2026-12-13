"""Ordered MCQ scores and a distinct, closed local judge cohort."""
import math
from statistics import mean
from toolsmith.json_utils import strict_json_loads

CLASSES = ("direct", "tool_call", "request_for_info", "cannot_answer")


def label(name):
    return "direct" if name == "direct_answer" else name


def score(doc, likelihoods):
    names = [label(k) for k in doc["answers"]]
    target = label(doc["correct_answer"])
    if likelihoods is None:
        return {"status": "unsupported:logprobs", "correct": None}
    if (len(names) != 4 or set(names) != set(CLASSES) or target not in names or len(likelihoods) != len(names)
            or not all(math.isfinite(v) for v in likelihoods)):
        return {"status": "harness_failure", "correct": None}
    prediction = names[max(range(4), key=likelihoods.__getitem__)]
    return dict(status="scored", target=target, prediction=prediction, correct=prediction == target,
                no_tools=not doc["tools"], target_index=names.index(target))


def metrics(rows):
    usable = [r for r in rows if r["status"] == "scored"]
    scores = []
    for name in CLASSES:
        tp = sum(r["target"] == name == r["prediction"] for r in usable)
        denominator = sum((r["target"] == name) + (r["prediction"] == name) for r in usable)
        if denominator:
            scores.append(2*tp/denominator)
    empty = [r for r in usable if r["target"] == "cannot_answer" and r["no_tools"]]
    return dict(valid=len(usable), excluded=len(rows)-len(usable),
                accuracy=mean(r["correct"] for r in usable) if usable else None,
                macro_f1=mean(scores) if scores else None, hallucination_denominator=len(empty),
                hallucination_rate=mean(r["prediction"] == "tool_call" for r in empty) if empty else None)


def judge(reply, target, *, truncated=False, profile="base8b"):
    try:
        data = strict_json_loads(reply)
        value = label(data["classification"])
        if set(data) != {"classification"} or value not in CLASSES or truncated or profile != "base8b":
            raise ValueError
    except (KeyError, ValueError, TypeError):
        return dict(status="judge_invalid", correct=None)
    return dict(status="scored", cohort="local_judge_noncomparable", prediction=value, correct=value == label(target))


def convert_tools(entries):
    import json
    converted = []
    for text in entries:
        for source, target in (("float","string"), ("integer","string"), ("dict","object"), ("tuple","object")):
            text = text.replace(source, target)
        function = json.loads(text)
        function["name"] = function["name"].replace(".", "_")
        schema = function["parameters"]
        schema["type"] = "object"
        for prop in schema["properties"].values():
            prop["type"] = "string"
        converted.append(dict(type="function", function=function))
    return converted
