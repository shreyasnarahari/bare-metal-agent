"""Offline file protocol for pinned upstream conversions, log likelihoods and metrics."""
import json
import sys
from pathlib import Path

from ..forgetting import declaration
from . import bfcl_single, forgetting, when2call


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bfcl(root, category):
    from toolsmith.evaluation.bfcl_adapter import convert_bfcl_tools

    data = root / "data"
    name = f"BFCL_v4_{category}.json"
    answers = data / "possible_answer" / name
    gold = {x["id"]: x["ground_truth"] for x in lines(answers)} if answers.exists() else {}
    cases = []
    for doc in lines(data / name):
        cases.append(dict(id=doc["id"], messages=doc["question"][0], function=doc["function"],
                          tools=convert_bfcl_tools(doc["function"]), ground_truth=gold.get(doc["id"])))
    return cases


def inputs(root, task):
    import pyarrow.parquet as pq

    spec = declaration()["tasks"][task]
    if task == "ifeval":
        docs = lines(root / "ifeval/input_data.jsonl")
        return [dict(id=str(i), text=docs[i]["prompt"], doc=docs[i]) for i in spec["ids"]]
    if task == "chat":
        docs = pq.read_table(root / "chat/test_gen.parquet", columns=["messages"]).slice(0, max(spec["ids"])+1).to_pylist()
        return [dict(id=str(i), text=docs[i]["messages"][0]["content"]) for i in spec["ids"]]
    docs = pq.read_table(root / task / "test.parquet").to_pylist()
    if task == "gsm8k":
        train = pq.read_table(root / task / "train.parquet").to_pylist()
        prefix = "".join(spec["prompt"].format(**train[i]) + " " + train[i]["answer"] + "\n\n" for i in spec["shots"])
        return [dict(id=str(i), text=prefix+spec["prompt"].format(**docs[i]), answer=docs[i]["answer"]) for i in spec["ids"]]
    train = pq.read_table(root / task / "validation.parquet").to_pylist()
    by_id = {row["question_id"]: row for row in docs}
    shots = {row["question_id"]: row for row in train}
    return [dict(id=str(i), text=forgetting.mmlu_prompt(by_id[i], [shots[j] for j in spec["shots"][by_id[i]["category"]]]),
                 answer=by_id[i]["answer"]) for i in spec["ids"]]


def work(job):
    root, op = Path(job["root"]), job["op"]
    if op == "bfcl":
        return bfcl(root, job["category"])
    if op == "ast":
        return [bfcl_single.evaluate(item) for item in job["items"]]
    if op == "inputs":
        return inputs(root, job["task"])
    if op == "ifeval":
        return [forgetting.instructions(row["doc"], row["text"]) for row in job["items"]]
    if op == "mcq":
        from lm_eval.models.vllm_causallms import VLLM

        docs = lines(root / "test/when2call_test_mcq.jsonl")
        prepared = when2call.hermes(root / "evaluation/mcq/lm_eval_harness/when2call/utils.py", docs)
        kwargs = dict(pretrained=job["model"], tensor_parallel_size=1, max_model_len=16384,
                      batch_size=1, trust_remote_code=False)
        if job.get("adapter"):
            kwargs["lora_local_path"] = job["adapter"]
        model = VLLM(**kwargs)
        return [dict(id=row["uuid"], likelihoods=forgetting.likelihoods(model, row["prompt"], row["choices"]))
                for row in prepared]
    raise ValueError("unsupported")


if __name__ == "__main__":
    request, output = map(Path, sys.argv[1:])
    output.write_text(json.dumps(work(json.loads(request.read_text())), allow_nan=False))
