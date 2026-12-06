"""CPU stand-in driver for Plumbline's public-adapter tests (plumbing evidence only; never a benchmark result).

It speaks exactly the line-delimited JSON IPC of ``bfcl_driver.py``/``tau2_driver.py``
and writes evidence in their formats, but runs tiny author-written stand-in tasks
(``bfcl/`` and ``tau2/`` beside this file) with a stand-in ``add``/``mean`` mock API
and a stand-in airline/retail world. Every model call is a broker request. Test
knobs in ``task['standin']``: ``infrastructure_attempts`` (report an
infrastructure failure on the first n attempts of a unit), ``exit`` (the process
dies mid-episode), and ``oversize`` (an over-long IPC line).

Usage: ``python -s -P standin_driver.py serve`` (stdlib only).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import sys

IPC_VERSION = 1
NATIVE_KEY = "plumbline_native_calls"
HERE = os.path.dirname(os.path.abspath(__file__))
MAX_STEPS = 3


class Refused(RuntimeError):
    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


class Infra(RuntimeError):
    pass


class Channel:
    def __init__(self):
        self.input = sys.stdin.buffer
        self.output = os.fdopen(os.dup(1), "wb", buffering=0)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

    def send(self, value):
        self.output.write((json.dumps({**value, "ipc_version": IPC_VERSION}) + "\n").encode())

    def receive(self):
        line = self.input.readline()
        return json.loads(line) if line else None

    def request(self, episode_id, request):
        self.send({"type": "model_request", "episode_id": episode_id, "request": request})
        reply = self.receive()
        if reply is None:
            raise Infra("parent closed")
        if reply.get("type") == "model_error":
            error = reply.get("error") or {}
            if error.get("code") == "infrastructure":
                raise Infra(error.get("message"))
            raise Refused(error.get("code"), error.get("message"))
        return reply["response"]


def jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


SIGNATURES = {"add": ("a", "b"), "mean": ("numbers",)}


def execute(name, arguments):
    if name == "add":
        return str(int(arguments["a"]) + int(arguments["b"]))
    if name == "mean":
        values = [float(item) for item in arguments["numbers"]]
        return str(sum(values) / len(values))
    return f"Error during execution: unknown function {name}"


def call_string(name, arguments):
    return f"{name}({','.join(f'{key}={repr(value)}' for key, value in arguments.items())})"


def parse_truth(text):
    node = ast.parse(text, mode="eval").body
    arguments = {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords}
    for index, argument in enumerate(node.args):
        arguments[SIGNATURES[node.func.id][index]] = ast.literal_eval(argument)
    return node.func.id, arguments


def tools(names):
    docs = {row["name"]: row for row in jsonl(os.path.join(HERE, "bfcl", "bfcl_eval", "data", "multi_turn_func_doc",
                                                         "math_api.json"))}
    out = []
    for name in names:
        doc = docs[name]
        properties = {key: ({"type": "array", "items": {"type": "number"}} if value["type"] == "array"
                            else {"type": "integer"}) for key, value in doc["parameters"]["properties"].items()}
        out.append({"type": "function", "function": {"name": name, "description": doc["description"], "parameters": {
            "type": "object", "properties": properties, "required": doc["parameters"]["required"]}}})
    return out


def bfcl_episode(channel, episode_id, task):
    data = os.path.join(HERE, "bfcl", "bfcl_eval", "data")
    category, entry_id = task["category"], task["entry_id"]
    entry = next(row for row in jsonl(os.path.join(data, f"BFCL_v4_{category}.json")) if row["id"] == entry_id)
    truth = next(row for row in jsonl(os.path.join(data, "possible_answer", f"BFCL_v4_{category}.json"))
                 if row["id"] == entry_id)["ground_truth"]
    available = ["add"] + ([] if entry.get("missed_function") else ["mean"])
    declared = ["add", "mean"]
    messages, turns, counter, statuses = [], [], 0, []
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    for turn_index, question in enumerate(entry["question"]):
        revealed = (entry.get("missed_function") or {}).get(str(turn_index))
        if revealed:
            available += [name for name in revealed if name not in available]
            question = [{"role": "user", "content": f"New functions: {revealed}. Continue."}]
        messages += question
        steps = []
        for step in range(MAX_STEPS):
            control = task.get("control")
            if control == "null":
                calls, content = [], ""
            elif control == "reference":
                calls = [dict(zip(("name", "arguments"), parse_truth(text))) for text in truth[turn_index]] if step == 0 else []
                content = "" if calls else "Done."
            else:
                counter += 1
                response = channel.request(episode_id, {
                    "request_id": f"r{counter:05d}", "episode_id": episode_id, "call_name": "bfcl_step", "purpose": "agent",
                    "model_profile": task["model_profile"], "messages": messages, "tools": tools(available),
                    "sampling": dict(task.get("sampling") or {}), "schema": None})
                message = response["choices"][0]["message"]
                statuses.append({"turn": turn_index, "step": step, "status": response.get("plumbline", {}).get("status")})
                for key in usage:
                    usage[key] += int((response.get("usage") or {}).get(key) or 0)
                calls = [{"name": call["function"]["name"], "arguments": json.loads(call["function"]["arguments"])}
                         for call in message.get("tool_calls") or []]
                content = message.get("content")
            text = json.dumps({NATIVE_KEY: calls, "content": content}, sort_keys=True) if calls else (content or "")
            decoded = [call_string(call["name"], call["arguments"]) for call in calls]
            steps.append({"response": text, "decoded": {"calls": decoded, "error": None}})
            if not calls:
                messages.append({"role": "assistant", "content": content or ""})
                break
            ids = [f"call_{turn_index}_{step}_{index}" for index in range(len(calls))]
            messages.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": call["name"],
                                                                  "arguments": json.dumps(call["arguments"])}}
                for call_id, call in zip(ids, calls)]})
            messages += [{"role": "tool", "tool_call_id": call_id, "content": execute(call["name"], call["arguments"])}
                         for call_id, call in zip(ids, calls)]
        turns.append(steps)
    # The stand-in checker, with the official rule order (force-terminated, empty turn, state, response).
    taps, official = [], {"valid": True, "error_type": None, "error_message": None}
    model_history, truth_history, model_results = [], [], []
    for turn_index, expected in enumerate(truth):
        decoded = [step["decoded"]["calls"] for step in turns[turn_index] if step["decoded"]["calls"]]
        for calls in decoded:
            for text in calls:
                name, arguments = parse_truth(text)
                model_history.append(text)
                model_results.append(execute(name, arguments))
        truth_results = []
        for text in expected:
            name, arguments = parse_truth(text)
            truth_history.append(call_string(name, arguments))
            truth_results.append(execute(name, arguments))
        if expected and not decoded:
            official = {"valid": False, "error_type": "multi_turn:empty_turn_model_response", "error_message": "empty"}
            break
        if not expected:
            continue
        model_state, truth_state = {"MathAPI": {"history": list(model_history)}}, {"MathAPI": {"history": list(truth_history)}}
        valid = model_state == truth_state
        taps.append({"kind": "state", "valid": valid, "differences": [] if valid else ["history"], "model": model_state,
                     "ground_truth": truth_state})
        if not valid:
            official = {"valid": False, "error_type": "multi_turn:instance_state_mismatch", "error_message": "state"}
            break
        pool, covered = list(model_results), True
        for item in truth_results:
            if item in pool:
                pool.remove(item)
            else:
                covered = False
        taps.append({"kind": "response", "turn": turn_index, "valid": covered, "model": list(model_results),
                     "ground_truth": truth_results})
        if not covered:
            official = {"valid": False, "error_type": "multi_turn:execution_response_mismatch", "error_message": "resp"}
            break
    return {"kind": "multi_turn", "category": category, "entry_id": entry_id, "control": task.get("control"),
            "ground_truth": truth, "turns": turns, "declared_functions": declared, "revealed": [], "force_terminated": False,
            "official": official, "taps": taps, "invalid_outputs": 0, "statuses": statuses, "instances_removed": 0,
            "steps": sum(len(turn) for turn in turns), "model_calls": counter, "usage": usage}


def memory_episode(channel, episode_id, task):
    data = os.path.join(HERE, "bfcl", "bfcl_eval", "data")
    backend, scenario = task["backend"], task["scenario"]
    category = f"memory_{backend}"
    prerequisites = [row for row in jsonl(os.path.join(data, "memory_prereq_conversation", f"memory_{scenario}.json"))]
    expected = [row["id"].replace("memory", category, 1) for row in prerequisites]
    if expected != list(task.get("depends_on") or []):
        return {"kind": "memory_chain", "status": "harness_failure", "reason": "prerequisite_alignment",
                "found": expected, "expected": task.get("depends_on"), "model_calls": 0}
    workspace = task["workspace"]
    os.makedirs(workspace, exist_ok=True)
    snapshot = os.path.join(workspace, f"{scenario}_final.json")
    chain = []
    for row in prerequisites:
        with open(snapshot, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row["question"]) + "\n")
        chain.append({"entry_id": row["id"].replace("memory", category, 1), "turns": [], "invalid_outputs": 0,
                      "snapshot_sha256": hashlib.sha256(open(snapshot, "rb").read()).hexdigest()})
    answers = {row["id"]: row["ground_truth"] for row in jsonl(os.path.join(data, "possible_answer", "BFCL_v4_memory.json"))}
    questions = {row["id"]: row for row in jsonl(os.path.join(data, "BFCL_v4_memory.json"))}
    items, counter = [], 0
    for item_id in task["item_ids"]:
        raw = item_id.replace(category, "memory", 1)
        content = ""
        if task.get("control") != "null":
            counter += 1
            response = channel.request(episode_id, {
                "request_id": f"r{counter:05d}", "episode_id": episode_id, "call_name": "bfcl_step", "purpose": "agent",
                "model_profile": task["model_profile"], "messages": questions[raw]["question"][0], "tools": [],
                "sampling": dict(task.get("sampling") or {}), "schema": None})
            content = response["choices"][0]["message"].get("content") or ""
        found = any(answer.lower() in content.lower() for answer in answers[raw])
        items.append({"item_id": item_id, "possible_answers": answers[raw],
                      "turns": [[{"response": content, "decoded": {"calls": [], "error": None}}]],
                      "official": {"valid": found, "error_type": None if found else "agentic:answer_not_found",
                                   "error_message": None}, "invalid_outputs": 0})
    return {"kind": "memory_chain", "backend": backend, "scenario": scenario, "control": task.get("control"),
            "prerequisites": chain, "items": items, "model_calls": counter,
            "workspace_files": sorted(os.listdir(workspace))}


def tau2_episode(channel, episode_id, task):
    data = os.path.join(HERE, "tau2", "data", "tau2", "domains", task["domain"], "tasks.json")
    with open(data, encoding="utf-8") as handle:
        spec = next(item for item in json.load(handle) if item["id"] == task["task_id"])
    criteria = spec["evaluation_criteria"]
    profiles, counter, calls = task["profiles"], 0, []

    def ask(purpose, profile, messages, extra_tools=()):
        nonlocal counter
        counter += 1
        response = channel.request(episode_id, {
            "request_id": f"r{counter:05d}", "episode_id": episode_id,
            "call_name": {"agent": "agent_response", "user_simulator": "user_message", "judge": "judge_evaluation"}[purpose],
            "purpose": purpose, "model_profile": profile, "messages": messages, "tools": list(extra_tools),
            "sampling": {**((task.get("sampling") or {}).get({"user_simulator": "user"}.get(purpose, purpose)) or {}),
                         "seed": task.get("seed")}, "schema": None})
        calls.append({"request_id": f"r{counter:05d}", "purpose": purpose, "status": response["plumbline"]["status"],
                      "phase": "evaluation" if purpose == "judge" else "simulation"})
        return response["choices"][0]["message"]

    tool = {"type": "function", "function": {"name": "update_order", "description": "Update an order.", "parameters": {
        "type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}
    user_message = ask("user_simulator", profiles["user"], [{"role": "system", "content": "You are the customer."},
                                                            {"role": "user", "content": "Hi! How can I help you today?"}])
    transcript = [{"role": "assistant", "content": "Hi! How can I help you today?"},
                  {"role": "user", "content": user_message.get("content") or ""}]
    agent = ask("agent", profiles["agent"], [{"role": "system", "content": "Follow the policy."}, *transcript], [tool])
    called = bool(agent.get("tool_calls"))
    transcript.append({"role": "assistant", "content": agent.get("content"),
                       **({"tool_calls": [{"id": "call_0001", "type": "function", "function": agent["tool_calls"][0]["function"]}]}
                          if called else {})})
    if called:
        transcript.append({"role": "tool", "tool_call_id": "call_0001", "content": "updated"})
    transcript.append({"role": "user", "content": "###STOP###"})
    expects = bool(criteria["actions"])
    db = 1.0 if called == expects else 0.0
    breakdown, communicate, nl = {}, None, None
    basis = criteria["reward_basis"]
    if "DB" in basis:
        breakdown["DB"] = db
    if "COMMUNICATE" in basis:
        communicate = []
        for info in criteria["communicate_info"]:
            verdict = ask("judge", profiles["judge"], [{"role": "system", "content": "Judge."},
                                                       {"role": "user", "content": f"fact: {info}"}])
            communicate.append({"info": info, "met": "MET" in (verdict.get("content") or ""), "justification": "j"})
        breakdown["COMMUNICATE"] = 1.0 if all(item["met"] for item in communicate) else 0.0
    if "NL_ASSERTION" in basis:
        nl = []
        if criteria["nl_assertions"]:
            verdict = ask("judge", profiles["judge"], [{"role": "system", "content": "Judge."},
                                                       {"role": "user", "content": f"assertions: {criteria['nl_assertions']}"}])
            nl = [{"nl_assertion": text, "met": "MET" in (verdict.get("content") or ""), "justification": "j"}
                  for text in criteria["nl_assertions"]]
        breakdown["NL_ASSERTION"] = 1.0 if all(item["met"] for item in nl) else 0.0
    reward = 1.0
    for value in breakdown.values():
        reward *= value
    null_passes = (not expects) and all((key == "DB") or (key == "COMMUNICATE" and not criteria["communicate_info"])
                                        or (key == "NL_ASSERTION" and not criteria["nl_assertions"]) for key in basis)
    return {"domain": task["domain"], "task_id": task["task_id"], "control": task.get("control"), "status": "completed",
            "error": None, "termination_reason": "user_stop", "messages": transcript, "calls": calls,
            "reward_info": {"reward": reward, "reward_basis": basis, "reward_breakdown": breakdown,
                            "db_check": {"db_match": db == 1.0, "db_reward": db},
                            "action_checks": [{"action_reward": 1.0 if called else 0.0}] if expects else [],
                            "communicate_checks": communicate, "nl_assertions": nl, "info": {}},
            "user": {"user_turns": 2, "agent_tool_calls": int(called), "stop_token": "###STOP###", "stop_turn": 2,
                     "empty_user_messages": int(not (user_message.get("content") or "").strip()),
                     "expected_actions": len(criteria["actions"]), "expected_communication": len(criteria["communicate_info"]),
                     "early_stop_before_any_action": False},
            "null_trajectory": {"passes_reward_basis": null_passes}, "model_calls": counter}


def main():
    channel = Channel()
    channel.send({"type": "ready", "driver": "standin", "driver_version": 1, "python": sys.version.split()[0]})
    while True:
        message = channel.receive()
        if message is None or message.get("type") == "shutdown":
            return 0
        episode_id, task = message["episode_id"], message["task"]
        knobs = task.get("standin") or {}
        try:
            attempt_dir = os.path.dirname(task["evidence_path"])
            unit_dir = os.path.dirname(attempt_dir)
            marks = len([name for name in os.listdir(unit_dir) if name.startswith("standin-infra-")]) \
                if os.path.isdir(unit_dir) else 0
            if marks < int(knobs.get("infrastructure_attempts") or 0):
                open(os.path.join(unit_dir, f"standin-infra-{marks}"), "w").close()
                raise Infra("stand-in transport failure")
            if knobs.get("oversize"):
                channel.output.write(b"x" * (int(knobs["oversize"]) + 10) + b"\n")
            if knobs.get("exit"):
                os._exit(3)
            if task.get("kind") == "memory_chain":
                evidence = memory_episode(channel, episode_id, task)
            elif "category" in task:
                evidence = bfcl_episode(channel, episode_id, task)
            else:
                evidence = tau2_episode(channel, episode_id, task)
            evidence.update({"version": 1, "benchmark": "tau2_bench" if "domain" in task else "bfcl",
                             "episode_id": episode_id})
            text = json.dumps(evidence, sort_keys=True)
            with open(task["evidence_path"], "w", encoding="utf-8") as handle:
                handle.write(text)
            channel.send({"type": "episode_result", "episode_id": episode_id, "result": {
                "status": "completed", "evidence_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "model_calls": evidence.get("model_calls", 0)}})
        except Infra as exc:
            channel.send({"type": "episode_error", "episode_id": episode_id,
                          "error": {"code": "infrastructure", "type": "Infra", "message": str(exc)}})
        except Refused as exc:
            channel.send({"type": "episode_error", "episode_id": episode_id,
                          "error": {"code": exc.code, "type": "Refused", "message": str(exc)}})
        except Exception as exc:  # noqa: BLE001 - reported like the real drivers, never a silent crash
            channel.send({"type": "episode_error", "episode_id": episode_id,
                          "error": {"code": "harness_exception", "type": type(exc).__name__, "message": str(exc)[:300]}})


if __name__ == "__main__":
    raise SystemExit(main())
