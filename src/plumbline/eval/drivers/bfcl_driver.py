"""BFCL V4 multi-turn and memory driver: BFCL's own multi-turn control flow, executor, and checker, models via the broker.

Usage (pinned isolated interpreter only)::

    python -s -P bfcl_driver.py serve          # line-delimited JSON IPC (plumbline.eval.broker.DriverProcess)
    python -s -P bfcl_driver.py probe REQ OUT  # versions, APIs, and installed-file hashes against the lock

Each episode runs BFCL's real ``BaseHandler.inference`` prompting flow through a
reviewed ``PlumblineBFCLHandler(QwenFCHandler)`` (every shim is listed in
``evaluation/locks/plumbline.json``):

* ``_query_prompting`` sends ``inference_data['message']`` and the episode's
  tools (``inference_data['function']`` converted by BFCL's own
  ``convert_to_tool``) to the parent's native-chat broker; no OpenAI client,
  server setup, or network is used (``spin_up_local_server`` is never called:
  even with ``skip_server_setup=True`` it polls ``{base_url}/models``).
* ``_parse_query_response_prompting`` keeps Toolsmith's validated native calls
  and content plus the exact assistant message; ``model_responses`` is their
  canonical JSON, never reconstructed raw model text.
* ``decode_execute``/``decode_ast`` translate native calls with BFCL's
  ``convert_to_function_call``; upstream's string ``eval`` of model text is never
  used, and every call string must parse (``ast``) as a call of a declared
  function with literal keyword arguments before the pinned executor sees it.
* Assistant/tool history keeps native ``tool_call_id`` pairing (deterministic
  ids per episode, so recorded replies match on resume); miss_func held-out
  docs join the native tool list on their reveal turn, as BFCL's FC path does,
  besides upstream's user message.
* Executor instances live in ``multi_turn_utils`` module globals keyed by model
  name; each episode uses a unique model name and its instances are removed
  afterwards, so a long-lived driver never carries state between trials.
* The official ``_evaluate_single_multi_turn_entry`` / ``_evaluate_single_agentic_entry``
  decide; ``state_checker``, ``response_checker``, and ``_compare_instances``
  are tapped to record canonical per-turn state and response evidence and
  upstream's decisions for model-free replay.
* Memory: ``memory_vector``'s process-global ``SentenceTransformer('all-MiniLM-L6-v2')``
  resolves to the pinned local directory on CPU (one instance per driver, exact-
  text cache, batched, capped Torch/tokenizer/BLAS/OpenMP/FAISS threads); the
  scenario's prerequisite conversations run first and write their snapshots only
  inside the episode's private workspace. ``fake_vectors`` (CPU plumbing tests
  only) replaces the encoder with declared vectors.

Controls are model-free: ``reference`` replays each turn's ground-truth calls
(positional arguments bound by the mock method's real signature) through the same
handler path, and ``null`` answers every step with nothing.
"""

from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import inspect
import io
import json
import os
import re
import sys
import time
from typing import Any

DRIVER_VERSION = 1
IPC_VERSION = 1
MAX_LINE = 16 * 1024 * 1024
MAX_DEPTH = 40


class DriverInfrastructure(RuntimeError):
    """The parent reported an infrastructure failure for a model request (the unit is retried)."""


class ModelRefused(RuntimeError):
    """The broker refused a request (invalid request, unsupported constraint, or an unrecorded replay call)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


# IPC


class Channel:
    """Protocol on the original stdout; everything upstream prints goes to stderr."""

    def __init__(self) -> None:
        self.input = sys.stdin.buffer
        self.output = os.fdopen(os.dup(1), "wb", buffering=0)
        os.dup2(2, 1)
        sys.stdout = sys.stderr

    def send(self, value: dict) -> None:
        data = (json.dumps({**value, "ipc_version": IPC_VERSION}, ensure_ascii=False) + "\n").encode()
        if len(data) > MAX_LINE:
            raise DriverInfrastructure(f"an IPC message of {len(data)} bytes exceeds the ceiling")
        self.output.write(data)

    def receive(self) -> dict | None:
        line = self.input.readline(MAX_LINE + 1)
        if not line:
            return None
        if len(line) > MAX_LINE:
            raise DriverInfrastructure("oversized IPC line from the parent")
        value = json.loads(line)
        if value.get("ipc_version") != IPC_VERSION:
            raise DriverInfrastructure("parent message without the IPC version")
        return value

    def request(self, episode_id: str, request: dict) -> dict:
        self.send({"type": "model_request", "episode_id": episode_id, "request": request})
        reply = self.receive()
        if reply is None:
            raise DriverInfrastructure("the parent closed the channel")
        if reply.get("request_id") != request["request_id"] or reply.get("episode_id") != episode_id:
            raise DriverInfrastructure("a reply for another request")
        if reply.get("type") == "model_error":
            error = reply.get("error") or {}
            if error.get("code") == "infrastructure":
                raise DriverInfrastructure(str(error.get("message"))[:300])
            raise ModelRefused(str(error.get("code")), str(error.get("message"))[:300])
        if reply.get("type") != "model_response":
            raise DriverInfrastructure(f"unexpected reply type {reply.get('type')!r}")
        return reply["response"]


# Pure helpers (also unit-tested by path from the core test suite)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def canon(value: Any, depth: int = 0) -> Any:
    """A deterministic JSON form of an executor value (public attributes of objects; sets sorted; tuples tagged)."""
    if depth > MAX_DEPTH:
        return {"__truncated__": type(value).__name__}
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and value not in (float("inf"), float("-inf")) else {"__float__": repr(value)}
    if isinstance(value, dict):
        items = [(canon(key, depth + 1), canon(item, depth + 1)) for key, item in value.items()]
        if all(isinstance(key, str) for key, _ in items):
            return {key: item for key, item in sorted(items, key=lambda pair: pair[0])}
        return {"__map__": sorted(([key, item] for key, item in items), key=lambda pair: json.dumps(pair[0], sort_keys=True))}
    if isinstance(value, list):
        return [canon(item, depth + 1) for item in value]
    if isinstance(value, tuple):
        return {"__tuple__": [canon(item, depth + 1) for item in value]}
    if isinstance(value, (set, frozenset)):
        return {"__set__": sorted((canon(item, depth + 1) for item in value), key=lambda item: json.dumps(item, sort_keys=True))}
    if hasattr(value, "__dict__"):
        return {"__class__": type(value).__name__,
                "fields": canon({key: item for key, item in vars(value).items() if not key.startswith("_")}, depth + 1)}
    return {"__repr__": repr(value)[:2000]}


def instance_state(instance: Any) -> dict:
    return canon({key: value for key, value in vars(instance).items() if not key.startswith("_")})


def strict_call(text: str, declared: set) -> str:
    """``text`` only if it parses as a single call of a declared function with literal keyword arguments."""
    try:
        node = ast.parse(text, mode="eval").body
    except SyntaxError:
        raise ValueError("call string does not parse") from None
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args:
        raise ValueError("not a keyword-only call of a plain function name")
    if node.func.id not in declared:
        raise ValueError(f"call of an undeclared function {node.func.id!r}")
    for keyword in node.keywords:
        if keyword.arg is None:
            raise ValueError("argument unpacking is not allowed")
        ast.literal_eval(keyword.value)
    return text


NATIVE_KEY = "plumbline_native_calls"


def model_responses_text(calls: list, content: Any) -> str:
    """BFCL's per-step ``model_responses``: the plain text for a text reply (as upstream's Qwen handler keeps it, so
    the agentic checker reads the real answer), or a marked canonical JSON of the validated native calls."""
    if calls:
        return json.dumps({NATIVE_KEY: [{"name": call["name"], "arguments": call["arguments"]} for call in calls],
                           "content": content}, sort_keys=True, ensure_ascii=False)
    return content if isinstance(content, str) else ""


def native_calls(text: str) -> list:
    """The native calls a ``model_responses`` string carries (``[]`` for a text reply)."""
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return []
    if isinstance(value, dict) and isinstance(value.get(NATIVE_KEY), list):
        return value[NATIVE_KEY]
    return []


def function_call_strings(calls: list, declared: set, convert: Any = None) -> list:
    """BFCL's call strings for native ``[{name, arguments}]`` (``convert`` is BFCL's ``convert_to_function_call``)."""
    if convert is None:
        def convert(items):  # the pinned convert_to_function_call's format, for pure tests
            return [f"{name}({','.join(f'{k}={repr(v)}' for k, v in args.items())})"
                    for item in items for name, args in item.items()]
    strings = convert([{call["name"]: call["arguments"]} for call in calls]) if calls else []
    return [strict_call(text, declared) for text in strings]


def parse_ground_truth(call: str) -> tuple:
    node = ast.parse(call, mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError("ground truth is not a plain call")
    return (node.func.id, [ast.literal_eval(arg) for arg in node.args],
            {keyword.arg: ast.literal_eval(keyword.value) for keyword in node.keywords})


def bind_arguments(function: Any, args: list, kwargs: dict) -> dict:
    """Positional ground-truth arguments named by the mock method's real signature (``self`` excluded)."""
    signature = inspect.signature(function)
    parameters = list(signature.parameters.values())
    if parameters and parameters[0].name == "self":
        bound = signature.bind(None, *args, **kwargs)
        bound.arguments.pop("self", None)
    else:
        bound = signature.bind(*args, **kwargs)
    return dict(bound.arguments)


# Upstream-bound pieces


class Encoder:
    """One MiniLM instance: exact-text cache, batched encodes, CPU only (module docstring)."""

    def __init__(self, model: Any, batch_size: int) -> None:
        self.model, self.batch_size, self.cache, self.encoded, self.calls = model, batch_size, {}, 0, 0

    def encode(self, sentences: Any, *args: Any, **kwargs: Any) -> Any:
        import numpy as np

        single = isinstance(sentences, str)
        texts = [sentences] if single else list(sentences)
        self.calls += 1
        pending = sorted({text for text in texts if text not in self.cache})
        if pending:
            options = {key: value for key, value in kwargs.items() if key in ("normalize_embeddings",)}
            rows = self.model.encode(pending, batch_size=self.batch_size, show_progress_bar=False, convert_to_numpy=True,
                                     **options)
            for text, row in zip(pending, rows):
                self.cache[text] = np.asarray(row, dtype="float32")
            self.encoded += len(pending)
        stacked = np.stack([self.cache[text] for text in texts]) if texts else np.zeros((0, 384), dtype="float32")
        return stacked[0] if single else stacked

    def get_sentence_embedding_dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())


class FakeModel:
    """Declared vectors instead of MiniLM (CPU plumbing evidence only; never semantic)."""

    def __init__(self, vectors: dict, dimension: int) -> None:
        self.vectors, self.dimension = vectors, dimension

    def encode(self, texts: Any, **kwargs: Any) -> Any:
        import numpy as np

        rows = []
        for text in texts:
            vector = self.vectors.get(text)
            if vector is None:  # a deterministic stand-in vector from the text's hash (declared rule)
                digest = hashlib.sha256(text.encode()).digest()
                vector = [((digest[i % len(digest)] / 255.0) - 0.5) for i in range(self.dimension)]
            row = np.asarray(vector, dtype="float32")
            norm = float(np.linalg.norm(row)) or 1.0
            rows.append(row / norm if kwargs.get("normalize_embeddings") else row)
        return np.stack(rows)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dimension


ENCODER_STATE: dict = {}


def install_encoder(embedding: dict) -> dict:
    """Route upstream's ``SentenceTransformer('all-MiniLM-L6-v2')`` to the one pinned CPU instance (before import)."""
    if "encoder" in ENCODER_STATE:
        return ENCODER_STATE["identity"]
    threads = int(embedding.get("threads") or 1)
    import sentence_transformers

    original = sentence_transformers.SentenceTransformer
    fake = embedding.get("fake_vectors")
    if fake is not None:
        model = FakeModel(fake.get("vectors") or {}, int(fake.get("dimension") or 384))
        identity = {"kind": "fake_vectors", "evidence": "plumbing_only", "dimension": model.dimension}
    else:
        import torch

        torch.set_num_threads(threads)
        model = original(embedding["model_dir"], device="cpu")
        identity = {"kind": "sentence_transformer", "device": "cpu", "threads": threads,
                    "dimension": int(model.get_sentence_embedding_dimension()), "model_dir_name": os.path.basename(
                        os.path.normpath(embedding["model_dir"]))}
    try:
        import faiss

        faiss.omp_set_num_threads(threads)
        identity["faiss_threads"] = threads
    except Exception as exc:  # noqa: BLE001 - recorded, the import itself is upstream's
        identity["faiss_threads"] = f"unavailable:{type(exc).__name__}"
    encoder = Encoder(model, int(embedding.get("batch_size") or 64))
    expected = embedding.get("name_in_upstream", "all-MiniLM-L6-v2")

    def resolve(name: Any = None, *args: Any, **kwargs: Any) -> Any:
        if name != expected:
            raise RuntimeError(f"only the pinned {expected} is available in this driver (asked for {name!r})")
        return encoder

    sentence_transformers.SentenceTransformer = resolve
    ENCODER_STATE.update(encoder=encoder, identity=identity)
    return identity


HANDLER: dict = {}
# Upstream names bound only as module globals by handler_class(): overrides' @override finds a base class by
# disassembling the defining function and accepts only LOAD_GLOBAL/LOAD_NAME loads (a local import is invisible).
QwenFCHandler: Any = None
convert_to_function_call: Any = None
override: Any = None


def handler_class() -> Any:
    if "class" in HANDLER:
        return HANDLER["class"]
    import importlib

    qwen_fc = importlib.import_module("bfcl_eval.model_handler.local_inference.qwen_fc")
    utils = importlib.import_module("bfcl_eval.model_handler.utils")
    globals().update(QwenFCHandler=qwen_fc.QwenFCHandler, convert_to_function_call=utils.convert_to_function_call,
                     override=importlib.import_module("overrides").override)

    class PlumblineBFCLHandler(QwenFCHandler):
        """Reviewed native-chat handler (module docstring); ``self.plumbline`` is the episode state."""

        @override
        def _pre_query_processing_prompting(self, test_entry: dict) -> dict:
            state = self.plumbline
            state["turn"], state["step"] = -1, 0
            state["holdout"] = copy.deepcopy(test_entry.get("missed_function", {}))
            return {"message": [], "function": list(test_entry["function"])}

        @override
        def add_first_turn_message_prompting(self, inference_data: dict, first_turn_message: list[dict]) -> dict:
            self.plumbline["turn"], self.plumbline["step"] = 0, 0
            inference_data["message"].extend(first_turn_message)
            return inference_data

        @override
        def _add_next_turn_user_message_prompting(self, inference_data: dict, user_message: list[dict]) -> dict:
            state = self.plumbline
            state["turn"] += 1
            state["step"] = 0
            revealed = state["holdout"].get(str(state["turn"]))
            if revealed:
                inference_data["function"].extend(revealed)
                state["revealed"].append({"turn": state["turn"], "functions": [doc["name"] for doc in revealed]})
            inference_data["message"].extend(user_message)
            return inference_data

        @override
        def _query_prompting(self, inference_data: dict):
            state = self.plumbline
            started = time.perf_counter()
            response = state["query"](self, inference_data)
            state["step"] += 1
            return response, time.perf_counter() - started

        @override
        def _parse_query_response_prompting(self, api_response: Any) -> dict:
            state = self.plumbline
            choice = (api_response.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            status = (api_response.get("plumbline") or {}).get("status", "ok")
            native, history_calls = [], []
            for index, call in enumerate(message.get("tool_calls") or []):
                call_id = f"call_{state['entry_index']}_{state['turn']}_{state['step'] - 1}_{index}"
                name = call["function"]["name"]
                arguments = json.loads(call["function"]["arguments"])
                native.append({"id": call_id, "name": state["tool_names"].get(name, name), "arguments": arguments})
                history_calls.append({"id": call_id, "type": "function",
                                      "function": {"name": name, "arguments": call["function"]["arguments"]}})
            content = message.get("content")
            history = {"role": "assistant", "content": content if content is not None else ("" if not history_calls else None)}
            if history_calls:
                history["tool_calls"] = history_calls
            usage = api_response.get("usage") or {}
            if status != "ok":
                state["invalid_outputs"] += 1
            state["statuses"].append({"turn": state["turn"], "step": state["step"] - 1, "status": status,
                                      "error_code": (api_response.get("plumbline") or {}).get("error_code")})
            return {"model_responses": model_responses_text(native, content),
                    "model_responses_message_for_chat_history": history, "native": native, "reasoning_content": "",
                    "input_token": int(usage.get("prompt_tokens") or 0),
                    "output_token": int(usage.get("completion_tokens") or 0)}

        @override
        def _add_assistant_message_prompting(self, inference_data: dict, model_response_data: dict) -> dict:
            inference_data["message"].append(model_response_data["model_responses_message_for_chat_history"])
            return inference_data

        @override
        def _add_execution_results_prompting(self, inference_data: dict, execution_results: list[str],
                                             model_response_data: dict) -> dict:
            native = model_response_data["native"]
            if len(native) != len(execution_results):
                raise RuntimeError("execution results are not paired with the native calls")
            for result, call in zip(execution_results, native):
                inference_data["message"].append({"role": "tool", "tool_call_id": call["id"], "content": str(result)})
            return inference_data

        @override
        def decode_execute(self, result, has_tool_call_tag):
            return function_call_strings(native_calls(result), self.plumbline["declared"], convert_to_function_call)

        @override
        def decode_ast(self, result, language, has_tool_call_tag):
            calls = native_calls(result)
            function_call_strings(calls, self.plumbline["declared"], convert_to_function_call)
            return [{call["name"]: dict(call["arguments"])} for call in calls]

    HANDLER["class"] = PlumblineBFCLHandler
    return PlumblineBFCLHandler


class Episode:
    """One BFCL episode (multi-turn entry, or a memory scenario chain) in this driver process."""

    def __init__(self, channel: Channel | None, episode_id: str, task: dict) -> None:
        self.channel, self.episode_id, self.task = channel, episode_id, task
        self.counter = 0
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}
        self.model_calls = 0
        self.prefix = "pl_" + hashlib.sha256(episode_id.encode()).hexdigest()[:16]
        self.taps: list = []

    # model calls

    def model(self, handler: Any, inference_data: dict) -> dict:
        state = handler.plumbline
        control = self.task.get("control")
        if control == "null":
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": []}}],
                    "usage": {}, "plumbline": {"status": "ok", "source": "null_control"}}
        if control == "reference":
            calls = []
            if state["step"] == 0 and state["turn"] < len(state["ground_truth"]):
                for index, text in enumerate(state["ground_truth"][state["turn"]]):
                    name, args, kwargs = parse_ground_truth(text)
                    arguments = bind_arguments(state["methods"][name], args, kwargs)
                    calls.append({"id": f"ref_{index}", "type": "function",
                                  "function": {"name": state["tool_names_reverse"].get(name, name),
                                               "arguments": json.dumps(arguments, ensure_ascii=False)}})
            return {"choices": [{"message": {"role": "assistant", "content": "" if calls else "Done.",
                                             "tool_calls": calls}}],
                    "usage": {}, "plumbline": {"status": "ok", "source": "reference_control"}}
        tools = state["convert_tools"](inference_data["function"])
        self.counter += 1
        request = {"request_id": f"r{self.counter:05d}", "episode_id": self.episode_id, "call_name": "bfcl_step",
                   "purpose": "agent", "model_profile": self.task["model_profile"],
                   "messages": copy.deepcopy(inference_data["message"]), "tools": tools,
                   "sampling": dict(self.task.get("sampling") or {}), "schema": None}
        response = self.channel.request(self.episode_id, request)
        self.model_calls += 1
        usage = response.get("usage") or {}
        for key in self.usage:
            self.usage[key] += int(usage.get(key) or 0)
        return response

    # handler construction

    def handler(self, entry: dict, ground_truth: list, entry_index: int) -> Any:
        from bfcl_eval.constants.enums import ModelStyle
        from bfcl_eval.constants.executable_backend_config import CLASS_FILE_PATH_MAPPING
        from bfcl_eval.constants.type_mappings import GORILLA_TO_OPENAPI
        from bfcl_eval.model_handler.utils import convert_to_tool

        cls = handler_class()
        handler = cls(self.prefix, float((self.task.get("sampling") or {}).get("temperature", 0.0)),
                      f"plumbline-{self.task['model_profile']}", True)
        functions = list(entry["function"]) + [doc for docs in (entry.get("missed_function") or {}).values() for doc in docs]
        names = {doc["name"] for doc in functions}
        converted = convert_to_tool(copy.deepcopy(functions), GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)
        tool_names = {}
        for doc, tool in zip(functions, converted):
            tool_names[(tool.get("function") or tool).get("name")] = doc["name"]
        methods = {}
        import importlib

        for class_name in entry.get("involved_classes") or []:
            module = importlib.import_module(CLASS_FILE_PATH_MAPPING[class_name])
            for name, member in inspect.getmembers(getattr(module, class_name), predicate=inspect.isfunction):
                if not name.startswith("_"):
                    methods[name] = member

        def convert_tools(docs: list) -> list:
            return convert_to_tool(copy.deepcopy(docs), GORILLA_TO_OPENAPI, ModelStyle.OPENAI_COMPLETIONS)

        handler.plumbline = {"query": self.model, "turn": -1, "step": 0, "holdout": {}, "declared": names,
                             "tool_names": tool_names, "tool_names_reverse": {v: k for k, v in tool_names.items()},
                             "ground_truth": ground_truth, "methods": methods, "convert_tools": convert_tools,
                             "invalid_outputs": 0, "revealed": [], "entry_index": entry_index, "statuses": []}
        return handler

    # evidence taps

    @contextlib.contextmanager
    def tapped(self):
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_checker as checker

        original = (checker.state_checker, checker.response_checker)

        def state_tap(model_instances: dict, ground_truth_instances: dict):
            outcome = original[0](model_instances, ground_truth_instances)
            self.taps.append({"kind": "state", "valid": bool(outcome["valid"]),
                              "differences": sorted((outcome.get("details") or {}).get("differences") or {}),
                              "model": {name: instance_state(item) for name, item in model_instances.items()},
                              "ground_truth": {name: instance_state(item) for name, item in ground_truth_instances.items()}})
            return outcome

        def response_tap(model_response_list: list, ground_truth_response_list: list, turn_index: int):
            outcome = original[1](model_response_list, ground_truth_response_list, turn_index)
            self.taps.append({"kind": "response", "turn": turn_index, "valid": bool(outcome["valid"]),
                              "model": [str(item) for item in model_response_list],
                              "ground_truth": [str(item) for item in ground_truth_response_list]})
            return outcome

        checker.state_checker, checker.response_checker = state_tap, response_tap
        try:
            yield
        finally:
            checker.state_checker, checker.response_checker = original

    def cleanup(self) -> int:
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils

        names = [name for name in list(vars(multi_turn_utils)) if name.startswith(self.prefix)]
        for name in names:
            del vars(multi_turn_utils)[name]
        return len(names)

    # runs

    def infer(self, handler: Any, entry: dict) -> tuple:
        with contextlib.redirect_stdout(io.StringIO()):
            return handler.inference(entry, include_input_log=False, exclude_state_log=True)

    def run_multi_turn(self) -> dict:
        from bfcl_eval.eval_checker.eval_runner import _evaluate_single_multi_turn_entry

        category, entry_id = self.task["category"], self.task["entry_id"]
        entry, answer = load_entry(category, entry_id)
        ground_truth = answer["ground_truth"]
        handler = self.handler(entry, ground_truth, 0)
        working = copy.deepcopy(entry)
        result, metadata = self.infer(handler, working)
        prompt_entry = json.loads(json.dumps(copy.deepcopy(entry), default=str))
        with self.tapped(), contextlib.redirect_stdout(io.StringIO()):
            verdict = _evaluate_single_multi_turn_entry(handler, entry_id, result, ground_truth, prompt_entry, self.prefix,
                                                        category)
        turns = [[{"response": item, "decoded": _decoded(handler, item)} for item in turn] for turn in result]
        error = verdict.get("error") or {}
        removed = self.cleanup()
        return {"kind": "multi_turn", "category": category, "entry_id": entry_id, "control": self.task.get("control"),
                "ground_truth": ground_truth, "turns": turns, "declared_functions": sorted(handler.plumbline["declared"]),
                "revealed": handler.plumbline["revealed"], "force_terminated": len(result) != len(ground_truth),
                "official": {"valid": bool(verdict.get("valid")), "error_type": error.get("error_type"),
                             "error_message": _messages(error)},
                "taps": self.taps, "invalid_outputs": handler.plumbline["invalid_outputs"],
                "statuses": handler.plumbline["statuses"], "instances_removed": removed,
                "steps": sum(len(turn) for turn in result)}

    def run_memory_chain(self) -> dict:
        from bfcl_eval.eval_checker.eval_runner import _evaluate_single_agentic_entry
        from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry, populate_initial_settings_for_memory_test_cases
        from pathlib import Path

        backend, scenario = self.task["backend"], self.task["scenario"]
        category = f"memory_{backend}"
        workspace = Path(self.task["workspace"])
        workspace.mkdir(parents=True, exist_ok=True)
        identity = install_encoder(self.task.get("embedding") or {}) if backend == "vector" else None
        with contextlib.redirect_stdout(io.StringIO()):
            entries = load_dataset_entry(category, include_prereq=True)
            answers = {row["id"]: row for row in load_ground_truth_entry(category)}
        entries = populate_initial_settings_for_memory_test_cases(entries, workspace)
        by_id = {entry["id"]: entry for entry in entries}
        prerequisites = [entry for entry in entries if "prereq" in entry["id"] and entry.get("scenario") == scenario]
        expected = list(self.task.get("depends_on") or [])
        if [entry["id"] for entry in prerequisites] != expected:
            return {"kind": "memory_chain", "status": "harness_failure", "reason": "prerequisite_alignment",
                    "found": [entry["id"] for entry in prerequisites], "expected": expected}
        chain = []
        for index, entry in enumerate(prerequisites):
            handler = self.handler(entry, [], 1000 + index)
            result, _ = self.infer(handler, copy.deepcopy(entry))
            snapshot = _latest_snapshot(workspace, scenario)
            chain.append({"entry_id": entry["id"], "turns": [list(turn) for turn in result],
                          "snapshot_sha256": snapshot, "invalid_outputs": handler.plumbline["invalid_outputs"]})
        items = []
        for offset, item_id in enumerate(self.task["item_ids"]):
            entry = by_id.get(item_id)
            if entry is None or entry.get("scenario") != scenario:
                items.append({"item_id": item_id, "status": "harness_failure", "reason": "memory_entry_not_found"})
                continue
            raw_id = item_id.replace(category, "memory", 1)  # upstream keeps the raw ids in the answer file
            if raw_id not in answers:
                items.append({"item_id": item_id, "status": "harness_failure", "reason": "memory_answer_not_found"})
                continue
            answer = answers[raw_id]["ground_truth"]
            handler = self.handler(entry, [], 2000 + offset)
            result, _ = self.infer(handler, copy.deepcopy(entry))
            prompt_entry = json.loads(json.dumps(copy.deepcopy(entry), default=str))
            with contextlib.redirect_stdout(io.StringIO()):
                verdict = _evaluate_single_agentic_entry(handler, item_id, result, answer, prompt_entry, self.prefix,
                                                         category)
            error = verdict.get("error") or {}
            items.append({"item_id": item_id, "possible_answers": answer,
                          "turns": [[{"response": step, "decoded": _decoded(handler, step)} for step in turn]
                                    for turn in result],
                          "official": {"valid": bool(verdict.get("valid")), "error_type": error.get("error_type"),
                                       "error_message": _messages(error)},
                          "last_message": verdict.get("last_non_fc_message"),
                          "invalid_outputs": handler.plumbline["invalid_outputs"],
                          "statuses": handler.plumbline["statuses"]})
        encoder = ENCODER_STATE.get("encoder")
        removed = self.cleanup()
        return {"kind": "memory_chain", "backend": backend, "scenario": scenario, "control": self.task.get("control"),
                "prerequisites": chain, "items": items, "embedding": identity,
                "encoder": {"encoded": encoder.encoded, "calls": encoder.calls} if encoder is not None else None,
                "instances_removed": removed, "workspace_files": sorted(str(path.relative_to(workspace))
                                                                        for path in workspace.rglob("*") if path.is_file())}

    def run(self) -> dict:
        started = time.perf_counter()
        kind = self.task.get("kind")
        if kind == "multi_turn":
            evidence = self.run_multi_turn()
        elif kind == "memory_chain":
            evidence = self.run_memory_chain()
        else:
            raise ValueError(f"unknown BFCL episode kind {kind!r}")
        evidence.update({"version": DRIVER_VERSION, "benchmark": "bfcl", "episode_id": self.episode_id,
                         "model_profile": self.task["model_profile"], "sampling": self.task.get("sampling"),
                         "model_calls": self.model_calls, "usage": self.usage,
                         "wall_s": round(time.perf_counter() - started, 4)})
        text = json.dumps(evidence, sort_keys=True, ensure_ascii=False)
        with open(self.task["evidence_path"], "w", encoding="utf-8") as handle:
            handle.write(text)
        summary = {"status": evidence.get("status", "completed"), "evidence_sha256": sha256_text(text),
                   "model_calls": self.model_calls, "usage": self.usage, "wall_s": evidence["wall_s"]}
        if kind == "multi_turn":
            summary.update(valid=evidence["official"]["valid"], error_type=evidence["official"]["error_type"])
        else:
            summary.update(items={item["item_id"]: (item.get("official") or {}).get("valid") for item in evidence.get("items", [])})
        return summary


def _decoded(handler: Any, item: str) -> dict:
    try:
        return {"calls": handler.decode_execute(item, has_tool_call_tag=False), "error": None}
    except Exception as exc:  # noqa: BLE001 - recorded exactly like upstream's ignored decode failures
        return {"calls": None, "error": f"{type(exc).__name__}: {str(exc)[:200]}"}


def _messages(error: dict) -> Any:
    message = error.get("error_message")
    return message if isinstance(message, (str, list, type(None))) else str(message)


def _latest_snapshot(workspace: Any, scenario: str) -> str | None:
    matches = sorted(workspace.rglob(f"{scenario}_final.json"))
    return hashlib.sha256(matches[-1].read_bytes()).hexdigest() if matches else None


ENTRY_CACHE: dict = {}


def load_entry(category: str, entry_id: str) -> tuple:
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry

    if category not in ENTRY_CACHE:
        with contextlib.redirect_stdout(io.StringIO()):
            entries = {entry["id"]: entry for entry in load_dataset_entry(category, include_prereq=False)}
            answers = {row["id"]: row for row in load_ground_truth_entry(category)}
        ENTRY_CACHE[category] = (entries, answers)
    entries, answers = ENTRY_CACHE[category]
    if entry_id not in entries or entry_id not in answers:
        raise KeyError(f"{entry_id} is not in {category}")
    return copy.deepcopy(entries[entry_id]), copy.deepcopy(answers[entry_id])


def classify(exc: BaseException) -> str:
    if isinstance(exc, DriverInfrastructure):
        return "infrastructure"
    if isinstance(exc, ModelRefused):
        return exc.code
    return "harness_exception"


def serve() -> int:
    channel = Channel()
    channel.send({"type": "ready", "driver": "bfcl", "driver_version": DRIVER_VERSION,
                  "python": sys.version.split()[0], "pid": os.getpid()})
    while True:
        message = channel.receive()
        if message is None or message.get("type") == "shutdown":
            return 0
        if message.get("type") != "episode":
            raise DriverInfrastructure(f"unexpected parent message {message.get('type')!r}")
        episode_id = message["episode_id"]
        try:
            result = Episode(channel, episode_id, message["task"]).run()
            channel.send({"type": "episode_result", "episode_id": episode_id, "result": result})
        except Exception as exc:  # noqa: BLE001 - reported to the parent with its class, never swallowed
            channel.send({"type": "episode_error", "episode_id": episode_id,
                          "error": {"code": classify(exc), "type": type(exc).__name__, "message": str(exc)[:500]}})


PROBE_MODULES = (("bfcl_eval.model_handler.local_inference.qwen_fc", "QwenFCHandler"),
                 ("bfcl_eval.model_handler.utils", "convert_to_function_call"),
                 ("bfcl_eval.model_handler.utils", "convert_to_tool"),
                 ("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils", "execute_multi_turn_func_call"),
                 ("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker", "state_checker"),
                 ("bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker", "response_checker"),
                 ("bfcl_eval.eval_checker.eval_runner", "_evaluate_single_multi_turn_entry"),
                 ("bfcl_eval.eval_checker.eval_runner", "_evaluate_single_agentic_entry"),
                 ("bfcl_eval.utils", "load_dataset_entry"), ("bfcl_eval.utils", "load_ground_truth_entry"),
                 ("overrides", "override"))


def probe(request_path: str, response_path: str) -> int:
    import importlib
    import importlib.metadata as metadata

    with open(request_path, encoding="utf-8") as handle:
        request = json.load(handle)
    versions = {}
    for name in request.get("packages", []):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    apis = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for module, attribute in PROBE_MODULES:
            try:
                apis[f"{module}.{attribute}"] = hasattr(importlib.import_module(module), attribute)
            except Exception as exc:  # noqa: BLE001 - an import failure is an unsupported environment, recorded
                apis[f"{module}.{attribute}"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    files = {}
    try:
        import bfcl_eval

        root = os.path.dirname(os.path.dirname(bfcl_eval.__file__))
        for relative in request.get("files", []):
            path = os.path.join(root, relative)
            files[relative] = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.isfile(path) else None
    except Exception as exc:  # noqa: BLE001
        files["__error__"] = type(exc).__name__
    with open(response_path, "w", encoding="utf-8") as handle:
        json.dump({"driver": "bfcl", "driver_version": DRIVER_VERSION, "python": sys.version.split()[0],
                   "versions": versions, "apis": apis, "files": files}, handle, sort_keys=True)
    return 0


def main(argv: list) -> int:
    if len(argv) >= 2 and argv[1] == "serve":
        return serve()
    if len(argv) == 4 and argv[1] == "probe":
        return probe(argv[2], argv[3])
    print("usage: bfcl_driver.py serve | probe REQUEST RESPONSE", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
