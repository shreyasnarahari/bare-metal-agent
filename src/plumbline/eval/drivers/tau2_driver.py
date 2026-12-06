"""tau2-bench 2.0 text driver: upstream's orchestrator, user simulator, and evaluator, every model call via the broker.

Usage (pinned isolated interpreter only)::

    python -s -P tau2_driver.py serve          # line-delimited JSON IPC (plumbline.eval.broker.DriverProcess)
    python -s -P tau2_driver.py probe REQ OUT  # versions, APIs, and installed-file hashes against the lock

Each episode builds a ``TextRunConfig`` (``agent='llm_agent'`` or the reference
control's ``'llm_agent_gt'``, ``user='user_simulator'``, one upstream trial,
``workers=0``, ``max_concurrency=1``, ``auto_resume=False``), loads the task with
``runner.helpers.get_tasks``, builds the orchestrator with
``runner.build.build_orchestrator(config, task, seed=, simulation_id=)``, and runs
``runner.simulation.run_simulation(orchestrator, evaluation_type=EvaluationType.ALL)``.
Plumbline owns grid, trials, and resume; nothing is saved by upstream.

Reviewed shims (and nothing else; each is listed in the lock):

* ``tau2.utils.llm_utils.completion`` is the broker shim, so upstream's
  ``generate`` (message conversion, tool schemas, response validation, stop
  behavior) is unchanged. The model name selects the purpose: the declared
  agent, user, and judge profile names are the only allowed models; any other
  name (a hosted default) is refused, never routed. Tool-call ids are assigned
  deterministically per episode so recorded replies match on resume.
* ``communicate_scoring`` is the semantic scorer with the local judge profile
  and pinned arguments; ``NLAssertionsEvaluator`` reads
  ``DEFAULT_LLM_NL_ASSERTIONS``/``_ARGS`` module constants and has no model
  argument, so the driver replaces those constants with the local judge profile.
  ``EvaluationType.ALL`` with the task's reward basis is kept: DB, actions,
  communication, and NL assertions run wherever the basis names them.
* ``tau2.runner.simulation.evaluate_simulation`` is wrapped only to tag the
  evaluation phase, so a judge/grader exception is harness evidence, never an
  agent failure.

The model-free ``null_trajectory`` control evaluates the DB and action components
of a trajectory in which the agent does nothing (no judge, no model): a task
whose DB/action checks pass on it is flagged, never silently scored.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import sys
import time
import uuid
from typing import Any

DRIVER_VERSION = 1
IPC_VERSION = 1
MAX_LINE = 16 * 1024 * 1024
STOP_TOKENS = ("###STOP###", "###TRANSFER###", "###OUT-OF-SCOPE###")
SAMPLING_PASSED = ("temperature", "seed", "max_tokens", "top_p")
SAMPLING_DROPPED = ("num_retries",)  # LiteLLM's own transport retries; the broker and unit runner own retries


class DriverInfrastructure(RuntimeError):
    """The parent reported an infrastructure failure for a model request (the unit is retried)."""


class ModelRefused(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


class Channel:
    """Protocol on the original stdout; everything upstream prints or logs goes to stderr."""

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


def plain_messages(messages: list) -> list:
    """LiteLLM-format messages as plain JSON dicts with string or null content (tool ids preserved)."""
    out = []
    for message in messages:
        item = dict(message) if isinstance(message, dict) else dict(getattr(message, "model_dump", lambda: message)())
        content = item.get("content")
        if isinstance(content, list):  # text parts only (no multimodal content is ever sent)
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        clean = {"role": item.get("role"), "content": content}
        if item.get("tool_calls"):
            clean["tool_calls"] = [{"id": call["id"], "type": "function",
                                    "function": {"name": call["function"]["name"],
                                                 "arguments": call["function"]["arguments"]
                                                 if isinstance(call["function"]["arguments"], str)
                                                 else json.dumps(call["function"]["arguments"])}}
                                   for call in item["tool_calls"]]
        if item.get("tool_call_id"):
            clean["tool_call_id"] = item["tool_call_id"]
        if clean["role"] == "tool" and clean["content"] is None:
            clean["content"] = ""
        out.append(clean)
    return out


def sampling_from(kwargs: dict, defaults: dict) -> tuple:
    """``(sampling, dropped)`` for a ``completion`` call; unknown keyword arguments are refused, never ignored."""
    unknown = sorted(set(kwargs) - set(SAMPLING_PASSED) - set(SAMPLING_DROPPED) - {"tool_choice"})
    if unknown:
        raise ModelRefused("invalid_request", f"unsupported completion arguments {unknown}")
    sampling = {key: kwargs[key] for key in SAMPLING_PASSED if kwargs.get(key) is not None}
    for key, value in defaults.items():
        sampling.setdefault(key, value)
    return sampling, sorted(key for key in SAMPLING_DROPPED if key in kwargs)


def user_evidence(messages: list, task: dict) -> dict:
    """Value-free user-simulator evidence: stop token, stop turn, agent actions, and the task's expectations."""
    user_turns, agent_calls, stop_token, stop_turn, empty_user = 0, 0, None, None, 0
    for message in messages:
        role = message.get("role")
        content = message.get("content") or ""
        if role == "user":
            user_turns += 1
            if not content.strip() and not message.get("tool_calls"):
                empty_user += 1
            for token in STOP_TOKENS:
                if token in content and stop_token is None:
                    stop_token, stop_turn = token, user_turns
        elif role == "assistant":
            agent_calls += len(message.get("tool_calls") or [])
    criteria = task.get("evaluation_criteria") or {}
    expected_actions = len(criteria.get("actions") or [])
    expected_communication = len(criteria.get("communicate_info") or [])
    early = stop_token == "###STOP###" and agent_calls == 0 and (expected_actions > 0 or expected_communication > 0)
    return {"user_turns": user_turns, "agent_tool_calls": agent_calls, "stop_token": stop_token, "stop_turn": stop_turn,
            "empty_user_messages": empty_user, "expected_actions": expected_actions,
            "expected_communication": expected_communication, "early_stop_before_any_action": early}


# Upstream-bound pieces


class Shim:
    """``tau2.utils.llm_utils.completion`` replacement for one episode (module docstring)."""

    def __init__(self, channel: Channel | None, episode_id: str, task: dict) -> None:
        self.channel, self.episode_id, self.task = channel, episode_id, task
        profiles = task["profiles"]
        self.purposes = {profiles["agent"]: "agent", profiles["user"]: "user_simulator", profiles["judge"]: "judge"}
        if len(self.purposes) != 3:
            raise ModelRefused("invalid_request", "agent, user, and judge profile names must differ")
        self.defaults = {name: dict((task.get("sampling") or {}).get(purpose_key) or {})
                         for name, purpose_key in ((profiles["agent"], "agent"), (profiles["user"], "user"),
                                                   (profiles["judge"], "judge"))}
        self.counter = 0
        self.call_ids = 0
        self.calls: list = []
        self.phase = "simulation"
        self.refused: list = []
        self.errors: list = []
        self.dropped: set = set()

    def __call__(self, model: str, messages: list, tools: Any = None, tool_choice: Any = None, **kwargs: Any) -> Any:
        purpose = self.purposes.get(model)
        if purpose is None:
            self.refused.append(model)
            self.errors.append({"code": "profile_not_allowed", "message": "undeclared model name", "purpose": None})
            raise ModelRefused("profile_not_allowed", f"{model!r} is not a declared local profile")
        sampling, dropped = sampling_from(kwargs, self.defaults[model])
        self.dropped.update(dropped)
        if tool_choice is not None and tools:
            sampling["tool_choice"] = tool_choice if isinstance(tool_choice, str) else "auto"
        self.counter += 1
        call_name = {"agent": "agent_response", "user_simulator": "user_message", "judge": f"judge_{self.phase}"}[purpose]
        request = {"request_id": f"r{self.counter:05d}", "episode_id": self.episode_id, "call_name": call_name,
                   "purpose": purpose, "model_profile": model, "messages": plain_messages(messages),
                   "tools": [dict(tool) for tool in tools or []], "sampling": sampling, "schema": None}
        try:
            response = self.channel.request(self.episode_id, request)
        except DriverInfrastructure as exc:
            self.errors.append({"code": "infrastructure", "message": str(exc)[:300], "purpose": purpose})
            raise
        except ModelRefused as exc:
            self.errors.append({"code": exc.code, "message": str(exc)[:300], "purpose": purpose})
            raise
        choice = (response.get("choices") or [{}])[0]
        message = dict(choice.get("message") or {})
        calls = []
        for call in message.get("tool_calls") or []:
            self.call_ids += 1
            calls.append({"id": f"call_{self.call_ids:04d}", "type": "function",
                          "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}})
        status = (response.get("plumbline") or {}).get("status", "ok")
        content = message.get("content")
        if status != "ok" and content is None and not calls:
            content = ""
        body = {"role": "assistant", "content": content}
        if calls:
            body["tool_calls"] = calls
        usage = response.get("usage") or {}
        self.calls.append({"request_id": request["request_id"], "purpose": purpose, "call_name": call_name,
                           "status": status, "phase": self.phase, "usage": usage,
                           "source": (response.get("plumbline") or {}).get("source")})
        import litellm

        return litellm.ModelResponse(**{
            "id": f"plumbline-{self.counter}", "model": model, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else (choice.get("finish_reason") or "stop"),
                         "message": body}],
            "usage": {key: int(usage.get(key) or 0) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}})


def build_config(task: dict, *, agent: str) -> Any:
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
    from tau2.data_model.simulation import TextRunConfig

    profiles, sampling = task["profiles"], task.get("sampling") or {}
    judge_args = dict(sampling.get("judge") or {"temperature": 0.0})
    scoring = CommunicateScoring(scorer="semantic", judge=SemanticCommunicateSettings(model=profiles["judge"],
                                                                                      model_args=judge_args))
    options = {"max_steps": int(task["max_steps"])} if task.get("max_steps") else {}
    return TextRunConfig(domain=task["domain"], agent=agent, user="user_simulator", llm_agent=profiles["agent"],
                         llm_args_agent=dict(sampling.get("agent") or {"temperature": 0.0}), llm_user=profiles["user"],
                         llm_args_user=dict(sampling.get("user") or {"temperature": 0.0}), num_trials=1,
                         max_concurrency=1, workers=0, auto_resume=False, communicate_scoring=scoring,
                         seed=int(task.get("seed") or 0), task_ids=[task["task_id"]], **options)


def null_trajectory(task_obj: Any, domain: str) -> dict:
    """The reward-basis components a do-nothing trajectory earns (no model or judge call; module docstring).

    DB/ENV_ASSERTION come from upstream's ENV evaluation and ACTION from its ACTION
    evaluation of a trajectory in which the agent only greets; COMMUNICATE and
    NL_ASSERTION cannot be judged model-free, so they count as vacuous only when the
    task lists no facts/assertions. ``passes_reward_basis`` means a do-nothing
    agent would earn the full reward: the task is flagged (``null_passes``)."""
    from datetime import datetime, timezone

    from tau2.data_model.message import AssistantMessage, UserMessage
    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.data_model.simulation import SimulationRun, TerminationReason
    from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

    now = datetime.now(timezone.utc).isoformat()
    simulation = SimulationRun(id="plumbline-null", task_id=task_obj.id, start_time=now, end_time=now, duration=0.0,
                               termination_reason=TerminationReason.USER_STOP,
                               messages=[AssistantMessage(role="assistant", content="Hello, how can I help?"),
                                         UserMessage(role="user", content="###STOP###")])
    criteria = task_obj.evaluation_criteria
    basis = [getattr(item, "value", item) for item in (criteria.reward_basis if criteria is not None else [])]
    components: dict = {}
    errors: dict = {}
    for kind in (EvaluationType.ENV, EvaluationType.ACTION):
        try:
            info = evaluate_simulation(simulation=simulation, task=task_obj, evaluation_type=kind, solo_mode=False,
                                       domain=domain, communicate_scoring=CommunicateScoring(scorer="substring"))
            dump = info.model_dump(mode="json")
            if kind == EvaluationType.ACTION:
                components["ACTION"] = float(dump["reward"])
            else:
                components.update({key: float(value) for key, value in (dump.get("reward_breakdown") or {}).items()})
        except Exception as exc:  # noqa: BLE001 - a control that cannot run is listed, never a pass
            errors[kind.value] = type(exc).__name__
    vacuous = {"COMMUNICATE": not (criteria.communicate_info if criteria is not None else None),
               "NL_ASSERTION": not (criteria.nl_assertions if criteria is not None else None)}
    deterministic = [item for item in basis if item in ("DB", "ENV_ASSERTION", "ACTION")]
    judged = [item for item in basis if item in ("COMMUNICATE", "NL_ASSERTION")]
    passes = not errors and all(components.get(item) == 1.0 for item in deterministic) and \
        all(vacuous[item] for item in judged)
    return {"reward_basis": basis, "components": components, "vacuous_judged": {item: vacuous[item] for item in judged},
            "errors": errors, "passes_reward_basis": passes}


def run_episode(channel: Channel | None, episode_id: str, task: dict) -> dict:
    import tau2.evaluator.evaluator_nl_assertions as nl
    import tau2.runner.simulation as simulation_module
    import tau2.utils.llm_utils as llm_utils
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner.build import build_orchestrator
    from tau2.runner.helpers import get_tasks

    started = time.perf_counter()
    control = task.get("control")
    shim = Shim(channel, episode_id, task)
    llm_utils.completion = shim
    nl.DEFAULT_LLM_NL_ASSERTIONS = task["profiles"]["judge"]
    nl.DEFAULT_LLM_NL_ASSERTIONS_ARGS = dict((task.get("sampling") or {}).get("judge") or {"temperature": 0.0})
    original_evaluate = getattr(simulation_module.evaluate_simulation, "__wrapped_plumbline__",
                                simulation_module.evaluate_simulation)
    phase = {"evaluation_error": None}

    def evaluate(*args: Any, **kwargs: Any) -> Any:
        shim.phase = "evaluation"
        try:
            return original_evaluate(*args, **kwargs)
        except Exception as exc:
            phase["evaluation_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            raise

    evaluate.__wrapped_plumbline__ = original_evaluate
    simulation_module.evaluate_simulation = evaluate
    with contextlib.redirect_stdout(io.StringIO()):
        tasks = get_tasks(task["domain"], task_split_name="base", task_ids=[task["task_id"]])
    task_obj = tasks[0]
    task_dump = task_obj.model_dump(mode="json")
    null = null_trajectory(task_obj, task["domain"]) if task.get("null_control", True) else None
    config = build_config(task, agent="llm_agent_gt" if control == "reference" else "llm_agent")
    simulation_id = str(uuid.UUID(hashlib.sha256(episode_id.encode()).hexdigest()[:32]))
    status, error, simulation = "completed", None, None
    try:
        orchestrator = build_orchestrator(config, task_obj, seed=int(task.get("seed") or 0), simulation_id=simulation_id)
        simulation = simulation_module.run_simulation(orchestrator, evaluation_type=EvaluationType.ALL)
    except DriverInfrastructure:
        raise
    except ModelRefused as exc:
        status, error = "refused", {"code": exc.code, "message": str(exc)[:300], "phase": shim.phase}
    except Exception as exc:  # noqa: BLE001 - classified below by phase (grader vs simulation), never swallowed
        status = "grader_exception" if phase["evaluation_error"] else "simulation_exception"
        error = {"code": status, "type": type(exc).__name__, "message": str(exc)[:300], "phase": shim.phase}
    finally:
        simulation_module.evaluate_simulation = original_evaluate
    if any(item["code"] == "infrastructure" for item in shim.errors):
        raise DriverInfrastructure(next(item["message"] for item in shim.errors if item["code"] == "infrastructure"))
    refusal = next((item for item in shim.errors if item["code"] != "infrastructure"), None)
    if refusal is not None and status != "refused":  # upstream caught a refusal: never scored as an agent failure
        status, error = "refused", {"code": refusal["code"], "message": refusal["message"], "phase": shim.phase,
                                    "caught_upstream": True}
    evidence: dict = {"version": DRIVER_VERSION, "benchmark": "tau2_bench", "episode_id": episode_id,
                      "domain": task["domain"], "task_id": task["task_id"], "control": control,
                      "agent_implementation": config.agent, "profiles": task["profiles"], "sampling": task.get("sampling"),
                      "seed": int(task.get("seed") or 0), "status": status, "error": error,
                      "task_sha256": sha256_text(json.dumps(task_dump, sort_keys=True)),
                      "reward_basis": (task_dump.get("evaluation_criteria") or {}).get("reward_basis"),
                      "null_trajectory": null, "calls": shim.calls, "refused_models": shim.refused,
                      "broker_errors": shim.errors,
                      "dropped_arguments": sorted(shim.dropped)}
    if simulation is not None:
        dump = simulation.model_dump(mode="json")
        policy = dump.pop("policy", None)
        dump.pop("ticks", None)
        evidence.update({"termination_reason": dump.get("termination_reason"), "reward_info": dump.get("reward_info"),
                         "messages": plain_messages(dump.get("messages") or []),
                         "policy_sha256": sha256_text(policy) if isinstance(policy, str) else None,
                         "simulation": {key: dump.get(key) for key in ("id", "task_id", "trial", "seed", "duration",
                                                                      "agent_cost", "user_cost", "agent_usage")},
                         "user": user_evidence(plain_messages(dump.get("messages") or []), task_dump)})
    evidence["wall_s"] = round(time.perf_counter() - started, 4)
    text = json.dumps(evidence, sort_keys=True, ensure_ascii=False, default=str)
    with open(task["evidence_path"], "w", encoding="utf-8") as handle:
        handle.write(text)
    reward = (evidence.get("reward_info") or {}).get("reward")
    return {"status": status, "evidence_sha256": sha256_text(text), "reward": reward,
            "termination_reason": evidence.get("termination_reason"), "model_calls": len(shim.calls),
            "calls_by_purpose": {purpose: sum(1 for call in shim.calls if call["purpose"] == purpose)
                                 for purpose in ("agent", "user_simulator", "judge")},
            "wall_s": evidence["wall_s"]}


def classify(exc: BaseException) -> str:
    if isinstance(exc, DriverInfrastructure):
        return "infrastructure"
    if isinstance(exc, ModelRefused):
        return exc.code
    return "harness_exception"


def serve() -> int:
    channel = Channel()
    try:
        from loguru import logger

        logger.remove()
        logger.add(sys.stderr, level="WARNING")
    except Exception:  # noqa: BLE001 - logging configuration only
        pass
    channel.send({"type": "ready", "driver": "tau2_bench", "driver_version": DRIVER_VERSION,
                  "python": sys.version.split()[0], "pid": os.getpid()})
    while True:
        message = channel.receive()
        if message is None or message.get("type") == "shutdown":
            return 0
        if message.get("type") != "episode":
            raise DriverInfrastructure(f"unexpected parent message {message.get('type')!r}")
        episode_id = message["episode_id"]
        try:
            result = run_episode(channel, episode_id, message["task"])
            channel.send({"type": "episode_result", "episode_id": episode_id, "result": result})
        except Exception as exc:  # noqa: BLE001 - reported to the parent with its class
            channel.send({"type": "episode_error", "episode_id": episode_id,
                          "error": {"code": classify(exc), "type": type(exc).__name__, "message": str(exc)[:500]}})


PROBE_MODULES = (("tau2.data_model.simulation", "TextRunConfig"), ("tau2.runner.helpers", "get_tasks"),
                 ("tau2.runner.build", "build_orchestrator"), ("tau2.runner.simulation", "run_simulation"),
                 ("tau2.evaluator.evaluator", "evaluate_simulation"), ("tau2.utils.llm_utils", "generate"),
                 ("tau2.utils.llm_utils", "completion"),
                 ("tau2.evaluator.evaluator_nl_assertions", "DEFAULT_LLM_NL_ASSERTIONS"),
                 ("tau2.data_model.semantic_communication", "SemanticCommunicateSettings"), ("litellm", "ModelResponse"))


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
            except Exception as exc:  # noqa: BLE001 - an unsupported environment, recorded
                apis[f"{module}.{attribute}"] = f"{type(exc).__name__}: {str(exc)[:120]}"
    files = {}
    try:
        import tau2

        root = os.path.dirname(os.path.dirname(os.path.dirname(tau2.__file__)))
        data = os.environ.get("TAU2_DATA_DIR") or os.path.join(root, "data")
        for relative in request.get("files", []):
            path = os.path.join(root, relative) if not relative.startswith("data/") else \
                os.path.join(os.path.dirname(data), relative)
            files[relative] = hashlib.sha256(open(path, "rb").read()).hexdigest() if os.path.isfile(path) else None
    except Exception as exc:  # noqa: BLE001
        files["__error__"] = type(exc).__name__
    with open(response_path, "w", encoding="utf-8") as handle:
        json.dump({"driver": "tau2_bench", "driver_version": DRIVER_VERSION, "python": sys.version.split()[0],
                   "versions": versions, "apis": apis, "files": files}, handle, sort_keys=True)
    return 0


def main(argv: list) -> int:
    if len(argv) >= 2 and argv[1] == "serve":
        return serve()
    if len(argv) == 4 and argv[1] == "probe":
        return probe(argv[2], argv[3])
    print("usage: tau2_driver.py serve | probe REQUEST RESPONSE", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
