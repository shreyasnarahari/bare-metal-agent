"""MARBLE driver: upstream's own launcher and Engine in this process, every model call through the parent's broker.

Usage (the locked Python 3.11 interpreter, inside a proven Bulkhead sandbox only)::

    python -s -P marble_driver.py serve          # line-delimited JSON IPC (plumbline.eval.broker.DriverProcess)
    python -s -P marble_driver.py probe REQ OUT  # versions, APIs, and installed-file hashes against the lock

Each episode builds one MARBLE configuration for a pinned case and one upstream
protocol (``star``, ``chain``, ``tree``, or ``graph``), writes it into the
episode's private workspace, and runs ``marble/main.py --config_path <file>``
with ``runpy`` in this process. ``main.py`` accepts ``--config_path``; the
shipped shell scripts pass ``--config`` and sometimes a directory, so they are
never used and the incompatibility is recorded in every evidence file.

Reviewed shims (and nothing else; each is listed in the lock):

* ``litellm.completion`` is the broker shim. ``marble.llms.model_prompting``
  calls the module attribute, so upstream message, tool, and sampling handling
  is unchanged. The model name selects the purpose: the declared agent profile
  is ``agent`` and the declared judge profile is ``judge``; any other name (a
  hosted default such as ``gpt-3.5-turbo``) is refused, never routed.
* Refusals and infrastructure failures derive from ``BaseException``.
  ``api_calling_error_exponential_backoff`` catches every ``Exception``, sleeps,
  retries five times, and returns ``None``; a ``BaseException`` passes through it
  and through the Engine, so a broker failure is never retried, hidden, or
  turned into an empty prediction.
* ``Evaluator`` methods are wrapped only to tag the judge phase of each call.
* Coding cases use a private relative-path layout: the Engine's star/tree
  branches read ``MARBLE/marble/workspace/solution.py`` while the evaluator
  reads ``marble/configs/coding_config/coding_config.yaml`` and
  ``marble/workspace/solution.py``, and ``Evaluator()`` opens
  ``evaluator/evaluator_prompts.json`` relative to the working directory. The
  workspace holds the case config at the evaluator's path, a copy of the pinned
  prompt file, ``workspace_dir`` set to ``marble/workspace``, and a ``MARBLE``
  link to the workspace itself, so every upstream relative path resolves inside
  the private workspace and nowhere else.
* Outbound sockets are refused unless the parent declared egress; every attempt
  is recorded. Inside the sandbox the network namespace refuses them anyway.

Opt-in source shims (``SOURCE_SHIMS``; off unless the task names one the user
approved in the lock): at the pinned commit ``marble/evaluator/evaluator.py`` does
not parse (``parse_research_ratings`` has an ``except``/``else`` at the wrong
indentation), so importing the Engine raises ``SyntaxError`` and every unit is
unsupported. ``evaluator_parse_research_ratings_syntax_v1`` re-indents only that
block (the ``try`` moves inside the ``if``) when the file, the replaced block, and
the patched file all match their pinned SHA-256s; anything else refuses the import.

Upstream ``token_counter`` estimates are recorded as upstream estimates only;
actual usage is the broker's. Upstream evaluator parsers default a parse failure
to a fixed score (3, or 1 for every code-quality criterion); the evidence keeps
each judge reply verbatim so the parent recomputes verdicts strictly.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.abc
import importlib.util
import io
import json
import os
import runpy
import socket
import sys
import time
from typing import Any

DRIVER_VERSION = 1
IPC_VERSION = 1
MAX_LINE = 16 * 1024 * 1024
PROTOCOLS = ("star", "chain", "tree", "graph")
SCENARIOS = ("research", "coding")
EVALUATOR_METHODS = ("evaluate_task_research", "evaluate_code_quality", "evaluate_communication", "evaluate_planning",
                     "evaluate_kpi", "evaluate_task_world", "evaluate_task_db")
SAMPLING_PASSED = ("temperature", "max_tokens", "top_p", "seed")
# Arguments MARBLE always passes; only their neutral values are accepted (anything else is refused, never ignored).
SAMPLING_NEUTRAL = {"n": (None, 1), "stream": (None, False), "base_url": (None,)}
MODEL_ROUTE_KEYS = ("llm", "model", "evaluate_llm", "llm_model")
CODING_START = "Software Development Task:\n\n"
CODING_END = "\n1. Implementation requirements:"
REQUIREMENTS_START = "1. Implementation requirements:\n"
REQUIREMENTS_END = "\n\n2. Project structure:"
CODING_WORKSPACE = "marble/workspace"
CODING_CONFIG = "marble/configs/coding_config/coding_config.yaml"
EVALUATOR_PROMPTS = "evaluator/evaluator_prompts.json"
LAUNCHER = "marble/main.py"
MAX_FILE_BYTES = 256 * 1024
MAX_SUMMARY_BYTES = 2 * 1024 * 1024


class DriverInfrastructure(BaseException):
    """The parent reported an infrastructure failure (the unit is retried). A ``BaseException`` on purpose: see above."""


class ModelRefused(BaseException):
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


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def coding_task_content(template_content: str, row: dict) -> str:
    """The case's task text, exactly as upstream ``scripts/coding/utils/update_coding_config.py`` builds it."""
    if CODING_START not in template_content or CODING_END not in template_content:
        raise ValueError("the coding template lacks the upstream task markers")
    task = template_content[template_content.find(CODING_START) + len(CODING_START):template_content.find(CODING_END)]
    content = template_content.replace(task, row["content"])
    requirements = "".join(f"   - {item}\n" for item in row.get("requirements") or [])
    if REQUIREMENTS_START not in content or REQUIREMENTS_END not in content:
        raise ValueError("the coding template lacks the upstream requirement markers")
    old = content[content.find(REQUIREMENTS_START) + len(REQUIREMENTS_START):content.find(REQUIREMENTS_END)]
    return content.replace(old, requirements)


def base_config(scenario: str, case: dict, *, template: dict | None, research_defaults: dict) -> dict:
    """The upstream configuration for one case before protocol and model routes are set."""
    if scenario == "research":
        config = json.loads(json.dumps(case))
        for key in ("scenario", "task_id"):
            config.pop(key, None)
        environment = dict(config.get("environment") or {})
        for key, value in research_defaults["environment"].items():
            if environment.get(key) in (None, ""):
                environment[key] = value  # research_main.jsonl leaves these empty; upstream's converter fills them
        config["environment"] = environment
        if not (config.get("memory") or {}).get("type"):
            config["memory"] = dict(research_defaults["memory"])
        return config
    if scenario == "coding":
        if template is None:
            raise ValueError("a coding case needs the pinned template")
        config = json.loads(json.dumps(template))
        config["task"] = {**config["task"], "content": coding_task_content(config["task"]["content"], case)}
        config["environment"] = {**config["environment"], "workspace_dir": CODING_WORKSPACE}
        return config
    raise ValueError(f"scenario is one of {SCENARIOS}")


def protocol_config(config: dict, *, protocol: str, profiles: dict, output_path: str) -> dict:
    """Set the upstream protocol and every model route to the declared local profiles; nothing else changes."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol is one of {PROTOCOLS}")
    out = json.loads(json.dumps(config))
    out["coordinate_mode"] = protocol
    out["llm"] = profiles["agent"]
    for agent in out.get("agents") or []:
        if isinstance(agent, dict) and "llm" in agent:
            agent["llm"] = profiles["agent"]
    metrics = dict(out.get("metrics") or {})
    metrics["evaluate_llm"] = profiles["judge"]
    out["metrics"] = metrics
    out["output"] = {**dict(out.get("output") or {}), "file_path": output_path}
    return out


def hosted_routes(config: Any, allowed: set) -> list:
    """Every model-route value in a config that is not a declared local profile (a hosted default left behind)."""
    found = []

    def walk(value: Any, where: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                path = f"{where}/{key}"
                if key in MODEL_ROUTE_KEYS and isinstance(item, str) and item not in allowed:
                    found.append(f"{path}={item}")
                walk(item, path)  # a nested {"model": ...} route is found by its own key
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, f"{where}/{index}")

    walk(config, "")
    return found


def plain_messages(messages: list) -> list:
    """LiteLLM-format messages as plain JSON dicts with string or null content (tool ids preserved)."""
    out = []
    for message in messages:
        item = dict(message) if isinstance(message, dict) else dict(getattr(message, "model_dump", lambda: message)())
        content = item.get("content")
        if isinstance(content, list):  # text parts only; MARBLE never sends multimodal content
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


def sampling_from(kwargs: dict, defaults: dict) -> dict:
    """The sampling for one ``completion`` call; an unknown or non-neutral argument is refused, never ignored."""
    unknown = sorted(set(kwargs) - set(SAMPLING_PASSED) - set(SAMPLING_NEUTRAL))
    if unknown:
        raise ModelRefused("invalid_request", f"unsupported completion arguments {unknown}")
    for key, neutral in SAMPLING_NEUTRAL.items():
        if key in kwargs and kwargs[key] not in neutral:
            raise ModelRefused("invalid_request", f"completion argument {key}={kwargs[key]!r} is not supported")
    sampling = {key: kwargs[key] for key in SAMPLING_PASSED if kwargs.get(key) is not None}
    for key, value in defaults.items():
        sampling.setdefault(key, value)
    return sampling

# Opt-in source shims (module docstring). Each applies only to the exact pinned file and block.
SOURCE_SHIMS = {
    "evaluator_parse_research_ratings_syntax_v1": {
        "module": "marble.evaluator.evaluator",
        "path": "marble/evaluator/evaluator.py",
        "file_sha256": "cc9234a9003792538acc5e01579f484d16446da696319cb0c34a7f3466990ad8",
        "patched_sha256": "0063bbbd878f052fce8fc29f941a070057a917e1b9e30e446d89b15135a55d9c",
        "old": '        try:\n            content = assistant_answer.strip()\n\n            json_start = content.find(\'{\')\n            json_end = content.rfind(\'}\') + 1\n\n            if json_start >= 0 and json_end > json_start:\n                json_str = content[json_start:json_end]\n                ratings = json.loads(json_str)\n                # Ensure ratings are integers\n                ratings_dict: Dict[str, int] = {k: int(v) for k, v in ratings.items()}\n                return ratings_dict\n            except json.JSONDecodeError:\n                self.logger.error("Failed to parse JSON from assistant\'s answer.")\n                return {}\n        else:\n            self.logger.error("No JSON found in assistant\'s answer.")\n            return {}\n',
        "new": '        content = assistant_answer.strip()\n\n        json_start = content.find(\'{\')\n        json_end = content.rfind(\'}\') + 1\n\n        if json_start >= 0 and json_end > json_start:\n            try:\n                json_str = content[json_start:json_end]\n                ratings = json.loads(json_str)\n                # Ensure ratings are integers\n                ratings_dict: Dict[str, int] = {k: int(v) for k, v in ratings.items()}\n                return ratings_dict\n            except json.JSONDecodeError:\n                self.logger.error("Failed to parse JSON from assistant\'s answer.")\n                return {}\n        else:\n            self.logger.error("No JSON found in assistant\'s answer.")\n            return {}\n',
    },
}


class SourceShim(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Load one pinned upstream module with one reviewed text replacement (or refuse the import)."""

    def __init__(self, name: str, marble_root: str) -> None:
        self.name, self.spec = name, SOURCE_SHIMS[name]
        self.origin = os.path.join(marble_root, self.spec["path"])
        self.applied = False

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != self.spec["module"]:
            return None
        return importlib.util.spec_from_file_location(fullname, self.origin, loader=self)

    def create_module(self, spec: Any) -> Any:
        return None

    def exec_module(self, module: Any) -> None:
        with open(self.origin, encoding="utf-8") as handle:
            source = handle.read()
        if sha256_text(source) != self.spec["file_sha256"] or source.count(self.spec["old"]) != 1:
            raise ImportError(f"shim {self.name}: {self.spec['path']} is not the pinned file")
        patched = source.replace(self.spec["old"], self.spec["new"])
        if sha256_text(patched) != self.spec["patched_sha256"]:
            raise ImportError(f"shim {self.name}: the patched file differs from its pin")
        exec(compile(patched, self.origin, "exec"), module.__dict__)  # noqa: S102 - the reviewed, hash-pinned source
        self.applied = True


def install_shims(names: list, marble_root: str) -> list:
    unknown = [name for name in names if name not in SOURCE_SHIMS]
    if unknown:
        raise ModelRefused("invalid_request", f"unknown source shims {unknown}")
    installed = []
    for name in names:
        if not any(isinstance(item, SourceShim) and item.name == name for item in sys.meta_path):
            shim = SourceShim(name, marble_root)
            sys.meta_path.insert(0, shim)
            installed.append(shim)
    return [item for item in sys.meta_path if isinstance(item, SourceShim)]


# Upstream-bound pieces


class Shim:
    """``litellm.completion`` replacement for one episode (module docstring)."""

    def __init__(self, channel: Channel | None, episode_id: str, task: dict) -> None:
        self.channel, self.episode_id = channel, episode_id
        profiles = task["profiles"]
        if profiles["agent"] == profiles["judge"]:
            raise ModelRefused("invalid_request", "agent and judge profile names must differ")
        self.purposes = {profiles["agent"]: "agent", profiles["judge"]: "judge"}
        sampling = task.get("sampling") or {}
        self.defaults = {profiles["agent"]: dict(sampling.get("agent") or {}),
                         profiles["judge"]: dict(sampling.get("judge") or {})}
        self.counter = 0
        self.call_ids = 0
        self.calls: list = []
        self.evaluator: list = []
        self.phase = "simulation"
        self.refused: list = []
        self.errors: list = []

    def __call__(self, model: str = "", messages: list | None = None, tools: Any = None, tool_choice: Any = None,
                 **kwargs: Any) -> Any:
        purpose = self.purposes.get(model)
        if purpose is None:
            self.refused.append(model)
            self.errors.append({"code": "profile_not_allowed", "message": "undeclared model name", "phase": self.phase})
            raise ModelRefused("profile_not_allowed", f"{model!r} is not a declared local profile")
        if purpose == "judge" and self.phase == "simulation":
            self.errors.append({"code": "invalid_request", "message": "judge profile outside an evaluator", "phase": self.phase})
            raise ModelRefused("invalid_request", "the judge profile is used only inside an evaluator method")
        if purpose == "agent" and self.phase != "simulation":
            self.errors.append({"code": "invalid_request", "message": "agent profile inside an evaluator", "phase": self.phase})
            raise ModelRefused("invalid_request", "an evaluator method called the agent profile")
        sampling = sampling_from(kwargs, self.defaults[model])
        if tool_choice is not None and tools:
            sampling["tool_choice"] = tool_choice if isinstance(tool_choice, str) else "auto"
        self.counter += 1
        call_name = "agent_turn" if purpose == "agent" else f"judge_{self.phase}"
        request = {"request_id": f"r{self.counter:05d}", "episode_id": self.episode_id, "call_name": call_name,
                   "purpose": purpose, "model_profile": model, "messages": plain_messages(messages or []),
                   "tools": [dict(tool) for tool in tools or []], "sampling": sampling, "schema": None}
        try:
            response = self.channel.request(self.episode_id, request)
        except DriverInfrastructure as exc:
            self.errors.append({"code": "infrastructure", "message": str(exc)[:300], "phase": self.phase})
            raise
        except ModelRefused as exc:
            self.errors.append({"code": exc.code, "message": str(exc)[:300], "phase": self.phase})
            raise
        choice = (response.get("choices") or [{}])[0]
        message = dict(choice.get("message") or {})
        calls = []
        for call in message.get("tool_calls") or []:
            self.call_ids += 1  # deterministic per episode, so recorded replies match on resume
            calls.append({"id": f"call_{self.call_ids:04d}", "type": "function",
                          "function": {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}})
        meta = response.get("plumbline") or {}
        status = meta.get("status", "ok")
        content = message.get("content")
        if status != "ok" and content is None and not calls:
            content = ""
        body = {"role": "assistant", "content": content}
        if calls:
            body["tool_calls"] = calls
        usage = {key: int((response.get("usage") or {}).get(key) or 0)
                 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
        record = {"request_id": request["request_id"], "purpose": purpose, "call_name": call_name, "phase": self.phase,
                  "status": status, "usage": usage, "source": meta.get("source"),
                  "response_sha256": sha256_text(json.dumps(body, sort_keys=True))}
        self.calls.append(record)
        if purpose == "judge":
            self.evaluator.append({"request_id": request["request_id"], "method": self.phase, "status": status,
                                   "content": content})
        import litellm

        return litellm.ModelResponse(**{
            "id": f"switchboard-{self.counter}", "model": model, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else (choice.get("finish_reason") or "stop"),
                         "message": body}],
            "usage": usage})


class NetworkGuard:
    """Refuse and record outbound connections unless the parent declared egress (the sandbox refuses them anyway)."""

    def __init__(self, allowed: bool) -> None:
        self.allowed, self.attempts = allowed, []
        self._original = socket.socket.connect

    def __enter__(self) -> NetworkGuard:
        guard = self

        def connect(sock: socket.socket, address: Any) -> Any:
            guard.attempts.append(str(address[0]) if isinstance(address, tuple) and address else str(address))
            if not guard.allowed and sock.family in (socket.AF_INET, socket.AF_INET6):
                raise OSError("network access is not declared for this Switchboard MARBLE unit")
            return guard._original(sock, address)

        socket.socket.connect = connect  # type: ignore[method-assign]
        return self

    def __exit__(self, *exc: object) -> None:
        socket.socket.connect = self._original  # type: ignore[method-assign]


def layout_workspace(workspace: str, scenario: str, config: dict, protocol: str, marble_root: str) -> dict:
    """Write the case config into the private workspace (module docstring); returns the paths upstream uses."""
    os.makedirs(workspace, exist_ok=True)
    prompts = open(os.path.join(marble_root, "marble", EVALUATOR_PROMPTS), "rb").read()
    os.makedirs(os.path.join(workspace, os.path.dirname(EVALUATOR_PROMPTS)), exist_ok=True)
    with open(os.path.join(workspace, EVALUATOR_PROMPTS), "wb") as handle:
        handle.write(prompts)
    if scenario == "coding":
        config_path = os.path.join(workspace, CODING_CONFIG)
        os.makedirs(os.path.join(workspace, CODING_WORKSPACE), exist_ok=True)
        alias = os.path.join(workspace, "MARBLE")
        if not os.path.lexists(alias):
            os.symlink(".", alias)
        elif os.path.realpath(alias) != os.path.realpath(workspace):
            raise DriverInfrastructure("the private workspace already holds a different MARBLE path")
    else:
        config_path = os.path.join(workspace, "config", f"{protocol}.yaml")
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    text = json.dumps(config, indent=1, sort_keys=True)  # JSON is YAML; yaml.safe_load and ruamel read it unchanged
    with open(config_path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.makedirs(os.path.join(workspace, os.path.dirname(config["output"]["file_path"]) or "."), exist_ok=True)
    return {"config": config_path, "config_sha256": sha256_text(text), "prompts_sha256": sha256_bytes(prompts)}


def run_launcher(marble_root: str, config_path: str) -> dict:
    """``marble/main.py --config_path <file>`` in this process (the parent's shims stay installed)."""
    launcher = os.path.join(marble_root, LAUNCHER)
    argv = [LAUNCHER, "--config_path", config_path]
    saved = sys.argv
    sys.argv = [launcher, "--config_path", config_path]
    code = 0
    try:
        runpy.run_path(launcher, run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    finally:
        sys.argv = saved
    return {"argv": argv, "exit_code": code, "flag": "--config_path",
            "shipped_scripts": "pass --config (and sometimes a directory); main.py requires --config_path, so they are "
                               "not used"}


def workspace_files(workspace: str) -> list:
    """Every regular file the run left in the private workspace (hash, size, and bounded text)."""
    out = []
    for root, dirs, files in os.walk(workspace):
        dirs[:] = sorted(item for item in dirs if not os.path.islink(os.path.join(root, item))
                         and item not in ("__pycache__", ".pytest_cache"))
        for name in sorted(files):
            path = os.path.join(root, name)
            if os.path.islink(path):
                continue
            data = open(path, "rb").read()
            item = {"path": os.path.relpath(path, workspace), "bytes": len(data), "sha256": sha256_bytes(data)}
            if len(data) <= MAX_FILE_BYTES:
                try:
                    item["text"] = data.decode("utf-8")
                except UnicodeDecodeError:
                    pass
            out.append(item)
    return out


def read_summary(path: str) -> dict:
    """The last JSON line the Engine appended to its output file (``_write_to_jsonl``)."""
    if not os.path.isfile(path):
        return {"present": False}
    data = open(path, "rb").read()
    if len(data) > MAX_SUMMARY_BYTES:
        return {"present": True, "error": f"output is {len(data)} bytes (ceiling {MAX_SUMMARY_BYTES})",
                "sha256": sha256_bytes(data)}
    lines = [line for line in data.decode("utf-8", "replace").splitlines() if line.strip()]
    try:
        summary = json.loads(lines[-1]) if lines else None
    except ValueError:
        return {"present": True, "error": "the last output line is not JSON", "sha256": sha256_bytes(data)}
    return {"present": True, "lines": len(lines), "sha256": sha256_bytes(data), "summary": summary}


def run_episode(channel: Channel | None, episode_id: str, task: dict) -> dict:
    started = time.perf_counter()
    scenario, protocol = task["scenario"], task["protocol"]
    if scenario not in SCENARIOS:
        raise ModelRefused("invalid_request", f"scenario {scenario!r} is not run by this driver")
    workspace = task["workspace"]
    allowed = {task["profiles"]["agent"], task["profiles"]["judge"]}
    template = None
    if scenario == "coding":
        import yaml

        with open(os.path.join(task["marble_root"], CODING_CONFIG), encoding="utf-8") as handle:
            template = yaml.safe_load(handle)
    output_path = f"result/{protocol}.jsonl"
    config = protocol_config(base_config(scenario, task["case"], template=template,
                                         research_defaults=task.get("research_defaults") or {}),
                             protocol=protocol, profiles=task["profiles"], output_path=output_path)
    leftover = hosted_routes(config, allowed)
    if leftover:
        raise ModelRefused("profile_not_allowed", f"hosted model routes remain in the config: {leftover[:4]}")
    paths = layout_workspace(workspace, scenario, config, protocol, task["marble_root"])
    shims = install_shims(list(task.get("shims") or []), task["marble_root"])
    os.chdir(workspace)

    import litellm
    import marble.evaluator.evaluator as evaluator_module
    import marble.llms.model_prompting  # noqa: F401 - imported so its module attribute lookup uses the shim

    shim = Shim(channel, episode_id, task)
    original_completion = litellm.completion
    litellm.completion = shim
    evaluator_cls = evaluator_module.Evaluator
    wrapped = {}
    for name in EVALUATOR_METHODS:
        method = getattr(evaluator_cls, name, None)
        if method is None:
            continue
        wrapped[name] = method

        def tagged(self: Any, *args: Any, __name: str = name, __method: Any = method, **kwargs: Any) -> Any:
            previous, shim.phase = shim.phase, __name
            try:
                return __method(self, *args, **kwargs)
            finally:
                shim.phase = previous

        setattr(evaluator_cls, name, tagged)
    status, error, launcher = "completed", None, None
    guard = NetworkGuard(bool((task.get("network") or {}).get("allowed")))
    try:
        with guard, contextlib.redirect_stdout(io.StringIO()):
            launcher = run_launcher(task["marble_root"], paths["config"])
        if launcher["exit_code"] != 0:
            status, error = "engine_error", {"code": "engine_error", "message": f"main.py exited {launcher['exit_code']}"}
    except DriverInfrastructure:
        raise
    except ModelRefused as exc:
        status, error = "refused", {"code": exc.code, "message": str(exc)[:300], "phase": shim.phase}
    finally:
        litellm.completion = original_completion
        for name, method in wrapped.items():
            setattr(evaluator_cls, name, method)
        os.chdir(task.get("home") or "/")
    if any(item["code"] == "infrastructure" for item in shim.errors):
        raise DriverInfrastructure(next(item["message"] for item in shim.errors if item["code"] == "infrastructure"))
    refusal = next((item for item in shim.errors if item["code"] != "infrastructure"), None)
    if refusal is not None and status != "refused":
        status, error = "refused", {**refusal, "caught_upstream": True}
    if guard.attempts and not guard.allowed:
        status = "unsupported:network_or_cache_unavailable"
        error = {"code": status, "message": f"{len(guard.attempts)} outbound connection attempt(s) refused"}
    summary = read_summary(os.path.join(workspace, output_path))
    evidence = {"version": DRIVER_VERSION, "benchmark": "marble", "episode_id": episode_id, "scenario": scenario,
                "protocol": protocol, "case_id": task["case_id"], "profiles": task["profiles"],
                "sampling": task.get("sampling"), "status": status, "error": error, "launcher": launcher,
                "config_sha256": paths["config_sha256"], "prompts_sha256": paths["prompts_sha256"], "config": config,
                "calls": shim.calls,
                "evaluator": shim.evaluator, "refused_models": shim.refused, "broker_errors": shim.errors,
                "network_attempts": guard.attempts, "network_allowed": guard.allowed, "output": summary,
                "shims": [{"name": item.name, "applied": item.applied} for item in shims],
                "files": workspace_files(workspace), "wall_s": round(time.perf_counter() - started, 4)}
    text = json.dumps(evidence, sort_keys=True, ensure_ascii=False, default=str)
    with open(task["evidence_path"], "w", encoding="utf-8") as handle:
        handle.write(text)
    return {"status": status, "evidence_sha256": sha256_text(text), "model_calls": len(shim.calls),
            "calls_by_purpose": {purpose: sum(1 for call in shim.calls if call["purpose"] == purpose)
                                 for purpose in ("agent", "judge")},
            "wall_s": evidence["wall_s"]}


def classify(exc: BaseException) -> str:
    if isinstance(exc, DriverInfrastructure):
        return "infrastructure"
    if isinstance(exc, ModelRefused):
        return exc.code
    return "harness_exception"


def serve() -> int:
    channel = Channel()
    channel.send({"type": "ready", "driver": "marble", "driver_version": DRIVER_VERSION,
                  "python": sys.version.split()[0], "pid": os.getpid()})
    home = os.getcwd()
    while True:
        message = channel.receive()
        if message is None or message.get("type") == "shutdown":
            return 0
        if message.get("type") != "episode":
            raise DriverInfrastructure(f"unexpected parent message {message.get('type')!r}")
        episode_id = message["episode_id"]
        try:
            result = run_episode(channel, episode_id, {**message["task"], "home": home})
            channel.send({"type": "episode_result", "episode_id": episode_id, "result": result})
        except (Exception, DriverInfrastructure, ModelRefused) as exc:  # noqa: BLE001 - reported with its class
            os.chdir(home)
            channel.send({"type": "episode_error", "episode_id": episode_id,
                          "error": {"code": classify(exc), "type": type(exc).__name__, "message": str(exc)[:500]}})


PROBE_APIS = (("marble.configs.config", "Config"), ("marble.engine.engine", "Engine"),
              ("marble.llms.model_prompting", "model_prompting"), ("marble.evaluator.evaluator", "Evaluator"),
              ("litellm", "completion"), ("litellm", "ModelResponse"), ("yaml", "safe_load"))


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
    shims = install_shims(list(request.get("shims") or []), request.get("marble_root") or "")
    with contextlib.redirect_stdout(io.StringIO()):
        for module, attribute in PROBE_APIS:
            try:
                apis[f"{module}.{attribute}"] = hasattr(importlib.import_module(module), attribute)
            except Exception as exc:  # noqa: BLE001 - an unsupported environment, recorded
                apis[f"{module}.{attribute}"] = f"{type(exc).__name__}: {str(exc)[:120]}"
        try:
            engine = importlib.import_module("marble.engine.engine").Engine
            apis["marble.engine.engine.Engine.start"] = callable(getattr(engine, "start", None))
        except Exception as exc:  # noqa: BLE001
            apis["marble.engine.engine.Engine.start"] = type(exc).__name__
    files = {}
    root = request.get("marble_root") or ""
    for relative in request.get("files", []):
        path = os.path.join(root, relative)
        files[relative] = sha256_bytes(open(path, "rb").read()) if os.path.isfile(path) else None
    with open(response_path, "w", encoding="utf-8") as handle:
        json.dump({"driver": "marble", "driver_version": DRIVER_VERSION, "python": sys.version.split()[0],
                   "prefix": sys.prefix, "base_prefix": sys.base_prefix, "versions": versions, "apis": apis,
                   "files": files, "shims": [{"name": item.name, "applied": item.applied} for item in shims]},
                  handle, sort_keys=True)
    return 0


def main(argv: list) -> int:
    if len(argv) >= 2 and argv[1] == "serve":
        return serve()
    if len(argv) == 4 and argv[1] == "probe":
        return probe(argv[2], argv[3])
    print("usage: marble_driver.py serve | probe REQUEST RESPONSE", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
