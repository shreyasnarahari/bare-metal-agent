"""Whetstone part 5 serving: explicit aliases, per-request llama.cpp LoRA selection, the vLLM completion client, probes.

**Aliases.** ``alias_profile`` is a separate Toolsmith ``ModelProfile`` whose ``model`` is the artifact's manifest
alias, so ``ToolsmithService`` keeps its exact model check, renderer, parser, validation and repair. The alias is
bound to the artifact SHA-256 in the manifest; nothing is inferred from a model-name substring.

**llama.cpp.** Every declared adapter starts with ``--lora <file>`` and ``--lora-init-without-apply``
(``lora_server_args``), so a request without ``lora`` is the base model. ``discover_adapters`` reads the real ids from
``GET /lora-adapters`` (never assuming id 0) and requires every global scale to be zero. ``AdapterClient`` wraps the
raw client for one alias and adds ``lora=[{"id": <probed id>, "scale": 1.0}]`` to each request; it never calls
``POST /lora-adapters``, so concurrent profiles cannot change one another and replay stays deterministic. Different
LoRA configurations are never batched together: cohorts run sequentially or as separately labeled single-adapter
batches. ``probe_llama_artifact`` checks base and selected generation and that the global scales did not move.

**vLLM.** ``VllmCompletionClient`` adapts ``/v1/completions`` (and its SSE stream) to the raw-client contract
Toolsmith uses: the declared alias, the prompt, ``max_tokens``, temperature, seed and stop settings only (plus, when
Telltale passes them, the W3C ``traceparent``/``tracestate`` headers vLLM extracts). It refuses
``id_slot``, ``cache_prompt`` and a grammar (no llama.cpp slot or GBNF field is ever forwarded; the artifact smoke
declares grammar off for every row). ``VllmServer`` starts ``vllm serve <exact base> --enable-lora --lora-modules
<alias>=<peft dir> --max-loras 1 --max-lora-rank 128`` with the canonical ``--chat-template``; the API key is passed in
the environment, ``VLLM_ALLOW_RUNTIME_LORA_UPDATING`` is removed, and ``probe_vllm`` requires the runtime-update
endpoint to be absent. The vLLM PEFT arm serves the full-precision HF base, so its dtype/cache cohort is never
compared directly with llama.cpp Q4 latency.

**Fit.** ``artifact_capacity`` sizes one artifact from its own bytes (base plus adapter, or the requantized file) and
the pinned config through Waypoint's capacity gate: slots shrink before context, ``total_context =
per_slot_context * total_slots``, and a shape that cannot hold one slot is ``did_not_fit``. The vLLM estimate is an
admission hint; its measured startup decides.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import socket
import stat
import subprocess
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from toolsmith.evaluation.models import canonical_hash
from toolsmith.backends import (CompletionTruncatedError, LlamaCppConnectionError, LlamaCppResponseError,
                                LlamaCppServer, LlamaCppServerError, LlamaCppTimeoutError, trace_headers)
from toolsmith.protocols import ModelProfile, ToolProtocol
from toolsmith.sse import SSEDecodeError, SSEJSONDecoder

from .artifacts import MAX_LORA_RANK, ArtifactError, fail_unless

SERVING_VERSION = 1
PROBE_PROMPT = "<|im_start|>user\nReply with the single word ready.<|im_end|>\n<|im_start|>assistant\n"
BASE_ALIAS = "whetstone-base4b-hf"


def alias_profile(alias: str) -> ModelProfile:
    """The student's protocol and tokenizer under the artifact's explicit model alias (non-thinking)."""
    from .profiles import STUDENT_PROFILE

    fail_unless(isinstance(alias, str) and alias.startswith("whetstone-"), "adapter_identity_mismatch", alias)
    return ModelProfile(name=alias, model=alias, tokenizer=STUDENT_PROFILE.tokenizer, protocol=ToolProtocol.QWEN3,
                        thinking_by_default=False)


# llama.cpp


def lora_server_args(paths: Sequence[str | Path]) -> list[str]:
    """Startup declarations for every adapter, all at global scale zero (module docstring)."""
    fail_unless(paths, "unsupported:llama_lora", "no adapter declared")
    args: list[str] = []
    for path in paths:
        args += ["--lora", str(path)]
    return args + ["--lora-init-without-apply"]


def check_lora_help(help_text: str) -> None:
    fail_unless("--lora " in help_text or "--lora FNAME" in help_text, "unsupported:llama_lora", "--lora")
    fail_unless("--lora-init-without-apply" in help_text, "unsupported:llama_lora", "--lora-init-without-apply")


def lora_adapters(client: Any) -> list[dict[str, Any]]:
    """``GET /lora-adapters``: each loaded adapter's actual ``{id, path, scale}``."""
    inner = getattr(client, "inner", client)
    payload = inner._request("GET", "/lora-adapters", allow_list=True)
    fail_unless(isinstance(payload, list), "unsupported:llama_lora", "/lora-adapters is not a list")
    rows = []
    for item in payload:
        fail_unless(isinstance(item, dict) and type(item.get("id")) is int and isinstance(item.get("path"), str)
                    and isinstance(item.get("scale"), (int, float)) and not isinstance(item.get("scale"), bool),
                    "unsupported:llama_lora", "malformed /lora-adapters entry")
        rows.append({"id": item["id"], "path": item["path"], "scale": float(item["scale"])})
    return rows


def discover_adapters(client: Any, paths: Sequence[str | Path]) -> dict[str, int]:
    """The real adapter id of every declared path; every global scale must still be zero."""
    rows = lora_adapters(client)
    found: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        found.setdefault(os.path.realpath(row["path"]), []).append(row)
    result = {}
    for path in paths:
        matches = found.get(os.path.realpath(str(path)), [])
        fail_unless(len(matches) == 1, "unsupported:llama_lora", f"{Path(path).name} is not loaded exactly once")
        fail_unless(matches[0]["scale"] == 0.0, "unsupported:llama_lora",
                    f"{Path(path).name} has a non-zero global scale; start with --lora-init-without-apply")
        result[str(path)] = matches[0]["id"]
    fail_unless(len(set(result.values())) == len(result), "unsupported:llama_lora", "duplicate adapter ids")
    return result


class AdapterClient:
    """The raw llama.cpp client for one alias with a per-request LoRA selection (module docstring)."""

    def __init__(self, inner: Any, *, adapter_id: int | None, scale: float = 1.0) -> None:
        if adapter_id is not None and (isinstance(adapter_id, bool) or not isinstance(adapter_id, int) or adapter_id < 0):
            raise ValueError("adapter_id must be a probed non-negative integer")
        if not math.isfinite(scale) or scale < 0:
            raise ValueError("scale must be finite and non-negative")
        self.inner, self.adapter_id, self.scale = inner, adapter_id, float(scale)

    def _settings(self, settings: dict[str, Any]) -> dict[str, Any]:
        if "lora" in settings:
            raise ValueError("the adapter selection belongs to the AdapterClient, not the caller")
        if self.adapter_id is not None:
            settings["lora"] = [{"id": self.adapter_id, "scale": self.scale}]
        return settings

    def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
        return self.inner.complete(prompt, **self._settings(dict(settings)))

    def stream_complete(self, prompt: str, **settings: Any) -> Iterator[dict[str, Any]]:
        return self.inner.stream_complete(prompt, **self._settings(dict(settings)))

    def selection(self) -> dict[str, Any]:
        return {"adapter_id": self.adapter_id, "scale": self.scale if self.adapter_id is not None else None}

    @property
    def cache_prompt(self) -> bool | None:
        return getattr(self.inner, "cache_prompt", None)

    def health(self) -> dict[str, Any]:
        return self.inner.health()

    def slots(self) -> list[dict[str, Any]]:
        return self.inner.slots()

    def slot_action(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.inner.slot_action(*args, **kwargs)

    def close(self) -> None:
        self.inner.close()

    def __enter__(self) -> AdapterClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _generate(client: Any, prompt: str, max_tokens: int) -> dict[str, Any]:
    try:
        response = client.complete(prompt, max_tokens=max_tokens, temperature=0.0, seed=0)
    except CompletionTruncatedError as error:
        response = error.response
    content = response.get("content")
    return {"generated": isinstance(content, str) and bool(content),
            "content_sha256": hashlib.sha256(str(content).encode()).hexdigest()}


def probe_llama_artifact(client: Any, *, adapter_id: int | None, prompt: str = PROBE_PROMPT,
                         max_tokens: int = 8) -> dict[str, Any]:
    """Base (no ``lora`` field) and selected generation, with the global scales unchanged before and after."""
    before = lora_adapters(client) if adapter_id is not None else []
    base = _generate(client, prompt, max_tokens)
    record = {"adapter_id": adapter_id, "base": base, "global_scales": [r["scale"] for r in before]}
    if adapter_id is not None:
        selected = _generate(AdapterClient(client, adapter_id=adapter_id), prompt, max_tokens)
        after = lora_adapters(client)
        fail_unless(after == before and all(r["scale"] == 0.0 for r in after), "unsupported:llama_lora",
                    "a global LoRA scale changed during the probe")
        record.update(selected=selected, outputs_differ=selected["content_sha256"] != base["content_sha256"])
        fail_unless(selected["generated"], "unsupported:llama_lora", "the selected adapter generated nothing")
    fail_unless(base["generated"], "infrastructure", "the base request generated nothing")
    record["global_post"] = False
    return record


# vLLM


class VllmCompletionClient:
    """``/v1/completions`` behind the raw-client contract (module docstring). Thread-safe like ``LlamaCppClient``."""

    def __init__(self, base_url: str, api_key: str, model: str, *, timeout: float = 60.0,
                 transport: httpx.BaseTransport | None = None, stop: Sequence[str] = ()) -> None:
        if not base_url.strip() or not api_key or not model:
            raise ValueError("base_url, api_key and model are required")
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.model, self.stop, self.cache_prompt = model, tuple(stop), None
        self._client = httpx.Client(base_url=base_url.rstrip("/"), headers={"Authorization": f"Bearer {api_key}"},
                                    timeout=timeout, transport=transport)

    def __enter__(self) -> VllmCompletionClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def _payload(self, prompt: str, *, max_tokens: int, temperature: float, grammar: str | None, seed: int | None,
                 id_slot: int | None, cache_prompt: bool | None, stream: bool) -> dict[str, Any]:
        if id_slot is not None or cache_prompt is not None:
            raise ValueError("vLLM has no llama.cpp slots: id_slot and cache_prompt are never forwarded")
        if grammar is not None:
            raise ValueError("unsupported:vllm_grammar: the vLLM arm declares grammar off")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if temperature < 0:
            raise ValueError("temperature must not be negative")
        payload: dict[str, Any] = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens,
                                   "temperature": temperature, "stream": stream}
        if seed is not None:
            payload["seed"] = seed
        if self.stop:
            payload["stop"] = list(self.stop)
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _terminal(self, finish: Any, usage: Mapping[str, Any], content: str, model: Any) -> dict[str, Any]:
        if model != self.model:
            raise LlamaCppResponseError(f"vLLM answered for model {model!r}, not the declared alias")
        prompt, completion = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        truncated = finish == "length"
        return {"content": content, "stop": True, "truncated": truncated, "finish_reason": finish,
                "stop_type": "limit" if truncated else "eos", "model": model, "tokens_evaluated": prompt,
                "tokens_predicted": completion, "timings": {"prompt_n": prompt, "predicted_n": completion}}

    def complete(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.6, grammar: str | None = None,
                 seed: int | None = None, id_slot: int | None = None, cache_prompt: bool | None = None,
                 timeout: float | None = None, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        payload = self._payload(prompt, max_tokens=max_tokens, temperature=temperature, grammar=grammar, seed=seed,
                                id_slot=id_slot, cache_prompt=cache_prompt, stream=False)
        extra = trace_headers(headers)  # W3C trace context only (vLLM extracts it); absent: the legacy request
        body = self._request("POST", "/v1/completions", json=payload, **({"timeout": timeout} if timeout else {}),
                             **({"headers": extra} if extra is not None else {}))
        choices = body.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0].get("text"), str):
            raise LlamaCppResponseError("vLLM returned no single text choice")
        response = self._terminal(choices[0].get("finish_reason"), body.get("usage") or {}, choices[0]["text"],
                                  body.get("model"))
        if response["truncated"]:
            raise CompletionTruncatedError(response)
        return response

    def stream_complete(self, prompt: str, *, max_tokens: int = 128, temperature: float = 0.6,
                        grammar: str | None = None, seed: int | None = None, id_slot: int | None = None,
                        cache_prompt: bool | None = None, timeout: float | None = None,
                        headers: Mapping[str, str] | None = None) -> Iterator[dict[str, Any]]:
        payload = self._payload(prompt, max_tokens=max_tokens, temperature=temperature, grammar=grammar, seed=seed,
                                id_slot=id_slot, cache_prompt=cache_prompt, stream=True)
        extra = trace_headers(headers)
        parts: list[str] = []
        finish, usage, model = None, {}, None
        try:
            options: dict[str, Any] = {"timeout": timeout} if timeout else {}
            if extra is not None:
                options["headers"] = extra
            with self._client.stream("POST", "/v1/completions", json=payload, **options) as response:
                self._raise_for_status(response)
                decoder = SSEJSONDecoder()
                for chunk in response.iter_bytes():
                    for event in decoder.feed(chunk):
                        model = event.get("model", model)
                        usage = event.get("usage") or usage
                        for choice in event.get("choices") or []:
                            text = choice.get("text")
                            if not isinstance(text, str):
                                raise LlamaCppResponseError("vLLM stream event without text")
                            finish = choice.get("finish_reason") or finish
                            if text:
                                parts.append(text)
                                yield {"content": text, "stop": False}
                decoder.finish()
        except httpx.TimeoutException as exc:
            raise LlamaCppTimeoutError("vLLM streaming completion timed out") from exc
        except httpx.RequestError as exc:
            raise LlamaCppConnectionError("vLLM streaming connection failed") from exc
        except SSEDecodeError as exc:
            raise LlamaCppResponseError(str(exc)) from exc
        if finish is None:
            raise LlamaCppResponseError("vLLM stream ended without a finish reason")
        terminal = self._terminal(finish, usage, "", model)
        yield terminal
        if terminal["truncated"]:
            raise CompletionTruncatedError(dict(terminal, content="".join(parts)))

    def health(self) -> dict[str, Any]:
        """vLLM's ``/health`` answers 200 with an empty body once the engine is ready."""
        try:
            response = self._client.get("/health")
        except httpx.TimeoutException as exc:
            raise LlamaCppTimeoutError("vLLM /health timed out") from exc
        except httpx.RequestError as exc:
            raise LlamaCppConnectionError("Could not connect to vLLM /health") from exc
        self._raise_for_status(response)
        return {"status": "ok"}

    def models(self) -> list[dict[str, Any]]:
        data = self._request("GET", "/v1/models").get("data")
        if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
            raise LlamaCppResponseError("vLLM /v1/models returned no list")
        return data

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise LlamaCppTimeoutError(f"vLLM {method} {path} timed out") from exc
        except httpx.RequestError as exc:
            raise LlamaCppConnectionError(f"Could not connect to vLLM for {method} {path}") from exc
        self._raise_for_status(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise LlamaCppResponseError("vLLM returned a non-JSON response", status_code=response.status_code,
                                        response_body=response.text) from exc
        if not isinstance(payload, dict):
            raise LlamaCppResponseError("vLLM returned a JSON value instead of an object")
        return payload

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        if response.status_code >= 400:
            if not response.is_closed and not hasattr(response, "_content"):
                response.read()
            raise LlamaCppResponseError(f"vLLM returned HTTP {response.status_code}: {response.text[:500]}",
                                        status_code=response.status_code, response_body=response.text)


def vllm_argv(executable: str | Path, *, model_dir: str | Path, alias: str, module: str | Path | None,
              chat_template: str | Path | None, max_model_len: int, max_num_seqs: int, dtype: str, max_cpu_loras: int,
              gpu_memory_utilization: float, port: int, host: str = "127.0.0.1",
              base_alias: str = BASE_ALIAS, otlp_port: int | None = None) -> list[str]:
    """``vllm serve`` with startup-declared LoRA modules only (module docstring); no secret is in argv."""
    fail_unless(dtype in ("bfloat16", "float16"), "unsupported:vllm_lora", f"dtype {dtype}")
    fail_unless(max_model_len > 0 and max_num_seqs > 0 and max_cpu_loras >= 1 and 0 < gpu_memory_utilization < 1,
                "did_not_fit", "vLLM shape")
    args = [str(executable), "serve", str(model_dir), "--served-model-name", base_alias if module else alias]
    if module is not None:
        args += ["--enable-lora",
            "--lora-modules", f"{alias}={module}", "--max-loras", "1", "--max-lora-rank", str(MAX_LORA_RANK),
            "--max-cpu-loras", str(max_cpu_loras)]
    if chat_template is not None:
        args += ["--chat-template", str(chat_template)]
    if otlp_port is not None:
        if type(otlp_port) is not int or not 0 < otlp_port < 65536:
            raise ValueError("OTLP port")
        args += ["--otlp-traces-endpoint", f"127.0.0.1:{otlp_port}"]
    return args + ["--max-model-len", str(max_model_len), "--max-num-seqs", str(max_num_seqs), "--dtype", dtype,
            "--gpu-memory-utilization", f"{gpu_memory_utilization:.2f}", "--seed", "0", "--host", host,
            "--port", str(port)]


def vllm_environment(*, api_key: str, home: str | Path, base: Mapping[str, str] | None = None) -> dict[str, str]:
    """Offline, telemetry-off, runtime LoRA updates disabled; the API key travels here, never in argv."""
    base = os.environ if base is None else base
    env = {name: base[name] for name in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if name in base}
    env.update(HOME=str(home), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
               DO_NOT_TRACK="1", VLLM_API_KEY=api_key, TOKENIZERS_PARALLELISM="false")
    env.pop("VLLM_ALLOW_RUNTIME_LORA_UPDATING", None)
    return env


class VllmServer(LlamaCppServer):
    """One managed ``vllm serve`` process for one PEFT module; lifecycle and log handling are ``LlamaCppServer``'s."""

    def __init__(self, python: str | Path, model_dir: str | Path, api_key: str, log_path: str | Path, *, alias: str,
                 module: str | Path | None, chat_template: str | Path | None, max_model_len: int, max_num_seqs: int, dtype: str,
                 gpu_memory_utilization: float = 0.88, max_cpu_loras: int = 1, port: int = 8000,
                 host: str = "127.0.0.1", otlp_port: int | None = None) -> None:
        super().__init__(Path(python).with_name("vllm"), model_dir, api_key, log_path, host=host, port=port,
                         context_size=max_model_len, parallel=max_num_seqs)
        self.argv = vllm_argv(self.executable, model_dir=model_dir, alias=alias, module=module,
                              chat_template=chat_template, max_model_len=max_model_len, max_num_seqs=max_num_seqs,
                              dtype=dtype, max_cpu_loras=max_cpu_loras, gpu_memory_utilization=gpu_memory_utilization,
                              port=port, host=host, otlp_port=otlp_port)

    def settings(self) -> dict[str, Any]:
        return {"engine": "vllm", "argv": list(self.argv), "runtime_lora_updating": False}

    def start(self) -> None:
        if self.is_running:
            raise LlamaCppServerError("vLLM is already running")
        if not self.executable.is_file() or not self.model.is_dir():
            raise FileNotFoundError("the isolated vLLM executable or the exact HF base directory is missing")
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((self.host, self.port))
            except OSError as exc:
                raise LlamaCppServerError(f"Cannot start vLLM: {self.host}:{self.port} is already in use") from exc
        self.executable.chmod(self.executable.stat().st_mode | stat.S_IXUSR)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("ab")
        env = vllm_environment(api_key=self.api_key, home=self.log_path.parent)
        try:
            self._process = subprocess.Popen(self.argv, env=env, cwd=str(self.log_path.parent),
                                             stdin=subprocess.DEVNULL, stdout=self._log_file,
                                             stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as exc:
            self._log_file.close()
            self._log_file = None
            raise LlamaCppServerError(f"Could not execute vLLM: {exc}") from exc


_VLLM_PROBE = """
import hashlib, json, sys
import importlib.metadata as metadata
files = json.loads(sys.argv[1])
dist = metadata.distribution("vllm")
out = {"version": dist.version, "python": sys.version.split()[0], "files": {}}
for name in files:
    path = dist.locate_file(name)
    try:
        out["files"][name] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    except OSError:
        out["files"][name] = None
print(json.dumps(out))
"""


def verify_vllm_environment(python: str | Path, *, runner: Callable[..., Any] = subprocess.run) -> dict[str, Any]:
    """The isolated interpreter's vLLM version and pinned source hashes (Qwen3 ``SupportsLoRA``, LoRA config and
    request); any difference is ``unsupported:vllm_lora``. Run offline with no secret in its environment."""
    from .artifacts import VLLM_PIN

    files = [name for name in VLLM_PIN if name.endswith(".py")]
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "HF_HUB_OFFLINE": "1", "VLLM_NO_USAGE_STATS": "1"}
    result = runner([str(python), "-s", "-P", "-c", _VLLM_PROBE, json.dumps(files)], env=env, capture_output=True,
                    text=True, stdin=subprocess.DEVNULL, check=False)
    fail_unless(result.returncode == 0, "unsupported:vllm_lora", "the isolated vLLM interpreter did not answer")
    found = json.loads(result.stdout.strip().splitlines()[-1])
    fail_unless(found["version"] == VLLM_PIN["version"], "unsupported:vllm_lora", f"vllm {found['version']}")
    for name in files:
        fail_unless(found["files"].get(name) == VLLM_PIN[name], "unsupported:vllm_lora", f"{name} differs from the pin")
    return {"version": found["version"], "python": found["python"], "files": found["files"]}


def probe_vllm(client: VllmCompletionClient, *, alias: str, module: str | Path, base_alias: str = BASE_ALIAS,
               prompt: str = PROBE_PROMPT) -> dict[str, Any]:
    """The startup model list, an absent runtime-update endpoint and one minimal generation on the alias."""
    models = client.models()
    ids = sorted(item.get("id") for item in models)
    fail_unless(ids == sorted([alias, base_alias]), "unsupported:vllm_lora", f"served models {ids}")
    lora = next(item for item in models if item.get("id") == alias)
    fail_unless(lora.get("parent") in (None, base_alias), "unsupported:vllm_lora", "the module's parent model")
    root = lora.get("root")
    fail_unless(root in (None, alias) or os.path.realpath(str(root)) == os.path.realpath(str(module)),
                "unsupported:vllm_lora", "the module path differs from the artifact")
    try:
        client._request("POST", "/v1/load_lora_adapter", json={"lora_name": "probe", "lora_path": str(module)})
        runtime_update = "enabled"
    except LlamaCppResponseError as error:
        runtime_update = "absent" if error.status_code in (404, 405) else f"refused:{error.status_code}"
    fail_unless(runtime_update != "enabled", "unsupported:vllm_lora", "runtime LoRA updating is enabled")
    generation = _generate(client, prompt, 8)
    fail_unless(generation["generated"], "unsupported:vllm_lora", "the alias generated nothing")
    return {"models": ids, "runtime_update": runtime_update, "generation": generation, "max_loras": 1,
            "max_lora_rank": MAX_LORA_RANK}


# Fit


def artifact_bytes(manifest: Mapping[str, Any], *, base_gguf_bytes: int | None = None) -> int:
    """The bytes one served artifact puts on the GPU: base plus adapter, the requantized file, or HF plus module."""
    files = manifest["files"]
    family = manifest["semantic"]["family"]
    if family == "gguf_lora":
        return manifest["semantic"]["base"]["gguf"]["bytes"] + files["adapter.f16.gguf"][0]
    if family == "merged_gguf":
        return files[f"model.{manifest['semantic']['quantization']}.gguf"][0]
    fail_unless(family == "vllm" and base_gguf_bytes is not None, "did_not_fit", "vLLM needs the HF weight bytes")
    return int(base_gguf_bytes) + files["adapter_model.safetensors"][0]


def artifact_capacity(envelope: Any, lock: Any, manifest: Mapping[str, Any], *, shape: str, help_text: str,
                      weights_bytes: int, affinity: str = "pinned", budget: Any = None) -> dict[str, Any]:
    """Size one artifact at ``shape`` from its own bytes (module docstring); never lowers the per-slot context."""
    from tidemark.eval.serving import ModelSpec
    from waypoint.runtime import REQUIRED_CONTEXT, capacity_decisions, capacity_gate

    config = lock.source_pin("base4b")["config"]
    spec = ModelSpec(manifest["artifact_id"], manifest["serving"]["alias"], n_layer=config["num_hidden_layers"],
                     n_kv_head=config["num_key_value_heads"], head_dim=config["head_dim"],
                     weights_mib=-(-int(weights_bytes) // (1024 * 1024)))
    decisions = capacity_decisions(envelope, spec, shape=shape, help_text=help_text, affinity=affinity, budget=budget)
    gate, plan = capacity_gate(decisions, shape=shape, envelope=envelope)
    record = {"artifact_id": manifest["artifact_id"], "engine": manifest["serving"]["engine"], "shape": shape,
              "weights_bytes": int(weights_bytes), "status": "fits" if gate.fits else "did_not_fit",
              "reason": gate.reason, "estimate_only": manifest["serving"]["engine"] == "vllm",
              "per_slot_context": plan.per_slot_context if plan else REQUIRED_CONTEXT[shape],
              "total_slots": plan.total_slots if plan else 0, "total_context": plan.total_context if plan else 0,
              "total_context_rule": "total_context = per_slot_context * total_slots",
              "plan_sha256": plan.sha256() if plan else None}
    if plan is not None:
        fail_unless(plan.total_context == plan.per_slot_context * plan.total_slots, "did_not_fit", "total_context")
    return {"record": record, "plan": plan, "gate": gate}


# Launching one artifact


@dataclass
class LaunchedArtifact:
    """One started, verified artifact server and the raw client the smoke wraps per episode."""

    manifest: Mapping[str, Any]
    engine: str
    server: Any
    api_key: str = field(repr=False)
    serving_record: dict[str, Any] = field(default_factory=dict)
    fit: dict[str, Any] = field(default_factory=dict)
    adapter_id: int | None = None
    adapter_path: str | None = None
    admission: Any = None
    transport: Any = None
    _raw: Any = None

    @property
    def slots(self) -> int:
        return int(self.serving_record["agent_slots"])

    @property
    def pass_slot(self) -> bool:
        return self.engine == "llama.cpp"

    def raw(self) -> Any:
        if self._raw is None:
            from toolsmith.backends import LlamaCppClient

            if self.engine == "vllm":
                self._raw = VllmCompletionClient(self.server.base_url, self.api_key, self.manifest["serving"]["alias"],
                                                 timeout=900.0, transport=self.transport)
            else:
                self._raw = LlamaCppClient(self.server.base_url, self.api_key, timeout=900.0, transport=self.transport)
        return self._raw

    def client(self) -> Any:
        """The shared thread-safe raw client for this alias (an ``AdapterClient`` for an unmerged GGUF LoRA)."""
        if self.engine == "llama.cpp" and self.manifest["semantic"]["family"] == "gguf_lora":
            return AdapterClient(self.raw(), adapter_id=self.adapter_id)
        return self.raw()

    def probe(self) -> dict[str, Any]:
        if self.engine == "vllm":
            return probe_vllm(self.raw(), alias=self.manifest["serving"]["alias"], module=self.adapter_path)
        return probe_llama_artifact(self.raw(), adapter_id=self.adapter_id)

    def serving(self) -> dict[str, Any]:
        return dict(self.serving_record)

    def fit_record(self) -> dict[str, Any]:
        return dict(self.fit)

    def stop(self) -> None:
        try:
            if self._raw is not None:
                self._raw.close()
        finally:
            self.server.stop(timeout=30)


_CONCURRENCY = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x")


def vllm_concurrency(log_text: str, per_slot_context: int) -> float | None:
    """vLLM's own startup statement of how many full-length requests its KV cache holds (None if absent)."""
    found = None
    for tokens, value in _CONCURRENCY.findall(log_text):
        if int(tokens.replace(",", "")) == per_slot_context:
            found = float(value)
    return found


@dataclass
class ArtifactLauncher:
    """Start the exact exported artifact with its own fit (module docstring). ``start_*`` hooks exist for tests."""

    lock: Any
    local: Path
    shape: str
    affinity: str
    api_key: str = field(repr=False)
    log_dir: Path = Path("/content/whetstone-serving-logs")
    port: int = 8093
    server_bin: Path | None = None
    help_text: str = ""
    envelope: Any = None
    budget: Any = None
    query_gpu: Callable[[], Mapping[str, Any]] | None = None
    base_ggufs: Mapping[str, Path] = field(default_factory=dict)
    model_dir: Path | None = None
    vllm_python: Path | None = None
    vllm_dtype: str = "float16"
    gpu_memory_utilization: float = 0.88
    start_llama: Callable[..., Any] | None = None
    start_vllm: Callable[..., Any] | None = None
    verified: dict[str, str] = field(default_factory=dict)

    def __call__(self, manifest: Mapping[str, Any], *, serving: Mapping[str, Any] | None = None) -> LaunchedArtifact:
        from .artifacts import export_name, verify_artifact

        root = Path(self.local) / export_name(manifest["label"], manifest["semantic"]["row"], manifest["gpu"])
        # Re-hash only when a file's size or modification time changed since this session last verified it.
        stamp = canonical_hash(sorted([p.name, p.stat().st_size, p.stat().st_mtime_ns]
                                      for p in root.rglob("*") if p.is_file())) if root.is_dir() else None
        if self.verified.get(str(root)) != stamp or stamp is None:
            fail_unless(verify_artifact(root)["sha256"] == manifest["sha256"], "artifact_hash_mismatch", root.name)
            self.verified[str(root)] = stamp
        fail_unless(canonical_hash({k: v for k, v in manifest.items() if k != "sha256"}) == manifest["sha256"],
                    "artifact_hash_mismatch", "manifest")
        if manifest["serving"]["engine"] == "vllm":
            return self._vllm(manifest, root, serving)
        return self._llama(manifest, root, serving)

    def _base(self, pin: Mapping[str, Any]) -> Path:
        from .training.config import digest

        path = self.base_ggufs.get(pin["quantization"])
        fail_unless(path is not None and Path(path).is_file(), "artifact_missing", f"base {pin['quantization']} GGUF")
        key = str(path)
        if key not in self.verified:
            self.verified[key] = digest(path) if Path(path).stat().st_size == pin["bytes"] else "size"
        fail_unless(self.verified[key] == pin["sha256"], "artifact_hash_mismatch", f"base {pin['quantization']} GGUF")
        return Path(path)

    def _llama_start(self, preset: Any, extra: list[str], model: Path, name: str) -> Any:
        if self.start_llama is not None:
            return self.start_llama(preset, extra, model)
        from toolsmith.backends import LlamaCppClient

        server = LlamaCppServer(self.server_bin, model, self.api_key, Path(self.log_dir) / f"{name}.log", port=self.port,
                                context_size=preset.context_size, parallel=preset.parallel, extra_args=extra)
        probe = LlamaCppClient(server.base_url, self.api_key, timeout=30.0)
        try:
            server.start()
            server.wait_until_healthy(probe, timeout=900, poll_interval=2)
        except BaseException:
            server.stop(timeout=30)
            raise
        finally:
            probe.close()
        return server

    def _decode(self, server: Any) -> float | None:
        import time

        from steadyhand.eval.serving import SELF_TEST_PROMPT, decode_speed
        from toolsmith.backends import LlamaCppClient

        with LlamaCppClient(server.base_url, self.api_key, timeout=300.0) as client:
            started = time.perf_counter()
            try:
                response = client.complete(SELF_TEST_PROMPT, max_tokens=64, temperature=0.0, seed=0)
            except CompletionTruncatedError as error:
                response = error.response
            return decode_speed(response, time.perf_counter() - started)

    def _llama(self, manifest: Mapping[str, Any], root: Path, serving: Mapping[str, Any] | None) -> LaunchedArtifact:
        from dataclasses import replace

        from waypoint.runtime import fit_waypoint_server, serving_record

        semantic, extra, adapter = manifest["semantic"], [], None
        if semantic["family"] == "gguf_lora":
            check_lora_help(self.help_text)
            model = self._base(semantic["base"]["gguf"])
            adapter = str(root / "adapter.f16.gguf")
            extra = lora_server_args([adapter])
            weights = artifact_bytes(manifest)
        else:
            model, weights = root / f"model.{semantic['quantization']}.gguf", artifact_bytes(manifest)
        capacity = artifact_capacity(self.envelope, self.lock, manifest, shape=self.shape, help_text=self.help_text,
                                     weights_bytes=weights, affinity=self.affinity, budget=self.budget)
        fail_unless(capacity["plan"] is not None, "did_not_fit", str(capacity["record"]["reason"]))
        plan, name = capacity["plan"], manifest["artifact_id"]
        if serving is None:
            fitted, plan, gate = fit_waypoint_server(
                plan, help_text=self.help_text, query_gpu=self.query_gpu, probe=self._decode,
                start=lambda preset, args: self._llama_start(preset, list(args) + extra, model, name))
            fail_unless(gate.fits, "did_not_fit", json_reason(gate.evidence))
            server = fitted.server
            fit = {"estimate": capacity["record"], "attempts": fitted.attempts, "decode_tps": fitted.decode_tps,
                   "plan": plan.as_dict()}
        else:
            plan = replace(plan, agent_slots=serving["agent_slots"], compactor_slots=serving["compactor_slots"],
                           kv_cache=serving["kv_cache"], flash_attn=serving["flash_attn"],
                           batch_size=serving["batch_size"], ubatch_size=serving["ubatch_size"],
                           llama_threads=serving["llama_threads"], episode_workers=serving["episode_workers"])
            fail_unless(plan.per_slot_context == serving["per_slot_context"], "did_not_fit", "per-slot context changed")
            try:
                server = self._llama_start(plan.preset(), plan.server_args(self.help_text) + extra, model, name)
            except (LlamaCppServerError, LlamaCppTimeoutError, OSError) as error:
                raise ArtifactError("did_not_fit", f"declared shape did not start: {error}"[:300]) from None
            fit = {"frozen": True, "plan": plan.as_dict()}
        record = {**serving_record(plan), "episode_workers": plan.episode_workers, "affinity": self.affinity,
                  "engine": "llama.cpp", "alias": manifest["serving"]["alias"], "artifact_id": manifest["artifact_id"],
                  "artifact_sha256": manifest["sha256"], "model_file": Path(model).name, "adapter_id": None,
                  "scale": None, "mixed_adapter_batches": False}
        launched = LaunchedArtifact(manifest, "llama.cpp", server, self.api_key, record, fit, adapter_path=adapter)
        try:
            if adapter is not None:
                launched.adapter_id = discover_adapters(launched.raw(), [adapter])[adapter]
                record.update(adapter_id=launched.adapter_id, scale=1.0)
        except BaseException:
            launched.stop()
            raise
        return launched

    def _vllm(self, manifest: Mapping[str, Any], root: Path, serving: Mapping[str, Any] | None) -> LaunchedArtifact:
        from waypoint.runtime import REQUIRED_CONTEXT

        from .eval.vllm_broker import VllmAdmission

        fail_unless(self.vllm_python is not None and self.model_dir is not None, "unsupported:vllm_lora",
                    "WHETSTONE_VLLM_PYTHON and WHETSTONE_MODEL_DIR are required")
        if self.start_vllm is None and "vllm" not in self.verified:
            self.verified["vllm"] = canonical_hash(verify_vllm_environment(self.vllm_python))
        pin = self.lock.source("base4b")
        weights = artifact_bytes(manifest, base_gguf_bytes=sum(pin["files"][n]["bytes"] for n in pin["weights"]))
        capacity = artifact_capacity(self.envelope, self.lock, manifest, shape=self.shape, help_text=self.help_text,
                                     weights_bytes=weights, affinity=self.affinity, budget=self.budget) \
            if self.envelope is not None else {"record": {"total_slots": 1, "estimate_only": True}}
        context = REQUIRED_CONTEXT[self.shape]
        seqs = serving["agent_slots"] if serving else max(1, capacity["record"]["total_slots"] or 1)
        attempts = []
        while seqs >= 1:
            kwargs = dict(alias=manifest["serving"]["alias"], module=str(root), chat_template=str(root / "chat_template.jinja"),
                          max_model_len=context, max_num_seqs=seqs, dtype=self.vllm_dtype,
                          gpu_memory_utilization=self.gpu_memory_utilization, port=self.port)
            try:
                server = self._vllm_start(manifest, kwargs)
            except (LlamaCppServerError, LlamaCppTimeoutError, OSError) as error:
                attempts.append({"max_num_seqs": seqs, "error": str(error)[-300:]})
                if serving is not None:
                    break
                seqs -= 1
                continue
            log = Path(server.log_path).read_text(errors="replace") if Path(server.log_path).exists() else ""
            concurrency = vllm_concurrency(log, context)
            attempts.append({"max_num_seqs": seqs, "concurrency": concurrency})
            if concurrency is not None and concurrency < seqs and serving is None:
                server.stop(timeout=30)
                seqs = int(concurrency)
                continue
            fail_unless(concurrency is None or concurrency >= seqs, "did_not_fit", "declared vLLM shape exceeds its KV cache")
            record = {"engine": "vllm", "per_slot_context": context, "agent_slots": seqs, "compactor_slots": 0,
                      "total_slots": seqs, "total_context": context * seqs, "episode_workers": serving[
                          "episode_workers"] if serving else seqs + max(1, seqs // 2), "affinity": "work_conserving",
                      "dtype": self.vllm_dtype, "gpu_memory_utilization": self.gpu_memory_utilization,
                      "max_loras": 1, "max_lora_rank": MAX_LORA_RANK, "max_cpu_loras": 1, "kv_concurrency": concurrency,
                      "alias": manifest["serving"]["alias"], "artifact_id": manifest["artifact_id"],
                      "artifact_sha256": manifest["sha256"], "argv": server.settings().get("argv"),
                      "runtime_lora_updating": False, "cache_policy": "vllm_prefix_cache_default"}
            admission = VllmAdmission(f"vllm-{manifest['artifact_id']}-{self.port}", seqs)
            return LaunchedArtifact(manifest, "vllm", server, self.api_key, record,
                                    {"estimate": capacity["record"], "attempts": attempts}, adapter_path=str(root),
                                    admission=admission)
        raise ArtifactError("did_not_fit" if attempts else "unsupported:vllm_lora",
                            f"vLLM did not start at {context} tokens per sequence: {attempts[-1:]}")

    def _vllm_start(self, manifest: Mapping[str, Any], kwargs: Mapping[str, Any]) -> Any:
        if self.start_vllm is not None:
            return self.start_vllm(**kwargs)
        server = VllmServer(self.vllm_python, self.model_dir, self.api_key,
                            Path(self.log_dir) / f"{manifest['artifact_id']}-vllm.log", **kwargs)
        probe = VllmCompletionClient(server.base_url, self.api_key, kwargs["alias"], timeout=30.0)
        try:
            server.start()
            server.wait_until_healthy(probe, timeout=1800, poll_interval=5)
        except BaseException:
            server.stop(timeout=30)
            raise
        finally:
            probe.close()
        return server


def json_reason(evidence: Mapping[str, Any]) -> str:
    return str(evidence.get("error") or evidence.get("reason") or "no fitted shape")[:300]


__all__ = ["AdapterClient", "ArtifactLauncher", "BASE_ALIAS", "LaunchedArtifact", "PROBE_PROMPT", "SERVING_VERSION", "VllmCompletionClient", "VllmServer",
           "alias_profile", "artifact_bytes", "artifact_capacity", "check_lora_help", "discover_adapters",
           "lora_adapters", "lora_server_args", "probe_llama_artifact", "probe_vllm", "verify_vllm_environment",
           "vllm_argv", "vllm_concurrency", "vllm_environment"]
