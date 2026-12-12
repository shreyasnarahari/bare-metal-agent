"""Part 5 CPU export gate: fake tensors, conversions, servers and smokes through the real export and serving code.

Everything here is ``cpu_control`` evidence: a tiny two-layer adapter, a scripted converter/quantizer stand-in behind
the real isolated-driver request protocol, and scripted llama.cpp/vLLM endpoints behind real ``LlamaCppClient``,
``AdapterClient`` and ``VllmCompletionClient`` transports. It proves the control plane only: tensor refusals, the
exact converter argv, atomic manifests, resume and Drive restore, the default payload, per-request LoRA selection
with a non-zero probed id, startup-only vLLM modules, no ``id_slot`` on vLLM, every phase, and no-effect replay. It
never converts a real model, starts a server or measures quality.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx

from plumbline.runner import write_json_durably
from toolsmith.evaluation.models import canonical_hash

from ..artifacts import (MANIFEST, ArtifactError, export_name, inspect_adapter, training_source, verify_artifact)
from ..training.config import TARGETS, TrainingConfig, digest, read

LAYERS = 2
CONFIG = {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 8, "num_attention_heads": 2, "head_dim": 4,
          "num_key_value_heads": 1, "intermediate_size": 16, "num_hidden_layers": LAYERS, "torch_dtype": "bfloat16",
          "vocab_size": 32}
TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
FAKE_SECRET = "local-key-for-the-export-gate-0123456789"
ROWS = ("lora-q4km", "merged-q4km", "merged-q8_0", "vllm-peft")


# Fixture files


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], bytes]], dtype: str = "F32") -> None:
    header, data, offset = {}, bytearray(), 0
    for name in sorted(tensors):
        shape, raw = tensors[name]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        data += raw
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(text)) + text + bytes(data))


def adapter_tensors(rank: int = 32, *, value: float = 0.01) -> dict[str, tuple[list[int], bytes]]:
    from ..artifacts import _GROUP, module_shapes

    tensors = {}
    for layer in range(LAYERS):
        for target, (fan_in, fan_out) in module_shapes(CONFIG).items():
            stem = f"base_model.model.model.layers.{layer}.{_GROUP[target]}.{target}"
            for suffix, shape in (("lora_A", [rank, fan_in]), ("lora_B", [fan_out, rank])):
                count = shape[0] * shape[1]
                tensors[f"{stem}.{suffix}.weight"] = (shape, struct.pack(f"<{count}f", *([value] * count)))
    return tensors


def write_adapter(directory: Path, *, options: dict[str, Any] | None = None,
                  tensors: dict[str, tuple[list[int], bytes]] | None = None) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    config = {"peft_type": "LORA", "r": 32, "lora_alpha": 32, "lora_dropout": 0.0, "bias": "none",
              "target_modules": sorted(TARGETS), "modules_to_save": None, "use_dora": False, "use_rslora": False,
              "task_type": "CAUSAL_LM", **(options or {})}
    (directory / "adapter_config.json").write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    write_safetensors(directory / "adapter_model.safetensors", adapter_tensors() if tensors is None else tensors)
    return directory


def fake_gguf(path: Path, metadata: dict[str, Any], tensors: int = 0) -> None:
    out = bytearray(b"GGUF") + struct.pack("<I", 3) + struct.pack("<QQ", tensors, len(metadata))
    for key, value in metadata.items():
        raw = key.encode()
        out += struct.pack("<Q", len(raw)) + raw
        if isinstance(value, str):
            text = value.encode()
            out += struct.pack("<I", 8) + struct.pack("<Q", len(text)) + text
        elif isinstance(value, float):
            out += struct.pack("<I", 6) + struct.pack("<f", value)
        else:
            out += struct.pack("<I", 4) + struct.pack("<I", value)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))


def model_gguf(path: Path, file_type: int) -> None:
    fake_gguf(path, {"general.architecture": "qwen3", "qwen3.block_count": LAYERS, "general.file_type": file_type,
                     "tokenizer.chat_template": TEMPLATE}, tensors=3)


def base_model(root: Path) -> tuple[Path, dict[str, Any]]:
    root.mkdir(parents=True, exist_ok=True)
    contents = {"config.json": json.dumps(CONFIG), "generation_config.json": "{}", "tokenizer.json": "{}",
                "tokenizer_config.json": json.dumps({"chat_template": TEMPLATE}), "vocab.json": "{}", "merges.txt": "",
                "model.safetensors.index.json": "{}"}
    for name, text in contents.items():
        (root / name).write_text(text, encoding="utf-8")
    write_safetensors(root / "model.safetensors", {"model.embed_tokens.weight": ([4, 2], b"\0" * 32)})
    files = {path.name: {"bytes": path.stat().st_size, "sha256": digest(path)} for path in root.iterdir()}
    pin = {"repo": "fixture/base", "revision": "0" * 40, "files": files, "weights": ["model.safetensors"],
           "template": {"sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest()}, "config": dict(CONFIG)}
    return root, pin


def training_run(local: Path, adapter: Path, gpu: str = "cpu") -> Path:
    """A sealed fake part 4 smoke run whose checkpoint holds ``adapter``'s exact files."""
    from ..training.checkpoints import REQUIRED, publish
    from ..training.replay import summarize

    config = TrainingConfig("smoke", "cpu", "fp16")
    identity = dict(config=config.record(), evidence_class="cpu_control", steps=50, samples=500,
                    template={"source_template_sha256": hashlib.sha256(TEMPLATE.encode()).hexdigest()}, manifest="f" * 64)
    folder = local / ".fixture-checkpoint"
    folder.mkdir(parents=True)
    for name in REQUIRED | {"scaler.pt"}:
        (folder / name).write_text("synthetic")
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        shutil.copyfile(adapter / name, folder / name)
    write_json_durably(folder / "trainer_state.json", dict(global_step=50, log_history=[
        {"step": n, "loss": 1.0} for n in range(1, 51)]))
    write_json_durably(folder / "progress.json", {"cursor": 800})
    root = local / config.run_id.replace("-cpu", f"-{gpu}")
    final = publish(folder, root, identity, 50)
    shutil.rmtree(folder)
    evidence = dict(resumed=[25], tokens=800, examples=800, seconds=1, peak_bytes=1)
    report = summarize(identity, read(final / "seal.json"), evidence)
    for name, data in (("identity", identity), ("evidence", evidence), ("report", dict(report, sha256=canonical_hash(report)))):
        write_json_durably(root / f"{name}.json", data)
    return root


class FakeConverters:
    """The isolated-driver protocol on CPU: reads each request, writes the declared outputs and result."""

    def __init__(self, base: Path) -> None:
        self.base, self.calls = base, []

    def __call__(self, argv: list[str], *, log: Path, env: dict[str, str], cwd: Path) -> int:
        blob = json.dumps([argv, env])
        if FAKE_SECRET in blob or "HF_TOKEN" in env or "LOCAL_KEY" in env or env.get("CUDA_VISIBLE_DEVICES") != "":
            raise AssertionError("a conversion command received a secret or a GPU")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(f"fixture {Path(argv[0]).name}\n", encoding="utf-8")
        if Path(argv[0]).name == "llama-quantize":
            self.calls.append(("quantize", argv[3]))
            model_gguf(Path(argv[2]), {"Q4_K_M": 15, "Q8_0": 7}[argv[3]])
            return 0
        if argv[1:3] != ["-s", "-P"] or not argv[3].endswith("export_driver.py"):
            raise AssertionError("a driver ran without the fixed isolated argv")
        request = read(Path(argv[4]))
        step = request["step"]
        self.calls.append((step, None))
        if step == "merge":
            out = Path(request["out"])
            out.mkdir(parents=True)
            (out / "config.json").write_text(json.dumps(dict(CONFIG, dtype="bfloat16")), encoding="utf-8")
            write_safetensors(out / "model.safetensors", {"model.embed_tokens.weight": ([4, 2], b"\1" * 32)})
            for name in request["copy"]:
                shutil.copyfile(self.base / name, out / name)
            result = {"status": "completed", "adapted_modules": request["expected_modules"], "dtype": "bf16",
                      "device": "cpu", "packages": {"fixture": "1"}}
        else:
            script = Path(request["script"])
            if digest(script) != request["script_sha256"] or request["argv"][0] != str(script):
                result = {"status": "unsupported:converter"}
            else:
                out = Path(request["argv"][request["argv"].index("--outfile") + 1])
                if step == "lora":
                    fake_gguf(out, {"general.architecture": "qwen3", "general.type": "adapter", "adapter.type": "lora",
                                    "adapter.lora.alpha": 32.0}, tensors=2 * LAYERS * len(TARGETS))
                elif step == "hf":
                    model_gguf(out, 32)
                result = {"status": "completed"}
        write_json_durably(Path(request["result"]), dict(result, step=step))
        return 0 if result["status"] == "completed" else 2


def toolchain(root: Path, model_dir: Path, pin: dict[str, Any]) -> Any:
    from ..export import Toolchain

    llama = root / "llama.cpp"
    llama.mkdir(parents=True)
    pins = {"ref": "fixture", "commit": "0" * 40}
    for name in ("convert_lora_to_gguf.py", "convert_hf_to_gguf.py"):
        (llama / name).write_text(f"# fixture {name}\n", encoding="utf-8")
        pins[name] = digest(llama / name)
    (llama / "llama-quantize").write_text("fixture", encoding="utf-8")
    ggufs = {}
    for quant, file_type in (("Q4_K_M", 15), ("Q8_0", 7)):
        model_gguf(root / f"base-{quant}.gguf", file_type)
        ggufs[quant] = root / f"base-{quant}.gguf"
    gguf_pins = {quant: {"repo": "fixture/gguf", "revision": "1" * 40, "file": path.name, "quantization": quant,
                         "bytes": path.stat().st_size, "sha256": digest(path)} for quant, path in ggufs.items()}
    tools = Toolchain(convert_python=Path("/fixture/convert/bin/python"), llama_cpp=llama, model_dir=model_dir,
                      quantize=llama / "llama-quantize", merge_python=Path("/fixture/train/bin/python"),
                      base_ggufs=ggufs, pins=pins, evidence_class="cpu_control", secrets=(FAKE_SECRET,))
    return tools, gguf_pins


# Scripted servers


class ScriptedEndpoint:
    """llama-server or vLLM endpoints answering native Qwen3 text from the task reference (never model evidence)."""

    def __init__(self, variants: list[Any], *, engine: str, alias: str, adapter_id: int | None = None,
                 adapter_path: str | None = None) -> None:
        self.tasks = {v.task.goal: v.task for v in variants}
        self.engine, self.alias, self.adapter_id, self.adapter_path = engine, alias, adapter_id, adapter_path
        self.requests: list[dict[str, Any]] = []
        self.counter: Counter = Counter()

    def text(self, prompt: str) -> str:
        from .data_gate import ScriptedTeacherLlama

        payload = json.loads(prompt)
        messages = payload["messages"]
        goal = next(m["content"] for m in messages if m["role"] == "user")
        # The scripted task model is stateful; rebuild its state from the history so the endpoint stays stateless.
        llama = ScriptedTeacherLlama(self.tasks[goal], "follow", 0, self.counter)
        for index, message in enumerate(messages):
            if message["role"] == "assistant":
                llama.complete(json.dumps({"messages": messages[:index], "tools": payload.get("tools") or []}), id_slot=0)
        return llama.complete(prompt, id_slot=0)["content"]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else None
        if path == "/health":
            return httpx.Response(200, json={"status": "ok"}) if self.engine == "llama.cpp" else httpx.Response(200)
        if path == "/lora-adapters":
            if request.method != "GET":
                raise AssertionError("a global LoRA scale must never be posted")
            return httpx.Response(200, json=[{"id": self.adapter_id, "path": self.adapter_path, "scale": 0.0}])
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "whetstone-base4b-hf"},
                                                      {"id": self.alias, "parent": "whetstone-base4b-hf",
                                                       "root": self.adapter_path}]})
        if path == "/v1/load_lora_adapter":
            return httpx.Response(404, json={"detail": "Not Found"})
        self.requests.append(body)
        if path == "/completion":
            selected = body.get("lora")
            if self.adapter_id is None and "lora" in body:
                raise AssertionError("a merged or base artifact request carried a LoRA field")
            if selected is not None and selected != [{"id": self.adapter_id, "scale": 1.0}]:
                raise AssertionError("the request selected another adapter or scale")
            if self.adapter_id is not None and body["n_predict"] > 8 and selected is None:
                raise AssertionError("an adapter smoke request fell back to the base model")
            text = self.text(body["prompt"]) if body["n_predict"] > 8 else "ready"
            return httpx.Response(200, json={"content": text, "stop": True, "tokens_evaluated": 40,
                                             "tokens_predicted": 8, "truncated": False})
        if path == "/v1/completions":
            if {"id_slot", "cache_prompt", "grammar", "lora"} & set(body) or body["model"] != self.alias:
                raise AssertionError("a vLLM request carried a llama.cpp field or another model")
            text = self.text(body["prompt"]) if body["max_tokens"] > 8 else "ready"
            return httpx.Response(200, json={"model": self.alias, "choices": [{"text": text, "finish_reason": "stop"}],
                                             "usage": {"prompt_tokens": 40, "completion_tokens": 8}})
        raise AssertionError(f"unexpected endpoint {path}")


class FakeServer:
    base_url = "http://127.0.0.1:9"

    def __init__(self) -> None:
        self.stopped = 0

    def stop(self, timeout: float = 0) -> None:
        self.stopped += 1


def fake_launcher(local: Path, variants: list[Any], endpoints: dict[str, ScriptedEndpoint], *,
                  did_not_fit: set[str] = frozenset()) -> Any:
    from ..serving import LaunchedArtifact, discover_adapters

    def launch(manifest: dict[str, Any], *, serving: dict[str, Any] | None = None) -> Any:
        from ..artifacts import fail_unless

        row = manifest["semantic"]["row"]
        fail_unless(row not in did_not_fit, "did_not_fit", "fixture: one slot does not fit")
        root = local / export_name(manifest["label"], row, manifest["gpu"])
        engine = manifest["serving"]["engine"]
        adapter = str(root / ("adapter.f16.gguf" if row.startswith("lora-") else "")) if engine == "llama.cpp" else str(root)
        endpoint = endpoints.setdefault(manifest["artifact_id"], ScriptedEndpoint(
            variants, engine=engine, alias=manifest["serving"]["alias"],
            adapter_id=3 if row.startswith("lora-") else None, adapter_path=adapter))
        slots = (serving or {}).get("agent_slots", 2)
        record = {"engine": engine, "per_slot_context": 16384, "agent_slots": slots, "compactor_slots": 0,
                  "total_slots": slots, "total_context": 16384 * slots,
                  "episode_workers": (serving or {}).get("episode_workers", 1), "alias": manifest["serving"]["alias"],
                  "artifact_id": manifest["artifact_id"], "artifact_sha256": manifest["sha256"],
                  "kv_cache": "f16", "flash_attn": False, "batch_size": 512, "ubatch_size": 512, "llama_threads": 2}
        launched = LaunchedArtifact(manifest, engine, FakeServer(), FAKE_SECRET, record, {"fixture": True},
                                    adapter_path=adapter, transport=httpx.MockTransport(endpoint))
        if engine == "vllm":
            from .vllm_broker import VllmAdmission

            launched.admission = VllmAdmission(f"fixture-{manifest['artifact_id']}", slots)
        elif row.startswith("lora-"):
            launched.adapter_id = discover_adapters(launched.raw(), [adapter])[adapter]
            record.update(adapter_id=launched.adapter_id, scale=1.0)
        return launched

    return launch


# The gate


def _refused(fn: Any, code: str) -> str:
    try:
        fn()
    except ArtifactError as error:
        if error.code != code:
            raise AssertionError(f"expected {code}, got {error.code}: {error.detail}") from None
        return code
    raise AssertionError(f"{code} was not refused")


def tensor_controls(root: Path) -> list[str]:
    """Each forbidden adapter shape is refused with its code before any conversion."""
    refusals = []
    good = adapter_tensors()
    name = next(iter(good))
    cases = {
        "modules_to_save": ({"modules_to_save": ["lm_head"]}, None, "unsupported:tensor"),
        "embedding": ({}, {**good, "base_model.model.model.embed_tokens.lora_A.weight": ([32, 8], b"\0" * 1024)},
                      "unsupported:tensor"),
        "missing_target": ({}, {k: v for k, v in good.items() if "down_proj" not in k}, "unsupported:tensor"),
        "non_finite": ({}, {**good, name: (good[name][0], struct.pack("<f", float("nan")) + good[name][1][4:])},
                       "unsupported:tensor"),
        "rank": ({"r": 8}, None, "adapter_identity_mismatch"),
        "dora": ({"use_dora": True}, None, "unsupported:tensor"),
        "shape": ({}, {**good, name: ([16, good[name][0][1]], good[name][1][: 16 * good[name][0][1] * 4])},
                  "unsupported:tensor"),
    }
    for label, (options, tensors, code) in cases.items():
        directory = write_adapter(root / f"bad-{label}", options=options, tensors=tensors)
        refusals.append(f"{label}:{_refused(lambda d=directory: inspect_adapter(d, CONFIG, rank=32, alpha=32), code)}")
    return refusals


def client_controls() -> dict[str, Any]:
    """Default payload bytes, per-request selection with a probed non-zero id, and the vLLM request contract."""
    from toolsmith.backends import LlamaCppClient

    from ..serving import AdapterClient, VllmCompletionClient, discover_adapters, vllm_argv, vllm_environment

    legacy = LlamaCppClient._completion_payload("p", max_tokens=4, temperature=0.0, grammar=None, seed=1, stream=False)
    if legacy != {"prompt": "p", "n_predict": 4, "temperature": 0.0, "stream": False, "seed": 1}:
        raise AssertionError("the default raw payload changed")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/lora-adapters":
            return httpx.Response(200, json=[{"id": 0, "path": "/a/other.gguf", "scale": 0.0},
                                             {"id": 3, "path": "/a/adapter.f16.gguf", "scale": 0.0}])
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"content": "ok", "stop": True})

    with LlamaCppClient("http://127.0.0.1:9", FAKE_SECRET, transport=httpx.MockTransport(handler)) as raw:
        ids = discover_adapters(raw, ["/a/adapter.f16.gguf"])
        raw.complete("base", max_tokens=4, temperature=0.0)
        AdapterClient(raw, adapter_id=ids["/a/adapter.f16.gguf"]).complete("adapter", max_tokens=4, temperature=0.0,
                                                                         id_slot=1)
    if "lora" in seen[0] or seen[1]["lora"] != [{"id": 3, "scale": 1.0}] or seen[1]["id_slot"] != 1:
        raise AssertionError("LoRA selection is not explicit and per-request")
    vllm = []

    def vhandler(request: httpx.Request) -> httpx.Response:
        vllm.append(json.loads(request.content))
        return httpx.Response(200, json={"model": "whetstone-x-vllm-peft", "choices": [{"text": "ok", "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 2, "completion_tokens": 1}})

    with VllmCompletionClient("http://127.0.0.1:9", FAKE_SECRET, "whetstone-x-vllm-peft",
                              transport=httpx.MockTransport(vhandler)) as client:
        client.complete("p", max_tokens=4, temperature=0.0, seed=1)
        for options in ({"id_slot": 0}, {"cache_prompt": True}, {"grammar": "root ::= x"}):
            try:
                client.complete("p", max_tokens=4, temperature=0.0, **options)
            except ValueError:
                continue
            raise AssertionError(f"vLLM accepted {options}")
    if set(vllm[0]) != {"model", "prompt", "max_tokens", "temperature", "stream", "seed"} or len(vllm) != 1:
        raise AssertionError("the vLLM payload carries more than alias, prompt and sampling")
    argv = vllm_argv("/v/bin/vllm", model_dir="/hf", alias="whetstone-x-vllm-peft", module="/peft", chat_template="/t",
                     max_model_len=16384, max_num_seqs=2, dtype="float16", max_cpu_loras=1,
                     gpu_memory_utilization=0.88, port=8000)
    env = vllm_environment(api_key=FAKE_SECRET, home="/tmp", base={"PATH": "/bin", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"})
    if (FAKE_SECRET in argv or "VLLM_ALLOW_RUNTIME_LORA_UPDATING" in env or argv[argv.index("--max-lora-rank") + 1] != "128"
            or argv[argv.index("--max-loras") + 1] != "1"):
        raise AssertionError("vLLM startup is not startup-only LoRA with rank 128")
    return {"default_payload": "unchanged", "probed_adapter_id": 3, "base_lora_field": False,
            "vllm_fields": sorted(vllm[0]), "vllm_refused": ["id_slot", "cache_prompt", "grammar"]}


def broker_control() -> dict[str, Any]:
    from plumbline.eval.broker import BrokerRecorder, ScriptedChatService

    from .vllm_broker import VllmAdmission, VllmBroker

    with TemporaryDirectory() as tmp:
        service = ScriptedChatService(lambda request: {"content": "ok"})
        admission = VllmAdmission("fixture-vllm", 2)
        broker = VllmBroker(lambda episode: service, admission, recorder=BrokerRecorder(Path(tmp) / "broker.jsonl"),
                            profiles={"whetstone-x-vllm-peft": {"model": "whetstone-x-vllm-peft", "local": True}})
        request = {"request_id": "r1", "episode_id": "e1", "call_name": "agent", "purpose": "agent",
                   "model_profile": "whetstone-x-vllm-peft", "messages": [{"role": "user", "content": "hi"}],
                   "tools": [], "sampling": {"temperature": 0.0, "seed": 1, "max_tokens": 8}, "schema": None}
        broker.handle(request)
        replayed = VllmBroker(lambda episode: service, admission, profiles=broker.profiles,
                              recorder=BrokerRecorder(Path(tmp) / "broker.jsonl", allow_live=False))
        replayed.handle(dict(request, request_id="r2"))
        record = BrokerRecorder(Path(tmp) / "broker.jsonl").records()[0]
    if [call["id_slot"] for call in service.calls] != [None] or record["slot_id"] is not None or record["request_seq"] != 1:
        raise AssertionError("the vLLM broker forwarded a slot or did not serve the recorded reply")
    return {"live_calls": len(service.calls), "recorded_served": 1, "slot_ids": [None], "server_id": record["server_id"]}


def run_export_gate() -> dict[str, Any]:
    """The CPU gate (module docstring)."""
    from ..eval.drivers import converter_argv
    from ..export import Exporter
    from .artifact_smoke import PhaseContext, freeze_serving, replay_smoke, run_artifact_phase, smoke_variants

    argv = converter_argv("lora", script="/l/convert_lora_to_gguf.py", base="/hf", peft="/peft", out="/o/a.gguf")
    if argv != ["/l/convert_lora_to_gguf.py", "--base", "/hf", "--outtype", "f16", "--outfile", "/o/a.gguf", "/peft"]:
        raise AssertionError("the LoRA converter argv changed")
    if converter_argv("hf_dry_run", script="/l/c.py", merged="/m", out="/o/m.gguf")[-3:] != ["--outfile", "/o/m.gguf",
                                                                                              "--dry-run"]:
        raise AssertionError("the HF converter dry run changed")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        local, records = root / "local", root / "drive"
        refusals = tensor_controls(root / "tensors")
        model_dir, pin = base_model(root / "hf")
        adapter = write_adapter(root / "adapter")
        run = training_run(local, adapter)
        source = training_source(run)
        tools, gguf_pins = toolchain(root, model_dir, pin)
        converters = FakeConverters(model_dir)
        exporter = Exporter(run, local=local, records=records, gpu="cpu", tools=tools, source_pin=pin,
                            gguf_pins=gguf_pins, runner=converters)
        first = exporter.run(ROWS)
        if first["status"] != "exported":
            raise AssertionError(f"fixture export blocked: {first}")
        steps = [step for step, _ in converters.calls]
        if steps.count("merge") != 1 or steps.index("lora_dry_run") > steps.index("lora") or \
                steps.index("hf_dry_run") > steps.index("hf"):
            raise AssertionError(f"conversion order {steps}")
        names = {row: export_name("smoke-qlora", row, "cpu") for row in ("peft", *ROWS)}
        peft = verify_artifact(local / names["peft"])
        if peft["files"]["adapter_model.safetensors"][1] != source["files"]["adapter_model.safetensors"][1]:
            raise AssertionError("the PEFT artifact was rewritten")
        ids = {row: verify_artifact(local / names[row])["artifact_id"] for row in ROWS}
        if len(set(ids.values())) != len(ROWS) or any(not (records / names[row] / MANIFEST).is_file() for row in ROWS):
            raise AssertionError("artifact identities or Drive mirrors are missing")
        # Torn local output, a stale partial, and a restore from the durable mirror.
        torn = local / names["merged-q4km"] / "model.Q4_K_M.gguf"
        torn.write_bytes(torn.read_bytes()[:-1])
        _refused(lambda: verify_artifact(local / names["merged-q4km"]), "artifact_hash_mismatch")
        shutil.rmtree(local / names["merged-q4km"])
        (local / f".{names['vllm-peft']}.partial").mkdir()
        calls = len(converters.calls)
        again = Exporter(run, local=local, records=records, gpu="cpu", tools=tools, source_pin=pin, gguf_pins=gguf_pins,
                         runner=converters).run(ROWS)
        if again["status"] != "exported" or len(converters.calls) != calls:
            raise AssertionError("resume reconverted a verified artifact")
        restored = verify_artifact(local / names["merged-q4km"])["sha256"] == first["rows"]["merged-q4km"]["sha256"]
        # A changed base pin and a converter that is not the pinned script are refused.
        bad = dict(pin, template={"sha256": "0" * 64})
        blocked = Exporter(run, local=root / "other", records=root / "other-drive", gpu="cpu", tools=tools,
                           source_pin=bad, gguf_pins=gguf_pins, runner=converters).run(ROWS)
        if blocked["failure"]["code"] != "template_mismatch":
            raise AssertionError("a changed template was accepted")
        # Serving phases on scripted endpoints, one artifact refused at fit.
        variants = smoke_variants(4)
        endpoints: dict[str, Any] = {}
        ctx = PhaseContext(local, records, "cpu", "wide", "pinned", fake_launcher(local, variants, endpoints,
                           did_not_fit={"merged-q8_0"}), renderer=_echo(), evidence_class="cpu_control", cpus=2,
                           secrets=(FAKE_SECRET,), tasks=4, tune_tasks=2)
        probe = run_artifact_phase("probe", ctx)
        smoke = run_artifact_phase("smoke", ctx)
        tune = run_artifact_phase("autotune", ctx)
        report = run_artifact_phase("report", ctx)
        rows = report["artifacts"]
        q8 = rows["smoke-qlora/merged-q8_0"]["smoke"]
        if q8["loaded"] or q8["counts"] is not None or q8["status"] != "did_not_fit":
            raise AssertionError("a load failure was scored")
        loaded = {key: row["smoke"]["counts"] for key, row in rows.items() if row["smoke"]["loaded"]}
        if len(loaded) != 3 or any(counts["task_success"] != 4 or counts["replay_ok"] != 4 for counts in loaded.values()):
            raise AssertionError(f"scripted smoke rows {loaded}")
        if report["m1_dual_server"] != {"smoke-qlora": True}:
            raise AssertionError("the smoke adapter did not load on both server families")
        vllm_requests = [r for e in endpoints.values() if e.engine == "vllm" for r in e.requests]
        if not vllm_requests or any("id_slot" in r for r in vllm_requests):
            raise AssertionError("a vLLM request carried a slot")
        smoke_root = local / f"ws5-smoke-smoke-qlora-lora-q4km-cpu-wide"
        replay_smoke(smoke_root, variants)
        before = len([r for e in endpoints.values() for r in e.requests])
        rerun = run_artifact_phase("smoke", ctx)
        if rerun["declaration"] != smoke["declaration"] or len([r for e in endpoints.values() for r in e.requests]) != before:
            raise AssertionError("a resumed smoke made a live model call")
        if report["status"] != "recorded" or any(row["replay"] != "ok" for row in rows.values()):
            raise AssertionError("a retained smoke did not replay")
        lines = (smoke_root / "rows.jsonl").read_text().splitlines()
        first = json.loads(lines[0])
        (smoke_root / "rows.jsonl").write_text("\n".join([json.dumps(dict(first, task_success=False))] + lines[1:]) + "\n")
        tampered = run_artifact_phase("report", ctx)
        if tampered["status"] != "replay_failed":
            raise AssertionError("an edited smoke row was accepted by the report")
        try:
            freeze_serving([{"status": "completed", "correct_replay_clean": 0, "seconds": 1}])
        except ArtifactError as error:
            empty_freeze = error.code
        return {"passed": True, "evidence": "cpu_control", "live_results": "not_run", "refusals": refusals,
                "rows": sorted(ids), "artifact_ids_distinct": True, "resume_reconverted": False,
                "drive_restored": restored, "template_refused": True, "clients": client_controls(),
                "broker": broker_control(), "probe": probe["status"], "smoke": smoke["status"],
                "rerun_smoke_live_calls": 0, "autotune": {k: v["status"] for k, v in tune["artifacts"].items()},
                "load_failure": q8["status"], "m1_dual_server": report["m1_dual_server"],
                "empty_freeze": empty_freeze, "tampered_report": tampered["status"], "mixed_adapter_batches": False}


def _echo() -> Any:
    from plumbline.eval.runner import EchoRenderer

    return EchoRenderer()


__all__ = ["run_export_gate", "write_adapter", "adapter_tensors", "base_model", "training_run", "FakeConverters",
           "fake_gguf", "toolchain", "fake_launcher", "ScriptedEndpoint"]
