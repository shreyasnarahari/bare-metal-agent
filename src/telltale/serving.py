"""Separate model identities and bounded, unscored vLLM starts."""

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .locks import ROOT, load_lock, verify_lock
from .processes import digest
from .profiles import profile_identity

MIB = 2**20
GUARD_WEIGHTS = 1503300328
EAGLE_WEIGHTS = 2044116968


@dataclass(frozen=True)
class ServingProfile:
    key: str
    weights: int
    kv_bytes_per_token: int
    positions: int
    overhead: int

    @classmethod
    def verify(cls, key, directory, overhead):
        lock = load_lock()
        verify_lock(lock)
        info = profile_identity(key, lock)
        directory = Path(directory)
        config = directory / "config.json"
        weights = sorted(directory.glob("*.safetensors"))
        if key == "qwen3-8b-awq":
            pins = json.loads((ROOT / "evaluation/locks/plumbline.json").read_text())["vllm"]["model"]["files"]
            if any(digest(directory / k) != v for k, v in pins.items()) or set(p.name for p in weights) != {
                k for k in pins if k.endswith(".safetensors")
            }:
                raise ValueError("unsupported:identity_mismatch")
        elif (
            key not in lock.document["models"]
            or digest(config) != info["config_sha256"]
            or sorted(digest(p) for p in weights) != sorted(info["weights_sha256"])
        ):
            raise ValueError("unsupported:identity_mismatch")
        model = json.loads(config.read_text())
        kv = 4 * model["num_hidden_layers"] * model["num_key_value_heads"] * model["head_dim"]
        return cls(key, sum(p.stat().st_size for p in weights), kv, model["max_position_embeddings"], overhead)

    def required(self, context, slots):
        if (
            context > self.positions
            or min(context, slots, self.weights, self.kv_bytes_per_token) <= 0
            or self.overhead < 0
        ):
            raise ValueError("did_not_fit")
        return self.weights + self.overhead + self.kv_bytes_per_token * context * slots


@dataclass(frozen=True)
class VllmFit:
    agent: ServingProfile
    context: int
    slots: int
    guard: ServingProfile | None = None
    guard_context: int = 4096
    eagle: bool = False

    def candidates(self, envelope):
        total = envelope.vram_total_mib * MIB
        free = envelope.vram_free_mib * MIB
        guard = self.guard.required(self.guard_context, 1) if self.guard else 0
        extra = EAGLE_WEIGHTS if self.eagle else 0
        if (
            self.context > self.agent.positions
            or total <= 0
            or self.agent.weights + extra + (self.guard.weights if self.guard else 0) > envelope.ram_free_mib * MIB
            or envelope.disk_free_mib < 1024
        ):
            return
        for slots in range(self.slots, 0, -1):
            required = self.agent.required(self.context, slots) + extra
            fractions = {"agent": math.ceil(required / total * 100) / 100}
            if guard:
                fractions["guard"] = math.ceil(guard / total * 100) / 100
            for margin in (0, 0.03):
                current = {**fractions, "agent": round(fractions["agent"] + margin, 2)}
                if sum(current.values()) * total > free or sum(current.values()) >= 1:
                    continue
                for order in [("agent", "guard"), ("guard", "agent")] if guard else [("agent",)]:
                    yield dict(
                        slots=slots,
                        per_slot_context=self.context,
                        total_context=slots * self.context,
                        order=order,
                        fractions=current,
                        agent_bytes=required,
                        guard_bytes=guard,
                    )

    def probe(self, envelope, launch, warmup, free_bytes):
        from whetstone.eval.vllm_broker import VllmAdmission

        attempts = []
        for candidate in self.candidates(envelope):
            active = {}
            attempt = {**candidate, "logs": {}, "warm": {}, "status": "did_not_fit"}
            attempts.append(attempt)
            try:
                for engine in candidate["order"]:
                    server = launch(engine, candidate, len(attempts))
                    active[engine] = server
                    attempt["logs"][engine] = str(server.log_path)
                    admission = VllmAdmission(engine, candidate["slots"] if engine == "agent" else 1)
                    with admission.leased("probe"):
                        attempt["warm"][engine] = warmup(engine, server)
                    log = Path(server.log_path).read_text(errors="replace")
                    if re.search(r"w8a16|unsupported kernel|no kernel image|does not support.*fp8", log, re.I):
                        attempt["status"] = "unsupported:kernel"
                        break
                    attempt[engine + "_free_bytes"] = free_bytes()
                else:
                    if all(s.is_running for s in active.values()) and all(
                        type(attempt[e + "_free_bytes"]) is int and attempt[e + "_free_bytes"] >= 0 for e in active
                    ):
                        attempt["status"] = "fit"
                        return dict(status="fit", profile=asdict(self), attempts=attempts, selected=candidate)
            except (RuntimeError, TimeoutError, OSError) as exc:
                attempt["error"] = type(exc).__name__
                logs = " ".join(
                    Path(p).read_text(errors="replace")[-8192:]
                    for p in attempt["logs"].values()
                    if Path(p).exists()
                )
                if not re.search(r"out of memory|oom|kv cache|free memory", str(exc) + logs, re.I):
                    attempt["status"] = "unsupported:startup"
            finally:
                for server in reversed(active.values()):
                    server.stop()
            if attempt["status"].startswith("unsupported"):
                return dict(status=attempt["status"], attempts=attempts)
        return dict(status="did_not_fit", attempts=attempts)


def guard_profile(directory):
    pins = load_lock().document["observability"]["guard_reservation"]["files"]
    directory = Path(directory)
    if (
        any(digest(directory / name) != sha for name, sha in pins.items())
        or (directory / "model.safetensors").stat().st_size != GUARD_WEIGHTS
    ):
        raise ValueError("unsupported:guard_identity")
    return ServingProfile("qwen3guard-gen-0.6b", GUARD_WEIGHTS, 4 * 28 * 8 * 128, 32768, 1024 * MIB)


def verified_adapter(directory):
    from whetstone.artifacts import ADAPTER_FILES, verify_artifact

    manifest = verify_artifact(directory)
    base = manifest["semantic"]["base"]
    training = json.loads((ROOT / "evaluation/locks/whetstone.json").read_text())["models"]["student_hf"]
    if (
        manifest["evidence_class"] not in ("live", "live_unscored")
        or manifest["semantic"]["row"] != "vllm-peft"
        or manifest["status"] != "exported"
        or not set((*ADAPTER_FILES, "chat_template.jinja")) <= manifest["files"].keys()
        or base["repo"] != training["repo"]
        or base["revision"] != training["revision"]
    ):
        raise ValueError("unsupported:adapter_identity")
    return manifest


def probe_profile(
    key,
    model_dir,
    python,
    api_key,
    log_dir,
    envelope,
    shape,
    otlp_port,
    free_bytes,
    *,
    guard_dir=None,
    adapter_dir=None,
    targets=None,
    backends=None,
):
    import httpx

    from toolsmith.backends import CompletionTruncatedError
    from toolsmith.provision import free_port
    from waypoint.runtime import REQUIRED_CONTEXT
    from whetstone.serving import (
        VllmCompletionClient,
        VllmServer,
        verify_vllm_environment,
        vllm_concurrency,
    )

    from .jaeger import Jaeger
    from .prometheus import parse
    from .recording import OtlpJsonExporter
    from .telemetry import OtelTelemetry

    verify_vllm_environment(python)
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    agent = ServingProfile.verify(key, model_dir, overhead=1536 * MIB)
    adapter = None
    if adapter_dir:
        if key != "qwen3-4b-instruct-2507-fp8":
            raise ValueError("unsupported:adapter_identity")
        adapter = verified_adapter(adapter_dir)
        agent = ServingProfile(
            "qwen3-4b-fp8-whetstone-lora",
            agent.weights + adapter["files"]["adapter_model.safetensors"][0],
            agent.kv_bytes_per_token,
            agent.positions,
            agent.overhead,
        )
    guard = guard_profile(guard_dir) if guard_dir else None
    slots = 4 if "L4" in envelope.gpu_name.upper() else 2
    fit = VllmFit(agent, REQUIRED_CONTEXT[shape], slots if shape == "wide" else slots // 2, guard=guard)

    def launch(engine, candidate, index):
        is_guard = engine == "guard"
        alias = guard.key if is_guard else adapter["serving"]["alias"] if adapter else key
        module = adapter_dir if not is_guard else None
        return VllmServer(
            python,
            guard_dir if is_guard else model_dir,
            api_key,
            Path(log_dir) / f"{agent.key}-{engine}-{index}.log",
            alias=alias,
            module=module,
            chat_template=Path(module) / "chat_template.jinja" if module else None,
            max_model_len=fit.guard_context if is_guard else fit.context,
            max_num_seqs=1 if is_guard else candidate["slots"],
            dtype="float16",
            gpu_memory_utilization=candidate["fractions"][engine],
            port=targets[engine] if targets else free_port(preferred=8001 if is_guard else 8000),
            otlp_port=otlp_port,
        )

    def warmup(engine, server):
        server.start()
        alias = guard.key if engine == "guard" else adapter["serving"]["alias"] if adapter else key
        telemetry = OtelTelemetry(keep_spans=True)
        with VllmCompletionClient(server.base_url, api_key, alias, timeout=60) as client:
            server.wait_until_healthy(client, timeout=1800, poll_interval=3)
            if alias not in [m["id"] for m in client.models()]:
                raise RuntimeError("model mismatch")
            with telemetry.span("chat", kind="client") as span:
                try:
                    client.complete(
                        "Say OK.", max_tokens=8, temperature=0, seed=0, headers=telemetry.inject(span.context)
                    )
                except CompletionTruncatedError:
                    pass
                # An explicit synthetic error keeps the propagation probe under tail sampling.
                span.error("probe")
        linked = None
        if backends:
            exporter = OtlpJsonExporter(backends.url("http"))
            try:
                exporter.export(telemetry.spans)
                rows = Jaeger(backends.url("query")).wait(telemetry.spans)
                linked = any(r["parent_span_id"] == span.context.span_id for r in rows.values())
            finally:
                exporter.close()
        concurrency = vllm_concurrency(server.log_path.read_text(errors="replace"), server.context_size)
        if concurrency is None:
            raise RuntimeError("unverified concurrency")
        if concurrency < server.parallel:
            raise RuntimeError("KV cache")
        response = httpx.get(server.base_url + "/metrics", trust_env=False)
        response.raise_for_status()
        return {
            "concurrency": concurrency,
            "metrics": list(parse(response.text)),
            "w3c_linked": linked,
            "trace_id": span.context.trace_id,
            "alias": alias,
            "adapter_sha256": adapter["sha256"] if adapter and engine == "agent" else None,
        }

    return fit.probe(envelope, launch, warmup, free_bytes)
