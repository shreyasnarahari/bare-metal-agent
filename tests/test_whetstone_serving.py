"""Serving: explicit aliases, startup LoRA declarations, real adapter-id discovery with zero global scale, per-request
selection without global POSTs, the vLLM raw-client contract (no id_slot/cache_prompt/grammar), startup-only modules,
rank 128, runtime-update refusal, bounded vLLM admission, and artifact-specific fit."""

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from toolsmith.api import APIError, ChatCompletionRequest, ToolsmithService
from toolsmith.backends import CompletionTruncatedError, LlamaCppClient, LlamaCppResponseError
from toolsmith.repair import RepairPolicy
from whetstone.artifacts import ArtifactError
from whetstone.eval.vllm_broker import VllmAdmission, VllmBroker
from whetstone.serving import (BASE_ALIAS, AdapterClient, ArtifactLauncher, VllmCompletionClient, alias_profile,
                               artifact_capacity, check_lora_help, discover_adapters, lora_server_args,
                               probe_llama_artifact, probe_vllm, verify_vllm_environment, vllm_argv,
                               vllm_concurrency, vllm_environment)

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "artifacts" / "cases.json").read_text())
ALIAS = "whetstone-main-qlora-r32-vllm-peft"


def llama(handler):
    return LlamaCppClient("http://127.0.0.1:9", "test-key", transport=httpx.MockTransport(handler))


def vllm(handler, model=ALIAS):
    return VllmCompletionClient("http://127.0.0.1:9", "test-key", model, transport=httpx.MockTransport(handler))


def test_aliases_are_explicit_profiles_and_toolsmith_keeps_its_exact_model_check():
    profile = alias_profile("whetstone-main-qlora-r32-lora-q4km")
    assert profile.model == profile.name == "whetstone-main-qlora-r32-lora-q4km" and not profile.thinking_by_default
    with pytest.raises(ArtifactError):
        alias_profile("Qwen/Qwen3-4B-Instruct-2507")
    from plumbline.eval.runner import EchoRenderer

    service = ToolsmithService(llama(lambda r: httpx.Response(500)), EchoRenderer(), profile=profile, use_grammars=False)
    with pytest.raises(APIError) as caught:
        service.chat(ChatCompletionRequest(model="whetstone-main-qlora-r32", messages=[{"role": "user", "content": "x"}]))
    assert caught.value.code == "invalid_model"


def test_startup_declarations_put_every_adapter_at_scale_zero():
    assert lora_server_args(["/a.gguf", "/b.gguf"]) == ["--lora", "/a.gguf", "--lora", "/b.gguf",
                                                        "--lora-init-without-apply"]
    with pytest.raises(ArtifactError):
        lora_server_args([])
    check_lora_help("  --lora FNAME  path to LoRA adapter\n  --lora-init-without-apply  load without applying\n")
    with pytest.raises(ArtifactError, match="unsupported:llama_lora"):
        check_lora_help("  --lora FNAME  path to LoRA adapter\n")


def lora_endpoint(adapters, seen, *, mutate=False):
    state = {"adapters": [dict(a) for a in adapters]}

    def handler(request):
        if request.url.path == "/lora-adapters":
            assert request.method == "GET", "a global scale must never be posted"
            return httpx.Response(200, json=state["adapters"])
        body = json.loads(request.content)
        seen.append(body)
        if mutate:
            state["adapters"][0]["scale"] = 1.0
        return httpx.Response(200, json={"content": "ready" if "lora" not in body else "adapted", "stop": True,
                                         "truncated": True})
    return handler


def test_discovery_uses_the_servers_real_ids_and_requires_zero_global_scale():
    with llama(lora_endpoint(CASES["lora_adapters"], [])) as client:
        assert discover_adapters(client, ["/fixture/adapter.f16.gguf"]) == {"/fixture/adapter.f16.gguf": 3}
        with pytest.raises(ArtifactError, match="unsupported:llama_lora"):
            discover_adapters(client, ["/fixture/missing.gguf"])
    with llama(lora_endpoint(CASES["lora_adapters_applied"], [])) as client:
        with pytest.raises(ArtifactError, match="unsupported:llama_lora") as caught:
            discover_adapters(client, ["/fixture/adapter.f16.gguf"])
    assert "lora-init-without-apply" in caught.value.detail


def test_the_adapter_client_selects_per_request_and_forwards_everything_else():
    seen = []
    with llama(lora_endpoint(CASES["lora_adapters"], seen)) as raw:
        client = AdapterClient(raw, adapter_id=3)
        with pytest.raises(CompletionTruncatedError):
            client.complete("p", max_tokens=4, temperature=0.0, id_slot=1, seed=2)
        base = AdapterClient(raw, adapter_id=None)
        with pytest.raises(CompletionTruncatedError):
            base.complete("p", max_tokens=4, temperature=0.0)
        with pytest.raises(ValueError):
            client.complete("p", lora=[{"id": 0, "scale": 1.0}])
        assert client.selection() == {"adapter_id": 3, "scale": 1.0} and base.selection()["scale"] is None
        assert client.cache_prompt is None
    assert seen[0]["lora"] == [{"id": 3, "scale": 1.0}] and seen[0]["id_slot"] == 1 and seen[0]["seed"] == 2
    assert "lora" not in seen[1]
    for bad in (True, -1, 1.5):
        with pytest.raises(ValueError):
            AdapterClient(raw, adapter_id=bad)


def test_the_probe_checks_base_and_selected_generation_and_unchanged_global_scales():
    seen = []
    with llama(lora_endpoint(CASES["lora_adapters"], seen)) as client:
        record = probe_llama_artifact(client, adapter_id=3)
    assert record["global_scales"] == [0.0, 0.0] and record["outputs_differ"] and record["global_post"] is False
    assert "lora" not in seen[0] and seen[1]["lora"] == [{"id": 3, "scale": 1.0}]
    with llama(lora_endpoint(CASES["lora_adapters"], [], mutate=True)) as client:
        with pytest.raises(ArtifactError, match="unsupported:llama_lora"):
            probe_llama_artifact(client, adapter_id=3)


def test_the_vllm_client_sends_alias_prompt_and_sampling_only():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=CASES["vllm_completion"])

    with vllm(handler) as client:
        response = client.complete("p", max_tokens=16, temperature=0.0, seed=3)
        for options in ({"id_slot": 0}, {"cache_prompt": False}, {"grammar": "root ::= x"}, {"max_tokens": 0},
                        {"temperature": -1}):
            with pytest.raises(ValueError):
                client.complete("p", **{"max_tokens": 4, **options})
    assert seen == [{"model": ALIAS, "prompt": "p", "max_tokens": 16, "temperature": 0.0, "seed": 3, "stream": False}]
    assert response["content"] == "ready" and response["truncated"] is False and response["stop"] is True
    assert response["timings"] == {"prompt_n": 12, "predicted_n": 1} and response["tokens_evaluated"] == 12


def test_vllm_truncation_model_mismatch_and_errors_map_to_the_backend_errors():
    truncated = dict(CASES["vllm_completion"], choices=[{"text": "par", "finish_reason": "length"}])
    with vllm(lambda r: httpx.Response(200, json=truncated)) as client:
        with pytest.raises(CompletionTruncatedError) as caught:
            client.complete("p", max_tokens=1)
    assert caught.value.response["content"] == "par" and caught.value.response["stop_type"] == "limit"
    with vllm(lambda r: httpx.Response(200, json=CASES["vllm_completion"]), model="whetstone-other") as client:
        with pytest.raises(LlamaCppResponseError):
            client.complete("p")
    with vllm(lambda r: httpx.Response(503, text="loading")) as client:
        with pytest.raises(LlamaCppResponseError) as error:
            client.health()
    assert error.value.status_code == 503
    with vllm(lambda r: httpx.Response(200)) as client:
        assert client.health() == {"status": "ok"}


def test_the_vllm_stream_matches_the_llama_cpp_event_contract():
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in CASES["vllm_stream"]) + "data: [DONE]\n\n"
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=body.encode())

    with vllm(handler) as client:
        events = list(client.stream_complete("p", max_tokens=8, temperature=0.0))
    assert [e["content"] for e in events] == ["rea", "dy", ""] and events[-1]["stop"] is True
    assert events[-1]["timings"] == {"prompt_n": 12, "predicted_n": 2}
    assert seen[0]["stream"] is True and seen[0]["stream_options"] == {"include_usage": True}
    assert "id_slot" not in seen[0] and "cache_prompt" not in seen[0]


def test_toolsmith_parses_native_output_through_the_vllm_client_and_grammar_is_refused():
    from plumbline.eval.runner import EchoRenderer

    text = '<tool_call>\n{"name": "get_order", "arguments": {"order_id": "ord_1"}}\n</tool_call>'
    reply = dict(CASES["vllm_completion"], choices=[{"text": text, "finish_reason": "stop"}])
    tools = [{"type": "function", "function": {"name": "get_order", "parameters": {
        "type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"],
        "additionalProperties": False}}}]
    request = ChatCompletionRequest(model=ALIAS, messages=[{"role": "user", "content": "find ord_1"}], tools=tools,
                                    max_tokens=64, temperature=0.0, chat_template_kwargs={"enable_thinking": False})
    with vllm(lambda r: httpx.Response(200, json=reply)) as client:
        service = ToolsmithService(client, EchoRenderer(), profile=alias_profile(ALIAS), use_grammars=False,
                                   repair_policy=RepairPolicy(max_repairs=0))
        message = service.chat(request)["choices"][0]["message"]
        assert message["tool_calls"][0]["function"]["name"] == "get_order"
        grammar = ToolsmithService(client, EchoRenderer(), profile=alias_profile(ALIAS), use_grammars=True)
        with pytest.raises(ValueError, match="unsupported:vllm_grammar"):
            grammar.chat(request)


def test_vllm_startup_is_startup_only_lora_with_rank_128_and_the_key_in_the_environment():
    argv = vllm_argv("/venv/bin/vllm", model_dir="/hf", alias=ALIAS, module="/peft", chat_template="/peft/t.jinja",
                     max_model_len=16384, max_num_seqs=2, dtype="float16", max_cpu_loras=1,
                     gpu_memory_utilization=0.9, port=8000)
    assert argv[:3] == ["/venv/bin/vllm", "serve", "/hf"] and "--enable-lora" in argv
    assert argv[argv.index("--lora-modules") + 1] == f"{ALIAS}=/peft"
    for flag, value in (("--max-loras", "1"), ("--max-lora-rank", "128"), ("--served-model-name", BASE_ALIAS),
                        ("--chat-template", "/peft/t.jinja"), ("--max-model-len", "16384"), ("--max-num-seqs", "2")):
        assert argv[argv.index(flag) + 1] == value
    assert "--api-key" not in argv and "test-key" not in argv
    env = vllm_environment(api_key="test-key", home="/h", base={"PATH": "/bin", "HF_TOKEN": "hf-secret",
                                                                "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True"})
    assert env["VLLM_API_KEY"] == "test-key" and env["HF_HUB_OFFLINE"] == "1"
    assert "VLLM_ALLOW_RUNTIME_LORA_UPDATING" not in env and "HF_TOKEN" not in env
    with pytest.raises(ArtifactError):
        vllm_argv("/v", model_dir="/hf", alias=ALIAS, module="/p", chat_template="/t", max_model_len=1, max_num_seqs=1,
                  dtype="float32", max_cpu_loras=1, gpu_memory_utilization=0.9, port=1)


def vllm_server(models=None, load_status=404):
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json=models or CASES["vllm_models"])
        if request.url.path == "/v1/load_lora_adapter":
            return httpx.Response(load_status, json={})
        return httpx.Response(200, json=CASES["vllm_completion"])
    return handler


def test_the_vllm_probe_requires_declared_models_and_an_absent_runtime_update_endpoint():
    with vllm(vllm_server()) as client:
        record = probe_vllm(client, alias=ALIAS, module="/fixture/peft")
    assert record["runtime_update"] == "absent" and record["models"] == sorted([ALIAS, BASE_ALIAS])
    with vllm(vllm_server(load_status=200)) as client:
        with pytest.raises(ArtifactError, match="unsupported:vllm_lora"):
            probe_vllm(client, alias=ALIAS, module="/fixture/peft")
    extra = {"data": CASES["vllm_models"]["data"] + [{"id": "whetstone-other"}]}
    with vllm(vllm_server(models=extra)) as client:
        with pytest.raises(ArtifactError, match="unsupported:vllm_lora"):
            probe_vllm(client, alias=ALIAS, module="/fixture/peft")
    with vllm(vllm_server()) as client:
        with pytest.raises(ArtifactError, match="unsupported:vllm_lora"):
            probe_vllm(client, alias=ALIAS, module="/elsewhere")


def test_vllm_concurrency_comes_from_its_own_startup_log():
    assert vllm_concurrency(CASES["vllm_log"], 16384) == 3.42
    assert vllm_concurrency(CASES["vllm_log"], 32768) is None


def test_the_vllm_environment_must_match_the_pins():
    from whetstone.artifacts import VLLM_PIN

    files = {name: VLLM_PIN[name] for name in VLLM_PIN if name.endswith(".py")}

    def runner(argv, **kwargs):
        assert argv[1:4] == ["-s", "-P", "-c"] and "HF_TOKEN" not in kwargs["env"]
        return SimpleNamespace(returncode=0, stdout=json.dumps({"version": "0.34.0", "python": "3.12.3", "files": files}))

    assert verify_vllm_environment("/v/python", runner=runner)["version"] == "0.34.0"

    def changed(argv, **kwargs):
        return SimpleNamespace(returncode=0, stdout=json.dumps({"version": "0.34.0", "python": "3.12",
                                                                "files": dict(files, **{next(iter(files)): "0" * 64})}))

    with pytest.raises(ArtifactError, match="unsupported:vllm_lora"):
        verify_vllm_environment("/v/python", runner=changed)


def test_the_vllm_broker_never_forwards_a_slot_and_bounds_admission(tmp_path):
    from plumbline.eval.broker import BrokerError, BrokerRecorder

    active, peak, lock = [0], [0], threading.Lock()

    class Service:
        def chat(self, request, *, id_slot=None, **options):
            assert id_slot is None
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            time.sleep(0.02)
            with lock:
                active[0] -= 1
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}], "usage": {}}

    admission = VllmAdmission("server-1", 2)
    profiles = {ALIAS: {"model": ALIAS, "local": True}}
    broker = VllmBroker(lambda episode: Service(), admission, profiles=profiles,
                        recorder=BrokerRecorder(tmp_path / "broker.jsonl"))
    requests = [{"request_id": f"r{i}", "episode_id": f"e{i}", "call_name": "agent", "purpose": "agent",
                 "model_profile": ALIAS, "messages": [{"role": "user", "content": f"q{i}"}], "tools": [],
                 "sampling": {"max_tokens": 8}, "schema": None} for i in range(6)]
    threads = [threading.Thread(target=broker.handle, args=(r,)) for r in requests]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert peak[0] <= 2 and admission.stats()["requests"] == 6 and admission.stats()["peak_concurrency"] <= 2
    records = BrokerRecorder(tmp_path / "broker.jsonl").records()
    assert {r["slot_id"] for r in records} == {None} and sorted(r["request_seq"] for r in records) == list(range(1, 7))
    assert all(r["engine"] == "vllm" and r["server_id"] == "server-1" for r in records)
    replay = broker.with_recorder(BrokerRecorder(tmp_path / "broker.jsonl", allow_live=False))
    assert replay.handle(requests[0])["plumbline"]["source"] == "recorded"
    with pytest.raises(BrokerError, match="unrecorded"):
        replay.handle(dict(requests[0], messages=[{"role": "user", "content": "new"}]))
    with pytest.raises(TypeError):
        VllmBroker(lambda e: Service(), object(), profiles=profiles)
    with pytest.raises(ValueError):
        VllmAdmission("s", 0)


@pytest.mark.parametrize(("envelope", "status", "slots"), [("t4", "fits", 2), ("l4", "fits", 4),
                                                           ("no_vram", "did_not_fit", 0)])
def test_each_artifact_is_fitted_from_its_own_bytes(envelope, status, slots):
    from whetstone.eval.contract_gate import fake_envelope
    from whetstone.profiles import load_lock

    lock = load_lock()
    help_text = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "contract" / "envelopes.json").read_text())["help"]
    manifest = {"artifact_id": "wa-fixture", "serving": {"alias": "whetstone-x-lora-q4km", "engine": "llama.cpp"}}
    pin = lock.gguf_pin("base4b")
    result = artifact_capacity(fake_envelope(ROOT, envelope), lock, manifest, shape="wide", help_text=help_text,
                               weights_bytes=pin["bytes"] + 130_000_000)
    record = result["record"]
    assert (record["status"], record["total_slots"]) == (status, slots)
    assert record["total_context"] == record["per_slot_context"] * record["total_slots"]
    assert record["per_slot_context"] == 16384 and record["weights_bytes"] > pin["bytes"]


def test_the_launcher_serves_only_the_verified_artifact_and_reports_fit_failures(tmp_path):
    from whetstone.eval.export_gate import FakeConverters, base_model, toolchain, training_run, write_adapter
    from whetstone.export import Exporter
    from whetstone.artifacts import export_name, verify_artifact

    local = tmp_path / "local"
    model_dir, pin = base_model(tmp_path / "hf")
    run = training_run(local, write_adapter(tmp_path / "adapter"), gpu="t4")
    tools, gguf = toolchain(tmp_path, model_dir, pin)
    Exporter(run, local=local, records=tmp_path / "drive", gpu="t4", tools=tools, source_pin=pin, gguf_pins=gguf,
             runner=FakeConverters(model_dir)).run(("vllm-peft",))
    manifest = verify_artifact(local / export_name("smoke-qlora", "vllm-peft", "t4"))
    starts = []

    def start_vllm(**kwargs):
        starts.append(kwargs["max_num_seqs"])
        from toolsmith.backends import LlamaCppServerError

        raise LlamaCppServerError("CUDA out of memory")

    launcher = ArtifactLauncher(lock=SimpleNamespace(source=lambda key: pin), local=local, shape="wide",
                                affinity="pinned", api_key="k", vllm_python=Path("/v/python"), model_dir=model_dir,
                                start_vllm=start_vllm)
    with pytest.raises(ArtifactError, match="did_not_fit"):
        launcher(manifest)
    assert starts == [1]
    (local / export_name("smoke-qlora", "vllm-peft", "t4") / "chat_template.jinja").write_text("edited")
    with pytest.raises(ArtifactError, match="artifact_hash_mismatch"):
        launcher(manifest)
    assert "api_key" not in repr(launcher)


@pytest.mark.skipif(not os.environ.get("WHETSTONE_VLLM_PYTHON"), reason="WHETSTONE_VLLM_PYTHON (isolated vLLM) unset")
def test_the_provided_vllm_environment_matches_the_pins():
    assert verify_vllm_environment(os.environ["WHETSTONE_VLLM_PYTHON"])["version"] == "0.34.0"


def test_the_launcher_fits_starts_discovers_and_probes_a_gguf_lora_on_a_real_process(tmp_path):
    from test_llama_cpp_server import unused_port, write_fake_server
    from whetstone.artifacts import export_name, verify_artifact
    from whetstone.eval.contract_gate import fake_envelope
    from whetstone.eval.export_gate import FakeConverters, base_model, toolchain, training_run, write_adapter
    from whetstone.export import Exporter
    from whetstone.profiles import load_lock

    local = tmp_path / "local"
    model_dir, pin = base_model(tmp_path / "hf")
    run = training_run(local, write_adapter(tmp_path / "adapter"), gpu="t4")
    tools, gguf = toolchain(tmp_path, model_dir, pin)
    Exporter(run, local=local, records=tmp_path / "drive", gpu="t4", tools=tools, source_pin=pin, gguf_pins=gguf,
             runner=FakeConverters(model_dir)).run(("lora-q4km",))
    manifest = verify_artifact(local / export_name("smoke-qlora", "lora-q4km", "t4"))
    executable = tmp_path / "fake-llama-server"
    write_fake_server(executable)
    help_text = json.loads((ROOT / "tests" / "fixtures" / "whetstone" / "contract" / "envelopes.json").read_text())["help"]
    help_text += "\n  --lora FNAME  path to LoRA adapter\n  --lora-init-without-apply  load LoRA without applying\n"
    launcher = ArtifactLauncher(lock=load_lock(), local=local, shape="wide", affinity="pinned", api_key="test-key",
                                log_dir=tmp_path / "logs", port=unused_port(), server_bin=executable,
                                help_text=help_text, envelope=fake_envelope(ROOT, "t4"),
                                query_gpu=lambda: {"memory_total_mib": 15360, "memory_used_mib": 4096},
                                base_ggufs=tools.base_ggufs)
    launched = launcher(manifest)
    try:
        serving = launched.serving()
        probe = launched.probe()
        reply = launched.client().complete("Blue", seed=7)
    finally:
        launched.stop()
    adapter = str(local / export_name("smoke-qlora", "lora-q4km", "t4") / "adapter.f16.gguf")
    assert launched.adapter_path == adapter and serving["adapter_id"] == 0 and serving["scale"] == 1.0
    assert serving["total_context"] == serving["per_slot_context"] * serving["total_slots"] == 16384 * 2
    assert serving["model_file"] == tools.base_ggufs["Q4_K_M"].name and serving["mixed_adapter_batches"] is False
    assert probe["global_scales"] == [0.0] and probe["selected"]["generated"] and probe["global_post"] is False
    assert reply["lora"] == [{"id": 0, "scale": 1.0}] and launched.fit_record()["estimate"]["status"] == "fits"
    again = launcher(manifest, serving=serving)
    try:
        assert again.serving() == serving and again.fit_record()["frozen"] is True
    finally:
        again.stop()
    launcher.base_ggufs = {"Q4_K_M": tools.base_ggufs["Q8_0"]}
    launcher.verified.clear()
    with pytest.raises(ArtifactError, match="artifact_hash_mismatch"):
        launcher(manifest)
