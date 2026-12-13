from types import SimpleNamespace

from telltale.eval.contract_gate import fake_envelope
from telltale.locks import ROOT
from telltale.serving import GUARD_WEIGHTS, MIB, ServingProfile, VllmFit
from whetstone.serving import vllm_argv


def test_non_lora_and_loopback():
    args = vllm_argv(
        "vllm",
        model_dir="model",
        alias="agent",
        module=None,
        chat_template=None,
        max_model_len=16384,
        max_num_seqs=2,
        dtype="float16",
        max_cpu_loras=1,
        gpu_memory_utilization=0.65,
        port=8000,
        otlp_port=4317,
    )
    assert "--enable-lora" not in args and "agent" in args and "127.0.0.1:4317" in args


def test_two_engine_probe(tmp_path):
    agent = ServingProfile("agent", 6000 * MIB, 147456, 40960, 500 * MIB)
    guard = ServingProfile("guard", GUARD_WEIGHTS, 114688, 32768, 500 * MIB)
    fit = VllmFit(agent, 16384, 2, guard)
    assert not list(fit.candidates(fake_envelope(ROOT, "no_vram")))
    assert all(c["total_context"] == c["slots"] * 16384 for c in fit.candidates(fake_envelope(ROOT, "t4")))
    stopped = []

    def launch(engine, candidate, index):
        log = tmp_path / f"{engine}-{index}"
        log.write_text("warm")
        return SimpleNamespace(
            is_running=True, log_path=log, stop=lambda: stopped.append(engine), slots=candidate["slots"]
        )

    def warm(engine, server):
        if engine == "guard" and server.slots == 2:
            raise RuntimeError("CUDA out of memory")
        return True

    result = fit.probe(fake_envelope(ROOT, "l4"), launch, warm, lambda: 123)
    assert result["status"] == "fit" and result["selected"]["slots"] == 1
    assert result["attempts"][-1]["guard_free_bytes"] == 123
    assert stopped[-2:] == ["guard", "agent"]

    def fallback(engine, server):
        server.log_path.write_text("fallback W8A16")

    assert fit.probe(fake_envelope(ROOT, "l4"), launch, fallback, lambda: 1)["status"] == "unsupported:kernel"


def test_missing_models_and_adapter_do_not_claim_live_results(tmp_path, monkeypatch):
    from telltale.eval.live import Session

    monkeypatch.setenv("TELLTALE_MODEL_ROOT", str(tmp_path))
    monkeypatch.delenv("TELLTALE_WHETSTONE_ARTIFACT", raising=False)
    session = Session(tmp_path, 8093)
    results = session.capabilities(fake_envelope(ROOT, "l4"), "tall", "unused")
    assert all(v["status"].startswith("not_run:") for v in results.values())


def test_probe_profile_starts_both_engines_at_the_declared_context(tmp_path, monkeypatch):
    import httpx

    from telltale import serving
    from whetstone import serving as whetstone

    starts = []
    stops = []

    class Server:
        def __init__(self, python, model, key, log_path, **kwargs):
            self.log_path = log_path
            self.context_size = kwargs["max_model_len"]
            self.parallel = kwargs["max_num_seqs"]
            self.base_url = f"http://127.0.0.1:{kwargs['port']}"
            self.alias = kwargs["alias"]

        def start(self):
            self.is_running = True
            starts.append((self.alias, self.context_size))
            self.log_path.write_text("warm")

        def stop(self):
            self.is_running = False
            stops.append(self.alias)

        def wait_until_healthy(self, *args, **kwargs):
            pass

    class Client:
        def __init__(self, url, key, alias, **kwargs):
            self.alias = alias

        def models(self):
            return [{"id": self.alias}]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def complete(self, prompt, headers, **kwargs):
            assert set(headers) == {"traceparent"}

    monkeypatch.setattr(whetstone, "VllmServer", Server)
    monkeypatch.setattr(whetstone, "VllmCompletionClient", Client)
    monkeypatch.setattr(whetstone, "verify_vllm_environment", lambda python: None)
    monkeypatch.setattr(whetstone, "vllm_concurrency", lambda log, ctx: 4)
    monkeypatch.setattr(
        serving.ServingProfile,
        "verify",
        lambda key, directory, overhead: ServingProfile(key, 5000 * MIB, 147456, 40960, overhead),
    )
    monkeypatch.setattr(
        serving, "guard_profile", lambda path: ServingProfile("guard", GUARD_WEIGHTS, 114688, 32768, 1024 * MIB)
    )
    monkeypatch.setattr(
        httpx,
        "get",
        lambda *a, **k: SimpleNamespace(raise_for_status=lambda: None, text="vllm:num_requests_waiting 0"),
    )
    result = serving.probe_profile(
        "agent",
        tmp_path,
        "python",
        "unused",
        tmp_path,
        fake_envelope(ROOT, "l4"),
        "tall",
        4317,
        lambda: 50,
        guard_dir=tmp_path,
        targets={"agent": 8000, "guard": 8001},
    )
    assert result["status"] == "fit"
    assert starts == [("agent", 32768), ("guard", 4096)]
    assert stops == ["guard", "agent"]
