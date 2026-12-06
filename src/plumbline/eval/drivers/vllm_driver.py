"""Isolated vLLM serving/probe runtime for the determinism experiment (Qwen3-8B-AWQ; never the llama.cpp profile).

Usage (pinned isolated vLLM interpreter only; the parent stops llama-server first)::

    python -s -P vllm_driver.py probe REQUEST.json RESPONSE.json
    python -s -P vllm_driver.py run REQUEST.json RESPONSE.json

The parent sets ``VLLM_BATCH_INVARIANT`` (``0``/``1``) for the whole process
(vLLM reads it at engine initialization) and ``VLLM_ENABLE_V1_MULTIPROCESSING=0``
so the engine runs in this process and the pinned module's activation flag
(``vllm.model_executor.determinism.batch_invariant._batch_invariant_MODE``) is
readable here. The engine is built once per process with the requested AWQ
model directory, ``max_model_len`` = the required per-slot context (never
reduced), ``max_num_seqs`` = the cell's concurrency, and the declared GPU memory
fraction.

``probe`` reports: whether startup succeeded (with its error), the activation
flag, compute capability, free/total VRAM, whether the model loaded, whether two
seeded temperature-0 generations of the same prompt agree, and whether the same
prompts produce identical token ids served one at a time and inside one batch.
It never decides support itself; ``plumbline.eval.determinism.support_status``
does, from this record. ``run`` serves each cell's requests in batches of the
cell's concurrency (one ``generate`` call per batch, per-request seeds) and
records token-id hashes, text, finish reasons, parse validity, success, and
batch wall time. Any failure is recorded, never retried silently.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from typing import Any

DRIVER_VERSION = 1


def _sha(token_ids: list) -> str:
    return hashlib.sha256(json.dumps(list(token_ids)).encode()).hexdigest()


def _activation() -> Any:
    try:
        import vllm.model_executor.determinism.batch_invariant as module

        return bool(getattr(module, "_batch_invariant_MODE", False))
    except Exception as exc:  # noqa: BLE001 - recorded: an absent module is not support
        return f"unavailable:{type(exc).__name__}"


def _hardware() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda": False}
        free, total = torch.cuda.mem_get_info()
        major, minor = torch.cuda.get_device_capability()
        return {"cuda": True, "device": torch.cuda.get_device_name(), "compute_capability": f"{major}.{minor}",
                "vram_free_mib": free // (1024 * 1024), "vram_total_mib": total // (1024 * 1024)}
    except Exception as exc:  # noqa: BLE001
        return {"cuda": f"unavailable:{type(exc).__name__}"}


def _engine(request: dict) -> Any:
    from vllm import LLM

    return LLM(model=request["model_dir"], quantization="awq", dtype="float16",
               max_model_len=int(request["per_slot_context"]), max_num_seqs=int(request["concurrency"]),
               gpu_memory_utilization=float(request.get("memory_fraction", 0.90)), seed=int(request.get("engine_seed", 0)),
               tokenizer=request.get("tokenizer_dir") or request["model_dir"], trust_remote_code=False)


def _render(llm: Any, messages: list) -> str:
    tokenizer = llm.get_tokenizer()
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate(llm: Any, prompts: list, params: list) -> list:
    outputs = llm.generate(prompts, params, use_tqdm=False)
    rows = []
    for output in outputs:
        best = output.outputs[0]
        rows.append({"token_ids": list(best.token_ids), "text": best.text, "finish_reason": best.finish_reason})
    return rows


def _judge(prompt: dict, text: str) -> tuple:
    parse_valid = None
    if prompt.get("expect_json"):
        try:
            json.loads(text.strip())
            parse_valid = True
        except ValueError:
            parse_valid = False
    expected = prompt.get("expected_substring")
    success = (expected.lower() in text.lower()) if isinstance(expected, str) else None
    return parse_valid, success


def probe(request: dict) -> dict:
    from vllm import SamplingParams

    out = {"driver_version": DRIVER_VERSION, "batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT"),
           "multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING"), "hardware": _hardware(),
           "per_slot_context": request["per_slot_context"], "concurrency": request["concurrency"]}
    started = time.perf_counter()
    try:
        llm = _engine(request)
    except Exception as exc:  # noqa: BLE001 - a failed startup is evidence (unsupported or did_not_fit)
        out.update(startup_ok=False, error=f"{type(exc).__name__}: {str(exc)[:400]}",
                   oom="out of memory" in str(exc).lower() or "OutOfMemory" in type(exc).__name__)
        return out
    out.update(startup_ok=True, startup_s=round(time.perf_counter() - started, 3), model_loaded=True,
               batch_invariant_active=_activation(), compute_capability=out["hardware"].get("compute_capability"))
    prompts = [_render(llm, prompt["messages"]) for prompt in request["prompts"]]
    greedy = SamplingParams(temperature=0.0, seed=int(request.get("seed", 1234)), max_tokens=int(request.get("max_tokens", 64)))
    try:
        first = _generate(llm, prompts[:1], [greedy])[0]
        second = _generate(llm, prompts[:1], [greedy])[0]
        out["seeded_generation_ok"] = first["token_ids"] == second["token_ids"]
        singles = [_generate(llm, [prompt], [greedy])[0] for prompt in prompts]
        batched = _generate(llm, prompts, [greedy] * len(prompts))
        out["cross_batch_identical"] = [row["token_ids"] for row in singles] == [row["token_ids"] for row in batched]
        out["cross_batch"] = [{"single": _sha(a["token_ids"]), "batched": _sha(b["token_ids"])} for a, b in zip(singles, batched)]
    except Exception as exc:  # noqa: BLE001
        out.update(seeded_generation_ok=None, cross_batch_identical=None, error=f"{type(exc).__name__}: {str(exc)[:400]}")
    out["hardware_after"] = _hardware()
    return out


def run(request: dict) -> dict:
    from vllm import SamplingParams

    started = time.perf_counter()
    try:
        llm = _engine(request)
    except Exception as exc:  # noqa: BLE001
        return {"driver_version": DRIVER_VERSION, "startup_ok": False, "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                "records": []}
    active = _activation()
    prompts = {prompt["prompt_id"]: prompt for prompt in request["prompts"]}
    rendered = {prompt_id: _render(llm, prompt["messages"]) for prompt_id, prompt in prompts.items()}
    records = []
    for cell in request["cells"]:
        size = int(cell["concurrency"])
        requests = cell["requests"]
        for start in range(0, len(requests), size):
            batch = requests[start:start + size]
            params = [SamplingParams(temperature=float(cell["temperature"]), seed=int(item["seed"]),
                                     max_tokens=int(request.get("max_tokens", 128))) for item in batch]
            began = time.perf_counter()
            try:
                outputs = _generate(llm, [rendered[item["prompt_id"]] for item in batch], params)
                error = None
            except Exception as exc:  # noqa: BLE001 - recorded per request
                outputs, error = [None] * len(batch), f"{type(exc).__name__}: {str(exc)[:200]}"
            wall = round(time.perf_counter() - began, 4)
            for item, output in zip(batch, outputs):
                base = {"cell_id": cell["cell_id"], "batch_invariant": cell["batch_invariant"],
                        "temperature": cell["temperature"], "concurrency": size, "prompt_id": item["prompt_id"],
                        "seed": item["seed"], "repeat": item["repeat"], "batch_index": start // size, "batch_wall_s": wall}
                if output is None:
                    records.append({**base, "status": "error", "error": error})
                    continue
                parse_valid, success = _judge(prompts[item["prompt_id"]], output["text"])
                records.append({**base, "status": "ok", "output_sha256": _sha(output["token_ids"]),
                                "token_ids": output["token_ids"], "text": output["text"][:4000],
                                "finish_reason": output["finish_reason"], "parse_valid": parse_valid, "success": success})
    return {"driver_version": DRIVER_VERSION, "startup_ok": True, "batch_invariant_active": active,
            "batch_invariant_env": os.environ.get("VLLM_BATCH_INVARIANT"), "hardware": _hardware(),
            "records": records, "wall_s": round(time.perf_counter() - started, 3)}


def main(argv: list) -> int:
    if len(argv) != 4 or argv[1] not in ("probe", "run"):
        print("usage: vllm_driver.py probe|run REQUEST RESPONSE", file=sys.stderr)
        return 2
    with open(argv[2], encoding="utf-8") as handle:
        request = json.load(handle)
    result = probe(request) if argv[1] == "probe" else run(request)
    with open(argv[3], "w", encoding="utf-8") as handle:
        json.dump(result, handle, sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
