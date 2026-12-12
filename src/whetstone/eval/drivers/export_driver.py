"""Isolated Whetstone conversion driver (standard library at module level; see ``whetstone.eval.drivers``).

Usage, under a separate pinned interpreter only::

    python -s -P export_driver.py REQUEST.json

``lora_dry_run``/``lora``/``hf_dry_run``/``hf`` re-hash the pinned llama.cpp converter, set ``sys.argv`` to the exact
recorded argv and run it as ``__main__``; any non-zero exit is ``conversion_failed``. ``merge`` loads the exact
full-precision source in bf16 on the CPU, refuses any quantized or non-bf16 weight
(``merge_into_quantized_refused``), applies the PEFT adapter, calls ``merge_and_unload`` there and only there,
refuses a non-finite merged weight, saves safetensors and copies the exact tokenizer files. The result is written to
``request["result"]``; stderr carries the traceback for the parent's bounded, scrubbed log.
"""

from __future__ import annotations

import hashlib
import json
import os
import runpy
import shutil
import sys
import traceback
from pathlib import Path

DRIVER_VERSION = 1


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def convert(request):
    script = request["script"]
    if sha256(script) != request["script_sha256"]:
        return {"status": "unsupported:converter", "detail": "converter script hash differs from the pin"}
    argv = [str(item) for item in request["argv"]]
    if argv[0] != str(script):
        return {"status": "unsupported:converter", "detail": "argv[0] is not the pinned script"}
    sys.argv = argv
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as exc:
        if exc.code not in (None, 0):
            return {"status": "conversion_failed", "detail": f"exit {exc.code}"[:200]}
    return {"status": "completed"}


def merge(request):
    base, adapter, out = Path(request["base"]), Path(request["peft"]), Path(request["out"])
    config = json.loads((base / "config.json").read_text(encoding="utf-8"))
    if config.get("quantization_config"):
        return {"status": "merge_into_quantized_refused", "detail": "the source declares a quantization_config"}
    import peft
    import torch
    import transformers
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.bfloat16, device_map={"": "cpu"},
                                                 local_files_only=True, low_cpu_mem_usage=True)
    quantized = (getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)
                 or getattr(model, "hf_quantizer", None) is not None)
    if quantized or any(parameter.dtype != torch.bfloat16 for parameter in model.parameters()):
        return {"status": "merge_into_quantized_refused", "detail": "a quantized or non-bf16 base weight"}
    wrapped = PeftModel.from_pretrained(model, str(adapter), is_trainable=False)
    adapted = sum(1 for _, module in wrapped.named_modules() if "default" in getattr(module, "lora_A", {}))
    if adapted != request["expected_modules"]:
        return {"status": "unsupported:tensor", "detail": f"{adapted} adapted modules, expected {request['expected_modules']}"}
    merged = wrapped.merge_and_unload()
    if any("lora_" in name for name, _ in merged.named_modules()):
        return {"status": "conversion_failed", "detail": "LoRA modules remain after merge_and_unload"}
    with torch.no_grad():
        if not all(bool(torch.isfinite(parameter).all()) for parameter in merged.parameters()):
            return {"status": "unsupported:tensor", "detail": "a merged weight is non-finite"}
    merged.save_pretrained(str(out), safe_serialization=True, max_shard_size="5GB")
    for name in request["copy"]:
        shutil.copyfile(base / name, out / name)
    return {"status": "completed", "adapted_modules": adapted, "dtype": "bf16", "device": "cpu",
            "packages": {"torch": torch.__version__, "peft": peft.__version__, "transformers": transformers.__version__}}


def main(path):
    request = json.loads(Path(path).read_text(encoding="utf-8"))
    if request.get("version") != DRIVER_VERSION:
        raise ValueError("driver request version")
    result = merge(request) if request["step"] == "merge" else convert(request)
    write(request["result"], dict(result, step=request["step"], driver_version=DRIVER_VERSION))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    request_path = Path(sys.argv[1])
    try:
        code = main(request_path)
    except BaseException as error:  # noqa: BLE001 - classified for the parent, never a silent success
        traceback.print_exc()
        status = "did_not_fit" if isinstance(error, MemoryError) or "out of memory" in str(error).lower() else "infrastructure"
        try:
            target = json.loads(request_path.read_text(encoding="utf-8"))["result"]
            write(target, {"status": status, "type": type(error).__name__, "driver_version": DRIVER_VERSION})
        except Exception:  # noqa: BLE001 - the parent treats a missing result as infrastructure
            pass
        code = 2
    sys.exit(code)
