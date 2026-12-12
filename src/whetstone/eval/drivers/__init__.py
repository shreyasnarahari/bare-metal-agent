"""Isolated Whetstone conversion drivers: a fixed argv, a secret-free environment and pinned converter scripts.

``export_driver.py`` imports only the standard library at module level and runs by path under a separate
interpreter (``python -s -P export_driver.py REQUEST.json``): the llama.cpp converter environment for
``convert_lora_to_gguf.py``/``convert_hf_to_gguf.py`` and the isolated part 4 training environment for the
full-precision PEFT merge. It never imports ``whetstone`` and never receives a token, API key or remote model name.

``converter_argv`` is the exact command each converter sees (``sys.argv``), recorded in the artifact manifest; the
driver re-hashes the script against the pinned SHA-256 before running it. ``quantize_argv`` is the pinned
``llama-quantize`` command. ``driver_environment`` is offline, CPU-only (``CUDA_VISIBLE_DEVICES`` empty) and
thread-capped, and refuses any secret-like name.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

EXPORT_DRIVER_VERSION = 1
DRIVER_FLAGS = ("-s", "-P")
STEPS = ("lora_dry_run", "lora", "merge", "hf_dry_run", "hf")
SECRET_NAMES = ("HF_TOKEN", "LOCAL_KEY", "HUGGING_FACE_HUB_TOKEN", "VLLM_API_KEY")


def driver_path() -> Path:
    return Path(__file__).resolve().with_name("export_driver.py")


def driver_argv(python: str | Path, request: str | Path) -> list[str]:
    return [str(python), *DRIVER_FLAGS, str(driver_path()), str(request)]


def converter_argv(step: str, *, script: str | Path, base: str | Path | None = None, peft: str | Path | None = None,
                   merged: str | Path | None = None, out: str | Path) -> list[str]:
    """The exact converter argv (module docstring). Dry runs write nothing."""
    if step in ("lora_dry_run", "lora"):
        argv = [str(script), "--base", str(base), "--outtype", "f16", "--outfile", str(out)]
        return argv + (["--dry-run"] if step == "lora_dry_run" else []) + [str(peft)]
    if step in ("hf_dry_run", "hf"):
        argv = [str(script), str(merged), "--outtype", "bf16", "--outfile", str(out)]
        return argv + (["--dry-run"] if step == "hf_dry_run" else [])
    raise ValueError(f"step is one of {STEPS[:2] + STEPS[3:]}")


def quantize_argv(binary: str | Path, source: str | Path, out: str | Path, quantization: str) -> list[str]:
    if quantization not in ("Q4_K_M", "Q8_0"):
        raise ValueError("quantization is Q4_K_M or Q8_0")
    return [str(binary), str(source), str(out), quantization]


def driver_environment(*, home: str | Path, threads: int, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    threads = str(max(1, int(threads)))
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(home), "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
           "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "HF_HUB_OFFLINE": "1",
           "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1", "CUDA_VISIBLE_DEVICES": "",
           "TOKENIZERS_PARALLELISM": "false", "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
           "OPENBLAS_NUM_THREADS": threads, "NO_PROXY": "*", "no_proxy": "*"}
    for name, value in (extra or {}).items():
        if name in SECRET_NAMES or name.upper().endswith(("_TOKEN", "_API_KEY", "_SECRET", "_KEY")):
            raise ValueError(f"{name} looks like a secret; conversion drivers never receive one")
        env[name] = str(value)
    return env


__all__ = ["DRIVER_FLAGS", "EXPORT_DRIVER_VERSION", "STEPS", "converter_argv", "driver_argv", "driver_environment",
           "driver_path", "quantize_argv"]
