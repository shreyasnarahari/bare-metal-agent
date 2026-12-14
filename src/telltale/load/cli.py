"""Offline subprocess boundary. Only hashes of diagnostics leave the private work directory."""

import os
import signal
import subprocess
import tempfile
from pathlib import Path

from ..environment import environment
from ..locks import load_lock
from ..processes import digest
from .spec import number


def invoke(name, python, args, *, timeout, settings=None, key=None):
    if name not in ("guidellm", "vllm_bench", "vllm_auto_tune") or not python:
        raise ValueError("unsupported:driver")
    number(timeout, positive=True)
    package = "guidellm" if name == "guidellm" else "vllm"
    script = Path(__file__).parents[1] / "eval" / "drivers" / (name + ".py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        binary, site = environment(package, root, python)
        pins = load_lock().document["benchmarks"]["files"]
        if (
            package == "vllm"
            and digest(site / "vllm/benchmarks/serve.py") != pins["vllm/benchmarks/serve.py"]
        ):
            raise ValueError("unsupported:identity_mismatch")
        env = dict(
            PATH=str(binary.parent) + ":/usr/bin:/bin",
            HOME=tmp,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            VLLM_NO_USAGE_STATS="1",
            DO_NOT_TRACK="1",
            TOKENIZERS_PARALLELISM="false",
        )
        if key and name == "guidellm":
            (root / "api.key").write_text(key)
            args = list(args)
            args[args.index("--backend") + 1] += ",api_key_file=api.key"
        elif key:
            env["OPENAI_API_KEY"] = key
        if name == "vllm_auto_tune":
            if digest(args[0]) != pins["benchmarks/auto_tune/auto_tune.sh"]:
                raise ValueError("unsupported:identity_mismatch")
            env.update(settings)
        log = root / "log"
        with log.open("wb") as out:
            proc = subprocess.Popen(
                [str(binary), "-I", str(script), *args],
                cwd=root,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = proc.wait(timeout=timeout)
            except BaseException as exc:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                if not isinstance(exc, subprocess.TimeoutExpired):
                    raise
                raise TimeoutError("infrastructure:" + digest(log)) from None
        if code:
            raise RuntimeError("infrastructure:" + digest(log))
        outputs = list(
            root.glob(
                {
                    "guidellm": "benchmarks.json",
                    "vllm_bench": "result.json",
                    "vllm_auto_tune": "auto-benchmark/*/result.txt",
                }[name]
            )
        )
        if len(outputs) != 1 or outputs[0].stat().st_size > 64 * 1024**2:
            raise ValueError("upstream_output_invalid")
        return outputs[0].read_text()
