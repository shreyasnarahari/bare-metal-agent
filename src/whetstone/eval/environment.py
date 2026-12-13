"""Verify the environment and upstream files before an isolated driver can run."""
import os
import subprocess
import tempfile
from pathlib import Path

from plumbline.runner import write_json_durably
from toolsmith.evaluation.models import canonical_hash
from ..profiles import load_lock
from ..training.config import digest, read, require
from ..training.environment import clean_env

ENV = {"bfcl": "WHETSTONE_BFCL_PYTHON", "tau2": "WHETSTONE_TAU2_PYTHON",
       "lm_eval": "WHETSTONE_VLLM_PYTHON", "when2call": "WHETSTONE_VLLM_PYTHON"}


def roots(env):
    cache = Path(env["WHETSTONE_EVAL_CACHE"]) if env.get("WHETSTONE_EVAL_CACHE") else None
    return {name: cache / name if cache else None for name in ENV}


def probe(env=None):
    env = os.environ if env is None else env
    pins = load_lock().document["evaluation"]
    for name, expected in pins["drivers"].items():
        require(digest(Path(__file__).parent / "drivers" / name) == expected, "driver_mismatch")
    results = {}
    for name, directory in roots(env).items():
        python = env.get(ENV[name])
        if not python or directory is None or not directory.is_dir():
            results[name] = dict(status="unsupported:environment")
            continue
        files = pins[name]["files"]
        bad = [f for f, sha in files.items() if not (directory/f).is_file() or digest(directory/f) != sha]
        if bad:
            results[name] = dict(status="unsupported:identity_mismatch", files=bad)
            continue
        expected = {"bfcl":{"bfcl-eval":"2026.3.23"}, "tau2":{"tau2":"2.0.0"}}.get(
            name, {"lm-eval":"0.4.13","vllm":"0.34.0"})
        code = "from importlib.metadata import version; import sys; print(' '.join(version(n) for n in sys.argv[1:]))"
        try:
            versions = subprocess.check_output([python,"-s","-P","-c",code,*expected], env=clean_env(),
                                                stderr=subprocess.DEVNULL, timeout=60, text=True).split()
        except (OSError, subprocess.SubprocessError):
            versions = []
        supported = versions == list(expected.values())
        if supported and name in ("bfcl","tau2"):
            from plumbline.eval.live import probe_public_environment
            from plumbline.eval.datasets import load_lock as public_lock
            with tempfile.TemporaryDirectory() as tmp:
                supported = probe_public_environment("bfcl" if name=="bfcl" else "tau2_bench", python, public_lock(),
                                                     work_dir=tmp)["supported"]
        results[name] = dict(status="ready" if supported else "unsupported:environment",
                             files=canonical_hash(files), packages=expected, python=digest(python) if Path(python).is_file() else None)
    return results


def invoke(name, op, **data):
    with tempfile.TemporaryDirectory() as tmp:
        request, output = Path(tmp)/"request.json", Path(tmp)/"output.json"
        write_json_durably(request, dict(op=op, root=str(roots(os.environ)[name]), **data))
        subprocess.run([os.environ[ENV[name]], "-s", "-P", "-m", "whetstone.eval.drivers.public",
                        str(request), str(output)], env=dict(clean_env(), HF_DATASETS_OFFLINE="1"),
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return read(output)
