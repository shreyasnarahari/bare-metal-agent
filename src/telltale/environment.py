"""Provision isolated, wheel-only environments. No changes to the kernel environment."""

import json
import os
import subprocess
from pathlib import Path

from .locks import ROOT, load_lock, verify_lock
from .processes import digest

PROBE = """import importlib.metadata as m, json, sys, sysconfig
print(json.dumps([list(sys.version_info[:2]),sysconfig.get_path('purelib'),
 {d.name.lower().replace('_','-'):d.version for d in m.distributions()}]))"""


def environment(name, directory, python=None):
    lock = load_lock()
    verify_lock(lock)
    obs = lock.document["observability"]
    for path, sha in obs["configs"].items():
        if digest(ROOT / path) != sha:
            raise ValueError(f"unsupported:identity_mismatch/{path}")
    packages = obs["environments"][name]
    env = {"PATH": os.environ["PATH"], "HOME": str(Path.home()), "PYTHONNOUSERSITE": "1"}
    directory = Path(directory).resolve() / name
    if not python:
        python = directory / "bin/python"
        if not python.exists():
            subprocess.run(["uv", "venv", "--python", obs["python"], str(directory)], env=env, check=True)
            requirements = directory / "requirements.txt"
            requirements.write_text("".join(f"{k} --hash=sha256:{v}\n" for k, v in packages.items()))
            subprocess.run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--python",
                    str(python),
                    "--require-hashes",
                    "--only-binary",
                    ":all:",
                    "--no-deps",
                    "-r",
                    str(requirements),
                ],
                check=True,
                env=env,
            )
    version, site, installed = json.loads(subprocess.check_output([str(python), "-I", "-c", PROBE], env=env))
    if version != [3, 12] or installed != dict(k.split("==") for k in packages):
        raise ValueError("unsupported:environment_mismatch")
    if name == "vllm":
        for file, sha in lock.document["vllm_tracing"]["files_sha256"].items():
            if digest(Path(site) / file) != sha:
                raise ValueError("unsupported:environment_mismatch")
    return Path(python), Path(site)
