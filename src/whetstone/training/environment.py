"""No resolver or downloads in training. Provision from a reviewed hash-locked wheelhouse."""

import importlib.metadata as metadata
import os
import shutil
import subprocess
import platform
import sys
from pathlib import Path

from toolsmith.evaluation.models import canonical_hash
from .capacity import environment
from .config import digest, require

SOURCES = {"trl/trainer/sft_trainer.py": "b85b8f7ea6a077a7a28c310cc6f83e85bbd69e841b5bcdf5071fa1bdb098df62",
           "trl/trainer/sft_config.py": "3bf48107b21044e96b505c92ebd529b3d16eb1c03e9950cb0f92c62471e6faf0",
           "peft/tuners/lora/config.py": "f24a940da3c04139e3995107f3d5a5e8c956bbcc66e52a154864ddbaf00607a5",
           "peft/peft_model.py": "240b95031ebff2e9c212e0c352c75f05cd97dd4c8dc42d41477e596d4b5927c8"}


def clean_env():
    env = {k: os.environ[k] for k in ("PATH", "HOME", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES") if k in os.environ}
    return dict(env, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
                PYTHONPATH=str(Path(__file__).resolve().parents[2]), OMP_NUM_THREADS="1")


def provision(directory, wheelhouse):
    lock = wheelhouse / "requirements.lock"
    python = directory / digest(lock) / "bin/python"
    receipt = python.parent.parent / "install.json"
    if not receipt.exists():
        executable = shutil.which("python3.12")
        require(executable, "unsupported:environment")
        for argv in ([executable, "-m", "venv", str(python.parent.parent)],
                     [str(python), "-m", "pip", "--isolated", "install", "--no-index", "--only-binary=:all:",
                      "--report", str(receipt), "--find-links", str(wheelhouse), "--require-hashes", "-r", str(lock)]):
            subprocess.run(argv, env=clean_env(), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return python


def probe():
    import torch
    import bitsandbytes as bnb
    from .capacity import probe as arithmetic

    packages = {d.name.lower().replace("_", "-"): d.version for d in metadata.distributions()}
    flash = environment(packages, f"{sys.version_info.major}.{sys.version_info.minor}")
    for path, expected in SOURCES.items():
        require(digest(metadata.distribution(path.split("/")[0]).locate_file(path)) == expected, "unsupported:environment")
    require(torch.cuda.is_available(), "did_not_fit")
    probes = {}
    for method in ("lora", "qlora"):
        probes[method] = {}
        for label, dtype in (("bf16", torch.bfloat16), ("fp16", torch.float16)):
            try:
                ok = (label != "bf16" or torch.cuda.is_bf16_supported(including_emulation=False)) and arithmetic(
                    torch, bnb, dtype, method == "qlora")
            except (RuntimeError, ValueError, NotImplementedError):
                ok = False
            probes[method][label] = ok
    machine = dict(python=platform.python_version(), cpus=os.cpu_count(),
                   ram=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"),
                   vram=torch.cuda.get_device_properties(0).total_memory)
    driver = Path("/proc/driver/nvidia/version")
    machine["nvidia_driver"] = digest(driver) if driver.exists() else None
    records = {d.name: canonical_hash(d.read_text("RECORD") or "") for d in metadata.distributions()}
    receipt = Path(sys.prefix) / "install.json"
    return dict(machine=machine, records_sha256=canonical_hash(records),
                install_sha256=digest(receipt) if receipt.exists() else None, packages=packages, cuda=torch.version.cuda, capability=list(torch.cuda.get_device_capability()),
                device=torch.cuda.get_device_name(), flash=flash, probes=probes,
                driver=canonical_hash({p.name: digest(p) for p in Path(__file__).parent.glob("*.py")}))
