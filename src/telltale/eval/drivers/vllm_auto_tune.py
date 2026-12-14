"""Upstream uses pkill and hostname. Require private PID, mount, network and UTS namespaces."""

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    base = Path.cwd()
    (base / "vllm").mkdir()
    os.environ.update(BASE=str(base), SYSTEM="GPU", TP="1")
    os.execvp(
        "unshare",
        [
            "unshare",
            "--user",
            "--map-root-user",
            "--net",
            "--pid",
            "--fork",
            "--kill-child",
            "--uts",
            "--mount-proc",
            "bash",
            "-ec",
            'hostname 127.0.0.1; ip link set lo up; exec bash "$1"',
            "_",
            sys.argv[1],
        ],
    )
