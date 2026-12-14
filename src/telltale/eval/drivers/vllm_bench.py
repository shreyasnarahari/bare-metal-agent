"""Isolated vLLM entry point."""

import sys
from importlib.metadata import version

if __name__ == "__main__":
    if version("vllm") != "0.34.0" or sys.argv[1:3] != ["bench", "serve"]:
        raise SystemExit(2)
    from vllm.entrypoints.cli.main import main

    main()
