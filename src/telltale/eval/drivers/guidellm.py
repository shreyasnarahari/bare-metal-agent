"""Isolated GuideLLM entry point."""

import sys
from importlib.metadata import version

if __name__ == "__main__":
    if version("guidellm") != "0.9.0" or sys.argv[1] != "run":
        raise SystemExit(2)
    from guidellm.__main__ import cli

    cli()
