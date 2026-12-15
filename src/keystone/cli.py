"""``python -m keystone.cli config lint --config ... --profile ...``: print the redacted configuration identity.

Never prints secret values or secret file locations. Exit status 0 when the configuration is valid, 2 when it is not
(the JSON names the code and JSON Pointer). Part 2 adds the ``keystone`` console script with its full command surface.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .config import BASE_CONFIG, lint


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="keystone")
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="configuration commands")
    actions = config.add_subparsers(dest="action", required=True)
    check = actions.add_parser("lint", help="validate a configuration and print its redacted identity")
    check.add_argument("--config", default=str(BASE_CONFIG))
    check.add_argument("--profile", required=True)
    check.add_argument("--set", action="append", default=[], metavar="POINTER=JSON",
                       help="a declared overlay path and a JSON value (repeatable)")
    arguments = parser.parse_args(argv)
    overrides = {}
    for item in arguments.set:
        pointer, _, value = item.partition("=")
        try:
            overrides[pointer] = json.loads(value)
        except json.JSONDecodeError:
            print(json.dumps({"status": "invalid", "code": "bad_override", "pointer": pointer}))
            return 2
    result = lint(arguments.config, arguments.profile, overrides=overrides)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())
