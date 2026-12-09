"""Stand-in of MARBLE's launcher: the same --config_path argument and exit behaviour."""

import argparse
import logging
import os
import sys

from marble.configs.config import Config
from marble.engine.engine import Engine


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Marble simulation engine.")
    parser.add_argument("--config_path", type=str, required=True)
    args = parser.parse_args()
    if not os.path.isfile(args.config_path):
        logging.error("Configuration file not found: %s", args.config_path)
        sys.exit(1)
    try:
        config = Config.load(args.config_path)
    except Exception as exc:
        logging.error("Error loading configuration: %s", exc)
        sys.exit(1)
    try:
        Engine(config).start()
    except Exception:
        logging.exception("An error occurred while running the engine")
        sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
