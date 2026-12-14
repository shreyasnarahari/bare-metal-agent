"""Optional M9 native track: per-thread SPSC span rings, an HdrHistogram_c exporter and an epoll open-loop probe.

Off unless ``TELLTALE_NATIVE=1`` and an explicit toolchain probe passes; never part of core acceptance. Importing this
package has no side effect: no compiler call, build, library load or thread. Python telemetry stays the default and
fallback evidence path; a missing compiler, ABI mismatch or failed probe skips native work and leaves it enabled.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

NATIVE_VERSION = 1
SOURCE_DIR = Path(__file__).resolve().parent
SOURCES = ("ring.h", "ring.cpp", "hdr.cpp", "open_loop.cpp")


def enabled(environ: Mapping[str, str] | None = None) -> bool:
    return (os.environ if environ is None else environ).get("TELLTALE_NATIVE") == "1"


__all__ = ["NATIVE_VERSION", "SOURCES", "SOURCE_DIR", "enabled"]
