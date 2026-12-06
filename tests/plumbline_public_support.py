"""Shared helpers for Plumbline's part 5 tests: a lock over the committed stand-in data, stand-in drivers, and fakes."""

from __future__ import annotations

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PUBLIC = ROOT / "tests" / "fixtures" / "plumbline" / "public"
BFCL_ROOT = PUBLIC / "bfcl"
TAU2_ROOT = PUBLIC / "tau2"
STANDIN = PUBLIC / "standin_driver.py"
DETERMINISM = ROOT / "tests" / "fixtures" / "plumbline" / "determinism"
PROFILE = "qwen3-8b-q4km"
PROFILES = {name: {"model": "Qwen/Qwen3-8B", "local": True}
            for name in (PROFILE, f"{PROFILE}-agent", f"{PROFILE}-user", f"{PROFILE}-judge")}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_lock() -> dict[str, Any]:
    """The real lock with its benchmark data pins replaced by the committed stand-in files' hashes."""
    from plumbline.eval.gates import public_fixture_lock

    return public_fixture_lock(ROOT)


def scripted_reply(request: Any) -> dict[str, Any]:
    from plumbline.eval.gates import public_scripted_reply

    return public_scripted_reply(request)


def small_runtime(slots: int = 2, workers: int = 2) -> Any:
    from tidemark.scheduler import SchedulerPlan

    from plumbline.runtime import PlumblineRuntime

    plan = SchedulerPlan(agent_slots=slots, cpu_workers=1, io_threads=2, episode_workers=workers, prefetch_depth=1)
    return PlumblineRuntime(plan, cpu_executor=lambda: ThreadPoolExecutor(2))


def standin_fleet(tmp: Path, size: int = 2, *, python: str | None = None, driver: Path = STANDIN) -> Any:
    from plumbline.eval.broker import DriverFleet, DriverProcess, driver_argv, driver_environment

    def make(index: int) -> DriverProcess:
        return DriverProcess(driver_argv(python or sys.executable, driver, "serve"),
                             driver_environment(home=tmp / "home", threads=1), cwd=tmp / "drivers",
                             log_path=tmp / "drivers" / f"standin-{index}.log", start_timeout_s=60)

    return DriverFleet(make, size)


def broker(runtime: Any = None, script: Any = scripted_reply, **options: Any) -> Any:
    from plumbline.eval.broker import PlumblineModelBroker, ScriptedChatService

    service = ScriptedChatService(script)
    value = PlumblineModelBroker(lambda owner: service, runtime, profiles=PROFILES, **options)
    value.service = service
    return value


__all__ = ["BFCL_ROOT", "DETERMINISM", "PROFILE", "PROFILES", "PUBLIC", "ROOT", "STANDIN", "TAU2_ROOT", "broker",
           "fixture_lock", "scripted_reply", "small_runtime", "standin_fleet"]
