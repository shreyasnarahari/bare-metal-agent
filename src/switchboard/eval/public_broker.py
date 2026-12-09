"""The parent-side recording broker, local model profiles, and sandboxed driver launch for MARBLE.

**Broker.** ``SwitchboardPublicBroker`` is Plumbline's slot-leased recording
broker (``plumbline.eval.broker.PlumblineModelBroker``: bounded request
envelopes, recorded replies first by request hash and occurrence, Toolsmith
native chat, classified failures, ``allow_live=False`` refusing any unrecorded
request) with Switchboard's roles: agent calls lease an agent slot as
``Role.WORKER`` and evaluator calls lease a judge slot as ``Role.JUDGE`` through
the phase's one ``SwitchboardRuntime``. Only two purposes exist (``agent`` and
``judge``), each profile serves exactly one of them, and every profile is a
declared local profile; a hosted default is refused before any lease.

**Driver environment.** ``marble_driver_environment`` is Plumbline's minimal,
offline, secret-free environment plus the MARBLE checkout on ``PYTHONPATH``. No
``OPENAI_API_KEY``, other provider key, ``HF_TOKEN``, or ``LOCAL_KEY`` is ever
placed in it.

**Sandbox.** A MARBLE driver runs generated code (``pytest.main`` and
``subprocess.Popen`` in ``tester.py``) and writes files, so it runs only inside
a proven Bulkhead bubblewrap view: ``sandbox_spec`` refuses unless the probe
report proves every namespace-phase capability (bubblewrap binary, namespaces,
mounts, network namespace, libseccomp, seccomp filter); ``sandbox_argv`` builds
the bubblewrap prefix (Bulkhead's namespace flags, no network, read-only
interpreter/checkout/driver binds, one private writable workspace at
``/workspace``, ``--die-with-parent``, and Bulkhead's compiled seccomp filter on
an inherited descriptor); ``SandboxedDriverProcess`` starts the long-lived IPC
driver through it. A missing capability is ``unsupported:sandbox:<capability>``,
never host execution. The stand-in driver of the CPU gate is the only unsandboxed
driver, and its records say ``cpu_control``.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumbline.eval.broker import (
    SECRET_ENV,
    BrokerError,
    BrokerRecorder,
    DriverFleet,
    DriverProcess,
    InfrastructureError,
    PlumblineModelBroker,
    driver_environment,
)

PUBLIC_BROKER_VERSION = 1
PURPOSES = ("agent", "judge")
PRIMARY_MODEL = "Qwen/Qwen3-8B"
PRIMARY_PROFILE = "qwen3-8b-q4km"
SANDBOX_CAPABILITIES = ("bwrap.binary", "bwrap.namespaces", "bwrap.mounts", "bwrap.netns", "libseccomp.library",
                        "seccomp.filter")
WORKSPACE = "/workspace"
DRIVERS_DIR = Path(__file__).resolve().parent / "drivers"


def local_profiles(base: str = PRIMARY_PROFILE, model: str = PRIMARY_MODEL, *, max_tokens: int = 4096
                   ) -> dict[str, dict[str, Any]]:
    """The declared local profiles: one agent and one judge name, both served by the one local model."""
    return {f"switchboard-agent-{base}": {"model": model, "local": True, "purpose": "agent", "temperature": 0.0,
                                          "max_tokens": max_tokens},
            f"switchboard-judge-{base}": {"model": model, "local": True, "purpose": "judge", "temperature": 0.0,
                                          "max_tokens": max_tokens}}


def profile_names(profiles: Mapping[str, Mapping[str, Any]]) -> dict[str, str]:
    """``{"agent": name, "judge": name}`` for a profile table with exactly one profile per purpose."""
    by_purpose: dict[str, list[str]] = {}
    for name, profile in profiles.items():
        by_purpose.setdefault(str(profile.get("purpose")), []).append(name)
    if sorted(by_purpose) != sorted(PURPOSES) or any(len(names) != 1 for names in by_purpose.values()):
        raise ValueError("declare exactly one local agent profile and one local judge profile")
    return {purpose: names[0] for purpose, names in by_purpose.items()}


class RoleLeases:
    """Plumbline's ``runtime.leased(owner, purpose, cap=None)`` seam mapped onto Switchboard roles."""

    def __init__(self, runtime: Any) -> None:
        self.runtime = runtime
        self.counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def leased(self, owner: str, purpose: Any, **options: Any) -> Any:
        from waypoint.types import Purpose

        from ..types import Role

        name = getattr(purpose, "value", purpose)
        role = {Purpose.AGENT.value: Role.WORKER, Purpose.JUDGE.value: Role.JUDGE}.get(name)
        if role is None:
            raise BrokerError("invalid_request", f"purpose {name!r} has no Switchboard role")
        with self._lock:
            self.counts[role.value] = self.counts.get(role.value, 0) + 1
        return self.runtime.leased(owner, role)


class SwitchboardPublicBroker:
    """Plumbline's recording broker restricted to Switchboard's two purposes and role leases (module docstring)."""

    def __init__(self, service_factory: Callable[[str], Any], runtime: Any, *, profiles: Mapping[str, Mapping[str, Any]],
                 recorder: BrokerRecorder | None = None, max_tokens: int = 4096, secrets: Sequence[str] = ()) -> None:
        self.names = profile_names(profiles)
        self.profiles = {name: dict(profile) for name, profile in profiles.items()}
        self.leases = RoleLeases(runtime) if runtime is not None else None
        self.inner = PlumblineModelBroker(service_factory, self.leases, profiles=self.profiles, recorder=recorder,
                                          max_tokens=max_tokens, secrets=secrets)

    @property
    def recorder(self) -> BrokerRecorder | None:
        return self.inner.recorder

    def with_recorder(self, recorder: BrokerRecorder) -> SwitchboardPublicBroker:
        clone = object.__new__(SwitchboardPublicBroker)
        clone.names, clone.profiles, clone.leases = self.names, self.profiles, self.leases
        clone.inner = self.inner.with_recorder(recorder)
        return clone

    def handle(self, value: Mapping[str, Any]) -> dict[str, Any]:
        purpose = value.get("purpose") if isinstance(value, Mapping) else None
        if purpose not in PURPOSES:
            raise BrokerError("invalid_request", f"purpose must be one of {PURPOSES}")
        profile = self.profiles.get(value.get("model_profile"))
        if profile is None:
            raise BrokerError("profile_not_allowed", f"model profile {value.get('model_profile')!r} is not a declared "
                                                     "local profile (no hosted default is ever routed)")
        if profile["purpose"] != purpose:
            raise BrokerError("invalid_request", f"profile {value['model_profile']!r} serves {profile['purpose']}, not "
                                                 f"{purpose}")
        return self.inner.handle(value)

    def end_owner(self, owner: str) -> None:
        """Release an episode's pinned slot affinity once its unit ends (as Plumbline's public runner does)."""
        if self.leases is not None and hasattr(self.leases.runtime, "end_owner"):
            self.leases.runtime.end_owner(owner)

    def stats(self) -> dict[str, Any]:
        return {"calls": self.inner.stats(), "leases": dict(sorted((self.leases.counts if self.leases else {}).items()))}


def marble_driver_environment(*, home: str | Path, threads: int, marble_root: str | Path,
                              extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Plumbline's minimal driver environment plus the MARBLE checkout path; refuses any secret-like name."""
    env = driver_environment(home=home, threads=threads,
                             extra={"PYTHONPATH": str(marble_root), "SWITCHBOARD_DRIVER_THREADS": str(max(1, int(threads))),
                                    **dict(extra or {})})
    leaked = [name for name in env if name in SECRET_ENV or name.upper().endswith(("_TOKEN", "_API_KEY", "_SECRET", "_KEY"))]
    if leaked:
        raise ValueError(f"driver environment carries secret-like names {leaked}")
    return env


# The proven sandbox for long-lived drivers


class SandboxUnsupported(RuntimeError):
    """The probe report does not prove the sandbox a MARBLE driver needs; ``reason`` is the recorded cell status."""

    def __init__(self, missing: Sequence[str]) -> None:
        self.missing = tuple(missing)
        self.reason = "unsupported:sandbox:" + (",".join(self.missing) or "no_probe_report")
        super().__init__(self.reason)


@dataclass(frozen=True)
class SandboxSpec:
    bwrap: str
    read_only: tuple[str, ...]
    workspace: str
    probe_sha256: str
    profile: str = "bwrap-namespace-phase"
    capabilities: tuple[str, ...] = SANDBOX_CAPABILITIES
    seccomp: bool = True
    network: str = "none (network namespace)"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"bwrap": self.bwrap, "read_only": list(self.read_only), "workspace": self.workspace,
                "probe_sha256": self.probe_sha256, "profile": self.profile, "capabilities": list(self.capabilities),
                "seccomp": self.seccomp, "network": self.network}


def sandbox_spec(report: Any, *, bwrap: str, read_only: Sequence[str | Path], workspace: str | Path) -> SandboxSpec:
    """A sandbox spec from a probe report that proves every namespace-phase capability (module docstring)."""
    if report is None:
        raise SandboxUnsupported(())
    from bulkhead.backends.bwrap import missing_capabilities

    missing = missing_capabilities(report, namespace_phase=True)
    if missing:
        raise SandboxUnsupported(missing)
    paths = []
    for path in read_only:
        resolved = Path(path).resolve()
        if not resolved.exists():
            raise SandboxUnsupported((f"bind_missing:{resolved}",))
        paths.append(str(resolved))
    if not os.path.isabs(bwrap):
        raise SandboxUnsupported(("bwrap_path_not_absolute",))
    return SandboxSpec(bwrap, tuple(sorted(set(paths))), str(Path(workspace).resolve()), report.probe_sha256)


def sandbox_argv(spec: SandboxSpec, inner: Sequence[str], *, seccomp_fd: int | None) -> list[str]:
    """The bubblewrap prefix plus the driver argv (pure: builds a list, runs nothing)."""
    from bulkhead.capabilities import BWRAP_NAMESPACE_FLAGS

    argv = [spec.bwrap, *BWRAP_NAMESPACE_FLAGS, "--hostname", "bulkhead", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp"]
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/ssl", "/etc/ca-certificates"):
        if Path(path).exists():
            argv += ["--ro-bind", path, path]
    for path in spec.read_only:
        argv += ["--ro-bind", path, path]
    argv += ["--bind", spec.workspace, WORKSPACE, "--chdir", WORKSPACE, "--setenv", "HOME", WORKSPACE]
    if spec.seccomp:
        if seccomp_fd is None:
            raise SandboxUnsupported(("seccomp_fd",))
        argv += ["--seccomp", str(seccomp_fd)]
    return [*argv, "--", *inner]


class SandboxedDriverProcess(DriverProcess):
    """A ``DriverProcess`` whose interpreter runs inside the proven bubblewrap view (module docstring)."""

    def __init__(self, spec: SandboxSpec, inner: Sequence[str], env: Mapping[str, str], *, log_path: str | Path,
                 start_timeout_s: float = 300.0) -> None:
        super().__init__(list(inner), env, cwd=spec.workspace, log_path=log_path, start_timeout_s=start_timeout_s)
        self.spec, self.inner = spec, list(inner)

    def start(self) -> dict[str, Any]:
        from bulkhead.seccomp import compile_filter

        compiled = compile_filter()
        fd = compiled.memfd()
        try:
            self.argv = sandbox_argv(self.spec, self.inner, seccomp_fd=fd)
            self.cwd.mkdir(parents=True, exist_ok=True)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = self.log_path.open("ab")
            self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                            env=self.env, cwd=self.cwd, bufsize=0, pass_fds=(fd,))
        finally:
            os.close(fd)
        self._reader = threading.Thread(target=self._read, name="switchboard-driver-reader", daemon=True)
        self._reader.start()
        message = self._next(time.monotonic() + self.start_timeout_s)
        from plumbline.eval.broker import IPC_VERSION

        if message.get("type") != "ready" or message.get("ipc_version") != IPC_VERSION:
            self.kill()
            raise InfrastructureError(f"sandboxed driver did not report ready: {str(message)[:200]}")
        self.ready = {**message, "sandbox": self.spec.as_dict(), "seccomp_sha256": compiled.sha256}
        return self.ready


def driver_argv(python: str | Path, driver: str | Path, *args: str) -> list[str]:
    from .drivers import DRIVER_FLAGS

    return [str(python), *DRIVER_FLAGS, str(Path(driver).resolve()), *args]


def marble_fleet(*, python: str | Path, marble_root: str | Path, work: str | Path, size: int,
                 spec: SandboxSpec | None, driver: str | Path | None = None, threads: int = 1,
                 allow_unsandboxed_standin: bool = False) -> DriverFleet:
    """A bounded fleet of long-lived MARBLE drivers (one per public worker). Unsandboxed only for the CPU stand-in."""
    work = Path(work)
    driver = Path(driver) if driver is not None else DRIVERS_DIR / "marble_driver.py"
    if spec is None and not allow_unsandboxed_standin:
        raise SandboxUnsupported(())

    def make(index: int) -> DriverProcess:
        home = Path(spec.workspace) if spec is not None else work / "home"
        env = marble_driver_environment(home=WORKSPACE if spec is not None else home, threads=threads,
                                        marble_root=marble_root)
        argv = driver_argv(python, driver, "serve")
        log = work / "drivers" / f"marble-{index}.log"
        if spec is None:
            return DriverProcess(argv, env, cwd=home, log_path=log, start_timeout_s=120)
        return SandboxedDriverProcess(spec, argv, env, log_path=log)

    return DriverFleet(make, size)


__all__ = [
    "PRIMARY_MODEL",
    "PRIMARY_PROFILE",
    "PUBLIC_BROKER_VERSION",
    "PURPOSES",
    "RoleLeases",
    "SandboxSpec",
    "SandboxUnsupported",
    "SandboxedDriverProcess",
    "SwitchboardPublicBroker",
    "driver_argv",
    "local_profiles",
    "marble_driver_environment",
    "marble_fleet",
    "profile_names",
    "sandbox_argv",
    "sandbox_spec",
]
