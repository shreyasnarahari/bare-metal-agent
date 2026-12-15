from __future__ import annotations

import http.client
import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

from .bundle.copy import sha256_file
from .types import KeystoneError

OFFLINE_FLAGS = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "DO_NOT_TRACK": "1",
}
SAFE_ENVIRONMENT = frozenset(
    {
        "PATH",
        "HOME",
        "LC_ALL",
        "TMPDIR",
        "CUDA_VISIBLE_DEVICES",
        "HF_HOME",
        "HF_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "VLLM_CACHE_ROOT",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONUNBUFFERED",
    }
)


class ProcessError(KeystoneError):
    pass


def offline_environment(environment: Mapping[str, str] | None = None) -> dict[str, str]:
    source = dict(environment or {})
    for key in source:
        if key not in SAFE_ENVIRONMENT:
            raise ProcessError("process environment contains an undeclared variable", pointer=key, code="environment_refused")
        if re.search(r"(?i)(token|password|secret|credential|private_key)", key):
            raise ProcessError("secret environment values are not accepted by process mode", pointer=key)
    result = {key: value for key, value in source.items() if isinstance(value, str) and len(value) <= 4096}
    result.update(OFFLINE_FLAGS)
    result.setdefault("LC_ALL", "C.UTF-8")
    result.setdefault("PYTHONUNBUFFERED", "1")
    return result


def probe_help(binary: str | Path, *, expected_sha256: str, timeout: float = 5.0) -> str:
    path = Path(binary)
    if not path.is_absolute() or not path.is_file() or sha256_file(path) != expected_sha256:
        raise ProcessError("server binary is missing or does not match its lock", code="binary_identity_mismatch")
    try:
        result = subprocess.run(
            [str(path), "--help"],
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ProcessError("server help probe failed", code="help_probe_failed") from exc
    if result.returncode != 0 or len(result.stdout) > 1024 * 1024:
        raise ProcessError("server help probe was unsuccessful or unbounded", code="help_probe_failed")
    return result.stdout.decode("utf-8", "replace")


def llama_server_argv(binary: str | Path, model: str | Path, arguments: Sequence[str], *, help_text: str) -> list[str]:
    argv = [str(binary), "--model", str(model), *[str(item) for item in arguments]]
    if re.search(r"(?m)^\s*--offline(?:\s|$)", help_text):
        argv.append("--offline")
    if any("trust_remote_code" in item or "--trust-remote-code" in item for item in argv):
        raise ProcessError("remote code requires a separately reviewed local pin", code="remote_code_refused")
    return argv


@dataclass(frozen=True)
class ReadinessProbe:
    host: str = "127.0.0.1"
    port: int = 8000
    path: str = "/health"
    timeout_seconds: float = 0.5

    def __post_init__(self) -> None:
        if self.host not in ("127.0.0.1", "::1", "localhost") or not 1 <= self.port <= 65535:
            raise ProcessError("process readiness must use loopback and a valid port", code="public_listener_refused")
        if not self.path.startswith("/") or ".." in self.path or not 0.05 <= self.timeout_seconds <= 5:
            raise ProcessError("invalid readiness path or timeout")

    def __call__(self) -> bool:
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout_seconds)
        try:
            connection.request("GET", self.path, headers={"Connection": "close"})
            response = connection.getresponse()
            response.read(1024)
            return 200 <= response.status < 300
        except (OSError, http.client.HTTPException):
            return False
        finally:
            connection.close()


@dataclass(frozen=True)
class ProcessSpec:
    name: str
    argv: tuple[str, ...]
    environment: Mapping[str, str] = field(default_factory=dict)
    cwd: Path | None = None
    readiness: Callable[[], bool] | None = None
    startup_timeout: float = 20.0
    measured_p99_step_seconds: float | None = 1.0
    drain_margin_seconds: float = 1.0
    binary_sha256: str | None = None
    secret_files: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", self.name):
            raise ProcessError("process name must be a bounded identifier", pointer="name")
        if not self.argv or len(self.argv) > 128 or any(not isinstance(item, str) or "\x00" in item for item in self.argv):
            raise ProcessError("process argv must be a bounded string array", pointer=self.name)
        binary = Path(self.argv[0])
        if not binary.is_absolute():
            raise ProcessError("process executable must be an absolute path", pointer=self.name)
        if self.binary_sha256 is not None and (not binary.is_file() or sha256_file(binary) != self.binary_sha256):
            raise ProcessError("process executable digest mismatch", pointer=self.name)
        if any(
            re.search(r"(?i)(?:--api[_-]?key=|--?(?:token|password|secret|private[_-]?key)(?:=|$)|(?:token|password|secret)=)", item)
            and not item.startswith("secret-file:")
            for item in self.argv[1:]
        ):
            raise ProcessError("secret-shaped process arguments are refused", pointer=self.name)
        if "--trust-remote-code" in self.argv:
            raise ProcessError("remote code is disabled without a separate reviewed pin", pointer=self.name)
        if set(self.secret_files) != {item for item in self.argv if item.startswith("secret-file:")}:
            raise ProcessError("every secret-file argv placeholder must have exactly one file reference", pointer=self.name)
        for placeholder, filename in self.secret_files.items():
            if not placeholder.startswith("secret-file:") or not Path(filename).is_absolute():
                raise ProcessError("secret argv references must be absolute file paths", pointer=self.name)
        if "--api-key" in self.argv and self.argv[self.argv.index("--api-key") + 1] not in self.secret_files:
            raise ProcessError("llama API keys must come from a secret-file placeholder", pointer=self.name)
        if self.cwd is not None and not Path(self.cwd).is_dir():
            raise ProcessError("process cwd must be an existing directory", pointer=self.name)
        if not 0.1 <= self.startup_timeout <= 900 or (self.measured_p99_step_seconds is not None and self.measured_p99_step_seconds <= 0) or self.drain_margin_seconds <= 0:
            raise ProcessError("invalid process startup or drain bounds", pointer=self.name)
        object.__setattr__(self, "environment", offline_environment(self.environment))
        object.__setattr__(self, "cwd", Path(self.cwd) if self.cwd is not None else None)

    @property
    def stop_grace_seconds(self) -> float:
        return (self.measured_p99_step_seconds or 0) + self.drain_margin_seconds

    def record_step_p99(self, seconds: float) -> None:
        if seconds <= 0:
            raise ProcessError("measured p99 step time must be positive", pointer=self.name)
        object.__setattr__(self, "measured_p99_step_seconds", float(seconds))


class _LogPump:
    def __init__(self, stream, destination: Path, limit: int) -> None:
        self.destination = destination
        self.limit = limit
        self.thread = threading.Thread(target=self._run, args=(stream,), daemon=True, name=f"keystone-log-{destination.stem}")
        self.thread.start()

    def _run(self, stream) -> None:
        written = 0
        with self.destination.open("wb") as output:
            while chunk := stream.read(8192):
                remaining = self.limit - written
                if remaining > 0:
                    output.write(chunk[:remaining])
                    output.flush()
                    written += min(remaining, len(chunk))
            if written >= self.limit:
                output.write(b"\n<log truncated>\n")
                output.flush()
        stream.close()

    def close(self) -> None:
        self.thread.join(timeout=2)


class _Owned:
    def __init__(self, process: subprocess.Popen, pump: _LogPump) -> None:
        self.process = process
        self.pump = pump
        self.restarts = 0


class ProcessSupervisor:
    def __init__(self, specs: Sequence[ProcessSpec], *, log_directory: str | Path, max_log_bytes: int = 1024 * 1024) -> None:
        if not specs or len(specs) > 16 or len({spec.name for spec in specs}) != len(specs):
            raise ProcessError("supervisor requires 1..16 uniquely named process specs")
        self.specs = list(specs)
        self.log_directory = Path(log_directory)
        self.max_log_bytes = max_log_bytes
        if not 4096 <= max_log_bytes <= 16 * 1024 * 1024:
            raise ProcessError("process log byte bound is invalid")
        self._owned: dict[str, _Owned] = {}
        self._lock = threading.RLock()
        self._events: list[dict[str, object]] = []

    @property
    def events(self) -> list[dict[str, object]]:
        return [dict(event) for event in self._events]

    def _spawn(self, spec: ProcessSpec, previous_restarts: int = 0) -> _Owned:
        self.log_directory.mkdir(parents=True, exist_ok=True)
        log_path = self.log_directory / f"{spec.name}.log"
        argv = []
        for item in spec.argv:
            if item in spec.secret_files:
                secret = Path(spec.secret_files[item]).read_text(encoding="utf-8").strip()
                if not secret or len(secret) > 4096:
                    raise ProcessError("secret file is empty or too large", pointer=spec.name)
                argv.append(secret)
            else:
                argv.append(item)
        process = subprocess.Popen(
            argv,
            shell=False,
            cwd=spec.cwd,
            env=spec.environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
        owned = _Owned(process, _LogPump(process.stdout, log_path, self.max_log_bytes))
        owned.restarts = previous_restarts
        self._events.append({"event": "started", "process": spec.name, "pid": process.pid, "restart": previous_restarts})
        return owned

    def start(self, spec: ProcessSpec) -> None:
        with self._lock:
            if spec.name in self._owned:
                raise ProcessError("process is already running", pointer=spec.name, code="already_running")
            if spec not in self.specs:
                if len(self.specs) >= 16:
                    raise ProcessError("process supervisor has reached its process bound", code="process_limit")
                self.specs.append(spec)
            try:
                owned = self._spawn(spec)
                self._owned[spec.name] = owned
                deadline = time.monotonic() + spec.startup_timeout
                while True:
                    if spec.readiness is None:
                        break
                    if spec.readiness():
                        break
                    if owned.process.poll() is not None or time.monotonic() >= deadline:
                        if owned.restarts < 1:
                            self._stop_one(spec, owned)
                            owned = self._spawn(spec, 1)
                            self._owned[spec.name] = owned
                            deadline = time.monotonic() + spec.startup_timeout
                            continue
                        raise ProcessError("process did not become ready", pointer=spec.name, code="readiness_failed")
                    time.sleep(0.05)
                self._events.append({"event": "ready", "process": spec.name})
            except BaseException:
                owned = self._owned.pop(spec.name, None)
                if owned is not None:
                    self._stop_one(spec, owned)
                raise

    def start_all(self) -> None:
        with self._lock:
            if self._owned:
                raise ProcessError("process supervisor is already running", code="already_running")
            try:
                for spec in list(self.specs):
                    self.start(spec)
            except BaseException:
                self.stop_all()
                raise

    def check(self) -> list[dict[str, object]]:
        with self._lock:
            failed = []
            for name, owned in self._owned.items():
                code = owned.process.poll()
                if code is not None:
                    failed.append({"process": name, "exit_code": code})
            return failed

    def _stop_one(self, spec: ProcessSpec, owned: _Owned) -> None:
        process = owned.process
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + spec.stop_grace_seconds
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait(timeout=5)
        owned.pump.close()
        self._events.append({"event": "stopped", "process": spec.name, "exit_code": process.returncode})

    def owned_pid(self, name: str) -> int | None:
        """The PID this supervisor spawned for ``name`` while it is still running (part 3 drills), else ``None``."""
        with self._lock:
            owned = self._owned.get(name)
            if owned is None or owned.process.poll() is not None:
                return None
            return owned.process.pid

    def signal_owned(self, name: str, signum: int) -> dict[str, object]:
        """Deliver ``signum`` only to the process group this supervisor spawned for ``name`` (a drill injection).

        Never takes a PID from the caller: an unknown name, a stopped process or a group that is not its own child's is
        refused, so a drill can never signal an arbitrary process."""
        with self._lock:
            owned = self._owned.get(name)
            if owned is None or owned.process.poll() is not None:
                raise ProcessError("only a running owned process can be signalled", pointer=name, code="not_owned")
            pid = owned.process.pid
            if os.getpgid(pid) != pid:
                raise ProcessError("the owned process no longer leads its own process group", pointer=name, code="not_owned")
            os.killpg(pid, signum)
            event = {"event": "signalled", "process": name, "pid": pid, "signal": int(signum)}
            self._events.append(event)
            return dict(event)

    def restart(self, name: str) -> None:
        """Stop (if still running) and start ``name`` again under the same declared spec; counted in the events."""
        with self._lock:
            spec = next(spec for spec in self.specs if spec.name == name)
            owned = self._owned.pop(name, None)
            if owned is not None:
                self._stop_one(spec, owned)
            self._events.append({"event": "restart_requested", "process": name})
            self.start(spec)

    def stop(self, name: str) -> None:
        with self._lock:
            spec = next(spec for spec in self.specs if spec.name == name)
            owned = self._owned.pop(name, None)
            if owned is not None:
                self._stop_one(spec, owned)

    def stop_all(self) -> None:
        with self._lock:
            for spec in reversed(self.specs):
                owned = self._owned.pop(spec.name, None)
                if owned is not None:
                    self._stop_one(spec, owned)

    def __enter__(self) -> ProcessSupervisor:
        self.start_all()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop_all()


def local_artifact(path: str | Path, *, expected_sha256: str) -> Path:
    candidate = Path(path)
    if not candidate.is_file() or candidate.is_symlink() or sha256_file(candidate) != expected_sha256:
        raise ProcessError("offline artifact cache miss or identity mismatch", code="offline_cache_miss")
    return candidate


MISSING_LIVE_INPUTS = {
    "whetstone": "not_run:missing_whetstone_artifact",
    "telltale_frozen": "not_run:missing_telltale_frozen",
    "slo": "not_run:slo_not_approved",
}


__all__ = [
    "MISSING_LIVE_INPUTS",
    "OFFLINE_FLAGS",
    "ProcessError",
    "ProcessSpec",
    "ProcessSupervisor",
    "ReadinessProbe",
    "llama_server_argv",
    "local_artifact",
    "offline_environment",
    "probe_help",
]
