"""Owned process groups for local observability services."""

import os
import signal
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from plumbline.queue import sha256_file as digest

HOST = "127.0.0.1"


def available(port):
    with socket.socket() as sock:
        sock.bind((HOST, port))
        return sock.getsockname()[1]


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    executable: Path
    sha256: str
    args: tuple[str, ...]
    ports: tuple[int, ...]
    health: str
    expected: str
    directory: Path
    startup: float = 60
    shutdown: float = 10

    def verify(self):
        if digest(self.executable) != self.sha256:
            raise ValueError(f"{self.name}/sha256")
        if not self.health.startswith("/") or any(
            key in arg.lower()
            for arg in self.args
            for key in ("token", "api-key", "api_key", "password", "secret", "0.0.0.0", "://")
        ):
            raise ValueError("unsafe service argument")
        if not self.ports or not all(type(p) is int and 0 < p < 65536 for p in self.ports):
            raise ValueError("invalid port")
        if not all(
            arg.startswith(
                (
                    "--config=",
                    "--config.file=",
                    "--web.listen-address=127.0.0.1:",
                    "--storage.tsdb.retention.time=",
                )
            )
            for arg in self.args
        ):
            raise ValueError("unsafe service argument")
        for port in self.ports:
            available(port)


def _drain(pipe, path, limit=2**20):
    with pipe, path.open("wb") as log:
        while data := pipe.read1(16384):
            if log.tell() + len(data) > limit:
                log.seek(0)
                log.truncate()
            log.write(data)
            log.flush()


class ServiceSupervisor:
    def __init__(self):
        self.running = {}

    def start(self, spec):
        if spec.name in self.running:
            raise ValueError("already running")
        spec.verify()
        spec.directory.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            [spec.executable, *spec.args],
            cwd=spec.directory,
            env={
                "HOME": str(spec.directory),
                "OTEL_TRACES_EXPORTER": "none",
                "GOMAXPROCS": "2",
                "DO_NOT_TRACK": "1",
            },
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        reader = threading.Thread(target=_drain, args=(proc.stdout, spec.directory / "service.log"), daemon=True)
        self.running[spec.name] = (spec, proc, reader)
        reader.start()
        try:
            deadline = time.monotonic() + spec.startup
            with httpx.Client(trust_env=False, timeout=1) as client:
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        response = client.get(f"http://{HOST}:{spec.ports[0]}{spec.health}")
                        if response.status_code == 200 and spec.expected in response.text and proc.poll() is None:
                            return proc.pid
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.1)
            raise RuntimeError(f"{spec.name} failed health check, see {spec.directory}/service.log")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        while self.running:
            _, (spec, proc, reader) = self.running.popitem()
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(spec.shutdown)
                    reader.join(1)
                    if not reader.is_alive():
                        break
                except subprocess.TimeoutExpired:
                    continue
            proc.wait(timeout=spec.shutdown)
            reader.join(1)
