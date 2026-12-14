"""The PII/classifier driver: one process in the separate guard environment, speaking bounded line-delimited JSON.

Presidio 2.2.366's optional Transformers extra needs ``huggingface-hub<2`` while vLLM 0.34.0 needs ``>=2``, so the
prompt-injection classifier and the PII engine never share an environment with vLLM. ``GuardDriver`` starts
``python -s -P -m telltale.guards.driver`` with ``TELLTALE_GUARD_PYTHON`` under Plumbline's minimal, offline,
secret-free driver environment (``plumbline.eval.broker.driver_environment``: capped OpenMP/MKL/OpenBLAS/tokenizer
threads, Hub offline, no inherited variables) plus ``PYTHONPATH`` naming this repository's ``src``. The process loads
exactly one classifier and one NER pipeline and answers one request at a time:

- ``{"type": "pi_score", "id", "texts"}`` -> ``{"type": "pi_result", "id", "results"}`` (``PromptInjectionModel.score``)
- ``{"type": "pii_analyze", "id", "text"}`` -> ``{"type": "pii_result", "id", "spans"}`` (``PresidioEngine``)
- any failure -> ``{"type": "error", "id", "error": {"code", "message"}}``; ``{"type": "shutdown"}`` ends it.

Every message carries ``ipc_version``; lines are bounded; a missing answer before the request's deadline kills the
process and surfaces as an error the guard turns into ``unavailable``. The driver reports its identities (model
directory hashes are verified by the parent before launch) in its ``ready`` message.
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

IPC_VERSION = 1
MAX_LINE_BYTES = 4 * 1024 * 1024
SRC = Path(__file__).resolve().parents[2]


class DriverError(RuntimeError):
    pass


class GuardDriver:
    """The parent side (module docstring). Thread-safe: requests are serialized onto the one driver process."""

    def __init__(self, python: str | Path, *, work_dir: str | Path, pi_dir: str | Path | None = None, pii: bool = False,
                 threads: int = 2, batch_size: int = 8, start_timeout_s: float = 600.0, log_path: str | Path | None = None,
                 argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> None:
        from plumbline.eval.broker import driver_environment

        if pi_dir is None and not pii:
            raise ValueError("the driver hosts the classifier, the PII engine, or both")
        self.work_dir = Path(work_dir)
        self.argv = list(argv) if argv is not None else [
            str(python), "-s", "-P", "-m", "telltale.guards.driver", "--threads", str(threads), "--batch", str(batch_size),
            *(["--pi-dir", str(Path(pi_dir).resolve())] if pi_dir is not None else []), *(["--pii"] if pii else [])]
        self.env = dict(env) if env is not None else driver_environment(
            home=self.work_dir, threads=threads, extra={"PYTHONPATH": str(SRC)})
        self.start_timeout_s = start_timeout_s
        self.log_path = Path(log_path) if log_path is not None else self.work_dir / "guard-driver.log"
        self.process: subprocess.Popen | None = None
        self.ready: dict[str, Any] | None = None
        self._lines: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._ids = 0
        self._log = None

    def start(self) -> dict[str, Any]:
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("ab")
        self.process = subprocess.Popen(self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
                                        env=self.env, cwd=self.work_dir, bufsize=0)
        threading.Thread(target=self._read, name="telltale-guard-driver", daemon=True).start()
        message = self._next(time.monotonic() + self.start_timeout_s)
        if message.get("type") != "ready":
            self.kill()
            raise DriverError(f"the guard driver did not report ready: {str(message)[:200]}")
        self.ready = message
        return message

    def _read(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        while True:
            line = self.process.stdout.readline(MAX_LINE_BYTES + 1)
            if not line or len(line) > MAX_LINE_BYTES or not line.endswith(b"\n"):
                self._lines.put(None)
                return
            try:
                self._lines.put(json.loads(line))
            except ValueError:
                self._lines.put(None)
                return

    def _next(self, deadline: float) -> dict[str, Any]:
        try:
            message = self._lines.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            self.kill()
            raise DriverError("the guard driver missed its deadline") from None
        if not isinstance(message, dict) or message.get("ipc_version") != IPC_VERSION:
            self.kill()
            raise DriverError("the guard driver closed, sent an oversized line, or broke the IPC version")
        return message

    def request(self, kind: str, payload: Mapping[str, Any], *, timeout_s: float) -> dict[str, Any]:
        with self._lock:
            if self.ready is None:
                self.start()
            assert self.process is not None and self.process.stdin is not None
            self._ids += 1
            ident = self._ids
            data = (json.dumps({"type": kind, "id": ident, "ipc_version": IPC_VERSION, **payload}) + "\n").encode()
            if len(data) > MAX_LINE_BYTES:
                raise DriverError("the request exceeds the IPC line bound")
            try:
                self.process.stdin.write(data)
                self.process.stdin.flush()
            except (BrokenPipeError, OSError):
                self.kill()
                raise DriverError("the guard driver pipe closed") from None
            message = self._next(time.monotonic() + timeout_s)
            if message.get("id") != ident:
                self.kill()
                raise DriverError("the guard driver answered another request")
            if message.get("type") == "error":
                raise DriverError(str((message.get("error") or {}).get("code", "driver_error"))[:63])
            return message

    def pi_scorer(self, *, timeout_s: float = 30.0) -> Any:
        return lambda texts: self.request("pi_score", {"texts": list(texts)}, timeout_s=timeout_s)["results"]

    def pii_analyzer(self, *, timeout_s: float = 30.0) -> Any:
        return lambda text: self.request("pii_analyze", {"text": text}, timeout_s=timeout_s)["spans"]

    def kill(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.kill()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        if self._log is not None:
            self._log.close()
            self._log = None
        self.ready = None

    def close(self) -> None:
        if self.process is not None and self.process.poll() is None and self.process.stdin is not None:
            try:
                self.process.stdin.write((json.dumps({"type": "shutdown", "ipc_version": IPC_VERSION}) + "\n").encode())
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.kill()


def _write(message: Mapping[str, Any]) -> None:
    sys.stdout.write(json.dumps({**dict(message), "ipc_version": IPC_VERSION}, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def serve(argv: Sequence[str] | None = None) -> int:
    """The driver side: load once, then answer requests on stdin until shutdown or EOF."""
    import argparse

    parser = argparse.ArgumentParser(prog="telltale.guards.driver")
    parser.add_argument("--pi-dir")
    parser.add_argument("--pii", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args(argv)
    from .prompt_injection import PromptInjectionModel, cap_threads

    cap_threads(args.threads)
    model = PromptInjectionModel(args.pi_dir, threads=args.threads, batch_size=args.batch) if args.pi_dir else None
    engine = None
    if args.pii:
        from .pii import PresidioEngine

        engine = PresidioEngine()
    _write({"type": "ready", "pi": args.pi_dir is not None, "pii": engine.profile if engine else None,
            "threads": args.threads, "batch_size": args.batch, "python": sys.version.split()[0]})
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            return 2
        kind, ident = message.get("type"), message.get("id")
        if kind == "shutdown":
            return 0
        try:
            if kind == "pi_score" and model is not None:
                _write({"type": "pi_result", "id": ident, "results": model.score(list(message["texts"]))})
            elif kind == "pii_analyze" and engine is not None:
                _write({"type": "pii_result", "id": ident, "spans": engine(str(message["text"]))})
            else:
                _write({"type": "error", "id": ident, "error": {"code": "unsupported_request", "message": str(kind)}})
        except Exception as exc:  # noqa: BLE001 - reported to the parent, which fails the check closed
            _write({"type": "error", "id": ident, "error": {"code": type(exc).__name__.lower()[:63], "message": str(exc)[:300]}})
    return 0


if __name__ == "__main__":
    raise SystemExit(serve())


__all__ = ["IPC_VERSION", "DriverError", "GuardDriver", "serve"]
