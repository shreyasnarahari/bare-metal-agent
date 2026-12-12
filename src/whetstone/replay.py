"""Run-link verification, recorded model replies, and no-effect replay composition.

**Evidence links.** Each M0 cohort run root holds ``evidence.json``: the Whetstone manifest hash, the linked Plumbline
experiment and grid hashes, and every evidence file by root-relative path, byte count, and SHA-256 (``whetstone.json``,
``experiment.json``, ``grid.json``, every committed ``records/pl_*.json`` and ``grades/pl_*.json``, and the summary),
with the recorded-call logs and judge-call log as append-only prefixes. ``verify_evidence`` refuses a missing, torn,
or edited file at its exact path (``EvidenceMismatch.field``), an evidence record whose own hash differs, and a
manifest or experiment that no longer hashes to the linked identity. Claims, temporaries, queues, and checkpoints are
Plumbline's and are verified by ``replay_queue``.

**Recorded replies.** ``RecordedLlamaClient`` wraps one episode's raw llama.cpp client. Every completion is keyed by
the SHA-256 of its canonical request (the prompt with Toolsmith's generated tool-call ids normalized by order of
appearance, and the sampling settings; never the slot id) and its occurrence within the episode; replies are appended to ``model_calls/<episode_id>.jsonl`` (flushed and fsynced per line, the prompt itself
never stored) and, on a resumed or retried attempt, served by request hash and occurrence **before** any live call.
A truncated completion is recorded and re-raised as truncated. A transport failure is never recorded.

**No-effect replay.** ``replay_run`` re-derives a cohort run model-free on a thread named ``whetstone-replay``:
Plumbline's ``replay_queue`` (validated backup, event chain, one committed attempt per episode, every artifact hash,
the state oracle re-derived from recorded turns), ``replay_grades`` (grades recomputed from records; judge answers only
from the recorded judge log), and ``verify_evidence``. A process audit hook that inspects only that thread counts and
refuses network events, process launches, persistent writes (anything outside the system temporary directory, Drive
included), persistent-memory databases outside the temporary directory, and imports of training/serving stacks; any
count is a replay failure. Replay makes no model, tool, sandbox, training, or Drive call.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import StrictJSONError, strict_json_loads

from .types import WhetstoneError, check_hash

EVIDENCE_VERSION = 1
EVIDENCE_FILE = "evidence.json"
MANIFEST_FILE = "whetstone.json"
MODEL_CALLS_DIR = "model_calls"
REPLAY_THREAD = "whetstone-replay"
TRAINING_MODULES = frozenset({"torch", "peft", "trl", "vllm", "bitsandbytes", "accelerate", "datasets", "unsloth"})
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_NETWORK_EVENTS = frozenset({"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                             "socket.gethostbyname", "urllib.Request", "http.client.connect"})
_PROCESS_EVENTS = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                             "os.forkpty", "pty.spawn"})
_PATH_WRITE_EVENTS = {"os.remove": 0, "os.rename": 1, "os.rmdir": 0, "os.mkdir": 0, "os.truncate": 0, "os.chmod": 0,
                      "os.chown": 0, "os.link": 1, "os.symlink": 1, "shutil.rmtree": 0, "shutil.copyfile": 1,
                      "shutil.move": 1, "os.utime": 0, "os.replace": 1}


class EvidenceMismatch(WhetstoneError):
    """An evidence file is missing, torn, or edited; ``field`` names the exact path or field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{field}: {message}")
        self.field = field


class ReplayEffectError(RuntimeError):
    """Replay attempted an external effect."""


# Evidence links


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _link(root: Path, path: Path, *, prefix: bool = False) -> dict[str, Any]:
    data = path.read_bytes()
    return {"kind": "jsonl_prefix" if prefix else "file", "path": path.relative_to(root).as_posix(),
            "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def evidence_links(root: str | Path, *, extra: Sequence[str] = ()) -> list[dict[str, Any]]:
    """Every evidence file of a cohort run root (module docstring), in path order."""
    root = Path(root)
    names = [MANIFEST_FILE, "experiment.json", "grid.json", *extra]
    paths = [root / name for name in names if (root / name).is_file()]
    paths += sorted((root / "records").glob("pl_*.json")) + sorted((root / "grades").glob("pl_*.json"))
    links = [_link(root, path) for path in paths]
    prefixes = sorted((root / MODEL_CALLS_DIR).glob("*.jsonl")) if (root / MODEL_CALLS_DIR).is_dir() else []
    if (root / "grades" / "judge_calls.jsonl").is_file():
        prefixes.append(root / "grades" / "judge_calls.jsonl")
    links += [_link(root, path, prefix=True) for path in prefixes]
    return links


def write_evidence(root: str | Path, *, manifest_sha256: str, experiment_sha256: str, grid_sha256: str,
                   summary: Mapping[str, Any] | None = None, extra: Sequence[str] = ()) -> dict[str, Any]:
    """Write ``evidence.json`` (atomically) linking every evidence file; returns the evidence record."""
    from toolsmith.evaluation.runner import atomic_write_json

    root = Path(root)
    value = {"version": EVIDENCE_VERSION, "run_id": root.name, "whetstone_manifest_sha256": check_hash(manifest_sha256, "manifest"),
             "plumbline_experiment_sha256": check_hash(experiment_sha256, "experiment"),
             "grid_sha256": check_hash(grid_sha256, "grid"),
             "summary_sha256": canonical_hash(dict(summary)) if summary is not None else None,
             "links": evidence_links(root, extra=extra)}
    value["evidence_sha256"] = canonical_hash(value)
    atomic_write_json(root / EVIDENCE_FILE, value)
    return value


def verify_evidence(root: str | Path) -> dict[str, Any]:
    """Re-check ``evidence.json`` (module docstring); raises ``EvidenceMismatch`` at the exact path or field."""
    from plumbline.manifest import load_experiment_manifest

    from .manifest import load_manifest

    root = Path(root)
    try:
        value = strict_json_loads((root / EVIDENCE_FILE).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, StrictJSONError) as exc:
        raise EvidenceMismatch(EVIDENCE_FILE, f"unreadable ({type(exc).__name__})") from None
    body = {key: item for key, item in value.items() if key != "evidence_sha256"}
    if value.get("version") != EVIDENCE_VERSION or canonical_hash(body) != value.get("evidence_sha256"):
        raise EvidenceMismatch("evidence_sha256", "the evidence record was edited or has another version")
    for link in value["links"]:
        relative = link["path"]
        if relative.startswith("/") or ".." in relative.split("/"):
            raise EvidenceMismatch(relative, "a link escapes the run root")
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise EvidenceMismatch(relative, "a linked evidence file is missing")
        data = path.read_bytes()
        if link["kind"] == "file":
            if len(data) != link["bytes"] or hashlib.sha256(data).hexdigest() != link["sha256"]:
                raise EvidenceMismatch(relative, "a linked evidence file differs from its recorded hash")
        elif len(data) < link["bytes"] or hashlib.sha256(data[: link["bytes"]]).hexdigest() != link["sha256"]:
            raise EvidenceMismatch(relative, "an append-only evidence log was edited or truncated")
    manifest = load_manifest(root / MANIFEST_FILE)
    if manifest.sha256 != value["whetstone_manifest_sha256"]:
        raise EvidenceMismatch("whetstone_manifest_sha256", "the Whetstone manifest no longer hashes to the evidence")
    experiment = load_experiment_manifest(root / "experiment.json")
    if experiment.sha256 != value["plumbline_experiment_sha256"] or \
            manifest.plumbline.get("experiment_sha256") != experiment.sha256:
        raise EvidenceMismatch("plumbline_experiment_sha256", "the linked Plumbline experiment differs")
    return {"ok": True, "links": len(value["links"]), "evidence_sha256": value["evidence_sha256"]}


# Recorded model replies


_CALL_ID = re.compile(r"call_[0-9a-f]{24}")


def normalize_call_ids(prompt: str) -> str:
    """Toolsmith's generated tool-call ids replaced by their order of first appearance (``call_#0``, ...)."""
    seen: dict[str, str] = {}

    def label(match: re.Match[str]) -> str:
        return seen.setdefault(match.group(0), f"call_#{len(seen)}")

    return _CALL_ID.sub(label, prompt)


def request_sha256(prompt: str, settings: Mapping[str, Any]) -> str:
    """The canonical identity of one raw completion request: the prompt with generated tool-call ids normalized and
    the sampling settings (slot ids and timeouts are transport, not identity)."""
    kept = {key: value for key, value in settings.items() if key not in ("id_slot", "timeout")}
    text = normalize_call_ids(prompt)
    return canonical_hash({"prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "settings": kept})


class RecordedLlamaClient:
    """One episode's raw llama.cpp client with recorded replies served first (module docstring)."""

    def __init__(self, inner: Any, path: str | Path) -> None:
        self.inner = inner
        self.path = Path(path)
        self._lock = threading.Lock()
        self._recorded: dict[tuple[str, int], dict[str, Any]] = {}
        self._seen: dict[str, int] = {}
        self.served = 0
        self.live = 0
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    break  # a torn final line from a killed process: everything before it stays recorded
                self._recorded[(row["request_sha256"], row["occurrence"])] = row

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _next(self, key: str) -> tuple[int, dict[str, Any] | None]:
        with self._lock:
            occurrence = self._seen.get(key, 0)
            self._seen[key] = occurrence + 1
            return occurrence, self._recorded.get((key, occurrence))

    def _append(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(dict(row), sort_keys=True, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            self._recorded[(row["request_sha256"], row["occurrence"])] = dict(row)

    def complete(self, prompt: str, **settings: Any) -> dict[str, Any]:
        from toolsmith.backends import CompletionTruncatedError

        key = request_sha256(prompt, settings)
        occurrence, recorded = self._next(key)
        if recorded is not None:
            with self._lock:
                self.served += 1
            if recorded["truncated"]:
                raise CompletionTruncatedError(dict(recorded["response"]))
            return dict(recorded["response"])
        with self._lock:
            self.live += 1
        try:
            response = self.inner.complete(prompt, **settings)
        except CompletionTruncatedError as error:
            self._append({"request_sha256": key, "occurrence": occurrence, "truncated": True,
                          "response": dict(error.response)})
            raise
        self._append({"request_sha256": key, "occurrence": occurrence, "truncated": False, "response": dict(response)})
        return response

    def stream_complete(self, prompt: str, **settings: Any) -> Iterator[dict[str, Any]]:
        key = request_sha256(prompt, {**settings, "stream": True})
        occurrence, recorded = self._next(key)
        if recorded is not None:
            with self._lock:
                self.served += 1
            yield from (dict(event) for event in recorded["response"]["events"])
            return
        with self._lock:
            self.live += 1
        events = []
        for event in self.inner.stream_complete(prompt, **settings):
            events.append(dict(event))
            yield event
        self._append({"request_sha256": key, "occurrence": occurrence, "truncated": False,
                      "response": {"events": events}})


def read_model_calls(root: str | Path) -> dict[str, int]:
    """Recorded replies per episode (for summaries and resume checks)."""
    directory = Path(root) / MODEL_CALLS_DIR
    if not directory.is_dir():
        return {}
    return {path.stem: sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
            for path in sorted(directory.glob("*.jsonl"))}


# The no-effect audit


_DIR_FD_INDEX = {"os.remove": 1, "os.rmdir": 1, "os.mkdir": 2}


def _temporary(path: Any, dir_fd: Any = None) -> bool:
    """Whether ``path`` (relative to ``dir_fd`` when given) lies inside the system temporary directory."""
    if isinstance(path, int) or path is None:
        return False
    try:
        candidate = Path(os.fsdecode(path))
        if not candidate.is_absolute() and isinstance(dir_fd, int) and dir_fd >= 0:
            candidate = Path(os.readlink(f"/proc/self/fd/{dir_fd}")) / candidate
        resolved = candidate.resolve()
    except (TypeError, ValueError, OSError):
        return False
    roots = {Path(tempfile.gettempdir()).resolve()}
    return any(resolved == root or root in resolved.parents for root in roots)


class EffectAudit:
    """Counts and refuses external effects attempted on a replay thread (module docstring). One process hook,
    installed on first use; it inspects only threads named ``whetstone-replay``."""

    _installed = False
    _lock = threading.Lock()
    counts: dict[str, int] = {"writes": 0, "network": 0, "processes": 0, "persistent_memory": 0, "training": 0}
    events: list[str] = []

    @classmethod
    def install(cls) -> None:
        with cls._lock:
            if not cls._installed:
                sys.addaudithook(cls._hook)
                cls._installed = True

    @classmethod
    def _hook(cls, event: str, args: tuple[Any, ...]) -> None:
        if threading.current_thread().name != REPLAY_THREAD:
            return
        kind = None
        if event == "open":
            mode, flags = (args[1] if len(args) > 1 else None), (args[2] if len(args) > 2 else 0)
            writing = (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                mode is None and isinstance(flags, int) and bool(flags & _WRITE_FLAGS))
            if writing and not _temporary(args[0] if args else None):
                kind = "writes"
        elif event in _NETWORK_EVENTS:
            kind = "network"
        elif event in _PROCESS_EVENTS:
            kind = "processes"
        elif event in _PATH_WRITE_EVENTS:
            index = _PATH_WRITE_EVENTS[event]
            target = args[index] if len(args) > index else None
            fd_index = _DIR_FD_INDEX.get(event)
            dir_fd = args[fd_index] if fd_index is not None and len(args) > fd_index else None
            if not _temporary(target, dir_fd):
                kind = "writes"
        elif event == "sqlite3.connect":
            database = os.fsdecode(args[0]) if args and isinstance(args[0], (str, bytes, os.PathLike)) else ""
            read_only = database.startswith("file:") and "mode=ro" in database.partition("?")[2].split("&")
            if database not in (":memory:", "") and not read_only and not _temporary(database):
                kind = "persistent_memory"
        elif event == "import":
            name = str(args[0]) if args else ""
            if name.split(".", 1)[0] in TRAINING_MODULES:
                kind = "training"
        if kind is not None:
            cls.counts[kind] += 1
            if len(cls.events) < 64:
                cls.events.append(event)
            raise ReplayEffectError(f"replay refused an external effect: {event}")

    @classmethod
    def snapshot(cls) -> dict[str, int]:
        return dict(cls.counts)


def on_replay_thread(fn: Any, *args: Any, timeout: float | None = 600.0, **kwargs: Any) -> tuple[Any, dict[str, int]]:
    """Run ``fn`` on the audited replay thread; returns its value and the effect counts it attempted."""
    EffectAudit.install()
    result: dict[str, Any] = {}

    def target() -> None:
        try:
            result["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the caller's thread
            result["error"] = exc

    with EffectAudit._lock:
        before = EffectAudit.snapshot()
    thread = threading.Thread(target=target, name=REPLAY_THREAD, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError("replay did not finish within its timeout")
    after = EffectAudit.snapshot()
    effects = {key: after[key] - before.get(key, 0) for key in after}
    if "error" in result:
        error = result["error"]
        if isinstance(error, ReplayEffectError):
            return None, effects
        raise error
    return result.get("value"), effects


def replay_run(root: str | Path, suite: Any, *, grades: bool = True, evidence: bool = True) -> dict[str, Any]:
    """Re-derive one cohort run with no external effect (module docstring); never raises on a mismatch."""
    from plumbline.grading import GradeMismatch, replay_grades
    from plumbline.replay import ReplayMismatch, replay_queue

    root = Path(root)

    def work() -> dict[str, Any]:
        out: dict[str, Any] = {"queue": replay_queue(root, suite).as_dict()}
        if grades and (root / "grades").is_dir():
            try:
                out["grades"] = replay_grades(root, suite)
            except (ReplayMismatch, GradeMismatch, ValueError, OSError) as exc:
                out["grades"] = {"ok": False, "mismatches": [{"field": getattr(exc, "field", type(exc).__name__),
                                                              "error": str(exc)[:240]}]}
        if evidence and (root / EVIDENCE_FILE).is_file():
            try:
                out["evidence"] = verify_evidence(root)
            except EvidenceMismatch as exc:
                out["evidence"] = {"ok": False, "field": exc.field, "error": str(exc)[:240]}
        return out

    value, effects = on_replay_thread(work)
    if value is None:
        return {"ok": False, "effects": effects, "first_difference": "effect"}
    problems = []
    if not value["queue"].get("ok"):
        mismatches = value["queue"].get("mismatches") or [{}]
        problems.append(f"queue:{mismatches[0].get('field')}")
    if "grades" in value and not value["grades"].get("ok"):
        problems.append(f"grades:{(value['grades'].get('mismatches') or [{}])[0].get('field')}")
    if "evidence" in value and not value["evidence"].get("ok"):
        problems.append(f"evidence:{value['evidence'].get('field')}")
    if any(effects.values()):
        problems.append("effects")
    return {"ok": not problems, "first_difference": problems[0] if problems else None, "effects": effects, **value}


__all__ = [
    "EVIDENCE_FILE",
    "EffectAudit",
    "EvidenceMismatch",
    "MANIFEST_FILE",
    "MODEL_CALLS_DIR",
    "REPLAY_THREAD",
    "RecordedLlamaClient",
    "ReplayEffectError",
    "evidence_links",
    "on_replay_thread",
    "read_model_calls",
    "replay_run",
    "request_sha256",
    "verify_evidence",
    "write_evidence",
]
