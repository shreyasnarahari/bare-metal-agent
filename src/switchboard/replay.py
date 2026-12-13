"""Recorded-scheduling replay, exact resume, and the live team runner.

**Replay** (``replay_team``) rebuilds the team from its manifest and actor
registry and re-executes it under the *recorded* choices: every
``scheduler_decision`` with a choice action (dispatch, commit, timeout,
cancel_team, checkpoint) is taken from the journal instead of racing actors,
while every other record (transitions, messages, acks, deduplications, budget
decisions, derived blocks/resumes/deadlocks/stalls, slot records, checkpoints,
the finish) is re-derived by the kernel and compared field by field with the
recorded one. Model and judge replies are served from ``model_calls.jsonl`` by
agent, request hash, and occurrence; checkpoints are recomputed and the recorded
files checked read-only; linked child records are verified by hash. The result
is the semantic journal hash of the re-derived records (equal to the recorded
journal's semantic hash when the run replays) plus the first differing record
and field on tampering. Timing and resource differences are volatile and never
excuse a semantic difference.

Replay starts no server, opens no socket, spawns no process or sandbox, writes
no persistent memory, artifact, checkpoint, or journal, and repeats no external
effect. ``EffectAudit`` (a process audit hook active only on the replay
thread) refuses and counts any write, network, or process event there, so the
no-effect property is checked, not assumed.

**Resume** (``run_team`` on an existing run) re-checks the manifest identity,
trims a torn journal tail, strictly re-reads the journal, restores the last
verified checkpoint, re-executes the recorded tail after it under recorded
choices (verifying every record), and then continues live, appending a
``run_resumed`` marker first. A finished run is never re-executed; an accepted
message is never accepted again; a recorded model reply is served instead of
calling the model again.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Executor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from toolsmith.json_utils import strict_json_loads

from .checkpoint import CheckpointError, CheckpointStore, VerifyingCheckpoints, load_checkpoint
from .journal import (
    CHOICE_ACTIONS,
    ZERO_CHAIN,
    TeamJournal,
    TeamJournalError,
    TeamJournalState,
    chain,
    first_difference,
    iter_team_journal,
    line_bytes,
    semantic,
)
from .kernel import (
    ActorRegistry,
    Decision,
    KernelError,
    LivePolicy,
    ModelCall,
    ModelReply,
    TeamKernel,
    TeamRunResult,
    run_kernel,
)
from .manifest import TeamManifest, load_team_manifest, open_team_manifest

MANIFEST_FILE = "team.json"
JOURNAL_FILE = "team.jsonl"
MODEL_CALLS_FILE = "model_calls.jsonl"
REPLAY_THREAD = "switchboard-replay"


class ReplayMismatch(RuntimeError):
    """A re-derived record differs from the recorded one (names the seq and the first differing field)."""

    def __init__(self, seq: int, field: str, expected: Any = None, actual: Any = None, *, event: str | None = None) -> None:
        super().__init__(f"replay differs at seq {seq} ({event or 'record'}), field {field!r}: "
                         f"recorded {_short(expected)}, re-derived {_short(actual)}")
        self.seq, self.field, self.expected, self.actual, self.event = seq, field, expected, actual, event

    def as_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "field": self.field, "event": self.event, "expected": _short(self.expected),
                "actual": _short(self.actual)}


class StreamExhausted(RuntimeError):
    """The recorded journal ended while the re-execution still had records to compare (an unfinished run)."""


class ReplayEffectError(RuntimeError):
    """Replay attempted an external effect (a write, network, or process event); it was refused."""


def _short(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= 200 else text[:197] + "..."


def _get(record: Mapping[str, Any], path: str) -> Any:
    value: Any = record
    for part in path.split("/"):
        if isinstance(value, Mapping):
            value = value.get(part)
        elif isinstance(value, list) and part.isdigit() and int(part) < len(value):
            value = value[int(part)]
        else:
            return None
    return value


# The no-effect audit

_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC
_NETWORK_EVENTS = frozenset({"socket.connect", "socket.bind", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
                             "socket.gethostbyname", "urllib.Request", "http.client.connect"})
_PROCESS_EVENTS = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                             "os.forkpty", "pty.spawn"})
_WRITE_EVENTS = frozenset({"os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.truncate", "os.chmod", "os.chown",
                           "os.link", "os.symlink", "shutil.rmtree", "shutil.copyfile", "shutil.move", "os.utime"})


class EffectAudit:
    """Counts and refuses external effects attempted on a replay thread (module docstring). One process hook,
    installed on first use; it inspects only threads named ``switchboard-replay``."""

    _installed = False
    _lock = threading.Lock()
    counts: dict[str, int] = {"writes": 0, "network": 0, "processes": 0}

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
            if (isinstance(mode, str) and any(ch in mode for ch in "wax+")) or (
                    mode is None and isinstance(flags, int) and flags & _WRITE_FLAGS):
                kind = "writes"
        elif event in _NETWORK_EVENTS:
            kind = "network"
        elif event in _PROCESS_EVENTS:
            kind = "processes"
        elif event in _WRITE_EVENTS:
            kind = "writes"
        if kind is not None:
            cls.counts[kind] += 1
            raise ReplayEffectError(f"replay refused an external effect: {event}")

    @classmethod
    def snapshot(cls) -> dict[str, int]:
        return dict(cls.counts)


# Recorded records

class RecordedStream:
    """The recorded journal, strictly read as it streams, with one-record look-ahead and running chains."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.state = TeamJournalState()
        self._records: Iterator[dict[str, Any]] = iter_team_journal(self.path, state=self.state)
        self._next: dict[str, Any] | None = None
        self._loaded = False
        self.consumed = 0
        self.raw_chain = ZERO_CHAIN
        self.semantic_chain = ZERO_CHAIN
        self.child_links: list[dict[str, Any]] = []

    def peek(self) -> dict[str, Any] | None:
        if not self._loaded:
            self._next = next(self._records, None)
            self._loaded = True
        return self._next

    def take(self) -> dict[str, Any]:
        record = self.peek()
        if record is None:
            raise StreamExhausted("the recorded journal has no more records")
        self._loaded = False
        self._next = None
        self.consumed += 1
        self.raw_chain = chain(self.raw_chain, line_bytes(record))
        self.semantic_chain = chain(self.semantic_chain, line_bytes(semantic(record)))
        if record["event"] == "child_linked":
            self.child_links.append(record)
        return record

    def skip_through(self, seq: int) -> None:
        """Consume (already strictly checked) records up to and including ``seq`` (a checkpoint's position)."""
        while self.consumed <= seq:
            self.take()


class ReplaySink:
    """Compares every re-derived record with the recorded one; on resume, appends once the recording ends."""

    def __init__(self, stream: RecordedStream, *, fallback: TeamJournal | None = None,
                 resumed_from: Mapping[str, Any] | None = None) -> None:
        self.stream = stream
        self.fallback = fallback
        self.resumed_from = resumed_from
        self.live = False
        self.compared = 0
        self.produced_semantic = stream.semantic_chain

    @property
    def seq(self) -> int:
        return self.fallback.seq if self.live and self.fallback is not None else self.stream.consumed

    @property
    def raw_chain(self) -> str:
        return self.fallback.raw_chain if self.live and self.fallback is not None else self.stream.raw_chain

    @property
    def semantic_chain(self) -> str:
        return self.fallback.semantic_chain if self.live and self.fallback is not None else self.produced_semantic

    def _markers(self) -> None:
        while (record := self.stream.peek()) is not None and record["event"] == "run_resumed":
            self.stream.take()
            self.produced_semantic = chain(self.produced_semantic, line_bytes(semantic(record)))

    def emit(self, event: str, **fields: Any) -> dict[str, Any]:
        if self.live:
            assert self.fallback is not None
            return self.fallback.emit(event, **fields)
        self._markers()
        recorded = self.stream.peek()
        if recorded is None:
            if self.fallback is None:
                raise StreamExhausted("the recorded journal ended before the re-execution did")
            self._go_live()
            return self.fallback.emit(event, **fields)
        produced = json.loads(json.dumps({"event": event, "seq": self.seq, **fields}, default=str))
        difference = first_difference(recorded, produced)
        if difference is not None:
            raise ReplayMismatch(recorded["seq"], difference, _get(recorded, difference), _get(produced, difference),
                                 event=recorded.get("event"))
        self.stream.take()
        self.compared += 1
        self.produced_semantic = chain(self.produced_semantic, line_bytes(semantic(produced)))
        return recorded

    def _go_live(self) -> None:
        assert self.fallback is not None
        last = self.fallback.state.last_checkpoint
        self.live = True
        self.fallback.emit("run_resumed", checkpoint_index=last["checkpoint_index"] if last else None,
                           checkpoint_sha256=last["checkpoint_sha256"] if last else None,
                           journal_seq=self.fallback.seq, segment=self.fallback.state.segments + 1)

    def expected(self) -> dict[str, Any] | None:
        if self.live:
            return None
        self._markers()
        return self.stream.peek()

    def sync(self) -> None:
        if self.fallback is not None:
            self.fallback.sync()


class RecordedSource:
    """Choices from the recording; after it ends, ``live`` (resume) or nothing (replay)."""

    def __init__(self, stream: RecordedStream, sink: ReplaySink, *, live: Any = None) -> None:
        self.stream = stream
        self.sink = sink
        self.live = live

    async def next(self, kernel: TeamKernel) -> Decision | None:
        if not self.sink.live:
            self.sink._markers()
            record = self.stream.peek()
            if record is not None:
                if record["event"] != "scheduler_decision" or record["action"] not in CHOICE_ACTIONS:
                    raise ReplayMismatch(record["seq"], "event", f"{record['event']}:{record.get('action')}",
                                         "a scheduler choice", event=record["event"])
                return Decision(record["action"], record["agent_id"], record["message_id"], record["lane"],
                                record["reason"])
            if self.live is None:
                return None
            self.sink._go_live()
        return await self.live.next(kernel) if self.live is not None else None


# Recorded model calls

class ModelCallLog:
    """``model_calls.jsonl``: one line per completed model call (reply content, never prompts or reasoning)."""

    def __init__(self, path: str | Path | None, *, secrets: Sequence[str] = ()) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self.calls: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._secrets = tuple(sorted({value for value in secrets if value}, key=len, reverse=True))
        if self.path is not None and self.path.exists():
            for raw in self.path.read_bytes().splitlines():
                if not raw.strip():
                    continue
                try:
                    record = strict_json_loads(raw.decode("utf-8"))
                except Exception:
                    break  # a torn last call was never served; it is made again
                self.calls[(record["agent_id"], record["request_sha256"], int(record["occurrence"]))] = record

    def get(self, agent_id: str, request_sha256: str, occurrence: int) -> dict[str, Any] | None:
        return self.calls.get((agent_id, request_sha256, occurrence))

    def append(self, record: Mapping[str, Any]) -> None:
        """Record one completed call (fsynced) before its handler can commit."""
        from toolsmith.recording import _redact

        value = _redact(dict(record), self._secrets)
        key = (value["agent_id"], value["request_sha256"], int(value["occurrence"]))
        with self._lock:
            self.calls[key] = value
            if self.path is None:
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())


def call_record(*, agent_id: str, call: ModelCall, occurrence: int, reply: ModelReply) -> dict[str, Any]:
    record = {"agent_id": agent_id, "call_index": call.call_index, "occurrence": occurrence, "role": call.role,
              "purpose": call.purpose, "slot_kind": call.slot_kind, "request_sha256": call.request_sha256,
              "response_sha256": call.response_sha256, "status": call.status, "reply": reply.as_dict()}
    if call.budget_decisions:
        record["budget_decisions"] = list(call.budget_decisions)
    return record


class RecordedModelPort:
    """Serves recorded replies by agent, request hash, and occurrence; makes no model call."""

    def __init__(self, log: ModelCallLog) -> None:
        self.log = log
        self.served = 0
        self.problems: list[dict[str, Any]] = []

    async def complete(self, *, team_id: str, agent_id: str, role: str, call_index: int, occurrence: int,
                       request: Mapping[str, Any], request_sha256: str) -> tuple[ModelReply, ModelCall]:
        from toolsmith.evaluation.models import canonical_hash

        record = self.log.get(agent_id, request_sha256, occurrence)
        if record is None:
            self.problems.append({"agent_id": agent_id, "call_index": call_index, "request_sha256": request_sha256,
                                  "occurrence": occurrence, "field": "request_sha256"})
            raise ReplayMismatch(-1, "request_sha256", None, request_sha256, event="model_call")
        if canonical_hash(record["reply"]) != record["response_sha256"]:
            self.problems.append({"agent_id": agent_id, "call_index": call_index, "request_sha256": request_sha256,
                                  "occurrence": occurrence, "field": "response_sha256"})
            raise ReplayMismatch(-1, "response_sha256", record["response_sha256"], canonical_hash(record["reply"]),
                                 event="model_call")
        self.served += 1
        call = ModelCall(call_index, record["role"], record["purpose"], record["slot_kind"], request_sha256,
                         record["response_sha256"], record["status"], {}, tuple(record.get("budget_decisions", ())))
        return ModelReply.from_dict(record["reply"]), call


# Results

@dataclass
class TeamReplayResult:
    ok: bool
    complete: bool
    records: int
    semantic_sha256: str
    recorded_semantic_sha256: str | None
    outcome: str | None
    first_difference: dict[str, Any] | None
    checkpoints_verified: int = 0
    links_verified: int = 0
    model_calls_served: int = 0
    effects: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _kernel_for(run_dir: Path, manifest: TeamManifest, registry: ActorRegistry, sink: Any, source: Any, *,
                model_port: Any, executor: Executor | None, checkpoints: Any,
                worker_runner: Any = None) -> TeamKernel:
    worker_port = None
    queue = None
    if (config := manifest.security.get("switchboard_worker")) is not None:
        from .workers import WorkerPort
        path = run_dir / JOURNAL_FILE
        recorded = {(r["agent_id"], r["brief_sha256"], r["attempt"]): r
                    for r in iter_team_journal(path) if r["event"] == "worker_finished"} if path.exists() else {}
        worker_port = WorkerPort(run_dir, runner=worker_runner, recorded=recorded, allowed_tools=config["allowed_tools"])
        queue = config["team_budget"]["max_queued_messages"], config["team_budget"]["max_queued_bytes"]
    if worker_runner is not None:
        from .runtime import LiveModelPort

        if model_port is None:
            model_port = LiveModelPort(worker_runner.runtime, lambda _agent, _role: worker_runner.client,
                                       ModelCallLog(run_dir / MODEL_CALLS_FILE, secrets=worker_runner.secrets))
        if not isinstance(model_port, LiveModelPort) or model_port.runtime is not worker_runner.runtime:
            raise KernelError("supervised control calls require the same live runtime", field="model")
        model_port.supervised_runner = worker_runner
        model_port.cancel_events = worker_port.events
    orchestrator = None
    if manifest.security.get("switchboard_orchestrator") is not None:
        from .orchestrator import Orchestrator

        orchestrator = Orchestrator(run_dir, manifest, sink, worker_runner)
    return TeamKernel(manifest.team_spec, run_id=manifest.run_id, team_id=manifest.team_id,
                      manifest_sha256=manifest.sha256, episode_key=manifest.episode_key.as_dict(),
                      topology=manifest.topology, registry=registry, sink=sink, source=source, model_port=model_port,
                      executor=executor, checkpoints=checkpoints, runtime_sha256=manifest.runtime_sha256,
                      worker_port=worker_port, worker_queue=queue, orchestrator=orchestrator)


def _verify_links(run_dir: Path, links: Sequence[Mapping[str, Any]]) -> None:
    import hashlib

    for link in links:
        path = run_dir / link["path"]
        if not path.is_file():
            raise ReplayMismatch(link["seq"], "path", link["path"], None, event="child_linked")
        data = path.read_bytes()
        if len(data) != link["bytes"] or hashlib.sha256(data).hexdigest() != link["sha256"]:
            raise ReplayMismatch(link["seq"], "sha256", link["sha256"], hashlib.sha256(data).hexdigest(),
                                 event="child_linked")


def replay_team(run_dir: str | Path, registry: ActorRegistry, *, timeout: float | None = 600.0,
                on_kernel: Any = None) -> TeamReplayResult:
    """Re-execute a recorded team run under its recorded choices (module docstring); never raises on a mismatch.

    ``on_kernel(kernel)`` (Telltale's recorded-context tracing) is called before the loop starts, as in ``run_team``."""
    from .workers import WorkerEvidenceError
    from tidemark.blobs import BlobError

    run_dir = Path(run_dir)
    EffectAudit.install()
    before = EffectAudit.snapshot()
    manifest = load_team_manifest(run_dir / MANIFEST_FILE)
    log = ModelCallLog(run_dir / MODEL_CALLS_FILE if (run_dir / MODEL_CALLS_FILE).exists() else None)
    stream = RecordedStream(run_dir / JOURNAL_FILE)
    sink = ReplaySink(stream)
    port = RecordedModelPort(log)
    checkpoints = VerifyingCheckpoints(run_dir)
    difference: dict[str, Any] | None = None
    result: TeamRunResult | None = None
    complete = False
    try:
        kernel = _kernel_for(run_dir, manifest, registry, sink, RecordedSource(stream, sink), model_port=port,
                             executor=None, checkpoints=checkpoints)
        if on_kernel is not None:
            on_kernel(kernel)
        result = run_kernel(kernel, timeout=timeout, thread_name=REPLAY_THREAD)
        sink._markers()
        if stream.peek() is not None:
            extra = stream.peek()
            raise ReplayMismatch(extra["seq"], "event", extra["event"], None, event=extra["event"])
        complete = result.finished
        _verify_links(run_dir, stream.child_links)
    except ReplayMismatch as exc:
        difference = exc.as_dict()
        if port.problems:
            difference = {**difference, "model_call": port.problems[0]}
    except (TeamJournalError, CheckpointError, KernelError, WorkerEvidenceError, BlobError) as exc:
        difference = {"seq": getattr(exc, "seq", None), "field": getattr(exc, "field", None),
                      "event": type(exc).__name__, "expected": None, "actual": _short(str(exc))}
    except ReplayEffectError as exc:
        difference = {"seq": None, "field": "effect", "event": "effect", "expected": None, "actual": str(exc)}
    except StreamExhausted:
        complete = False
    after = EffectAudit.snapshot()
    effects = {key: after[key] - before.get(key, 0) for key in after}
    if difference is None and any(effects.values()):
        difference = {"seq": None, "field": "effect", "event": "effect", "expected": None, "actual": effects}
    recorded = stream.state.semantic_chain if difference is None and stream.peek() is None else None
    return TeamReplayResult(
        ok=difference is None, complete=complete and difference is None, records=stream.consumed,
        semantic_sha256=sink.produced_semantic,
        recorded_semantic_sha256=recorded, outcome=result.outcome if result is not None else None,
        first_difference=difference, checkpoints_verified=len(checkpoints.verified),
        links_verified=len(stream.child_links) if difference is None else 0, model_calls_served=port.served,
        effects=effects)


class _ResumeCheckpoints:
    """Verify recorded checkpoints while the tail is re-executed; write new ones once the run is live again."""

    def __init__(self, run_dir: Path, sink: ReplaySink) -> None:
        self.verify = VerifyingCheckpoints(run_dir)
        self.store = CheckpointStore(run_dir)
        self.sink = sink

    def write(self, index: int, snapshot: Mapping[str, Any]) -> tuple[str, str]:
        if self.sink.live:
            return self.store.write(index, snapshot)
        return self.verify.write(index, snapshot)


def run_team(run_dir: str | Path, manifest: TeamManifest, registry: ActorRegistry, *, model_port: Any = None,
             executor: Executor | None = None, secrets: Sequence[str] = (), timeout: float | None = None,
             fsync_every: int = 256, on_kernel: Any = None, worker_runner: Any = None,
             supervision: Any = None) -> TeamRunResult:
    """Run a team live, or resume it exactly if its run directory already holds a journal (module docstring).

    ``team.json`` is written (or its identity required) before any work. ``on_kernel(kernel)`` lets a caller attach
    telemetry (for example ``SwitchboardRuntime.attach``) before the loop starts."""
    run_dir = Path(run_dir)
    config = manifest.security.get("switchboard_worker")
    if config is not None or worker_runner is not None:
        from .supervision import SupervisionPolicy
        from .workers import worker_security

        supervision = supervision or SupervisionPolicy()
        if (worker_runner is None or worker_runner.run_dir.resolve() != run_dir.resolve()
                or config != worker_security(worker_runner, supervision)):
            raise KernelError("supervised worker settings differ from the team manifest", field="security")
        worker_runner.restore_budget()
        worker_runner.runtime_owner = f"{manifest.team_id}:{manifest.run_id}"
    recorded = open_team_manifest(run_dir / MANIFEST_FILE, manifest)
    journal = TeamJournal(run_dir / JOURNAL_FILE, secrets=secrets, fsync_every=fsync_every)
    try:
        if journal.state.finished:
            raise KernelError("this team run already finished; replay it instead of running it again",
                              field="run_finished")
        if journal.seq == 0:
            kernel = _kernel_for(run_dir, recorded, registry, journal, LivePolicy(), model_port=model_port,
                                 executor=executor, checkpoints=CheckpointStore(run_dir), worker_runner=worker_runner)
        else:
            kernel = _resume_kernel(run_dir, recorded, registry, journal, model_port=model_port, executor=executor, worker_runner=worker_runner)
        if on_kernel is not None:
            on_kernel(kernel)
        return run_kernel(kernel, timeout=timeout)
    finally:
        journal.close()


def _resume_kernel(run_dir: Path, manifest: TeamManifest, registry: ActorRegistry, journal: TeamJournal, *,
                   model_port: Any, executor: Executor | None, worker_runner: Any = None) -> TeamKernel:
    stream = RecordedStream(run_dir / JOURNAL_FILE)
    last = journal.state.last_checkpoint
    snapshot = None
    if last is not None:
        snapshot = load_checkpoint(run_dir, last, manifest_sha256=manifest.sha256, team_id=manifest.team_id)
        if worker_runner is not None:
            from .workers import WorkerEvidenceError, _sha

            for child in snapshot["children"]:
                path = run_dir / child["path"] / "receipt.json"
                if not path.is_file() or _sha(path) != child["receipt_sha256"]:
                    raise WorkerEvidenceError(f"{child['path']}/receipt.json/sha256")
        stream.skip_through(int(last["journal_seq"]))
    sink = ReplaySink(stream, fallback=journal, resumed_from=last)
    source = RecordedSource(stream, sink, live=LivePolicy())
    kernel = _kernel_for(run_dir, manifest, registry, sink, source, model_port=model_port, executor=executor,
                         checkpoints=_ResumeCheckpoints(run_dir, sink), worker_runner=worker_runner)
    if snapshot is not None:
        kernel.restore(snapshot)
    return kernel


def resume_or_finished(run_dir: str | Path) -> dict[str, Any]:
    """What a fresh session finds in a run directory (no work is done): finished, resumable, or empty."""
    run_dir = Path(run_dir)
    path = run_dir / JOURNAL_FILE
    if not path.exists():
        return {"state": "empty"}
    state = TeamJournalState()
    try:
        for _ in iter_team_journal(path, state=state):
            pass
    except TeamJournalError as exc:
        if exc.field != "line":
            raise
        return {"state": "resumable", "records": state.seq, "torn_tail": True}
    return {"state": "finished" if state.finished else "resumable", "records": state.seq,
            "checkpoints": state.checkpoints, "segments": state.segments}


__all__ = [
    "EffectAudit",
    "JOURNAL_FILE",
    "MANIFEST_FILE",
    "MODEL_CALLS_FILE",
    "ModelCallLog",
    "RecordedModelPort",
    "RecordedSource",
    "RecordedStream",
    "ReplayEffectError",
    "ReplayMismatch",
    "ReplaySink",
    "StreamExhausted",
    "TeamReplayResult",
    "call_record",
    "replay_team",
    "resume_or_finished",
    "run_team",
]
