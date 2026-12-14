"""``EpisodeRunner``: bounded parallel workers over the SQLite queue, fresh state, oracle and replay barriers, commits.

Layout of one experiment root (local SSD is authoritative)::

    experiment.json                  part 1 ExperimentManifest (exact on resume)
    grid.json                        ordered episodes, blocks, seeds, scope (exact on resume)
    queue/queue.sqlite               the active queue (WAL, local only) and its runner lock
    episodes/<episode_id>/aNN/       one directory per attempt: the mode's Waypoint run and record.json
    records/<episode_id>.json        published copy of each committed record (committed episodes only)
    checkpoints/                     queue backups and checkpoint.json (local summary checkpoint)

**One attempt.** A worker claims the next pending episode (the claim is
committed before any work), takes or builds its fresh environment, and runs it
through ``OwnSuiteAdapter`` in its own attempt directory, so no store, workspace,
journal, or claim survives from another attempt. Plumbline owns infrastructure
retries: each attempt runs the mode's existing runner with ``retries=0``, and an
infrastructure ending (Waypoint's infrastructure outcome, a connection,
timeout, 5xx-derived, OOM, or server-loss exception) ends the attempt and
returns the episode to ``pending`` under a new attempt id, up to
``max_attempts`` infrastructure or process-loss attempts; then it commits
``infrastructure_retries_exhausted``, which is excluded from agent-success
denominators but retained. A harness error (a configuration bug) ends its attempt
without consuming that budget and stops the runner. No SQLite transaction or
resource lock is held across a model or sandbox call.

**Barriers before commit.** The state oracle grades the unit from its records;
every attempt file and the record are fsynced; the record is replayed read-only
on the shared CPU pool (``plumbline.replay.verify_record_file``); only then does
one ``BEGIN IMMEDIATE`` transaction write the artifact index and events, set the
episode committed, and release the claim. The record is then published to
``records/`` and a checkpoint is requested.

**Crash and resume.** Holding the queue's runner lock proves any ``running``
attempt of another runner is stale. On start the runner republishes committed
records missing from ``records/``, then for each stale attempt: an in-memory
store or disposable sandbox (the own suite's only environments) is discarded
and the episode is repeated under a new attempt id; an environment that can
have external effects is adopted and committed ``unknown_effects`` (never
repeated, never called clean). An exact committed episode is never rerun. A
changed experiment, grid, model, task, condition, driver, or frozen shape is
refused before any claim (``ExperimentManifestMismatch``, ``GridMismatch``,
``QueueMismatch``).

**Evidence hook (Telltale, opt-in).** ``evidence_hook(root, spec, attempt, agent)``
returns extra ``LinkedRecord`` links (for example a trace's span file under the
run root) that are added to the record before the replay barrier and the commit,
so they are hashed and committed with it and never attached afterwards. ``None``
(the default) leaves every record exactly as before.

**Checkpoints.** ``Checkpointer`` writes a local summary checkpoint (an online
queue backup plus ``checkpoint.json``) after commits, off the worker threads,
and when a Drive directory is given copies every required artifact, then the
queue backup, then the manifest last, verifying each byte count and SHA-256
before marking that revision durable. An unfinished mirror is visible as lag.
Drain and verify happen only at phase boundaries (``drain``).

**Conditions (part 4).** ``prepare_run(..., conditions=ConditionPlan)`` expands
the grid with the plan's eligibility hook and writes ``conditions/validation.json``
and every non-clean resolved condition (``conditions/<episode_id>.json``) once,
exactly on resume, before any claim. A non-eligible resolved condition commits
``ineligible``, ``invalid_perturbation``, or ``invalid_paraphrase`` without any
model or tool call (excluded from agent denominators, retained with its id). An
eligible one runs through ``OwnSuiteAdapter`` with its ``ConditionedEpisode``; a
client that cannot apply a raw-model schedule commits
``condition_setup_failure`` (a harness failure, never an agent parse failure).
The record links the resolved condition, the validation table, the derived
suite, and the condition trace; the replay barrier re-derives all of them.
Deliberate tool and model faults are condition outcomes, never infrastructure.

``SimulatedCrash`` (a ``BaseException``) at the named ``CRASH_POINTS`` stands in
for a process kill in tests and the CPU gate: nothing is cleaned up.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.types import Environment, Outcome

from .adapters import AgentRunRecord, CaptureUnavailable, ModelBroker, OwnSuiteAdapter, capture_unit, environment_for
from .grid import EpisodeSpec, GridPlan, RunConfig, expand_grid, open_grid
from .manifest import episode_record_for, link_waypoint_run, open_experiment_manifest
from .oracles import StateOracle
from .queue import ArtifactRef, Claim, QueueError, SQLiteQueue, fsync_path, sha256_file
from .types import EpisodeRecord

RUNNER_VERSION = 1
DEFAULT_MAX_ATTEMPTS = 3
CRASH_POINTS = ("after_claim", "after_environment", "after_agent", "after_oracle", "after_record", "after_replay",
                "after_commit", "after_publish")
EFFECTS = ("in_memory", "disposable_sandbox", "external")
INFRASTRUCTURE_UNIT_OUTCOMES = (Outcome.INFRASTRUCTURE.value, Outcome.INFRASTRUCTURE_RETRIES_EXHAUSTED.value)
EXHAUSTED = "infrastructure_retries_exhausted"
UNKNOWN_EFFECTS = "unknown_effects"
QUEUE_PATH = Path("queue") / "queue.sqlite"


class SimulatedCrash(BaseException):
    """A stand-in for a process kill at a named boundary (tests and the CPU gate only). Nothing is cleaned up."""


class InfrastructureFault(RuntimeError):
    """A retryable infrastructure failure raised by a driver or fake server (connection, timeout, 5xx, OOM, loss)."""


class HarnessError(RuntimeError):
    """A non-infrastructure failure (configuration or harness bug): the runner stops; completed episodes are kept."""


class RunnerInterrupted(RuntimeError):
    """Too many attempts in a row ended on infrastructure; no new episode was claimed. Restart the server and resume."""


def is_infrastructure(exc: BaseException) -> bool:
    """Connection, timeout, OOM, server loss, Waypoint's ``RunInterrupted``, or an HTTP 5xx/transport error."""
    from waypoint.eval.react import RunInterrupted

    if isinstance(exc, (InfrastructureFault, ConnectionError, TimeoutError, MemoryError, RunInterrupted)):
        return True
    try:
        import httpx
    except ImportError:  # pragma: no cover - httpx is a declared dependency
        return False
    if isinstance(exc, httpx.TransportError):
        return True
    response = getattr(exc, "response", None)
    return isinstance(exc, httpx.HTTPStatusError) and response is not None and response.status_code >= 500


def own_suite_effects(task: Any) -> str:
    """The own suite's environments: a fresh in-memory mock store, or a disposable sandbox workspace."""
    return "in_memory" if task.environment == Environment.STORE.value else "disposable_sandbox"


def copy_verified(source: str | Path, destination: str | Path) -> dict[str, Any]:
    """Copy bytes atomically (temp, fsync, rename) and verify size and SHA-256 at the destination."""
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    expected = sha256_file(source)
    size = source.stat().st_size
    try:
        shutil.copyfile(source, temporary)
        fsync_path(temporary)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    actual = sha256_file(destination)
    if actual != expected or destination.stat().st_size != size:
        raise OSError(f"copy of {source.name} did not verify (size or SHA-256 differs)")
    return {"bytes": size, "sha256": actual}


def write_json_durably(path: Path, value: Mapping[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        fsync_path(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def fsync_tree(root: Path) -> None:
    """Flush every file and directory under ``root`` (journals, manifests, evidence) before the commit barrier."""
    if not root.exists():
        return
    for path in sorted(root.rglob("*")):
        if path.is_file() and not path.is_symlink():
            fsync_path(path)
    for path in sorted({item.parent for item in root.rglob("*")} | {root}):
        fsync_path(path)


def attempt_relative(episode_id: str, attempt: int) -> str:
    return f"episodes/{episode_id}/a{attempt:02d}"


@dataclass
class OpenRun:
    """What ``prepare_run`` opened: the recorded experiment, the grid, and the queue (not yet locked)."""

    root: Path
    experiment: Any
    grid: GridPlan
    queue: SQLiteQueue
    added: int


def prepare_run(root: str | Path, config: RunConfig, experiment: Any, suite: Any, *, frozen_sha256: str | None = None,
                secrets: Sequence[str] = (), conditions: Any = None) -> OpenRun:
    """Open (or create) the experiment manifest, grid, and queue exactly; enqueue every declared episode. With
    non-clean conditions, ``conditions`` (a ``ConditionPlan``; default: a plan that requires validation) resolves
    every episode and its resolved conditions are written before any claim."""
    root = Path(root)
    experiment = open_experiment_manifest(root / "experiment.json", experiment)
    conditioned = any(item.kind != "clean" for item in config.conditions)
    if conditioned and conditions is None:
        from .conditions import ConditionPlan

        conditions = ConditionPlan(suite)
    eligibility = conditions.eligibility if conditioned else None
    grid = open_grid(root / "grid.json", expand_grid(config, experiment, suite, frozen_sha256=frozen_sha256,
                                                     eligibility=eligibility))
    if conditioned:
        conditions.write_resolved(root, grid, experiment)
    queue = SQLiteQueue(root / QUEUE_PATH, experiment_sha256=experiment.sha256, grid_sha256=grid.sha256, secrets=secrets)
    try:
        added = queue.enqueue(grid.episodes)
    except BaseException:
        queue.close()
        raise
    return OpenRun(root, experiment, grid, queue, added)


@dataclass
class RunReport:
    """One ``EpisodeRunner.run`` call: what it committed, retried, recovered, and how long the phase took."""

    committed: list[dict[str, Any]] = field(default_factory=list)
    retried: list[dict[str, Any]] = field(default_factory=list)
    recovered: list[dict[str, Any]] = field(default_factory=list)
    republished: list[str] = field(default_factory=list)
    claims: int = 0
    wall_s: float = 0.0
    finished: bool = False
    interrupted: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {"committed": list(self.committed), "retried": list(self.retried), "recovered": list(self.recovered),
                "republished": list(self.republished), "claims": self.claims, "wall_s": round(self.wall_s, 3),
                "finished": self.finished, "interrupted": self.interrupted}


class Checkpointer:
    """Local summary checkpoints and asynchronous, verified Drive checkpoints (module docstring)."""

    def __init__(self, root: str | Path, queue: SQLiteQueue, *, drive_dir: str | Path | None = None,
                 submit: Callable[..., Future[Any]] | None = None, keep: int = 2) -> None:
        self.root = Path(root)
        self.queue = queue
        self.drive_dir = Path(drive_dir) if drive_dir is not None else None
        self.submit = submit
        self.keep = max(1, keep)
        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._dirty = False
        self._future: Future[Any] | None = None
        self._pending_since: float | None = None
        self._verified: dict[str, str] = {}  # relative path -> sha already verified on Drive
        self.errors: list[str] = []
        self.last: dict[str, Any] | None = None

    def lag(self) -> float:
        """Seconds since the oldest commit not yet covered by a durable (or, without Drive, local) checkpoint."""
        with self._lock:
            return round(time.monotonic() - self._pending_since, 3) if self._pending_since is not None else 0.0

    def request(self) -> None:
        """Ask for a checkpoint after a commit; coalesced, off the worker thread (on the I/O pool when given)."""
        with self._lock:
            if self._pending_since is None:
                self._pending_since = time.monotonic()
            self._dirty = True
            if self._future is not None and not self._future.done():
                return
            if self.submit is None:
                self._future = None
        if self.submit is None:
            self._loop()
            return
        from tidemark.scheduler import PREFETCH

        future = self.submit(self._loop, priority=PREFETCH)
        with self._lock:
            self._future = future

    def _loop(self) -> None:
        while True:
            with self._lock:
                if not self._dirty:
                    return
                self._dirty = False
            try:
                self.checkpoint()
            except Exception as exc:  # recorded; the run continues and the lag stays visible
                with self._lock:
                    self.errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")

    def checkpoint(self) -> dict[str, Any]:
        """One revision: online queue backup, local manifest, and (with Drive) verified copies, manifest last."""
        with self._run_lock:
            started = time.monotonic()
            directory = self.root / "checkpoints"
            revision = self.queue.next_revision()
            backup = self.queue.backup(directory / f"queue-r{revision:06d}.sqlite")
            committed = self.queue.committed()
            artifacts = [{"attempt_id": row["attempt_id"], "logical_name": item["logical_name"],
                          "relative_path": item["relative_path"], "sha256": item["sha256"], "bytes": item["bytes"],
                          "required": bool(item["required"])} for row in committed for item in row["artifacts"]]
            manifest = {
                "version": 1, "revision": revision, "experiment_sha256": self.queue.experiment_sha256,
                "grid_sha256": self.queue.grid_sha256,
                "queue_backup": {"relative_path": f"checkpoints/{Path(backup['path']).name}", "sha256": backup["sha256"],
                                 "bytes": backup["bytes"]},
                "files": [self._file_entry(name) for name in ("experiment.json", "grid.json")],
                "committed": len(committed), "artifacts": artifacts,
            }
            write_json_durably(directory / "checkpoint.json", manifest)
            local_sha = sha256_file(directory / "checkpoint.json")
            recorded = self.queue.record_checkpoint(local_manifest_sha256=local_sha, queue_backup_sha256=backup["sha256"])
            if recorded != revision:
                raise QueueError("checkpoint revisions raced; only one checkpointer may run per queue")
            self._prune(directory, "queue-r", revision)
            result: dict[str, Any] = {"revision": revision, "local": True, "durable": False, "committed": len(committed),
                                      "queue_backup_sha256": backup["sha256"], "drive": None}
            if self.drive_dir is not None:
                result["drive"] = self._mirror(revision, manifest, backup)
                result["durable"] = result["drive"]["durable"]
            covered = result["durable"] or self.drive_dir is None
            with self._lock:
                if covered and not self._dirty:
                    self._pending_since = None
            result["seconds"] = round(time.monotonic() - started, 3)
            self.last = result
            return result

    def _file_entry(self, name: str) -> dict[str, Any]:
        path = self.root / name
        return {"relative_path": name, "sha256": sha256_file(path), "bytes": path.stat().st_size}

    def _mirror(self, revision: int, manifest: Mapping[str, Any], backup: Mapping[str, Any]) -> dict[str, Any]:
        assert self.drive_dir is not None
        entries = [*manifest["files"], *({"relative_path": item["relative_path"], "sha256": item["sha256"],
                                          "bytes": item["bytes"]} for item in manifest["artifacts"]),
                   manifest["queue_backup"]]
        copied = 0
        for entry in entries:
            relative = entry["relative_path"]
            if self._verified.get(relative) == entry["sha256"]:
                continue
            source, target = self.root / relative, self.drive_dir / relative
            if sha256_file(source) != entry["sha256"]:
                raise OSError(f"{relative} changed since it was committed; the checkpoint is not durable")
            if target.is_file() and target.stat().st_size == entry["bytes"] and sha256_file(target) == entry["sha256"]:
                self._verified[relative] = entry["sha256"]  # already durable (an earlier session copied it)
                continue
            copied_entry = copy_verified(source, target)
            if copied_entry["sha256"] != entry["sha256"] or copied_entry["bytes"] != entry["bytes"]:
                raise OSError(f"{relative} did not verify on Drive")
            self._verified[relative] = entry["sha256"]
            copied += 1
        local_manifest = self.root / "checkpoints" / "checkpoint.json"
        drive_manifest = self.drive_dir / "checkpoints" / "checkpoint.json"
        verified = copy_verified(local_manifest, drive_manifest)  # the manifest last
        self.queue.mark_durable(revision, drive_manifest_sha256=verified["sha256"],
                                artifacts=[(item["attempt_id"], item["logical_name"]) for item in manifest["artifacts"]],
                                files=len(entries) + 1)
        self._prune(self.drive_dir / "checkpoints", "queue-r", revision)
        return {"durable": True, "revision": revision, "files": len(entries) + 1, "copied": copied,
                "manifest_sha256": verified["sha256"]}

    def _prune(self, directory: Path, prefix: str, revision: int) -> None:
        for path in sorted(directory.glob(f"{prefix}*.sqlite")):
            try:
                number = int(path.stem[len(prefix):])
            except ValueError:
                continue
            if number <= revision - self.keep:
                path.unlink(missing_ok=True)
                self._verified.pop(f"checkpoints/{path.name}", None)

    def drain(self, timeout: float | None = None) -> dict[str, Any]:
        """At a phase boundary: wait for queued checkpoints, then take a final one synchronously and report it."""
        with self._lock:
            future = self._future
        if future is not None:
            try:
                future.result(timeout=timeout)
            except Exception as exc:
                self.errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
        try:
            final = self.checkpoint()
        except Exception as exc:
            self.errors.append(f"{type(exc).__name__}: {str(exc)[:300]}")
            final = {"durable": False, "local": False}
        durable = bool(final.get("durable")) if self.drive_dir is not None else bool(final.get("local"))
        return {**final, "durable": durable, "lag_s": self.lag(), "errors": list(self.errors),
                "drive_dir_set": self.drive_dir is not None}


class EpisodeRunner:
    """Bounded parallel episode workers over one queue (module docstring)."""

    def __init__(self, open_run: OpenRun, suite: Any, *, mode_manifests: Mapping[str, Any],
                 broker_for: Callable[[EpisodeSpec], ModelBroker], runtime: Any = None, workers: int | None = None,
                 backend: Any = None, max_attempts: int = DEFAULT_MAX_ATTEMPTS, abort_limit: int | None = None,
                 effects: Callable[[Any], str] = own_suite_effects, checkpointer: Checkpointer | None = None,
                 crash: Callable[[str, EpisodeSpec], None] | None = None, context_factory: Any = None,
                 oracle: StateOracle | None = None, log: Callable[[str], None] | None = None,
                 conditions: Any = None, evidence_hook: Callable[..., Sequence[Any]] | None = None) -> None:
        if max_attempts < 1 or max_attempts > 20:
            raise ValueError("max_attempts must be in [1, 20]")
        self.run_state = open_run
        self.root = open_run.root
        self.experiment = open_run.experiment
        self.grid = open_run.grid
        self.queue = open_run.queue
        self.suite = suite
        self.tasks = suite.by_id()
        modes = {spec.mode for spec in self.grid.episodes}
        missing = sorted(modes - set(mode_manifests))
        if missing:
            raise ValueError(f"no Waypoint run manifest for declared modes {missing}")
        self.mode_manifests = dict(mode_manifests)
        self.broker_for = broker_for
        self.runtime = runtime
        plan_workers = runtime.plan.workers if runtime is not None else 1
        self.workers = int(workers or plan_workers)
        if self.workers < 1:
            raise ValueError("workers must be positive")
        self.backend = backend
        self.max_attempts = max_attempts
        self.abort_limit = abort_limit or max(4, 2 * self.workers)
        self.effects = effects
        self.checkpointer = checkpointer
        self.crash = crash
        self.context_factory = context_factory
        self.oracle = oracle or StateOracle()
        self.log = log or (lambda message: None)
        self.conditions = conditions
        self.evidence_hook = evidence_hook
        if self.conditions is None and any(spec.condition.kind != "clean" for spec in self.grid.episodes):
            from .conditions import ConditionPlan

            self.conditions = ConditionPlan.from_root(self.root, suite)
        self._phase: dict[str, str] = {}
        self._phase_lock = threading.Lock()
        self._ready_since = time.monotonic()
        self._stop = threading.Event()
        if runtime is not None:
            runtime.add_counts("plumbline_queue", self.sample_counts)

    # Lifecycle

    def __enter__(self) -> EpisodeRunner:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.queue.close()

    def cancel(self) -> None:
        """Stop claiming new episodes; in-flight episodes finish at their safe boundary (the episode's end)."""
        self._stop.set()

    def _crash(self, point: str, spec: EpisodeSpec) -> None:
        if self.crash is not None:
            self.crash(point, spec)

    def _set_phase(self, episode_id: str, phase: str | None) -> None:
        with self._phase_lock:
            if phase is None:
                self._phase.pop(episode_id, None)
            else:
                self._phase[episode_id] = phase

    def sample_counts(self) -> dict[str, Any]:
        """Queue depth, running and grading episodes, oldest ready wait, claims, and checkpoint lag (sampler)."""
        try:
            counts = self.queue.counts()
        except Exception:  # a closed queue between phases
            return {}
        with self._phase_lock:
            phases = list(self._phase.values())
        ready = counts["episodes"]["pending"]
        return {"queue_ready": ready, "queue_running": sum(1 for phase in phases if phase == "running"),
                "queue_grading": sum(1 for phase in phases if phase == "grading"),
                "queue_committed": counts["episodes"]["committed"], "claims_active": counts["claims_active"],
                "queue_oldest_ready_s": round(time.monotonic() - self._ready_since, 3) if ready else 0.0,
                "plumbline_drive_lag_s": self.checkpointer.lag() if self.checkpointer is not None else None}

    # Recovery

    def recover(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Republish committed records, then resolve every stale attempt (module docstring)."""
        republished = self.republish()
        recovered = []
        for stale in self.queue.stale_attempts():
            spec = self.queue.spec(stale["episode_id"])
            task = self.tasks[spec.task_id]
            effects = self.effects(task)
            if effects in ("in_memory", "disposable_sandbox"):
                self._discard_environment(spec, stale["attempt"])
                self.queue.abandon(stale["attempt_id"], reason_code="process_lost",
                                   evidence={"effects": effects, "environment": "discarded", "proof": stale["proof"]})
                recovered.append({**stale, "resolution": "repeat_under_new_attempt", "effects": effects})
            else:
                claim = self.queue.adopt(stale["attempt_id"])
                self._commit_unknown_effects(claim, effects, reason="interrupted_with_possible_external_effects",
                                             proof=stale["proof"])
                recovered.append({**stale, "resolution": UNKNOWN_EFFECTS, "effects": effects})
        return recovered, republished

    def _discard_environment(self, spec: EpisodeSpec, attempt: int) -> None:
        """A killed attempt's in-memory store died with its process; a sandbox workspace is removed by the backend
        before the next attempt seeds it (Waypoint cleans a seeded-but-unstarted workspace). The attempt directory
        stays as unreferenced evidence; nothing in it is reused."""
        marker = self.root / attempt_relative(spec.episode_id, attempt) / "ABANDONED"
        if marker.parent.exists():
            marker.write_text("process_lost: discarded; never reused\n", encoding="utf-8")

    def republish(self) -> list[str]:
        """Copy every committed record missing (or different) in ``records/`` from its committed attempt."""
        republished = []
        for row in self.queue.committed():
            record = next((item for item in row["artifacts"] if item["logical_name"] == "record"), None)
            if record is None:
                continue
            target = self.root / "records" / f"{row['episode_id']}.json"
            if target.is_file() and sha256_file(target) == record["sha256"]:
                continue
            source = self.root / record["relative_path"]
            if sha256_file(source) != record["sha256"]:
                raise QueueError(f"the committed record of {row['episode_id']} changed on disk; refusing to publish it")
            copy_verified(source, target)
            republished.append(row["episode_id"])
        return republished

    # Running

    def run(self, *, only: Collection[str] | None = None,
            before_claim: Callable[[str], None] | None = None) -> RunReport:
        """Claim and run pending episodes (restricted to ``only``) on ``workers`` threads until none is left."""
        report = RunReport()
        started = time.monotonic()
        if only is not None:
            self.grid.select(only)  # refuses unknown ids
            only = set(only)
        self.queue.lock()
        report.recovered, report.republished = self.recover()
        self.queue.start_run(run_id=self.experiment.run_id, recovered=[item["attempt_id"] for item in report.recovered])
        self._ready_since = time.monotonic()
        in_flight: dict[Future[dict[str, Any]], Claim] = {}
        error: BaseException | None = None
        in_a_row = 0
        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="plumbline-episode") as pool:
            while True:
                while error is None and not self._stop.is_set() and len(in_flight) < self.workers:
                    allowed = only
                    if before_claim is not None:
                        # No claim or SQLite transaction is held while waiting for an arrival.
                        allowed = self.queue.pending_ids(1, only=only)
                        if not allowed:
                            break
                        before_claim(allowed[0])
                        if self._stop.is_set():
                            break
                    claim = self.queue.claim(only=allowed, attempt_dir=attempt_relative)
                    if claim is None:
                        break
                    report.claims += 1
                    self._set_phase(claim.episode_id, "running")
                    in_flight[pool.submit(self._execute, claim)] = claim
                    self._prefetch(only)
                if not in_flight:
                    break
                done, _ = wait(list(in_flight), return_when=FIRST_COMPLETED)
                for future in done:
                    claim = in_flight.pop(future)
                    self._set_phase(claim.episode_id, None)
                    try:
                        outcome = future.result()
                    except BaseException as exc:  # the first error stops claiming; in-flight episodes finish
                        error = error or exc
                        continue
                    (report.committed if outcome["committed"] else report.retried).append(outcome)
                    in_a_row = in_a_row + 1 if outcome.get("infrastructure") else 0
                    if in_a_row >= self.abort_limit:
                        report.interrupted = True
                        self._stop.set()
                    self._ready_since = time.monotonic()
        report.wall_s = time.monotonic() - started
        if error is not None:
            raise error
        self.queue.finish_run(run_id=self.experiment.run_id)
        states = self.queue.counts()["episodes"]
        report.finished = states["pending"] == 0 and states["claimed"] == 0
        if report.interrupted:
            raise RunnerInterrupted(f"{in_a_row} attempts in a row ended on infrastructure; no new episode was claimed. "
                                    "Restart llama-server and run again: committed episodes are kept.")
        return report

    def _prefetch(self, only: Collection[str] | None) -> None:
        if self.runtime is None or self.runtime.prefetcher.depth == 0:
            return
        for episode_id in self._pending_ids(self.runtime.prefetcher.depth, only):
            spec = self.grid.spec(episode_id)
            self.runtime.prefetcher.offer(episode_id, lambda spec=spec: self._prepare(spec), self._prepared_size)

    def _pending_ids(self, limit: int, only: Collection[str] | None) -> list[str]:
        return self.queue.pending_ids(limit, only=only)

    def _prepare(self, spec: EpisodeSpec) -> tuple[Any, Any]:
        task = self.tasks[spec.task_id]
        environment = environment_for(self.suite, task, self.backend)
        return environment, environment.reset(task, spec.seed)

    @staticmethod
    def _prepared_size(prepared: tuple[Any, Any]) -> int:
        snapshot = prepared[1]
        return len(snapshot.payload.encode("utf-8")) + sum(len(data) for data in snapshot.blobs.values())

    def _environment(self, spec: EpisodeSpec) -> tuple[Any, Any]:
        prepared = self.runtime.prefetcher.take(spec.episode_id) if self.runtime is not None else None
        return prepared if prepared is not None else self._prepare(spec)

    def _execute(self, claim: Claim) -> dict[str, Any]:
        spec = claim.episode
        task = self.tasks[spec.task_id]
        effects = self.effects(task)
        if self._budget_used(claim) >= self.max_attempts:
            return self._commit_exhausted(claim, None, reason="attempts_exhausted_before_start")
        self._crash("after_claim", spec)
        attempt_dir = self.root / attempt_relative(spec.episode_id, claim.attempt)
        conditioned = None
        broker = replace(self.broker_for(spec), retries=0)  # Plumbline owns infrastructure retries
        if spec.condition.kind != "clean":
            from .conditions import ConditionedEpisode, read_resolved

            resolved = read_resolved(self.root, spec.episode_id)
            if not resolved.eligible:
                return self._commit_condition(claim, resolved, None)
            conditioned = ConditionedEpisode.prepare(self.suite, resolved, attempt_dir,
                                                     suites_dir=self.root / "conditions" / "suites")
            factory = broker.react_client_factory if spec.mode == "react" else None
            problem = conditioned.setup_problem(factory) if spec.eligible else None
            if problem is not None:
                return self._commit_condition(claim, resolved, conditioned, setup_problem=problem)
        environment, initial = self._environment(spec)
        self.queue.event(claim, "environment_ready", kind=initial.kind, initial_state_sha256=initial.sha256,
                         effects=effects, attempt=claim.attempt)
        self._crash("after_environment", spec)
        adapter = OwnSuiteAdapter(self.suite, manifests={spec.mode: self.mode_manifests[spec.mode]}, run_root=attempt_dir,
                                  backend=self.backend, condition=conditioned)
        try:
            agent = adapter.run(spec.key, environment, broker)
        except Exception as exc:
            if effects == "external":
                return self._commit_unknown_effects(claim, effects, reason=f"exception:{type(exc).__name__}")
            if is_infrastructure(exc):
                return self._infrastructure(claim, None, f"exception:{type(exc).__name__}", str(exc))
            self.queue.retry(claim, outcome="harness_error", reason_code=f"exception:{type(exc).__name__}",
                             evidence={"error": str(exc)[:500]})
            raise HarnessError(f"{spec.episode_id} ({spec.task_id}/{spec.mode}): {type(exc).__name__}: {exc}") from exc
        agent = replace(agent, run_dir=f"{attempt_relative(spec.episode_id, claim.attempt)}/{agent.run_dir}")
        if conditioned is not None:
            conditioned.write_traces()
        unit = agent.unit_result()
        self.queue.event(claim, "agent_finished", outcome=agent.outcome, reason_code=agent.reason_code,
                         unit_result_sha256=unit.result_sha256, model_calls=unit.model_calls)
        self._crash("after_agent", spec)
        if agent.outcome in INFRASTRUCTURE_UNIT_OUTCOMES:
            return self._infrastructure(claim, agent, agent.reason_code or agent.outcome, None)
        self._set_phase(spec.episode_id, "grading")
        result = self._grade(agent, source=conditioned.source if conditioned is not None else None)
        self.queue.event(claim, "oracle_finished", passed=result.passed if result is not None else None,
                         oracle=result is not None)
        self._crash("after_oracle", spec)
        links = link_waypoint_run(self.root, self.root / agent.run_dir)
        if conditioned is not None:
            links += conditioned.links(self.root)
        if self.evidence_hook is not None:
            links += list(self.evidence_hook(self.root, spec, claim.attempt, agent))
        record = episode_record_for(self.experiment, agent, result, links, condition_id=spec.key.condition_id)
        return self._commit_record(claim, record, agent=agent, oracle_passed=result.passed if result is not None else None)

    def _commit_condition(self, claim: Claim, resolved: Any, conditioned: Any, *,
                          setup_problem: str | None = None) -> dict[str, Any]:
        """Commit a condition that cannot run: ``ineligible``, an invalid variant, or a setup failure (no model call)."""
        from .conditions import INELIGIBLE_STATUS, INVALID_STATUSES, PARAPHRASES_FILE, SETUP_FAILURE, VALIDATION_FILE
        from .manifest import link_file

        spec = claim.episode
        if setup_problem is not None:
            status, reason = SETUP_FAILURE, f"condition_setup:{setup_problem}"
        else:
            head = resolved.applicability.split(":", 1)[0]
            status, reason = INVALID_STATUSES.get(head, INELIGIBLE_STATUS), resolved.applicability
        links = [link_file(self.root, self.root / "conditions" / f"{spec.episode_id}.json")]
        for name in (VALIDATION_FILE, PARAPHRASES_FILE):
            if (self.root / name).is_file():
                links.append(link_file(self.root, self.root / name))
        record = EpisodeRecord(self.experiment.run_id, spec.episode_id, spec.key.as_dict(), self.experiment.evidence_class,
                               None, status, None, None, tuple(links), self.experiment.sha256)
        return self._commit_record(claim, record, agent=None, oracle_passed=None, reason=reason,
                                   extra={"condition": resolved.condition_id, "variant_id": resolved.variant_id,
                                          "applicability": resolved.applicability})

    def _grade(self, agent: AgentRunRecord, *, source: Any = None) -> Any:
        from waypoint.manifest import load_run_manifest

        run_dir = self.root / agent.run_dir
        try:
            capture = capture_unit(self.suite, run_dir, agent.unit_result(), load_run_manifest(run_dir / "manifest.json"),
                                   context_factory=self.context_factory, source=source)
        except CaptureUnavailable:
            return None
        task = self.tasks[agent.task_id]
        return self.oracle.grade(task, capture.before, capture.after, capture.view, episode_id=agent.episode_id)

    def _budget_used(self, claim: Claim) -> int:
        """Earlier attempts of this episode that count against the infrastructure budget (infrastructure endings and
        process losses; a harness error is a configuration bug, never an infrastructure attempt)."""
        return sum(1 for item in self.queue.attempts(claim.episode_id) if item["attempt"] < claim.attempt
                   and (item["state"] == "abandoned" or (item["state"] == "failed" and item["outcome"] == "infrastructure")))

    def _infrastructure(self, claim: Claim, agent: AgentRunRecord | None, reason: str, detail: str | None) -> dict[str, Any]:
        if self._budget_used(claim) + 1 >= self.max_attempts:
            return self._commit_exhausted(claim, agent, reason=reason, detail=detail)
        self.queue.retry(claim, outcome="infrastructure", reason_code=reason,
                         evidence={"detail": (detail or "")[:500], "unit_outcome": agent.outcome if agent else None})
        self.log(f"{claim.episode_id} attempt {claim.attempt}: infrastructure ({reason}); retrying under a new attempt id")
        return {"episode_id": claim.episode_id, "attempt": claim.attempt, "committed": False, "infrastructure": True,
                "reason_code": reason}

    def _commit_exhausted(self, claim: Claim, agent: AgentRunRecord | None, *, reason: str,
                          detail: str | None = None) -> dict[str, Any]:
        spec = claim.episode
        if agent is not None and agent.outcome == EXHAUSTED:
            links = link_waypoint_run(self.root, self.root / agent.run_dir) + self._condition_links(spec, claim.attempt)
            record = episode_record_for(self.experiment, agent, None, links, condition_id=spec.key.condition_id)
        else:
            record = EpisodeRecord(self.experiment.run_id, spec.episode_id, spec.key.as_dict(),
                                   self.experiment.evidence_class, None, EXHAUSTED, None, None,
                                   tuple(self._condition_links(spec, None)), self.experiment.sha256)
        outcome = self._commit_record(claim, record, agent=agent, oracle_passed=None, reason=reason, detail=detail)
        return {**outcome, "infrastructure": True}

    def _commit_unknown_effects(self, claim: Claim, effects: str, *, reason: str,
                                proof: Mapping[str, Any] | None = None) -> dict[str, Any]:
        spec = claim.episode
        attempt_dir = self.root / attempt_relative(spec.episode_id, claim.attempt)
        links = []
        for run_dir in sorted(path for path in attempt_dir.iterdir() if path.is_dir() and path.name != "condition") \
                if attempt_dir.is_dir() else []:
            links += link_waypoint_run(self.root, run_dir)
        links += self._condition_links(spec, None)
        record = EpisodeRecord(self.experiment.run_id, spec.episode_id, spec.key.as_dict(), self.experiment.evidence_class,
                               None, UNKNOWN_EFFECTS, None, None, tuple(links), self.experiment.sha256)
        return self._commit_record(claim, record, agent=None, oracle_passed=None, reason=reason,
                                   detail=None, extra={"effects": effects, "proof": dict(proof or {})})

    def _condition_links(self, spec: EpisodeSpec, attempt: int | None) -> list[Any]:
        """A non-clean episode's resolved condition and validation table (and, for a run attempt, its derived suite and
        trace), so every record of a condition episode re-derives its condition at replay."""
        from .conditions import PARAPHRASES_FILE, VALIDATION_FILE
        from .manifest import link_file

        if spec.condition.kind == "clean":
            return []
        links = [link_file(self.root, self.root / "conditions" / f"{spec.episode_id}.json")]
        for name in (VALIDATION_FILE, PARAPHRASES_FILE):
            if (self.root / name).is_file():
                links.append(link_file(self.root, self.root / name))
        if attempt is not None:
            from .conditions import changes_task, derived_source, read_resolved

            resolved = read_resolved(self.root, spec.episode_id)
            if changes_task(resolved):
                source = derived_source(self.suite, resolved, self.root / "conditions" / "suites")
                links.append(link_file(self.root, Path(source.path)))
            path = self.root / attempt_relative(spec.episode_id, attempt) / "condition" / "trace.json"
            if path.is_file():
                links.append(link_file(self.root, path))
        return links

    def _commit_record(self, claim: Claim, record: EpisodeRecord, *, agent: AgentRunRecord | None,
                       oracle_passed: bool | None, reason: str | None = None, detail: str | None = None,
                       extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        from .replay import verify_record_file

        spec = claim.episode
        relative = attempt_relative(spec.episode_id, claim.attempt)
        attempt_dir = self.root / relative
        attempt_dir.mkdir(parents=True, exist_ok=True)
        fsync_tree(attempt_dir)
        record_path = attempt_dir / "record.json"
        write_json_durably(record_path, {**record.as_dict(), "record_sha256": record.record_sha256})
        self._crash("after_record", spec)
        arguments = (str(self.root), str(record_path), suite_index(self.suite))
        if self.runtime is not None:
            verified = self.runtime.submit_cpu(verify_record_file, *arguments).result()
        else:
            verified = verify_record_file(*arguments)
        replay_sha = canonical_hash({"record_sha256": record.record_sha256, "status": verified["status"],
                                     "replayed": verified["replayed"]})
        self.queue.event(claim, "replay_verified", record_sha256=record.record_sha256, replay_sha256=replay_sha,
                         replayed=verified["replayed"])
        self._crash("after_replay", spec)
        artifacts = [ArtifactRef("record", f"{relative}/record.json", sha256_file(record_path), record_path.stat().st_size)]
        for link in record.links:
            path = self.root / link.path
            artifacts.append(ArtifactRef(f"link:{link.path}", link.path, sha256_file(path), path.stat().st_size))
        unit = agent.unit_result() if agent is not None else None
        evidence = {"oracle_passed": oracle_passed, "eligible": spec.eligible, "declared_reason": spec.declared_reason,
                    "task_id": spec.task_id, "mode": spec.mode, "trial": spec.trial, "seed": spec.seed,
                    "model_calls": unit.model_calls if unit is not None else None,
                    "unit_result_sha256": unit.result_sha256 if unit is not None else None,
                    "detail": (detail or "")[:500] or None, **dict(extra or {})}
        outcome = agent.outcome if agent is not None else record.status
        reason_code = reason if reason is not None else (agent.reason_code if agent is not None else None)
        if self.evidence_hook is not None:
            linked = [link for link in record.links if link.path.endswith("/telltale-summary.json")]
            if len(linked) == 1:
                evidence["telltale"] = {"path": linked[0].path, "sha256": linked[0].sha256, "bytes": linked[0].bytes}
        self.queue.commit(claim, status=record.status, outcome=outcome, reason_code=reason_code,
                          result_sha256=record.record_sha256, artifacts=artifacts, evidence=evidence,
                          journal_sha256=unit.journal_sha256 if unit is not None else None,
                          child_manifest_sha256=unit.child_manifest_sha256 if unit is not None else None,
                          replay_sha256=replay_sha)
        self._crash("after_commit", spec)
        copy_verified(record_path, self.root / "records" / f"{spec.episode_id}.json")
        self._crash("after_publish", spec)
        if self.checkpointer is not None:
            self.checkpointer.request()
        return {"episode_id": spec.episode_id, "task_id": spec.task_id, "mode": spec.mode, "trial": spec.trial,
                "attempt": claim.attempt, "committed": True, "status": record.status, "outcome": outcome,
                "reason_code": reason_code, "oracle_passed": oracle_passed,
                "infrastructure": record.status == EXHAUSTED}


def suite_index(suite: Any) -> str:
    """The suite's index as an absolute path (picklable identity for the CPU-pool replay worker)."""
    from .suite import ROOT

    path = Path(suite.path)
    return str(path if path.is_absolute() else ROOT / path)


def load_record(path: str | Path) -> EpisodeRecord:
    return EpisodeRecord.from_dict(strict_json_loads(Path(path).read_text(encoding="utf-8")))


def iter_specs(grid: GridPlan, only: Iterable[str] | None = None) -> list[EpisodeSpec]:
    return grid.select(only)


__all__ = [
    "CRASH_POINTS",
    "Checkpointer",
    "DEFAULT_MAX_ATTEMPTS",
    "EFFECTS",
    "EXHAUSTED",
    "EpisodeRunner",
    "HarnessError",
    "InfrastructureFault",
    "OpenRun",
    "QUEUE_PATH",
    "RUNNER_VERSION",
    "RunReport",
    "RunnerInterrupted",
    "SimulatedCrash",
    "UNKNOWN_EFFECTS",
    "attempt_relative",
    "copy_verified",
    "fsync_tree",
    "is_infrastructure",
    "iter_specs",
    "load_record",
    "own_suite_effects",
    "prepare_run",
    "suite_index",
    "write_json_durably",
]
