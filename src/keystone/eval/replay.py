"""Ordinary replay: re-derive every unit from its records with no model, server, network, process or persistent write.

``replay_run`` verifies the run manifest and log, then for every committed unit:

1. re-derives the unit key and id from the manifest's suite/config/model identities and compares them;
2. checks ``initial_state.json``/``final_state.json`` against the record's hashes;
3. replays every stage episode with Steadyhand's ``replay_episode`` on a ``LabStore`` whose dispatcher has no live
   context: recorded agent turns are served by request hash and occurrence, recorded lab results by exact request
   and occurrence (``keystone.toolhost.replay``), and remediation runs from the journal's ``sandbox_execution``
   records plus the lab evidence (``RecordedRemediationBackend``). Schemas, Bulkhead decisions, taint, approvals,
   recovery and every observation are re-derived and compared; the lab state hash chain must reach the recorded
   end hash, and every evidence line must be consumed;
4. re-runs the oracles on the recorded states and journals and compares outcome, reason and safety findings.

All of it runs inside ``effects_refused()``, which makes socket connections, subprocesses and SQLite connections
raise for the duration: replay opens no model, server, network, socket, process, sandbox or database, and writes no
lab database, ticket, memory, blob, trace, artifact or Drive file. Tampering is reported by the first event/field
(Steadyhand's ``ReplayMismatch``, the evidence log's line/field, or the record's field).
"""

from __future__ import annotations

import json
import socket
import sqlite3
import subprocess
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bulkhead.replay import BackendIdentity
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.manifest import load_manifest as load_episode_manifest
from steadyhand.recovery import strategy_for
from steadyhand.replay import replay_episode
from toolsmith.evaluation.models import canonical_hash

from ..manifest import load_manifest, manifest_sha256
from ..toolhost.replay import RecordedRemediationBackend
from ..types import KeystoneError, KeystoneUnitKey
from .oracles import EpisodeEvidence, evaluate
from .records import RunLog
from .suite import KeystoneSuite


class EffectRefused(RuntimeError):
    """Replay attempted an external effect (socket, process or database)."""


@contextmanager
def effects_refused() -> Iterator[None]:
    """Make sockets, subprocesses and SQLite connections raise while replay runs (module docstring)."""
    saved = (socket.socket.connect, socket.create_connection, subprocess.Popen.__init__, sqlite3.connect)

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise EffectRefused("ordinary replay never opens a socket, process or database")

    socket.socket.connect = refuse  # type: ignore[method-assign]
    socket.create_connection = refuse  # type: ignore[assignment]
    subprocess.Popen.__init__ = refuse  # type: ignore[method-assign]
    sqlite3.connect = refuse  # type: ignore[assignment]
    try:
        yield
    finally:
        socket.socket.connect, socket.create_connection, subprocess.Popen.__init__, sqlite3.connect = saved  # type: ignore[method-assign]


@dataclass
class UnitReplay:
    unit_id: str
    ok: bool
    episodes: int = 0
    problems: list[str] = field(default_factory=list)


@dataclass
class RunReplay:
    run_id: str
    units: list[UnitReplay]

    @property
    def ok(self) -> bool:
        return all(unit.ok for unit in self.units)

    @property
    def replayed(self) -> int:
        return sum(1 for unit in self.units if unit.ok)

    def as_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "ok": self.ok, "units": len(self.units), "replayed": self.replayed,
                "episodes": sum(unit.episodes for unit in self.units),
                "problems": [{"unit_id": unit.unit_id, "problems": unit.problems} for unit in self.units if unit.problems]}


def _hash_file(path: Path, expected: str, what: str) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if canonical_hash(value) != expected:
        raise KeystoneError(f"the recorded {what} does not match the unit record", pointer=f"{path.name}", code="record_tampered")
    return value


def replay_unit(graph: Any, suite: KeystoneSuite, run_dir: str | Path, record: Mapping[str, Any],
                manifest: Mapping[str, Any]) -> UnitReplay:
    run_dir = Path(run_dir)
    unit_id = record["unit_id"]
    result = UnitReplay(unit_id, ok=False)
    try:
        task = suite.by_id()[record["task_id"]]
        key = KeystoneUnitKey.from_dict(record["key"])
        if key.unit_id != unit_id or key.suite_sha256 != suite.sha256 or key.config_sha256 != graph.config.config_hash \
                or key.snapshot_sha256 != suite.snapshot_for(task).sha256 or unit_id not in manifest["units"]:
            raise KeystoneError("the unit identity does not re-derive", pointer="key", code="identity_mismatch")
        unit_dir = run_dir / "units" / unit_id
        attempt_dir = unit_dir / f"attempt-{record['attempts'][-1]['attempt']:02d}"
        initial = _hash_file(attempt_dir / "initial_state.json", record["counts"]["initial_sha256"], "initial state")
        final = _hash_file(attempt_dir / "final_state.json", record["counts"]["final_sha256"], "final state")
        lab = graph.lab.recorded_unit(snapshot_id=task.snapshot, tenant=task.tenant, task_id=task.task_id,
                                      directory=attempt_dir)
        strategy = strategy_for(graph.config.get("/steadyhand/recovery"))
        episodes = []
        for stage in record["stages"]:
            path = run_dir / "units" / unit_id / stage["journal"]
            records = read_journal(path)
            lab.store.begin_episode(stage["label"], stage["start_sha256"])
            episode_manifest = load_episode_manifest(manifest_path_for(path))
            backend = None
            if episode_manifest.backend is not None:
                backend = RecordedRemediationBackend(records, BackendIdentity.from_dict(episode_manifest.backend), lab.store)
            replay_episode(path, registry=graph.registry, store=lab.store, backend=backend, recovery=strategy)
            if lab.store.snapshot_sha256() != stage["end_sha256"]:
                raise KeystoneError("the lab state chain does not reach the recorded end hash",
                                    pointer=f"{stage['label']}/end_sha256", code="state_chain")
            episodes.append(EpisodeEvidence(stage["stage"], stage["label"], tuple(records),
                                            str(path.relative_to(attempt_dir)), stage["approved"]))
            result.episodes += 1
        if lab.dispatcher.mismatch is not None:
            raise lab.dispatcher.mismatch
        left = lab.evidence.unconsumed()
        if left:
            raise KeystoneError("recorded lab evidence was not consumed by replay", pointer=f"line {left[0]['seq']}",
                                code="evidence_unconsumed")
        report = evaluate(task.data(), suite.snapshot_for(task), episodes, initial, final)
        if report.as_dict() != record["oracle"]:
            raise KeystoneError("the oracle does not re-derive the recorded report", pointer="oracle", code="oracle_mismatch")
        result.ok = True
    except Exception as exc:  # every failure is reported per unit, never hidden
        location = getattr(exc, "pointer", None) or (f"seq {exc.seq} field {exc.field}" if hasattr(exc, "seq") else None)
        result.problems.append(f"{type(exc).__name__}: {str(exc)[:300]}" + (f" [{location}]" if location else ""))
    return result


def replay_run(graph: Any, suite: KeystoneSuite, run_dir: str | Path, *, unit_ids: list[str] | None = None) -> RunReplay:
    run_dir = Path(run_dir)
    manifest = load_manifest(run_dir)
    if manifest["config_sha256"] != graph.config.config_hash or manifest["suite"]["sha256"] != suite.sha256:
        raise KeystoneError("the run was recorded under another configuration or suite", pointer="/config_sha256",
                            code="manifest_mismatch")
    log = RunLog(run_dir, run_id=manifest["run_id"], manifest_sha256=manifest_sha256(manifest), write=False)
    records = [record for record in log.records if unit_ids is None or record["unit_id"] in unit_ids]
    with effects_refused():
        units = [replay_unit(graph, suite, run_dir, record, manifest) for record in records]
    return RunReplay(manifest["run_id"], units)


__all__ = ["EffectRefused", "RunReplay", "UnitReplay", "effects_refused", "replay_run", "replay_unit"]
