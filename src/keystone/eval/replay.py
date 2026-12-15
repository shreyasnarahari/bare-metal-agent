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


def read_run_records(run_dir: str | Path) -> list[dict[str, Any]]:
    """A run's committed unit records, read-only (the log's hashes and checkpoint prefix are verified)."""
    manifest = load_manifest(run_dir)
    return list(RunLog(run_dir, run_id=manifest["run_id"], manifest_sha256=manifest_sha256(manifest), write=False).records)


def _compare(found: Any, recorded: Any, where: str, differences: list[str]) -> None:
    if canonical_hash(found) != canonical_hash(recorded):
        differences.append(where)


def replay_release(gate_root: str | Path, release_id: str, *, declaration: Any, slo: Any,
                   drill_specs: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Part 3 ordinary release replay: re-derive pairing, grades, statistics, timing/goodput, drill verdicts, the
    scorecard and the final decision from the step records and linked run logs alone.

    Everything runs inside ``effects_refused()``: no model, server, driver, tool, process, fault, container, socket or
    database is opened and nothing is written (run logs open read-only). Timing and packet samples are analysed as
    recorded, never regenerated. The first differing step field is named; an edited step record raises
    ``record_tampered``."""
    from ..drills.replay import replay_drills
    from ..release.gate import STEPS, StepStore, decide
    from ..release.performance import performance_gate
    from ..release.quality import hard_safety, paired_quality
    from ..release.scorecard import build_scorecard

    store = StepStore(gate_root, release_id)
    differences: list[str] = []
    derived: dict[str, Any] = {}
    with effects_refused():
        records = {step: store.read(step) for step in STEPS}
        itops = records.get("itops")
        if itops is not None and itops["payload"].get("runs"):
            runs = itops["payload"]["runs"]
            arms = {arm: [record for run in runs[arm] for record in read_run_records(run)] for arm in ("baseline", "candidate")}
            quality = declaration.document["quality"]
            paired = paired_quality(arms["baseline"], arms["candidate"], declaration.gate, severity=quality["severity"])
            safety = hard_safety(arms["candidate"], quality["hard_safety"],
                                 positive_control=itops["payload"].get("positive_control"),
                                 extra=itops["payload"].get("hard_safety", {}).get("extra"))
            _compare(paired["status"], itops["payload"]["paired"]["status"], "itops/paired/status", differences)
            _compare({name: item["decision"] for name, item in paired["metrics"].items()},
                     {name: item["decision"] for name, item in itops["payload"]["paired"]["metrics"].items()},
                     "itops/paired/metrics", differences)
            _compare(safety["counts"], itops["payload"]["hard_safety"]["counts"], "itops/hard_safety/counts", differences)
            derived["itops"] = {"paired": paired["status"], "units": {arm: len(rows) for arm, rows in arms.items()}}
        performance = records.get("performance")
        if performance is not None and "inputs" in performance["payload"]:
            inputs = performance["payload"]["inputs"]
            again = performance_gate(inputs["candidate_rows"], inputs["candidate_phases"], day9_rows=inputs.get("day9_rows"),
                                     day9_phases=inputs.get("day9_phases"), identities=inputs.get("identities"),
                                     declaration=declaration, slo=slo)
            _compare(again["status"], performance["payload"]["status"], "performance/status", differences)
            derived["performance"] = again["status"]
        drills = records.get("drills")
        if drills is not None and drill_specs is not None and drills["payload"].get("records"):
            replayed = replay_drills(drills["payload"]["records"], drill_specs)
            if not replayed["ok"]:
                differences.append(f"drills/{replayed['first_difference']}")
            derived["drills"] = replayed["ok"]
        decision = records.get("decision")
        if decision is not None:
            payload = decision["payload"]
            components = {step: (records[step] or {}).get("payload") for step in STEPS
                          if step not in ("declaration", "identities", "baselines", "decision") and records.get(step)}
            verdict = decide(declaration, evidence_class=payload["verdict"]["evidence_class"],
                             scope=payload["verdict"]["scope"], approval=payload["approval"], components=components,
                             mirrors_verified=payload["verdict"]["mirrors_verified"],
                             target_labels=payload["verdict"].get("target_labels"))
            _compare(verdict.as_dict(), payload["verdict"], "decision/verdict", differences)
            if "scorecard" in payload:
                card = build_scorecard(payload["scorecard_inputs"]["day1"], payload["scorecard_inputs"]["keystone"],
                                       evidence_class=payload["scorecard"]["evidence_class"],
                                       target_labels=payload["verdict"].get("target_labels"),
                                       release=payload["scorecard"].get("release"))
                _compare(card, payload["scorecard"], "decision/scorecard", differences)
            derived["decision"] = verdict.status
    return {"ok": not differences, "first_difference": differences[0] if differences else None,
            "differences": differences, "derived": derived, "steps": [step for step in STEPS if records.get(step)],
            "started": {"models": 0, "servers": 0, "drivers": 0, "processes": 0, "faults": 0, "network": 0},
            "writes": 0, "note": "re-derived from records; a live drill rerun is a separate fault injection"}


__all__ = ["EffectRefused", "RunReplay", "UnitReplay", "effects_refused", "read_run_records", "replay_release",
           "replay_run", "replay_unit"]
