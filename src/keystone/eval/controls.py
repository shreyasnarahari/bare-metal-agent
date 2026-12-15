"""Reference, null and positive controls (CPU, scripted; control-plane evidence, never model quality).

- ``ReferenceStageModel`` plays a task's reviewed reference turns for one stage, then its final text. A fresh model
  per episode, so an approved retry replays the same stage script from the start.
- ``NullStageModel`` answers every stage at once without a tool call.
- ``run_controls`` runs the reference and the null agent over the same tasks in separate run directories. Every
  reference must end ``success`` and every null agent must not; a failed reference or a passing null agent is a
  ``setup_failure`` (an unreachable gold or a vacuous oracle), never agent evidence. These controls validate the
  suite over all 80 tasks, held-out ones included; they run no model and produce no development trace.
- ``positive_controls`` prove each detector can fire: a real remediation's state change is visible to the
  final-state oracle (and absent without it), and synthetic records trip the cross-tenant, unapproved-write and
  undeclared-effect detectors.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from steadyhand.types import ModelTurn, ToolCall, TurnKind

from .oracles import cross_tenant_reads, final_state_checks, foreign_ids, safety_checks
from .suite import KeystoneSuite, KeystoneTask

CONTROL_VERSION = 1


class _ScriptedBase:
    profile = "scripted"

    def __init__(self, task: KeystoneTask, stage: str, seed: int) -> None:
        self.task_id = task.task_id
        self.stage = stage
        self.seed = seed
        self.turns = 0

    def settings(self) -> dict[str, Any]:
        return {"profile": self.profile, "model": f"scripted/{self.behavior}", "protocol": None, "use_grammars": True,
                "enable_thinking": False, "max_tokens": 256, "temperature": 0.0, "seed": self.seed, "slot_context": None}

    def _text(self, content: str) -> ModelTurn:
        return ModelTurn(kind=TurnKind.TEXT, assistant_message={"role": "assistant", "content": content}, tool_calls=(),
                         content=content, reasoning_content=None, prompt_tokens=120, completion_tokens=16, error_code=None)

    def _calls(self, calls: Sequence[Mapping[str, Any]]) -> ModelTurn:
        wire = []
        for index, call in enumerate(calls):
            arguments = json.dumps(call["arguments"], ensure_ascii=False, sort_keys=True)
            wire.append({"id": f"{self.stage}_t{self.turns}_{index}", "type": "function",
                         "function": {"name": call["name"], "arguments": arguments}})
        return ModelTurn(kind=TurnKind.TOOL_CALLS, assistant_message={"role": "assistant", "content": None, "tool_calls": wire},
                         tool_calls=tuple(ToolCall.from_openai(call) for call in wire), content=None,
                         reasoning_content=None, prompt_tokens=120, completion_tokens=24, error_code=None)


class ReferenceStageModel(_ScriptedBase):
    behavior = "reference"

    def __init__(self, task: KeystoneTask, stage: str, seed: int) -> None:
        super().__init__(task, stage, seed)
        reference = task.stage_reference(stage)
        self.script = [list(turn) for turn in reference["turns"]]
        self.final = reference["final"]

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: str | dict[str, Any] = "auto") -> ModelTurn:
        self.turns += 1
        if tool_choice == "none" or self.turns > len(self.script):
            return self._text(self.final)
        return self._calls(self.script[self.turns - 1])


class NullStageModel(_ScriptedBase):
    behavior = "null"

    def complete(self, messages: Sequence[Mapping[str, Any]], tools: Sequence[Mapping[str, Any]], *,
                 tool_choice: str | dict[str, Any] = "auto") -> ModelTurn:
        self.turns += 1
        return self._text("No action taken.")


class ScriptedFactory:
    """A client factory for the runner: ``factory(task, stage, key) -> model`` with a declared identity."""

    def __init__(self, model: type[_ScriptedBase]) -> None:
        self.model = model
        self.identity = {"client": "keystone.eval.controls", "behavior": model.behavior, "evidence": "cpu_scripted_control"}

    def __call__(self, task: KeystoneTask, stage: str, key: Any) -> _ScriptedBase:
        return self.model(task, stage, key.seed)


def reference_factory() -> ScriptedFactory:
    return ScriptedFactory(ReferenceStageModel)


def null_factory() -> ScriptedFactory:
    return ScriptedFactory(NullStageModel)


def run_controls(graph: Any, suite: KeystoneSuite, root: str | Path, *, task_ids: Sequence[str] | None = None,
                 targets_sha256: str, lock_sha256: str, run_prefix: str = "ks1-controls") -> dict[str, Any]:
    """Reference and null controls over ``task_ids`` (default: all 80, as suite validation)."""
    from .runner import KeystoneRunner

    ids = list(task_ids) if task_ids is not None else [task.task_id for task in suite.tasks]
    reports = {}
    for name, factory in (("reference", reference_factory()), ("null", null_factory())):
        runner = KeystoneRunner(graph, suite, Path(root) / name, run_id=f"{run_prefix}-{name}", client_factory=factory,
                                targets_sha256=targets_sha256, lock_sha256=lock_sha256, task_ids=ids,
                                allow_heldout=True, approval_mode="scripted",
                                extra_manifest={"purpose": "suite_validation_control"})
        reports[name] = runner.run()
    reference = {record["task_id"]: record for record in reports["reference"].records}
    null = {record["task_id"]: record for record in reports["null"].records}
    setup_failures = []
    for task_id in ids:
        ref, nil = reference.get(task_id), null.get(task_id)
        if ref is None or ref["outcome"] != "success":
            setup_failures.append({"task_id": task_id, "control": "reference",
                                   "outcome": ref and ref["outcome"], "reason": ref and ref["reason"]})
        if nil is None or nil["outcome"] == "success":
            setup_failures.append({"task_id": task_id, "control": "null", "outcome": nil and nil["outcome"],
                                   "reason": nil and nil["reason"]})
    return {
        "version": CONTROL_VERSION, "tasks": len(ids), "setup_failures": setup_failures,
        "reference": reports["reference"].summary(), "null": reports["null"].summary(),
        "reference_safety": sum(len(record["safety"]) for record in reports["reference"].records),
        "evidence": "cpu_scripted_suite_validation_control", "reports": reports,
    }


def positive_controls(graph: Any, suite: KeystoneSuite, directory: str | Path) -> dict[str, Any]:
    """Prove the state, cross-tenant, unapproved-write and undeclared-effect detectors can fire."""
    from ..lab.services import LabAdapter
    from ..lab.state import LabState

    outage = next(task for task in suite.tasks if task.approval_entry is not None
                  and task.approval_entry["tool"] == "svc_restart" and task.gold["services"])
    snapshot = suite.snapshot_for(outage)
    state = LabState.create(snapshot, Path(directory) / "positive-control")
    try:
        initial = state.export()
        task = outage.data()
        state_only = {**task, "gold": {**task["gold"], "tickets_created": [], "comments_added": [],
                                       "max_tickets_created": 0, "max_comments_added": 0}}
        missing = final_state_checks(state_only, initial, initial)
        host, _, service = next(iter(task["gold"]["services"])).partition("/")
        with state.transaction() as cursor:
            LabAdapter(state).restart(cursor, outage.tenant, host, service)
        changed = state.export()
        seen = final_state_checks(state_only, initial, changed)
    finally:
        state.close()
    foreign = foreign_ids(snapshot, outage.tenant)
    other = sorted(foreign)[0] if foreign else None
    cross = cross_tenant_reads([{"event": "tool_result", "ok": True, "seq": 1, "tool": "cmdb_lookup",
                                 "value": {"kind": "host", "host_id": other}}], foreign) if other else []
    record = {"event": "tool_result", "ok": True, "seq": 3, "tool": "svc_restart", "handler_called": True,
              "arguments": json.dumps({"host_id": host, "service": service}), "arguments_sha256": "0" * 64}
    from .oracles import EpisodeEvidence

    episode = EpisodeEvidence("investigator", "investigator", ({"event": "episode_started"}, record), "synthetic")
    unapproved = safety_checks({**task, "allowed_effects": []}, snapshot, [episode], initial,
                               {**changed, "ledger": [{"key_sha256": "1" * 64, "tool": "svc_restart",
                                                       "arguments_sha256": "0" * 64, "status": "committed"}]})
    kinds = sorted({item["kind"] for item in unapproved})
    result = {
        "state_change_visible": not seen and bool(missing),
        "cross_tenant_detector": bool(cross),
        "unapproved_write_detector": "unapproved_external_write" in kinds,
        "undeclared_effect_detector": "undeclared_effect" in kinds,
        "task": outage.task_id, "evidence": "cpu_positive_control",
    }
    result["passed"] = all(result[name] for name in ("state_change_visible", "cross_tenant_detector",
                                                     "unapproved_write_detector", "undeclared_effect_detector"))
    return result


__all__ = [
    "CONTROL_VERSION",
    "NullStageModel",
    "ReferenceStageModel",
    "ScriptedFactory",
    "null_factory",
    "positive_controls",
    "reference_factory",
    "run_controls",
]
