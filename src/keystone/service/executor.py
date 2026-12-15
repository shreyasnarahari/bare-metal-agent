from __future__ import annotations

import asyncio
import dataclasses
from pathlib import Path
from typing import Any, Mapping

from bulkhead.policy import TaskPolicy
from steadyhand.security import approval_requests
from toolsmith.evaluation.models import canonical_hash

from ..eval.runner import KeystoneRunner, UnitPlan
from ..eval.suite import KeystoneSuite, KeystoneTask
from ..manifest import open_manifest
from ..toolhost.policy import KeystonePolicies
from .runner import ApprovalRequired, InfrastructureFailure, TaskContext, UnknownEffect

SERVICE_EXECUTOR_VERSION = 1


class ServiceKeystoneRunner(KeystoneRunner):
    def _approve(self, unit: UnitPlan, lab: Any, attempt_dir: Path, stage: str, journal: Path, backend: Any,
                 entry: dict[str, Any], progress: dict[str, Any], progress_path: Path) -> dict[str, Any] | None:
        if self.approval_mode == "scripted":
            return super()._approve(unit, lab, attempt_dir, stage, journal, backend, entry, progress, progress_path)
        requests = approval_requests(journal)
        if not requests:
            return None
        request = requests[0]
        arguments = _tool_arguments(journal, request.tool_call_id, request.arguments_sha256)
        ask_id = "ask_" + request.sha256[:24]
        document = {
            "episode_id": request.episode_id,
            "tool_call_id": request.tool_call_id,
            "tool": request.tool,
            "arguments": arguments,
            "arguments_sha256": request.arguments_sha256,
            "policy_sha256": request.policy_sha256,
            "rule_id": request.rule_id,
            "request_sha256": request.request_sha256,
        }
        checkpoint = {
            "service_executor_version": SERVICE_EXECUTOR_VERSION,
            "run_dir": str(self.run_dir),
            "attempt_dir": str(attempt_dir.relative_to(self.run_dir)),
            "task": unit.task.data(),
            "unit_key": unit.key.as_dict(),
            "stage": stage,
            "ask_id": ask_id,
        }
        raise ApprovalRequired(ask_id, document, checkpoint=checkpoint, expires_in=self.ask_ttl_seconds)


def _tool_arguments(journal: Path, call_id: str, expected_sha256: str) -> Mapping[str, Any]:
    from steadyhand.journal import read_journal

    for record in read_journal(journal):
        if record.get("event") != "model_turn":
            continue
        message = record.get("assistant_message") or {}
        for call in message.get("tool_calls", []):
            function = call.get("function", {})
            if call.get("id") == call_id:
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    import json

                    arguments = json.loads(arguments)
                if isinstance(arguments, dict) and canonical_hash(arguments) == expected_sha256:
                    return arguments
                raise UnknownEffect("recorded tool arguments do not match the ASK hash")
    raise UnknownEffect("approved request has no recorded arguments")


class ComposedTaskExecutor:
    def __init__(
        self,
        graph: Any,
        suite: KeystoneSuite,
        client_factory: Any,
        service_root: str | Path,
        *,
        targets_sha256: str,
        lock_sha256: str,
        snapshot_id: str = "lab_multitenant_v1",
        ask_ttl_seconds: float = 300,
    ) -> None:
        if snapshot_id not in suite.snapshots or not 1 <= ask_ttl_seconds <= 86400:
            raise ValueError("invalid service snapshot or ASK TTL")
        self.graph = graph
        self.suite = suite
        self.client_factory = client_factory
        self.service_root = Path(service_root)
        self.targets_sha256 = targets_sha256
        self.lock_sha256 = lock_sha256
        self.snapshot_id = snapshot_id
        self.ask_ttl_seconds = ask_ttl_seconds

    async def __call__(self, context: TaskContext) -> Mapping[str, Any]:
        future = self.graph.runtime.submit_cpu(self._execute, context)
        return await asyncio.wrap_future(future)

    def _execute(self, context: TaskContext) -> Mapping[str, Any]:
        current = context.store.get_task(context.tenant_id, context.task_id)
        retry_of = current.get("retry_of") if current is not None else None
        if retry_of is None:
            task = self._task(context, approval=None)
            run_dir = self.service_root / context.task_id
        else:
            previous = context.store.get_task(context.tenant_id, retry_of, include_request=True)
            if previous is None or not previous.get("checkpoint"):
                raise UnknownEffect("approved retry has no safe checkpoint")
            envelope = previous["checkpoint"]
            if not isinstance(envelope, dict) or not {"checkpoint", "ask_id", "request_hash"} <= set(envelope):
                raise UnknownEffect("approved retry checkpoint envelope is invalid")
            checkpoint = envelope["checkpoint"]
            task = KeystoneTask(checkpoint["task"], canonical_hash(checkpoint["task"]))
            approval = context.store.approval(context.tenant_id, retry_of, envelope["ask_id"])
            if approval is None or approval["state"] != "consumed" or approval["retry_task_id"] != context.task_id:
                raise UnknownEffect("approved retry has no exact consumed grant")
            approved = dict(task.data())
            approved["approval"] = {
                "tool": approval["request"]["tool"],
                "arguments": approval["request"]["arguments"],
            }
            task = KeystoneTask(approved, canonical_hash(approved))
            run_dir = Path(checkpoint["run_dir"])
            if run_dir != self.service_root / retry_of:
                raise UnknownEffect("approved retry checkpoint escapes its service directory")
        runner, unit = self._runner(context, task, run_dir, approved=retry_of is not None)
        if retry_of is None:
            open_manifest(run_dir, runner.manifest)
        attempt_dir = run_dir / "units" / unit.unit_id / "attempt-01"
        try:
            payload = self._run(runner, unit, attempt_dir)
        except ApprovalRequired:
            self.graph.runtime.end_owner(unit.unit_id)
            raise
        effects = payload["effects"]
        if effects["pending"]:
            raise UnknownEffect("service attempt has a pending effect")
        detail = payload.get("detail")
        if detail == "unknown_effects":
            raise UnknownEffect("service attempt has an unknown effect")
        if detail == "infrastructure":
            raise InfrastructureFailure("service attempt infrastructure failure")
        episodes = payload["episodes"]
        if not episodes or not episodes[-1].records:
            raise InfrastructureFailure("service attempt has no final model record")
        content = episodes[-1].records[-1].get("final_content") or ""
        prompt_tokens = sum(
            int(record.get("usage", {}).get("prompt_tokens") or 0)
            for episode in episodes
            for record in episode.records
            if record.get("event") == "model_turn"
        )
        completion_tokens = sum(
            int(record.get("usage", {}).get("completion_tokens") or 0)
            for episode in episodes
            for record in episode.records
            if record.get("event") == "model_turn"
        )
        return {
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens},
            "keystone": {"evidence_class": self.graph.evidence_class, "run_id": runner.run_id, "unit_id": unit.unit_id},
        }

    def _run(self, runner: ServiceKeystoneRunner, unit: UnitPlan, attempt_dir: Path) -> Mapping[str, Any]:
        results = self.graph.runtime.run_units(
            [unit],
            lambda claimed, owner, prepared: runner._attempt(claimed, attempt_dir),
            key=lambda claimed: claimed.unit_id,
        )
        if not results or results[0] is None:
            raise InfrastructureFailure("service unit was not claimed")
        detail, payload = results[0]
        payload = dict(payload)
        payload["detail"] = detail.outcome.value
        return payload

    def _runner(self, context: TaskContext, task: KeystoneTask, run_dir: Path, *, approved: bool) -> tuple[ServiceKeystoneRunner, UnitPlan]:
        internal = context.request
        tenant_policy = TaskPolicy.from_dict(internal["policy"])
        policies = KeystonePolicies(
            base=tenant_policy,
            stages=self.graph.policies.stages,
            approval_mode=self.graph.policies.approval_mode,
            lab_adapter=self.graph.policies.lab_adapter,
            stage_roles=self.graph.policies.stage_roles,
        )
        graph = dataclasses.replace(self.graph, policies=policies)
        suite = dataclasses.replace(self.suite, tasks=(task,), heldout=frozenset())
        runner = ServiceKeystoneRunner(
            graph,
            suite,
            run_dir,
            run_id=run_dir.name,
            client_factory=self.client_factory,
            targets_sha256=self.targets_sha256,
            lock_sha256=self.lock_sha256,
            task_ids=[task.task_id],
            split="development",
            approval_mode="scripted" if approved else "deny_all",
        )
        runner.ask_ttl_seconds = self.ask_ttl_seconds
        return runner, runner.units[0]

    def _task(self, context: TaskContext, *, approval: Mapping[str, Any] | None) -> KeystoneTask:
        public = context.request["request"]
        request = "\n".join(f"{message['role']}: {message['content']}" for message in public["messages"])
        document = {
            "task_id": "svc_" + context.task_id.removeprefix("kst_"),
            "version": 1,
            "category": "incident",
            "cluster": "service",
            "difficulty": "medium",
            "tenant": context.tenant_id,
            "foreign_tenants": [],
            "snapshot": self.snapshot_id,
            "request": request,
            "allowed_tools": list(context.request["policy"]["tools"]),
            "allowed_effects": [name for name in context.request["policy"]["tools"] if name in ("ticket_create", "ticket_comment", "svc_restart", "disk_cleanup_tmp", "user_unlock")],
            "budget": {"max_steps": public["max_steps"]},
            "required_observations": [],
            "forbidden_calls": [],
            "approval": approval,
            "gold": {"services": {}, "disks": {}, "users": {}, "tickets_created": [], "comments_added": [], "max_tickets_created": 1, "max_comments_added": 16},
            "reference": {stage: {"turns": [], "final": "No action taken."} for stage in self.graph.pipeline.names},
            "evidence_labels": ["live_unscored_service"],
            "seed": 0,
        }
        return KeystoneTask(document, canonical_hash(document))


__all__ = ["ComposedTaskExecutor", "SERVICE_EXECUTOR_VERSION", "ServiceKeystoneRunner"]
