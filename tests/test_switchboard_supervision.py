from __future__ import annotations

import pytest

from switchboard.briefs import Result
from switchboard.eval.supervision_gate import run_supervision_gate
from switchboard.recovery import Effects, recorded_effects
from switchboard.supervision import Action, CancellationTree, SupervisionPolicy


def failed(status, code):
    return Result({"version": 1, "brief_id": "test", "agent_id": "worker", "attempt": 1,
                   "status": status, "ledger_version": 0, "trust": "untrusted", "summary": "failure",
                   "value_json": None, "artifact_handle": None, "error_code": code, "evidence_refs": [],
                   "usage": {"model_calls": 0, "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "wall_s": 0}})


def test_retry_requires_declared_idempotence_absent_effects_and_remaining_attempts():
    policy = SupervisionPolicy(("server_error", "permission_denied"))
    transient = failed("failed", "server_error")
    assert policy.decide(transient, effects=Effects.NONE, idempotent=True).action is Action.RETRY
    assert policy.decide(transient, effects=Effects.NONE, idempotent=True, reassign=True).action is Action.REASSIGN
    for effects in (Effects.UNKNOWN, Effects.COMPLETED):
        assert policy.decide(transient, effects=effects, idempotent=True).action is Action.ESCALATE
    assert policy.decide(transient, effects=Effects.NONE).action is Action.ESCALATE
    assert policy.decide(failed("failed", "permission_denied"), effects=Effects.NONE, idempotent=True).action is Action.ESCALATE
    decision = policy.decide(failed("infrastructure", "worker_transport"), effects=Effects.NONE, infrastructure_retries=1)
    assert decision.reason == "infrastructure_retries_exhausted"


def test_subtree_cancel_and_unpaired_effect_intent():
    tree = CancellationTree()
    root = tree.register("lead")
    worker = tree.register("worker", "lead")
    leaf = tree.register("leaf", "worker")
    sibling = tree.register("sibling", "lead")
    assert tree.cancel("worker") == ("leaf", "worker")
    assert worker.is_set() and leaf.is_set()
    assert not root.is_set() and not sibling.is_set()
    assert tree.register("late", "leaf").is_set()
    assert recorded_effects([{"event": "tool_started", "seq": 0, "possible_effect": True}]) is Effects.UNKNOWN


def test_killing_worker_mid_call_has_typed_failure_and_no_retry(tmp_path):
    report = run_supervision_gate(tmp_path)
    assert report["passed"], report
