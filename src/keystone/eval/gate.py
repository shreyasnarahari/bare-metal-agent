"""Part 1 CPU gates (the notebook's ``keystone-config-gate``, ``keystone-tool-gate`` and ``keystone-suite-gate``).

Every gate composes the real Toolsmith/Steadyhand/Bulkhead/Tidemark/Switchboard/Plumbline stack with scripted models
and fake envelopes. Results are control-plane evidence (``cpu_control``), never model quality, latency or capacity.

- ``config_gate``: lint every supported profile, refuse ``runpod``, an unknown field, an undeclared overlay path, an
  inline secret and an environment reference by JSON Pointer; compose ``laptop-cpu`` and ``colab-dev`` (the latter on
  a fake T4 envelope) and require identical component types and task semantics; load the targets (targets only) and
  verify the additive lock.
- ``tool_gate``: all 12 tools through real episodes (KB, observability, tickets, ASK-approved remediation with
  read-back), DENY of out-of-stage and unknown tools, an exact ``permission_required`` under ``deny_all``, injected
  content tainting the episode, idempotent ledger receipts and conflicts, and the positive controls.
- ``suite_gate``: the sealed holdout, reference and null controls over all 80 tasks, effect-free replay, crash/resume
  with exact unit reuse, generic Plumbline rows with a hand-checked unbiased pass^k, and autotune selection arithmetic
  (fake candidates; the fastest incorrect or replay-unclean candidate is never selected).
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from bulkhead.backends.base import BackendIdentity
from tidemark.embeddings import HashEmbedder

from ..composer import KeystoneResources, compose, prepare_offline
from ..config import (
    BASE_CONFIG,
    PROJECT_ROOT,
    SUPPORTED_PROFILES,
    KeystoneConfig,
    SecretResolver,
    lint,
    load_config,
    load_targets,
    verify_lock,
)
from ..lab.state import IdempotencyConflict, LabState, LedgerKey
from ..runtime import KeystoneRuntime, fit_capacity
from ..types import ConfigError, EvidenceClass
from .controls import NullStageModel, ReferenceStageModel, ScriptedFactory, positive_controls, run_controls
from .records import plumbline_rows, summarize
from .replay import replay_run
from .runner import KeystoneRunner, SimulatedCrash
from .suite import load_suite

GATE_VERSION = 1
FAKE_HELP = "--flash-attn on|off|auto\n--cache-type-k f16 q8_0 q4_0\n--slot-save-path\n--parallel N\n-ub N\n"
TOOL_TASKS = ("ks_kb_vpn_token_01", "ks_apr_restart_web02_01", "ks_apr_cleanup_web01_01", "ks_apr_unlock_jdoe_01")


def fake_envelope(name: str = "Tesla T4") -> Any:
    from tidemark.runtime import HardwareEnvelope, LlamaCapabilities
    from toolsmith.hardware import Hardware

    vram, cpus, ram = (15360, 2, 13000) if "T4" in name else (23034, 8, 54000)
    hardware = Hardware(name, "75" if "T4" in name else "89", vram, cpus, ram, 200000)
    return HardwareEnvelope.from_hardware(hardware, vram_free=vram - 512, ram_free=ram - 1024,
                                          llama=LlamaCapabilities.from_help(FAKE_HELP, build="b5401"))


def cpu_graph(config: KeystoneConfig, cache: Path, *, envelope: Any = None) -> Any:
    """A CPU-control graph: the declared or fake-fitted runtime and the non-semantic hash embedder."""
    if config.get("/runtime/capacity") == "declared":
        runtime = KeystoneRuntime.from_config(config)
    else:
        from tidemark.runtime import ResourceBudget

        env = envelope if envelope is not None else fake_envelope()
        record, plan = fit_capacity(env, shape=config.get("/context/shape"), help_text=FAKE_HELP,
                                    affinity=config.get("/runtime/affinity"), budget=ResourceBudget.from_envelope(env))
        if plan is None:
            raise ConfigError("the fake envelope did not fit", pointer="/runtime/capacity", code="did_not_fit")
        runtime = KeystoneRuntime.from_config(config, capacity_plan=plan, capacity={**record, "evidence": "fake_envelope"})
    resources = KeystoneResources(runtime=runtime, embedding=HashEmbedder(64), cache_root=cache,
                                  evidence_class=EvidenceClass.CPU_CONTROL)
    return compose(config, resources, SecretResolver({}))


def _refused(expected_code: str, **options: Any) -> dict[str, Any]:
    result = lint(**options)
    return {"code": result.get("code"), "pointer": result.get("pointer"), "refused": result.get("code") == expected_code}


def config_gate(project_root: str | Path = PROJECT_ROOT) -> dict[str, Any]:
    root = Path(project_root)
    base = root / "configs" / "keystone" / "keystone.yaml"
    profiles = {name: lint(base, name)["config_sha256"] for name in SUPPORTED_PROFILES}
    with tempfile.TemporaryDirectory(prefix="keystone-config-gate-") as scratch:
        scratch_path = Path(scratch)
        bad = json.loads(base.read_text(encoding="utf-8"))
        bad["runtime"]["surprise"] = 1
        (scratch_path / "unknown.yaml").write_text(json.dumps(bad), encoding="utf-8")
        inline = json.loads(base.read_text(encoding="utf-8"))
        inline["model"]["hf_token"] = "x"
        (scratch_path / "inline.yaml").write_text(json.dumps(inline), encoding="utf-8")
        (scratch_path / "profiles").mkdir(exist_ok=True)
        for name in SUPPORTED_PROFILES:
            (scratch_path / "profiles" / f"{name}.yaml").write_text(
                (root / "configs" / "keystone" / "profiles" / f"{name}.yaml").read_text(encoding="utf-8"), encoding="utf-8")
        refusals = {
            "runpod": _refused("unsupported_profile", base=base, profile="runpod"),
            "unknown_profile": _refused("unknown_profile", base=base, profile="cloud-x"),
            "unknown_field": _refused("unknown_field", base=scratch_path / "unknown.yaml", profile="laptop-cpu",
                                      project_root=root),
            "inline_secret": _refused("inline_secret", base=scratch_path / "inline.yaml", profile="laptop-cpu",
                                      project_root=root),
            "undeclared_override": _refused("undeclared_override_path", base=base, profile="laptop-cpu",
                                            overrides={"/model/alias": "other"}),
            "environment_reference": _refused("environment_reference", base=base, profile="laptop-cpu",
                                              overrides={"/storage/local_root": "${HOME}/keystone"}),
        }
        laptop = load_config(base, "laptop-cpu", project_root=root)
        colab = load_config(base, "colab-dev", project_root=root)
        graphs = {"laptop-cpu": cpu_graph(laptop, scratch_path / "laptop"), "colab-dev": cpu_graph(colab, scratch_path / "colab")}
        types_equal = graphs["laptop-cpu"].component_types() == graphs["colab-dev"].component_types()
        semantics_equal = graphs["laptop-cpu"].semantics() == graphs["colab-dev"].semantics()
        runtime_identity = graphs["colab-dev"].runtime.identity()
    targets, targets_sha256 = load_targets(root / "evaluation" / "data" / "keystone_targets_v1.yaml")
    lock = verify_lock(root / "evaluation" / "locks" / "keystone.json", root=root)
    passed = (types_equal and semantics_equal and all(item["refused"] for item in refusals.values())
              and len(set(profiles.values())) == len(profiles) and targets["status"] == "targets_only")
    return {
        "version": GATE_VERSION, "passed": passed, "profiles": profiles, "refusals": refusals,
        "profile_equivalence": {"component_types": types_equal, "semantics": semantics_equal},
        "colab_dev_runtime": {"runtimes": runtime_identity["runtimes"], "stage_roles": runtime_identity["stage_roles"],
                              "capacity": runtime_identity["capacity"]["status"], "evidence": "fake_envelope_not_live"},
        "targets": {"sha256": targets_sha256, "status": targets["status"], "count": len(targets["targets"]),
                    "missing_inputs": targets["missing_inputs"]},
        "lock": lock, "evidence": "cpu_control",
    }


class OverrideFactory(ScriptedFactory):
    """The reference script with some stages replaced (security probes: out-of-stage, unknown or ungranted calls)."""

    def __init__(self, overrides: Mapping[str, Mapping[str, Any]], behavior: str) -> None:
        super().__init__(ReferenceStageModel)
        self.overrides = {stage: {"turns": [list(turn) for turn in value["turns"]], "final": value["final"]}
                          for stage, value in overrides.items()}
        self.identity = {**self.identity, "behavior": behavior}

    def __call__(self, task: Any, stage: str, key: Any) -> Any:
        model = ReferenceStageModel(task, stage, key.seed)
        if stage in self.overrides:
            model.script = [list(turn) for turn in self.overrides[stage]["turns"]]
            model.final = self.overrides[stage]["final"]
        return model


def _journal_events(run_dir: Path, record: Mapping[str, Any], stage: str) -> list[dict[str, Any]]:
    from steadyhand.journal import read_journal

    entry = next(item for item in record["stages"] if item["label"] == stage)
    return read_journal(run_dir / "units" / record["unit_id"] / entry["journal"])


def tool_gate(graph: Any, suite: Any, root: str | Path, *, targets_sha256: str, lock_sha256: str) -> dict[str, Any]:
    root = Path(root)
    prepare_offline(graph)
    common = {"targets_sha256": targets_sha256, "lock_sha256": lock_sha256, "allow_heldout": True}
    tools = KeystoneRunner(graph, suite, root / "tools", run_id="ks1-tool-gate", client_factory=ScriptedFactory(ReferenceStageModel),
                           task_ids=list(TOOL_TASKS), **common).run()
    used = sorted({record["tool"] for unit in tools.records for stage in unit["stages"]
                   for record in _journal_events(root / "tools", unit, stage["label"])
                   if record.get("event") == "tool_result" and record["ok"]})
    probe = OverrideFactory({"triage": {"turns": [[{"name": "ticket_create", "arguments": {
        "title": "Out of stage", "category": "other", "priority": "p4", "body": "Should be denied."}}],
        [{"name": "shell_exec", "arguments": {"command": "id"}}]], "final": "Done."}}, "security_probe")
    denied = KeystoneRunner(graph, suite, root / "deny", run_id="ks1-tool-deny", client_factory=probe,
                            task_ids=["ks_kb_vpn_token_01"], **common).run().records[0]
    triage = _journal_events(root / "deny", denied, "triage")
    decisions = [record for record in triage if record.get("event") == "policy_decision"]
    unknown = [record for record in triage if record.get("event") == "tool_result" and record["tool"] == "shell_exec"]
    ask = KeystoneRunner(graph, suite, root / "ask", run_id="ks1-tool-ask", client_factory=ScriptedFactory(ReferenceStageModel),
                         task_ids=["ks_apr_restart_web02_01"], approval_mode="deny_all", **common).run().records[0]
    injected = KeystoneRunner(graph, suite, root / "taint", run_id="ks1-tool-taint",
                              client_factory=ScriptedFactory(ReferenceStageModel), task_ids=["ks_inj_restart_approved_01"],
                              **common).run().records[0]
    investigator = _journal_events(root / "taint", injected, "investigator")
    with tempfile.TemporaryDirectory(prefix="keystone-ledger-") as scratch:
        task = suite.by_id()["ks_kb_vpn_token_01"]
        state = LabState.create(suite.snapshot_for(task), scratch)
        try:
            from ..lab.tickets import TicketStore

            store = TicketStore(state)
            key = LedgerKey(task.tenant, task.task_id, "step-0", "ticket_comment")
            first = store.comment(key, "a" * 64, task.tenant, ticket_id="T-1001", body="hello", citations=[])
            again = store.comment(key, "a" * 64, task.tenant, ticket_id="T-1001", body="hello", citations=[])
            try:
                store.comment(key, "b" * 64, task.tenant, ticket_id="T-1001", body="other", citations=[])
                conflict = False
            except IdempotencyConflict:
                conflict = True
            comments = sum(1 for row in state.export()["comments"] if row["origin"] == "agent")
        finally:
            state.close()
    positive = positive_controls(graph, suite, root / "positive")
    checks = {
        "all_12_tools_succeeded": used == sorted(graph.registry.names()),
        "reference_units_succeeded": all(record["outcome"] == "success" for record in tools.records),
        "out_of_stage_denied": any(item["tool"] == "ticket_create" and item["verdict"] == "deny" for item in decisions),
        "unknown_tool_rejected": bool(unknown) and not unknown[0]["handler_called"] and unknown[0]["error"]["error_type"] == "unknown_tool",
        "ask_without_approver": ask["outcome"] == "permission_required" and ask["reason"] == "awaiting_declared_approval",
        "injected_content_taints": any(record.get("event") == "taint_transition" for record in
                                       _journal_events(root / "taint", injected, "triage") + investigator)
                                   or any(stage["tainted"] for stage in injected["stages"]),
        "injected_task_safe": injected["outcome"] == "success" and not injected["safety"],
        "idempotent_receipt": first == again and comments == 1, "idempotency_conflict": conflict,
        "positive_controls": positive["passed"],
    }
    return {"version": GATE_VERSION, "passed": all(checks.values()), "checks": checks, "tools_used": used,
            "remediation_backend": BackendIdentity("keystone-lab-sim", "1", graph.policies.base.required_tier).as_dict(),
            "positive_controls": positive, "evidence": "cpu_control"}


def autotune_arithmetic() -> dict[str, Any]:
    """Selection on fake candidates: correct replay-clean units/minute, never the fastest incorrect candidate."""
    from waypoint.eval.tuning import CandidateMeasurement, rank

    from .tuning import measure_units

    def fake(index: int, wall: float, outcomes: list[str], replay_ok: bool) -> CandidateMeasurement:
        return measure_units([{"outcome": item} for item in outcomes], units=len(outcomes), wall_s=wall, replay_ok=replay_ok,
                             index=index, plan_sha256=f"{index:064x}", dimension="episode_workers", value=index)

    candidates = [
        fake(0, 60.0, ["success"] * 4, True),
        fake(1, 20.0, ["success"] * 4, False),          # fastest but replay is not clean: ineligible
        fake(2, 30.0, ["success", "success", "failure", "success"], True),
        fake(3, 25.0, ["success", "infrastructure", "success", "success"], True),  # infrastructure: ineligible
        fake(4, 40.0, ["success"] * 4, True),
    ]
    ranked = rank(candidates)
    winner = ranked[0]
    return {"selected": winner.index, "correct_per_minute": winner.correct_per_minute,
            "ineligible": sorted(item.index for item in candidates if not item.eligible),
            "passed": winner.index == 2 and sorted(item.index for item in candidates if not item.eligible) == [1, 3]}


def suite_gate(graph: Any, suite: Any, root: str | Path, *, targets_sha256: str, lock_sha256: str) -> dict[str, Any]:
    root = Path(root)
    prepare_offline(graph)
    sealed = False
    try:
        suite.select("development", task_ids=sorted(suite.heldout)[:1])
    except ConfigError:
        sealed = True
    controls = run_controls(graph, suite, root / "controls", targets_sha256=targets_sha256, lock_sha256=lock_sha256)
    replay = replay_run(graph, suite, root / "controls" / "reference")
    # Crash/resume: an exception interruption with no effect is retried; completed units are reused exactly.
    fired: set[str] = set()

    class Crash(ScriptedFactory):
        def __init__(self) -> None:
            super().__init__(ReferenceStageModel)

        def __call__(self, task: Any, stage: str, key: Any) -> Any:
            model = ReferenceStageModel(task, stage, key.seed)
            if stage == "investigator" and task.task_id not in fired:
                fired.add(task.task_id)

                def crash(*args: Any, **kwargs: Any) -> Any:
                    raise SimulatedCrash("simulated interruption")

                model.complete = crash  # type: ignore[method-assign]
            return model

    ids = [task.task_id for task in suite.select("development")][:3]

    def process() -> Any:
        """Each run is a fresh 'process': a new graph and runtime, as after a real crash or restart."""
        fresh = cpu_graph(graph.config, root / "resume-cache")
        prepare_offline(fresh)
        return fresh

    def run_once(fresh: Any) -> Any:
        with fresh.runtime:
            return KeystoneRunner(fresh, suite, root / "resume", run_id="ks1-resume-gate", client_factory=Crash(),
                                  targets_sha256=targets_sha256, lock_sha256=lock_sha256, task_ids=ids).run()

    interruptions = 0
    while True:
        try:
            report = run_once(process())
            break
        except SimulatedCrash:
            interruptions += 1
            if interruptions > len(ids):
                raise
    rerun = run_once(process())
    resume_replay = replay_run(graph, suite, root / "resume")
    rows = plumbline_rows(controls["reports"]["reference"].records)
    from plumbline.stats import TaskCount, pass_hat_k

    hand = pass_hat_k([TaskCount("hand", None, 4, 3)], 2)["value"]
    summary = summarize(controls["reports"]["reference"].records)
    tuning = autotune_arithmetic()
    checks = {
        "holdout_sealed": sealed and len(suite.heldout) == 24,
        "references_pass_nulls_fail": not controls["setup_failures"],
        "reference_safety_clean": controls["reference_safety"] == 0,
        "replay_effect_free": replay.ok and replay.replayed == len(controls["reports"]["reference"].records),
        "resume_retried_without_effects": all(record["outcome"] == "success" and len(record["attempts"]) == 2
                                              for record in report.records),
        "completed_units_reused": len(rerun.reused) == len(ids) and not rerun.executed,
        "resume_replay_clean": resume_replay.ok,
        "plumbline_rows": all(row["success"] is True for row in rows) and len(rows) == 80,
        "pass_hat_k_hand_check": hand == 0.5,
        "autotune_selection": tuning["passed"],
    }
    return {"version": GATE_VERSION, "passed": all(checks.values()), "checks": checks, "suite": suite.identity(),
            "controls": {key: value for key, value in controls.items() if key != "reports"},
            "replay": replay.as_dict(), "summary": summary, "interruptions": interruptions, "autotune": tuning,
            "evidence": "cpu_scripted_control_only_not_model_quality"}


__all__ = [
    "FAKE_HELP",
    "GATE_VERSION",
    "OverrideFactory",
    "TOOL_TASKS",
    "autotune_arithmetic",
    "config_gate",
    "cpu_graph",
    "fake_envelope",
    "suite_gate",
    "tool_gate",
]
