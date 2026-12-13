"""M0: base-4B and base-8B Plumbline baselines on identical declarations, with resumable runs and record-only summaries.

**Declaration.** ``M0Declaration`` fixes the GPU slug, shape, affinity policy, task ids (all 36 Plumbline tasks by
default), the six modes, ``K = 5`` trials with Plumbline's trial-offset seeds, the order seed, the five cohorts, and
the declared token limits (512 for every non-thinking cohort; the separate thinking cohort declares its own limit
before any outcome). Every cohort uses the same tasks, modes, trials, seeds, and order, so grammar-matched cohorts
pair exactly. Anything smaller than all tasks x six modes x K=5 x five cohorts is labelled ``declared_subset``; the
report never calls it the full M0.

**Cohort runs.** ``build_cohort_run`` builds, per cohort, Plumbline's ``RunConfig``, its ``ExperimentManifest``
(``plumbline.grid.build_experiment``), the six Waypoint mode manifests (``build_mode_manifests``), and the immutable
``WhetstoneManifest`` linking the experiment's hashes to the profile, lock, holdout, and gate identities. Nothing
duplicates Plumbline's grid, queue, runner, grading, or estimators.

**Brokers.** ``cohort_broker_factory`` mirrors Plumbline's ``live_broker_factory`` with the cohort's settings: the
profile's own ``ModelProfile`` and renderer (the student's wrapped in ``NonThinkingRenderer``), ``use_grammars`` for
agent, subtask, and plan services, ``enable_thinking`` for agent and subtask clients, the episode's trial seed, and
the shared runtime's slot leases. Each episode's raw client is a ``RecordedLlamaClient`` when a record root is given,
so a resumed or retried attempt is served its recorded replies before any live call. ``cpu_broker_factory`` is the
CPU stand-in: ReAct through the same cohort path on Plumbline's ``RawReferenceLlama`` (real Toolsmith parsing,
grammar, and validation of reference-following native Qwen3 text) and plan modes through Plumbline's scripted plan
services. Control-plane evidence only.

**Running.** ``run_m0_cohort`` opens the Whetstone manifest exactly (a changed identity refuses resume), runs or
resumes Plumbline's ``run_clean_baseline`` (claims, bounded infrastructure retries, ``unknown_effects`` never retried,
local-first checkpoints with verified asynchronous Drive copies, model-free queue replay), grades the committed
records with Plumbline's deterministic graders, writes the linked evidence, mirrors the Whetstone files to Drive with
verification, and returns the raw cohort summary. ``restore_cohort`` restores a durable Drive checkpoint and the
Whetstone files into a fresh local root.

**Summaries.** ``m0_summary`` reads retained records only: per cohort and mode, raw denominators (agent outcomes only;
infrastructure, unsupported, ineligible, did-not-fit, and unknown-effects ids listed with reasons), pass@1 and the
unbiased pass^k curve with Wilson, CR1-clustered, and cluster-bootstrap intervals (Plumbline's ``compute_metrics``),
and the pairing structure of grammar-matched base-4B/base-8B-no-think cohorts (exact pair keys, unpaired and non-agent
ids, whether every task has all K trials paired). The thinking cohort is reported alone. No base gap is read as a
tuned-model result, and CPU-control records produce a control report, never a live one.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumbline.grid import PLUMBLINE_MODES, RunConfig, TrialSpec, build_experiment

from ..manifest import WhetstoneManifest, base_artifact, code_identity, open_manifest, tokenizer_identity
from ..profiles import COHORTS, M0_COHORTS, Cohort, cohort, renderer_for
from ..replay import MANIFEST_FILE, MODEL_CALLS_DIR, RecordedLlamaClient, read_model_calls, write_evidence
from ..types import EXCLUDED_OUTCOMES, EvidenceClass, m0_run_id

M0_VERSION = 1
M0_TRIALS = 5
DEFAULT_MAX_TOKENS = 512
DEFAULT_THINK_MAX_TOKENS = 2048
CONTROL_EVIDENCE = "cpu_control_plane_not_a_model_result"
SUMMARY_FILE = "m0-cohort-summary.json"
MIRRORED = (MANIFEST_FILE, "evidence.json", SUMMARY_FILE)


@dataclass(frozen=True)
class M0Declaration:
    """The M0 scope every cohort shares (module docstring)."""

    gpu: str
    shape: str
    affinity: str
    task_ids: tuple[str, ...]
    modes: tuple[str, ...] = PLUMBLINE_MODES
    trials: int = M0_TRIALS
    cohorts: tuple[str, ...] = tuple(COHORTS)
    order_seed: int = 0
    base_seed: int = 0
    max_tokens: int = DEFAULT_MAX_TOKENS
    think_max_tokens: int = DEFAULT_THINK_MAX_TOKENS
    initial_cache_state: str = "cold"

    def __post_init__(self) -> None:
        object.__setattr__(self, "task_ids", tuple(self.task_ids))
        object.__setattr__(self, "modes", tuple(self.modes))
        object.__setattr__(self, "cohorts", tuple(self.cohorts))
        for item in self.cohorts:
            cohort(item)
        if not self.cohorts or len(set(self.cohorts)) != len(self.cohorts):
            raise ValueError("cohorts is a non-empty list of declared cohort ids without duplicates")
        TrialSpec(self.trials, base_seed=self.base_seed)
        if self.max_tokens < 1 or self.think_max_tokens < 1:
            raise ValueError("token limits are positive")
        for item in self.cohorts:
            m0_run_id(item, self.gpu, self.shape, self.affinity)  # validates gpu, shape, and policy

    def run_id(self, cohort_id: str) -> str:
        if cohort_id not in self.cohorts:
            raise KeyError(f"{cohort_id} is not declared by this M0")
        return m0_run_id(cohort_id, self.gpu, self.shape, self.affinity)

    def max_tokens_for(self, item: Cohort) -> int:
        return self.think_max_tokens if item.thinking else self.max_tokens

    def run_config(self, cohort_id: str, *, block_size: int) -> RunConfig:
        return RunConfig(self.run_id(cohort_id), self.task_ids, TrialSpec(self.trials, base_seed=self.base_seed),
                         block_size=block_size, modes=self.modes, order_seed=self.order_seed,
                         initial_cache_state=self.initial_cache_state)

    def scope(self, suite: Any) -> dict[str, Any]:
        missing_tasks = sorted(task.task_id for task in suite.tasks if task.task_id not in self.task_ids)
        missing_modes = [mode for mode in PLUMBLINE_MODES if mode not in self.modes]
        missing_cohorts = [item for item in COHORTS if item not in self.cohorts]
        full = not missing_tasks and not missing_modes and not missing_cohorts and self.trials == M0_TRIALS
        return {"label": "full_m0" if full else "declared_subset", "tasks": len(self.task_ids),
                "suite_tasks": len(suite.tasks), "modes": list(self.modes), "trials": self.trials,
                "declared_k": M0_TRIALS, "cohorts": list(self.cohorts), "omitted_tasks": missing_tasks,
                "omitted_modes": missing_modes, "omitted_cohorts": missing_cohorts,
                "episodes_per_cohort": len(self.task_ids) * len(self.modes) * self.trials}

    def as_dict(self) -> dict[str, Any]:
        return {"version": M0_VERSION, "gpu": self.gpu, "shape": self.shape, "affinity": self.affinity,
                "task_ids": list(self.task_ids), "modes": list(self.modes), "trials": self.trials,
                "seeds": list(TrialSpec(self.trials, base_seed=self.base_seed).seeds), "cohorts": list(self.cohorts),
                "order_seed": self.order_seed, "max_tokens": self.max_tokens, "think_max_tokens": self.think_max_tokens,
                "initial_cache_state": self.initial_cache_state,
                "run_ids": {item: self.run_id(item) for item in self.cohorts}}


def plumbline_model(lock: Any, profile_key: str) -> dict[str, Any]:
    """The ``model`` field a Plumbline experiment pins for a profile (with the Whetstone model identity hash)."""
    identity = lock.model_identity(profile_key)
    item = next(c for c in M0_COHORTS if c.profile_key == profile_key)
    return {"profile": identity.profile, "model": identity.model, "repo": identity.gguf_repo,
            "file": identity.gguf_file, "revision": identity.gguf_revision, "size": identity.gguf_bytes,
            "gguf_sha256": identity.gguf_sha256, "quantization": identity.serving_quantization,
            "tokenizer": identity.tokenizer_repo, "tokenizer_revision": identity.tokenizer_revision,
            "template_sha256": identity.template_sha256, "protocol": identity.protocol,
            "renderer": "non_thinking_guard" if item.profile.thinking == "unsupported" else "canonical",
            "whetstone_model_sha256": identity.sha256}


@dataclass
class CohortRun:
    """One cohort's complete declaration: config, Plumbline experiment, mode manifests, and Whetstone manifest."""

    cohort: Cohort
    root: Path
    config: RunConfig
    experiment: Any
    mode_manifests: dict[str, Any]
    manifest: WhetstoneManifest
    max_tokens: int
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def run_id(self) -> str:
        return self.config.run_id


def build_cohort_run(declaration: M0Declaration, cohort_id: str, *, suite: Any, lock: Any, holdout: Any, gate: Any,
                     root: str | Path, block_size: int, serving: Mapping[str, Any], scheduler: Mapping[str, Any],
                     evidence_class: str, llama_cpp: Mapping[str, Any] | None = None,
                     security: Mapping[str, Any] | None = None, code: Mapping[str, Any] | None = None,
                     mode_configs: Mapping[str, Any] | None = None, backend: Any = None,
                     local_root_slug: str | None = None, drive_record_slug: str | None = None,
                     artifact: Mapping[str, Any] | None = None) -> CohortRun:
    """Everything one cohort runs under (module docstring); writes nothing."""
    from plumbline.eval.runner import build_mode_manifests
    from plumbline.manifest import security_identity

    item = cohort(cohort_id)
    root = Path(root)
    EvidenceClass(evidence_class)
    identity = lock.model_identity(item.profile_key)
    model = plumbline_model(lock, item.profile_key)
    served = base_artifact(identity).as_dict()
    if artifact is not None:
        from dataclasses import replace
        from ..types import ArtifactIdentity

        semantic = artifact["semantic"]
        source = semantic["source"]
        quant = semantic.get("quantization", semantic.get("base_quantization"))
        identity = replace(identity, training_quantization=source["method"], serving_quantization=quant)
        served = ArtifactIdentity(artifact["artifact_id"], semantic["family"], identity.sha256, quant,
                                  source["run_id"], artifact["sha256"]).as_dict()
        model.update(artifact=served, training=source, quantization=quant, whetstone_model_sha256=identity.sha256)
    max_tokens = declaration.max_tokens_for(item)
    generation = item.generation(max_tokens=max_tokens)
    security = dict(security) if security is not None else security_identity(backend)
    code = dict(code) if code is not None else code_identity()
    config = declaration.run_config(cohort_id, block_size=block_size)
    experiment = build_experiment(
        config, suite, model=model, llama_cpp=llama_cpp, generation=generation, security=security,
        serving=dict(serving), scheduler=dict(scheduler), code=code,
        sandbox=backend.identity.as_dict() if backend is not None else None, evidence_class=evidence_class,
        local_root_slug=local_root_slug, drive_record_slug=drive_record_slug)
    manifests = build_mode_manifests(
        suite, run_id=config.run_id, task_ids=config.task_ids, repeats=config.trials.trials, model=model,
        generation=generation["agent"], serving=dict(serving), scheduler=dict(scheduler),
        evidence="live" if evidence_class == EvidenceClass.LIVE.value else "cpu_scripted_control_plane", local_root=root, modes=config.modes, llama_cpp=llama_cpp, backend=backend, max_tokens=max_tokens,
        mode_configs=mode_configs, drive_record_root=drive_record_slug)
    manifest = WhetstoneManifest(
        run_id=config.run_id, phase="m8" if artifact else "m0", cohort=item.as_dict(), code=code,
        lock={"file_sha256": lock.file_sha256, "sha256": lock.sha256},
        suite={"version": suite.suite_version, "sha256": suite.sha256, "index_file_sha256": suite.index_file_sha256},
        holdout=holdout.identity(), gate={"gate_id": gate.gate_id, "file_sha256": gate.file_sha256, "sha256": gate.sha256},
        model=identity.as_dict(), artifact=served,
        tokenizer=tokenizer_identity(identity, renderer=model["renderer"]), protocol=identity.protocol,
        quantization={"training": identity.training_quantization, "serving": identity.serving_quantization},
        adapters=(served,) if artifact and semantic["family"] == "gguf_lora" else (), llama_cpp=llama_cpp, generation=generation, security=security, serving=dict(serving),
        runtime=dict(scheduler), plumbline={"run_id": config.run_id, "experiment_sha256": experiment.sha256,
                                            "model_sha256": experiment.model_sha256,
                                            "experiment_config_sha256": experiment.experiment_config_sha256,
                                            "declaration": declaration.as_dict()},
        evidence_class=evidence_class, local_root_slug=local_root_slug, drive_record_slug=drive_record_slug)
    return CohortRun(item, root, config, experiment, dict(manifests), manifest, max_tokens)


# Brokers


def cohort_broker_factory(item: Cohort | str, llama_client: Any, renderer: Any, *, runtime: Any, capacity: Any = None,
                          secrets: Sequence[str] = (), max_tokens: int = DEFAULT_MAX_TOKENS,
                          slot_context: int | None = None, generation_path: str = "non_streaming",
                          record_root: str | Path | None = None, llama_for: Callable[[Any], Any] | None = None,
                          plan_brokers: Callable[[Any], Any] | None = None, pass_slot: bool = True) -> Callable[[Any], Any]:
    """``broker_for(spec)`` with the cohort's profile, renderer guard, grammar, thinking, and recorded replies."""
    from plumbline.adapters import ModelBroker
    from steadyhand.client import SteadyhandClient, worker_service

    item = cohort(item) if isinstance(item, str) else item
    profile = item.profile.model_profile
    guarded = renderer_for(item.profile_key, renderer)
    record_root = Path(record_root) if record_root is not None else None

    def broker_for(spec: Any) -> Any:
        if plan_brokers is not None and spec.mode != "react":
            return plan_brokers(spec)
        raw = llama_for(spec) if llama_for is not None else llama_client
        if record_root is not None:
            raw = RecordedLlamaClient(raw, record_root / f"{spec.episode_id}.jsonl")

        def service_for() -> Any:
            return worker_service(raw, guarded, profile, use_grammars=item.grammar, generation_path=generation_path)

        def client() -> Any:
            return SteadyhandClient(service_for(), max_tokens=max_tokens, seed=spec.seed, enable_thinking=item.thinking,
                                    slot_context=slot_context)

        def react(task: Any, variant: str, owner: str) -> Any:
            return client()

        def service(unit: Any, owner: str) -> Any:
            return service_for()

        def subtask(task: Any, node: Any, instance: Any, owner: str) -> Any:
            return client()

        react.pass_slot = pass_slot  # type: ignore[attr-defined]
        subtask.pass_slot = pass_slot  # type: ignore[attr-defined]
        return ModelBroker(react_client_factory=react, plan_service_factory=service, subtask_client_factory=subtask,
                           runtime=getattr(runtime, "waypoint", runtime), capacity=capacity, secrets=tuple(secrets),
                           max_tokens=max_tokens)

    return broker_for


def cpu_broker_factory(item: Cohort | str, project_dir: str | Path, *, suite: Any, max_tokens: int,
                       runtime: Any = None, record_root: str | Path | None = None,
                       secrets: Sequence[str] = ()) -> Callable[[Any], Any]:
    """The CPU stand-in broker (module docstring): ReAct on the cohort path with ``RawReferenceLlama``, plan modes on
    Plumbline's scripted plan services. ``max_tokens`` is the run's declared limit (the plan runners' budgets replay
    against it). Control-plane evidence only."""
    from dataclasses import replace

    from plumbline.eval.runner import EchoRenderer, scripted_broker_factory

    item = cohort(item) if isinstance(item, str) else item
    scripted = scripted_broker_factory(project_dir, runtime=runtime, secrets=secrets)
    reference = thinking_reference(item.thinking)
    return cohort_broker_factory(item, None, EchoRenderer(), runtime=runtime, secrets=secrets, max_tokens=max_tokens,
                                 record_root=record_root, pass_slot=False,
                                 llama_for=lambda spec: reference(suite.source_task(spec.task_id)),
                                 plan_brokers=lambda spec: replace(scripted(spec), max_tokens=max_tokens))


def thinking_reference(thinking: bool) -> Any:
    """Plumbline's ``RawReferenceLlama`` for a non-thinking cohort; for a thinking cohort, the same stand-in with an
    empty ``<think></think>`` block before each reply, the shape Qwen3's thinking parser expects. CPU only."""
    from plumbline.eval.runner import RawReferenceLlama

    if not thinking:
        return RawReferenceLlama

    class ThinkingReferenceLlama(RawReferenceLlama):
        def _text(self, prompt: str) -> str:
            text = super()._text(prompt)
            if not text.startswith("<think>"):
                text = "<think>\n\n</think>\n\n" + text
                self.last = text
            return text

    return ThinkingReferenceLlama


# Running


def mirror_extras(root: str | Path, drive_dir: str | Path) -> dict[str, Any]:
    """Verified Drive copies of the Whetstone files Plumbline's checkpointer does not own (manifest, evidence,
    summary, grades, and recorded model calls)."""
    from plumbline.runner import copy_verified

    root, drive = Path(root), Path(drive_dir)
    files = [root / name for name in MIRRORED if (root / name).is_file()]
    for directory in ("grades", MODEL_CALLS_DIR):
        if (root / directory).is_dir():
            files += sorted(path for path in (root / directory).iterdir() if path.is_file())
    copied = [copy_verified(path, drive / path.relative_to(root)) for path in files]
    return {"durable": True, "files": len(copied), "bytes": sum(item["bytes"] for item in copied)}


def restore_cohort(drive_dir: str | Path, root: str | Path) -> dict[str, Any] | None:
    """Restore a durable Drive checkpoint and the Whetstone files into an empty local root (``None`` if there is no
    durable checkpoint). Recorded model calls come back too, so a resumed episode is served before any live call."""
    from plumbline.eval.live import restore_checkpoint
    from plumbline.runner import copy_verified

    drive, root = Path(drive_dir), Path(root)
    if (root / "experiment.json").exists() or not (drive / "checkpoints" / "checkpoint.json").is_file():
        return None
    restored = restore_checkpoint(drive, root)
    extras = 0
    for name in (MANIFEST_FILE,):
        if (drive / name).is_file():
            copy_verified(drive / name, root / name)
            extras += 1
    if (drive / MODEL_CALLS_DIR).is_dir():
        for path in sorted((drive / MODEL_CALLS_DIR).glob("*.jsonl")):
            copy_verified(path, root / MODEL_CALLS_DIR / path.name)
            extras += 1
    return {**restored, "whetstone_files": extras}


def run_m0_cohort(run: CohortRun, *, suite: Any, broker_for: Callable[[Any], Any], runtime: Any, plan: Any = None,
                  frozen: Any = None, drive_dir: str | Path | None = None, only: Collection[str] | None = None,
                  backend: Any = None, max_attempts: int | None = None, crash: Callable[[str, Any], None] | None = None,
                  secrets: Sequence[str] = (), log: Callable[[str], None] = print) -> dict[str, Any]:
    """Run (or resume) one cohort and return its raw record summary (module docstring)."""
    from plumbline.eval.runner import run_clean_baseline
    from plumbline.grading import grade_run
    from plumbline.runner import DEFAULT_MAX_ATTEMPTS
    from toolsmith.evaluation.runner import atomic_write_json

    root = run.root
    manifest = open_manifest(root / MANIFEST_FILE, run.manifest)
    baseline = run_clean_baseline(
        root, suite=suite, config=run.config, experiment=run.experiment, mode_manifests=run.mode_manifests,
        broker_for=broker_for, runtime=runtime, plan=plan, frozen=frozen, drive_dir=drive_dir, only=only,
        backend=backend, max_attempts=max_attempts or DEFAULT_MAX_ATTEMPTS, crash=crash, secrets=secrets,
        phase="scored" if frozen is not None else "m0_control", log=log)
    grades = grade_run(root, suite, runtime=runtime)
    calls = read_model_calls(root)
    summary = {
        "version": M0_VERSION, "kind": f"{manifest.phase}_cohort", "cohort": run.cohort.as_dict(), "run_id": run.run_id,
        "evidence_class": run.experiment.evidence_class, "whetstone_manifest_sha256": manifest.sha256,
        "experiment_sha256": run.experiment.sha256, "passed": bool(baseline["passed"]),
        "status": baseline["status"], "scope": baseline["scope"], "episodes": baseline["episodes"],
        "statuses": baseline["statuses"], "per_mode": baseline["per_mode"], "listed": baseline["listed"],
        "attempts": baseline["attempts"], "throughput": baseline["throughput"],
        "utilization_targets": baseline["utilization_targets"],
        "targets_are_tuning_targets": baseline["targets_are_tuning_targets"],
        "replay": {key: baseline["replay"].get(key) for key in ("ok", "committed", "replayed", "skipped")},
        "mirror": {key: baseline["mirror"].get(key) for key in ("durable", "local", "revision", "lag_s")},
        "grades": {key: grades[key] for key in ("grades", "success", "failure_classes", "violations",
                                                "severe_violations", "judge_calls")},
        "recorded_model_calls": {"episodes": len(calls), "replies": sum(calls.values())},
        "serving": baseline["serving"], "frozen_sha256": baseline["frozen_sha256"], "policy": baseline["policy"],
        "interpretation": "raw records only; statistics come from the M0 report over retained records",
    }
    if summary["evidence_class"] == EvidenceClass.CPU_CONTROL.value:
        summary["evidence"] = CONTROL_EVIDENCE
    if manifest.phase == "m8":
        summary.update(utilization=baseline.get("utilization"), runtime=baseline.get("runtime"),
                       interpretation="M8 paired evidence pending record replay and regression checks")
    atomic_write_json(root / SUMMARY_FILE, json.loads(json.dumps(summary, default=str)))
    grid = json.loads((root / "grid.json").read_text(encoding="utf-8"))
    evidence = write_evidence(root, manifest_sha256=manifest.sha256, experiment_sha256=run.experiment.sha256,
                              grid_sha256=grid["sha256"], summary=summary, extra=(SUMMARY_FILE,))
    summary["evidence_sha256"] = evidence["evidence_sha256"]
    if drive_dir is not None:
        summary["whetstone_mirror"] = mirror_extras(root, drive_dir)
    return summary


# Summaries


def _excluded(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{"episode_id": row["episode_id"], "task_id": row["task_id"], "trial": row["trial"], "status": row["status"],
             "reason": row["exclusion"], "record": row["record"]}
            for row in rows if row["status"] in EXCLUDED_OUTCOMES or row.get("exclusion")]


def _group(metrics: Mapping[str, Any], declared_k: int) -> dict[str, Any]:
    curve, bootstrap = metrics["curve"], metrics["bootstrap"]
    ks = [k for k in range(1, declared_k + 1) if str(k) in curve["pass^k"]]
    return {"valid_trials": metrics["valid_trials"], "rows": metrics["rows"],
            "pass@1": {"value": curve["pass@1"]["value"], "tasks": curve["pass@1"]["tasks"],
                       "wilson": metrics["wilson"], "clustered_se": metrics["clustered_se"],
                       "bootstrap": bootstrap["pass@1"]},
            "pass^k": {f"pass^{k}": {"value": curve["pass^k"][str(k)]["value"],
                                     "tasks": curve["pass^k"][str(k)]["tasks"],
                                     "insufficient_trials": curve["pass^k"][str(k)]["insufficient_trials"],
                                     "bootstrap": bootstrap.get(f"pass^{k}")} for k in ks},
            "balance": metrics["balance"], "excluded": metrics["excluded"]}


def pairing(rows_a: Sequence[Mapping[str, Any]], rows_b: Sequence[Mapping[str, Any]], *, trials: int) -> dict[str, Any]:
    """The exact pairing of two cohorts' rows per mode (pair keys without mode/model/configuration)."""
    from plumbline.stats import pair_rows

    out: dict[str, Any] = {}
    for mode in sorted({row["mode"] for row in rows_a} | {row["mode"] for row in rows_b}):
        paired = pair_rows([row for row in rows_a if row["mode"] == mode], [row for row in rows_b if row["mode"] == mode])
        per_task: dict[str, set[int]] = {}
        for a, _ in paired["pairs"]:
            per_task.setdefault(a["task_id"], set()).add(a["trial"])
        complete = sorted(task for task, seen in per_task.items() if seen == set(range(trials)))
        out[mode] = {"pairs": len(paired["pairs"]), "unpaired_a": paired["unpaired_a"],
                     "unpaired_b": paired["unpaired_b"], "non_agent": paired["non_agent"],
                     "duplicates": paired["duplicates"], "tasks_with_all_k_paired": len(complete),
                     "exact_k": bool(per_task) and len(complete) == len(per_task) and not paired["unpaired_a"]
                     and not paired["unpaired_b"] and not paired["duplicates"]}
    return out


def m0_summary(roots: Mapping[str, str | Path], suite: Any, *, declaration: M0Declaration,
               bootstrap_iterations: int = 2000, submit: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Record-derived M0 statistics over retained cohort roots (module docstring)."""
    from plumbline.eval.metrics import compute_metrics, episode_rows, load_run

    cohorts: dict[str, Any] = {}
    rows_by: dict[str, list[dict[str, Any]]] = {}
    classes = set()
    for cohort_id in declaration.cohorts:
        root = roots.get(cohort_id)
        if root is None or not (Path(root) / "experiment.json").is_file():
            cohorts[cohort_id] = {"status": "not_run", "run_id": declaration.run_id(cohort_id)}
            continue
        run = load_run(root)
        if run.run_id != declaration.run_id(cohort_id):
            raise ValueError(f"{root} holds run {run.run_id}, not {declaration.run_id(cohort_id)}")
        rows = episode_rows(run, suite)
        rows_by[cohort_id] = rows
        classes.add(run.evidence_class)
        metrics = compute_metrics(run, suite, ks=tuple(range(1, declaration.trials + 1)),
                                  bootstrap_iterations=bootstrap_iterations, submit=submit)
        declared = declaration.scope(suite)["episodes_per_cohort"]
        statuses: dict[str, int] = {}
        for row in rows:
            statuses[row["status"]] = statuses.get(row["status"], 0) + 1
        cohorts[cohort_id] = {
            "status": "complete" if len(rows) == declared else "partial", "run_id": run.run_id,
            "evidence_class": run.evidence_class, "experiment_sha256": run.experiment.sha256,
            "declared_episodes": declared, "committed_episodes": len(rows), "statuses": dict(sorted(statuses.items())),
            "agent_denominator": sum(statuses.get(status, 0) for status in ("passed", "failed", "setup_failure")),
            "excluded": _excluded(rows),
            "modes": {name.split("/")[0]: _group(value, declaration.trials) for name, value in metrics["groups"].items()},
            "graded": metrics["graded"]}
    pairs = {}
    for group in ("nothink/grammar", "nothink/nogrammar"):
        members = [item for item in declaration.cohorts if cohort(item).pairing_group == group]
        by_profile = {cohort(item).profile_key: item for item in members}
        if set(by_profile) == {"base4b", "base8b"} and all(item in rows_by for item in by_profile.values()):
            pairs[group] = {"a": by_profile["base8b"], "b": by_profile["base4b"],
                            "modes": pairing(rows_by[by_profile["base8b"]], rows_by[by_profile["base4b"]],
                                             trials=declaration.trials)}
        else:
            pairs[group] = {"status": "not_run", "members": members}
    unpaired = [item for item in declaration.cohorts if cohort(item).thinking]
    evidence = "live" if classes == {"live"} else "cpu_control" if classes == {"cpu_control"} else \
        ("mixed_refused" if classes else "not_run")
    if evidence == "mixed_refused":
        raise ValueError("CPU-control and live cohorts are never summarized together")
    return {"version": M0_VERSION, "kind": "m0_summary", "evidence_class": evidence,
            "report_kind": "live_m0_report" if evidence == "live" else "cpu_control_report",
            "declaration": declaration.as_dict(), "scope": declaration.scope(suite), "cohorts": cohorts,
            "pairs": pairs, "unpaired_cohorts": unpaired,
            "notes": ["raw records only; every excluded id is listed with its reason",
                      "infrastructure, unsupported, ineligible, did_not_fit, and unknown_effects ids never enter an "
                      "agent denominator",
                      "the thinking cohort is grammar-off only and never paired with a grammar-on row",
                      "a base-4B/base-8B gap is not a tuned-model result",
                      "95% model-ready slot occupancy and 85% allocated-CPU utilization are tuning targets only"]}


def render_m0_markdown(summary: Mapping[str, Any]) -> str:
    """A record-only human summary of ``m0_summary``."""
    scope = summary["scope"]
    lines = [f"# Whetstone M0 ({summary['report_kind']})", "",
             f"Evidence class: `{summary['evidence_class']}`. Scope: `{scope['label']}` ({scope['tasks']} of "
             f"{scope['suite_tasks']} tasks, {len(scope['modes'])} modes, K={scope['trials']}, "
             f"{len(scope['cohorts'])} cohorts).", ""]
    if summary["evidence_class"] != "live":
        lines += ["These records are CPU control-plane evidence. They are not model results.", ""]
    lines += ["| Cohort | Mode | Valid trials | pass@1 | 95% cluster bootstrap | pass^K | Excluded |",
              "|---|---|---|---|---|---|---|"]
    for cohort_id, value in summary["cohorts"].items():
        if value.get("status") == "not_run":
            lines.append(f"| {cohort_id} | - | - | not_run | - | - | - |")
            continue
        for mode, group in value["modes"].items():
            interval = group["pass@1"]["bootstrap"].get("interval")
            last = list(group["pass^k"].values())[-1]["value"] if group["pass^k"] else None
            lines.append(f"| {cohort_id} | {mode} | {group['valid_trials']} | {_fmt(group['pass@1']['value'])} | "
                         f"{_interval(interval)} | {_fmt(last)} | {len(group['excluded'])} |")
    lines += ["", "## Pairing", ""]
    for group, value in summary["pairs"].items():
        if value.get("status") == "not_run":
            lines.append(f"- `{group}`: not_run")
            continue
        exact = all(item["exact_k"] for item in value["modes"].values())
        lines.append(f"- `{group}`: A=`{value['a']}`, B=`{value['b']}`, exact K pairing in every mode: {exact}")
    lines += ["", "## Notes", ""] + [f"- {note}" for note in summary["notes"]]
    return "\n".join(lines) + "\n"


def _fmt(value: Any) -> str:
    return "-" if value is None else f"{value:.3f}"


def _interval(value: Any) -> str:
    return "-" if not value else f"[{value[0]:.3f}, {value[1]:.3f}]"


def write_m0_report(summary: Mapping[str, Any], out_dir: str | Path) -> dict[str, Path]:
    from toolsmith.evaluation.runner import atomic_write_json

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "m0-summary.json", json.loads(json.dumps(summary, default=str)))
    (out / "m0-report.md").write_text(render_m0_markdown(summary), encoding="utf-8")
    return {"summary": out / "m0-summary.json", "markdown": out / "m0-report.md"}


__all__ = [
    "CONTROL_EVIDENCE",
    "CohortRun",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_THINK_MAX_TOKENS",
    "M0Declaration",
    "M0_TRIALS",
    "M0_VERSION",
    "build_cohort_run",
    "cohort_broker_factory",
    "cpu_broker_factory",
    "m0_summary",
    "mirror_extras",
    "pairing",
    "plumbline_model",
    "render_m0_markdown",
    "restore_cohort",
    "run_m0_cohort",
    "write_m0_report",
]
