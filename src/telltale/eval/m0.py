"""Reference M0. The Plumbline queue owns attempts, timings and committed artifact identities."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp

from plumbline.manifest import link_file
from plumbline.runner import attempt_relative, copy_verified, write_json_durably

from ..locks import load_lock
from ..processes import digest
from ..slo import TaskObservation, goodput
from .baseline import declare_baseline, resolve_baseline


def barrier(slo, baseline="reference", *, artifact=None, frozen=None):
    resolution = resolve_baseline(declare_baseline(slo, load_lock()), artifact_root=artifact, frozen_run=frozen)
    item = resolution["baselines"][baseline]
    if baseline == "day8_whetstone" and item.get("field", "") == "artifact":
        return item
    if not slo.approved:
        return {"status": "not_run", "reason_code": slo.scoring_status(), "baselines": resolution["baselines"]}
    return item


def summarize(root, slo, committed, attempts, expected):
    slo.require_approved()
    if not committed or {r["episode_id"] for r in committed} != set(expected) or len(committed) != len(expected):
        raise ValueError("incomplete grid")
    rows = {r["attempt_id"]: r for r in attempts}
    stamp = datetime.fromisoformat
    start = min(stamp(r["started_at"]) for r in attempts)
    ordered = sorted(committed, key=lambda r: stamp(rows[r["attempt_id"]]["finished_at"]))
    observations = []
    coverage = []
    for index, row in enumerate(ordered):
        attempt = rows[row["attempt_id"]]
        end = stamp(attempt["finished_at"])
        wall = (end - stamp(attempt["started_at"])).total_seconds()
        if wall < 0:
            raise ValueError("clock_unaligned")
        evidence = row["evidence"]
        if attempt.get("episode_id", row["episode_id"]) != row["episode_id"]:
            raise ValueError("episode identity")
        link = evidence.get("telltale")
        steps = []
        if link:
            path = Path(root) / link["path"]
            if (
                not path.resolve().is_relative_to(Path(root).resolve())
                or path.stat().st_size != link["bytes"]
                or digest(path) != link["sha256"]
            ):
                raise ValueError("telltale/sha256")
            summary = json.loads(path.read_text())
            if summary["evidence_class"] != "live" or summary["episode_id"] != row["episode_id"]:
                raise ValueError("telltale/identity")
            if summary["status"] == "ok":
                steps = summary["steps"]
        complete = steps and all(s["ttft_ms"] is not None and s["tpot_ms"] is not None for s in steps)
        warmup = index < slo.document["warmup"]["excluded_tasks_per_phase"]
        observations.append(
            TaskObservation(
                row["episode_id"],
                row["status"],
                evidence["oracle_passed"],
                tuple(s["ttft_ms"] for s in steps) if complete else (),
                tuple(s["tpot_ms"] for s in steps) if complete else (),
                wall_s=wall,
                warmup=warmup,
            )
        )
        coverage.append(
            {
                **{k: row[k] for k in ("episode_id", "task_id", "mode", "trial", "seed", "status")},
                "wall_s": wall,
                "warmup": warmup,
                "correct": evidence["oracle_passed"],
                "steps": steps,
            }
        )
    return dict(
        version=1,
        evidence_class="live",
        coverage=coverage,
        goodput=goodput(observations, slo, whole_phase_wall_s=(end - start).total_seconds()),
    )


class Evidence:
    """Attach measured buffered attempts to each factory before an episode is run."""

    def __init__(self, factory, run_id):
        self.factory = factory
        self.run_id = run_id
        self.pending = {}

    def broker(self, spec):
        from ..integrations.toolsmith import ToolsmithTracing
        from ..telemetry import OtelTelemetry

        telemetry = OtelTelemetry(run_id=self.run_id, episode_id=spec.episode_id, evidence="live", keep_spans=True)
        timings = {}
        self.pending[spec.episode_id] = (telemetry, timings)
        broker = self.factory(spec)

        def wrap(factory):
            def create(*args, **kwargs):
                item = factory(*args, **kwargs)
                service = getattr(item, "service", item)
                service.tracing = ToolsmithTracing(telemetry, timings=timings)
                return item

            if getattr(factory, "pass_slot", False):
                create.pass_slot = True
            return create

        for name in ("react_client_factory", "subtask_client_factory", "plan_service_factory"):
            if factory := getattr(broker, name):
                setattr(broker, name, wrap(factory))
        return broker

    def link(self, root, spec, attempt, agent):
        from ..recording import SpanRecorder

        telemetry, timings = self.pending.pop(spec.episode_id)
        directory = root / attempt_relative(spec.episode_id, attempt)
        spans = directory / "telltale-spans.jsonl"
        steps = []
        with SpanRecorder(spans, synchronous=True) as recorder:
            for row in telemetry.spans:
                recorder.submit(row)
                if "telltale.attempt" in row["attributes"]:
                    values = timings.get(row["span_id"], {})
                    steps.append(
                        dict(
                            span_id=row["span_id"],
                            ttft_ms=row["attributes"].get("telltale.client_ttft_ms"),
                            tpot_ms=values.get("predicted_per_token_ms"),
                            backend=values,
                        )
                    )
        recorder.raise_for_storage()
        summary = directory / "telltale-summary.json"
        write_json_durably(
            summary,
            dict(
                version=1,
                evidence_class="live",
                episode_id=spec.episode_id,
                status=recorder.health()["status"],
                steps=steps,
            ),
        )
        return [link_file(root, p) for p in [summary, spans] if p.exists()]


def reference(slo, root, drive, run_id, plan, envelope, budget, activate, stop, renderer, key, secrets):
    """Unscored bounded search, a cold restart, then the declared grid on the frozen runtime."""
    if not slo.approved:
        return barrier(slo)
    from plumbline.eval import tuning
    from plumbline.eval.runner import (
        build_mode_manifests,
        live_broker_factory,
        live_mode_configs,
    )
    from plumbline.grid import RunConfig, TrialSpec, build_experiment
    from plumbline.replay import replay_queue
    from plumbline.runner import Checkpointer, EpisodeRunner, prepare_run
    from plumbline.suite import load_suite
    from toolsmith.backends import LlamaCppClient
    from toolsmith.protocols import QWEN3_PROFILE
    from waypoint.runtime import serving_record

    from ..profiles import PRIMARY, profile_identity
    from ..runtime import TelltaleRuntime

    suite = load_suite()
    lock = load_lock()
    model = profile_identity(PRIMARY, lock)
    modes = tuple(slo.document["population"]["modes"])
    workload = tuning.autotune_workload(suite, modes=modes)
    generation = {"generation_path": "buffered_stream", "temperature": 0.0, "slo_sha256": slo.sha256}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    def identity(p):
        return dict(
            model=model, generation=generation, serving=serving_record(p, generation_path="buffered_stream")
        )

    def manifests(p, directory, ids, repeats, scheduler):
        return build_mode_manifests(
            suite,
            run_id=run_id,
            task_ids=ids,
            repeats=repeats,
            **identity(p),
            scheduler=scheduler,
            evidence="live",
            local_root=directory / "wp",
            modes=modes,
            mode_configs=live_mode_configs(QWEN3_PROFILE.model),
        )

    def factory(client, runtime, p):
        return live_broker_factory(
            client,
            renderer,
            QWEN3_PROFILE,
            runtime=runtime,
            secrets=secrets,
            slot_context=p.per_slot_context,
            generation_path="buffered_stream",
        )

    drive = Path(drive)
    frozen_path = root / "frozen.json"
    directory = root / "experiment"
    if (drive / "frozen.json").is_file() and not frozen_path.exists():
        copy_verified(drive / "frozen.json", frozen_path)
    if (drive / "checkpoints/checkpoint.json").exists() and not directory.exists():
        from plumbline.eval.live import restore_checkpoint

        if not frozen_path.exists():
            raise ValueError("missing frozen configuration")
        restore_checkpoint(drive, directory)
    if frozen_path.exists():
        from tidemark.eval.serving import CapacityPlan

        saved = json.loads(frozen_path.read_text())
        frozen = tuning.PlumblineFrozen.from_dict(saved["frozen"])
        plan = CapacityPlan.from_dict(saved["plan"])
        if (
            frozen.data["slo"] != slo.sha256
            or frozen.model != model
            or frozen.packages["lock"] != lock.file_sha256
        ):
            raise ValueError("frozen identity")
    else:
        tune_root = Path(mkdtemp(dir=root, prefix="autotune-"))
        dimensions, fixed = tuning.plumbline_dimensions(plan, envelope, budget)

        def evaluate(p, index, dimension, value):
            with LlamaCppClient(server.base_url, key, timeout=900) as client:
                return tuning.evaluate_plumbline_candidate(
                    p,
                    index,
                    dimension,
                    value,
                    suite=suite,
                    run_root=tune_root,
                    workload=workload,
                    experiment_for=lambda cfg, p: build_experiment(
                        cfg, suite, **identity(p), evidence_class="live"
                    ),
                    manifests_for=lambda p, d: manifests(p, d, workload["task_ids"], 1, {}),
                    broker_factory=lambda runtime, p: factory(client, runtime, p),
                    runtime_factory=lambda p, d: TelltaleRuntime.from_capacity(p, stage="autotune"),
                    secrets=secrets,
                )

        def restart(p):
            nonlocal server
            try:
                server = activate(p)
                return {"ok": True}
            except RuntimeError:
                return {"ok": False, "reason": "did_not_fit"}

        server = activate(plan)
        try:
            result = tuning.run_plumbline_autotune(
                plan, dimensions, evaluate, restart=restart, fixed=fixed, max_candidates=3
            )
        finally:
            stop()
        if not result.selected_measurement.eligible:
            return {"status": "not_run", "reason_code": "insufficient_evidence:autotune"}
        plan = result.selected
        with TelltaleRuntime.from_capacity(plan) as runtime:
            frozen = tuning.freeze_plumbline(
                result,
                runtime_record=runtime.record(plan),
                hardware_key={"gpu": envelope.gpu_name, "cap": envelope.compute_cap},
                build=model["llama_cpp"],
                model=model,
                llama_cpp={"build": model["llama_cpp"]},
                packages={"lock": lock.file_sha256},
                data={"slo": slo.sha256},
                workload=workload,
            )
        write_json_durably(frozen_path, dict(plan=plan.as_dict(), frozen=frozen.as_dict()))
    if (drive / "frozen.json").exists() and digest(drive / "frozen.json") != digest(frozen_path):
        raise ValueError("frozen configuration changed")
    copy_verified(frozen_path, drive / "frozen.json")
    if barrier(slo, frozen=frozen.runtime)["status"] != "resolved":
        raise ValueError("unresolved baseline")
    seeds = slo.document["seeds"]
    trials = TrialSpec(slo.document["population"]["trials_per_task"], base_seed=seeds[0])
    if list(trials.seeds) != seeds:
        raise ValueError("unrepresentable trial seeds")
    ids = tuple(t.task_id for t in suite.tasks)
    scheduler = frozen.scheduler_identity()
    server = activate(plan)
    try:
        with (
            TelltaleRuntime.from_capacity(plan, stage="scored", frozen=frozen) as runtime,
            LlamaCppClient(server.base_url, key, timeout=900) as client,
        ):
            cfg = RunConfig(run_id, ids, trials, runtime.plan.workers, modes=modes)
            experiment = build_experiment(cfg, suite, **identity(plan), scheduler=scheduler, evidence_class="live")
            opened = prepare_run(directory, cfg, experiment, suite, frozen_sha256=frozen.sha256, secrets=secrets)
            checkpoint = Checkpointer(directory, opened.queue, drive_dir=drive, submit=runtime.submit_io)
            evidence = Evidence(factory(client, runtime, plan), run_id)
            with EpisodeRunner(
                opened,
                suite,
                mode_manifests=manifests(plan, directory, ids, trials.trials, scheduler),
                broker_for=evidence.broker,
                runtime=runtime,
                evidence_hook=evidence.link,
                checkpointer=checkpoint,
            ) as runner:
                runtime.set_phase("scored")
                try:
                    runner.run()
                finally:
                    mirror = checkpoint.drain()
                    if not mirror.get("durable"):
                        raise ValueError("M0 mirror incomplete")
                committed, attempts = opened.queue.committed(), opened.queue.attempts()
            if not replay_queue(directory, suite).ok:
                raise ValueError("M0 replay")
            result = summarize(directory, slo, committed, attempts, [e.episode_id for e in opened.grid.episodes])
            result.update(frozen_sha256=frozen.sha256, utilization=runtime.utilization(), runtime=runtime.stats())
            return result
    finally:
        stop()
