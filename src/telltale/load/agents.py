"""Pace Plumbline claims without taking ownership of retries or effects."""

import json
import time
from dataclasses import asdict
from functools import wraps
from pathlib import Path

from plumbline.manifest import link_file
from plumbline.runner import (
    Checkpointer,
    EpisodeRunner,
    attempt_relative,
    prepare_run,
    write_json_durably,
)
from toolsmith.evaluation.models import canonical_hash

from ..eval.m0 import Evidence
from ..processes import digest
from .arrivals import schedule
from .spec import local


class LiveAgentDriver:
    def __init__(self, endpoint, *, phase, boundary, arrivals):
        if phase != "live_agent" or boundary not in ("store", "disposable_sandbox"):
            raise ValueError("explicit phase and effect boundary required")
        self.endpoint, self.boundary, self.arrivals = local(endpoint), boundary, arrivals

    def run(
        self,
        root,
        config,
        experiment,
        suite,
        *,
        manifests,
        broker_for,
        runtime=None,
        backend=None,
        drive=None,
        secrets=(),
        trace_fraction=1,
        crash=None,
        max_attempts=3,
        gateway=None,
        tool_wait=(),
        isolate_tool_wait=False,
        wrap_evidence=None,
    ):
        root = Path(root)
        if any(suite.by_id()[key].environment != "store" for key in config.task_ids):
            if (
                self.boundary != "disposable_sandbox"
                or backend is None
                or not getattr(backend, "identity", None)
            ):
                raise ValueError("unsupported:sandbox")
        offsets = schedule(self.arrivals)
        if (
            len(offsets)
            != len(config.task_ids) * len(config.modes) * len(config.conditions) * config.trials.trials
        ):
            raise ValueError("invalid_workload:count")
        if trace_fraction not in (0, 0.1, 1):
            raise ValueError("invalid_workload:sampling")
        if tool_wait and not isolate_tool_wait or (gateway or tool_wait) and config.modes != ("react",):
            raise ValueError("unsupported:episode_controls")
        shape = canonical_hash(
            dict(
                guard=gateway.identity_sha256 if gateway else None,
                tool_wait=[asdict(p) for p in tool_wait],
                endpoint=self.endpoint,
                boundary=self.boundary,
                arrivals=asdict(self.arrivals),
                sampling=trace_fraction,
                attempts=max_attempts,
            )
        )
        if drive and (Path(drive) / "checkpoints/checkpoint.json").exists() and not root.exists():
            from plumbline.eval.live import restore_checkpoint

            restore_checkpoint(drive, root)
        opened = prepare_run(root, config, experiment, suite, frozen_sha256=shape, secrets=secrets)
        queue = opened.queue
        checkpoint = Checkpointer(root, queue, drive_dir=drive, submit=runtime.submit_io if runtime else None)
        live = experiment.evidence_class == "live"
        evidence = Evidence(broker_for, config.run_id)
        indices = {e.episode_id: i for i, e in enumerate(opened.grid.episodes)}
        sampled = {
            k
            for k, i in indices.items()
            if live and int(canonical_hash([self.arrivals.seed, i])[:8], 16) / 2**32 < trace_fraction
        }
        starts = {}
        steps = {}

        def before(key):
            due = origin + offsets[indices[key]]
            time.sleep(max(0, due - time.monotonic()))
            starts[key] = (due, time.monotonic())

        def broker(spec):
            item = evidence.broker(spec) if spec.episode_id in sampled else broker_for(spec)
            if gateway or tool_wait:
                from .controls import Controls

                item.episode_controls = Controls(gateway, tool_wait, spec.seed)
            stamps = steps[spec.episode_id] = []

            def timed(factory):
                @wraps(factory)
                def create(*args, **kwargs):
                    client = factory(*args, **kwargs)
                    service = getattr(client, "service", client)
                    if hasattr(service, "chat"):
                        chat = service.chat

                        @wraps(chat)
                        def call(*a, **kw):
                            begin = time.monotonic()
                            try:
                                return chat(*a, **kw)
                            finally:
                                stamps.append((begin, time.monotonic()))

                        service.chat = call
                    return client

                return create

            for name in ("react_client_factory", "subtask_client_factory", "plan_service_factory"):
                if factory := getattr(item, name):
                    setattr(item, name, timed(factory))
            return item

        def link(directory, spec, attempt, agent):
            key = spec.episode_id
            due, start = starts[key]
            end = time.monotonic()
            path = directory / attempt_relative(key, attempt) / "telltale-summary.json"
            links = []
            data = dict(
                version=1,
                episode_id=key,
                evidence_class=experiment.evidence_class,
                steps=[],
                status="untraced",
            )
            first = None
            if key in sampled:
                telemetry, _ = evidence.pending[key]
                for span in telemetry.spans:
                    ttft = span["attributes"].get("telltale.client_ttft_ms")
                    if ttft is not None:
                        stamp = span["monotonic_start_ns"] / 1e9 + ttft / 1000
                        first = min(stamp, first) if first is not None else stamp
                links = [
                    l
                    for l in evidence.link(directory, spec, attempt, agent)
                    if not l.path.endswith("/" + path.name)
                ]
                data = json.loads(path.read_text())
            intervals = sorted(steps.pop(key, []))
            times = [a for a, _ in intervals] + [end]
            if gateway:
                from ..eval.guards import overlap
                from ..guards.recording import read_verdicts

                journal = directory / agent.run_dir / agent.unit_result().journal
                by_key = read_verdicts(journal.with_suffix(".verdicts.jsonl"))
                verdicts = list(by_key.values())
                if hasattr(gateway, "wait_by_step"):
                    data["guard_added_ms"] = gateway.wait_by_step(by_key)
                data["short_ms"] = [
                    v["duration_ms"]
                    for v in verdicts
                    if v["guard"] == "qwen3guard" and v["point"] == "user_input" and v["input_bytes"] <= 512
                ]
                guard = [(v["started_ns"] / 1e6, v["ended_ns"] / 1e6) for v in verdicts]
                data.update(
                    guards_enabled=True,
                    guard_latency_ms=[v["duration_ms"] for v in verdicts],
                    guard_overlap_ms=overlap(guard, [(a * 1000, b * 1000) for a, b in intervals])[
                        "overlapped_ms"
                    ],
                    guard_valid=bool(verdicts) and all(v["status"] == "completed" for v in verdicts),
                )
            data.update(
                steps_ms=[1000 * (b - a) for a, b in zip(times, times[1:])],
                arrival=dict(
                    scheduled_start=due,
                    actual_start=start,
                    first_content=first,
                    completion=end,
                    client_queue=start - due,
                    e2el_including_client_queue=end - due,
                    scheduled_warmup=indices[key] < self.arrivals.warmup,
                ),
                sampled=key in sampled,
                shape=shape,
            )
            write_json_durably(path, data)
            return [*links, link_file(directory, path)]

        workers = min(
            config.block_size,
            self.arrivals.max_outstanding,
            runtime.plan.workers if runtime else config.block_size,
        )
        with EpisodeRunner(
            opened,
            suite,
            mode_manifests=manifests,
            broker_for=broker,
            runtime=runtime,
            workers=workers,
            backend=backend,
            evidence_hook=wrap_evidence(link) if wrap_evidence else link,
            checkpointer=checkpoint,
            crash=crash,
            max_attempts=max_attempts,
        ) as runner:
            origin = time.monotonic()
            try:
                report = runner.run(before_claim=before)
            finally:
                mirror = checkpoint.drain()
            if drive and not mirror.get("durable"):
                raise ValueError("infrastructure:mirror")
            rows = []
            for row in queue.committed():
                ref = row["evidence"].get("telltale")
                data = {}
                if ref:
                    path = (root / ref["path"]).resolve()
                    if not path.is_relative_to(root.resolve()) or digest(path) != ref["sha256"]:
                        raise ValueError("telltale/sha256")
                    data = json.loads(path.read_text())
                    if data["shape"] != shape or data["episode_id"] != row["episode_id"]:
                        raise ValueError("configuration_changed")
                rows.append(
                    dict(
                        episode_id=row["episode_id"],
                        task=row["task_id"],
                        mode=row["mode"],
                        trial=row["trial"],
                        seed=row["seed"],
                        status=row["status"],
                        correct=row["evidence"]["oracle_passed"],
                        replay_clean=bool(row["replay_sha256"]),
                        summary=data,
                    )
                )
            completed = sorted(
                (r["summary"]["arrival"] for r in rows if r["summary"]), key=lambda a: a["completion"]
            )
            for i, arrival in enumerate(completed):
                arrival["warmup"] = i < self.arrivals.warmup
            starts_actual = sorted(r["summary"]["arrival"]["actual_start"] for r in rows if r["summary"])
            achieved = (
                (len(starts_actual) - 1) / (starts_actual[-1] - starts_actual[0])
                if len(starts_actual) > 1 and starts_actual[-1] > starts_actual[0]
                else None
            )
            late = any(
                r["summary"] and r["summary"]["arrival"]["client_queue"] > 1 / self.arrivals.rate
                for r in rows
            )
            return dict(
                achieved_rate=achieved,
                load_not_reached=late,
                version=1,
                evidence_class=experiment.evidence_class,
                rows=rows,
                claims=report.claims,
                complete=report.finished,
                wall_s=report.wall_s,
                resumed=report.claims < len(rows) or bool(report.recovered),
                runtime=runtime.stats() if runtime else None,
                mirror=mirror,
            )
