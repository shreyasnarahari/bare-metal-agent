"""Unscored, locally served Plumbline work and durable unit boundaries."""

import json
import os
import time
import uuid
from contextlib import nullcontext
from pathlib import Path

from plumbline.runner import copy_verified, write_json_durably
from toolsmith.evaluation.models import canonical_hash

from ..load import ArrivalSpec, LiveAgentDriver
from ..locks import load_lock
from ..profiles import PRIMARY, profile_identity
from ..runtime import TelltaleRuntime
from ..tuning import GRID, REFERENCE, TelltaleFrozen


def checkpoint(path, drive, identity, compute):
    """Resume only a verified complete unit. Interrupted attempts stay with Plumbline."""
    key = canonical_hash(identity)
    if drive.exists() and not path.exists():
        copy_verified(drive, path)
    if path.exists():
        saved = json.loads(path.read_text())
        if saved["identity"] != key or saved["sha256"] != canonical_hash(saved["result"]):
            raise ValueError("configuration_changed:checkpoint")
        if drive.exists() and drive.read_bytes() != path.read_bytes():
            raise ValueError("configuration_changed:mirror")
    else:
        result = compute()
        saved = dict(version=1, identity=key, result=result, sha256=canonical_hash(result))
        write_json_durably(path, saved)
    if not drive.exists():
        copy_verified(path, drive)
    return saved["result"]


def repeatability(units, slo):
    from ..slo import meets_slo
    from .tuning import observation

    if not slo.approved:
        return dict(status="not_run:slo_not_approved")
    rates = []
    for unit in units:
        if (
            unit["status"] != "ok"
            or unit["evidence_class"] != "live"
            or not unit["complete"]
            or unit.get("resumed")
        ):
            return dict(status="insufficient_evidence")
        good = 0
        for row in unit["rows"]:
            if not row["replay_clean"] or row["summary"].get("status") != "ok":
                return dict(status="insufficient_evidence")
            obs = observation(row)
            if not obs.warmup:
                if None in obs.ttft_ms + obs.tpot_ms:
                    return dict(status="telemetry_incomplete")
                ok, _ = meets_slo(obs, slo)
                if ok is None:
                    return dict(status="telemetry_incomplete")
                good += bool(ok and obs.correct and obs.outcome == "passed")
        rates.append(good * 60 / unit["wall_s"])
    if len(rates) < 2 or not rates[0]:
        return dict(status="insufficient_evidence", rates=rates)
    return dict(
        status="measured",
        rates=rates,
        within_five_percent=all(abs(r / rates[0] - 1) <= 0.05 + 1e-12 for r in rates),
    )


class ReferenceLoad:
    """Fresh cold starts for every paired window under the same fitted llama.cpp policy."""

    tasks = ("wp_lin_status_01", "wp_fan_largest_note_01")

    def __init__(self, ns, slo):
        from plumbline.suite import load_suite
        from tidemark.eval.serving import CapacityPlan

        self.ns, self.slo = ns, slo
        self.session = ns.setdefault("TELLTALE_LOAD_SESSION", uuid.uuid4().hex)
        source = os.getenv("TELLTALE_TRAFFIC")
        from ..processes import digest

        self.suite = load_suite()
        self.plan = ns["TELLTALE_PLAN"]
        self.local, self.drive = Path(ns["TELLTALE_LOCAL"]), Path(ns["TELLTALE_RECORDS"])
        self.suffix = (
            ns["DRIVE_RECORDS"].name
            + "-"
            + ns["TELLTALE_SHAPE"]
            + ("-wc" if self.plan.affinity == "work_conserving" else "")
        )
        self.lock = load_lock()
        self.model = profile_identity(PRIMARY, self.lock)
        m0 = self.local / ns["telltale_m0_id"] / "frozen.json"
        if m0.exists():
            from plumbline.eval.tuning import PlumblineFrozen

            data = json.loads(m0.read_text())
            frozen = PlumblineFrozen.from_dict(data["frozen"])
            if (
                frozen.policy != self.plan.affinity
                or frozen.model != self.model
                or frozen.packages["lock"] != self.lock.file_sha256
            ):
                raise ValueError("configuration_changed:m0")
            self.plan = CapacityPlan.from_dict(data["plan"])
            frozen.require(self.plan)
        self.guards = ns.get("TELLTALE_GUARD_GATEWAY")
        self.identity = dict(
            source_sha256=digest(Path(source)) if source else None,
            guard_profile=self.guards.identity_sha256 if self.guards else "off",
            plan=self.plan.sha256(),
            slo=slo.identity(),
            lock=self.lock.file_sha256,
            tasks=list(self.tasks),
            grid=GRID,
            reference=REFERENCE,
        )

    def paths(self, phase):
        name = ("tt5-" if phase == "final" else "tt4-") + phase + "-" + self.suffix
        return self.local / name, self.drive / name

    def run(self, phase, label, rate, seed, *, mode="react", trials=3, sampling=1, guard="off", tasks=None,
            evidence=None):
        from plumbline.eval.runner import (
            build_mode_manifests,
            live_broker_factory,
            live_mode_configs,
        )
        from plumbline.grid import RunConfig, TrialSpec, build_experiment
        from toolsmith.backends import LlamaCppClient
        from toolsmith.protocols import QWEN3_PROFILE
        from waypoint.runtime import scheduler_record, serving_record

        local, drive = self.paths(phase)
        identity = dict(
            self.identity,
            guard=guard,
            rate=rate,
            seed=seed,
            mode=mode,
            trials=trials,
            sampling=sampling,
            label=label,
        )
        if tasks is not None:
            identity["tasks"] = list(tasks)
        tasks = tuple(tasks) if tasks is not None else self.tasks
        path = Path("units") / (label + ".json")
        root = local / "experiments" / label

        def measure():
            start = time.monotonic()
            server = self.ns["telltale_activate"](self.plan)
            startup = time.monotonic() - start
            key = self.ns["LOCAL_KEY"]
            secrets = (key, self.ns["HF_TOKEN"])
            from ..load.controls import LoadGateway

            gateway = (
                LoadGateway(
                    self.guards,
                    label,
                    "all" if guard in ("sequential", "concurrent") else guard,
                    sequential=guard == "sequential",
                )
                if guard != "off"
                else nullcontext()
            )
            samples = local / "resources" / (label + ".jsonl")
            with (
                gateway as active,
                TelltaleRuntime.from_capacity(
                    self.plan,
                    stage="autotune",
                    sampler_path=samples,
                    pid_groups=lambda: {"llama_server": [server.process.pid]},
                    disk_path=str(self.local),
                ) as runtime,
                LlamaCppClient(server.base_url, key, timeout=900) as client,
            ):
                runtime.set_phase("autotune")
                cfg = RunConfig(
                    ("tt5-" if phase == "final" else "tt4-") + canonical_hash(identity)[:20],
                    tasks,
                    TrialSpec(trials, base_seed=seed),
                    runtime.plan.workers,
                    modes=(mode,),
                    order_seed=seed,
                )
                generation = dict(
                    generation_path="buffered_stream",
                    temperature=0.0,
                    traffic_sha256=canonical_hash(identity),
                )
                info = dict(
                    model=self.model,
                    generation=generation,
                    serving=serving_record(self.plan, generation_path="buffered_stream"),
                    scheduler=scheduler_record(self.plan),
                )
                experiment = build_experiment(cfg, self.suite, **info, evidence_class="live")
                manifests = build_mode_manifests(
                    self.suite,
                    run_id=cfg.run_id,
                    task_ids=tasks,
                    repeats=trials,
                    **info,
                    evidence="live",
                    local_root=root / "wp",
                    modes=cfg.modes,
                    mode_configs=live_mode_configs(QWEN3_PROFILE.model),
                )
                broker = live_broker_factory(
                    client,
                    self.ns["TELLTALE_FILES"]["renderer"],
                    QWEN3_PROFILE,
                    runtime=runtime,
                    secrets=secrets,
                    slot_context=self.plan.per_slot_context,
                    generation_path="buffered_stream",
                )
                count = trials * len(tasks)
                warmup = 0 if trials == 1 else self.slo.document["warmup"]["excluded_tasks_per_phase"]
                spec = ArrivalSpec(rate, count, cfg.block_size, seed=seed, warmup=warmup)
                driver = LiveAgentDriver(server.base_url, phase="live_agent", boundary="store", arrivals=spec)
                before = time.time_ns()
                result = driver.run(
                    root,
                    cfg,
                    experiment,
                    self.suite,
                    manifests=manifests,
                    broker_for=broker,
                    runtime=runtime,
                    drive=drive / "experiments" / label,
                    secrets=secrets,
                    trace_fraction=sampling,
                    gateway=active,
                    wrap_evidence=evidence,
                )
                sampler = getattr(self.ns.get("TELLTALE_SESSION"), "sampler", None)
                gpu = [s for s in sampler.snapshot() if s["time_ns"] >= before] if sampler else []
                resources = runtime.record(self.plan)
            if samples.exists():
                copy_verified(samples, drive / "resources" / samples.name)
            return dict(
                result,
                status="ok",
                startup_s=startup,
                rate=rate,
                resources=resources,
                utilization=runtime.utilization(("autotune",), warmup_s=0),
                gpu=gpu,
            )

        return checkpoint(local / path, drive / path, identity, measure)

    def matrix(self, loads):
        from .tuning import campaign

        def mode(candidate):
            return "dag" if dict(candidate.settings)["structure"] == "dag" else "react"

        def expected(candidate):
            return {
                seed: [(task, mode(candidate), i, seed + i) for i in range(3) for task in self.tasks]
                for seed in GRID["seeds"]
            }

        def measure(candidate, load, seed):
            changed = [k for k, v in candidate.settings if REFERENCE[k] != v and k != "structure"]
            guard = dict(candidate.settings)["guards"]
            if changed == ["guards"] and self.guards and mode(candidate) == "react":
                changed = []
            if changed:
                return dict(
                    status="unsupported", field=changed[0], reason="requires_separate_engine_or_guard_profile"
                )
            return self.run(
                "tuning",
                f"{candidate.sha256[:16]}-{load}-{seed}",
                loads[load],
                seed,
                mode=mode(candidate),
                guard=guard,
            )

        return campaign(REFERENCE, measure, self.slo, expected)

    def freeze(self, report, loads):
        from plumbline.eval.tuning import PlumblineFrozen
        from waypoint.eval.tuning import FrozenShape
        from waypoint.runtime import scheduler_record, serving_record

        selected = report["candidates"][report["selected"]]
        plan = self.plan
        envelope = self.ns["TELLTALE_ENVELOPE"]
        shape = FrozenShape(
            plan.affinity,
            plan.as_dict(),
            plan.sha256(),
            serving_record(plan),
            scheduler_record(plan),
            dict(gpu=envelope.gpu_name, cap=envelope.compute_cap),
            self.model["llama_cpp"],
            self.model,
        )
        runtime = selected["units"][0]["resources"]
        base = PlumblineFrozen(
            plan.affinity,
            shape.as_dict(),
            runtime,
            self.model,
            dict(build=self.model["llama_cpp"]),
            dict(lock=self.lock.file_sha256),
            dict(slo=self.slo.sha256),
            "cold",
            dict(tasks=list(self.tasks)),
            canonical_hash(self.identity),
            selected["score"],
        )
        identity = dict(
            engine="llama.cpp",
            argv=plan.server_args(self.ns["TELLTALE_HELP"]),
            environment=self.lock.file_sha256,
            model=self.model,
            artifact=self.model["sha256"],
            guard=selected["settings"]["guards"],
            threshold=self.identity["guard_profile"],
            tracing="head",
            sampling=1,
            backend="store",
            loads=loads,
            analyzer=1,
            cache_policy=plan.affinity,
            candidate=selected["settings"],
            slo=self.slo.identity(),
            workload=canonical_hash(self.identity),
            session=self.session,
        )
        return TelltaleFrozen.freeze(base, identity)

    def overhead(self, frozen):
        from ..slo import meets_slo
        from .overhead import study
        from .tuning import observation

        record = frozen.as_dict()
        identity = record["identity"]
        frozen.require(self.plan, identity)
        if identity["workload"] != canonical_hash(self.identity):
            raise ValueError("configuration_changed:workload")
        mode = "dag" if identity["candidate"]["structure"] == "dag" else "react"

        def measure(group, arm):
            if group == "guards" and (not self.guards or mode != "react"):
                return dict(status="unsupported", field="guard_profile")
            sampling = {"off": 0, "head10": 0.1, "head100": 1}[arm] if group == "tracing" else 1
            guard = identity["guard"] if group == "tracing" else arm
            unit = self.run(
                "overhead",
                group + "-" + arm,
                identity["loads"]["medium"],
                GRID["seeds"][0],
                mode=mode,
                trials=51,
                sampling=sampling,
                guard=guard,
            )
            rows = []
            for r in unit["rows"]:
                s = r["summary"]
                if not s or not s["steps_ms"] or unit["resumed"]:
                    return dict(status="insufficient_evidence", unit=unit)
                if s.get("guard_valid") is False:
                    return dict(status="guard_invalid", unit=unit)
                if s["arrival"]["warmup"]:
                    continue
                rows.append(
                    dict(
                        r,
                        condition="clean",
                        repeat=0,
                        load="medium",
                        steps_ms=s["steps_ms"],
                        wall_ms=s["arrival"]["e2el_including_client_queue"] * 1000,
                        sampled=s["sampled"],
                        dropped=s["status"] not in ("ok", "untraced"),
                        guard_overlap_ms=s.get("guard_overlap_ms", 0),
                        short_input=bool(s.get("short_ms")),
                        guard_latency_ms=s.get("short_ms", []),
                        meets_slo=meets_slo(observation(r), self.slo)[0]
                        if self.slo.approved
                        and s["steps"]
                        and all(v["ttft_ms"] is not None and v["tpot_ms"] is not None for v in s["steps"])
                        else None,
                    )
                )
            return dict(
                status="ok",
                group=group,
                arm=arm,
                resources=unit["resources"],
                frozen_sha256=record["sha256"],
                evidence_class="live",
                rows=rows,
                wall_s=unit["wall_s"],
                approved_slo_sha256=self.slo.sha256 if self.slo.approved else None,
            )

        return study(measure)

    def confirm(self, frozen):
        """Only a new notebook session may confirm a prior winner."""
        from plumbline.eval.tuning import measure_run

        from ..tuning import confirm_frozen

        saved = frozen.as_dict()["identity"]
        if saved["workload"] != canonical_hash(self.identity):
            raise ValueError("configuration_changed:workload")
        identity = dict(saved, session=self.session, argv=self.plan.server_args(self.ns["TELLTALE_HELP"]))
        mode = "dag" if saved["candidate"]["structure"] == "dag" else "react"

        def evaluate(plan, index, dimension, value):
            unit = self.run(
                "tuning",
                "confirm-" + self.session,
                saved["loads"]["medium"],
                GRID["seeds"][0],
                mode=mode,
                trials=1,
                guard=saved["guard"],
            )
            if (
                canonical_hash(unit["resources"]) != canonical_hash(frozen.plumbline.runtime)
                or unit["resumed"]
            ):
                raise ValueError("configuration_changed:runtime")
            return measure_run(
                [r["status"] for r in unit["rows"]],
                units=len(self.tasks),
                wall_s=unit["wall_s"],
                replay_ok=all(r["replay_clean"] for r in unit["rows"]),
                index=index,
                plan_sha256=plan.sha256(),
                dimension=dimension,
            )

        return confirm_frozen(frozen, self.plan, identity, evaluate)
