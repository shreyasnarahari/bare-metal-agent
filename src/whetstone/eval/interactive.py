"""Reuse Plumbline's recorded, isolated multi-turn and dual-agent runners."""
from contextlib import ExitStack
import os
from pathlib import Path

from plumbline.eval.datasets import bfcl_manifest, load_lock, tau2_manifest
from plumbline.eval.runner import bfcl_adapter, driver_fleet, live_public_broker, run_public_phase, tau2_adapter
from toolsmith.evaluation.models import canonical_hash

from .bfcl import bfcl_units
from .matrix import BASE, SELECTED
from .tau2 import profiles, telecom_manifest, tau2_units
from ..profiles import STUDENT_PROFILE, TEACHER_PROFILE


class RoutedBroker:
    def __init__(self, agent, fixed):
        self.agent, self.fixed = agent, fixed

    def with_recorder(self, recorder):
        return RoutedBroker(self.agent.with_recorder(recorder), self.fixed.with_recorder(recorder))

    def handle(self, request):
        return (self.agent if request["purpose"] == "agent" else self.fixed).handle(request)

    def stats(self):
        return {"agent": self.agent.stats(), "fixed": self.fixed.stats()}


def run(evaluation, benchmark, side, source, python):
    ctx, lock = evaluation.ctx, load_lock()
    multi = benchmark == "bfcl"
    if multi:
        manifest = bfcl_manifest(source, lock, per_category=None, per_memory_scenario=None, trials=5)
    elif benchmark == "telecom":
        manifest = telecom_manifest(source)
    else:
        manifest = tau2_manifest(source, lock, domains=[benchmark], per_domain=None, trials=5)
    name = manifest.benchmark
    path = evaluation.root / "interactive" / benchmark / side
    declared = dict(run_id=f"ws6-public-{benchmark}-{side}-{ctx.gpu}", model=side,
                    freeze=evaluation.frozen()["sha256"], profiles=profiles(side), trials=5)
    units = (bfcl_units if multi else tau2_units)(manifest, profile=side, configuration_sha256=canonical_hash(declared))
    sampling = dict(temperature=0.0, max_tokens=512)
    adapter = bfcl_adapter(manifest, model_profile=side, sampling=sampling) if multi else tau2_adapter(
        manifest, profiles=profiles(side), sampling={k:sampling for k in ("agent","user","judge")})
    with ExitStack() as stack:
        client, renderer, _ = stack.enter_context(evaluation.server(side))
        runtime = stack.enter_context(ctx.runtime_factory(1, 1, path))
        agent = live_public_broker(client, renderer, STUDENT_PROFILE, runtime=runtime, secrets=ctx.secrets,
                                   profiles={side:dict(local=True, model=STUDENT_PROFILE.model)}, max_tokens=4096)
        broker = agent
        if not multi:
            fixed_client, fixed_renderer = stack.enter_context(evaluation.fixed_server())
            fixed = live_public_broker(fixed_client, fixed_renderer, TEACHER_PROFILE, runtime=runtime,
                profiles={k:dict(local=True, model=TEACHER_PROFILE.model) for k in ("base8b-user","base8b-judge")},
                max_tokens=4096, secrets=ctx.secrets)
            broker = RoutedBroker(agent, fixed)
        fleet = driver_fleet(name, python, size=1, work_dir=path / "worker",
                             extra_env={} if multi else {"TAU2_DATA_DIR": str(source / "data")})
        stack.callback(fleet.close)
        report = run_public_phase(path, manifest=manifest, units=units, adapter=adapter, broker=broker, fleet=fleet,
                                  declaration=declared, workers=1, runtime=runtime, secrets=ctx.secrets,
                                  evidence_class="live", drive_dir=evaluation.drive / path.relative_to(evaluation.root))
    return dict(category=benchmark, side=side, official=False, **{k:report[k] for k in
                ("status","units","cohorts","raw_passed","agent_denominator","listed","replay","manifest_sha256")})


def coverage(evaluation, environments):
    from toolsmith.backends import LlamaCppServerError
    from ..artifacts import ArtifactError

    rows = []
    for benchmark in ("bfcl","airline","retail","telecom"):
        key = "bfcl" if benchmark == "bfcl" else "tau2"
        source = os.getenv("WHETSTONE_"+key.upper()+"_SOURCE")
        for side in (BASE, SELECTED):
            status = environments[key]["status"]
            if status == "ready" and not source:
                status = "unsupported:source_missing"
            if side == SELECTED and evaluation.frozen()["candidates"][side]["status"] != "ready":
                status = "unsupported:artifact_missing"
            if status == "ready":
                try:
                    rows.append(run(evaluation, benchmark, side, Path(source), os.environ["WHETSTONE_"+key.upper()+"_PYTHON"]))
                    continue
                except (ArtifactError,LlamaCppServerError):
                    status = "did_not_fit"
                except (ValueError,OSError,RuntimeError) as exc:
                    status = "harness_failure:"+type(exc).__name__
            rows.append(dict(category=benchmark, side=side, status=status, official=False))
    return rows
