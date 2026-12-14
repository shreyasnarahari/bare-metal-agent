"""Per-attempt ReAct controls. The shared gateway owns all admission and decisions."""

import json
import time
from collections import Counter
from dataclasses import asdict

from steadyhand.executor import SequentialExecutor

from ..guards.gateway import GatewayConfig, GuardGateway
from ..guards.prompt_injection import PIThresholds
from ..guards.recording import GuardRecorder, RecordedGuardBackend


class DelayedExecutor(SequentialExecutor):
    """Only completed authorized calls can incur the separately declared tool wait."""

    def __init__(self, profiles, seed):
        self.profiles = {(p.tool, p.occurrence): p for p in profiles}
        self.counts = Counter()
        self.seed = seed

    def run(self, call, *args, **kwargs):
        result = super().run(call, *args, **kwargs)
        if result.handler_called:
            self.counts[call.name] += 1
            profile = self.profiles.get((call.name, self.counts[call.name]))
            if profile:
                time.sleep(profile.delay(self.seed))
        return result


class Controls:
    def __init__(self, gateway, profiles, seed):
        self.gateway = gateway
        self.executor = DelayedExecutor(profiles, seed) if profiles else None

    def retain(self, journal, records):
        if self.gateway is None:
            return
        from plumbline.runner import write_json_durably

        write_json_durably(journal.with_suffix(".gateway.json"), asdict(self.gateway.config))
        recorder = GuardRecorder(journal.with_suffix(".verdicts.jsonl"))
        for r in records:
            if r["event"] == "guard_decision":
                recorder.record(self.gateway.settled_verdict(r["request_sha256"], r["occurrence"]))


def recorded_gateway(journal):
    raw = json.loads(journal.with_suffix(".gateway.json").read_text())
    if raw["thresholds"]:
        raw["thresholds"] = PIThresholds(**raw["thresholds"])
    return GuardGateway(GatewayConfig(**raw), RecordedGuardBackend(journal.with_suffix(".verdicts.jsonl")))


class LoadGateway(GuardGateway):
    """Measure exposed wait separately from backend duration and model overlap."""

    def __init__(self, source, label, arm, *, sequential=False):
        from dataclasses import replace

        base = source.config
        points = {p: tuple(g for g in gs if arm in ("all", g)) for p, gs in base.points.items()}
        used = {g for gs in points.values() for g in gs}
        config = replace(
            base,
            run_id=label,
            points=points,
            identities={g: base.identities[g] for g in used},
            thresholds=base.thresholds if "prompt_injection" in used else None,
        )
        super().__init__(config, source.backend)
        self.sequential = sequential
        self.waits = {}

    def submit(self, request):
        pending = super().submit(request)
        if self.sequential and request.point == "user_input":
            self.settle(pending)
        return pending

    def settle(self, pending):
        start = time.monotonic()
        verdict = super().settle(pending)
        self.waits.setdefault(pending.request.key, (pending.request.step, 1000 * (time.monotonic() - start)))
        return verdict

    def wait_by_step(self, keys):
        totals = Counter()
        for key in keys:
            step, duration = self.waits[key]
            totals[step] += duration
        return [totals[k] for k in sorted(totals)]
