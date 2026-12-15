"""The drill runner: owned faults only, explicit opt-in for destructive live injection, deadlines and safe cleanup.

``DrillRunner.run(spec, scenario)`` refuses a destructive drill on non-control evidence unless
``KEYSTONE_DRILL_OPT_IN=owned-fixture-only`` is set (``not_run:opt_in_required``; nothing is injected). It runs the
scenario in a worker thread bounded by the declared total deadline; a scenario that overruns is ``failed:deadline``
(a hang is a failure, never a pass). Cleanup always runs, its own failures are recorded, and an exception raised before
the injection is a ``setup_failure`` while one after it is ``insufficient_evidence``. The record is sealed and written
atomically to ``<root>/<run_id>/<drill>.json``. Ordinary tests call this with CPU-control scenarios that use fakes:
they never fill the host disk, never signal a PID the supervisor did not spawn and never touch the original bundle.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..manifest import atomic_write_json
from .types import DRILL_VERSION, DrillError, DrillSpec, ScenarioResult, seal_record, verdict_for

OPT_IN_VARIABLE = "KEYSTONE_DRILL_OPT_IN"
OPT_IN_VALUE = "owned-fixture-only"


class Scenario:
    """A drill scenario: ``run(result)`` fills a ``ScenarioResult``; ``cleanup(result)`` always runs afterwards."""

    host = "cpu_control"
    profile = "laptop-cpu"

    def run(self, result: ScenarioResult) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def cleanup(self, result: ScenarioResult) -> None:
        return None


class DrillRunner:
    def __init__(self, root: str | Path, run_id: str, *, evidence_class: str,
                 environment: Mapping[str, str] | None = None, clock: Callable[[], float] = time.monotonic,
                 slack_s: float = 30.0) -> None:
        if evidence_class not in ("cpu_control", "live", "live_unscored"):
            raise DrillError("unknown evidence class", pointer="evidence_class", code="drill_format")
        self.root = Path(root) / run_id
        self.run_id = run_id
        self.evidence_class = evidence_class
        self.environment = dict(os.environ if environment is None else environment)
        self.clock = clock
        self.slack_s = float(slack_s)

    def opted_in(self) -> bool:
        return self.environment.get(OPT_IN_VARIABLE) == OPT_IN_VALUE

    def run(self, spec: DrillSpec, scenario: Scenario) -> dict[str, Any]:
        result = ScenarioResult()
        result.timestamps["started"] = self.clock()
        cleanup: dict[str, Any] = {"ran": False, "error": None}
        if spec.destructive and self.evidence_class != "cpu_control" and not self.opted_in():
            return self._record(spec, scenario, result, "not_run", "not_run:opt_in_required", None, cleanup)
        deadlines = spec.document["deadlines"]
        budget = float(sum(value for value in deadlines.values() if isinstance(value, (int, float)))) + self.slack_s
        failure: list[BaseException] = []

        def work() -> None:
            try:
                scenario.run(result)
            except BaseException as exc:  # noqa: BLE001 - recorded as evidence
                failure.append(exc)

        thread = threading.Thread(target=work, name=f"keystone-drill-{spec.drill_id}", daemon=True)
        thread.start()
        thread.join(timeout=budget)
        overran = thread.is_alive()
        try:
            scenario.cleanup(result)
            cleanup["ran"] = True
        except Exception as exc:  # noqa: BLE001
            cleanup.update(ran=True, error=type(exc).__name__)
        result.timestamps["cleaned"] = self.clock()
        if overran:
            return self._record(spec, scenario, result, "failed", "failed:deadline_exceeded",
                                {"name": "deadline", "budget_s": budget}, cleanup)
        if failure:
            exc = failure[0]
            stage = "insufficient_evidence" if "injected" in result.timestamps else "setup_failure"
            return self._record(spec, scenario, result, stage, f"{stage}:{type(exc).__name__}",
                                {"name": "exception", "error": type(exc).__name__, "detail": str(exc)[:240]}, cleanup)
        verdict, reason, first = verdict_for(spec, result)
        if cleanup["error"] and verdict == "passed":
            verdict, reason = "insufficient_evidence", f"insufficient_evidence:cleanup_failed:{cleanup['error']}"
        return self._record(spec, scenario, result, verdict, reason, first, cleanup)

    def _record(self, spec: DrillSpec, scenario: Scenario, result: ScenarioResult, verdict: str, reason: str | None,
                first: Mapping[str, Any] | None, cleanup: Mapping[str, Any]) -> dict[str, Any]:
        stamps = result.timestamps
        mttr = None
        if "injected" in stamps and "recovered" in stamps and verdict == "passed":
            mttr = stamps["recovered"] - stamps["injected"]
        record = seal_record({
            "version": DRILL_VERSION, "drill_id": spec.drill_id, "run_id": self.run_id, "spec_sha256": spec.sha256,
            "host": scenario.host, "profile": scenario.profile, "evidence_class": self.evidence_class,
            "injection": dict(result.injection), "timestamps": {key: round(value, 6) for key, value in stamps.items()},
            "readiness": [dict(item) for item in result.readiness][:200],
            "responses": [dict(item) for item in result.responses][:50],
            "assertions": [assertion.as_dict() for assertion in result.assertions],
            "first_failing": dict(first) if first else None, "links": list(result.links), "mttr_s": mttr,
            "verdict": verdict, "reason": reason, "positive_control": result.positive_control,
            "cleanup": dict(cleanup),
        })
        atomic_write_json(self.root / f"{spec.drill_id}.json", record)
        return record


__all__ = ["DrillRunner", "OPT_IN_VALUE", "OPT_IN_VARIABLE", "Scenario"]
