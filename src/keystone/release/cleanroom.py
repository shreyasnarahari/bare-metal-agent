"""Clean-room installation records: a fresh network-disabled root, the copied bundle and exact timed commands.

``CleanroomRecord`` identifies the fresh VM / WSL distro / container image (``root_kind``, ``root_identity``), the
network-disabling method and its failed-connection probe, the cache state, the original and copied bundle digests, the
public-key id and the exact argv of each step. ``verify``, ``install``, ``up`` (readiness), the first passing smoke and
``gate --quick`` keep separate UTC timestamps and exit codes.

``evaluate`` computes install-to-first-pass as ``first_smoke.ended - verify.started`` minus *only* the declared
model-weight copy interval clipped to that span; verification, installation and startup are never excluded. A missing
network disablement or probe, reused caches, a non-fresh root, a copied bundle that differs from the original, a missing
step or a nonzero exit invalidate the evidence (``insufficient_evidence``) or fail it (``blocked:cleanroom:<step>``).
The <=15-minute value is a target label (``target_met``/``target_missed``), never the acceptance rule's only input.

``run_cleanroom`` is the user's recorder inside the fresh root: it runs each declared argv without a shell, in order,
stops at the first failure and returns the timed record. Colab cannot satisfy it.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..types import SHA256, KeystoneError

CLEANROOM_VERSION = 1
STEPS = ("verify", "install", "up", "first_smoke", "quick_gate")
ROOT_KINDS = ("vm", "wsl_distro", "container_image")


class CleanroomError(KeystoneError):
    pass


def _utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise CleanroomError("timestamps are timezone-aware UTC", pointer="steps", code="cleanroom_format")
    return parsed


@dataclass(frozen=True)
class CleanroomRecord:
    root_kind: str
    root_identity: str
    fresh: bool
    network_disabled_method: str | None
    network_probe: Mapping[str, Any] | None
    caches_reused: bool
    bundle_sha256: str
    copied_bundle_sha256: str
    public_key_id: str
    commands: Mapping[str, Sequence[str]]
    steps: Mapping[str, Mapping[str, Any]]
    weight_copy: Mapping[str, str] | None = None
    evidence_class: str = "live"
    notes: Sequence[str] = field(default_factory=tuple)
    version: int = CLEANROOM_VERSION

    def __post_init__(self) -> None:
        if self.version != CLEANROOM_VERSION or self.root_kind not in ROOT_KINDS:
            raise CleanroomError(f"root_kind is one of {ROOT_KINDS}", pointer="root_kind", code="cleanroom_format")
        for name in ("bundle_sha256", "copied_bundle_sha256"):
            if not SHA256.fullmatch(str(getattr(self, name))):
                raise CleanroomError("a sha256 digest", pointer=name, code="cleanroom_format")
        unknown = sorted(set(self.steps) - set(STEPS)) + sorted(set(self.commands) - set(STEPS))
        if unknown:
            raise CleanroomError(f"unknown steps {unknown}", pointer="steps", code="cleanroom_format")
        for name, argv in self.commands.items():
            if not argv or not all(isinstance(item, str) for item in argv):
                raise CleanroomError("each command is an argv list", pointer=f"commands/{name}", code="cleanroom_format")

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["commands"] = {name: list(argv) for name, argv in self.commands.items()}
        value["notes"] = list(self.notes)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CleanroomRecord:
        try:
            return cls(**dict(value))
        except TypeError as exc:
            raise CleanroomError(f"malformed clean-room record: {exc}", pointer="record", code="cleanroom_format") from None


def evaluate(record: CleanroomRecord, declaration: Mapping[str, Any]) -> dict[str, Any]:
    invalid, failed = [], []
    if not record.fresh:
        invalid.append("insufficient_evidence:cleanroom:root_not_fresh")
    if record.network_disabled_method not in declaration["network_disabled_methods"]:
        invalid.append("insufficient_evidence:cleanroom:network_not_disabled")
    probe = record.network_probe or {}
    if not probe.get("attempted") or probe.get("external_connection") is not False:
        invalid.append("insufficient_evidence:cleanroom:network_probe_missing_or_succeeded")
    if record.caches_reused:
        invalid.append("insufficient_evidence:cleanroom:caches_reused")
    if record.copied_bundle_sha256 != record.bundle_sha256:
        invalid.append("insufficient_evidence:cleanroom:copied_bundle_differs")
    steps: dict[str, Any] = {}
    for name in STEPS:
        step = record.steps.get(name)
        if step is None or name not in record.commands:
            invalid.append(f"insufficient_evidence:cleanroom:missing_step:{name}")
            continue
        started, ended = _utc(step["started_utc"]), _utc(step["ended_utc"])
        if ended < started:
            invalid.append(f"insufficient_evidence:cleanroom:negative_duration:{name}")
        if step.get("exit_code") != 0:
            failed.append(f"blocked:cleanroom:{name}:exit_{step.get('exit_code')}")
        steps[name] = {"seconds": (ended - started).total_seconds(), "exit_code": step.get("exit_code")}
    seconds = excluded = None
    if "verify" in record.steps and "first_smoke" in record.steps and not any("negative_duration" in i for i in invalid):
        start, end = _utc(record.steps["verify"]["started_utc"]), _utc(record.steps["first_smoke"]["ended_utc"])
        excluded = 0.0
        if record.weight_copy:
            copy_start, copy_end = _utc(record.weight_copy["started_utc"]), _utc(record.weight_copy["ended_utc"])
            overlap = (min(end, copy_end) - max(start, copy_start)).total_seconds()
            excluded = max(0.0, overlap)
        seconds = (end - start).total_seconds() - excluded
    target_minutes = float(declaration["target_install_to_first_pass_minutes"])
    valid = not invalid
    if not valid or seconds is None or failed:
        target = "inconclusive"
    else:
        target = "target_met" if seconds <= 60 * target_minutes else "target_missed"
    status = "blocked" if failed else ("insufficient_evidence" if not valid else "accepted")
    if record.evidence_class != "live" and status == "accepted":
        status, invalid = "insufficient_evidence", ["insufficient_evidence:cleanroom:not_live_evidence"]
        valid = False
    return {"version": CLEANROOM_VERSION, "status": status, "valid": valid, "reasons": failed + invalid,
            "install_to_first_pass_s": seconds, "excluded_weight_copy_s": excluded,
            "excluded_interval": declaration["excluded_interval"], "target_minutes": target_minutes,
            "target": target, "steps": steps, "root": {"kind": record.root_kind, "identity": record.root_identity},
            "note": "verification, installation and startup are never excluded; the 15-minute value is a target"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def run_cleanroom(commands: Mapping[str, Sequence[str]], *, timeout_s: float = 3600.0,
                  runner: Callable[..., Any] = subprocess.run, clock: Callable[[], str] = _now,
                  monotonic: Callable[[], float] = time.monotonic) -> dict[str, dict[str, Any]]:
    """Run the declared steps in order without a shell; stop at the first failure (module docstring)."""
    steps: dict[str, dict[str, Any]] = {}
    for name in STEPS:
        argv = commands.get(name)
        if argv is None:
            raise CleanroomError("every clean-room step needs a declared command", pointer=f"commands/{name}",
                                 code="cleanroom_format")
        started, tick = clock(), monotonic()
        try:
            completed = runner(list(argv), shell=False, capture_output=True, timeout=timeout_s, check=False)
            code = int(completed.returncode)
        except subprocess.TimeoutExpired:
            code = 124
        steps[name] = {"started_utc": started, "ended_utc": clock(), "exit_code": code,
                       "elapsed_monotonic_s": monotonic() - tick}
        if code != 0:
            break
    return steps


__all__ = ["CLEANROOM_VERSION", "CleanroomError", "CleanroomRecord", "ROOT_KINDS", "STEPS", "evaluate", "run_cleanroom"]
