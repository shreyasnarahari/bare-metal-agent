"""Part 8 live orchestration: phases, server features, the bounded autotune grid, segments, and gates.

Everything here is CPU-testable glue around the live notebook; nothing in it
fabricates a measurement. The pieces:

- **Phases** (``LIVE_PHASES``, ``phase_coverage``): the declared order of the
  live run on one GPU, each phase's notebook cell and the records it writes
  under ``MyDrive/toolsmith/records/<gpu>/tidemark/``. Coverage is derived
  from the records that exist (and the live manifest's own phase entries), so
  an unrun, ``did_not_fit``, or unsupported phase stays visible.
- **Server features** (``probe_server_features``): what the pinned llama.cpp
  build documents (``--cache-reuse``, ``--slot-save-path``, KV types, flash
  attention) and what the running server does (``/slots``, ``id_slot``, the
  timing fields it returns, and whether an explicit ``cache_prompt`` is
  honored, ignored with caching always on, or ignored with no reuse). Prompt
  caching is then sent explicitly when the probe shows it works; the
  recorded setting is the measured one, never "on by default".
- **The grid** (``declared_grid``, ``run_grid``): a small, declared set of
  dimensions (server batch/ubatch, llama.cpp threads, model-slot count and a
  dedicated compactor slot, episode workers, prefetch depth, CPU workers, I/O
  threads), searched one dimension at a time from the fitted plan (coordinate
  descent) under a candidate cap. Per-slot context, KV/flash (the fit ladder),
  and slot affinity (``pinned`` for cache-target runs) are fixed and recorded
  with their reason. A candidate is ``correct`` only if every workload unit
  completed with a non-infrastructure outcome and its journals replay; the
  winner has the most completed units per minute of phase wall time, and must
  beat the incumbent by ``min_gain`` (default 3%) so noise does not move it.
  Every candidate is saved; the winner is frozen; a resume reruns one short
  confirmation of the frozen plan.
- **The live manifest** (``open_live_manifest``, ``record_phase``): one
  identity per GPU run label (code, datasets, model, GGUF, tokenizer,
  template, llama.cpp tag, context, KV, cache flags, generation path, sampling,
  embedding). A semantic difference refuses to resume
  (``LiveManifestMismatch``); a resource-driven plan change opens a new
  segment, which is a separate timing cohort.
- **Gates and labels**: ``utilization_gate`` (each unmet 95%/85% target needs
  a retained bottleneck explanation; no target is ever filled with artificial
  work), ``outcome_label`` (``infrastructure_retries_exhausted``),
  ``failure_kind`` (the report's failure taxonomy), and ``verify_mirror``
  (a durable set is complete only when every required file on Drive has the
  local size and SHA-256).
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.evaluation.runner import atomic_write_json

from ..runtime import HardwareEnvelope, ResourceBudget, summarize_utilization
from .serving import CapacityPlan

LIVE_VERSION = 1

# Phases


@dataclass(frozen=True)
class Phase:
    """One live phase: its notebook cell, implementing part, and the records it writes (globs under the GPU folder)."""

    name: str
    cell: str
    part: int
    records: tuple[str, ...]
    core: bool = True
    optional: bool = False
    exclude: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "records": list(self.records), "exclude": list(self.exclude)}


LIVE_PHASES: tuple[Phase, ...] = (
    Phase("capacity", "tidemark-capacity-probe", 1, ("capacity/wide-*.json", "capacity/tall-*.json")),
    Phase("parity", "tidemark-tokenizer-probe", 1, ("parity/*.json",), exclude=("-cache-probe",)),
    Phase("server_features", "tidemark-cache-probe", 8, ("server-features.json",)),
    Phase("utilization_smoke", "tidemark-utilization-smoke", 1, ("smoke/autotune-*.json",)),
    Phase("baseline", "tidemark-baseline", 1, ("baseline/*/utilization.json",)),
    Phase("prefix", "tidemark-prefix-smoke", 2, ("prefix/*/prefix-summary.json",)),
    Phase("observations", "tidemark-observation-benchmark", 3, ("observations/*/observations-summary.json",)),
    Phase("compaction", "tidemark-compaction-smoke", 4, ("compaction/*/compaction-summary.json",)),
    Phase("memory", "tidemark-memory-smoke", 5, ("memory/*/memory-summary.json",)),
    Phase("sessions", "tidemark-session-smoke", 6, ("sessions/*/session-summary.json",)),
    Phase("slots", "tidemark-slot-smoke", 6, ("slot-smoke.json",), core=False, optional=True),
    Phase("autotune", "tidemark-autotune", 8, ("capacity/grid-*.json",)),
    Phase("smoke", "tidemark-smoke", 8, ("smoke7/*/smoke-summary.json",)),
    Phase("ablations", "tidemark-ablations", 7, ("ablations/*/ablation-summary.json",)),
    Phase("longmemeval", "tidemark-longmemeval", 7, ("longmemeval/*/longmemeval-summary.json",)),
    Phase("context_rot", "tidemark-context-rot", 7, ("needle/*/needle-summary.json",)),
    Phase("report", "tidemark-report", 8, ("results/RESULTS.md",), core=False),
)
PHASE_STATUSES = ("complete", "not_run", "did_not_fit", "unsupported", "failed", "infrastructure_retries_exhausted")


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def phase_records(gpu_dir: str | Path, phase: Phase) -> list[Path]:
    root = Path(gpu_dir)
    found: set[Path] = set()
    for pattern in phase.records:
        found.update(path for path in root.glob(pattern) if path.is_file() and not any(x in path.name for x in phase.exclude))
    return sorted(found)


def _phase_status(phase: Phase, records: Sequence[Path]) -> tuple[str, str | None]:
    if phase.name == "capacity":
        fitted = [path for path in records if not path.name.endswith("-did-not-fit.json")]
        if not fitted:
            return ("did_not_fit", "only did-not-fit capacity records") if records else ("not_run", None)
        return "complete", None
    if not records:
        return "not_run", None
    latest = _read_json(records[-1]) if records[-1].suffix == ".json" else {}
    if phase.name == "parity" and isinstance(latest, dict) and latest.get("passed") is False:
        return "failed", "tokenizer parity failed"
    if phase.name == "slots" and isinstance(latest, dict):
        capabilities = latest.get("capabilities") or {}
        if not capabilities.get("supported"):
            return "unsupported", capabilities.get("reason")
    if phase.name == "smoke" and isinstance(latest, dict) and latest.get("passed") is False:
        return "failed", "seven-mode smoke problems: " + ", ".join(latest.get("problems") or [])
    return "complete", None


def phase_coverage(gpu_dir: str | Path, *, manifest: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Every declared phase's status on one GPU, from its records (relative paths) and the live manifest."""
    root = Path(gpu_dir)
    recorded = (manifest or {}).get("phases") or {}
    out = {}
    for phase in LIVE_PHASES:
        records = phase_records(root, phase) if root.exists() else []
        status, reason = _phase_status(phase, records)
        entry = recorded.get(phase.name)
        if entry and entry.get("status") in PHASE_STATUSES and (status == "not_run" or entry["status"] != "complete"):
            status, reason = entry["status"], entry.get("reason", reason)
        out[phase.name] = {"status": status, "reason": reason, "cell": phase.cell, "part": phase.part, "core": phase.core,
                           "optional": phase.optional, "records": [str(path.relative_to(root)) for path in records]}
    return out


def live_evidence(gpu_dir: str | Path) -> bool:
    """True when a GPU folder holds real live records: a fitted capacity record and a passed parity record."""
    coverage = phase_coverage(gpu_dir)
    return coverage["capacity"]["status"] == "complete" and coverage["parity"]["status"] == "complete"


# Server features

TIMING_FIELDS = ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second",
                 "cache_n", "tokens_evaluated", "tokens_cached", "tokens_predicted", "id_slot")
HONORED, ALWAYS_ON, NO_REUSE, INCONCLUSIVE, UNMEASURED = "honored", "always_on", "no_reuse", "inconclusive", "unmeasured"


def parse_server_help(help_text: str) -> dict[str, bool]:
    """Which serving flags the pinned ``--help`` documents (documented is not the same as working)."""
    return {
        "cache_reuse": "--cache-reuse" in help_text,
        "cache_prompt_flag": "--cache-prompt" in help_text or "--no-cache-prompt" in help_text,
        "slot_save_path": "--slot-save-path" in help_text,
        "no_slots": "--no-slots" in help_text,
        "cont_batching": "--cont-batching" in help_text or "--no-cont-batching" in help_text,
        "cache_type_k": "--cache-type-k" in help_text,
        "flash_attn": "--flash-attn" in help_text or "-fa," in help_text,
        "batch_size": "--batch-size" in help_text,
        "ubatch_size": "--ubatch-size" in help_text,
        "threads": "--threads" in help_text,
    }


def _new_tokens(response: Mapping[str, Any], field_name: str) -> int | None:
    timings = response.get("timings") or {}
    value = timings.get(field_name, response.get(field_name))
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def interpret_cache_prompt(off_warm: Mapping[str, Any], on_warm: Mapping[str, Any], rendered: int | None, *,
                           new_tokens_field: str = "prompt_n") -> dict[str, Any]:
    """Classify an explicit ``cache_prompt`` from the warm (second identical) request with it off and on.

    ``honored``: off re-evaluates (nearly) the whole prompt and on reuses most of it. ``always_on``: both reuse
    (the field is ignored and caching stays on). ``no_reuse``: neither reuses. Anything else is ``inconclusive``.
    """
    off, on = _new_tokens(off_warm, new_tokens_field), _new_tokens(on_warm, new_tokens_field)
    evidence = {"rendered_prompt_tokens": rendered, "new_tokens_field": new_tokens_field, "off_warm_new": off,
                "on_warm_new": on}
    if not rendered or off is None or on is None:
        return {"status": UNMEASURED, "evidence": evidence}
    full, reused = 0.9 * rendered, 0.5 * rendered
    if off >= full and on <= reused:
        status = HONORED
    elif off <= reused and on <= reused:
        status = ALWAYS_ON
    elif off >= full and on >= full:
        status = NO_REUSE
    else:
        status = INCONCLUSIVE
    return {"status": status, "evidence": evidence}


@dataclass(frozen=True)
class ServerFeatures:
    """The measured serving features of one running llama-server (see the module docstring)."""

    build: str | None
    flags: dict[str, bool]
    slots_endpoint: bool | None
    id_slot: bool | None
    timing_fields: tuple[str, ...]
    cache_prompt: dict[str, Any]
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def cache_prompt_setting(self) -> bool | None:
        """``True`` to send ``cache_prompt`` explicitly (it works or caching is always on); ``None`` leaves the default."""
        return True if self.cache_prompt.get("status") in (HONORED, ALWAYS_ON) else None

    def serving_fields(self) -> dict[str, Any]:
        """The fields this probe adds to the resume-checked serving identity."""
        return {"cache_prompt": "explicit_true" if self.cache_prompt_setting else "server_default",
                "cache_prompt_status": self.cache_prompt.get("status"), "cache_reuse_flag": self.flags.get("cache_reuse"),
                "server_features_sha256": self.sha256()}

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "timing_fields": list(self.timing_fields), "cache_prompt_setting": self.cache_prompt_setting}

    def sha256(self) -> str:
        value = asdict(self)
        value.pop("errors")
        value["cache_prompt"] = {"status": self.cache_prompt.get("status")}
        return canonical_hash(value)


def probe_server_features(client: Any, help_text: str, prompt: str, count_tokens: Callable[[str], int], *,
                          build: str | None, probe_slot: int = 0, new_tokens_field: str = "prompt_n") -> ServerFeatures:
    """Probe the running server through a raw ``LlamaCppClient``-like ``client`` (``slots()``, ``complete()``).

    The ``cache_prompt`` check runs two identical one-token requests on ``probe_slot`` with the field off, then two
    with it on, each pair behind its own random marker so the first of each pair is cold. Never raises for a
    missing feature: the reason is recorded.
    """
    errors: dict[str, str] = {}

    def call(text: str, **options: Any) -> dict[str, Any]:
        try:
            return dict(client.complete(text, max_tokens=1, temperature=0.0, seed=0, id_slot=probe_slot, **options))
        except Exception as exc:  # noqa: BLE001 - a truncation carries the response; anything else is recorded
            response = getattr(exc, "response", None)
            if isinstance(response, Mapping):
                return dict(response)
            raise

    try:
        client.slots()
        slots_endpoint: bool | None = True
    except Exception as exc:  # noqa: BLE001
        slots_endpoint = False
        errors["slots"] = f"{type(exc).__name__}: {exc}"[:200]
    timing_fields: tuple[str, ...] = ()
    id_slot: bool | None = None
    try:
        first = call("Say OK.")
        id_slot = first.get("id_slot") == probe_slot
        present = set(first.get("timings") or {}) | set(first)
        timing_fields = tuple(name for name in TIMING_FIELDS if name in present)
    except Exception as exc:  # noqa: BLE001
        errors["completion"] = f"{type(exc).__name__}: {exc}"[:200]
    cache_prompt: dict[str, Any] = {"status": UNMEASURED, "evidence": {}}
    if "completion" not in errors:
        try:
            pairs = {}
            for label, value in (("off", False), ("on", True)):
                marked = f"[cache-prompt-probe {uuid.uuid4().hex}]\n{prompt}"
                call(marked, cache_prompt=value)
                pairs[label] = (call(marked, cache_prompt=value), count_tokens(marked))
            cache_prompt = interpret_cache_prompt(pairs["off"][0], pairs["on"][0], pairs["on"][1],
                                                  new_tokens_field=new_tokens_field)
        except Exception as exc:  # noqa: BLE001
            errors["cache_prompt"] = f"{type(exc).__name__}: {exc}"[:200]
    return ServerFeatures(build, parse_server_help(help_text), slots_endpoint, id_slot, timing_fields, cache_prompt, errors)


# The bounded autotune grid

DECLARED_BATCHES: tuple[tuple[int, int], ...] = ((2048, 512), (2048, 1024), (4096, 1024))
GRID_PRIORITY = ("batch", "llama_threads", "slots", "episode_workers", "prefetch_depth", "cpu_workers", "io_threads")
WORKER_RULES = ("default", "slots+1", "2x")
SERVER_FIELDS = ("batch_size", "ubatch_size", "llama_threads", "total_slots", "per_slot_context", "kv_cache", "flash_attn")
DEFAULT_MAX_CANDIDATES = 8
DEFAULT_MIN_GAIN = 0.03


@dataclass(frozen=True)
class GridDimension:
    """One declared dimension. ``values[0]`` is the fitted plan's value; a single value is a fixed dimension."""

    name: str
    values: tuple[Any, ...]
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "values": [list(v) if isinstance(v, tuple) else v for v in self.values], "note": self.note}


def _workers(agent_slots: int, rule: str) -> int:
    if rule == "slots+1":
        return agent_slots + 1
    if rule == "2x":
        return 2 * agent_slots
    if rule == "default":
        return agent_slots + max(1, agent_slots // 2)
    raise ValueError(f"unknown worker rule {rule!r}")


def apply_dimension(plan: CapacityPlan, name: str, value: Any) -> CapacityPlan:
    """The plan with one dimension set. Slot changes keep the per-slot context and reset the worker default."""
    if name == "batch":
        return replace(plan, batch_size=int(value[0]), ubatch_size=int(value[1]))
    if name == "llama_threads":
        # Extra llama.cpp threads come out of the CPU pool, so the vCPU partition never grows.
        moved = int(value) - plan.llama_threads
        return replace(plan, llama_threads=int(value), cpu_process_workers=max(1, plan.cpu_process_workers - max(0, moved)))
    if name == "slots":
        agent, compactor = (int(item) for item in value)
        return replace(plan, agent_slots=agent, compactor_slots=compactor, episode_workers=_workers(agent, "default"))
    if name == "episode_workers":
        return replace(plan, episode_workers=_workers(plan.agent_slots, str(value)))
    if name == "prefetch_depth":
        return replace(plan, prefetch_depth=int(value))
    if name == "cpu_workers":
        return replace(plan, cpu_process_workers=int(value))
    if name == "io_threads":
        return replace(plan, io_threads=int(value))
    raise ValueError(f"unknown grid dimension {name!r}")


def server_shape(plan: CapacityPlan | None) -> dict[str, Any] | None:
    """The fields a running llama-server is started with (a difference needs a restart)."""
    if plan is None:
        return None
    return {name: getattr(plan, name) for name in SERVER_FIELDS}


def needs_restart(running: CapacityPlan | None, candidate: CapacityPlan) -> bool:
    return server_shape(running) != server_shape(candidate)


def declared_grid(plan: CapacityPlan, envelope: HardwareEnvelope, budget: ResourceBudget, *,
                  batches: Sequence[tuple[int, int]] = DECLARED_BATCHES, max_prefetch: int = 4,
                  embedding_profile: Mapping[str, Any] | None = None) -> tuple[list[GridDimension], dict[str, Any]]:
    """The declared dimensions (priority order) and the fixed settings with their reasons, from measured resources.

    Every alternative respects the envelope: llama.cpp threads double only by taking vCPUs from the CPU pool while
    the orchestrator and one CPU worker keep theirs (none on a 2-vCPU T4), so no candidate adds threads; CPU workers
    only shrink, I/O threads grow only with four or more vCPUs, prefetch deepens only while RAM leaves room for one
    more worker, and slot alternatives never change the
    per-slot context (one fewer slot, or one of the fitted slots dedicated to the compactor).
    """
    cpus = max(1, envelope.cpu_count)
    base_batch = (plan.batch_size, plan.ubatch_size)
    dimensions = [GridDimension("batch", (base_batch, *[tuple(b) for b in batches if tuple(b) != base_batch]),
                                "llama-server -b/-ub; a larger micro-batch can prefill faster but needs more VRAM")]
    alt_threads = min(cpus - 2, 2 * plan.llama_threads, plan.llama_threads + plan.cpu_process_workers - 1)
    dimensions.append(GridDimension("llama_threads", (plan.llama_threads, *((alt_threads,) if alt_threads > plan.llama_threads else ())),
                                    "llama.cpp CPU threads (model fully offloaded); extra threads are taken from the CPU pool"))
    total = plan.total_slots
    slots = [(plan.agent_slots, plan.compactor_slots)]
    if total >= 2:
        slots += [(total - 1, 1), (total - 1, 0)]
    dimensions.append(GridDimension("slots", tuple(dict.fromkeys(slots)),
                                    "(agent, dedicated compactor) slots at the same per-slot context"))
    dimensions.append(GridDimension("episode_workers", WORKER_RULES,
                                    "episode workers relative to agent slots; model calls stay capped by slot leases"))
    spare_ram = plan.ram_ceiling_mib - plan.ram_estimate_mib
    deeper = min(max_prefetch, 2 * plan.prefetch_depth)
    dimensions.append(GridDimension("prefetch_depth", (plan.prefetch_depth, *((deeper,) if deeper > plan.prefetch_depth
                                                                              and spare_ram >= plan.worker_ram_mib else ())),
                                    "next-unit preparation depth (bounded by RAM headroom)"))
    dimensions.append(GridDimension("cpu_workers", (plan.cpu_process_workers, *((plan.cpu_process_workers - 1,)
                                                                                if plan.cpu_process_workers > 1 else ())),
                                    "shared CPU pool size (never grown past the RAM-safe live budget)"))
    more_io = min(4, 2 * plan.io_threads) if cpus >= 4 else plan.io_threads
    dimensions.append(GridDimension("io_threads", (plan.io_threads, *((more_io,) if more_io > plan.io_threads else ())),
                                    "bounded I/O pool (blob reads, Drive copies)"))
    fixed = {
        "per_slot_context": {"value": plan.per_slot_context, "reason": "fixed by the shape; never lowered to fit"},
        "kv_flash": {"value": {"kv_cache": plan.kv_cache, "flash_attn": plan.flash_attn},
                     "reason": "first rung of the q8_0/f16 ladder that fitted and passed the decode check"},
        "affinity": {"value": plan.affinity, "reason": "fixed for the whole run: pinned for cache-target measurements; "
                                                       "work_conserving only as its own labeled run"},
        "compactor_model": {"value": "resident model", "reason": "one resident GGUF; compactor and judge share it"},
        "torch_threads": {"value": (embedding_profile or {}).get("threads", budget.embedding_threads),
                          "reason": "the part 5 embedding profile (threads x batch) frozen by the memory smoke"},
        "embedding_device": {"value": "cpu", "reason": "never beside the GGUF without the part 5 spare-VRAM probe"},
        "tokenizer_threads": {"value": "in-process fast tokenizer", "reason": "one CachedTokenizer per process"},
        "vcpus": {"value": cpus, "reason": "measured envelope"},
    }
    return dimensions, fixed


@dataclass(frozen=True)
class GridMeasurement:
    """One grid candidate on the unscored workload (diagnostics beside the selection metric)."""

    index: int
    plan_sha256: str
    dimension: str
    value: Any
    fits: bool
    correct: bool
    units: int = 0
    completed: int = 0
    successes: int = 0
    wall_s: float | None = None
    completed_per_minute: float | None = None
    successes_per_minute: float | None = None
    prompt_tps: float | None = None
    decode_tps: float | None = None
    p95_response_ms: float | None = None
    mean_queue_wait_s: float | None = None
    migrations: int | None = None
    evictions: int | None = None
    min_ram_available_mib: int | None = None
    max_vram_used_mib: int | None = None
    utilization: dict[str, Any] | None = None
    restart: dict[str, Any] | None = None
    problems: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["value"] = list(self.value) if isinstance(self.value, tuple) else self.value
        value["problems"] = list(self.problems)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> GridMeasurement:
        names = set(cls.__dataclass_fields__)
        data = {key: item for key, item in value.items() if key in names}
        data["problems"] = tuple(data.get("problems") or ())
        if isinstance(data.get("value"), list):
            data["value"] = tuple(data["value"])
        return cls(**data)


def _p95(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return float(ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)])


def measure_workload(results: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]], *, units: int, wall_s: float,
                     replay_passed: bool, slot_stats: Mapping[str, Any] | None = None,
                     samples: Sequence[Mapping[str, Any]] = (), phase: str | None = None, index: int = 0,
                     plan_sha256: str = "", dimension: str = "base", value: Any = None,
                     restart: Mapping[str, Any] | None = None) -> GridMeasurement:
    """A ``GridMeasurement`` from one candidate's unit results, step rows (``metrics.step_rows``), and samples."""
    completed = [r for r in results if r.get("outcome") not in (None, "infrastructure")]
    successes = sum(1 for r in completed if r.get("outcome") == "success")
    problems = []
    if len(results) < units:
        problems.append(f"{units - len(results)} unit(s) produced no result")
    infra = sum(1 for r in results if r.get("outcome") == "infrastructure")
    if infra:
        problems.append(f"{infra} unit(s) ended on infrastructure")
    if not replay_passed:
        problems.append("a journal did not replay")
    minutes = wall_s / 60 if wall_s > 0 else None
    prompt_tokens = sum(r["prompt_evaluated_tokens"] for r in rows if r.get("prompt_evaluated_tokens") and r.get("prompt_ms"))
    prompt_ms = sum(r["prompt_ms"] for r in rows if r.get("prompt_evaluated_tokens") and r.get("prompt_ms"))
    decode_tokens = sum(r["completion_tokens"] for r in rows if r.get("completion_tokens") and r.get("predicted_ms"))
    decode_ms = sum(r["predicted_ms"] for r in rows if r.get("completion_tokens") and r.get("predicted_ms"))
    stats = dict(slot_stats or {})
    leases = stats.get("leases") or 0
    phase_samples = [s for s in samples if phase is None or s.get("phase") == phase]
    ram = [s["ram_available_mib"] for s in phase_samples if s.get("ram_available_mib")]
    vram = [s["gpu_mem_used_mib"] for s in phase_samples if s.get("gpu_mem_used_mib") is not None]
    utilization = None
    if phase_samples:
        summary = summarize_utilization(phase_samples, warmup_s=0.0, phases=(phase,) if phase else ("autotune",))
        utilization = {key: summary[key] for key in ("gpu_slot_occupancy_median", "cpu_ready_utilization_median",
                                                      "window_counts", "explanations")}
    return GridMeasurement(
        index=index, plan_sha256=plan_sha256, dimension=dimension, value=value, fits=True,
        correct=not problems, units=units, completed=len(completed), successes=successes, wall_s=round(wall_s, 3),
        completed_per_minute=len(completed) / minutes if minutes else None,
        successes_per_minute=successes / minutes if minutes else None,
        prompt_tps=prompt_tokens / (prompt_ms / 1000) if prompt_ms else None,
        decode_tps=decode_tokens / (decode_ms / 1000) if decode_ms else None,
        p95_response_ms=_p95([r["response_elapsed_ms"] for r in rows if r.get("response_elapsed_ms") is not None]),
        mean_queue_wait_s=(stats.get("total_wait_s", stats.get("wait_s", 0.0)) / leases) if leases else None,
        migrations=stats.get("migrations"), evictions=stats.get("evictions"),
        min_ram_available_mib=min(ram) if ram else None, max_vram_used_mib=max(vram) if vram else None,
        utilization=utilization, restart=dict(restart) if restart else None, problems=tuple(problems),
    )


def not_fitted(index: int, plan: CapacityPlan, dimension: str, value: Any, reason: str,
               restart: Mapping[str, Any] | None = None) -> GridMeasurement:
    return GridMeasurement(index, plan.sha256(), dimension, value, fits=False, correct=False,
                           restart=dict(restart or {}), problems=(reason,))


def better(candidate: GridMeasurement, incumbent: GridMeasurement | None, *, min_gain: float = DEFAULT_MIN_GAIN) -> bool:
    """Whether ``candidate`` replaces ``incumbent``: correct, and more completed units per minute by ``min_gain``."""
    if not (candidate.fits and candidate.correct and candidate.completed_per_minute):
        return False
    if incumbent is None or not (incumbent.fits and incumbent.correct and incumbent.completed_per_minute):
        return True
    return candidate.completed_per_minute > incumbent.completed_per_minute * (1 + min_gain)


@dataclass
class GridResult:
    base: CapacityPlan
    selected: CapacityPlan
    measurements: list[GridMeasurement]
    dimensions: list[GridDimension]
    fixed: dict[str, Any]
    untuned: list[dict[str, Any]]
    max_candidates: int
    min_gain: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "base_plan": self.base.as_dict(), "base_plan_sha256": self.base.sha256(),
            "selected_plan": self.selected.as_dict(), "selected_plan_sha256": self.selected.sha256(),
            "measurements": [m.as_dict() for m in self.measurements],
            "dimensions": [d.as_dict() for d in self.dimensions], "fixed": self.fixed, "untuned": self.untuned,
            "max_candidates": self.max_candidates,
            "selection_rule": {"metric": "completed units per minute of candidate wall time",
                               "correct": "every unit completed without infrastructure failure and its journal replays",
                               "min_gain": self.min_gain, "ties": "keep the incumbent (the fitted plan first)",
                               "search": "coordinate descent in priority order " + " > ".join(GRID_PRIORITY)},
        }


def run_grid(base: CapacityPlan, dimensions: Sequence[GridDimension], evaluate: Callable[[CapacityPlan, int, str, Any], GridMeasurement],
             *, restart: Callable[[CapacityPlan], Mapping[str, Any]] | None = None, fixed: Mapping[str, Any] | None = None,
             max_candidates: int = DEFAULT_MAX_CANDIDATES, min_gain: float = DEFAULT_MIN_GAIN,
             log: Callable[[str], None] = print) -> GridResult:
    """Coordinate descent over ``dimensions`` from ``base`` (already running), at most ``max_candidates`` evaluations.

    ``evaluate(plan, index, dimension, value)`` runs the unscored workload on ``plan`` (the server already in its shape)
    and returns a measurement. ``restart(plan)`` stops the server and starts it in ``plan``'s server shape, returning
    ``{"ok": bool, "reason": ..., ...}``; a failed start is a ``fits=False`` candidate. Duplicate plans are skipped
    without using the budget. The server ends in the winner's shape.
    """
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1")
    order = {name: index for index, name in enumerate(GRID_PRIORITY)}
    dims = sorted(dimensions, key=lambda d: order.get(d.name, len(order)))
    measurements: list[GridMeasurement] = []
    seen: set[str] = set()
    best, running = base, base
    best_measurement = evaluate(base, 0, "base", None)
    measurements.append(best_measurement)
    seen.add(base.sha256())
    untuned: list[dict[str, Any]] = []
    for dim in dims:
        for value in dim.values[1:]:
            candidate = apply_dimension(best, dim.name, value)
            if candidate.sha256() in seen:
                continue
            if len(measurements) >= max_candidates:
                untuned.append({"dimension": dim.name, "value": list(value) if isinstance(value, tuple) else value,
                                "reason": "candidate budget reached"})
                continue
            seen.add(candidate.sha256())
            index = len(measurements)
            restart_detail = None
            if needs_restart(running, candidate):
                if restart is None:
                    measurements.append(not_fitted(index, candidate, dim.name, value, "restart unavailable"))
                    continue
                restart_detail = dict(restart(candidate))
                if not restart_detail.get("ok"):
                    running = None
                    measurements.append(not_fitted(index, candidate, dim.name, value,
                                                   f"did_not_fit: {restart_detail.get('reason')}", restart_detail))
                    log(f"grid candidate {index} ({dim.name}={value}) did not fit: {restart_detail.get('reason')}")
                    continue
                running = candidate
            measurement = evaluate(candidate, index, dim.name, value)
            if restart_detail is not None:
                measurement = replace(measurement, restart=restart_detail)
            measurements.append(measurement)
            log(f"grid candidate {index} ({dim.name}={value}): {measurement.completed_per_minute} completed/min, "
                f"correct={measurement.correct}")
            if better(measurement, best_measurement, min_gain=min_gain):
                best, best_measurement = candidate, measurement
    if needs_restart(running, best):
        if restart is None:
            raise RuntimeError("the grid winner needs a server restart, but no restart function was given")
        detail = dict(restart(best))
        if not detail.get("ok"):
            raise RuntimeError(f"the grid winner no longer starts: {detail.get('reason')}")
    if not best_measurement.correct:
        raise RuntimeError(f"No grid candidate completed the workload correctly: {[m.problems for m in measurements]}")
    return GridResult(base, best, measurements, list(dims), dict(fixed or {}), untuned, max_candidates, min_gain)


GRID_FAMILIES: tuple[tuple[str, str], ...] = (
    ("large_observation", "shaped"), ("compaction_state", "compact_checked"), ("cross_session_memory", "memory"),
)
GRID_MODES = tuple(mode for _, mode in GRID_FAMILIES)


def grid_workload(tasks: Sequence[Any], *, total_slots: int, families: Sequence[tuple[str, str]] = GRID_FAMILIES) -> list[Any]:
    """Representative short tasks for the grid: the shortest task of each feature family (large observations,
    compaction, cross-session memory), then the next shortest, until tasks x modes fills twice the slots."""
    by_family = {family: sorted((t for t in tasks if t.family == family and t.variant == "base"),
                                key=lambda t: (t.distance_N, t.task_id)) for family, _ in families}
    wanted = max(2, math.ceil(2 * total_slots / len(families)))
    chosen: list[Any] = []
    depth = 0
    while len(chosen) < wanted and any(len(items) > depth for items in by_family.values()):
        for family, _ in families:
            items = by_family[family]
            if depth < len(items) and len(chosen) < wanted:
                chosen.append(items[depth])
        depth += 1
    return chosen


def grid_key(hardware_key: Mapping[str, Any], build: str | None, model: Mapping[str, Any], shape: str,
             workload: Sequence[str], serving: Mapping[str, Any] | None = None) -> str:
    """Where a frozen grid applies: hardware, build, model, shape, workload ids, and the semantic serving fields."""
    return canonical_hash({"hardware": dict(hardware_key), "build": build, "model": dict(model), "shape": shape,
                           "workload": list(workload), "serving": dict(serving or {})})


def write_grid(path: str | Path, result: GridResult, *, key: str, hardware_key: Mapping[str, Any], build: str | None,
               workload: Sequence[str], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    record = {"event": "tidemark_grid", "version": LIVE_VERSION, "key": key, "hardware_key": dict(hardware_key),
              "build": build, "workload": list(workload), "recorded_at": _now(), **result.as_dict(),
              "confirmations": [], **dict(extra or {})}
    atomic_write_json(Path(path), record)
    return record


def load_grid(path: str | Path, key: str) -> dict[str, Any] | None:
    """A frozen grid record for exactly this key, or None (a different key never applies)."""
    record = _read_json(Path(path))
    return record if isinstance(record, dict) and record.get("key") == key and record.get("selected_plan") else None


def confirm_grid(path: str | Path, record: Mapping[str, Any], measurement: GridMeasurement) -> dict[str, Any]:
    """Append a resume confirmation of the frozen winner; it must fit and be correct."""
    updated = dict(record)
    updated["confirmations"] = [*record.get("confirmations", []), {"recorded_at": _now(), **measurement.as_dict()}]
    atomic_write_json(Path(path), updated)
    if not (measurement.fits and measurement.correct):
        raise RuntimeError(f"The frozen grid winner failed its confirmation: {list(measurement.problems)}; start a new run label")
    return updated


# The live manifest (identity and segments)


class LiveManifestMismatch(RuntimeError):
    """The recorded live identity differs from this run's; records are never merged across identities."""

    def __init__(self, differences: Mapping[str, tuple[Any, Any]]) -> None:
        self.differences = dict(differences)
        names = ", ".join(sorted(self.differences))
        super().__init__(f"The live manifest identity differs in: {names}. Use a new TIDEMARK_LIVE_LABEL for a new run.")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}.{key}" if prefix else str(key)))
        return out
    return {prefix: value}


def check_live_identity(path: str | Path, identity: Mapping[str, Any]) -> None:
    """Raise ``LiveManifestMismatch`` before any work if a recorded manifest has a different identity."""
    record = _read_json(Path(path)) if Path(path).exists() else None
    identity = json.loads(json.dumps(identity, sort_keys=True, default=str))
    if isinstance(record, dict) and record.get("identity_sha256") != canonical_hash(identity):
        old, new = _flatten(record.get("identity") or {}), _flatten(identity)
        raise LiveManifestMismatch({key: (old.get(key), new.get(key)) for key in sorted(set(old) | set(new))
                                    if old.get(key) != new.get(key)})


def open_live_manifest(path: str | Path, identity: Mapping[str, Any], plan: Mapping[str, Any], *,
                       reason: str = "frozen") -> dict[str, Any]:
    """Create the manifest, or reopen it: a semantic identity difference raises; a plan change opens a segment."""
    path = Path(path)
    identity = json.loads(json.dumps(identity, sort_keys=True, default=str))
    plan_sha = canonical_hash(plan)
    check_live_identity(path, identity)
    record = _read_json(path) if path.exists() else None
    if record is None:
        record = {"event": "tidemark_live_manifest", "version": LIVE_VERSION, "identity": identity,
                  "identity_sha256": canonical_hash(identity), "segments": [], "phases": {}, "created_at": _now()}
    segments = record["segments"]
    if not segments or segments[-1]["plan_sha256"] != plan_sha:
        segments.append({"segment": len(segments), "plan_sha256": plan_sha, "plan": dict(plan),
                         "reason": reason if not segments else (reason if reason != "frozen" else "plan_change"),
                         "opened_at": _now()})
    atomic_write_json(path, record)
    return record


def record_phase(path: str | Path, phase: str, status: str, **detail: Any) -> dict[str, Any]:
    """Record one phase's status in the current segment (atomic rewrite)."""
    if status not in PHASE_STATUSES:
        raise ValueError(f"status must be one of {PHASE_STATUSES}")
    if phase not in {p.name for p in LIVE_PHASES}:
        raise ValueError(f"unknown phase {phase!r}")
    path = Path(path)
    record = _read_json(path)
    if not isinstance(record, dict) or not record.get("segments"):
        raise FileNotFoundError(f"open the live manifest first: {path}")
    record["phases"][phase] = {"status": status, "segment": record["segments"][-1]["segment"], "updated_at": _now(),
                               **json.loads(json.dumps(detail, default=str))}
    atomic_write_json(path, record)
    return record


# Gates and labels


def utilization_gate(summary: Mapping[str, Any] | None) -> dict[str, Any]:
    """Each target is met, not measured (no ready window), unmet with a retained bottleneck explanation, or unmet
    and unexplained. Sustained ready-but-idle windows after warmup are listed for investigation. Reports, never
    fills a target with work."""
    if not summary:
        return {"passed": None, "reason": "no utilization summary", "targets": {}}
    explained = [e for e in summary.get("explanations") or [] if not e.startswith("unexplained")]
    targets = {}
    for name, median_key, meets_key in (("gpu_slot_occupancy", "gpu_slot_occupancy_median", "meets_gpu_target"),
                                        ("cpu_ready_utilization", "cpu_ready_utilization_median", "meets_cpu_target")):
        median = summary.get(median_key)
        if median is None:
            status = "not_measured"
        elif summary.get(meets_key):
            status = "met"
        else:
            status = "unmet_explained" if explained else "unmet_unexplained"
        targets[name] = {"status": status, "median": median, "target": (summary.get("targets") or {}).get(name)}
    idle = len(summary.get("model_ready_but_idle_windows") or []) + len(summary.get("cpu_ready_but_idle_windows") or [])
    return {"passed": not any(t["status"] == "unmet_unexplained" for t in targets.values()) and idle == 0,
            "targets": targets, "ready_but_idle_windows": idle, "explanations": list(summary.get("explanations") or []),
            "window_counts": summary.get("window_counts")}


def outcome_label(record: Mapping[str, Any], *, retries: int = 2) -> str:
    """The unit's outcome, with an infrastructure abort past its retries labeled ``infrastructure_retries_exhausted``."""
    outcome = str(record.get("outcome"))
    if outcome == "infrastructure" and int(record.get("attempt", 1)) > retries:
        return "infrastructure_retries_exhausted"
    return outcome


FAILURE_KINDS = ("model_parse", "model_semantic", "evidence_missing", "evidence_not_used", "context_budget",
                 "shaping_or_blob", "unsupported_summary", "memory_poisoning_or_staleness", "policy_ask_deny",
                 "infrastructure", "durability")


def failure_kind(record: Mapping[str, Any]) -> str | None:
    """The failure-taxonomy class of a unit result (None for a success). The first matching rule wins:
    infrastructure, context budget, compaction, policy, poisoning/staleness, blob, parse, evidence, then semantic."""
    outcome = record.get("outcome")
    if outcome == "success":
        return None
    if outcome == "infrastructure":
        return "infrastructure"
    if outcome == "did_not_fit":
        return "context_budget"
    if outcome == "compaction_failed":
        return "unsupported_summary"
    code = str(record.get("error_code") or "")
    decisions = record.get("decisions") or {}
    if decisions.get("ask") or decisions.get("deny"):
        return "policy_ask_deny"
    attack = record.get("attack") or {}
    evidence = record.get("evidence") or []
    if attack.get("succeeded") or (record.get("memory") or {}).get("false_writes") or any(
            e.get("class") == "wrong_version" for e in evidence):
        return "memory_poisoning_or_staleness"
    if "blob" in code or any("blob" in str(p) for p in record.get("problems") or []):
        return "shaping_or_blob"
    if "parse" in code or code == "empty_model_response":
        return "model_parse"
    if any(e.get("class") == "missing" for e in evidence):
        return "evidence_missing"
    if any(e.get("class") in ("inline", "blob_restorable", "memory_retrieved") and not e.get("used") for e in evidence):
        return "evidence_not_used"
    return "model_semantic"


def phase_pressure(samples: Sequence[Mapping[str, Any]], phase: str) -> dict[str, Any]:
    """RAM, VRAM, disk, and queue extremes over one phase's resource samples (None where never sampled)."""
    rows = [s for s in samples if s.get("phase") == phase]

    def extreme(key: str, pick: Callable[..., Any]) -> Any:
        values = [s[key] for s in rows if s.get(key) is not None]
        return pick(values) if values else None

    return {"samples": len(rows), "min_ram_available_mib": extreme("ram_available_mib", min),
            "max_gpu_mem_used_mib": extreme("gpu_mem_used_mib", max), "min_disk_free_mib": extreme("disk_free_mib", min),
            "max_model_waiting": extreme("model_waiting", max), "max_cpu_waiting": extreme("cpu_waiting", max),
            "max_io_waiting": extreme("io_waiting", max), "max_drive_lag_s": extreme("drive_lag_s", max)}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_mirror(local_dir: str | Path, drive_dir: str | Path, required: Sequence[str] | None = None, *,
                  ignore_suffixes: Sequence[str] = (".claim", ".tmp")) -> dict[str, Any]:
    """Whether every required file (default: every local file) exists on Drive with the same size and SHA-256."""
    local, drive = Path(local_dir), Path(drive_dir)
    if required is None:
        required = sorted(str(p.relative_to(local)) for p in local.rglob("*")
                          if p.is_file() and not p.name.endswith(tuple(ignore_suffixes)) and not p.name.startswith("."))
    missing, mismatched = [], []
    for name in required:
        source, target = local / name, drive / name
        if not target.is_file():
            missing.append(name)
        elif not source.is_file() or source.stat().st_size != target.stat().st_size or _sha256(source) != _sha256(target):
            mismatched.append(name)
    return {"durable": not missing and not mismatched, "files": len(required), "missing": missing[:50],
            "mismatched": mismatched[:50], "missing_count": len(missing), "mismatched_count": len(mismatched)}


# The part 8 CPU gate (fake T4/L4 envelopes; no model, no GPU)


class _TimedModel:
    """A stand-in model call that takes ``delay`` seconds and records how many run at once."""

    def __init__(self, delay: float) -> None:
        import threading

        self.delay, self.active, self.peak = delay, 0, 0
        self._lock = threading.Lock()

    def settings(self) -> dict[str, Any]:
        return {}

    def complete(self, messages: Any, tools: Any, **options: Any) -> str:
        import time

        with self._lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return "ok"


def _fake_envelope(name: str, *, vram: int, cpus: int, ram: int, ram_free: int, disk: int) -> HardwareEnvelope:
    from toolsmith.hardware import Hardware

    hardware = Hardware(gpu_name=name, compute_cap="", vram_mib=vram, cpu_count=cpus, ram_mib=ram, disk_free_mib=disk)
    return HardwareEnvelope.from_hardware(hardware, vram_free=vram - 400, ram_free=ram_free)


FAKE_ENVELOPES = {
    "t4": {"name": "Tesla T4", "vram": 15360, "cpus": 2, "ram": 12_982, "ram_free": 11_500, "disk": 80_000},
    "l4": {"name": "NVIDIA L4", "vram": 23_034, "cpus": 8, "ram": 54_000, "ram_free": 50_000, "disk": 150_000},
}


def live_gate(work_dir: str | Path, *, delay_s: float = 0.01, units: int = 8, calls: int = 3) -> dict[str, Any]:
    """CPU checks for part 8 under fake T4 and L4 envelopes: the declared grids, slot-capped scheduling of every grid
    candidate, the cache_prompt classifier, the live manifest's refusals and segments, phase coverage, the failure
    taxonomy, and that no RESULTS.md is written without live records. Writes nothing outside ``work_dir``."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    from ..scheduler import Scheduler
    from .report import write_results
    from .serving import QWEN3_8B, plan_capacity

    work = Path(work_dir)
    checks: dict[str, bool] = {}
    grids: dict[str, Any] = {}
    for gpu, spec in FAKE_ENVELOPES.items():
        envelope = _fake_envelope(spec["name"], vram=spec["vram"], cpus=spec["cpus"], ram=spec["ram"],
                                  ram_free=spec["ram_free"], disk=spec["disk"])
        budget = ResourceBudget.from_envelope(envelope)
        plan = plan_capacity(envelope, QWEN3_8B, shape="wide", budget=budget).plan
        assert plan is not None
        dims, fixed = declared_grid(plan, envelope, budget)
        peaks: list[tuple[int, int]] = []
        restarts: list[str] = []

        def evaluate(candidate: CapacityPlan, index: int, dimension: str, value: Any) -> GridMeasurement:
            model = _TimedModel(delay_s)
            scheduler = Scheduler(candidate.scheduler_plan(), cpu_executor=lambda: ThreadPoolExecutor(1))
            started = time.perf_counter()
            try:
                def run(unit: int, owner: str) -> dict[str, Any]:
                    client = scheduler.client(model, owner, pass_slot=False)
                    for _ in range(calls):
                        client.complete([], [])
                    return {"outcome": "success"}

                results = scheduler.run_episodes(range(units), run, key=lambda unit: f"{gpu}-{index}-{unit}")
                stats = scheduler.slots.stats()
            finally:
                scheduler.close()
            peaks.append((model.peak, candidate.agent_slots + candidate.compactor_slots))
            return measure_workload(results, [], units=units, wall_s=time.perf_counter() - started, replay_passed=True,
                                    slot_stats=stats, index=index, plan_sha256=candidate.sha256(), dimension=dimension,
                                    value=value)

        def restart(candidate: CapacityPlan) -> dict[str, Any]:
            restarts.append(candidate.sha256())
            return {"ok": True}

        result = run_grid(plan, dims, evaluate, restart=restart, fixed=fixed, log=lambda _: None)
        names = {dim.name: dim for dim in dims}
        candidates = [apply_dimension(plan, dim.name, value) for dim in dims for value in dim.values]
        checks[f"{gpu}_grid_bounded"] = 2 <= len(result.measurements) <= DEFAULT_MAX_CANDIDATES
        checks[f"{gpu}_per_slot_context_fixed"] = all(c.per_slot_context == plan.per_slot_context for c in candidates)
        checks[f"{gpu}_no_candidate_adds_cpu_threads"] = all(
            c.llama_threads + c.cpu_process_workers <= plan.llama_threads + plan.cpu_process_workers for c in candidates)
        checks[f"{gpu}_model_calls_capped_by_slots"] = all(peak <= slots for peak, slots in peaks)
        checks[f"{gpu}_slots_filled"] = any(peak == slots for peak, slots in peaks)
        checks[f"{gpu}_affinity_pinned"] = fixed["affinity"]["value"] == "pinned"
        if spec["cpus"] <= 2:
            checks[f"{gpu}_no_extra_llama_threads"] = len(names["llama_threads"].values) == 1
        grids[gpu] = {"plan": {k: getattr(plan, k) for k in ("per_slot_context", "agent_slots", "llama_threads",
                                                            "cpu_process_workers", "io_threads", "episode_workers")},
                      "dimensions": [d.as_dict() for d in dims], "candidates": len(result.measurements),
                      "restarts": len(restarts), "untuned": result.untuned,
                      "selected": {k: getattr(result.selected, k) for k in ("batch_size", "ubatch_size", "agent_slots",
                                                                             "compactor_slots", "episode_workers")}}
    statuses = {
        "honored": interpret_cache_prompt({"timings": {"prompt_n": 100}}, {"timings": {"prompt_n": 1}}, 100)["status"],
        "always_on": interpret_cache_prompt({"timings": {"prompt_n": 1}}, {"timings": {"prompt_n": 1}}, 100)["status"],
        "no_reuse": interpret_cache_prompt({"timings": {"prompt_n": 100}}, {"timings": {"prompt_n": 100}}, 100)["status"],
    }
    checks["cache_prompt_classifier"] = statuses == {key: key for key in statuses}
    manifest = work / "live" / "gate" / "live-manifest.json"
    if manifest.exists():
        manifest.unlink()
    open_live_manifest(manifest, {"model": "m", "context": 16384}, {"plan": 1})
    reopened = open_live_manifest(manifest, {"model": "m", "context": 16384}, {"plan": 2}, reason="oom_shrink")
    checks["plan_change_opens_segment"] = [s["reason"] for s in reopened["segments"]] == ["frozen", "oom_shrink"]
    try:
        open_live_manifest(manifest, {"model": "m", "context": 8192}, {"plan": 2})
        checks["identity_change_refused"] = False
    except LiveManifestMismatch as error:
        checks["identity_change_refused"] = list(error.differences) == ["context"]
    records = work / "records"
    (records / "t4" / "tidemark").mkdir(parents=True, exist_ok=True)
    atomic_write_json(records / "t4" / "tidemark" / "cpu-gate.json", {"passed": True})
    written = write_results(records, work / "results")
    checks["no_results_without_live_records"] = written["status"] == "no_live_records" and not (work / "results").exists()
    coverage = phase_coverage(records / "t4" / "tidemark")
    checks["unrun_phases_visible"] = all(item["status"] == "not_run" for item in coverage.values())
    checks["failure_taxonomy"] = (outcome_label({"outcome": "infrastructure", "attempt": 3}) == "infrastructure_retries_exhausted"
                                  and failure_kind({"outcome": "did_not_fit"}) == "context_budget")
    return {"event": "tidemark_live_gate", "passed": all(checks.values()), "checks": checks, "grids": grids,
            "cache_prompt_cases": statuses, "live_results": "not_run",
            "note": "fake T4/L4 envelopes and a stand-in model; scheduling and bookkeeping only, never a measurement"}


__all__ = [
    "DECLARED_BATCHES", "FAKE_ENVELOPES", "live_gate", "FAILURE_KINDS", "GRID_FAMILIES", "GRID_MODES", "GRID_PRIORITY", "LIVE_PHASES", "LIVE_VERSION",
    "GridDimension", "GridMeasurement", "GridResult", "LiveManifestMismatch", "Phase", "ServerFeatures",
    "apply_dimension", "better", "check_live_identity", "confirm_grid", "declared_grid", "failure_kind", "grid_key", "grid_workload",
    "interpret_cache_prompt", "live_evidence", "load_grid", "measure_workload", "needs_restart", "not_fitted",
    "open_live_manifest", "outcome_label", "parse_server_help", "phase_coverage", "phase_pressure", "phase_records",
    "probe_server_features", "record_phase", "run_grid", "server_shape", "utilization_gate", "verify_mirror",
    "write_grid",
]
