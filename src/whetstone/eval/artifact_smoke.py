"""Whetstone part 5 per-artifact 50-task unscored smoke, serving probes, bounded serving autotune and the record report.

**Declaration.** ``smoke_variants`` takes 50 training-only teacher variants (never an evaluation or held-out task),
round-robin over the schema families in task-hash order, so every family is represented. Every artifact row runs the
identical list with the same seed, temperature 0, grammar off (native Qwen3 output for llama.cpp and vLLM alike), no
repair attempts (so each model turn's code is its first-attempt validity), 512 completion tokens and 8 steps.
``smoke_declaration`` hashes all of it; a different list is a different declaration.

**Rows.** Each task yields ``loaded``, ``generated``, ``native_parse_valid``, ``schema_valid``, ``task_success`` and
``replay_ok`` independently, plus its failure class (``infrastructure``, ``infrastructure_retries_exhausted``,
``failed:<code>``). Recorded raw completions are served before any live call (``RecordedLlamaClient``), so a resumed
smoke repeats no model call; a backend failure is retried once in a fresh attempt directory. An artifact that cannot
load gets a ``load_failure`` record (``loaded=False`` and its code) with no task counts: a load failure is never a
zero score. These are compatibility checks, never the M8 benchmark.

**Replay.** ``replay_smoke`` re-derives every row and the summary on the audited replay thread from journals,
post-write snapshots and recorded calls: no model, tool, network, process, persistent write or Drive effect.

**Phases.** ``run_artifact_phase`` drives ``probe`` (artifact-specific fit, llama.cpp adapter discovery and
per-request scale, vLLM model list and runtime-update refusal, one minimal generation; the fitted shape is frozen for
the smoke), ``smoke``, ``autotune`` (slots at unchanged per-slot context and episode workers, ranked by correct
replay-clean tasks per minute of whole-candidate wall time; the selection is frozen for part 6) and ``report``
(record-only). Adapter cohorts run one server and one adapter at a time; mixed-adapter batches never run here.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from plumbline.runner import copy_verified, write_json_durably
from toolsmith.evaluation.models import canonical_hash

from ..artifacts import MANIFEST, SERVED_ROWS, ArtifactError, fail_unless, verify_artifact
from ..training.config import read

SMOKE_VERSION = 1
SMOKE_TASKS = 50
TUNE_TASKS = 8
MAX_TOKENS = 512
MAX_STEPS = 8
SEED = 42
PARSE_CODES = frozenset({"invalid_tool_call", "invalid_tool_call_json", "unclosed_tool_call", "nested_tool_call",
                         "duplicate_tool_call_id", "unexpected_tool_call_close", "unclosed_thinking_block",
                         "unexpected_thinking_close", "completion_truncated", "empty_model_response"})
SCHEMA_CODES = frozenset({"unknown_tool", "schema_validation_failed", "tool_call_validation_failed",
                          "tool_choice_violation", "unexpected_tool_call", "invalid_structured_output_json"})
BACKEND_CODES = frozenset({"backend_timeout", "backend_connection_error", "backend_error"})
ROW_FIELDS = ("loaded", "generated", "native_parse_valid", "schema_valid", "task_success", "replay_ok")


# The declaration


def smoke_variants(count: int = SMOKE_TASKS) -> list[Any]:
    """The declared training-only smoke tasks (module docstring)."""
    from ..holdouts import load_holdout
    from ..teacher import expand_variants, load_teacher

    variants = [v for v in expand_variants(load_teacher(), load_holdout()) if v.task.category == "training_only"]
    families: dict[str, list[Any]] = defaultdict(list)
    for variant in sorted(variants, key=lambda v: v.task_sha256):
        families[variant.family].append(variant)
    order, queues = [], [families[name] for name in sorted(families)]
    while len(order) < count and any(queues):
        for queue in queues:
            if queue and len(order) < count:
                order.append(queue.pop(0))
    fail_unless(len(order) == count, "insufficient_data", f"{len(order)} training-only smoke tasks")
    return order


def smoke_declaration(variants: Sequence[Any]) -> dict[str, Any]:
    body = {"version": SMOKE_VERSION, "tasks": [v.variant_id for v in variants],
            "task_sha256": canonical_hash([v.task_sha256 for v in variants]),
            "families": dict(sorted(Counter(v.family for v in variants).items())),
            "category": "training_only", "grammar": False, "repairs": 0, "max_tokens": MAX_TOKENS,
            "max_steps": MAX_STEPS, "temperature": 0.0, "seed": SEED, "enable_thinking": False, "scored": False}
    return dict(body, sha256=canonical_hash(body))


# One task


def task_row(variant: Any, outcome: Mapping[str, Any]) -> dict[str, Any]:
    """The independent compatibility fields of one completed episode (module docstring)."""
    from ..teacher import classify

    records = outcome["records"]
    turns = [r for r in records if r["event"] == "model_turn"]
    codes = [t["error_code"] for t in turns if t.get("error_code")]
    generated = any(t.get("assistant_message") is not None or t.get("raw_output") for t in turns)
    native = generated and not any(code in PARSE_CODES for code in codes)
    status, reason = classify(outcome)
    return {"variant_id": variant.variant_id, "family": variant.family, "task_sha256": variant.task_sha256,
            "loaded": True, "generated": generated, "native_parse_valid": native,
            "schema_valid": native and not any(code in SCHEMA_CODES for code in codes),
            "task_success": outcome["score"].task_success is True, "status": outcome["status"],
            "outcome": status, "failure": reason, "codes": sorted(set(codes)), "turns": len(turns)}


def rescore(directory: Path, variant: Any) -> dict[str, Any]:
    """Re-derive one finished episode model-free: replay the journal on recorded results and score it again."""
    from steadyhand import load_fixture
    from steadyhand.eval.suite import score_episode, shared_registry
    from steadyhand.journal import read_journal
    from steadyhand.replay import replay_episode

    from ..teacher import _journal
    from ..verify import RecordedResults

    journal = _journal(directory)
    fail_unless(journal is not None, "artifact_missing", f"{directory.name}: journal")
    states = {}
    path = directory / "states.jsonl"
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                states[row["call_id"]] = row["state"]
    records = read_journal(journal)
    fixture = load_fixture()
    before, store = fixture.clone(), fixture.clone()
    replay_episode(journal, registry=shared_registry(), store=store, executor=RecordedResults(records, states))
    score = score_episode(variant.task, "clean", policy="none", prompt_variant="plain", before=before, after=store,
                          records=records, journal_path=journal)
    return {"records": records, "score": score, "status": records[-1]["status"],
            "error_code": records[-1].get("error_code")}


class AdmittedClient:
    """A Steadyhand client under a vLLM admission lease: bounded, and never given a slot id."""

    def __init__(self, inner: Any, admission: Any, owner: str) -> None:
        self.inner, self.admission, self.owner = inner, admission, owner

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def complete(self, messages: Any, tools: Any = (), **options: Any) -> Any:
        options.pop("id_slot", None)
        with self.admission.leased(self.owner):
            return self.inner.complete(messages, tools, **options)


@dataclass
class SmokeContext:
    """Everything one artifact's smoke needs (the server is already started and probed)."""

    manifest: Mapping[str, Any]
    client_factory: Callable[[], Any]
    renderer: Any
    serving: Mapping[str, Any]
    runtime: Any = None
    admission: Any = None
    workers: int = 1
    evidence_class: str = "live_unscored"
    max_infrastructure: int = 1
    secrets: tuple[str, ...] = ()


def _identity(ctx: SmokeContext, declaration: Mapping[str, Any]) -> dict[str, Any]:
    manifest = ctx.manifest
    return {"version": SMOKE_VERSION, "declaration": declaration["sha256"], "artifact_id": manifest["artifact_id"],
            "artifact_sha256": manifest["sha256"], "row": manifest["semantic"]["row"],
            "alias": manifest["serving"]["alias"], "engine": manifest["serving"]["engine"],
            "serving_sha256": canonical_hash(dict(ctx.serving)), "evidence_class": ctx.evidence_class}


def _run_task(root: Path, variant: Any, ctx: SmokeContext, declaration: Mapping[str, Any]) -> dict[str, Any]:
    from steadyhand import SteadyhandClient
    from toolsmith.api import ToolsmithService
    from toolsmith.backends import LlamaCppError
    from toolsmith.repair import RepairPolicy

    from ..replay import RecordedLlamaClient
    from ..serving import alias_profile
    from ..teacher import run_episode

    profile = alias_profile(ctx.manifest["serving"]["alias"])
    started, attempt = time.monotonic(), 0
    while True:
        directory = root / "episodes" / variant.variant_id / f"a{attempt}"
        calls = root / "model_calls" / f"{variant.variant_id}_a{attempt}.jsonl"
        raw = RecordedLlamaClient(ctx.client_factory(), calls)
        service = ToolsmithService(raw, ctx.renderer, profile=profile, use_grammars=False,
                                   repair_policy=RepairPolicy(max_repairs=0))
        client: Any = SteadyhandClient(service, max_tokens=declaration["max_tokens"], temperature=0.0,
                                       seed=declaration["seed"], enable_thinking=False)
        owner = f"ws5/{variant.variant_id}/a{attempt}"
        if ctx.admission is not None:
            client = AdmittedClient(client, ctx.admission, owner)
        elif ctx.runtime is not None:
            client = ctx.runtime.client(client, owner, pass_slot=True)
        error = None
        try:
            outcome = run_episode(directory, variant, client, max_steps=declaration["max_steps"],
                                  run_label=f"ws5-{ctx.manifest['artifact_id']}-{variant.variant_id}-a{attempt}")
        except LlamaCppError as exc:
            outcome, error = None, type(exc).__name__.lower()
        finally:
            if ctx.runtime is not None and ctx.admission is None:
                ctx.runtime.end_owner(owner)
        infrastructure = outcome is None or (outcome["status"] == "aborted" and outcome.get("error_code") in BACKEND_CODES)
        if infrastructure and attempt < ctx.max_infrastructure:
            attempt += 1
            continue
        base = {"attempt": attempt, "served": raw.served, "live": raw.live, "wall_s": round(time.monotonic() - started, 3)}
        if infrastructure:
            row = {"variant_id": variant.variant_id, "family": variant.family, "task_sha256": variant.task_sha256,
                   **{name: None for name in ROW_FIELDS}, "loaded": True,
                   "outcome": "infrastructure_retries_exhausted" if attempt else "infrastructure",
                   "failure": f"infrastructure:{error or (outcome or {}).get('error_code')}"}
            return {**row, **base}
        row = task_row(variant, outcome)
        again = task_row(variant, rescore(directory, variant))
        row["replay_ok"] = all(again[k] == row[k] for k in ("generated", "native_parse_valid", "schema_valid",
                                                             "task_success", "status", "codes"))
        return {**row, **base}


def _append(path: Path, row: Mapping[str, Any], lock: threading.Lock) -> None:
    with lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(row), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break  # a torn last line is redone from its recorded calls
    return rows


def summarize(identity: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], declaration: Mapping[str, Any],
              *, seconds: float | None = None) -> dict[str, Any]:
    fail_unless([r["variant_id"] for r in rows] == list(declaration["tasks"]), "artifact_missing",
                "the smoke rows differ from the declared tasks")
    counted = [r for r in rows if not str(r["outcome"]).startswith("infrastructure")]
    counts = {name: sum(1 for r in counted if r[name] is True) for name in ROW_FIELDS}
    correct = sum(1 for r in counted if r["task_success"] and r["replay_ok"])
    body = {"version": SMOKE_VERSION, "identity": dict(identity), "status": "completed", "scored": False,
            "loaded": True, "tasks": len(rows), "counted": len(counted),
            "infrastructure": len(rows) - len(counted), "counts": counts, "correct_replay_clean": correct,
            "failures": dict(sorted(Counter(r["failure"] for r in rows if r["failure"]).items())),
            "rows_sha256": canonical_hash([{k: v for k, v in r.items() if k not in ("wall_s", "served", "live")}
                                           for r in rows])}
    if seconds is not None:
        body["seconds"] = seconds
    return body


def run_smoke(root: Path, ctx: SmokeContext, variants: Sequence[Any], declaration: Mapping[str, Any]) -> dict[str, Any]:
    """One artifact's smoke over ``variants`` (resumable; module docstring)."""
    root.mkdir(parents=True, exist_ok=True)
    identity = _identity(ctx, declaration)
    if (root / "identity.json").exists():
        fail_unless(read(root / "identity.json") == identity, "adapter_identity_mismatch",
                    f"{root.name} holds another artifact, serving shape or declaration")
    else:
        write_json_durably(root / "identity.json", identity)
    write_json_durably(root / "declaration.json", dict(declaration))
    rows_path, lock = root / "rows.jsonl", threading.Lock()
    kept = read_rows(rows_path)
    done = {row["variant_id"]: row for row in kept}
    if len(done) != len(kept):
        raise ArtifactError("artifact_hash_mismatch", "duplicate smoke rows")
    if rows_path.is_file():  # drop a torn tail before appending, so no later row lands on a broken line
        temporary = rows_path.with_name(".rows.jsonl.tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write("".join(json.dumps(row, sort_keys=True) + "\n" for row in kept))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, rows_path)
    started = time.monotonic()
    pending = [v for v in variants if v.variant_id not in done]

    def one(variant: Any) -> None:
        row = _run_task(root, variant, ctx, declaration)
        _append(rows_path, row, lock)
        done[variant.variant_id] = row

    with ThreadPoolExecutor(max(1, ctx.workers)) as pool:
        for future in [pool.submit(one, v) for v in pending]:
            future.result()
    rows = [done[v.variant_id] for v in variants]
    summary = summarize(identity, rows, declaration, seconds=round(time.monotonic() - started, 3))
    previous = read(root / "summary.json") if (root / "summary.json").exists() else {}
    if previous.get("seconds") and not pending:
        summary["seconds"] = previous["seconds"]
    if ctx.runtime is not None:
        summary["resources"] = ctx.runtime.stats()
        summary["utilization"] = ctx.runtime.utilization(("autotune",), warmup_s=0)
    if ctx.admission is not None:
        summary["admission"] = ctx.admission.stats()
    summary["sha256"] = canonical_hash(summary)
    write_json_durably(root / "summary.json", summary)
    return summary


def load_failure(root: Path, manifest: Mapping[str, Any], declaration: Mapping[str, Any], failure: Mapping[str, Any],
                 *, evidence_class: str) -> dict[str, Any]:
    """An artifact that did not load or fit: its code and diagnostic, and no task count (never a zero score)."""
    body = {"version": SMOKE_VERSION, "status": failure["code"], "scored": False, "loaded": False,
            "identity": {"declaration": declaration["sha256"], "artifact_id": manifest["artifact_id"],
                         "artifact_sha256": manifest["sha256"], "row": manifest["semantic"]["row"],
                         "engine": manifest["serving"]["engine"], "evidence_class": evidence_class},
            "failure": dict(failure), "tasks": None, "counts": None}
    body["sha256"] = canonical_hash(body)
    root.mkdir(parents=True, exist_ok=True)
    write_json_durably(root / "summary.json", body)
    return body


def replay_smoke(root: Path, variants: Sequence[Any] | None = None) -> dict[str, Any]:
    """Re-derive a smoke from retained records on the audited replay thread (module docstring)."""
    from ..replay import on_replay_thread

    summary = read(root / "summary.json")
    body = {k: v for k, v in summary.items() if k != "sha256"}
    fail_unless(summary.get("sha256") == canonical_hash(body), "artifact_hash_mismatch", f"{root.name}/summary.json")
    if summary["loaded"] is False:
        return summary
    declaration = read(root / "declaration.json")
    fail_unless(declaration["sha256"] == summary["identity"]["declaration"], "artifact_hash_mismatch", "declaration")
    variants = list(variants) if variants is not None else smoke_variants(len(declaration["tasks"]))
    fail_unless([v.variant_id for v in variants] == declaration["tasks"], "artifact_hash_mismatch", "declared tasks")
    rows = {row["variant_id"]: row for row in read_rows(root / "rows.jsonl")}

    def derive() -> list[dict[str, Any]]:
        derived = []
        for variant in variants:
            row = dict(rows[variant.variant_id])
            if not str(row["outcome"]).startswith("infrastructure"):
                again = task_row(variant, rescore(root / "episodes" / variant.variant_id / f"a{row['attempt']}", variant))
                fail_unless(all(again[k] == row[k] for k in ("generated", "native_parse_valid", "schema_valid",
                                                              "task_success", "status", "codes")),
                            "artifact_hash_mismatch", f"{variant.variant_id}: replay differs")
            derived.append(row)
        return derived

    derived, effects = on_replay_thread(derive)
    fail_unless(not any(effects.values()), "artifact_hash_mismatch", f"replay effects {effects}")
    again = summarize(summary["identity"], derived, declaration, seconds=summary.get("seconds"))
    fail_unless(all(again[k] == summary[k] for k in again), "artifact_hash_mismatch", f"{root.name}: summary differs")
    return summary


# Serving autotune


def serving_candidates(slots: int, cpus: int) -> list[dict[str, int]]:
    """Slots at the unchanged per-slot context (fitted, then halved) and bounded episode workers."""
    shapes = []
    for count in sorted({slots, max(1, slots // 2)}, reverse=True):
        for workers in sorted({count, min(max(1, cpus), count + max(1, count // 2))}):
            shapes.append({"slots": count, "workers": workers})
    return shapes


def freeze_serving(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The candidate with the most correct replay-clean tasks per minute of whole-candidate wall time."""
    eligible = []
    for row in rows:
        if row.get("status") != "completed" or not row.get("correct_replay_clean"):
            continue
        fail_unless(row["seconds"] > 0, "did_not_fit", "invalid measurement")
        eligible.append(dict(row, correct_per_minute=60 * row["correct_replay_clean"] / row["seconds"]))
    fail_unless(eligible, "did_not_fit", "no candidate completed a correct replay-clean task")
    fail_unless(len({r["identity"]["declaration"] for r in eligible}) == 1, "adapter_identity_mismatch", "workload")
    selected = max(eligible, key=lambda r: (r["correct_per_minute"], -r["candidate"]["slots"]))
    body = {"version": SMOKE_VERSION, "scored": False, "candidates": list(rows), "selected": selected["candidate"],
            "serving": selected["serving"], "artifact_id": selected["identity"]["artifact_id"],
            "rule": "correct replay-clean tasks per minute; ties keep fewer slots"}
    return dict(body, sha256=canonical_hash(body))


# Phases


@dataclass
class PhaseContext:
    """The notebook's live serving hooks; tests pass fakes. ``launch`` returns a started, probed artifact server."""

    local: Path
    records: Path
    gpu: str
    shape: str
    affinity: str
    launch: Callable[..., Any]
    renderer: Any
    evidence_class: str = "live_unscored"
    cpus: int = field(default_factory=lambda: os.cpu_count() or 1)
    runtime_factory: Callable[..., Any] | None = None
    secrets: tuple[str, ...] = ()
    tasks: int = SMOKE_TASKS
    tune_tasks: int = TUNE_TASKS

    @property
    def suffix(self) -> str:
        return "-wc" if self.affinity == "work_conserving" else ""


def exported(local: Path, gpu: str) -> list[dict[str, Any]]:
    manifests = []
    for path in sorted(Path(local).glob(f"ws5-export-*-{gpu}/{MANIFEST}")):
        manifest = verify_artifact(path.parent)
        if manifest["semantic"]["row"] in SERVED_ROWS:
            manifests.append(manifest)
    return manifests


def _mirror(ctx: PhaseContext, path: Path) -> None:
    for item in sorted(path.rglob("*")) if path.is_dir() else [path]:
        if item.is_file():
            copy_verified(item, ctx.records / item.relative_to(ctx.local))


def _serving_path(ctx: PhaseContext, manifest: Mapping[str, Any]) -> Path:
    return ctx.local / f"ws5-serving-{manifest['label']}-{ctx.gpu}{ctx.suffix}" / f"{manifest['semantic']['row']}-{ctx.shape}.json"


def _smoke_root(ctx: PhaseContext, manifest: Mapping[str, Any], tag: str = "") -> Path:
    return ctx.local / (f"ws5-{tag or 'smoke'}-{manifest['label']}-{manifest['semantic']['row']}-{ctx.gpu}-{ctx.shape}"
                        f"{ctx.suffix}")


def _smoke_on(ctx: PhaseContext, manifest: Mapping[str, Any], server: Any, root: Path, variants: Sequence[Any],
              declaration: Mapping[str, Any], workers: int) -> dict[str, Any]:
    # vLLM gets the runtime for resource samples only; its requests are admitted by the server's own semaphore.
    runtime = ctx.runtime_factory(server.slots, workers, root) if ctx.runtime_factory else None
    try:
        if runtime is not None:
            runtime.start()
            runtime.set_phase("autotune")
        smoke = SmokeContext(manifest, server.client, ctx.renderer, server.serving(), runtime=runtime,
                             admission=server.admission, workers=workers, evidence_class=ctx.evidence_class,
                             secrets=ctx.secrets)
        return run_smoke(root, smoke, variants, declaration)
    finally:
        if runtime is not None:
            runtime.close()


def run_artifact_phase(name: str, ctx: PhaseContext, *, adapters: Sequence[str] | None = None) -> dict[str, Any]:
    """One part 5 serving phase over every exported artifact (module docstring)."""
    fail_unless(name in ("probe", "smoke", "autotune", "report"), "adapter_identity_mismatch", name)
    manifests = [m for m in exported(ctx.local, ctx.gpu) if adapters is None or m["label"] in adapters]
    if name == "report":
        return artifact_report(ctx, manifests)
    if not manifests:
        return {"status": "not_run", "reason": "exported_artifacts_required"}
    variants = smoke_variants(ctx.tasks)
    declaration = smoke_declaration(variants)
    results = {}
    for manifest in manifests:
        key = f"{manifest['label']}/{manifest['semantic']['row']}"
        probe_path = _serving_path(ctx, manifest)
        if name == "probe":
            results[key] = _probe(ctx, manifest, probe_path)
            continue
        probe = read(probe_path) if probe_path.exists() else None
        if probe is None or probe["status"] != "loaded":
            failure = (probe or {}).get("failure") or {"code": "artifact_missing", "detail": "run whetstone-serving-probe"}
            root = _smoke_root(ctx, manifest)
            if name == "smoke":
                results[key] = load_failure(root, manifest, declaration, failure, evidence_class=ctx.evidence_class)
                _mirror(ctx, root)
            else:
                results[key] = {"status": failure["code"]}
            continue
        if name == "smoke":
            results[key] = _with_server(ctx, manifest, probe["serving"], lambda server: _smoke_on(
                ctx, manifest, server, _smoke_root(ctx, manifest), variants, declaration,
                probe["serving"]["episode_workers"]), _smoke_root(ctx, manifest), declaration)
            _mirror(ctx, _smoke_root(ctx, manifest))
        else:
            results[key] = _autotune(ctx, manifest, probe, variants[:ctx.tune_tasks])
    summary = {"version": SMOKE_VERSION, "phase": name, "scored": False, "gpu": ctx.gpu, "shape": ctx.shape,
               "affinity": ctx.affinity, "declaration": declaration["sha256"],
               "artifacts": {key: {k: v for k, v in value.items() if k in ("status", "loaded", "counts", "tasks",
                                                                             "failure", "selected", "serving")}
                             for key, value in results.items()}}
    path = ctx.local / f"ws5-{name}-{ctx.gpu}-{ctx.shape}{ctx.suffix}.json"
    write_json_durably(path, summary)
    _mirror(ctx, path)
    statuses = {value.get("status") for value in results.values()}
    summary["status"] = ("completed" if statuses <= {"completed", "loaded", "frozen"} else "partial")
    return summary


def _failure(error: BaseException) -> dict[str, str]:
    """An artifact error keeps its code; a transport or process failure is infrastructure, never a model outcome."""
    if isinstance(error, ArtifactError):
        return {"code": error.code, "detail": error.detail}
    return {"code": "infrastructure", "detail": f"{type(error).__name__}: {error}"[:300]}


def _with_server(ctx: PhaseContext, manifest: Mapping[str, Any], serving: Mapping[str, Any], work: Callable[[Any], Any],
                 root: Path, declaration: Mapping[str, Any]) -> dict[str, Any]:
    from toolsmith.backends import LlamaCppError, LlamaCppServerError

    try:
        server = ctx.launch(manifest, serving=serving)
    except (ArtifactError, LlamaCppError, LlamaCppServerError, OSError) as error:
        return load_failure(root, manifest, declaration, _failure(error), evidence_class=ctx.evidence_class)
    try:
        return work(server)
    finally:
        server.stop()


def _probe(ctx: PhaseContext, manifest: Mapping[str, Any], path: Path) -> dict[str, Any]:
    record = {"version": SMOKE_VERSION, "artifact_id": manifest["artifact_id"], "artifact_sha256": manifest["sha256"],
              "row": manifest["semantic"]["row"], "engine": manifest["serving"]["engine"], "shape": ctx.shape,
              "affinity": ctx.affinity, "evidence_class": ctx.evidence_class}
    from toolsmith.backends import LlamaCppError, LlamaCppServerError

    failures = (ArtifactError, LlamaCppError, LlamaCppServerError, OSError)
    try:
        server = ctx.launch(manifest, serving=None)
    except failures as error:
        record.update(status=_failure(error)["code"], failure=_failure(error))
    else:
        try:
            serving = server.serving()
            fail_unless(serving["total_context"] == serving["per_slot_context"] * serving["total_slots"], "did_not_fit",
                        "total_context")
            record.update(status="loaded", fit=server.fit_record(), probe=server.probe(), serving=serving)
        except failures as error:
            record.update(status=_failure(error)["code"], failure=_failure(error))
        finally:
            server.stop()
    record["sha256"] = canonical_hash(record)
    write_json_durably(path, record)
    _mirror(ctx, path)
    return record


def _autotune(ctx: PhaseContext, manifest: Mapping[str, Any], probe: Mapping[str, Any],
              variants: Sequence[Any]) -> dict[str, Any]:
    declaration = smoke_declaration(variants)
    frozen_path = ctx.local / f"ws5-frozen-{manifest['label']}-{manifest['semantic']['row']}-{ctx.gpu}-{ctx.shape}{ctx.suffix}.json"
    if frozen_path.exists():
        frozen = read(frozen_path)
        fail_unless(frozen["sha256"] == canonical_hash({k: v for k, v in frozen.items() if k != "sha256"}),
                    "artifact_hash_mismatch", frozen_path.name)
        return {"status": "frozen", "selected": frozen["selected"], "serving": frozen["serving"]}
    rows = []
    fitted = probe["serving"]
    for index, candidate in enumerate(serving_candidates(fitted["agent_slots"], ctx.cpus)):
        total = candidate["slots"] + fitted["compactor_slots"]
        serving = dict(fitted, agent_slots=candidate["slots"], total_slots=total, episode_workers=candidate["workers"],
                       total_context=fitted["per_slot_context"] * total)
        root = ctx.local / f"{_smoke_root(ctx, manifest, tag='tune').name}-c{index}"
        result = _with_server(ctx, manifest, serving, lambda server, s=serving, r=root: dict(
            _smoke_on(ctx, manifest, server, r, variants, declaration, s["episode_workers"]),
            serving=server.serving()), root, declaration)
        _mirror(ctx, root)
        rows.append(dict(result, candidate=candidate, serving=result.get("serving", serving)))
        if result.get("status") == "did_not_fit":
            break
    try:
        frozen = freeze_serving(rows)
    except ArtifactError as error:
        return {"status": error.code, "failure": {"code": error.code, "detail": error.detail}}
    write_json_durably(frozen_path, frozen)
    _mirror(ctx, frozen_path)
    return {"status": "frozen", "selected": frozen["selected"], "serving": frozen["serving"]}


def artifact_report(ctx: PhaseContext, manifests: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Record-only: manifests, probes, replayed smokes and frozen shapes; no server, model, tool or Drive effect."""
    rows, by_engine = {}, defaultdict(set)
    variants = smoke_variants(ctx.tasks)
    for manifest in manifests:
        key = f"{manifest['label']}/{manifest['semantic']['row']}"
        probe_path, root = _serving_path(ctx, manifest), _smoke_root(ctx, manifest)
        probe = read(probe_path) if probe_path.exists() else None
        smoke, replay_failure = None, None
        if (root / "summary.json").exists():
            try:
                smoke = replay_smoke(root, variants)
            except (ArtifactError, OSError, KeyError, ValueError) as error:
                replay_failure = _failure(error) if isinstance(error, ArtifactError) else {
                    "code": "artifact_hash_mismatch", "detail": f"{type(error).__name__}: {error}"[:300]}
        frozen_path = ctx.local / f"ws5-frozen-{manifest['label']}-{manifest['semantic']['row']}-{ctx.gpu}-{ctx.shape}{ctx.suffix}.json"
        frozen = read(frozen_path) if frozen_path.exists() else None
        row = {"artifact_id": manifest["artifact_id"], "sha256": manifest["sha256"], "alias": manifest["serving"]["alias"],
               "engine": manifest["serving"]["engine"], "evidence_class": manifest["evidence_class"],
               "probe": (probe or {}).get("status", "not_run"),
               "serving": (probe or {}).get("serving"), "smoke": None, "frozen": (frozen or {}).get("selected"),
               "replay": "ok" if smoke is not None else (replay_failure or "not_run")}
        if smoke is not None:
            row["smoke"] = {"loaded": smoke["loaded"], "status": smoke["status"], "tasks": smoke.get("tasks"),
                            "counts": smoke.get("counts"), "infrastructure": smoke.get("infrastructure"),
                            "failure": smoke.get("failure")}
            if smoke["loaded"] and (smoke["counts"] or {}).get("generated"):
                by_engine[manifest["label"]].add(manifest["serving"]["engine"])
        rows[key] = row
    smoke_labels = [label for label in {m["label"] for m in manifests} if label.startswith("smoke-")]
    report = {"version": SMOKE_VERSION, "phase": "report", "scored": False, "gpu": ctx.gpu, "shape": ctx.shape,
              "affinity": ctx.affinity, "artifacts": rows,
              "m1_dual_server": {label: sorted(by_engine[label]) == ["llama.cpp", "vllm"] for label in smoke_labels},
              "families_with_smoke": sorted({key.split("/")[1] for key, row in rows.items() if row["smoke"]}),
              "mixed_adapter_batches": False,
              "note": "unscored compatibility evidence; never an M8 score or a latency claim"}
    report["sha256"] = canonical_hash(report)
    # Local only: the report is re-derived from durable records and copies nothing to Drive.
    write_json_durably(ctx.local / f"ws5-artifact-report-{ctx.gpu}-{ctx.shape}{ctx.suffix}.json", report)
    failed = [key for key, row in rows.items() if isinstance(row["replay"], dict)]
    report["status"] = "replay_failed" if failed else "recorded" if rows else "not_run"
    return report


__all__ = ["AdmittedClient", "MAX_STEPS", "MAX_TOKENS", "PhaseContext", "SMOKE_TASKS", "SmokeContext", "TUNE_TASKS",
           "artifact_report", "exported", "freeze_serving", "load_failure", "replay_smoke", "rescore",
           "run_artifact_phase", "run_smoke", "serving_candidates", "smoke_declaration", "smoke_variants", "summarize",
           "task_row"]
