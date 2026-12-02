"""Part 5 live orchestration: the phase map, the isolated evaluation environment, public caches, leased benchmark calls,
the complete bounded autotune record, the frozen matrix configuration, and durable mirrors.

**Phases.** ``WAYPOINT_PHASES`` maps every live notebook cell to the records it
writes under ``MyDrive/toolsmith/records/<gpu>/waypoint/``. ``phase_coverage``
derives each phase's status (``complete``, ``not_run``, ``did_not_fit``,
``unsupported``, ``failed``) from those records; ``live_evidence`` is true only
with a fitted capacity record, a parity record, and at least one scored live
record. The report refuses to write ``RESULTS.md`` without it.

**Isolated evaluation environment.** Public benchmark code runs only in a
separate interpreter (``WAYPOINT_EVAL_PYTHON``) whose direct packages must
equal the lock's pins; ``probe_eval_environment`` checks versions and the APIs
the drivers use, and a mismatch is ``unsupported``, never an upgrade. The
serving kernel is never touched. ``provision_commands`` lists the exact
``git``/``curl`` commands that fetch the pinned sources, data, database, and
model into the evaluation cache; ``public_cache_status`` verifies every file
hash before a benchmark cell may start.

**Benchmark calls.** ``LeasedBenchmarkModel`` makes each public-benchmark model
call through the same Toolsmith service path as the planner
(``ToolsmithPlannerModel``) while holding a slot lease for its purpose; the
grammar is the structural part of the declared schema (``structural_schema``)
and the adapter validates the reply against the full schema. ``RecordingModel``
appends every call to a JSON-lines file and serves recorded replies first, so a
resumed unit never repeats a finished call and replay needs no model.

**Autotune and freezing.** ``autotune_record`` writes the complete bounded
grid's evidence: every candidate, did-not-fit reasons, winners, fixed fields,
untuned dimensions, and a resume confirmation. ``matrix_frozen_config`` is the
shared ``frozen_config_hash`` of every matrix unit: the frozen shape, the
planner record, and every mode's execution record.
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tidemark.eval.live import PHASE_STATUSES, Phase, phase_records, verify_mirror
from toolsmith.evaluation.models import canonical_hash

from ..types import Purpose

LIVE_PHASES_VERSION = 1
WAYPOINT_PHASES: tuple[Phase, ...] = (
    Phase("capacity", "waypoint-capacity-probe", 1, ("capacity/*.json",)),
    Phase("parity", "waypoint-tokenizer-probe", 1, ("parity/*.json",)),
    Phase("planner_probe", "waypoint-planner-probe", 2, ("planner-probe/*.json",)),
    Phase("server_features", "waypoint-server-features", 5, ("server-features/*.json",)),
    Phase("dag_smoke", "waypoint-dag-smoke", 3, ("dag-smoke/*.json",)),
    Phase("repair_smoke", "waypoint-repair-smoke", 4, ("repair-smoke/*.json",)),
    Phase("adapt_depth", "waypoint-adapt-depth", 4, ("adapt-depth/*.json",)),
    Phase("six_mode_smoke", "waypoint-six-mode-smoke", 5, ("six-mode-smoke/*.json",)),
    Phase("autotune", "waypoint-autotune", 5, ("autotune/*-frozen.json",)),
    Phase("react_baseline", "waypoint-react-baseline", 1, ("runs/*-mirror.json",)),
    Phase("own_matrix", "waypoint-own-matrix", 5, ("matrix/*.json",)),
    Phase("textcraft", "waypoint-textcraft", 5, ("textcraft/*.json",)),
    Phase("travelplanner", "waypoint-travelplanner", 5, ("travelplanner/*.json",)),
    Phase("worfbench", "waypoint-worfbench", 5, ("worfbench/*.json",)),
    Phase("report", "waypoint-report", 5, ("report/RESULTS.md",), core=False),
)
SCORED_PHASES = ("react_baseline", "own_matrix", "textcraft", "travelplanner", "worfbench")
DIRECT_PACKAGES = ("gymnasium", "numpy", "networkx", "sentence-transformers", "datasets", "pandas")
_STRUCTURAL = {"type", "properties", "required", "additionalProperties", "items", "enum", "anyOf", "description", "title"}


def _status(phase: Phase, records: Sequence[Path]) -> tuple[str, str | None]:
    if phase.name == "capacity":
        fitted = [path for path in records if not path.name.endswith("-did-not-fit.json")]
        if not fitted:
            return ("did_not_fit", "only did-not-fit capacity records") if records else ("not_run", None)
        return "complete", None
    if not records:
        return "not_run", None
    latest = records[-1]
    if latest.suffix != ".json":
        return "complete", None
    try:
        value = json.loads(latest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "failed", f"unreadable record {latest.name}"
    if isinstance(value, dict):
        if value.get("status") in PHASE_STATUSES:
            return value["status"], value.get("reason")
        if value.get("passed") is False:
            return "failed", "; ".join(value.get("problems") or [])[:200] or "not passed"
    return "complete", None


def phase_coverage(gpu_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Every declared phase's status on one GPU from its records (paths relative to the GPU's Waypoint folder)."""
    root = Path(gpu_dir)
    out = {}
    for phase in WAYPOINT_PHASES:
        records = phase_records(root, phase) if root.exists() else []
        status, reason = _status(phase, records)
        out[phase.name] = {"status": status, "reason": reason, "cell": phase.cell, "part": phase.part,
                           "core": phase.core, "records": [str(path.relative_to(root)) for path in records]}
    return out


def live_evidence(gpu_dir: str | Path) -> bool:
    """A fitted capacity record, a parity record, and at least one complete scored phase whose own record says
    ``evidence: live`` (a part 5 summary, or the ReAct baseline's run manifest). CPU control-plane records never count."""
    root = Path(gpu_dir)
    coverage = phase_coverage(root)
    if coverage["capacity"]["status"] != "complete" or coverage["parity"]["status"] != "complete":
        return False
    for name in SCORED_PHASES:
        if coverage[name]["status"] != "complete":
            continue
        paths = ([root / "runs" / Path(record).name.removesuffix("-mirror.json") / "manifest.json"
                  for record in coverage[name]["records"]] if name == "react_baseline"
                 else [root / record for record in coverage[name]["records"]])
        for path in paths:
            try:
                value = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(value, dict) and value.get("evidence") == "live":
                return True
    return False


# The isolated evaluation environment


PROBE_SCRIPT = r"""
import importlib, importlib.metadata as m, json, sys
names = sys.argv[1:]
versions, apis = {}, {}
for name in names:
    try:
        versions[name] = m.version(name)
    except m.PackageNotFoundError:
        versions[name] = None
checks = {"gymnasium": "Env", "networkx": "all_topological_sorts", "sentence_transformers": "SentenceTransformer",
          "datasets": "load_dataset", "pandas": "read_csv", "numpy": "asarray"}
for module, attribute in checks.items():
    try:
        apis[f"{module}.{attribute}"] = hasattr(importlib.import_module(module), attribute)
    except Exception as exc:
        apis[f"{module}.{attribute}"] = f"{type(exc).__name__}"
try:
    from sentence_transformers import util
    apis["sentence_transformers.util.cos_sim"] = hasattr(util, "cos_sim")
except Exception as exc:
    apis["sentence_transformers.util.cos_sim"] = f"{type(exc).__name__}"
for extra in ("huggingface-hub", "torch", "transformers"):
    try:
        versions[extra] = m.version(extra)
    except m.PackageNotFoundError:
        versions[extra] = None
print(json.dumps({"python": sys.version.split()[0], "versions": versions, "apis": apis}))
"""


def probe_eval_environment(python: str | Path | None, lock: Mapping[str, Any], *,
                           run: Callable[..., Any] = subprocess.run, timeout_s: float = 300.0) -> dict[str, Any]:
    """Versions and APIs of the isolated evaluation interpreter against the lock; ``supported`` only on an exact match."""
    if not python or not Path(python).exists():
        return {"supported": False, "reason": "unsupported:no_isolated_evaluation_environment", "python": str(python)}
    pins = lock["packages"]["direct"]
    try:
        completed = run([str(python), "-I", "-c", PROBE_SCRIPT, *DIRECT_PACKAGES], capture_output=True, text=True,
                        timeout=timeout_s, check=False)
        value = json.loads((completed.stdout or "").strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired) as exc:
        return {"supported": False, "reason": f"unsupported:probe_failed:{type(exc).__name__}", "python": str(python)}
    mismatches = sorted(name for name in DIRECT_PACKAGES if value["versions"].get(name) != pins[name])
    missing_api = sorted(name for name, present in value["apis"].items() if present is not True)
    from .drivers import MIN_PYTHON

    python_ok = tuple(int(part) for part in value["python"].split(".")[:2]) >= MIN_PYTHON
    hub = value["versions"].get("huggingface-hub") or ""
    hub_ok = hub.split(".")[0] == "1" and len(hub.split(".")) > 1 and int(hub.split(".")[1]) >= 3
    problems = ([f"version:{name}={value['versions'].get(name)}!={pins[name]}" for name in mismatches]
                + [f"api:{name}" for name in missing_api] + ([] if hub_ok else [f"constraint:huggingface-hub={hub}"])
                + ([] if python_ok else [f"python:{value['python']}<3.11 (drivers need -P)"]))
    return {"supported": not problems, "reason": None if not problems else "unsupported:" + problems[0],
            "problems": problems, "python": value["python"], "versions": value["versions"], "apis": value["apis"]}


def cache_layout(cache_dir: str | Path, lock: Mapping[str, Any]) -> dict[str, Path]:
    """Where each pinned input lives in the evaluation cache (one folder per pinned commit or revision)."""
    root = Path(cache_dir)
    pins = lock["benchmarks"]
    return {
        "adapt_checkout": root / "adapt" / pins["textcraft"]["source"]["commit"],
        "textcraft_source": root / "textcraft" / pins["textcraft"]["source"]["commit"],
        "minecraft": root / "minecraft" / pins["textcraft"]["recipes"]["commit"],
        "travelplanner_source": root / "travelplanner" / pins["travelplanner"]["source"]["commit"],
        "travelplanner_data": root / "travelplanner-data" / pins["travelplanner"]["dataset"]["revision"],
        "travelplanner_zip": root / "travelplanner-database.zip",
        "worfbench_source": root / "worfbench" / pins["worfbench"]["source"]["commit"],
        "worfbench_data": root / "worfbench-data" / pins["worfbench"]["dataset"]["revision"],
        "embedding_model": root / "all-mpnet-base-v2" / pins["worfbench"]["embedding_model"]["revision"],
    }


def _git_commands(url: str, commit: str, target: Path, sparse: str | None = None) -> list[list[str]]:
    commands = [["git", "init", "-q", str(target)]]
    if sparse is not None:
        commands.append(["git", "-C", str(target), "sparse-checkout", "set", "--no-cone", sparse])
    fetch = ["git", "-C", str(target), "fetch", "-q", "--depth", "1"]
    if sparse is not None:
        fetch.append("--filter=blob:none")
    commands += [fetch + [url, commit], ["git", "-C", str(target), "checkout", "-q", "FETCH_HEAD"]]
    return commands


def provision_commands(cache_dir: str | Path, lock: Mapping[str, Any], *, present: Callable[[Path], bool] = Path.exists
                       ) -> list[list[str]]:
    """The exact fetch commands for every pinned input not yet in the cache (run each with ``check=True``)."""
    pins, paths = lock["benchmarks"], cache_layout(cache_dir, lock)
    commands: list[list[str]] = []
    for key, name in (("adapt_checkout", "textcraft"), ("travelplanner_source", "travelplanner"),
                      ("worfbench_source", "worfbench")):
        if not present(paths[key] / ".git"):
            commands += _git_commands(pins[name]["source"]["repository"], pins[name]["source"]["commit"], paths[key])
    recipes = pins["textcraft"]["recipes"]
    checkout = paths["minecraft"] / "checkout"
    if not present(checkout / ".git"):
        commands += _git_commands(recipes["repository"], recipes["commit"], checkout, sparse=recipes["path"] + "/*")
    hub = "https://huggingface.co"
    for name, folder, base in (("travelplanner", "travelplanner_data", f"{hub}/datasets/{pins['travelplanner']['dataset']['repo']}"),
                               ("worfbench", "worfbench_data", f"{hub}/datasets/{pins['worfbench']['dataset']['repo']}")):
        revision = pins[name]["dataset"]["revision"]
        for relative in pins[name]["dataset"]["files"]:
            target = paths[folder] / relative
            if not present(target):
                commands.append(["curl", "-fsSL", "--create-dirs", "-o", str(target), f"{base}/resolve/{revision}/{relative}"])
    model = pins["worfbench"]["embedding_model"]
    for relative in model["files"]:
        target = paths["embedding_model"] / relative
        if not present(target):
            commands.append(["curl", "-fsSL", "--create-dirs", "-o", str(target),
                             f"{hub}/{model['repo']}/resolve/{model['revision']}/{relative}"])
    if not present(paths["travelplanner_zip"]):
        commands.append(["curl", "-fsSL", "--create-dirs", "-o", str(paths["travelplanner_zip"]),
                         pins["travelplanner"]["database"]["download"]])
    return commands


def _hashes(root: Path, expected: Mapping[str, str], label: str) -> list[str]:
    import hashlib

    problems = []
    for relative, digest in sorted(expected.items()):
        path = root / relative
        if not path.is_file():
            problems.append(f"{label}:{relative}:missing")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            problems.append(f"{label}:{relative}:sha256_mismatch")
    return problems


def prepare_caches(cache_dir: str | Path, lock: Mapping[str, Any]) -> dict[str, Any]:
    """After the fetch commands: the hash-checked lowercase TextCraft package, the recipe folder, and the TravelPlanner
    source tree with its pinned database extracted beside ``evaluation/`` (idempotent)."""
    import hashlib
    import zipfile

    from .textcraft import prepare_source

    pins, paths = lock["benchmarks"], cache_layout(cache_dir, lock)
    prepare_source(paths["adapt_checkout"], paths["textcraft_source"], pins["textcraft"]["source"]["files"])
    recipes = paths["minecraft"] / "recipes"
    source = paths["minecraft"] / "checkout" / pins["textcraft"]["recipes"]["path"]
    if not recipes.exists() and source.is_dir():
        recipes.symlink_to(source, target_is_directory=True)
    database = pins["travelplanner"]["database"]
    zip_path = paths["travelplanner_zip"]
    if zip_path.is_file() and hashlib.sha256(zip_path.read_bytes()).hexdigest() == database["zip_sha256"]:
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                name = member.filename
                if name.startswith("database/") and not member.is_dir() and ".." not in Path(name).parts \
                        and "__MACOSX" not in name and name in database["files"]:
                    target = paths["travelplanner_source"] / name
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(archive.read(member))
    return public_cache_status(cache_dir, lock)


def public_cache_status(cache_dir: str | Path, lock: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Per benchmark: ``ready`` only when every pinned file is present with its hash (problems listed otherwise)."""
    from .textcraft import TextCraftError, recipe_tree_sha256

    pins, paths = lock["benchmarks"], cache_layout(cache_dir, lock)
    textcraft = _hashes(paths["textcraft_source"] / "textcraft",
                        {Path(k).name: v for k, v in pins["textcraft"]["source"]["files"].items()}, "textcraft_source")
    try:
        count, digest = recipe_tree_sha256(paths["minecraft"] / "recipes")
        if (count, digest) != (pins["textcraft"]["recipes"]["files"], pins["textcraft"]["recipes"]["tree_sha256"]):
            textcraft.append("recipes:tree_mismatch")
    except (OSError, TextCraftError):
        textcraft.append("recipes:missing")
    travelplanner = (_hashes(paths["travelplanner_source"], pins["travelplanner"]["source"]["files"], "source")
                     + _hashes(paths["travelplanner_data"], pins["travelplanner"]["dataset"]["files"], "dataset")
                     + _hashes(paths["travelplanner_source"], pins["travelplanner"]["database"]["files"], "database"))
    worfbench = (_hashes(paths["worfbench_source"], pins["worfbench"]["source"]["files"], "source")
                 + _hashes(paths["worfbench_data"], pins["worfbench"]["dataset"]["files"], "dataset")
                 + _hashes(paths["embedding_model"], pins["worfbench"]["embedding_model"]["files"], "model"))
    return {name: {"ready": not problems, "problems": problems[:20], "problem_count": len(problems)}
            for name, problems in (("textcraft", textcraft), ("travelplanner", travelplanner), ("worfbench", worfbench))}


# Benchmark model calls


def structural_schema(schema: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The part of a JSON schema the Toolsmith grammar enforces (bounds and patterns are validated afterwards)."""
    if schema is None:
        return None

    def strip(node: Any) -> Any:
        if isinstance(node, Mapping):
            out = {}
            for key, value in node.items():
                if key not in _STRUCTURAL:
                    continue
                if key == "properties":
                    out[key] = {name: strip(child) for name, child in value.items()}
                elif key in ("items",) or (key == "additionalProperties" and isinstance(value, Mapping)):
                    out[key] = strip(value)
                elif key == "anyOf":
                    out[key] = [strip(child) for child in value]
                else:
                    out[key] = value
            return out
        return node

    return strip(schema)


class LeasedBenchmarkModel:
    """Public-benchmark model calls through the planner's Toolsmith service path, each holding a slot lease."""

    def __init__(self, service_factory: Callable[[str], Any], leaser: Any, *, model: str, temperature: float = 0.0,
                 seed: int = 0) -> None:
        self.service_factory, self.leaser, self.model = service_factory, leaser, model
        self.temperature, self.seed = temperature, seed

    def request(self, messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any] | None, max_tokens: int) -> Any:
        from toolsmith.api import ChatCompletionRequest

        options: dict[str, Any] = {}
        if schema is not None:
            options["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "benchmark_output", "strict": True, "schema": structural_schema(schema)}}
        return ChatCompletionRequest(model=self.model, messages=[dict(m) for m in messages], tools=[], tool_choice=None,
                                     max_tokens=max_tokens, temperature=self.temperature, seed=self.seed,
                                     chat_template_kwargs={"enable_thinking": False}, **options)

    def call(self, purpose: str, messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any] | None, *, owner: str,
             max_tokens: int) -> dict[str, Any]:
        from ..planner import CallKey, ModelCallCapReached, ToolsmithPlannerModel

        request = self.request(messages, schema, max_tokens)
        digest = canonical_hash({"messages": [dict(m) for m in messages], "schema": schema, "max_tokens": max_tokens})
        key = CallKey(owner, "benchmark", 0, purpose, digest, canonical_hash([dict(m) for m in messages][:1]),
                      canonical_hash(schema))
        try:
            with self.leaser.leased(owner, Purpose(purpose)) as lease:
                slot = getattr(lease, "slot_id", None)
                reply = ToolsmithPlannerModel(self.service_factory(owner)).call(request, key=key, id_slot=slot, stream=False)
        except ModelCallCapReached:
            return {"status": "cap_reached", "content": None, "usage": {}, "error": "model_call_cap"}
        return {"status": reply.status, "content": reply.content, "usage": dict(reply.usage or {}),
                "error": reply.error_code, "slot_id": slot}


class RecordingModel:
    """Serves recorded replies first (by request hash and occurrence), else calls ``inner`` and appends the call."""

    def __init__(self, inner: Any, path: str | Path, *, allow_live: bool = True) -> None:
        self.inner, self.path, self.allow_live = inner, Path(path), allow_live
        self.recorded: dict[str, list[dict[str, Any]]] = {}
        self.seen: Counter = Counter()
        self.live_calls = 0
        self._lock = threading.Lock()
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        record = json.loads(line)
                    except ValueError:
                        break  # a torn last line is not trusted
                    self.recorded.setdefault(record["request_sha256"], []).append(record)

    def call(self, purpose: str, messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any] | None, *, owner: str,
             max_tokens: int) -> dict[str, Any]:
        digest = canonical_hash({"purpose": purpose, "owner": owner, "messages": [dict(m) for m in messages],
                                 "schema": schema, "max_tokens": max_tokens})
        with self._lock:
            index = self.seen[digest]
            self.seen[digest] += 1
            previous = self.recorded.get(digest, [])
        if index < len(previous):
            return dict(previous[index]["reply"])
        if not self.allow_live:
            raise RuntimeError("replay asked for a model call that is not recorded")
        reply = dict(self.inner.call(purpose, messages, schema, owner=owner, max_tokens=max_tokens))
        with self._lock:
            self.live_calls += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"request_sha256": digest, "purpose": purpose, "owner": owner,
                                         "reply": reply}, sort_keys=True) + "\n")
        return reply


class ScriptedBenchmarkModel:
    """CPU stand-in: ``script(purpose, messages, schema) -> content`` (control-plane evidence only)."""

    def __init__(self, script: Callable[[str, Sequence[Mapping[str, str]], Mapping[str, Any] | None], str | None]) -> None:
        self.script, self.calls = script, Counter()

    def call(self, purpose: str, messages: Sequence[Mapping[str, str]], schema: Mapping[str, Any] | None, *, owner: str,
             max_tokens: int) -> dict[str, Any]:
        self.calls[purpose] += 1
        content = self.script(purpose, messages, schema)
        if content is None:
            return {"status": "unavailable", "content": None, "usage": {}, "error": "scripted_unavailable"}
        return {"status": "ok", "content": content, "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


# Autotune and frozen configuration


AUTOTUNE_FIXED = ("model", "gguf", "tokenizer_template", "llama_cpp_build", "kv_cache", "per_slot_context", "affinity")
AUTOTUNE_UNTUNED = ("judge_slot_policy (shared agent slots, judge last)", "compactor (not used by Waypoint modes)",
                    "repair workers (repairs run between segments on the unit's worker)",
                    "public-benchmark episode workers (one environment process per seed, serial)",
                    "WorfBench evaluator threads (fixed at the frozen CPU worker count)")


def autotune_record(frozen: Any, planner: Any, executions: Mapping[str, Any], *, capacity: Mapping[str, Any] | None,
                    resumed: bool, confirmation: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The complete bounded grid's evidence for one GPU/shape/policy (unscored; nothing here is a result)."""
    return {
        "version": LIVE_PHASES_VERSION, "status": "complete", "policy": frozen.policy,
        "shape": {"sha256": frozen.sha256, "serving": dict(frozen.serving), "plan": dict(frozen.plan),
                  "candidates": list(frozen.selection.get("measurements") or []),
                  "did_not_fit": [m for m in frozen.selection.get("measurements") or [] if not m.get("fits", True)]},
        "planner": {"sha256": planner.sha256, "concurrency": planner.planner_concurrency,
                    "candidates": list(planner.selection.get("measurements") or [])},
        "executions": {mode: {"sha256": record.sha256, "node_workers": record.node_workers,
                              "max_parallel": record.max_parallel,
                              "candidates": list(record.selection.get("measurements") or [])}
                       for mode, record in sorted(executions.items())},
        "capacity": dict(capacity) if capacity is not None else None,
        "fixed": list(AUTOTUNE_FIXED), "untuned": list(AUTOTUNE_UNTUNED), "resumed": resumed,
        "resume_confirmation": dict(confirmation) if confirmation is not None else None,
        "selection_rule": "correct replay-clean tasks per minute of whole-candidate wall time; ties keep the default",
        "scored": False,
    }


def matrix_frozen_config(frozen: Any, planner: Any, executions: Mapping[str, Any]) -> str:
    """The shared frozen configuration hash of every matrix unit (shape, planner record, every mode's execution)."""
    return canonical_hash({"shape": frozen.sha256, "planner": planner.sha256,
                           "executions": {mode: record.sha256 for mode, record in sorted(executions.items())}})


def mirror_run(run_dir: str | Path, drive_dir: str | Path, *, copy: Callable[[Path, Path], Any] | None = None) -> dict[str, Any]:
    """Copy every run file except claims and temporaries to Drive, then verify size and SHA-256 of each."""
    from toolsmith.artifacts import copy_snapshot

    run_dir, drive_dir = Path(run_dir), Path(drive_dir)
    copy = copy or copy_snapshot
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and not path.name.endswith((".claim", ".tmp")) and "claims" not in path.parts:
            copy(path, drive_dir / path.relative_to(run_dir))
    return verify_mirror(run_dir, drive_dir)


def restore_run(run_dir: str | Path, drive_dir: str | Path) -> bool:
    """Restore a run from Drive into local SSD when the local copy is missing (never over active state)."""
    import shutil

    run_dir, drive_dir = Path(run_dir), Path(drive_dir)
    if not (run_dir / "manifest.json").exists() and (drive_dir / "manifest.json").exists():
        shutil.copytree(drive_dir, run_dir, dirs_exist_ok=True)
        return True
    return False


def unsupported_summary(benchmark: str, reason: str, **detail: Any) -> dict[str, Any]:
    """The record a public-benchmark cell writes when its probes did not pass (the cell does not start)."""
    return {"benchmark": benchmark, "status": "unsupported", "reason": reason, **detail, "results": None}


__all__ = [
    "AUTOTUNE_FIXED",
    "AUTOTUNE_UNTUNED",
    "DIRECT_PACKAGES",
    "LeasedBenchmarkModel",
    "RecordingModel",
    "SCORED_PHASES",
    "ScriptedBenchmarkModel",
    "WAYPOINT_PHASES",
    "autotune_record",
    "cache_layout",
    "live_evidence",
    "matrix_frozen_config",
    "mirror_run",
    "phase_coverage",
    "prepare_caches",
    "probe_eval_environment",
    "provision_commands",
    "public_cache_status",
    "restore_run",
    "structural_schema",
    "unsupported_summary",
]
