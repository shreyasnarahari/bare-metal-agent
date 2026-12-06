"""Probe-gated vLLM batch-invariance experiment: capability evidence, fit, a balanced factorial, and variance tables.

**Capability evidence.** ``capability_evidence`` records the documented minimum
compute capability (8.0 in the versioned docs), the pinned source's comment
(>= 9.0 in ``vllm/envs.py``), and the conflict between them. Neither a document
nor a GPU name is evidence of support: ``support_status`` reads only an actual
probe record from ``vllm_driver.py probe`` (``VLLM_BATCH_INVARIANT=1`` startup,
the pinned module's activation flag read in-process, Qwen3-8B-AWQ loaded, seeded
generation, and identical temperature-0 token ids for the same prompts served
one at a time and inside a larger batch). A failed startup or an inactive flag is
``unsupported``; anything partial or ambiguous is ``inconclusive``.

**Fit.** ``fit_estimate`` derives the KV need from the actual AWQ config (2 x
layers x KV heads x head dim x fp16 bytes per token) and the actual weight bytes,
at the required per-slot context, against free VRAM at the declared memory
fraction. It only ranks candidates: the measured startup decides. The requested
eight-way concurrency is a cell only when it fits at the required per-slot
context; otherwise it is ``did_not_fit`` and a smaller measured concurrency is a
separately named candidate (``concurrency_<n>``), never labeled "1 versus 8".
Context is never reduced to make a cell fit. The llama.cpp server is stopped
before vLLM starts (no co-residency) and its exact frozen shape is restored
afterwards.

**Design.** ``factorial_design`` crosses batch invariance (off/on), temperature
(0 and 0.7, fixed seed lists; never lowered to shrink variance), and serving
concurrency (1 and the measured cell), with identical prompts and seeds and a
seeded balanced order of cells and requests. Each cell has an identity hash.

**Analysis.** ``variance_table`` reports, from records only: serving variance at
fixed sampling (the same prompt, seed, temperature, and invariance setting served
at different concurrencies and repeats: exact token-id match rate, mean
normalized edit distance, and semantic disagreement in parse validity or task
success) and sampling variance at fixed serving shape (different seeds at the
same concurrency and temperature). Every declared cell that did not run stays
listed (``did_not_fit``, ``unsupported``, ``inconclusive``); with no records the
table is ``not_run`` and no variance, slowdown, or determinism claim is made.
This experiment's AWQ/vLLM identity is never merged with llama.cpp Q4_K_M rows.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from toolsmith.evaluation.models import canonical_hash

DETERMINISM_VERSION = 1
TEMPERATURES = (0.0, 0.7)
INVARIANCE = (False, True)
REQUESTED_CONCURRENCY = 8
MIB = 1024 * 1024
EXPERIMENT_IDENTITY = "vllm_awq_separate_profile_never_q4_k_m"
DEFAULT_PROMPTS = (
    {"prompt_id": "json_order", "expect_json": True, "messages": [{"role": "user", "content":
        'Return the JSON object {"order": "#W1", "status": "placed"} and nothing else.'}]},
    {"prompt_id": "arithmetic", "expected_substring": "42", "messages": [{"role": "user", "content":
        "What is 17 + 25? Answer with the number only."}]},
    {"prompt_id": "policy", "messages": [{"role": "user", "content":
        "A customer asks to cancel a shipped order. In one sentence, what should the agent do?"}]},
)
DEFAULT_SEEDS = (11, 23)


def capability_evidence(lock: Mapping[str, Any]) -> dict[str, Any]:
    """The documented and source minimum compute capabilities and their conflict (module docstring)."""
    vllm = lock["vllm"]
    docs, source = vllm["documentation"], vllm["source"]
    return {"package": vllm["package"], "commit": vllm["commit"], "documented_minimum": docs["minimum_compute_capability"],
            "documentation_url": docs["url"], "source_minimum": source["minimum_compute_capability"],
            "source_file": source["file"], "source_line": source["line"], "source_sha256": source["sha256"],
            "conflict": docs["minimum_compute_capability"] != source["minimum_compute_capability"],
            "decision_rule": "only an actual startup/activation/output probe decides; no GPU name or document",
            "model": {key: vllm["model"][key] for key in ("repo", "revision")}}


def kv_bytes_per_token(config: Mapping[str, Any], *, dtype_bytes: int = 2) -> int:
    return 2 * int(config["num_hidden_layers"]) * int(config["num_key_value_heads"]) * int(config["head_dim"]) * dtype_bytes


def fit_estimate(*, vram_total_mib: int, vram_free_mib: int, config: Mapping[str, Any], weight_bytes: int,
                 per_slot_context: int, concurrency: int, memory_fraction: float = 0.90,
                 overhead_mib: int = 1536) -> dict[str, Any]:
    """An estimate of whether ``concurrency`` sequences of ``per_slot_context`` fit (the measured probe decides)."""
    if per_slot_context > int(config["max_position_embeddings"]):
        return {"fits": False, "reason": "did_not_fit:context_exceeds_model_maximum", "concurrency": concurrency,
                "per_slot_context": per_slot_context}
    kv = kv_bytes_per_token(config) * per_slot_context * concurrency
    required = weight_bytes + kv + overhead_mib * MIB
    budget = min(int(vram_total_mib * memory_fraction), int(vram_free_mib)) * MIB
    return {"fits": required <= budget, "reason": None if required <= budget else "did_not_fit:estimated_vram",
            "concurrency": concurrency, "per_slot_context": per_slot_context,
            "required_mib": round(required / MIB, 1), "budget_mib": round(budget / MIB, 1),
            "kv_mib": round(kv / MIB, 1), "weights_mib": round(weight_bytes / MIB, 1), "estimate_only": True}


def concurrency_cells(estimates: Mapping[int, Mapping[str, Any]], measured: Mapping[int, Mapping[str, Any]] | None = None
                      ) -> dict[str, Any]:
    """The serving-concurrency cells: ``1`` and the requested eight-way cell if it fit (measured when available),
    else ``did_not_fit`` plus the largest smaller measured candidate under its own name."""
    measured = measured or {}

    def fits(n: int) -> bool:
        if n in measured:
            return bool(measured[n].get("started")) and bool(measured[n].get("fits", True))
        return bool((estimates.get(n) or {}).get("fits"))

    cells = {"single": 1 if fits(1) else None}
    listed = []
    if not fits(1):
        listed.append({"cell": "concurrency_1", "status": "did_not_fit",
                       "evidence": measured.get(1) or estimates.get(1)})
    if fits(REQUESTED_CONCURRENCY):
        cells["requested"] = REQUESTED_CONCURRENCY
    else:
        listed.append({"cell": f"concurrency_{REQUESTED_CONCURRENCY}", "status": "did_not_fit",
                       "evidence": measured.get(REQUESTED_CONCURRENCY) or estimates.get(REQUESTED_CONCURRENCY)})
        smaller = [n for n in sorted(set(estimates) | set(measured)) if 1 < n < REQUESTED_CONCURRENCY and fits(n)]
        if smaller:
            cells["candidate"] = max(smaller)
    return {"cells": cells, "listed": listed,
            "labels": {key: f"concurrency_{value}" for key, value in cells.items() if value is not None},
            "note": "a smaller measured concurrency is its own candidate, never the requested eight-way cell"}


def support_status(probe: Mapping[str, Any] | None) -> dict[str, Any]:
    """``supported`` / ``unsupported`` / ``inconclusive`` from an actual probe record only (module docstring)."""
    if not probe:
        return {"status": "inconclusive", "reason": "no probe record"}
    if probe.get("startup_ok") is False:
        return {"status": "unsupported", "reason": f"startup_failed:{probe.get('error') or 'unknown'}"}
    if probe.get("batch_invariant_active") is False:
        return {"status": "unsupported", "reason": "batch_invariant_mode_not_active"}
    required = ("startup_ok", "batch_invariant_active", "model_loaded", "seeded_generation_ok")
    missing = [name for name in required if probe.get(name) is not True]
    if missing:
        return {"status": "inconclusive", "reason": "missing:" + ",".join(missing)}
    if probe.get("cross_batch_identical") is True:
        return {"status": "supported", "reason": None, "compute_capability": probe.get("compute_capability")}
    if probe.get("cross_batch_identical") is False:
        return {"status": "inconclusive", "reason": "invariance_on_but_cross_batch_outputs_differ"}
    return {"status": "inconclusive", "reason": "cross_batch_check_not_run"}


def factorial_design(prompts: Sequence[Mapping[str, Any]], *, seeds: Sequence[int], repeats: int,
                     concurrency: Mapping[str, int | None], order_seed: int = 0,
                     invariance: Sequence[bool] = INVARIANCE, temperatures: Sequence[float] = TEMPERATURES
                     ) -> dict[str, Any]:
    """Every cell (invariance x temperature x concurrency) with identical prompts/seeds and a balanced seeded order."""
    if repeats < 2:
        raise ValueError("serving variance needs at least two repeats per (prompt, seed)")
    if len(seeds) < 2:
        raise ValueError("sampling variance needs at least two seeds")
    if any(temperature < 0 for temperature in temperatures):
        raise ValueError("temperatures are non-negative")
    ids = [prompt["prompt_id"] for prompt in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("prompt ids must be unique")
    shapes = [(label, value) for label, value in concurrency.items() if value is not None]
    cells = []
    for on, temperature, (label, value) in itertools.product(invariance, temperatures, shapes):
        requests = [{"prompt_id": prompt["prompt_id"], "seed": int(seed), "repeat": repeat}
                    for repeat in range(repeats) for prompt in prompts for seed in seeds]
        random.Random(f"{order_seed}:{on}:{temperature}:{value}").shuffle(requests)
        identity = {"batch_invariant": on, "temperature": temperature, "concurrency": value, "label": label}
        cells.append({**identity, "cell_id": "dc_" + canonical_hash(identity)[:16], "requests": requests})
    order = list(range(len(cells)))
    random.Random(order_seed).shuffle(order)
    # Balance: every invariance setting starts a process group; within a group cells keep the seeded order.
    groups = {on: [cells[index]["cell_id"] for index in order if cells[index]["batch_invariant"] == on] for on in invariance}
    return {"version": DETERMINISM_VERSION, "cells": cells, "order": [cells[index]["cell_id"] for index in order],
            "process_groups": groups, "prompts": [dict(prompt) for prompt in prompts], "seeds": list(seeds),
            "repeats": repeats, "design_sha256": canonical_hash({"cells": cells, "prompts": list(prompts)}),
            "identity": EXPERIMENT_IDENTITY}


def edit_distance(left: Sequence[Any], right: Sequence[Any]) -> int:
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, start=1):
        current = [i]
        for j, b in enumerate(right, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def _normalized(left: Sequence[Any], right: Sequence[Any]) -> float:
    longest = max(len(left), len(right))
    return edit_distance(left, right) / longest if longest else 0.0


def _group_metrics(groups: Mapping[Any, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    usable = {key: rows for key, rows in groups.items() if len(rows) >= 2}
    if not usable:
        return {"groups": 0, "exact_match": None, "mean_edit_distance": None, "semantic_disagreement": None,
                "null_reason": "no group with two or more outputs"}
    exact, edits, semantic = 0, [], 0
    for rows in usable.values():
        hashes = {row["output_sha256"] for row in rows}
        exact += len(hashes) == 1
        tokens = [row.get("token_ids") or list((row.get("text") or "")) for row in rows]
        edits += [_normalized(a, b) for a, b in itertools.combinations(tokens, 2)]
        semantic += len({(row.get("parse_valid"), row.get("success")) for row in rows}) > 1
    return {"groups": len(usable), "outputs": sum(len(rows) for rows in usable.values()),
            "exact_match": exact / len(usable), "mean_edit_distance": sum(edits) / len(edits) if edits else 0.0,
            "semantic_disagreement": semantic / len(usable), "null_reason": None}


def variance_table(records: Sequence[Mapping[str, Any]], *, design: Mapping[str, Any] | None = None,
                   support: Mapping[str, Any] | None = None, listed: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]:
    """Serving and sampling variance rows from records only (module docstring)."""
    ok = [row for row in records if row.get("status") == "ok" and row.get("output_sha256")]
    errors = [row for row in records if row.get("status") != "ok"]
    rows = []
    if ok:
        serving: dict[Any, list] = defaultdict(list)
        sampling: dict[Any, list] = defaultdict(list)
        for row in ok:
            serving[(row["batch_invariant"], row["temperature"], row["prompt_id"], row["seed"])].append(row)
            sampling[(row["batch_invariant"], row["temperature"], row["concurrency"], row["prompt_id"],
                      row["repeat"])].append(row)
        for on in sorted({row["batch_invariant"] for row in ok}):
            for temperature in sorted({row["temperature"] for row in ok}):
                rows.append({"source": "serving", "batch_invariant": on, "temperature": temperature,
                             "varies": "concurrency_and_repeat", "fixed": "prompt, seed, temperature, invariance",
                             **_group_metrics({key: value for key, value in serving.items()
                                               if key[0] == on and key[1] == temperature})})
                for concurrency in sorted({row["concurrency"] for row in ok}):
                    rows.append({"source": "sampling", "batch_invariant": on, "temperature": temperature,
                                 "concurrency": concurrency, "varies": "seed",
                                 "fixed": "prompt, repeat, concurrency, temperature, invariance",
                                 **_group_metrics({key: value for key, value in sampling.items()
                                                   if key[0] == on and key[1] == temperature and key[2] == concurrency})})
    status = "measured" if ok else "not_run"
    return {"version": DETERMINISM_VERSION, "status": status, "identity": EXPERIMENT_IDENTITY, "rows": rows,
            "records": len(records), "errors": len(errors), "support": dict(support) if support else None,
            "listed": [dict(item) for item in listed],
            "declared_cells": [{key: cell[key] for key in ("cell_id", "batch_invariant", "temperature", "concurrency",
                                                           "label")} for cell in (design or {}).get("cells", [])],
            "interpretation": ("records only; temperature-0 serving variance and seeded sampling variance are separate "
                               "rows; no claim without records, and no AWQ/vLLM row joins a llama.cpp Q4_K_M row")}


def output_sha256(token_ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(token_ids)).encode()).hexdigest()


# Running the isolated vLLM driver (one process per invariance setting; llama-server is stopped first)


def vllm_environment(*, home: str, threads: int, batch_invariant: bool, hf_home: str | None = None) -> dict[str, str]:
    from .broker import driver_environment

    extra = {"VLLM_BATCH_INVARIANT": "1" if batch_invariant else "0", "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
             "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1"}
    if hf_home:
        extra["HF_HOME"] = hf_home
    return driver_environment(home=home, threads=threads, extra=extra)


def run_vllm(python: str, mode: str, request: Mapping[str, Any], *, work_dir: Any, batch_invariant: bool,
             timeout_s: float = 3600.0, run: Any = None, threads: int = 2, hf_home: str | None = None,
             extra_env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """One driver process (``probe`` or ``run``); a crash or timeout is recorded as a failed startup, never retried."""
    import subprocess
    from pathlib import Path

    from .broker import driver_argv

    if mode not in ("probe", "run"):
        raise ValueError("mode is probe or run")
    run = run or subprocess.run
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    tag = f"{mode}-{'bi' if batch_invariant else 'base'}-{canonical_hash(dict(request))[:10]}"
    request_path, response_path = work / f"{tag}-request.json", work / f"{tag}-response.json"
    request_path.write_text(json.dumps(dict(request), sort_keys=True), encoding="utf-8")
    env = vllm_environment(home=str(work / "home"), threads=threads, batch_invariant=batch_invariant, hf_home=hf_home)
    env.update(dict(extra_env or {}))
    from pathlib import Path as _Path

    driver = _Path(__file__).resolve().parent / "drivers" / "vllm_driver.py"
    try:
        completed = run(driver_argv(python, driver, mode, str(request_path), str(response_path)), env=env, cwd=str(work),
                        capture_output=True, text=True, timeout=timeout_s, check=False)
        code = completed.returncode
        stderr = (completed.stderr or "")[-2000:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"startup_ok": False, "error": f"driver_process:{type(exc).__name__}", "records": []}
    (work / f"{tag}.log").write_text(stderr, encoding="utf-8")
    if code != 0 or not response_path.is_file():
        return {"startup_ok": False, "error": f"driver_exit:{code}", "stderr_tail": stderr[-500:], "records": []}
    return json.loads(response_path.read_text(encoding="utf-8"))


def run_design(python: str, design: Mapping[str, Any], *, model_dir: str, per_slot_context: int, memory_fraction: float,
               work_dir: Any, max_tokens: int = 128, run: Any = None, timeout_s: float = 3600.0,
               tokenizer_dir: str | None = None) -> dict[str, Any]:
    """Every cell of a design: one engine process per invariance setting (``max_num_seqs`` = the largest concurrency)."""
    by_id = {cell["cell_id"]: cell for cell in design["cells"]}
    records: list[dict[str, Any]] = []
    processes = {}
    for on, cell_ids in design["process_groups"].items():
        cells = [by_id[cell_id] for cell_id in cell_ids]
        if not cells:
            continue
        request = {"model_dir": model_dir, "tokenizer_dir": tokenizer_dir, "per_slot_context": per_slot_context,
                   "concurrency": max(int(cell["concurrency"]) for cell in cells), "memory_fraction": memory_fraction,
                   "prompts": design["prompts"], "cells": cells, "max_tokens": max_tokens}
        result = run_vllm(python, "run", request, work_dir=work_dir, batch_invariant=bool(on), run=run, timeout_s=timeout_s)
        processes[str(on)] = {key: result.get(key) for key in ("startup_ok", "error", "batch_invariant_active",
                                                               "batch_invariant_env", "hardware", "wall_s")}
        records += list(result.get("records") or [])
    return {"records": records, "processes": processes}


__all__ = [
    "DEFAULT_PROMPTS",
    "DEFAULT_SEEDS",
    "DETERMINISM_VERSION",
    "run_design",
    "run_vllm",
    "vllm_environment",
    "EXPERIMENT_IDENTITY",
    "INVARIANCE",
    "REQUESTED_CONCURRENCY",
    "TEMPERATURES",
    "capability_evidence",
    "concurrency_cells",
    "edit_distance",
    "factorial_design",
    "fit_estimate",
    "kv_bytes_per_token",
    "output_sha256",
    "support_status",
    "variance_table",
]
