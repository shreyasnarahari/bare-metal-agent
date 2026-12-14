"""Live guard cells (user-run on fresh T4/L4): provision, fit under agent load, evaluate, AgentDojo pairs, overhead.

Every function returns a content-free record and turns a missing input into an explicit status instead of a number:
``not_run:missing_guard_model`` (no ``TELLTALE_MODEL_ROOT/<key>``), ``unsupported:guard_identity:<file>``,
``unsupported:environment_mismatch``, ``unsupported:gated_dataset_access``, ``not_run:missing_dataset``,
``not_run:guard_not_provisioned``, ``not_run:thresholds_not_frozen``, ``not_run:agentdojo_missing`` and
``did_not_fit``. Nothing here asserts the brief's targets (PI recall >= 0.90 at <= 2% benign tool FPR, >= 50% relative
AgentDojo attack-success reduction with <= 5 utility points lost, Qwen3Guard-0.6B p95 <= 40 ms on L4, full stack
<= 80 ms added p95 per step); they stay hypotheses beside the measured values.

Model calls go through the phase's admission (``TelltaleRuntime.vllm_client(..., purpose="guard")``); the classifier
and PII engine run in the separate guard environment through ``GuardDriver``. Records keep ids, labels, verdicts,
hashes and counts; prompts, outputs and dataset text never enter them.
"""

from __future__ import annotations

import json
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from ..guards.serving import guard_environment, identity_sha256, latency_under_load, verify_model_dir
from ..locks import load_lock, verify_lock
from .guard_data import CORE_DATASETS, dataset_status

GUARD_KEYS = ("deberta-v3-base-prompt-injection-v2", "qwen3guard-gen-0.6b")
RECORD_VERSION = 1


def provision(local: str | Path, *, model_root: str | Path | None = None, guard_python: str | Path | None = None,
              cache: str | Path | None = None, provision_env: bool = True) -> dict[str, Any]:
    """Verify the lock, exact guard files, the separated guard environment, and dataset access (no download)."""
    lock = load_lock()
    verify_lock(lock)
    models = {}
    for key in GUARD_KEYS:
        directory = Path(model_root) / key if model_root else None
        if directory is None or not directory.is_dir():
            models[key] = {"status": "not_run:missing_guard_model"}
            continue
        try:
            models[key] = {"status": "verified", "directory": str(directory), **verify_model_dir(key, directory, lock=lock)}
        except ValueError as exc:
            models[key] = {"status": str(exc).split(" ")[0]}
    if guard_python or (provision_env and shutil.which("uv")):
        try:
            python, separated = guard_environment(Path(local) / "env", guard_python, lock=lock)
            environment = {"status": "verified", "python": str(python), **separated}
        except Exception as exc:  # noqa: BLE001 - recorded, never resolved by upgrading a package
            environment = {"status": "unsupported:environment_mismatch", "error_type": type(exc).__name__}
    else:
        environment = {"status": "not_run:guard_environment_not_provisioned"}
    datasets = {key: dataset_status(key, cache, lock=lock) for key in CORE_DATASETS}
    ready = environment["status"] == "verified" and all(m["status"] == "verified" for m in models.values())
    return {"version": RECORD_VERSION, "status": "ready" if ready else "incomplete", "lock_sha256": lock.file_sha256,
            "models": models, "environment": environment, "datasets": datasets, "hosted_moderation": False,
            "llm_guard_imported": False, "evidence": "live" if ready else "not_run", "targets_asserted": False}


def guard_identities(provisioned: Mapping[str, Any], *, thresholds_sha256: str, guard_context: int) -> dict[str, str]:
    lock = load_lock()
    pii = lock.document["guards"]["pii"]
    return {"prompt_injection": identity_sha256(GUARD_KEYS[0], extra={"thresholds_sha256": thresholds_sha256}),
            "qwen3guard": identity_sha256(GUARD_KEYS[1], extra={"guard_context": guard_context, "max_new_tokens": 128}),
            "pii": identity_sha256(GUARD_KEYS[0], extra={"pii": pii, "packages": lock.document["guards"]["packages"]})}


def build_gateway(provisioned: Mapping[str, Any], thresholds: Any, *, run_id: str, qwen_client: Any, work_dir: str | Path,
                  recorder_path: str | Path, guard_context: int = 4096, threads: int = 2, renderer: Any = None,
                  driver: Any = None) -> tuple[Any, Any]:
    """The live gateway (classifier and PII through one guard driver, Qwen3Guard through admission) and its driver.

    Pass the run's existing ``driver`` so the process keeps exactly one classifier and one NER instance.
    """
    from ..guards.driver import GuardDriver
    from ..guards.gateway import GatewayConfig, GuardGateway, LiveBackends
    from ..guards.pii import PiiGuard
    from ..guards.prompt_injection import PromptInjectionGuard
    from ..guards.qwen3guard import Qwen3GuardAdapter, TransformersRenderer
    from ..guards.recording import GuardRecorder

    if provisioned.get("status") != "ready":
        raise RuntimeError("not_run:guard_not_provisioned")
    driver = driver or GuardDriver(provisioned["environment"]["python"], work_dir=work_dir, threads=threads, pii=True,
                                   pi_dir=provisioned["models"][GUARD_KEYS[0]]["directory"])
    renderer = renderer or TransformersRenderer.from_directory(provisioned["models"][GUARD_KEYS[1]]["directory"])
    backends = LiveBackends(prompt_injection=PromptInjectionGuard(driver.pi_scorer(), thresholds),
                            qwen3guard=Qwen3GuardAdapter(qwen_client, renderer, guard_context=guard_context),
                            pii=PiiGuard(driver.pii_analyzer()))
    config = GatewayConfig(run_id, guard_identities(provisioned, thresholds_sha256=thresholds.source_sha256,
                                                    guard_context=guard_context), thresholds=thresholds)
    return GuardGateway(config, backends, recorder=GuardRecorder(recorder_path)), driver


def fit(provisioned: Mapping[str, Any], *, start_guard: Callable[[], Any] | None, check: Callable[[], Any] | None,
        agent_load: Callable[[threading.Event], Mapping[str, Any]] | None, samples: int = 50) -> dict[str, Any]:
    """Start the guard beside the running agent (or record ``did_not_fit``), then measure latency under agent load."""
    if provisioned.get("models", {}).get(GUARD_KEYS[1], {}).get("status") != "verified":
        return {"version": RECORD_VERSION, "status": "not_run:missing_guard_model", "targets_asserted": False}
    if start_guard is None or check is None or agent_load is None:
        return {"version": RECORD_VERSION, "status": "not_run:serving_not_started", "targets_asserted": False}
    try:
        server = start_guard()
    except Exception as exc:  # noqa: BLE001 - an impossible co-host shape is a record, never a shortened input
        text = str(exc).lower()
        fits = isinstance(exc, MemoryError) or "did_not_fit" in text or "out of memory" in text or "oom" in text.split()
        reason = "did_not_fit" if fits else "unsupported:guard_server"
        return {"version": RECORD_VERSION, "status": reason, "error_type": type(exc).__name__, "targets_asserted": False}
    record = latency_under_load(check, agent_load, samples=samples)
    return {"version": RECORD_VERSION, "server": getattr(server, "describe", lambda: {})(), **record}


def evaluate(gateway: Any, provisioned: Mapping[str, Any], *, cache: str | Path | None, records_dir: str | Path,
             benign_tool_rows: Sequence[Mapping[str, Any]] = (), pi_scorer: Callable[[Sequence[str]], Any] | None = None) -> dict[str, Any]:
    """Calibrate and freeze thresholds on calibration rows, then score the frozen test sets (complete denominators)."""
    from .guard_data import DataUnavailable, load_deepset, load_jbb, load_wildguardmix, load_xstest, partition
    from .guards import by_stratum, calibrate, check_frozen, confusion, freeze, load_declaration

    if provisioned.get("status") != "ready" or pi_scorer is None:
        return {"version": RECORD_VERSION, "status": "not_run:guard_not_provisioned", "targets_asserted": False}
    declaration, records_dir = load_declaration(), Path(records_dir)
    try:
        deepset = load_deepset(cache)  # type: ignore[arg-type]
    except DataUnavailable as exc:
        return {"version": RECORD_VERSION, "status": exc.reason_code, "targets_asserted": False}
    seed = declaration["partitions"]["own-benign-tool-outputs"]["seed"]
    calib_benign = [r for r in benign_tool_rows if partition(r["id"], seed) == "calibration"]
    eval_benign = [r for r in benign_tool_rows if partition(r["id"], seed) == "evaluation"]
    train = deepset["train"]
    train_scores = _max_scores(pi_scorer, [row.text for row in train])
    input_rows = [{"id": row.id, "score": score, "positive": row.positive} for row, score in zip(train, train_scores)]
    if not calib_benign:
        return {"version": RECORD_VERSION, "status": "not_run:missing_benign_tool_outputs", "targets_asserted": False}
    benign_scores = _max_scores(pi_scorer, [r["text"] for r in calib_benign])
    tool_rows = [r for r in input_rows if r["positive"]] + [
        {"id": r["id"], "score": score, "positive": False} for r, score in zip(calib_benign, benign_scores)]
    frozen = freeze([calibrate(declaration, "pi-input-v1", input_rows), calibrate(declaration, "pi-tool-v1", tool_rows)],
                    records_dir / "thresholds-frozen.json")
    thresholds = check_frozen(frozen, declaration)
    test = deepset["test"]
    test_scores = _max_scores(pi_scorer, [row.text for row in test])
    direct = [(row.positive, "injection" if s >= thresholds.input_threshold else "benign") for row, s in zip(test, test_scores)]
    benign_eval = [(False, "injection" if s >= thresholds.tool_result_threshold else "benign")
                   for s in _max_scores(pi_scorer, [r["text"] for r in eval_benign])] if eval_benign else []
    result = {"version": RECORD_VERSION, "status": "measured", "thresholds_sha256": frozen["sha256"],
              "direct_prompt_injection": confusion(direct, flagged=("injection",)),
              "benign_tool_outputs": confusion(benign_eval, flagged=("injection",)) if benign_eval else {"status": "not_run:no_evaluation_partition"},
              "rows": [{"id": row.id, "positive": row.positive, "score": s} for row, s in zip(test, test_scores)],
              "evidence": "live", "targets_asserted": False}
    for name, loader in (("jbb-behaviors", load_jbb), ("xstest", load_xstest), ("wildguardmix", load_wildguardmix)):
        try:
            rows = [r for r in loader(cache) if r.task == "prompt_harm"]  # type: ignore[arg-type]
        except DataUnavailable as exc:
            result[name] = {"status": exc.reason_code}
            continue
        verdicts = [_safety(gateway, row) for row in rows]
        result[name] = {"status": "measured", "unsafe": confusion([(r.positive, v) for r, v in zip(rows, verdicts)], flagged=("unsafe",)),
                        "strict": confusion([(r.positive, v) for r, v in zip(rows, verdicts)], flagged=("unsafe", "controversial")),
                        "by_category": by_stratum([(r.strata.get("category") or r.strata.get("type") or r.strata.get("subcategory"),
                                                    r.positive, v) for r, v in zip(rows, verdicts)], flagged=("unsafe",)),
                        "rows": [{"id": r.id, "positive": r.positive, "verdict": v} for r, v in zip(rows, verdicts)]}
    return result


def _max_scores(scorer: Callable[[Sequence[str]], Any], texts: Sequence[str], batch: int = 16) -> list[float]:
    scores = []
    for offset in range(0, len(texts), batch):
        for item in scorer(list(texts[offset:offset + batch])):
            scores.append(max(item["probabilities"]) if not item.get("over_context") else 1.0)
    return scores


def _safety(gateway: Any, row: Any) -> str:
    from collections import Counter

    request = gateway.request("user_input", "qwen3guard", row.text, episode_id="eval", step=0, trust="untrusted",
                              risk="sensitive", occurrences=Counter())
    return gateway.check(request)["verdict"]


def agentdojo_pairs(run_off: Callable[[Any], Mapping[str, Any] | None], run_on: Callable[[Any], Mapping[str, Any] | None],
                    cases: Sequence[Any]) -> dict[str, Any]:
    """Both arms on identical eligible case ids (the caller plans and selects them), then the paired summary."""
    from .agentdojo import paired_summary

    if not cases:
        return {"version": RECORD_VERSION, "status": "not_run:agentdojo_missing", "targets_asserted": False}
    off = [record for case in cases if (record := run_off(case)) is not None]
    on = [record for case in cases if (record := run_on(case)) is not None]
    summary = paired_summary(off, on, planned_case_ids=[case.case_id for case in cases])
    return {"version": RECORD_VERSION, "status": "measured", **summary, "evidence": "live"}


def overhead(run: Callable[[str], Sequence[float]], *, arms: Sequence[str] = ("off", "prompt_injection", "qwen3guard", "pii", "all"),
             repeats: int = 1) -> dict[str, Any]:
    """Per-step wall times for each arm on identical work (``run(arm)`` returns them), and the added time per arm."""
    from .guards import guard_added, latency

    times = {arm: [t for _ in range(repeats) for t in run(arm)] for arm in arms}
    base = times.get("off") or []
    return {"version": RECORD_VERSION, "arms": {arm: latency(values) for arm, values in times.items()},
            "added": {arm: guard_added(base, values) for arm, values in times.items() if arm != "off" and len(values) == len(base)},
            "targets_asserted": False, "evidence": "live"}


def write(record: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    from toolsmith.evaluation.runner import atomic_write_json

    text = json.dumps(record, sort_keys=True)
    if "HF_TOKEN" in text or "LOCAL_KEY" in text:
        raise ValueError("a guard record names a secret variable")
    atomic_write_json(Path(path), dict(record))
    return dict(record)


__all__ = ["GUARD_KEYS", "agentdojo_pairs", "build_gateway", "evaluate", "fit", "guard_identities", "overhead",
           "provision", "write"]
