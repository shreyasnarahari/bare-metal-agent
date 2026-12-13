"""M0: the baseline declaration and its resolver against actual inputs. No baseline is ever invented.

``declare_baseline`` pre-registers what each comparison baseline *is* before any outcome is examined:

- ``reference``: the existing primary Qwen3-8B Q4_K_M llama.cpp profile (identity from the lock), the SLO population's
  suite/modes/conditions/seeds, cold cache, guards off, and the frozen runtime record of the scored phase. Its identity
  resolves on CPU; its run is ``not_run:live_gpu_pending`` until a live phase has a frozen run manifest.
- ``day8_whetstone``: the Day 8 Whetstone configuration: the 4B FP8 base plus an actual retained adapter whose
  ``ArtifactManifest`` verifies (``whetstone.artifacts.verify_artifact``), its model/tokenizer/template, engine and
  build, the same task/seed/mode set, cache and guard state, and runtime. Without the artifact it is
  ``not_run:missing_whetstone_artifact``; it is never silently replaced by a base model.

``resolve_baseline`` checks each required field against actual evidence and returns ``resolved`` or the exact
missing/unverified field with a stable status (``not_run``, ``unsupported``, ``insufficient_evidence``). A
declaration or resolution never holds a measured number: any typed-in result value (``ttft``, ``goodput`` and the
like) is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..locks import TelltaleLock
from ..profiles import PRIMARY, profile_identity
from ..slo import SLOConfig
from ..types import TelltaleError

BASELINE_VERSION = 1
REQUIRED_FIELDS = ("configuration", "artifact", "model", "tokenizer_template", "engine", "tasks", "seeds", "modes",
                   "cache_state", "guard_state", "runtime")
NUMERIC_RESULT_KEYS = frozenset({"ttft", "ttft_ms", "tpot", "tpot_ms", "goodput", "latency", "pass1", "pass_1",
                                 "accuracy", "score", "wall_s", "throughput", "p95"})


def _refuse_typed_results(value: Any, path: str = "") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in NUMERIC_RESULT_KEYS:
                raise TelltaleError("a baseline is resolved from actual evidence; typed-in results are refused",
                                    field=f"{path}/{key}", reason_code="unsupported:identity_mismatch")
            _refuse_typed_results(item, f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _refuse_typed_results(item, f"{path}/{index}")


def declare_baseline(slo: SLOConfig, lock: TelltaleLock) -> dict[str, Any]:
    """The pre-registered M0 declaration (module docstring)."""
    population = slo.document["population"]
    shared = {"tasks": {"suite": population["suite"], "selection": population["tasks"]},
              "seeds": list(slo.document["seeds"]), "modes": list(population["modes"]),
              "conditions": list(population["conditions"]), "cache_state": "cold_per_phase",
              "guard_state": "guards_off", "runtime": "the frozen runtime record of the scored phase"}
    return {
        "version": BASELINE_VERSION, "slo_sha256": slo.sha256, "lock_sha256": lock.file_sha256,
        "baselines": {
            "reference": {**shared, "configuration": "existing primary llama.cpp reference",
                          "model": profile_identity(PRIMARY, lock), "artifact": "not_applicable_base_gguf",
                          "tokenizer_template": "the pinned canonical Qwen3 template with tokenizer/server parity",
                          "engine": {"engine": "llama.cpp", "build": "b5401"}},
            "day8_whetstone": {**shared, "configuration": "Day 8 Whetstone: 4B FP8 base plus the retained adapter",
                               "model": profile_identity("qwen3-4b-fp8-whetstone-lora", lock),
                               "artifact": "a retained ArtifactManifest that verifies (size and SHA-256 of every file)",
                               "tokenizer_template": "the artifact's manifest template identity",
                               "engine": {"engine": "vllm", "build": "vllm==0.34.0"}},
        },
    }


def _artifact(root: str | Path | None) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """``(manifest, problem)`` for an artifact directory."""
    if root is None:
        return None, {"status": "not_run", "reason_code": "not_run:missing_whetstone_artifact", "field": "artifact"}
    root = Path(root)
    if not (root / "manifest.json").is_file():
        return None, {"status": "not_run", "reason_code": "not_run:missing_whetstone_artifact", "field": "artifact"}
    from whetstone.artifacts import ArtifactError, verify_artifact

    try:
        return verify_artifact(root), None
    except ArtifactError as exc:
        return None, {"status": "unsupported", "reason_code": "unsupported:identity_mismatch",
                      "field": f"artifact/{exc.code}", "detail": exc.detail}


def resolve_baseline(declaration: Mapping[str, Any], *, artifact_root: str | Path | None = None,
                     frozen_run: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Resolve each declared baseline against actual inputs (module docstring)."""
    _refuse_typed_results(declaration, "declaration")
    if frozen_run is not None:
        _refuse_typed_results(frozen_run, "frozen_run")
    resolved: dict[str, Any] = {}
    for name, item in declaration["baselines"].items():
        missing = [field for field in REQUIRED_FIELDS if field not in item]
        if missing:
            resolved[name] = {"status": "insufficient_evidence", "reason_code": "insufficient_evidence:missing_field",
                              "field": missing[0]}
            continue
        if name == "day8_whetstone":
            manifest, problem = _artifact(artifact_root)
            if problem is not None:
                resolved[name] = problem
                continue
            assert manifest is not None
            resolved[name] = {"status": "resolved" if frozen_run else "not_run",
                              "reason_code": None if frozen_run else "not_run:live_gpu_pending",
                              "field": None if frozen_run else "runtime", "artifact_id": manifest.get("artifact_id"),
                              "artifact_sha256": manifest.get("sha256")}
            continue
        if frozen_run is None:
            resolved[name] = {"status": "not_run", "reason_code": "not_run:live_gpu_pending", "field": "runtime",
                              "model": item["model"]["profile"]}
            continue
        resolved[name] = {"status": "resolved", "reason_code": None, "field": None, "model": item["model"]["profile"],
                          "frozen_run": dict(frozen_run)}
    return {"version": BASELINE_VERSION, "baselines": resolved,
            "evidence": "declaration_and_identity_only_no_results"}


def baseline_status(resolution: Mapping[str, Any]) -> dict[str, Any]:
    """A compact manifest block: each baseline's status and reason code."""
    return {name: {"status": item["status"], "reason_code": item.get("reason_code")}
            for name, item in sorted(resolution["baselines"].items())}


__all__ = ["BASELINE_VERSION", "REQUIRED_FIELDS", "baseline_status", "declare_baseline", "resolve_baseline"]
