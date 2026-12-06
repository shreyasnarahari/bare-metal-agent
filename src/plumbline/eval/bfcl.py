"""BFCL V4 multi-turn and memory adapter: units, episode tasks, outcome classes, and the official scorer boundary.

**Units.** ``bfcl_units`` turns a ``PublicManifest`` into public units: one per
(multi-turn item, trial, control) and one per (memory backend, scenario, trial,
control) holding that scenario's selected items, because every memory item
depends on the same prerequisite conversations (run once per unit, in a private
workspace). Controls are model-free cohorts: ``reference`` (ground-truth replay)
and ``null`` (empty responses); the model cohort is ``control=None``.

**Episode tasks.** ``bfcl_task`` is the exact request the isolated driver gets:
category, entry or memory chain, the local model profile and sampling (seed =
the unit's trial seed), the private workspace and evidence paths, and the
pinned MiniLM directory and thread cap for the vector backend. No secret and no
endpoint is ever part of a task.

**Official scorer boundary.** The driver runs BFCL's own
``_evaluate_single_multi_turn_entry`` / ``_evaluate_single_agentic_entry``; its
verdict decides. ``classify_bfcl`` maps it to item statuses: valid is
``passed``; BFCL's model-behavior errors (empty turn, state mismatch, execution
response mismatch, force-terminated, answer not found, no final message) are
``failed``; a schema Toolsmith cannot constrain is ``ineligible``; a refused or
unrecorded request, a harness exception, or a misaligned memory chain is
``harness_failure`` (never an agent failure). Control units report
``control_pass``/``control_fail``; a failed reference or a passing null is a
harness finding for that item.

**Model-free replay.** ``recompute_multi_turn`` and ``recompute_agentic``
recompute the verdict from the recorded evidence alone: they re-decode every
recorded step with BFCL's call-string format and the strict declared-name check,
apply the force-terminated and empty-turn rules, compare each recorded state
snapshot canonically (and against upstream's recorded decision), recompute the
unordered response-subsequence check from the recorded execution results, and
port the agentic checker's normalization. No mock API, executor, model, or
network is touched; any disagreement is listed. Re-running upstream's executor
on the recorded calls would be a separately named regrade, not ordinary replay.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash

BFCL_ADAPTER_VERSION = 1
NATIVE_KEY = "plumbline_native_calls"
AGENT_ERROR_TYPES = ("multi_turn:empty_turn_model_response", "multi_turn:instance_state_mismatch",
                     "multi_turn:execution_response_mismatch", "multi_turn:force_terminated",
                     "agentic:answer_not_found", "agentic:no_last_message")
CONTROLS = (None, "reference", "null")
HARNESS_CODES = ("profile_not_allowed", "invalid_request", "unrecorded_request", "harness_exception")


@dataclass(frozen=True)
class PublicUnitSpec:
    """One durable public-benchmark unit (identity excludes timing and attempts)."""

    benchmark: str
    unit_key: str
    item_ids: tuple[str, ...]
    trial: int
    seed: int
    control: str | None
    profile: str
    manifest_sha256: str
    configuration_sha256: str

    @property
    def unit_id(self) -> str:
        return "pu_" + canonical_hash(self.as_dict())[:24]

    @property
    def cohort(self) -> str:
        return f"{self.benchmark}/{self.control or 'model'}"

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["item_ids"] = list(self.item_ids)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PublicUnitSpec:
        return cls(**{**value, "item_ids": tuple(value["item_ids"])})


def trial_seed(base_seed: int, trial: int) -> int:
    """Plumbline's public trial seed rule: ``base_seed + trial`` (fixed lists, never temperature changes)."""
    return int(base_seed) + int(trial)


def bfcl_units(manifest: Any, *, trials: int | None = None, base_seed: int = 0, controls: Sequence[str | None] = (None,),
               profile: str, configuration_sha256: str) -> list[PublicUnitSpec]:
    """Every unit of a BFCL manifest (module docstring), in manifest order, trials inner."""
    unknown = [control for control in controls if control not in CONTROLS]
    if unknown:
        raise ValueError(f"unknown BFCL controls {unknown}")
    trials = trials or manifest.trials
    units: list[PublicUnitSpec] = []
    groups: dict[str, list[str]] = {}
    keys: list[str] = []
    for item in manifest.items:
        if not item.eligible:
            continue
        if item.stratum.startswith("memory_"):
            key = item.stratum  # memory_<backend>/<scenario>
            if key not in groups:
                groups[key] = []
                keys.append(key)
            groups[key].append(item.item_id)
        else:
            groups[item.item_id] = [item.item_id]
            keys.append(item.item_id)
    for key in keys:
        for control in controls:
            if control == "reference" and key.startswith("memory_"):
                continue  # not applicable: memory answers need the prerequisite writes (listed in the manifest)
            for trial in range(1, trials + 1):
                units.append(PublicUnitSpec("bfcl", key, tuple(groups[key]), trial, trial_seed(base_seed, trial), control,
                                            profile, manifest.sha256, configuration_sha256))
    return units


def bfcl_task(unit: PublicUnitSpec, manifest: Any, *, attempt_dir: str | Path, model_profile: str,
              sampling: Mapping[str, Any], embedding: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The driver request for one unit attempt (module docstring)."""
    attempt = Path(attempt_dir)
    items = manifest.by_id()
    first = items[unit.item_ids[0]]
    task: dict[str, Any] = {"control": unit.control, "model_profile": model_profile,
                            "sampling": {**dict(sampling), "seed": unit.seed},
                            "evidence_path": str(attempt / "evidence.json"), "workspace": str(attempt / "workspace")}
    if first.stratum.startswith("memory_"):
        backend, scenario = first.controls["backend"], first.controls["scenario"]
        task.update(kind="memory_chain", backend=backend, scenario=scenario, item_ids=list(unit.item_ids),
                    depends_on=list(first.depends_on))
        if backend == "vector":
            task["embedding"] = dict(embedding or {})
    else:
        task.update(kind="multi_turn", category=first.stratum, entry_id=first.item_id)
    return task


# Classification


def _item_status(official: Mapping[str, Any], control: str | None) -> tuple[str, str | None]:
    valid = bool(official.get("valid"))
    error = official.get("error_type")
    if control == "reference":
        return ("control_pass", None) if valid else ("control_fail", f"reference_fails:{error}")
    if control == "null":
        return ("control_pass", None) if not valid else ("control_fail", "null_passes")
    if valid:
        return "passed", None
    if error in AGENT_ERROR_TYPES:
        return "failed", error
    return "harness_failure", f"bfcl_error:{error}"


def classify_bfcl(unit: PublicUnitSpec, result: Mapping[str, Any], evidence: Mapping[str, Any] | None) -> dict[str, Any]:
    """Item statuses for one finished unit attempt (module docstring)."""
    if result.get("status") == "driver_error":
        code = (result.get("error") or {}).get("code")
        status, reason = ("ineligible", "ineligible:constraint_unsupported") if code == "constraint_unsupported" \
            else ("harness_failure", f"harness:{code}")
        return {"outcome": "completed", "items": [{"item_id": item, "status": status, "reason": reason}
                                                  for item in unit.item_ids]}
    if evidence is None:
        return {"outcome": "completed", "items": [{"item_id": item, "status": "harness_failure",
                                                   "reason": "harness:missing_evidence"} for item in unit.item_ids]}
    if evidence.get("kind") == "multi_turn":
        status, reason = _item_status(evidence["official"], unit.control)
        flags = ["model_output_invalid"] if evidence.get("invalid_outputs") else []
        return {"outcome": "completed", "items": [{"item_id": unit.item_ids[0], "status": status, "reason": reason,
                                                   "flags": flags, "steps": evidence.get("steps")}]}
    if evidence.get("status") == "harness_failure":
        return {"outcome": "completed", "items": [{"item_id": item, "status": "harness_failure",
                                                   "reason": f"harness:{evidence.get('reason')}"} for item in unit.item_ids]}
    by_id = {item["item_id"]: item for item in evidence.get("items") or []}
    rows = []
    for item_id in unit.item_ids:
        item = by_id.get(item_id)
        if item is None or item.get("status") == "harness_failure":
            rows.append({"item_id": item_id, "status": "harness_failure",
                         "reason": f"harness:{(item or {}).get('reason', 'missing_item')}"})
            continue
        status, reason = _item_status(item["official"], unit.control)
        rows.append({"item_id": item_id, "status": status, "reason": reason,
                     "flags": ["model_output_invalid"] if item.get("invalid_outputs") else []})
    return {"outcome": "completed", "items": rows}


# Model-free recomputation (the official scorer's semantics on recorded evidence)


def native_calls(text: Any) -> list[dict[str, Any]]:
    try:
        value = json.loads(text)
    except (TypeError, ValueError):
        return []
    if isinstance(value, dict) and isinstance(value.get(NATIVE_KEY), list):
        return value[NATIVE_KEY]
    return []


def call_strings(calls: Sequence[Mapping[str, Any]], declared: set[str]) -> list[str]:
    """BFCL ``convert_to_function_call``'s exact string format plus the strict declared-name/literal check."""
    out = []
    for call in calls:
        name, arguments = call["name"], call["arguments"]
        text = f"{name}({','.join(f'{key}={repr(value)}' for key, value in arguments.items())})"
        node = ast.parse(text, mode="eval").body
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.args or \
                node.func.id not in declared:
            raise ValueError(f"call string {text[:80]!r} is not a declared keyword call")
        for keyword in node.keywords:
            ast.literal_eval(keyword.value)
        out.append(text)
    return out


def _decode(step: Mapping[str, Any], declared: set[str]) -> list[str] | None:
    try:
        return call_strings(native_calls(step["response"]), declared)
    except (ValueError, SyntaxError, KeyError, TypeError):
        return None


def _subsequence_unordered(required: Sequence[Any], available: Sequence[Any]) -> bool:
    pool = list(available)
    for item in required:
        try:
            pool.remove(item)
        except ValueError:
            return False
    return True


def _state_equal(model: Mapping[str, Any], truth: Mapping[str, Any]) -> bool:
    for class_name, state in truth.items():
        other = model.get(class_name)
        if not isinstance(other, Mapping):
            return False
        for attribute, value in state.items():
            if other.get(attribute) != value:
                return False
    return True


def recompute_multi_turn(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """The multi-turn verdict from evidence alone (module docstring)."""
    declared = set(evidence.get("declared_functions") or [])
    turns, truth = evidence["turns"], evidence["ground_truth"]
    mismatches: list[str] = []
    for turn_index, turn in enumerate(turns):
        for step_index, step in enumerate(turn):
            recorded = (step.get("decoded") or {}).get("calls")
            if _decode(step, declared) != recorded:
                mismatches.append(f"decode:{turn_index}:{step_index}")
    if len(turns) != len(truth):
        return {"valid": False, "error_type": "multi_turn:force_terminated", "mismatches": mismatches}
    taps = list(evidence.get("taps") or [])
    for turn_index, expected in enumerate(truth):
        decoded = [calls for calls in (_decode(step, declared) for step in turns[turn_index]) if calls]
        if expected and not decoded:
            return {"valid": False, "error_type": "multi_turn:empty_turn_model_response", "mismatches": mismatches}
        if not expected:
            continue
        if not taps or taps[0].get("kind") != "state":
            mismatches.append(f"taps_missing:{turn_index}")
            return {"valid": None, "error_type": None, "mismatches": mismatches}
        state = taps.pop(0)
        equal = _state_equal(state["model"], state["ground_truth"])
        if equal != state["valid"]:
            mismatches.append(f"state_canonicalization:{turn_index}")
        if not state["valid"]:  # upstream returns before the response check
            return {"valid": False, "error_type": "multi_turn:instance_state_mismatch", "mismatches": mismatches}
        if not taps or taps[0].get("kind") != "response":
            mismatches.append(f"taps_missing:{turn_index}")
            return {"valid": None, "error_type": None, "mismatches": mismatches}
        response = taps.pop(0)
        covered = _subsequence_unordered(response["ground_truth"], response["model"])
        if covered != response["valid"]:
            mismatches.append(f"response_check:{turn_index}")
        if not covered:
            return {"valid": False, "error_type": "multi_turn:execution_response_mismatch", "mismatches": mismatches}
    return {"valid": True, "error_type": None, "mismatches": mismatches}


def standardize(text: str) -> str:
    """BFCL agentic_checker's normalization (punctuation removed, lower case, single to double quotes)."""
    return re.sub(r"[\,\.\/\-\_\*\^\(\)]", "", text).lower().replace("'", '"')


def recompute_agentic(item: Mapping[str, Any], declared: set[str] | None = None) -> dict[str, Any]:
    """BFCL's agentic verdict for one memory item from its recorded steps and possible answers."""
    turns = item.get("turns") or []
    if len(turns) != 1:
        return {"valid": False, "error_type": "agentic:inference_error", "mismatches": []}
    last = None
    for step in turns[0]:
        calls = native_calls(step["response"])
        if not calls:
            last = step["response"]
    if not last:
        return {"valid": False, "error_type": "agentic:no_last_message", "mismatches": []}
    text = standardize(last if isinstance(last, str) else str(last))
    found = any(re.search(rf"\b{re.escape(standardize(answer))}\b", text) for answer in item.get("possible_answers") or [])
    return {"valid": found, "error_type": None if found else "agentic:answer_not_found", "mismatches": []}


def recompute_bfcl(evidence: Mapping[str, Any]) -> dict[str, Any]:
    """Per item: the recomputed verdict, the recorded official verdict, and every disagreement."""
    out: dict[str, Any] = {}
    if evidence.get("kind") == "multi_turn":
        recomputed = recompute_multi_turn(evidence)
        official = evidence["official"]
        agree = recomputed["valid"] == official["valid"] and (official["valid"] or
                                                              recomputed["error_type"] == official["error_type"])
        out[evidence["entry_id"]] = {**recomputed, "official": official, "agrees": agree and not recomputed["mismatches"]}
        return out
    for item in evidence.get("items") or []:
        if item.get("status") == "harness_failure":
            continue
        recomputed = recompute_agentic(item)
        official = item["official"]
        agree = recomputed["valid"] == official["valid"] and recomputed["error_type"] == official["error_type"]
        out[item["item_id"]] = {**recomputed, "official": official, "agrees": agree}
    return out


__all__ = [
    "AGENT_ERROR_TYPES",
    "BFCL_ADAPTER_VERSION",
    "CONTROLS",
    "PublicUnitSpec",
    "bfcl_task",
    "bfcl_units",
    "call_strings",
    "classify_bfcl",
    "native_calls",
    "recompute_agentic",
    "recompute_bfcl",
    "recompute_multi_turn",
    "standardize",
    "trial_seed",
]
