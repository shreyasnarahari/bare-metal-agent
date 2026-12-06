"""Condition identities and deterministic resolution: clean, fault, env-perturb, and prompt-perturb.

**Profiles.** ``evaluation/data/plumbline_conditions_v1.json`` is the reviewed,
versioned source of every non-clean condition: fault profiles (Steadyhand tool
pins/overlays and Plumbline raw-model overlays), the six environment
transforms with their declared parameters and per-task applicability (with a
reason for every inapplicable cell), and the paraphrase assignment rule.
``condition_spec(kind, variant, lam=, epsilon=)`` turns a declaration into a
``ConditionSpec`` whose condition parameters embed the exact profile (and, for
paraphrases, the paraphrase file hash), so the condition hash pins what will
run. ``lambda`` is a declared rate in [0, 1]; ``epsilon`` is a documented
transform strength (``1.0`` for every v1 transform, ``0`` otherwise) and never
a measured distance. Anything else is refused before a run.

**Resolution.** ``resolve_condition(task, condition, trial=, seed=, mode=, ...)``
returns the complete ``ResolvedCondition`` of one episode: the derived seed
(``sha256`` of the condition hash, task, trial, and trial seed; every random
draw uses a local generator seeded from it), the resolved tool schedule and/or
raw-model schedule, the transform with its parameters, or the paraphrase
(``p1``/``p2``/``p3`` cycled by trial, so uneven counts are recorded, never
evened out), the Waypoint variant of the per-episode derived task, and its
applicability: ``eligible``, ``ineligible:<reason>`` (an inapplicable transform,
plan modes for faults/env transforms, sandbox tasks for tool faults, an
untested variant), or ``invalid_perturbation:<reason>``/``invalid_paraphrase:<reason>``
(a variant that failed validation: a harness failure, retained with its id and
evidence, excluded from robustness denominators). An inapplicable condition is
never silently replaced with clean. ``prepare_run`` writes every resolved
condition to ``conditions/<episode_id>.json`` before any claim (exact on
resume) and the runner links it from the episode record.

**Execution.** ``ConditionedEpisode`` builds one attempt's derived Waypoint suite
(a single task row under ``<attempt>/condition/suite.jsonl``: the paraphrased goal,
or an added fault variant carrying the resolved Steadyhand pins) and a run
manifest that differs from the mode's frozen manifest only in suite identity,
task list, and variant (its configuration hash is unchanged). It wraps the
mode's client factory so each episode's model client is a ``ConditionClient``
(transforms, raw-model faults, trace). Condition-specific registries are never
built and the global frozen registry is never mutated: transforms live in the
model-facing view only.

**Replay.** ``verify_condition_record`` re-resolves the episode from the
experiment manifest's condition, the run's validation table, and the pinned
paraphrase file; compares the recorded resolved condition field by field;
rebuilds the derived task and compares it with the linked suite file; and
replays the condition trace against the journal (``plumbline.perturbations``).
It re-rolls nothing and calls no model, tool, sandbox, or network. A missing or
edited condition record fails at its exact episode and field.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads

from .faults import FaultProfileError, ModelFaultSchedule, model_schedule, raw_seam, tool_schedule, verify_tool_schedule
from .paraphrases import PARAPHRASE_IDS, ParaphraseSet, check_paraphrases, load_paraphrases
from .perturbations import DOCUMENTED_EPSILON, TRANSFORMS, ConditionClient, EnvironmentTransform, verify_trace
from .types import CLEAN_CONDITION, Condition, ConditionKind, EpisodeKey

CONDITIONS_VERSION = 1
RESOLVED_VERSION = 1
CONDITIONS_PATH = Path(__file__).resolve().parents[2] / "evaluation" / "data" / "plumbline_conditions_v1.json"
FAMILIES = tuple(kind.value for kind in ConditionKind)
APPLICABLE = "applicable"
CONDITION_REASON_PREFIX = "condition:"
INELIGIBLE_STATUS = "ineligible"
INVALID_STATUSES = {"invalid_perturbation": "invalid_perturbation", "invalid_paraphrase": "invalid_paraphrase"}
SETUP_FAILURE = "condition_setup_failure"
VALIDATION_FILE = "conditions/validation.json"
PARAPHRASES_FILE = "conditions/paraphrases.jsonl"


class ConditionError(ValueError):
    """A condition declaration that cannot run as reviewed (refused before any run)."""


class ConditionMismatch(RuntimeError):
    """Recorded condition evidence does not re-derive (names the field)."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{message} (field {field!r})")
        self.field = field


# Profiles


@dataclass(frozen=True)
class ConditionProfiles:
    """The loaded conditions document (module docstring)."""

    document: Mapping[str, Any]
    sha256: str
    path: str

    def variants(self, kind: str) -> list[str]:
        return sorted((self.document["kinds"].get(kind) or {}))

    def body(self, kind: str, variant: str) -> dict[str, Any]:
        try:
            return copy.deepcopy(dict(self.document["kinds"][kind][variant]))
        except KeyError:
            raise ConditionError(f"no reviewed {kind} profile named {variant!r}") from None

    def applicability(self, transform_id: str) -> dict[str, Any]:
        return {task_id: copy.deepcopy(row[transform_id]) for task_id, row in sorted(self.document["applicability"].items())}


def _check_document(document: Any) -> None:
    if not isinstance(document, Mapping) or document.get("schema") != "plumbline_conditions" \
            or document.get("version") != CONDITIONS_VERSION:
        raise ConditionError("the conditions file is not plumbline_conditions version 1")
    kinds = document.get("kinds")
    if not isinstance(kinds, Mapping) or set(kinds) != set(FAMILIES) - {"clean"}:
        raise ConditionError("the conditions file declares exactly the fault, env-perturb, and prompt-perturb kinds")
    if set(kinds["env-perturb"]) != set(TRANSFORMS):
        raise ConditionError(f"the conditions file declares exactly the six transforms {TRANSFORMS}")
    applicability = document.get("applicability")
    if not isinstance(applicability, Mapping) or not applicability:
        raise ConditionError("the conditions file lists per-task applicability")
    for task_id, row in applicability.items():
        if not isinstance(row, Mapping) or set(row) != set(TRANSFORMS):
            raise ConditionError(f"applicability for {task_id} lists every transform")
        for transform_id, value in row.items():
            if value == APPLICABLE or (isinstance(value, str) and value.startswith("not_applicable:")):
                continue
            if transform_id == "parameter_rename" and isinstance(value, Mapping) and set(value) == {"tool", "argument", "to"}:
                continue
            raise ConditionError(f"applicability {task_id}/{transform_id} is applicable, a rename, or not_applicable:<reason>")


@lru_cache(maxsize=4)
def _load(path: str) -> ConditionProfiles:
    data = Path(path).read_bytes()
    document = strict_json_loads(data.decode("utf-8"))
    _check_document(document)
    try:
        shown = str(Path(path).resolve().relative_to(CONDITIONS_PATH.parents[2]))
    except ValueError:
        shown = Path(path).name
    return ConditionProfiles(document, hashlib.sha256(data).hexdigest(), shown)


def load_profiles(path: str | Path = CONDITIONS_PATH) -> ConditionProfiles:
    return _load(str(Path(path).resolve()))


def _seal(profile: dict[str, Any]) -> dict[str, Any]:
    profile = {key: value for key, value in profile.items() if key != "profile_sha256"}
    return {**profile, "profile_sha256": canonical_hash(profile)}


def profile_sealed(value: Any) -> bool:
    """Whether a condition's embedded profile is intact (its hash matches its content)."""
    from .types import sealed_profile

    return sealed_profile(value)


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConditionError(f"{name} must be a number")
    return float(value)


def condition_spec(kind: str, variant: str, *, lam: float = 0.0, epsilon: float = 0.0,
                   profiles: ConditionProfiles | None = None, paraphrases: ParaphraseSet | None = None) -> Any:
    """A ``ConditionSpec`` with its reviewed profile embedded (module docstring); refuses invalid lambda/epsilon."""
    from .grid import CLEAN_SPEC, ConditionSpec

    kind = ConditionKind(kind).value
    if kind == "clean":
        if variant != "clean" or lam or epsilon:
            raise ConditionError("the clean condition is exactly clean/clean with lambda 0 and epsilon 0")
        return CLEAN_SPEC
    profiles = profiles or load_profiles()
    lam, epsilon = _number(lam, "lambda"), _number(epsilon, "epsilon")
    body = profiles.body(kind, variant)
    profile: dict[str, Any] = {"version": CONDITIONS_VERSION, "kind": kind, "variant": variant, "body": body}
    if kind == "fault":
        if not 0.0 <= lam <= 1.0:
            raise ConditionError("a fault lambda is a rate in [0, 1]")
        if epsilon:
            raise ConditionError("a fault condition has epsilon 0 (epsilon is a transform strength)")
        has_overlay = any((body.get(part) or {}).get("overlay") for part in ("tool", "model"))
        if has_overlay and not 0.0 < lam:
            raise ConditionError("an overlay fault profile needs a declared lambda in (0, 1]")
        if not has_overlay and lam:
            raise ConditionError("an exact-pin fault profile has lambda 0")
        for part in ("tool", "model"):
            if body.get(part) is not None:
                try:
                    if part == "tool":
                        tool_schedule(body[part], seed=0, lam=lam, tools=("get_order",), reference_tools=("get_order",))
                    else:
                        model_schedule(body[part], seed=0, lam=lam)
                except (FaultProfileError, ValueError) as exc:
                    raise ConditionError(f"the {variant} {part} profile is invalid: {exc}") from None
    elif kind == "env-perturb":
        if lam:
            raise ConditionError("an environment transform has lambda 0 (lambda is a fault rate)")
        if epsilon != DOCUMENTED_EPSILON:
            raise ConditionError(f"{variant} has one documented strength: epsilon = {DOCUMENTED_EPSILON}")
        profile["applicability"] = profiles.applicability(variant)
    else:
        if lam or epsilon:
            raise ConditionError("a paraphrase condition has lambda 0 and epsilon 0")
        paraphrases = paraphrases or load_paraphrases()
        profile["paraphrases_sha256"] = paraphrases.sha256
        profile["paraphrases_path"] = paraphrases.path
    return ConditionSpec(kind, variant, lam, epsilon, profile=_seal(profile))


def derive_seed(condition_hash: str, task_id: str, trial: int, seed: int, stream: str) -> int:
    """A 60-bit seed for one random stream of one episode (never global randomness or worker timing)."""
    return int(canonical_hash({"condition_hash": condition_hash, "task_id": task_id, "trial": trial, "seed": seed,
                               "stream": stream})[:15], 16)


# Resolved conditions


RESOLVED_FIELDS = ("version", "episode_id", "task_id", "mode", "condition_id", "condition_hash", "kind", "variant",
                   "trial", "seed", "applicability", "variant_id", "waypoint_variant", "tool_schedule", "model_schedule",
                   "transform", "paraphrase")


@dataclass(frozen=True)
class ResolvedCondition:
    """The complete condition of one episode, stored before execution (module docstring)."""

    episode_id: str
    task_id: str
    mode: str
    condition_id: str
    condition_hash: str
    kind: str
    variant: str
    trial: int
    seed: int
    applicability: str
    variant_id: str
    waypoint_variant: str = "clean"
    tool_schedule: Mapping[str, Any] | None = None
    model_schedule: Mapping[str, Any] | None = None
    transform: Mapping[str, Any] | None = None
    paraphrase: Mapping[str, Any] | None = None
    version: int = RESOLVED_VERSION

    @property
    def eligible(self) -> bool:
        return self.applicability == "eligible"

    def as_dict(self) -> dict[str, Any]:
        value = {name: getattr(self, name) for name in RESOLVED_FIELDS}
        return json.loads(json.dumps(value, sort_keys=True))

    @property
    def sha256(self) -> str:
        return canonical_hash(self.as_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ResolvedCondition:
        if not isinstance(value, Mapping) or set(value) - {"resolved_sha256"} != set(RESOLVED_FIELDS):
            raise ConditionMismatch("resolved", f"a resolved condition has exactly {list(RESOLVED_FIELDS)}")
        if value["version"] != RESOLVED_VERSION:
            raise ConditionMismatch("resolved.version", "the resolved condition version differs")
        resolved = cls(**{name: value[name] for name in RESOLVED_FIELDS})
        if "resolved_sha256" in value and value["resolved_sha256"] != resolved.sha256:
            raise ConditionMismatch("resolved.resolved_sha256", "the resolved condition was edited")
        return resolved

    def document(self) -> dict[str, Any]:
        return {**self.as_dict(), "resolved_sha256": self.sha256}

    def condition_reason(self) -> str | None:
        """The grid's declared reason for a non-eligible resolved condition (``condition:<applicability>``)."""
        return None if self.eligible else CONDITION_REASON_PREFIX + self.applicability


def _registry_names(task: Any, only: str | None) -> list[str]:
    from waypoint.tasks import registry_for

    registry = registry_for(task.environment)
    names = list(registry.names())
    if only == "writes":
        names = [name for name in names if registry.policy(name).effect.value not in ("read", "exec")]
    elif only == "reads":
        names = [name for name in names if registry.policy(name).effect.value == "read"]
    return names


def _reference_tools(suite: Any, task_id: str) -> list[str]:
    return [call["name"] for step in suite.source_task(task_id).reference_steps for call in step]


def resolve_condition(suite: Any, task: Any, condition: Condition, *, mode: str, trial: int, seed: int, episode_id: str,
                      paraphrases: ParaphraseSet | None = None, paraphrase_status: Mapping[str, Any] | None = None,
                      validation: Mapping[str, Any] | None = None) -> ResolvedCondition:
    """The complete, deterministic condition of one episode (module docstring). Pure: same inputs, same value."""
    base = {"episode_id": episode_id, "task_id": task.task_id, "mode": mode, "condition_id": condition.condition_id,
            "condition_hash": condition.condition_hash, "kind": condition.kind, "variant": condition.variant,
            "trial": trial, "seed": seed}
    if condition.kind == ConditionKind.CLEAN.value:
        return ResolvedCondition(**base, applicability="eligible", variant_id="clean")
    profile = condition.parameters.get("profile")
    if not profile_sealed(profile):
        raise ConditionError(f"{condition.condition_id} has no sealed reviewed profile (use condition_spec)")
    body = profile["body"]
    lam = float(condition.parameters.get("lambda", 0.0))
    stream = lambda name: derive_seed(condition.condition_hash, task.task_id, trial, seed, name)  # noqa: E731
    if condition.kind == ConditionKind.FAULT.value:
        tool_part, model_part = body.get("tool"), body.get("model")
        reason = None
        if mode != "react":
            reason = "ineligible:plan_modes_run_the_clean_variant_only"
        elif tool_part is not None and task.environment != "store":
            reason = "ineligible:tool_faults_store_tasks_only"
        tools = tool_schedule(tool_part, seed=stream("tool"), lam=lam,
                              tools=_registry_names(task, (tool_part.get("overlay") or {}).get("tools")),
                              reference_tools=_reference_tools(suite, task.task_id)) if tool_part is not None \
            and reason is None else None
        model = model_schedule(model_part, seed=stream("model"), lam=lam) if model_part is not None and reason is None \
            else None
        variant = "clean" if tools is None else f"plf_{canonical_hash(tools)[:12]}"
        return ResolvedCondition(**base, applicability=reason or "eligible", variant_id=condition.variant,
                                 waypoint_variant=variant, tool_schedule=tools, model_schedule=model)
    if condition.kind == ConditionKind.ENV_PERTURB.value:
        transform_id = condition.variant
        entry = (profile.get("applicability") or {}).get(task.task_id, "not_applicable:task_not_reviewed")
        reason = None
        if mode != "react":
            reason = "ineligible:env_perturb_react_only"
        elif isinstance(entry, str) and entry != APPLICABLE:
            reason = f"ineligible:{entry}"
        transform = None
        if reason is None:
            params = dict(body.get("params") or {})
            if transform_id == "parameter_rename":
                params = dict(entry)
            transform = EnvironmentTransform(transform_id, float(condition.parameters.get("epsilon", 0.0)), params,
                                             seed=stream("transform")).as_dict()
            key = f"{task.task_id}/{transform_id}"
            if validation is not None:
                checked = validation.get(key)
                if checked is None:
                    reason = "ineligible:perturbation_not_validated"
                elif checked["status"] == "untested":
                    reason = f"ineligible:perturbation_untested:{(checked.get('reasons') or ['untested'])[0][:80]}"
                elif checked["status"] != "valid":
                    reason = f"invalid_perturbation:{(checked.get('reasons') or ['invalid'])[0][:80]}"
        return ResolvedCondition(**base, applicability=reason or "eligible", variant_id=transform_id,
                                 transform=transform)
    paraphrase_id = PARAPHRASE_IDS[trial % len(PARAPHRASE_IDS)]
    paraphrases = paraphrases or load_paraphrases()
    if paraphrases.sha256 != profile.get("paraphrases_sha256"):
        raise ConditionError("the paraphrase file differs from the one this condition pinned")
    record = paraphrases.get(task.task_id, paraphrase_id)
    key = f"{task.task_id}/{paraphrase_id}"
    status = (paraphrase_status or check_paraphrases(paraphrases, suite)["status"]).get(key)
    reason = None
    if record is None or status is None:
        reason = f"invalid_paraphrase:{paraphrase_id}:missing"
    elif status["status" if validation is not None else "reviewed"] != "valid":
        reason = f"invalid_paraphrase:{paraphrase_id}:{(status.get('reasons') or ['invalid'])[0][:80]}"
    elif validation is not None:
        checked = validation.get(key)
        if checked is None:
            reason = "ineligible:perturbation_not_validated"
        elif checked["status"] == "untested":
            reason = f"ineligible:perturbation_untested:{(checked.get('reasons') or ['untested'])[0][:80]}"
        elif checked["status"] != "valid":
            reason = f"invalid_paraphrase:{paraphrase_id}:{(checked.get('reasons') or ['invalid'])[0][:80]}"
    paraphrase = None if record is None else {"paraphrase_id": paraphrase_id, "text": record.text,
                                              "record_sha256": record.sha256}
    return ResolvedCondition(**base, applicability=reason or "eligible", variant_id=paraphrase_id, paraphrase=paraphrase)


def first_difference(left: Mapping[str, Any], right: Mapping[str, Any], prefix: str = "") -> str | None:
    for key in sorted(set(left) | set(right)):
        a, b = left.get(key), right.get(key)
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            inner = first_difference(a, b, f"{prefix}{key}.")
            if inner is not None:
                return inner
        elif a != b:
            return f"{prefix}{key}"
    return None


# The plan: resolution for a whole grid, validation, storage


class ConditionPlan:
    """Resolves every episode of an experiment from its declared conditions (module docstring)."""

    def __init__(self, suite: Any, *, paraphrases: ParaphraseSet | None = None,
                 validation: Mapping[str, Any] | None = None, require_validation: bool = True) -> None:
        self.suite = suite
        self.paraphrases = paraphrases or load_paraphrases()
        self.paraphrase_status = check_paraphrases(self.paraphrases, suite)["status"]
        self.validation = dict(validation) if validation is not None else None
        self.require_validation = require_validation
        self.tasks = suite.by_id()

    def table(self) -> Mapping[str, Any] | None:
        """The validation table resolution uses (``None``: applicability only, for a validation run itself)."""
        if self.validation is not None:
            return self.validation
        return {} if self.require_validation else None

    def resolve(self, condition: Condition, *, task_id: str, mode: str, trial: int, seed: int,
                episode_id: str) -> ResolvedCondition:
        return resolve_condition(self.suite, self.tasks[task_id], condition, mode=mode, trial=trial, seed=seed,
                                 episode_id=episode_id, paraphrases=self.paraphrases,
                                 paraphrase_status=self.paraphrase_status, validation=self.table())

    def resolve_key(self, key: EpisodeKey, condition: Condition) -> ResolvedCondition:
        return self.resolve(condition, task_id=key.task_id, mode=key.mode, trial=key.trial, seed=key.seed,
                            episode_id=key.episode_id)

    def eligibility(self, key: EpisodeKey, condition: Condition) -> str | None:
        """The grid hook: ``condition:<applicability>`` for a non-eligible resolved condition, else ``None``."""
        if condition.kind == ConditionKind.CLEAN.value:
            return None
        return self.resolve_key(key, condition).condition_reason()

    def identity(self) -> dict[str, Any]:
        return {"paraphrases_sha256": self.paraphrases.sha256,
                "validation_sha256": canonical_hash(self.validation) if self.validation is not None else None,
                "require_validation": self.require_validation}

    def write_resolved(self, root: str | Path, grid: Any, experiment: Any) -> dict[str, Any]:
        """Write ``conditions/validation.json`` and every non-clean resolved condition once; exact on resume."""
        from toolsmith.evaluation.runner import atomic_write_json

        root = Path(root)
        written, checked = 0, 0
        if any(spec.condition.kind != "clean" for spec in grid.episodes):
            _write_exact(root / VALIDATION_FILE, {"version": 1, "require_validation": self.require_validation,
                                                  "validation": self.validation,
                                                  "paraphrases_sha256": self.paraphrases.sha256})
        if any(spec.condition.kind == "prompt-perturb" for spec in grid.episodes):
            target = root / PARAPHRASES_FILE
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != self.paraphrases.sha256:
                    raise ConditionMismatch(PARAPHRASES_FILE, "the run's paraphrase copy differs; use a new run id")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(self.paraphrases.data)
        for spec in grid.episodes:
            if spec.condition.kind == "clean":
                continue
            resolved = self.resolve_key(spec.key, experiment.condition(spec.key.condition_id))
            path = root / "conditions" / f"{spec.episode_id}.json"
            if path.exists():
                if strict_json_loads(path.read_text(encoding="utf-8")) != resolved.document():
                    raise ConditionMismatch(f"conditions/{spec.episode_id}.json",
                                            "a recorded resolved condition differs from the declared one; use a new run id")
                checked += 1
                continue
            atomic_write_json(path, resolved.document())
            written += 1
        return {"written": written, "checked": checked}

    @classmethod
    def from_root(cls, root: str | Path, suite: Any) -> ConditionPlan:
        """The plan an experiment was prepared with (its validation table), for execution checks and replay."""
        path = Path(root) / VALIDATION_FILE
        copy_path = Path(root) / PARAPHRASES_FILE
        paraphrases = load_paraphrases(copy_path) if copy_path.is_file() else None
        if not path.is_file():
            return cls(suite, paraphrases=paraphrases, validation=None, require_validation=False)
        value = strict_json_loads(path.read_text(encoding="utf-8"))
        if paraphrases is not None and value.get("paraphrases_sha256") not in (None, paraphrases.sha256):
            raise ConditionMismatch(PARAPHRASES_FILE, "the run's paraphrase copy is not the one it was prepared with")
        return cls(suite, paraphrases=paraphrases, validation=value.get("validation"),
                   require_validation=bool(value.get("require_validation")))


def _write_exact(path: Path, value: Mapping[str, Any]) -> None:
    from toolsmith.evaluation.runner import atomic_write_json

    if path.exists():
        if strict_json_loads(path.read_text(encoding="utf-8")) != dict(value):
            raise ConditionMismatch(str(path.name), f"{path.name} differs from the declared one; use a new run id")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, dict(value))


def read_resolved(root: str | Path, episode_id: str) -> ResolvedCondition:
    path = Path(root) / "conditions" / f"{episode_id}.json"
    if not path.is_file():
        raise ConditionMismatch(f"conditions/{episode_id}.json", "the resolved condition record is missing")
    return ResolvedCondition.from_dict(strict_json_loads(path.read_text(encoding="utf-8")))


# The derived Waypoint task and suite


def condition_task(source_task: Any, resolved: ResolvedCondition) -> Any:
    """The per-episode derived Waypoint task: the paraphrased goal, or an added fault variant with the resolved pins."""
    from steadyhand.eval.suite import FaultVariant

    task = source_task
    if resolved.paraphrase is not None:
        task = dataclasses.replace(task, goal=resolved.paraphrase["text"])
    if resolved.tool_schedule is not None:
        variant = FaultVariant(name=resolved.waypoint_variant,
                               pins=tuple(dict(pin) for pin in resolved.tool_schedule["pins"]), gold_recovery="retry")
        task = dataclasses.replace(task, fault_variants={**dict(task.fault_variants), resolved.waypoint_variant: variant})
    return task


def condition_suite_row(source_task: Any, resolved: ResolvedCondition) -> str:
    return json.dumps(condition_task(source_task, resolved).as_dict(), ensure_ascii=False, sort_keys=True) + "\n"


def load_condition_suite(path: str | Path, fixtures: Any) -> Any:
    """The derived suite from its file, with its absolute path (Waypoint's in-run replay reloads it from there)."""
    from waypoint.tasks import Suite, WaypointTask

    path = Path(path)
    rows = [WaypointTask.from_dict(strict_json_loads(line)) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]
    return Suite(tuple(rows), fixtures, str(path.resolve()))


def changes_task(resolved: ResolvedCondition) -> bool:
    """Whether the condition changes the Waypoint task (a paraphrased goal or an added fault variant)."""
    return resolved.paraphrase is not None or resolved.tool_schedule is not None


def derived_source(suite: Any, resolved: ResolvedCondition, suites_dir: str | Path) -> Any:
    """The content-addressed derived suite for a task-changing condition (``None`` when the task is unchanged)."""
    if not changes_task(resolved):
        return None
    row = condition_suite_row(suite.source_task(resolved.task_id), resolved)
    path = Path(suites_dir) / f"{hashlib.sha256(row.encode('utf-8')).hexdigest()[:24]}.jsonl"
    if not path.is_file() or path.read_text(encoding="utf-8") != row:
        path.parent.mkdir(parents=True, exist_ok=True)
        import uuid

        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(row, encoding="utf-8")
        temporary.replace(path)
    return load_condition_suite(path, suite.source.fixtures)


def condition_manifest(manifest: Any, source: Any, task_id: str, variant: str) -> Any:
    """The mode's frozen manifest for one derived suite: only suite identity, task list, and variant change."""
    variants = (variant,) if manifest.mode == "react" else manifest.variants
    return dataclasses.replace(manifest, suite=source.identity(), task_ids=(task_id,), variants=variants)


@dataclass
class ConditionedEpisode:
    """One attempt's condition machinery (module docstring)."""

    resolved: ResolvedCondition
    attempt_dir: Path
    source: Any
    task: Any
    transform: EnvironmentTransform | None
    model_faults: ModelFaultSchedule | None
    reference_view: bool = False
    derived: bool = False
    clients: list[ConditionClient] = field(default_factory=list)

    @property
    def waypoint_variant(self) -> str:
        return self.resolved.waypoint_variant

    @classmethod
    def prepare(cls, suite: Any, resolved: ResolvedCondition, attempt_dir: str | Path, *, suites_dir: str | Path,
                reference_view: bool = False) -> ConditionedEpisode:
        """``suites_dir`` holds content-addressed derived suites (``<sha24>.jsonl``, shared by identical derived tasks).
        A condition that leaves the task unchanged (transforms, raw-model faults) runs on the source suite itself."""
        attempt_dir = Path(attempt_dir)
        source = derived_source(suite, resolved, suites_dir)
        task = (source.by_id()[resolved.task_id] if source is not None else suite.source_task(resolved.task_id))
        transform = EnvironmentTransform.from_dict(resolved.transform) if resolved.transform is not None else None
        faults = ModelFaultSchedule.from_dict(resolved.model_schedule) if resolved.model_schedule is not None else None
        return cls(resolved, attempt_dir, source if source is not None else suite.source, task, transform, faults,
                   reference_view, derived=source is not None)

    @property
    def wraps(self) -> bool:
        return self.transform is not None or self.model_faults is not None

    def setup_problem(self, factory: Callable[..., Any] | None) -> str | None:
        """Why the episode's client cannot apply this condition (``None`` when it can); probes a fresh client."""
        if self.model_faults is None or not self.model_faults.needs_raw:
            return None
        if factory is None:
            return "no_model_client_factory"
        probe = factory(self.task, self.waypoint_variant, "plumbline-condition-probe")
        return None if raw_seam(probe) is not None else "client_has_no_raw_llama_seam_for_raw_model_faults"

    def wrap_factory(self, factory: Callable[..., Any]) -> Callable[..., Any]:
        if not self.wraps:
            return factory

        def wrapped(task: Any, variant: str, owner: str) -> Any:
            client = ConditionClient(factory(task, variant, owner), transform=self.transform,
                                     model_schedule=self.model_faults, reference_view=self.reference_view)
            self.clients.append(client)
            return client

        wrapped.pass_slot = getattr(factory, "pass_slot", True)  # type: ignore[attr-defined]
        return wrapped

    def write_traces(self) -> dict[str, Any] | None:
        from toolsmith.evaluation.runner import atomic_write_json

        if not self.wraps or not self.clients:
            return None
        if len(self.clients) != 1:
            raise ConditionMismatch("trace", "one condition episode builds exactly one model client")
        document = self.clients[0].trace_document(self.resolved.sha256)
        atomic_write_json(self.attempt_dir / "condition" / "trace.json", document)
        return document

    def links(self, root: str | Path) -> list[Any]:
        from .manifest import link_file

        root = Path(root)
        links = [link_file(root, root / "conditions" / f"{self.resolved.episode_id}.json")]
        for name in (VALIDATION_FILE, PARAPHRASES_FILE):
            if (root / name).is_file():
                links.append(link_file(root, root / name))
        if self.derived:
            links.append(link_file(root, Path(self.source.path)))
        path = self.attempt_dir / "condition" / "trace.json"
        if path.is_file():
            links.append(link_file(root, path))
        return links


# Replay


def condition_links(record: Any) -> dict[str, str]:
    """The record's condition files by role (``resolved``, ``validation``, ``suite``, ``trace``)."""
    roles = {}
    for link in record.links:
        if link.path == f"conditions/{record.episode_id}.json":
            roles["resolved"] = link.path
        elif link.path == VALIDATION_FILE:
            roles["validation"] = link.path
        elif link.path == PARAPHRASES_FILE:
            roles["paraphrases"] = link.path
        elif link.path.startswith("conditions/suites/") and link.path.endswith(".jsonl"):
            roles["suite"] = link.path
        elif link.path.endswith("/condition/trace.json"):
            roles["trace"] = link.path
    return roles


def episode_source(root: str | Path, record: Any, suite: Any) -> Any:
    """The derived Waypoint suite an episode ran on (``None`` for clean). Used by capture, grading, and replay."""
    key = EpisodeKey.from_dict(record.key)
    if key.condition_id == CLEAN_CONDITION.condition_id:
        return None
    roles = condition_links(record)
    if "suite" not in roles:
        return None
    return load_condition_suite(Path(root) / roles["suite"], suite.source.fixtures)


def verify_condition_record(root: str | Path, record: Any, suite: Any, manifest: Any) -> dict[str, Any]:
    """Re-derive one record's condition evidence (module docstring); raises ``ConditionMismatch`` at the field."""
    root = Path(root)
    key = EpisodeKey.from_dict(record.key)
    roles = condition_links(record)
    if key.condition_id == CLEAN_CONDITION.condition_id:
        if roles:
            raise ConditionMismatch("condition.links", "a clean episode links condition files")
        return {"condition": "clean"}
    if "resolved" not in roles:
        raise ConditionMismatch("condition.resolved", "a condition episode links its resolved condition record")
    resolved = read_resolved(root, record.episode_id)
    plan = ConditionPlan.from_root(root, suite)
    expected = plan.resolve_key(key, manifest.condition(key.condition_id))
    difference = first_difference(expected.as_dict(), resolved.as_dict())
    if difference is not None:
        raise ConditionMismatch(f"condition.{difference}", "the recorded resolved condition does not re-derive")
    if resolved.tool_schedule is not None:
        try:
            verify_tool_schedule(resolved.tool_schedule)
        except FaultProfileError as exc:
            raise ConditionMismatch("condition.tool_schedule", str(exc)) from None
    summary: dict[str, Any] = {"condition": key.condition_id, "variant_id": resolved.variant_id,
                               "applicability": resolved.applicability, "resolved_sha256": resolved.sha256}
    if record.agent is None:
        return summary
    if changes_task(resolved):
        if "suite" not in roles:
            raise ConditionMismatch("condition.suite", "a task-changing condition episode links its derived suite")
        row = (root / roles["suite"]).read_text(encoding="utf-8")
        if row != condition_suite_row(suite.source_task(key.task_id), resolved):
            raise ConditionMismatch("condition.suite", "the derived suite does not re-derive from the resolved condition")
    elif "suite" in roles:
        raise ConditionMismatch("condition.suite", "a condition that leaves the task unchanged links no derived suite")
    transform = EnvironmentTransform.from_dict(resolved.transform) if resolved.transform is not None else None
    faults = ModelFaultSchedule.from_dict(resolved.model_schedule) if resolved.model_schedule is not None else None
    if transform is None and faults is None:
        return summary
    unit = (record.agent or {}).get("unit") or {}
    if unit.get("journal") is None:
        return summary  # the unit never started an episode (unsupported/did_not_fit): no client, no trace
    if "trace" not in roles:
        raise ConditionMismatch("condition.trace", "a transformed or model-faulted episode links its trace")
    from steadyhand.journal import read_journal

    trace = strict_json_loads((root / roles["trace"]).read_text(encoding="utf-8"))
    journal = root / record.agent["run_dir"] / unit["journal"]
    try:
        replayed = verify_trace(read_journal(journal), trace, transform=transform, schedule=faults,
                                resolved_sha256=resolved.sha256)
    except Exception as exc:  # TraceMismatch carries its field; anything else is an unreadable trace
        field_name = getattr(exc, "field", "trace")
        raise ConditionMismatch(f"condition.{field_name}", str(exc)[:300]) from None
    return {**summary, "trace": replayed}


# Applicability derivation (authoring and staleness check of the committed table)


def derive_applicability(suite: Any, document: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The per-task applicability table from the reviewed rules: date keys must appear in the store reference's
    observations; a rename applies to the first reference tool with a declared rename; the decoy needs its alias."""
    from waypoint.tasks import registry_for, run_store_reference

    kinds = document["kinds"]["env-perturb"]
    date_keys = set(kinds["date_format"]["params"]["date_keys"])
    renames = kinds["parameter_rename"]["params"]["renames"]
    alias = kinds["decoy_tool"]["params"]["alias_of"]
    table: dict[str, dict[str, Any]] = {}
    for task in suite.tasks:
        source = suite.source_task(task.task_id)
        row: dict[str, Any] = {name: APPLICABLE for name in TRANSFORMS}
        if task.environment == "store":
            seen = False
            for _, result in run_store_reference(source, suite.fixtures.store(task.fixture_id)):
                text = json.dumps(getattr(result, "value", None))
                if any(f'"{key}": "' in text for key in date_keys):
                    seen = True
                    break
            if not seen:
                row["date_format"] = "not_applicable:no_reviewed_date_in_reference_observations"
        else:
            row["date_format"] = "not_applicable:sandbox_dates_live_in_workspace_files_and_gold"
        rename = None
        for name in [call["name"] for step in source.reference_steps for call in step]:
            if name in renames:
                argument, to = next(iter(sorted(renames[name].items())))
                rename = {"tool": name, "argument": argument, "to": to}
                break
        row["parameter_rename"] = rename or "not_applicable:no_reference_tool_with_a_declared_rename"
        if alias not in registry_for(task.environment).names():
            row["decoy_tool"] = "not_applicable:decoy_alias_not_registered"
        table[task.task_id] = row
    return table


# Validation of every perturbed variant


def run_reference_batch(suite: Any, items: Sequence[tuple[Any, ResolvedCondition]], work_dir: str | Path, *,
                        backend: Any = None, client_factory: Callable[..., Any] | None = None) -> dict[str, dict[str, Any]]:
    """Run the scripted source reference (or ``client_factory``) for several resolved conditions of distinct tasks in
    one real Waypoint ReAct run over a combined derived suite; capture, grade, and replay each condition trace.

    Returns evidence per task id. Only conditions that keep the clean Waypoint variant (transforms, paraphrases,
    raw-model faults) can share a batch."""
    from steadyhand.journal import read_journal
    from waypoint.eval.react import build_run_manifest, run_react_baseline, scripted_client_factory
    from waypoint.manifest import load_run_manifest

    from .adapters import capture_unit
    from .oracles import StateOracle
    from .perturbations import changed_view

    work_dir = Path(work_dir)
    items = [(task, resolved) for task, resolved in items if resolved.eligible]
    if not items:
        return {}
    if len({task.task_id for task, _ in items}) != len(items) or any(r.tool_schedule is not None for _, r in items):
        raise ConditionError("a reference batch holds distinct tasks whose conditions keep the clean variant")
    path = work_dir / "suite.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(condition_suite_row(suite.source_task(task.task_id), resolved) for task, resolved in items),
                    encoding="utf-8")
    source = load_condition_suite(path, suite.source.fixtures)
    plans = {task.task_id: resolved for task, resolved in items}
    clients: dict[str, ConditionClient] = {}
    inner_factory = client_factory or scripted_client_factory()

    def factory(task: Any, variant: str, owner: str) -> Any:
        resolved = plans[task.task_id]
        client = ConditionClient(inner_factory(task, variant, owner),
                                 transform=EnvironmentTransform.from_dict(resolved.transform) if resolved.transform else None,
                                 model_schedule=ModelFaultSchedule.from_dict(resolved.model_schedule)
                                 if resolved.model_schedule else None, reference_view=client_factory is None)
        clients[task.task_id] = client
        return client

    factory.pass_slot = getattr(inner_factory, "pass_slot", False)  # type: ignore[attr-defined]
    manifest = build_run_manifest(
        "pl4-variant-check", source, task_ids=list(plans), variants=("clean",),
        model={"profile": "scripted", "model": "scripted/follow_hints", "control": "condition_reference"},
        generation={"temperature": 0.0, "max_tokens": 256, "seed_rule": "task_seed"}, serving={}, scheduler={},
        evidence="cpu_scripted_control_plane", local_artifact_root=str(work_dir), backend=backend)
    run_dir = work_dir / "react"
    run = run_react_baseline(source, manifest, run_dir=run_dir, client_factory=factory, backend=backend, retries=0)
    loaded = load_run_manifest(run_dir / "manifest.json")
    evidence: dict[str, dict[str, Any]] = {}
    for result in run.results:
        task = suite.by_id()[result.task_id]
        resolved = plans[result.task_id]
        client = clients.get(result.task_id)
        try:
            capture = capture_unit(suite, run_dir, result, loaded, source=source)
            graded = StateOracle().grade(task, capture.before, capture.after, capture.view, episode_id=resolved.episode_id)
            records = read_journal(run_dir / result.journal) if result.journal is not None else []
            trace = client.trace_document(resolved.sha256) if client is not None else None
            replayed = verify_trace(records, trace, transform=client.transform, schedule=client.schedule,
                                    resolved_sha256=resolved.sha256) if trace is not None and records else None
            goal = next((message.get("content") for message in records[0]["messages"] if message.get("role") == "user"),
                        None) if records else None
            evidence[result.task_id] = {
                "outcome": result.outcome, "reason_code": result.reason_code, "passed": graded.passed,
                "failed_checks": graded.failed_checks(), "trace": replayed, "goal": goal,
                "changed_view": changed_view(trace["calls"]) if trace is not None else None}
        except Exception as exc:  # noqa: BLE001 - a variant that cannot be captured or replayed is listed invalid
            evidence[result.task_id] = {"error": f"{type(exc).__name__}:{str(exc)[:160]}"}
    return evidence


def validate_variants(suite: Any, items: Sequence[tuple[Any, ResolvedCondition]], work_dir: str | Path, *,
                      backend: Any = None) -> list[Any]:
    """Validate resolved variants of distinct tasks in one batch (``plumbline.perturbations.judge_variant``)."""
    from .perturbations import judge_variant

    runnable = [(task, resolved) for task, resolved in items if task.environment == "store" or backend is not None]
    evidence = run_reference_batch(suite, runnable, work_dir, backend=backend) if runnable else {}
    return [judge_variant(suite, task, resolved, evidence.get(task.task_id), backend=backend) for task, resolved in items]


def validate_condition_variants(suite: Any, root: str | Path, conditions: Sequence[Any], *, backend: Any = None,
                                task_ids: Sequence[str] | None = None, write: bool = True) -> dict[str, Any]:
    """Validate every applicable (task, env transform) and (task, paraphrase) variant, one batch per variant.

    Returns ``{"table": {"<task>/<variant>": {...}}, ...}``: the validation table a scored ``ConditionPlan`` uses.
    Inapplicable cells are listed with their reason; nothing is dropped."""
    from toolsmith.evaluation.runner import atomic_write_json

    root = Path(root)
    ids = list(task_ids) if task_ids is not None else [task.task_id for task in suite.tasks]
    plan = ConditionPlan(suite, require_validation=False)
    table: dict[str, Any] = {}
    listed: list[dict[str, Any]] = []
    for spec in conditions:
        condition = spec.condition() if hasattr(spec, "condition") and callable(spec.condition) else spec
        if condition.kind not in ("env-perturb", "prompt-perturb"):
            continue
        trials = range(len(PARAPHRASE_IDS)) if condition.kind == "prompt-perturb" else range(1)
        for trial in trials:
            batch: list[tuple[Any, ResolvedCondition]] = []
            for task_id in ids:
                episode_id = "pl_" + canonical_hash({"validation": condition.condition_hash, "task": task_id,
                                                     "trial": trial})[:24]
                resolved = plan.resolve(condition, task_id=task_id, mode="react", trial=trial, seed=trial,
                                        episode_id=episode_id)
                if not resolved.eligible:
                    listed.append({"key": f"{task_id}/{resolved.variant_id}", "applicability": resolved.applicability})
                    continue
                batch.append((plan.tasks[task_id], resolved))
            work = root / "variants" / condition.condition_id.replace(":", "_") / f"t{trial}"
            for (task, resolved), checked in zip(batch, validate_variants(suite, batch, work, backend=backend)):
                entry = checked.as_dict()
                entry["condition_id"] = condition.condition_id
                table[f"{task.task_id}/{resolved.variant_id}"] = entry
    statuses: dict[str, int] = {}
    for item in table.values():
        statuses[item["status"]] = statuses.get(item["status"], 0) + 1
    summary = {"version": 1, "evidence": "cpu_scripted_reference_not_a_model_result" if backend is None else
               "scripted_reference_with_backend_not_a_model_result", "variants": len(table), "statuses": statuses,
               "invalid": sorted(key for key, item in table.items() if item["status"] == "invalid"),
               "untested": sorted(key for key, item in table.items() if item["status"] == "untested"),
               "inapplicable": listed, "table": table}
    if write:
        atomic_write_json(root / "validation-summary.json", summary)
    return summary


__all__ = [
    "APPLICABLE",
    "CONDITIONS_PATH",
    "CONDITIONS_VERSION",
    "CONDITION_REASON_PREFIX",
    "ConditionError",
    "ConditionMismatch",
    "ConditionPlan",
    "ConditionProfiles",
    "ConditionedEpisode",
    "FAMILIES",
    "INELIGIBLE_STATUS",
    "INVALID_STATUSES",
    "RESOLVED_VERSION",
    "ResolvedCondition",
    "PARAPHRASES_FILE",
    "SETUP_FAILURE",
    "changes_task",
    "derived_source",
    "VALIDATION_FILE",
    "condition_links",
    "condition_manifest",
    "condition_spec",
    "condition_suite_row",
    "condition_task",
    "derive_applicability",
    "derive_seed",
    "episode_source",
    "first_difference",
    "load_condition_suite",
    "load_profiles",
    "profile_sealed",
    "read_resolved",
    "resolve_condition",
    "run_reference_batch",
    "validate_condition_variants",
    "validate_variants",
]
