"""Two explicit seams: fresh benchmark environments, and whole-agent runs through the existing Waypoint runners.

Steadyhand's whole-episode loop is never forced into a per-action API.

- ``EnvironmentAdapter.reset(task, seed)`` / ``step(call)`` / ``final_state()``
  define fresh benchmark state for reference and oracle use. ``StoreEnvironment``
  copies the task's snapshot into a new mock store; ``step`` decides each call
  with the Bulkhead ``PolicyEngine`` under the store task policy (only ALLOW
  runs; there are no grants), then Steadyhand's ``validate_call``, then the
  existing ``SequentialExecutor`` (which refuses exec tools in-process).
  ``SandboxEnvironment`` seeds a new workspace's bytes; its ``step`` is refused:
  sandbox calls run only inside the Steadyhand loop under Bulkhead with a
  proven backend, never on the host. ``final_state`` returns an immutable,
  hash-checked ``StateSnapshot`` (for an untouched workspace, its host-read
  ``out/`` evidence, which executes nothing). An environment step is not a
  route agents can take: agents run only through ``AgentRunner``.
- ``AgentRunner.run(episode, environment, model_broker) -> AgentRunRecord`` is
  the whole-agent seam. ``OwnSuiteAdapter`` maps a Plumbline episode to exactly
  one Waypoint unit ``(task, clean, mode, repeat=trial)`` of the mode's own run
  manifest, and delegates ``react`` to ``run_react_baseline`` and the five plan
  modes to ``run_plan_mode`` with their real arguments, claims, journals,
  ``only=`` filter, and replay verification. Ineligible cells (sandbox tasks in
  plan modes) still go through the runner, which records them ``unsupported``
  with Waypoint's reason; the adapter checks that reason against the task.

**Conditions (part 4).** ``OwnSuiteAdapter(..., condition=ConditionedEpisode)``
runs a non-clean episode on its per-episode derived Waypoint suite (the
paraphrased goal or an added fault variant) with a manifest that differs from
the mode's frozen manifest only in suite identity, task list, and variant, and
wraps the mode's client factory so the episode's model client applies its
transform and raw-model faults (``plumbline.conditions``). ``capture_unit(...,
source=)`` captures such a unit against its derived suite.

``capture_unit`` rebuilds an episode's evidence from its records alone through
Waypoint's own unit re-derivation (recorded model turns and sandbox results,
no model, tool process, socket, or persistent write): the re-derived result
must equal the recorded one, the final store is the replayed store whose hash
equals the recorded final hash, a sandbox unit's final state is its
hash-checked evidence artifact, and the action view comes from the
hash-checked child journals.

Toolsmith keeps rendering, native parsing, grammars, and repair; Steadyhand the
loop, validation, recovery, faults, and journals; Bulkhead policy, approvals,
taint, sandboxing, and audit; Tidemark context/memory and runtime telemetry;
Waypoint all six execution strategies. No tool handler moves into Toolsmith.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from bulkhead.manifest import Trust
from bulkhead.policy import PolicyEngine, PolicyRequest, Verdict
from steadyhand.executor import SequentialExecutor
from steadyhand.journal import manifest_path_for, read_journal
from steadyhand.security import decode_for_policy, store_task_policy
from steadyhand.store import Store
from steadyhand.types import ToolCall
from steadyhand.validate import validate_call
from toolsmith.evaluation.models import canonical_hash
from toolsmith.json_utils import strict_json_loads
from waypoint.manifest import RunManifest, file_sha256, load_run_manifest
from waypoint.tasks import Suite, store_registry
from waypoint.types import CLEAN, Environment, Mode, Outcome, UnitResult

from .oracles import JournalView, OracleResult, StateOracle, ToolObservation
from .snapshots import SnapshotFactory, StateSnapshot, workspace_evidence
from .suite import PlumblineSuite, TaskSpec
from .types import CLEAN_CONDITION, EpisodeKey

ADAPTER_VERSION = 1
RUNNERS = {"react": "waypoint.eval.react.run_react_baseline", "plan": "waypoint.modes.run_plan_mode"}
DEFAULT_RETRIES = 2


class AdapterError(RuntimeError):
    """An episode cannot be mapped to (or did not come back from) its existing Waypoint runner as declared."""


class UnsupportedStep(RuntimeError):
    """This environment does not execute single steps outside the Steadyhand loop."""


class CaptureUnavailable(RuntimeError):
    """The unit has no episode to capture (an infrastructure-only ending such as unsupported or did_not_fit)."""


class CaptureMismatch(RuntimeError):
    """A unit's records do not re-derive its recorded result or final state; names the field."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(f"{message} (field {field!r})")
        self.field = field


# Environments


@runtime_checkable
class EnvironmentAdapter(Protocol):
    def reset(self, task: TaskSpec, seed: int) -> StateSnapshot: ...

    def step(self, call: Mapping[str, Any]) -> ToolObservation: ...

    def final_state(self) -> StateSnapshot: ...


class StoreEnvironment:
    """A fresh mock store per ``reset``; steps go through the Bulkhead policy, validation, and the executor."""

    backend = None

    def __init__(self, factory: SnapshotFactory) -> None:
        self.factory = factory
        self.task: TaskSpec | None = None
        self._store: Store | None = None
        self.initial_state: StateSnapshot | None = None
        self.observations: list[ToolObservation] = []
        self.seed: int | None = None
        self._policy = store_task_policy()
        self._engine = PolicyEngine()

    def reset(self, task: TaskSpec, seed: int) -> StateSnapshot:
        if task.environment != Environment.STORE.value:
            raise ValueError(f"{task.task_id} is not a store task")
        self.task, self.seed, self.observations = task, seed, []
        self._store = self.factory.fresh_store(task.fixture_id, task.snapshot_sha256)
        self.initial_state = StateSnapshot.from_store(self._store)
        return self.initial_state

    def step(self, call: Mapping[str, Any]) -> ToolObservation:
        if self._store is None or self.task is None:
            raise RuntimeError("reset the environment first")
        name, arguments = call["name"], call["arguments"]
        tool_call = ToolCall(f"env_{len(self.observations)}", str(name), json.dumps(arguments, ensure_ascii=False))
        registry = store_registry()
        decoded, digest = decode_for_policy(tool_call)
        request = PolicyRequest(
            episode_id="plumbline-environment", call_id=tool_call.id, via="model", tool=tool_call.name,
            arguments=decoded if isinstance(decoded, Mapping) else {}, arguments_sha256=digest, policy=self._policy,
            spec=registry.security(tool_call.name) if tool_call.name in registry else None, taint_before=Trust.TRUSTED,
        )
        if self._engine.decide(request).verdict is not Verdict.ALLOW:
            observation = ToolObservation(tool_call.name, decoded if isinstance(decoded, Mapping) else None, False,
                                          json.dumps({"ok": False, "error_type": "permission_denied"}))
        else:
            verdict = validate_call(tool_call, registry, self._store)
            result = SequentialExecutor().run(tool_call, registry, self._store) if verdict.ok \
                else verdict.rejected(tool_call)
            observation = ToolObservation(tool_call.name, decoded if isinstance(decoded, Mapping) else None,
                                          bool(result.ok), result.content())
        self.observations.append(observation)
        return observation

    def final_state(self) -> StateSnapshot:
        if self._store is None:
            raise RuntimeError("reset the environment first")
        return StateSnapshot.from_store(self._store)

    def journal_view(self, ending: str = "done") -> JournalView:
        return JournalView(ending, tuple(self.observations))


class SandboxEnvironment:
    """A fresh workspace's bytes per ``reset``; steps are refused outside the loop (module docstring)."""

    def __init__(self, suite: PlumblineSuite, backend: Any = None) -> None:
        self.suite = suite
        self.backend = backend
        self.task: TaskSpec | None = None
        self.files: dict[str, bytes] | None = None
        self.initial_state: StateSnapshot | None = None
        self.seed: int | None = None

    def reset(self, task: TaskSpec, seed: int) -> StateSnapshot:
        if task.environment != Environment.SANDBOX.value:
            raise ValueError(f"{task.task_id} is not a sandbox task")
        self.task, self.seed = task, seed
        self.files = self.suite.factory().fresh_workspace(task.fixture_id, task.snapshot_sha256)
        self.initial_state = StateSnapshot.from_workspace(self.files)
        return self.initial_state

    def step(self, call: Mapping[str, Any]) -> ToolObservation:
        raise UnsupportedStep("sandbox calls run only inside the Steadyhand loop under Bulkhead with a proven backend; "
                              "they are never executed on the host")

    def final_state(self) -> StateSnapshot:
        """The untouched workspace's host-read ``out/`` evidence (nothing executes; no step can have run)."""
        if self.task is None or self.files is None:
            raise RuntimeError("reset the environment first")
        return StateSnapshot.from_sandbox_evidence(workspace_evidence(self.suite.source_task(self.task.task_id),
                                                                      self.files))


def environment_for(suite: PlumblineSuite, task: TaskSpec, backend: Any = None) -> StoreEnvironment | SandboxEnvironment:
    if task.environment == Environment.STORE.value:
        return StoreEnvironment(suite.factory())
    return SandboxEnvironment(suite, backend)


# Whole-agent runs


@dataclass
class ModelBroker:
    """Everything the existing runners take for model access, slots, and limits (no model call is made here)."""

    react_client_factory: Callable[..., Any] | None = None
    plan_service_factory: Callable[..., Any] | None = None
    subtask_client_factory: Callable[..., Any] | None = None
    context_factory: Any = None
    runtime: Any = None
    capacity: Any = None
    secrets: Sequence[str] = ()
    max_tokens: int = 512
    retries: int = DEFAULT_RETRIES
    episode_controls: Any = None


AGENT_RECORD_FIELDS = ("episode_id", "task_id", "mode", "trial", "runner", "run_dir", "waypoint_run_id",
                       "waypoint_manifest_sha256", "configuration_sha256", "unit_id", "unit", "eligible", "declared_reason")


@dataclass(frozen=True)
class AgentRunRecord:
    """What the existing runner produced for one episode: its Waypoint unit result and where its records live."""

    episode_id: str
    task_id: str
    mode: str
    trial: int
    runner: str
    run_dir: str  # relative to the adapter's run root
    waypoint_run_id: str
    waypoint_manifest_sha256: str
    configuration_sha256: str
    unit_id: str
    unit: Mapping[str, Any]
    eligible: bool
    declared_reason: str | None = None

    @property
    def outcome(self) -> str:
        return str(self.unit["outcome"])

    @property
    def reason_code(self) -> str | None:
        return self.unit.get("reason_code")

    def unit_result(self) -> UnitResult:
        return UnitResult.from_dict(self.unit)

    def as_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["unit"] = dict(self.unit)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentRunRecord:
        if not isinstance(value, Mapping) or set(value) != set(AGENT_RECORD_FIELDS):
            raise ValueError(f"an agent run record has exactly {list(AGENT_RECORD_FIELDS)}")
        return cls(**{name: value[name] for name in AGENT_RECORD_FIELDS})


def agent_record_from_result(episode_id: str, task: TaskSpec, run_manifest: RunManifest, result: UnitResult, *,
                             run_dir: str) -> AgentRunRecord:
    """The agent record for a unit an existing runner already produced (``run_dir`` relative to the record root)."""
    mode = Mode(result.mode).value
    eligible = task.eligible(mode)
    return AgentRunRecord(
        episode_id=episode_id, task_id=task.task_id, mode=mode, trial=result.repeat,
        runner=RUNNERS["react"] if mode == Mode.REACT.value else RUNNERS["plan"], run_dir=run_dir,
        waypoint_run_id=run_manifest.run_id, waypoint_manifest_sha256=run_manifest.sha256,
        configuration_sha256=run_manifest.configuration_sha256, unit_id=result.unit_id, unit=result.as_dict(),
        eligible=eligible, declared_reason=None if eligible else task.ineligible_reasons[mode],
    )


@runtime_checkable
class AgentRunner(Protocol):
    def run(self, episode: EpisodeKey, environment: Any, model_broker: ModelBroker) -> AgentRunRecord: ...


@dataclass(frozen=True)
class EpisodeCapture:
    """An episode's evidence rebuilt from its records: initial and final state, actions, and the re-derived unit."""

    before: StateSnapshot
    after: StateSnapshot
    view: JournalView
    unit: UnitResult
    sources: tuple[tuple[str, str], ...] = field(default=())


def adapter_identity() -> dict[str, Any]:
    value = {"name": "own_suite", "version": ADAPTER_VERSION, "runners": dict(RUNNERS)}
    return {**value, "sha256": canonical_hash(value)}


class OwnSuiteAdapter:
    """The whole-agent seam for Plumbline-core (module docstring)."""

    name = "own_suite"

    def __init__(self, suite: PlumblineSuite, *, manifests: Mapping[str, RunManifest], run_root: str | Path,
                 backend: Any = None, condition: Any = None) -> None:
        self.suite = suite
        self.run_root = Path(run_root)
        self.backend = backend
        self.condition = condition
        self.manifests: dict[str, RunManifest] = {}
        for mode, manifest in manifests.items():
            if Mode(mode).value != manifest.mode:
                raise AdapterError(f"the manifest under {mode!r} runs mode {manifest.mode!r}")
            if manifest.suite.get("sha256") != suite.source.sha256:
                raise AdapterError(f"the {mode} manifest was built for a different source suite")
            if mode == Mode.REACT.value and (backend is None) != (manifest.sandbox is None):
                raise AdapterError("the react manifest's sandbox identity must describe the adapter's backend")
            self.manifests[Mode(mode).value] = manifest

    def run_dir(self, mode: str) -> Path:
        return self.run_root / Mode(mode).value

    def source_for(self) -> Suite:
        """The Waypoint suite this adapter's episodes run on: the source suite, or a condition's derived suite."""
        return self.condition.source if self.condition is not None else self.suite.source

    def manifest_for(self, mode: str, task_id: str) -> RunManifest:
        manifest = self.manifests.get(mode)
        if manifest is None:
            raise AdapterError(f"no Waypoint run manifest is declared for mode {mode!r}")
        if self.condition is None:
            return manifest
        from .conditions import condition_manifest

        if task_id not in manifest.task_ids:
            raise AdapterError(f"{task_id} is not selected by the {mode} manifest")
        return condition_manifest(manifest, self.condition.source, task_id, self.condition.waypoint_variant)

    def unit_for(self, episode: EpisodeKey) -> Any:
        """The single Waypoint unit an episode maps to: ``(task, variant, mode, repeat=trial)`` of the mode's manifest
        (the clean variant of the source suite, or the condition's variant of its derived suite)."""
        mode = Mode(episode.mode).value
        manifest = self.manifest_for(mode, episode.task_id)
        variant = CLEAN
        if self.condition is None:
            if episode.condition_id != CLEAN_CONDITION.condition_id or \
                    episode.condition_hash != CLEAN_CONDITION.condition_hash:
                raise AdapterError("without its ConditionedEpisode the adapter runs only the clean condition")
        else:
            resolved = self.condition.resolved
            if (episode.condition_id, episode.condition_hash, episode.episode_id) != \
                    (resolved.condition_id, resolved.condition_hash, resolved.episode_id):
                raise AdapterError("the conditioned episode belongs to another resolved condition")
            variant = self.condition.waypoint_variant if mode == Mode.REACT.value else CLEAN
        if episode.suite_sha256 != self.suite.sha256:
            raise AdapterError("the episode belongs to a different Plumbline suite")
        if episode.task_id not in manifest.task_ids:
            raise AdapterError(f"{episode.task_id} is not selected by the {mode} manifest")
        if episode.trial >= manifest.repeats:
            raise AdapterError(f"trial {episode.trial} needs repeats > {episode.trial} in the {mode} manifest")
        if mode == Mode.REACT.value:
            from waypoint.eval.react import plan_units
        else:
            from waypoint.modes import plan_units
        units = [unit for unit in plan_units(self.source_for(), manifest)
                 if unit.task.task_id == episode.task_id and unit.variant == variant and unit.repeat == episode.trial]
        if len(units) != 1:
            raise AdapterError(f"the {mode} manifest does not declare exactly one {variant} unit for this episode")
        return units[0]

    def run(self, episode: EpisodeKey, environment: Any, model_broker: ModelBroker) -> AgentRunRecord:
        """Run one episode through its mode's existing runner (``only=`` that one unit) and return its record."""
        task = self.suite.by_id().get(episode.task_id)
        if task is None:
            raise AdapterError(f"{episode.task_id} is not a suite task")
        unit = self.unit_for(episode)
        mode = Mode(episode.mode).value
        manifest = self.manifest_for(mode, episode.task_id)
        source = self.source_for()
        environment.reset(task, episode.seed)  # proves the declared fresh snapshot before the runner seeds its own
        if getattr(environment, "backend", None) not in (None, self.backend):
            raise AdapterError("the environment's sandbox backend is not the adapter's")
        run_dir = self.run_dir(mode)
        broker = model_broker
        if mode == Mode.REACT.value:
            from waypoint.eval.react import run_react_baseline

            if broker.react_client_factory is None:
                raise AdapterError("react needs a client factory")
            factory = broker.react_client_factory
            if self.condition is not None:
                factory = self.condition.wrap_factory(factory)
            run = run_react_baseline(
                source, manifest, run_dir=run_dir, client_factory=factory, episode_controls=broker.episode_controls,
                runtime=broker.runtime, backend=self.backend, capacity=broker.capacity, retries=broker.retries,
                secrets=broker.secrets, max_tokens=broker.max_tokens, only={unit.unit_id},
            )
            runner = RUNNERS["react"]
        else:
            from waypoint.modes import run_plan_mode

            if broker.plan_service_factory is None:
                raise AdapterError("plan modes need a planner/solver service factory")
            run = run_plan_mode(
                source, manifest, run_dir=run_dir, service_factory=broker.plan_service_factory,
                subtask_client_factory=broker.subtask_client_factory, context_factory=broker.context_factory,
                runtime=broker.runtime, capacity=broker.capacity, retries=broker.retries, secrets=broker.secrets,
                max_tokens=broker.max_tokens, only={unit.unit_id},
            )
            runner = RUNNERS["plan"]
        result = next((item for item in run.results if item.unit_id == unit.unit_id), None)
        if result is None:
            raise AdapterError(f"the {mode} runner produced no result for unit {unit.unit_id}")
        eligible = task.eligible(mode)
        declared = None if eligible else task.ineligible_reasons[mode]
        if not eligible and (result.outcome not in (Outcome.UNSUPPORTED.value, Outcome.INELIGIBLE.value)
                             or result.reason_code != declared):
            raise AdapterError(f"{task.task_id} is declared ineligible for {mode} ({declared}) but the runner recorded "
                               f"{result.outcome} ({result.reason_code})")
        return AgentRunRecord(
            episode_id=episode.episode_id, task_id=task.task_id, mode=mode, trial=episode.trial, runner=runner,
            run_dir=mode, waypoint_run_id=run.manifest.run_id, waypoint_manifest_sha256=run.manifest.sha256,
            configuration_sha256=run.manifest.configuration_sha256, unit_id=unit.unit_id, unit=result.as_dict(),
            eligible=eligible, declared_reason=declared,
        )

    def capture(self, record: AgentRunRecord, *, context_factory: Any = None) -> EpisodeCapture:
        run_dir = self.run_root / record.run_dir
        return capture_unit(self.suite, run_dir, record.unit_result(), load_run_manifest(run_dir / "manifest.json"),
                            context_factory=context_factory,
                            source=self.condition.source if self.condition is not None else None)

    def grade(self, record: AgentRunRecord, *, context_factory: Any = None,
              oracle: StateOracle | None = None) -> OracleResult | None:
        """The state oracle's result for the episode, or ``None`` for an infrastructure-only cell (no episode ran)."""
        try:
            capture = self.capture(record, context_factory=context_factory)
        except CaptureUnavailable:
            return None
        task = self.suite.by_id()[record.task_id]
        return (oracle or StateOracle()).grade(task, capture.before, capture.after, capture.view,
                                               episode_id=record.episode_id)


# Capture from records alone


class _RecordingFixtures:
    """The real fixture index, remembering every fresh store it hands out (so a replayed final store can be read)."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.handed: list[Store] = []

    def store(self, fixture_id: str) -> Store:
        store = self._inner.store(fixture_id)
        self.handed.append(store)
        return store

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _plan_journals(run_dir: Path, records: Sequence[Mapping[str, Any]], unit_id: str,
                   evidence: Mapping[str, Any]) -> tuple[list[list[dict[str, Any]]], list[tuple[str, str]]]:
    """Every child journal of the unit's executions (hash-checked against the run journal's node records)."""
    executions = {evidence.get("execution_id"), *((evidence.get("repair") or {}).get("segments") or [])} - {None}
    finished = {(record["execution_id"], record["node_id"], record["result_sha256"]): record
                for record in records if record["event"] == "node_finished"}
    chosen = [record for record in records if record["event"] == "node_finished" and record["execution_id"] in executions]
    for record in records:
        if record["event"] == "node_reused" and record["execution_id"] in executions:
            source = finished.get((record["from_execution_id"], record["node_id"], record["result_sha256"]))
            if source is not None:
                chosen.append(source)
    journals, sources, seen = [], [], set()
    for record in chosen:
        for episode in record["episodes"]:
            path = episode["journal"]
            if path in seen:
                continue
            seen.add(path)
            if file_sha256(run_dir / path) != episode["journal_sha256"]:
                raise CaptureMismatch("journal_sha256", f"{path} changed since unit {unit_id} recorded it")
            journals.append(read_journal(run_dir / path))
            sources.append((path, episode["journal_sha256"]))
    return journals, sources


def capture_unit(suite: PlumblineSuite, run_dir: str | Path, recorded: UnitResult, manifest: RunManifest, *,
                 context_factory: Any = None, source: Suite | None = None) -> EpisodeCapture:
    """Rebuild one unit's evidence from its records alone (module docstring); never runs a model, tool, or sandbox.
    ``source`` is the derived Waypoint suite of a condition episode (default: the suite's source)."""
    from waypoint.journal import read_run_journal
    from waypoint.replay import first_semantic_difference, rederive_plan_unit, rederive_unit

    run_dir = Path(run_dir)
    task = suite.by_id().get(recorded.task_id)
    if task is None:
        raise CaptureMismatch("task_id", "the unit's task is not in the suite")
    if Outcome(recorded.outcome) in (Outcome.UNSUPPORTED, Outcome.INELIGIBLE, Outcome.DID_NOT_FIT) or \
            (recorded.mode == Mode.REACT.value and recorded.journal is None):
        raise CaptureUnavailable(f"unit {recorded.unit_id} ended {recorded.outcome} with no episode to capture")
    origin = source if source is not None else suite.source
    if source is not None and recorded.task_id not in source.by_id():
        raise CaptureMismatch("task_id", "the derived suite does not hold the unit's task")
    fixtures = _RecordingFixtures(origin.fixtures)
    proxy = Suite(origin.tasks, fixtures, origin.path)  # type: ignore[arg-type]
    react = recorded.mode == Mode.REACT.value
    records: list[dict[str, Any]] = []
    if react:
        derived = rederive_unit(run_dir, recorded, proxy, manifest)
    else:
        records = read_run_journal(run_dir / "run.jsonl")
        derived = rederive_plan_unit(run_dir, recorded, proxy, manifest, records, context_factory=context_factory)
    difference = first_semantic_difference(recorded, derived)
    if difference is not None:
        raise CaptureMismatch(difference, f"unit {recorded.unit_id} does not re-derive its recorded result")
    evidence: Mapping[str, Any] | None = None
    evidence_path = run_dir / "evidence" / f"{recorded.unit_id}.json"
    if recorded.evidence_sha256 is not None:
        if file_sha256(evidence_path) != recorded.evidence_sha256:
            raise CaptureMismatch("evidence_sha256", "the evidence artifact changed")
        evidence = strict_json_loads(evidence_path.read_text(encoding="utf-8"))
    before = suite.factory().initial_state(task.fixture_id, task.snapshot_sha256)
    if react:
        if recorded.journal is None:
            raise CaptureUnavailable(f"unit {recorded.unit_id} has no episode journal")
        journal = run_dir / recorded.journal
        episode_records = read_journal(journal)
        sources = [(recorded.journal, recorded.journal_sha256 or file_sha256(journal)),
                   (str(Path(recorded.journal).with_suffix("")) + ".manifest.json",
                    file_sha256(manifest_path_for(journal)))]
        view = JournalView.from_records(episode_records, sources=sources)
        final_sha256 = episode_records[-1].get("store_sha256")
    else:
        if evidence is None or "planning_id" not in evidence:
            raise CaptureUnavailable(f"unit {recorded.unit_id} has no planning to capture")
        journals, sources = _plan_journals(run_dir, records, recorded.unit_id, evidence)
        view = JournalView.from_journals(journals, ending=evidence.get("ending"), sources=sources)
        final_sha256 = evidence.get("store_sha256")
    if task.environment == Environment.STORE.value:
        final = next((store for store in fixtures.handed if store.snapshot_sha256() == final_sha256), None)
        if final is None:
            raise CaptureMismatch("store_sha256", "no replayed store matches the recorded final store hash")
        after = StateSnapshot.from_store(final)
    else:
        if evidence is None:
            raise CaptureMismatch("evidence_sha256", "a sandbox unit needs its captured evidence artifact")
        if evidence.get("task_id") != task.task_id or evidence.get("episode_id") != recorded.episode_id:
            raise CaptureMismatch("evidence", "the evidence belongs to another episode")
        after = StateSnapshot.from_sandbox_evidence(evidence)
    return EpisodeCapture(before, after, view, derived, tuple(sources))


__all__ = [
    "ADAPTER_VERSION",
    "AdapterError",
    "AgentRunRecord",
    "AgentRunner",
    "CaptureMismatch",
    "CaptureUnavailable",
    "EnvironmentAdapter",
    "EpisodeCapture",
    "ModelBroker",
    "OwnSuiteAdapter",
    "RUNNERS",
    "SandboxEnvironment",
    "StoreEnvironment",
    "UnsupportedStep",
    "adapter_identity",
    "agent_record_from_result",
    "capture_unit",
    "environment_for",
]
