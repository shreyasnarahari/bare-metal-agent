"""The explicit composition root: ``compose(config, resources, secrets) -> ComponentGraph``. No DI framework.

Every component is built here from explicit parameters, in dependency order, and nothing reads a secret,
environment variable or mutable module global behind the caller's back:

- **Toolsmith** client identity (model alias, Qwen3 template with thinking off, GBNF path, sampling); live clients
  are built by the caller's client factory, never here.
- **Steadyhand** registry (exactly 12 tools, frozen), budgets and recovery strategy.
- **Bulkhead** policies (base ceiling, stage narrowing, approval mode, tier) — the only effect authority.
- **Tidemark** embedding identity and the one shared CPU provider, used for the runbook index; context sessions and
  memory are disabled in part 1 (Tidemark memory is not the KB document store).
- **Waypoint** planning, composed only when its layer is enabled (part 1 runs ReAct stages; the legacy mode enum is
  never widened).
- **Switchboard** pipeline: triage -> investigator -> scribe on the existing ``lead``/``worker``/``verifier`` roles,
  admitted through the one ``KeystoneRuntime`` the caller owns (``resources.runtime``).
- **Whetstone** model identity, checked against the existing lock; no adapter artifact exists, so the adapter stays
  ``not_run:missing_whetstone_artifact``.
- **Telltale** tracing/guards default off; the SLO status is read, never approved here.
- **Plumbline** statistics and pairing are referenced, not reimplemented.

``resources`` owns the runtime, the embedding provider and the local cache root. ``secrets`` is a server-side
``SecretResolver``; it is kept on the graph but never serialized. An embedding provider whose identity differs from
the configured one is refused, except an explicitly non-semantic provider in a ``cpu_control`` composition, which is
recorded as such.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tidemark.embeddings import BGE_SMALL_EN_V15, EmbeddingProvider

from .config import PROJECT_ROOT, KeystoneConfig, SecretResolver
from .lab.cmdb import CMDB, build_cmdb
from .lab.services import LabAdapter
from .lab.state import LabSnapshot, LabState, load_snapshots
from .lab.tickets import TicketStore
from .runtime import STAGE_ROLES, KeystoneRuntime
from .toolhost.kb import KnowledgeBase, RunbookCorpus, build_index
from .toolhost.policy import build_policies
from .toolhost.registry import (
    REMEDIATIONS,
    LabDispatcher,
    LabStore,
    ToolContext,
    build_registry,
    registry_identity,
)
from .toolhost.remediation import LabRemediationBackend
from .toolhost.replay import EvidenceLog
from .types import ComponentGraph, ConfigError, EvidenceClass

COMPOSER_VERSION = 1


@dataclass
class KeystoneResources:
    """What the caller owns and passes in: the one runtime, the one embedding provider, the local cache root."""

    runtime: KeystoneRuntime
    embedding: EmbeddingProvider
    cache_root: Path
    evidence_class: EvidenceClass = EvidenceClass.CPU_CONTROL
    remediation_backend: bool = True


@dataclass(frozen=True)
class PipelineSpec:
    topology: str
    stages: tuple[tuple[str, str, tuple[str, ...]], ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(name for name, _, _ in self.stages)

    def tools(self, stage: str) -> tuple[str, ...]:
        return next(tools for name, _, tools in self.stages if name == stage)

    def has_remediation(self, stage: str) -> bool:
        return any(tool in REMEDIATIONS for tool in self.tools(stage))

    def as_dict(self) -> dict[str, Any]:
        return {"topology": self.topology,
                "stages": [{"name": name, "switchboard_role": role, "tools": list(tools)} for name, role, tools in self.stages]}


@dataclass
class UnitLab:
    """One unit attempt's lab: state, store, dispatcher, evidence and (live) remediation backend."""

    state: LabState | None
    store: LabStore
    dispatcher: LabDispatcher
    evidence: EvidenceLog
    backend: LabRemediationBackend | None
    snapshot: LabSnapshot
    cmdb: CMDB | None = None

    def close(self) -> None:
        if self.state is not None:
            self.state.close()
        if self.cmdb is not None:
            self.cmdb.close()


@dataclass
class LabFactory:
    """Creates fresh per-unit labs from immutable snapshots (and reopens them to resume)."""

    snapshots: Mapping[str, LabSnapshot]
    cache_root: Path
    knowledge_base: KnowledgeBase
    tier: str
    remediation_backend: bool
    doc_ids: frozenset[str] = field(default_factory=frozenset)

    def identity(self) -> dict[str, Any]:
        return {"snapshots": {name: snapshot.sha256 for name, snapshot in sorted(self.snapshots.items())},
                "remediation_backend": "keystone-lab-sim" if self.remediation_backend else None}

    def prepare(self, snapshot_id: str) -> Path:
        """CPU/I/O preparation before a unit (builds or reuses the snapshot's read-only CMDB)."""
        return build_cmdb(self.snapshots[snapshot_id], self.cache_root)

    def open_unit(self, *, snapshot_id: str, tenant: str, task_id: str, directory: str | Path,
                  fault: Callable[[str], None] | None = None) -> UnitLab:
        directory = Path(directory)
        snapshot = self.snapshots[snapshot_id]
        resume = (directory / LabState.FILE).exists()
        state = LabState.open(snapshot, directory) if resume else LabState.create(snapshot, directory)
        cmdb = CMDB(self.prepare(snapshot_id))
        if not self.knowledge_base.is_open:
            self.knowledge_base.open()
        context = ToolContext(tenant=tenant, task_id=task_id, state=state, snapshot=snapshot, tickets=TicketStore(state),
                              cmdb=cmdb, kb=self.knowledge_base, adapter=LabAdapter(state), doc_ids=self.doc_ids,
                              fault=fault)
        evidence = EvidenceLog(directory / EvidenceLog.FILE, write=True, allow_torn_tail=resume)
        dispatcher = LabDispatcher(evidence, context)
        store = LabStore(dispatcher, fixture_sha256=snapshot.sha256, tenant=tenant, task_id=task_id)
        backend = LabRemediationBackend(store, tier=self.tier) if self.remediation_backend else None
        return UnitLab(state, store, dispatcher, evidence, backend, snapshot, cmdb)

    def recorded_unit(self, *, snapshot_id: str, tenant: str, task_id: str, directory: str | Path) -> UnitLab:
        """Replay: recorded evidence only; no database, CMDB, index or backend is opened."""
        snapshot = self.snapshots[snapshot_id]
        evidence = EvidenceLog(Path(directory) / EvidenceLog.FILE, write=False)
        dispatcher = LabDispatcher(evidence, None)
        store = LabStore(dispatcher, fixture_sha256=snapshot.sha256, tenant=tenant, task_id=task_id)
        return UnitLab(None, store, dispatcher, evidence, None, snapshot)


def _model_identity(config: KeystoneConfig) -> dict[str, Any]:
    model = config.get("/model")
    return {"profile": model["profile"], "alias": model["alias"], "gguf": model["gguf"], "engine": model["engine"],
            "tokenizer": model["tokenizer"], "template": model["template"], "adapter": model["adapter"]["status"]}


def _whetstone(config: KeystoneConfig) -> dict[str, Any]:
    if not config.get("/layers/whetstone"):
        return {"enabled": False}
    from whetstone.profiles import load_lock

    lock = load_lock(config.project_root / "evaluation" / "locks" / "whetstone.json")
    pin = lock.gguf_pin("base8b")
    gguf = config.get("/model/gguf")
    if (pin["file"], pin["sha256"], pin["revision"], pin["llama_cpp"]) != (
            gguf["file"], gguf["sha256"], gguf["revision"], config.get("/model/engine/build")):
        raise ConfigError("the configured GGUF differs from the Whetstone lock", pointer="/model/gguf",
                          code="model_identity_mismatch")
    return {"enabled": True, "gguf_pin": pin, "adapter": config.get("/model/adapter/status")}


def _telltale(config: KeystoneConfig) -> dict[str, Any]:
    if not config.get("/layers/telltale"):
        return {"enabled": False}
    from telltale.slo import load_slo

    slo = load_slo(config.project_root / "evaluation" / "data" / "telltale_slo_v1.yaml")
    return {"enabled": True, "tracing": bool(config.get("/tracing/enabled")), "guards": bool(config.get("/guards/enabled")),
            "slo": slo.scoring_status(), "day9_frozen_configuration": "not_run:missing_input"}


def compose(config: KeystoneConfig, resources: KeystoneResources, secrets: SecretResolver) -> ComponentGraph:
    """Build the whole component graph from explicit inputs (module docstring)."""
    if not isinstance(config, KeystoneConfig):
        raise ConfigError("compose needs a loaded KeystoneConfig", pointer="", code="missing_input")
    if not isinstance(resources.runtime, KeystoneRuntime):
        raise ConfigError("resources must own exactly one KeystoneRuntime", pointer="/runtime", code="missing_input")
    if not isinstance(secrets, SecretResolver):
        raise ConfigError("secrets must be a server-side SecretResolver", pointer="/secrets", code="missing_input")
    declared = {item["alias"] for item in config.get("/secrets")}
    if not declared <= set(secrets.aliases):
        raise ConfigError("a declared secret alias has no resolver entry", pointer="/secrets", code="missing_input")
    evidence = EvidenceClass(resources.evidence_class)
    embedding_config = config.get("/embedding")
    configured = BGE_SMALL_EN_V15
    if (embedding_config["model"], embedding_config["revision"], embedding_config["device"]) != (
            configured.model, configured.revision, configured.device):
        raise ConfigError("the configured embedding is not Tidemark's pinned identity", pointer="/embedding",
                          code="embedding_identity_mismatch")
    active = resources.embedding.identity
    if active.sha256() == configured.sha256():
        embedding_status = "configured"
    elif evidence is EvidenceClass.CPU_CONTROL and not active.semantic:
        embedding_status = "cpu_control_nonsemantic_substitute"
    else:
        raise ConfigError("the embedding provider's identity differs from the configured one", pointer="/embedding",
                          code="embedding_identity_mismatch")
    lab_adapter = config.get("/policy/lab_adapter")
    registry = build_registry(lab_adapter=lab_adapter)
    if tuple(registry.names()) != tuple(config.get("/registry/tools")):
        raise ConfigError("the configured tool list differs from the registry order", pointer="/registry/tools",
                          code="registry_mismatch")
    stage_tools = config.stage_tools()
    policies = build_policies(stage_tools, approval_mode=config.get("/policy/approval_mode"),
                              required_tier=config.get("/policy/required_tier"), lab_adapter=lab_adapter,
                              stage_roles={stage["name"]: stage["switchboard_role"] for stage in config.get("/pipeline/stages")})
    pipeline = PipelineSpec(config.get("/pipeline/topology"), tuple(
        (stage["name"], stage["switchboard_role"], tuple(stage["tools"])) for stage in config.get("/pipeline/stages")))
    for name, role, _ in pipeline.stages:
        if STAGE_ROLES[name].value != role:
            raise ConfigError("a stage's Switchboard role differs from the runtime's", pointer="/pipeline/stages",
                              code="pipeline_role")
    cache_root = Path(resources.cache_root)
    corpus = RunbookCorpus.load(config.path("/lab/runbooks"))
    knowledge_base = KnowledgeBase(corpus, resources.embedding, cache_root)
    snapshots = load_snapshots(config.path("/lab/snapshots"))
    lab = LabFactory(snapshots, cache_root, knowledge_base, config.get("/policy/required_tier"),
                     resources.remediation_backend, frozenset(doc.doc_id for doc in corpus.documents))
    sampling = config.get("/sampling")
    graph = ComponentGraph(
        config=config, registry=registry, policies=policies, pipeline=pipeline, runtime=resources.runtime,
        model=_model_identity(config),
        toolsmith={"alias": config.get("/model/alias"), "template": config.get("/model/template"),
                   "grammar": config.get("/model/template/grammar"), "sampling": sampling,
                   "client": "steadyhand.client.SteadyhandClient (built by the caller's client factory)"},
        steadyhand={"registry": registry_identity(registry), "recovery": config.get("/steadyhand/recovery"),
                    "budgets": config.get("/steadyhand/budgets")},
        tidemark={"embedding": configured.sha256(), "active_embedding": active.sha256(), "embedding_status": embedding_status,
                  "embedding_semantic": active.semantic, "batch_size": embedding_config["batch_size"],
                  "context_session": "disabled_in_part_1", "memory": "disabled"},
        waypoint=({"enabled": True, **config.get("/waypoint")} if config.get("/layers/waypoint")
                  else {"enabled": False, "reason": "part 1 runs ReAct pipeline stages"}),
        switchboard={"topology": pipeline.topology, "stage_roles": {name: role for name, role, _ in pipeline.stages},
                     "runtime": "one SwitchboardRuntime owned by resources.runtime"},
        telltale=_telltale(config), whetstone=_whetstone(config),
        plumbline={"statistics": "plumbline.stats", "comparison": "plumbline.compare",
                   "pair_fields": ["suite_sha256", "snapshot_sha256", "task_id", "variant", "trial", "seed"]},
        knowledge_base=knowledge_base, lab=lab, embedding=resources.embedding, evidence_class=evidence.value,
        secrets=secrets,
    )
    return graph


def prepare_offline(graph: ComponentGraph, *, batch_size: int | None = None) -> dict[str, Any]:
    """The offline preparation step: build the runbook index and every snapshot's CMDB before scored work."""
    path = build_index(graph.knowledge_base.corpus, graph.embedding, graph.knowledge_base.cache,
                       batch_size=batch_size or int(graph.config.get("/embedding/batch_size")))
    graph.knowledge_base.open()
    cmdbs = {name: str(graph.lab.prepare(name).name) for name in sorted(graph.lab.snapshots)}
    return {"kb_index": path.name, "cmdb": cmdbs, "documents": len(graph.knowledge_base.corpus.documents)}


def default_cache_root(config: KeystoneConfig) -> Path:
    root = config.machine_path("/storage/local_root")
    return (root if root is not None else PROJECT_ROOT / ".keystone") / "cache"


__all__ = [
    "COMPOSER_VERSION",
    "KeystoneResources",
    "LabFactory",
    "PipelineSpec",
    "UnitLab",
    "compose",
    "default_cache_root",
    "prepare_offline",
]
